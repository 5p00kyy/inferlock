import fcntl
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "inference-coordinator.sh"
FAKE_UNLOAD = ROOT / "tests" / "fake_unload.py"


class FakeLlamaRouter(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        status = "unloaded" if self.server.unloaded else "loaded"
        self._json({"data": [{"id": "demo", "status": {"value": status}}]})

    def do_POST(self):
        if self.path != "/models/unload":
            self.send_response(404)
            self.end_headers()
            return
        self.server.unloaded = True
        self.server.unload_calls += 1
        body = b'{"error":{"message":"model is not found"}}'
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def start_fake_llama_router():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaRouter)
    server.unloaded = False
    server.unload_calls = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def run_prepare_vllm(env, name):
    proc_env = dict(env, FAKE_ENGINE_NAME=name)
    return subprocess.Popen(
        [str(SCRIPT), "prepare-vllm"],
        cwd=ROOT,
        env=proc_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def parse_events(log_path):
    events = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        action, name, stamp = line.split()
        events.append((action, name, float(stamp)))
    return events


def test_prepare_vllm_serializes_unload_command_with_shared_lock(tmp_path):
    log_path = tmp_path / "events.log"
    lock_path = tmp_path / "gpu.lock"
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(lock_path),
        LLAMA_UNLOAD_CMD=f"{sys.executable} {FAKE_UNLOAD}",
        FAKE_ENGINE_LOG=str(log_path),
        FAKE_ENGINE_DELAY="0.2",
    )

    first = run_prepare_vllm(env, "first")
    time.sleep(0.05)
    second = run_prepare_vllm(env, "second")

    first_out, first_err = first.communicate(timeout=5)
    second_out, second_err = second.communicate(timeout=5)

    assert first.returncode == 0, first_out + first_err
    assert second.returncode == 0, second_out + second_err

    events = parse_events(log_path)
    by_name = {name: {} for _, name, _ in events}
    for action, name, stamp in events:
        by_name[name][action] = stamp

    assert set(by_name) == {"first", "second"}
    first_window = by_name["first"]
    second_window = by_name["second"]

    # One fake unload must fully finish before the other starts. If the shared
    # flock is removed or bypassed, these windows overlap and this assertion
    # fails reliably because each command sleeps for FAKE_ENGINE_DELAY.
    assert (
        first_window["end"] <= second_window["start"]
        or second_window["end"] <= first_window["start"]
    )


def test_api_key_file_is_read_without_shelling_secret(tmp_path):
    key_file = tmp_path / "api-key"
    key_file.write_text("secret-from-file", encoding="utf-8")
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        LLAMA_API_KEY_FILE=str(key_file),
        LLAMA_UNLOAD_CMD="test \"$LLAMA_API_KEY\" = secret-from-file",
    )

    result = subprocess.run(
        [str(SCRIPT), "prepare-vllm"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=5,
    )

    assert result.returncode == 0, result.stdout + result.stderr



def test_llama_unload_treats_400_model_not_found_as_already_unloaded(tmp_path):
    server, thread = start_fake_llama_router()
    try:
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            LLAMA_BACKEND=f"http://127.0.0.1:{server.server_port}",
            LLAMA_UNLOAD_TIMEOUT="2",
        )

        result = subprocess.run(
            [str(SCRIPT), "prepare-vllm"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode == 0, result.stdout + result.stderr
    assert server.unload_calls == 1


def test_prepare_vllm_lock_timeout_fails_instead_of_blocking_forever(tmp_path):
    lock_path = tmp_path / "gpu.lock"
    holder = open(lock_path, "w")
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(lock_path),
            INFERENCE_GPU_LOCK_TIMEOUT="0.2",
            LLAMA_UNLOAD_CMD="true",
        )

        start = time.monotonic()
        result = subprocess.run(
            [str(SCRIPT), "prepare-vllm"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=3,
        )
        elapsed = time.monotonic() - start
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        holder.close()

    assert result.returncode != 0
    assert elapsed < 2


def _run_unlocked(env, action):
    return subprocess.run(
        [str(SCRIPT), action],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=5,
    )


def test_unlocked_prepare_vllm_refuses_when_lock_is_free(tmp_path):
    marker = tmp_path / "unload-ran"
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK_HELD="1",
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        LLAMA_UNLOAD_CMD=f"touch {marker}",
    )

    result = _run_unlocked(env, "prepare-vllm-unlocked")

    assert result.returncode != 0
    assert "lock" in (result.stdout + result.stderr).lower()
    assert not marker.exists()


def test_unlocked_prepare_llama_refuses_when_lock_is_free(tmp_path):
    marker = tmp_path / "stop-ran"
    stop_script = tmp_path / "stop-vllm.sh"
    stop_script.write_text(f"#!/usr/bin/env bash\ntouch {marker}\n", encoding="utf-8")
    stop_script.chmod(0o755)
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        VLLM_STOP=str(stop_script),
        VLLM_BACKEND="http://127.0.0.1:9",
        VLLM_STOP_TIMEOUT="2",
    )

    result = _run_unlocked(env, "prepare-llama-unlocked")

    assert result.returncode != 0
    assert "lock" in (result.stdout + result.stderr).lower()
    assert not marker.exists()


def test_unlocked_prepare_vllm_runs_when_lock_is_held_by_another_process(tmp_path):
    marker = tmp_path / "unload-ran"
    lock_path = tmp_path / "gpu.lock"
    holder = open(lock_path, "w")
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(lock_path),
            LLAMA_UNLOAD_CMD=f"touch {marker}",
        )
        result = _run_unlocked(env, "prepare-vllm-unlocked")
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        holder.close()

    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.exists()


class Fake500Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(500)
        self.end_headers()
        self.wfile.write(b"error")

    def do_POST(self):
        self.do_GET()

    def log_message(self, format, *args):
        pass


def start_fake_500_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake500Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


class FakeEmptyModelsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"data": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def _stop_script(tmp_path, body="true"):
    stop_script = tmp_path / "stop-vllm.sh"
    stop_script.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    stop_script.chmod(0o755)
    return stop_script


def test_prepare_vllm_fails_when_llama_backend_answers_500(tmp_path):
    server, thread = start_fake_500_server()
    try:
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            LLAMA_BACKEND=f"http://127.0.0.1:{server.server_port}",
            LLAMA_UNLOAD_TIMEOUT="1",
        )
        result = subprocess.run(
            [str(SCRIPT), "prepare-vllm"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "llama_unloaded" not in result.stdout


def test_prepare_vllm_succeeds_when_llama_listing_is_successfully_empty(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeEmptyModelsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            LLAMA_BACKEND=f"http://127.0.0.1:{server.server_port}",
            LLAMA_UNLOAD_TIMEOUT="2",
        )
        result = subprocess.run(
            [str(SCRIPT), "prepare-vllm"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "llama_unloaded" in result.stdout


def test_prepare_vllm_succeeds_when_llama_is_not_running(tmp_path):
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        LLAMA_BACKEND="http://127.0.0.1:9",
        LLAMA_UNLOAD_TIMEOUT="2",
    )
    result = subprocess.run(
        [str(SCRIPT), "prepare-vllm"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=5,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "llama_unloaded" in result.stdout


class Fake200Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.do_GET()

    def log_message(self, format, *args):
        pass


class FakeMalformedModelsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"not json"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def test_prepare_llama_fails_when_vllm_health_answers_500(tmp_path):
    server, thread = start_fake_500_server()
    try:
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            VLLM_BACKEND=f"http://127.0.0.1:{server.server_port}",
            VLLM_STOP=str(_stop_script(tmp_path)),
            VLLM_STOP_TIMEOUT="1",
        )
        result = subprocess.run(
            [str(SCRIPT), "prepare-llama"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "vllm_stopped" not in result.stdout


def test_prepare_llama_fails_when_vllm_health_answers_200(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake200Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            VLLM_BACKEND=f"http://127.0.0.1:{server.server_port}",
            VLLM_STOP=str(_stop_script(tmp_path)),
            VLLM_STOP_TIMEOUT="1",
        )
        result = subprocess.run(
            [str(SCRIPT), "prepare-llama"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "vllm_stopped" not in result.stdout


def test_prepare_vllm_fails_when_llama_listing_is_malformed(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeMalformedModelsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            LLAMA_BACKEND=f"http://127.0.0.1:{server.server_port}",
            LLAMA_UNLOAD_TIMEOUT="1",
        )
        result = subprocess.run(
            [str(SCRIPT), "prepare-vllm"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "llama_unloaded" not in result.stdout


def test_prepare_llama_succeeds_when_vllm_connection_is_refused(tmp_path):
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        VLLM_BACKEND="http://127.0.0.1:9",
        VLLM_STOP=str(_stop_script(tmp_path)),
        VLLM_STOP_TIMEOUT="2",
    )
    result = subprocess.run(
        [str(SCRIPT), "prepare-llama"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=5,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "vllm_stopped" in result.stdout


class FakeCloseWithoutReplyHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Read the request (BaseHTTPRequestHandler parses the headers before
        # this runs) and then close without writing any reply.
        self.connection.shutdown(socket.SHUT_RDWR)
        self.connection.close()

    def log_message(self, format, *args):
        pass


def test_prepare_llama_fails_when_vllm_closes_without_reply(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeCloseWithoutReplyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            VLLM_BACKEND=f"http://127.0.0.1:{server.server_port}",
            VLLM_STOP=str(_stop_script(tmp_path)),
            VLLM_STOP_TIMEOUT="1",
        )
        result = subprocess.run(
            [str(SCRIPT), "prepare-llama"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "vllm_stopped" not in result.stdout


def test_prepare_llama_succeeds_when_vllm_stop_unset_and_connection_refused(tmp_path):
    env = dict(os.environ)
    env.pop("VLLM_STOP", None)
    env.update(
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        VLLM_BACKEND="http://127.0.0.1:9",
        VLLM_STOP_TIMEOUT="2",
    )
    result = subprocess.run(
        [str(SCRIPT), "prepare-llama"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=5,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "vllm_stopped" in result.stdout


def test_prepare_llama_fails_when_vllm_stop_unset_and_vllm_still_up(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake200Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = dict(os.environ)
        env.pop("VLLM_STOP", None)
        env.update(
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            VLLM_BACKEND=f"http://127.0.0.1:{server.server_port}",
            VLLM_STOP_TIMEOUT="1",
        )
        result = subprocess.run(
            [str(SCRIPT), "prepare-llama"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "vllm_stopped" not in result.stdout


def test_prepare_llama_fails_when_vllm_stop_is_not_executable(tmp_path):
    stop_script = tmp_path / "stop-vllm.sh"
    stop_script.write_text("#!/usr/bin/env bash\ntrue\n", encoding="utf-8")
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        VLLM_BACKEND="http://127.0.0.1:9",
        VLLM_STOP=str(stop_script),
        VLLM_STOP_TIMEOUT="2",
    )
    result = subprocess.run(
        [str(SCRIPT), "prepare-llama"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=5,
    )

    assert result.returncode != 0, result.stdout + result.stderr
    assert "vllm_stopped" not in result.stdout
    assert "VLLM_STOP" in result.stderr
def test_sleeping_llama_unload_command_times_out(tmp_path):
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        LLAMA_UNLOAD_CMD="sleep 30",
        LLAMA_UNLOAD_TIMEOUT="1",
    )

    start = time.monotonic()
    result = subprocess.run(
        [str(SCRIPT), "prepare-vllm"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    elapsed = time.monotonic() - start

    assert result.returncode != 0
    assert elapsed < 3


def test_sleeping_vllm_stop_script_times_out(tmp_path):
    stop_script = tmp_path / "stop-vllm.sh"
    stop_script.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    stop_script.chmod(0o755)
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        VLLM_STOP=str(stop_script),
        VLLM_BACKEND="http://127.0.0.1:9",
        VLLM_STOP_TIMEOUT="1",
    )

    start = time.monotonic()
    result = subprocess.run(
        [str(SCRIPT), "prepare-llama"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    elapsed = time.monotonic() - start

    assert result.returncode != 0
    assert elapsed < 3


def test_sleeping_vllm_stop_script_times_out_when_stop_unset_path(tmp_path):
    # Exercise the elif branch: VLLM_STOP_SET=0 makes the coordinator treat
    # the script as the unset default, so it must still be bounded.
    stop_script = tmp_path / "stop-vllm.sh"
    stop_script.write_text("#!/usr/bin/env bash\nsleep 30\n", encoding="utf-8")
    stop_script.chmod(0o755)
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        VLLM_STOP=str(stop_script),
        VLLM_STOP_SET="0",
        VLLM_BACKEND="http://127.0.0.1:9",
        VLLM_STOP_TIMEOUT="1",
    )

    start = time.monotonic()
    result = subprocess.run(
        [str(SCRIPT), "prepare-llama"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    elapsed = time.monotonic() - start

    assert result.returncode != 0
    assert elapsed < 3


def _assert_lock_free(lock_path):
    holder = open(lock_path, "w")
    try:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        holder.close()
        return False
    fcntl.flock(holder, fcntl.LOCK_UN)
    holder.close()
    return True


def test_term_ignoring_llama_unload_command_times_out_and_frees_lock(tmp_path):
    lock_path = tmp_path / "gpu.lock"
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(lock_path),
        LLAMA_UNLOAD_CMD="trap '' TERM; sleep 30",
        LLAMA_UNLOAD_TIMEOUT="1",
    )

    start = time.monotonic()
    result = subprocess.run(
        [str(SCRIPT), "prepare-vllm"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    elapsed = time.monotonic() - start

    assert result.returncode != 0
    assert elapsed < 3
    assert _assert_lock_free(lock_path)


def test_term_ignoring_vllm_stop_script_times_out_and_frees_lock(tmp_path):
    stop_script = tmp_path / "stop-vllm.sh"
    stop_script.write_text(
        "#!/usr/bin/env bash\ntrap '' TERM\nsleep 30\n", encoding="utf-8"
    )
    stop_script.chmod(0o755)
    lock_path = tmp_path / "gpu.lock"
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(lock_path),
        VLLM_STOP=str(stop_script),
        VLLM_BACKEND="http://127.0.0.1:9",
        VLLM_STOP_TIMEOUT="1",
    )

    start = time.monotonic()
    result = subprocess.run(
        [str(SCRIPT), "prepare-llama"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    elapsed = time.monotonic() - start

    assert result.returncode != 0
    assert elapsed < 3
    assert _assert_lock_free(lock_path)


def test_prepare_llama_reports_vllm_stop_script_failure_immediately(tmp_path):
    stop_script = tmp_path / "stop-vllm.sh"
    stop_script.write_text("#!/usr/bin/env bash\nexit 7\n", encoding="utf-8")
    stop_script.chmod(0o755)
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
        VLLM_STOP=str(stop_script),
        VLLM_STOP_TIMEOUT="5",
    )

    start = time.monotonic()
    result = subprocess.run(
        [str(SCRIPT), "prepare-llama"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    elapsed = time.monotonic() - start

    assert result.returncode == 7
    assert elapsed < 2


class FakeBadModelsHandler(BaseHTTPRequestHandler):
    payload = {"data": ["oops"]}

    def do_GET(self):
        body = json.dumps(self.payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def _run_bad_listing(tmp_path, payload):
    handler = type("BadListingHandler", (FakeBadModelsHandler,), {"payload": payload})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = dict(
            os.environ,
            INFERENCE_GPU_LOCK=str(tmp_path / "gpu.lock"),
            LLAMA_BACKEND=f"http://127.0.0.1:{server.server_port}",
            LLAMA_UNLOAD_TIMEOUT="1",
        )
        return subprocess.run(
            [str(SCRIPT), "prepare-vllm"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_prepare_vllm_fails_when_listing_entry_is_not_an_object(tmp_path):
    result = _run_bad_listing(tmp_path, {"data": ["oops"]})
    assert result.returncode != 0, result.stdout + result.stderr
    assert "llama_unloaded" not in result.stdout


def test_prepare_vllm_fails_when_listing_entry_status_is_not_an_object(tmp_path):
    result = _run_bad_listing(tmp_path, {"data": [{"id": "demo", "status": "loaded"}]})
    assert result.returncode != 0, result.stdout + result.stderr
    assert "llama_unloaded" not in result.stdout


def test_prepare_vllm_fails_when_listing_has_no_data_key(tmp_path):
    for payload in ({}, {"object": "list"}):
        result = _run_bad_listing(tmp_path, payload)
        assert result.returncode != 0, result.stdout + result.stderr
        assert "llama_unloaded" not in result.stdout


def test_prepare_vllm_fails_when_listing_data_is_not_a_list(tmp_path):
    result = _run_bad_listing(tmp_path, {"data": "oops"})
    assert result.returncode != 0, result.stdout + result.stderr
    assert "llama_unloaded" not in result.stdout


def test_prepare_vllm_fails_when_listing_entry_has_no_status(tmp_path):
    result = _run_bad_listing(tmp_path, {"data": [{"id": "demo"}]})
    assert result.returncode != 0, result.stdout + result.stderr
    assert "llama_unloaded" not in result.stdout


def test_prepare_vllm_fails_when_listing_entry_status_has_no_value(tmp_path):
    for status in ({}, {"value": None}, {"value": 1}):
        result = _run_bad_listing(
            tmp_path, {"data": [{"id": "demo", "status": status}]}
        )
        assert result.returncode != 0, result.stdout + result.stderr
        assert "llama_unloaded" not in result.stdout


def test_prepare_vllm_fails_when_good_and_bad_entries_are_mixed(tmp_path):
    good = {"id": "demo", "status": {"value": "unloaded"}}
    bad = {"id": "other"}
    for payload in ({"data": [good, bad]}, {"data": [bad, good]}):
        result = _run_bad_listing(tmp_path, payload)
        assert result.returncode != 0, result.stdout + result.stderr
        assert "llama_unloaded" not in result.stdout


_WAITING_CHILD = (
    'python3 -c "import signal,time; '
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)\" & wait"
)


def test_unload_command_waiting_on_term_ignoring_child_frees_lock(tmp_path):
    lock_path = tmp_path / "gpu.lock"
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(lock_path),
        LLAMA_UNLOAD_CMD=_WAITING_CHILD,
        LLAMA_UNLOAD_TIMEOUT="1",
    )

    start = time.monotonic()
    result = subprocess.run(
        [str(SCRIPT), "prepare-vllm"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    elapsed = time.monotonic() - start

    assert result.returncode != 0
    assert elapsed < 3
    assert _assert_lock_free(lock_path)


def test_vllm_stop_script_waiting_on_term_ignoring_child_frees_lock(tmp_path):
    stop_script = tmp_path / "stop-vllm.sh"
    stop_script.write_text(f"#!/usr/bin/env bash\n{_WAITING_CHILD}\n", encoding="utf-8")
    stop_script.chmod(0o755)
    lock_path = tmp_path / "gpu.lock"
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(lock_path),
        VLLM_STOP=str(stop_script),
        VLLM_BACKEND="http://127.0.0.1:9",
        VLLM_STOP_TIMEOUT="1",
    )

    start = time.monotonic()
    result = subprocess.run(
        [str(SCRIPT), "prepare-llama"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    elapsed = time.monotonic() - start

    assert result.returncode != 0
    assert elapsed < 3
    assert _assert_lock_free(lock_path)


def test_detached_unload_child_does_not_hold_lock(tmp_path):
    lock_path = tmp_path / "gpu.lock"
    env = dict(
        os.environ,
        INFERENCE_GPU_LOCK=str(lock_path),
        LLAMA_UNLOAD_CMD="sleep 30 >/dev/null 2>&1 &",
        LLAMA_UNLOAD_TIMEOUT="1",
    )

    result = subprocess.run(
        [str(SCRIPT), "prepare-vllm"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=3,
    )
    time.sleep(0.3)

    assert result.returncode == 0, result.stdout + result.stderr
    assert _assert_lock_free(lock_path)


def test_stop_vllm_has_no_blank_line_after_opening_and_bounds_both_stop_calls():
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    opening = lines.index("stop_vllm() {")
    assert lines[opening + 1].strip() != ""
    body = "\n".join(lines[opening:])
    assert body.count('run_bounded "$VLLM_STOP_TIMEOUT" "$VLLM_STOP"') == 2