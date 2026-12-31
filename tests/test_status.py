import os
import shutil
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "inference-coordinator.sh"


class HealthHandler(BaseHTTPRequestHandler):
    status_code = 200
    body = b"ok"

    def do_GET(self):
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(self.status_code)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, format, *args):
        pass


def start_health_server(body=b"ok", status_code=200):
    handler = type(
        "BoundHealthHandler",
        (HealthHandler,),
        {"body": body, "status_code": status_code},
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def closed_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_path(tmp_path, fake_nvidia_smi=False):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name in ("bash", "curl", "readlink"):
        shutil.copy2(shutil.which(name), bin_dir / name)
    if fake_nvidia_smi:
        fake = bin_dir / "nvidia-smi"
        fake.write_text(
            "#!/bin/sh\nprintf '0, 1, 2, 3\\n'\n", encoding="utf-8"
        )
        fake.chmod(0o755)
    return str(bin_dir)


def run_status(env):
    return subprocess.run(
        [str(SCRIPT), "status"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=10,
    )


def base_env(tmp_path, llama_url, vllm_url, fake_nvidia_smi=False):
    return dict(
        os.environ,
        PATH=make_path(tmp_path, fake_nvidia_smi=fake_nvidia_smi),
        LLAMA_BACKEND=llama_url,
        VLLM_BACKEND=vllm_url,
    )


def test_status_with_both_backends_down_exits_1_without_tool_errors(tmp_path):
    env = base_env(
        tmp_path,
        f"http://127.0.0.1:{closed_port()}",
        f"http://127.0.0.1:{closed_port()}",
    )

    result = run_status(env)

    assert result.returncode == 1
    assert "llama backend unreachable" in result.stdout.lower()
    assert "vllm backend unreachable" in result.stdout.lower()
    assert "nvidia-smi not found" in result.stdout
    assert result.stderr == ""
    assert "curl:" not in result.stdout + result.stderr
    assert "command not found" not in result.stdout + result.stderr


def test_status_with_both_backends_up_exits_0(tmp_path):
    llama, llama_thread = start_health_server(b"llama-ok")
    vllm, vllm_thread = start_health_server(b"vllm-ok")
    try:
        env = base_env(
            tmp_path,
            f"http://127.0.0.1:{llama.server_port}",
            f"http://127.0.0.1:{vllm.server_port}",
        )
        result = run_status(env)
    finally:
        llama.shutdown()
        llama.server_close()
        llama_thread.join(timeout=2)
        vllm.shutdown()
        vllm.server_close()
        vllm_thread.join(timeout=2)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "llama-ok" in result.stdout
    assert "vllm-ok" in result.stdout
    assert "unreachable" not in result.stdout.lower()
    assert "nvidia-smi not found" in result.stdout
    assert result.stderr == ""


def test_status_with_one_backend_down_exits_1_and_shows_the_other(tmp_path):
    vllm, vllm_thread = start_health_server(b"vllm-ok")
    try:
        env = base_env(
            tmp_path,
            f"http://127.0.0.1:{closed_port()}",
            f"http://127.0.0.1:{vllm.server_port}",
        )
        result = run_status(env)
    finally:
        vllm.shutdown()
        vllm.server_close()
        vllm_thread.join(timeout=2)

    assert result.returncode == 1
    assert "llama backend unreachable" in result.stdout.lower()
    assert "vllm backend unreachable" not in result.stdout.lower()
    assert "vllm-ok" in result.stdout
    assert result.stderr == ""


def test_status_treats_http_error_from_health_as_unreachable(tmp_path):
    llama, llama_thread = start_health_server(b"broken", status_code=500)
    vllm, vllm_thread = start_health_server(b"vllm-ok")
    try:
        env = base_env(
            tmp_path,
            f"http://127.0.0.1:{llama.server_port}",
            f"http://127.0.0.1:{vllm.server_port}",
        )
        result = run_status(env)
    finally:
        llama.shutdown()
        llama.server_close()
        llama_thread.join(timeout=2)
        vllm.shutdown()
        vllm.server_close()
        vllm_thread.join(timeout=2)

    assert result.returncode == 1
    assert "llama backend unreachable" in result.stdout.lower()
    assert "vllm-ok" in result.stdout
    assert result.stderr == ""


def test_status_runs_nvidia_smi_when_it_exists(tmp_path):
    llama, llama_thread = start_health_server(b"llama-ok")
    vllm, vllm_thread = start_health_server(b"vllm-ok")
    try:
        env = base_env(
            tmp_path,
            f"http://127.0.0.1:{llama.server_port}",
            f"http://127.0.0.1:{vllm.server_port}",
            fake_nvidia_smi=True,
        )
        result = run_status(env)
    finally:
        llama.shutdown()
        llama.server_close()
        llama_thread.join(timeout=2)
        vllm.shutdown()
        vllm.server_close()
        vllm_thread.join(timeout=2)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "0, 1, 2, 3" in result.stdout
    assert "nvidia-smi not found" not in result.stdout
