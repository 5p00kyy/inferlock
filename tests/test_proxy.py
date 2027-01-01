import asyncio
import fcntl
import importlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from httpx import ASGITransport, AsyncByteStream, MockTransport, Response
from starlette.requests import Request
from starlette.responses import StreamingResponse

proxy_module = importlib.import_module("proxies.llama-safe-proxy")


class SlowStream(AsyncByteStream):
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __aiter__(self):
        self.started.set()
        yield b"data: first\n\n"
        await self.release.wait()
        yield b"data: second\n\n"


def assert_lock_available(path):
    f = open(path, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def assert_lock_held(path):
    f = open(path, "w")
    try:
        with pytest.raises(BlockingIOError):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        f.close()


@pytest.fixture(autouse=True)
def proxy_env(monkeypatch, tmp_path):
    lock_path = tmp_path / "gpu.lock"
    lock_path.write_text("")
    monkeypatch.setattr(proxy_module, "LOCK_PATH", str(lock_path))
    monkeypatch.setattr(proxy_module, "BACKEND", "http://backend")
    monkeypatch.setattr(proxy_module, "prepare_llama", lambda: None)
    yield lock_path


@pytest.mark.asyncio
async def test_non_streaming_gpu_request_releases_lock(proxy_env):
    def handler(request):
        assert request.url == "http://backend/v1/chat/completions"
        return Response(200, json={"ok": True})

    await proxy_module.client.aclose()
    proxy_module.client = httpx.AsyncClient(transport=MockTransport(handler), timeout=None)

    async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app), base_url="http://proxy") as client:
        response = await client.post("/v1/chat/completions", json={"model": "demo"})

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert_lock_available(proxy_env)


@pytest.mark.asyncio
async def test_streaming_gpu_request_holds_lock_until_stream_closes(proxy_env):
    stream = SlowStream()
    body = json.dumps({"model": "demo", "stream": True}).encode()

    def handler(request):
        assert json.loads(request.content)["stream"] is True
        return Response(200, stream=stream, headers={"content-type": "text/event-stream"})

    await proxy_module.client.aclose()
    proxy_module.client = httpx.AsyncClient(transport=MockTransport(handler), timeout=None)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
        "server": ("proxy", 80),
        "scheme": "http",
        "client": ("testclient", 50000),
    }

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    response = await proxy_module.proxy(Request(scope, receive), "v1/chat/completions")
    assert isinstance(response, StreamingResponse)

    iterator = response.body_iterator.__aiter__()
    first = await anext(iterator)
    await asyncio.wait_for(stream.started.wait(), timeout=1)
    assert b"data: first" in first
    assert_lock_held(proxy_env)

    stream.release.set()
    rest = b"".join([chunk async for chunk in iterator])

    assert b"data: second" in rest
    assert_lock_available(proxy_env)


def test_safe_reads_do_not_need_gpu():
    assert proxy_module.needs_gpu("GET", "v1/models") is False
    assert proxy_module.needs_gpu("GET", "api/v1/models") is False
    assert proxy_module.needs_gpu("GET", "health") is False
    assert proxy_module.needs_gpu("POST", "v1/chat/completions") is True
    assert proxy_module.body_requests_stream(b'{"stream": true}') is True



def backend_down_handler(request):
    raise httpx.ConnectError("connection refused", request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["health", "v1/models"])
async def test_forwarded_read_with_backend_down_returns_502(proxy_env, path):
    await proxy_module.client.aclose()
    proxy_module.client = httpx.AsyncClient(transport=MockTransport(backend_down_handler), timeout=None)

    async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app, raise_app_exceptions=False), base_url="http://proxy") as client:
        response = await client.get(f"/{path}")

    assert response.status_code == 502
    assert "Upstream" in response.text
class HangingBackend(BaseHTTPRequestHandler):
    def do_POST(self):
        time.sleep(30)
        try:
            self.send_response(200)
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


def start_hanging_backend():
    server = ThreadingHTTPServer(("127.0.0.1", 0), HangingBackend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def use_hanging_backend(monkeypatch, proxy_env):
    server, thread = start_hanging_backend()
    monkeypatch.setattr(proxy_module, "BACKEND", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(proxy_module, "UPSTREAM_TIMEOUT", 0.2)
    monkeypatch.setattr(proxy_module, "UPSTREAM_CONNECT_TIMEOUT", 0.2)
    proxy_module.client = httpx.AsyncClient(timeout=proxy_module.upstream_timeout())
    return server, thread


@pytest.mark.asyncio
async def test_hanging_upstream_returns_502_and_frees_lock(proxy_env, monkeypatch):
    server, thread = use_hanging_backend(monkeypatch, proxy_env)
    try:
        start = time.monotonic()
        async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app), base_url="http://proxy") as client:
            response = await client.post("/v1/chat/completions", json={"model": "demo"})
        elapsed = time.monotonic() - start
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert response.status_code == 502
    assert elapsed < 3
    assert_lock_available(proxy_env)


@pytest.mark.asyncio
async def test_proxy_health_stays_up_with_backend_down(proxy_env):
    await proxy_module.client.aclose()
    proxy_module.client = httpx.AsyncClient(transport=MockTransport(backend_down_handler), timeout=None)

    async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app, raise_app_exceptions=False), base_url="http://proxy") as client:
        response = await client.get("/_proxy/health")

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_non_streaming_gpu_request_with_backend_down_returns_502_and_releases_lock(proxy_env):
    await proxy_module.client.aclose()
    proxy_module.client = httpx.AsyncClient(transport=MockTransport(backend_down_handler), timeout=None)

    async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app, raise_app_exceptions=False), base_url="http://proxy") as client:
        response = await client.post("/v1/chat/completions", json={"model": "demo"})

    assert response.status_code == 502
    assert "Upstream" in response.text


@pytest.mark.asyncio
async def test_hanging_stream_returns_502_and_frees_lock(proxy_env, monkeypatch):
    server, thread = use_hanging_backend(monkeypatch, proxy_env)
    try:
        start = time.monotonic()
        async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app), base_url="http://proxy") as client:
            response = await client.post("/v1/chat/completions", json={"model": "demo", "stream": True})
        elapsed = time.monotonic() - start
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert response.status_code == 502
    assert elapsed < 3
    assert_lock_available(proxy_env)


@pytest.mark.asyncio
async def test_gpu_request_lock_timeout_returns_503(proxy_env, monkeypatch):
    holder = open(proxy_env, "w")
    fcntl.flock(holder, fcntl.LOCK_EX)
    monkeypatch.setattr(proxy_module, "LOCK_TIMEOUT", 0.05)
    monkeypatch.setattr(proxy_module, "LOCK_RETRY_SECONDS", 0.01)

    try:
        async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app), base_url="http://proxy") as client:
            response = await client.post("/v1/chat/completions", json={"model": "demo"})
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        holder.close()

    assert response.status_code == 503
    assert "timed out waiting for GPU lock" in response.text
    assert_lock_available(proxy_env)


class SlowAnswerBackend(BaseHTTPRequestHandler):
    def do_POST(self):
        time.sleep(2)
        try:
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


@pytest.mark.asyncio
async def test_slow_answer_longer_than_connect_limit_still_comes_through(proxy_env, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), SlowAnswerBackend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(proxy_module, "BACKEND", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(proxy_module, "UPSTREAM_CONNECT_TIMEOUT", 0.5)
    monkeypatch.setattr(proxy_module, "UPSTREAM_TIMEOUT", 10)
    proxy_module.client = httpx.AsyncClient(timeout=proxy_module.upstream_timeout())
    try:
        async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app), base_url="http://proxy") as client:
            response = await client.post("/v1/chat/completions", json={"model": "demo"})
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert_lock_available(proxy_env)


def test_default_upstream_timeouts_are_connect_10_and_read_1800(monkeypatch):
    monkeypatch.delenv("LLAMA_PROXY_UPSTREAM_TIMEOUT", raising=False)
    monkeypatch.delenv("LLAMA_PROXY_UPSTREAM_CONNECT_TIMEOUT", raising=False)
    importlib.reload(proxy_module)
    try:
        assert proxy_module.UPSTREAM_CONNECT_TIMEOUT == 10
        assert proxy_module.UPSTREAM_TIMEOUT == 1800
        timeout = proxy_module.upstream_timeout()
        assert timeout.connect == 10
        assert timeout.read == 1800
    finally:
        importlib.reload(proxy_module)


def read_timeout_handler(request):
    raise httpx.ReadTimeout("", request=request)


@pytest.mark.asyncio
async def test_read_timeout_with_empty_str_returns_502_naming_the_exception(proxy_env):
    await proxy_module.client.aclose()
    proxy_module.client = httpx.AsyncClient(transport=MockTransport(read_timeout_handler), timeout=None)

    async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app, raise_app_exceptions=False), base_url="http://proxy") as client:
        response = await client.post("/v1/chat/completions", json={"model": "demo"})

    assert response.status_code == 502
    assert "ReadTimeout" in response.text
    assert_lock_available(proxy_env)


@pytest.mark.asyncio
async def test_streaming_read_timeout_with_empty_str_returns_502_naming_the_exception(proxy_env):
    await proxy_module.client.aclose()
    proxy_module.client = httpx.AsyncClient(transport=MockTransport(read_timeout_handler), timeout=None)

    async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app, raise_app_exceptions=False), base_url="http://proxy") as client:
        response = await client.post("/v1/chat/completions", json={"model": "demo", "stream": True})

    assert response.status_code == 502
    assert "ReadTimeout" in response.text
    assert_lock_available(proxy_env)


@pytest.mark.asyncio
async def test_upstream_error_with_message_still_shows_the_message(proxy_env):
    await proxy_module.client.aclose()
    proxy_module.client = httpx.AsyncClient(transport=MockTransport(backend_down_handler), timeout=None)

    async with httpx.AsyncClient(transport=ASGITransport(app=proxy_module.app, raise_app_exceptions=False), base_url="http://proxy") as client:
        response = await client.post("/v1/chat/completions", json={"model": "demo"})

    assert response.status_code == 502
    assert "connection refused" in response.text
    assert_lock_available(proxy_env)
