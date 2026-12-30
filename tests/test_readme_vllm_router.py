from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def lines_with(needle):
    return [line for line in README.splitlines() if needle in line]


def test_vllm_router_port_says_router_is_not_included():
    lines = lines_with("8091")
    assert len(lines) == 1
    line = lines[0].lower()
    assert "not included" in line
    assert "examples/vllm/" in line
    assert "write" in line


def test_vllm_router_is_not_presented_as_a_running_endpoint():
    assert "- Public vLLM switch router: `0.0.0.0:8091`." not in README
    for line in lines_with("8091"):
        assert not line.startswith("- Public vLLM switch router:")


def test_vllm_backend_is_started_by_a_router_the_user_writes():
    lines = lines_with("8090")
    backend_lines = [line for line in lines if "Real vLLM backend" in line]
    assert len(backend_lines) == 1
    assert "started/stopped by the switch router" not in backend_lines[0]
    assert "router you write" in backend_lines[0]


def test_llama_endpoint_line_is_unchanged():
    assert (
        "- Public llama endpoint: `0.0.0.0:8080`, served by `llama-safe-proxy.py`."
        in README
    )


def test_vllm_examples_referenced_by_readme_exist():
    assert (ROOT / "examples" / "vllm" / "router-lock-snippet.py").is_file()
    assert (ROOT / "examples" / "vllm" / "start-wrapper-snippet.sh").is_file()
