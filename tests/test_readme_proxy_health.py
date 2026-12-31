from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def test_endpoint_pattern_names_proxy_health_check():
    lines = [line for line in README.splitlines() if "/_proxy/health" in line]
    assert len(lines) == 1
    line = lines[0]
    assert "GET /_proxy/health" in line
    assert "/health" in line
    assert "/v1/models" in line
    assert "forwarded" in line
    assert "backend is down" in line


def test_endpoint_pattern_says_forwarded_reads_fail_while_backend_is_down():
    section = README.split("## Endpoint pattern", 1)[1].split("## ", 1)[0]
    assert "/_proxy/health" in section
    assert "while the backend is down" in section
