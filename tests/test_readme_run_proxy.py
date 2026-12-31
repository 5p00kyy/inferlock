from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
UNIT = (ROOT / "examples" / "systemd" / "llama-safe-proxy.service").read_text(
    encoding="utf-8"
)
EXAMPLES = "\n".join(
    path.read_text(encoding="utf-8", errors="replace")
    for path in sorted((ROOT / "examples").rglob("*"))
    if path.is_file()
)


def section(name, next_name=None):
    start = README.index(f"## {name}")
    end = README.index(f"## {next_name}", start) if next_name else len(README)
    return README[start:end]


def test_run_the_proxy_comes_after_install():
    assert README.index("## Install") < README.index("## Run the proxy")
    assert README.index("## Run the proxy") < README.index("## Required environment")


def test_run_block_activates_venv_and_exports_proxy_env():
    run = section("Run the proxy", "Required environment")
    assert ". .venv/bin/activate" in run
    assert "export LLAMA_PROXY_BACKEND=" in run
    assert "export INFERENCE_GPU_LOCK=" in run
    assert "export INFERENCE_COORDINATOR=scripts/inference-coordinator.sh" in run
    assert "/opt/inferlock" not in run


def test_run_block_starts_uvicorn_from_the_venv():
    run = section("Run the proxy", "Required environment")
    assert (
        "python3 -m uvicorn proxies.llama-safe-proxy:app "
        "--host 0.0.0.0 --port 8080" in run
    )
    assert run.index(". .venv/bin/activate") < run.index("python3 -m uvicorn")


def test_testing_block_activates_venv_first_without_changing_commands():
    testing = section("Testing", "Status")
    lines = [line for line in testing.splitlines() if line.strip()]
    assert lines[1] == "```bash"
    assert lines[2] == ". .venv/bin/activate"
    assert "python3 -m pip install -r requirements-dev.txt" in testing
    assert "python3 -m pytest" in testing
    assert (
        "bash -n scripts/inference-coordinator.sh "
        "examples/vllm/start-wrapper-snippet.sh" in testing
    )


def test_install_commands_and_system_venv_location_are_unchanged():
    install = section("Install", "Run the proxy")
    assert "python3 -m venv .venv" in install
    assert ". .venv/bin/activate" in install
    assert "python3 -m pip install -r requirements.txt" in install
    assert "/opt/inferlock/.venv" in install


def test_proxy_unit_uses_venv_python_and_shipped_loopback_unit():
    assert (
        "ExecStart=/opt/inferlock/.venv/bin/python -m uvicorn "
        "proxies.llama-safe-proxy:app --host 0.0.0.0 --port 8080" in UNIT
    )
    assert "After=network.target llama-server-loopback.service" in UNIT
    assert "Wants=llama-server-loopback.service" in UNIT
    assert (ROOT / "examples" / "systemd" / "llama-server-loopback.service").is_file()


def test_examples_have_no_system_python_or_unshipped_service():
    assert "/usr/bin/python3" not in EXAMPLES
    assert "llama-server.service" not in EXAMPLES
