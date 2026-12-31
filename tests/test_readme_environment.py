import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COORD_VARS = {
    "LLAMA_BACKEND",
    "VLLM_BACKEND",
    "VLLM_STOP",
    "INFERENCE_GPU_LOCK",
    "INFERENCE_GPU_LOCK_TIMEOUT",
    "LLAMA_UNLOAD_CMD",
    "LLAMA_UNLOAD_TIMEOUT",
    "VLLM_STOP_TIMEOUT",
    "LLAMA_API_KEY_FILE",
    "LLAMA_API_KEY",
}

HELPER_VARS = {
    "INFERENCE_GPU_LOCK_RETRY_SECONDS",
    "LLAMA_PROXY_BACKEND",
    "PREPARE_LLAMA_TIMEOUT",
    "INFERENCE_COORDINATOR",
}


def section(text):
    start = text.index("## Required environment")
    end = text.index("\n## ", start + 1)
    return text[start:end]


def part(section_text, heading, next_heading=None):
    start = section_text.index(heading)
    end = (
        section_text.index(next_heading, start + 1)
        if next_heading
        else len(section_text)
    )
    return section_text[start:end]


def names_in(text):
    return set(re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", text))


def test_coordinator_list_matches_script():
    coord = part(section((ROOT / "README.md").read_text()), "For the coordinator:", "For the proxy")
    assert COORD_VARS <= names_in(coord)
    assert not (HELPER_VARS & names_in(coord))


def test_main_coordinator_block_does_not_export_llama_unload_cmd():
    text = (ROOT / "README.md").read_text()
    coord = part(section(text), "For the coordinator:", "For the proxy")
    main_block = re.search(r"```bash\n(.*?)```", coord, re.S).group(1)
    assert "export LLAMA_UNLOAD_CMD" not in main_block
    generic = part(section(text), "For generic/fake adapters", "For the proxy")
    assert "export LLAMA_UNLOAD_CMD='systemctl stop some-llama-service'" in generic


def test_proxy_and_vllm_helper_list_matches_readers():
    helpers = part(section((ROOT / "README.md").read_text()), "For the proxy")
    assert HELPER_VARS <= names_in(helpers)


def test_every_listed_name_is_read_by_some_file():
    text = section((ROOT / "README.md").read_text())
    readers = [
        (ROOT / "scripts" / "inference-coordinator.sh").read_text(),
        (ROOT / "proxies" / "llama-safe-proxy.py").read_text(),
        (ROOT / "examples" / "vllm" / "router-lock-snippet.py").read_text(),
        (ROOT / "examples" / "vllm" / "start-wrapper-snippet.sh").read_text(),
    ]
    for name in names_in(text):
        assert any(re.search(rf"\b{name}\b", reader) for reader in readers), name


def test_example_values_and_secret_advice_unchanged():
    text = section((ROOT / "README.md").read_text())
    assert "export LLAMA_BACKEND=http://127.0.0.1:8082" in text
    assert "export VLLM_BACKEND=http://127.0.0.1:8090" in text
    assert "export LLAMA_API_KEY_FILE=/run/secrets/llama-api-key" in text
    assert "export VLLM_STOP=/opt/vllm/stop.sh" in text
    assert "export INFERENCE_GPU_LOCK=/run/inference-gpu.lock" in text
    assert "export INFERENCE_GPU_LOCK_TIMEOUT=300" in text
    assert "export INFERENCE_GPU_LOCK_RETRY_SECONDS=0.1" in text
    assert "export LLAMA_UNLOAD_CMD='systemctl stop some-llama-service'" in text
    assert "a file is preferred" in text
    assert "Do not hard-code secrets" in text
