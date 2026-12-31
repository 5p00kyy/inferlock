from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKLIST = ROOT / "docs" / "public-release-checklist.md"
PREPARE_FAILURE_TESTS = (
    "test_prepare_llama_reports_vllm_stop_script_failure_immediately",
    "test_gpu_request_lock_timeout_returns_503",
)


def _box(text, needle, ticked):
    for line in text.splitlines():
        if needle in line and line.startswith("- ["):
            return line.startswith("- [x]") == ticked
    return False


def test_checklist_ticks_name_title():
    text = CHECKLIST.read_text()
    assert _box(text, "Repository name and README title match", ticked=True)
    assert (ROOT / "README.md").read_text().splitlines()[0] == "# Inferlock"


def test_checklist_ticks_install_section():
    text = CHECKLIST.read_text()
    assert _box(text, "install section using `/opt/inferlock`", ticked=True)
    assert "/opt/inferlock" in (ROOT / "README.md").read_text()


def test_checklist_ticks_prepare_failure_tests_but_not_stream_cancellation():
    text = CHECKLIST.read_text()
    assert _box(text, "prepare-failure tests", ticked=True)
    assert _box(text, "stream-cancellation test", ticked=False)
    # The split must leave the cancellation test as the only open box
    # from the old combined line.
    assert text.count("stream-cancellation") == 1
    assert text.count("prepare-failure") == 1
    for name in PREPARE_FAILURE_TESTS:
        found = any(
            f"def {name}" in path.read_text()
            for path in (ROOT / "tests").glob("test_*.py")
            if path.name != "test_release_checklist.py"
        )
        assert found, name


def test_checklist_leaves_ci_and_shellcheck_unverified():
    text = CHECKLIST.read_text()
    assert _box(text, "CI is green on GitHub.", ticked=False)
    assert _box(text, "ShellCheck passes in CI.", ticked=False)
