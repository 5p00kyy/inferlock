from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def test_readme_says_what_status_prints_and_when_it_fails():
    section = README.split("## Coordinator commands", 1)[1].split(
        "\n## ", 1
    )[0].lower()
    assert "status" in section
    assert "unreachable" in section
    assert "nvidia-smi not found" in section
    assert "exits 1" in section


def test_readme_status_does_not_claim_exit_0_when_a_backend_is_down():
    section = README.split("## Coordinator commands", 1)[1].split(
        "\n## ", 1
    )[0].lower()
    assert "exits 0" not in section or "when both" in section
