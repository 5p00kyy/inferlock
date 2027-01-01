from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def test_readme_upstream_timeout_says_set_it_above_the_longest_answer():
    assert "LLAMA_PROXY_UPSTREAM_TIMEOUT=1800" in README
    assert "LLAMA_PROXY_UPSTREAM_CONNECT_TIMEOUT=10" in README
    assert "longer than the longest answer" in README
    assert "non-streaming request gets no byte until the whole answer is written" in README


def test_readme_makes_no_unsupported_claim_about_long_answers():
    assert "often takes more than 120 seconds" not in README
    assert "more than 120 seconds" not in README
