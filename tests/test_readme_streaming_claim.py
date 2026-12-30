from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
SNIPPET = (ROOT / "examples" / "vllm" / "router-lock-snippet.py").read_text(
    encoding="utf-8"
)

RULE_SENTENCE = (
    "Streaming responses are the easy place to get this wrong. "
    "The proxy/router must not release the GPU lock when it returns a "
    "`StreamingResponse`; it must release the lock only after the upstream "
    "stream is closed or cancelled."
)

EXPECTED_SENTENCE = (
    "Only the llama.cpp proxy example follows that rule today. "
    "The vLLM snippet shows acquiring and releasing the lock only; "
    "whoever adapts it must call finish_vllm_request once the upstream "
    "response or stream has closed or been cancelled, after every "
    "before_vllm_request that returns the lock, and never after one "
    "that raises, because that path has already released it."
)


def test_readme_does_not_claim_both_examples_follow_streaming_rule():
    assert "Both included examples follow that rule." not in README
    assert "Both included examples" not in README


def test_readme_states_only_llama_cpp_proxy_follows_rule_today():
    assert EXPECTED_SENTENCE in README


def test_readme_rule_sentence_above_claim_is_unchanged():
    assert RULE_SENTENCE in README


def test_vllm_snippet_finish_only_releases_lock_without_stream_handling():
    finish = SNIPPET.split("async def finish_vllm_request", 1)[1]
    assert "release_gpu_lock(gpu_lock)" in finish
    assert "stream" not in finish.lower()
    assert "closed" not in finish.lower()
    assert "cancelled" not in finish.lower()
