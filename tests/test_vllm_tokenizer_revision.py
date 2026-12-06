"""Issue #398: lm-eval's vLLM backend reads the tokenizer at the same commit as the weights."""

from ablator import backend


def test_the_vllm_model_args_pin_the_tokenizer_with_the_weights():
    args = backend.model_args_for({"tensor_parallel_size": 1}, "org/model", revision="abc123")
    parts = args.split(",")
    assert "revision=abc123" in parts and "tokenizer_revision=abc123" in parts
    # A run that pinned nothing names neither.
    unpinned = backend.model_args_for({}, "org/model").split(",")
    assert not any(part.startswith(("revision=", "tokenizer_revision=")) for part in unpinned)
