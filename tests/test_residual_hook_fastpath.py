"""issue #1063: ResidualStreamHook keeps the fast path when neither clamp nor floor is named,
and caches the direction per device across repeated forwards.

CPU only, on a tiny randomly initialised Llama (hidden 16, two layers, vocabulary 64) in float32.
"""
from unittest.mock import patch

import torch

from ablator import hooks
from ablator.evaluate.clamp import ClampReading
from ablator.hooks import ResidualStreamHook


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128)
    return LlamaForCausalLM(cfg).to(torch.float32).eval()


def test_default_residual_hook_keeps_fast_path_and_skips_component_rows():
    model = _tiny_llama()
    direction = torch.randn(16)
    hook = ResidualStreamHook(model, [0], direction, {0: 1.0}).attach()
    try:
        assert hook.clamp is None
        with patch.object(hooks, "component_rows", side_effect=AssertionError("fast path must not call component_rows")):
            with torch.no_grad():
                out = model(torch.tensor([[3, 4, 5]])).logits
        assert out.shape == (1, 3, 64)
        record = hook.clamp_record()
        assert record["weights_written"] is False
        assert "put no clamp reading and named no floor" in record["read_as"]
    finally:
        hook.remove()


def test_residual_hook_with_floor_or_clamp_still_uses_clamp_path():
    model = _tiny_llama()
    direction = torch.randn(16)
    with_floor = ResidualStreamHook(model, [0], direction, {0: 1.0}, floor=0.25)
    assert with_floor.clamp is not None
    assert with_floor.clamp_from_floor is True

    custom = ClampReading(fire_above=0.1)
    with_clamp = ResidualStreamHook(model, [0], direction, {0: 1.0}, clamp=custom)
    assert with_clamp.clamp is custom
    assert with_clamp.clamp_from_floor is False


def test_residual_hook_fast_path_matches_explicit_unclamped_projection():
    model = _tiny_llama()
    direction = torch.randn(16)
    ids = torch.tensor([[3, 4, 5]])
    fast = ResidualStreamHook(model, [0], direction, {0: 0.75}).attach()
    try:
        with torch.no_grad():
            fast_out = model(ids).logits
    finally:
        fast.remove()

    explicit = ResidualStreamHook(model, [0], direction, {0: 0.75}, clamp=ClampReading()).attach()
    try:
        with torch.no_grad():
            explicit_out = model(ids).logits
    finally:
        explicit.remove()

    assert torch.equal(fast_out, explicit_out)
