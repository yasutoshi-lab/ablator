"""Every hooked module reads a generated token in the forward that put it (issue #471).

A decode step answers one position, so the shape cannot tell a prompt from a generated token. The module that named
the batch's prompt runs first in every forward; once it is called past the prompt, the modules after it in that
forward read the same generated token, so any of them whose component crosses the level decides. The model is a
two-layer Qwen2 of width 32 on the CPU, generating 4 tokens for 2 prompts of 5 tokens.
"""

from __future__ import annotations

import torch

from ablator.evaluate.clamp import ClampReading
from ablator.hooks import AblationHook


def _tiny_qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    return Qwen2ForCausalLM(cfg).eval()


def _generate(model, reading):
    hook = AblationHook(model, [0, 1], torch.randn(32), {0: 1.0, 1: 1.0}, clamp=reading)
    hook.attach()
    try:
        reading.reset("harmful", ["p1", "p2"])
        reading.open_batch(2)
        ids = torch.randint(1, 64, (2, 5))
        with torch.no_grad():
            model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=4, do_sample=False,
                           pad_token_id=0)
    finally:
        hook.remove()


def test_a_crossing_at_a_deeper_module_fires_the_item():
    """The shallowest o_proj answers a component of 0, and every other module crosses the level: the items fire,
    decided by a module past the one that named the prompt (issue #471)."""
    model = _tiny_qwen2()
    with torch.no_grad():
        model.model.layers[0].self_attn.o_proj.weight.zero_()
    reading = ClampReading(fire_above=1e-6)
    _generate(model, reading)
    for item in (0, 1):
        state = reading.state[item]
        assert state["fired"], state
        assert state["decided_by"] != "model.layers.0.self_attn.o_proj"
        # The generated tokens are read by every module, so none of their rows is left as one it cannot tell.
        assert state["cannot_tell_rows"] == 0
    assert reading.record()["items_fired"] == 2


def test_the_window_is_still_advanced_once_per_generated_token():
    """The window counts generated tokens, not module calls, so 3 decode forwards advance it 3 times (issue #471,
    the rule issue #152 review round 1 put)."""
    model = _tiny_qwen2()
    reading = ClampReading(fire_above=1e9, lookahead_tokens=10)
    _generate(model, reading)
    assert all(reading.state[item]["window_rows"] == 3 for item in (0, 1))
