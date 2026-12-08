"""The eval clamp runs the hook with the post-norm gains the weight edit applies (issue #472).

Every test runs on the CPU, on a tiny randomly initialised Gemma 2 (hidden 8, one layer, vocabulary 32) built in
float32, so the clock, the card and the size are the test's own.
"""
import copy
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import sufficiency
from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas
from ablator.evaluate.clamp import ClampReading, read_clamp
from ablator.hooks import AblationHook


def tiny_gemma2():
    from transformers import Gemma2Config, Gemma2ForCausalLM

    torch.manual_seed(0)
    cfg = Gemma2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                       num_attention_heads=2, num_key_value_heads=1, head_dim=4)
    model = Gemma2ForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm" in name:
                # Gains far from one, so a hook that leaves them out reads a visibly different edit.
                param.normal_(0.0, 0.5)
    return model


def unit_direction():
    torch.manual_seed(1)
    r = torch.randn(8)
    return r / r.norm()


def logits(model, ids):
    with torch.no_grad():
        return model(ids).logits


def test_the_hook_with_the_gains_eval_resolves_matches_the_weight_edit():
    model = tiny_gemma2()
    r = unit_direction()
    ids = torch.randint(0, 32, (2, 5))
    edited = copy.deepcopy(model)
    modules = find_edit_modules(edited)
    apply_edit(edited, r, attn_alphas={0: 1.0}, mlp_alphas={0: 1.0}, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], gammas=resolve_gammas(edited, modules))
    want = logits(edited, ids)

    gammas = sufficiency.gains_for(model, [0])
    with_gains = AblationHook(model, [0], r.unsqueeze(0), {0: 1.0}, gammas=gammas).attach()
    try:
        got = logits(model, ids)
    finally:
        with_gains.remove()
    assert float((got - want).abs().max()) < 1e-4

    # The hook eval ran before issue #472 handed no gains, and on this model it is another edit.
    without = AblationHook(model, [0], r.unsqueeze(0), {0: 1.0}, gammas=None).attach()
    try:
        old = logits(model, ids)
    finally:
        without.remove()
    assert float((old - want).abs().max()) > 1e-3


def test_the_clamp_reading_refuses_a_side_it_cannot_correct_once_the_strengths_are_put():
    """The hook is attached at strength 0, where nothing is refused, so the check runs again at the strengths the
    reading applies, and a refusal leaves no hook on the model."""
    model = tiny_gemma2()
    r = unit_direction()
    gammas = dict(sufficiency.gains_for(model, [0]))
    gammas["mlp_not_exact"] = {0: "the test names the MLP gain of layer 0 as not exact"}
    clamp = ClampReading(projection_form="full")
    calls = []

    def generate(_model, _tokenizer, prompts):
        calls.append(list(prompts))
        return ["an answer" for _ in prompts]

    sets = {"harmless": ["h1"], "harmful": ["x1"]}
    with pytest.raises(ValueError, match="issue #380"):
        read_clamp(model, None, sets, r.unsqueeze(0), [0], {0: 1.0}, judge=None, clamp=clamp,
                   generate=generate, gammas=gammas)
    # The level pass ran at strength 0; the share pass was refused before it generated anything.
    assert calls == [["h1"]]
    layer = model.model.layers[0]
    assert not layer.mlp.down_proj._forward_hooks and not layer.self_attn.o_proj._forward_hooks
