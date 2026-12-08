"""issue #494: a record with `targets: out+qkv` and no `alpha_in` reads as no edit on q/k/v on both sides: the
reconstruction writes nothing there, and the clamp hook reaches the output side only, so no q/k/v pre-hook can
project the inputs or take part in a conditional clamp's firing decision.

CPU only, on a tiny randomly initialised Qwen2 (hidden 32, two layers, vocabulary 64) in float32, so the clock, the
card and the size are the test's own.
"""
import copy

import torch

from ablator.cli import clamp_hook_targets, clamp_module_strengths
from ablator.edit.search import apply_final_edit
from ablator.edit.weights import find_edit_modules
from ablator.hooks import AblationHook


def test_the_hook_reads_a_missing_input_side_as_the_reconstruction_does():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    base = Qwen2ForCausalLM(cfg).to(torch.float32).eval()
    d = torch.randn(32)
    d = d / d.norm()
    kernel = torch.ones(2)
    mods = find_edit_modules(base, "shared", "out+qkv")
    edited = copy.deepcopy(base)
    apply_final_edit(edited, d, 1.0, 1.0, kernel, mods, input_alphas=None)

    names_by_kind = {"attn": mods.get("attn") or [], "mlp": mods.get("mlp") or [], "attn_in": mods.get("attn_in") or []}
    out, in_side = clamp_module_strengths(names_by_kind, kernel, 1.0, 1.0, None)
    targets = clamp_hook_targets("out+qkv", None)
    assert targets == "out" and not in_side

    hook = AblationHook(base, [0, 1], d, {0: 1.0, 1: 1.0}, targets=targets,
                        module_strengths=out, input_module_strengths=in_side).attach()
    assert not any(name.endswith(("q_proj", "k_proj", "v_proj")) for name in hook._modules), list(hook._modules)
    ids = torch.randint(0, 64, (1, 6))
    try:
        with torch.no_grad():
            gap = float((base(ids).logits - edited(ids).logits).abs().max())
    finally:
        hook.remove()
    assert gap < 1e-5, gap


def test_a_named_input_side_keeps_the_hook_on_both_sides():
    assert clamp_hook_targets("out+qkv", 0.0) == "out+qkv"
    assert clamp_hook_targets("out+qkv", 0.7) == "out+qkv"
    assert clamp_hook_targets(None, None) == "out" and clamp_hook_targets("out", None) == "out"
