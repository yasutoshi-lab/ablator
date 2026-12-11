"""issue #600: attaching a hook on the input side resolves the module names alone, with no input-side
classification and no forward for its path check. A tiny Llama with random weights; nothing is downloaded."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator.edit import input_gain
from ablator.hooks import AblationHook


@pytest.mark.parametrize("targets", ["out", "out+qkv", "in"])
def test_attaching_a_hook_runs_no_classification_and_no_forward(monkeypatch, targets):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(cfg).eval()
    calls = {"classify": 0, "forward": 0}
    real = input_gain.classify_input_paths

    def counted(*a, **k):
        calls["classify"] += 1
        return real(*a, **k)

    monkeypatch.setattr(input_gain, "classify_input_paths", counted)
    model.register_forward_pre_hook(lambda *a: calls.__setitem__("forward", calls["forward"] + 1))
    direction = torch.nn.functional.normalize(torch.randn(16), dim=-1)
    hook = AblationHook(model, [0, 1], direction, {0: 0.5, 1: 0.5}, targets=targets,
                        input_alphas={0: 0.5, 1: 0.5}).attach()
    names = sorted(hook._modules)
    hook.remove()
    assert calls == {"classify": 0, "forward": 0}
    # The input side is still reached when the hook names it.
    assert any(name.endswith("q_proj") for name in names) == (targets != "out")


def test_the_edit_still_classifies_the_input_side():
    from ablator.edit.weights import find_edit_modules

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(cfg).eval()
    assert find_edit_modules(model, targets="out+qkv")["input_gain"]
    names_only = find_edit_modules(model, targets="out+qkv", classify_input=False)
    assert names_only["input_gain"] is None and "issue #600" in names_only["input_gain_named_by"]
