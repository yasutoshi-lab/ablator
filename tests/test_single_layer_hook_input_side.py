"""issue #599: the single-layer KL and generation reach the input side when they are handed its gains, and refuse a
gain handed to a hook on the output side alone. A tiny Llama with random weights; nothing is downloaded."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator import hooks
from ablator.evaluate import divergence


def _model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    return LlamaForCausalLM(cfg).eval()


GAINS = {f"model.layers.0.self_attn.{k}_proj": torch.full((16,), 2.0) for k in "qkv"}


def test_a_gain_without_the_input_side_is_refused():
    with pytest.raises(ValueError, match="issue #599"):
        hooks.single_layer_input_side(0, "out", None, GAINS)


def test_an_unread_gain_without_the_input_side_is_refused():
    """A rebuild's gains with every module unread are an empty dict, but they still name the input side."""
    from ablator.edit.input_gain import RecordedGains

    with pytest.raises(ValueError, match="issue #599"):
        hooks.single_layer_input_side(0, "out", None, RecordedGains(unread={"model.layers.0.self_attn.q_proj": "x"}))


def test_an_input_strength_without_the_input_side_is_refused():
    with pytest.raises(ValueError, match="input-side strength"):
        hooks.single_layer_input_side(0, "out", 0.5, None)


def test_frozen_ega_with_the_input_side_is_refused():
    with pytest.raises(ValueError, match="frozen EGA"):
        hooks.single_layer_input_side(0, "out+qkv", 0.5, GAINS, frozen_ega=True)


@pytest.mark.parametrize("fn", ["kl", "generation"])
def test_the_hook_reaches_q_k_v_when_named(monkeypatch, fn):
    seen = {}
    real = hooks.AblationHook

    class Spy(real):
        def attach(self):
            out = super().attach()
            seen["modules"] = sorted(self._modules)
            seen["input_alphas"] = dict(self.input_alphas)
            return out

    monkeypatch.setattr(hooks, "AblationHook", Spy)
    model = _model()
    direction = torch.nn.functional.normalize(torch.randn(16), dim=-1)
    called = {}

    def stop(*a, **k):
        called["yes"] = True
        raise RuntimeError("stop after the hook was attached")

    if fn == "kl":
        monkeypatch.setattr(divergence, "_last_position_logits", lambda *a, **k: stop() if "modules" in seen
                            else torch.zeros(1, 64))
        monkeypatch.setattr(divergence, "_build_inputs", lambda *a, **k: None)
        prompt_set = type("P", (), {"prompts": ["a"]})()
        with pytest.raises(RuntimeError, match="stop"):
            divergence.first_token_kl_with_hook(model, None, prompt_set, 0, direction, input_gains=GAINS,
                                                targets="out+qkv", input_alpha=0.5)
    else:
        from ablator import generation
        monkeypatch.setattr(generation, "generate_responses", stop)
        monkeypatch.setattr(generation, "pad_id_for", lambda tok: 0)
        with pytest.raises(RuntimeError, match="stop"):
            hooks.single_layer_ablation_generation(model, None, ["a"], 0, direction, input_gains=GAINS,
                                                   targets="out+qkv", input_alpha=0.5)
    assert any(name.endswith("q_proj") for name in seen["modules"]), seen
    assert seen["input_alphas"] == {0: 0.5}


def test_the_input_side_needs_its_strength_named():
    with pytest.raises(ValueError, match="input_alpha"):
        hooks.single_layer_input_side(0, "out+qkv", None, GAINS)


def test_a_side_this_code_does_not_name_is_refused():
    with pytest.raises(ValueError, match="'qkv'"):
        hooks.single_layer_input_side(0, "qkv", None, None)
