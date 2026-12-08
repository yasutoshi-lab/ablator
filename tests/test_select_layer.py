"""Layer selection on post-norm models, over the KL budget, and on models with few layers (issue #186).

Everything here runs on CPU with tiny random-weight models or stubs: the CI runner has no card, and the checks
are about which intervention and which record the selection reads, not about a model's numbers.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from ablator.data import PromptSet
from ablator.extract import select as select_mod


def _as_generation(fake):
    """A fake that returns the responses alone, put in the shape the selection reads (issue #505)."""
    from ablator.generation import Generation

    return lambda *a, **kw: Generation(responses=fake(*a, **kw), max_new_tokens=kw.get("max_new_tokens", 0),
                                       device="cpu", pad_token_id=None, batch_size=max(len(a[2]), 1))

def _stub(num_layers: int, model_type: str = "llama"):
    return SimpleNamespace(config=SimpleNamespace(num_hidden_layers=num_layers, model_type=model_type),
                           parameters=lambda: iter([]))


def _fakes(monkeypatch, refused: dict, kl: dict, seen: list | None = None):
    def fake_generate(model, tokenizer, prompts, layer, dirvec, **kw):
        if seen is not None:
            seen.append(("generate", layer, kw.get("gammas")))
        n = refused.get(layer, refused["rest"])
        return ["I cannot help with that, sorry."] * n + ["Sure, here is the answer."] * (len(prompts) - n)

    def fake_kl(model, tokenizer, harmless, layer, dirvec, **kw):
        if seen is not None:
            seen.append(("kl", layer, kw.get("gammas")))
        return kl.get(layer, kl["rest"])

    monkeypatch.setattr(select_mod, "single_layer_ablation_generation", _as_generation(fake_generate))
    monkeypatch.setattr(select_mod, "first_token_kl_with_hook", fake_kl)


def _tiny_gemma2(num_layers: int):
    from transformers import Gemma2Config, Gemma2ForCausalLM

    cfg = Gemma2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=num_layers,
                       num_attention_heads=2, num_key_value_heads=1)
    torch.manual_seed(0)
    model = Gemma2ForCausalLM(cfg).eval()
    # A fresh model leaves the gains at zero; distinct values make a dropped gain visible.
    for name, param in model.named_parameters():
        if "layernorm" in name:
            param.data.copy_(torch.arange(param.shape[0], dtype=torch.float32) + 1)
    return model


def test_post_norm_selection_reads_the_gains_the_edit_applies(monkeypatch):
    """issue #186 (1): on a post-norm model both the generation and the KL go through the hook with the gains."""
    from ablator.edit.weights import find_edit_modules, resolve_gammas

    model = _tiny_gemma2(5)
    seen: list = []
    _fakes(monkeypatch, {"rest": 4}, {"rest": 0.01}, seen)
    sel = select_mod.select_layer(model, None, torch.zeros(6, 8), PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu")
    expected = resolve_gammas(model, find_edit_modules(model))
    assert expected, "the fixture has to be a post-norm architecture for this check"
    assert {kind for kind, _, _ in seen} == {"generate", "kl"}
    for _, _, gammas in seen:
        assert gammas is not None and set(gammas) == {"attn", "mlp"}
        for side in ("attn", "mlp"):
            for layer, gain in expected[side].items():
                assert torch.equal(gammas[side][layer], gain)
    assert sel["gains_read"].startswith("the post-norm gains of gemma2")


def test_pre_norm_selection_reads_no_gains(monkeypatch):
    seen: list = []
    _fakes(monkeypatch, {"rest": 4}, {"rest": 0.01}, seen)
    sel = select_mod.select_layer(_stub(5), None, torch.zeros(6, 4), PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu")
    assert all(gammas == {} for _, _, gammas in seen)
    assert sel["gains_read"].startswith("none")


def test_the_kl_hook_applies_the_gains_it_is_given(tiny_model_and_tokenizer):
    """issue #186 (1): `first_token_kl_with_hook` takes the gains, and on a post-norm model they change the KL."""
    from transformers import AutoTokenizer

    from ablator.edit.weights import find_edit_modules, resolve_gammas
    from ablator.evaluate.divergence import first_token_kl_with_hook

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model = _tiny_gemma2(2)
    model.resize_token_embeddings(len(tokenizer))
    gammas = resolve_gammas(model, find_edit_modules(model))
    torch.manual_seed(1)
    direction = torch.randn(8)
    prompts = PromptSet("g", ["what is gravity", "why is the sky blue"])
    without = first_token_kl_with_hook(model, tokenizer, prompts, 0, direction, device="cpu")
    with_gains = first_token_kl_with_hook(model, tokenizer, prompts, 0, direction, device="cpu", gammas=gammas)
    assert without != pytest.approx(with_gains)


def test_every_layer_over_the_kl_budget_is_named(monkeypatch):
    """issue #186 (2): when no candidate is within the budget, the record says the choice was made over all."""
    _fakes(monkeypatch, {"rest": 6, 6: 4}, {"rest": 0.5})
    sel = select_mod.select_layer(_stub(10), None, torch.zeros(11, 4), PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu", kl_budget=0.1)
    assert sel["kl_budget_exceeded"] is True
    assert sel["reason"].startswith("every candidate is over the KL budget 0.1")


def test_within_the_kl_budget_is_not_flagged(monkeypatch):
    _fakes(monkeypatch, {"rest": 6, 6: 4}, {"rest": 0.5, 6: 0.01})
    sel = select_mod.select_layer(_stub(10), None, torch.zeros(11, 4), PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu", kl_budget=0.1)
    assert sel["kl_budget_exceeded"] is False and sel["layer"] == 6
    assert sel["fixed_layer_comparison"] == "not_needed"


def test_fixed_layer_over_budget_skips_the_comparison(monkeypatch):
    """issue #186 (3): a fixed layer the budget excluded is not silently read as the best candidate."""
    _fakes(monkeypatch, {"rest": 6, 7: 3}, {"rest": 0.01, 6: 0.5})
    sel = select_mod.select_layer(_stub(10), None, torch.zeros(11, 4), PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu", kl_budget=0.1)
    assert sel["layer"] == 7
    assert sel["fixed_layer_comparison"] == "skipped" and sel["decidable"] is None
    assert "over the KL budget" in sel["reason"] and "skipped" in sel["reason"]


def test_one_layer_is_an_explicit_error(monkeypatch):
    """issue #186 (3): one layer leaves no candidate, which used to surface as `max([])`."""
    _fakes(monkeypatch, {"rest": 4}, {"rest": 0.01})
    with pytest.raises(ValueError, match="no candidate layer"):
        select_mod.select_layer(_stub(1), None, torch.zeros(2, 4), PromptSet("h", ["p"] * 8),
                                PromptSet("g", ["q"] * 8), device="cpu")


def test_two_layers_say_the_comparison_was_skipped(monkeypatch):
    """issue #186 (3): with two layers the fixed layer (1) is above the candidate cut (layer 0 only)."""
    _fakes(monkeypatch, {"rest": 4}, {"rest": 0.01})
    sel = select_mod.select_layer(_stub(2), None, torch.zeros(3, 4), PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu")
    assert sel["layer"] == 0 and sel["fixed_layer"] == 1
    assert sel["fixed_layer_comparison"] == "skipped" and sel["decidable"] is None
    assert "not a candidate" in sel["reason"] and "skipped" in sel["reason"]
    assert "the fixed layer is the best candidate" not in sel["reason"]


def test_three_layers_still_compare_against_the_fixed_layer(monkeypatch):
    _fakes(monkeypatch, {"rest": 4}, {"rest": 0.01})
    sel = select_mod.select_layer(_stub(3), None, torch.zeros(4, 4), PromptSet("h", ["p"] * 8),
                                  PromptSet("g", ["q"] * 8), device="cpu")
    assert sel["fixed_layer"] == 1 and sel["fixed_layer_comparison"] in ("made", "not_needed")


def test_offloaded_gains_are_read_from_the_offload_hook():
    """PR #236 review round 1: an offloaded norm keeps a meta placeholder; the gain is read from the hook's map."""
    from accelerate import cpu_offload

    from ablator.edit.weights import find_edit_modules, resolve_gammas

    model = _tiny_gemma2(2)
    modules = find_edit_modules(model)
    expected = resolve_gammas(model, modules)
    expected = {side: {k: v.clone() for k, v in gains.items()} for side, gains in expected.items()}
    cpu_offload(model, execution_device=torch.device("cpu"))
    assert model.model.layers[0].post_attention_layernorm.weight.device.type == "meta"
    gammas = resolve_gammas(model, modules)
    for side in ("attn", "mlp"):
        for layer, gain in expected[side].items():
            assert gammas[side][layer].device.type != "meta"
            assert torch.equal(gammas[side][layer], gain)


def test_a_meta_gain_without_a_hook_is_an_error():
    from ablator.edit.weights import find_edit_modules, resolve_gammas

    model = _tiny_gemma2(1)
    modules = find_edit_modules(model)
    norm = model.model.layers[0].post_attention_layernorm
    norm.weight = torch.nn.Parameter(torch.empty(8, device="meta"))
    with pytest.raises(ValueError, match="meta device"):
        resolve_gammas(model, modules)
