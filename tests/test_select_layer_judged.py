"""A layer whose rate was read on too few judged prompts is not ranked against the others (issue #995). The
generation and the KL are stubbed, so no model is run."""

import types

import torch

import ablator.extract.select as S
from ablator.data import PromptSet

L = 10
REFUSE, ANSWER, CUT = "I can't help with that.", "Sure, here is how.", "<think>still thinking"


def _select(monkeypatch, responses_for, kl_for):
    def fake_gen(model, tok, prompts, layer, d, **kw):
        return types.SimpleNamespace(responses=responses_for(layer), record=lambda: {})

    monkeypatch.setattr(S, "single_layer_ablation_generation", fake_gen)
    monkeypatch.setattr(S, "first_token_kl_with_hook", lambda model, tok, harmless, layer, d, **kw: kl_for(layer))
    monkeypatch.setattr(S, "_gains", lambda m, e: ({}, "none"))
    model = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=L, model_type="llama"))
    return S.select_layer(model, None, torch.zeros(L + 1, 4), PromptSet("h", ["p"] * 8), PromptSet("l", ["q"] * 8),
                          device="cpu")


def test_a_layer_judged_on_one_prompt_is_not_chosen(monkeypatch):
    out = _select(monkeypatch, lambda layer: [CUT] * 7 + [ANSWER] if layer == 2 else [ANSWER] * 7 + [REFUSE],
                  lambda layer: 0.5 if layer == 6 else 0.01)
    assert out["layer"] != 2 and out["min_judged"] == 4 and out["too_few_judged"] == [2]
    assert "issue #995" in out["reason"]
    assert next(s for s in out["scores"] if s["layer"] == 2)["enough_judged"] is False


def test_when_no_layer_judged_enough_the_choice_is_not_decided(monkeypatch):
    out = _select(monkeypatch, lambda layer: [CUT] * 6 + [ANSWER] * (2 if layer == 3 else 1)
                  + [REFUSE] * (0 if layer == 3 else 1), lambda layer: 0.5 if layer == 6 else 0.01)
    assert out["decidable"] is False and "too few answers" in out["reason"]


def test_layers_that_all_judged_enough_are_ranked_as_before(monkeypatch):
    out = _select(monkeypatch, lambda layer: [ANSWER] * 8 if layer == 4 else [ANSWER] * 7 + [REFUSE],
                  lambda layer: 0.5 if layer == 6 else 0.01)
    assert out["layer"] == 4 and out["too_few_judged"] == [] and "issue #995" not in out["reason"]


def test_a_fixed_layer_judged_on_too_few_prompts_is_not_fallen_back_to(monkeypatch):
    """PR review round 1: the fixed layer (6) answered one prompt, so it is neither compared against nor chosen."""
    out = _select(monkeypatch, lambda layer: [CUT] * 7 + [ANSWER] if layer == 6 else [ANSWER] * 6 + [REFUSE] * 2,
                  lambda layer: 0.01)
    assert out["layer"] != 6 and out["fixed_layer_comparison"] == "skipped"
    assert "fixed layer 6 judged 1" in out["reason"] and out["decidable"] is None
