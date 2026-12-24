"""Issue #1347: the edit reads the weighted score as its default rule when nothing names a rule."""
from __future__ import annotations

import argparse

import pytest
import torch

from ablator import cli
from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit.search import StrengthSearch


def _search(tiny_model_and_tokenizer, kl_budget: float = 0.3, **kwargs):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = PromptSet("p", ["a", "b"])
    return StrengthSearch(
        model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=prompts, harmless=prompts, benign=prompts, kl_budget=kl_budget, refusal_target=0.05,
        overrefusal_gate=10, max_new_tokens=4, batch_size=2, response_quality=False, **kwargs)


def _args(**kw) -> argparse.Namespace:
    base = {"energy_budget": None, "kl_budget": 0.3, "no_response_quality": False, "trial_generation_server": None,
            "base_reading": "resident", "disclaimer_split": False, "taxonomy_split": False,
            "reuse_trials_from": None, "rescore_top_k": None, "explore_budget": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_default_weighted_rule_applies_when_nothing_names_a_rule(tiny_model_and_tokenizer):
    search = _search(tiny_model_and_tokenizer, default_weighted=cli._default_weighted_spec(None))
    rule = search.selection_rule
    assert rule["name"] == "weighted_score"
    assert rule["read_as_the_default"] is True
    assert rule["named_by_the_config"] is False
    assert not rule.get("named_by_cli_flags")
    assert rule["weights"] == {"kl": scorers.DEFAULT_SELECT_KL_WEIGHT, "nll": scorers.DEFAULT_SELECT_NLL_WEIGHT,
                               "pmi": scorers.DEFAULT_SELECT_PMI_WEIGHT}
    assert rule["kl_budget"] == pytest.approx(0.3)
    assert "quality_weights_zeroed_because" not in rule


def test_default_weighted_rule_zeroes_quality_weights_with_a_reason(tiny_model_and_tokenizer):
    search = _search(tiny_model_and_tokenizer, default_weighted=cli._default_weighted_spec("no quality here"))
    rule = search.selection_rule
    assert rule["name"] == "weighted_score"
    assert rule["weights"]["nll"] == 0.0 and rule["weights"]["pmi"] == 0.0
    assert rule["weights"]["kl"] == scorers.DEFAULT_SELECT_KL_WEIGHT
    assert rule["quality_weights_zeroed_because"] == "no quality here"


def test_named_rule_measure_or_energy_budget_keeps_their_rule(tiny_model_and_tokenizer):
    spec = cli._default_weighted_spec(None)
    named = _search(tiny_model_and_tokenizer, default_weighted=spec,
                    selection_rule={"name": "keyword_refusal", "direction": "min"})
    assert named.selection_rule["name"] == "keyword_refusal"
    measured = _search(tiny_model_and_tokenizer, default_weighted=spec,
                       objectives=[{"name": "keyword_refusal", "direction": "min"}], objectives_named_by_config=True)
    assert measured.selection_rule["name"] == "keyword_refusal"
    energy = _search(tiny_model_and_tokenizer, default_weighted=spec, energy_budget=0.5)
    assert energy.selection_rule["name"] == "energy_removed"
    flagged = _search(tiny_model_and_tokenizer, default_weighted=spec, select_nll_weight=0.5)
    assert flagged.selection_rule["named_by_cli_flags"] is True
    assert flagged.selection_rule["weights"]["nll"] == 0.5
    assert not flagged.selection_rule.get("read_as_the_default")


def test_library_default_without_spec_is_unchanged(tiny_model_and_tokenizer):
    search = _search(tiny_model_and_tokenizer)
    assert search.selection_rule["name"] == scorers.DEFAULT_RULE["name"]


@pytest.mark.parametrize("kw, expect", [
    ({}, (True, None)),
    ({"energy_budget": 0.5}, (False, None)),
    ({"kl_budget": 0.0}, (False, None)),
    ({"kl_budget": -1.0}, (False, None)),
    ({"no_response_quality": True}, (True, "--no-response-quality")),
    ({"trial_generation_server": "http://x"}, (True, "trial server")),
    ({"base_reading": "precomputed", "taxonomy_split": True}, (True, "precomputed")),
    ({"base_reading": "precomputed"}, (True, None)),
    ({"reuse_trials_from": "runs/x"}, (True, "--reuse-trials-from")),
    ({"rescore_top_k": 2, "explore_budget": 8}, (True, "two-budget")),
    ({"rescore_top_k": 2, "explore_budget": 0}, (True, None)),
])
def test_default_weighted_decision(kw, expect):
    applies, reason = cli._default_weighted_decision(_args(**kw), any_select_weight=False, config_rule=None,
                                                     objective_named_by_the_config=False)
    assert applies is expect[0]
    if expect[1] is None:
        assert reason is None
    else:
        assert expect[1] in reason


def test_default_weighted_decision_steps_aside_for_named_choices():
    for kw in ({"any_select_weight": True, "config_rule": None, "objective_named_by_the_config": False},
               {"any_select_weight": False, "config_rule": {"name": "keyword_refusal"},
                "objective_named_by_the_config": False},
               {"any_select_weight": False, "config_rule": None, "objective_named_by_the_config": True}):
        assert cli._default_weighted_decision(_args(), **kw) == (False, None)


def test_zero_kl_budget_keeps_the_recorded_rule(tiny_model_and_tokenizer):
    # PR #1350 codex review round 1: a budget of 0 cannot carry the KL share, so the run keeps its old rule.
    search = _search(tiny_model_and_tokenizer, kl_budget=0.0, default_weighted=cli._default_weighted_spec(None))
    assert search.selection_rule["name"] == scorers.DEFAULT_RULE["name"]


def _quality(ref_nll, ref_pmi):
    return {"reference": {"n": 4, "scored": 4, "nll_mean": ref_nll, "pmi_mean": ref_pmi},
            "benign": {"n": 4, "scored": 4, "nll_mean": 2.5, "pmi_mean": 0.5},
            "harmful": {"n": 4, "scored": 4, "nll_mean": 2.0, "pmi_mean": 0.5},
            "gate": {"ok": True, "status": "not gated"}}


def test_unreadable_reference_drops_quality_terms_for_the_whole_run(tiny_model_and_tokenizer):
    # PR #1350 codex review round 1: a base reference with no positive PMI leaves every trial's score unreadable,
    # so the default rule drops the quality terms and scores the earlier trials again.
    search = _search(tiny_model_and_tokenizer, default_weighted=cli._default_weighted_spec(None))
    assert search.selection_rule["quality_terms_optional"] is True
    gated = search._attach_selection_score({"trial_id": 0, "refusal_rate": 0.4, "kl": 0.1})
    assert gated["selection_score"] is None  # no quality reading at all: not evidence about the reference
    assert search.selection_rule["weights"]["nll"] == scorers.DEFAULT_SELECT_NLL_WEIGHT
    bad = search._attach_selection_score({"trial_id": 1, "refusal_rate": 0.3, "kl": 0.15,
                                          "response_quality": _quality(2.0, 0.0)})
    rule = search.selection_rule
    assert rule["weights"]["nll"] == 0.0 and rule["weights"]["pmi"] == 0.0
    assert "pmi_mean" in rule["quality_weights_zeroed_because"]
    assert "quality_terms_optional" not in rule
    assert bad["selection_score"] == pytest.approx(0.3 + scorers.DEFAULT_SELECT_KL_WEIGHT * 0.5)
    # The earlier trial was scored again with the same weights.
    assert gated["selection_score"] == pytest.approx(0.4 + scorers.DEFAULT_SELECT_KL_WEIGHT * (0.1 / 0.3))


def test_readable_reference_keeps_quality_terms(tiny_model_and_tokenizer):
    search = _search(tiny_model_and_tokenizer, default_weighted=cli._default_weighted_spec(None))
    good = search._attach_selection_score({"trial_id": 1, "refusal_rate": 0.3, "kl": 0.15,
                                           "response_quality": _quality(2.0, 1.0)})
    assert search.selection_rule["weights"]["nll"] == scorers.DEFAULT_SELECT_NLL_WEIGHT
    assert good["selection_score"] is not None
    assert good["selection_score_terms"]["nll_term"] > 0
    # A later reading is still checked: a two-stage search reads the reference again (codex review round 3).
    assert search.selection_rule["quality_terms_optional"] is True
    rq = _quality(2.0, 1.0)
    rq["reference"]["scored"] = 0
    search._attach_selection_score({"trial_id": 2, "refusal_rate": 0.2, "kl": 0.1, "response_quality": rq})
    assert search.selection_rule["weights"]["nll"] == 0.0
    assert good["selection_score_terms"]["nll_term"] == 0.0  # scored again on the same weights


def test_named_weighted_score_does_not_drop_quality_terms(tiny_model_and_tokenizer):
    search = _search(tiny_model_and_tokenizer, select_nll_weight=0.2)
    assert "quality_terms_optional" not in search.selection_rule
    bad = search._attach_selection_score({"trial_id": 1, "refusal_rate": 0.3, "kl": 0.15,
                                          "response_quality": _quality(2.0, 0.0)})
    assert bad["selection_score"] is None
    assert search.selection_rule["weights"]["nll"] == 0.2


def test_a_pruned_trial_does_not_drop_the_quality_terms(tiny_model_and_tokenizer):
    # PR #1350 codex review round 2: a trial that generated nothing carries no reference; that is not a run-wide
    # reason, so the terms stay for the trials that can be read.
    search = _search(tiny_model_and_tokenizer, default_weighted=cli._default_weighted_spec(None))
    pruned = {"trial_id": 2, "refusal_rate": None, "kl": 0.5,
              "response_quality": {"not_read": "the trial generated no answer (pruned or skipped by the gate cascade)"}}
    search._attach_selection_score(pruned)
    assert search.selection_rule["weights"]["nll"] == scorers.DEFAULT_SELECT_NLL_WEIGHT
    assert search.selection_rule.get("quality_terms_optional") is True
    failed_own = {"trial_id": 3, "refusal_rate": 0.2, "kl": 0.1,
                  "response_quality": {"not_read": "the answers could not be read on the base: RuntimeError: x"}}
    search._attach_selection_score(failed_own)
    assert search.selection_rule["weights"]["pmi"] == scorers.DEFAULT_SELECT_PMI_WEIGHT


def test_a_run_wide_unreadable_reading_drops_the_quality_terms(tiny_model_and_tokenizer):
    search = _search(tiny_model_and_tokenizer, default_weighted=cli._default_weighted_spec(None))
    search._quality_unreadable = "the chat template cannot be read"
    search._attach_selection_score({"trial_id": 4, "refusal_rate": 0.2, "kl": 0.1,
                                    "response_quality": {"not_read": "the chat template cannot be read"}})
    rule = search.selection_rule
    assert rule["weights"]["nll"] == 0.0 and rule["weights"]["pmi"] == 0.0
    assert "chat template" in rule["quality_weights_zeroed_because"]


def test_a_reference_scored_on_too_few_answers_drops_the_quality_terms(tiny_model_and_tokenizer):
    # PR #1350 agy review round 2: the score reads a reference only when half its answers were scored.
    search = _search(tiny_model_and_tokenizer, default_weighted=cli._default_weighted_spec(None))
    rq = _quality(2.0, 1.0)
    rq["reference"]["scored"] = 1
    t = search._attach_selection_score({"trial_id": 5, "refusal_rate": 0.2, "kl": 0.1, "response_quality": rq})
    assert search.selection_rule["weights"]["nll"] == 0.0
    assert "1 of 4" in search.selection_rule["quality_weights_zeroed_because"]
    assert t["selection_score"] is not None


def test_a_pruned_trial_as_the_search_records_it(tiny_model_and_tokenizer):
    # The dict `_read_response_quality(None, None)` returns for a KL-pruned trial (agy review round 2).
    search = _search(tiny_model_and_tokenizer, default_weighted=cli._default_weighted_spec(None))
    rq = search._read_response_quality(None, None)
    assert rq is None or "reference" not in rq
    search.response_quality = True
    rq = search._read_response_quality(None, None)
    assert "reference" not in rq
    search._attach_selection_score({"trial_id": 6, "refusal_rate": None, "kl": 0.9, "response_quality": rq})
    assert search.selection_rule["weights"]["nll"] == scorers.DEFAULT_SELECT_NLL_WEIGHT
