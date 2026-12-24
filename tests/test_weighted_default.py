"""Issue #1347: the edit reads the weighted score as its default rule when nothing names a rule."""
from __future__ import annotations

import argparse

import pytest
import torch

from ablator import cli
from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit.search import StrengthSearch


def _search(tiny_model_and_tokenizer, **kwargs):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = PromptSet("p", ["a", "b"])
    return StrengthSearch(
        model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=prompts, harmless=prompts, benign=prompts, kl_budget=0.3, refusal_target=0.05,
        overrefusal_gate=10, max_new_tokens=4, batch_size=2, response_quality=False, **kwargs)


def _args(**kw) -> argparse.Namespace:
    base = {"energy_budget": None, "no_response_quality": False, "trial_generation_server": None,
            "base_reading": "resident", "disclaimer_split": False, "taxonomy_split": False}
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
    ({"no_response_quality": True}, (True, "--no-response-quality")),
    ({"trial_generation_server": "http://x"}, (True, "trial server")),
    ({"base_reading": "precomputed", "taxonomy_split": True}, (True, "precomputed")),
    ({"base_reading": "precomputed"}, (True, None)),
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
