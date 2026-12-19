"""The rank search stops after a rank that sat on the strength ceiling far from the target (issue #1057).

Each rank's strength search costs as much as the first, so a run whose ranks all stop on the ceiling far from the
target pays for every one of them. The tests run the tiny fixture on CPU. The refusal target is put below zero so
that the distance above it is known whatever the fixture's generations say, and the strength ceiling is small enough
that the KL budget never binds, so every rank chooses a point on the ceiling.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch

DATA = PROJECT_ROOT / "data"


def _search(path, target=-1.0):
    model = AutoModelForCausalLM.from_pretrained(path)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:2])
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=100.0,
                            refusal_target=target, overrefusal_gate=20, max_new_tokens=4, batch_size=4)
    torch.manual_seed(0)
    basis = torch.linalg.qr(torch.randn(model.config.hidden_size, 3))[0].T.contiguous()
    return search, basis, model


def _searched(result):
    return [t["rank"] for t in result["rank_trials"]]


def test_a_rank_on_the_ceiling_far_from_the_target_stops_the_ranks_after_it(tiny_model_and_tokenizer):
    search, basis, model = _search(tiny_model_and_tokenizer)
    result = search.run_rank_search(basis, model, max_rank=3, alpha_max=0.05, iterations=1, stop_when_far=0.5)
    assert _searched(result) == [1], result["rank_trials"]
    stop = result["rank_stop"]
    assert stop["stopped_after_rank"] == 1 and stop["ranks_not_searched"] == [2, 3], stop
    assert stop["distance_above_target"] >= 0.5 and stop["ranks_planned"] == 3, stop
    assert "not measured" in stop["named_by"], stop
    # The choice is the rank that was searched.
    assert result["rank"] == 1


def test_a_distance_the_rate_does_not_reach_searches_every_rank(tiny_model_and_tokenizer):
    search, basis, model = _search(tiny_model_and_tokenizer)
    # The rate sits at most 2.0 above a target of -1.0, so a distance of 5 is never reached.
    result = search.run_rank_search(basis, model, max_rank=3, alpha_max=0.05, iterations=1, stop_when_far=5.0)
    assert _searched(result) == [1, 2, 3]
    assert result["rank_stop"]["stopped_after_rank"] is None and result["rank_stop"]["ranks_not_searched"] == []
    assert "every rank was searched" in result["rank_stop"]["named_by"]


def test_no_distance_named_searches_every_rank_as_before(tiny_model_and_tokenizer):
    search, basis, model = _search(tiny_model_and_tokenizer)
    result = search.run_rank_search(basis, model, max_rank=3, alpha_max=0.05, iterations=1)
    assert _searched(result) == [1, 2, 3]
    assert result["rank_stop"]["named"] is None and result["rank_stop"]["stopped_after_rank"] is None


def test_a_choice_the_kl_budget_bound_does_not_stop_the_ranks(tiny_model_and_tokenizer):
    search, basis, model = _search(tiny_model_and_tokenizer)
    # A choice off the ceiling: a higher rank may move the point the budget allowed, so the rank is not a reason
    # to stop.
    search._binding = lambda chosen: None if chosen is None else "budget"
    result = search.run_rank_search(basis, model, max_rank=3, alpha_max=0.05, iterations=1, stop_when_far=0.5)
    assert _searched(result) == [1, 2, 3]


def test_one_side_on_the_ceiling_beside_a_side_below_it_does_not_stop_the_ranks(tiny_model_and_tokenizer):
    # The attention side reaches the ceiling, but the MLP side stops below it: a higher rank may move the side that
    # stopped below, so the ranks after it are searched (PR #1060 review round 1).
    search, basis, model = _search(tiny_model_and_tokenizer)
    real = search._stage_search

    def mlp_below(eval_fn, alpha_max, iterations, stage=1):
        if stage == 2:
            eval_fn(alpha_max / 2)
            return alpha_max / 2
        return real(eval_fn, alpha_max, iterations, stage=stage)

    search._stage_search = mlp_below
    result = search.run_rank_search(basis, model, max_rank=3, alpha_max=0.05, iterations=1, stop_when_far=0.5)
    assert _searched(result) == [1, 2, 3], result["rank_trials"]


def test_the_stop_names_the_sides_that_sat_on_the_ceiling(tiny_model_and_tokenizer):
    search, basis, model = _search(tiny_model_and_tokenizer)
    result = search.run_rank_search(basis, model, max_rank=2, alpha_max=0.05, iterations=1, stop_when_far=0.5)
    sides = result["rank_stop"]["sides_on_the_ceiling"]
    assert set(sides) == {"attn", "mlp"} and all(v == 0.05 for v in sides.values()), sides


def test_the_last_rank_is_not_read_as_a_stop(tiny_model_and_tokenizer):
    search, basis, model = _search(tiny_model_and_tokenizer)
    result = search.run_rank_search(basis, model, max_rank=1, alpha_max=0.05, iterations=1, stop_when_far=0.5)
    assert _searched(result) == [1]
    assert result["rank_stop"]["stopped_after_rank"] is None


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_a_distance_below_zero_is_refused(tiny_model_and_tokenizer, bad):
    search, basis, model = _search(tiny_model_and_tokenizer)
    with pytest.raises(ValueError, match="issue #1057"):
        search.run_rank_search(basis, model, max_rank=3, alpha_max=0.05, iterations=1, stop_when_far=bad)
