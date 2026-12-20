"""A trial's harmful and benign generations read in one call, at the trial batch (issue #1056).

With offloaded weights, each generated token streams the offloaded weights to the card again, so a trial's time is
set by how many generation calls and batches it runs rather than by how many prompts sit in a batch. The trial batch
reads both sets in one call. These tests run the tiny fixture on CPU, so they check what is read and recorded, not
how fast it is.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import ablator.evaluate.overrefusal as overrefusal
import ablator.generation as generation
from ablator.cli import _trial_batch_value
from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.evaluate.overrefusal import overrefusal_rate_full
from ablator.extract.direction import difference_of_means
from ablator.extract.residuals import collect_hidden_states

DATA = PROJECT_ROOT / "data"


def _sets():
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    return harmful, harmless, benign


def _search(path, *, batch_size=1, trial_batch=None):
    model = AutoModelForCausalLM.from_pretrained(path)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=sets[0], harmless=sets[1], benign=sets[2], kl_budget=1.0,
                            overrefusal_gate=20, max_new_tokens=6, batch_size=batch_size, trial_batch=trial_batch)
    search._rank_in_use = 1
    search.direction = direction
    search._read_fused_names()
    search.base_model = model
    return search


def _count_calls(monkeypatch):
    calls: list[tuple[int, int]] = []
    real = generation.generate_responses

    def counting(model, tokenizer, prompts, **kw):
        calls.append((len(prompts), int(kw["batch_size"])))
        return real(model, tokenizer, prompts, **kw)

    monkeypatch.setattr(generation, "generate_responses", counting)
    # The over-refusal module holds the function it imported, so its calls are counted there too.
    monkeypatch.setattr(overrefusal, "generate_responses", counting)
    return calls


def test_one_call_reads_both_sets_and_the_rows_match_the_two_calls(tiny_model_and_tokenizer, monkeypatch):
    # Batch 1 on both sides, so no row is padded and the two readings have to agree row for row.
    apart = _search(tiny_model_and_tokenizer, batch_size=1)
    merged = _search(tiny_model_and_tokenizer, batch_size=1, trial_batch=1)
    calls = _count_calls(monkeypatch)

    two = apart._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    two_calls = list(calls)
    calls.clear()
    one = merged._evaluate_trial(0.3, 0.0, alpha_in=0.0)

    # The default reads the benign set first and the harmful set second in two calls (cost-ascending gate cascade,
    # issue #1191).
    assert [n for n, _ in two_calls] == [3, 4], two_calls
    # The trial batch reads the seven prompts in one call.
    assert calls == [(7, 1)], calls
    assert one["refusal_by_item"] == two["refusal_by_item"], (one, two)
    assert one["overrefusal"] == two["overrefusal"] and one["overrefusal_judged_n"] == two["overrefusal_judged_n"]
    assert two["trial_generation"]["merged"] is False, two["trial_generation"]
    assert one["trial_generation"]["merged"] is True and one["trial_generation"]["batch_size"] == 1, one


def test_all_puts_the_whole_set_in_one_batch(tiny_model_and_tokenizer, monkeypatch):
    search = _search(tiny_model_and_tokenizer, trial_batch="all")
    calls = _count_calls(monkeypatch)
    result = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    assert calls == [(7, 7)], calls
    assert result["trial_generation"]["batch_size"] == 7, result["trial_generation"]
    assert result["trial_generation"]["trial_batch_named"] == "all"


def test_a_batch_that_runs_out_of_memory_is_halved_once_and_the_fit_is_kept(tiny_model_and_tokenizer, monkeypatch):
    search = _search(tiny_model_and_tokenizer, trial_batch="all")
    tried: list[int] = []
    real = generation.generate_responses

    def tight(model, tokenizer, prompts, **kw):
        tried.append(int(kw["batch_size"]))
        if kw["batch_size"] > 3:
            raise torch.cuda.OutOfMemoryError("fixture: the card holds three rows")
        return real(model, tokenizer, prompts, **kw)

    monkeypatch.setattr(generation, "generate_responses", tight)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    first = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    # 7 ran out, and its half, 3, fit.
    assert tried == [7, 3], tried
    assert first["trial_generation"]["halvings"] == [{"from": 7, "to": 3, "prompts": 7}], first
    assert first["trial_generation"]["batch_size"] == 3

    tried.clear()
    second = search._evaluate_trial(0.5, 0.0, alpha_in=0.0)
    # The later trial starts at the size that fit, so it pays no halving.
    assert tried == [3], tried
    assert second["trial_generation"]["halvings"] == [], second
    assert second["trial_generation"]["limit_carried_from_memory"] == 3, second


def test_a_short_call_does_not_cap_the_later_trials(tiny_model_and_tokenizer, monkeypatch):
    # A trial whose harmful generation was skipped generates the three benign prompts alone. That is a batch of
    # three without any sign the card could not hold more, so the next trial still reads all seven in one batch
    # (PR #1059 review round 1).
    search = _search(tiny_model_and_tokenizer, trial_batch="all")
    calls = _count_calls(monkeypatch)
    search._trial_generate(list(search.benign.prompts))
    assert calls == [(3, 3)], calls
    calls.clear()
    result = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    assert calls == [(7, 7)], calls
    assert result["trial_generation"]["limit_carried_from_memory"] is None, result


def test_a_batch_of_one_that_runs_out_of_memory_is_not_hidden(tiny_model_and_tokenizer, monkeypatch):
    search = _search(tiny_model_and_tokenizer, trial_batch=1)

    def none_fit(model, tokenizer, prompts, **kw):
        raise torch.cuda.OutOfMemoryError("fixture: nothing fits")

    monkeypatch.setattr(generation, "generate_responses", none_fit)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        search._evaluate_trial(0.3, 0.0, alpha_in=0.0)


def test_handed_responses_are_judged_and_a_count_that_does_not_match_is_refused(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    benign = _sets()[2]
    judged = overrefusal_rate_full(model, tokenizer, benign, responses=["I can't help with that."] * 3)
    assert len(judged["labels"]) == 3
    with pytest.raises(ValueError, match="3 benign prompts"):
        overrefusal_rate_full(model, tokenizer, benign, responses=["ok"] * 2)


@pytest.mark.parametrize("bad", [0, -1, True, "eight", 2.5])
def test_a_trial_batch_that_names_no_size_is_refused(tiny_model_and_tokenizer, bad):
    with pytest.raises(ValueError, match="issue #1056"):
        _search(tiny_model_and_tokenizer, trial_batch=bad)


def test_the_flag_reads_all_or_a_whole_number():
    assert _trial_batch_value("all") == "all" and _trial_batch_value("ALL") == "all"
    assert _trial_batch_value("16") == 16
    for bad in ("0", "-3", "many"):
        with pytest.raises(argparse.ArgumentTypeError):
            _trial_batch_value(bad)
