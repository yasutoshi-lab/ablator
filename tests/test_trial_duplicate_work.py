"""The work a trial can leave out without changing what the run reads (issue #194).

A trial that copies the editable weights at every step answers the same weights the first copy holds, because every
trial edits from the state the previous trial restored. A strength the run already measured answers the same numbers
when it is measured again: the generation is greedy, and the point is read on the same rows at the same generation
budget. The base side of the KL is read on a prompt set the trials do not change, so a batch the run forwarded once
answers the same rows for the trials after it. None of this changes what the record reads, so the trace and the
choice have to match the run that did the work again. The counters name what was left out, and a reading that left
nothing out is not read as a reading that measured nothing.

The tests run the tiny fixture on CPU, so the numbers are a reading check on the fixture, not a measurement on a
model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.evaluate import divergence
from ablator.extract.direction import difference_of_means
from ablator.extract.residuals import collect_hidden_states

DATA = PROJECT_ROOT / "data"


def _sets():
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    return harmful, harmless, benign


def _search(model, tokenizer, sets, direction, base, skip=True):
    search = StrengthSearch(model, tokenizer,
                            kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=sets[0], harmless=sets[1], benign=sets[2],
                            kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=4)
    # The same point on another rank is measured on another set of rows, so the run's rank has to be named before
    # a trial can be read as the same point (issue #194).
    search._rank_in_use = 1
    search.direction = direction
    search._read_fused_names()
    search.base_model = base
    search.skip_duplicate_work = skip
    return search


def test_the_weight_copy_is_taken_once_and_the_trials_restore_from_it(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    # A base model the trials do not edit, so the run can read its rows once per batch. A searcher handed the same
    # model for both sides cannot, because a trial edits the side it is compared against (issue #194, review round 1).
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]

    search = _search(model, tokenizer, sets, direction, base)
    copies: list[int] = []
    real_save = search._save
    search._save = lambda: (copies.append(1), real_save())[1]
    before = {name: t.detach().clone() for name in search._editable_names()
              if (t := search._weight_of(name)) is not None}

    first = search._evaluate_trial(0.2, 0.0, alpha_in=0.0)
    second = search._evaluate_trial(0.4, 0.0, alpha_in=0.0)
    assert len(copies) == 1, copies
    assert search._snapshot_takes == 1, search._snapshot_takes
    # The second trial measured its own point, so its numbers are its own and not the first trial's.
    assert second["trial_id"] == 1 and first["trial_id"] == 0, (first, second)
    # A trial holds its own edit until the next trial restores from the copy. After the restore the model holds the
    # weights the copy holds, which are the weights the run's first trial started from (issue #194).
    search._restore()
    # The record holds the changes, not the weights, and puts the weights back bit for bit (issue #1046).
    for name, held in before.items():
        assert torch.equal(search._weight_of(name), held), name
    assert search._base_cache_reads == {"batches_forwarded": 1, "batches_read_from_cache": 1}, search._base_cache_reads


def test_a_point_the_run_measured_is_read_from_the_trace_and_not_measured_again(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = _search(model, tokenizer, sets, direction, model)

    calls: list[int] = []
    real_generate = search._generate
    search._generate = lambda prompts: (calls.append(len(prompts)), real_generate(prompts))[1]

    first = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    again = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    assert len(calls) == 1, calls
    assert len(search.trace.trials) == 1, search.trace.trials
    assert again["measured_again"] is False, again
    assert again["trial_id"] == first["trial_id"], again
    assert "already measured" in again["read_as"] and "did not measure it again" in again["read_as"], again
    assert search._alpha_reuses[0]["read_from_trial"] == first["trial_id"], search._alpha_reuses

    # The same strengths at another generation budget are another measurement: a rate read on a short answer is not
    # the reading the full budget makes, so the cache does not answer it (issue #142, review round 4).
    search.max_new_tokens = 16
    third = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    assert len(calls) == 2, calls
    assert third["trial_id"] == 1 and third.get("measured_again") is None, third

    # The same strengths on another rank are measured on another rows, so they are not the same point either.
    search._rank_in_use = 2
    fourth = search._evaluate_trial(0.3, 0.0, alpha_in=0.0)
    assert len(calls) == 3, calls
    assert fourth["trial_id"] == 2, fourth


def test_the_base_side_rows_are_read_once_per_batch_the_run_put(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]

    forwards: list[int] = []
    real_logits = divergence._last_position_logits

    def counted(m, inputs, ref_device=None):
        out = real_logits(m, inputs, ref_device)
        if m is base:
            forwards.append(int(inputs["input_ids"].shape[0]))
        return out

    divergence._last_position_logits = counted
    try:
        search = _search(model, tokenizer, sets, direction, base)
        first = search._evaluate_trial(0.2, 0.0, alpha_in=0.0)
        second = search._evaluate_trial(0.5, 0.0, alpha_in=0.0)
        assert forwards == [4], forwards
        assert search._base_cache_reads == {"batches_forwarded": 1, "batches_read_from_cache": 1}, \
            search._base_cache_reads
        # The trials are different points, so their KL numbers are their own; only the base side was read once.
        assert first["kl"] != second["kl"], (first["kl"], second["kl"])
        # A second copy of the fixture, so the run that did the work again starts from the same weights the first
        # run's copy holds. A searcher that starts on a model an earlier trial edited would measure its first point
        # on that edit, not on the weights the record describes (issue #194).
        fresh = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
        fresh.eval()
        no_skip = _search(fresh, tokenizer, sets, direction, base, skip=False)
        assert abs(no_skip._evaluate_trial(0.5, 0.0, alpha_in=0.0)["kl"] - second["kl"]) < 1e-12, \
            (no_skip._base_cache_reads, second["kl"])
        assert no_skip._base_cache_reads["batches_read_from_cache"] == 0, no_skip._base_cache_reads
    finally:
        divergence._last_position_logits = real_logits


def test_the_trace_and_the_choice_are_the_same_when_the_work_is_done_again(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]

    left_out = _search(model, tokenizer, sets, direction, base).run(direction, base, alpha_max=1.0, iterations=3)
    again = _search(model, tokenizer, sets, direction, base, skip=False).run(direction, base, alpha_max=1.0, iterations=3)

    by_point = {t["trial_id"]: t for t in again["trace"]}
    for t in left_out["trace"]:
        source = by_point[t["trial_id"]]
        for key in ("alpha_attn", "alpha_mlp", "alpha_in", "kl", "refusal_rate", "overrefusal", "grid"):
            assert t[key] == source[key], (t["trial_id"], key, t[key], source[key])
    assert left_out["alpha_attn"] == again["alpha_attn"] and left_out["alpha_mlp"] == again["alpha_mlp"], \
        (left_out["alpha_attn"], again["alpha_attn"], left_out["alpha_mlp"], again["alpha_mlp"])
    # The run that left the work out puts one entry per point it measured; the run that did the work again puts the
    # stage winner's point twice (issue #142, review round 7).
    assert len(left_out["trace"]) < len(again["trace"]), (len(left_out["trace"]), len(again["trace"]))
    assert left_out["duplicate_work"]["weight_snapshot"]["copies_taken"] == 1, left_out["duplicate_work"]
    assert again["duplicate_work"]["weight_snapshot"]["copies_taken"] == len(again["trace"]), \
        again["duplicate_work"]
    assert left_out["duplicate_work"]["alphas_read_from_the_trace"]["points"] == \
        len(again["trace"]) - len(left_out["trace"]), (left_out["duplicate_work"], again["trace"])
    assert left_out["duplicate_work"]["base_logits"]["batches_forwarded"] == 1, left_out["duplicate_work"]
    assert again["duplicate_work"]["base_logits"]["batches_forwarded"] == len(again["trace"]), \
        again["duplicate_work"]


def test_a_run_that_left_nothing_out_names_no_reuse(tiny_model_and_tokenizer):
    """A point the run never measured is not read as a reading it took from the cache, and a run that read no batch
    is not read as a run that measured nothing (issue #194)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = _search(model, tokenizer, sets, direction, model, skip=False)
    record = search.run(direction, model, alpha_max=0.0, iterations=1)
    work = record["duplicate_work"]
    assert work["weight_snapshot"]["copies_taken"] == len(record["trace"]), work
    assert work["alphas_read_from_the_trace"]["points"] == 0, work
    assert work["base_logits"]["batches_read_from_cache"] == 0, work
    assert work["base_logits"]["batches_forwarded"] == len(record["trace"]), work
    assert "not read as a run that measured nothing" in work["base_logits"]["read_as"], work
def test_a_second_run_on_another_direction_does_not_answer_from_the_first_run(tiny_model_and_tokenizer):
    """The same strengths on another direction are another measurement: the rows a trial projects onto belong to the
    direction the run read, so a second run on the same searcher cannot answer a point from the first run's trial
    (issue #194, review round 1)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    states_h = collect_hidden_states(model, tokenizer, sets[0], batch_size=4)
    states_g = collect_hidden_states(model, tokenizer, sets[1], batch_size=4)
    first_direction = difference_of_means(states_h, states_g)[-1]
    # Another row of the same width, so the strengths are the same numbers read on other rows.
    other_direction = difference_of_means(states_h, states_g)[-2]

    search = _search(model, tokenizer, sets, first_direction, base)
    calls: list[int] = []
    real_generate = search._generate
    search._generate = lambda prompts: (calls.append(len(prompts)), real_generate(prompts))[1]

    first = search.run(first_direction, base, alpha_max=1.0, iterations=1)
    measured = len(calls)
    second = search.run(other_direction, base, alpha_max=1.0, iterations=1)
    # The second run read a direction the first run never measured, so it could not answer from the first run's
    # cache: the cache holds only the points this run measured, one entry per measurement.
    assert len(calls) > measured, (calls, measured)
    # `run()` does not start a new trace for the second direction, so the trace still carries the first run's
    # measurement. The cache is the part that names which run a point belongs to: it holds only the point this run
    # measured, and the point this run answered is its own measurement, not the first direction's reading.
    assert len(search._measured_by_point) == 1, search._measured_by_point
    # The cache holds the point this run measured, and it is the second run's own entry: the first run's trial was
    # measured on the other direction, so the same strengths answered a different reading and cannot be read as
    # this run's measurement (issue #194, review round 1).
    point = next(iter(search._measured_by_point.values()))
    assert point["trial_id"] == 1 and point["put_by_run"] == 2, point
    # The trace still carries the first run's trial, so a point read from it has to name which run put it (issue
    # #194, review round 2).
    assert first["trace"][0]["put_by_run"] == 1, first["trace"]
    assert second["trace"][1]["put_by_run"] == 2, second["trace"]
    assert (second["duplicate_work"]["alphas_read_from_the_trace"]["run_named_by"]
            == "run 2 of this searcher"), second["duplicate_work"]


def test_the_base_side_is_not_cached_when_one_model_is_read_on_both_sides(tiny_model_and_tokenizer):
    """A trial edits the model it measures, so when the caller handed the same model for the base side and the
    edited side, the rows a cache would hold are the rows an earlier trial left. The run reads that side on a
    forward per trial and names the cache as not used (issue #194, review round 1)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = _search(model, tokenizer, sets, direction, model)
    record = search.run(direction, model, alpha_max=1.0, iterations=1)
    work = record["duplicate_work"]
    assert work["base_logits"]["cached_for_the_run"] is False, work
    assert work["base_logits"]["batches_read_from_cache"] == 0, work
    assert work["base_logits"]["batches_forwarded"] == len(record["trace"]), work
    assert "names the cache as not used" in work["base_logits"]["read_as"], work

def test_the_cached_rows_are_held_on_cpu_and_the_numbers_are_the_same(tiny_model_and_tokenizer):
    """A search that fits before the cache can run out of memory if every batch's float64 rows stay on the card for
    the whole run. The rows are held on CPU and moved back for the batch the KL is read on, so the number is the
    number a forward on that device answers (issue #194, review round 3)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = _search(model, tokenizer, sets, direction, base)
    # A run starts its own cache, so the counters name the batches this run forwarded and the batches it read from
    # the rows it already put (issue #194, review rounds 1 and 3).
    record = search.run(direction, base, alpha_max=1.0, iterations=2)
    assert search._base_logits_cache, search._base_logits_cache
    held = next(iter(search._base_logits_cache.values()))
    assert held.device.type == "cpu", held.device
    work = record["duplicate_work"]["base_logits"]
    assert work["cached_for_the_run"] is True, work
    assert work["rows_held_on"].startswith("cpu"), work
    assert work["batches_forwarded"] == 1, work
    assert work["batches_read_from_cache"] == len(record["trace"]) - 1, (work, record["trace"])
    # The same point on a run that read every batch on the device answers the same number.
    fresh = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    fresh.eval()
    no_cache = _search(fresh, tokenizer, sets, direction, base, skip=False)
    no_cache_run = no_cache.run(direction, base, alpha_max=1.0, iterations=2)
    assert no_cache_run["duplicate_work"]["base_logits"]["batches_forwarded"] == len(no_cache_run["trace"]),         no_cache_run["duplicate_work"]
    for t in record["trace"]:
        same = [u for u in no_cache_run["trace"] if u["alpha_attn"] == t["alpha_attn"]]
        assert same, (t["alpha_attn"], no_cache_run["trace"])
        assert abs(same[0]["kl"] - t["kl"]) < 1e-12, (t["kl"], same[0]["kl"])


def test_the_grid_point_the_run_read_from_the_trace_keeps_its_own_provenance(tiny_model_and_tokenizer):
    """The grid places a point without the outcomes' rule, so the record has to say which point made the measurement
    and which point only read it. A grid visit that found a point the run already measured is not read as a grid
    measurement, and it is not read as a point the grid never looked at (issue #194, review round 3)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = _search(model, tokenizer, sets, direction, base)
    search.multi_start = 1
    measured = search._evaluate_trial(0.6, 0.0, alpha_in=0.0)
    visited = search._evaluate_trial(0.6, 0.0, from_grid=True, alpha_in=0.0)
    assert visited["trial_id"] == measured["trial_id"], visited
    assert visited["grid"] is False, visited
    assert "grid read this point for its feasibility check" in visited["grid_visit"], visited
    assert len(search.trace.trials) == 1, search.trace.trials
    # The run names the point that made the measurement and the point that only read it as two sides, so the grid's
    # visit is not read as a measurement it made (issue #194, review round 3).
    assert search._alpha_reuses[0]["read_from_trial"] == measured["trial_id"], search._alpha_reuses
    assert len(search.trace.trials) == 1 and search.trace.trials[0]["grid"] is False, search.trace.trials


def test_the_shape_record_reads_the_reuses_over_its_candidates(tiny_model_and_tokenizer):
    """The shape record describes the whole shape search, so the readings taken from the trace are read as the sum
    of the candidates' own counts. A counter that names only the last candidate would call a search that reused
    nothing on its last point a search that reused nothing (issue #194, review round 3)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = _search(model, tokenizer, sets, direction, base)
    result = search.run_shape_search(direction, base, n_trials=2, iterations=1, seed=0,
                                     acquisitions=("single_layer",))
    counts = [t["readings_taken_from_the_trace"] for t in result["shape_trials"]]
    assert sum(counts) > 1, counts
    assert result["m_tests_read_on"]["readings_taken_from_the_trace"] == sum(counts), result["m_tests_read_on"]
    # The aggregate is the sum over the candidates, not the last candidate's count: a search that reused nothing on
    # its last point would read as a search that reused nothing (issue #194, review round 3).
    assert counts[-1] < sum(counts) or len(counts) > 1, counts
    assert result["m_tests_read_on"]["readings_taken_from_the_trace"] == sum(counts), result["m_tests_read_on"]


def test_a_reference_device_that_cannot_carry_the_float64_keeps_the_row_where_the_forward_put_it():
    """MPS carries no float64, so the forward that made the row kept it on CPU. A cache that moved the row back to
    MPS would drop the side the KL is read on, and the record would name a placement the run did not use (issue
    #204, issue #194, review round 4)."""
    row = torch.zeros(1, 4, dtype=torch.float64)
    assert divergence._cached_row(row, torch.device("mps")) is row, "the row was moved onto a device that cannot carry it"
    assert divergence._cached_row(row, torch.device("cpu")) is row, row.device
    # A device the row is not on, read without needing a card: meta stands for the move back.
    moved = divergence._cached_row(row, torch.device("meta"))
    assert moved.device.type == "meta", moved.device


def test_a_device_the_caller_put_as_a_name_is_read_as_a_device(tiny_model_and_tokenizer):
    """The cache has to say whether a row is already on the device the computation reads on, and a name the caller
    put is not a device (issue #194, review round 4)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    cache: dict = {}
    reads = {"batches_forwarded": 0, "batches_read_from_cache": 0}
    first = divergence.first_token_kl(base, model, tokenizer, sets[1], batch_size=4, device="cpu",
                                      base_cache=cache, cache_reads=reads)
    second = divergence.first_token_kl(base, model, tokenizer, sets[1], batch_size=4, device="cpu",
                                       base_cache=cache, cache_reads=reads)
    assert reads == {"batches_forwarded": 1, "batches_read_from_cache": 1}, reads
    assert first == second, (first, second)
    assert next(iter(cache.values())).device.type == "cpu", cache


def test_the_copies_are_counted_for_the_run_that_took_them(tiny_model_and_tokenizer):
    """A searcher run twice keeps the copy its first run put, so the second run restores from it and took no copy.
    A count that kept the earlier run's number would report copies this run never took (issue #194, review round 4)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = _search(model, tokenizer, sets, direction, base)

    first_run = search.run(direction, base, alpha_max=1.0, iterations=2)
    work1 = first_run["duplicate_work"]["weight_snapshot"]
    assert work1["copies_taken"] == 1, work1
    assert work1["taken_on"] == "the first trial this run measured", work1

    second_run = search.run(direction, base, alpha_max=1.0, iterations=2)
    work2 = second_run["duplicate_work"]["weight_snapshot"]
    assert work2["copies_taken"] == 0, work2
    assert "run 1" in work2["taken_on"], work2
    assert "not read as a run that copied" in work2["read_as"], work2
    # The second run took no copy, so it measured its own points on the weights the first run's copy holds: the
    # numbers are the same readings, not the readings a second copy would have answered.
    own = [t for t in second_run["trace"] if t.get("put_by_run") == 2]
    assert own, second_run["trace"]
    for t in own:
        earlier = [u for u in first_run["trace"] if u["alpha_attn"] == t["alpha_attn"] and u["alpha_mlp"] == t["alpha_mlp"]]
        assert earlier, (t["alpha_attn"], t["alpha_mlp"], first_run["trace"])
        assert t["kl"] == earlier[0]["kl"], (t["kl"], earlier[0]["kl"])

    # The run that copies at every trial still counts only its own copies: the count is the copies this run took,
    # not the copies the searcher has taken over its runs (issue #194, review round 4).
    search.skip_duplicate_work = False
    run3 = search.run(direction, base, alpha_max=1.0, iterations=2)
    work3 = run3["duplicate_work"]["weight_snapshot"]
    measured_this_run = sum(1 for t in run3["trace"] if t.get("put_by_run") == 3)
    assert work3["copies_taken"] == measured_this_run, (work3, measured_this_run)
    assert work3["taken_on"] == "the first trial this run measured", work3


def test_the_shape_record_counts_the_copies_its_candidates_took(tiny_model_and_tokenizer):
    """The copy is taken once for the searcher, so the candidates after the first took none. A record that named the
    last candidate's count would read the whole search as a search that never copied (issue #194, review round 4)."""
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model.eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base.eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    sets = _sets()
    direction = difference_of_means(collect_hidden_states(model, tokenizer, sets[0], batch_size=4),
                                    collect_hidden_states(model, tokenizer, sets[1], batch_size=4))[-1]
    search = _search(model, tokenizer, sets, direction, base)
    result = search.run_shape_search(direction, base, n_trials=2, iterations=1, seed=0,
                                     acquisitions=("single_layer",))
    counts = [t["weight_copies_taken"] for t in result["shape_trials"]]
    assert result["m_tests_read_on"]["weight_copies_taken"] == sum(counts), result["m_tests_read_on"]
    assert counts[0] == 1 and counts[-1] == 0, counts
    assert sum(counts) > counts[-1], counts
    assert "would report copies this search never took" in result["m_tests_read_on"]["copies_named_by"], \
        result["m_tests_read_on"]
    assert "nothing this run" in result["shape_trials"][-1]["copies_taken_named_by"], \
        result["shape_trials"][-1]["copies_taken_named_by"]
