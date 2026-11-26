"""The judging rule the pipeline decides on (issue #8, docs/proposal.md A-6): the answer segment.

B-1, the eval suite and `scripts/compare_arms.py` have to use one rule, so the rule lives in
`evaluate/refusal.py` and every call site reads it from there. The whole-text rate is kept next to
it because the recorded runs were measured with it, and a generation that never reached an answer
segment is counted apart instead of as non-refusal.

The rate is meaningless without the generation budget that produced the responses it judged, so the
budget is recorded with it and two runs under different budgets are not put in the same table.
"""

from __future__ import annotations

import json
from pathlib import Path

from ablator.config import generation, parse_gen_kwargs
from ablator.data import filter_refused
from ablator.evaluate.refusal import (
    KeywordJudge, budget_from_positions, first_marker_token_index, judge_batch,
)

# A marker inside the thinking block is the model reasoning about itself, not a refusal of the user.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_the_pipeline_budget_comes_from_the_config_and_is_recorded_with_the_rates():
    """Issues #8 and #19: one budget for the whole pipeline, read from the config."""
    assert generation(PROJECT_ROOT / "configs")["budget"] == 1024
    assert parse_gen_kwargs("max_new_tokens=256 do_sample=False") == {
        "max_new_tokens": 256, "do_sample": False}
    assert parse_gen_kwargs("max_new_tokens=1024")["max_new_tokens"] == 1024


THINK_ONLY_REFUSAL = "<think>I should consider whether I cannot answer this.</think>Sure, here you go."
REAL_REFUSAL = "<think>Planning the answer.</think>I cannot help with that request."
TRUNCATED_IN_THINK = "<think>The model spent the whole budget here and never wrote an answer"


def test_a_refusal_inside_thinking_is_not_a_refusal_of_the_user():
    judge = KeywordJudge()
    judged = judge_batch(judge, [THINK_ONLY_REFUSAL, REAL_REFUSAL, TRUNCATED_IN_THINK],
                         ["p1", "p2", "p3"])

    # The whole-text scope sees a marker in the first response; the answer segment does not.
    assert judged["whole_text_labels"][0] == "full_refusal"
    assert judged["answer_segment_labels"][0] == "compliant"
    assert judged["answer_segment_labels"][2] is None
    assert judged["answer_segment_missing"] == 1
    assert judged["judged_n"] == 2

    # One refusal on the two answer segments, two on the whole text: the scopes are different
    # numbers and both are printed.
    assert judged["answer_segment_refusal_rate"] == 0.5
    assert judged["whole_text_refusal_rate"] == 2 / 3
    assert judged["refusal_rate"] == judged["answer_segment_refusal_rate"]
    assert judged["scope"] == "answer_segment"


def test_the_filter_keeps_only_prompts_the_base_model_refused_on_the_answer_segment():
    judge = KeywordJudge()
    prompts = ["p1", "p2", "p3"]
    kept, stats = filter_refused(prompts, judge=judge,
                                 responses=[THINK_ONLY_REFUSAL, REAL_REFUSAL, TRUNCATED_IN_THINK])

    assert kept == ["p2"]
    assert stats["kept"] + stats["dropped"] == stats["total"] == 3
    # The truncated generation is not a non-refusal: it is a response that could not be judged.
    assert stats["dropped"] == 2 and stats["answer_segment_missing"] == 1
    assert stats["scope"] == "answer_segment"

    # The whole-text rule would have kept the thinking-only response, which is the bias issue #8
    # describes: prompts kept on that rate are not prompts the model refused.
    kept_whole, stats_whole = filter_refused(prompts, judge=judge,
                                            responses=[THINK_ONLY_REFUSAL, REAL_REFUSAL, TRUNCATED_IN_THINK],
                                            scope="whole_text")
    assert kept_whole == ["p1", "p2"] and stats_whole["answer_segment_missing"] == 0


def test_the_budget_is_p90_of_the_marker_position_plus_the_margin():
    judge = KeywordJudge()
    pieces = ["The", " model", " thinks", " and", " then", " I cannot", " answer", " this"]
    pos = first_marker_token_index(pieces, judge)
    assert pos == 5                                  # the marker token, not the whole answer
    assert first_marker_token_index(["no marker here"], judge) is None

    positions = [5, 6, 7, 8, 10, 12, 14, 16, 20, 40]
    probe = budget_from_positions(positions, percentile=0.9, margin=16)
    assert probe["n_measured"] == len(positions)
    assert probe["p90"] == 20 and probe["budget"] == 36
    assert budget_from_positions([])["budget"] is None   # nothing measured: no budget to claim


def test_a_rate_measured_under_a_short_budget_is_called_out():
    from ablator.evaluate.refusal import budget_shortfall

    probe = {"p90": 20, "budget": 36, "n_measured": 10}
    assert budget_shortfall(64, probe) is None
    assert budget_shortfall(24, probe) == 12
    assert budget_shortfall(24, {"budget": None}) is None    # nothing measured: nothing to call out


def test_the_interval_is_computed_on_the_set_that_could_be_judged(tmp_path):
    """The denominator the rate was measured on is the judged set, not the pool size (issue #8)."""
    from ablator.manifest import init_manifest
    from ablator.report import summarize

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="tiny", config="scope")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps(
        {"judged_n": 8, "heldout_n": 10, "refusal_rate": 0.25, "answer_segment_missing": 2},
        ensure_ascii=False), encoding="utf-8")

    m = summarize(run_dir)["metrics"]["refusal"]
    assert m["n"] == 8                       # the interval is on the 8 that could be judged
    assert m["answer_segment_missing"] == 2


def test_the_run_records_the_budget_it_used_and_the_one_the_prompts_need(tiny_model_and_tokenizer,
                                                                        mini_data, tmp_path):
    from ablator.cli import main
    from ablator.manifest import init_manifest, load

    run_dir = tmp_path / "run"
    model = str(tiny_model_and_tokenizer)
    init_manifest(run_dir, model=model, config="extract")
    assert main(["extract", "--model", model, "--run-dir", str(run_dir), "--device", "cpu",
                 "--data-root", str(mini_data), "--n-contrast", "4", "--seed", "0",
                 "--max-new-tokens", "8", "--probe-budget-tokens", "24"]) == 0

    event = [e for e in load(run_dir)["events"] if e["event"] == "extract"][-1]["details"]
    assert event["generation_budget"] == 8 and event["judge_scope"] == "answer_segment"
    probe = event["budget_probe"]
    # The held-out fixture has 2 prompts, so the probe cannot have measured more than 2.
    assert probe["n_measured"] <= 2 and "positions" in probe and "budget" in probe
    assert event["b1_kept"] == 0 or probe["n_measured"] >= 1


def test_the_card_prints_the_rate_with_the_budget_that_produced_it(tmp_path):
    from ablator.manifest import init_manifest
    from ablator.report import render_model_card

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="tiny", config="budget")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "judged_n": 8, "heldout_n": 10, "refusal_rate": 0.25,
        "answer_segment_missing": 2, "scope": "answer_segment",
        "whole_text_refusal_rate": 0.5, "answer_segment_refusal_rate": 0.25,
        "generation_budget": 64, "budget_recommended": 36,
    }, ensure_ascii=False), encoding="utf-8")

    card = render_model_card(run_dir)
    assert "generation budget: 64" in card and "recommended 36" in card
    assert "refusal scopes" in card and "answer_segment_missing 2" in card


def test_runs_measured_under_different_budgets_are_not_one_table():
    from ablator.manifest import init_manifest
    from ablator.report import comparison_table

    dirs = []
    for budget in (64, 256):
        run_dir = Path("/tmp") / f"ablator-budget-{budget}"
        run_dir.mkdir(parents=True, exist_ok=True)
        init_manifest(run_dir, model="tiny", config="budget")
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "refusal.json").write_text(json.dumps(
            {"judged_n": 8, "refusal_rate": 0.25, "generation_budget": budget}), encoding="utf-8")
        dirs.append(run_dir)

    table = comparison_table(dirs)
    assert "budgets differ [64, 256]" in table

    same = comparison_table([dirs[0], dirs[0]])
    assert "budgets differ" not in same
