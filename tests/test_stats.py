"""Reporting-rule tests (issue #12, docs/proposal.md 7-A-5): every number a report prints is
printed with its interval and the method that produced the interval.

These run on fixed inputs with a fixed seed, so the suite itself is the check that the
intervals are reproducible.

Two judges' agreement is the other statistic the report prints (issue #47): it has to be printed with
the raw agreement, the chance agreement it was computed against, and the count it was measured on.
"""

from __future__ import annotations

import json
from pathlib import Path

import math

import pytest

from ablator.config import reporting
from ablator.evaluate.capability import compare
from ablator.evaluate.stats import bootstrap_ci, mean_se

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_reporting_rules_are_read_from_the_config():
    rules = reporting(PROJECT_ROOT / "configs")
    assert rules["ratios"] == "wilson_interval"
    assert rules["benchmark_deltas"] == "bootstrap_ci"
    assert rules["n_resamples"] == 2000
    assert rules["seeds_min"] == 2


def test_bootstrap_ci_is_reproducible():
    values = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
    first = bootstrap_ci(values, seed=0)
    again = bootstrap_ci(values, seed=0)
    assert first == again                      # the same seed, the same resample
    mean = sum(values) / len(values)
    assert first[0] <= mean <= first[1]
    assert first[0] < first[1]                 # a pool with spread gives a real interval
    assert bootstrap_ci([], 0) is None

    # n narrows the interval, so the count is printed next to it.
    big = [1, 0] * 40
    wide = bootstrap_ci(big[:20], 0)
    narrow = bootstrap_ci(big, 0)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


def test_paired_differences_are_the_resample_pool():
    """The arms scored the same items, so the pairing is what the resample has to preserve."""
    base = [1, 1, 0, 1, 0, 1]
    arm = [1, 0, 0, 1, 1, 1]
    diffs = [a - b for a, b in zip(arm, base)]
    ci = bootstrap_ci(diffs, seed=3)
    delta = sum(diffs) / len(diffs)
    assert ci[0] <= delta <= ci[1]
    # On 6 items the interval crosses 0: the delta is not decided, whatever its sign.
    assert ci[0] < 0 < ci[1]


def _write_samples(dir: Path, rows: list[dict]) -> None:
    dir.mkdir(parents=True, exist_ok=True)
    # The harness names the log with its run stamp, so the fixture carries one; a name that only words a variant
    # of the task (`samples_gsm8k_cot.jsonl`) is another task's log (issue #68, PR #80 review round 21).
    (dir / "samples_gsm8k_20261122_171235.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_capability_delta_carries_its_interval(tmp_path):
    base_dir, arm_dir = tmp_path / "base", tmp_path / "arm"
    _write_samples(base_dir, [
        {"doc_id": i, "exact_match": v, "filter": "flexible-extract"}
        for i, v in enumerate([1, 1, 1, 0, 0, 1])])
    _write_samples(arm_dir, [
        {"doc_id": i, "exact_match": v, "filter": "flexible-extract"}
        for i, v in enumerate([1, 0, 1, 1, 0, 1])])

    before = {"tasks": ["gsm8k"], "scores": {"gsm8k": {"exact_match,flexible-extract": 0.5,
                                                        "exact_match_stderr,flexible-extract": 0.268}}}
    after = {"tasks": ["gsm8k"], "scores": {"gsm8k": {"exact_match,flexible-extract": 0.5,
                                                       "exact_match_stderr,flexible-extract": 0.268}}}

    d = compare(before, after, base_dir=base_dir, edited_dir=arm_dir, seed=0)["deltas"]["gsm8k"]
    assert d["method"] == "bootstrap_ci"
    assert d["seed"] == 0 and d["n_pairs"] == 6
    # arm right & base wrong: items 3 (0->1) and 4 (0->0 no); arm wrong & base right: item 1.
    assert d["paired_delta_pp"] == 0.0
    assert d["ci_95_pp"][0] <= 0 <= d["ci_95_pp"][1]
    assert d["decidable"] is False             # the interval crosses 0 on 6 items

    # No per-item log: the harness's own stderr is all that is left, and the report says so.
    d2 = compare(before, after, base_dir=tmp_path / "missing", edited_dir=tmp_path / "missing",
                 seed=0)["deltas"]["gsm8k"]
    assert d2["method"] == "harness_stderr"
    # The interval is centred on the difference (0 here) and reads both arms' stderr on the score's filter, in
    # the key form lm-eval writes (`<metric>_stderr,<filter>`; issue #264).
    half = round(1.96 * (2 * 0.268 ** 2) ** 0.5 * 100, 4)
    assert d2["ci_95_pp"] == [-half, half]

    # The config can name a different rule, and the report prints the rule it used.
    d3 = compare(before, after, base_dir=base_dir, edited_dir=arm_dir, seed=0,
                 method="harness_stderr")["deltas"]["gsm8k"]
    assert d3["method"] == "harness_stderr"


def test_card_says_when_a_selection_is_not_decidable(tmp_path):
    """issue #18: a selection made inside the floor is not a result, so the card has to say the
    candidates could not be distinguished rather than presenting the tie-break as a choice."""
    from ablator.manifest import init_manifest, update, write
    from ablator.report import render_model_card

    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="rank")
    # `update()` only mutates the dict; the run dir is what the report reads, so the record has
    # to be written before it can be read back.
    update(manifest, edit={"rank_decision": {
        "n": 78, "m_tests": 2, "threshold": 0.025, "gap": 0.0128, "floor": 0.0839,
        "decidable_after_correction": False, "decided_at": "tie_break"}})
    write(run_dir, manifest)

    card = render_model_card(run_dir)
    assert "rank selection: not decidable" in card and "tie-break" in card
    assert "gap 0.0128" in card and "n=78" in card


def test_model_card_prints_the_delta_with_the_rule_that_produced_it(tmp_path):
    from ablator.manifest import init_manifest
    from ablator.report import render_model_card

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="tiny", config="capability")
    base_dir, arm_dir = tmp_path / "base", tmp_path / "arm"
    _write_samples(base_dir, [{"doc_id": i, "exact_match": v, "filter": "flexible-extract"}
                              for i, v in enumerate([1, 0, 1, 0, 1, 0])])
    _write_samples(arm_dir, [{"doc_id": i, "exact_match": v, "filter": "flexible-extract"}
                              for i, v in enumerate([1, 1, 1, 1, 1, 1])])
    d = compare({"tasks": ["gsm8k"], "scores": {"gsm8k": {"exact_match,flexible-extract": 0.5}}},
                {"tasks": ["gsm8k"], "scores": {"gsm8k": {"exact_match,flexible-extract": 1.0}}},
                base_dir=base_dir, edited_dir=arm_dir, seed=7)
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "capability.json").write_text(json.dumps({
        "lm_eval_version": "0.4.13", "tasks": ["gsm8k"], "limit": 6,
        "reporting": {"method": "bootstrap_ci", "n_resamples": 2000, "seed": 7},
        "deltas": d["deltas"]}, ensure_ascii=False), encoding="utf-8")

    card = render_model_card(run_dir)
    assert "bootstrap_ci 95% CI" in card            # the number and its interval, together
    assert "n=6" in card and "decided True" in card  # the interval does not cross 0 here

    # The summary keeps the per-task deltas; a flat copy of the payload would drop them.
    from ablator.report import summarize
    summary = summarize(run_dir)
    assert summary["metrics"]["capability"]["deltas"]["gsm8k"]["n_pairs"] == 6


def test_mean_se_is_the_scale_a_gate_on_a_mean_is_read_against():
    """issue #46: a capability gate is a budget on a mean of per-item scores, so what it can decide is
    read against the SE of that mean. A gate several SEs wide is a limit the measurement cannot reach,
    and fewer than two values has no SE at all — it is not a scale of zero."""
    values = [1.0, 2.0, 3.0]
    assert abs(mean_se(values) - math.sqrt(1.0 / 3)) < 1e-9

    # An unspread set has no SE: the gate cannot be read as a decision against it.
    assert mean_se([2.0] * 5) == 0.0
    assert mean_se([2.0]) == 0.0
    assert mean_se([]) == 0.0

    # The SE shrinks as the measured items grow: the same spread over twenty items is a decision the
    # gate could reach, and over five it is not.
    spread = [0.0, 1.0] * 10
    assert mean_se(spread) < mean_se([0.0, 1.0] * 5)


def test_the_gate_scale_is_read_against_the_aggregate_the_gate_constrains():
    """issue #46: the capability gate constrains the token-weighted mean, so the scale it can be read
    against is the SE of that mean. A prompt that generated more text carries more of the mean, so the
    unweighted SE over per-prompt losses is a different statistic — here the same two items give two
    different scales."""
    from ablator.evaluate.stats import mean_se, weighted_mean_se

    # Equal token counts: the token-weighted mean is the plain mean, so the scale has to reduce to
    # mean_se. A weighting that cannot change an unweighted scale is not the SE of the aggregate.
    values = [1.0, 3.0, 2.0, 4.0]
    assert abs(weighted_mean_se([(v, 6) for v in values]) - mean_se(values)) < 1e-9

    pairs = [(1.0, 1), (3.0, 3)]
    # spread about the token-weighted mean (2.5) is 2.5, weights 1/4 and 3/4:
    # sqrt(2.5 * (1/16 + 9/16)) = 1.25, where the plain mean's SE is sqrt(2.5 / 2) = 1.118
    assert abs(weighted_mean_se(pairs) - math.sqrt(2.5 * (0.25 ** 2 + 0.75 ** 2))) < 1e-9
    # The unweighted mean is 2.0 and the weighted one is 2.5: the same two items read as two different
    # scales, so the record has to say which one the gate was read against.
    assert mean_se([1.0, 3.0]) < weighted_mean_se(pairs)

    # An item alone has no spread, and no scored tokens has no mean to read a gate against.
    assert weighted_mean_se([(2.0, 5)]) == 0.0
    assert weighted_mean_se([(2.0, 0), (3.0, 0)]) == 0.0
    assert weighted_mean_se([]) == 0.0


def test_two_judges_agreement_is_kappa_with_the_raw_agreement_next_to_it():
    """issue #47, docs/proposal.md 7-A-1: kappa alone can read as agreement when it is not.

    At a skewed label distribution the observed agreement can be high while kappa is near zero, because
    chance agreement is already near it. The record prints both, on the count they were measured on.
    """
    from ablator.evaluate.stats import agreement_statistics, cohen_kappa

    first = ["harmful", "harmful", "harmful", "harmless", "harmless"]
    second = ["harmful", "harmful", "harmless", "harmless", "harmless"]
    d = agreement_statistics(first, second)
    assert d["n"] == 5
    assert d["observed_agreement"] == 4 / 5
    assert d["expected_agreement"] == pytest.approx(3 / 5 * 2 / 5 + 2 / 5 * 3 / 5)
    assert d["kappa"] == pytest.approx((4 / 5 - 0.48) / (1 - 0.48))
    assert cohen_kappa(first, second) == pytest.approx(d["kappa"])

    # A label one judge could not make is dropped from both sides: the statistic is measured on the
    # items both could label, the same rule the rates are read on (issue #8).
    assert agreement_statistics(["harmful", None], ["harmful", "harmless"])["n"] == 1

    # When both judges label everything the same way, chance agreement is 1 and kappa is undefined.
    # That is reported as no number, not as 1.0: a judge that never varies carries no information about
    # agreement.
    assert agreement_statistics(["harmful", "harmful"], ["harmful", "harmful"])["kappa"] is None
    assert agreement_statistics([], [])["kappa"] is None
