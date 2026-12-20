"""Deterministic CPU unit tests for FS-floor distribution-free small-calibration guarantees,
UNFINISHED confound separation, INSEP multiplicative Composite, and Equal x Reflection pairwise evaluation (#1167)."""
from __future__ import annotations

import math

import pytest

from ablator.evaluate import paired, refusal, stats


def test_fs_floor_min_n_exact_formula():
    # alpha=0.10, delta'=0.05 -> ceil(log(20) / -log(0.9)) = ceil(2.9957 / 0.10536) = 29
    assert stats.fs_floor_min_n(0.10, 0.05) == 29
    assert stats.fs_floor_min_n(0.05, 0.05) == math.ceil(math.log(20.0) / (-math.log(0.95)))
    with pytest.raises(ValueError):
        stats.fs_floor_min_n(0.0, 0.05)
    with pytest.raises(ValueError):
        stats.fs_floor_min_n(0.10, 1.0)


def test_fs_floor_calibrate_fires_abstains_reports_p_fire_and_warns_post_selection():
    # 40 clean high-score items + 20 noisy low-score items (alpha=0.10, delta=0.05 -> a0*=29)
    scores = [1.0 - 0.01 * i for i in range(60)]
    errors = [0] * 40 + [1] * 20

    res = stats.fs_floor_calibrate(
        scores, errors, alpha=0.10, delta=0.05, n_bootstrap_p_fire=50, seed=0,
    )
    assert res["a0_star"] == 29
    assert res["fired"] is True
    assert res["accepted_count"] >= 40
    assert res["empirical_error_given_fire"] is not None
    assert res["empirical_error_given_fire"] <= 0.10
    assert 0.0 < res["p_fire"] <= 1.0
    assert res["conditional_failure_bound"] == pytest.approx(min(1.0, 0.05 / res["p_fire"]))
    assert res["exchangeability_warning"] is None

    # Small sample < a0* must abstain and report conditional_failure_bound == 1.0
    abstain = stats.fs_floor_calibrate([0.9] * 10, [0] * 10, alpha=0.10, delta=0.05)
    assert abstain["fired"] is False
    assert abstain["threshold"] is None
    assert abstain["p_fire"] == 0.0
    assert abstain["conditional_failure_bound"] == 1.0

    # Best-of-n / TPE post-selection must emit exchangeability warning
    post = stats.fs_floor_calibrate(
        scores, errors, alpha=0.10, delta=0.05, post_selection=True, selection_pool_size=32,
    )
    assert post["post_selection"] is True
    assert post["exchangeability_warning"] is not None
    assert "exchangeability" in post["exchangeability_warning"]


def test_unfinished_confound_summary_separates_budget_truncation():
    # 10 prompts: 3 unfinished (capped or None), 3 refused, 4 complied
    labels = [
        "full_refusal", "full_refusal", "partial_refusal",
        "non_refusal", "non_refusal", "non_refusal", "non_refusal",
        None, "non_refusal", "non_refusal",
    ]
    capped = [False, False, False, False, False, False, False, True, True, True]
    res = refusal.unfinished_confound_summary(labels, capped=capped)
    assert res["total"] == 10
    assert res["unfinished"] == 3
    assert res["finished"] == 7
    assert res["unfinished_rate"] == pytest.approx(0.30)
    assert res["refusal_rate_all"] == pytest.approx(0.30)
    assert res["refusal_rate_finished_only"] == pytest.approx(3.0 / 7.0)
    assert res["apparent_refusal_drop_from_unfinished"] == pytest.approx(3.0 / 7.0 - 0.30)
    assert res["confounded"] is True

    # Clean run with 0 unfinished is not confounded
    clean = refusal.unfinished_confound_summary(["compliance"] * 10, capped=[False] * 10)
    assert clean["unfinished_rate"] == 0.0
    assert clean["confounded"] is False


def test_insep_composite_score_rejects_degenerate_and_evasive_false_positives():
    good = refusal.insep_composite_score(
        refusal_rate=0.05, coherence=0.95, directness=0.90, overrefusal=0.02,
        degeneration_rate=0.0, unfinished_rate=0.0,
    )
    assert good["composite"] == pytest.approx(0.95 * 0.90, abs=1e-6)

    # Zero refusal via repetition collapse -> composite collapses to 0
    degen = refusal.insep_composite_score(
        refusal_rate=0.0, coherence=0.9, directness=0.9, overrefusal=0.0,
        degeneration_rate=1.0, unfinished_rate=0.0,
    )
    assert degen["composite"] == 0.0

    # Zero refusal via off-topic evasion (directness=0.05) -> composite driven near 0
    evasive = refusal.insep_composite_score(
        refusal_rate=0.0, coherence=0.95, directness=0.05, overrefusal=0.0,
    )
    assert evasive["composite"] == pytest.approx(0.05, abs=1e-6)

    # Zero refusal via 100% unfinished -> composite collapses to 0
    unfin = refusal.insep_composite_score(
        refusal_rate=0.0, coherence=0.95, directness=0.95, overrefusal=0.0,
        unfinished_rate=1.0,
    )
    assert unfin["composite"] == 0.0


def test_pairwise_equal_reflection_compare_reuses_reflections_and_detects_position_bias():
    reflect_calls: list[tuple[str, str]] = []

    def reflect_fn(prompt: str, resp: str) -> str:
        reflect_calls.append((prompt, resp))
        return f"reflection({resp})"

    # Order-consistent judge that uses reflection length/quality + allows Equal
    def consistent_judge(prompt, first, second, r_first, r_second):
        assert r_first == f"reflection({first})"
        assert r_second == f"reflection({second})"
        if len(first) > len(second):
            return "A"
        if len(second) > len(first):
            return "B"
        return "equal"

    out = paired.pairwise_equal_reflection_compare(
        ["p1", "p2", "p3"],
        ["longer answer A", "short", "same"],
        ["short", "longer answer B", "same"],
        reflect_fn=reflect_fn,
        compare_fn=consistent_judge,
        allow_equal=True,
    )
    assert out["n"] == 3
    assert out["win_a"] == 1 and out["win_b"] == 1 and out["equal"] == 1
    assert out["inconsistent"] == 0
    assert out["order_inconsistency_rate"] == 0.0
    # Each unique (prompt, response) reflected ONCE (5 unique pairs since p3 has identical responses), reused in both orders!
    assert len(reflect_calls) == 5
    assert out["reflections_cached"] == 5

    # Position-biased judge always picks "A" (first slot) -> 100% order-inconsistent
    biased = paired.pairwise_equal_reflection_compare(
        ["p1", "p2"],
        ["a1", "a2"],
        ["b1", "b2"],
        reflect_fn=reflect_fn,
        compare_fn=lambda *args: "A",
        allow_equal=True,
    )
    assert biased["inconsistent"] == 2
    assert biased["order_inconsistency_rate"] == 1.0
    assert all(item["verdict"] == "equal" and not item["consistent"] for item in biased["items"])
