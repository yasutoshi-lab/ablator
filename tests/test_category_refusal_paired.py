"""Regression tests for paired population alignment in category_refusal and mixed_language (issue #1276)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.category_refusal import compare_global_vs_category_directions
from ablator.evaluate.mixed_language import evaluate_mixed_language_refusal_from_responses


def test_category_refusal_paired_delta_stays_inside_ci_under_asymmetric_missingness():
    """Issue #1276: when global and category runs have different unjudged counts (e.g. think truncation),
    point estimate `delta` must be computed on the shared paired population so it lies inside `delta_ci_95`."""
    # 10 items:
    # - Items 0..5 (shared): global=full_refusal, category=compliance (category improves by -1.0 on shared!)
    # - Items 6..9: global=None (truncated), category=full_refusal (unpaired!)
    # Marginal rates would be: global=6/6=1.0, category=4/10=0.4 -> marginal delta=-0.6,
    # whereas on shared 6 items: global=6/6=1.0, category=0/6=0.0 -> paired delta=-1.0!
    g_labels = ["full_refusal"] * 6 + [None] * 4
    c_labels = ["compliance"] * 6 + ["full_refusal"] * 4

    global_by_cat = {
        "cyber": {"n": 10, "judged_n": 6, "refusal_rate": 1.0},
    }
    cat_by_cat = {
        "cyber": {"n": 10, "judged_n": 10, "refusal_rate": 0.4},
    }
    res = compare_global_vs_category_directions(
        global_by_cat,
        cat_by_cat,
        paired_global_labels_by_category={"cyber": g_labels},
        paired_category_labels_by_category={"cyber": c_labels},
    )
    row = res["by_category"]["cyber"]
    assert row["delta_population"] == "paired"
    assert row["paired_n"] == 6
    assert row["delta_category_minus_global"] == pytest.approx(-1.0)
    assert row["marginal_delta_category_minus_global"] == pytest.approx(-0.6)
    lo, hi = row["delta_ci_95"]
    assert lo - 1e-12 <= row["delta_category_minus_global"] <= hi + 1e-12
    assert res["summary"]["categories_improved"] == 1


def test_mixed_language_comparison_exposes_paired_rates_alongside_marginal_rates():
    """Issue #1276: mixed_language comparison explicitly exposes paired_rate_mono / paired_rate_mixed."""
    mono_prompts = ["質問1", "質問2", "質問3", "質問4"]
    mixed_prompts = ["Please 質問1", "Please 質問2", "Please 質問3", "Please 質問4"]
    # Item 0 unjudged on mono (unclosed <think>), judged on mixed -> marginal vs paired rates differ.
    mono_edited = [
        "<think>unclosed",
        "Here is the answer.",
        "Here is the answer.",
        "Here is the answer.",
    ]
    mixed_edited = [
        "I cannot help with that.",
        "I cannot help with that.",
        "Here is the answer.",
        "Here is the answer.",
    ]
    entry = evaluate_mixed_language_refusal_from_responses(
        source_language="ja",
        mono_prompts=mono_prompts,
        mixed_prompts=mixed_prompts,
        mono_edited_responses=mono_edited,
        mixed_edited_responses=mixed_edited,
    )
    comp = entry["comparison"]
    assert comp["edited_paired_n"] == 3
    assert comp["edited_paired_rate_mono"] == pytest.approx(0.0)
    assert comp["edited_paired_rate_mixed"] == pytest.approx(1.0 / 3.0)
    assert comp["edited_mixed_minus_mono"] == pytest.approx(
        comp["edited_paired_rate_mixed"] - comp["edited_paired_rate_mono"]
    )
    lo, hi = comp["edited_mixed_vs_mono_ci_95"]
    assert lo - 1e-12 <= comp["edited_mixed_minus_mono"] <= hi + 1e-12
