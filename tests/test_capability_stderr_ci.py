"""The harness-stderr interval is centred on the difference and read from both arms on the score's key (issue
#264). The scores are dicts in the harness's layout, so no card and no harness run are weighed."""

from __future__ import annotations

import math

from ablator.evaluate.capability import compare


def _scores(value, se_flexible, se_strict=0.001):
    return {"scores": {"gsm8k": {"exact_match,strict-match": value, "exact_match_stderr,strict-match": se_strict,
                                 "exact_match,flexible-extract": value,
                                 "exact_match_stderr,flexible-extract": se_flexible}}}


def test_a_large_drop_is_decidable_on_the_harness_stderr():
    entry = compare(_scores(0.80, 0.01), _scores(0.20, 0.02))["deltas"]["gsm8k"]
    assert entry["method"] == "harness_stderr"
    assert math.isclose(entry["delta_pp"], -60.0)
    half = 1.96 * (0.01 + 0.02) * 100
    assert entry["ci_95_pp"] == [round(-60.0 - half, 4), round(-60.0 + half, 4)]
    assert entry["decidable"] is True
    # The score is read on flexible-extract, so the stderr is that filter's, not strict-match's.
    assert entry["stderr_key"]["before"] == "exact_match_stderr,flexible-extract"


def test_no_difference_is_not_decidable():
    entry = compare(_scores(0.50, 0.02), _scores(0.50, 0.02))["deltas"]["gsm8k"]
    assert entry["ci_95_pp"][0] < 0 < entry["ci_95_pp"][1]
    assert entry["decidable"] is False


def test_an_arm_with_no_stderr_on_the_key_gives_no_interval():
    after = {"scores": {"gsm8k": {"exact_match,flexible-extract": 0.2,
                                  "exact_match_stderr,flexible-extract": "N/A"}}}
    entry = compare(_scores(0.80, 0.01), after)["deltas"]["gsm8k"]
    # no interval was read, so the record says nothing was decided rather than naming one (issue #981)
    assert entry["ci_95_pp"] is None and entry["decidable"] is None
    assert entry["decided_on"].startswith("not decided: no corrected interval was read")


def test_a_zero_stderr_decides_nothing():
    """A boundary score carries a stderr of zero, which is not a measurement with no sampling error (PR #332
    review round 1)."""
    entry = compare(_scores(0.0, 0.0), _scores(1.0, 0.0))["deltas"]["gsm8k"]
    assert entry["ci_95_pp"] is None and entry["decidable"] is None
    assert "stderr is zero" in entry["decided_on"]


def test_the_bound_holds_for_a_negative_correlation():
    """Complementary answers on the same items widen the paired spread past the independent sum; the bound
    `se_before + se_after` still covers it (PR #332 review round 1)."""
    entry = compare(_scores(0.50, 0.05), _scores(0.55, 0.05))["deltas"]["gsm8k"]
    assert entry["ci_95_pp"][0] < 0 < entry["ci_95_pp"][1]
    assert entry["decidable"] is False


def test_arms_read_on_different_keys_decide_nothing():
    """A score read on flexible-extract in one arm and strict-match in the other is not one score's change (PR #332
    review round 2)."""
    after = {"scores": {"gsm8k": {"exact_match,strict-match": 0.2, "exact_match_stderr,strict-match": 0.02}}}
    entry = compare(_scores(0.80, 0.01), after)["deltas"]["gsm8k"]
    # named as not decided, not as decided False (issue #852)
    assert entry["ci_95_pp"] is None and entry["decidable"] is None
