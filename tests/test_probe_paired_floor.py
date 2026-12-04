"""The probe's base-to-edited gap is decided on the Bonferroni-corrected floor it records, not on the uncorrected
95% interval (issue #275). The scores are lists, so no model is weighed."""

from __future__ import annotations

from ablator.extract.probe import probe_row


def _row(gap, m_tests):
    n = len(gap)
    labels = [i % 2 == 0 for i in range(n)]
    base = [0.0] * n
    return probe_row("final_token", [0] * n, labels, base, gap, [0.0] * n, [0.0] * n, seed=0, n_resamples=2000,
                     m_tests=m_tests)["paired_gap"]


def test_a_gap_inside_the_corrected_floor_is_not_decided():
    # Mean 0.4 with a spread of 1: the 95% interval leaves 0 out, the floor corrected for six tests does not.
    gap = [1.4, -0.6] * 15
    paired = _row(gap, m_tests=6)
    assert paired["ci_95"][0] > 0
    assert abs(paired["mean"]) < paired["floor"]
    assert paired["decidable"] is False


def test_a_gap_past_the_corrected_floor_is_decided():
    gap = [2.4, 0.4] * 15
    paired = _row(gap, m_tests=6)
    assert abs(paired["mean"]) > paired["floor"]
    assert paired["decidable"] is True
