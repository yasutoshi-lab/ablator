"""Whether a gap between two candidates is a decision is read on both rates and both counts (issue #687). Run on the
CPU, no model."""

from tests.test_scorer_objective import make_search, trial


def _decide(best, runner_up, m_tests=65):
    s = make_search()
    return s._margin_decision([best, runner_up], lambda t: t, lambda t: (t["kl"],), m_tests)


def test_a_one_item_gap_against_a_runner_up_at_the_ceiling_is_not_a_decision():
    decision = _decide(trial(0, refusal_rate=31 / 32, judged_n=32, kl=0.01),
                       trial(1, refusal_rate=1.0, judged_n=32, kl=0.02))
    assert decision["floor"] > 0
    assert decision["decidable_after_correction"] is False
    assert decision["decided_at"] == "tie_break"


def test_the_runner_up_is_read_on_its_own_count():
    decision = _decide(trial(0, refusal_rate=0.0, judged_n=32, kl=0.01),
                       trial(1, refusal_rate=0.5, judged_n=4, kl=0.02))
    assert decision["n_runner_up"] == 4
    # With the runner-up read on 4 items the gap of 0.5 is inside the floor; read on 32 it would clear it.
    assert decision["decidable_after_correction"] is False
