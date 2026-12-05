"""issue #294: an exact tie is decided by the trial's number, so trial 9 comes before trial 10."""
from ablator.edit import scorers


def test_trial_nine_orders_before_trial_ten_on_an_exact_tie():
    rule = {"reads": "kl", "direction": "min"}
    trials = [{"trial_id": 10, "kl": 0.5}, {"trial_id": 9, "kl": 0.5}, {"trial_id": "11", "kl": 0.5}]
    ordered = sorted(trials, key=lambda t: scorers.rule_key(t, rule))
    assert [t["trial_id"] for t in ordered] == [9, 10, "11"]


def test_an_id_that_is_not_a_number_orders_behind_the_numbered_ones():
    assert scorers.trial_order(3) < scorers.trial_order("x")
    assert scorers.trial_order(None) > scorers.trial_order(100)
