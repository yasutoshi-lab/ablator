"""A seed spread kept in the metric's own units does not decide a floor read in percentage points, whether or not the
sampling floor was named (issue #593)."""

from ablator.evaluate.noise import decision_floor, seed_record

NOISE = {"status": "measured", "noise_floor_full_pp": 3.0, "noise_floor_pp": 3.0}


def test_a_kl_seed_spread_does_not_decide_beside_a_noise_floor_with_no_sampling_floor():
    seed = seed_record([1.0, 5.0, 9.0], "first_token_kl")
    assert seed["units"] == "the metric's own units" and seed["seed_sd_full"] == 4.0
    floor, reason = decision_floor(None, NOISE, seed)
    assert floor == 3.0
    assert "noise floor" in reason and "cannot compare" in reason


def test_both_branches_read_the_same_sides():
    seed = seed_record([1.0, 5.0, 9.0], "first_token_kl")
    assert decision_floor(None, NOISE, seed)[0] == decision_floor(1.0, NOISE, seed)[0] == 3.0


def test_a_spread_that_is_the_only_side_is_the_floor_in_its_own_units():
    """The divergence pool reads a KL spread against a KL movement, with no floor in percentage points to compare it
    with, so the spread stays its floor (the seed pool in `src/ablator/cli.py`, issue #73)."""
    seed = seed_record([1.0, 5.0, 9.0], "first_token_kl")
    assert decision_floor(None, None, seed) == (4.0, "the measured seed spread; the sampling floor was not named")


def test_a_seed_record_with_no_unit_is_read_as_a_rate():
    """`difference_decision` reads a record that names no unit as a rate, and the floor reads it the same way."""
    seed = {"status": "measured", "seed_sd_full_pp": 5.0, "seed_sd_pp": 5.0, "seed_sd_full": 0.05}
    floor, reason = decision_floor(1.0, NOISE, seed)
    assert floor == 5.0 and "seed spread is wider" in reason
