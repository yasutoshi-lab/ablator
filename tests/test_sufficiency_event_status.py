"""Issue #388: the card reads the last sufficiency call that finished, and names a later one that did not."""

from ablator.report import claim_types

OK = {"event": "sufficiency", "status": "ok", "time": "t1", "details": {
    "arm": "a", "op": "addition",
    "sides": {"arm": {"rate": 0.5, "judged_n": 50}, "base": {"rate": 0.1, "judged_n": 50}},
    "claim": {"claim": True, "against_base": {"arm": {"movement_pp": 40, "floor_pp": 10}}}}}
ERR = {"event": "sufficiency", "status": "error", "time": "t2", "details": {"arm": "a", "reason": "no direction file"}}


def test_a_failed_call_does_not_hide_the_measurement_before_it():
    alone = claim_types({"events": [OK]}, "a")["sufficiency"]
    after = claim_types({"events": [OK, ERR]}, "a")["sufficiency"]
    assert alone["status"] == after["status"] == "measured"
    assert after["measurement"] == alone["measurement"]
    assert after["failed_call"] == {"time": "t2", "status": "error", "arm": "a", "reason": "no direction file"}
    assert "failed_call" not in alone


def test_the_default_path_reads_the_last_finished_call_too():
    entry = claim_types({"events": [OK, ERR]})["sufficiency"]
    assert entry["status"] == "measured"
    assert entry["failed_call"]["reason"] == "no direction file"


def test_a_failure_before_the_measurement_is_not_named():
    entry = claim_types({"events": [ERR, OK]}, "a")["sufficiency"]
    assert entry["status"] == "measured" and "failed_call" not in entry


def test_a_failure_of_another_arm_is_not_read_for_the_named_arm():
    other = {**ERR, "details": {"arm": "b", "reason": "no layer count"}}
    entry = claim_types({"events": [OK, other]}, "a")["sufficiency"]
    assert entry["status"] == "measured" and "failed_call" not in entry


def test_a_failure_with_no_measurement_is_named_on_every_path():
    """PR #427 review round 1: a first call that failed left the side unmeasured through an earlier return."""
    for arm in ("a", None):
        entry = claim_types({"events": [ERR]}, arm)["sufficiency"]
        assert entry["status"] == "unmeasured"
        assert entry["failed_call"]["reason"] == "no direction file"


def test_a_failure_on_the_default_path_names_its_own_arm(tmp_path):
    """PR #427 review round 2: arm B's failure under arm A's measurement is named as B's."""
    other = {**ERR, "details": {"arm": "b", "reason": "no layer count"}}
    entry = claim_types({"events": [OK, other]})["sufficiency"]
    assert entry["arm"] == "a"
    assert entry["failed_call"]["arm"] == "b"
