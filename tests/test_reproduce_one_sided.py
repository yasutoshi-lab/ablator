"""issue #291: reproduce names a field one side did not put, reads the last event that succeeded, and compares the
CUDA build and the vLLM version as part of the environment.

The records are dicts the test writes; nothing is loaded and no card is needed."""
from ablator import environment, reproduce


def _manifest(*events):
    return {"events": [{"event": e, "status": status, "details": details} for e, status, details in events]}


def test_a_field_only_one_side_put_is_not_counted_as_matched():
    original = _manifest(("eval", "ok", {"refusal_rate": 0.1, "asr": 0.2}))
    reproduced = _manifest(("eval", "ok", {"refusal_rate": 0.1}))
    step = reproduce.compare(original, reproduced, "same")["eval"]
    assert step["matched"] == ["refusal_rate"]
    assert step["not_compared"] == {"only_in_original": ["asr"], "only_in_reproduce": []}


def test_a_later_refused_or_failed_event_does_not_stand_in_for_the_one_that_succeeded():
    original = _manifest(("eval", "ok", {"refusal_rate": 0.1}), ("eval", "error", {"error": "boom"}))
    reproduced = _manifest(("eval", "ok", {"refusal_rate": 0.1}), ("eval", "refused", {"reason": "cited"}))
    step = reproduce.compare(original, reproduced, "same")["eval"]
    assert step["matched"] == ["refusal_rate"] and step["different"] == []
    assert reproduce.last_event(original, "eval") == {"refusal_rate": 0.1}


def test_the_inputs_restored_and_the_reading_compared_come_from_one_event():
    """PR #361 review rounds 1 and 2: a search that chose nothing took a reading and keeps its inputs; a refused or
    failed call is passed over for both, so a replay is judged against the reading its inputs produced."""
    manifest = _manifest(("edit", "ok", {"rank": 4, "seed": 1}), ("edit", "not applied", {"rank": 2, "seed": 9}))
    assert reproduce.last_event(manifest, "edit")["seed"] == 9
    assert reproduce.read_field(manifest, "edit", "seed")[0] == 9
    failed = _manifest(("edit", "ok", {"seed": 1}), ("edit", "error", {"seed": 9}))
    assert reproduce.last_event(failed, "edit")["seed"] == 1
    assert reproduce.read_field(failed, "edit", "seed")[0] == 1
