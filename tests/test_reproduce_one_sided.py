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
    assert reproduce.last_event(original, "eval", reading_only=True) == {"refusal_rate": 0.1}


def test_an_edit_that_chose_nothing_keeps_its_inputs_and_its_reading():
    """PR #361 review round 1: the inputs a reproduction restores come from the last call, and a search that chose
    nothing took a reading."""
    manifest = _manifest(("edit", "ok", {"rank": 4, "seed": 1}), ("edit", "not applied", {"rank": 2, "seed": 9}))
    assert reproduce.last_event(manifest, "edit")["seed"] == 9
    assert reproduce.last_event(manifest, "edit", reading_only=True)["seed"] == 9
    refused = _manifest(("edit", "ok", {"seed": 1}), ("edit", "refused", {"seed": 9}))
    assert reproduce.last_event(refused, "edit")["seed"] == 9
    assert reproduce.last_event(refused, "edit", reading_only=True)["seed"] == 1


def test_the_cuda_build_and_the_vllm_version_change_the_reading():
    info = environment.collect()
    assert "torch_cuda" in info and "vllm" in info
    base = dict(info)
    for field, other in (("vllm", "0.0.1-other"), ("torch_cuda", "0.0-other")):
        changed = {**base, field: other}
        read = environment.diff(base, changed)
        assert read["severity"] == "changes_the_reading" and field in read["changes_the_reading"]
