"""An export or save that stopped before it wrote is not a failed write: the card's attribution and the readers that
check the directory read one rule on one record (issue #857). CPU only, on events the test writes."""

import pytest

from ablator.artifacts import failed_write_after_record, write_failed

FAILED = "a write failed after the last successful write"


def _events(extra):
    return [{"event": "edit", "status": "ok", "details": {"arm": "a"}},
            {"event": "export", "status": "ok", "details": {"arm": "a"}}, *extra]


def _reading(events):
    from ablator.report import _behavioural_reading

    payload = {"refusal_rate": 0.1, "judged_n": 10, "base": {"refusal_rate": 0.9, "judged_n": 10},
               "measured_by": {"events_before": len(events), "arm": "a", "weights_source": "artifact"}}
    return _behavioural_reading({"events": events}, {"refusal": payload}, "a", True, artifact_present=True)[1] or ""


@pytest.mark.parametrize("stopped", [
    {"event": "export", "status": "refused",
     "details": {"path": "artifacts", "method": "shard by shard", "loaded_by_this_call": False}},
    {"event": "export", "status": "error", "details": {"method": "shard by shard", "loaded_by_this_call": False,
                                                       "reason": "no shard was read"}},
    {"event": "save", "status": "refused", "details": {"reason": "an edit ran after the artifact"}},
])
def test_a_call_that_stopped_before_it_wrote_leaves_the_attribution(stopped):
    events = _events([stopped])
    assert not write_failed(stopped)
    assert FAILED not in _reading(events)
    assert failed_write_after_record({"events": events}) == {}


def test_a_failed_write_that_left_files_still_stops_the_attribution():
    failed = {"event": "export", "status": "error", "details": {"hashes": {"model.safetensors": "abc"}}}
    events = _events([failed])
    assert write_failed(failed)
    assert FAILED in _reading(events)
    assert failed_write_after_record({"events": events}) == failed


def test_a_failed_write_that_measured_no_file_is_still_a_write():
    """A write that failed halfway measured the directory and found nothing: it still ran there (issue #70)."""
    failed = {"event": "save", "status": "error", "details": {"error": "disk full", "sizes": {}}}
    assert write_failed(failed)
    assert FAILED in _reading(_events([failed]))
