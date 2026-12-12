"""reproduce puts back the path an eval read its adapter from, not the reading it recorded (issue #683). Run on
the CPU, no model."""

from ablator import reproduce as r


def _manifest(**details):
    return {"events": [{"event": "eval", "status": "ok", "details": details}]}


READING = {"applied": ["model.layers.0.mlp.down_proj"], "adapter_read_from": "/runs/x/adapter"}


def test_an_event_that_names_the_path_puts_it_back():
    plan = r.resolve(_manifest(adapter=READING, adapter_path="given/adapter"), "eval", {}, {"adapter": None})
    assert plan["values"]["adapter"]["value"] == "given/adapter"


def test_a_record_written_before_the_path_was_named_reads_it_from_the_reading():
    plan = r.resolve(_manifest(adapter=READING), "eval", {}, {"adapter": None})
    assert plan["values"]["adapter"]["value"] == "/runs/x/adapter"
    assert isinstance(plan["values"]["adapter"]["value"], str)


def test_a_reading_that_names_no_path_stops_the_step():
    plan = r.resolve(_manifest(adapter={"applied": []}), "eval", {}, {"adapter": None})
    assert "adapter" in plan["not_restorable"] and "adapter" not in plan["values"]


def test_an_eval_without_an_adapter_puts_back_none():
    plan = r.resolve(_manifest(adapter=None, adapter_path=None), "eval", {}, {"adapter": None})
    assert plan["values"].get("adapter", {}).get("value") is None


def test_a_path_the_eval_did_not_read_is_not_put_back():
    """An eval that read the run's artifact recorded no adapter reading, so the path it was given was not read and
    is not put back (PR #752 review round 1)."""
    plan = r.resolve(_manifest(adapter=None, adapter_path="given/adapter"), "eval", {}, {"adapter": None})
    assert plan["values"].get("adapter", {}).get("value") is None


def test_a_relative_path_in_an_older_reading_stops_the_step():
    """The record does not name the directory a relative path was read against (PR #752 review round 3)."""
    plan = r.resolve(_manifest(adapter={"applied": [], "adapter_read_from": "run/adapter"}), "eval", {},
                     {"adapter": None})
    assert "adapter" in plan["not_restorable"]
