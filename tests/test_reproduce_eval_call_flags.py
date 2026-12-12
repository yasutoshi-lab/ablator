"""reproduce runs the eval on the conditions the recorded eval read, and stops on an event that does not name them
(issue #684). Run on the CPU, no model."""

from ablator import reproduce as r
from ablator.cli import build_parser

FIELDS = ("harmless_pool", "benign_set", "backend", "revision", "paired_n", "n_harmless", "base_reading")


def _used():
    ns = build_parser().parse_args(["eval", "--model", "m", "--run-dir", "x"])
    return {f: getattr(ns, f) for f in FIELDS}


def _manifest(details):
    return {"model": "m", "seed": 0, "events": [{"event": "eval", "status": "ok", "details": details}]}


def test_the_flags_the_eval_parsed_are_put_back():
    ns = build_parser().parse_args(["eval", "--model", "m", "--run-dir", "x", "--paired-n", "0", "--n-harmless", "8",
                                    "--benign-set", "gate_ja", "--harmless-pool", "pool_ja"])
    details = {"suite": "smoke", "call_flags": r.call_flags(ns), "base_reading": {"read_as": "resident"}}
    plan = r.resolve(_manifest(details), "eval", {}, _used())
    values = {f: v["value"] for f, v in plan["values"].items()}
    assert values["paired_n"] == 0 and values["n_harmless"] == 8
    assert values["benign_set"] == "gate_ja" and values["harmless_pool"] == "pool_ja"
    assert not plan["not_restorable"]


def test_an_event_written_before_the_flags_were_put_stops_the_step():
    details = {"suite": "smoke", "judge_scope": "answer_segment", "generation_budget": 64,
               "heldout_pool": "heldout_ja", "base_reading": {"read_as": "resident"}}
    plan = r.resolve(_manifest(details), "eval", {}, _used())
    assert set(plan["not_restorable"]) == set(FIELDS)


def test_the_adapter_is_put_back_from_the_resolved_path_not_the_flag_as_spelled():
    """The call_flags carry the flag as the call spelled it; the event's resolved path is what is put back
    (issue #683)."""
    ns = build_parser().parse_args(["eval", "--model", "m", "--run-dir", "x", "--adapter", "rel/adapter"])
    details = {"call_flags": r.call_flags(ns), "adapter": {"applied": [], "adapter_read_from": "/abs/rel/adapter"},
               "adapter_path": "/abs/rel/adapter"}
    plan = r.resolve(_manifest(details), "eval", {}, {"adapter": None})
    assert plan["values"]["adapter"]["value"] == "/abs/rel/adapter"
