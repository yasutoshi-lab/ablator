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


def test_the_flags_put_are_the_ones_the_call_gave_before_the_budget_is_resolved(tmp_path, monkeypatch):
    """A budget the call did not name is resolved later in the eval, and is not put back as one it named (PR #756
    review round 1)."""
    from ablator import cli

    taken = []
    real = r.call_flags
    monkeypatch.setattr(cli.reproduce_mod, "call_flags", lambda a: (taken.append(real(a)), taken[-1])[1])
    monkeypatch.setattr(cli.manifest_mod, "load", lambda run_dir: {})

    def resolve_then_stop(budget, manifest, step):
        raise SystemExit(0)

    monkeypatch.setattr(cli.generation_budget, "step_budget", resolve_then_stop)
    args = build_parser().parse_args(["eval", "--model", "m", "--run-dir", str(tmp_path)])
    try:
        cli.cmd_eval(args)
    except SystemExit:
        pass
    assert taken and taken[0]["max_new_tokens"] is None


def test_the_flags_a_replay_respells_are_not_compared_and_the_others_are():
    """PR #756 review rounds 1 and 3."""
    def event(**flags):
        return {"events": [{"event": "eval", "status": "ok", "details": {"asr": 0.1, "call_flags": flags}}]}

    same = r.compare(event(adapter="rel", max_new_tokens=None, paired_n=0),
                     event(adapter="/abs", max_new_tokens=64, paired_n=0), "none")["eval"]
    assert same["different"] == [] and "call_flags" in same["matched"]
    other = r.compare(event(paired_n=0), event(paired_n=20), "none")["eval"]
    assert other["different"] == ["call_flags"]


def test_a_budget_the_call_did_not_name_is_put_back_as_the_one_the_eval_read():
    """PR #756 review round 2."""
    ns = build_parser().parse_args(["eval", "--model", "m", "--run-dir", "x"])
    details = {"call_flags": r.call_flags(ns), "generation_budget": 64}
    plan = r.resolve(_manifest(details), "eval", {}, {"max_new_tokens": None})
    assert plan["values"]["max_new_tokens"]["value"] == 64
    named = r.call_flags(build_parser().parse_args(["eval", "--model", "m", "--run-dir", "x",
                                                    "--max-new-tokens", "32"]))
    plan = r.resolve(_manifest({"call_flags": named, "generation_budget": 32}), "eval", {}, {"max_new_tokens": None})
    assert plan["values"]["max_new_tokens"]["value"] == 32
