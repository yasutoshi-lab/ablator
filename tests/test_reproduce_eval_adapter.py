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


def test_an_eval_that_read_an_adapter_is_not_replayed_where_an_artifact_would_be_read_first(tmp_path, monkeypatch):
    """eval reads an artifact before the adapter flag, so a replay on a run dir that holds one would measure other
    weights; the step is stopped (PR #752 review round 5)."""
    from ablator import environment
    from ablator import manifest as manifest_mod
    from ablator.cli import main

    original = tmp_path / "original"
    manifest = manifest_mod.init_manifest(original, model="test-model", config="test-config", seed=7,
                                          environment={"torch": "test-named"})
    # An eval event that puts the flags its call parsed, so the step is not stopped for want of them (issue #684).
    from ablator.cli import build_parser
    flags = r.call_flags(build_parser().parse_args(["eval", "--model", "test-model", "--run-dir", "x",
                                                    "--adapter", "/runs/x/adapter"]))
    # The record holds an edit, so the reproduce run runs it, and it leaves an artifact (issue #990).
    manifest_mod.append_event(original, manifest, "edit")
    manifest_mod.append_event(original, manifest, "eval", weights_source="adapter", adapter=READING,
                              adapter_path="/runs/x/adapter", call_flags=flags)
    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})
    second = tmp_path / "second"
    ran: list[str] = []

    def run(step):
        def fn(ns):
            ran.append(step)
            if step == "edit":
                (second / "artifacts").mkdir(exist_ok=True)
                (second / "artifacts" / "model.safetensors").write_bytes(b"x")
            return 0
        return fn

    for step in r.PIPELINE_STEPS:
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", run(step))
    main(["reproduce", "--run-dir", str(original), "--into", str(second)])
    assert "eval" not in ran
    event = manifest_mod.load(second)["events"][-1]["details"]
    eval_step = [s for s in event["steps"] if s["step"] == "eval"][0]
    assert eval_step["status"] == "stopped" and "issue #683" in eval_step["reason"]
