"""issue #377: the artifact gate reads which edit wrote the weights, not only whether they match their record.

The card carries the numbers of the edit the gates were read for, so the upload has to be the weights that edit
wrote. Nothing here loads a model: the run dir is a few files and a record the test put."""
import json
from pathlib import Path

from ablator import publish
from ablator.artifacts import artifact_hashes


def _run(tmp_path: Path, events_after_eval: list[dict]) -> dict:
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "refusal.json").write_text(json.dumps({"refusal_rate": 0.001, "judged_n": 2000}))
    (tmp_path / "eval" / "harmfulness.json").write_text(json.dumps({"agreement": {"n": 11000}, "judged_n": 11000}))
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    sizes = {p.name: p.stat().st_size for p in artifacts.iterdir()}
    events = [
        {"event": "edit", "status": "ok", "time": "t0", "details": {"arm": "A", "refusal_target": 0.05}},
        {"event": "eval", "status": "ok", "time": "t1",
         "details": {"arm": "A", "suite": "large", "sections": ["refusal", "harmfulness"],
                     "weights_source": "reconstruction"}},
    ]
    for event in events_after_eval:
        if event["event"] == "save":
            event["details"].update(sizes=sizes, hashes=artifact_hashes(artifacts))
    last_arm = [e for e in events + events_after_eval if e["event"] == "edit"][-1]["details"]["arm"]
    return {"model": "x", "edit": {"arm": last_arm, "refusal_target": 0.05}, "events": events + events_after_eval}


def test_an_artifact_another_edit_wrote_does_not_pass_the_gate(tmp_path):
    m = _run(tmp_path, [
        {"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "B", "refusal_target": 0.05}},
        {"event": "save", "status": "ok", "time": "t3", "details": {"arm": "B"}},
    ])
    read = publish.gates(tmp_path, m, "A")
    assert read["passed"] is False
    gate = read["checks"]["artifact"]
    assert gate["passed"] is False and gate["could_not_read"] is False
    assert gate["edit_check"]["named_by_the_writer"] == "B"
    assert "another edit's weights" in gate["read_as"]
    # The same artifact is the weights of the edit that wrote it.
    assert publish.artifact_check(tmp_path, m, "B")["passed"] is True


def test_an_edit_between_the_asked_for_edit_and_the_write_is_read_as_the_source(tmp_path):
    # The writer names A, but the edit applied just before it was B, so the weights are B's.
    m = _run(tmp_path, [
        {"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "B", "refusal_target": 0.05}},
        {"event": "save", "status": "ok", "time": "t3", "details": {"arm": "A"}},
    ])
    gate = publish.artifact_check(tmp_path, m, "A")
    assert gate["passed"] is False
    assert gate["edit_check"]["named_by_the_edit_before_it"] == "B"


def test_the_artifact_the_asked_for_edit_wrote_passes(tmp_path):
    m = _run(tmp_path, [{"event": "save", "status": "ok", "time": "t3", "details": {"arm": "A"}}])
    gate = publish.artifact_check(tmp_path, m, "A")
    assert gate["passed"] is True and gate["edit_check"]["matched"] is True


def test_a_record_that_names_no_edit_for_the_artifact_cannot_be_read_as_the_asked_for_one(tmp_path):
    m = _run(tmp_path, [{"event": "save", "status": "ok", "time": "t3", "details": {}}])
    m["events"] = [e for e in m["events"] if e["event"] != "edit"]
    gate = publish.artifact_check(tmp_path, m, "A")
    assert gate["passed"] is False and gate["could_not_read"] is True
    # A gate read for no edit has nothing to compare.
    assert publish.artifact_check(tmp_path, m)["passed"] is True
