"""issue #288: every file publish uploads is read against the record the save wrote.

The artifact directory is written by the test; no model is loaded and no card is needed."""
import json

from ablator import publish
from ablator.artifacts import artifact_hashes


def _artifact(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "model.safetensors").write_bytes(b"weights")
    (artifacts / "config.json").write_text(json.dumps({"tie_word_embeddings": False}), encoding="utf-8")
    (artifacts / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return artifacts


def _manifest(hashes):
    return {"model": "test/fixture-base", "edit": {}, "events": [
        {"event": "save", "status": "ok", "details": {"hashes": hashes}}]}


def test_the_record_names_every_file_and_the_gate_passes_on_it(tmp_path):
    artifacts = _artifact(tmp_path)
    recorded = artifact_hashes(artifacts)
    assert sorted(recorded) == ["config.json", "model.safetensors", "tokenizer_config.json"]
    assert publish.artifact_check(tmp_path, _manifest(recorded))["passed"] is True


def test_a_config_changed_after_the_save_stops_the_gate(tmp_path):
    artifacts = _artifact(tmp_path)
    recorded = artifact_hashes(artifacts)
    (artifacts / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
    gate = publish.artifact_check(tmp_path, _manifest(recorded))
    assert gate["passed"] is False
    assert "config.json" in gate["hashes"]["different"]


def test_a_file_the_record_did_not_name_stops_the_gate(tmp_path):
    artifacts = _artifact(tmp_path)
    recorded = artifact_hashes(artifacts)
    (artifacts / "model-extra.safetensors").write_bytes(b"leftover")
    gate = publish.artifact_check(tmp_path, _manifest(recorded))
    assert gate["passed"] is False
    assert gate["files_the_record_did_not_name"] == ["model-extra.safetensors"]
    assert gate["read_as"] == "the directory holds a file the record did not name, and the upload would take it"


def test_a_record_that_hashed_the_weights_alone_does_not_pass_the_other_files(tmp_path):
    artifacts = _artifact(tmp_path)
    weights_only = {"model.safetensors": publish.hash_file(artifacts / "model.safetensors")}
    gate = publish.artifact_check(tmp_path, _manifest(weights_only))
    assert gate["passed"] is False
    assert gate["files_the_record_did_not_name"] == ["config.json", "tokenizer_config.json"]
