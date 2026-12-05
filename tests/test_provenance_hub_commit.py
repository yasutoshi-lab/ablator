"""issue #290: a hub model is loaded from the commit the record names, and the snapshot's files are hashed.

The hub, the cache and the load are replaced by fakes the test answers with, so nothing is downloaded and no card
is needed."""
import hashlib
from types import SimpleNamespace

import huggingface_hub

from ablator import provenance

SHA = "a" * 40


def _fakes(monkeypatch, tmp_path, snapshot):
    loads = []

    class Api:
        def model_info(self, source, revision=None):
            return SimpleNamespace(sha=SHA)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)

    def load(source, revision, **kwargs):
        loads.append(revision)
        return SimpleNamespace(config=SimpleNamespace(architectures=["X"])), SimpleNamespace()

    monkeypatch.setattr(provenance, "load_model_and_tokenizer", load)
    monkeypatch.setattr(provenance, "largest_shard_file", lambda source, revision=None: None)
    monkeypatch.setattr(provenance, "loader_record", lambda model, named_by: {"resolved_class": "X"})
    monkeypatch.setattr(provenance, "check_tokenizer_and_template", lambda model, tokenizer: {})
    asked = []

    def source_dir(source, revision=None):
        asked.append(revision)
        return (snapshot, "the cache entry") if snapshot is not None else (None, "the cache could not answer")

    monkeypatch.setattr(provenance, "shard_source_dir", source_dir)
    return loads, asked


def test_the_load_reads_the_resolved_commit_and_the_snapshot_is_hashed(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").write_bytes(b"weights")
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    loads, asked = _fakes(monkeypatch, tmp_path, snapshot)
    info = provenance.verify("org/model", "main", device="cpu")
    assert loads == [SHA] and asked == [SHA]
    assert info["revision"] == SHA and info["loaded_revision"] == SHA
    assert info["weight_files"] == {"model.safetensors": hashlib.sha256(b"weights").hexdigest()}
    assert info["file_hashes"] == {"tokenizer.json": hashlib.sha256(b"{}").hexdigest()}


def test_a_snapshot_the_cache_cannot_answer_is_named_as_not_read(tmp_path, monkeypatch):
    _fakes(monkeypatch, tmp_path, None)
    info = provenance.verify("org/model", "main", device="cpu")
    assert info["weight_files"] is None
    assert info["hashes_read_from"] == "the cache could not answer"
