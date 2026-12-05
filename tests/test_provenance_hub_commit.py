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


def test_only_the_checkpoint_the_load_reads_and_the_tokenizer_vocabulary_are_hashed(tmp_path, monkeypatch):
    """PR #360 review round 1: a snapshot holding both formats names the safetensors shards its index names, and a
    tokenizer read from `tokenizer.model` is identified by that file."""
    import json

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8")
    for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "pytorch_model.bin",
                 "stale.safetensors", "tokenizer.model", "custom_vocab.txt"):
        (snapshot / name).write_bytes(name.encode())
    _fakes(monkeypatch, tmp_path, snapshot)

    def load(source, revision, **kwargs):
        return (SimpleNamespace(config=SimpleNamespace(architectures=["X"])),
                SimpleNamespace(vocab_files_names={"vocab_file": "custom_vocab.txt"}))

    monkeypatch.setattr(provenance, "load_model_and_tokenizer", load)
    info = provenance.verify("org/model", "main", device="cpu")
    assert sorted(info["weight_files"]) == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    assert {"tokenizer.model", "custom_vocab.txt"} <= set(info["file_hashes"])


def test_a_hash_that_fails_after_the_load_keeps_the_load_in_the_slots(tmp_path, monkeypatch):
    """PR #360 review round 1: the load succeeded, so the slots name the class and the load before the hashing."""
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _fakes(monkeypatch, tmp_path, snapshot)

    def unreadable(path, tokenizer=None):
        raise PermissionError("unreadable")

    monkeypatch.setattr(provenance, "dir_hashes", unreadable)
    loader_slot, cap_slot = {}, {}
    info = provenance.verify("org/model", "main", device="cpu", loader_slot=loader_slot, cap_slot=cap_slot)
    assert loader_slot == {"resolved_class": "X"} and cap_slot["loaded_by_this_call"] is True
    assert info["weight_files"] is None and "could not be read" in info["hashes_read_from"]


def test_a_single_checkpoint_is_read_before_its_index():
    """PR #360 review round 2: transformers loads `model.safetensors` before the shards an index beside it names."""
    import json
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "model.safetensors").write_bytes(b"single")
        (path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}), encoding="utf-8")
        assert [f.name for f in provenance.loaded_weight_files(path)] == ["model.safetensors"]


def test_an_unreadable_index_is_a_failed_read_and_named_templates_are_hashed(tmp_path):
    """PR #360 review round 3: an index that cannot be parsed does not fall through to another checkpoint, and the
    templates under `chat_templates/` are hashed."""
    import pytest

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    (broken / "pytorch_model.bin").write_bytes(b"stale")
    with pytest.raises(OSError, match="could not be parsed"):
        provenance.loaded_weight_files(broken)

    named = tmp_path / "named"
    (named / "chat_templates").mkdir(parents=True)
    (named / "model.safetensors").write_bytes(b"w")
    (named / "chat_templates" / "tool_use.jinja").write_text("{{ x }}", encoding="utf-8")
    assert "chat_templates/tool_use.jinja" in provenance.dir_hashes(named)["file_hashes"]


def test_shards_under_one_basename_in_two_subdirs_are_both_named(tmp_path):
    """PR #360 review round 4."""
    import json

    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "part.safetensors").write_bytes(sub.encode())
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "a/part.safetensors", "y": "b/part.safetensors"}}), encoding="utf-8")
    assert sorted(provenance.dir_hashes(tmp_path)["weight_files"]) == ["a/part.safetensors", "b/part.safetensors"]
