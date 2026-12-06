"""Issue #410: a directory holding one `model.safetensors` and no index is measured on disk, not estimated from the
config's shape. No card is weighed: the files are written here."""

from __future__ import annotations

import json

from ablator import backend

CONFIG = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 128,
          "vocab_size": 100}


def test_a_single_file_with_no_index_is_measured(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 1_000_000)
    (tmp_path / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    size, source = backend.weights_bytes(tmp_path)
    assert size == 1_000_000
    assert source.startswith("measured from the files on disk")


def test_shards_with_no_index_are_summed(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"\0" * 300)
    (tmp_path / "b.safetensors").write_bytes(b"\0" * 700)
    (tmp_path / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    assert backend.weights_bytes(tmp_path)[0] == 1000


def test_a_directory_with_no_weights_is_still_estimated(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    size, source = backend.weights_bytes(tmp_path)
    assert size and "not measured" in source


def test_a_shard_set_with_one_missing_is_not_measured(tmp_path):
    """PR #450 review round 1: a snapshot holding some shards before its index is not the checkpoint's size."""
    (tmp_path / "model-00001-of-00003.safetensors").write_bytes(b"\0" * 300)
    (tmp_path / "model-00002-of-00003.safetensors").write_bytes(b"\0" * 300)
    (tmp_path / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    size, source = backend.weights_bytes(tmp_path)
    assert size != 600 and "not measured" in source
    (tmp_path / "model-00003-of-00003.safetensors").write_bytes(b"\0" * 300)
    assert backend.weights_bytes(tmp_path)[0] == 900
