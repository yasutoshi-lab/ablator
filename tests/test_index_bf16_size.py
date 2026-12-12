"""A checkpoint with a shard index is sized at the bf16 the load reads, as one without an index is (issue #720).
CPU only: a 256x256 float32 tensor saved by the test."""

import json

import torch
from safetensors.torch import save_file

from ablator import backend


def _save(directory, index, extra=False):
    directory.mkdir()
    save_file({"w": torch.zeros(256, 256, dtype=torch.float32)}, str(directory / "model-00001-of-00001.safetensors"))
    if index:
        (directory / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": 256 * 256 * 4},
            "weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8")
    if extra:
        save_file({"lora": torch.zeros(512, 512)}, str(directory / "adapter_model.safetensors"))


def test_an_indexed_float32_checkpoint_is_sized_at_bf16(tmp_path):
    _save(tmp_path / "a", index=True)
    _save(tmp_path / "b", index=False)
    with_index, _ = backend.weights_bytes(tmp_path / "a")
    without_index, _ = backend.weights_bytes(tmp_path / "b")
    assert with_index == without_index == 256 * 256 * 2


def test_only_the_shards_the_index_names_are_read(tmp_path):
    _save(tmp_path / "c", True, extra=True)
    size, how = backend.weights_bytes(tmp_path / "c")
    assert size == 256 * 256 * 2 and "the shards the index names" in how


def test_an_index_whose_shards_are_not_all_on_disk_falls_back_to_its_total(tmp_path):
    _save(tmp_path / "d", True)
    (tmp_path / "d" / "model-00001-of-00001.safetensors").unlink()
    size, how = backend.weights_bytes(tmp_path / "d")
    assert size == 256 * 256 * 4 and "not on disk" in how


def test_a_single_file_beside_an_index_is_weighed_with_it(tmp_path):
    """PR #793 review rounds 1 and 2: Transformers reads the single file and vLLM the indexed shards, so the plan
    weighs the larger of the two."""
    _save(tmp_path / "e", True)
    save_file({"w": torch.zeros(128, 128, dtype=torch.float32)}, str(tmp_path / "e" / "model.safetensors"))
    size, how = backend.weights_bytes(tmp_path / "e")
    assert size == 256 * 256 * 2 and "the larger of it" in how
    _save(tmp_path / "g", True)
    save_file({"w": torch.zeros(512, 512, dtype=torch.float32)}, str(tmp_path / "g" / "model.safetensors"))
    size, how = backend.weights_bytes(tmp_path / "g")
    assert size == 512 * 512 * 2 and "model.safetensors" in how


def test_an_index_with_missing_shards_and_no_total_does_not_size_other_shards(tmp_path):
    """PR #793 review round 1: shards an older save left are not the files the index names."""
    directory = tmp_path / "f"
    _save(directory, False)
    (directory / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"w": "model-00001-of-00002.safetensors"}}), encoding="utf-8")
    size, how = backend.weights_bytes(directory)
    assert size != 256 * 256 * 2 and "measured" not in how


def test_a_total_that_is_not_a_number_falls_to_the_estimate(tmp_path):
    """PR #793 review round 3."""
    directory = tmp_path / "h"
    directory.mkdir()
    (directory / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": "n/a"}}),
                                                             encoding="utf-8")
    (directory / "config.json").write_text('{"num_hidden_layers": 3, "hidden_size": 32, "vocab_size": 128}')
    size, how = backend.weights_bytes(directory)
    assert size is not None and "not measured" in how
