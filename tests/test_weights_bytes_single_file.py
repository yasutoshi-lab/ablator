"""Issue #410: a directory holding the base checkpoint and no index is read on disk, not estimated from the
config's shape. No card is weighed: the files are written here."""

from __future__ import annotations

import json

import torch
from safetensors.torch import save_file

from ablator import backend

CONFIG = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 128,
          "vocab_size": 100}


def _config(path):
    (path / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")


def test_a_single_file_with_no_index_is_measured(tmp_path):
    save_file({"w": torch.zeros(500, 1000, dtype=torch.bfloat16)}, str(tmp_path / "model.safetensors"))
    _config(tmp_path)
    size, source = backend.weights_bytes(tmp_path)
    assert size == 1_000_000
    assert source.startswith("measured from the tensor shapes")


def test_an_fp32_file_is_read_at_the_bf16_size_the_load_takes(tmp_path):
    """PR #450 review round 2: the load is bf16, so an fp32 file's size is twice what the card holds."""
    save_file({"w": torch.zeros(500, 1000, dtype=torch.float32)}, str(tmp_path / "model.safetensors"))
    _config(tmp_path)
    assert (tmp_path / "model.safetensors").stat().st_size > 2_000_000
    assert backend.weights_bytes(tmp_path)[0] == 1_000_000


def test_an_adapter_beside_the_base_weights_is_not_the_model(tmp_path):
    """PR #450 review round 2: an adapter next to a `.bin` checkpoint is not the size the load reads."""
    (tmp_path / "pytorch_model.bin").write_bytes(b"\0" * 10_000)
    save_file({"lora": torch.zeros(10, 10, dtype=torch.bfloat16)}, str(tmp_path / "adapter_model.safetensors"))
    _config(tmp_path)
    size, source = backend.weights_bytes(tmp_path)
    assert size != 200 and "not measured" in source


def test_a_shard_set_with_one_missing_is_not_measured(tmp_path):
    """PR #450 review round 1: a snapshot holding some shards before its index is not the checkpoint's size."""
    for k in (1, 2):
        save_file({f"w{k}": torch.zeros(100, dtype=torch.bfloat16)},
                  str(tmp_path / f"model-0000{k}-of-00003.safetensors"))
    _config(tmp_path)
    size, source = backend.weights_bytes(tmp_path)
    assert size != 400 and "not measured" in source
    save_file({"w3": torch.zeros(100, dtype=torch.bfloat16)}, str(tmp_path / "model-00003-of-00003.safetensors"))
    assert backend.weights_bytes(tmp_path)[0] == 600


def test_a_directory_with_no_weights_is_still_estimated(tmp_path):
    _config(tmp_path)
    size, source = backend.weights_bytes(tmp_path)
    assert size and "not measured" in source


def test_the_single_file_is_read_alone_when_old_shards_sit_beside_it(tmp_path):
    """PR #450 review round 3: the loader picks the single file, so leftover shards are not added to it."""
    save_file({"w": torch.zeros(100, dtype=torch.bfloat16)}, str(tmp_path / "model.safetensors"))
    for k in (1, 2):
        save_file({f"w{k}": torch.zeros(1000, dtype=torch.bfloat16)},
                  str(tmp_path / f"model-0000{k}-of-00002.safetensors"))
    _config(tmp_path)
    assert backend.weights_bytes(tmp_path)[0] == 200


def test_a_pointer_file_falls_back_to_the_estimate(tmp_path):
    """PR #450 review round 3: a Git LFS pointer names no header, so the size is estimated, not read."""
    (tmp_path / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:ab\n",
                                                encoding="utf-8")
    _config(tmp_path)
    size, source = backend.weights_bytes(tmp_path)
    assert size and "not measured" in source
