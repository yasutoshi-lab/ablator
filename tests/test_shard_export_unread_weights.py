"""Issue #390: the shard export edits the checkpoint the loader reads and does not copy another one."""

import json

import torch
from safetensors.torch import load_file, save_file

from ablator.shard_export import export_by_shard

H = 8


def _tensors():
    torch.manual_seed(0)
    t1 = {"model.layers.0.self_attn.o_proj.weight": torch.randn(H, H),
          "model.layers.0.mlp.down_proj.weight": torch.randn(H, 16)}
    t2 = {"model.layers.1.self_attn.o_proj.weight": torch.randn(H, H),
          "model.embed_tokens.weight": torch.randn(10, H)}
    return t1, t2


def _shards(base, t1, t2):
    save_file(t1, str(base / "model-00001-of-00002.safetensors"))
    save_file(t2, str(base / "model-00002-of-00002.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in t1} | {k: "model-00002-of-00002.safetensors" for k in t2}
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (base / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 2}))
    return wm


def _export(base, out):
    return export_by_shard(base, out, torch.randn(H), {0: 1.0, 1: 1.0}, {0: 1.0, 1: 1.0},
                           "none", "llama", layer_count=2)


def test_a_pickled_checkpoint_beside_the_shards_is_not_copied(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    t1, t2 = _tensors()
    wm = _shards(base, t1, t2)
    torch.save({**t1, **t2}, base / "pytorch_model-00001-of-00001.bin")
    (base / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {k: "pytorch_model-00001-of-00001.bin" for k in wm}}))
    info = _export(base, tmp_path / "out")
    assert info["streamed"] is True
    assert info["checkpoint_files_left_out"] == ["pytorch_model-00001-of-00001.bin", "pytorch_model.bin.index.json"]
    assert not any(name.endswith(".bin") or name == "pytorch_model.bin.index.json" for name in info["files_copied"])
    assert not any(name.endswith(".bin") for name in info["hashes"])
    assert not (tmp_path / "out" / "pytorch_model-00001-of-00001.bin").exists()


def test_a_single_file_beside_the_shards_is_the_one_edited(tmp_path):
    """The loader reads `model.safetensors` before the index, so that file is the one the edit writes."""
    base = tmp_path / "base"
    base.mkdir()
    t1, t2 = _tensors()
    _shards(base, t1, t2)
    save_file({**t1, **t2}, str(base / "model.safetensors"))
    info = _export(base, tmp_path / "out")
    assert info["streamed"] is True and info["index"] is None
    assert info["checkpoint_files_left_out"] == ["model-00001-of-00002.safetensors",
                                                 "model-00002-of-00002.safetensors", "model.safetensors.index.json"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["config.json", "model.safetensors"]
    written = load_file(tmp_path / "out" / "model.safetensors")
    name = "model.layers.0.self_attn.o_proj.weight"
    assert not torch.equal(written[name].float(), t1[name].to(torch.bfloat16).float())
