"""Regression tests for issue #1077: partial gain shard read, single-pass copy+hash, and parallel hashing."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from ablator.artifacts import artifact_hashes, hash_file, verify_artifact
from ablator.provenance import dir_hashes
from ablator.shard_export import export_by_shard


def test_parallel_artifact_and_provenance_hashes_match_single_file(tmp_path: Path):
    for i in range(4):
        (tmp_path / f"model-0000{i+1}-of-00004.safetensors").write_bytes(f"shard-{i}-payload".encode() * 128)
    (tmp_path / "config.json").write_text('{"model_type": "llama"}\n', encoding="utf-8")

    hashes = artifact_hashes(tmp_path)
    expected = {p.name: hash_file(p) for p in sorted(tmp_path.iterdir()) if p.is_file()}
    assert list(hashes.keys()) == list(expected.keys())
    assert hashes == expected

    # Precomputed hashes must be reused and match fresh computation.
    pre = {"config.json": expected["config.json"]}
    assert artifact_hashes(tmp_path, precomputed=pre) == expected

    ver = verify_artifact(tmp_path, expected_hashes=expected)
    assert ver["ok"] is True
    assert ver["hashes"] == expected

    prov = dir_hashes(tmp_path)
    assert prov["weight_files"] == {
        f"model-0000{i+1}-of-00004.safetensors": expected[f"model-0000{i+1}-of-00004.safetensors"]
        for i in range(4)
    }


def test_export_by_shard_uses_safe_open_for_gains_and_matches_hashes(tmp_path: Path, monkeypatch):
    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()

    # Post-norm model with target projection in shard-1 and its layernorm gain in shard-2 (alongside untouched weight).
    w_proj = torch.randn(4, 4, dtype=torch.bfloat16)
    w_gain = torch.ones(4, dtype=torch.bfloat16)
    w_other = torch.randn(4, 4, dtype=torch.bfloat16)

    save_file({"model.layers.0.self_attn.o_proj.weight": w_proj}, src / "shard-1.safetensors")
    save_file({
        "model.layers.0.post_attention_layernorm.weight": w_gain,
    }, src / "shard-2.safetensors")
    save_file({
        "model.embed_tokens.weight": w_other,
    }, src / "shard-3.safetensors")
    (src / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "model.layers.0.self_attn.o_proj.weight": "shard-1.safetensors",
            "model.layers.0.post_attention_layernorm.weight": "shard-2.safetensors",
            "model.embed_tokens.weight": "shard-3.safetensors",
        }
    }), encoding="utf-8")
    (src / "config.json").write_text(json.dumps({
        "model_type": "gemma2",
        "num_hidden_layers": 1,
        "hidden_size": 4,
    }), encoding="utf-8")

    # Verify load_file is called at most once for shard-2 (not twice: gain pre-pass uses safe_open partial read)
    # and never for shard-3 (copied in a single pass with inline SHA256).
    import ablator.shard_export as se
    loaded_files: list[str] = []
    real_load = se.load_file

    def tracked_load(path, *args, **kwargs):
        loaded_files.append(Path(path).name)
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(se, "load_file", tracked_load)

    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    record = export_by_shard(src, out, direction, {0: 0.5}, {}, norm_mode="none", model_type="gemma2")

    assert loaded_files.count("shard-2.safetensors") == 1
    assert "shard-3.safetensors" not in loaded_files
    assert "shard-3.safetensors" in record["shards_copied_without_read"]
    assert record["hashes"] == artifact_hashes(out)


def test_parallel_copy_shards_preserves_order_and_hashes(tmp_path: Path):
    import ablator.shard_export as se

    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    out.mkdir()

    shards = [f"model-0000{i+1}-of-00006.safetensors" for i in range(6)]
    for i, name in enumerate(shards):
        (src / name).write_bytes(f"unchanged-shard-{i}-content-".encode() * 256)

    copied = se._copy_shards_parallel(src, out, shards)
    assert list(copied.keys()) == shards
    for name in shards:
        assert (out / name).read_bytes() == (src / name).read_bytes()
        assert copied[name] == hash_file(out / name)


def test_parallel_copy_shards_propagates_errors(tmp_path: Path):
    import pytest
    import ablator.shard_export as se

    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()
    out.mkdir()

    (src / "shard-1.safetensors").write_bytes(b"ok-1")
    (src / "shard-3.safetensors").write_bytes(b"ok-3")

    with pytest.raises(FileNotFoundError):
        se._copy_shards_parallel(src, out, ["shard-1.safetensors", "missing-2.safetensors", "shard-3.safetensors"])


def test_copy_and_hash_reflink_fallback_and_strict_sha256(tmp_path: Path, monkeypatch):
    import errno
    import ablator.shard_export as se

    src = tmp_path / "src.safetensors"
    dst = tmp_path / "dst.safetensors"
    payload = b"reflink-fallback-payload" * 512
    src.write_bytes(payload)

    ioctl_calls: list[int] = []

    def fail_ioctl(fd, req, arg):
        ioctl_calls.append(req)
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(se.fcntl, "ioctl", fail_ioctl)

    digest = se._copy_and_hash(src, dst, reflink=True)
    assert ioctl_calls == [se._FICLONE]
    assert dst.read_bytes() == payload
    assert digest == hash_file(dst)
    assert digest == hash_file(src)


def test_copy_and_hash_reflink_success_still_computes_strict_sha256(tmp_path: Path, monkeypatch):
    import os
    import ablator.shard_export as se

    src = tmp_path / "src.safetensors"
    dst = tmp_path / "dst.safetensors"
    payload = b"reflink-success-payload" * 512
    src.write_bytes(payload)

    def fake_ioctl(dst_fd, req, src_fd):
        assert req == se._FICLONE
        os.lseek(src_fd, 0, os.SEEK_SET)
        data = os.read(src_fd, len(payload) + 1)
        os.write(dst_fd, data)

    monkeypatch.setattr(se.fcntl, "ioctl", fake_ioctl)

    digest = se._copy_and_hash(src, dst, reflink=True)
    assert dst.read_bytes() == payload
    assert digest == hash_file(dst)
    assert digest == hash_file(src)

    # Python 3.10 compatibility: fallback streaming hash matches when hashlib.file_digest is unavailable.
    monkeypatch.delattr(se.hashlib, "file_digest", raising=False)
    dst2 = tmp_path / "dst2.safetensors"
    digest2 = se._copy_and_hash(src, dst2, reflink=True)
    assert dst2.read_bytes() == payload
    assert digest2 == digest


def test_export_by_shard_parallel_unchanged_shards_with_reflink_fallback(tmp_path: Path, monkeypatch):
    import errno
    import ablator.shard_export as se

    src = tmp_path / "src"
    out = tmp_path / "out"
    src.mkdir()

    save_file({"model.layers.0.self_attn.o_proj.weight": torch.randn(4, 4, dtype=torch.bfloat16)},
              src / "shard-1.safetensors")
    weight_map = {"model.layers.0.self_attn.o_proj.weight": "shard-1.safetensors"}
    for i in range(2, 6):
        name = f"shard-{i}.safetensors"
        tname = f"model.extra_{i}.weight"
        save_file({tname: torch.randn(4, 4, dtype=torch.bfloat16)}, src / name)
        weight_map[tname] = name

    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    (src / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 4,
    }), encoding="utf-8")

    def fail_ioctl(fd, req, arg):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(se.fcntl, "ioctl", fail_ioctl)

    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    record = export_by_shard(src, out, direction, {0: 0.5}, {}, norm_mode="none", model_type="llama", reflink=True)
    assert record["streamed"] is True
    assert record["shards_copied_without_read"] == [
        "shard-2.safetensors", "shard-3.safetensors", "shard-4.safetensors", "shard-5.safetensors"
    ]
    assert record["hashes"] == artifact_hashes(out)
