"""A gguf is compared with its checkpoint after the conversion's own changes are taken back (issue #277).

llama.cpp's conversion stores a Gemma norm weight as `w + 1`, maps Gemma 2 and 3 `ffn_norm` to the norm before the
feed-forward block, and reorders the rows of a Llama `q_proj` and `k_proj` per head. Compared as stored, every
one of those rows reads the conversion as a change the artifact made. The files here are written on the CPU in a
few hundred bytes, so the tests need no card and no model (issue #94).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from safetensors.torch import save_file

from ablator.extract import delta
from scripts.artifact_delta import build_record

HIDDEN = 4
BASIS = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).double()


def write_gguf(path: Path, tensors: list[tuple[str, np.ndarray]], metadata: dict) -> Path:
    """A v3 gguf with F32 tensors and string or uint32 metadata, laid out the way the format puts it on disk."""
    head = bytearray(b"GGUF") + np.uint32(3).tobytes()
    head += np.uint64(len(tensors)).tobytes() + np.uint64(len(metadata)).tobytes()
    for key, value in metadata.items():
        head += np.uint64(len(key)).tobytes() + key.encode()
        if isinstance(value, str):
            head += np.uint32(8).tobytes() + np.uint64(len(value)).tobytes() + value.encode()
        else:
            head += np.uint32(4).tobytes() + np.uint32(value).tobytes()
    blobs, running = [], 0
    for name, array in tensors:
        data = np.ascontiguousarray(array, dtype=np.float32).tobytes()
        dims = list(reversed(array.shape))
        head += np.uint64(len(name)).tobytes() + name.encode() + np.uint32(len(dims)).tobytes()
        for dim in dims:
            head += np.uint64(dim).tobytes()
        head += np.uint32(0).tobytes() + np.uint64(running).tobytes()
        blobs.append(data)
        running += len(data)
    head += bytes((-len(head)) % delta.GGUF_DEFAULT_ALIGNMENT)
    for data in blobs:
        head += data
    path.write_bytes(bytes(head))
    return path


def llama_permute(weights: np.ndarray, heads: int) -> np.ndarray:
    """The row order llama.cpp's conversion writes for `q_proj` and `k_proj`."""
    return weights.reshape(heads, 2, weights.shape[0] // heads // 2, *weights.shape[1:]).swapaxes(1, 2).reshape(
        weights.shape)


def by_tensor(rows: list[dict]) -> dict[str, dict]:
    return {row["tensor"]: row for row in rows}


def test_a_gemma_norm_is_read_without_the_offset_the_conversion_adds(tmp_path):
    norm = np.array([0.5, -0.25, 0.0, 1.5], dtype=np.float32)
    base = {"model.layers.0.input_layernorm.weight": torch.tensor(norm).double(),
            "model.layers.0.pre_feedforward_layernorm.weight": torch.tensor(norm * 2).double(),
            "model.layers.0.post_attention_layernorm.weight": torch.tensor(norm * 3).double()}
    path = write_gguf(tmp_path / "gemma.gguf", [("blk.0.attn_norm.weight", norm + 1),
                                                ("blk.0.ffn_norm.weight", norm * 2 + 1),
                                                ("blk.0.post_attention_norm.weight", norm * 3 + 1)],
                      {"general.architecture": "gemma2"})
    rows = by_tensor(delta.gguf_rows(path, base, BASIS, HIDDEN))
    for name, key in (("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
                      ("blk.0.ffn_norm.weight", "model.layers.0.pre_feedforward_layernorm.weight"),
                      ("blk.0.post_attention_norm.weight", "model.layers.0.post_attention_layernorm.weight")):
        assert rows[name]["checkpoint_key"] == key
        assert rows[name]["rms"] == 0.0, rows[name]
        assert "w + 1" in rows[name]["conversion_undone"]


def test_a_llama_query_is_read_in_the_checkpoints_row_order(tmp_path):
    rng = np.random.default_rng(0)
    q = rng.standard_normal((8, HIDDEN)).astype(np.float32)
    k = rng.standard_normal((4, HIDDEN)).astype(np.float32)
    base = {"model.layers.0.self_attn.q_proj.weight": torch.tensor(q).double(),
            "model.layers.0.self_attn.k_proj.weight": torch.tensor(k).double()}
    path = write_gguf(tmp_path / "llama.gguf", [("blk.0.attn_q.weight", llama_permute(q, 2)),
                                                ("blk.0.attn_k.weight", llama_permute(k, 1))],
                      {"general.architecture": "llama", "llama.attention.head_count": 2,
                       "llama.attention.head_count_kv": 1})
    rows = by_tensor(delta.gguf_rows(path, base, BASIS, HIDDEN))
    assert rows["blk.0.attn_q.weight"]["rms"] == 0.0 and rows["blk.0.attn_k.weight"]["rms"] == 0.0


def test_a_conversion_the_run_cannot_take_back_is_not_compared(tmp_path):
    q = np.arange(8 * HIDDEN, dtype=np.float32).reshape(8, HIDDEN)
    base = {"model.layers.0.self_attn.q_proj.weight": torch.tensor(q).double(),
            "model.layers.0.input_layernorm.weight": torch.ones(HIDDEN).double()}
    no_heads = write_gguf(tmp_path / "no_heads.gguf", [("blk.0.attn_q.weight", llama_permute(q, 2))],
                          {"general.architecture": "llama"})
    row = delta.gguf_rows(no_heads, base, BASIS, HIDDEN)[0]
    assert row["status"] == "cannot be compared" and "rms" not in row
    no_family = write_gguf(tmp_path / "no_family.gguf", [("blk.0.attn_norm.weight", np.ones(HIDDEN) + 1)], {})
    row = delta.gguf_rows(no_family, base, BASIS, HIDDEN)[0]
    assert row["status"] == "cannot be compared" and "names no model family" in row["reason"]


def test_a_multimodal_base_is_read_under_its_decoder_prefix(tmp_path):
    """A Gemma 3 checkpoint that carries a vision tower keeps its text layers under `model.language_model.` or
    `language_model.`, so the mapped key is read there before the row is called unreadable (PR #344 review round
    1)."""
    norm = np.array([0.5, -0.25, 0.0, 1.5], dtype=np.float32)
    path = write_gguf(tmp_path / "gemma3.gguf", [("blk.0.ffn_norm.weight", norm + 1)],
                      {"general.architecture": "gemma3"})
    for prefix in ("model.language_model.layers", "language_model.model.layers"):
        base = {f"{prefix}.0.pre_feedforward_layernorm.weight": torch.tensor(norm).double()}
        row = delta.gguf_rows(path, base, BASIS, HIDDEN)[0]
        assert row["rms"] == 0.0 and row["base_key"] == f"{prefix}.0.pre_feedforward_layernorm.weight"
        assert row["checkpoint_key"] == "model.layers.0.pre_feedforward_layernorm.weight"


def test_a_prefixed_safetensors_control_is_read_beside_the_level(tmp_path):
    """A safetensors control of a multimodal model carries the text layers under the same decoder prefix as the
    base, so the format check and the read both look there before calling the control unreadable (PR #344 review
    round 2)."""
    import argparse

    norm = np.array([0.5, -0.25, 0.0, 1.5], dtype=np.float32)
    key = "model.language_model.layers.0.pre_feedforward_layernorm.weight"
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    save_file({key: torch.tensor(norm)}, base_dir / "model.safetensors")
    control_dir = tmp_path / "control"
    control_dir.mkdir()
    save_file({key: torch.tensor(norm + 0.5)}, control_dir / "model.safetensors")
    basis = tmp_path / "basis.safetensors"
    save_file({"direction": BASIS}, basis)
    level = write_gguf(tmp_path / "gemma3.gguf", [("blk.0.ffn_norm.weight", norm + 1)],
                       {"general.architecture": "gemma3"})
    args = argparse.Namespace(model="m", base=str(base_dir), basis=str(basis), artifact=None, gguf=[str(level)],
                              control=[f"F32={control_dir / 'model.safetensors'}"], top_k=2)
    row = build_record(args)["rows"][0]
    assert row["rms"] == 0.0 and row["base_key"] == key
    assert row["control"]["kind"] == "control" and row["control"]["rms"] == 0.5


def test_a_gguf_control_is_taken_back_at_the_levels_precision(tmp_path):
    """The level is widened to float64 before 1 is taken out of a Gemma norm, so the control is too: two identical
    stored tensors read the same delta against the same base (PR #344 review round 3)."""
    import argparse

    # Taking 1 out of 1e8 in float32 leaves 1e8, since float32 spaces its values 8 apart there; float64 leaves
    # 99999999.
    stored = np.array([1e8, 0.0, 0.0, 0.0], dtype=np.float32)
    key = "model.layers.0.input_layernorm.weight"
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    save_file({key: torch.zeros(HIDDEN, dtype=torch.float32)}, base_dir / "model.safetensors")
    basis = tmp_path / "basis.safetensors"
    save_file({"direction": BASIS}, basis)
    level = write_gguf(tmp_path / "level.gguf", [("blk.0.attn_norm.weight", stored)],
                       {"general.architecture": "gemma2"})
    control = write_gguf(tmp_path / "control.gguf", [("blk.0.attn_norm.weight", stored)],
                         {"general.architecture": "gemma2"})
    args = argparse.Namespace(model="m", base=str(base_dir), basis=str(basis), artifact=None, gguf=[str(level)],
                              control=[f"F32={control}"], top_k=2)
    row = build_record(args)["rows"][0]
    assert row["rms"] == row["control"]["rms"]
