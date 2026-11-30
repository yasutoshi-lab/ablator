"""Reading the weight delta of our own artifacts (issue #97).

The record has to keep what the edit family can express apart from what a quantization or a trained merge adds
outside it, and it keeps the weight-side rows apart from the behaviour rows: a small change in the weights is not
a small change in refusal. The tests build a small gguf file and read it back, so the format is checked without a
model (issue #94).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.extract import delta
from scripts.artifact_delta import build_record, read_tensors

HIDDEN = 4
BASIS = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).double()


def write_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]], metadata: dict[str, int]) -> Path:
    """A gguf file with the records the format carries, then the data section at the aligned position (issue #97)."""
    out = bytearray(b"GGUF")
    out += np.uint32(3).tobytes()
    out += np.uint32(len(tensors)).tobytes()
    out += np.uint32(len(metadata)).tobytes()
    for key, value in metadata.items():
        out += np.uint64(len(key)).tobytes() + key.encode("utf-8")
        out += np.uint32(0).tobytes() + np.uint32(value).tobytes()
    records = 16 + sum(np.dtype(np.uint64).itemsize + len(k) + 4 + 4 for k in metadata)
    pos = records
    offsets = {}
    for name, dims, ggtype, data in tensors:
        offsets[name] = sum(len(t[3]) for t in tensors[:tensors.index((name, dims, ggtype, data))])
        pos += np.dtype(np.uint64).itemsize + len(name) + 4 + 4 * len(dims) + 4 + 8
    start = (pos + delta.ALIGNMENT - 1) // delta.ALIGNMENT * delta.ALIGNMENT
    for name, dims, ggtype, data in tensors:
        out += np.uint64(len(name)).tobytes() + name.encode("utf-8")
        out += np.uint32(len(dims)).tobytes()
        for dim in dims:
            out += np.uint32(dim).tobytes()
        out += np.uint32(ggtype).tobytes()
        out += np.uint64(offsets[name]).tobytes()
    out += bytes(start - pos)
    for _name, _dims, _ggtype, data in tensors:
        out += data
    path.write_bytes(bytes(out))
    return path


def test_a_gguf_is_read_back_through_the_records_it_carries(tmp_path):
    """Tensor offsets are relative to the data section, which the format aligns after the records: reading the
    header alone would report a quantized file as a model with no tensors (issue #97)."""
    f16 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float16).tobytes()
    # One Q4_0 block: a half precision scale and eight packed bytes, so sixteen values of scale * (nibble - 8).
    scale = np.float16(0.5).tobytes()
    packed = bytes([0x10, 0x23, 0x00, 0x0F, 0x00, 0x00, 0x00, 0x00])
    q40 = scale + packed
    d = tmp_path / "level.gguf"
    write_gguf(d, [("layer.weight", [2, 2], 1, f16), ("block.q", [2, 8], 6, q40)], {"general.file_type": 1})

    gguf = delta.read_gguf(d)
    assert gguf["metadata"]["general.file_type"] == 1
    assert [t["type"] for t in gguf["tensors"]] == ["F16", "Q4_0"]
    assert gguf["data_start"] % delta.ALIGNMENT == 0

    read = delta.dequantize(gguf["raw"][gguf["data_start"] + gguf["tensors"][0]["offset"]:
                             gguf["data_start"] + gguf["tensors"][0]["offset"] + delta.block_size("F16", [2, 2])],
                            "F16", [2, 2])
    assert np.allclose(read, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    read = delta.dequantize(gguf["raw"][gguf["data_start"] + gguf["tensors"][1]["offset"]:
                             gguf["data_start"] + gguf["tensors"][1]["offset"] + delta.block_size("Q4_0", [2, 8])],
                            "Q4_0", [2, 8])
    codes = np.frombuffer(packed, dtype=np.uint8).reshape(1, 8)
    values = np.empty((1, 16), dtype=np.float32)
    values[:, 0::2] = (codes & 0x0F).astype(np.float32) - 8.0
    values[:, 1::2] = (codes >> 4).astype(np.float32) - 8.0
    assert np.allclose(0.5 * values.reshape(2, 8), read)


def test_a_level_the_reader_cannot_bring_back_to_float_is_named_as_a_format(tmp_path):
    """A tensor stored as Q4_K is not reported as a tensor that changed nothing: the record names the format it
    carries (issue #97, #50)."""
    d = tmp_path / "q4k.gguf"
    write_gguf(d, [("layer.weight", [2, 2], 9, bytes(26))], {})
    rows = delta.gguf_rows(d, {}, BASIS, HIDDEN)
    assert rows[0]["format"] == "Q4_K" and rows[0]["status"] == "cannot be dequantized by this reader"
    assert "does not bring back to float" in rows[0]["reason"]
    assert delta.block_size("Q4_K", [2, 2]) == 0


def test_the_record_keeps_the_family_share_and_the_outside_part_apart():
    """A rank-k removal can only move what lies inside its basis span, so the record names the share inside the
    span and reads the top directions on the delta as the artifact left it. A delta that is wholly outside the
    span is not read as the edit's expression, and a delta that is only rounding is not read as a change
    (issue #71, #97)."""
    inside = torch.zeros(4, 2, dtype=torch.float64)
    inside[2, 0] = 3.0
    outside = torch.zeros(4, 2, dtype=torch.float64)
    outside[0, 0] = 4.0
    row = delta.delta_reading("model.layers.3.mlp.down_proj.weight", inside, torch.zeros(4, 2), BASIS, HIDDEN,
                              top_k=2)
    assert row["basis_span_share"] == 1.0 and row["cosine_with_direction"] in (1.0, -1.0)
    assert row["rms"] and row["top_directions"][0]["energy_share"] == 1.0

    row = delta.delta_reading("model.layers.3.mlp.down_proj.weight", outside, torch.zeros(4, 2), BASIS, HIDDEN,
                              top_k=2)
    assert row["basis_span_share"] == 0.0
    assert row["cosine_with_direction"] not in (1.0, -1.0)

    # A tensor the artifact did not change is named as no change, not as a row with numbers.
    row = delta.delta_reading("model.layers.3.attn.q_proj.weight", torch.ones(4, 2), torch.ones(4, 2), BASIS,
                              HIDDEN, top_k=2)
    assert row["rms"] == 0.0 and not row["top_directions"] and row["basis_span_share"] is None

    # A shape the base does not carry is not the same tensor, so there is no delta to read (issue #71, #97).
    row = delta.delta_reading("model.layers.3.attn.o_proj.weight", torch.zeros(4, 5), torch.zeros(4, 6), BASIS,
                              HIDDEN)
    assert row["status"] == "cannot be read" and "no delta" in row["reason"]
    assert "does not use them as evidence" in row["wording"]


def test_a_quantized_level_names_its_control_and_a_bf16_row_does_not(tmp_path):
    """The control for a level is the same base put through the same format without the edit. Without it the
    record cannot tell the format's own error from the part the edit contributed, and it says so instead of
    putting the level's numbers on the behaviour side (issue #97, #50)."""
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    save_file({"model.layers.3.mlp.down_proj.weight": torch.zeros(4, 8)}, base_dir / "model.safetensors")
    basis_dir = tmp_path / "basis.safetensors"
    save_file({"direction": BASIS}, basis_dir)

    level = tmp_path / "q8.gguf"
    # One Q8_0 block: a float scale and 32 int8 codes, so the tensor is 32 elements wide. The level the artifact
    # carries reads 20, and the control reads the same base through the same format at 16: the two rows are what
    # separates the edit's part from the error the format adds (issue #97, #50).
    level_block = np.float32(1.0).tobytes() + bytes([20] * 32)
    control_block = np.float32(1.0).tobytes() + bytes([16] * 32)
    write_gguf(level, [("model.layers.3.mlp.down_proj.weight", [4, 8], 2, level_block)], {})

    args = argparse.Namespace(model="Qwen/Qwen3.8-27B", base=str(base_dir), basis=str(basis_dir),
                              artifact=None, gguf=[str(level)], quantized_base=None, top_k=2)
    record = build_record(args)
    row = record["rows"][0]
    assert row["kind"] == "artifact" and row["control"]["status"] == "unmeasured"
    assert "cannot tell the error the format adds" in row["control"]["reason"]

    # The same base through the same level, read as the control, separates the format from the edit.
    control_dir = tmp_path / "quantized_base.gguf"
    write_gguf(control_dir, [("model.layers.3.mlp.down_proj.weight", [4, 8], 2, control_block)], {})
    args.quantized_base = str(control_dir)
    record = build_record(args)
    control = record["rows"][0]["control"]
    assert control["kind"] == "control" and control["row_kind"] == delta.ROW_KIND["control"]
    # The control row is the format's own error against the base it was quantized from; the artifact row is the
    # level the artifact carries. The record keeps the two apart instead of calling the level's numbers the edit.
    assert record["rows"][0]["rms"] == 20.0 and control["rms"] == 16.0

    # A BF16 artifact row is already the delta against the base, so it names no control.
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    save_file({"model.layers.3.mlp.down_proj.weight": torch.zeros(4, 8) + 0.5},
              artifact_dir / "model.safetensors")
    args.gguf = []
    args.gguf, args.quantized_base, args.artifact = [], None, str(artifact_dir)
    record = build_record(args)
    row = record["rows"][0]
    assert "control" not in row and row["rms"] > 0.0
    assert json.dumps(record, ensure_ascii=False)


def test_a_single_file_artifact_is_read_through_the_same_path_as_a_sharded_one(tmp_path):
    """A directory that saves a single shard writes no index, so the map has to be built from the file itself, or
    a single-file artifact fails before any row is recorded (issue #71, #97)."""
    d = tmp_path / "snap"
    d.mkdir()
    save_file({"model.layers.3.mlp.down_proj.weight": torch.ones(4, 2)}, d / "model.safetensors")
    tensors = read_tensors(str(d))
    assert list(tensors) == ["model.layers.3.mlp.down_proj.weight"]
    again = read_tensors(str(d / "model.safetensors"))
    key = next(iter(tensors))
    assert list(again) == [key] and torch.allclose(again[key], tensors[key])
