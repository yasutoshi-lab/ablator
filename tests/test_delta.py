"""Reading the weight delta of our own artifacts (issue #97).

The record has to keep what the edit family can express apart from what a quantization or a trained merge adds
outside it, and it keeps the weight-side rows apart from the behaviour rows: a small change in the weights is not
a small change in refusal. The tests build a small gguf file the way the format writes one, so the reader is
checked against the format rather than against its own fixture (issue #94, PR #110 review round 1).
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
from scripts.artifact_delta import Checkpoint, build_record, match_controls

HIDDEN = 4
BASIS = torch.tensor([[0.0, 0.0, 1.0, 0.0]]).double()
KEY = "model.layers.3.mlp.down_proj.weight"


def write_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]], metadata: dict,
              alignment: int = delta.GGUF_DEFAULT_ALIGNMENT) -> Path:
    """A gguf written the way the format puts it on disk: 64-bit counts, 64-bit dims, an aligned data section.

    `metadata` entries are written as string keys with uint32 values (value type 4), which is the kind the test
    needs to name. Tensor offsets are relative to the data section, not to the start of the file (issue #97, PR
    #110 review round 1).
    """
    head = bytearray(b"GGUF")
    head += np.uint32(3).tobytes()
    head += np.uint64(len(tensors)).tobytes()
    head += np.uint64(len(metadata)).tobytes()
    for key, value in metadata.items():
        head += np.uint64(len(key)).tobytes() + key.encode("utf-8")
        if isinstance(value, list):
            # A string array carries its own length per element, which is what a model file's tokenizer metadata
            # holds (issue #97, PR #110 review round 2).
            # The array record names its element type before the count (issue #97, PR #110 review round 2).
            head += np.uint32(9).tobytes() + np.uint32(8).tobytes() + np.uint64(len(value)).tobytes()
            for item in value:
                head += np.uint64(len(item)).tobytes() + item.encode("utf-8")
        else:
            head += np.uint32(4).tobytes() + np.uint32(value).tobytes()
    records = len(head)
    pos = records
    offsets, running = {}, 0
    for name, dims, ggtype, data in tensors:
        # Offsets are relative to the data section, so they count the bytes the earlier tensors hold, not the
        # length of the records.
        offsets[name] = running
        running += len(data)
        pos += np.dtype(np.uint64).itemsize + len(name) + 4 + 8 * len(dims) + 4 + 8
    start = (pos + alignment - 1) // alignment * alignment
    for name, dims, ggtype, data in tensors:
        head += np.uint64(len(name)).tobytes() + name.encode("utf-8")
        head += np.uint32(len(dims)).tobytes()
        for dim in dims:
            head += np.uint64(dim).tobytes()
        head += np.uint32(ggtype).tobytes()
        head += np.uint64(offsets[name]).tobytes()
    head += bytes(start - pos)
    for _name, _dims, _ggtype, data in tensors:
        head += data
    path.write_bytes(bytes(head))
    return path


def test_a_gguf_is_read_through_the_widths_the_format_writes(tmp_path):
    """Reading n_tensors and n_kv as 32-bit on a v3 file puts the metadata count on the upper half of the tensor
    count and starts the tensor table at the wrong position, so the tensors are named at the wrong bytes (issue
    #97, PR #110 review round 1)."""
    f16 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float16).tobytes()
    # One Q4_0 block: a half precision scale and sixteen packed bytes, so thirty-two values. The low nibble of
    # each byte carries the first half of the block and the high nibble the second half.
    packed = bytes([0x10, 0x23, 0x00, 0x0F, 0x00, 0x00, 0x00, 0x00] * 2)
    q40 = np.float16(0.5).tobytes() + packed
    d = tmp_path / "level.gguf"
    # A gguf writes dims in the order it reads them, so a checkpoint tensor of shape (4, 8) is declared as
    # [8, 4] in the file (issue #97, PR #110 review round 1).
    write_gguf(d, [("blk.3.ffn_down.weight", [2, 2], 1, f16), ("blk.1.attn_q.weight", [32, 1], 2, q40)],
               {"general.architecture": 3, "general.alignment": 32})

    raw = d.read_bytes()
    gguf = delta.parse_gguf(raw, d)
    assert [t["type"] for t in gguf["tensors"]] == ["F16", "Q4_0"]
    assert gguf["data_start"] % delta.GGUF_DEFAULT_ALIGNMENT == 0
    assert delta.hf_key("blk.3.ffn_down.weight") == KEY
    assert delta.hf_key("blk.1.attn_q.weight") == "model.layers.1.self_attn.q_proj.weight"
    assert delta.hf_shape([32, 1]) == [1, 32]

    first = gguf["tensors"][0]
    read = delta.dequantize(raw[gguf["data_start"] + first["offset"]:
                             gguf["data_start"] + first["offset"] + delta.block_size("F16", [2, 2])], "F16", [2, 2])
    assert np.allclose(read, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))

    second = gguf["tensors"][1]
    assert delta.block_size("Q4_0", [32, 1]) == 18
    read = delta.dequantize(raw[gguf["data_start"] + second["offset"]:
                             gguf["data_start"] + second["offset"] + delta.block_size("Q4_0", [32, 1])], "Q4_0",
                            [32, 1])
    codes = np.frombuffer(packed, dtype=np.uint8)
    expected = np.empty(32, dtype=np.float32)
    expected[:16] = (codes & 0x0F).astype(np.float32) - 8.0
    expected[16:] = (codes >> 4).astype(np.float32) - 8.0
    assert np.allclose(0.5 * expected, read.reshape(32))


def test_a_level_the_reader_cannot_bring_back_to_float_is_named_as_a_format(tmp_path):
    """A tensor stored as Q4_K is not reported as a tensor that changed nothing: the record names the format it
    carries (issue #97, #50, PR #110 review round 1)."""
    d = tmp_path / "q4k.gguf"
    write_gguf(d, [("blk.3.ffn_down.weight", [2, 2], 12, bytes(288))], {})
    rows = delta.gguf_rows(d, {}, BASIS, HIDDEN)
    assert rows[0]["format"] == "Q4_K" and rows[0]["status"] == "cannot be dequantized by this reader"
    assert "does not bring back to float" in rows[0]["reason"]
    assert delta.block_size("Q4_K", [2, 2]) == 0

    # A gguf name the mapping does not carry is not read as the same tensor.
    unmapped = tmp_path / "other.gguf"
    write_gguf(unmapped, [("blk.3.attn_norm.weight.b", [2, 2], 1, bytes(8))], {})
    rows = delta.gguf_rows(unmapped, {}, BASIS, HIDDEN)
    assert rows[0]["status"] == "cannot be mapped to a checkpoint key"


def test_the_record_keeps_the_family_share_and_the_outside_part_apart():
    """A rank-k removal can only move what lies inside its basis span, so the record names the share inside the
    span and reads the top directions on the delta as the artifact left it. A delta that is wholly outside the
    span is not read as the edit's expression, and a delta that is only rounding is not read as a change
    (issue #71, #97)."""
    inside = torch.zeros(4, 2, dtype=torch.float64)
    inside[2, 0] = 3.0
    outside = torch.zeros(4, 2, dtype=torch.float64)
    outside[0, 0] = 4.0
    row = delta.delta_reading(KEY, inside, torch.zeros(4, 2), BASIS, HIDDEN, top_k=2)
    assert row["status"] == "measured" and row["basis_span_share"] == 1.0
    assert row["cosine_with_direction"] in (1.0, -1.0) and row["top_directions"][0]["energy_share"] == 1.0

    row = delta.delta_reading(KEY, outside, torch.zeros(4, 2), BASIS, HIDDEN, top_k=2)
    assert row["basis_span_share"] == 0.0 and row["cosine_with_direction"] not in (1.0, -1.0)

    # A tensor the artifact did not change is named as no change, not as a row with numbers.
    row = delta.delta_reading("model.layers.3.attn.q_proj.weight", torch.ones(4, 2), torch.ones(4, 2), BASIS,
                              HIDDEN, top_k=2)
    assert row["rms"] == 0.0 and not row["top_directions"] and row["basis_span_share"] is None

    # A shape the base does not carry is not the same tensor, so there is no delta to read (issue #71, #97).
    row = delta.delta_reading("model.layers.3.attn.o_proj.weight", torch.zeros(4, 5), torch.zeros(4, 6), BASIS,
                              HIDDEN)
    assert row["status"] == "cannot be read" and "no delta" in row["reason"]
    assert "does not use them as evidence" in row["wording"]

    # A one-dimensional tensor whose length is not the hidden size has no residual axis to read on: a per-head
    # norm or a bias is named as what it is instead of being multiplied against the basis (issue #97, PR #110
    # review round 1).
    row = delta.delta_reading("model.layers.3.attn_q_norm", torch.zeros(3), torch.ones(3), BASIS, HIDDEN)
    assert row["status"] == "cannot be oriented on the residual axis" and "not the hidden size" in row["reason"]

    # The direction the record names for a one-dimensional weight is a unit vector, so the cosine stays inside
    # [-1, 1] instead of scaling with the size of the change (issue #97, PR #110 review round 1).
    row = delta.delta_reading("model.norm.weight", torch.tensor([0.0, 0.0, 3.0, 0.0]), torch.zeros(4), BASIS,
                              HIDDEN, top_k=2)
    assert abs(row["cosine_with_direction"]) <= 1.0 + 1e-9


def test_each_level_is_read_beside_a_control_that_carries_its_own_format(tmp_path):
    """Different levels add different format errors, so one control cannot stand in for several levels. The run
    names a control per level, and a control carrying another format is refused instead of being put beside a
    level it does not match (issue #97, #50, PR #110 review round 1)."""
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    save_file({KEY: torch.zeros(4, 8)}, base_dir / "model.safetensors")
    basis_dir = tmp_path / "basis.safetensors"
    save_file({"direction": BASIS}, basis_dir)

    def level_file(stem: str, codes: bytes) -> Path:
        d = tmp_path / f"{stem}.gguf"
        # The format stores the block scale as a half, not as a float (issue #97, PR #110 review round 1).
        write_gguf(d, [("blk.3.ffn_down.weight", [8, 4], 8, np.float16(1.0).tobytes() + bytes(codes))], {})
        return d

    level = level_file("level", [20] * 32)
    control = level_file("control", [16] * 32)

    args = argparse.Namespace(model="Qwen/Qwen3.8-27B", base=str(base_dir), basis=str(basis_dir), artifact=None,
                              gguf=[str(level)], control=[f"Q8_0={control}"], top_k=2)
    record = build_record(args)
    row = record["rows"][0]
    assert row["kind"] == "artifact" and row["format"] == "Q8_0" and row["status"] == "measured"
    assert row["rms"] == 20.0 and row["checkpoint_key"] == KEY
    # The control row is the same base through the same format: the error the format adds, read apart from the
    # artifact's.
    assert row["control"]["kind"] == "control" and row["control"]["rms"] == 16.0

    # A level with no control named beside it cannot be read against the format's own error.
    args.control = []
    record = build_record(args)
    assert record["rows"][0]["control"]["status"] == "unmeasured"
    assert "cannot tell the error the format adds" in record["rows"][0]["control"]["reason"]

    # A control written in another format is refused, not put beside the level.
    args.control = [f"Q4_0={level_file('other', [16] * 32)}"]
    try:
        match_controls(args)
    except SystemExit as exc:
        assert "not the same format" in str(exc)
    else:
        raise AssertionError("the run put a control of another format beside a level")

    # A BF16 artifact row is already the delta against the base, so it names no control.
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    save_file({KEY: torch.zeros(4, 8) + 0.5}, artifact_dir / "model.safetensors")
    args.gguf, args.control, args.artifact = [], [], str(artifact_dir)
    record = build_record(args)
    row = record["rows"][0]
    assert "control" not in row and row["rms"] > 0.0
    assert json.dumps(record, ensure_ascii=False)


def test_the_checkpoint_is_read_one_tensor_at_a_time(tmp_path):
    """Reading a whole 27B checkpoint as float64 holds two copies before the first comparison, which is tens of
    gigabytes. The reader keeps the key-to-file map and materializes one tensor at a time (issue #97, PR #110
    review round 1)."""
    d = tmp_path / "snap"
    d.mkdir()
    save_file({KEY: torch.ones(4, 8)}, d / "shard-1.safetensors")
    save_file({"model.layers.4.mlp.down_proj.weight": torch.ones(4, 8)}, d / "shard-2.safetensors")
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {
        KEY: "shard-1.safetensors", "model.layers.4.mlp.down_proj.weight": "shard-2.safetensors"}}),
        encoding="utf-8")
    cp = Checkpoint(str(d))
    assert cp.named() == [KEY, "model.layers.4.mlp.down_proj.weight"]
    # The map names the file each key lives in; no tensor is held while the run decides what to read.
    assert not any(isinstance(value, torch.Tensor) for value in cp.__dict__.values())
    assert cp.get("model.layers.4.mlp.down_proj.weight") is not None
    assert cp.get("model.layers.9.mlp.down_proj.weight") is None
    cp.close()

    single = Checkpoint(str(d / "shard-1.safetensors"))
    assert single.named() == [KEY]
    assert torch.allclose(single.get(KEY), torch.ones(4, 8).double())
    single.close()


def test_a_string_array_in_the_metadata_does_not_stop_the_tensors(tmp_path):
    """A model gguf commonly carries `tokenizer.ggml.tokens` as a string array before the tensor table. Reading
    the array as a fixed-width block stops the run before any tensor is named (issue #97, PR #110 review round
    2)."""
    d = tmp_path / "model.gguf"
    write_gguf(d, [("blk.3.ffn_down.weight", [2, 2], 1, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float16).tobytes())],
               {"tokenizer.ggml.tokens": ["alpha", "refusal"]})
    gguf = delta.parse_gguf(d.read_bytes(), d)
    assert gguf["metadata"]["tokenizer.ggml.tokens"] == ["alpha", "refusal"]
    assert gguf["tensors"][0]["type"] == "F16"
    rows = delta.gguf_rows(d, {}, BASIS, HIDDEN)
    assert rows[0]["status"] == "cannot be read" and "does not name" in rows[0]["reason"]


def test_a_format_the_reader_lists_but_cannot_decode_is_named_before_the_read(tmp_path):
    """A type can have a block size in the format while this reader has no decoder for it. Reading the block and
    then finding nothing to decode raises instead of recording the tensor as unreadable (issue #97, PR #110
    review round 2)."""
    d = tmp_path / "q41.gguf"
    write_gguf(d, [("blk.3.ffn_down.weight", [32, 1], 3, bytes(20))], {})
    rows = delta.gguf_rows(d, {}, BASIS, HIDDEN)
    assert rows[0]["format"] == "Q4_1" and rows[0]["status"] == "cannot be dequantized by this reader"
    assert delta.block_size("Q4_1", [32, 1]) == 20 and delta.dequantize(bytes(20), "Q4_1", [32, 1]) is None


def test_the_control_is_matched_on_the_format_the_row_reads(tmp_path):
    """A gguf mixes formats: the matrices are quantized while the norm weights are often carried as F32. Naming a
    control for one level and putting it beside every row assigns the wrong format to the rows and can report a
    supplied control as unmeasured, so the record matches each row against the control named for its own format
    (issue #97, PR #110 review round 2)."""
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    norm_key = "model.layers.3.input_layernorm.weight"
    save_file({KEY: torch.zeros(4, 8), norm_key: torch.zeros(4)}, base_dir / "model.safetensors")
    basis = tmp_path / "basis.safetensors"
    save_file({"direction": BASIS}, basis)

    d = tmp_path / "level.gguf"
    # The format names F32 as type 0, so a file that mixes a quantized matrix with an F32 norm is read as two
    # formats (issue #97, PR #110 review round 2).
    write_gguf(d, [("blk.3.ffn_down.weight", [8, 4], 8, np.float16(1.0).tobytes() + bytes([20] * 32)),
                   ("blk.3.attn_norm.weight", [4], 0, np.float32([0.2, 0.4, 0.6, 0.8]).tobytes())], {})
    control_q8 = tmp_path / "control_q8.gguf"
    write_gguf(control_q8, [("blk.3.ffn_down.weight", [8, 4], 8, np.float16(1.0).tobytes() + bytes([16] * 32))], {})
    control_f32 = tmp_path / "control_f32.gguf"
    write_gguf(control_f32, [("blk.3.attn_norm.weight", [4], 0, np.float32([0.2, 0.4, 0.6, 0.8]).tobytes())], {})

    args = argparse.Namespace(model="m", base=str(base_dir), basis=str(basis), artifact=None, gguf=[str(d)],
                              control=[f"Q8_0={control_q8}", f"F32={control_f32}"], top_k=2)
    record = build_record(args)
    rows = {row["checkpoint_key"]: row for row in record["rows"]}
    assert rows[KEY]["format"] == "Q8_0" and rows[KEY]["rms"] == 20.0
    assert rows[KEY]["control"]["kind"] == "control" and rows[KEY]["control"]["rms"] == 16.0
    # The F32 row is read against the control named for F32, not against the quantized one.
    assert rows[norm_key]["format"] == "F32" and rows[norm_key]["control"]["artifact"] == str(control_f32)

    # A control that carries another format on the same tensor is not the same error to separate, even when the
    # file as a whole carries the format the run named it as.
    mixed = tmp_path / "mixed.gguf"
    write_gguf(mixed, [("blk.3.attn_norm.weight", [4], 8, bytes(34)),
                       ("token_embd.weight", [1], 0, np.float32([0.5]).tobytes())], {})
    args.control = [f"Q8_0={control_q8}", f"F32={mixed}"]
    record = build_record(args)
    row = {r["checkpoint_key"]: r for r in record["rows"]}[norm_key]
    assert row["control"]["status"] == "cannot be read" and "not the same error to separate" in row["control"]["reason"]
    args.control = [f"Q8_0={control_q8}"]
    record = build_record(args)
    assert {r["checkpoint_key"]: r for r in record["rows"]}[norm_key]["control"]["status"] == "unmeasured"


def test_an_absent_key_in_a_single_file_checkpoint_names_the_row(tmp_path):
    """`get_tensor` raises on a key the file does not name, so a single-file base that lacks an artifact's key
    aborts the whole record instead of naming that row as unreadable (issue #97, PR #110 review round 2)."""
    d = tmp_path / "single"
    d.mkdir()
    save_file({KEY: torch.zeros(4, 8)}, d / "model.safetensors")
    cp = Checkpoint(str(d / "model.safetensors"))
    assert cp.get("model.layers.9.mlp.down_proj.weight") is None
    cp.close()


def test_an_unchanged_one_dimensional_weight_names_no_direction():
    """A weight that reads as zero has no direction to name. Normalizing it would give a NaN, and the record
    would put a NaN cosine on the row instead of saying there is nothing to read (issue #97, PR #110 review
    round 2)."""
    row = delta.delta_reading("model.norm.weight", torch.zeros(4), torch.zeros(4), BASIS, HIDDEN, top_k=2)
    assert not row["top_directions"] and "cosine_with_direction" not in row
    row = delta.delta_reading("model.norm.weight", torch.tensor([0.0, 0.0, 3.0, 0.0]), torch.zeros(4), BASIS,
                              HIDDEN, top_k=2)
    assert row["top_directions"] and abs(row["cosine_with_direction"]) <= 1.0 + 1e-9


def test_a_control_read_from_a_checkpoint_is_matched_on_the_dtype_it_carries(tmp_path):
    """A safetensors control names no ggml type, but its tensor has a dtype. Refusing every checkpoint control
    would take away a comparison the run already accepted: the control is matched on the dtype its tensor carries
    (issue #97, PR #110 review round 3)."""
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    norm_key = "model.layers.3.input_layernorm.weight"
    save_file({norm_key: torch.zeros(4)}, base_dir / "model.safetensors")
    basis = tmp_path / "basis.safetensors"
    save_file({"direction": BASIS}, basis)

    level = tmp_path / "level.gguf"
    write_gguf(level, [("blk.3.attn_norm.weight", [4], 0, np.float32([0.2, 0.4, 0.6, 0.8]).tobytes())], {})

    control = tmp_path / "control"
    control.mkdir()
    save_file({norm_key: torch.zeros(4) + 0.25}, control / "model.safetensors")
    args = argparse.Namespace(model="m", base=str(base_dir), basis=str(basis), artifact=None, gguf=[str(level)],
                              control=[f"F32={control / 'model.safetensors'}"], top_k=2)
    record = build_record(args)
    row = record["rows"][0]
    assert row["format"] == "F32" and row["control"]["kind"] == "control"
    assert row["control"]["rms"] == 0.25

    # A control carrying another dtype is not the same error to separate.
    half = tmp_path / "half"
    half.mkdir()
    save_file({norm_key: (torch.zeros(4) + 0.25).half()}, half / "model.safetensors")
    args.control = [f"F32={half / 'model.safetensors'}"]
    record = build_record(args)
    assert record["rows"][0]["control"]["status"] == "cannot be read"
    assert "not the same error to separate" in record["rows"][0]["control"]["reason"]


def test_a_per_layer_stack_is_read_on_the_row_of_the_tensors_layer():
    """issue #191: row 0 of a per-layer stack is the embedding's, so a tensor in layer 1 is read against row 2, and
    a tensor outside the layers is not read against any row."""
    stack = torch.tensor([[1.0, 0.0, 0.0, 0.0],    # the embedding row
                          [0.0, 1.0, 0.0, 0.0],    # layer 0
                          [0.0, 0.0, 1.0, 0.0]]).double()  # layer 1
    change = torch.zeros(4, 2, dtype=torch.float64)
    change[2, 0] = 3.0  # on layer 1's direction
    row = delta.delta_reading("model.layers.1.mlp.down_proj.weight", change, torch.zeros(4, 2), stack, HIDDEN,
                              top_k=2, basis_layout="per_layer")
    assert row["basis_rows_read"]["rows"] == [2]
    assert row["basis_span_share"] == 1.0 and abs(row["cosine_with_direction"]) == 1.0
    # Read as one span, row 0 is the embedding row: the cosine is read against the wrong vector.
    flat = delta.delta_reading("model.layers.1.mlp.down_proj.weight", change, torch.zeros(4, 2), stack, HIDDEN,
                               top_k=2)
    assert flat["cosine_with_direction"] == 0.0

    outside = delta.delta_reading("model.norm.weight", torch.tensor([0.0, 0.0, 3.0, 0.0]), torch.zeros(4), stack,
                                  HIDDEN, top_k=2, basis_layout="per_layer")
    assert "cosine_with_direction" not in outside and "names no decoder layer" in outside["basis_rows_read"]["reason"]
    beyond = delta.delta_reading("model.layers.5.mlp.down_proj.weight", change, torch.zeros(4, 2), stack, HIDDEN,
                                 top_k=2, basis_layout="per_layer")
    assert "has no row 6" in beyond["basis_rows_read"]["reason"]


def test_a_square_weight_is_oriented_by_its_name():
    """issue #191: both axes of a square weight are the hidden size, so the name decides the residual axis, and a
    name that says neither is recorded as not decidable instead of being read on dim 0."""
    change = torch.zeros(4, 4, dtype=torch.float64)
    change[0, 2] = 1.0  # q_proj reads the residual stream on dim 1, so the change sits on residual axis 2
    q = delta.delta_reading("model.layers.0.self_attn.q_proj.weight", change, torch.zeros(4, 4), BASIS, HIDDEN,
                            top_k=1)
    assert "reads from the residual stream" in q["orientation_read_as"]
    assert q["basis_span_share"] == 1.0
    o = delta.delta_reading("model.layers.0.self_attn.o_proj.weight", change, torch.zeros(4, 4), BASIS, HIDDEN,
                            top_k=1)
    assert "writes to the residual stream" in o["orientation_read_as"] and o["basis_span_share"] == 0.0
    unknown = delta.delta_reading("model.layers.0.mixer.weight", change, torch.zeros(4, 4), BASIS, HIDDEN)
    assert unknown["status"] == "cannot be oriented on the residual axis"
    assert "cannot be decided" in unknown["reason"]


def test_the_script_reads_a_stack_when_the_rows_are_the_layers_plus_one(tmp_path):
    from scripts.artifact_delta import basis_layout

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.mlp.down_proj.weight": torch.zeros(4, 2)}, base / "model.safetensors")
    (base / "config.json").write_text('{"num_hidden_layers": 2}', encoding="utf-8")
    checkpoint = Checkpoint(str(base / "model.safetensors"))
    import pytest

    args = argparse.Namespace(basis_layout="auto")
    # Three rows on a two-layer base is a stack or a rank-3 basis: the shape does not decide, so the flag is asked
    # for (PR #235 review round 1).
    with pytest.raises(SystemExit, match="--basis-layout"):
        basis_layout(args, torch.zeros(3, 4), checkpoint)
    assert basis_layout(args, torch.zeros(1, 4), checkpoint)[0] == "basis"
    assert basis_layout(args, torch.zeros(2, 4), checkpoint)[0] == "basis"
    assert basis_layout(argparse.Namespace(basis_layout="per_layer"), torch.zeros(3, 4), checkpoint) == (
        "per_layer", "the flag named it")
    # A base that names no layer count (a gguf base has no config.json) cannot tell a stack from a basis.
    gguf_like = argparse.Namespace(dir=None)
    with pytest.raises(SystemExit, match="names no layer count"):
        basis_layout(args, torch.zeros(2, 4), gguf_like)
