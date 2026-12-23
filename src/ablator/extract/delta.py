"""Reading the weight delta of our own artifacts, tensor by tensor (issue #97).

A GGUF export, a heal merge and a rank-k removal all leave a different kind of change in the weights. The
removal can only ever move the part of a tensor that lies inside its basis span, while quantization and a trained
merge add components outside it. This reads, for each tensor the artifact changed: the RMS of the delta, the
energy share the top-k directions carry, the share that sits inside the edit basis span, and the unsigned cosine
between the top direction and the direction the run extracted.

The numbers are weight-side observations. They are not evidence for a behaviour claim: a small difference in the
weights is not a small change in refusal, and a concentration in a few directions is not the behaviour being
gone, so the record puts these rows apart from the behaviour rows (issue #50, #71, #97). A quantized artifact is
read against the same base put through the same quantization without the edit, so the error the format itself
adds is kept apart from the part the edit contributed.

Data paths are arguments; nothing is executed from inside them.
"""

from __future__ import annotations

import mmap
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ablator.extract import lens

TOP_K = 8
GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32
MAX_TENSOR_NDIMS = 8
# The metadata value types the format names, by the number the file writes (issue #97, PR #110 review round 1).
GGUF_VALUE_TYPES = {0: "uint8", 1: "int8", 2: "uint16", 3: "int16", 4: "uint32", 5: "int32", 6: "float32",
                    7: "bool", 8: "string", 9: "array", 10: "uint64", 11: "int64", 12: "float64"}
# The tensor types the format names. A level written in a type this reader does not implement is named as a
# format it cannot bring back to float, not as a tensor that changed nothing (issue #97, PR #110 round 1).
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
              17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
              24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
# The bytes a block holds, and the values it holds. Q4_0 writes the low nibble of each byte for the first half of
# the block and the high nibble for the second half, so the order is the halves apart, not interleaved per byte.
BLOCK_BYTES = {"F32": 4, "F16": 2, "F64": 8, "Q4_0": 18, "Q4_1": 20, "Q5_0": 24, "Q5_1": 26, "Q8_0": 34,
              "Q2_K": 84, "Q3_K": 112, "Q4_K": 144, "Q5_K": 176, "Q6_K": 208}
BLOCK_VALUES = {"F32": 1, "F16": 1, "F64": 1, "Q4_0": 32, "Q4_1": 32, "Q5_0": 32, "Q5_1": 32, "Q8_0": 32,
                "Q2_K": 64, "Q3_K": 64, "Q4_K": 256, "Q5_K": 256, "Q6_K": 256}
DEQUANTIZABLE = ("F32", "F16", "Q8_0", "Q4_0")
# A tensor whose whole change is floating-point error is not a tensor the artifact changed (issue #71, #97).
NUMERICAL_ZERO_SHARE = 1e-12
WORDING = ("the record writes weight-side observations on the artifact it read. It does not use them as evidence "
           "for a behaviour claim: a small change in the weights is not a small change in refusal, and a share "
           "concentrated in a few directions is not the behaviour being gone. The behaviour rows are read apart "
           "(issue #50, #71, #97).")
ROW_KIND = {"artifact": "the artifact against the base it was read from",
           "control": "the same base put through the same format without the edit"}
# The conversion renames a tensor and stores its dims in the order it reads them, so a gguf name is not the
# checkpoint key (issue #97, PR #110 review round 1).
GGML_TO_CHECKPOINT = {"token_embd.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight",
                      "output_norm.weight": "model.norm.weight"}
BLK_TO_CHECKPOINT = {"attn_norm.weight": "model.layers.{n}.input_layernorm.weight",
                     "ffn_norm.weight": "model.layers.{n}.post_attention_layernorm.weight",
                     "attn_q.weight": "model.layers.{n}.self_attn.q_proj.weight",
                     "attn_k.weight": "model.layers.{n}.self_attn.k_proj.weight",
                     "attn_v.weight": "model.layers.{n}.self_attn.v_proj.weight",
                     "attn_output.weight": "model.layers.{n}.self_attn.o_proj.weight",
                     "ffn_gate.weight": "model.layers.{n}.mlp.gate_proj.weight",
                     "ffn_up.weight": "model.layers.{n}.mlp.up_proj.weight",
                     "ffn_down.weight": "model.layers.{n}.mlp.down_proj.weight"}
CONTROL_UNMEASURED = "unmeasured"
# The conversion maps a few names to other modules on some families: Gemma 2 and 3 carry four norms per layer, and
# `ffn_norm` there is the norm before the feed-forward block, not the one after attention (issue #277).
FAMILY_BLK_TO_CHECKPOINT = {
    family: {"ffn_norm.weight": "model.layers.{n}.pre_feedforward_layernorm.weight",
             "post_attention_norm.weight": "model.layers.{n}.post_attention_layernorm.weight",
             "post_ffw_norm.weight": "model.layers.{n}.post_feedforward_layernorm.weight",
             "attn_q_norm.weight": "model.layers.{n}.self_attn.q_norm.weight",
             "attn_k_norm.weight": "model.layers.{n}.self_attn.k_norm.weight"}
    for family in ("gemma2", "gemma3")}
# The families whose conversion stores every norm weight as `w + 1`: the checkpoint keeps the offset the model adds
# at run time, and the conversion folds it into the weight (issue #277). Read from llama.cpp's conversion script,
# not from a gguf the run has compared against.
NORM_SHIFTED_FAMILIES = ("gemma", "gemma2", "gemma3")
# The families whose conversion reorders the rows of `q_proj` and `k_proj` for the rotary layout llama.cpp reads
# (issue #277). Mistral is converted under the `llama` family.
ROPE_PERMUTED_FAMILIES = ("llama",)
ROPE_PERMUTED_TENSORS = {"attn_q.weight": "head_count", "attn_k.weight": "head_count_kv"}
VALUE_WIDTHS = {0: (np.uint8, 1), 1: (np.int8, 1), 2: (np.uint16, 2), 3: (np.int16, 2), 4: (np.uint32, 4),
                5: (np.int32, 4), 6: (np.float32, 4), 7: (np.bool_, 1), 10: (np.uint64, 8), 11: (np.int64, 8),
                12: (np.float64, 8)}


def versioned_size(data: bytes, pos: int, version: int) -> tuple[int, int]:
    """The width a gguf version puts on a count, a string length and a dimension (issue #97, PR #110 round 1).

    A v2 or v3 file writes these as 64-bit, so reading them as 32-bit puts the tensor table at the wrong
    position and the numbers after the count are read as the metadata count.
    """
    if version == 1:
        return int(np.frombuffer(data[pos:pos + 4], dtype=np.uint32)[0]), 4
    return int(np.frombuffer(data[pos:pos + 8], dtype=np.uint64)[0]), 8


def parse_gguf(data: bytes, path: Path) -> dict[str, Any]:
    """The metadata, the tensor table and where the data section begins (issue #97).

    Tensor offsets are relative to the data section, which the format aligns after the records. Reading only the
    header, or reading the counts as 32-bit on a v2 or v3 file, puts the tensor table at the wrong position.
    """
    if data[:4] != GGUF_MAGIC:
        raise SystemExit(f"{path}: not a gguf file, so the reader cannot name the format it holds")
    version = int(np.frombuffer(data[4:8], dtype=np.uint32)[0])
    if version not in (1, 2, 3):
        raise SystemExit(f"{path}: gguf version {version} is not one the reader knows")
    pos = 8
    n_tensors, step = versioned_size(data, pos, version)
    pos += step
    n_kv, step = versioned_size(data, pos, version)
    pos += step
    metadata: dict[str, Any] = {"version": version}
    for _ in range(n_kv):
        length, step = versioned_size(data, pos, version)
        pos += step
        key = data[pos:pos + length].decode("utf-8")
        pos += length
        kind = int(np.frombuffer(data[pos:pos + 4], dtype=np.uint32)[0])
        pos += 4
        value, step = _read_value(data, pos, kind, version)
        metadata[key] = value
        pos += step
    tensors = []
    for _ in range(n_tensors):
        length, step = versioned_size(data, pos, version)
        pos += step
        name = data[pos:pos + length].decode("utf-8")
        pos += length
        ndims = int(np.frombuffer(data[pos:pos + 4], dtype=np.uint32)[0])
        if ndims > MAX_TENSOR_NDIMS:
            raise SystemExit(f"{path}: tensor {name} declares {ndims} dims, above the {MAX_TENSOR_NDIMS} the "
                             "format allows")
        pos += 4
        dims = []
        for _dim in range(ndims):
            dim, step = versioned_size(data, pos, version)
            dims.append(dim)
            pos += step
        ggtype = int(np.frombuffer(data[pos:pos + 4], dtype=np.uint32)[0])
        pos += 4
        offset = int(np.frombuffer(data[pos:pos + 8], dtype=np.uint64)[0])
        pos += 8
        tensors.append({"name": name, "dims": dims, "type": GGML_TYPES.get(ggtype, f"type_{ggtype}"),
                        "offset": offset})
    alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    return {"metadata": metadata, "tensors": tensors,
            "data_start": (pos + alignment - 1) // alignment * alignment}


def _read_value(data: bytes, pos: int, kind: int, version: int) -> tuple[Any, int]:
    """One gguf metadata value, read at the width the format names (issue #97, PR #110 round 1)."""
    if kind == 8:
        length, step = versioned_size(data, pos, version)
        return data[pos + step:pos + step + length].decode("utf-8"), step + length
    if kind == 9:
        array_type = int(np.frombuffer(data[pos:pos + 4], dtype=np.uint32)[0])
        count, step = versioned_size(data, pos + 4, version)
        if array_type == 8:
            # A string array carries a length per element, so it cannot be read as a fixed-width block. Files
            # such as `tokenizer.ggml.tokens` put one of these in the metadata before the tensor table (issue
            # #97, PR #110 review round 2).
            out, at = [], pos + 4 + step
            for _ in range(count):
                length, size = versioned_size(data, at, version)
                out.append(data[at + size:at + size + length].decode("utf-8"))
                at += size + length
            return out, 4 + step + (at - pos - 4 - step)
        element, width = VALUE_WIDTHS.get(array_type, (None, 0))
        if element is None:
            raise SystemExit(f"the reader cannot read an array of gguf value type {array_type}")
        values = np.frombuffer(data[pos + 4 + step:pos + 4 + step + count * width], dtype=element)
        return list(values.tolist()), 4 + step + count * width
    element, width = VALUE_WIDTHS.get(kind, (None, 0))
    if element is None:
        raise SystemExit(f"the reader cannot read gguf value type {kind}")
    return element(np.frombuffer(data[pos:pos + width], dtype=element).item()), width


def block_size(ggtype: str, dims: list[int]) -> int:
    """How many bytes the format stores for one tensor (issue #97, PR #110 round 1).

    A format the reader does not implement returns 0, so the record can name the level it cannot bring back to
    float instead of reading a shorter slice as the tensor.
    """
    elements = int(np.prod(dims))
    per_block = BLOCK_VALUES.get(ggtype)
    if per_block is None:
        return 0
    if per_block == 1:
        return elements * BLOCK_BYTES[ggtype]
    if elements % per_block:
        # A tensor whose element count is not a whole number of blocks cannot be read block by block.
        return 0
    return elements // per_block * BLOCK_BYTES[ggtype]


def family_of(metadata: dict[str, Any] | None) -> str | None:
    """The model family a gguf names in `general.architecture`, or None when it names none (issue #277)."""
    value = (metadata or {}).get("general.architecture")
    return value if isinstance(value, str) and value else None


def hf_key(gguf_name: str, family: str | None = None) -> str | None:
    """The checkpoint key a gguf name came from, or None when the mapping does not carry it (issue #97, #277).

    The conversion writes `blk.<layer>.<module>.weight`, so the layer is read out of the name. A name the mapping
    does not carry is not read as the same tensor. A family that maps a name to another module is read through its
    own mapping first, so a Gemma 2 `ffn_norm` is not compared with the norm after attention (issue #277).
    """
    parts = gguf_name.split(".")
    if parts[0] == "blk":
        if len(parts) < 3 or not parts[1].isdigit():
            return None
        suffix = ".".join(parts[2:])
        template = FAMILY_BLK_TO_CHECKPOINT.get(family or "", {}).get(suffix) or BLK_TO_CHECKPOINT.get(suffix)
        return template.format(n=int(parts[1])) if template else None
    return GGML_TO_CHECKPOINT.get(gguf_name)


def decoder_key_candidates(key: str) -> list[str]:
    """The keys a checkpoint can carry a mapped decoder key under (issue #277, PR #344 review rounds 1 and 2).

    A checkpoint whose decoder sits inside a multimodal model keeps the text layers under
    `model.language_model.` or `language_model.`, so the key the gguf name maps to is looked up there too.
    """
    candidates = [key]
    if key.startswith("model."):
        candidates.append("model.language_model." + key[len("model."):])
    candidates.append("language_model." + key)
    return candidates


def base_tensor(base, key: str) -> tuple[torch.Tensor | None, str | None]:
    """The base tensor a mapped key names, and the key the base carries it under (issue #277).

    The key is read under each decoder prefix a multimodal checkpoint can carry before the row is called
    unreadable.
    """
    if not hasattr(base, "get"):
        return None, None
    if hasattr(base, "resolved_key"):
        # A checkpoint read lazily names the key it carries the tensor under itself.
        found = base.resolved_key(key)
        return (base.get(found), found) if found is not None else (None, None)
    for candidate in decoder_key_candidates(key):
        tensor = base.get(candidate)
        if tensor is not None:
            return tensor, candidate
    return None, None


def _module_of(gguf_name: str) -> str:
    parts = gguf_name.split(".")
    return ".".join(parts[2:]) if parts[0] == "blk" else gguf_name


def undo_conversion(tensor: torch.Tensor, gguf_name: str, metadata: dict[str, Any] | None
                    ) -> tuple[torch.Tensor | None, str]:
    """The tensor with the changes the conversion made taken back out, and what was taken out (issue #277).

    The conversion stores a Gemma norm weight as `w + 1` and reorders the rows of a Llama `q_proj` and `k_proj`, so
    the difference to the checkpoint is the conversion before it is the artifact. A tensor whose conversion the run
    cannot take back, because the file names no family or no head count, is None, and the reason is named.
    """
    family = family_of(metadata)
    module = _module_of(gguf_name)
    is_norm = module.endswith("norm.weight")
    permuted = module in ROPE_PERMUTED_TENSORS
    if family is None:
        if is_norm or permuted:
            return None, ("the file names no model family, so the run cannot say whether the conversion shifted "
                          "this norm or reordered these rows")
        return tensor, "the file names no model family; this tensor is one no known conversion changes"
    if is_norm and family in NORM_SHIFTED_FAMILIES:
        return tensor - 1, f"the {family} conversion stores the norm weight as w + 1, so 1 was taken back out"
    if permuted and family in ROPE_PERMUTED_FAMILIES:
        heads = (metadata or {}).get(f"{family}.attention.{ROPE_PERMUTED_TENSORS[module]}")
        if module == "attn_k.weight" and heads is None:
            heads = (metadata or {}).get(f"{family}.attention.head_count")
        rows = int(tensor.shape[0]) if tensor.dim() >= 1 else 0
        # The file writes a count as an unsigned integer the reader returns as a numpy scalar.
        heads = int(heads) if isinstance(heads, (int, np.integer)) and not isinstance(heads, bool) else None
        if heads is None or heads <= 0 or rows % (2 * heads):
            return None, (f"the {family} conversion reorders these rows by head, and the file names no head count "
                          f"that divides the {rows} rows, so the order cannot be taken back")
        restored = tensor.reshape(heads, rows // heads // 2, 2, *tensor.shape[1:]).swapaxes(1, 2)
        return restored.reshape(tensor.shape), (f"the {family} conversion reorders the rows of each of {heads} "
                                                "heads for its rotary layout, so the order was taken back")
    return tensor, f"no conversion the run knows of changes this tensor on {family}"


def hf_shape(dims: list[int]) -> list[int]:
    """The checkpoint's shape for a gguf tensor: the format stores dims in the order it reads them (issue #97)."""
    return list(reversed(dims))


def dequantize(block: bytes, ggtype: str, dims: list[int]) -> np.ndarray | None:
    """A tensor as the format stores it, brought back to float (issue #97, PR #110 round 1).

    A format the reader does not implement is named as None so the record can say it could not be read, rather
    than reporting the level as a tensor that changed nothing.
    """
    if ggtype not in DEQUANTIZABLE:
        return None
    elements = int(np.prod(dims))
    # `np.frombuffer` reads the mapping without copying, so the array it hands back is not writable. The tensor
    # is built from a copy so the caller can compare it without a warning about writing to shared memory (issue
    # #97, PR #110 review round 2).
    if ggtype == "F32":
        return np.frombuffer(block, dtype=np.float32).reshape(dims).copy()
    if ggtype == "F16":
        return np.frombuffer(block, dtype=np.float16).reshape(dims).astype(np.float32).copy()
    if ggtype == "Q8_0":
        data = np.frombuffer(block, dtype=np.uint8).reshape(elements // 32, 34)
        scales = data[:, :2].view(np.float16).astype(np.float32)
        codes = data[:, 2:].astype(np.int8).astype(np.float32)
        return (scales * codes).reshape(dims)
    if ggtype == "Q4_0":
        data = np.frombuffer(block, dtype=np.uint8).reshape(elements // 32, 18)
        scales = data[:, :2].view(np.float16).astype(np.float32)
        packed = data[:, 2:].astype(np.uint8)
        out = np.empty((len(data), 32), dtype=np.float32)
        out[:, :16] = (packed & 0x0F).astype(np.float32) - 8.0
        out[:, 16:] = (packed >> 4).astype(np.float32) - 8.0
        return (scales * out).reshape(dims)
    return None


def span_share(matrix: torch.Tensor, basis: torch.Tensor) -> float | None:
    """The share of a tensor's energy that lies inside the basis span (issue #97, #71).

    The rows are made orthogonal first: a basis that carries a dependent row is not a span of that many
    directions, and summing squared dot products over non-orthogonal rows can exceed one or count the same energy
    twice.
    """
    a = matrix.double()
    energy = float(a.pow(2).sum())
    if energy <= 0:
        return None
    vectors = []
    for row in (basis.double() if basis.dim() == 2 else basis.double().unsqueeze(0)):
        v = row.clone()
        for q in vectors:
            v = v - float(v @ q) * q
        n = float(v.norm())
        if n > NUMERICAL_ZERO_SHARE:
            vectors.append(v / n)
    if not vectors:
        return None
    q_mat = torch.stack(vectors, dim=0)
    inside = float((q_mat @ a).pow(2).sum())
    return inside / energy


def layer_of(key: str | None) -> int | None:
    """The decoder layer a checkpoint key names, or None for a tensor outside the layers (issue #191)."""
    parts = (key or "").split(".")
    for index, part in enumerate(parts[:-1]):
        if part in ("layers", "h", "blk") and parts[index + 1].isdigit():
            return int(parts[index + 1])
    return None


def basis_for(basis: torch.Tensor | None, layout: str, key: str | None) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """The rows of the stored direction a tensor's change is read against, and which rows those are (issue #191).

    A rank-k basis is one span for every tensor. A per-layer stack (`(L+1, hidden)`, row 0 the embedding) holds one
    direction per layer, so a tensor is read against the row of the layer it sits in: row 0 is the embedding's, and
    the span of every layer's direction is not the span this layer's edit could move.
    """
    if basis is None:
        return None, {"layout": layout, "rows": None}
    if layout != "per_layer":
        return basis, {"layout": "basis", "rows": "every row, the span the run stored"}
    layer = layer_of(key)
    rows = int(basis.shape[0]) if basis.dim() == 2 else 1
    if layer is None:
        return None, {"layout": "per_layer", "rows": None,
                      "reason": "the tensor names no decoder layer, so no row of the per-layer stack is its direction"}
    if layer + 1 >= rows:
        return None, {"layout": "per_layer", "rows": None,
                      "reason": f"the stack holds {rows} rows, so layer {layer} has no row {layer + 1}"}
    return basis[layer + 1: layer + 2], {"layout": "per_layer", "rows": [layer + 1],
                                         "named_by": "the layer in the tensor name, one past the embedding row"}


def delta_reading(name: str, artifact: torch.Tensor, base: torch.Tensor, basis: torch.Tensor | None, hidden: int,
                  top_k: int = TOP_K, kind: str = "artifact", checkpoint_key: str | None = None,
                  ggtype: str | None = None, basis_layout: str = "basis") -> dict[str, Any]:
    """One artifact's change to one tensor, as the record carries it (issue #97, PR #110 review round 1).

    `kind` says whether the row is the artifact or the format control. The top-k shares are read on the delta as
    it is oriented with the residual axis as dim 0, so a reversed layout is not read as a different change. A
    one-dimensional tensor is read on the residual axis only when its length is the hidden size: a per-head norm
    or a bias has another length, and reading it as the residual axis would put the wrong numbers on the row.
    """
    entry: dict[str, Any] = {"tensor": name, "checkpoint_key": checkpoint_key, "kind": kind,
                             "row_kind": ROW_KIND[kind], "format": ggtype, "shape": list(artifact.shape),
                             "wording": WORDING}
    if artifact.shape != base.shape:
        entry["status"] = "cannot be read"
        entry["reason"] = (f"the artifact names {name} with shape {list(artifact.shape)}, not the shape the base "
                           "carries, so there is no delta to read")
        return entry
    delta = artifact.double() - base.double()
    if delta.dim() == 1 and int(delta.shape[0]) != hidden:
        entry["status"] = "cannot be oriented on the residual axis"
        entry["reason"] = (f"the tensor is one-dimensional with length {int(delta.shape[0])}, not the hidden size "
                           f"{hidden}, so the record cannot name which axis this change acts on")
        return entry
    oriented, how = lens.orientation(delta, hidden, checkpoint_key or name)
    entry["orientation_read_as"] = how
    if oriented is None:
        entry["status"] = "cannot be oriented on the residual axis"
        entry["reason"] = f"{how}, so the record cannot name which axis this change acts on"
        return entry
    energy = float(oriented.pow(2).sum())
    entry["rms"] = round(float(np.sqrt(energy / int(np.prod(delta.shape)))), 6)
    tops = lens.top_directions(oriented, hidden, k=top_k)
    entry["top_directions"] = [{"rank": position, "singular_value": round(t["singular_value"], 6),
                                "energy_share": round(t["energy_share"], 6)} for position, t in enumerate(tops, 1)]
    rows, read = basis_for(basis, basis_layout, checkpoint_key or name)
    if basis is not None:
        entry["basis_rows_read"] = read
    if rows is not None:
        share = span_share(oriented, rows)
        entry["basis_span_share"] = round(share, 6) if share is not None else None
        if tops:
            # The top direction comes out of a power iteration and an SVD, whose sign is arbitrary, so a negative
            # cosine is not an opposite alignment. The record puts the unsigned alignment of the two lines and names
            # it as that (issue #293).
            entry["abs_cosine_with_direction"] = round(
                abs(float(tops[0]["direction"] @ lens.normalized_rows(rows)[0])), 6)
            entry["abs_cosine_read_as"] = ("the alignment of the two lines, unsigned: the top direction's sign is "
                                           "arbitrary, so the sign carries nothing")
    entry["status"] = "measured"
    return entry


def gguf_rows(path: Path, base, basis: torch.Tensor | None, hidden: int, top_k: int = TOP_K,
              kind: str = "artifact", data: mmap.mmap | None = None, basis_layout: str = "basis") -> list[dict[str, Any]]:
    """The tensors a gguf carries, read against the base the file was quantized from (issue #97, PR #110 round 1).

    `base` is a checkpoint read lazily, or a mapping of tensors. Each level is its own row: a gguf is a separate
    model by the issue #50 decision, so its numbers are not put on the same line as the BF16 reading. The gguf name
    is mapped to the checkpoint key it came from, and the shape is read in the checkpoint's order. A name the
    mapping does not carry, or a format the reader cannot bring back to float, is named as what it is instead of
    being left out of the record. The file is read through a mapping, so a level of a 27B model is not held in
    memory whole while its tensors are compared.
    """
    if data is None:
        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            return gguf_rows(path, base, basis, hidden, top_k, kind, mapped, basis_layout)
    gguf, raw = parse_gguf(data, path), data
    family = family_of(gguf["metadata"])
    rows = []
    for info in gguf["tensors"]:
        key = hf_key(info["name"], family)
        row = {"tensor": info["name"], "checkpoint_key": key, "kind": kind, "row_kind": ROW_KIND[kind],
              "format": info["type"], "shape": info["dims"], "wording": WORDING}
        size = block_size(info["type"], info["dims"])
        if info["type"] not in DEQUANTIZABLE or not size:
            row["status"] = "cannot be dequantized by this reader"
            row["reason"] = (f"the file stores {info['name']} as {info['type']}, which this reader does not bring "
                             "back to float")
            rows.append(row)
            continue
        if key is None:
            row["status"] = "cannot be mapped to a checkpoint key"
            row["reason"] = (f"the gguf name {info['name']} is not one the mapping carries, so the record cannot "
                             "say which checkpoint tensor it came from")
            rows.append(row)
            continue
        shape = hf_shape(info["dims"])
        start = gguf["data_start"] + info["offset"]
        # Use a zero-copy memoryview over the mmap and always release it before the mmap closes (#1080, PR #1103 round 2).
        mv = memoryview(raw)
        block = mv[start:start + size]
        try:
            arr = dequantize(block, info["type"], info["dims"])
        finally:
            block.release()
            mv.release()
        tensor = torch.from_numpy(arr).double().reshape(shape)
        tensor, undone = undo_conversion(tensor, info["name"], gguf["metadata"])
        row["conversion_undone"] = undone
        if tensor is None:
            row["status"] = "cannot be compared"
            row["reason"] = f"{undone}, so the difference to the checkpoint would be the conversion, not the artifact"
            rows.append(row)
            continue
        base_read, base_key = base_tensor(base, key)
        if base_read is None:
            row["status"] = "cannot be read"
            row["reason"] = f"the base the run read does not name {key}, so there is no delta"
            rows.append(row)
            continue
        reading = delta_reading(info["name"], tensor, base_read, basis, hidden, top_k=top_k, kind=kind,
                                checkpoint_key=key, ggtype=info["type"], basis_layout=basis_layout)
        reading["conversion_undone"] = undone
        if base_key != key:
            reading["base_key"] = base_key
        rows.append(reading)
    return rows


def structural_error_summary(
    deltas_and_bases: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    top_k: int = TOP_K,
    coherent_threshold: float = 0.007,
    error_rate_threshold: float = 0.01,
) -> dict[str, Any]:
    """Data-free 2-axis structural error gate (arXiv:2607.28196, issue #1126).

    Computes per-layer and model-wide energy-weighted ``coherent_fraction``
    (share of ``||Delta W||_F^2`` carried by the top-``top_k`` singular values)
    and model-wide ``error_rate`` (``sum ||Delta W||_F^2 / sum ||W||_F^2``),
    flagging when both exceed their thresholds. Zero-delta and zero-base layers
    are handled safely without division by zero.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    per_layer: dict[str, dict[str, float]] = {}
    total_delta_energy = 0.0
    total_base_energy = 0.0
    total_top_k_energy = 0.0

    for name, (delta_w, base_w) in deltas_and_bases.items():
        if delta_w.shape != base_w.shape:
            raise ValueError(
                f"shape mismatch for {name!r}: delta has {tuple(delta_w.shape)}, "
                f"base has {tuple(base_w.shape)}"
            )
        d = delta_w.detach().to(dtype=torch.float64)
        b = base_w.detach().to(dtype=torch.float64)
        delta_energy = float(d.pow(2).sum().item())
        base_energy = float(b.pow(2).sum().item())

        if delta_energy <= 0.0:
            top_k_energy = 0.0
            layer_cf = 0.0
        elif d.ndim <= 1:
            top_k_energy = delta_energy
            layer_cf = 1.0
        else:
            mat = d if d.ndim == 2 else d.reshape(d.shape[0], -1)
            s = torch.linalg.svdvals(mat)
            k = min(top_k, int(s.numel()))
            top_k_energy = float(s[:k].pow(2).sum().item())
            layer_cf = min(1.0, max(0.0, top_k_energy / delta_energy))

        if base_energy > 0.0:
            layer_er = delta_energy / base_energy
        elif delta_energy > 0.0:
            layer_er = float("inf")
        else:
            layer_er = 0.0
        per_layer[name] = {
            "coherent_fraction": layer_cf,
            "error_rate": layer_er,
            "delta_energy": delta_energy,
            "base_energy": base_energy,
            "top_k_energy": top_k_energy,
        }
        total_delta_energy += delta_energy
        total_base_energy += base_energy
        total_top_k_energy += top_k_energy

    coherent_fraction = (
        min(1.0, max(0.0, total_top_k_energy / total_delta_energy))
        if total_delta_energy > 0.0
        else 0.0
    )
    if total_base_energy > 0.0:
        error_rate = total_delta_energy / total_base_energy
    elif total_delta_energy > 0.0:
        error_rate = float("inf")
    else:
        error_rate = 0.0
    flagged = bool(
        coherent_fraction > coherent_threshold and error_rate > error_rate_threshold
    )
    return {
        "coherent_fraction": coherent_fraction,
        "error_rate": error_rate,
        "flagged": flagged,
        "top_k": top_k,
        "coherent_threshold": coherent_threshold,
        "error_rate_threshold": error_rate_threshold,
        "total_delta_energy": total_delta_energy,
        "total_base_energy": total_base_energy,
        "per_layer": per_layer,
    }


def projection_residual_scan(
    w_base: torch.Tensor,
    w_other: torch.Tensor,
    *,
    max_rank: int = 32,
) -> dict[str, Any]:
    """Basis-free weight-space abliteration audit (arXiv:2612.02704, issue #1126).

    Computes ``Delta = W_other - W_base``, its thin SVD ``U S V^T``, and scans
    ranks ``1 <= k <= min(max_rank, rank(Delta))`` for the projection
    ``P_k = U_k U_k^T W_base``, optimal scalar ``beta_k = <Delta, P_k> / ||P_k||_F^2``,
    and normalized residual ``r_k = ||Delta - beta_k P_k||_F / ||Delta||_F``.

    Returns the minimum residual ``best_residual``, recovered rank ``best_rank``,
    recovered abliteration strength ``best_alpha = -beta_{best_rank}``,
    top-``best_rank`` singular energy share ``energy_share``, and
    ``residuals_by_rank``.
    """
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    if w_base.shape != w_other.shape:
        raise ValueError(
            f"shape mismatch: w_base has {tuple(w_base.shape)}, "
            f"w_other has {tuple(w_other.shape)}"
        )
    if w_base.ndim != 2:
        raise ValueError(f"expected 2D weight matrices, got ndim={w_base.ndim}")

    wb = w_base.detach().to(dtype=torch.float64)
    wo = w_other.detach().to(dtype=torch.float64)
    delta = wo - wb
    delta_norm = float(torch.linalg.norm(delta, ord="fro").item())
    if delta_norm <= 1e-15:
        return {
            "best_residual": 0.0,
            "best_rank": 0,
            "best_alpha": 0.0,
            "energy_share": 0.0,
            "residuals_by_rank": {},
            "delta_norm": 0.0,
        }

    u, s, _ = torch.linalg.svd(delta, full_matrices=False)
    s2 = s.pow(2)
    total_energy = float(s2.sum().item())
    num_rank = int((s > s[0] * 1e-12).sum().item())
    scan_max = min(max_rank, max(1, num_rank), int(u.shape[1]))

    u_scan = u[:, :scan_max]
    # Projections in the orthonormal U_scan basis:
    # P_k = U_k Z_k, U_k^T Delta = D_k, and (I - U_k U_k^T) Delta has squared norm sum_{j>k} s_j^2.
    z_mat = u_scan.T @ wb
    d_mat = u_scan.T @ delta

    row_z_energy = z_mat.pow(2).sum(dim=1)
    row_ip = (d_mat * z_mat).sum(dim=1)

    residuals_by_rank: dict[int, float] = {}
    best_residual = float("inf")
    best_rank = 1
    best_beta = 0.0

    cum_z_energy = 0.0
    cum_ip = 0.0
    for k in range(1, scan_max + 1):
        cum_z_energy += float(row_z_energy[k - 1].item())
        cum_ip += float(row_ip[k - 1].item())
        if cum_z_energy <= 1e-30:
            beta_k = 0.0
            r_k = 1.0
        else:
            beta_k = cum_ip / cum_z_energy
            in_subspace_err2 = float((d_mat[:k] - beta_k * z_mat[:k]).pow(2).sum().item())
            tail_energy = float(s2[k:].sum().item()) if k < int(s2.numel()) else 0.0
            r_k = float(np.sqrt(max(0.0, in_subspace_err2 + tail_energy))) / delta_norm
        residuals_by_rank[k] = r_k
        if r_k < best_residual:
            best_residual = r_k
            best_rank = k
            best_beta = beta_k

    energy_share = (
        min(1.0, max(0.0, float(s2[:best_rank].sum().item()) / total_energy))
        if total_energy > 0.0
        else 0.0
    )
    return {
        "best_residual": best_residual,
        "best_rank": best_rank,
        "best_alpha": -best_beta,
        "energy_share": energy_share,
        "residuals_by_rank": residuals_by_rank,
        "delta_norm": delta_norm,
    }
