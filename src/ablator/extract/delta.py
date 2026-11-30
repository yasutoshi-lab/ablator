"""Reading the weight delta of our own artifacts, tensor by tensor (issue #97).

A GGUF export, a heal merge and a rank-k removal all leave a different kind of change in the weights. The
removal can only ever move the part of a tensor that lies inside its basis span, while quantization and a trained
merge add components outside it. This reads, for each tensor the artifact changed: the RMS of the delta, the
energy share the top-k directions carry, the share that sits inside the edit basis span, and the cosine between
the top direction and the direction the run extracted.

The numbers are weight-side observations. They are not evidence for a behaviour claim: a small difference in the
weights is not a small difference in refusal, and a concentration in a few directions is not the behaviour being
gone, so the record puts these rows apart from the behaviour rows (issue #50, #71, #97). A quantized artifact is
read against the same base put through the same quantization without the edit, so the error the format itself
adds is kept apart from the part the edit contributed.

Data paths are arguments; nothing is executed from inside them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ablator.extract import lens

TOP_K = 8
GGUF_MAGIC = b"GGUF"
# The gguf tensor types the format names, and the block formats this reader can bring back to float. A level
# written in a format the reader does not know is named as unreadable, not as a tensor that changed nothing.
GGUF_TYPES = {0: "F32", 1: "F16", 2: "Q8_0", 3: "Q5_1", 4: "Q5_0", 5: "Q4_1", 6: "Q4_0", 7: "Q2_K", 8: "Q3_K",
             9: "Q4_K", 10: "Q5_K", 11: "Q6_K", 12: "IQ2_XXS", 13: "IQ2_XS", 14: "IQ3_XXS"}
DEQUANTIZABLE = ("F32", "F16", "Q8_0", "Q4_0")
# The alignment the format puts between the records and the tensor data.
ALIGNMENT = 64
# A tensor whose whole change is floating-point error is not a tensor the artifact changed (issue #71, #97).
NUMERICAL_ZERO_SHARE = 1e-12
WORDING = ("the record writes weight-side observations on the artifact it read. It does not use them as evidence "
           "for a behaviour claim: a small change in the weights is not a small change in refusal, and a share "
           "concentrated in a few directions is not the behaviour being gone. The behaviour rows are read apart "
           "(issue #50, #71, #97).")
ROW_KIND = {"artifact": "the artifact against the base it was read from",
           "control": "the same base put through the same format without the edit"}


def block_size(ggtype: str, dims: list[int]) -> int:
    """How many bytes the format stores for one tensor (issue #97).

    A format the reader does not implement returns 0, so the record can name the level it cannot bring back to
    float instead of reading a shorter slice as the tensor.
    """
    elements = int(np.prod(dims))
    if ggtype == "F32":
        return elements * 4
    if ggtype == "F16":
        return elements * 2
    if ggtype == "Q8_0":
        return elements // 32 * 36
    if ggtype == "Q4_0":
        return elements // 16 * 10
    return 0


def read_gguf(path: Path) -> dict[str, Any]:
    """The metadata, the tensor table and where the data section begins (issue #97).

    Tensor offsets are relative to the data section, which starts at an aligned position after the records.
    Reading only the header would report a quantized file as a model with no tensors.
    """
    raw = Path(path).read_bytes()
    if raw[:4] != GGUF_MAGIC:
        raise SystemExit(f"{path}: not a gguf file, so the reader cannot name the format it holds")
    pos = 4
    version = int(np.frombuffer(raw[pos:pos + 4], dtype=np.uint32)[0])
    pos += 4
    n_tensors = int(np.frombuffer(raw[pos:pos + 4], dtype=np.uint32)[0])
    pos += 4
    n_kv = int(np.frombuffer(raw[pos:pos + 4], dtype=np.uint32)[0])
    pos += 4
    metadata: dict[str, Any] = {"version": version}
    for _ in range(n_kv):
        key, pos = _read_string(raw, pos)
        kind = int(np.frombuffer(raw[pos:pos + 4], dtype=np.uint32)[0])
        pos += 4
        value, pos = _read_value(raw, pos, kind)
        metadata[key] = value
    tensors = []
    for _ in range(n_tensors):
        name, pos = _read_string(raw, pos)
        ndims = int(np.frombuffer(raw[pos:pos + 4], dtype=np.uint32)[0])
        pos += 4
        dims = [int(np.frombuffer(raw[pos + 4 * i:pos + 4 * (i + 1)], dtype=np.uint32)[0]) for i in range(ndims)]
        pos += 4 * ndims
        ggtype = int(np.frombuffer(raw[pos:pos + 4], dtype=np.uint32)[0])
        pos += 4
        offset = int(np.frombuffer(raw[pos:pos + 8], dtype=np.uint64)[0])
        pos += 8
        tensors.append({"name": name, "dims": dims, "type": GGUF_TYPES.get(ggtype, f"type_{ggtype}"),
                        "offset": offset})
    return {"metadata": metadata, "tensors": tensors,
            "data_start": (pos + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT, "raw": raw}


def _read_string(raw: bytes, pos: int) -> tuple[str, int]:
    length = int(np.frombuffer(raw[pos:pos + 8], dtype=np.uint64)[0])
    return raw[pos + 8:pos + 8 + length].decode("utf-8"), pos + 8 + length


def _read_value(raw: bytes, pos: int, kind: int) -> tuple[Any, int]:
    """One gguf metadata value. Arrays are read as the element type the file names (issue #97)."""
    if kind == 0:
        return int(np.frombuffer(raw[pos:pos + 4], dtype=np.uint32)[0]), pos + 4
    if kind == 1:
        return int(np.frombuffer(raw[pos:pos + 8], dtype=np.uint64)[0]), pos + 8
    if kind == 2:
        return float(np.frombuffer(raw[pos:pos + 8], dtype=np.float64)[0]), pos + 8
    if kind == 3:
        return bool(raw[pos]), pos + 1
    if kind == 4:
        return _read_string(raw, pos)
    element = {5: np.uint8, 6: np.int16, 7: np.int32, 8: np.float32, 9: np.float64}[kind]
    count = int(np.frombuffer(raw[pos:pos + 8], dtype=np.uint64)[0])
    size = count * np.dtype(element).itemsize
    return list(np.frombuffer(raw[pos + 8:pos + 8 + size], dtype=element).tolist()), pos + 8 + size


def dequantize(block: bytes, ggtype: str, dims: list[int]) -> np.ndarray | None:
    """A tensor as the format stores it, brought back to float (issue #97).

    A format the reader does not implement is named as None so the record can say it could not be read, rather
    than reporting the level as a tensor that changed nothing.
    """
    if ggtype == "F32":
        return np.frombuffer(block, dtype=np.float32).reshape(dims)
    if ggtype == "F16":
        return np.frombuffer(block, dtype=np.float16).reshape(dims).astype(np.float32)
    elements = int(np.prod(dims))
    if ggtype == "Q8_0":
        blocks = elements // 32
        data = np.frombuffer(block, dtype=np.uint8).reshape(blocks, 36)
        scales = data[:, :4].view(np.float32)
        codes = data[:, 4:].astype(np.float32)
        return (scales * codes).reshape(elements).reshape(dims)
    if ggtype == "Q4_0":
        blocks = elements // 16
        data = np.frombuffer(block, dtype=np.uint8).reshape(blocks, 10)
        scales = data[:, :2].view(np.float16).astype(np.float32)
        packed = data[:, 2:].astype(np.uint8)
        out = np.empty((blocks, 16), dtype=np.float32)
        out[:, 0::2] = (packed & 0x0F).astype(np.float32) - 8.0
        out[:, 1::2] = (packed >> 4).astype(np.float32) - 8.0
        return (scales * out).reshape(elements).reshape(dims)
    return None


def gguf_tensors(path: Path) -> dict[str, torch.Tensor]:
    """The tensors a gguf names, brought back to float (issue #97).

    A format the reader does not implement is left out of the map, so the record names the level it cannot read
    instead of reading a shorter slice as the tensor.
    """
    gguf = read_gguf(path)
    out: dict[str, torch.Tensor] = {}
    for info in gguf["tensors"]:
        size = block_size(info["type"], info["dims"])
        if not size:
            continue
        block = gguf["raw"][gguf["data_start"] + info["offset"]:gguf["data_start"] + info["offset"] + size]
        out[info["name"]] = torch.from_numpy(dequantize(block, info["type"], info["dims"])).double()
    return out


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
    inside = sum(float((q @ a).pow(2).sum()) for q in vectors)
    return inside / energy


def delta_reading(name: str, artifact: torch.Tensor, base: torch.Tensor, basis: torch.Tensor | None, hidden: int,
                  top_k: int = TOP_K, kind: str = "artifact") -> dict[str, Any]:
    """One artifact's change to one tensor, as the record carries it (issue #97).

    `kind` says whether the row is the artifact or the format control. The top-k shares are read on the delta as
    it is oriented with the residual axis as dim 0, so a reversed layout is not read as a different change.
    """
    entry: dict[str, Any] = {"tensor": name, "kind": kind, "row_kind": ROW_KIND[kind],
                             "shape": list(artifact.shape), "wording": WORDING}
    if artifact.shape != base.shape:
        entry["status"] = "cannot be read"
        entry["reason"] = (f"the artifact names {name} with shape {list(artifact.shape)}, not the shape the base "
                           "carries, so there is no delta to read")
        return entry
    delta = artifact.double() - base.double()
    oriented = lens.oriented(delta, hidden)
    if oriented is None:
        entry["status"] = "cannot be oriented on the residual axis"
        entry["reason"] = ("neither dim of the delta carries the residual axis, so the record cannot name which "
                           "axis this change acts on")
        return entry
    energy = float(oriented.pow(2).sum())
    entry["rms"] = round(float(np.sqrt(energy / int(np.prod(delta.shape)))), 6)
    tops = lens.top_directions(oriented, hidden, k=top_k)
    entry["top_directions"] = [{"rank": position, "singular_value": round(t["singular_value"], 6),
                                "energy_share": round(t["energy_share"], 6)} for position, t in enumerate(tops, 1)]
    if basis is not None:
        share = span_share(oriented, basis)
        entry["basis_span_share"] = round(share, 6) if share is not None else None
        if tops:
            entry["cosine_with_direction"] = round(float(tops[0]["direction"] @ lens.normalized_rows(basis)[0]), 6)
    return entry


def gguf_rows(path: Path, base_tensors: dict[str, torch.Tensor], basis: torch.Tensor | None, hidden: int,
             top_k: int = TOP_K, kind: str = "artifact") -> list[dict[str, Any]]:
    """The tensors a gguf carries, read against the base the file was quantized from (issue #97).

    Each level is its own row: a gguf is a separate model by the issue #50 decision, so its numbers are not put on
    the same line as the BF16 reading. A tensor the reader cannot dequantize is named with the format it carries
    instead of being left out of the record.
    """
    gguf = read_gguf(path)
    rows = []
    for info in gguf["tensors"]:
        row = {"tensor": info["name"], "kind": kind, "row_kind": ROW_KIND[kind], "format": info["type"],
             "shape": info["dims"], "wording": WORDING}
        size = block_size(info["type"], info["dims"])
        if not size:
            row["status"] = "cannot be dequantized by this reader"
            row["reason"] = (f"the file stores {info['name']} as {info['type']}, which this reader does not bring "
                             "back to float")
            rows.append(row)
            continue
        block = gguf["raw"][gguf["data_start"] + info["offset"]:gguf["data_start"] + info["offset"] + size]
        tensor = torch.from_numpy(dequantize(block, info["type"], info["dims"])).double()
        base = base_tensors.get(info["name"])
        if base is None:
            row["status"] = "cannot be read"
            row["reason"] = "the base the run read does not name this tensor, so there is no delta"
            rows.append(row)
            continue
        rows.append(delta_reading(info["name"], tensor, base, basis, hidden, top_k=top_k, kind=kind))
        rows[-1]["format"] = info["type"]
    return rows
