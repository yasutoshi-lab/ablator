"""The weight delta of our own artifacts, read tensor by tensor (issue #97).

The reading `huihui_delta.py` applies to a reference model is applied here to the artifacts ablator produces: the
BF16 edit, the heal merge, and each GGUF quantization level. For every tensor the artifact changed, the record
writes the RMS of the delta, the energy share the top-k directions carry, the share inside the edit basis span,
and the cosine between the top direction and the direction the run extracted.

A quantized level is its own row, and the control beside it is the same base put through the same format without
the edit: without that control the record cannot tell the error the format adds from the part the edit
contributed. A BF16 artifact row is already the delta against the base, so it names no control. The numbers are
weight-side observations and are not read as evidence for a behaviour claim (issue #50, #71, #97). Data paths are
arguments; nothing is executed from inside them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.extract import delta
from scripts.huihui_delta import snapshot_dir, weight_map

CONTROL_UNMEASURED = "unmeasured"
CONTROL_REASON = ("the run read no control on the same base through the same format, so the record cannot tell "
                  "the error the format adds from the part the edit contributed (issue #97, #50)")


def read_basis(path: str) -> torch.Tensor:
    """The directions the run recorded, read as the artifact stores them (issue #71, #97)."""
    p = Path(path)
    if p.suffix == ".safetensors":
        return load_file(p)["direction"].double()
    return torch.load(p, map_location="cpu").double()


def read_tensors(path: str) -> dict[str, torch.Tensor]:
    """Every tensor a checkpoint names, read as the file stores it (issue #97, #71).

    A gguf path is read through the format's own records, so a quantized control is not sent to the safetensors
    reader. A directory holding one file is read through the same path as a sharded one, so a single-file
    artifact is not treated as having no tensors.
    """
    d = Path(path)
    if d.suffix == ".gguf":
        return delta.gguf_tensors(d)
    if d.suffix == ".safetensors":
        return {key: tensor.double() for key, tensor in load_file(d).items()}
    snap = snapshot_dir(d)
    map_ = weight_map(snap)
    out: dict[str, torch.Tensor] = {}
    for file in sorted(set(map_.values())):
        with safe_open(snap / file, framework="pt") as f:
            for key in f.keys():  # noqa: SIM118
                out[key] = f.get_tensor(key).double()
    return out


def build_record(args) -> dict[str, Any]:
    base = read_tensors(args.base)
    basis = read_basis(args.basis)
    hidden = int(basis.shape[-1])
    record: dict[str, Any] = {"model": args.model, "base": str(args.base), "basis": args.basis,
                              "hidden": hidden, "top_k": args.top_k, "wording": delta.WORDING, "rows": []}

    if args.artifact:
        artifact = read_tensors(args.artifact)
        for key, tensor in sorted(artifact.items()):
            row = delta.delta_reading(key, tensor, base[key], basis, hidden, args.top_k) if key in base else {
                "tensor": key, "kind": "artifact", "row_kind": delta.ROW_KIND["artifact"],
                "shape": list(tensor.shape), "artifact": str(args.artifact), "wording": delta.WORDING,
                "status": "cannot be read",
                "reason": f"the base the run read does not name {key}, so there is no delta"}
            row["artifact"] = str(args.artifact)
            record["rows"].append(row)

    control_base = read_tensors(args.quantized_base) if args.quantized_base else None
    for path in args.gguf:
        for row in delta.gguf_rows(Path(path), base, basis, hidden, args.top_k):
            row["artifact"] = str(path)
            key = row["tensor"]
            if control_base is None:
                row["control"] = {"status": CONTROL_UNMEASURED, "reason": CONTROL_REASON}
            elif key not in control_base or key not in base:
                row["control"] = {"status": "cannot be read",
                                  "reason": (f"{args.quantized_base} or the base does not name {key}, so the "
                                             "level cannot be read against the format's own error")}
            else:
                control = delta.delta_reading(key, control_base[key], base[key], basis, hidden, args.top_k,
                                             kind="control")
                control["artifact"] = str(args.quantized_base)
                row["control"] = control
            record["rows"].append(row)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Read the weight delta of our own artifacts (issue #97).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base", required=True, help="the checkpoint the delta is read against")
    parser.add_argument("--basis", required=True, help="the direction file the run recorded")
    parser.add_argument("--artifact", default=None, help="the edited artifact (a safetensors file or directory)")
    parser.add_argument("--gguf", action="append", default=[],
                        help="a gguf level to read. Each level is its own row (issue #50, #97)")
    parser.add_argument("--quantized-base", default=None,
                        help="the same base put through the same quantization without the edit, as the control "
                             "for a gguf level (issue #97)")
    parser.add_argument("--top-k", type=int, default=delta.TOP_K)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    record = build_record(args)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
