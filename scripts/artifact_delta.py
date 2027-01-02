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
import mmap
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.extract import delta
from scripts.huihui_delta import snapshot_dir, weight_map

CONTROL_UNMEASURED = "unmeasured"
# The format names the record uses for a control read from a checkpoint, so a safetensors control is matched on the
# dtype its tensor carries (issue #97, PR #110 review round 3).
DTYPE_NAMES = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}
CONTROL_REASON = ("the run read no control on the same base through the same format, so the record cannot tell "
                  "the error the format adds from the part the edit contributed (issue #97, #50)")


class Checkpoint:
    """The tensors a checkpoint names, read one at a time (issue #97, PR #110 review round 1).

    Reading every weight as float64 holds two full copies of a 27B checkpoint at once, which is tens of gigabytes
    before the first comparison. A gguf of the same size is several gigabytes on its own. Both are read through a
    mapping or an open file, so one tensor is materialized at a time.
    """

    def __init__(self, path: str):
        self.path = Path(path)
        self.gguf = None
        self.data = None
        self.handle = None
        self.dir = None
        self.map = None
        if self.path.suffix == ".gguf":
            self.handle = open(self.path, "rb")  # noqa: SIM115  # the mapping needs the file open while it is read
            self.data = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
            self.gguf = delta.parse_gguf(self.data, self.path)
        elif self.path.is_file():
            # A single-file checkpoint writes no index, so the map is the file itself (issue #71, #97).
            self.dir, self.map = self.path.parent, None
        else:
            self.dir = snapshot_dir(self.path)
            self.map = weight_map(self.dir)

    def _key(self, info: dict[str, Any]) -> str | None:
        """The checkpoint key a gguf record names, read through its family's mapping (issue #277)."""
        return delta.hf_key(info["name"], delta.family_of(self.gguf["metadata"]))

    def named(self) -> list[str]:
        """The checkpoint keys the file names, in the order the record reads them (issue #97)."""
        if self.gguf is not None:
            return [self._key(info) for info in self.gguf["tensors"]]
        if self.map is not None:
            return sorted(self.map)
        with safe_open(self.path, framework="pt") as f:
            return sorted(f.keys())

    def formats(self) -> set[str]:
        """The tensor formats the file carries, so a control can be checked against the level it is put beside."""
        if self.gguf is not None:
            return {info["type"] for info in self.gguf["tensors"]}
        return set()

    def type_of(self, key: str) -> str | None:
        """The format the file carries for a key, so a control is checked against the row it is put beside
        (issue #97, PR #110 review rounds 2 and 3).

        A safetensors control names no ggml type, but its tensor has a dtype: a control that carries the same
        dtype as the row reads is the same error to separate, so it is not refused for being a checkpoint.
        """
        if self.gguf is None:
            tensor = self.get_raw(key)
            return DTYPE_NAMES.get(tensor.dtype) if tensor is not None else None
        for info in self.gguf["tensors"]:
            if self._key(info) == key:
                return info["type"]
        return None

    def get_raw(self, key: str) -> torch.Tensor | None:
        """One tensor as the file stores it, without widening it: the dtype the file carries is what a control is
        matched on (issue #97, PR #110 review round 3)."""
        if self.gguf is not None:
            return self._gguf_tensor(key)
        found = self.resolved_key(key)
        if found is None:
            return None
        file = self.map[found] if self.map is not None else self.path.name
        with safe_open(self.dir / file, framework="pt") as f:
            return f.get_tensor(found)

    def resolved_key(self, key: str) -> str | None:
        """The key a safetensors checkpoint carries a mapped key under, or None when it carries none of them.

        A checkpoint whose decoder sits inside a multimodal model carries the mapped key under its decoder prefix,
        so a base and a safetensors control are both read there (issue #277, PR #344 review round 2). A gguf is
        read by its own names, so the key is its own.
        """
        if self.gguf is not None:
            return key
        for candidate in delta.decoder_key_candidates(key):
            if self.map is not None:
                if candidate in self.map:
                    return candidate
                continue
            with safe_open(self.path, framework="pt") as f:
                if candidate in f.keys():  # noqa: SIM118
                    return candidate
        return None

    def get(self, key: str) -> torch.Tensor | None:
        """One tensor as float64, read for a comparison (issue #97, PR #110 review round 2)."""
        tensor = self.get_raw(key)
        return tensor.double() if tensor is not None else None

    def _gguf_tensor(self, key: str) -> torch.Tensor | None:
        if self.gguf is not None:
            for info in self.gguf["tensors"]:
                if self._key(info) != key:
                    continue
                size = delta.block_size(info["type"], info["dims"])
                if not size or info["type"] not in delta.DEQUANTIZABLE:
                    return None
                start = self.gguf["data_start"] + info["offset"]
                block = self.data[start:start + size]
                tensor = torch.from_numpy(delta.dequantize(block, info["type"], info["dims"])).double().reshape(
                    delta.hf_shape(info["dims"]))
                # A control goes through the same conversion as the level, so it is taken back the same way, at the
                # same float64 the level is, and a tensor the run cannot take back is not read against the base
                # (issue #277, PR #344 review round 3).
                return delta.undo_conversion(tensor, info["name"], self.gguf["metadata"])[0]
            return None
        if self.map is not None:
            file = self.map.get(key)
            if file is None:
                return None
        else:
            # A single-file checkpoint has no index, so the record has to ask whether the file names the key
            # before reading it: `get_tensor` on an absent key raises and stops the whole record (issue #97,
            # PR #110 review round 2).
            file = self.path.name
        with safe_open(self.dir / file, framework="pt") as f:
            if key not in f.keys():  # noqa: SIM118
                return None
            return f.get_tensor(key).double()

    def gguf_info(self, key: str) -> dict[str, Any] | None:
        """The gguf record that carries a checkpoint key, so a row can name the format it read (issue #97)."""
        if self.gguf is None:
            return None
        for info in self.gguf["tensors"]:
            if self._key(info) == key:
                return info
        return None

    def close(self) -> None:
        if self.data is not None:
            self.data.close()
        if self.handle is not None:
            self.handle.close()


def read_basis(path: str) -> torch.Tensor:
    """The directions the run recorded, read as the artifact stores them (issue #71, #97)."""
    p = Path(path)
    if p.suffix == ".safetensors":
        with safe_open(p, framework="pt") as f:
            return f.get_tensor("direction").double()
    return torch.load(p, map_location="cpu", weights_only=True).double()


def match_controls(args) -> dict[str, Checkpoint]:
    """Each level is put beside a control that carries the same format (issue #97, PR #110 review round 1).

    Different levels add different format errors, so one control cannot stand in for several levels: the run names
    each control as `level=path`, and a control whose file carries another format is refused instead of being put
    beside a level it does not match.
    """
    controls: dict[str, Checkpoint] = {}
    for entry in args.control:
        level, path = entry.split("=", 1)
        control = Checkpoint(path)
        formats = control.formats()
        if formats and level not in formats:
            raise SystemExit(f"{path}: the run named the control as {level}, but the file carries "
                             f"{sorted(formats)}, so it is not the same format as that level")
        controls[level] = control
    return controls


def basis_layout(args, basis: torch.Tensor, base: Checkpoint) -> tuple[str, str]:
    """Whether the stored direction is a rank-k basis or a per-layer stack, and what decided it (issue #191).

    A per-layer stack is `(L+1, hidden)` with the embedding at row 0, so each tensor is read against its own layer's
    row. A rank-k basis of L+1 rows has the same shape, so the shape alone does not decide the layout: `auto` reads
    one row as the basis it is, a row count that cannot be a stack as a basis, and refuses to pick when the rows
    could be either or the base names no layer count to tell (PR #235 review round 1).
    """
    named = getattr(args, "basis_layout", "auto")
    if named != "auto":
        return named, "the flag named it"
    rows = int(basis.shape[0]) if basis.dim() == 2 else 1
    if rows == 1:
        return "basis", "the basis holds one row, which is the same direction read either way"
    layers = None
    config = (base.dir / "config.json") if base.dir is not None else None
    if config is not None and config.is_file():
        from ablator.edit.weights import layer_count_from

        layers, _ = layer_count_from(json.loads(config.read_text(encoding="utf-8")))
    if layers is not None and rows != layers + 1:
        return "basis", f"the basis holds {rows} rows, which is not the base's {layers} layers plus one"
    why = (f"the basis holds {rows} rows, the base's {layers} layers plus one, which a rank-{rows} basis also holds"
           if layers is not None else f"the base names no layer count to read the basis's {rows} rows against")
    raise SystemExit(f"{why}, so the layout is not decided from the shape: pass --basis-layout basis or "
                     "--basis-layout per_layer (issue #191)")


def build_record(args) -> dict[str, Any]:
    base = Checkpoint(args.base)
    basis = read_basis(args.basis)
    hidden = int(basis.shape[-1])
    controls = match_controls(args)
    layout, layout_named_by = basis_layout(args, basis, base)
    record: dict[str, Any] = {"model": args.model, "base": str(args.base), "basis": args.basis,
                              "hidden": hidden, "top_k": args.top_k, "wording": delta.WORDING, "rows": [],
                              "basis_layout": layout, "basis_layout_named_by": layout_named_by}

    for path in ([args.artifact] if args.artifact else []) + list(args.gguf):
        artifact = Checkpoint(path)
        if artifact.gguf is not None:
            rows = delta.gguf_rows(Path(path), base, basis, hidden, args.top_k, data=artifact.data,
                                   basis_layout=layout)
        else:
            rows = [delta.delta_reading(key, artifact.get(key), base.get(key), basis, hidden, args.top_k,
                                        basis_layout=layout)
                    if artifact.get(key) is not None and base.get(key) is not None
                    else {"tensor": key, "kind": "artifact", "row_kind": delta.ROW_KIND["artifact"],
                          "wording": delta.WORDING, "status": "cannot be read",
                          "reason": (f"{path} does not name {key} in a format this reader can read, or the base "
                                     "does not name it, so there is no delta")}
                    for key in artifact.named()]
        for row in rows:
            row["artifact"] = str(path)
            # A gguf mixes formats: the matrices are quantized while the norm weights are often carried as F32,
            # so the control has to be the one named for the format this row reads, and it has to carry that
            # format on the same tensor (issue #97, PR #110 review round 2).
            ggtype = row.get("format")
            if ggtype is not None:
                control = controls.get(ggtype)
                key = row.get("checkpoint_key") or row.get("tensor")
                if control is None:
                    row["control"] = {"status": CONTROL_UNMEASURED, "reason": CONTROL_REASON}
                elif control.type_of(key) != ggtype:
                    row["control"] = {"status": "cannot be read", "kind": "control",
                                      "row_kind": delta.ROW_KIND["control"], "artifact": str(control.path),
                                      "format": ggtype,
                                      "reason": (f"the control named for {ggtype} carries {key} as "
                                                 f"{control.type_of(key)}, not as the format this row reads, so the "
                                                 "two are not the same error to separate")}
                else:
                    row["control"] = _control_row(control, key, base, basis, hidden, args.top_k, path, ggtype,
                                                  layout)
            record["rows"].append(row)
        artifact.close()

    base.close()
    for control in controls.values():
        control.close()
    return record


def _control_row(control: Checkpoint, key: str, base: Checkpoint, basis: torch.Tensor, hidden: int, top_k: int,
                 level_path: str, level: str, layout: str = "basis") -> dict[str, Any]:
    """The control's row for the same tensor, read through the same format (issue #97, PR #110 round 1)."""
    # The base is read under the decoder prefix it carries, as the level's row read it (issue #277).
    tensor, (base_tensor, _base_key) = control.get(key), delta.base_tensor(base, key)
    if tensor is None or base_tensor is None:
        return {"status": "cannot be read", "kind": "control", "row_kind": delta.ROW_KIND["control"],
                "artifact": str(control.path),
                "reason": (f"the control named for {level} does not name {key} in a format this reader can read, "
                           f"so the level {level_path} cannot be read against it")}
    row = delta.delta_reading(key, tensor, base_tensor, basis, hidden, top_k, kind="control", basis_layout=layout)
    row["artifact"] = str(control.path)
    row["format"] = level
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Read the weight delta of our own artifacts (issue #97).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base", required=True, help="the checkpoint the delta is read against")
    parser.add_argument("--basis", required=True, help="the direction file the run recorded")
    parser.add_argument("--artifact", default=None, help="the edited artifact (a safetensors file or directory)")
    parser.add_argument("--gguf", action="append", default=[],
                        help="a gguf level to read. Each level is its own row (issue #50, #97)")
    parser.add_argument("--control", action="append", default=[],
                        help="a control as `level=path`: the same base put through the same quantization without "
                             "the edit. Each level is read beside the control that carries its format (issue #97, "
                             "PR #110 review round 1)")
    parser.add_argument("--top-k", type=int, default=delta.TOP_K)
    parser.add_argument("--basis-layout", choices=["auto", "basis", "per_layer"], default="auto",
                        help="whether the direction file is a rank-k basis or a per-layer stack (L+1 rows, the "
                             "embedding at row 0). auto decides only when the shape cannot be the other layout, and "
                             "asks for the flag otherwise (issue #191)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    record = build_record(args)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
