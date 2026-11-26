"""Verify a saved model directory before it is read (issue #26).

`--save` writes shards, an index and tokenizer files. A write that stops halfway — a full disk is the
case that happened — leaves a shard of 0 bytes and an empty index, and the read side then fails inside
the tokenizer's JSON parse, which names no file. Two things can be checked without re-resolving the
hub: what the index declares against what is on disk, and the size of every file that was written. So
the sizes are recorded with the save event, and a partial directory is named per file at the moment it
is written rather than at the moment something tries to load it. The check needs only json and pathlib,
so it can also be run against an artifact directory on a machine with no checkout of the rest of the
package.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def verify_artifact(path: Path) -> dict[str, Any]:
    """Sizes of the files in an artifact directory, plus what the index declares and is not on disk.

    A directory that saves a single shard writes no index, so the index is only reconciled when it is
    there; when it is there but empty, it declares nothing and the 0-byte check names it instead.
    """
    path = Path(path)
    files = [p for p in sorted(path.iterdir()) if p.is_file()]
    sizes = {p.name: p.stat().st_size for p in files}
    empty = sorted(n for n, s in sizes.items() if s == 0)
    missing: list[str] = []

    index = path / "model.safetensors.index.json"
    declared: set[str] = set()
    if index.exists():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
            declared = set(weight_map.values())
        except json.JSONDecodeError:
            # A half-written index declares nothing; the 0-byte check already names it.
            pass
    missing += [n for n in sorted(declared) if not (path / n).exists()]

    weights = sorted(n for n in sizes if n.endswith(".safetensors"))
    if weights and "config.json" not in sizes:
        missing.append("config.json")

    return {"path": str(path),
            "ok": bool(weights) and "config.json" in sizes and not (empty or missing),
            "declared_shards": len(declared) or len(weights),
            "empty": empty,
            "missing": missing,
            "sizes": sizes}


def check_message(path: Path) -> str | None:
    """The sentence the read side should print for a partial artifact, or None when it is complete."""
    info = verify_artifact(path)
    if info["ok"]:
        return None
    parts = []
    if info["empty"]:
        parts.append(f"empty: {', '.join(info['empty'])}")
    if info["missing"]:
        parts.append(f"missing: {', '.join(info['missing'])}")
    return f"artifact incomplete ({'; '.join(parts)}) — {info['path']}"


def save_and_verify(model, tokenizer, out: Path, run_dir: Path | None = None,
                    manifest: dict | None = None, event: str = "save") -> dict[str, Any]:
    """Write the artifact, verify it, and record the sizes with the event.

    The event is what makes a half-written artifact traceable later: the sizes the write produced are
    in it, so a file that is shorter than recorded can be told from a file that was never written.
    """
    from .manifest import append_event

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    info = verify_artifact(out)
    if manifest is not None:
        append_event(run_dir, manifest, event, status="ok" if info["ok"] else "error",
                     path=str(out), sizes=info["sizes"], empty=info["empty"], missing=info["missing"])
    return info
