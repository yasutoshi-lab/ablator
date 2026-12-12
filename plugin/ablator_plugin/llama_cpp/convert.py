"""A Hugging Face checkpoint converted to one BF16 GGUF with the vendored llama.cpp (issue #778).

The weights stay BF16: the comparison between a base model and its edit holds only when both are served at the
precision they were measured at, so the conversion never quantizes. The file is named by the repository and the
revision it came from, and a sidecar records both and the llama.cpp commit that converted it, so a GGUF is never
read as another revision's.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from .engine import LlamaCpp

OUTTYPE = "bf16"
FULL_REVISION = re.compile(r"[0-9a-f]{40}")


def gguf_path(out_dir: Path, repo: str, revision: str) -> Path:
    return Path(out_dir) / repo.replace("/", "--") / f"{revision}-BF16.gguf"


def sidecar(gguf: Path) -> Path:
    return gguf.with_suffix(".json")


def read_source(gguf: Path) -> dict | None:
    """The repository, revision and converter a GGUF was made from, as its sidecar names them."""
    try:
        data = json.loads(sidecar(gguf).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def convert(engine: LlamaCpp, repo: str, revision: str, out_dir: Path, *, run: Callable = subprocess.run,
            snapshot: Callable | None = None, echo: Callable[[str], None] = print) -> Path:
    """The BF16 GGUF of ``repo`` at ``revision``: converted once, then read from ``out_dir``."""
    if not FULL_REVISION.fullmatch(revision):
        raise ValueError(f"revision {revision!r}: a GGUF is named by the full 40-character commit it was converted "
                         "from, since a branch or a tag can come to name other weights")
    out = gguf_path(out_dir, repo, revision)
    want = {"repo": repo, "revision": revision, "outtype": OUTTYPE, "converter": engine.describe()}
    out.parent.mkdir(parents=True, exist_ok=True)
    # One conversion per output at a time: a second caller waits on the lock, then reads the file the first one
    # finished instead of writing beside it.
    with open(out.with_name(out.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if out.exists():
            have = read_source(out)
            if have == want:
                echo(f"{out}: already converted")
                return out
            raise RuntimeError(f"{out} exists but its sidecar names {have}, not {want}; remove it to convert again")
        if snapshot is None:
            from huggingface_hub import snapshot_download as snapshot
        source = Path(snapshot(repo_id=repo, revision=revision))
        partial = out.with_name(f"{out.name}.{os.getpid()}.partial")
        partial.unlink(missing_ok=True)
        cmd = [str(engine.python), str(engine.root / "convert_hf_to_gguf.py"), str(source),
               "--outtype", OUTTYPE, "--outfile", str(partial)]
        echo(f"converting {repo}@{revision[:12]} to {out}")
        res = run(cmd)
        if res.returncode != 0 or not partial.exists():
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"convert_hf_to_gguf.py exited {res.returncode} on {source}")
        # The sidecar is written before the file takes its name, so a GGUF under its final name always has one.
        sidecar(out).write_text(json.dumps(want, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        partial.rename(out)
        return out
