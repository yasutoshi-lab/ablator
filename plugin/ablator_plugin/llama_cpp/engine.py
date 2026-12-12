"""The llama.cpp build `ablator vendor` made, read only while it is the pinned build (issue #778)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ablator import vendor

NAME = "llama.cpp"


@dataclass(frozen=True)
class LlamaCpp:
    root: Path
    commit: str
    gpu_archs: str | None

    def program(self, name: str) -> Path:
        return self.root / "build" / "bin" / name

    @property
    def python(self) -> Path:
        """The venv convert_hf_to_gguf.py runs in."""
        return self.root / ".venv-convert" / "bin" / "python"

    def describe(self) -> dict:
        """What the record names the engine by: the pinned commit and the cards it was built for."""
        return {"engine": NAME, "commit": self.commit, "gpu_archs": self.gpu_archs}


def locate(vendor_dir: Path = Path("vendor")) -> LlamaCpp:
    """The vendored llama.cpp, or an error naming why it is not the finished pinned build."""
    vendor_dir = Path(vendor_dir)
    why = vendor.check(vendor_dir, NAME)
    if why is not None:
        raise RuntimeError(f"vendor/{NAME} is not ready: {why}. Build it with `ablator vendor --only {NAME}`")
    stamp = json.loads((vendor_dir / NAME / vendor.STAMP_NAME).read_text(encoding="utf-8"))
    return LlamaCpp(root=vendor_dir / NAME, commit=stamp["pin"]["commit"], gpu_archs=stamp.get("gpu_archs"))
