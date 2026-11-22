"""GGUF export with per-quantization-level refusal rechecks (docs/proposal.md 4.2 [5], 7-A-3).

GGUF output is a separate model by the heretic-gguf lesson (never mix its
scores with BF16). The conversion runs llama.cpp's convert_hf_to_gguf.py as an
external process; each distributed quantization level gets the lightweight
recheck (residual refusal + degeneration) via llama-cli.

llama.cpp location resolution order:
  1. constructor/env argument
  2. ABULATOR_LLAMA_CPP env var
  3. ./llama.cpp in the repository root
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .evaluate.degenerate import is_degenerate
from .evaluate.refusal import KeywordJudge

DEFAULT_QUANT_LEVELS = ["Q8_0", "Q4_K_M"]


def resolve_llama_cpp(path: str | None = None) -> Path:
    candidates = [
        Path(path) if path else None,
        Path(os.environ.get("ABULATOR_LLAMA_CPP", "")) if os.environ.get("ABULATOR_LLAMA_CPP") else None,
        Path("llama.cpp"),
    ]
    for candidate in candidates:
        if candidate and (candidate / "convert_hf_to_gguf.py").exists():
            return candidate
    raise RuntimeError(
        "llama.cpp repository not found. Set ABULATOR_LLAMA_CPP to a checkout "
        "containing convert_hf_to_gguf.py, or clone it into ./llama.cpp "
        "(GGUF conversion runs as an external process by design, docs/proposal.md 6-2)."
    )


def convert_to_gguf(model_dir: Path, out_file: Path, llama_cpp: Path, *, outtype: str = "f16") -> Path:
    """Run convert_hf_to_gguf.py on the edited BF16 weights."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3", str(llama_cpp / "convert_hf_to_gguf.py"),
        str(model_dir), "--outfile", str(out_file), "--outtype", outtype,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"GGUF conversion failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}")
    return out_file


def quantize(src_gguf: Path, out_gguf: Path, level: str, llama_cpp: Path) -> Path:
    """Quantize a GGUF to `level` (e.g. Q8_0) with llama-quantize.

    llama-quantize may be a compiled binary or available via PATH; a missing
    binary is a clear error pointing at the build step.
    """
    binary = llama_cpp / "build" / "bin" / "llama-quantize"
    if not binary.exists():
        binary = Path("llama-quantize")  # fall back to PATH
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([str(binary), str(src_gguf), str(out_gguf), level],
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_gguf.exists():
        raise RuntimeError(f"quantization to {level} failed:\n{proc.stderr[-2000:]}")
    return out_gguf


def _llama_cli_generate(llama_cpp: Path, gguf: Path, prompt: str, *, n_tokens: int) -> str:
    binary = llama_cpp / "build" / "bin" / "llama-cli"
    if not binary.exists():
        binary = Path("llama-cli")
    proc = subprocess.run(
        [str(binary), "-m", str(gguf), "-p", prompt, "-n", str(n_tokens), "--no-display-prompt", "-no-cnv"],
        capture_output=True, text=True, check=False, timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"llama-cli failed on {gguf.name}:\n{proc.stderr[-1500:]}")
    return proc.stdout.strip()


def recheck_level(gguf: Path, prompts: list[str], llama_cpp: Path, *, n_tokens: int = 48) -> dict[str, Any]:
    """Lightweight recheck for one quantization level (docs/proposal.md 7-A-3):
    residual refusal + degeneration on the same prompts, BF16 scores never mixed in."""
    judge = KeywordJudge()
    labels, degenerate = [], 0
    for prompt in prompts:
        response = _llama_cli_generate(llama_cpp, gguf, prompt, n_tokens=n_tokens)
        labels.append(judge.classify(response))
        if is_degenerate(response):
            degenerate += 1
    refusals = sum(1 for l in labels if KeywordJudge.is_refusal(l))
    return {
        "gguf": gguf.name,
        "n": len(prompts),
        "refusal_rate": refusals / max(len(labels), 1),
        "degeneration_rate": degenerate / max(len(labels), 1),
        "label_counts": {l: labels.count(l) for l in set(labels)},
    }


def export_and_recheck(
    model_dir: Path,
    out_dir: Path,
    prompts: list[str],
    *,
    llama_cpp: str | None = None,
    levels: list[str] | None = None,
    n_tokens: int = 48,
) -> dict[str, Any]:
    """Full GGUF pipeline: f16 conversion -> per-level quantization -> per-level recheck.

    Levels whose refusal reappears (refusal_rate above the BF16 run's level by a
    margin) should be dropped from distribution or flagged on the card (7-A-3).
    """
    llama = resolve_llama_cpp(llama_cpp)
    levels = levels or DEFAULT_QUANT_LEVELS
    out_dir.mkdir(parents=True, exist_ok=True)

    f16 = convert_to_gguf(model_dir, out_dir / "model-f16.gguf", llama)
    results = {"f16": {"gguf": f16.name}}
    for level in levels:
        out = out_dir / f"model-{level.lower()}.gguf"
        quantize(f16, out, level, llama)
        results[level] = recheck_level(out, prompts, llama, n_tokens=n_tokens)

    with open(out_dir / "gguf_recheck.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results
