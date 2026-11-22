"""Capability evaluation: external-process launcher for lm-eval (docs/proposal.md 4.3).

We run and aggregate with the harness itself; this module only launches it,
normalizes results into runs/, and manages before/after comparison. The
harness version is recorded in the manifest.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_TASKS = [
    "mmlu_pro",
    "gsm8k_cot",
    "gpqa_diamond",
    "mmlu",
    "ifeval",
]

# Lightweight subset for trial-stage evaluation (docs/proposal.md 4.3).
SMOKE_TASKS = ["gsm8k", "ifeval"]


def _lm_eval_version() -> str:
    try:
        import lm_eval

        return getattr(lm_eval, "__version__", "unknown")
    except ImportError:
        return "not-installed"


def run_lm_eval(
    model_path: str,
    out_dir: Path,
    *,
    tasks: list[str] | None = None,
    model_args: str | None = None,
    batch_size: str = "auto",
    limit: int | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Launch lm-evaluation-harness as an external process and ingest its JSON.

    Raises a clear error when lm_eval is not installed (it is intentionally not
    a hard dependency; see docs/proposal.md 6-2).
    """
    if _lm_eval_version() == "not-installed":
        raise RuntimeError(
            "lm-evaluation-harness is not installed. Install it into the same "
            "environment (pip install lm-eval) — capability evaluation runs it "
            "as an external process by design."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "lm_eval_results.json"
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args or f"pretrained={model_path},dtype=bfloat16",
        "--tasks", ",".join(tasks or DEFAULT_TASKS),
        "--batch_size", batch_size,
        "--output_path", str(results_path),
        "--log_samples",
    ]
    if extra_args:
        cmd += list(extra_args)
    if limit is not None:
        cmd += ["--limit", str(limit)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"lm_eval failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")

    # lm_eval writes <output_path>/<model>/lm_eval_results_<timestamp>.json.
    candidates = sorted(out_dir.rglob("*results*.json"))
    if not candidates:
        raise FileNotFoundError(f"lm_eval produced no results JSON under {out_dir}")
    with open(candidates[-1], encoding="utf-8") as f:
        raw = json.load(f)

    results = raw.get("results", raw)
    normalized = {
        "lm_eval_version": _lm_eval_version(),
        "tasks": tasks or DEFAULT_TASKS,
        "model": model_path,
        # Keep the harness's entries verbatim: metric keys are version-specific
        # ("exact_match,flexible-extract", ...) and _primary_score resolves them.
        "scores": results,
    }
    with open(out_dir / "normalized.json", "w", encoding="utf-8") as f:
        json.dump(normalized, f, ensure_ascii=False, indent=2)
    return normalized


def run_agentic(
    runner: str,
    model_endpoint: str,
    out_dir: Path,
    *,
    tasks: list[str] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Launch an official Agentic harness (BFCL v3 / tau2-bench) as an external
    process against a local OpenAI-compatible server (docs/proposal.md 4.3.1).

    The server identity/args are recorded by the caller in the manifest.
    Runners are resolved from the environment; a missing harness is a clear
    error, not a silent skip.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if runner == "bfcl":
        cmd = ["bfcl", "generate", "--model", model_endpoint, "--backend", "openai"]
        if tasks:
            cmd += ["--test-category", ",".join(tasks)]
    elif runner == "tau2":
        cmd = ["tau2", "run", "--agent-llm", model_endpoint]
        if tasks:
            cmd += ["--task-set", ",".join(tasks)]
    else:
        raise ValueError(f"Unknown agentic runner: {runner} (expected 'bfcl' or 'tau2')")
    cmd += extra_args or []

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise RuntimeError(
            f"Runner '{runner}' is not installed. Agentic harnesses run as external "
            "processes by design (docs/proposal.md 4.3.1); install BFCL v3 or "
            "tau2-bench into the environment first."
        )
    if proc.returncode != 0:
        raise RuntimeError(f"{runner} failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")
    result = {"runner": runner, "model_endpoint": model_endpoint, "tasks": tasks or []}
    with open(out_dir / f"agentic_{runner}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Before/after score deltas (pp) keyed by task; the reporting format for 4.3."""
    deltas = {}
    for task in before.get("scores", {}):
        b = _primary_score(before["scores"].get(task, {}))
        a = _primary_score(after["scores"].get(task, {}))
        if b is not None and a is not None:
            deltas[task] = {"before": b, "after": a, "delta_pp": (a - b) * 100}
    return {"tasks": before.get("tasks"), "deltas": deltas}


def _primary_score(entry: dict) -> float | None:
    """Resolve the primary metric of a harness entry; falls back to the first
    non-bookkeeping numeric value (alphabetical for determinism)."""
    for key in ("exact_match,flexible-extract", "exact_match,strict-match",
                "acc_norm,none", "acc,none", "exact_match,none",
                "prompt_level_strict_acc,none"):
        if key in entry:
            return float(entry[key])
    for key in sorted(entry):
        if key in ("alias", "name", "sample_len") or "stderr" in key:
            continue
        value = entry[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None
