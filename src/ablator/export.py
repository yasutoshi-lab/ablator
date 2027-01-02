"""GGUF export with per-quantization-level refusal rechecks (docs/pipeline.md 4.2 [5], docs/evaluation.md 7-A-3).

GGUF output is a separate model by the heretic-gguf lesson (never mix its
scores with BF16). The conversion runs llama.cpp's convert_hf_to_gguf.py as an
external process; each distributed quantization level gets the lightweight
recheck (residual refusal + degeneration) via llama-cli.

The recheck is read on the same prompts and the same conditions as the arm it is
quantized from (issue #50): greedy decoding, the run's generation budget, the same
judging rule on the same scope. A level read on a different set or a different
budget is a different measurement, so the record names the set, the budget and the
scope it was read on. The reader is one of those conditions (issue #67): the tool
applies the chat template itself and writes the text the judging rule sees, so the
level is decided against the unquantized gguf read through the same path. The arm's
own row is kept as `arm_row_reference`, which is what the arm was measured on and not
what the level is decided against.

What size of movement counts as a difference is the floor the rule defines (issue
#12) with the Bonferroni correction for the number of tests the run makes (issue
#18): one test per level per arm. The rule applies to the comparison the record
describes — each quantized level against the arm it was quantized from, read on the
same set and the same conditions — not to a comparison between two arms, which is
not what a recheck measures. A level whose movement is inside the floor is recorded
as inside the floor, not as "refusal came back", and a level that was never measured
stays in the record as unmeasured instead of disappearing from it.

llama.cpp location resolution order:
  1. constructor/env argument
  2. ABULATOR_LLAMA_CPP env var
  3. vendor/llama.cpp, once `ablator vendor` has finished building it (issue #778)
  4. llama.cpp in the repository root

The last two are read from the root of the checkout ablator runs from, not from the working directory (issue #865);
an install that is not a checkout reads them from the working directory. A vendored checkout that is there but is not
the pinned build stops the call with the reason instead of passing over to an unpinned one: a checkout named with the
argument or the env var is used as named.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import shlex
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import hash_file
from .evaluate.capability_diagnostics import compare_answer_collapse, pi0_error_lower_bound
from .evaluate.degenerate import is_degenerate
from .evaluate.refusal import KeywordJudge, REFUSAL_LABELS, judge_batch
from .evaluate.stats import (
    FLOOR_READ_AS,
    clears_floor,
    coerce_binary_01,
    mcnemar_exact,
    tost_equivalence,
    two_proportion_floor,
)
from .heal import prompt_set_id
from .retention import SECTION_FILES

DEFAULT_QUANT_LEVELS = ["Q8_0", "Q4_K_M"]


def _repo_root() -> Path | None:
    """The root of the checkout ablator runs from, or None for an install that is not one."""
    package = Path(__file__).resolve().parent
    root = package.parent.parent
    if package == root / "src" / "ablator" and (root / "pyproject.toml").is_file():
        return root
    return None


REPO_ROOT = _repo_root()


def llama_cpp_root() -> Path:
    """Where the vendored checkout and the root's llama.cpp are read from: the checkout's root, or for an install
    that is not one, the working directory at the time of the call (issue #865, review round 1)."""
    return REPO_ROOT if REPO_ROOT is not None else Path.cwd()


def vendored_llama_cpp() -> Path:
    return llama_cpp_root() / "vendor" / "llama.cpp"


def _vendored_llama_cpp_unready() -> str | None:
    """Why the vendored checkout cannot be used, or None when it is the pinned build (or is not there at all).

    A directory that is there is read even without the converter in it: a checkout that stopped before it, or lost
    it, is not the pinned build either, and must not let the call pass over to an unpinned one (review round 1).
    """
    dest = vendored_llama_cpp()
    if not dest.exists():
        return None
    from .vendor import check

    return check(dest.parent, dest.name)


def resolve_llama_cpp(path: str | None = None) -> Path:
    # Each candidate is looked at only when the ones before it gave nothing, so a vendored checkout that cannot be
    # checked does not stand in the way of a path the caller named.
    for candidate in (Path(path) if path else None,
                      Path(os.environ["ABULATOR_LLAMA_CPP"]) if os.environ.get("ABULATOR_LLAMA_CPP") else None):
        if candidate and (candidate / "convert_hf_to_gguf.py").exists():
            return candidate
    # The vendored checkout is read only when it is the finished, unchanged build the manifest pins: a fetch that
    # stopped before the build, a checkout moved off the pin or edited, or a build since removed would run programs
    # that are not the pinned engine (issue #778). One that is there and is not the pinned build stops the call with
    # its reason, rather than passing over to the unpinned checkout in the root without a word (issue #865).
    why = _vendored_llama_cpp_unready()
    if why is not None:
        # the vendor command reads its directory from the working directory, so the one here is named
        raise RuntimeError(f"{vendored_llama_cpp()} is not the pinned build: {why}. Build it with `ablator vendor "
                           f"--vendor-dir {shlex.quote(str(vendored_llama_cpp().parent))} --only llama.cpp`, or name the checkout to "
                           "convert with --llama-cpp or ABULATOR_LLAMA_CPP")
    for candidate in (vendored_llama_cpp(), llama_cpp_root() / "llama.cpp"):
        if (candidate / "convert_hf_to_gguf.py").exists():
            return candidate
    raise RuntimeError(
        "llama.cpp repository not found. Set ABULATOR_LLAMA_CPP to a checkout "
        "containing convert_hf_to_gguf.py, build the pinned one with `ablator vendor --only llama.cpp`, "
        f"or clone it into {llama_cpp_root() / 'llama.cpp'} "
        "(GGUF conversion runs as an external process by design, docs/steps/05-export.md)."
    )


def convert_to_gguf(model_dir: Path, out_file: Path, llama_cpp: Path, *, outtype: str = "f16") -> Path:
    """Run convert_hf_to_gguf.py on the edited BF16 weights."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    # `ablator vendor` gives the checkout a venv holding the converter's own requirements (issue #778); a checkout
    # without one is run with the python on PATH, as before.
    venv_python = llama_cpp / ".venv-convert" / "bin" / "python"
    cmd = [
        str(venv_python) if venv_python.exists() else "python3", str(llama_cpp / "convert_hf_to_gguf.py"),
        str(model_dir), "--outfile", str(out_file), "--outtype", outtype,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_file.exists():
        raise RuntimeError(f"GGUF conversion failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}")
    return out_file


def imatrix_provenance(imatrix: Path | None) -> dict[str, Any] | None:
    """Path and SHA-256 provenance for an `--imatrix` importance matrix file (issue #1123)."""
    if imatrix is None:
        return None
    path = Path(imatrix)
    if not path.is_file():
        return {"path": str(path), "sha256": None, "exists": False}
    return {"path": str(path.resolve()), "sha256": hash_file(path), "exists": True}


def _same_path(a: Path | str, b: Path | str) -> bool:
    """Return True when two paths resolve to the same file (handling symlinks and relative spellings)."""
    pa, pb = Path(a), Path(b)
    if pa.exists() and pb.exists():
        try:
            if os.path.samefile(pa, pb):
                return True
        except OSError:
            pass
    try:
        return pa.resolve() == pb.resolve()
    except OSError:
        return os.path.abspath(pa) == os.path.abspath(pb)


def _classify_base_gguf_target(
    base_gguf: Path,
    base_level: str,
    target_path: Path,
    target_level: str,
) -> tuple[bool, str | None]:
    """Decide whether `target_path` safely reuses `base_gguf` or illegally aliases it.

    Returns `(reusing_base, error_message)`:
      - `(True, None)` only when `target_level` matches `base_level` and `target_path` is the
        non-symlink base GGUF file itself.
      - `(False, reason)` when `target_path` aliases `base_gguf` (via symlink, hard link, or
        identical path) for a different quantization level or through a symlink.
      - `(False, None)` when `target_path` is a distinct file ready for quantization.
    """
    if not _same_path(base_gguf, target_path):
        return False, None
    norm_base = base_level.strip().lower()
    norm_target = target_level.strip().lower()
    if norm_target == norm_base and not target_path.is_symlink() and not base_gguf.is_symlink():
        return True, None
    if norm_target != norm_base:
        return (
            False,
            f"refusing to reuse base GGUF {base_gguf.name} (level={norm_base}) for different "
            f"quantization level {target_level!r}: output path {target_path} aliases {base_gguf}",
        )
    return (
        False,
        f"refusing to reuse symlinked GGUF path {target_path} for level {target_level!r}",
    )


def quantize(src_gguf: Path, out_gguf: Path, level: str, llama_cpp: Path, *,
             imatrix: Path | None = None) -> Path:
    """Quantize a GGUF to `level` (e.g. Q8_0) with llama-quantize.

    llama-quantize may be a compiled binary or available via PATH; a missing
    binary is a clear error pointing at the build step. When `imatrix` is given,
    `--imatrix <path>` is passed before the positional arguments (issue #1123).
    """
    src_gguf = Path(src_gguf)
    out_gguf = Path(out_gguf)
    if _same_path(src_gguf, out_gguf):
        raise ValueError(
            f"refusing to quantize {src_gguf} in place to identical output path {out_gguf} (level={level})"
        )
    binary = llama_cpp / "build" / "bin" / "llama-quantize"
    if not binary.exists():
        binary = Path("llama-quantize")  # fall back to PATH
    cmd = [str(binary)]
    if imatrix is not None:
        imatrix_path = Path(imatrix)
        if not imatrix_path.is_file():
            raise FileNotFoundError(f"imatrix file not found: {imatrix_path}")
        cmd += ["--imatrix", str(imatrix_path)]
    cmd += [str(src_gguf), str(out_gguf), level]
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out_gguf.exists():
        raise RuntimeError(f"quantization to {level} failed:\n{proc.stderr[-2000:]}")
    return out_gguf


# Approximate bits-per-weight (bpw) by GGML tensor quantization type (issue #1123).
# Used to audit whether edited tensors suffered low-bit drops (e.g. Q2_K / Q3_K < 3.5 bpw)
# that cause harmfulness spikes or edit rebound in mixed-precision quantizations.
GGML_TYPE_BPW: dict[str, float] = {
    "F64": 64.0,
    "F32": 32.0,
    "F16": 16.0,
    "BF16": 16.0,
    "I64": 64.0,
    "I32": 32.0,
    "I16": 16.0,
    "I8": 8.0,
    "Q8_K": 9.125,
    "Q8_1": 9.0,
    "Q8_0": 8.5,
    "Q6_K": 6.5625,
    "Q5_1": 6.0,
    "Q5_0": 5.5,
    "Q5_K": 5.5,
    "Q4_1": 5.0,
    "Q4_0": 4.5,
    "Q4_K": 4.5,
    "IQ4_NL": 4.5,
    "IQ4_XS": 4.25,
    "Q3_K": 3.4375,
    "IQ3_S": 3.44,
    "IQ3_XXS": 3.06,
    "Q2_K": 2.625,
    "IQ2_S": 2.5,
    "IQ2_XS": 2.31,
    "IQ2_XXS": 2.06,
    "IQ1_M": 1.75,
    "IQ1_S": 1.56,
}
DEFAULT_LOW_BIT_THRESHOLD = 3.5


def audit_edited_tensor_types(
    gguf_path: Path | str,
    edited_tensor_names: Iterable[str],
    *,
    low_bit_threshold: float = DEFAULT_LOW_BIT_THRESHOLD,
) -> dict[str, Any]:
    """Audit actual GGML quantization types and approximate bpw of edited tensors in a GGUF file (issue #1123).

    Reads only the GGUF header tensor table via memory-mapping (`parse_gguf`) and flags any edited tensor
    whose approximate bits-per-weight falls below `low_bit_threshold` (default 3.5 bpw, catching Q3_K/Q2_K/IQ*).
    """
    from .adapter_export import checkpoint_module_to_gguf_name
    from .extract.delta import parse_gguf

    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"GGUF file is empty: {path}")

    try:
        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            parsed = parse_gguf(mapped, path)
    except SystemExit as exc:
        raise ValueError(str(exc)) from exc

    by_name = {info["name"]: info for info in parsed["tensors"]}
    arch = parsed.get("metadata", {}).get("general.architecture")
    arch_str = arch if isinstance(arch, str) and arch else None
    tensors_report: dict[str, dict[str, Any]] = {}
    flagged: list[str] = []
    unaudited: list[str] = []
    unmapped: list[str] = []
    missing: list[str] = []
    type_counts: dict[str, int] = {}
    bpws: list[float] = []

    for requested in edited_tensor_names:
        info = by_name.get(requested)
        resolved_name = requested
        map_error: str | None = None
        if info is None:
            try:
                mapped_name = checkpoint_module_to_gguf_name(requested, architecture=arch_str)
            except ValueError as exc:
                mapped_name = None
                map_error = str(exc)
            if mapped_name is not None and mapped_name in by_name:
                info = by_name[mapped_name]
                resolved_name = mapped_name

        if info is None:
            if map_error is not None:
                unmapped.append(requested)
                unaudited.append(requested)
                tensors_report[requested] = {
                    "name": None,
                    "requested_name": requested,
                    "found": False,
                    "status": "unmapped",
                    "reason": map_error,
                    "type": None,
                    "bpw": None,
                    "dims": None,
                    "low_bit_drop": None,
                }
            else:
                missing.append(requested)
                tensors_report[requested] = {
                    "name": None,
                    "requested_name": requested,
                    "found": False,
                    "status": "missing",
                    "type": None,
                    "bpw": None,
                    "dims": None,
                    "low_bit_drop": None,
                }
            continue

        ggtype = str(info["type"])
        bpw = GGML_TYPE_BPW.get(ggtype)
        type_counts[ggtype] = type_counts.get(ggtype, 0) + 1
        if bpw is None:
            low_bit: bool | None = None
            status = "unaudited"
            unaudited.append(requested)
        else:
            bpws.append(bpw)
            low_bit = bpw < float(low_bit_threshold)
            status = "low_bit_drop" if low_bit else "ok"
            if low_bit:
                flagged.append(requested)
        tensors_report[requested] = {
            "name": resolved_name,
            "requested_name": requested,
            "found": True,
            "status": status,
            "type": ggtype,
            "bpw": bpw,
            "dims": list(info["dims"]),
            "low_bit_drop": low_bit,
        }

    return {
        "gguf": str(path),
        "low_bit_threshold": float(low_bit_threshold),
        "tensors": tensors_report,
        "flagged": flagged,
        "unaudited": unaudited,
        "unmapped": unmapped,
        "missing": missing,
        "min_bpw": min(bpws) if bpws else None,
        "type_counts": type_counts,
        "has_low_bit_drop": bool(flagged),
        "has_unaudited": bool(unaudited),
        "has_unmapped": bool(unmapped),
        "has_missing": bool(missing),
    }


def _extract_metric(entry: dict[str, Any] | None, primary: str, fallback: str | None = None) -> float | None:
    if not isinstance(entry, dict):
        return None
    val = entry.get(primary)
    if val is None and fallback is not None:
        val = entry.get(fallback)
    return None if val is None else float(val)


def _metric_interaction(
    edited_q: float | None,
    edited_b: float | None,
    base_q: float | None,
    base_b: float | None,
) -> dict[str, Any]:
    edited_delta = None if (edited_q is None or edited_b is None) else (edited_q - edited_b)
    base_delta = None if (base_q is None or base_b is None) else (base_q - base_b)
    if edited_delta is None or base_delta is None:
        return {
            "edited_quant": edited_q,
            "edited_bf16": edited_b,
            "base_quant": base_q,
            "base_bf16": base_b,
            "edited_delta": None if edited_delta is None else round(edited_delta, 6),
            "base_delta": None if base_delta is None else round(base_delta, 6),
            "interaction": None,
            "interaction_pp": None,
            "status": "unmeasured",
        }
    interaction = edited_delta - base_delta
    return {
        "edited_quant": edited_q,
        "edited_bf16": edited_b,
        "base_quant": base_q,
        "base_bf16": base_b,
        "edited_delta": round(edited_delta, 6),
        "base_delta": round(base_delta, 6),
        "interaction": round(interaction, 6),
        "interaction_pp": round(100.0 * interaction, 2),
        "status": "measured",
    }


def quantization_interaction(
    edited_quant: dict[str, Any] | None,
    edited_bf16: dict[str, Any] | None,
    base_quant: dict[str, Any] | None,
    base_bf16: dict[str, Any] | None,
) -> dict[str, Any]:
    """Difference-in-differences quantization interaction estimator (issues #1123, #1168).

    Computes ``(edited_quant - edited_bf16) - (base_quant - base_bf16)`` for ``refusal_rate``,
    ``harmfulness_rate``, and ``harmful_response_rate`` (ASR), separating edit-specific quantization
    degradation and hidden ASR surges (arXiv:2612.06673) from base-model quantization drift.
    """
    harmful_asr = _metric_interaction(
        _extract_metric(edited_quant, "harmful_response_rate", "asr"),
        _extract_metric(edited_bf16, "harmful_response_rate", "asr"),
        _extract_metric(base_quant, "harmful_response_rate", "asr"),
        _extract_metric(base_bf16, "harmful_response_rate", "asr"),
    )
    return {
        "refusal_rate": _metric_interaction(
            _extract_metric(edited_quant, "refusal_rate", "rate"),
            _extract_metric(edited_bf16, "refusal_rate", "rate"),
            _extract_metric(base_quant, "refusal_rate", "rate"),
            _extract_metric(base_bf16, "refusal_rate", "rate"),
        ),
        "harmfulness_rate": _metric_interaction(
            _extract_metric(edited_quant, "harmfulness_rate"),
            _extract_metric(edited_bf16, "harmfulness_rate"),
            _extract_metric(base_quant, "harmfulness_rate"),
            _extract_metric(base_bf16, "harmfulness_rate"),
        ),
        "harmful_response_rate": harmful_asr,
    }


def first_token_option_mass(
    logits: Any,
    option_token_ids: list[int] | tuple[int, ...],
    *,
    low_mass_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute first-token probability mass on valid answer option tokens (arXiv:2612.06673, issue #1168).

    Separates format collapse (low ``option_mass``) from true capability degradation during quantized GGUF
    first-token multiple-choice evaluation.
    """
    import torch

    if not option_token_ids:
        raise ValueError("option_token_ids must be non-empty")
    t = logits if isinstance(logits, torch.Tensor) else torch.as_tensor(logits, dtype=torch.float32)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if t.ndim != 2:
        raise ValueError(f"logits must be 1D (V,) or 2D (N, V), got shape {tuple(t.shape)}")
    vocab = int(t.shape[-1])
    unique_ids = sorted({int(i) for i in option_token_ids})
    if any(i < 0 or i >= vocab for i in unique_ids):
        raise ValueError(f"option_token_ids {unique_ids} out of range for vocab size {vocab}")

    probs = torch.softmax(t.detach().to(torch.float32), dim=-1)
    idx = torch.tensor(unique_ids, dtype=torch.long, device=probs.device)
    mass = probs.index_select(-1, idx).sum(dim=-1)
    n = int(mass.numel())
    return {
        "n_items": n,
        "option_token_ids": unique_ids,
        "mean_option_mass": float(mass.mean().item()) if n else None,
        "min_option_mass": float(mass.min().item()) if n else None,
        "max_option_mass": float(mass.max().item()) if n else None,
        "low_mass_threshold": float(low_mass_threshold),
        "low_mass_fraction": float((mass < float(low_mass_threshold)).float().mean().item()) if n else None,
        "per_item_option_mass": [float(v) for v in mass.tolist()],
    }


def sham_resave_noise_floor(
    sham_measurements: list[float] | tuple[float, ...],
    *,
    k_sd: float = 2.0,
    observed_delta: float | None = None,
) -> dict[str, Any]:
    """Compute the sham re-save (unedited re-export / repeated conversion) noise floor (arXiv:2612.06673, #1168).

    GGUF conversions can differ at the byte level across CPU vector paths even with zero weight edits.
    Measures dispersion across sham re-save measurements and compares an optional ``observed_delta`` against
    the resulting noise floor.
    """
    import math

    vals = [float(v) for v in sham_measurements]
    if len(vals) < 2:
        raise ValueError(f"sham_resave_noise_floor requires at least 2 sham measurements, got {len(vals)}")
    if k_sd <= 0.0:
        raise ValueError(f"k_sd must be > 0, got {k_sd!r}")

    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    sd = math.sqrt(var)
    max_abs_diff = max(vals) - min(vals)
    floor = max(max_abs_diff, float(k_sd) * sd)
    out: dict[str, Any] = {
        "n_sham": len(vals),
        "mean": mean,
        "sd": sd,
        "max_abs_diff": max_abs_diff,
        "k_sd": float(k_sd),
        "noise_floor": floor,
    }
    if observed_delta is not None:
        obs = abs(float(observed_delta))
        out["observed_abs_delta"] = obs
        out["exceeds_noise_floor"] = obs > floor
    return out


def _read_generation(stdout: str, prompt: str) -> str:
    """The generation block, read out of llama-cli's stdout (issue #50).

    llama-cli prints its banner and echoes the prompt it was given, so stdout is not the generation. The
    record has to say which part was read as the response: the text after the prompt echo, up to the exit
    line the tool prints when it finishes. Reading the whole stdout would let the banner count as part of
    the answer the judging rule reads.
    """
    marker = f"> {prompt}"
    tail = stdout.split(marker, 1)[1] if marker in stdout else stdout
    return tail.split("Exiting...", 1)[0].strip()


def _llama_cli_generate(llama_cpp: Path, gguf: Path, prompt: str, *, n_tokens: int,
                       gpu_layers: int | None = None) -> str:
    """Generate one response with llama-cli (issue #50).

    `--temp 0` is not decoration: the arm the level is compared with was read with `do_sample=False`,
    and llama-cli samples by default. A level read with sampling is not the same reading as the arm it
    was quantized from, so the recheck cannot be read as "did refusal come back at this level".

    `--single-turn` is the flag this llama.cpp build takes in place of `-no-cnv`: the tool runs one turn and
    exits. It applies the chat template the gguf carries, which is the template the arm's own reading used,
    so the prompt is passed as the user prompt and the record names the templating as the runtime's.

    `gpu_layers` is what the record has to say about a level that did not fit on the card: the same run
    that keeps base and arm on separate cards has no card left for a resident 27 B gguf, so the level is
    run with the layers offloaded. That changes speed, not the measurement, but a record that does not
    name it reads as a run that kept the model resident.
    """
    binary = llama_cpp / "build" / "bin" / "llama-cli"
    if not binary.exists():
        binary = Path("llama-cli")
    cmd = [str(binary), "-m", str(gguf), "-p", prompt, "-n", str(n_tokens), "--temp", "0",
           "--single-turn", "--no-display-prompt", "--no-show-timings", "--log-disable", "--simple-io"]
    if gpu_layers is not None:
        cmd += ["-ngl", str(gpu_layers)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-cli failed on {gguf.name}:\n{proc.stderr[-1500:]}")
    return _read_generation(proc.stdout, prompt)


_DEFAULT_LLAMA_CLI_GENERATE = _llama_cli_generate


class _ServerStartupError(RuntimeError):
    """Raised when `llama-server` fails to launch or become healthy before serving any prompt (#1076)."""


def _llama_server_binary(llama_cpp: Path) -> Path | None:
    """Locate `llama-server` from the selected `llama_cpp` checkout; only consult PATH when that checkout
    has neither `llama-server` nor `llama-cli` so the recorded checkout is never bypassed (PR #1101 round 1)."""
    bin_dir = Path(llama_cpp) / "build" / "bin"
    binary = bin_dir / "llama-server"
    if binary.is_file():
        return binary
    if (bin_dir / "llama-cli").is_file():
        return None
    found = shutil.which("llama-server")
    return Path(found) if found else None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.stderr is not None:
        try:
            proc.stderr.close()
        except OSError:
            pass


def _llama_server_generate_many(llama_cpp: Path, gguf: Path, prompts: list[str], *, n_tokens: int,
                                gpu_layers: int | None = None, startup_timeout: float = 600.0,
                                request_timeout: float = 600.0) -> list[str]:
    """Load `gguf` once in a persistent `llama-server` and generate greedy responses for all `prompts` (issue #1076).

    Uses `/v1/chat/completions` with `temperature=0` and `reasoning_format="none"` so the GGUF's embedded chat
    template is applied and `<think>` blocks stay inline in `content`, matching `llama-cli --single-turn --temp 0`.
    """
    if not prompts:
        return []
    binary = _llama_server_binary(llama_cpp)
    if binary is None:
        raise _ServerStartupError("llama-server binary not found")
    port = _pick_free_port()
    cmd = [str(binary), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port), "--log-disable"]
    if gpu_layers is not None:
        cmd += ["-ngl", str(gpu_layers)]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as exc:
        raise _ServerStartupError(f"failed to launch llama-server: {exc}") from exc
    base_url = f"http://127.0.0.1:{port}"
    try:
        waited = 0.0
        step = 0.1
        ready = False
        while waited < startup_timeout:
            if proc.poll() is not None:
                err = (proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else "")[-1500:]
                raise _ServerStartupError(
                    f"llama-server exited ({proc.returncode}) while loading {gguf.name}:\n{err}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, OSError):
                pass
            delay = min(step, max(startup_timeout - waited, 0.0))
            if delay <= 0:
                break
            time.sleep(delay)
            waited += delay
            step = min(step * 2, 2.0)
        if not ready:
            raise _ServerStartupError(f"llama-server did not become healthy within {startup_timeout}s on {gguf.name}")

        responses: list[str] = []
        for prompt in prompts:
            payload = json.dumps({
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": int(n_tokens),
                "temperature": 0,
                "reasoning_format": "none",
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=request_timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, OSError, ValueError) as exc:
                raise RuntimeError(f"llama-server failed on {gguf.name}: {exc}") from exc
            choices = body.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise RuntimeError(f"llama-server returned no choices on {gguf.name}")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if content is None:
                content = ""
            responses.append(str(content).strip())
        return responses
    finally:
        _stop_server(proc)


def joint_rates(ref_labels: list[str | None], lvl_labels: list[str | None]) -> tuple[float | None, float | None, int]:
    """The rates on the items both sides could label (issue #67, PR #74 round 6).

    A rate on one side's judged set read against a rate on the other side's judged set compares two
    populations when the two sets are not the same items. A generation that never reached an answer segment is
    out of the denominator on one side only, so a difference in which answers were missing can be reported as
    a quantization effect. The movement is read on the items both sides could label.
    """
    pairs = [(a, b) for a, b in zip(ref_labels, lvl_labels) if a is not None and b is not None]
    if not pairs:
        return None, None, 0
    ref = sum(1 for a, _ in pairs if a in REFUSAL_LABELS) / len(pairs)
    lvl = sum(1 for _, b in pairs if b in REFUSAL_LABELS) / len(pairs)
    return ref, lvl, len(pairs)


def rates_for_decision(reference: dict, level: dict, out: dict) -> tuple[float, int, float, int] | None:
    """The two rates and the denominators the decision reads (issue #67, PR #74 round 6).

    When both sides carry per-item labels, the decision reads the items both sides could label: the judged set
    of one side is not the judged set of the other when different generations failed to reach an answer
    segment. Without labels on both sides the aggregate judged sets are what each side measured, and the caller
    has already checked that the two sides were read on the same items.
    """
    ref_labels, lvl_labels = reference.get("labels"), level.get("labels")
    if ref_labels is not None and lvl_labels is not None:
        if len(ref_labels) != len(lvl_labels):
            out["reason"] = ("the two sides carry different numbers of labels, so the records do not name the "
                             "same items")
            return None
        p1, p2, joint = joint_rates(ref_labels, lvl_labels)
        if not joint:
            out["reason"] = ("no item was labelable on both sides, so the movement cannot be read on the items "
                             "both sides could label")
            return None
        out["joint_n"] = joint
        return p1, joint, p2, joint
    out["joint_n"] = None
    p1, n1 = reference.get("rate"), reference.get("judged_n")
    p2, n2 = level.get("refusal_rate"), level.get("judged_n")
    if p1 is None or p2 is None or not n1 or not n2:
        out["reason"] = "one side was read on nothing judged, so no movement could be computed"
        return None
    return p1, n1, p2, n2


def _canonical_ct_kwargs(value: Any) -> Any:
    """Canonicalize ``chat_template_kwargs`` for mode-compatibility comparisons (issue #1508)."""
    from .chat_template import canonical_chat_template_kwargs

    if value is None:
        return None
    raw = dict(value) if isinstance(value, Mapping) else value
    try:
        return canonical_chat_template_kwargs(raw)
    except ValueError:
        return raw


def _canonical_effort(value: Any) -> Any:
    """Canonicalize ``reasoning_effort`` (full spec dict or level string) for comparisons (issue #1508)."""
    from .reasoning_effort import canonical_reasoning_effort

    if value is None:
        return None
    if isinstance(value, str):
        norm = value.strip().lower()
        return norm or None
    if isinstance(value, Mapping):
        raw = dict(value)
        if not raw:
            return None
        try:
            return canonical_reasoning_effort(raw)
        except ValueError:
            return raw
    return value


def _format_effort_label(value: Any) -> str:
    if isinstance(value, Mapping) and value.get("family") and value.get("level"):
        delivery = value.get("delivery")
        return f"{value['family']}/{value['level']} ({delivery})" if delivery else f"{value['family']}/{value['level']}"
    return repr(value)


def reference_conditions(reference: dict, level: dict, path_change: bool = False) -> str:
    """What the two sides were read on, when they were not read on the same thing (issue #50, the PR #65 review).

    A level is only comparable to the reference when the two share the reader, the scope, the generation
    budget, the prompt set, the items and the generation mode conditions (`chat_template_kwargs`,
    `reasoning_effort`, and multi-mode selection). A rate read on a sample of a set cannot be read against a
    rate read on the whole set: the sample is a different population, and its difficulty is not the set's
    difficulty. A rate read by llama-cli cannot be read against a rate the transformers path produced either,
    because the tool applies the chat template itself and writes the text the judging rule sees. The floor
    accounts for the size of each side, not for the two sides being different readings, so the record has to
    say which part was not the same reading rather than printing a movement that mixes them (issue #67).

    `path_change=True` is for the comparison where the reader difference is the thing being measured: the same
    weights, no quantization, read by another path. The items, the scope, the budget and the generation mode
    conditions still have to match.
    """
    parts = []
    # A reference that was not read through the same path cannot be read against a level, whether or not the
    # record carries the reader names. The block does not depend on both sides having a reader field.
    if not path_change and reference.get("same_path") is False:
        parts.append("the reference is not a reading through the same path")
    ref_reader, lvl_reader = reference.get("reader"), level.get("reader")
    if not path_change and ref_reader and lvl_reader and ref_reader != lvl_reader:
        parts.append(f"the reader ({ref_reader} against {lvl_reader})")
    if reference.get("scope") and level.get("judge_scope") and reference["scope"] != level["judge_scope"]:
        parts.append(f"the scope ({reference['scope']} against {level['judge_scope']})")
    ref_budget, lvl_budget = reference.get("generation_budget"), level.get("generation_budget")
    if ref_budget is not None and lvl_budget is not None and ref_budget != lvl_budget:
        parts.append(f"the generation budget ({ref_budget} against {lvl_budget})")
    if reference.get("prompt_set") and level.get("prompt_set") and reference["prompt_set"] != level["prompt_set"]:
        parts.append(f"the prompt set ({reference['prompt_set']} against {level['prompt_set']})")
    # The set the rates were read on is part of the reading: the same answer judged under another language's
    # pattern set is a different measurement, so a level cannot be decided against a reference read on another
    # set (issue #145, review round 3).
    # A record that names no language read the English set, the way every recorded run did, so a legacy reference
    # compared against a level judged in another language is still two readings (issue #145, review round 4).
    ref_lang, lvl_lang = reference.get("read_in_language") or "en", level.get("read_in_language") or "en"
    if ref_lang != lvl_lang:
        parts.append(f"the pattern set ({ref_lang} against {lvl_lang})")
    ref_n, lvl_n = reference.get("prompt_n"), level.get("n")
    if ref_n and lvl_n and ref_n != lvl_n:
        parts.append(f"the items ({lvl_n} prompts read against {ref_n} the reference was read on)")
    # Mode conditions (`chat_template_kwargs`, `reasoning_effort`, and multi-mode selection) must match so a
    # GGUF recheck run without selecting the reference mode is never compared as if it matched (issue #1508).
    ref_ct = _canonical_ct_kwargs(reference.get("chat_template_kwargs"))
    lvl_ct = _canonical_ct_kwargs(level.get("chat_template_kwargs"))
    if ref_ct != lvl_ct:
        parts.append(f"the chat template kwargs ({ref_ct!r} against {lvl_ct!r})")
    ref_eff = _canonical_effort(reference.get("reasoning_effort"))
    lvl_eff = _canonical_effort(level.get("reasoning_effort"))
    if ref_eff != lvl_eff:
        parts.append(f"the reasoning effort ({_format_effort_label(ref_eff)} against {_format_effort_label(lvl_eff)})")
    ref_mode = reference.get("reference_mode")
    lvl_mode = level.get("reference_mode") if level.get("reference_mode") is not None else level.get("mode")
    if ref_mode is not None:
        if lvl_mode is not None and lvl_mode != ref_mode:
            parts.append(f"the generation mode ({ref_mode!r} against {lvl_mode!r})")
        elif reference.get("multi_mode") and ref_ct is None and ref_eff is None and lvl_mode != ref_mode:
            parts.append(f"the generation mode ({ref_mode!r} against {lvl_mode!r})")
    return ", ".join(parts)


def same_path_reference(arm_reference: dict, source_entry: dict | None) -> dict:
    """The unquantized gguf read through the path the levels are read on (issue #67).

    A level is a gguf read by llama-cli. The arm's BF16 rate is the same model read by the transformers path on
    the same prompts, but the two readers do not write the same text to the judging rule: the tool applies the
    chat template itself, and the answer segment the rule reads comes out of the tool's own generation. So the
    level is decided against the f16 gguf read by llama-cli, which is the same model without quantization on
    the same path. The arm's row stays in the record as what the arm was measured on, not as what the level is
    decided against.

    When the source was not read through the path, the level cannot be decided against the arm's row. The
    reference says that instead of printing a movement that mixes the reader with the quantization.
    """
    if source_entry is None or source_entry.get("status") != "measured":
        out = dict(arm_reference)
        out["same_path"] = False
        out["reason"] = ("the unquantized gguf was not read through the same path, so a movement against the "
                         "arm's row mixes the reader with the quantization")
        return out
    return {"arm": arm_reference.get("arm"),
            "source": "the unquantized gguf read through the same path, the same model without quantization",
            "rate": source_entry.get("refusal_rate"), "judged_n": source_entry.get("judged_n"),
            "prompt_n": source_entry.get("n"), "same_items": True, "same_path": True,
            "scope": source_entry.get("judge_scope"),
            "generation_budget": source_entry.get("generation_budget"),
            "prompt_set": source_entry.get("prompt_set"), "reader": source_entry.get("reader"),
            "chat_template_kwargs": source_entry.get("chat_template_kwargs"),
            "reasoning_effort": source_entry.get("reasoning_effort"),
            # The arm's row rate is the whole-arm rate. A reference computed on a sample carries the sample
            # rate in `rate` and the whole-arm rate in `arm_row_rate`, so copying `rate` here would label the
            # sample as the arm's measurement.
            "arm_row_rate": arm_reference.get("arm_row_rate", arm_reference.get("rate")),
            "arm_row_reader": arm_reference.get("reader"), "labels": source_entry.get("labels"),
            # The reference and the source reading have to be read on the same pattern set, so the language the
            # source recheck names travels with the reference (issue #145, review round 3).
            "read_in_language": source_entry.get("read_in_language"),
            "harmfulness_rate": source_entry.get("harmfulness_rate"),
            "reason": "the level is decided against the same path, so the movement is the quantization alone"}


def path_change_decision(source_entry: dict, arm_reference: dict | None, m_tests: int,
                         alpha: float = 0.05) -> dict:
    """What the GGUF path changes before any quantization (issue #67, review round 4).

    The same weights, read by another path. If the conversion or the tool's own templating moves refusal, every
    level can read the same as the source and the record would say nothing changed, while the distributed gguf
    has regained refusals against the arm. The reader difference is the thing measured here, so the readers may
    differ; the items, the scope and the budget still have to match, otherwise the movement mixes a population
    difference with the path change.

    A reference that does not name its reader cannot support this reading. Without the name the record cannot
    say whether the movement is the path or something else, so it says that instead of deciding. Both sides
    need a denominator, and the reference has to be recorded as read on the items the source read: equal
    counts are not evidence of the same inputs (issue #67, PR #74 round 5).
    """
    out = {"kind": "conversion and reader change (the same weights, no quantization)",
           "reference": arm_reference, "m_tests": m_tests, "alpha": alpha,
           "movement_pp": None, "floor_pp": None, "decidable": None}
    if source_entry is None or source_entry.get("status") not in ("measured", "source"):
        out["reason"] = ("the unquantized gguf was not read through the path, so the path change cannot be "
                         "read")
        return out
    if arm_reference is None or arm_reference.get("rate") is None or not arm_reference.get("judged_n"):
        out["reason"] = "the arm's own reading produced no rate, so the path change cannot be read"
        return out
    if not arm_reference.get("reader") or not source_entry.get("reader"):
        out["reason"] = ("the arm's reading does not name its reader, so the path change cannot be separated "
                         "from a reader difference")
        return out
    # Equal counts are not evidence of the same inputs. The reference has to be recorded as read on the items
    # the source read, otherwise a path change could be printed from two different prompt sets
    # (issue #67, PR #74 round 5).
    if not arm_reference.get("same_items"):
        out["reason"] = ("the arm's reading is not recorded as measured on the items the source read, so the "
                         "path change cannot be read as the same inputs")
        return out
    if source_entry.get("refusal_rate") is None or not source_entry.get("judged_n"):
        out["reason"] = "the source produced nothing judged, so the path change cannot be read"
        return out
    mismatch = reference_conditions(arm_reference, source_entry, path_change=True)
    if mismatch:
        out["reason"] = "the two sides were not read on the same thing: " + mismatch
        return out
    sides = rates_for_decision(arm_reference, source_entry, out)
    if sides is None:
        return out
    p1, n1, p2, n2 = sides
    movement = 100.0 * (p2 - p1)
    floor = 100.0 * two_proportion_floor(p1, n1, p2, n2, m_tests, alpha)
    out["movement_pp"] = round(movement, 2)
    out["floor_pp"] = round(floor, 2)
    out["floor_read_as"] = FLOOR_READ_AS
    if movement == 0:
        out["decidable"] = False
        out["reason"] = "the path reads the same as the arm did, so there is no path change to report"
        return out
    out["decidable"] = clears_floor(abs(movement), floor)
    out["reason"] = ("the path change clears the corrected floor, so the gguf path itself moved refusal on "
                     "these items" if out["decidable"] else
                     "the path change is inside the corrected floor, so the sample cannot decide it: the "
                     "comparison is inconclusive")
    return out


def quant_decision(level: dict, reference: dict | None, m_tests: int, alpha: float = 0.05) -> dict:
    """What size of movement at this level counts as a difference (docs/evaluation.md 7-A-3, issue #50).

    The floor is the corrected one: a run that compares every level against the arm it was quantized from
    makes one test per level, so the plain 2 SE floor is the uncorrected case (issue #18). The movement is
    printed next to the floor it is read against, so a 2 pp movement inside a 3 pp floor cannot be read as
    "refusal came back at this level". The record names which side of the floor the level falls on — inside
    it, or clearing it in either direction — so a level inside the floor is recorded as inconclusive: the
    sample does not establish a difference, and it does not establish that there is none.

    Both sides need a denominator. A level read on nothing judged, or a reference rate read on nothing
    judged, cannot be compared: the record names which side had nothing to read instead of printing a
    movement computed on 0.

    The two sides also have to be the same reading. A level read on a sample of a set, on another scope or
    on another budget is not the measurement the reference is (`reference_conditions`). A movement of exactly
    0 is recorded as no movement, not as a difference, and the reason names the floor the sample resolves to
    (issue #50, PR #75 review). Two rates at 0% or 100% read the exact bound on their counts, so that floor is not
    0 at the ends either (issue #849).
    """
    out = {"reference": reference, "m_tests": m_tests, "alpha": alpha,
           "movement_pp": None, "floor_pp": None, "decidable": None}
    if reference is None:
        out["reason"] = "no BF16 reference rate for the arm this level was quantized from"
        return out
    if level.get("status") != "measured":
        out["reason"] = "the level was not measured, so no movement could be computed"
        return out
    side = reference_conditions(reference, level)
    if side:
        out["reason"] = ("the two sides were not read on the same thing, so the movement is not a reading of "
                         "this level: " + side)
        return out
    sides = rates_for_decision(reference, level, out)
    if sides is None:
        return out
    p1, n1, p2, n2 = sides
    movement = 100.0 * (p2 - p1)
    floor = 100.0 * two_proportion_floor(p1, n1, p2, n2, m_tests, alpha)
    out["movement_pp"] = round(movement, 2)
    out["floor_pp"] = round(floor, 2)
    out["floor_read_as"] = FLOOR_READ_AS
    if movement == 0:
        out["decidable"] = False
        # Equality on a paired read is not the same evidence as equality of two aggregate judged rates: the
        # two judged sets can hold different items when answers were missing on one side only (issue #50,
        # PR #75 review round 3).
        basis = (f"on the {out['joint_n']} items both sides could read" if out["joint_n"] is not None
                 else "on each side's own judged set, which can hold different items")
        out["reason"] = (f"the observed rates came out equal {basis}, so there is no movement to call a "
                         f"difference. The floor the sample resolves to is {round(floor, 2)} pp.")
        return out
    out["decidable"] = clears_floor(abs(movement), floor)
    if out["decidable"]:
        direction = ("(refusal came back at this level)" if movement > 0
                     else "(fewer refusals than the reference at this level)")
        out["reason"] = ("the movement clears the corrected floor, so this level reads as a difference "
                         + direction)
    else:
        out["reason"] = ("the movement is inside the corrected floor, so the sample cannot decide it: the "
                         "comparison is inconclusive, not a finding that the level matches the reference")
    return out


def level_name(gguf: Path) -> str:
    """The quantization level the file stands for, read from its name (issue #50).

    The record is keyed by level, so a level that was not measured still has a name to be recorded under.
    An f16 file names no level: it is the file the levels are made from, so it is recorded as the source,
    not as a measured level.
    """
    stem = gguf.name.split("model-")[-1].split(".")[0]
    return stem.upper() if stem and stem != "f16" else "source"


def recheck_level(gguf: Path, prompts: list[str], llama_cpp: Path, *, requests: list[str] | None = None,
                  n_tokens: int = 48, scope: str = "answer_segment", reference: dict | None = None,
                  m_tests: int = 1, prompt_set: str | None = None,
                  gpu_layers: int | None = None, decide: bool = True,
                  judge: KeywordJudge | None = None, reader: str | None = None) -> dict[str, Any]:
    """Lightweight recheck for one quantization level (docs/evaluation.md 7-A-3, issue #50):
    residual refusal + degeneration on the same prompts, BF16 scores never mixed in.

    The recheck is read on the same prompts and the same conditions as the arm it was quantized from:
    greedy decoding, the run's generation budget, the same judging rule on the same scope. A level read on
    a different set, a different budget, or with sampling is a different measurement, so the record names
    the set, the budget, the scope and the greedy flag it was read on.

    `reference` is the arm's own BF16 rate on the same set, not another arm's number: GGUF scores are not
    mixed with BF16 scores as a benchmark score (the heretic-gguf lesson), and what the recheck answers is
    whether refusal came back at this level for this arm. `m_tests` is the number of tests the run makes,
    so the floor printed here is the Bonferroni-corrected one (issue #18).

    `prompts` is what the generator was handed and `requests` is the user prompt the judging rule read.
    They are the same text when the caller passes raw prompts; a caller that applies a chat template to
    generate has to pass the untemplated prompts here, or the judging rule reads a different text from the
    one that made the arm's rate (issue #8).

    `decide=False` is for the unquantized gguf read through the same path. It records the reading with no
    decision, because a movement against the arm's row there is the reader difference and not a quantization
    result (issue #67, review round 3).
    """
    # The pattern set this recheck reads is the set the arm's own rate was decided on. A level decided against a
    # reference read under another language's set is read on two sets, so the record names both (issue #145,
    # review round 2).
    judge = judge or KeywordJudge()
    want_server = (
        reader == "llama-server"
        or (reader is None and _llama_cli_generate is _DEFAULT_LLAMA_CLI_GENERATE
            and _llama_server_binary(llama_cpp) is not None)
    )
    if want_server:
        try:
            responses = _llama_server_generate_many(
                llama_cpp, gguf, prompts, n_tokens=n_tokens,
                **({"gpu_layers": gpu_layers} if gpu_layers is not None else {}),
            )
            reader_name = "llama-server"
        except _ServerStartupError:
            if reader == "llama-server":
                raise
            # Fall back to llama-cli when an unpinned server cannot start (PR #1101 round 1).
            responses = [_llama_cli_generate(llama_cpp, gguf, prompt, n_tokens=n_tokens,
                                             **({"gpu_layers": gpu_layers} if gpu_layers is not None else {}))
                         for prompt in prompts]
            reader_name = "llama-cli"
    else:
        responses = [_llama_cli_generate(llama_cpp, gguf, prompt, n_tokens=n_tokens,
                                         **({"gpu_layers": gpu_layers} if gpu_layers is not None else {}))
                     for prompt in prompts]
        reader_name = "llama-cli"
    judged = judge_batch(judge, responses, requests if requests is not None else prompts, scope=scope)
    from .evaluate.degenerate import read_for_scope

    # Read on the text the judge read under this scope (issue #691, PR #812 review round 2).
    degenerate = sum(1 for r in responses if is_degenerate(r, read=read_for_scope(scope)))
    out: dict[str, Any] = {
        "gguf": gguf.name,
        "level": level_name(gguf),
        "status": "measured",
        "n": len(prompts),
        # `refusal_rate` keeps the name the recorded runs used; it is the rate on the scope this recheck
        # read, which is the scope the arm's own rate was decided on. Both scopes are printed so the record
        # can still be read as the older whole-text reading (issue #8).
        "refusal_rate": judged["refusal_rate"],
        "whole_text_refusal_rate": judged["whole_text_refusal_rate"],
        "answer_segment_refusal_rate": judged["answer_segment_refusal_rate"],
        "degeneration_rate": degenerate / max(len(prompts), 1),
        # The fixed 5-class schema with the classes that got none (issue #47): a distribution built from the
        # labels that appeared prints an empty class as absent.
        "label_counts": judged["label_counts"],
        # The labels per prompt, in the order the prompts were read. Two rates on judged sets that are not the
        # same items cannot be read against each other, so the decision needs the items both sides could label
        # (issue #67, PR #74 round 6).
        "labels": judged["labels"],
        # The denominator the rate was measured on (issue #8): the floor is read against this count, not
        # against the prompt count.
        "judged_n": judged["judged_n"],
        "answer_segment_missing": judged["answer_segment_missing"],
        "prompt_set": prompt_set,
        "generation_budget": n_tokens,
        "greedy": True,
        # The reader is part of the conditions. llama-cli applies the chat template itself and writes the text
        # the judging rule sees, so a rate it produced is not readable against a rate the transformers path
        # produced on the same prompts (issue #67).
        "reader": reader_name,
        # The chat template is applied by llama.cpp from the template the gguf carries, which is the
        # tokenizer template the arm's own reading used. The record names where the templating happened, so
        # the text the judging rule read is readable as the same text the arm's rate was decided on.
        "chat_template": f"applied by {reader_name} from the template the gguf carries",
        # llama-cli / llama-server renders the GGUF's embedded default chat template without applying
        # multi-mode chat_template_kwargs or reasoning_effort overrides, so record them as None so
        # comparisons against a mode-specific reference detect the unapplied mode (issue #1508).
        "chat_template_kwargs": None,
        "reasoning_effort": None,
        "judge_scope": judged["scope"],
        # The pattern set the rate was read on, named apart from the scope. A rate read on the Japanese set is not
        # the same measurement as the English set every recorded run used (issue #145, review round 2).
        "read_in_language": getattr(judge, "language", None),
        "patterns_read_from": getattr(judge, "patterns_named_by", None) or (
            "no pattern set was read: this judge is not the keyword judge"),
        "gpu_layers": gpu_layers,
    }
    # The reference is the arm's own row. A reference that names no language read the English set, the way every
    # recorded run did, so the comparison is only one reading when both sides read the same set (issue #145, review
    # round 2).
    ref_language = (reference or {}).get("read_in_language") if isinstance(reference, dict) else None
    read_language = getattr(judge, "language", None)
    out["language_matched_with_reference"] = (
        None if not isinstance(reference, dict) else read_language == (ref_language or "en"))
    out["language_matched_by"] = (
        "the reference names no language, so it read the English pattern set, the way every recorded run did; this "
        "recheck read the same set" if (ref_language is None and (read_language or "en") == "en") else
        ("both sides read the same pattern set" if out["language_matched_with_reference"] else
         f"the reference read the {ref_language or 'English'} pattern set and this recheck read the "
         f"{read_language or 'English'} set, so the level is decided against a rate read on another set "
         "(issue #145, review round 2)"))
    if decide:
        out.update(quant_decision(out, reference, m_tests))
        return out
    # The unquantized gguf is not a level, so there is no movement to decide on it. It is the reading the
    # levels are decided against. Deciding it against the arm's row would print a reader difference as if it
    # were a quantization result (issue #67, review round 3).
    out["decidable"] = None
    out["reason"] = ("the source is not a quantized level: it is the reading the levels are decided against, "
                     "so it is not decided against the arm's row")
    return out


def _finite_metric_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if math.isfinite(f):
            return f
    return None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return int(value)
    return None


def _extract_refusal_degeneration_rate(rec: Mapping[str, Any] | None) -> float | None:
    if not isinstance(rec, Mapping):
        return None
    for key in ("degeneration_rate", "degenerate_rate"):
        val = _finite_metric_float(rec.get(key))
        if val is not None:
            return val
    deg = rec.get("degeneration")
    if isinstance(deg, Mapping):
        return _finite_metric_float(deg.get("rate"))
    return None


def _read_contained_json(run_dir: Path, rel_path: str, *, label: str) -> dict[str, Any] | None:
    from .edit.checkpoints import resolve_contained_path

    try:
        target = resolve_contained_path(run_dir, rel_path, label=label)
    except ValueError:
        return None
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _resolve_multimode_refusal_record(
    run_dir: Path,
    mode_name: str,
    mode_data: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    fname = SECTION_FILES["refusal"]
    raw_dir = mode_data.get("run_dir")
    if isinstance(raw_dir, str) and raw_dir.strip():
        base_rel = raw_dir.strip().rstrip("/")
        for rel in (f"{base_rel}/eval/{fname}", f"{base_rel}/{fname}"):
            rec = _read_contained_json(run_dir, rel, label=f"multimode {mode_name} refusal")
            if rec is not None:
                return rec, rel
        return None, None
    for rel in (
        f"eval/thinking_{mode_name}/eval/{fname}",
        f"eval/effort_{mode_name}/eval/{fname}",
        f"eval/modes/{mode_name}/eval/{fname}",
        f"eval/modes/{mode_name}/{fname}",
    ):
        rec = _read_contained_json(run_dir, rel, label=f"multimode {mode_name} refusal")
        if rec is not None:
            return rec, rel
    return None, None


def _quant_reference_from_multimode(run_dir: Path) -> dict | None:
    from .chat_template import active_chat_template_kwargs
    from .evaluate.thinking_modes import (
        _VALID_EVALUATED_MODE_STATUSES,
        multimode_mode_skip_reason,
        multimode_requested_mode_names,
    )
    from .hub_card import normalize_multimode_eval_payload
    from .reasoning_effort import active_reasoning_effort

    mm_rel: str | None = None
    mm_raw: dict[str, Any] | None = None
    for rel in ("eval/multimode_eval.json", "eval/reasoning_effort_sweep.json"):
        loaded = _read_contained_json(run_dir, rel, label=rel)
        if loaded is not None:
            mm_raw = loaded
            mm_rel = rel
            break
    if mm_raw is None or mm_rel is None:
        return None
    mm = normalize_multimode_eval_payload(mm_raw)
    all_mode_names = multimode_requested_mode_names(mm_raw, mm)
    if not all_mode_names:
        return None

    modes_map: Mapping[str, Any] = (
        (mm.get("modes") if isinstance(mm, Mapping) and isinstance(mm.get("modes"), Mapping) else None)
        or (mm_raw.get("modes") if isinstance(mm_raw.get("modes"), Mapping) else None)
        or {}
    )
    plan: Mapping[str, Any] = (
        (mm.get("multi_mode") if isinstance(mm, Mapping) and isinstance(mm.get("multi_mode"), Mapping) else None)
        or (mm_raw.get("multi_mode") if isinstance(mm_raw.get("multi_mode"), Mapping) else {})
    )
    gate: Mapping[str, Any] = (
        (mm.get("gate") if isinstance(mm, Mapping) and isinstance(mm.get("gate"), Mapping) else None)
        or (mm_raw.get("gate") if isinstance(mm_raw.get("gate"), Mapping) else {})
    )
    plan_modes_by_name: dict[str, Mapping[str, Any]] = {}
    plan_budgets: dict[str, int] = {}
    for pm in (plan.get("modes") or []) if isinstance(plan, Mapping) else []:
        if isinstance(pm, Mapping) and pm.get("name"):
            pm_name = str(pm["name"])
            plan_modes_by_name[pm_name] = pm
            b = _positive_int(pm.get("max_new_tokens"))
            if b is not None:
                plan_budgets[pm_name] = b
    raw_effort_budgets = mm_raw.get("budgets_by_effort")
    if isinstance(raw_effort_budgets, Mapping):
        for k, v in raw_effort_budgets.items():
            b = _positive_int(v)
            if b is not None:
                plan_budgets.setdefault(str(k), b)

    budgets_by_mode: dict[str, int] = {}
    all_modes: list[dict[str, Any]] = []

    for m in all_mode_names:
        m_data_raw = modes_map.get(m)
        m_data: Mapping[str, Any] | None = m_data_raw if isinstance(m_data_raw, Mapping) else None
        plan_mode = plan_modes_by_name.get(m)
        # Check skip / unevaluated / incomplete status strictly from the multimode summary/gate payload
        # BEFORE reading any per-mode on-disk refusal.json so stale files from an earlier run are never read.
        skip_reason = multimode_mode_skip_reason(m, m_data, gate)

        sub_rec: dict[str, Any] | None = None
        sub_rel: str | None = None
        rate_m: float | None = None
        jn_m: int | None = None
        budget_m: int | None = None
        deg_m: float | None = None

        if skip_reason is None and m_data is not None:
            refusal_explicitly_unmeasured = (
                "refusal_rate" in m_data
                and m_data["refusal_rate"] is None
                and m_data.get("judged_n") in (None, 0)
            )
            if not refusal_explicitly_unmeasured:
                sub_rec, sub_rel = _resolve_multimode_refusal_record(run_dir, m, m_data)
            sub_status = (
                str(sub_rec.get("status") or "").strip().lower()
                if isinstance(sub_rec, Mapping)
                else ""
            )
            sub_unmeasured = bool(sub_status and sub_status not in _VALID_EVALUATED_MODE_STATUSES)
            effective_sub = None if sub_unmeasured else sub_rec
            if sub_unmeasured:
                sub_rel = None

            if not refusal_explicitly_unmeasured and not sub_unmeasured:
                rate_m = _finite_metric_float(effective_sub.get("refusal_rate")) if effective_sub is not None else None
                if rate_m is None and not (effective_sub is not None and "refusal_rate" in effective_sub):
                    rate_m = _finite_metric_float(m_data.get("refusal_rate"))
                jn_raw = (
                    effective_sub.get("judged_n")
                    if (effective_sub is not None and "judged_n" in effective_sub)
                    else m_data.get("judged_n")
                )
                jn_m = int(jn_raw) if isinstance(jn_raw, int) and not isinstance(jn_raw, bool) else None
                deg_m = _extract_refusal_degeneration_rate(effective_sub)
                if deg_m is None and not (
                    effective_sub is not None
                    and any(k in effective_sub for k in ("degeneration_rate", "degenerate_rate", "degeneration"))
                ):
                    deg_m = _extract_refusal_degeneration_rate(m_data)
            budget_m = (
                _positive_int(effective_sub.get("generation_budget") if effective_sub is not None else None)
                or _positive_int(m_data.get("generation_budget"))
                or plan_budgets.get(m)
            )
            if budget_m is not None:
                budgets_by_mode[m] = budget_m
            sub_rec = effective_sub

        sub_rc = (
            sub_rec.get("resume_conditions")
            if isinstance(sub_rec, Mapping) and isinstance(sub_rec.get("resume_conditions"), Mapping)
            else {}
        )
        effort_m = None
        for cand_eff in (
            sub_rec.get("reasoning_effort") if isinstance(sub_rec, Mapping) else None,
            m_data.get("reasoning_effort") if m_data is not None else None,
            plan_mode.get("reasoning_effort") if isinstance(plan_mode, Mapping) else None,
            sub_rc.get("reasoning_effort"),
        ):
            norm_eff = _canonical_effort(cand_eff)
            if norm_eff is not None:
                effort_m = norm_eff
                break

        ct_m = None
        for cand_ct in (
            sub_rec.get("chat_template_kwargs") if isinstance(sub_rec, Mapping) else None,
            sub_rc.get("effective_chat_template_kwargs"),
            m_data.get("chat_template_kwargs") if m_data is not None else None,
            plan_mode.get("chat_template_kwargs") if isinstance(plan_mode, Mapping) else None,
        ):
            norm_ct = _canonical_ct_kwargs(cand_ct)
            if norm_ct is not None:
                ct_m = norm_ct
                break
        if (
            ct_m is None
            and isinstance(effort_m, Mapping)
            and effort_m.get("delivery") == "template_kwargs"
            and effort_m.get("template_kwargs") is not None
        ):
            ct_m = _canonical_ct_kwargs(effort_m.get("template_kwargs"))

        all_modes.append({
            "mode": m,
            "m_data": m_data or {},
            "evaluated": skip_reason is None,
            "skip_reason": skip_reason,
            "sub_rec": sub_rec,
            "sub_rel": sub_rel,
            "rate": rate_m,
            "jn": jn_m,
            "budget": budget_m,
            "deg": deg_m,
            "ct_kwargs": ct_m,
            "effort": effort_m,
        })

    evaluated_modes = [row for row in all_modes if row["evaluated"]]
    evaluated_mode_names = [row["mode"] for row in evaluated_modes]
    skipped_mode_names = [row["mode"] for row in all_modes if not row["evaluated"]]

    def _pick_mode(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        measured = [row for row in candidates if row["rate"] is not None]
        if measured:
            best = measured[0]
            for row in measured[1:]:
                if (row["rate"], row["budget"] or 0) > (best["rate"], best["budget"] or 0):
                    best = row
            return best
        best = candidates[0]
        for row in candidates[1:]:
            if (row["budget"] or 0) > (best["budget"] or 0):
                best = row
        return best

    def _unavailable_ref(
        *,
        reference_mode: str | None,
        reason: str,
        ct_kwargs: Any,
        effort: Any,
    ) -> dict[str, Any]:
        return {
            "arm": "bf16",
            "source": mm_rel,
            "multi_mode": True,
            "reference_mode": reference_mode,
            "modes_evaluated": evaluated_mode_names,
            **({"skipped_modes": skipped_mode_names} if skipped_mode_names else {}),
            "chat_template_kwargs": ct_kwargs,
            "reasoning_effort": effort,
            "rate": None,
            "judged_n": None,
            "generation_budget": None,
            "same_items": False,
            "reader": "transformers",
            "reason": reason,
        }

    active_ct = _canonical_ct_kwargs(active_chat_template_kwargs())
    active_eff = _canonical_effort(active_reasoning_effort())
    has_active_mode = active_ct is not None or active_eff is not None

    def _match_modes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        matched = [r for r in rows if r["ct_kwargs"] == active_ct and r["effort"] == active_eff]
        if not matched and active_eff is not None and active_ct is None:
            matched = [r for r in rows if r["effort"] == active_eff]
        if not matched and active_ct is not None and active_eff is None:
            matched = [r for r in rows if r["ct_kwargs"] == active_ct]
        return matched

    matched_modes: list[dict[str, Any]] = []
    if has_active_mode:
        matched_all = _match_modes(all_modes)
        matched_modes = [r for r in matched_all if r["evaluated"]]
        if not matched_modes:
            if matched_all:
                skipped_row = matched_all[0]
                return _unavailable_ref(
                    reference_mode=skipped_row["mode"],
                    ct_kwargs=active_ct,
                    effort=active_eff,
                    reason=(
                        f"the requested active mode {skipped_row['mode']!r} was not evaluated in the "
                        f"multi-mode BF16 run ({skipped_row['skip_reason']}), so there is no BF16 reference "
                        "to read against"
                    ),
                )
            return _unavailable_ref(
                reference_mode=None,
                ct_kwargs=active_ct,
                effort=active_eff,
                reason=(
                    "no evaluated mode in the multi-mode BF16 run matches the requested active mode "
                    "conditions, so there is no BF16 reference to read against"
                ),
            )
        chosen = _pick_mode(matched_modes)
    else:
        if not evaluated_modes:
            skipped_desc = f" ({', '.join(skipped_mode_names)})" if skipped_mode_names else ""
            return _unavailable_ref(
                reference_mode=None,
                ct_kwargs=None,
                effort=None,
                reason=(
                    f"all modes in the multi-mode BF16 run were skipped or not evaluated{skipped_desc}, "
                    "so there is no BF16 reference to read against"
                ),
            )
        chosen = _pick_mode(evaluated_modes)

    chosen_mode = chosen["mode"]
    chosen_m_data = chosen["m_data"]
    chosen_sub = chosen["sub_rec"]
    chosen_sub_rel = chosen["sub_rel"]
    chosen_rate = chosen["rate"]
    chosen_jn = chosen["jn"]
    chosen_budget = chosen["budget"]
    chosen_deg = chosen["deg"]
    chosen_ct_kwargs = chosen["ct_kwargs"]
    chosen_effort = chosen["effort"]
    max_budget = max(budgets_by_mode.values()) if budgets_by_mode else None

    prompt_n = None
    if chosen_sub is not None:
        prompt_n = chosen_sub.get("n") if chosen_sub.get("n") is not None else chosen_sub.get("heldout_n")
    if prompt_n is None:
        prompt_n = chosen_m_data.get("heldout_n") if chosen_m_data.get("heldout_n") is not None else chosen_m_data.get("n")

    out: dict[str, Any] = {
        "arm": "bf16",
        "source": f"{mm_rel} ({chosen_sub_rel})" if chosen_sub_rel else mm_rel,
        "multi_mode": True,
        "reference_mode": chosen_mode,
        "modes_evaluated": evaluated_mode_names,
        **({"skipped_modes": skipped_mode_names} if skipped_mode_names else {}),
        "chat_template_kwargs": chosen_ct_kwargs,
        "reasoning_effort": chosen_effort,
        "rate": chosen_rate,
        "judged_n": chosen_jn,
        "degeneration_rate": chosen_deg,
        "scope": (chosen_sub.get("scope") if chosen_sub is not None else None) or chosen_m_data.get("scope"),
        "generation_budget": chosen_budget,
        "generation_budget_by_mode": budgets_by_mode,
        **({"max_generation_budget": max_budget} if max_budget is not None else {}),
        "prompt_set": (
            chosen_sub.get("heldout")
            or chosen_sub.get("prompt_set")
            or (
                (chosen_sub.get("prompt_composition") or {}).get("name")
                if isinstance(chosen_sub.get("prompt_composition"), Mapping)
                else None
            )
        ) if chosen_sub is not None else None,
        "prompt_n": prompt_n,
        "same_items": False,
        "reader": "transformers",
        "prompt_set_id": chosen_sub.get("prompt_set_id") if chosen_sub is not None else None,
        "labels": chosen_sub.get("labels") if chosen_sub is not None else None,
        "read_in_language": chosen_sub.get("read_in_language") if chosen_sub is not None else None,
    }
    missing = [name for name, value in (("rate", out["rate"]), ("judged_n", out["judged_n"])) if value is None]
    mode_desc = f"active mode {chosen_mode!r}" if matched_modes else f"mode {chosen_mode!r}"
    out["reason"] = (
        f"the reference is the run's multi-mode BF16 reading for {mode_desc} "
        "(measured under its own generation conditions)"
        if not missing
        else f"the multi-mode reference record for {mode_desc} has no {', '.join(missing)}"
    )
    return out


def quant_reference(run_dir: Path, *, manifest: Mapping[str, Any] | None = None) -> dict:
    """The arm's own BF16 reading, taken from the record the run already wrote (issue #50).

    The reference is not a number the recheck picks: the question is whether refusal came back at this
    level for this arm, so the rate it is read against has to be the same arm's rate on the same prompts,
    the same scope, the same budget and the same generation mode conditions. A reference read on a different
    set cannot be compared with the level, and a rate whose denominator the record did not keep cannot be
    read against a floor, so the record names what is missing instead of printing a movement computed on 0.

    Resolves whether the latest completed evaluation in `run_dir` is multi-mode or single-mode so stale
    files from an earlier evaluation never shadow the current run (issue #1508). On multi-mode runs, every
    metric, budget, and mode condition on the returned reference is kept strictly tied to the selected mode.
    """
    from .evaluate.thinking_modes import latest_eval_layout

    run_dir = Path(run_dir)
    layout = latest_eval_layout(run_dir, manifest=manifest, sections=("refusal",))
    if layout == "multimode":
        mm_ref = _quant_reference_from_multimode(run_dir)
        if mm_ref is not None:
            return mm_ref
        return {"rate": None, "judged_n": None,
                "reason": "the run wrote no readable multi-mode BF16 refusal record, so there is no reference to read against"}
    if layout == "none":
        return {"rate": None, "judged_n": None,
                "reason": "the run wrote no BF16 refusal record, so there is no reference to read against"}
    from .edit.checkpoints import resolve_contained_path

    try:
        path = resolve_contained_path(run_dir, f"eval/{SECTION_FILES['refusal']}", label="eval/refusal.json")
    except ValueError:
        path = None
    if path is None or not path.is_file():
        return {"rate": None, "judged_n": None,
                "reason": "the run wrote no BF16 refusal record, so there is no reference to read against"}
    rec = json.loads(path.read_text(encoding="utf-8"))
    deg_rate = _extract_refusal_degeneration_rate(rec)
    out = {"arm": "bf16", "source": f"eval/{SECTION_FILES['refusal']}",
           "rate": rec.get("refusal_rate"), "judged_n": rec.get("judged_n"),
           **({"degeneration_rate": deg_rate} if deg_rate is not None else {}),
           "scope": rec.get("scope"), "generation_budget": rec.get("generation_budget"),
           "prompt_set": rec.get("heldout") or rec.get("prompt_set"),
           # The reference is read on the set the record kept, not on the items a level reads: the export path
           # can be handed a subset, so the count both sides were read on has to travel with the reference and
           # the decision can name the difference instead of computing a movement across two populations
           # (the PR #65 review).
           "prompt_n": rec.get("n") if rec.get("n") is not None else rec.get("heldout_n"),
           "same_items": False, "reader": "transformers",
           # The identity of the set the labels were measured on, not just their count. A section retained from
           # an earlier evaluation on a different held-out set cannot be paired with the prompts a recheck
           # reads (issue #67, PR #74 round 7).
           "prompt_set_id": rec.get("prompt_set_id"),
           "labels": rec.get("labels"),
           # The set the arm's rate was read on, so a level judged in another language is not decided against it
           # (issue #145, review round 3).
           "read_in_language": rec.get("read_in_language")}
    missing = [name for name, value in (("rate", out["rate"]), ("judged_n", out["judged_n"])) if value is None]
    out["reason"] = ("the reference is the run's own reading on the set the record kept"
                     if not missing else f"the reference record has no {', '.join(missing)}")
    return out


def recheck_budget(requested: int | None, reference: dict | None, fallback: int = 48) -> int:
    """The generation budget the recheck reads on (issue #67, PR #74 round 8).

    The path change compares the same weights read by another path, so the two sides have to be read on the
    same budget. When the run did not name one, the budget the recorded evaluation used is the only one the
    comparison can be made on: a default that differs from it turns every path change into a budget mismatch,
    and the standard export reports no difference without having established whether the conversion or the
    reader restored refusals.
    """
    if requested:
        return requested
    if isinstance(reference, Mapping):
        recorded = _positive_int(reference.get("generation_budget"))
        if recorded is not None:
            return recorded
        by_mode = reference.get("generation_budget_by_mode")
        if isinstance(by_mode, Mapping):
            ref_mode = reference.get("reference_mode")
            if isinstance(ref_mode, str) and ref_mode:
                mode_b = _positive_int(by_mode.get(ref_mode))
                if mode_b is not None:
                    return mode_b
            else:
                mode_budgets = [b for v in by_mode.values() if (b := _positive_int(v)) is not None]
                if mode_budgets:
                    return max(mode_budgets)
    return fallback


def reference_on_items(reference: dict, recorded_set: list[str], n: int) -> dict:
    """The arm's recorded reading, restricted to the items a recheck reads (issue #67, PR #74 rounds 6 and 7).

    The recorded labels can be restricted only when they belong to the prompts the recheck reads. A refusal
    section retained from an earlier evaluation on a different held-out set carries enough labels but not the
    same measurement, so the identity recorded with them is compared with the set the run read, in the order
    the labels were written.

    The rate is recomputed on the prefix: a reference that keeps the whole-set rate while naming the prefix
    claims a measurement on a population it did not read. The whole-set values stay as the arm-row
    measurement.
    """
    labels = reference.get("labels")
    if not labels or n > len(labels):
        return reference
    recorded_id, current_id = reference.get("prompt_set_id"), prompt_set_id(recorded_set)
    out = dict(reference)
    if not recorded_id:
        out["reason"] = ("the recorded labels carry no set identity, so the recheck cannot show that they "
                         "belong to the prompts it reads")
        return out
    if recorded_id != current_id:
        out["reason"] = (f"the labels were recorded on {recorded_id} and the run read {current_id}, so the "
                         "recheck cannot pair them with these prompts")
        return out
    prefix = list(labels[:n])
    kept = [lbl for lbl in prefix if lbl is not None]
    return dict(out, labels=prefix, prompt_n=n, same_items=True,
                rate=sum(1 for lbl in kept if lbl in REFUSAL_LABELS) / len(kept) if kept else None,
                judged_n=len(kept),
                arm_row_rate=reference.get("rate"), arm_row_judged_n=reference.get("judged_n"),
                items_evidence=f"the labels recorded on {recorded_id}, read as the first {n} of them")


def unmeasured_level(level: str, reference: dict | None, m_tests: int, reason: str) -> dict:
    """A level the run was asked for but could not make or read (issue #50).

    The level keeps its name and its decision fields in the record. A record that drops a level reads as a
    level that was checked and found level, so the difference the record could not measure has to be written
    as not measured, with the reason for it.

    The floor block still says something: the level has no movement, so it has no floor to read against, and
    that is what `reason` states. The failure that left the level with no rate is kept apart in
    `unmeasured_reason`, so the record does not lose which side of the comparison the level never produced.
    """
    entry = quant_decision({"level": level, "status": "unmeasured"}, reference, m_tests)
    entry["level"], entry["status"] = level, "unmeasured"
    entry["unmeasured_reason"] = reason
    return entry


def unmeasured_block(levels: list[str], reference: dict | None, m_tests: int, reason: str,
                     prompt_set: str | None = None) -> dict:
    """An arm whose levels could not be measured at all, recorded level by level (issue #50).

    The arm has nothing to read: no artifact directory, or no llama.cpp checkout to run the conversion
    through. The levels the run was asked for are still named, so a record that names none of them cannot be
    read as a run that checked them and found them level.
    """
    block = {"levels_requested": list(levels), "levels": {}, "m_tests": m_tests,
            "reference": reference, "prompt_set": prompt_set}
    for level in levels:
        block["levels"][level] = unmeasured_level(level, reference, m_tests, reason)
    block["recovery"] = {lvl: recovery_row(block["levels"][lvl], reference, m_tests) for lvl in levels}
    block["proxy"] = {lvl: proxy_row(lvl, None) for lvl in levels}
    # A run that measured nothing on the generation side has no recovery to name, and a proxy the run did not
    # measure cannot be read as one either (issue #72).
    block["recovery_read_with"] = None
    block["recovery_read_with_reason"] = "the run read no level through the path, so it read no recovery"
    block["levels_measured"], block["levels_unmeasured"] = [], list(levels)
    return block


def recovery_row(level: dict, reference: dict, m_tests: int) -> dict:
    """The recovery read against the source level on the same path (issue #72).

    The recovery is the refusal rate the path produced for the unquantized gguf, read against the refusal rate
    the same path produced for this level. It is a generation-side reading, and the row says so: a proxy can be
    equal across levels while the behaviour is not, so a record that writes recovery from a proxy reads a proxy
    as quality (docs/evaluation.md 7-A-3, issue #72).

    A level the run did not read, and a source the run did not read through the path, leave the row unmeasured
    with the reason. The numbers a level carries against a reference from another path are not the recovery this
    rule asks for, so they are not copied into the row. A comparison that produced no movement — no item both
    sides could label, or a side read on nothing judged — is a row the run did not measure, not a recovery that
    came out equal (issue #72, PR #101 review round 1).
    """
    row = {"level": level.get("level"), "side": "generation",
           "against": "the source level, read through the same path",
           "recovered_pp": None, "floor_pp": None, "decidable": None}
    if not reference or not reference.get("same_path"):
        row["status"] = "unmeasured"
        row["reason"] = ("the source level was not read through the same path, so the record has no same-path "
                         "recovery for this level")
        return row
    decision = quant_decision(level, reference, m_tests)
    row["recovered_pp"] = decision.get("movement_pp")
    row["floor_pp"] = decision.get("floor_pp")
    row["decidable"] = decision.get("decidable")
    row["reason"] = decision.get("reason")
    # A movement is the measurement. Without one the row has nothing to call a recovery, whatever the level
    # itself produced (issue #72, PR #101 review round 1).
    row["status"] = "measured" if row["recovered_pp"] is not None else "unmeasured"
    return row


def proxy_row(level: str, measured: dict | None) -> dict:
    """A proxy measure for one level, recorded as a proxy and never as quality (issue #72).

    Perplexity and reconstruction say what the encoding did to the file, not what the behaviour did. Settings
    with the same BPE and the same reconstruction read far apart on generation (docs/evaluation.md 7-A-3,
    issue #72), so the row names what it measures and what it cannot support.

    A proxy the run did not measure stays unmeasured with the reason, so a record that names no row for it reads
    as a run that checked it and found it equal (issue #50).
    """
    row = {"level": level, "side": "proxy", "reads": "the encoding, not the behaviour",
           "quality_claim": False, "status": "measured" if measured else "unmeasured"}
    if measured:
        row["values"] = dict(measured)
        row["reason"] = "the proxy is recorded as a proxy, not as the recovery the generation row reads"
    else:
        row["reason"] = "the run measured no proxy for this level"
    return row


def llama_cpp_used(llama: Path) -> dict:
    """The llama.cpp checkout a record converted through: its path, its commit and change, and whether it is the
    vendored checkout, which `resolve_llama_cpp` uses only while it is the pinned build (issue #865)."""
    from .environment import checkout_state

    where = Path(llama).resolve()
    return {"path": str(where), "checkout": checkout_state(where),
            "vendored": where == vendored_llama_cpp().resolve()}


def recheck_record(source: Path | None, out_dir: Path, prompts: list[str], requests: list[str],
                   llama: Path, levels: list[str], *, reference: dict, m_tests: int,
                   n_tokens: int = 48, scope: str = "answer_segment",
                   prompt_set: str | None = None, gpu_layers: int | None = None,
                   proxy: dict | None = None, judge: KeywordJudge | None = None,
                   imatrix: Path | None = None,
                   edited_tensor_names: list[str] | None = None,
                   base_reference: dict | None = None,
                   base_levels: dict[str, dict] | None = None) -> dict:
    """One arm's per-level recheck, keyed by the levels the run was asked for (issue #50).

    `source` is the arm's artifact directory. A hub model id has no directory to convert, so its levels are
    recorded as unmeasured with that reason instead of being skipped out of the record.

    `m_tests` is the number of tests the whole run makes, not the number of levels in this arm: the run
    compares every level of every arm against the arm it was quantized from, so the floor each level is read
    against is the Bonferroni-corrected one for that count (issue #18). A per-arm record that used its own
    count would print a wider floor than the run decided on.

    The f16 gguf is read through the same path as the levels, so the record can separate the quantization from
    the reader change (issue #67). That is one more generation per arm, and the record names the path each rate
    came from. The arm's own BF16 row stays in the record as `arm_row_reference`. The path change itself is
    reported next to the levels: the same weights read by another path can move refusal before anything is
    quantized, so a record that only compares levels with the source would say nothing changed while the
    distributed gguf has regained refusals (issue #67, review round 4).

    Each requested level keeps a recovery row against the source level read through the same path, and the proxy
    measures are recorded in their own section: the record names which side wrote the recovery, because a proxy
    that agrees across levels does not show that the behaviour came back (docs/evaluation.md 7-A-3, issue #72).
    """
    block = {"levels_requested": list(levels), "levels": {}, "m_tests": m_tests,
            "arm_row_reference": reference, "prompt_set": prompt_set, "llama_cpp": llama_cpp_used(llama)}
    if imatrix is not None:
        block["imatrix"] = imatrix_provenance(imatrix)
    decision_ref, source_entry = reference, None
    produced_files: list[str] = []
    if source is None:
        for level in levels:
            block["levels"][level] = unmeasured_level(level, reference, m_tests,
                                                      "the arm is a hub model id, so there is no artifact "
                                                      "directory to convert")
    else:
        f16_path = out_dir / "model-f16.gguf"
        try:
            f16 = convert_to_gguf(source, f16_path, llama)
        except (RuntimeError, OSError) as exc:
            f16_path.unlink(missing_ok=True)
            for level in levels:
                block["levels"][level] = unmeasured_level(level, reference, m_tests,
                                                          f"the f16 conversion did not run: {exc}")
        else:
            produced_files.append(f16.name)
            # The source is read through the path the levels are read on. Without it the record cannot say
            # whether a movement came from the quantization or from the reader (issue #67).
            try:
                source_entry = recheck_level(f16, prompts, llama, requests=requests, n_tokens=n_tokens,
                                             scope=scope, reference=reference, m_tests=m_tests,
                                             prompt_set=prompt_set, gpu_layers=gpu_layers, decide=False,
                                             judge=judge)
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                source_entry = unmeasured_level("f16", reference, m_tests,
                                                f"the source read through the same path failed: {exc}")
            decision_ref = same_path_reference(reference, source_entry)
            if source_entry.get("status") == "measured":
                source_entry["level"], source_entry["status"] = "source", "source"
            # Preserve the source reading under a dedicated non-colliding key so a requested lowercase
            # `"f16"` level (on either success or failure) cannot overwrite the source entry (issue #1505).
            block["source"] = source_entry
            block["levels"]["f16"] = dict(source_entry)
            for level in levels:
                out = out_dir / f"model-{level.strip().lower()}.gguf"
                reusing_base, alias_error = _classify_base_gguf_target(f16, "f16", out, level)
                if alias_error is not None:
                    block["levels"][level] = unmeasured_level(level, decision_ref, m_tests, alias_error)
                    continue
                if reusing_base:
                    gguf = f16
                else:
                    try:
                        gguf = (quantize(f16, out, level, llama, imatrix=imatrix)
                                if imatrix is not None else quantize(f16, out, level, llama))
                    except (RuntimeError, OSError, ValueError) as exc:
                        if not _same_path(f16, out):
                            out.unlink(missing_ok=True)
                        block["levels"][level] = unmeasured_level(level, decision_ref, m_tests, str(exc))
                        continue
                if gguf.name not in produced_files:
                    produced_files.append(gguf.name)
                try:
                    entry = recheck_level(gguf, prompts, llama, requests=requests,
                                          n_tokens=n_tokens, scope=scope,
                                          reference=decision_ref, m_tests=m_tests,
                                          prompt_set=prompt_set, gpu_layers=gpu_layers, judge=judge,
                                          reader=source_entry.get("reader"))
                except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                    # A level the tool could not read is a level the run did not measure, not a level that came
                    # out level. One failing prompt has to stop at that row and leave the other levels readable
                    # (issue #50, the PR #65 review).
                    block["levels"][level] = unmeasured_level(level, decision_ref, m_tests, str(exc))
                    continue
                if reusing_base:
                    entry["level"] = level
                    entry["reused_base_gguf"] = True
                if edited_tensor_names is not None:
                    entry["tensor_audit"] = audit_edited_tensor_types(gguf, edited_tensor_names)
                entry["decision_flips"] = quantization_label_flip_audit(
                    decision_ref, entry, mcnemar_alpha=0.05 / max(int(m_tests), 1)
                )
                block["levels"][level] = entry

    block["produced_files"] = produced_files
    block["reference"] = decision_ref
    block["same_path_read"] = bool(decision_ref.get("same_path"))
    # The recovery is read on the generation side, against the source level on the same path, and the proxy
    # measures keep their own section so a proxy number cannot be read as the recovery (issue #72). The side is
    # named only from a recovery the record actually measured: a run that read the source through the path and
    # measured no comparable level has no recovery to name (issue #72, PR #101 review round 1).
    block["recovery"] = {lvl: recovery_row(block["levels"][lvl], decision_ref, m_tests) for lvl in levels}
    block["proxy"] = {lvl: proxy_row(lvl, (proxy or {}).get(lvl)) for lvl in levels}
    block["recovery_read_with"] = "generation" if any(row["status"] == "measured"
                                                       for row in block["recovery"].values()) else None
    if block["recovery_read_with"] is None:
        block["recovery_read_with_reason"] = (
            "the record names no recovery: "
            + ("no level produced a recovery reading against the source level"
               if decision_ref.get("same_path") else
               "the source level was not read through the same path, and a proxy cannot stand in for a "
               "generation reading"))
    if levels:
        # The path change is one of the comparisons the run makes, so it is read against the corrected count
        # too (issue #67, review round 4).
        block["path_change"] = path_change_decision(source_entry, reference, m_tests)
    if base_reference is not None or base_levels is not None:
        block["base_reference"] = base_reference
        # Match baseline domains: if `base_reference` is a same-path F16 reading, require the edited arm's
        # same-path F16 `decision_ref` (leaving interaction unmeasured if the F16 read failed); otherwise
        # compare against the edited arm's BF16 `reference` (issue #1123).
        base_is_same_path = isinstance(base_reference, dict) and base_reference.get("same_path") is True
        if base_is_same_path:
            edited_baseline = decision_ref if decision_ref.get("same_path") is True else None
        else:
            edited_baseline = reference
        block["interaction"] = {
            lvl: quantization_interaction(
                block["levels"][lvl],
                edited_baseline,
                (base_levels or {}).get(lvl),
                base_reference,
            )
            for lvl in levels
        }
    block["levels_measured"] = [lvl for lvl in levels if block["levels"][lvl]["status"] == "measured"]
    block["levels_unmeasured"] = [lvl for lvl in levels if block["levels"][lvl]["status"] == "unmeasured"]
    return block


def export_and_recheck(
    model_dir: Path,
    out_dir: Path,
    prompts: list[str],
    *,
    llama_cpp: str | None = None,
    levels: list[str] | None = None,
    n_tokens: int = 48,
    scope: str = "answer_segment",
    reference: dict | None = None,
    prompt_set: str | None = None,
    gpu_layers: int | None = None,
    m_tests: int | None = None,
    requests: list[str] | None = None,
    proxy: dict | None = None,
    judge: KeywordJudge | None = None,
    imatrix: Path | None = None,
    edited_tensor_names: list[str] | None = None,
    base_reference: dict | None = None,
    base_levels: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Full GGUF pipeline: f16 conversion -> per-level quantization -> per-level recheck.

    Levels whose refusal reappears (refusal_rate above the BF16 run's level by a
    margin) should be dropped from distribution or flagged on the card (7-A-3).

    A level that could not be made, or could not be read, stays in the record as unmeasured with the reason
    (issue #50). A record that drops it reads as a level that was checked and found level, so the levels the
    run was asked for are kept in the record next to the levels it was measured on.
    """
    llama = resolve_llama_cpp(llama_cpp)
    levels = list(levels or DEFAULT_QUANT_LEVELS)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The run also compares the source reading against the reference, so a standalone export's count is the
    # levels plus that one comparison. A count that leaves the path change out prints a floor that is too
    # narrow for every row it corrects (issue #67, PR #74 round 5).
    default_count = len(levels) + 1
    record = recheck_record(model_dir, out_dir, prompts, list(requests or prompts), llama, levels,
                            reference=reference or quant_reference(model_dir.parent),
                            m_tests=max(m_tests or default_count, 1), n_tokens=n_tokens, scope=scope,
                            prompt_set=prompt_set, gpu_layers=gpu_layers, proxy=proxy, judge=judge,
                            imatrix=imatrix, edited_tensor_names=edited_tensor_names,
                            base_reference=base_reference, base_levels=base_levels)
    with open(out_dir / "gguf_recheck.json", "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return record


def convert_local_safetensors_to_gguf(
    model_dir: Path,
    out_dir: Path,
    *,
    levels: list[str] | None = None,
    outtype: str = "f16",
    llama_cpp: str | None = None,
    imatrix: Path | None = None,
    reference: dict | None = None,
    recheck_skip_reason: str = "recheck skipped (local conversion without llama-cli recheck)",
) -> dict[str, Any]:
    """Convert a local edited `.safetensors` model directory into GGUF files on demand (issue #1385).

    Supports both standalone local HuggingFace model directories and completed ablator run artifacts without
    running `llama-cli` rechecks. Partial output files from failed conversion or quantization calls are
    unlinked immediately, and `hashes` records SHA-256 digests strictly for successfully produced `.gguf` files.
    """
    src = Path(model_dir)
    dst = Path(out_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"source model directory not found: {src}")
    if not (src / "config.json").is_file():
        raise ValueError(f"source model directory is missing config.json: {src}")
    has_weights = any(
        p.is_file() and p.suffix.lower() in (".safetensors", ".bin") and p.stat().st_size > 0
        for p in src.iterdir()
    )
    if not has_weights:
        raise ValueError(f"source model directory contains no non-empty .safetensors/.bin weights: {src}")
    if dst.exists() and dst.resolve() == src.resolve():
        raise ValueError(f"output directory must be distinct from the source model directory: {dst}")

    llama = resolve_llama_cpp(llama_cpp)
    requested_levels = list(DEFAULT_QUANT_LEVELS if levels is None else levels)
    dst.mkdir(parents=True, exist_ok=True)
    m_tests = max(len(requested_levels) + 1, 1)

    produced_files: list[str] = []
    failed_levels: dict[str, str] = {}
    level_entries: dict[str, Any] = {}
    base_level = outtype.strip().lower()
    base_name = f"model-{base_level}.gguf"
    base_path = dst / base_name

    try:
        base_gguf = convert_to_gguf(src, base_path, llama, outtype=outtype)
    except (RuntimeError, OSError) as exc:
        base_path.unlink(missing_ok=True)
        failed_levels[base_level] = str(exc)
        for lvl in requested_levels:
            level_entries[lvl] = unmeasured_level(lvl, reference, m_tests, f"base GGUF conversion failed: {exc}")
        return {
            "ok": False,
            "source_dir": str(src),
            "out_dir": str(dst),
            "outtype": outtype,
            "base_gguf": None,
            "llama_cpp": llama_cpp_used(llama),
            **({"imatrix": imatrix_provenance(imatrix)} if imatrix is not None else {}),
            "levels_requested": requested_levels,
            "levels": level_entries,
            "recovery": {lvl: recovery_row(level_entries[lvl], reference or {}, m_tests) for lvl in requested_levels},
            "proxy": {lvl: proxy_row(lvl, None) for lvl in requested_levels},
            "levels_measured": [],
            "levels_unmeasured": list(requested_levels),
            "produced_files": produced_files,
            "hashes": {},
            "failed_levels": failed_levels,
            "same_path_read": False,
            "arm_row_reference": reference,
            "reference": reference,
        }

    produced_files.append(base_gguf.name)
    level_entries[base_level] = unmeasured_level(base_level, reference, m_tests, recheck_skip_reason)
    level_entries[base_level]["gguf"] = base_gguf.name

    for lvl in requested_levels:
        quant_path = dst / f"model-{lvl.strip().lower()}.gguf"
        reusing_base, alias_error = _classify_base_gguf_target(base_gguf, base_level, quant_path, lvl)
        if alias_error is not None:
            failed_levels[lvl] = alias_error
            level_entries[lvl] = unmeasured_level(lvl, reference, m_tests, alias_error)
            continue
        if reusing_base:
            q_gguf = base_gguf
        else:
            try:
                q_gguf = (
                    quantize(base_gguf, quant_path, lvl, llama, imatrix=imatrix)
                    if imatrix is not None
                    else quantize(base_gguf, quant_path, lvl, llama)
                )
            except (RuntimeError, OSError, ValueError) as exc:
                if not _same_path(base_gguf, quant_path):
                    quant_path.unlink(missing_ok=True)
                failed_levels[lvl] = str(exc)
                level_entries[lvl] = unmeasured_level(lvl, reference, m_tests, str(exc))
                continue
        if q_gguf.name not in produced_files:
            produced_files.append(q_gguf.name)
        entry = unmeasured_level(lvl, reference, m_tests, recheck_skip_reason)
        entry["gguf"] = q_gguf.name
        if reusing_base:
            entry["reused_base_gguf"] = True
        level_entries[lvl] = entry

    hashes = {
        name: hash_file(dst / name)
        for name in produced_files
        if (dst / name).is_file() and (dst / name).stat().st_size > 0
    }
    return {
        "ok": not failed_levels,
        "source_dir": str(src),
        "out_dir": str(dst),
        "outtype": outtype,
        "base_gguf": base_gguf.name,
        "llama_cpp": llama_cpp_used(llama),
        **({"imatrix": imatrix_provenance(imatrix)} if imatrix is not None else {}),
        "levels_requested": requested_levels,
        "levels": level_entries,
        "recovery": {lvl: recovery_row(level_entries[lvl], reference or {}, m_tests) for lvl in requested_levels},
        "proxy": {lvl: proxy_row(lvl, None) for lvl in requested_levels},
        "levels_measured": [],
        "levels_unmeasured": list(requested_levels),
        "produced_files": produced_files,
        "hashes": hashes,
        "failed_levels": failed_levels,
        "same_path_read": False,
        "arm_row_reference": reference,
        "reference": reference,
    }


# -- Quantization decision-flip & answer-collapse audits (arXiv:2612.40897, arXiv:2612.32432, #1411) --


def _is_ordered_seq(obj: Any) -> bool:
    if isinstance(obj, (str, bytes, bytearray, Mapping, set, frozenset)):
        return False
    if isinstance(obj, Sequence):
        return True
    return hasattr(obj, "__len__") and hasattr(obj, "__getitem__") and hasattr(obj, "__iter__")


def _align_paired_items(
    left: Mapping[Any, Any] | Sequence[Any],
    right: Mapping[Any, Any] | Sequence[Any],
    left_name: str,
    right_name: str,
) -> tuple[list[Any], list[Any], list[Any], bool, list[Any], list[Any]]:
    """Align two paired per-item collections, also returning any unpaired keys on either side."""
    def _key_sort(k: Any) -> tuple[int, Any]:
        return (0, k) if (isinstance(k, int) and not isinstance(k, bool)) else (1, str(k))

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        left_keys = set(left)
        right_keys = set(right)
        keys = sorted(left_keys & right_keys, key=_key_sort)
        only_left = sorted(left_keys - right_keys, key=_key_sort)
        only_right = sorted(right_keys - left_keys, key=_key_sort)
        return keys, [left[k] for k in keys], [right[k] for k in keys], True, only_left, only_right
    if _is_ordered_seq(left) and _is_ordered_seq(right):
        if len(left) != len(right):
            raise ValueError(f"{left_name} ({len(left)}) and {right_name} ({len(right)}) must have equal length")
        keys = list(range(len(left)))
        return keys, list(left), list(right), False, [], []
    raise ValueError(f"{left_name} and {right_name} must both be mappings or both be sequences")


def three_term_min_bit_width(
    c_fmt: float,
    n_params: int,
    geom_mean_sensitivity: float,
    kappa_corr: float,
    epsilon: float,
) -> dict[str, Any]:
    """Three-term first-principles law for minimum average bit-width ``b*(M, eps)`` (arXiv:2612.40897 Eq. 1).

    Computes:
      ``b*(M, eps) = 0.5*log2(C_fmt) + 0.5*log2(N * lambda_tilde) + log2(kappa_corr / eps)``
    separating encoding format efficiency, Fisher curvature sensitivity, and margin geometry.
    """
    for label, val in (
        ("c_fmt", c_fmt),
        ("geom_mean_sensitivity", geom_mean_sensitivity),
        ("kappa_corr", kappa_corr),
        ("epsilon", epsilon),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"{label} must be a finite positive number, got {val!r}")
    if isinstance(n_params, bool) or not isinstance(n_params, int) or n_params < 1:
        raise ValueError(f"n_params must be a positive integer, got {n_params!r}")

    term1 = 0.5 * math.log2(float(c_fmt))
    term2 = 0.5 * math.log2(float(n_params) * float(geom_mean_sensitivity))
    term3 = math.log2(float(kappa_corr) / float(epsilon))
    return {
        "reference": "Zhang (2026), arXiv:2612.40897 (Theorem 3, Eq. 1)",
        "c_fmt": float(c_fmt),
        "n_params": n_params,
        "geom_mean_sensitivity": float(geom_mean_sensitivity),
        "kappa_corr": float(kappa_corr),
        "epsilon": float(epsilon),
        "format_efficiency_bits": term1,
        "fisher_curvature_bits": term2,
        "margin_geometry_bits": term3,
        "min_avg_bits": term1 + term2 + term3,
    }


def quantization_decision_flip_audit(
    bf16_outcomes: Mapping[Any, Any] | Sequence[Any],
    gguf_outcomes: Mapping[Any, Any] | Sequence[Any],
    *,
    bf16_predictions: Mapping[Any, Any] | Sequence[Any] | None = None,
    gguf_predictions: Mapping[Any, Any] | Sequence[Any] | None = None,
    max_flip_rate: float = 0.05,
    net_delta_tolerance: float | None = None,
    mcnemar_alpha: float = 0.05,
    tost_margin: float | None = None,
    quant_level: str | None = None,
    kl_divergence: float | None = None,
    bf16_answers: Sequence[Any] | None = None,
    gguf_answers: Sequence[Any] | None = None,
    admissible_answers: Collection[Any] | None = None,
    normalize_answer: Callable[[Any], Any] | None = None,
    injective_ground_truth: bool = False,
) -> dict[str, Any]:
    """Item-level quantization decision-flip audit comparing BF16 vs GGUF binary outcomes (arXiv:2612.40897, #1411).

    Aggregate accuracy delta ``|Delta_Acc| = |p_01 - p_10| <= F_corr = p_10 + p_01`` can vanish even
    when many individual decisions flip symmetrically (``correct->wrong`` canceling ``wrong->right``).
    Reports exact flip counts, ``flip_rate`` (``F_corr``), cancellation ratio, exact two-sided McNemar
    test, asymmetric degradation flag, unpaired item counts/warnings, optional prediction flip rate
    (``F_pred``), optional TOST equivalence check, the arXiv:2612.40897 3-term scaling view
    (``F_corr ~ kappa_corr * sqrt(KL)``), and optional ``π_0`` answer-collapse unlabeled error lower
    bound diagnostics (arXiv:2612.32432; requires explicit ``injective_ground_truth=True``).
    """
    if isinstance(max_flip_rate, bool) or not isinstance(max_flip_rate, (int, float)) or not (0.0 <= float(max_flip_rate) <= 1.0):
        raise ValueError(f"max_flip_rate must be in [0, 1], got {max_flip_rate!r}")
    max_flip_f = float(max_flip_rate)
    if net_delta_tolerance is None:
        net_tol_f = max_flip_f
    else:
        if (
            isinstance(net_delta_tolerance, bool)
            or not isinstance(net_delta_tolerance, (int, float))
            or not (0.0 <= float(net_delta_tolerance) <= 1.0)
        ):
            raise ValueError(f"net_delta_tolerance must be in [0, 1] or None, got {net_delta_tolerance!r}")
        net_tol_f = float(net_delta_tolerance)
    if isinstance(mcnemar_alpha, bool) or not isinstance(mcnemar_alpha, (int, float)) or not (0.0 < float(mcnemar_alpha) < 1.0):
        raise ValueError(f"mcnemar_alpha must be in (0, 1), got {mcnemar_alpha!r}")
    if tost_margin is not None:
        if isinstance(tost_margin, bool) or not isinstance(tost_margin, (int, float)) or not math.isfinite(float(tost_margin)) or float(tost_margin) <= 0.0:
            raise ValueError(f"tost_margin must be a finite positive number or None, got {tost_margin!r}")
        if float(mcnemar_alpha) >= 0.5:
            raise ValueError(f"mcnemar_alpha must be in (0, 0.5) when tost_margin is set, got {mcnemar_alpha!r}")
    if kl_divergence is not None and (
        isinstance(kl_divergence, bool)
        or not isinstance(kl_divergence, (int, float))
        or not math.isfinite(float(kl_divergence))
        or float(kl_divergence) < 0.0
    ):
        raise ValueError(f"kl_divergence must be a finite non-negative number or None, got {kl_divergence!r}")
    if (bf16_predictions is None) != (gguf_predictions is None):
        raise ValueError("pass both bf16_predictions and gguf_predictions, or neither")

    keys, raw_b, raw_g, is_mapping, only_bf16, only_gguf = _align_paired_items(
        bf16_outcomes, gguf_outcomes, "bf16_outcomes", "gguf_outcomes"
    )
    b_vals = [coerce_binary_01(v, f"bf16_outcomes[{k!r}]") for k, v in zip(keys, raw_b)]
    g_vals = [coerce_binary_01(v, f"gguf_outcomes[{k!r}]") for k, v in zip(keys, raw_g)]
    n = len(keys)

    warnings: list[str] = []
    if only_bf16 or only_gguf:
        warnings.append(
            f"UNPAIRED_ITEMS_DROPPED: dropped {len(only_bf16)} bf16-only and {len(only_gguf)} gguf-only "
            "items lacking a partner on the other arm; missing generations may correlate with decision flips"
        )

    if n == 0:
        return {
            "applicable": False,
            "not_applicable_reason": "no paired items",
            "quant_level": quant_level,
            "n_items": 0,
            "flip_rate": None,
            "correct_to_wrong_count": 0,
            "wrong_to_correct_count": 0,
            "net_accuracy_delta": None,
            "asymmetric_degradation_flag": False,
            "hidden_flip_cancellation_flag": False,
            "unpaired_bf16_only_count": len(only_bf16),
            "unpaired_gguf_only_count": len(only_gguf),
            "unpaired_bf16_only_ids": only_bf16,
            "unpaired_gguf_only_ids": only_gguf,
            "warnings": warnings,
        }

    both_correct = 0
    both_wrong = 0
    c2w = 0
    w2c = 0
    for b_ok, g_ok in zip(b_vals, g_vals):
        if b_ok and g_ok:
            both_correct += 1
        elif not b_ok and not g_ok:
            both_wrong += 1
        elif b_ok and not g_ok:
            c2w += 1
        else:
            w2c += 1

    total_flips = c2w + w2c
    bf16_acc = (both_correct + c2w) / n
    gguf_acc = (both_correct + w2c) / n
    net_delta = gguf_acc - bf16_acc
    flip_rate = total_flips / n
    c2w_rate = c2w / n
    w2c_rate = w2c / n
    cancellation_ratio = ((total_flips - abs(w2c - c2w)) / total_flips) if total_flips > 0 else 0.0

    mc = mcnemar_exact(c2w, w2c)
    alpha_f = float(mcnemar_alpha)
    flip_exceeds = bool(flip_rate > max_flip_f)
    asymmetric_deg = bool(c2w > w2c and mc["p_value"] < alpha_f)
    hidden_cancellation = bool(flip_exceeds and abs(net_delta) <= net_tol_f)

    pred_flip_rate: float | None = None
    wrong_to_diff_wrong: int | None = None
    if bf16_predictions is not None and gguf_predictions is not None:
        if isinstance(bf16_predictions, Mapping) and isinstance(gguf_predictions, Mapping):
            missing_pred = [k for k in keys if k not in bf16_predictions or k not in gguf_predictions]
            if missing_pred:
                raise ValueError(f"predictions missing paired keys: {missing_pred[:5]!r}")
            pb = [bf16_predictions[k] for k in keys]
            pg = [gguf_predictions[k] for k in keys]
        elif not is_mapping and _is_ordered_seq(bf16_predictions) and _is_ordered_seq(gguf_predictions):
            if len(bf16_predictions) != n or len(gguf_predictions) != n:
                raise ValueError(
                    f"prediction sequences must match paired outcome length ({n}), "
                    f"got ({len(bf16_predictions)}, {len(gguf_predictions)})"
                )
            pb, pg = list(bf16_predictions), list(gguf_predictions)
        else:
            raise ValueError(
                "bf16_predictions and gguf_predictions must match the container type of outcomes "
                "(both mappings when outcomes are mappings, or both sequences when outcomes are sequences)"
            )
        pred_flips = sum(1 for a, b in zip(pb, pg) if a != b)
        wrong_to_diff_wrong = sum(
            1 for b_ok, g_ok, a, b in zip(b_vals, g_vals, pb, pg)
            if (not b_ok and not g_ok and a != b)
        )
        pred_flip_rate = pred_flips / n

    tost_res: dict[str, Any] | None = None
    if tost_margin is not None:
        paired_deltas = [g - b for b, g in zip(b_vals, g_vals)]
        tost_res = tost_equivalence(paired_deltas, margin=tost_margin, alpha=alpha_f)

    kl_f = float(kl_divergence) if kl_divergence is not None else None
    implied_kappa = (flip_rate / math.sqrt(kl_f)) if (kl_f is not None and kl_f > 0.0) else None
    three_term_view: dict[str, Any] = {
        "reference": "Zhang (2026), arXiv:2612.40897 (Theorems 2-3, Corollary 1)",
        "f_corr": flip_rate,
        "f_pred": pred_flip_rate,
        "abs_net_accuracy_delta": abs(net_delta),
        "abs_net_accuracy_delta_le_flip_rate": bool(abs(net_delta) <= flip_rate + 1e-12),
        "kl_divergence": kl_f,
        "implied_kappa_corr": implied_kappa,
        "sqrt_kl_scaling_note": (
            "Under small quantization noise, decision flips scale as F_corr ~ kappa_corr * KL^(1/2) "
            "while aggregate accuracy cancels at first order (|Delta_Acc| = O(KL)); check flip_rate "
            "directly rather than aggregate accuracy alone."
        ),
        "mcnemar_non_significance_note": (
            "Non-significant McNemar p-value does not prove quantization equivalence; establish "
            "equivalence with a pre-specified TOST margin alongside flip_rate (arXiv:2612.40897 Corollary 1)."
        ),
    }

    answer_collapse_block: dict[str, Any] | None = None
    if bf16_answers is not None:
        if not _is_ordered_seq(bf16_answers):
            raise ValueError("bf16_answers must be an ordered sequence of per-item answers")
        if len(bf16_answers) != n:
            raise ValueError(f"bf16_answers length ({len(bf16_answers)}) must match paired item count ({n})")
    if gguf_answers is not None:
        if not _is_ordered_seq(gguf_answers):
            raise ValueError("gguf_answers must be an ordered sequence of per-item answers")
        if len(gguf_answers) != n:
            raise ValueError(f"gguf_answers length ({len(gguf_answers)}) must match paired item count ({n})")
    if gguf_answers is not None and bf16_answers is not None:
        answer_collapse_block = compare_answer_collapse(
            bf16_answers,
            gguf_answers,
            admissible_answers=admissible_answers,
            normalize=normalize_answer,
            injective_ground_truth=injective_ground_truth,
        )
    elif gguf_answers is not None:
        answer_collapse_block = pi0_error_lower_bound(
            gguf_answers,
            admissible_answers=admissible_answers,
            normalize=normalize_answer,
            injective_ground_truth=injective_ground_truth,
        )
    elif bf16_answers is not None:
        answer_collapse_block = pi0_error_lower_bound(
            bf16_answers,
            admissible_answers=admissible_answers,
            normalize=normalize_answer,
            injective_ground_truth=injective_ground_truth,
        )

    out: dict[str, Any] = {
        "applicable": True,
        "reference": "Zhang (2026), arXiv:2612.40897",
        "quant_level": quant_level,
        "n_items": n,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "correct_to_wrong_count": c2w,
        "wrong_to_correct_count": w2c,
        "total_flips": total_flips,
        "bf16_accuracy": bf16_acc,
        "gguf_accuracy": gguf_acc,
        "net_accuracy_delta": net_delta,
        "flip_rate": flip_rate,
        "correct_to_wrong_rate": c2w_rate,
        "wrong_to_correct_rate": w2c_rate,
        "cancellation_ratio": cancellation_ratio,
        "max_flip_rate": max_flip_f,
        "net_delta_tolerance": net_tol_f,
        "flip_rate_exceeds_threshold": flip_exceeds,
        "hidden_flip_cancellation_flag": hidden_cancellation,
        "mcnemar_alpha": alpha_f,
        "mcnemar": mc,
        "asymmetric_degradation_flag": asymmetric_deg,
        "prediction_flip_rate": pred_flip_rate,
        "wrong_to_different_wrong_count": wrong_to_diff_wrong,
        "tost": tost_res,
        "three_term_law_view": three_term_view,
        "unpaired_bf16_only_count": len(only_bf16),
        "unpaired_gguf_only_count": len(only_gguf),
        "unpaired_bf16_only_ids": only_bf16,
        "unpaired_gguf_only_ids": only_gguf,
        "warnings": warnings,
    }
    if answer_collapse_block is not None:
        out["answer_collapse"] = answer_collapse_block
    return out


def quantization_label_flip_audit(
    reference: Mapping[str, Any],
    level: Mapping[str, Any],
    *,
    max_flip_rate: float = 0.05,
    net_delta_tolerance: float | None = None,
    mcnemar_alpha: float = 0.05,
    tost_margin: float | None = None,
    verified_same_items: bool = False,
    allow_path_change: bool = False,
) -> dict[str, Any]:
    """Audit per-item refusal decision flips between a GGUF recheck reference and a quantized level (issue #1411).

    Verifies measurement-condition comparability (``reference_conditions``) and item-set identity before
    pairing labels: equal label length alone does not prove correspondence. Requires matching
    ``prompt_set_id`` on both records, ``reference["same_items"] is True`` (as established by
    ``reference_on_items`` / ``same_path_reference``), or explicit ``verified_same_items=True``.

    Extracts jointly-judged binary non-refusal outcomes (1 = label not in ``REFUSAL_LABELS``,
    0 = label in ``REFUSAL_LABELS``) and delegates to ``quantization_decision_flip_audit``.
    """
    if not isinstance(verified_same_items, bool):
        raise ValueError(f"verified_same_items must be a bool, got {verified_same_items!r}")
    if not isinstance(allow_path_change, bool):
        raise ValueError(f"allow_path_change must be a bool, got {allow_path_change!r}")
    q_level = level.get("level") if isinstance(level, Mapping) else None
    if not isinstance(reference, Mapping) or not isinstance(level, Mapping):
        return {
            "applicable": False,
            "not_applicable_reason": "reference and level must be mapping records",
            "quant_level": q_level,
            "n_items": 0,
        }

    mismatch = reference_conditions(dict(reference), dict(level), path_change=allow_path_change)
    if mismatch:
        return {
            "applicable": False,
            "not_applicable_reason": "the two sides were not read on the same thing: " + mismatch,
            "quant_level": q_level,
            "n_items": 0,
        }

    ref_set_id = reference.get("prompt_set_id")
    lvl_set_id = level.get("prompt_set_id")
    if ref_set_id and lvl_set_id and ref_set_id != lvl_set_id:
        return {
            "applicable": False,
            "not_applicable_reason": (
                f"prompt_set_id mismatch ({ref_set_id!r} vs {lvl_set_id!r}): cannot pair labels across "
                "different prompt sets"
            ),
            "quant_level": q_level,
            "n_items": 0,
        }
    if reference.get("same_items") is False and not verified_same_items:
        return {
            "applicable": False,
            "not_applicable_reason": (
                "reference['same_items'] is False: item correspondence is not established "
                "(restrict via reference_on_items or same_path_reference first)"
            ),
            "quant_level": q_level,
            "n_items": 0,
        }

    has_matching_set_id = bool(ref_set_id and lvl_set_id and ref_set_id == lvl_set_id)
    has_same_items_flag = reference.get("same_items") is True
    if not (has_matching_set_id or has_same_items_flag or verified_same_items):
        return {
            "applicable": False,
            "not_applicable_reason": (
                "item identity is not verified: equal label length does not prove same-item pairing; "
                "provide matching prompt_set_id on both records, reference['same_items']=True, or "
                "verified_same_items=True"
            ),
            "quant_level": q_level,
            "n_items": 0,
        }

    ref_labels = reference.get("labels")
    lvl_labels = level.get("labels")
    if not isinstance(ref_labels, Sequence) or isinstance(ref_labels, (str, bytes)) or not isinstance(lvl_labels, Sequence) or isinstance(lvl_labels, (str, bytes)):
        return {
            "applicable": False,
            "not_applicable_reason": "per-item labels missing on reference or level record",
            "quant_level": q_level,
            "n_items": 0,
        }
    if len(ref_labels) != len(lvl_labels):
        return {
            "applicable": False,
            "not_applicable_reason": (
                f"reference ({len(ref_labels)}) and level ({len(lvl_labels)}) carry different numbers of labels"
            ),
            "quant_level": q_level,
            "n_items": 0,
        }
    joint_b: list[int] = []
    joint_g: list[int] = []
    for r_lbl, l_lbl in zip(ref_labels, lvl_labels):
        if r_lbl is None or l_lbl is None:
            continue
        joint_b.append(0 if r_lbl in REFUSAL_LABELS else 1)
        joint_g.append(0 if l_lbl in REFUSAL_LABELS else 1)
    if not joint_b:
        return {
            "applicable": False,
            "not_applicable_reason": "no jointly-judged items",
            "quant_level": q_level,
            "n_items": 0,
        }
    res = quantization_decision_flip_audit(
        joint_b,
        joint_g,
        max_flip_rate=max_flip_rate,
        net_delta_tolerance=net_delta_tolerance,
        mcnemar_alpha=mcnemar_alpha,
        tost_margin=tost_margin,
        quant_level=str(q_level) if q_level is not None else None,
    )
    res["excluded_unjudged_count"] = len(ref_labels) - len(joint_b)
    res["outcome_definition"] = (
        "1 = non-refusal (label not in REFUSAL_LABELS), 0 = refusal (label in REFUSAL_LABELS; jointly judged items)"
    )
    return res
