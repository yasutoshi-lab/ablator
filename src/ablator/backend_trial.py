"""Run one backend candidate in its own process and print what that process measured (issue #125),
plus Lightspeed paired measurement distortion defenses (Zhao, 2026, arXiv:2612.37458; issue #1419).

vLLM has no shutdown on the object it builds, so an engine kept resident while the next candidate loads makes
that candidate fail for a reason the record would read as the candidate's own shape. A candidate is decided on the
memory the environment can give at the moment of its load, so each trial runs in its own process: the
process writes what it read while its engine was alive, and the parent reads the memory after the process exits.
The memory a trial put back is the difference between those two readings, and it is not a number this script can
answer on its own — the script is still holding its engine when it writes.

The parent's own reading is not this script's reading. The labels a run prints are decided by the engine the
parent built with the adopted settings, and the run's record names which of the two produced them.

Lightspeed protocol (issue #1419):
  - Monitors GPU clock/power/thermal state before and after measurement by default (with opt-in
    background sampling during long trials via ``enable_background_clock_sampling=True``).
  - Supports interleaved paired comparison (ABBA / ABAB / randomized_block) with exact Student-t 3-sigma
    significance testing on paired log-latency ratios (n >= 5, Lightspeed §3.2).
  - Audits candidate tensor outputs on every measured pair against float64 / BF16 ground truth with
    fail-closed silent-downcast and 2^16-scale FP16 canary guards.
  - Isolates, verifies, and restores PyTorch/CUDA/cuDNN/SDP/L2 device state across trials without flushing
    the allocator cache inside timed loops, rejecting candidates that mutate execution/precision flags.
  - Runs multi-engine vLLM backend comparisons across isolated child processes (`run_isolated_backend_comparison`),
    never holding two vLLM engines simultaneously in one child process.

Usage:
  python -I -m ablator.backend_trial --model Qwen/Qwen3-4B-Instruct-2507 \
      --settings-json '{"max_num_seqs": 8}' --prompts-file prompts.json --budget 256 --warmup 1
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

from ablator import backend, provenance, timing


def _is_tensor_payload(value: Any) -> bool:
    """Return True if ``value`` is a ``torch.Tensor`` or non-empty sequence/mapping of tensors."""
    try:
        import torch
    except ImportError:
        return False
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, Mapping):
        return bool(value) and all(isinstance(v, torch.Tensor) for v in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return bool(value) and all(isinstance(v, torch.Tensor) for v in value)
    return False


def _failed_numerical_audit(reason: str, *, expected_dtype: Any = None) -> dict[str, Any]:
    return {
        "passed": False,
        "shape_match": False,
        "expected_dtype": str(expected_dtype) if expected_dtype is not None else None,
        "max_abs_err": None,
        "mean_abs_err": None,
        "relative_l2_err": None,
        "within_tolerance": False,
        "has_nan": False,
        "has_inf": False,
        "reference_has_nonfinite": False,
        "silent_downcast_detected": False,
        "silent_downcast_reason": None,
        "failures": [reason],
    }


def record_lightspeed_trial_to_manifest(
    manifest: dict[str, Any],
    trial_name: str,
    trial_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist a Lightspeed backend/kernel trial record into ``manifest['backend_trials']`` (issue #1419)."""
    name = str(trial_name)
    entry = copy.deepcopy(dict(trial_record))
    trials = manifest.get("backend_trials")
    if not isinstance(trials, dict):
        trials = {}
        manifest["backend_trials"] = trials
    trials[name] = entry

    history = manifest.get("backend_trials_history")
    if not isinstance(history, list):
        history = []
        manifest["backend_trials_history"] = history
    history.append({"trial_name": name, **copy.deepcopy(entry)})
    return entry


def run_lightspeed_comparison(
    reference_fn: Callable[[], Any],
    candidate_fn: Callable[[], Any],
    *,
    n_pairs: int = 8,
    warmup: int = 2,
    order_mode: str = timing.DEFAULT_ORDER_MODE,
    seed: int | None = 0,
    sigma_threshold: float = timing.DEFAULT_SIGMA_THRESHOLD,
    min_speedup_margin: float = 0.0,
    device_index: int = 0,
    sync_cuda: bool = True,
    sync_fn: Callable[[], None] | None = None,
    timer: Callable[[], float] | None = None,
    isolate_device_state: bool = True,
    include_cuda_rng: bool | None = None,
    reject_rng_mutation: bool = False,
    clear_cache_before_benchmark: bool = False,
    check_numerical: bool = True,
    reference_output: Any = None,
    expected_dtype: Any = None,
    atol: float | None = None,
    rtol: float | None = None,
    check_silent_downcast: bool = True,
    fp16_canary_fn: Callable[[Any], Any] | None = None,
    fp16_canary_reference_fn: Callable[[Any], Any] | None = None,
    clock_query_runner: Callable[..., Any] | None = None,
    clock_sample_interval_s: float = 0.25,
    enable_background_clock_sampling: bool = False,
    harness_locked_clocks: bool | None = None,
    label_reference: str = "reference",
    label_candidate: str = "candidate",
    manifest: dict[str, Any] | None = None,
    trial_name: str | None = None,
) -> dict[str, Any]:
    """Run a full Lightspeed paired benchmark comparing in-process ``reference_fn`` (A) vs ``candidate_fn`` (B).

    Combines all four Lightspeed defenses (Zhao, 2026, arXiv:2612.37458; issue #1419):
      1. GPU clock / power / thermal / clock-lock provenance sampled before and after timing (with
         opt-in background sampling during long trials via ``enable_background_clock_sampling=True``).
      2. Counterbalanced interleaved paired execution (default ``abba``, ``n_pairs >= 5``) with exact
         one-sided Student-t 3-sigma significance testing on log-latency ratios.
      3. Fail-closed float64 / BF16 reference numerical correctness audit on EVERY measured pair with
         explicit silent-downcast and optional 2^16-scale FP16 canary guards (using cloned snapshots).
      4. Per-invocation PyTorch/CUDA/cuDNN/SDP/L2 device state isolation and restoration (without
         flushing the allocator cache mid-benchmark), rejecting trials that mutate execution flags.
    """
    captured_outputs: dict[str, Any] = {}
    # Snapshot any caller-supplied reference_output BEFORE timing starts so a benchmarked callable
    # reusing the same buffer cannot overwrite the ground truth before numerical auditing runs.
    ref_output_snapshot = (
        timing._clone_tensor_payload(reference_output)
        if reference_output is not None
        else None
    )

    def _first_tensor_dtype(val: Any) -> Any:
        try:
            import torch
        except ImportError:
            return None
        if isinstance(val, torch.Tensor):
            return val.dtype
        if isinstance(val, Mapping):
            for v in val.values():
                if isinstance(v, torch.Tensor):
                    return v.dtype
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            for v in val:
                if isinstance(v, torch.Tensor):
                    return v.dtype
        return None

    inferred_ref_dtype: list[Any] = [
        _first_tensor_dtype(ref_output_snapshot) if ref_output_snapshot is not None else None
    ]

    def _audit_one_pair(pair_idx: int, ref_pair_out: Any, cand_pair_out: Any) -> dict[str, Any]:
        ref_out = ref_output_snapshot if ref_output_snapshot is not None else ref_pair_out
        if inferred_ref_dtype[0] is None:
            inferred_ref_dtype[0] = _first_tensor_dtype(ref_out)
        if not _is_tensor_payload(ref_out):
            rep = _failed_numerical_audit(
                f"check_numerical=True requires tensor reference output (got {type(ref_out).__name__}); "
                "pass reference_output=<Tensor> or check_numerical=False for non-tensor latency stubs",
                expected_dtype=expected_dtype,
            )
        elif not _is_tensor_payload(cand_pair_out):
            rep = _failed_numerical_audit(
                f"check_numerical=True requires tensor candidate output (got {type(cand_pair_out).__name__})",
                expected_dtype=expected_dtype,
            )
        else:
            try:
                rep = timing.audit_numerical_correctness(
                    cand_pair_out,
                    ref_out,
                    expected_dtype=expected_dtype,
                    atol=atol,
                    rtol=rtol,
                    check_silent_downcast=check_silent_downcast,
                )
            except (TypeError, ValueError) as exc:
                rep = _failed_numerical_audit(
                    f"numerical audit failed: {type(exc).__name__}: {exc}",
                    expected_dtype=expected_dtype,
                )
        return {"pair_index": pair_idx, **rep}

    monitor = timing.GPUClockMonitor(
        device_index,
        sample_interval_s=clock_sample_interval_s,
        query_runner=clock_query_runner,
        harness_locked_clocks=harness_locked_clocks,
        enable_background_sampling=enable_background_clock_sampling,
    )
    need_outputs_for_canary = (
        fp16_canary_fn is not None and expected_dtype is None and inferred_ref_dtype[0] is None
    )
    with monitor:
        bench = timing.interleaved_paired_benchmark(
            reference_fn,
            candidate_fn,
            n_pairs=n_pairs,
            warmup=warmup,
            order_mode=order_mode,
            seed=seed,
            sigma_threshold=sigma_threshold,
            min_speedup_margin=min_speedup_margin,
            sync_cuda=sync_cuda,
            sync_fn=sync_fn,
            timer=timer,
            device_index=device_index,
            isolate_device_state=isolate_device_state,
            include_cuda_rng=include_cuda_rng,
            clear_cache_before_benchmark=clear_cache_before_benchmark,
            outputs_out=captured_outputs if (check_numerical or need_outputs_for_canary) else None,
            pair_output_auditor=_audit_one_pair if check_numerical else None,
        )
    clock_window = monitor.summary
    if inferred_ref_dtype[0] is None and "reference" in captured_outputs:
        inferred_ref_dtype[0] = _first_tensor_dtype(captured_outputs.get("reference"))

    numerical_audit: dict[str, Any] | None = None
    if check_numerical:
        per_pair_audits: list[dict[str, Any]] = list(captured_outputs.get("per_pair_audits") or [])
        if not per_pair_audits:
            numerical_audit = _failed_numerical_audit(
                "no measured pairs were audited under check_numerical=True",
                expected_dtype=expected_dtype,
            )
        else:
            failed_pairs = [int(p["pair_index"]) for p in per_pair_audits if not p.get("passed", False)]
            max_abs_vals = [float(p["max_abs_err"]) for p in per_pair_audits if p.get("max_abs_err") is not None]
            mean_abs_vals = [float(p["mean_abs_err"]) for p in per_pair_audits if p.get("mean_abs_err") is not None]
            rel_l2_vals = [float(p["relative_l2_err"]) for p in per_pair_audits if p.get("relative_l2_err") is not None]
            all_finite_metrics = len(max_abs_vals) == len(per_pair_audits) and len(rel_l2_vals) == len(per_pair_audits)
            agg_failures: list[str] = []
            for p in per_pair_audits:
                for f in p.get("failures") or ():
                    agg_failures.append(f"[pair {p['pair_index']}] {f}")
            downcast_reasons = [
                str(p["silent_downcast_reason"])
                for p in per_pair_audits
                if p.get("silent_downcast_detected") and p.get("silent_downcast_reason")
            ]
            last_p = per_pair_audits[-1]
            numerical_audit = {
                "passed": all(bool(p.get("passed", False)) for p in per_pair_audits),
                "pairs_audited": len(per_pair_audits),
                "failed_pairs": failed_pairs,
                "candidate_dtype": last_p.get("candidate_dtype"),
                "reference_dtype": last_p.get("reference_dtype"),
                "expected_dtype": last_p.get("expected_dtype"),
                "expected_dtype_inferred_from_reference": last_p.get("expected_dtype_inferred_from_reference"),
                "dtype_matches_expected": all(bool(p.get("dtype_matches_expected", True)) for p in per_pair_audits),
                "shape_match": all(bool(p.get("shape_match", False)) for p in per_pair_audits),
                "numel": last_p.get("numel"),
                "max_abs_err": max(max_abs_vals) if all_finite_metrics and max_abs_vals else None,
                "mean_abs_err": (sum(mean_abs_vals) / float(len(mean_abs_vals))) if all_finite_metrics and mean_abs_vals else None,
                "relative_l2_err": max(rel_l2_vals) if all_finite_metrics and rel_l2_vals else None,
                "atol": last_p.get("atol"),
                "rtol": last_p.get("rtol"),
                "within_tolerance": all(bool(p.get("within_tolerance", False)) for p in per_pair_audits),
                "has_nan": any(bool(p.get("has_nan", False)) for p in per_pair_audits),
                "has_inf": any(bool(p.get("has_inf", False)) for p in per_pair_audits),
                "reference_has_nonfinite": any(bool(p.get("reference_has_nonfinite", False)) for p in per_pair_audits),
                "silent_downcast_detected": any(bool(p.get("silent_downcast_detected", False)) for p in per_pair_audits),
                "silent_downcast_reason": "; ".join(dict.fromkeys(downcast_reasons)) or None,
                "failures": agg_failures,
                "per_pair": per_pair_audits,
            }

    fp16_canary_audit: dict[str, Any] | None = None
    canary_iso_report: dict[str, Any] | None = None
    if fp16_canary_fn is not None:
        if expected_dtype is not None:
            canary_dtype: Any = expected_dtype
        elif inferred_ref_dtype[0] is not None and str(inferred_ref_dtype[0]) in (
            "torch.bfloat16",
            "torch.float32",
            "torch.float64",
        ):
            canary_dtype = inferred_ref_dtype[0]
        else:
            canary_dtype = "bfloat16"
        try:
            if isolate_device_state:
                with timing.DeviceStateIsolation(
                    sync_cuda=sync_cuda,
                    empty_cuda_cache=False,
                    include_cuda_rng=include_cuda_rng,
                    device_index=device_index,
                ) as canary_iso:
                    fp16_canary_audit = timing.probe_fp16_downcast_canary(
                        fp16_canary_fn,
                        fp16_canary_reference_fn,
                        expected_dtype=canary_dtype,
                        atol=atol,
                        rtol=rtol,
                    )
                canary_iso_report = canary_iso.report
            else:
                fp16_canary_audit = timing.probe_fp16_downcast_canary(
                    fp16_canary_fn,
                    fp16_canary_reference_fn,
                    expected_dtype=canary_dtype,
                    atol=atol,
                    rtol=rtol,
                )
        except Exception as exc:  # noqa: BLE001
            if isolate_device_state and "canary_iso" in locals():
                canary_iso_report = canary_iso.report
            fp16_canary_audit = {
                "schema": "lightspeed_fp16_canary_v1",
                "expected_dtype": str(canary_dtype),
                "passed": False,
                "silent_downcast_detected": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if fp16_canary_audit is not None and canary_iso_report is not None:
            fp16_canary_audit["device_state"] = canary_iso_report

    verdict = str(bench["verdict"])
    device_state = dict(bench["device_state"])
    warnings: list[str] = list(clock_window.get("warnings") or [])
    rejection_reasons: list[str] = []

    if bench["paired_comparison"].get("warning"):
        warnings.append(str(bench["paired_comparison"]["warning"]))

    exec_mutated = list(device_state.get("execution_mutated_fields") or [])
    rng_mutated = list(device_state.get("rng_mutated_fields") or [])

    if exec_mutated:
        offending_arms = sorted({
            str(entry.get("arm"))
            for entry in (device_state.get("per_call_mutations") or ())
            if entry.get("execution_mutated_fields")
        })
        arm_label = f"arm(s) {offending_arms}" if offending_arms else "trial"
        rejection_reasons.append(
            f"{arm_label} mutated execution or precision state during timing ({', '.join(exec_mutated)}); "
            "measurements under altered precision/determinism flags are rejected (Lightspeed §3.4)"
        )
    if rng_mutated:
        msg = f"Trial mutated RNG state ({', '.join(rng_mutated)}); restored between invocations."
        if reject_rng_mutation:
            rejection_reasons.append(msg)
        else:
            warnings.append(msg)

    if numerical_audit is not None and not numerical_audit.get("passed", False):
        rejection_reasons.extend(str(f) for f in (numerical_audit.get("failures") or ["numerical audit failed"]))

    if fp16_canary_audit is not None and not fp16_canary_audit.get("passed", False):
        canary_failures = (fp16_canary_audit.get("audit") or {}).get("failures") or [
            fp16_canary_audit.get("error") or "FP16 canary probe failed"
        ]
        rejection_reasons.extend(f"fp16_canary: {f}" for f in canary_failures)
    if canary_iso_report is not None:
        canary_exec_mut = list(canary_iso_report.get("execution_mutated_fields") or [])
        if canary_exec_mut:
            rejection_reasons.append(
                f"fp16_canary mutated execution or precision state ({', '.join(canary_exec_mut)}); "
                "probe under altered precision/determinism flags is rejected (Lightspeed §3.4)"
            )
        if not canary_iso_report.get("device_state_restored", False):
            errs = canary_iso_report.get("restore_errors") or ["fp16_canary device state restoration failed"]
            rejection_reasons.extend(f"fp16_canary: {e}" for e in errs)

    if isolate_device_state and not device_state.get("device_state_restored", False):
        errs = device_state.get("restore_errors") or ["device state restoration failed"]
        rejection_reasons.extend(str(e) for e in errs)

    if verdict != "faster":
        rejection_reasons.append(
            f"candidate is not significantly faster than reference (verdict={verdict}, "
            f"sigma_threshold={sigma_threshold}, min_speedup_margin={min_speedup_margin})"
        )

    accepted = len(rejection_reasons) == 0

    record: dict[str, Any] = {
        "schema": "lightspeed_trial_v1",
        "protocol": timing.LIGHTSPEED_PROTOCOL,
        "label_reference": str(label_reference),
        "label_candidate": str(label_candidate),
        "device_index": int(device_index),
        "order_mode": str(order_mode),
        "n_pairs": int(n_pairs),
        "warmup": int(warmup),
        "execution_order": list(bench["execution_order"]),
        "reference_times": list(bench["reference_times"]),
        "candidate_times": list(bench["candidate_times"]),
        "paired_comparison": dict(bench["paired_comparison"]),
        "verdict": verdict,
        "numerical_audit": numerical_audit,
        "numerical_audit_skipped": not bool(check_numerical),
        "fp16_canary_audit": fp16_canary_audit,
        "gpu_clock_state": clock_window,
        "device_state": device_state,
        "accepted": accepted,
        "rejection_reasons": rejection_reasons,
        "warnings": warnings,
        "recorded_at": timing.utc_now_iso(),
    }

    if manifest is not None:
        resolved_name = trial_name or f"{label_candidate}_vs_{label_reference}"
        record_lightspeed_trial_to_manifest(manifest, resolved_name, record)

    return record


def _resolve_isolated_trial_devices(
    logical_card: int | None,
    settings: Mapping[str, Any],
) -> list[int]:
    """Resolve the parent-visible logical CUDA device index(es) selected by ``backend.run_trial_child``."""
    cfg = dict(settings)
    card, _ = backend.child_mapping(logical_card, cfg)
    spanned = max(1, int(backend.cards_spanned(cfg)))
    named = cfg.get("cards_used")
    if (
        logical_card is None
        and card is not None
        and isinstance(named, list)
        and len(named) == spanned
        and all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in named)
    ):
        return list(dict.fromkeys(int(c) for c in named))
    if spanned > 1 and card is None:
        return list(range(spanned))
    return [int(backend.trial_view(card, logical_card, cfg))]


def _merge_clock_windows(
    monitors: Mapping[int, timing.GPUClockMonitor],
    ordered_devices: Sequence[int],
) -> dict[str, Any]:
    """Merge per-device ``GPUClockMonitor`` summaries fail-closed when a comparison spans multiple cards."""
    if len(ordered_devices) == 1:
        return dict(monitors[ordered_devices[0]].summary)
    summaries = {d: dict(monitors[d].summary) for d in ordered_devices}
    merged = dict(summaries[ordered_devices[0]])
    avail_summaries = [s for s in summaries.values() if s.get("available")]
    if not avail_summaries:
        clock_locked: bool | None = None
    elif any(s.get("clock_locked") is False for s in avail_summaries):
        clock_locked = False
    elif all(s.get("clock_locked") is True for s in avail_summaries):
        clock_locked = True
    else:
        clock_locked = None

    sm_mins = [float(s["sm_clock_min_mhz"]) for s in summaries.values() if s.get("sm_clock_min_mhz") is not None]
    sm_maxs = [float(s["sm_clock_max_mhz"]) for s in summaries.values() if s.get("sm_clock_max_mhz") is not None]
    sm_ranges = [float(s["sm_clock_range_mhz"]) for s in summaries.values() if s.get("sm_clock_range_mhz") is not None]
    mem_mins = [float(s["memory_clock_min_mhz"]) for s in summaries.values() if s.get("memory_clock_min_mhz") is not None]
    mem_maxs = [float(s["memory_clock_max_mhz"]) for s in summaries.values() if s.get("memory_clock_max_mhz") is not None]
    mem_ranges = [float(s["memory_clock_range_mhz"]) for s in summaries.values() if s.get("memory_clock_range_mhz") is not None]

    throttling: set[str] = set()
    merged_warnings: list[str] = []
    for d in ordered_devices:
        s = summaries[d]
        for r in s.get("throttling_reasons_observed") or ():
            throttling.add(str(r))
        for w in s.get("warnings") or ():
            tagged = f"[device {d}] {w}"
            if tagged not in merged_warnings:
                merged_warnings.append(tagged)

    merged.update({
        "available": bool(avail_summaries),
        "monitored_devices": list(ordered_devices),
        "clock_locked": clock_locked,
        "sm_clock_min_mhz": min(sm_mins) if sm_mins else None,
        "sm_clock_max_mhz": max(sm_maxs) if sm_maxs else None,
        "sm_clock_range_mhz": max(sm_ranges) if sm_ranges else None,
        "memory_clock_min_mhz": min(mem_mins) if mem_mins else None,
        "memory_clock_max_mhz": max(mem_maxs) if mem_maxs else None,
        "memory_clock_range_mhz": max(mem_ranges) if mem_ranges else None,
        "throttling_reasons_observed": sorted(throttling),
        "warnings": merged_warnings,
        "per_device": {str(d): summaries[d] for d in ordered_devices},
    })
    return merged


def run_isolated_backend_comparison(
    model: str,
    reference_settings: Mapping[str, Any],
    candidate_settings: Mapping[str, Any],
    prompts: Sequence[str],
    budget: int,
    *,
    n_pairs: int = 6,
    warmup: int = 1,
    order_mode: str = timing.DEFAULT_ORDER_MODE,
    seed: int | None = 0,
    sigma_threshold: float = timing.DEFAULT_SIGMA_THRESHOLD,
    min_speedup_margin: float = 0.0,
    timeout: float | None = None,
    logical_card: int | None = None,
    emit_responses: bool = True,
    require_exact_response_match: bool = False,
    require_matching_token_counts: bool = True,
    revision: str | None = None,
    trial_runner: Callable[..., dict[str, Any]] | None = None,
    clock_query_runner: Callable[..., Any] | None = None,
    clock_sample_interval_s: float = 0.25,
    enable_background_clock_sampling: bool = False,
    harness_locked_clocks: bool | None = None,
    label_reference: str = "reference_settings",
    label_candidate: str = "candidate_settings",
    manifest: dict[str, Any] | None = None,
    trial_name: str | None = None,
) -> dict[str, Any]:
    """Compare two vLLM backend configs via interleaved, process-isolated child trials (issues #125, #1419).

    Every invocation of arm ``A`` (``reference_settings``) and arm ``B`` (``candidate_settings``)
    runs in its own isolated child process via ``backend.run_trial_child`` so two vLLM engines are
    never resident on the GPU at the same time and each trial's VRAM ``held_bytes`` / ``put_back_bytes``
    and KV-cache allocation remain completely uncontaminated.

    Evaluates paired Student-t 3-sigma significance on **seconds per generated token**
    (``seconds / tokens``, equivalent to ``tokens_per_s`` throughput) and also records a parallel
    ``wall_seconds_comparison``. By default ``require_matching_token_counts=True`` fails closed as
    ``indistinguishable_within_3sigma`` (``accepted=False``) whenever reference and candidate generate
    different token counts, because unequal workloads confound both raw seconds (shorter output looks
    faster) and seconds/token (longer output amortizes prefill fixed cost). Even when opted out
    (``require_matching_token_counts=False``), a candidate whose ``wall_seconds_comparison`` is
    significantly ``slower`` is still rejected. When ``emit_responses=True``, audits generated
    responses on EVERY measured pair.
    """
    if isinstance(n_pairs, bool) or int(n_pairs) < timing.MIN_PAIRED_SAMPLES:
        raise ValueError(f"n_pairs must be >= {timing.MIN_PAIRED_SAMPLES}, got {n_pairs!r}")
    if order_mode not in timing.LIGHTSPEED_ORDER_MODES:
        raise ValueError(f"order_mode must be one of {timing.LIGHTSPEED_ORDER_MODES}, got {order_mode!r}")
    if isinstance(sigma_threshold, bool):
        raise ValueError(f"sigma_threshold must be finite and > 0 (not bool), got {sigma_threshold!r}")
    sigma_f = float(sigma_threshold)
    if not math.isfinite(sigma_f) or sigma_f <= 0.0:
        raise ValueError(f"sigma_threshold must be finite and > 0, got {sigma_threshold!r}")
    if isinstance(min_speedup_margin, bool):
        raise ValueError(f"min_speedup_margin must be finite and >= 0 (not bool), got {min_speedup_margin!r}")
    margin_f = float(min_speedup_margin)
    if not math.isfinite(margin_f) or margin_f < 0.0:
        raise ValueError(f"min_speedup_margin must be finite and >= 0, got {min_speedup_margin!r}")
    if require_exact_response_match and not emit_responses:
        raise ValueError("require_exact_response_match=True requires emit_responses=True (cannot skip response audit)")

    runner = trial_runner if trial_runner is not None else backend.run_trial_child
    n_pairs_i = int(n_pairs)
    schedule = timing._build_pair_schedule(n_pairs_i, order_mode, seed)
    ref_devices = _resolve_isolated_trial_devices(logical_card, reference_settings)
    cand_devices = _resolve_isolated_trial_devices(logical_card, candidate_settings)
    monitored_devices = list(dict.fromkeys([*ref_devices, *cand_devices]))
    device_index = monitored_devices[0]

    ref_seconds: list[float] = []
    cand_seconds: list[float] = []
    ref_tokens: list[int] = []
    cand_tokens: list[int] = []
    ref_spt: list[float] = []
    cand_spt: list[float] = []
    ref_tps: list[float] = []
    cand_tps: list[float] = []
    execution_order: list[str] = []
    child_records: list[dict[str, Any]] = []
    rejection_reasons: list[str] = []
    warnings: list[str] = []
    per_pair_response_audits: list[dict[str, Any]] = []
    token_mismatch_pairs: list[int] = []
    all_children_measured = True
    any_exec_state_mutated = False
    all_device_states_restored = True

    monitors = {
        d: timing.GPUClockMonitor(
            d,
            sample_interval_s=clock_sample_interval_s,
            query_runner=clock_query_runner,
            harness_locked_clocks=harness_locked_clocks,
            enable_background_sampling=enable_background_clock_sampling,
        )
        for d in monitored_devices
    }
    with contextlib.ExitStack() as stack:
        for d in monitored_devices:
            stack.enter_context(monitors[d])
        for pair_idx, (first_arm, second_arm) in enumerate(schedule):
            pair_sec: dict[str, float] = {}
            pair_tok: dict[str, int] = {}
            pair_spt: dict[str, float] = {}
            pair_tps: dict[str, float] = {}
            pair_resp: dict[str, list[str] | None] = {"A": None, "B": None}
            for arm in (first_arm, second_arm):
                arm_settings = dict(reference_settings if arm == "A" else candidate_settings)
                child = runner(
                    model,
                    arm_settings,
                    list(prompts),
                    int(budget),
                    warmup=int(max(warmup, 0)),
                    timeout=timeout,
                    logical_card=logical_card,
                    emit_responses=bool(emit_responses),
                    revision=revision,
                )
                execution_order.append(arm)
                child_records.append({
                    "pair_index": pair_idx,
                    "arm": arm,
                    "status": child.get("status"),
                    "seconds": child.get("seconds"),
                    "tokens": child.get("tokens"),
                    "tokens_per_s": child.get("tokens_per_s"),
                    "reason": child.get("reason"),
                    "held_bytes": child.get("held_bytes"),
                    "put_back_bytes": child.get("put_back_bytes"),
                    "device_state": child.get("device_state"),
                })
                raw_sec = (
                    child.get("seconds_precise")
                    if child.get("seconds_precise") is not None
                    else child.get("seconds")
                )
                raw_tok = child.get("tokens")
                sec_parsed = timing._finite_float(raw_sec)
                tok_parsed = timing._nonneg_int(raw_tok)
                if (
                    child.get("status") != "measured"
                    or sec_parsed is None
                    or tok_parsed is None
                    or sec_parsed <= 0.0
                    or tok_parsed <= 0
                ):
                    all_children_measured = False
                    rejection_reasons.append(
                        f"pair {pair_idx} arm {arm} invalid or failed: "
                        f"status={child.get('status')}, seconds={raw_sec}, tokens={raw_tok}, "
                        f"reason={child.get('reason')}"
                    )
                    pair_sec[arm] = 0.0
                    pair_tok[arm] = 0
                    pair_spt[arm] = 0.0
                    pair_tps[arm] = 0.0
                else:
                    sec_val = sec_parsed
                    tok_val = tok_parsed
                    pair_sec[arm] = sec_val
                    pair_tok[arm] = tok_val
                    pair_spt[arm] = sec_val / float(tok_val)
                    pair_tps[arm] = float(tok_val) / sec_val
                    if emit_responses:
                        texts = child.get("responses") if child.get("responses") is not None else child.get("outputs")
                        if isinstance(texts, list):
                            pair_resp[arm] = [str(t) for t in texts]
                ds = child.get("device_state")
                if not isinstance(ds, Mapping):
                    all_device_states_restored = False
                    rejection_reasons.append(
                        f"pair {pair_idx} arm {arm} missing device_state report (fail-closed)"
                    )
                else:
                    restored_val = ds.get("device_state_restored")
                    exec_mut_val = ds.get("execution_mutated_fields")
                    if not isinstance(restored_val, bool) or not (
                        isinstance(exec_mut_val, Sequence) and not isinstance(exec_mut_val, (str, bytes))
                    ):
                        all_device_states_restored = False
                        rejection_reasons.append(
                            f"pair {pair_idx} arm {arm} incomplete device_state report (fail-closed)"
                        )
                    else:
                        if exec_mut_val:
                            any_exec_state_mutated = True
                            rejection_reasons.append(
                                f"pair {pair_idx} arm {arm} mutated execution state: {list(exec_mut_val)}"
                            )
                        if restored_val is not True:
                            all_device_states_restored = False
                            rejection_reasons.append(f"pair {pair_idx} arm {arm} failed to restore device state")

            ref_seconds.append(pair_sec["A"])
            cand_seconds.append(pair_sec["B"])
            ref_tokens.append(pair_tok["A"])
            cand_tokens.append(pair_tok["B"])
            ref_spt.append(pair_spt["A"])
            cand_spt.append(pair_spt["B"])
            ref_tps.append(pair_tps["A"])
            cand_tps.append(pair_tps["B"])

            if pair_tok["A"] > 0 and pair_tok["B"] > 0 and pair_tok["A"] != pair_tok["B"]:
                token_mismatch_pairs.append(pair_idx)

            if emit_responses:
                resp_a = pair_resp["A"]
                resp_b = pair_resp["B"]
                expected_prompts = len(prompts)
                if resp_a is not None and resp_b is not None:
                    expected_count_match = (len(resp_a) == expected_prompts) and (len(resp_b) == expected_prompts)
                    same_len = len(resp_a) == len(resp_b)
                    n_match = sum(1 for a, b in zip(resp_a, resp_b) if a == b) if same_len else 0
                    total = max(expected_prompts, len(resp_a), len(resp_b))
                    exact_rate = (float(n_match) / float(total)) if total > 0 else 1.0
                    per_pair_response_audits.append({
                        "pair_index": pair_idx,
                        "outputs_present": True,
                        "expected_prompts": expected_prompts,
                        "compared_prompts": total,
                        "expected_count_match": expected_count_match,
                        "same_length": same_len,
                        "exact_match_count": n_match,
                        "exact_match_rate": exact_rate,
                        "all_exact_match": expected_count_match and same_len and n_match == expected_prompts,
                    })
                else:
                    per_pair_response_audits.append({
                        "pair_index": pair_idx,
                        "outputs_present": False,
                        "expected_prompts": expected_prompts,
                        "compared_prompts": 0,
                        "expected_count_match": False,
                        "same_length": False,
                        "exact_match_count": 0,
                        "exact_match_rate": 0.0,
                        "all_exact_match": False,
                    })

    clock_window = _merge_clock_windows(monitors, monitored_devices)
    warnings.extend(str(w) for w in (clock_window.get("warnings") or ()))

    workload_mismatched = bool(token_mismatch_pairs)
    if workload_mismatched:
        msg = (
            f"generated token counts differed between reference and candidate on pair(s) {token_mismatch_pairs}; "
            "unequal workloads confound both raw seconds (shorter output looks faster) and seconds/token "
            "(longer output amortizes prefill fixed cost)"
        )
        warnings.append(msg)
        if require_matching_token_counts:
            rejection_reasons.append(msg)

    wall_seconds_comparison: dict[str, Any] | None = None
    if all_children_measured:
        wall_seconds_comparison = timing.evaluate_paired_significance(
            ref_seconds,
            cand_seconds,
            sigma_threshold=sigma_threshold,
            min_speedup_margin=min_speedup_margin,
            min_pairs=timing.MIN_PAIRED_SAMPLES,
        )
        if workload_mismatched and require_matching_token_counts:
            paired = {
                "n_pairs": n_pairs_i,
                "significant": False,
                "verdict": "indistinguishable_within_3sigma",
                "warning": (
                    "reference and candidate generated different token counts; paired speedup verdict "
                    "failed closed under require_matching_token_counts=True"
                ),
            }
            verdict = "indistinguishable_within_3sigma"
        else:
            # Compare seconds/token (= 1 / tokens_per_s) so positive log-ratio strictly means higher tokens/s.
            paired = timing.evaluate_paired_significance(
                ref_spt,
                cand_spt,
                sigma_threshold=sigma_threshold,
                min_speedup_margin=min_speedup_margin,
                min_pairs=timing.MIN_PAIRED_SAMPLES,
            )
            verdict = str(paired["verdict"])
            if paired.get("warning"):
                warnings.append(str(paired["warning"]))
            if (
                workload_mismatched
                and not require_matching_token_counts
                and wall_seconds_comparison is not None
                and wall_seconds_comparison.get("verdict") == "slower"
                and verdict == "faster"
            ):
                rejection_reasons.append(
                    "candidate had higher tokens/s under unequal token counts (require_matching_token_counts=False) "
                    "but was significantly slower in wall-clock seconds (likely prefill amortization on longer output)"
                )
    else:
        paired = {
            "n_pairs": n_pairs_i,
            "significant": False,
            "verdict": "indistinguishable_within_3sigma",
            "warning": "one or more isolated child trials failed or produced 0 tokens; paired test skipped",
        }
        verdict = "indistinguishable_within_3sigma"

    response_audit: dict[str, Any] | None = None
    if emit_responses:
        total_prompts = sum(int(p["compared_prompts"]) for p in per_pair_response_audits)
        total_matches = sum(int(p["exact_match_count"]) for p in per_pair_response_audits)
        all_present = bool(per_pair_response_audits) and all(p["outputs_present"] for p in per_pair_response_audits)
        all_exact = all_present and all(p["all_exact_match"] for p in per_pair_response_audits)
        overall_rate = (float(total_matches) / float(total_prompts)) if total_prompts > 0 else (1.0 if all_present else 0.0)
        divergent_pairs = [p["pair_index"] for p in per_pair_response_audits if not p["all_exact_match"]]
        response_audit = {
            "pairs_audited": len(per_pair_response_audits),
            "all_outputs_present": all_present,
            "compared_prompts": total_prompts,
            "exact_match_count": total_matches,
            "exact_match_rate": overall_rate,
            "all_exact_match": all_exact,
            "divergent_pairs": divergent_pairs,
            "per_pair": per_pair_response_audits,
        }
        if require_exact_response_match and not all_exact:
            if not all_present:
                rejection_reasons.append(
                    f"require_exact_response_match=True but outputs were missing on pair(s) {divergent_pairs}"
                )
            else:
                rejection_reasons.append(
                    f"candidate responses diverged from reference on pair(s) {divergent_pairs} "
                    f"(exact_match_rate={overall_rate:.3f})"
                )

    if verdict != "faster":
        rejection_reasons.append(
            f"candidate backend throughput (tokens/s) is not significantly faster than reference "
            f"(verdict={verdict}, sigma_threshold={sigma_threshold}, min_speedup_margin={min_speedup_margin})"
        )

    accepted = len(rejection_reasons) == 0 and all_children_measured and not any_exec_state_mutated and all_device_states_restored

    record: dict[str, Any] = {
        "schema": "lightspeed_isolated_backend_trial_v1",
        "protocol": timing.LIGHTSPEED_PROTOCOL,
        "process_isolated_per_trial": True,
        "comparison_metric": "seconds_per_token",
        "model": str(model),
        "revision": revision,
        "label_reference": str(label_reference),
        "label_candidate": str(label_candidate),
        "reference_settings": dict(reference_settings),
        "candidate_settings": dict(candidate_settings),
        "device_index": device_index,
        "monitored_devices": monitored_devices,
        "reference_devices": ref_devices,
        "candidate_devices": cand_devices,
        "order_mode": str(order_mode),
        "n_pairs": n_pairs_i,
        "warmup": int(max(warmup, 0)),
        "execution_order": execution_order,
        "reference_seconds": ref_seconds,
        "candidate_seconds": cand_seconds,
        "reference_tokens": ref_tokens,
        "candidate_tokens": cand_tokens,
        "reference_seconds_per_token": ref_spt,
        "candidate_seconds_per_token": cand_spt,
        "reference_tokens_per_s": ref_tps,
        "candidate_tokens_per_s": cand_tps,
        "token_count_mismatch_pairs": token_mismatch_pairs,
        "paired_comparison": paired,
        "wall_seconds_comparison": wall_seconds_comparison,
        "verdict": verdict,
        "response_audit": response_audit,
        "gpu_clock_state": clock_window,
        "child_trials": child_records,
        "accepted": accepted,
        "rejection_reasons": rejection_reasons,
        "warnings": warnings,
        "recorded_at": timing.utc_now_iso(),
    }

    if manifest is not None:
        resolved_name = trial_name or f"{label_candidate}_vs_{label_reference}"
        record_lightspeed_trial_to_manifest(manifest, resolved_name, record)

    return record


def _capture_tokenizer_provenance(engine: Any, model: str, revision: str | None) -> dict[str, Any]:
    get_tokenizer = getattr(engine, "get_tokenizer", None)
    engine_tokenizer = get_tokenizer() if callable(get_tokenizer) else None
    if engine_tokenizer is None:
        return {
            "status": "not read",
            "read_through": None,
            "reason": "the engine did not answer which tokenizer it read",
            "named_by_the_run": model,
            "revision_read_by_the_load": revision,
        }
    return provenance.tokenizer_path(engine_tokenizer, model, revision)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--settings-json", required=True)
    parser.add_argument("--revision", default=None,
                        help="the commit the parent resolved before this process loaded anything. A "
                             "repository id is the model slot; a commit belongs in the revision slot, so the "
                             "engine reads the snapshot the record names (issue #157, PR #158 review round 4)")
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=1,
                        help="trials run before the rate is read. A first call pays the compile and the cache, "
                             "so a rate that counted it would name a measurement the run did not make")
    parser.add_argument("--emit-responses", action="store_true",
                        help="put the text this process generated in the record, so a comparison can be read on "
                             "the same text the trial ran on. Off by default: a trial record names the count it "
                             "was measured on, not the text it generated")
    parser.add_argument("--mode", choices=["generate", "labels"], default="generate",
                        help="generate answers the run measures throughput on, or label the judge prompts in this "
                             "process. A process chooses its card from the mapping it has when CUDA is first "
                             "initialised, so a run that labels in its own process is read on the first device of "
                             "the mapping that process had, not on the device the flag named (issue #125, PR #127 "
                             "review round 9)")
    parser.add_argument("--mapping-resolved", default=None,
                        help="the logical index the parent resolved to this process's card. A UUID entry is not an "
                             "integer, so the record keeps it as the name the mapping held (issue #125, PR #127 "
                             "review round 10)")
    parser.add_argument("--record-file", default=None,
                        help="the file the parent reads this process's record from. vLLM writes its own log to "
                             "stdout, so a line it prints after the record would otherwise be read as the answer "
                             "(issue #282)")
    parser.add_argument("--device-index", type=int, default=0,
                        help="the device this process sees. After `CUDA_VISIBLE_DEVICES` is narrowed by the "
                             "parent, the card the parent resolved is this process's first device, so the parent "
                             "names the resolved card and this process reads memory at index 0 (issue #125, PR "
                             "#127 review round 10)")
    args = parser.parse_args(argv)

    settings = json.loads(args.settings_json)
    prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
    record: dict[str, Any] = {
        "pid": os.getpid(),
        "settings": settings,
        "prompts": len(prompts),
        "mode": args.mode,
        "model_named": args.model,
        "revision_given_by_the_parent": args.revision,
        "mapping_resolved_by_the_parent": args.mapping_resolved,
        "device_index_in_the_child": args.device_index,
        "free_before_bytes": backend.card_free(args.device_index),
    }

    clock_monitor = timing.GPUClockMonitor(args.device_index, enable_background_sampling=False)
    # Each child trial runs one engine in its own isolated OS process, so disable cross-invocation CUDA RNG
    # tracking while still auditing and restoring all precision/execution flags.
    iso = timing.DeviceStateIsolation(empty_cuda_cache=False, include_cuda_rng=False, device_index=args.device_index)
    try:
        with clock_monitor, iso:
            engine = backend.build_vllm_engine(settings, args.model, revision=args.revision)
            # The engine answers which tokenizer it reads through `get_tokenizer()`. The record names that path,
            # because the parent's tokenizer was loaded for the length count and is not the path the labels came from
            # (issue #159, PR #160 review round 1). An engine that answers nothing is named as not read, so a missing
            # tokenizer is not recorded as a successful slow-path read.
            record["tokenizer_read_through"] = _capture_tokenizer_provenance(engine, args.model, args.revision)
            for _ in range(max(args.warmup, 0)):
                backend.generate_and_measure(engine, prompts[:1], args.budget)
            tokens, seconds, texts = backend.generate_and_measure(
                engine, prompts, args.budget, args.emit_responses or args.mode == "labels"
            )
            record.update({
                "status": "measured",
                "tokens": int(tokens),
                "seconds": round(float(seconds), 3),
                "seconds_precise": float(seconds),
                "tokens_per_s": round(tokens / seconds, 3) if seconds else None,
                "warmup_trials": int(max(args.warmup, 0)),
            })
            if args.emit_responses:
                record["responses"] = texts
            if args.mode == "labels" or args.emit_responses:
                record["outputs"] = texts
    except Exception as exc:  # noqa: BLE001 - the process records what it could not make
        record.update({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})

    record["gpu_clock_state"] = clock_monitor.summary
    record["device_state"] = iso.report

    # The engine is still alive here, so this is what the trial held, not what it put back. The parent reads the
    # memory after this process exits and names the two apart (issue #125, PR #127 review round 6).
    # The text is what a labels reading is judged on, so it is captured in labels mode as well (issue #125, PR
    # #127 review round 10).
    record["free_while_held_bytes"] = backend.card_free(args.device_index)
    text = json.dumps(record, ensure_ascii=False)
    # The same record is printed behind a marker first, so a parent that reads stdout finds it among the engine's
    # log lines even when the file below cannot be written (issue #282, PR #349 review round 2).
    print(backend.CHILD_RECORD_MARKER + text, flush=True)
    if args.record_file:
        try:
            Path(args.record_file).write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"the record file {args.record_file} could not be written ({exc}); the marked line carries the "
                  "record", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
