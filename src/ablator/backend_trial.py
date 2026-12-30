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
  - Captures GPU clock/power/thermal state and lock provenance before and after measurement.
  - Supports interleaved paired comparison (ABAB / ABBA / randomized_block) with 3-sigma significance testing.
  - Audits candidate tensor outputs against float64 / BF16 ground truth with explicit silent-downcast guard.
  - Isolates and restores PyTorch/CUDA device state (RNG, TF32, FP16/BF16 reduction, cuDNN flags) across trials.

Usage:
  python -I -m ablator.backend_trial --model Qwen/Qwen3-4B-Instruct-2507 \
      --settings-json '{"max_num_seqs": 8}' --prompts-file prompts.json --budget 256 --warmup 1
"""

from __future__ import annotations

import argparse
import json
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


def record_lightspeed_trial_to_manifest(
    manifest: dict[str, Any],
    trial_name: str,
    trial_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Persist a Lightspeed backend/kernel trial record into ``manifest['backend_trials']`` (issue #1419)."""
    name = str(trial_name)
    entry = dict(trial_record)
    trials = manifest.get("backend_trials")
    if not isinstance(trials, dict):
        trials = {}
        manifest["backend_trials"] = trials
    trials[name] = entry

    history = manifest.get("backend_trials_history")
    if not isinstance(history, list):
        history = []
        manifest["backend_trials_history"] = history
    history.append({"trial_name": name, **entry})
    return entry


def run_lightspeed_comparison(
    reference_fn: Callable[[], Any],
    candidate_fn: Callable[[], Any],
    *,
    n_pairs: int = 10,
    warmup: int = 2,
    order_mode: str = "abab",
    seed: int | None = 0,
    sigma_threshold: float = timing.DEFAULT_SIGMA_THRESHOLD,
    device_index: int = 0,
    sync_cuda: bool = True,
    sync_fn: Callable[[], None] | None = None,
    timer: Callable[[], float] | None = None,
    isolate_device_state: bool = True,
    include_cuda_rng: bool | None = None,
    check_numerical: bool = True,
    reference_output: Any = None,
    expected_dtype: Any = None,
    atol: float | None = None,
    rtol: float | None = None,
    check_silent_downcast: bool = True,
    clock_query_runner: Callable[..., Any] | None = None,
    label_reference: str = "reference",
    label_candidate: str = "candidate",
    manifest: dict[str, Any] | None = None,
    trial_name: str | None = None,
) -> dict[str, Any]:
    """Run a full Lightspeed paired benchmark comparing ``reference_fn`` (A) vs ``candidate_fn`` (B).

    Combines all four Lightspeed defenses (Zhao, 2026, arXiv:2612.37458; issue #1419):
      1. GPU clock / power / thermal / clock-lock state provenance before and after measurement.
      2. Interleaved ``ABAB`` / ``ABBA`` / ``randomized_block`` paired execution with 3-sigma verdict.
      3. Float64 / BF16 reference numerical correctness audit with explicit silent-downcast guard.
      4. Per-invocation PyTorch/CUDA device state isolation, mutation detection, and restoration.
    """
    clock_before = timing.capture_gpu_clock_state(device_index, query_runner=clock_query_runner)

    captured_outputs: dict[str, Any] = {}
    bench = timing.interleaved_paired_benchmark(
        reference_fn,
        candidate_fn,
        n_pairs=n_pairs,
        warmup=warmup,
        order_mode=order_mode,
        seed=seed,
        sigma_threshold=sigma_threshold,
        sync_cuda=sync_cuda,
        sync_fn=sync_fn,
        timer=timer,
        isolate_device_state=isolate_device_state,
        include_cuda_rng=include_cuda_rng,
        outputs_out=captured_outputs if check_numerical else None,
    )

    clock_after = timing.capture_gpu_clock_state(device_index, query_runner=clock_query_runner)
    clock_window = timing.summarize_clock_state_window(clock_before, clock_after)

    numerical_audit: dict[str, Any] | None = None
    if check_numerical:
        cand_out = captured_outputs.get("candidate")
        ref_out = reference_output if reference_output is not None else captured_outputs.get("reference")
        if reference_output is not None:
            if not _is_tensor_payload(cand_out):
                numerical_audit = {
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
                    "failures": ["candidate did not return tensor output matching reference_output"],
                }
            else:
                numerical_audit = timing.audit_numerical_correctness(
                    cand_out,
                    ref_out,
                    expected_dtype=expected_dtype,
                    atol=atol,
                    rtol=rtol,
                    check_silent_downcast=check_silent_downcast,
                )
        elif _is_tensor_payload(ref_out) and not _is_tensor_payload(cand_out):
            numerical_audit = {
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
                "failures": ["candidate did not return tensor output matching reference tensor output"],
            }
        elif _is_tensor_payload(cand_out) and _is_tensor_payload(ref_out):
            numerical_audit = timing.audit_numerical_correctness(
                cand_out,
                ref_out,
                expected_dtype=expected_dtype,
                atol=atol,
                rtol=rtol,
                check_silent_downcast=check_silent_downcast,
            )

    verdict = str(bench["verdict"])
    device_state = dict(bench["device_state"])
    warnings: list[str] = list(clock_window.get("warnings") or [])
    rejection_reasons: list[str] = []

    mutated = device_state.get("mutated_fields") or []
    if mutated:
        warnings.append(
            f"Trial mutated PyTorch/CUDA device state ({', '.join(mutated)}); "
            f"device_state_restored={device_state.get('device_state_restored')}."
        )

    if numerical_audit is not None and not numerical_audit.get("passed", False):
        rejection_reasons.extend(str(f) for f in (numerical_audit.get("failures") or ["numerical audit failed"]))

    if isolate_device_state and not device_state.get("device_state_restored", False):
        errs = device_state.get("restore_errors") or ["device state restoration failed"]
        rejection_reasons.extend(str(e) for e in errs)

    if verdict != "faster":
        rejection_reasons.append(
            f"candidate is not significantly faster than reference (verdict={verdict}, "
            f"sigma_threshold={sigma_threshold})"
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
    parser.add_argument("--reference-settings-json", default=None,
                        help="optional reference engine settings JSON to run an interleaved Lightspeed paired "
                             "comparison (ABAB / ABBA / randomized_block) with 3-sigma verdict against "
                             "--settings-json (issue #1419)")
    parser.add_argument("--paired-repeats", type=int, default=4,
                        help="number of interleaved (reference, candidate) pairs when --reference-settings-json "
                             "is specified (must be >= 2; issue #1419)")
    parser.add_argument("--order-mode", choices=list(timing.LIGHTSPEED_ORDER_MODES), default="abab",
                        help="interleaved paired ordering mode when --reference-settings-json is specified "
                             "(issue #1419)")
    parser.add_argument("--sigma-threshold", type=float, default=timing.DEFAULT_SIGMA_THRESHOLD,
                        help="paired significance threshold in standard errors (default 3.0; issue #1419)")
    args = parser.parse_args(argv)

    settings = json.loads(args.settings_json)
    prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
    clock_before = timing.capture_gpu_clock_state(args.device_index)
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

    iso = timing.DeviceStateIsolation()
    try:
        with iso:
            engine = backend.build_vllm_engine(settings, args.model, revision=args.revision)
            # The engine answers which tokenizer it reads through `get_tokenizer()`. The record names that path,
            # because the parent's tokenizer was loaded for the length count and is not the path the labels came from
            # (issue #159, PR #160 review round 1). An engine that answers nothing is named as not read, so a missing
            # tokenizer is not recorded as a successful slow-path read.
            record["tokenizer_read_through"] = _capture_tokenizer_provenance(engine, args.model, args.revision)

            if args.reference_settings_json is not None:
                ref_settings = json.loads(args.reference_settings_json)
                ref_engine = backend.build_vllm_engine(ref_settings, args.model, revision=args.revision)
                need_texts = bool(args.emit_responses or args.mode == "labels")
                last_cand: dict[str, Any] = {"tokens": 0, "seconds": 0.0, "texts": []}

                def _measure_ref():
                    backend.generate_and_measure(ref_engine, prompts, args.budget, need_texts)

                def _measure_cand():
                    toks, secs, txts = backend.generate_and_measure(engine, prompts, args.budget, need_texts)
                    last_cand["tokens"] = int(toks)
                    last_cand["seconds"] = float(secs)
                    last_cand["texts"] = txts

                comparison = run_lightspeed_comparison(
                    _measure_ref,
                    _measure_cand,
                    n_pairs=args.paired_repeats,
                    warmup=max(args.warmup, 0),
                    order_mode=args.order_mode,
                    sigma_threshold=args.sigma_threshold,
                    device_index=args.device_index,
                    check_numerical=False,
                    label_reference="reference_settings",
                    label_candidate="candidate_settings",
                )
                tokens = int(last_cand["tokens"])
                seconds = float(last_cand["seconds"])
                texts = last_cand["texts"]
                record.update({
                    "status": "measured",
                    "tokens": tokens,
                    "seconds": round(seconds, 3),
                    "tokens_per_s": round(tokens / seconds, 3) if seconds else None,
                    "warmup_trials": int(max(args.warmup, 0)),
                    "reference_settings": ref_settings,
                    "lightspeed_comparison": comparison,
                })
            else:
                for _ in range(max(args.warmup, 0)):
                    backend.generate_and_measure(engine, prompts[:1], args.budget)
                tokens, seconds, texts = backend.generate_and_measure(
                    engine, prompts, args.budget, args.emit_responses or args.mode == "labels"
                )
                record.update({
                    "status": "measured",
                    "tokens": int(tokens),
                    "seconds": round(float(seconds), 3),
                    "tokens_per_s": round(tokens / seconds, 3) if seconds else None,
                    "warmup_trials": int(max(args.warmup, 0)),
                })

            if args.emit_responses:
                record["responses"] = texts
            if args.mode == "labels" or args.emit_responses:
                record["outputs"] = texts
    except Exception as exc:  # noqa: BLE001 - the process records what it could not make
        record.update({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})

    clock_after = timing.capture_gpu_clock_state(args.device_index)
    record["gpu_clock_state"] = timing.summarize_clock_state_window(clock_before, clock_after)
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
