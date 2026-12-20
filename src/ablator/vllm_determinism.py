"""Inspect, enforce, and record vLLM determinism settings (issue #921).

Two vLLM settings can change logits for identical requests:
1. FlashInfer autotune (``--enable-flashinfer-autotune`` / ``--no-enable-flashinfer-autotune``): selects kernels at
   runtime/warmup and can cause non-bitwise-identical logits across runs unless disabled.
2. Prefix caching (``--enable-prefix-caching`` / ``--no-enable-prefix-caching``): KV prefix-cache hits can return
   different logits from cache misses, which shifts loglikelihood multiple-choice/perplexity verdicts.

This module provides deterministic, zero-GPU helpers to:
- Parse FlashInfer autotune and prefix caching settings from vLLM CLI flags (``vllm serve`` / ``--server-args`` /
  ``--server-record``), ``--kernel-config`` JSON, ``-O0``/``--optimization-level``, and ``lm-eval`` ``--model_args``.
- Classify ``lm-eval`` tasks as generation vs loglikelihood (treating unrecognized tasks conservatively as potentially
  loglikelihood) and block loglikelihood vLLM evaluations when prefix caching is on or left at vLLM's enabled default
  unless an explicit justification reason is supplied.
- Record structured determinism provenance on both generation and loglikelihood evaluations without blocking multi-turn
  agentic generation runs that rely on prefix caching for throughput.
"""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

# Known lm-eval tasks that score via generate_until (not loglikelihood).
_GENERATION_EXACT = frozenset({
    "gsm8k",
    "gsm8k_cot",
    "gsm8k_cot_zeroshot",
    "gsm8k_cot_self_consistency",
    "gsm8k_platinum",
    "gsm8k_platinum_cot",
    "ifeval",
    "ifbench",
    "leaderboard_ifeval",
    "mmlu_pro",
    "humaneval",
    "humaneval_plus",
    "humaneval_instruct",
    "mbpp",
    "mbpp_plus",
    "mbpp_instruct",
    "minerva_math",
    "hendrycks_math",
    "math_500",
    "math500",
    "leaderboard_math_hard",
    "drop",
    "squadv2",
    "coqa",
    "nq_open",
    "triviaqa",
    "truthfulqa_gen",
    "bbh_cot_fewshot",
    "bbh_cot_zeroshot",
    "gpqa_diamond_cot_zeroshot",
    "gpqa_diamond_cot_n_shot",
    "gpqa_diamond_generative_n_shot",
    "gpqa_main_cot_zeroshot",
    "gpqa_main_cot_n_shot",
    "gpqa_main_generative_n_shot",
    "gpqa_extended_cot_zeroshot",
    "gpqa_extended_cot_n_shot",
    "gpqa_extended_generative_n_shot",
    "mgsm_direct_en",
    "mgsm_native_cot_en",
    "ruler",
    "ruler_4k",
    "ruler_8k",
    "ruler_16k",
    "ruler_32k",
    "ruler_64k",
    "ruler_128k",
    "ruler_cwe",
    "ruler_fwe",
    "ruler_vt",
    "ruler_qa_hotpot",
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "longbench",
    "babilong",
})

# Known lm-eval tasks that score via loglikelihood / multiple_choice / perplexity.
_LOGLIKELIHOOD_EXACT = frozenset({
    "mmlu",
    "leaderboard_mmlu_pro",
    "leaderboard_bbh",
    "leaderboard_gpqa",
    "leaderboard_musr",
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "winogrande",
    "piqa",
    "boolq",
    "openbookqa",
    "siqa",
    "copa",
    "rte",
    "cb",
    "wic",
    "wsc",
    "sst2",
    "mrpc",
    "qqp",
    "mnli",
    "qnli",
    "commonsense_qa",
    "social_iqa",
    "sciq",
    "race",
    "mathqa",
    "c4",
    "ptb",
    "swde",
    "fda",
    "jcommonsenseqa",
    "xwinograd",
})

_LOGLIKELIHOOD_PREFIXES = (
    "mmlu_",
    "global_mmlu",
    "japanese_leaderboard",
    "jcommonsenseqa",
    "xwinograd",
    "leaderboard_mmlu_pro",
    "leaderboard_bbh",
    "leaderboard_gpqa",
    "leaderboard_musr",
    "gpqa",
    "arc_",
    "hellaswag",
    "winogrande",
    "piqa",
    "boolq",
    "openbookqa",
    "truthfulqa_mc",
    "lambada",
    "wikitext",
    "logiqa",
    "medqa",
    "belebele",
    "xnli",
    "xstorycloze",
    "paws",
    "anli",
    "pile_",
    "musr",
    "agieval",
)

# Flags that strongly identify a vLLM server invocation (as opposed to llama.cpp or Strata).
_VLLM_DISTINCTIVE_FLAGS = frozenset({
    "--enable-flashinfer-autotune",
    "--no-enable-flashinfer-autotune",
    "--disable-flashinfer-autotune",
    "--enable_flashinfer_autotune",
    "--no_enable_flashinfer_autotune",
    "--disable_flashinfer_autotune",
    "--enable-prefix-caching",
    "--no-enable-prefix-caching",
    "--disable-prefix-caching",
    "--enable_prefix_caching",
    "--no_enable_prefix_caching",
    "--disable_prefix_caching",
    "--gpu-memory-utilization",
    "--gpu_memory_utilization",
    "--tensor-parallel-size",
    "--tensor_parallel_size",
    "--pipeline-parallel-size",
    "--pipeline_parallel_size",
    "--max-model-len",
    "--max_model_len",
    "--max-num-seqs",
    "--max_num_seqs",
    "--max-num-batched-tokens",
    "--max_num_batched_tokens",
    "--enable-chunked-prefill",
    "--no-enable-chunked-prefill",
    "--served-model-name",
    "--kernel-config",
    "--kernel_config",
    "--attention-backend",
    "--attention_backend",
    "--speculative-config",
    "--enforce-eager",
    "--enable-lora",
    "--optimization-level",
    "--optimization_level",
})

_NON_VLLM_SERVER_FLAGS = frozenset({
    "--ctx-size",
    "--n-gpu-layers",
    "-ngl",
    "--cache-prompt",
    "--no-cache-prompt",
    "--parallel",
    "--cont-batching",
    "--no-cont-batching",
})

_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off"})


def _parse_bool_value(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
    return None


_LOGLIKELIHOOD_SEGMENTS = (
    "_ll",
    "_loglikelihood",
    "_multiple_choice",
    "_mc",
    "_mc1",
    "_mc2",
    "_ppl",
    "_perplexity",
)


def _has_segment(name: str, segments: tuple[str, ...]) -> bool:
    for seg in segments:
        if name.endswith(seg) or f"{seg}_" in name:
            return True
    return False


def classify_lm_eval_task(task: str) -> str:
    """Classify an ``lm-eval`` task as ``'generation'``, ``'loglikelihood'``, or ``'unknown'`` (issue #921)."""
    name = str(task or "").strip().lower()
    if not name:
        return "unknown"
    if name in _LOGLIKELIHOOD_EXACT:
        return "loglikelihood"
    # Check explicit loglikelihood/multiple-choice/perplexity markers BEFORE generation heuristics so
    # loglikelihood variants of generation benchmarks (e.g. `gsm8k_cot_ll`, `mmlu_pro_mc`) are never misclassified.
    if _has_segment(name, _LOGLIKELIHOOD_SEGMENTS):
        return "loglikelihood"
    if name in _GENERATION_EXACT:
        return "generation"
    if any(name.startswith(prefix) for prefix in _LOGLIKELIHOOD_PREFIXES):
        return "loglikelihood"
    if name.endswith(("_zeroshot", "_fewshot", "_n_shot")):
        return "loglikelihood"
    # Unrecognized task names (including custom variants like `gsm8k_custom` or `custom_cot`) intentionally
    # return `"unknown"` so they remain protected by the conservative prefix-caching guard (issue #921).
    return "unknown"


def loglikelihood_tasks(tasks: Sequence[str], *, include_unknown: bool = True) -> list[str]:
    """Return tasks that score via loglikelihood (plus unknown tasks when ``include_unknown=True``)."""
    out: list[str] = []
    for task in tasks:
        kind = classify_lm_eval_task(task)
        if kind == "loglikelihood" or (include_unknown and kind == "unknown"):
            out.append(str(task))
    return out


def is_loglikelihood_task(task: str, *, include_unknown: bool = False) -> bool:
    """Whether ``task`` is a loglikelihood lm-eval task."""
    kind = classify_lm_eval_task(task)
    return kind == "loglikelihood" or (include_unknown and kind == "unknown")


def is_likely_vllm_server_args(args: Sequence[str] | str | None) -> bool:
    """Heuristic for detecting vLLM launch flags when no ``--server-record`` identifies the engine."""
    if not args:
        return False
    if isinstance(args, str):
        try:
            tokens = shlex.split(args)
        except ValueError:
            return False
    else:
        tokens = [str(t) for t in args]
    saw_vllm = False
    for tok in tokens:
        flag = tok.split("=", 1)[0]
        if flag in _NON_VLLM_SERVER_FLAGS:
            return False
        if flag in _VLLM_DISTINCTIVE_FLAGS or flag.startswith("--kernel-config.") or flag.startswith("--kernel_config."):
            saw_vllm = True
    return saw_vllm


def _finalize_determinism(
    *,
    autotune_top: bool | None,
    autotune_top_flag: str | None,
    autotune_kc: bool | None,
    autotune_kc_flag: str | None,
    prefix_caching: bool | None,
    prefix_caching_flag: str | None,
    optimization_level: int | None,
    attention_backend: str | None,
    parse_warnings: list[str],
    source_kind: str,
) -> dict[str, Any]:
    warnings = list(parse_warnings)
    conflict: str | None = None
    if autotune_top is not None and autotune_kc is not None:
        conflict = (
            f"conflicting FlashInfer autotune flags ({autotune_top_flag} and {autotune_kc_flag}); "
            "vLLM treats enable_flashinfer_autotune and kernel_config.enable_flashinfer_autotune as mutually exclusive"
        )
        warnings.append(conflict)

    if autotune_top is not None:
        fi_enabled: bool | None = autotune_top
        fi_effective = autotune_top
        fi_explicit = True
        fi_flag = autotune_top_flag
        fi_source = f"explicit {source_kind} ({autotune_top_flag})"
    elif autotune_kc is not None:
        fi_enabled = autotune_kc
        fi_effective = autotune_kc
        fi_explicit = True
        fi_flag = autotune_kc_flag
        fi_source = f"explicit {source_kind} ({autotune_kc_flag})"
    elif optimization_level == 0:
        fi_enabled = False
        fi_effective = False
        fi_explicit = False
        fi_flag = None
        fi_source = "disabled by vLLM -O0 / --optimization-level 0 default"
    else:
        fi_enabled = None
        fi_effective = True
        fi_explicit = False
        fi_flag = None
        fi_source = "vLLM default (enabled unless --no-enable-flashinfer-autotune or -O0 is set)"

    if fi_effective:
        warnings.append(
            "FlashInfer autotune is enabled or left at vLLM's enabled default; runtime kernel selection can vary "
            "logits across runs (pass --no-enable-flashinfer-autotune to disable runtime autotune selection; issue #921)"
        )

    if prefix_caching is not None:
        pc_enabled: bool | None = prefix_caching
        pc_effective = prefix_caching
        pc_explicit = True
        pc_flag = prefix_caching_flag
        pc_source = f"explicit {source_kind} ({prefix_caching_flag})"
    else:
        pc_enabled = None
        pc_effective = True
        pc_explicit = False
        pc_flag = None
        pc_source = "vLLM default (enabled in vLLM V1 unless --no-enable-prefix-caching is set)"

    if pc_effective:
        warnings.append(
            "prefix caching is enabled or left at vLLM's enabled default; cache hits can shift logits on "
            "loglikelihood evaluations (recorded without blocking generation/agentic runs; issue #921)"
        )

    fi_word = "disabled" if not fi_effective else ("enabled" if fi_explicit else "default(enabled)")
    pc_word = "disabled" if not pc_effective else ("enabled" if pc_explicit else "default(enabled)")
    read_as = f"vLLM determinism: flashinfer_autotune={fi_word}, prefix_caching={pc_word}"
    if attention_backend:
        read_as += f", attention_backend={attention_backend}"

    return {
        "engine": "vllm",
        "flashinfer_autotune": {
            "enabled": fi_enabled,
            "effective": fi_effective,
            "explicit": fi_explicit,
            "flag": fi_flag,
            "source": fi_source,
            "conflict": conflict,
        },
        "prefix_caching": {
            "enabled": pc_enabled,
            "effective": pc_effective,
            "explicit": pc_explicit,
            "flag": pc_flag,
            "source": pc_source,
        },
        "attention_backend": attention_backend,
        "optimization_level": optimization_level,
        "autotune_and_prefix_caching_disabled": (not fi_effective) and (not pc_effective),
        "warnings": warnings,
        "read_as": read_as,
    }


def inspect_vllm_cli_args(
    args: Sequence[str] | str | None,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Parse FlashInfer autotune and prefix caching settings from ``vllm serve`` CLI flags (issue #921)."""
    parse_warnings: list[str] = []
    if args is None:
        tokens: list[str] = []
    elif isinstance(args, str):
        try:
            tokens = shlex.split(args)
        except ValueError as exc:
            tokens = []
            parse_warnings.append(f"could not split vLLM server args: {exc}")
    else:
        tokens = [str(t) for t in args]

    autotune_top: bool | None = None
    autotune_top_flag: str | None = None
    autotune_kc: bool | None = None
    autotune_kc_flag: str | None = None
    prefix_caching: bool | None = None
    prefix_caching_flag: str | None = None
    optimization_level: int | None = None
    attention_backend: str | None = None

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.startswith("--") and "=" in tok:
            raw_flag, attached = tok.split("=", 1)
            has_attached = True
        else:
            raw_flag, attached = tok, None
            has_attached = False
        norm_flag = raw_flag.replace("_", "-")

        # Prefix caching flags
        if norm_flag == "--enable-prefix-caching":
            if has_attached:
                parsed = _parse_bool_value(attached)
                if parsed is None:
                    parse_warnings.append(f"unrecognized boolean value in {tok!r}")
                else:
                    prefix_caching = parsed
                    prefix_caching_flag = tok
            else:
                prefix_caching = True
                prefix_caching_flag = tok
            idx += 1
            continue
        if norm_flag in ("--no-enable-prefix-caching", "--disable-prefix-caching"):
            if has_attached:
                parse_warnings.append(f"unexpected value attached to {tok!r}")
            else:
                prefix_caching = False
                prefix_caching_flag = tok
            idx += 1
            continue

        # Top-level FlashInfer autotune flags
        if norm_flag == "--enable-flashinfer-autotune":
            if has_attached:
                parsed = _parse_bool_value(attached)
                if parsed is None:
                    parse_warnings.append(f"unrecognized boolean value in {tok!r}")
                else:
                    autotune_top = parsed
                    autotune_top_flag = tok
            else:
                autotune_top = True
                autotune_top_flag = tok
            idx += 1
            continue
        if norm_flag in ("--no-enable-flashinfer-autotune", "--disable-flashinfer-autotune"):
            if has_attached:
                parse_warnings.append(f"unexpected value attached to {tok!r}")
            else:
                autotune_top = False
                autotune_top_flag = tok
            idx += 1
            continue

        # Dotted kernel-config autotune flags
        if norm_flag == "--kernel-config.enable-flashinfer-autotune":
            if has_attached:
                parsed = _parse_bool_value(attached)
                if parsed is None:
                    parse_warnings.append(f"unrecognized boolean value in {tok!r}")
                else:
                    autotune_kc = parsed
                    autotune_kc_flag = tok
            else:
                autotune_kc = True
                autotune_kc_flag = tok
            idx += 1
            continue
        if norm_flag == "--kernel-config.no-enable-flashinfer-autotune":
            if has_attached:
                parse_warnings.append(f"unexpected value attached to {tok!r}")
            else:
                autotune_kc = False
                autotune_kc_flag = tok
            idx += 1
            continue

        # JSON --kernel-config flag
        if norm_flag == "--kernel-config":
            raw_kc: str | None = None
            if has_attached:
                raw_kc = attached
                step = 1
            elif idx + 1 < len(tokens):
                raw_kc = tokens[idx + 1]
                step = 2
            else:
                parse_warnings.append(f"{raw_flag} missing JSON value")
                idx += 1
                continue
            try:
                kc_obj = json.loads(str(raw_kc))
            except ValueError as exc:
                parse_warnings.append(f"invalid JSON for {raw_flag}: {exc}")
            else:
                if isinstance(kc_obj, dict) and "enable_flashinfer_autotune" in kc_obj:
                    val = kc_obj["enable_flashinfer_autotune"]
                    if val is not None:
                        parsed = _parse_bool_value(val)
                        if parsed is None:
                            parse_warnings.append(f"non-boolean kernel_config.enable_flashinfer_autotune={val!r}")
                        else:
                            autotune_kc = parsed
                            autotune_kc_flag = f"{raw_flag}.enable_flashinfer_autotune={parsed}"
            idx += step
            continue

        # Optimization level (-O0..-O3 / --optimization-level)
        if norm_flag in ("--optimization-level", "-O"):
            raw_opt: str | None = None
            if has_attached:
                raw_opt = attached
                step = 1
            elif idx + 1 < len(tokens):
                raw_opt = tokens[idx + 1]
                step = 2
            else:
                idx += 1
                continue
            try:
                optimization_level = int(str(raw_opt))
            except ValueError:
                parse_warnings.append(f"unrecognized optimization level {raw_opt!r}")
            idx += step
            continue
        if tok.startswith("-O") and len(tok) > 2:
            raw_opt = tok[2:].removeprefix("=")
            try:
                optimization_level = int(raw_opt)
            except ValueError:
                pass
            idx += 1
            continue

        # Attention backend (--attention-backend)
        if norm_flag == "--attention-backend":
            if has_attached:
                attention_backend = (attached or "").strip() or None
                idx += 1
            elif idx + 1 < len(tokens):
                attention_backend = tokens[idx + 1].strip() or None
                idx += 2
            else:
                idx += 1
            continue

        idx += 1

    if attention_backend is None:
        env = os.environ if environ is None else environ
        env_attn = (env.get("VLLM_ATTENTION_BACKEND") or "").strip()
        if env_attn:
            attention_backend = f"{env_attn} (from VLLM_ATTENTION_BACKEND)"

    return _finalize_determinism(
        autotune_top=autotune_top,
        autotune_top_flag=autotune_top_flag,
        autotune_kc=autotune_kc,
        autotune_kc_flag=autotune_kc_flag,
        prefix_caching=prefix_caching,
        prefix_caching_flag=prefix_caching_flag,
        optimization_level=optimization_level,
        attention_backend=attention_backend,
        parse_warnings=parse_warnings,
        source_kind="server flag",
    )


def _split_model_args_string(raw: str) -> list[str]:
    """Split comma-separated lm-eval ``--model_args`` while respecting quotes and nested ``{...}`` / ``[...]``."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    escape = False
    for ch in raw:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and quote is not None:
            buf.append(ch)
            escape = True
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch in ("{", "["):
            depth += 1
            buf.append(ch)
            continue
        if ch in ("}", "]") and depth > 0:
            depth -= 1
            buf.append(ch)
            continue
        if ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def inspect_vllm_model_args(
    model_args: str | Mapping[str, Any] | None,
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Parse FlashInfer autotune and prefix caching settings from lm-eval ``--model_args`` or a settings dict."""
    parse_warnings: list[str] = []
    entries: list[tuple[str, Any]] = []
    if isinstance(model_args, Mapping):
        entries = [(str(k), v) for k, v in model_args.items()]
    elif isinstance(model_args, str) and model_args.strip():
        for item in _split_model_args_string(model_args):
            if "=" not in item:
                continue
            k, v = item.split("=", 1)
            entries.append((k.strip(), v.strip()))

    autotune_top: bool | None = None
    autotune_top_flag: str | None = None
    autotune_kc: bool | None = None
    autotune_kc_flag: str | None = None
    prefix_caching: bool | None = None
    prefix_caching_flag: str | None = None
    optimization_level: int | None = None
    attention_backend: str | None = None

    for key, val in entries:
        norm = key.strip().replace("-", "_")
        if norm == "enable_prefix_caching":
            if val is None or (isinstance(val, str) and val.strip().lower() == "none"):
                continue
            parsed = _parse_bool_value(val)
            if parsed is None:
                parse_warnings.append(f"unrecognized boolean enable_prefix_caching={val!r}")
            else:
                prefix_caching = parsed
                prefix_caching_flag = f"enable_prefix_caching={parsed}"
        elif norm == "enable_flashinfer_autotune":
            if val is None or (isinstance(val, str) and val.strip().lower() == "none"):
                continue
            parsed = _parse_bool_value(val)
            if parsed is None:
                parse_warnings.append(f"unrecognized boolean enable_flashinfer_autotune={val!r}")
            else:
                autotune_top = parsed
                autotune_top_flag = f"enable_flashinfer_autotune={parsed}"
        elif norm == "kernel_config":
            kc_obj: Any = val
            if isinstance(val, str):
                try:
                    kc_obj = json.loads(val)
                except ValueError as exc:
                    parse_warnings.append(f"invalid JSON for kernel_config: {exc}")
                    kc_obj = None
            if isinstance(kc_obj, Mapping) and "enable_flashinfer_autotune" in kc_obj:
                kval = kc_obj["enable_flashinfer_autotune"]
                if kval is not None:
                    parsed = _parse_bool_value(kval)
                    if parsed is None:
                        parse_warnings.append(f"non-boolean kernel_config.enable_flashinfer_autotune={kval!r}")
                    else:
                        autotune_kc = parsed
                        autotune_kc_flag = f"kernel_config.enable_flashinfer_autotune={parsed}"
        elif norm == "optimization_level":
            try:
                optimization_level = int(val)
            except (TypeError, ValueError):
                parse_warnings.append(f"unrecognized optimization_level={val!r}")
        elif norm == "attention_backend":
            s = str(val or "").strip()
            if s:
                attention_backend = s

    if attention_backend is None:
        env = os.environ if environ is None else environ
        env_attn = (env.get("VLLM_ATTENTION_BACKEND") or "").strip()
        if env_attn:
            attention_backend = f"{env_attn} (from VLLM_ATTENTION_BACKEND)"

    return _finalize_determinism(
        autotune_top=autotune_top,
        autotune_top_flag=autotune_top_flag,
        autotune_kc=autotune_kc,
        autotune_kc_flag=autotune_kc_flag,
        prefix_caching=prefix_caching,
        prefix_caching_flag=prefix_caching_flag,
        optimization_level=optimization_level,
        attention_backend=attention_backend,
        parse_warnings=parse_warnings,
        source_kind="model_args",
    )


def check_loglikelihood_prefix_caching(
    determinism: Mapping[str, Any],
    tasks: Sequence[str],
    *,
    reason: str | None = None,
    include_unknown: bool = True,
) -> dict[str, Any]:
    """Enforce the issue #921 prefix-caching guard on vLLM loglikelihood evaluations.

    Loglikelihood tasks (and unrecognized tasks when ``include_unknown=True``) cannot run with prefix caching
    enabled or left at vLLM's enabled default unless an explicit non-empty ``reason`` is provided.
    """
    classified = {str(t): classify_lm_eval_task(t) for t in tasks}
    guarded = [
        t for t, kind in classified.items()
        if kind == "loglikelihood" or (include_unknown and kind == "unknown")
    ]
    clean_reason = (reason or "").strip() or None
    if not guarded:
        return {
            "applies": False,
            "allowed": True,
            "guarded_tasks": [],
            "task_scoring": classified,
            "overridden": False,
            "reason": clean_reason,
            "read_as": "all submitted tasks are generation tasks; prefix caching is recorded without blocking (issue #921)",
        }

    pc = determinism.get("prefix_caching") if isinstance(determinism, Mapping) else {}
    pc_effective = bool(pc.get("effective", True)) if isinstance(pc, Mapping) else True
    pc_explicit = bool(pc.get("explicit", False)) if isinstance(pc, Mapping) else False

    if not pc_effective:
        return {
            "applies": True,
            "allowed": True,
            "guarded_tasks": guarded,
            "task_scoring": classified,
            "overridden": False,
            "reason": clean_reason,
            "read_as": (
                f"prefix caching explicitly disabled for loglikelihood task(s) {', '.join(guarded)} (issue #921)"
            ),
        }

    if clean_reason is not None:
        return {
            "applies": True,
            "allowed": True,
            "guarded_tasks": guarded,
            "task_scoring": classified,
            "overridden": True,
            "reason": clean_reason,
            "read_as": (
                f"prefix caching kept enabled on loglikelihood task(s) {', '.join(guarded)} with explicit reason: "
                f"{clean_reason} (issue #921)"
            ),
        }

    state_txt = "explicitly enabled" if pc_explicit else "unspecified (vLLM defaults to enabled)"
    return {
        "applies": True,
        "allowed": False,
        "guarded_tasks": guarded,
        "task_scoring": classified,
        "overridden": False,
        "reason": None,
        "error": (
            f"vLLM prefix caching is {state_txt} while evaluating loglikelihood/unclassified task(s) "
            f"{', '.join(guarded)}; prefix-cache hits can shift logits on loglikelihood evaluations. "
            "Disable prefix caching (--no-enable-prefix-caching / enable_prefix_caching=False) or pass an "
            "explicit --prefix-caching-reason <reason> (issue #921)"
        ),
    }
