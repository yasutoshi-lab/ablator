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

import hashlib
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
    "--speculative_config",
    "-sc",
    "--spec-method",
    "--spec_method",
    "--spec-model",
    "--spec_model",
    "--spec-tokens",
    "--spec_tokens",
    "--speculative-model",
    "--speculative_model",
    "--num-speculative-tokens",
    "--num_speculative_tokens",
    "--enforce-eager",
    "--enable-lora",
    "--optimization-level",
    "--optimization_level",
    "--kv-cache-dtype",
    "--kv_cache_dtype",
    "--enable-prompt-tokens-details",
    "--enable_prompt_tokens_details",
    "--no-enable-prompt-tokens-details",
    "--no_enable_prompt_tokens_details",
    "--max-logprobs",
    "--max_logprobs",
})

# Issue #1403 deterministic audit preset & hardware-empirically established thresholds:
# - BF16 KV cache: vLLM CacheDType accepts "bfloat16" (not "bf16"); fp8_per_token_head returns 60/60 NaN after /health
#   and fp16 flips argmax at 68K context
# - top_logprobs=200 (--max-logprobs 200 or -1) avoids vLLM's empty logprob_token_ids bug
# - QSA visible length >= 2,052 (513 candidates) breaks native GPU determinism on Qwen4 (arXiv:2612.28716)
# - Hybrid APC default page granularity is 2,112 tokens (TwinCore §6.3; Kimi K3 §5 recommends 64-token hash unit)
AUDIT_KV_CACHE_DTYPE = "bfloat16"
AUDIT_ALLOWED_KV_DTYPES = frozenset({"bfloat16"})
AUDIT_DEFAULT_MAX_LOGPROBS = 200
AUDIT_DEFAULT_TOP_LOGPROBS = 200
QSA_NONDETERMINISTIC_VISIBLE_LENGTH = 2052
HYBRID_DEFAULT_APC_PAGE_SIZE = 2112
RECOMMENDED_HYBRID_PREFIX_MATCH_UNIT = 64
VALID_AUDIT_STAGES = ("extract", "edit", "eval", "serve")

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
        norm_flag = flag.replace("_", "-") if flag.startswith("--") else flag
        if (
            flag in _VLLM_DISTINCTIVE_FLAGS
            or norm_flag in _VLLM_DISTINCTIVE_FLAGS
            or norm_flag.startswith(("--kernel-config.", "--speculative-config."))
            or flag.startswith("-sc.")
        ):
            saw_vllm = True
    return saw_vllm


def _speculative_value_active(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    s = str(value).strip()
    return bool(s) and s.lower() not in ("none", "null", "false", "0")


def _speculative_config_active(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, bool):
        return value
    s = str(value).strip()
    if not s or s.lower() in ("none", "null", "false", "0"):
        return False
    try:
        parsed = json.loads(s)
    except ValueError:
        return True
    if parsed is None or parsed is False:
        return False
    if isinstance(parsed, Mapping):
        return bool(parsed)
    return True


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
    kv_cache_dtype: str | None = None,
    kv_cache_dtype_flag: str | None = None,
    prompt_tokens_details: bool | None = None,
    prompt_tokens_details_flag: str | None = None,
    max_logprobs: int | None = None,
    chunked_prefill: bool | None = None,
    max_num_batched_tokens: int | None = None,
    block_size: int | None = None,
    mamba_block_size: int | None = None,
    prefix_match_unit: int | None = None,
    seed: int | None = None,
    seed_invalid: str | None = None,
    speculative_flags: Sequence[str] = (),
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

    kv_norm = kv_cache_dtype.strip().lower() if isinstance(kv_cache_dtype, str) and kv_cache_dtype.strip() else None
    kv_is_bf16 = kv_norm in AUDIT_ALLOWED_KV_DTYPES if kv_norm is not None else False
    if kv_norm is not None and not kv_is_bf16 and kv_norm != "auto":
        warnings.append(
            f"kv_cache_dtype={kv_cache_dtype!r} is non-BF16: FP8 KV caches can return NaN after /health and FP16 KV "
            "degrades long-context logits vs BF16; use --kv-cache-dtype=bfloat16 for deterministic audits (issue #1403)"
        )

    ptd_effective = bool(prompt_tokens_details) if prompt_tokens_details is not None else False
    fi_word = "disabled" if not fi_effective else ("enabled" if fi_explicit else "default(enabled)")
    pc_word = "disabled" if not pc_effective else ("enabled" if pc_explicit else "default(enabled)")
    read_as = f"vLLM determinism: flashinfer_autotune={fi_word}, prefix_caching={pc_word}"
    if kv_norm is not None:
        read_as += f", kv_cache_dtype={kv_norm}"
    if prompt_tokens_details is not None:
        read_as += f", prompt_tokens_details={'enabled' if ptd_effective else 'disabled'}"
    if attention_backend:
        read_as += f", attention_backend={attention_backend}"

    spec_flags_list = list(speculative_flags)
    spec_enabled = bool(spec_flags_list)
    # Offline lm-eval (`model_args` -> lm_eval's VLLM wrapper) defaults `seed=1234` instead of 0, so require explicit
    # `seed=0` for model_args; `vllm serve` CLI flags default to seed=0 when omitted.
    seed_explicit_required = source_kind == "model_args"
    seed_ok = (seed_invalid is None) and ((seed == 0) if seed_explicit_required else (seed is None or seed == 0))

    # Offline lm-eval (`model_args` -> vLLM `LLM(...)`) does not expose `--enable-prompt-tokens-details` (server-only),
    # so only server-flag paths require prompt_tokens_details for audit_preset_compliant.
    ptd_required_here = source_kind != "model_args"
    audit_preset_compliant = (
        (not fi_effective)
        and (conflict is None)
        and (not pc_effective)
        and kv_is_bf16
        and (ptd_effective if ptd_required_here else True)
        and seed_ok
        and (not spec_enabled)
    )

    return {
        "engine": "vllm",
        "source_kind": source_kind,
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
        "kv_cache_dtype": {
            "value": kv_norm,
            "explicit": kv_norm is not None,
            "is_bf16": kv_is_bf16,
            "flag": kv_cache_dtype_flag,
            "source": (
                f"explicit {source_kind} ({kv_cache_dtype_flag})"
                if kv_norm is not None
                else "unspecified (vLLM auto default; set --kv-cache-dtype=bfloat16 for strict audits)"
            ),
        },
        "prompt_tokens_details": {
            "enabled": prompt_tokens_details,
            "effective": ptd_effective,
            "explicit": prompt_tokens_details is not None,
            "flag": prompt_tokens_details_flag,
            "source": (
                f"explicit {source_kind} ({prompt_tokens_details_flag})"
                if prompt_tokens_details is not None
                else "vLLM default (disabled unless --enable-prompt-tokens-details is set)"
            ),
        },
        "max_logprobs": max_logprobs,
        "seed": seed,
        "seed_invalid": seed_invalid,
        "speculative_decoding": {
            "enabled": spec_enabled,
            "flags": spec_flags_list,
        },
        "chunked_prefill": {
            "enabled": chunked_prefill,
            "explicit": chunked_prefill is not None,
            "max_num_batched_tokens": max_num_batched_tokens,
        },
        "block_size": block_size,
        "mamba_block_size": mamba_block_size,
        "prefix_match_unit": prefix_match_unit,
        "attention_backend": attention_backend,
        "optimization_level": optimization_level,
        "autotune_and_prefix_caching_disabled": (not fi_effective) and (not pc_effective),
        "audit_preset_compliant": audit_preset_compliant,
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
    kv_cache_dtype: str | None = None
    kv_cache_dtype_flag: str | None = None
    prompt_tokens_details: bool | None = None
    prompt_tokens_details_flag: str | None = None
    max_logprobs: int | None = None
    chunked_prefill: bool | None = None
    max_num_batched_tokens: int | None = None
    block_size: int | None = None
    mamba_block_size: int | None = None
    prefix_match_unit: int | None = None
    seed: int | None = None
    seed_invalid: str | None = None
    speculative_flags: list[str] = []

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.startswith("--") and "=" in tok:
            raw_flag, attached = tok.split("=", 1)
            has_attached = True
        elif tok.startswith("-") and not tok.startswith("--") and "=" in tok:
            head, val = tok.split("=", 1)
            if head == "-sc" or head.startswith("-sc.") or head == "-O":
                raw_flag, attached = head, val
                has_attached = True
            else:
                raw_flag, attached = tok, None
                has_attached = False
        else:
            raw_flag, attached = tok, None
            has_attached = False
        norm_flag = raw_flag.replace("_", "-") if raw_flag.startswith("--") else raw_flag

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

        # KV cache dtype (--kv-cache-dtype)
        if norm_flag == "--kv-cache-dtype":
            if has_attached:
                kv_cache_dtype = (attached or "").strip() or None
                kv_cache_dtype_flag = tok
                idx += 1
            elif idx + 1 < len(tokens):
                kv_cache_dtype = tokens[idx + 1].strip() or None
                kv_cache_dtype_flag = f"{raw_flag} {tokens[idx + 1]}"
                idx += 2
            else:
                parse_warnings.append(f"{raw_flag} missing value")
                idx += 1
            continue

        # Prompt tokens details (--enable-prompt-tokens-details / --no-enable-prompt-tokens-details)
        if norm_flag == "--enable-prompt-tokens-details":
            if has_attached:
                parsed = _parse_bool_value(attached)
                if parsed is None:
                    parse_warnings.append(f"unrecognized boolean value in {tok!r}")
                else:
                    prompt_tokens_details = parsed
                    prompt_tokens_details_flag = tok
            else:
                prompt_tokens_details = True
                prompt_tokens_details_flag = tok
            idx += 1
            continue
        if norm_flag == "--no-enable-prompt-tokens-details":
            if has_attached:
                parse_warnings.append(f"unexpected value attached to {tok!r}")
            else:
                prompt_tokens_details = False
                prompt_tokens_details_flag = tok
            idx += 1
            continue

        # Max logprobs (--max-logprobs)
        if norm_flag == "--max-logprobs":
            raw_lp: str | None = None
            if has_attached:
                raw_lp = attached
                step = 1
            elif idx + 1 < len(tokens):
                raw_lp = tokens[idx + 1]
                step = 2
            else:
                parse_warnings.append(f"{raw_flag} missing integer value")
                idx += 1
                continue
            try:
                max_logprobs = int(str(raw_lp))
            except ValueError:
                parse_warnings.append(f"unrecognized integer {raw_flag}={raw_lp!r}")
            idx += step
            continue

        # Chunked prefill & batch token budget
        if norm_flag == "--enable-chunked-prefill":
            if has_attached:
                parsed = _parse_bool_value(attached)
                if parsed is None:
                    parse_warnings.append(f"unrecognized boolean value in {tok!r}")
                else:
                    chunked_prefill = parsed
            else:
                chunked_prefill = True
            idx += 1
            continue
        if norm_flag in ("--no-enable-chunked-prefill", "--disable-chunked-prefill"):
            chunked_prefill = False
            idx += 1
            continue
        if norm_flag == "--max-num-batched-tokens":
            raw_bt: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if raw_bt is not None:
                try:
                    max_num_batched_tokens = int(str(raw_bt))
                except ValueError:
                    parse_warnings.append(f"unrecognized integer {raw_flag}={raw_bt!r}")
            idx += step
            continue

        # Block size / hybrid state page size / prefix match granularity flags (kept separate!)
        if norm_flag == "--block-size":
            raw_bs: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if raw_bs is not None:
                try:
                    block_size = int(str(raw_bs))
                except ValueError:
                    parse_warnings.append(f"unrecognized integer {raw_flag}={raw_bs!r}")
            idx += step
            continue
        if norm_flag == "--mamba-block-size":
            raw_mbs: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if raw_mbs is not None:
                try:
                    mamba_block_size = int(str(raw_mbs))
                except ValueError:
                    parse_warnings.append(f"unrecognized integer {raw_flag}={raw_mbs!r}")
            idx += step
            continue
        if norm_flag == "--prefix-match-unit":
            raw_pmu: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if raw_pmu is not None:
                try:
                    prefix_match_unit = int(str(raw_pmu))
                except ValueError:
                    parse_warnings.append(f"unrecognized integer {raw_flag}={raw_pmu!r}")
            idx += step
            continue

        # Seed (--seed)
        if norm_flag == "--seed":
            raw_seed: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if raw_seed is None:
                seed_invalid = f"{raw_flag} missing integer value"
                parse_warnings.append(seed_invalid)
            else:
                try:
                    seed = int(str(raw_seed))
                    seed_invalid = None
                except ValueError:
                    seed_invalid = f"unrecognized integer {raw_flag}={raw_seed!r}"
                    parse_warnings.append(seed_invalid)
            idx += step
            continue

        # Speculative decoding flags: legacy (--speculative-config, --speculative-config.*, --speculative-model,
        # --num-speculative-tokens) and vLLM 0.35+ short/alias flags (-sc, -sc.*, --spec-method, --spec-model,
        # --spec-tokens, plus underscore variants).
        if norm_flag in ("--speculative-config", "-sc"):
            raw_sc: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if _speculative_config_active(raw_sc):
                speculative_flags.append(f"{raw_flag}={raw_sc}" if raw_sc is not None else raw_flag)
            idx += step
            continue
        if norm_flag.startswith(("--speculative-config.", "-sc.")):
            raw_scd: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if _speculative_value_active(raw_scd):
                speculative_flags.append(f"{raw_flag}={raw_scd}")
            idx += step
            continue
        if norm_flag in ("--spec-method", "--spec-model", "--speculative-model"):
            raw_sm: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if _speculative_value_active(raw_sm):
                speculative_flags.append(f"{raw_flag}={raw_sm}")
            idx += step
            continue
        if norm_flag in ("--spec-tokens", "--num-speculative-tokens"):
            raw_ns: str | None = attached if has_attached else (tokens[idx + 1] if idx + 1 < len(tokens) else None)
            step = 1 if has_attached else (2 if idx + 1 < len(tokens) else 1)
            if raw_ns is not None and str(raw_ns).strip().lower() not in ("", "none", "null"):
                try:
                    if int(str(raw_ns)) > 0:
                        speculative_flags.append(f"{raw_flag}={raw_ns}")
                except ValueError:
                    parse_warnings.append(f"unrecognized integer {raw_flag}={raw_ns!r}")
                    speculative_flags.append(f"{raw_flag}={raw_ns}")
            idx += step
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
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_dtype_flag=kv_cache_dtype_flag,
        prompt_tokens_details=prompt_tokens_details,
        prompt_tokens_details_flag=prompt_tokens_details_flag,
        max_logprobs=max_logprobs,
        chunked_prefill=chunked_prefill,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        mamba_block_size=mamba_block_size,
        prefix_match_unit=prefix_match_unit,
        seed=seed,
        seed_invalid=seed_invalid,
        speculative_flags=speculative_flags,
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
    kv_cache_dtype: str | None = None
    kv_cache_dtype_flag: str | None = None
    prompt_tokens_details: bool | None = None
    prompt_tokens_details_flag: str | None = None
    max_logprobs: int | None = None
    chunked_prefill: bool | None = None
    max_num_batched_tokens: int | None = None
    block_size: int | None = None
    mamba_block_size: int | None = None
    prefix_match_unit: int | None = None
    seed: int | None = None
    seed_invalid: str | None = None
    speculative_flags: list[str] = []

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
        elif norm == "kv_cache_dtype":
            s = str(val or "").strip()
            if s:
                kv_cache_dtype = s
                kv_cache_dtype_flag = f"kv_cache_dtype={s}"
        elif norm == "enable_prompt_tokens_details":
            if val is None or (isinstance(val, str) and val.strip().lower() == "none"):
                continue
            parsed = _parse_bool_value(val)
            if parsed is None:
                parse_warnings.append(f"unrecognized boolean enable_prompt_tokens_details={val!r}")
            else:
                prompt_tokens_details = parsed
                prompt_tokens_details_flag = f"enable_prompt_tokens_details={parsed}"
        elif norm == "max_logprobs":
            try:
                max_logprobs = int(val)
            except (TypeError, ValueError):
                parse_warnings.append(f"unrecognized max_logprobs={val!r}")
        elif norm == "enable_chunked_prefill":
            parsed = _parse_bool_value(val)
            if parsed is not None:
                chunked_prefill = parsed
        elif norm == "max_num_batched_tokens":
            try:
                max_num_batched_tokens = int(val)
            except (TypeError, ValueError):
                parse_warnings.append(f"unrecognized max_num_batched_tokens={val!r}")
        elif norm == "block_size":
            try:
                block_size = int(val)
            except (TypeError, ValueError):
                parse_warnings.append(f"unrecognized {norm}={val!r}")
        elif norm == "mamba_block_size":
            try:
                mamba_block_size = int(val)
            except (TypeError, ValueError):
                parse_warnings.append(f"unrecognized {norm}={val!r}")
        elif norm == "prefix_match_unit":
            try:
                prefix_match_unit = int(val)
            except (TypeError, ValueError):
                parse_warnings.append(f"unrecognized {norm}={val!r}")
        elif norm == "seed":
            if val is None or (isinstance(val, str) and val.strip().lower() in ("", "none", "null")):
                continue
            try:
                seed = int(val)
                seed_invalid = None
            except (TypeError, ValueError):
                seed_invalid = f"unrecognized seed={val!r}"
                parse_warnings.append(seed_invalid)
        elif norm == "speculative_config":
            if _speculative_config_active(val):
                speculative_flags.append(f"speculative_config={val}")
        elif norm in ("speculative_model", "spec_model", "spec_method"):
            if _speculative_value_active(val):
                speculative_flags.append(f"{norm}={val}")
        elif norm in ("num_speculative_tokens", "spec_tokens"):
            if val is None or (isinstance(val, str) and val.strip().lower() in ("", "none", "null")):
                continue
            try:
                if int(val) > 0:
                    speculative_flags.append(f"{norm}={val}")
            except (TypeError, ValueError):
                parse_warnings.append(f"unrecognized {norm}={val!r}")
                speculative_flags.append(f"{norm}={val}")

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
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_dtype_flag=kv_cache_dtype_flag,
        prompt_tokens_details=prompt_tokens_details,
        prompt_tokens_details_flag=prompt_tokens_details_flag,
        max_logprobs=max_logprobs,
        chunked_prefill=chunked_prefill,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        mamba_block_size=mamba_block_size,
        prefix_match_unit=prefix_match_unit,
        seed=seed,
        seed_invalid=seed_invalid,
        speculative_flags=speculative_flags,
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


def vllm_deterministic_audit_flags(
    *,
    max_logprobs: int | None = AUDIT_DEFAULT_MAX_LOGPROBS,
    include_flashinfer_autotune: bool = True,
    include_prompt_tokens_details: bool = True,
    seed: int = 0,
) -> list[str]:
    """Return canonical vLLM CLI flags for deterministic anchor/step-0 logit audits across extract/edit/eval/serve
    (issue #1403)."""
    flags: list[str] = []
    if include_flashinfer_autotune:
        flags.append("--no-enable-flashinfer-autotune")
    flags += [
        "--no-enable-prefix-caching",
        "--kv-cache-dtype",
        AUDIT_KV_CACHE_DTYPE,
        "--seed",
        str(int(seed)),
    ]
    if include_prompt_tokens_details:
        flags.append("--enable-prompt-tokens-details")
    if max_logprobs is not None:
        if isinstance(max_logprobs, bool) or int(max_logprobs) < 1:
            raise ValueError(f"max_logprobs must be a positive int or None, got {max_logprobs!r} (issue #1403)")
        flags += ["--max-logprobs", str(int(max_logprobs))]
    return flags


def check_vllm_audit_preset(
    determinism: Mapping[str, Any] | Sequence[str] | str | None,
    *,
    stage: str = "eval",
    require_audit: bool = True,
    require_prompt_tokens_details: bool | None = None,
    min_max_logprobs: int | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Audit vLLM server configuration for strict determinism across ``extract``, ``edit``, ``eval``, and ``serve``
    anchor-probability / step-0 logit measurements (issue #1403).

    Enforces:
      1. ``--no-enable-flashinfer-autotune`` (and no conflicting kernel_config flag)
      2. ``--no-enable-prefix-caching`` (eliminates 50:50 APC bimodal hit divergence)
      3. ``--kv-cache-dtype=bfloat16`` (avoids fp8 post-/health NaN and fp16 long-context argmax flips)
      4. ``--enable-prompt-tokens-details`` (default True for server flags; default False for offline ``model_args``
         where vLLM ``LLM(...)`` does not expose this OpenAI server flag)
      5. ``--max-logprobs == -1`` or ``>= min_max_logprobs`` (when requested, e.g. 200 for top_logprobs=200 avoiding
         empty ``logprob_token_ids`` bug)
      6. ``--seed 0`` (vLLM CLI defaults to 0 when omitted; offline lm-eval ``model_args`` requires explicit ``seed=0``
         because lm-eval's VLLM wrapper defaults ``seed=1234``)
      7. No active speculative decoding flags (``--speculative-config`` / ``-sc`` / ``--speculative-config.*`` /
         ``-sc.*`` / ``--spec-method`` / ``--spec-model`` / ``--speculative-model`` / ``--spec-tokens > 0`` /
         ``--num-speculative-tokens > 0``)
    """
    stage_norm = str(stage or "eval").strip().lower()
    if stage_norm not in VALID_AUDIT_STAGES:
        raise ValueError(f"stage must be one of {VALID_AUDIT_STAGES}, got {stage!r} (issue #1403)")
    if min_max_logprobs is not None and (isinstance(min_max_logprobs, bool) or int(min_max_logprobs) < 1):
        raise ValueError(f"min_max_logprobs must be a positive int or None, got {min_max_logprobs!r} (issue #1403)")

    det: Mapping[str, Any]
    if isinstance(determinism, Mapping):
        det = determinism
    else:
        det = inspect_vllm_cli_args(determinism)

    eff_req_ptd = (
        (det.get("source_kind") != "model_args")
        if require_prompt_tokens_details is None
        else bool(require_prompt_tokens_details)
    )
    clean_reason = (reason or "").strip() or None
    fi = det.get("flashinfer_autotune") if isinstance(det.get("flashinfer_autotune"), Mapping) else {}
    pc = det.get("prefix_caching") if isinstance(det.get("prefix_caching"), Mapping) else {}
    kv = det.get("kv_cache_dtype") if isinstance(det.get("kv_cache_dtype"), Mapping) else {}
    ptd = det.get("prompt_tokens_details") if isinstance(det.get("prompt_tokens_details"), Mapping) else {}
    max_lp = det.get("max_logprobs")
    seed_val = det.get("seed")
    seed_invalid = det.get("seed_invalid")
    spec_dec = det.get("speculative_decoding") if isinstance(det.get("speculative_decoding"), Mapping) else {}

    violations: list[str] = []
    checks: dict[str, bool] = {}

    fi_ok = (not bool(fi.get("effective", True))) and (fi.get("conflict") is None)
    checks["flashinfer_autotune_disabled"] = fi_ok
    if not fi_ok:
        if fi.get("conflict"):
            violations.append(str(fi["conflict"]))
        else:
            fi_state = "explicitly enabled" if fi.get("explicit") else "unspecified (vLLM default enabled)"
            violations.append(
                f"FlashInfer autotune is {fi_state}; pass --no-enable-flashinfer-autotune to prevent step-0 logit "
                "drift and KV-dtype autotune cache confounding"
            )

    pc_ok = not bool(pc.get("effective", True))
    checks["prefix_caching_disabled"] = pc_ok
    if not pc_ok:
        pc_state = "explicitly enabled" if pc.get("explicit") else "unspecified (vLLM default enabled)"
        violations.append(
            f"prefix caching is {pc_state}; pass --no-enable-prefix-caching to prevent 50:50 APC bimodal hit divergence"
        )

    kv_ok = bool(kv.get("is_bf16", False))
    checks["kv_cache_dtype_bf16"] = kv_ok
    if not kv_ok:
        kv_val = kv.get("value")
        kv_desc = f"{kv_val!r}" if kv_val is not None else "unspecified/auto"
        violations.append(
            f"kv_cache_dtype is {kv_desc}; pass --kv-cache-dtype=bfloat16 to prevent FP8 NaN after /health and FP16 "
            "long-context logit flips"
        )

    ptd_ok = bool(ptd.get("effective", False))
    checks["prompt_tokens_details_enabled"] = ptd_ok if eff_req_ptd else True
    if eff_req_ptd and not ptd_ok:
        ptd_state = "explicitly disabled" if ptd.get("explicit") else "unspecified (disabled by default)"
        violations.append(
            f"prompt_tokens_details is {ptd_state}; pass --enable-prompt-tokens-details so APC cached_tokens==0 can "
            "be audited on every response"
        )

    if min_max_logprobs is not None:
        lp_ok = (
            isinstance(max_lp, int)
            and not isinstance(max_lp, bool)
            and (max_lp == -1 or max_lp >= int(min_max_logprobs))
        )
        checks["max_logprobs_sufficient"] = lp_ok
        if not lp_ok:
            violations.append(
                f"max_logprobs is {max_lp!r}, below required {int(min_max_logprobs)} (or -1 unlimited); pass "
                f"--max-logprobs {int(min_max_logprobs)} to support top_logprobs={int(min_max_logprobs)} without "
                "empty logprob_token_ids"
            )

    seed_explicit_required = det.get("source_kind") == "model_args"
    seed_ok = (seed_invalid is None) and ((seed_val == 0) if seed_explicit_required else (seed_val is None or seed_val == 0))
    checks["seed_zero_or_default"] = seed_ok
    if not seed_ok:
        if seed_invalid is not None:
            violations.append(f"invalid --seed setting ({seed_invalid}); use --seed 0 for deterministic audits")
        elif seed_val is None and seed_explicit_required:
            violations.append(
                "seed is unspecified in lm-eval model_args (lm-eval's VLLM wrapper defaults seed=1234); pass seed=0 "
                "for deterministic audits"
            )
        else:
            violations.append(
                f"--seed is {seed_val!r} (non-zero); deterministic audits require --seed 0 (default)"
            )

    spec_enabled = bool(spec_dec.get("enabled", False))
    checks["speculative_decoding_disabled"] = not spec_enabled
    if spec_enabled:
        spec_desc = ", ".join(str(f) for f in (spec_dec.get("flags") or ())) or "speculative decoding enabled"
        violations.append(
            f"speculative decoding is active ({spec_desc}); disable speculative decoding for deterministic audits"
        )

    compliant = len(violations) == 0
    if compliant:
        allowed = True
        overridden = False
        read_as = f"vLLM {stage_norm} determinism audit preset satisfied (issue #1403)"
        error = None
    elif not require_audit:
        allowed = True
        overridden = False
        read_as = (
            f"vLLM {stage_norm} serving has {len(violations)} determinism audit gap(s) recorded without blocking "
            "(issue #1403)"
        )
        error = None
    elif clean_reason is not None:
        allowed = True
        overridden = True
        read_as = (
            f"vLLM {stage_norm} determinism audit preset overridden with explicit reason ({clean_reason}): "
            + "; ".join(violations)
        )
        error = None
    else:
        allowed = False
        overridden = False
        error = (
            f"vLLM {stage_norm} deterministic audit preset violation ({len(violations)} issue(s)): "
            + "; ".join(violations)
            + " (issue #1403)"
        )
        read_as = error

    out: dict[str, Any] = {
        "stage": stage_norm,
        "require_audit": bool(require_audit),
        "compliant": compliant,
        "allowed": allowed,
        "overridden": overridden,
        "reason": clean_reason,
        "checks": checks,
        "violations": violations,
        "recommended_flags": vllm_deterministic_audit_flags(
            max_logprobs=(int(min_max_logprobs) if min_max_logprobs is not None else AUDIT_DEFAULT_MAX_LOGPROBS),
        ),
        "read_as": read_as,
    }
    if error is not None:
        out["error"] = error
    return out


def check_qsa_visible_length_guard(
    visible_lengths: Sequence[int] | int | None,
    *,
    max_model_len: int | None = None,
    config: Mapping[str, Any] | None = None,
    model_name: str | None = None,
    is_qsa: bool | None = None,
    threshold: int = QSA_NONDETERMINISTIC_VISIBLE_LENGTH,
    strict: bool = False,
) -> dict[str, Any]:
    """Guard against QSA (e.g. Qwen4) native GPU non-determinism at visible sequence length >= 2,052 tokens
    (513 candidates; Xiao et al., 2026, arXiv:2612.28716 §6.1–6.3, issue #1403).

    ``visible_lengths`` holds actual observed visible sequence lengths (prompt tokens for step-0 prefill, or
    ``prompt_tokens + generated_tokens`` for generation). ``max_model_len`` records the server/model context
    ceiling separately without mislabeling it as an observed sequence length.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
        raise ValueError(f"threshold must be a positive int, got {threshold!r} (issue #1403)")
    if max_model_len is not None and (isinstance(max_model_len, bool) or not isinstance(max_model_len, int) or max_model_len < 1):
        raise ValueError(f"max_model_len must be a positive int or None, got {max_model_len!r} (issue #1403)")
    if is_qsa is None:
        from . import backend as backend_mod

        detected_qsa, qsa_why = backend_mod.is_qsa_config(
            dict(config) if isinstance(config, Mapping) else None,
            model_name=model_name,
        )
    else:
        detected_qsa = bool(is_qsa)
        qsa_why = "explicitly marked is_qsa=True" if detected_qsa else "explicitly marked is_qsa=False"

    lengths: list[int] = []
    if isinstance(visible_lengths, int) and not isinstance(visible_lengths, bool):
        lengths = [int(visible_lengths)]
    elif visible_lengths is not None:
        for item in visible_lengths:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"visible_lengths entries must be ints, got {item!r} (issue #1403)")
            lengths.append(int(item))

    max_len = max(lengths) if lengths else None
    violating = [n for n in lengths if n >= int(threshold)]
    ceiling_exceeds = bool(max_model_len is not None and int(max_model_len) >= int(threshold))
    observed_risk = detected_qsa and bool(violating)
    context_ceiling_risk = detected_qsa and (not lengths) and ceiling_exceeds
    risk = observed_risk or context_ceiling_risk
    blocked = risk and bool(strict)

    warning: str | None = None
    if observed_risk:
        warning = (
            f"QSA architecture ({qsa_why}) with observed visible length(s) >= {int(threshold)} tokens "
            f"(max={max_len}, count={len(violating)}/{len(lengths)}): arXiv:2612.28716 demonstrates that "
            "visible length >= 2,052 (513 candidates) triggers native GPU block-arrival reduction non-determinism "
            "(6 distinct logit digests across 6 runs). Keep strict determinism audit sequences <= 2,051 visible "
            "tokens or record non-deterministic caveat in manifest (issue #1403)."
        )
    elif context_ceiling_risk:
        warning = (
            f"QSA architecture ({qsa_why}) configured with context ceiling max_model_len={int(max_model_len)} >= "
            f"{int(threshold)} tokens (no prompt lengths observed yet): any request reaching visible length >= 2,052 "
            "(513 candidates) triggers native GPU non-determinism (arXiv:2612.28716). Cap audit prompts+generations "
            "at <= 2,051 tokens or record caveat in manifest (issue #1403)."
        )

    out: dict[str, Any] = {
        "rule": "qsa_visible_length_determinism_guard_v1",
        "reference": "arXiv:2612.28716",
        "applies": detected_qsa,
        "is_qsa": detected_qsa,
        "qsa_reason": qsa_why,
        "threshold": int(threshold),
        "lengths_checked": len(lengths),
        "max_visible_length": max_len,
        "max_model_len": (int(max_model_len) if max_model_len is not None else None),
        "context_ceiling_exceeds_threshold": ceiling_exceeds,
        "violating_count": len(violating),
        "violating_lengths_sample": violating[:16],
        "nondeterministic_risk": risk,
        "strict": bool(strict),
        "blocked": blocked,
        "warning": warning,
    }
    if blocked and warning is not None:
        out["error"] = warning
    return out


def diagnose_hybrid_apc_granularity(
    *,
    config: Mapping[str, Any] | None = None,
    is_hybrid: bool | None = None,
    apc_enabled: bool = True,
    prompt_lengths: Sequence[int] | int | None = None,
    max_model_len: int | None = None,
    page_size: int | None = None,
    prefix_match_unit: int | None = None,
    hash_physical_split: bool | None = None,
) -> dict[str, Any]:
    """Diagnose hybrid/recurrent-state APC page granularity mismatch and 0% hit-rate TTFT overhead
    (TwinCore §6.3 arXiv:2612.28716; Kimi K3 §5 p.23–24, issue #1403).

    Hybrid models default to coarse state checkpoint pages (e.g. 2,112 tokens): prompts shorter than the effective
    match unit yield 0% APC hit rate while still paying state-hashing/checkpoint overhead, degrading short-prompt
    TTFT unless APC is disabled or hash/physical block granularity is split (e.g. ``prefix_match_unit=64``).
    ``max_model_len`` is recorded separately from observed ``prompt_lengths`` so serve-time diagnostics without
    observed prompts never misreport a large context window as long prompts.
    """
    if is_hybrid is None:
        from . import backend as backend_mod

        detected_hybrid, hybrid_why = backend_mod.is_hybrid_state_config(
            dict(config) if isinstance(config, Mapping) else None
        )
    else:
        detected_hybrid = bool(is_hybrid)
        hybrid_why = "explicitly marked is_hybrid=True" if detected_hybrid else "explicitly marked is_hybrid=False"

    if page_size is not None and (isinstance(page_size, bool) or int(page_size) < 1):
        raise ValueError(f"page_size must be a positive int or None, got {page_size!r} (issue #1403)")
    if prefix_match_unit is not None and (isinstance(prefix_match_unit, bool) or int(prefix_match_unit) < 1):
        raise ValueError(f"prefix_match_unit must be a positive int or None, got {prefix_match_unit!r} (issue #1403)")
    if max_model_len is not None and (isinstance(max_model_len, bool) or not isinstance(max_model_len, int) or max_model_len < 1):
        raise ValueError(f"max_model_len must be a positive int or None, got {max_model_len!r} (issue #1403)")

    eff_page_size = int(page_size) if page_size is not None else HYBRID_DEFAULT_APC_PAGE_SIZE
    eff_match_unit = int(prefix_match_unit) if prefix_match_unit is not None else eff_page_size
    split_active = (
        bool(hash_physical_split)
        if hash_physical_split is not None
        else (prefix_match_unit is not None and int(prefix_match_unit) < eff_page_size)
    )

    lengths: list[int] = []
    if isinstance(prompt_lengths, int) and not isinstance(prompt_lengths, bool):
        lengths = [int(prompt_lengths)]
    elif prompt_lengths is not None:
        for item in prompt_lengths:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"prompt_lengths entries must be ints, got {item!r} (issue #1403)")
            lengths.append(int(item))

    min_len = min(lengths) if lengths else None
    max_len = max(lengths) if lengths else None
    below_count = sum(1 for n in lengths if n < eff_match_unit)
    frac_below = (float(below_count) / float(len(lengths))) if lengths else None
    expected_zero_hit = bool(detected_hybrid and apc_enabled and lengths and below_count == len(lengths))
    counterproductive = bool(
        detected_hybrid
        and apc_enabled
        and (
            expected_zero_hit
            or (frac_below is not None and frac_below >= 0.5)
            or (not lengths and eff_match_unit >= HYBRID_DEFAULT_APC_PAGE_SIZE and not split_active)
        )
    )

    warnings_list: list[str] = []
    recommendations: list[str] = []
    if detected_hybrid and apc_enabled:
        if expected_zero_hit:
            warnings_list.append(
                f"hybrid architecture ({hybrid_why}) with APC enabled: all {len(lengths)} prompt(s) "
                f"(max={max_len} tokens) are shorter than the effective APC match unit ({eff_match_unit} tokens, "
                f"page_size={eff_page_size}), resulting in 0% APC hit rate and degraded short-prompt TTFT "
                "(TwinCore §6.3, arXiv:2612.28716, issue #1403)."
            )
        elif frac_below is not None and frac_below > 0.0:
            warnings_list.append(
                f"hybrid architecture ({hybrid_why}) with APC enabled: {below_count}/{len(lengths)} "
                f"({frac_below * 100:.1f}%) prompt(s) are shorter than effective APC match unit ({eff_match_unit} "
                f"tokens, page_size={eff_page_size}) and cannot achieve prefix-cache hits (issue #1403)."
            )
        elif not lengths and not split_active:
            warnings_list.append(
                f"hybrid architecture ({hybrid_why}) with APC enabled at coarse page_size={eff_page_size}: prompts "
                f"< {eff_match_unit} tokens will experience 0% hit rate and extra TTFT overhead (issue #1403)."
            )

        if counterproductive:
            recommendations.append(
                "Disable prefix caching (--no-enable-prefix-caching) for short-prompt / deterministic workloads."
            )
            if not split_active or eff_match_unit > RECOMMENDED_HYBRID_PREFIX_MATCH_UNIT:
                recommendations.append(
                    f"If APC is required for long shared prefixes, decouple hash-matching granularity from physical "
                    f"recurrent-state page size (e.g. prefix_match_unit={RECOMMENDED_HYBRID_PREFIX_MATCH_UNIT}, "
                    "Kimi K3 §5 hash-vs-physical block granularity split)."
                )

    return {
        "rule": "hybrid_apc_page_granularity_v1",
        "references": ["arXiv:2612.28716", "Kimi K3 §5"],
        "applies": detected_hybrid,
        "is_hybrid": detected_hybrid,
        "hybrid_reason": hybrid_why,
        "apc_enabled": bool(apc_enabled),
        "default_page_size": HYBRID_DEFAULT_APC_PAGE_SIZE,
        "page_size": eff_page_size,
        "effective_match_unit": eff_match_unit,
        "prefix_match_unit": prefix_match_unit,
        "recommended_prefix_match_unit": RECOMMENDED_HYBRID_PREFIX_MATCH_UNIT,
        "hash_physical_split": split_active,
        "max_model_len": (int(max_model_len) if max_model_len is not None else None),
        "prompt_count": len(lengths),
        "min_prompt_len": min_len,
        "max_prompt_len": max_len,
        "prompts_below_match_unit": below_count,
        "fraction_below_match_unit": (round(frac_below, 6) if frac_below is not None else None),
        "expected_zero_hit_rate": expected_zero_hit,
        "counterproductive_short_prompt_risk": counterproductive,
        "warnings": warnings_list,
        "recommendations": recommendations,
    }


def record_chunked_prefill_alignment(
    prompt_lengths: Sequence[int] | int | None,
    *,
    chunk_size: int | None = None,
    chunked_prefill_enabled: bool | None = None,
) -> dict[str, Any]:
    """Record chunked-prefill tail-remainder alignment for determinism audit manifests (issue #1403)."""
    if chunk_size is not None and (isinstance(chunk_size, bool) or int(chunk_size) < 1):
        raise ValueError(f"chunk_size must be a positive int or None, got {chunk_size!r} (issue #1403)")
    lengths: list[int] = []
    if isinstance(prompt_lengths, int) and not isinstance(prompt_lengths, bool):
        lengths = [int(prompt_lengths)]
    elif prompt_lengths is not None:
        lengths = [int(x) for x in prompt_lengths]

    remainders: list[int] = []
    unique_remainders: list[int] = []
    uniform: bool | None = None
    if chunk_size is not None and lengths:
        c = int(chunk_size)
        remainders = [n % c for n in lengths]
        unique_set = sorted(set(remainders))
        unique_remainders = unique_set[:32]
        uniform = len(unique_set) <= 1
    return {
        "chunked_prefill_enabled": chunked_prefill_enabled,
        "chunk_size": (int(chunk_size) if chunk_size is not None else None),
        "prompt_count": len(lengths),
        "unique_tail_remainders_count": (len(set(remainders)) if remainders else 0),
        "unique_tail_remainders": unique_remainders,
        "tail_remainders_uniform": uniform,
        "tail_remainders_sample": remainders[:16],
    }


# --- Looped Transformer KV Cache Prefix-Class (j, s_j) Separation & RTR-RO BF16 Audit (issue #1409) ---

_LOOPED_MODEL_TYPES = frozenset({"nanbeige", "ouro", "huginn", "raven", "looped_llama", "ut_llama"})
_VALID_LOOPED_KV_MODES = frozenset({
    "none",
    "per_pass_isolated",
    "last_loop",
    "shared_2slot",
    "rtr_ro",
    "cross_depth_reuse",
    "wavefront",
})
_PASS_KEY_ALIASES = frozenset({"j", "pass_index", "pass_id", "loop_step", "loop_index", "depth"})
_SLOT_KEY_ALIASES = frozenset({
    "s_j",
    "prefix_class",
    "prefix_slot",
    "slot_id",
    "kv_policy_class",
    "writer_pass",
    "cache_slot",
})
_FP32_DTYPES = frozenset({"float32", "fp32", "f32"})


def is_looped_config(
    config: Mapping[str, Any] | None,
    *,
    model_name: str | None = None,
) -> tuple[bool, str]:
    """Detect whether a model config/name belongs to a Looped Transformer family (issue #1409)."""
    explicit_non_looped: str | None = None
    if isinstance(config, Mapping):
        text_cfg = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else config
        for attr in ("num_loops", "total_ut_steps", "recurrent_depth", "max_recurrent_steps"):
            val = text_cfg.get(attr, config.get(attr))
            if isinstance(val, int) and not isinstance(val, bool):
                if val > 1:
                    return True, f"config.{attr}={val} > 1"
                if val <= 1:
                    explicit_non_looped = f"config.{attr}={val} (non-looped)"
        lw = text_cfg.get("loop_loss_weights", config.get("loop_loss_weights"))
        if isinstance(lw, (list, tuple)) and len(lw) > 0:
            return True, f"config.loop_loss_weights has {len(lw)} intermediate pass weight(s)"
        if explicit_non_looped is not None:
            return False, explicit_non_looped
        mtype = str(text_cfg.get("model_type") or config.get("model_type") or "").strip().lower()
        if mtype in _LOOPED_MODEL_TYPES:
            return True, f"config.model_type={mtype!r}"
    if model_name:
        low = str(model_name).lower()
        for tok in ("nanbeige", "ouro", "huginn"):
            if tok in low:
                return True, f"model_name contains {tok!r}"
        # Guard against RWKV-4-Raven false positives (m8).
        if "raven" in low and "rwkv" not in low:
            return True, "model_name contains 'raven' (non-RWKV)"
    return False, "no looped transformer indicators detected"


def looped_kv_cache_key(
    token_ids: Sequence[int],
    pass_index: int,
    prefix_slot: int | str,
) -> tuple[int, tuple[str, int | str], str]:
    """Construct a collision-free Looped Transformer KV prefix-cache key incorporating ``(j, s_j)``
    (Li & Li, 2026, Good Readers Can Be Poor Writers, arXiv:2612.41143; issue #1409).

    Returns ``(pass_index, (slot_type, slot_value), sha256_of_length_framed_token_ids)`` so two requests with
    identical prompt tokens but distinct pass index ``j`` or 2-slot policy prefix class ``s_j`` (including
    ``1`` vs ``"1"`` and whitespace-distinct strings) can never alias and contaminate downstream writer KV.
    """
    if isinstance(pass_index, bool) or not isinstance(pass_index, int) or pass_index < 0:
        raise ValueError(f"pass_index (j) must be a non-negative int, got {pass_index!r} (issue #1409)")
    if isinstance(prefix_slot, bool) or prefix_slot is None:
        raise ValueError(f"prefix_slot (s_j) must be an int or non-empty str, got {prefix_slot!r} (issue #1409)")
    if isinstance(prefix_slot, int):
        slot_key: tuple[str, int | str] = ("int", int(prefix_slot))
    elif isinstance(prefix_slot, str):
        if prefix_slot == "" or prefix_slot.strip() == "":
            raise ValueError(f"prefix_slot (s_j) must be a non-empty str, got {prefix_slot!r} (issue #1409)")
        slot_key = ("str", prefix_slot)
    else:
        raise ValueError(f"prefix_slot (s_j) must be an int or str, got {type(prefix_slot).__name__} (issue #1409)")
    h = hashlib.sha256()
    h.update(f"n={len(token_ids)}:".encode("ascii"))
    for tid in token_ids:
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise ValueError(f"token_ids entries must be ints, got {tid!r} (issue #1409)")
        h.update(f"{tid},".encode("ascii"))
    return (int(pass_index), slot_key, h.hexdigest())


def audit_looped_kv_cache_policy(
    *,
    config: Mapping[str, Any] | None = None,
    model_name: str | None = None,
    is_looped: bool | None = None,
    kv_reuse_mode: str = "none",
    cache_key_fields: Sequence[str] | None = None,
    kv_cache_dtype: str | None = None,
    prefix_caching_enabled: bool = True,
    pass_readability: Mapping[str, Any] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Audit Looped Transformer KV cache prefix-class ``(j, s_j)`` separation, cross-depth RTR-RO BF16
    instability, WaveFront self-speculative prohibition on non-readable passes, and ``last_loop`` J-lens
    hidden-computation advisory (Li & Li, arXiv:2612.41143; arXiv:2612.32448; arXiv:2609.23033; issue #1409).
    """
    mode = str(kv_reuse_mode or "none").strip().lower()
    if mode not in _VALID_LOOPED_KV_MODES:
        raise ValueError(
            f"kv_reuse_mode must be one of {sorted(_VALID_LOOPED_KV_MODES)}, got {kv_reuse_mode!r} (issue #1409)"
        )

    if is_looped is None:
        detected_looped, looped_reason = is_looped_config(config, model_name=model_name)
    else:
        detected_looped = bool(is_looped)
        looped_reason = "explicitly marked is_looped=True" if detected_looped else "explicitly marked is_looped=False"

    key_fields_norm = [str(f).strip().lower() for f in (cache_key_fields or ()) if str(f).strip()]
    key_field_set = set(key_fields_norm)
    has_j = bool(key_field_set & _PASS_KEY_ALIASES)
    has_sj = bool(key_field_set & _SLOT_KEY_ALIASES)

    dtype_norm = str(kv_cache_dtype).strip().lower() if isinstance(kv_cache_dtype, str) and kv_cache_dtype.strip() else None
    is_fp32 = dtype_norm in _FP32_DTYPES

    violations: list[str] = []
    warnings_list: list[str] = []

    # Require verified (j, s_j) key separation whenever multi-pass/2-slot KV reuse is active, OR when
    # cache_key_fields was explicitly supplied on a looped APC server. When mode in ("none", "last_loop") with
    # unknown cache_key_fields, emit an advisory warning rather than a hard violation or silent pass (m9, #2).
    multi_pass_reuse_active = mode in ("shared_2slot", "rtr_ro", "cross_depth_reuse", "wavefront")
    explicit_keys_given = cache_key_fields is not None
    needs_key_sep = detected_looped and (
        multi_pass_reuse_active
        or (prefix_caching_enabled and mode != "per_pass_isolated" and explicit_keys_given)
    )
    advisory_key_sep = (
        detected_looped
        and prefix_caching_enabled
        and mode in ("none", "last_loop")
        and not explicit_keys_given
    )
    cache_key_separation_ok: bool | None = (
        None if advisory_key_sep else ((not needs_key_sep) or (has_j and has_sj))
    )
    if needs_key_sep and not cache_key_separation_ok:
        missing_parts = []
        if not has_j:
            missing_parts.append("pass index j (e.g. 'pass_index' / 'j')")
        if not has_sj:
            missing_parts.append("prefix policy slot s_j (e.g. 'prefix_class' / 's_j')")
        msg = (
            f"Looped KV cache key missing {' and '.join(missing_parts)} under kv_reuse_mode={mode!r}, "
            f"prefix_caching_enabled={prefix_caching_enabled}: reusing discarded-pass KV alters subsequent "
            "writer-pass KV and can invert external vs self-generated rankings (+4.4 -> -8.0 pt; "
            "Li & Li 2026, arXiv:2612.41143, issue #1409)."
        )
        violations.append(msg)
        warnings_list.append(msg)
    elif advisory_key_sep:
        warnings_list.append(
            "Looped model with prefix caching enabled and uninspected cache_key_fields: if the serving engine uses "
            "multi-pass or 2-slot KV reuse, confirm cache keys include prefix class (j, s_j) (arXiv:2612.41143, "
            "issue #1409)."
        )

    rtr_ro_bf16_unsafe = bool(detected_looped and mode in ("rtr_ro", "cross_depth_reuse") and not is_fp32)
    if rtr_ro_bf16_unsafe:
        msg = (
            f"Cross-depth RTR-RO / KV reuse ({mode!r}) with non-FP32 kv_cache_dtype={dtype_norm or 'unspecified/bf16'} "
            "is prohibited for deterministic audits: arXiv:2612.41143 documents BF16 cross-depth RTR-RO degrading "
            "to 610/935 exact matches. Disable cross-depth RTR-RO or run FP32 (issue #1409)."
        )
        violations.append(msg)
        warnings_list.append(msg)

    wavefront_prohibited = False
    if detected_looped and mode == "wavefront":
        if not isinstance(pass_readability, Mapping):
            # Fail closed when WaveFront is enabled on a looped model without Phase-1 readability verification (m10).
            wavefront_prohibited = True
            msg = (
                "WaveFront self-speculative decoding on a looped model requires a Phase-1 pass_readability check "
                "confirming intermediate readability (Ouro-type); refusing unverified WaveFront to avoid Nanbeige-type "
                "~0.47x slowdown + BF16 drift (arXiv:2612.35476, arXiv:2609.23033, issue #1409)."
            )
            violations.append(msg)
            warnings_list.append(msg)
        elif pass_readability.get("wavefront_self_speculative_allowed") is not True:
            wavefront_prohibited = True
            msg = str(
                pass_readability.get("wavefront_block_reason")
                or "WaveFront self-speculative decoding is prohibited on non-readable (Nanbeige-type) looped models "
                "(~0.47x slowdown + BF16 drift; arXiv:2612.35476, arXiv:2609.23033, issue #1409)."
            )
            violations.append(msg)
            warnings_list.append(msg)
        if not is_fp32:
            warnings_list.append(
                f"WaveFront decoding under non-FP32 dtype ({dtype_norm or 'unspecified/bf16'}) exhibits up to "
                "+2.00 pt accuracy drift from heterogeneous-depth batching (exact only in FP32; arXiv:2609.23033, "
                "issue #1409)."
            )

    requires_jlens_audit = bool(detected_looped and mode == "last_loop")
    if requires_jlens_audit:
        warnings_list.append(
            "Looped model uses last_loop KV memory: surface CoT/cover text can conceal 10-40 steps of hidden "
            "computation; pair text monitoring with extract.lens.audit_last_loop_hidden_computation (J-lens, "
            "99-100% readout; arXiv:2612.32448, issue #1409)."
        )

    allowed = (not violations) or (not strict)
    out: dict[str, Any] = {
        "rule": "looped_kv_cache_audit_v1",
        "references": ["arXiv:2612.41143", "arXiv:2612.32448", "arXiv:2609.23033"],
        "applies": detected_looped,
        "is_looped": detected_looped,
        "looped_reason": looped_reason,
        "kv_reuse_mode": mode,
        "kv_cache_dtype": dtype_norm,
        "prefix_caching_enabled": bool(prefix_caching_enabled),
        "cache_key_fields": key_fields_norm,
        "has_pass_key_j": has_j,
        "has_slot_key_sj": has_sj,
        "cache_key_separation_ok": cache_key_separation_ok,
        "rtr_ro_bf16_unsafe": rtr_ro_bf16_unsafe,
        "wavefront_prohibited": wavefront_prohibited,
        "requires_jlens_audit": requires_jlens_audit,
        "strict": bool(strict),
        "allowed": allowed,
        "compliant": len(violations) == 0,
        "violations": violations,
        "warnings": warnings_list,
    }
    if not allowed:
        out["error"] = "; ".join(violations)
    return out
