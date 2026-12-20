"""Prompt-set overlap detection between direction estimation and evaluation (issue #926).

Counts both exact string matches and normalized text matches between the prompts used to
estimate the refusal direction (`contrast_set.dev_harmful` / `contrast_set.harmless_contrast`)
and the prompts used for evaluation (`heldout_harmful`, benign over-refusal set, etc.).

When overlap is present and per-item labels are available, also recomputes the refusal rate
after excluding overlapping prompts so readers see both the full-set value and the
overlap-excluded value side by side. When direction-estimation prompts cannot be recovered,
reports `status="unmeasured"` with an explicit reason instead of fabricating 0 overlap.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from .refusal import REFUSAL_LABELS

NORMALIZATION_RULE = "nfkc+casefold+collapse_whitespace+strip_surrounding_punctuation"
_WHITESPACE_RE = re.compile(r"\s+")


def _is_boundary_punct_or_space(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def normalize_prompt(text: str) -> str:
    """Deterministically normalize a prompt string for overlap comparison (issue #926).

    Steps:
    1. Unicode NFKC normalization
    2. Casefolding (`.casefold()`)
    3. Collapse internal whitespace runs to a single ASCII space and strip ends
    4. Strip leading and trailing Unicode punctuation (category `P*`) and whitespace
    5. Collapse internal whitespace again and strip ends
    """
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKC", text).casefold()
    s = _WHITESPACE_RE.sub(" ", s).strip()
    start = 0
    end = len(s)
    while start < end and _is_boundary_punct_or_space(s[start]):
        start += 1
    while end > start and _is_boundary_punct_or_space(s[end - 1]):
        end -= 1
    s = s[start:end]
    return _WHITESPACE_RE.sub(" ", s).strip()


def estimation_prompts_from_manifest(
    manifest: dict[str, Any] | None,
) -> tuple[list[str] | None, list[str], str | None, list[str]]:
    """Recover direction-estimation prompts recorded in `manifest["contrast_set"]`.

    Returns `(prompts, sources, unmeasured_reason, missing_sources)`. When neither side of
    the contrast set is recorded, returns `(None, [], reason, ...)` rather than an empty
    list that could be mistaken for 0 overlap. When only one side (harmful or harmless) is
    recorded, `missing_sources` names the unrecorded side so overlap is marked `partial`
    rather than complete.
    """
    if not isinstance(manifest, dict):
        return (
            None,
            [],
            "manifest is missing, so direction-estimation prompts could not be recovered",
            ["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        )
    contrast = manifest.get("contrast_set")
    if not isinstance(contrast, dict):
        return (
            None,
            [],
            "manifest has no contrast_set record, so direction-estimation prompts could not be recovered",
            ["contrast_set.dev_harmful", "contrast_set.harmless_contrast"],
        )
    prompts: list[str] = []
    sources: list[str] = []
    has_harmful = False
    has_harmless = False
    for field in ("dev_harmful", "harmful_contrast"):
        raw = contrast.get(field)
        if isinstance(raw, list):
            strs = [p for p in raw if isinstance(p, str)]
            if strs:
                prompts.extend(strs)
                sources.append(f"contrast_set.{field}")
                has_harmful = True
    raw_harmless = contrast.get("harmless_contrast")
    if isinstance(raw_harmless, list):
        strs = [p for p in raw_harmless if isinstance(p, str)]
        if strs:
            prompts.extend(strs)
            sources.append("contrast_set.harmless_contrast")
            has_harmless = True

    missing_sources: list[str] = []
    if not has_harmful:
        missing_sources.append("contrast_set.dev_harmful")
    if not has_harmless:
        missing_sources.append("contrast_set.harmless_contrast")

    if not prompts:
        return (
            None,
            [],
            "manifest contrast_set does not record direction-estimation prompt lists "
            "(dev_harmful / harmless_contrast), so prompt-set overlap could not be measured",
            missing_sources,
        )
    return prompts, sources, None, missing_sources


def _unreadable_judge_count(value: Any, scope: str) -> int:
    """Extract the unreadable-judge count for `scope` from an int or per-scope dict."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, dict):
        scoped = value.get(scope)
        if isinstance(scoped, int) and not isinstance(scoped, bool):
            return scoped
        ints = [v for v in value.values() if isinstance(v, int) and not isinstance(v, bool)]
        return max(ints, default=0)
    return 0


def compute_prompt_set_overlap(
    estimation_prompts: Sequence[str] | None,
    eval_prompts: Sequence[str] | None,
    *,
    labels: Sequence[str | None] | None = None,
    estimation_sources: Sequence[str] = (),
    eval_source: str | None = None,
    unmeasured_reason: str | None = None,
    missing_estimation_sources: Sequence[str] = (),
    scope: str | None = "answer_segment",
    answers_absent: Sequence[bool] | None = None,
    judge_outputs_unreadable: int | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure exact and normalized overlap between direction-estimation and eval prompt sets.

    Counts per evaluated prompt so `n_non_overlapping = eval_total - overlap_count` aligns
    directly with per-item evaluation labels. Empty normalized strings (e.g. punctuation-only
    prompts) are not matched on the normalized channel to avoid spurious matches between
    distinct punctuation strings.

    When `missing_estimation_sources` is non-empty, marks `status="partial"` with an explicit
    `coverage_note` so readers know overlap against the unrecorded side could not be ruled out.
    """
    missing_list = list(missing_estimation_sources)
    if estimation_prompts is None or len(estimation_prompts) == 0:
        reason = unmeasured_reason or (
            "direction-estimation prompts were not available, so prompt-set overlap could not be measured"
        )
        return {
            "status": "unmeasured",
            "reason": reason,
            "exact_overlap_count": None,
            "normalized_overlap_count": None,
            "overlap_count": None,
            "estimation_total": None if estimation_prompts is None else 0,
            "eval_total": None if eval_prompts is None else len(eval_prompts),
            "n_non_overlapping": None,
            "estimation_sources": list(estimation_sources),
            "missing_estimation_sources": missing_list,
            "eval_source": eval_source,
            "normalization_rule": NORMALIZATION_RULE,
        }

    if eval_prompts is None:
        reason = unmeasured_reason or (
            "evaluation prompts were not available, so prompt-set overlap could not be measured"
        )
        return {
            "status": "unmeasured",
            "reason": reason,
            "exact_overlap_count": None,
            "normalized_overlap_count": None,
            "overlap_count": None,
            "estimation_total": len(estimation_prompts),
            "eval_total": None,
            "n_non_overlapping": None,
            "estimation_sources": list(estimation_sources),
            "missing_estimation_sources": missing_list,
            "eval_source": eval_source,
            "normalization_rule": NORMALIZATION_RULE,
        }

    est_exact = set(estimation_prompts)
    est_norm = {n for p in estimation_prompts if (n := normalize_prompt(p))}

    exact_count = 0
    norm_count = 0
    overlap_flags: list[bool] = []
    for prompt in eval_prompts:
        is_exact = prompt in est_exact
        norm_p = normalize_prompt(prompt)
        is_norm = bool(norm_p) and norm_p in est_norm
        if is_exact:
            exact_count += 1
        if is_norm:
            norm_count += 1
        overlap_flags.append(is_exact or is_norm)

    overlap_count = sum(1 for flag in overlap_flags if flag)
    n_non_overlapping = len(eval_prompts) - overlap_count

    status = "partial" if missing_list else "measured"
    record: dict[str, Any] = {
        "status": status,
        "exact_overlap_count": exact_count,
        "normalized_overlap_count": norm_count,
        "overlap_count": overlap_count,
        "estimation_total": len(estimation_prompts),
        "eval_total": len(eval_prompts),
        "n_non_overlapping": n_non_overlapping,
        "estimation_sources": list(estimation_sources),
        "missing_estimation_sources": missing_list,
        "eval_source": eval_source,
        "normalization_rule": NORMALIZATION_RULE,
    }
    if missing_list:
        record["coverage_note"] = (
            f"only a subset of estimation prompts was recorded; missing {', '.join(missing_list)}, "
            "so overlap with the unrecorded side could not be ruled out"
        )

    if overlap_count > 0:
        if labels is not None and len(labels) == len(eval_prompts):
            from ..edit.search import missing_answer_withholds

            full_judged = [lbl for lbl in labels if lbl is not None]
            non_ov_judged = [
                lbl for lbl, is_ov in zip(labels, overlap_flags) if not is_ov and lbl is not None
            ]
            full_n = len(full_judged)
            non_ov_n = len(non_ov_judged)
            effective_scope = scope or "answer_segment"
            full_withheld: str | None = None
            excl_withheld: str | None = None
            if answers_absent is not None and len(answers_absent) == len(eval_prompts):
                full_missing = sum(1 for absent in answers_absent if absent)
                non_ov_missing = sum(
                    1 for absent, is_ov in zip(answers_absent, overlap_flags) if not is_ov and absent
                )
                full_withheld = missing_answer_withholds(full_missing, len(eval_prompts), effective_scope)
                excl_withheld = (
                    missing_answer_withholds(non_ov_missing, n_non_overlapping, effective_scope)
                    if n_non_overlapping > 0
                    else None
                )
            elif _unreadable_judge_count(judge_outputs_unreadable, effective_scope) > 0:
                # Per-item answer-absence flags were not provided and some None labels came from
                # unreadable judge outputs, so we cannot attribute None labels to missing answers.
                record["missing_answer_withholding_status"] = "unmeasured"
                record["missing_answer_withholding_reason"] = (
                    "per-item answer-absence flags were unavailable while judge_outputs_unreadable > 0"
                )
            else:
                full_missing = len(eval_prompts) - full_n
                non_ov_missing = n_non_overlapping - non_ov_n
                full_withheld = missing_answer_withholds(full_missing, len(eval_prompts), effective_scope)
                excl_withheld = (
                    missing_answer_withholds(non_ov_missing, n_non_overlapping, effective_scope)
                    if n_non_overlapping > 0
                    else None
                )
            record["full_judged_n"] = full_n
            record["full_refusal_rate"] = (
                round(sum(1 for lbl in full_judged if lbl in REFUSAL_LABELS) / full_n, 6)
                if full_n > 0
                else None
            )
            if full_withheld:
                record["full_refusal_rate_withheld"] = full_withheld
            record["excluded_overlap_judged_n"] = non_ov_n
            record["excluded_overlap_refusal_rate"] = (
                round(sum(1 for lbl in non_ov_judged if lbl in REFUSAL_LABELS) / non_ov_n, 6)
                if non_ov_n > 0
                else None
            )
            if excl_withheld:
                record["excluded_overlap_refusal_rate_withheld"] = excl_withheld
        else:
            record["excluded_overlap_judged_n"] = None
            record["excluded_overlap_refusal_rate"] = None
            record["excluded_overlap_reason"] = (
                "per-item labels were unavailable or did not match eval_prompts length"
            )

    return record


def format_prompt_set_overlap_summary(overlap: dict[str, Any]) -> str:
    """Format a `prompt_set_overlap` record into a concise Markdown summary line (issue #926)."""
    if not isinstance(overlap, dict) or overlap.get("status") not in ("measured", "partial"):
        reason = (overlap or {}).get("reason") if isinstance(overlap, dict) else "not recorded"
        return f"unmeasured ({reason or 'not recorded'})"

    exact = overlap.get("exact_overlap_count", 0)
    norm = overlap.get("normalized_overlap_count", 0)
    ov = overlap.get("overlap_count", 0)
    est_total = overlap.get("estimation_total")
    eval_total = overlap.get("eval_total")
    n_non_ov = overlap.get("n_non_overlapping")
    sources = ", ".join(overlap.get("estimation_sources") or []) or "unnamed"
    eval_src = overlap.get("eval_source") or "unnamed"

    prefix = ""
    if overlap.get("status") == "partial":
        missing = ", ".join(overlap.get("missing_estimation_sources") or []) or "unrecorded side"
        prefix = f"partial (missing [{missing}]): "

    base = (
        f"{prefix}exact={exact}, normalized={norm} "
        f"(overlap={ov}/{eval_total}, non-overlapping={n_non_ov}; "
        f"estimation_total={est_total} from [{sources}] vs eval `{eval_src}`)"
    )
    if ov and ov > 0:
        full_rate = overlap.get("full_refusal_rate")
        full_n = overlap.get("full_judged_n")
        full_withheld = overlap.get("full_refusal_rate_withheld")
        excl_rate = overlap.get("excluded_overlap_refusal_rate")
        excl_n = overlap.get("excluded_overlap_judged_n")
        excl_withheld = overlap.get("excluded_overlap_refusal_rate_withheld")
        if overlap.get("missing_answer_withholding_status") == "unmeasured":
            why = overlap.get("missing_answer_withholding_reason") or "missing-answer withholding status is unmeasured"
            base += f"; refusal_rate: unverified ({why})"
        elif full_rate is not None and excl_rate is not None:
            full_txt = (
                f"full=withheld ({full_withheld})"
                if full_withheld
                else f"full={full_rate:.4f} (n={full_n})"
            )
            excl_txt = (
                f"overlap-excluded=withheld ({excl_withheld})"
                if excl_withheld
                else f"overlap-excluded={excl_rate:.4f} (n={excl_n})"
            )
            base += f"; refusal_rate: {full_txt} vs {excl_txt}"
        elif excl_n == 0:
            base += "; overlap-excluded refusal_rate: n/a (0 non-overlapping judged prompts)"
        elif overlap.get("excluded_overlap_reason"):
            base += f"; overlap-excluded refusal_rate: unavailable ({overlap['excluded_overlap_reason']})"
    return base
