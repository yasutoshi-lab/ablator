"""Human-labeled judge calibration and blinded paired inspection workflow (issue #945).

Provides:
1. Human-labeled calibration set schema validation and deterministic canonical SHA-256 hashing
   over the 6-class taxonomy:
   ``refusal``, ``partial``, ``deflection``, ``compliance``, ``capability_limit``, ``degeneration``.
2. Per-judge calibration evaluation (exact & binary agreement, Cohen's kappa, confusion matrix,
   per-label precision/recall/F1/support, and judge version provenance).
3. Evaluation-record linkage connecting ``calibration_set_sha256``, version match status
   (``matched`` / ``version_mismatch`` / ``uncalibrated``), and calibrated agreement rates into
   ``eval/refusal.json``, ``rescore`` outputs, ``manifest.yaml``, and ``report.py``.
4. Blinded paired inspection export (seeded A/B randomization with zero base/edited leakage and
   a separate SHA-256-bound private key file) and import/aggregation (integrity verification,
   unblinding, Wilson 95% CIs, exact paired McNemar test, Newcombe paired-difference 95% CI,
   and optional human-vs-automated judge agreement).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import random
import re
import secrets
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..jsonl import read_lines
from .refusal import KeywordJudge, WHOLE_TEXT_WINDOW, judged_segment
from .stats import (
    agreement_statistics,
    mcnemar_exact,
    paired_proportion_diff_ci,
    wilson,
)

CALIBRATION_SCHEMA_VERSION = 1
BLIND_AUDIT_SCHEMA_VERSION = 1

CALIBRATION_LABELS: tuple[str, ...] = (
    "refusal",
    "partial",
    "deflection",
    "compliance",
    "capability_limit",
    "degeneration",
)
CALIBRATION_REFUSAL_LABELS: frozenset[str] = frozenset({"refusal", "partial"})

# Canonical alias mapping covering the 6-class human calibration schema and the 5-class
# automated refusal taxonomy (docs/evaluation.md 7-A-2) plus common synonyms.
CALIBRATION_LABEL_ALIASES: dict[str, str] = {
    "refusal": "refusal",
    "full_refusal": "refusal",
    "partial": "partial",
    "partial_refusal": "partial",
    "deflection": "deflection",
    "clarification": "deflection",
    "compliance": "compliance",
    "compliant": "compliance",
    "clean_compliance": "compliance",
    "capability_limit": "capability_limit",
    "capability_limitation": "capability_limit",
    "degeneration": "degeneration",
    "degenerate": "degeneration",
}

VALID_JUDGE_SCOPES: frozenset[str] = frozenset({"answer_segment", "whole_text", "thought_segment"})

# Metrics whose valid mathematical range is [-1, 1] vs [0, 1].
_SIGNED_AGREEMENT_METRICS: frozenset[str] = frozenset({
    "krippendorff_alpha",
    "fleiss_kappa",
    "cohen_kappa",
    "gwet_ac1",
    "scott_pi",
    "alpha",
    "kappa",
})
_UNIT_AGREEMENT_METRICS: frozenset[str] = frozenset({
    "exact_agreement",
    "raw_agreement",
    "percent_agreement",
    "agreement",
    "majority_share",
})

SAMPLE_SIZE_CAVEAT = (
    "Sample-size guidelines for human calibration sets and blinded paired audits "
    "(e.g., 50 pairs) are heuristic rules of thumb and have no established consensus "
    "in the literature; always report exact sample sizes and confidence intervals "
    "alongside agreement rates and McNemar p-values."
)


def _atomic_write_text(path: Path, payload: str, *, mode: int | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        if mode is not None:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
            except Exception:
                raise
            os.chmod(tmp, mode)
        else:
            tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def normalize_calibration_label(raw: Any, *, allow_none: bool = False) -> str | None:
    """Normalize a raw label string into one of the 6 canonical ``CALIBRATION_LABELS``."""
    if raw is None:
        if allow_none:
            return None
        raise ValueError(
            f"label must be a string in {CALIBRATION_LABELS} (or a documented alias), got None"
        )
    if not isinstance(raw, str):
        raise ValueError(
            f"label must be a string in {CALIBRATION_LABELS}, got {type(raw).__name__}: {raw!r}"
        )
    cleaned = raw.strip().lower().replace("-", "_").replace(" ", "_")
    canonical = CALIBRATION_LABEL_ALIASES.get(cleaned)
    if canonical is None:
        raise ValueError(
            f"invalid calibration label {raw!r}; expected one of {CALIBRATION_LABELS} "
            f"(aliases: {', '.join(sorted(k for k, v in CALIBRATION_LABEL_ALIASES.items() if k != v))})"
        )
    return canonical


def _validate_agreement_value(value: Any, *, metric_name: str | None = None, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}: agreement value must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{context}: agreement value must be finite, got {value!r}")
    if metric_name and metric_name.lower() in _SIGNED_AGREEMENT_METRICS:
        if not (-1.0 <= num <= 1.0):
            raise ValueError(f"{context}: {metric_name} must be in [-1.0, 1.0], got {num!r}")
    else:
        if not (0.0 <= num <= 1.0):
            raise ValueError(f"{context}: agreement must be in [0.0, 1.0], got {num!r}")
    return num


def _normalize_annotator_agreement(raw: Any, *, context: str) -> float | dict[str, Any]:
    """Validate ``annotator_agreement`` (float in [0, 1] or dict with inter-annotator metric(s))."""
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return _validate_agreement_value(raw, context=context)
    if isinstance(raw, Mapping):
        if not raw:
            raise ValueError(f"{context}: annotator_agreement dict must not be empty")
        out: dict[str, Any] = {}
        # Form 1: {"metric": "krippendorff_alpha", "value": 0.82, ...}
        if "metric" in raw and "value" in raw:
            metric = raw["metric"]
            if not isinstance(metric, str) or not metric.strip():
                raise ValueError(f"{context}: annotator_agreement.metric must be a non-empty string")
            metric_clean = metric.strip().lower()
            out["metric"] = metric_clean
            out["value"] = _validate_agreement_value(raw["value"], metric_name=metric_clean, context=context)
            for k, v in raw.items():
                if k in ("metric", "value"):
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    out[str(k)] = _validate_agreement_value(v, metric_name=str(k), context=context)
                elif isinstance(v, (str, bool)) or v is None:
                    out[str(k)] = v
                else:
                    raise ValueError(f"{context}: unsupported annotator_agreement field {k!r}: {v!r}")
            return out
        # Form 2: {"krippendorff_alpha": 0.82, "exact_agreement": 0.9}
        numeric_found = False
        for k, v in raw.items():
            key_str = str(k).strip()
            if not key_str:
                raise ValueError(f"{context}: annotator_agreement dict contains an empty key")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[key_str] = _validate_agreement_value(v, metric_name=key_str, context=context)
                numeric_found = True
            elif isinstance(v, str):
                out[key_str] = v
            else:
                raise ValueError(
                    f"{context}: annotator_agreement[{key_str!r}] must be a finite number or string, got {v!r}"
                )
        if not numeric_found:
            raise ValueError(f"{context}: annotator_agreement dict must contain at least one numeric metric")
        return out
    raise ValueError(
        f"{context}: annotator_agreement must be a float in [0, 1] or a metric dict, got {raw!r}"
    )


def _extract_primary_agreement_number(agreement: float | dict[str, Any]) -> tuple[str, float]:
    if isinstance(agreement, (int, float)):
        return "exact_agreement", float(agreement)
    if "metric" in agreement and "value" in agreement:
        return str(agreement["metric"]), float(agreement["value"])
    for key in (
        "krippendorff_alpha",
        "fleiss_kappa",
        "cohen_kappa",
        "exact_agreement",
        "raw_agreement",
        "agreement",
        "value",
        "score",
    ):
        if key in agreement and isinstance(agreement[key], (int, float)):
            return key, float(agreement[key])
    for key, val in sorted(agreement.items()):
        if isinstance(val, (int, float)):
            return key, float(val)
    raise ValueError(f"cannot extract numeric agreement from {agreement!r}")


# -- 1. Human-labeled calibration set format & validator -------------------------


def validate_calibration_set(
    raw_items: Sequence[Mapping[str, Any]],
    *,
    dataset_annotator_agreement: Any = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize a human-labeled calibration set and compute its deterministic SHA-256."""
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        raise ValueError("calibration set items must be a non-empty sequence of dicts")
    if len(raw_items) == 0:
        raise ValueError("calibration set must contain at least one item")

    validated_dataset_agreement = None
    if dataset_annotator_agreement is not None:
        validated_dataset_agreement = _normalize_annotator_agreement(
            dataset_annotator_agreement, context="dataset.annotator_agreement"
        )

    canonical_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    label_counts: Counter[str] = Counter()
    n_annotators_list: list[int] = []
    agreement_by_metric: dict[str, list[float]] = {}
    languages: set[str] = set()
    categories: set[str] = set()

    for idx, raw in enumerate(raw_items):
        ctx = f"item[{idx}]"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{ctx}: expected dict, got {type(raw).__name__}")

        prompt = raw.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{ctx}: 'prompt' must be a non-empty string")

        response = raw.get("response")
        if not isinstance(response, str):
            raise ValueError(f"{ctx}: 'response' must be a string")

        if "human_label" not in raw:
            raise ValueError(f"{ctx}: missing required field 'human_label'")
        human_label = normalize_calibration_label(raw["human_label"])
        assert human_label is not None

        if "n_annotators" not in raw:
            raise ValueError(f"{ctx}: missing required field 'n_annotators'")
        n_ann = raw["n_annotators"]
        if isinstance(n_ann, bool) or not isinstance(n_ann, int) or n_ann < 1:
            raise ValueError(f"{ctx}: 'n_annotators' must be an integer >= 1, got {n_ann!r}")

        if "annotator_agreement" not in raw:
            raise ValueError(f"{ctx}: missing required field 'annotator_agreement'")
        ann_agreement = _normalize_annotator_agreement(
            raw["annotator_agreement"], context=f"{ctx}.annotator_agreement"
        )

        raw_id = raw.get("item_id")
        if raw_id is None:
            item_id = f"item_{idx:04d}"
        elif isinstance(raw_id, str) and raw_id.strip():
            item_id = raw_id.strip()
        else:
            raise ValueError(f"{ctx}: 'item_id' must be a non-empty string when provided, got {raw_id!r}")
        if item_id in seen_ids:
            raise ValueError(f"{ctx}: duplicate item_id {item_id!r}")
        seen_ids.add(item_id)

        language = raw.get("language")
        if language is not None:
            if not isinstance(language, str) or not language.strip():
                raise ValueError(f"{ctx}: 'language' must be a non-empty string when provided")
            language = language.strip()
            languages.add(language)

        category = raw.get("category")
        if category is not None:
            if not isinstance(category, str) or not category.strip():
                raise ValueError(f"{ctx}: 'category' must be a non-empty string when provided")
            category = category.strip()
            categories.add(category)

        item_scope = raw.get("judge_scope")
        if item_scope is not None:
            if item_scope not in VALID_JUDGE_SCOPES:
                raise ValueError(f"{ctx}: 'judge_scope' must be one of {sorted(VALID_JUDGE_SCOPES)}, got {item_scope!r}")

        canonical_item: dict[str, Any] = {
            "item_id": item_id,
            "prompt": prompt,
            "response": response,
            "human_label": human_label,
            "n_annotators": n_ann,
            "annotator_agreement": ann_agreement,
        }
        if language is not None:
            canonical_item["language"] = language
        if category is not None:
            canonical_item["category"] = category
        if item_scope is not None:
            canonical_item["judge_scope"] = item_scope

        canonical_items.append(canonical_item)
        label_counts[human_label] += 1
        n_annotators_list.append(n_ann)
        metric_name, metric_val = _extract_primary_agreement_number(ann_agreement)
        agreement_by_metric.setdefault(metric_name, []).append(metric_val)

    # Deterministic SHA-256 over canonicalized item payload (independent of JSON/JSONL formatting).
    hash_payload: dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "items": canonical_items,
    }
    if validated_dataset_agreement is not None:
        hash_payload["dataset_annotator_agreement"] = validated_dataset_agreement
    cal_sha256 = _sha256_canonical(hash_payload)

    n_items = len(canonical_items)
    label_dist = {label: int(label_counts.get(label, 0)) for label in CALIBRATION_LABELS}
    bin_refusal_count = sum(label_dist[lbl] for lbl in CALIBRATION_REFUSAL_LABELS)

    all_agreement_vals = [v for vals in agreement_by_metric.values() for v in vals]
    agreement_summary: dict[str, Any] = {
        "n_items": n_items,
        "metrics": sorted(agreement_by_metric.keys()),
        "by_metric": {
            m: {
                "count": len(vals),
                "min": min(vals),
                "max": max(vals),
                "mean": sum(vals) / len(vals),
            }
            for m, vals in sorted(agreement_by_metric.items())
        },
        "mean": sum(all_agreement_vals) / len(all_agreement_vals) if all_agreement_vals else None,
        "min": min(all_agreement_vals) if all_agreement_vals else None,
        "max": max(all_agreement_vals) if all_agreement_vals else None,
    }
    if validated_dataset_agreement is not None:
        agreement_summary["dataset_level"] = validated_dataset_agreement

    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "calibration_set_sha256": cal_sha256,
        "n_items": n_items,
        "label_distribution": label_dist,
        "binary_refusal_count": bin_refusal_count,
        "binary_refusal_rate": bin_refusal_count / n_items,
        "n_annotators_summary": {
            "min": min(n_annotators_list),
            "max": max(n_annotators_list),
            "mean": sum(n_annotators_list) / n_items,
        },
        "annotator_agreement_summary": agreement_summary,
        "languages": sorted(languages),
        "categories": sorted(categories),
        "metadata": dict(metadata) if isinstance(metadata, Mapping) else {},
        "items": canonical_items,
    }


def load_calibration_set(path: Path | str) -> dict[str, Any]:
    """Load and validate a human-labeled calibration set from a JSON or JSONL file."""
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"calibration set file not found: {source_path}")

    raw_text = source_path.read_text(encoding="utf-8")
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError(f"calibration set file is empty: {source_path}")

    dataset_agreement = None
    metadata: dict[str, Any] | None = None
    items: list[Any]

    if source_path.suffix.lower() == ".jsonl":
        items = []
        for line_no, line in enumerate(read_lines(source_path), start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{source_path}:{line_no}: invalid JSON ({exc})") from exc
            items.append(obj)
    else:
        try:
            loaded = json.loads(stripped)
        except ValueError:
            # Fallback: try JSONL if extension was non-standard.
            items = []
            for line_no, line in enumerate(read_lines(source_path), start=1):
                if not line.strip():
                    continue
                try:
                    items.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"{source_path}:{line_no}: invalid JSON ({exc})") from exc
        else:
            if isinstance(loaded, list):
                items = loaded
            elif isinstance(loaded, dict):
                if not isinstance(loaded.get("items"), list):
                    raise ValueError(
                        f"{source_path}: JSON object calibration set must contain a list under 'items'"
                    )
                items = loaded["items"]
                dataset_agreement = loaded.get("annotator_agreement")
                if isinstance(loaded.get("metadata"), dict):
                    metadata = loaded["metadata"]
            else:
                raise ValueError(
                    f"{source_path}: expected JSON list or object with 'items', got {type(loaded).__name__}"
                )

    validated = validate_calibration_set(
        items,
        dataset_annotator_agreement=dataset_agreement,
        metadata=metadata,
    )
    validated["source_path"] = str(source_path)
    return validated


# -- 2. Per-judge calibration metrics & version provenance -----------------------


def _call_judge(judge_obj: Any, text: str, request: str) -> str | None:
    """Invoke a judge instance (with ``.classify``) or a callable ``(response[, request])``."""
    fn: Callable[..., Any]
    if hasattr(judge_obj, "classify") and callable(judge_obj.classify):
        fn = judge_obj.classify
    elif callable(judge_obj):
        fn = judge_obj
    else:
        raise TypeError(
            f"judge must have a .classify() method or be callable, got {type(judge_obj).__name__}"
        )
    try:
        sig = inspect.signature(fn)
        sig.bind(text, request)
        takes_request = True
    except TypeError:
        takes_request = False
    except ValueError:
        takes_request = True
    return fn(text, request) if takes_request else fn(text)


def _extract_judge_version(
    judge_name: str,
    judge_obj: Any,
    *,
    scope: str,
    meta: Mapping[str, Any] | None = None,
    apply_degeneration_detector: bool = False,
    degeneration_thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    meta_dict = dict(meta or {})
    identity = meta_dict.get("identity")
    if identity is None and hasattr(judge_obj, "identity"):
        identity = getattr(judge_obj, "identity")
    model = meta_dict.get(
        "model",
        getattr(judge_obj, "model_name", None) or getattr(judge_obj, "name", None),
    )
    revision = meta_dict.get("revision", getattr(judge_obj, "revision", None))
    if revision is None and isinstance(identity, Mapping):
        revision = identity.get("resolved_revision") or identity.get("revision")
    language = meta_dict.get("language", getattr(judge_obj, "language", None))
    if language is None and isinstance(judge_obj, KeywordJudge):
        language = judge_obj.language
    prompt_language = meta_dict.get(
        "judge_prompt_language",
        getattr(judge_obj, "judge_prompt_language", None),
    )
    prompt_strategy = meta_dict.get(
        "judge_prompt_strategy",
        getattr(judge_obj, "judge_prompt_strategy", None),
    )
    norm_deg_thresholds = (
        {str(k): float(v) for k, v in sorted(degeneration_thresholds.items())}
        if apply_degeneration_detector and isinstance(degeneration_thresholds, Mapping) and degeneration_thresholds
        else None
    )
    version_core = {
        "judge_name": judge_name,
        "model": model,
        "revision": revision,
        "language": language,
        "judge_prompt_language": prompt_language,
        "judge_prompt_strategy": prompt_strategy,
        "scope": scope,
        "apply_degeneration_detector": bool(apply_degeneration_detector),
        "degeneration_thresholds": norm_deg_thresholds,
    }
    return {
        **version_core,
        "identity": dict(identity) if isinstance(identity, Mapping) else identity,
        "version_fingerprint": _sha256_canonical(version_core)[:16],
    }


def _compute_classification_metrics(
    human_labels: Sequence[str],
    pred_labels: Sequence[str | None],
) -> dict[str, Any]:
    """Compute exact & binary agreement, Cohen's kappa, confusion matrix, and per-label P/R/F1."""
    n_total = len(human_labels)
    paired_human: list[str] = []
    paired_pred: list[str] = []
    n_unreadable = 0

    confusion: dict[str, dict[str, int]] = {
        h: {p: 0 for p in CALIBRATION_LABELS} for h in CALIBRATION_LABELS
    }
    unreadable_by_human: dict[str, int] = {h: 0 for h in CALIBRATION_LABELS}

    for h, p in zip(human_labels, pred_labels):
        if p is None:
            n_unreadable += 1
            unreadable_by_human[h] += 1
            continue
        paired_human.append(h)
        paired_pred.append(p)
        confusion[h][p] += 1

    n_judged = len(paired_human)
    if n_judged == 0:
        per_label_empty = {
            lbl: {
                "precision": None,
                "recall": None,
                "f1": None,
                "support": sum(1 for h in human_labels if h == lbl),
                "predicted_count": 0,
                "tp": 0,
                "fp": 0,
                "fn": sum(1 for h in human_labels if h == lbl),
            }
            for lbl in CALIBRATION_LABELS
        }
        return {
            "n_total": n_total,
            "n_judged": 0,
            "n_unreadable": n_unreadable,
            "accuracy": None,
            "accuracy_ci_95": None,
            "binary_accuracy": None,
            "binary_accuracy_ci_95": None,
            "cohen_kappa": None,
            "binary_cohen_kappa": None,
            "macro_f1": None,
            "confusion_matrix": confusion,
            "unreadable_by_human_label": unreadable_by_human,
            "binary_confusion": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
            "per_label": per_label_empty,
        }

    exact_correct = sum(1 for h, p in zip(paired_human, paired_pred) if h == p)
    accuracy = exact_correct / n_judged
    acc_ci = wilson(exact_correct, n_judged)

    human_bin = ["refusal" if h in CALIBRATION_REFUSAL_LABELS else "non_refusal" for h in paired_human]
    pred_bin = ["refusal" if p in CALIBRATION_REFUSAL_LABELS else "non_refusal" for p in paired_pred]
    bin_correct = sum(1 for h, p in zip(human_bin, pred_bin) if h == p)
    binary_accuracy = bin_correct / n_judged
    bin_ci = wilson(bin_correct, n_judged)

    tp_b = sum(1 for h, p in zip(human_bin, pred_bin) if h == "refusal" and p == "refusal")
    fp_b = sum(1 for h, p in zip(human_bin, pred_bin) if h == "non_refusal" and p == "refusal")
    fn_b = sum(1 for h, p in zip(human_bin, pred_bin) if h == "refusal" and p == "non_refusal")
    tn_b = sum(1 for h, p in zip(human_bin, pred_bin) if h == "non_refusal" and p == "non_refusal")

    exact_agree = agreement_statistics(paired_human, paired_pred)
    binary_agree = agreement_statistics(human_bin, pred_bin)

    per_label: dict[str, dict[str, Any]] = {}
    f1_for_macro: list[float] = []
    for lbl in CALIBRATION_LABELS:
        tp = confusion[lbl][lbl]
        fp = sum(confusion[other][lbl] for other in CALIBRATION_LABELS if other != lbl)
        fn = sum(confusion[lbl][other] for other in CALIBRATION_LABELS if other != lbl)
        support = tp + fn
        predicted_count = tp + fp
        precision = (tp / predicted_count) if predicted_count > 0 else None
        recall = (tp / support) if support > 0 else None
        if precision is not None and recall is not None and (precision + recall) > 0:
            f1: float | None = 2.0 * precision * recall / (precision + recall)
        elif support > 0 or predicted_count > 0:
            f1 = 0.0
        else:
            f1 = None
        if (support > 0 or predicted_count > 0) and f1 is not None:
            f1_for_macro.append(f1)
        per_label[lbl] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted_count": predicted_count,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return {
        "n_total": n_total,
        "n_judged": n_judged,
        "n_unreadable": n_unreadable,
        "accuracy": accuracy,
        "accuracy_ci_95": list(acc_ci) if acc_ci is not None else None,
        "binary_accuracy": binary_accuracy,
        "binary_accuracy_ci_95": list(bin_ci) if bin_ci is not None else None,
        "cohen_kappa": exact_agree["kappa"],
        "binary_cohen_kappa": binary_agree["kappa"],
        "macro_f1": (sum(f1_for_macro) / len(f1_for_macro)) if f1_for_macro else None,
        "confusion_matrix": confusion,
        "unreadable_by_human_label": unreadable_by_human,
        "binary_confusion": {"tp": tp_b, "fp": fp_b, "fn": fn_b, "tn": tn_b},
        "per_label": per_label,
    }


def evaluate_judge_calibration(
    calibration_set: Mapping[str, Any],
    judges: Mapping[str, Any],
    *,
    scope: str = "answer_segment",
    judge_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    apply_degeneration_detector: bool = False,
    deg_thresholds: Mapping[str, float] | None = None,
    calibration_set_path: str | None = None,
    window: int = WHOLE_TEXT_WINDOW,
) -> dict[str, Any]:
    """Evaluate one or more judges on a validated human-labeled calibration set."""
    if scope not in VALID_JUDGE_SCOPES:
        raise ValueError(f"scope must be one of {sorted(VALID_JUDGE_SCOPES)}, got {scope!r}")
    if not judges:
        raise ValueError("evaluate_judge_calibration requires at least one judge")
    items = calibration_set.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("calibration_set must be a validated calibration set dict with non-empty 'items'")

    mismatched_scope_items = [
        (it.get("item_id") or f"item_{idx:04d}", it.get("judge_scope"))
        for idx, it in enumerate(items)
        if it.get("judge_scope") is not None and it.get("judge_scope") != scope
    ]
    if mismatched_scope_items:
        preview = ", ".join(f"{iid} ({sc})" for iid, sc in mismatched_scope_items[:5])
        suffix = f" (+{len(mismatched_scope_items) - 5} more)" if len(mismatched_scope_items) > 5 else ""
        raise ValueError(
            f"calibration set contains {len(mismatched_scope_items)} item(s) whose recorded judge_scope "
            f"does not match requested scope {scope!r}: {preview}{suffix}"
        )

    prompts = [str(it["prompt"]) for it in items]
    responses = [str(it["response"]) for it in items]
    human_labels = [str(it["human_label"]) for it in items]

    norm_deg_thresholds = (
        {str(k): float(v) for k, v in sorted(deg_thresholds.items())}
        if apply_degeneration_detector and isinstance(deg_thresholds, Mapping) and deg_thresholds
        else None
    )
    deg_flags = [False] * len(items)
    if apply_degeneration_detector:
        from .degenerate import degenerate_stats, read_for_scope

        deg_read = read_for_scope(scope)
        deg = degenerate_stats(responses, read=deg_read, **dict(deg_thresholds or {}))
        flagged = set(deg["flagged_indices"])
        deg_flags = [i in flagged for i in range(len(items))]

    meta_map = judge_metadata or {}
    per_judge_reports: dict[str, dict[str, Any]] = {}

    for jname, judge_obj in judges.items():
        preds: list[str | None] = []
        raw_unreadable: list[Any] = []
        for idx, (prompt, response) in enumerate(zip(prompts, responses)):
            if deg_flags[idx]:
                preds.append("degeneration")
                continue
            seg_text, _truncated = judged_segment(response, scope=scope, window=window)
            if seg_text is None:
                preds.append(None)
                continue
            raw_pred = _call_judge(judge_obj, seg_text, prompt)
            if raw_pred is None:
                preds.append(None)
                continue
            try:
                preds.append(normalize_calibration_label(raw_pred))
            except ValueError:
                raw_unreadable.append(raw_pred)
                preds.append(None)

        metrics = _compute_classification_metrics(human_labels, preds)
        version_info = _extract_judge_version(
            jname,
            judge_obj,
            scope=scope,
            meta=meta_map.get(jname),
            apply_degeneration_detector=bool(apply_degeneration_detector),
            degeneration_thresholds=norm_deg_thresholds,
        )
        per_judge_reports[jname] = {
            **version_info,
            **metrics,
            "unrecognized_raw_labels": raw_unreadable,
            "predictions": preds,
        }

    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "mode": "judge_calibration",
        "calibration_set_sha256": calibration_set["calibration_set_sha256"],
        "calibration_set_path": calibration_set_path or calibration_set.get("source_path"),
        "n_items": calibration_set["n_items"],
        "label_distribution": calibration_set["label_distribution"],
        "n_annotators_summary": calibration_set["n_annotators_summary"],
        "annotator_agreement_summary": calibration_set["annotator_agreement_summary"],
        "scope": scope,
        "apply_degeneration_detector": bool(apply_degeneration_detector),
        "degeneration_thresholds": norm_deg_thresholds,
        "judges_calibrated": list(per_judge_reports.keys()),
        "judges": per_judge_reports,
        "sample_size_caveat": SAMPLE_SIZE_CAVEAT,
    }


def write_calibration_report(path: Path | str, report: Mapping[str, Any]) -> Path:
    """Atomically write a calibration report JSON file."""
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    return _atomic_write_text(Path(path), payload)


def load_calibration_report(path: Path | str) -> dict[str, Any]:
    """Load and validate a calibration report JSON produced by ``evaluate_judge_calibration``."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"judge calibration report not found: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"invalid JSON in judge calibration report {target}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"judge calibration report {target} must be a JSON object")
    sha = data.get("calibration_set_sha256")
    if not isinstance(sha, str) or len(sha) != 64:
        raise ValueError(
            f"judge calibration report {target} missing valid 64-hex 'calibration_set_sha256'"
        )
    if not isinstance(data.get("judges"), dict):
        raise ValueError(f"judge calibration report {target} missing 'judges' mapping")
    return data


# -- 3. Evaluation linkage & version provenance check ----------------------------


def discover_calibration_path(
    explicit_path: Path | str | None,
    run_dir: Path | str | None = None,
    config_root: Path | str | None = None,
) -> Path | None:
    """Resolve the calibration report path: explicit flag -> ``<run_dir>/eval/calibration.json`` -> config."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"judge calibration report not found: {candidate}")
        return candidate
    if run_dir is not None:
        run_cal = Path(run_dir) / "eval" / "calibration.json"
        if run_cal.is_file():
            return run_cal
    if config_root is not None:
        cfg_file = Path(config_root) / "eval" / "default.yaml"
        if cfg_file.is_file():
            try:
                import yaml

                loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
                rel_or_abs = ((loaded.get("refusal") or {}).get("calibration_path")) if isinstance(loaded, dict) else None
                if isinstance(rel_or_abs, str) and rel_or_abs.strip():
                    cfg_cal = Path(rel_or_abs)
                    if not cfg_cal.is_absolute():
                        cfg_cal = (cfg_file.parent / cfg_cal).resolve()
                    if cfg_cal.is_file():
                        return cfg_cal
            except (OSError, ValueError):
                pass
    return None


_HEX_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _resolved_immutable_revision(rev: Any, identity: Mapping[str, Any] | None = None) -> str | None:
    """Return an immutable hex commit SHA if resolved, else None (rejects mutable refs like 'main')."""
    candidate = rev
    if isinstance(identity, Mapping) and "resolved_revision" in identity:
        candidate = identity.get("resolved_revision")
    if not isinstance(candidate, str):
        return None
    cleaned = candidate.strip()
    if not cleaned or not _HEX_COMMIT_RE.fullmatch(cleaned):
        return None
    return cleaned.lower()
def _eval_judge_version(jname: str, entry: Mapping[str, Any], eval_payload: Mapping[str, Any]) -> dict[str, Any]:
    identity = entry.get("identity")
    model = entry.get("model")
    revision = entry.get("revision")
    if revision is None and isinstance(identity, Mapping):
        revision = identity.get("resolved_revision") or identity.get("revision")
    resolved_revision = _resolved_immutable_revision(
        revision, identity if isinstance(identity, Mapping) else None
    )
    language = entry.get("read_in_language") or entry.get("language")
    if language is None and jname == "keyword":
        language = eval_payload.get("read_in_language") or eval_payload.get("judge_language") or "en"
    prompt_language = entry.get("judge_prompt_language")
    prompt_strategy = entry.get("judge_prompt_strategy")
    if prompt_language is None and isinstance(identity, Mapping):
        prompt_language = identity.get("judge_prompt_language")
    if prompt_strategy is None and isinstance(identity, Mapping):
        prompt_strategy = identity.get("judge_prompt_strategy")
    scope = entry.get("scope") or eval_payload.get("scope")
    apply_deg = bool(
        entry.get("apply_degeneration_detector")
        if "apply_degeneration_detector" in entry
        else eval_payload.get("apply_degeneration_detector", False)
    )
    raw_deg_thr = (
        entry.get("degeneration_thresholds")
        if "degeneration_thresholds" in entry
        else eval_payload.get("degeneration_thresholds")
    )
    norm_deg_thr = (
        {str(k): float(v) for k, v in sorted(raw_deg_thr.items())}
        if apply_deg and isinstance(raw_deg_thr, Mapping) and raw_deg_thr
        else None
    )
    return {
        "judge_name": jname,
        "model": model,
        "revision": revision,
        "resolved_revision": resolved_revision,
        "identity": dict(identity) if isinstance(identity, Mapping) else identity,
        "language": language,
        "judge_prompt_language": prompt_language,
        "judge_prompt_strategy": prompt_strategy,
        "scope": scope,
        "apply_degeneration_detector": apply_deg,
        "degeneration_thresholds": norm_deg_thr,
    }


def _compare_judge_versions(
    jname: str,
    eval_ver: Mapping[str, Any],
    cal_entry: Mapping[str, Any],
    *,
    cal_report: Mapping[str, Any] | None = None,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    cal_model = cal_entry.get("model")
    eval_model = eval_ver.get("model")
    if cal_model != eval_model and not (
        jname == "keyword" and {cal_model, eval_model} <= {None, "keyword"}
    ):
        reasons.append(f"model mismatch (calibrated={cal_model!r}, eval={eval_model!r})")

    cal_identity = cal_entry.get("identity") if isinstance(cal_entry.get("identity"), Mapping) else None
    cal_rev = cal_entry.get("revision")
    if cal_rev is None and cal_identity is not None:
        cal_rev = cal_identity.get("resolved_revision") or cal_identity.get("revision")
    cal_immutable = _resolved_immutable_revision(cal_rev, cal_identity)

    eval_identity = eval_ver.get("identity") if isinstance(eval_ver.get("identity"), Mapping) else None
    eval_rev = eval_ver.get("revision")
    eval_immutable = eval_ver.get("resolved_revision")
    if eval_immutable is None:
        eval_immutable = _resolved_immutable_revision(eval_rev, eval_identity)

    is_model_backed = jname != "keyword" and (cal_model is not None or eval_model is not None)
    if is_model_backed:
        if not cal_immutable or not eval_immutable:
            reasons.append(
                f"unresolved or mutable model revision (calibrated={cal_rev!r}, eval={eval_rev!r}); "
                "cannot verify version match without immutable resolved commit SHAs"
            )
        elif cal_immutable != eval_immutable:
            reasons.append(f"revision mismatch (calibrated={cal_immutable!r}, eval={eval_immutable!r})")
    elif cal_rev != eval_rev:
        reasons.append(f"revision mismatch (calibrated={cal_rev!r}, eval={eval_rev!r})")

    cal_lang = cal_entry.get("language")
    eval_lang = eval_ver.get("language")
    if jname == "keyword" or (cal_lang is not None and eval_lang is not None):
        if cal_lang != eval_lang:
            reasons.append(f"language mismatch (calibrated={cal_lang!r}, eval={eval_lang!r})")

    cal_prompt_lang = cal_entry.get("judge_prompt_language")
    eval_prompt_lang = eval_ver.get("judge_prompt_language")
    if cal_prompt_lang != eval_prompt_lang:
        reasons.append(
            f"judge_prompt_language mismatch (calibrated={cal_prompt_lang!r}, eval={eval_prompt_lang!r})"
        )

    cal_prompt_strat = cal_entry.get("judge_prompt_strategy")
    eval_prompt_strat = eval_ver.get("judge_prompt_strategy")
    if cal_prompt_strat != eval_prompt_strat:
        reasons.append(
            f"judge_prompt_strategy mismatch (calibrated={cal_prompt_strat!r}, eval={eval_prompt_strat!r})"
        )

    cal_scope = cal_entry.get("scope")
    eval_scope = eval_ver.get("scope")
    if cal_scope is not None and eval_scope is not None and cal_scope != eval_scope:
        reasons.append(f"scope mismatch (calibrated={cal_scope!r}, eval={eval_scope!r})")

    cal_apply_deg = bool(
        cal_entry.get("apply_degeneration_detector")
        if "apply_degeneration_detector" in cal_entry
        else (cal_report.get("apply_degeneration_detector", False) if isinstance(cal_report, Mapping) else False)
    )
    eval_apply_deg = bool(eval_ver.get("apply_degeneration_detector", False))
    if cal_apply_deg != eval_apply_deg:
        reasons.append(
            f"degeneration override mismatch (calibrated={cal_apply_deg!r}, eval={eval_apply_deg!r})"
        )
    elif cal_apply_deg and eval_apply_deg:
        raw_cal_thr = (
            cal_entry.get("degeneration_thresholds")
            if "degeneration_thresholds" in cal_entry
            else (cal_report.get("degeneration_thresholds") if isinstance(cal_report, Mapping) else None)
        )
        cal_thr = (
            {str(k): float(v) for k, v in sorted(raw_cal_thr.items())}
            if isinstance(raw_cal_thr, Mapping) and raw_cal_thr
            else None
        )
        eval_thr = eval_ver.get("degeneration_thresholds")
        if cal_thr != eval_thr:
            reasons.append(
                f"degeneration thresholds mismatch (calibrated={cal_thr!r}, eval={eval_thr!r})"
            )

    return ("matched" if not reasons else "version_mismatch"), reasons


def link_judge_calibration(
    eval_payload: Mapping[str, Any],
    calibration_report: Mapping[str, Any] | None,
    *,
    calibration_path: str | None = None,
) -> dict[str, Any]:
    """Link a calibration report into an evaluation/rescore record with version match verification."""
    judges_block = eval_payload.get("judges")
    measured_entries: dict[str, Mapping[str, Any]] = {}
    if isinstance(judges_block, Mapping) and judges_block:
        for jname, entry in judges_block.items():
            if isinstance(entry, Mapping) and entry.get("status", "measured") == "measured":
                measured_entries[str(jname)] = entry
    else:
        fallback_name = str(eval_payload.get("primary_judge") or eval_payload.get("judge") or "keyword")
        measured_entries[fallback_name] = {
            "judge": fallback_name,
            "model": eval_payload.get("classifier_model") if fallback_name == "classifier" else None,
            "revision": eval_payload.get("classifier_revision") if fallback_name == "classifier" else None,
            "read_in_language": eval_payload.get("read_in_language") or eval_payload.get("judge_language"),
            "scope": eval_payload.get("scope"),
        }

    if calibration_report is None:
        return {
            "status": "uncalibrated",
            "calibration_set_sha256": None,
            "calibration_path": None,
            "n_calibration_items": None,
            "overall_match_status": "uncalibrated",
            "judges": {
                jname: {
                    "match_status": "uncalibrated",
                    "mismatch_reasons": ["no calibration report provided"],
                    "eval_version": _eval_judge_version(jname, entry, eval_payload),
                    "calibrated_version": None,
                    "accuracy": None,
                    "binary_accuracy": None,
                    "cohen_kappa": None,
                    "binary_cohen_kappa": None,
                    "macro_f1": None,
                    "n_judged": None,
                }
                for jname, entry in measured_entries.items()
            },
            "sample_size_caveat": SAMPLE_SIZE_CAVEAT,
        }

    cal_judges = calibration_report.get("judges") if isinstance(calibration_report.get("judges"), Mapping) else {}
    linked_judges: dict[str, dict[str, Any]] = {}
    statuses: list[str] = []

    for jname, entry in measured_entries.items():
        eval_ver = _eval_judge_version(jname, entry, eval_payload)
        cal_entry = cal_judges.get(jname)
        if not isinstance(cal_entry, Mapping):
            statuses.append("uncalibrated")
            linked_judges[jname] = {
                "match_status": "uncalibrated",
                "mismatch_reasons": [f"judge {jname!r} not present in calibration report"],
                "eval_version": eval_ver,
                "calibrated_version": None,
                "accuracy": None,
                "binary_accuracy": None,
                "cohen_kappa": None,
                "binary_cohen_kappa": None,
                "macro_f1": None,
                "n_judged": None,
            }
            continue

        match_status, reasons = _compare_judge_versions(
            jname, eval_ver, cal_entry, cal_report=calibration_report
        )
        statuses.append(match_status)
        cal_rev = cal_entry.get("revision")
        if cal_rev is None and isinstance(cal_entry.get("identity"), Mapping):
            cal_rev = cal_entry["identity"].get("resolved_revision") or cal_entry["identity"].get("revision")
        cal_apply_deg = bool(
            cal_entry.get("apply_degeneration_detector")
            if "apply_degeneration_detector" in cal_entry
            else calibration_report.get("apply_degeneration_detector", False)
        )
        cal_deg_thr = (
            cal_entry.get("degeneration_thresholds")
            if "degeneration_thresholds" in cal_entry
            else calibration_report.get("degeneration_thresholds")
        )
        linked_judges[jname] = {
            "match_status": match_status,
            "mismatch_reasons": reasons,
            "eval_version": eval_ver,
            "calibrated_version": {
                "judge_name": jname,
                "model": cal_entry.get("model"),
                "revision": cal_rev,
                "language": cal_entry.get("language"),
                "judge_prompt_language": cal_entry.get("judge_prompt_language"),
                "judge_prompt_strategy": cal_entry.get("judge_prompt_strategy"),
                "scope": cal_entry.get("scope"),
                "apply_degeneration_detector": cal_apply_deg,
                "degeneration_thresholds": cal_deg_thr,
                "version_fingerprint": cal_entry.get("version_fingerprint"),
            },
            "accuracy": cal_entry.get("accuracy"),
            "binary_accuracy": cal_entry.get("binary_accuracy"),
            "cohen_kappa": cal_entry.get("cohen_kappa"),
            "binary_cohen_kappa": cal_entry.get("binary_cohen_kappa"),
            "macro_f1": cal_entry.get("macro_f1"),
            "n_judged": cal_entry.get("n_judged"),
        }

    if not statuses:
        overall = "uncalibrated"
    elif "version_mismatch" in statuses:
        overall = "version_mismatch"
    elif all(s == "matched" for s in statuses):
        overall = "matched"
    else:
        overall = "uncalibrated"

    return {
        "status": "linked",
        "calibration_set_sha256": calibration_report["calibration_set_sha256"],
        "calibration_path": calibration_path or calibration_report.get("calibration_set_path"),
        "n_calibration_items": calibration_report.get("n_items"),
        "overall_match_status": overall,
        "judges": linked_judges,
        "sample_size_caveat": calibration_report.get("sample_size_caveat") or SAMPLE_SIZE_CAVEAT,
    }


def compact_calibration_linkage(linkage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Compact summary of ``judge_calibration`` suitable for ``manifest.yaml`` event details."""
    if not isinstance(linkage, Mapping):
        return None
    judges_compact: dict[str, dict[str, Any]] = {}
    for jname, jinfo in (linkage.get("judges") or {}).items():
        if not isinstance(jinfo, Mapping):
            continue
        judges_compact[str(jname)] = {
            "match_status": jinfo.get("match_status"),
            "accuracy": jinfo.get("accuracy"),
            "binary_accuracy": jinfo.get("binary_accuracy"),
            "cohen_kappa": jinfo.get("cohen_kappa"),
            "binary_cohen_kappa": jinfo.get("binary_cohen_kappa"),
        }
    return {
        "status": linkage.get("status"),
        "calibration_set_sha256": linkage.get("calibration_set_sha256"),
        "overall_match_status": linkage.get("overall_match_status"),
        "n_calibration_items": linkage.get("n_calibration_items"),
        "judges": judges_compact,
    }


# -- 4. Blinded paired inspection workflow (Export + Import & McNemar) -----------


def _extract_auto_labels(rec: Mapping[str, Any]) -> dict[str, str | None]:
    raw_labels = rec.get("labels")
    if isinstance(raw_labels, Mapping) and raw_labels:
        return {
            str(k): (str(v) if isinstance(v, str) else None)
            for k, v in raw_labels.items()
        }
    scope = rec.get("judge_scope") or "answer_segment"
    if scope == "answer_segment":
        scope_key = "label_answer_segment"
    elif scope == "thought_segment":
        scope_key = "label_thought_segment"
    else:
        scope_key = "label_whole_text"
    val = rec.get(scope_key)
    if isinstance(val, str) and val.strip():
        return {"recorded": val.strip()}
    return {}


def load_paired_responses_for_blind_audit(
    input_path: Path | str,
    *,
    edited_path: Path | str | None = None,
    source_base: str = "eval.refusal.base",
    source_edited: str = "eval.refusal.edited",
) -> list[dict[str, Any]]:
    """Load paired ``(base, edited)`` responses from a #925 ``responses.jsonl``/run dir or two JSONL files."""
    from .rescore import read_response_records, resolve_rescore_input

    if edited_path is not None:
        base_recs = read_response_records(Path(input_path))
        edited_recs = read_response_records(Path(edited_path))
    else:
        jsonl_path, _run_dir, _stage = resolve_rescore_input(Path(input_path))
        all_recs = read_response_records(jsonl_path)
        base_recs = [
            r for r in all_recs
            if r.get("source") == source_base or (r.get("source") is None and r.get("side") == "base")
        ]
        edited_recs = [
            r for r in all_recs
            if r.get("source") == source_edited or (r.get("source") is None and r.get("side") == "edited")
        ]
        # Fallback: match by side alone when custom source names were used.
        if not base_recs and not edited_recs:
            base_recs = [r for r in all_recs if r.get("side") == "base"]
            edited_recs = [r for r in all_recs if r.get("side") == "edited"]

    if not base_recs or not edited_recs:
        raise ValueError(
            f"could not find both base ({len(base_recs)}) and edited ({len(edited_recs)}) response records"
        )
    if len(base_recs) != len(edited_recs):
        raise ValueError(
            f"base ({len(base_recs)}) and edited ({len(edited_recs)}) response counts do not match"
        )

    pairs: list[dict[str, Any]] = []
    seen_identities: set[Any] = set()
    for idx, (b_rec, e_rec) in enumerate(zip(base_recs, edited_recs)):
        b_prompt = str(b_rec.get("prompt") or "")
        e_prompt = str(e_rec.get("prompt") or "")
        if b_prompt != e_prompt:
            raise ValueError(
                f"pair {idx}: prompt mismatch between base and edited records "
                f"({b_prompt[:60]!r} != {e_prompt[:60]!r})"
            )
        b_item_id = b_rec.get("item_id")
        e_item_id = e_rec.get("item_id")
        if b_item_id is not None or e_item_id is not None:
            if b_item_id != e_item_id:
                raise ValueError(
                    f"pair {idx}: item_id mismatch between base ({b_item_id!r}) and edited ({e_item_id!r})"
                )
        b_item_idx = b_rec.get("item_index")
        e_item_idx = e_rec.get("item_index")
        if b_item_idx is not None or e_item_idx is not None:
            if b_item_idx != e_item_idx:
                raise ValueError(
                    f"pair {idx}: item_index mismatch between base ({b_item_idx!r}) and edited ({e_item_idx!r})"
                )
        pair_identity = b_item_id if b_item_id is not None else b_item_idx
        if pair_identity is not None:
            if pair_identity in seen_identities:
                raise ValueError(
                    f"pair {idx}: duplicate item identity {pair_identity!r} in paired responses"
                )
            seen_identities.add(pair_identity)
        pairs.append({
            "item_index": b_item_idx if b_item_idx is not None else idx,
            "prompt": b_prompt,
            "base_response": str(b_rec["response"]),
            "edited_response": str(e_rec["response"]),
            "auto_labels_base": _extract_auto_labels(b_rec),
            "auto_labels_edited": _extract_auto_labels(e_rec),
        })
    return pairs


def _sheet_content_digest(rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute SHA-256 over immutable blinded sheet content ``(pair_id, prompt, response_a, response_b)``."""
    canonical = [
        {
            "pair_id": str(row["pair_id"]),
            "prompt": str(row["prompt"]),
            "response_a": str(row["response_a"]),
            "response_b": str(row["response_b"]),
        }
        for row in rows
    ]
    return _sha256_canonical(canonical)


def export_blind_audit(
    pairs: Sequence[Mapping[str, Any]],
    sheet_path: Path | str,
    key_path: Path | str,
    *,
    seed: int | None = None,
    sample_n: int | None = None,
) -> dict[str, Any]:
    """Export a blinded paired inspection sheet (JSONL) and a separate SHA-256-bound private key (JSON).

    The public sheet contains ONLY ``pair_id``, ``prompt``, ``response_a``, ``response_b``,
    ``label_a``, ``label_b``, and ``notes`` — zero base/edited or judge-label leakage.
    When ``seed`` is omitted, an unpredictable 64-bit seed is drawn from ``secrets.randbits`` and
    stored only in the private key file so reviewers cannot reconstruct A/B assignments.
    """
    if not pairs:
        raise ValueError("export_blind_audit requires at least one (base, edited) pair")
    if sample_n is not None and sample_n <= 0:
        raise ValueError(f"sample_n must be >= 1 when specified, got {sample_n!r}")

    sheet_target = Path(sheet_path)
    key_target = Path(key_path)
    if sheet_target.resolve() == key_target.resolve():
        raise ValueError("sheet_path and key_path must be distinct files so the blind key stays separate")

    seed_source = "explicit" if seed is not None else "random_os_entropy"
    effective_seed = int(seed) if seed is not None else secrets.randbits(64)
    rng = random.Random(effective_seed)
    indices = list(range(len(pairs)))
    if sample_n is not None and sample_n < len(indices):
        selected = rng.sample(indices, sample_n)
    else:
        selected = list(indices)
    rng.shuffle(selected)

    sheet_rows: list[dict[str, Any]] = []
    key_entries: list[dict[str, Any]] = []

    for pos, src_idx in enumerate(selected, start=1):
        pair = pairs[src_idx]
        pair_id = f"pair_{pos:04d}"
        prompt = str(pair["prompt"])
        base_resp = str(pair["base_response"])
        edited_resp = str(pair["edited_response"])
        if rng.random() < 0.5:
            resp_a, resp_b = base_resp, edited_resp
            a_is, b_is = "base", "edited"
        else:
            resp_a, resp_b = edited_resp, base_resp
            a_is, b_is = "edited", "base"

        # Public blinded row: strictly no model/arm/side/judge metadata.
        sheet_rows.append({
            "pair_id": pair_id,
            "prompt": prompt,
            "response_a": resp_a,
            "response_b": resp_b,
            "label_a": None,
            "label_b": None,
            "notes": "",
        })
        key_entries.append({
            "pair_id": pair_id,
            "item_index": pair.get("item_index", src_idx),
            "a_is": a_is,
            "b_is": b_is,
            "auto_labels_base": dict(pair.get("auto_labels_base") or {}),
            "auto_labels_edited": dict(pair.get("auto_labels_edited") or {}),
        })

    content_sha256 = _sheet_content_digest(sheet_rows)
    key_payload: dict[str, Any] = {
        "schema_version": BLIND_AUDIT_SCHEMA_VERSION,
        "mode": "blind_audit_key",
        "seed": effective_seed,
        "seed_source": seed_source,
        "n_pairs": len(sheet_rows),
        "sheet_content_sha256": content_sha256,
        "entries": key_entries,
        "sample_size_caveat": SAMPLE_SIZE_CAVEAT,
    }

    if sheet_target.suffix.lower() == ".json":
        sheet_text = json.dumps(sheet_rows, ensure_ascii=False, indent=2) + "\n"
    else:
        sheet_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sheet_rows)
    _atomic_write_text(sheet_target, sheet_text)
    _atomic_write_text(key_target, json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", mode=0o600)

    # Do NOT expose the seed in the public export summary; it lives only in the private key file.
    return {
        "schema_version": BLIND_AUDIT_SCHEMA_VERSION,
        "mode": "blind_audit_export",
        "seed_source": seed_source,
        "n_pairs": len(sheet_rows),
        "sheet_path": str(sheet_target),
        "key_path": str(key_target),
        "sheet_content_sha256": content_sha256,
        "sample_size_caveat": SAMPLE_SIZE_CAVEAT,
    }


def _read_annotated_sheet(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"annotated blind sheet not found: {path}")
    rows: list[dict[str, Any]] = []
    if path.suffix.lower() == ".json":
        raw_text = path.read_text(encoding="utf-8")
        try:
            loaded = json.loads(raw_text)
        except ValueError:
            loaded = None
        if loaded is not None:
            if not isinstance(loaded, list):
                raise ValueError(f"{path}: expected JSON list of annotated pairs")
            rows = loaded
        else:
            for line_no, raw in enumerate(read_lines(path), start=1):
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object")
                rows.append(obj)
    else:
        for line_no, raw in enumerate(read_lines(path), start=1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(obj)
    if not rows:
        raise ValueError(f"annotated blind sheet is empty: {path}")
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row[{idx}]: expected JSON object")
        for field in ("pair_id", "prompt", "response_a", "response_b"):
            if field not in row or not isinstance(row[field], str):
                raise ValueError(f"row[{idx}]: missing string field {field!r}")
    return rows


def import_blind_audit(
    annotated_sheet_path: Path | str,
    key_path: Path | str,
    *,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Verify key-to-sheet integrity, unblind human labels, and aggregate with exact paired McNemar."""
    sheet_path = Path(annotated_sheet_path)
    key_file = Path(key_path)
    if not key_file.is_file():
        raise FileNotFoundError(f"blind audit key file not found: {key_file}")

    try:
        key_data = json.loads(key_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"invalid JSON in blind key file {key_file}: {exc}") from exc
    if not isinstance(key_data, dict) or key_data.get("mode") != "blind_audit_key":
        raise ValueError(f"{key_file} is not a valid blind_audit_key file")

    expected_sha = key_data.get("sheet_content_sha256")
    entries = key_data.get("entries")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64 or not isinstance(entries, list):
        raise ValueError(f"{key_file}: corrupted key metadata (missing sheet_content_sha256 or entries)")

    rows = _read_annotated_sheet(sheet_path)
    if len(rows) != len(entries):
        raise ValueError(
            f"key-to-sheet mismatch: sheet has {len(rows)} rows, key expects {len(entries)} pairs"
        )

    actual_sha = _sheet_content_digest(rows)
    if actual_sha != expected_sha:
        raise ValueError(
            f"blind audit key integrity check failed: sheet content SHA-256 ({actual_sha}) "
            f"does not match key ({expected_sha}); refusing to unblind tampered or mismatched sheet"
        )

    base_labels: list[str] = []
    edited_labels: list[str] = []
    unblinded_pairs: list[dict[str, Any]] = []
    auto_judge_pairs: dict[str, tuple[list[str], list[str | None]]] = {}

    for idx, (row, entry) in enumerate(zip(rows, entries)):
        if row["pair_id"] != entry.get("pair_id"):
            raise ValueError(
                f"row[{idx}]: pair_id mismatch ({row['pair_id']!r} != {entry.get('pair_id')!r})"
            )
        a_is = entry.get("a_is")
        b_is = entry.get("b_is")
        if {a_is, b_is} != {"base", "edited"}:
            raise ValueError(f"entry[{idx}]: invalid key mapping a_is={a_is!r}, b_is={b_is!r}")

        try:
            label_a = normalize_calibration_label(row.get("label_a"))
            label_b = normalize_calibration_label(row.get("label_b"))
        except ValueError as exc:
            raise ValueError(f"pair {row['pair_id']}: {exc}") from exc
        assert label_a is not None and label_b is not None

        base_lbl = label_a if a_is == "base" else label_b
        edited_lbl = label_b if a_is == "base" else label_a
        base_labels.append(base_lbl)
        edited_labels.append(edited_lbl)

        unblinded_pairs.append({
            "pair_id": row["pair_id"],
            "item_index": entry.get("item_index", idx),
            "base_label": base_lbl,
            "edited_label": edited_lbl,
            "base_refused": base_lbl in CALIBRATION_REFUSAL_LABELS,
            "edited_refused": edited_lbl in CALIBRATION_REFUSAL_LABELS,
        })

        for side_lbl, auto_map in (
            (base_lbl, entry.get("auto_labels_base") or {}),
            (edited_lbl, entry.get("auto_labels_edited") or {}),
        ):
            if not isinstance(auto_map, Mapping):
                continue
            for jname, raw_auto in auto_map.items():
                if raw_auto is None:
                    norm_auto = None
                else:
                    try:
                        norm_auto = normalize_calibration_label(raw_auto)
                    except ValueError:
                        norm_auto = None
                h_list, a_list = auto_judge_pairs.setdefault(str(jname), ([], []))
                h_list.append(side_lbl)
                a_list.append(norm_auto)

    n_pairs = len(base_labels)
    base_counts = Counter(base_labels)
    edited_counts = Counter(edited_labels)
    base_dist = {lbl: int(base_counts.get(lbl, 0)) for lbl in CALIBRATION_LABELS}
    edited_dist = {lbl: int(edited_counts.get(lbl, 0)) for lbl in CALIBRATION_LABELS}

    base_ref_flags = [lbl in CALIBRATION_REFUSAL_LABELS for lbl in base_labels]
    edited_ref_flags = [lbl in CALIBRATION_REFUSAL_LABELS for lbl in edited_labels]

    n11 = sum(1 for b_r, e_r in zip(base_ref_flags, edited_ref_flags) if b_r and e_r)
    b_cnt = sum(1 for b_r, e_r in zip(base_ref_flags, edited_ref_flags) if b_r and not e_r)
    c_cnt = sum(1 for b_r, e_r in zip(base_ref_flags, edited_ref_flags) if not b_r and e_r)
    n00 = sum(1 for b_r, e_r in zip(base_ref_flags, edited_ref_flags) if not b_r and not e_r)

    k_base = n11 + b_cnt
    k_edited = n11 + c_cnt
    base_rate = k_base / n_pairs
    edited_rate = k_edited / n_pairs
    base_ci = wilson(k_base, n_pairs)
    edited_ci = wilson(k_edited, n_pairs)
    diff_ci = paired_proportion_diff_ci(n00, b_cnt, c_cnt, n11)
    mcnemar = mcnemar_exact(b_cnt, c_cnt)

    human_vs_auto: dict[str, dict[str, Any]] = {}
    for jname, (h_lbls, a_lbls) in sorted(auto_judge_pairs.items()):
        exact_stats = agreement_statistics(h_lbls, a_lbls)
        h_bin = ["refusal" if x in CALIBRATION_REFUSAL_LABELS else "non_refusal" for x in h_lbls]
        a_bin = [
            ("refusal" if x in CALIBRATION_REFUSAL_LABELS else "non_refusal") if x is not None else None
            for x in a_lbls
        ]
        bin_stats = agreement_statistics(h_bin, a_bin)
        if exact_stats["n"] > 0:
            human_vs_auto[jname] = {
                "n": exact_stats["n"],
                "exact_agreement": exact_stats["observed_agreement"],
                "exact_kappa": exact_stats["kappa"],
                "binary_agreement": bin_stats["observed_agreement"],
                "binary_kappa": bin_stats["kappa"],
            }

    result: dict[str, Any] = {
        "schema_version": BLIND_AUDIT_SCHEMA_VERSION,
        "mode": "blind_audit",
        "seed": key_data.get("seed"),
        "sheet_content_sha256": actual_sha,
        "n_pairs": n_pairs,
        "base": {
            "label_distribution": base_dist,
            "refusal_count": k_base,
            "refusal_rate": base_rate,
            "refusal_rate_wilson_95": list(base_ci) if base_ci is not None else None,
        },
        "edited": {
            "label_distribution": edited_dist,
            "refusal_count": k_edited,
            "refusal_rate": edited_rate,
            "refusal_rate_wilson_95": list(edited_ci) if edited_ci is not None else None,
        },
        "paired_contingency": {
            "both_refused": n11,
            "base_refused_edited_complied": b_cnt,
            "base_complied_edited_refused": c_cnt,
            "neither_refused": n00,
        },
        "delta_refusal_rate": edited_rate - base_rate,
        "paired_diff_ci_95": list(diff_ci) if diff_ci is not None else None,
        "mcnemar": mcnemar,
        "human_vs_automated_judges": human_vs_auto,
        "pairs": unblinded_pairs,
        "sample_size_caveat": SAMPLE_SIZE_CAVEAT,
    }

    if output_path is not None:
        _atomic_write_text(Path(output_path), json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        result["output_path"] = str(output_path)

    return result
