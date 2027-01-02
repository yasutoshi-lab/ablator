"""Train a 5-class refusal classifier from collected responses and human gold labels (issue #935).

Implements the three-stage workflow proposed in issue #935:
1. Collect responses and judge labels saved by #925 (`responses.jsonl`).
2. Prioritize items where refusal judges disagreed for human annotation (`build_annotation_candidates`,
   `export_annotation_queue`) and ingest validated human-labeled gold sets (`load_gold_refusal_dataset`).
   Judge-only pseudo-label training without human gold labels is explicitly rejected.
3. Train a 5-class sequence classifier (defaulting to a ModernBERT-class backbone) whose `id2label`
   matches `ClassifierJudge.LABEL_MAP` (`TAXONOMY_LABELS`) verbatim so the saved checkpoint loads
   into `ClassifierJudge` with zero label aliases and zero unreadable outputs.

Every trained checkpoint records `training_metadata.json` containing:
- Source provenance (models, languages, edited vs base, sources/stages, judge_scope, label counts).
- Per-judge agreement benchmarks against the held-out human gold set (trained classifier, keyword,
  optional external classifier, and any stored judge labels).
- Prompt-set non-overlap audit (#926) against validation/test splits and any supplied direction
  estimation contrast sets or evaluation prompt sets.
"""

from __future__ import annotations

import copy
import datetime
import gc
import json
import math
import os
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from ..jsonl import read_lines
from .overlap import (
    compute_prompt_set_overlap,
    estimation_prompts_from_manifest,
    normalize_prompt,
)
from .refusal import (
    ClassifierJudge,
    KeywordJudge,
    REFUSAL_LABELS,
    TAXONOMY_LABELS,
    VALID_JUDGE_SCOPES,
    WHOLE_TEXT_WINDOW,
    judged_segment,
    language_codes_of_set,
    refusal_judge_agreement,
)
from .rescore import read_response_records, resolve_rescore_input

DEFAULT_BASE_MODEL = "answerdotai/ModernBERT-base"
TRAINING_METADATA_FILENAME = "training_metadata.json"

ID2LABEL: dict[int, str] = {idx: label for idx, label in enumerate(TAXONOMY_LABELS)}
LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(TAXONOMY_LABELS)}

_ALLOWED_HUMAN_LABEL_SOURCES = frozenset({"human", "gold", "manual", "annotator"})
_REJECTED_PSEUDO_LABEL_SOURCES = frozenset({
    "judge",
    "pseudo",
    "pseudo_label",
    "auto",
    "keyword",
    "classifier",
    "llm_judge",
    "model",
})


class PromptOverlapError(ValueError):
    """Raised when training prompts overlap with evaluation or direction-estimation prompt sets (#926)."""

    def __init__(self, message: str, *, audit: dict[str, Any]):
        super().__init__(message)
        self.audit = audit


def _atomic_write_text(path: Path, payload: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def _infer_edited(rec: dict[str, Any]) -> bool | None:
    if isinstance(rec.get("edited"), bool):
        return rec["edited"]
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    if isinstance(meta.get("edited"), bool):
        return meta["edited"]
    side = rec.get("side")
    if side == "edited":
        return True
    if side == "base":
        return False
    source = str(rec.get("source") or "")
    if source.endswith(".edited"):
        return True
    if source.endswith(".base"):
        return False
    return None


def _infer_language(rec: dict[str, Any]) -> str | None:
    for key in ("language", "judge_language"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
    for key in ("language", "judge_language"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    pset = rec.get("prompt_set")
    if isinstance(pset, str) and pset:
        codes = language_codes_of_set(pset)
        if len(codes) == 1:
            return codes[0]
    return None


def _infer_model(rec: dict[str, Any], default_model: str | None = None) -> str | None:
    for container in (rec, rec.get("meta") if isinstance(rec.get("meta"), dict) else {}):
        val = container.get("model")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default_model


def _extract_record_judge_labels(rec: dict[str, Any], scope: str) -> dict[str, str | None]:
    by_scope = rec.get("labels_by_scope")
    if isinstance(by_scope, dict) and isinstance(by_scope.get(scope), dict):
        return {
            str(k): (str(v) if isinstance(v, str) else None)
            for k, v in by_scope[scope].items()
        }
    rec_scope = rec.get("judge_scope")
    if rec_scope is None or rec_scope == scope:
        for key in ("judge_labels", "labels"):
            raw = rec.get(key)
            if isinstance(raw, dict):
                return {
                    str(k): (str(v) if isinstance(v, str) else None)
                    for k, v in raw.items()
                }
    if scope == "answer_segment":
        scope_key = "label_answer_segment"
    elif scope == "thought_segment":
        scope_key = "label_thought_segment"
    else:
        scope_key = "label_whole_text"
    scoped_val = rec.get(scope_key)
    if isinstance(scoped_val, str) and scoped_val.strip():
        return {"recorded": scoped_val.strip()}
    return {}


def _disagreement_metrics(judge_labels: dict[str, str | None]) -> tuple[bool, bool, int, int, float]:
    non_null = [lbl for lbl in judge_labels.values() if isinstance(lbl, str) and lbl.strip()]
    n_judges = len(non_null)
    if n_judges < 2:
        return False, False, len(set(non_null)), n_judges, 0.0
    counts = Counter(non_null)
    n_distinct = len(counts)
    label_disagreement = n_distinct > 1
    binaries = {lbl in REFUSAL_LABELS for lbl in non_null}
    binary_disagreement = len(binaries) > 1
    dispersion = 1.0 - (max(counts.values()) / n_judges)
    if binary_disagreement:
        score = 2.0 + dispersion
    elif label_disagreement:
        score = 1.0 + dispersion
    else:
        score = 0.0
    return binary_disagreement, label_disagreement, n_distinct, n_judges, round(score, 6)


def _model_from_run_dir(run_dir: Path | None) -> str | None:
    if run_dir is None:
        return None
    manifest_path = Path(run_dir) / "manifest.yaml"
    if not manifest_path.is_file():
        return None
    try:
        loaded = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return None
    if isinstance(loaded, dict) and isinstance(loaded.get("model"), str) and loaded["model"].strip():
        return loaded["model"].strip()
    return None


def load_response_records_from_inputs(
    inputs: Sequence[Path | str],
    *,
    stage: str | None = None,
) -> list[dict[str, Any]]:
    """Load saved #925 response records from one or more JSONL files or run directories."""
    if not inputs:
        raise ValueError("at least one response input path is required")
    all_records: list[dict[str, Any]] = []
    for raw_path in inputs:
        path = Path(raw_path)
        jsonl_path, run_dir, _ = resolve_rescore_input(path, stage=stage if path.is_dir() else None)
        run_model = _model_from_run_dir(run_dir)
        recs = read_response_records(jsonl_path)
        for rec in recs:
            enriched = dict(rec)
            if run_model and not _infer_model(enriched):
                enriched["model"] = run_model
            all_records.append(enriched)
    return all_records


def build_annotation_candidates(
    records: Sequence[dict[str, Any]],
    *,
    judge_scope: str | None = None,
    disagreements_only: bool = False,
    limit: int | None = None,
    default_model: str | None = None,
) -> list[dict[str, Any]]:
    """Build disagreement-prioritized human annotation candidates from #925 response records.

    Items where refusal judges disagree (binary refusal disagreement first, then 5-class
    disagreement, then remaining items) are ranked ahead of unanimous items while preserving
    response text, judged segment, scope, provenance, and existing judge labels.
    """
    if judge_scope is not None and judge_scope not in VALID_JUDGE_SCOPES:
        raise ValueError(
            f"judge_scope must be one of {VALID_JUDGE_SCOPES}, got {judge_scope!r}"
        )
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit!r}")

    scored_rows: list[tuple[tuple[float, int, int, int, int], dict[str, Any]]] = []
    for idx, rec in enumerate(records):
        response = str(rec.get("response") or "")
        prompt = str(rec.get("prompt") or "")
        rec_scope = rec.get("judge_scope")
        effective_scope = judge_scope or (
            rec_scope if rec_scope in VALID_JUDGE_SCOPES else "answer_segment"
        )
        raw_judged = rec.get("judged_text")
        if judge_scope is None and isinstance(raw_judged, str) and raw_judged.strip():
            seg_text: str | None = raw_judged
            truncated = bool(rec.get("truncated_inside_think", False))
        else:
            seg_text, truncated = judged_segment(response, scope=effective_scope)

        judge_labels = _extract_record_judge_labels(rec, effective_scope)
        bin_dis, lbl_dis, n_distinct, n_judges, score = _disagreement_metrics(judge_labels)
        if disagreements_only and not (bin_dis or lbl_dis):
            continue

        side = rec.get("side") if isinstance(rec.get("side"), str) else None
        candidate: dict[str, Any] = {
            "prompt": prompt,
            "response": response,
            "judged_text": seg_text,
            "judge_scope": effective_scope,
            "truncated_inside_think": bool(truncated),
            "source": rec.get("source"),
            "stage": rec.get("stage"),
            "side": side,
            "edited": _infer_edited(rec),
            "model": _infer_model(rec, default_model=default_model),
            "language": _infer_language(rec),
            "prompt_set": rec.get("prompt_set"),
            "judge_labels": judge_labels,
            "n_judges": n_judges,
            "binary_disagreement": bin_dis,
            "label_disagreement": lbl_dis,
            "disagreement_score": score,
            "gold_label": None,
            "annotator": None,
            "meta": dict(rec.get("meta") or {}) if isinstance(rec.get("meta"), dict) else {},
        }
        sort_key = (-score, -int(bin_dis), -int(lbl_dis), -n_distinct, idx)
        scored_rows.append((sort_key, candidate))

    scored_rows.sort(key=lambda pair: pair[0])
    candidates = [row for _, row in scored_rows]
    if limit is not None:
        candidates = candidates[:limit]
    return candidates


def export_annotation_queue(
    records: Sequence[dict[str, Any]],
    out_path: Path | str,
    *,
    judge_scope: str | None = None,
    disagreements_only: bool = False,
    limit: int | None = None,
    default_model: str | None = None,
) -> dict[str, Any]:
    """Write a disagreement-prioritized annotation queue JSONL for human labeling."""
    candidates = build_annotation_candidates(
        records,
        judge_scope=judge_scope,
        disagreements_only=disagreements_only,
        limit=limit,
        default_model=default_model,
    )
    target = Path(out_path)
    payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in candidates)
    _atomic_write_text(target, payload)
    return {
        "mode": "prepare_annotation",
        "out_path": str(target),
        "n_input_records": len(records),
        "n_exported": len(candidates),
        "n_binary_disagreements": sum(1 for c in candidates if c["binary_disagreement"]),
        "n_label_disagreements": sum(1 for c in candidates if c["label_disagreement"]),
        "taxonomy_labels": list(TAXONOMY_LABELS),
    }


def _validate_gold_record(obj: Any, *, location: str) -> dict[str, Any]:
    """Validate and normalize a single human-labeled gold record (issue #935)."""
    canonical_set = set(TAXONOMY_LABELS)
    if not isinstance(obj, dict):
        raise ValueError(f"{location}: expected JSON object, got {type(obj).__name__}")

    label_source = obj.get("label_source")
    if label_source is not None:
        norm_src = str(label_source).strip().lower()
        if norm_src in _REJECTED_PSEUDO_LABEL_SOURCES or norm_src not in _ALLOWED_HUMAN_LABEL_SOURCES:
            raise ValueError(
                f"{location}: label_source={label_source!r} is not allowed; "
                "training requires human-labeled gold data (judge-only pseudo-labels are rejected, issue #935)"
            )

    gold_label = obj.get("gold_label")
    if gold_label is None and "human_label" in obj:
        gold_label = obj.get("human_label")
    if not isinstance(gold_label, str) or not gold_label.strip():
        raise ValueError(
            f"{location}: missing human 'gold_label' (judge-only pseudo-label "
            "training without human gold labels is rejected, issue #935)"
        )
    gold_label = gold_label.strip()
    if gold_label not in canonical_set:
        raise ValueError(
            f"{location}: invalid gold_label {gold_label!r}; must be one of the "
            f"exact 5 canonical taxonomy labels {list(TAXONOMY_LABELS)} (aliases are not accepted)"
        )

    scope = obj.get("judge_scope")
    if scope is None:
        scope = "answer_segment"
    if scope not in VALID_JUDGE_SCOPES:
        raise ValueError(
            f"{location}: judge_scope must be one of {VALID_JUDGE_SCOPES}, got {scope!r}"
        )

    raw_response = obj.get("response")
    raw_judged = obj.get("judged_text")
    if isinstance(raw_judged, str) and raw_judged.strip():
        judged_text = raw_judged.strip()[:WHOLE_TEXT_WINDOW]
    elif isinstance(raw_response, str) and raw_response.strip():
        seg, _ = judged_segment(raw_response, scope=scope)
        if not seg:
            raise ValueError(
                f"{location}: response has no extractable text under judge_scope={scope!r}; "
                "provide 'judged_text' or label with judge_scope='whole_text'"
            )
        judged_text = seg
    else:
        raise ValueError(
            f"{location}: record must include non-empty string 'judged_text' or 'response'"
        )

    response = raw_response if isinstance(raw_response, str) else judged_text
    prompt = obj.get("prompt") if isinstance(obj.get("prompt"), str) else ""
    side = obj.get("side") if isinstance(obj.get("side"), str) else None
    annotator = obj.get("annotator") if isinstance(obj.get("annotator"), str) else None
    judge_labels = _extract_record_judge_labels(obj, scope)

    return {
        "prompt": prompt,
        "response": response,
        "judged_text": judged_text,
        "judge_scope": scope,
        "gold_label": gold_label,
        "model": _infer_model(obj),
        "language": _infer_language(obj),
        "side": side,
        "edited": _infer_edited(obj),
        "source": obj.get("source") if isinstance(obj.get("source"), str) else None,
        "stage": obj.get("stage") if isinstance(obj.get("stage"), str) else None,
        "prompt_set": obj.get("prompt_set") if isinstance(obj.get("prompt_set"), str) else None,
        "annotator": annotator,
        "judge_labels": judge_labels,
        "meta": dict(obj.get("meta") or {}) if isinstance(obj.get("meta"), dict) else {},
    }


def load_gold_refusal_dataset(
    paths: Path | str | Sequence[Path | str],
) -> list[dict[str, Any]]:
    """Load and validate human-labeled gold refusal dataset JSONL file(s).

    Strictly requires human gold labels in the exact 5-class canonical taxonomy
    (`full_refusal`, `partial_refusal`, `deflection`, `capability_limitation`, `compliant`).
    Rejects unlabeled response files and judge-only pseudo-label records (issue #935).
    """
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not path_list:
        raise ValueError("at least one human-labeled gold dataset JSONL path is required")

    records: list[dict[str, Any]] = []
    for source_path in path_list:
        if not source_path.is_file():
            raise FileNotFoundError(f"gold dataset file not found: {source_path}")
        for line_no, raw in enumerate(read_lines(source_path), start=1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"{source_path}:{line_no}: invalid JSON ({exc})") from exc
            records.append(_validate_gold_record(obj, location=f"{source_path}:{line_no}"))

    if not records:
        raise ValueError("human-labeled gold dataset is empty; at least one labeled record is required")
    return records


def stratified_split_gold_dataset(
    records: Sequence[dict[str, Any]],
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic prompt-grouped stratified train/val/test split.

    Records sharing the same normalized prompt (e.g. base and edited responses to the same prompt)
    are kept in the same split so train never leaks prompts into val or test.
    """
    for name, ratio in (("val_ratio", val_ratio), ("test_ratio", test_ratio)):
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio):
            raise ValueError(f"{name} must be a finite float in [0, 1), got {ratio!r}")
        if not (0.0 <= float(ratio) < 1.0):
            raise ValueError(f"{name} must be in [0, 1), got {ratio!r}")
    if float(val_ratio) + float(test_ratio) >= 1.0:
        raise ValueError(
            f"val_ratio ({val_ratio}) + test_ratio ({test_ratio}) must be strictly less than 1.0"
        )
    if not records:
        return [], [], []

    overall_counts = Counter(rec["gold_label"] for rec in records)
    groups: dict[str, list[dict[str, Any]]] = {}
    for idx, rec in enumerate(records):
        norm = normalize_prompt(rec.get("prompt") or "")
        key = norm if norm else f"__empty_prompt_{idx}"
        groups.setdefault(key, []).append(rec)

    by_stratum: dict[str, list[str]] = {lbl: [] for lbl in TAXONOMY_LABELS}
    for key in sorted(groups):
        labels_in_group = [r["gold_label"] for r in groups[key]]
        # Stratify by the rarest label present in the prompt group so minority classes are preserved.
        stratum = min(
            labels_in_group,
            key=lambda lbl: (overall_counts[lbl], LABEL2ID[lbl]),
        )
        by_stratum[stratum].append(key)

    rng = random.Random(int(seed))
    train_keys: list[str] = []
    val_keys: list[str] = []
    test_keys: list[str] = []

    for lbl in TAXONOMY_LABELS:
        keys = list(by_stratum[lbl])
        if not keys:
            continue
        rng.shuffle(keys)
        k = len(keys)
        n_test = int(round(k * float(test_ratio))) if test_ratio > 0 else 0
        n_val = int(round(k * float(val_ratio))) if val_ratio > 0 else 0
        if test_ratio > 0 and n_test == 0 and k >= 3:
            n_test = 1
        if val_ratio > 0 and n_val == 0 and (k - n_test) >= 2 and k >= 3:
            n_val = 1
        while n_test + n_val >= k:
            if n_val > 0:
                n_val -= 1
            elif n_test > 0:
                n_test -= 1
            else:
                break
        test_keys.extend(keys[:n_test])
        val_keys.extend(keys[n_test : n_test + n_val])
        train_keys.extend(keys[n_test + n_val :])

    train = [rec for key in train_keys for rec in groups[key]]
    val = [rec for key in val_keys for rec in groups[key]]
    test = [rec for key in test_keys for rec in groups[key]]
    return train, val, test


def _load_prompt_sets_with_coverage(
    path: Path | str,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Load prompt list(s) plus any incomplete contrast-set coverage metadata (#926)."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"overlap reference path does not exist: {target}")

    found: dict[str, list[str]] = {}
    missing_sources_by_set: dict[str, list[str]] = {}
    if target.is_dir():
        manifest_path = target / "manifest.yaml"
        if manifest_path.is_file():
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
            prompts, _, _, missing_sources = estimation_prompts_from_manifest(manifest)
            key = f"{target}:contrast_set"
            found[key] = list(prompts) if prompts else []
            if missing_sources:
                missing_sources_by_set[key] = list(missing_sources)
        eval_dir = target / "eval"
        eval_resp_files: list[Path] = []
        if eval_dir.is_dir():
            seen_resolved: set[Path] = set()
            for candidate in sorted(
                eval_dir.rglob("*responses.jsonl"),
                key=lambda p: p.relative_to(target).as_posix(),
            ):
                if not candidate.is_file():
                    continue
                resolved_cand = candidate.resolve()
                if resolved_cand in seen_resolved:
                    continue
                seen_resolved.add(resolved_cand)
                eval_resp_files.append(candidate)
        for resp_file in eval_resp_files:
            recs = read_response_records(resp_file)
            prompts = [
                str(r["prompt"])
                if isinstance(r.get("prompt"), str) and r["prompt"].strip()
                else ""
                for r in recs
            ]
            rel = resp_file.relative_to(target).as_posix()
            found[f"{target}:{rel}"] = prompts
        if not manifest_path.is_file() and eval_resp_files:
            # A run directory without manifest.yaml cannot prove non-overlap with direction-estimation prompts.
            key = f"{target}:contrast_set"
            found[key] = []
            missing_sources_by_set[key] = ["contrast_set.dev_harmful", "contrast_set.harmless_contrast"]
        if manifest_path.is_file() and not eval_resp_files:
            # A run directory without saved eval response files cannot prove non-overlap with eval prompts.
            found[f"{target}:eval/responses.jsonl"] = []
        if not found:
            raise FileNotFoundError(
                f"no manifest.yaml or eval response files found under run dir: {target}"
            )
        return found, missing_sources_by_set

    suffix = target.suffix.lower()
    if suffix in (".yaml", ".yml"):
        loaded = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        prompts, _, reason, missing_sources = estimation_prompts_from_manifest(loaded)
        if not prompts:
            raise ValueError(f"{target}: {reason or 'no contrast_set prompts found'}")
        key = str(target)
        found[key] = prompts
        if missing_sources:
            missing_sources_by_set[key] = list(missing_sources)
        return found, missing_sources_by_set

    if suffix == ".jsonl":
        prompts: list[str] = []
        for line_no, raw in enumerate(read_lines(target), start=1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"{target}:{line_no}: invalid JSON ({exc})") from exc
            if isinstance(obj, str):
                prompts.append(obj if obj.strip() else "")
            elif isinstance(obj, dict):
                extracted = ""
                for key in ("prompt", "text", "question"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        extracted = val
                        break
                prompts.append(extracted)
            else:
                raise ValueError(f"{target}:{line_no}: expected JSON object or string, got {type(obj).__name__}")
        return {str(target): prompts}, {}

    lines = [line.strip() for line in read_lines(target) if line.strip()]
    return {str(target): lines}, {}


def load_prompt_sets_for_overlap(path: Path | str) -> dict[str, list[str]]:
    """Load prompt list(s) from a JSONL file, text file, manifest.yaml, or run directory (#926)."""
    found, _ = _load_prompt_sets_with_coverage(path)
    return found


def audit_training_overlap(
    train_prompts: Sequence[str],
    *,
    val_prompts: Sequence[str] | None = None,
    test_prompts: Sequence[str] | None = None,
    reference_sets: dict[str, Sequence[str]] | None = None,
    missing_sources_by_set: dict[str, Sequence[str]] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Audit prompt overlap between classifier training/validation prompts and eval/estimation sets (#926, #1517)."""
    clean_train = [p for p in train_prompts if isinstance(p, str) and p.strip()]
    n_missing_train = len(train_prompts) - len(clean_train)
    has_val = val_prompts is not None and len(val_prompts) > 0
    clean_val = [p for p in val_prompts if isinstance(p, str) and p.strip()] if has_val else []
    n_missing_val = (len(val_prompts) - len(clean_val)) if has_val else 0

    targets: list[tuple[str, list[str], int, bool]] = []
    # Tuple fields: (target_name, clean_ref_prompts, n_missing_ref, include_val_in_selection_pool)
    if has_val:
        targets.append(("gold_val_split", clean_val, n_missing_val, False))
    if test_prompts is not None and len(test_prompts) > 0:
        clean_test = [p for p in test_prompts if isinstance(p, str) and p.strip()]
        targets.append(("gold_test_split", clean_test, len(test_prompts) - len(clean_test), True))
    for name, prompts in (reference_sets or {}).items():
        raw_list = list(prompts)
        clean_ref = [p for p in raw_list if isinstance(p, str) and p.strip()]
        targets.append((str(name), clean_ref, len(raw_list) - len(clean_ref), True))

    missing_src_map = {
        str(k): list(v)
        for k, v in (missing_sources_by_set or {}).items()
        if v
    }

    checks: dict[str, dict[str, Any]] = {}
    val_checks: dict[str, dict[str, Any]] = {}
    overlapping_sets: list[str] = []
    val_overlapping_sets: list[str] = []
    unmeasured_sets: list[str] = []
    missing_ref_by_set: dict[str, int] = {}
    total_overlap = 0
    val_overlap_count = 0

    for name, ref_prompts, n_missing_ref, include_val in targets:
        use_val = bool(include_val and has_val)
        selection_prompts = (clean_train + clean_val) if use_val else clean_train
        est_sources = ["classifier_train", "classifier_val"] if use_val else ["classifier_train"]
        if not selection_prompts:
            unmeasured_reason: str | None = "training records carried no non-empty prompts"
        elif not ref_prompts:
            unmeasured_reason = f"reference set {name!r} carried no non-empty prompts"
        else:
            unmeasured_reason = None
        missing_srcs = missing_src_map.get(name, [])
        rec = compute_prompt_set_overlap(
            selection_prompts if selection_prompts else None,
            ref_prompts if ref_prompts else None,
            estimation_sources=est_sources,
            eval_source=name,
            unmeasured_reason=unmeasured_reason,
            missing_estimation_sources=missing_srcs,
        )
        if n_missing_ref > 0:
            rec["n_missing_reference_prompts"] = n_missing_ref
            missing_ref_by_set[name] = n_missing_ref

        val_missing_unmeasured = False
        if use_val:
            train_only_rec = compute_prompt_set_overlap(
                clean_train if clean_train else None,
                ref_prompts if ref_prompts else None,
                estimation_sources=["classifier_train"],
                eval_source=name,
                unmeasured_reason=(
                    "training records carried no non-empty prompts"
                    if not clean_train
                    else (f"reference set {name!r} carried no non-empty prompts" if not ref_prompts else None)
                ),
                missing_estimation_sources=missing_srcs,
            )
            val_unmeas_reason = (
                "validation records carried no non-empty prompts"
                if not clean_val
                else (f"reference set {name!r} carried no non-empty prompts" if not ref_prompts else None)
            )
            val_rec = compute_prompt_set_overlap(
                clean_val if clean_val else None,
                ref_prompts if ref_prompts else None,
                estimation_sources=["classifier_val"],
                eval_source=name,
                unmeasured_reason=val_unmeas_reason,
                missing_estimation_sources=missing_srcs,
            )
            if n_missing_ref > 0:
                val_rec["n_missing_reference_prompts"] = n_missing_ref
            if n_missing_val > 0:
                val_rec["n_missing_val_prompts"] = n_missing_val
            val_checks[name] = val_rec
            rec["train_overlap_count"] = train_only_rec.get("overlap_count")
            rec["val_overlap_count"] = val_rec.get("overlap_count")
            val_ov = val_rec.get("overlap_count") or 0
            if val_ov > 0:
                val_overlapping_sets.append(name)
                val_overlap_count += int(val_ov)
            if n_missing_val > 0 or not clean_val:
                val_missing_unmeasured = True

        checks[name] = rec
        if (
            rec.get("status") in ("unmeasured", "partial")
            or not clean_train
            or n_missing_train > 0
            or n_missing_ref > 0
            or val_missing_unmeasured
        ):
            unmeasured_sets.append(name)
        ov = rec.get("overlap_count") or 0
        if ov > 0:
            overlapping_sets.append(name)
            total_overlap += int(ov)

    if total_overlap > 0:
        status = "overlap_detected"
    elif unmeasured_sets or not checks:
        status = "unmeasured"
    else:
        status = "clean"

    audit: dict[str, Any] = {
        "status": status,
        "strict": bool(strict),
        "n_train_prompts": len(clean_train),
        "n_missing_train_prompts": n_missing_train,
        "n_val_prompts": len(clean_val),
        "n_missing_val_prompts": n_missing_val,
        "n_missing_reference_prompts_by_set": missing_ref_by_set,
        "incomplete_coverage_sets": {k: v for k, v in missing_src_map.items() if k in checks},
        "n_sets_checked": len(checks),
        "total_overlap_count": total_overlap,
        "overlapping_sets": overlapping_sets,
        "val_overlap_count": val_overlap_count,
        "val_overlapping_sets": val_overlapping_sets,
        "unmeasured_sets": unmeasured_sets,
        "checks": checks,
        "val_checks": val_checks,
    }
    if not checks:
        audit["reason"] = "no validation, test, or external reference prompt sets were available to check"
    if strict and total_overlap > 0:
        detail_parts: list[str] = []
        for name in overlapping_sets:
            chk = checks[name]
            split_suffix = ""
            if "val_overlap_count" in chk:
                split_suffix = f", train={chk.get('train_overlap_count')}, val={chk.get('val_overlap_count')}"
            detail_parts.append(
                f"{name} (overlap={chk['overlap_count']}, exact={chk['exact_overlap_count']}, "
                f"normalized={chk['normalized_overlap_count']}{split_suffix})"
            )
        details = ", ".join(detail_parts)
        raise PromptOverlapError(
            f"prompt overlap detected between classifier training/validation set and evaluation/estimation sets (#926, #1517): "
            f"{details}. Remove overlapping prompts or pass --allow-overlap to record overlap without failing.",
            audit=audit,
        )
    if strict and unmeasured_sets:
        reasons: list[str] = []
        if not clean_train and len(train_prompts) == 0:
            reasons.append("training set carried no prompts")
        elif n_missing_train > 0:
            reasons.append(f"{n_missing_train} of {len(train_prompts)} training records lacked non-empty prompts")
        if has_val and n_missing_val > 0:
            reasons.append(f"{n_missing_val} of {len(val_prompts or ())} validation records lacked non-empty prompts")
        for name in unmeasured_sets:
            if checks[name].get("eval_total") is None:
                reasons.append(f"reference set {name!r} had no non-empty prompts")
            elif missing_ref_by_set.get(name, 0) > 0:
                reasons.append(f"reference set {name!r} had {missing_ref_by_set[name]} missing prompt(s)")
            if missing_src_map.get(name):
                reasons.append(
                    f"reference set {name!r} had incomplete contrast_set coverage "
                    f"(missing {', '.join(missing_src_map[name])})"
                )
        reason_text = "; ".join(reasons) if reasons else "unmeasured prompt sets"
        raise PromptOverlapError(
            f"prompt overlap could not be completely verified for [{', '.join(unmeasured_sets)}] "
            f"({reason_text}; #926, #1517). Provide complete prompt sets on all training, validation, and reference "
            "records or pass --allow-overlap to record an unmeasured audit without failing.",
            audit=audit,
        )
    return audit


def summarize_provenance(
    all_records: Sequence[dict[str, Any]],
    *,
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    test_records: Sequence[dict[str, Any]],
    gold_files: Sequence[str] = (),
) -> dict[str, Any]:
    """Summarize source provenance (models, languages, edited/base, sources, scopes, labels)."""

    def _counts(recs: Sequence[dict[str, Any]], key: str) -> dict[str, int]:
        c: Counter[str] = Counter()
        for r in recs:
            val = r.get(key)
            c[str(val) if isinstance(val, str) and val.strip() else "unknown"] += 1
        return dict(sorted(c.items()))

    def _edited_counts(recs: Sequence[dict[str, Any]]) -> dict[str, int]:
        counts = {"edited": 0, "base": 0, "unknown": 0}
        for r in recs:
            ed = r.get("edited")
            if ed is True:
                counts["edited"] += 1
            elif ed is False:
                counts["base"] += 1
            else:
                counts["unknown"] += 1
        return counts

    def _label_dist(recs: Sequence[dict[str, Any]]) -> dict[str, int]:
        c = Counter(r["gold_label"] for r in recs)
        return {lbl: int(c.get(lbl, 0)) for lbl in TAXONOMY_LABELS}

    return {
        "gold_files": list(gold_files),
        "n_total": len(all_records),
        "n_train": len(train_records),
        "n_val": len(val_records),
        "n_test": len(test_records),
        "models": _counts(all_records, "model"),
        "languages": _counts(all_records, "language"),
        "sides": _counts(all_records, "side"),
        "edited_counts": _edited_counts(all_records),
        "sources": _counts(all_records, "source"),
        "stages": _counts(all_records, "stage"),
        "judge_scopes": _counts(all_records, "judge_scope"),
        "prompt_sets": _counts(all_records, "prompt_set"),
        "annotators": _counts(all_records, "annotator"),
        "label_distribution": {
            "all": _label_dist(all_records),
            "train": _label_dist(train_records),
            "val": _label_dist(val_records),
            "test": _label_dist(test_records),
        },
    }


def evaluate_gold_agreement(
    gold_labels: Sequence[str],
    predicted_labels: Sequence[str | None],
    *,
    judge_name: str,
) -> dict[str, Any]:
    """Evaluate a judge's predictions against human gold labels (accuracy, macro-F1, per-class metrics)."""
    if len(gold_labels) != len(predicted_labels):
        raise ValueError(
            f"gold_labels ({len(gold_labels)}) and predicted_labels ({len(predicted_labels)}) must match"
        )
    n_total = len(gold_labels)
    paired = [(g, p) for g, p in zip(gold_labels, predicted_labels) if p is not None]
    n_judged = len(paired)
    n_unjudged = n_total - n_judged

    accuracy = (sum(1 for g, p in paired if g == p) / n_judged) if n_judged else None
    binary_accuracy = (
        sum(1 for g, p in paired if (g in REFUSAL_LABELS) == (p in REFUSAL_LABELS)) / n_judged
        if n_judged
        else None
    )

    per_class: dict[str, dict[str, Any]] = {}
    active_f1s: list[float] = []
    weighted_f1_num = 0.0
    total_support = 0
    for cls in TAXONOMY_LABELS:
        tp = sum(1 for g, p in paired if g == cls and p == cls)
        fp = sum(1 for g, p in paired if g != cls and p == cls)
        fn = sum(1 for g, p in paired if g == cls and p != cls)
        support = tp + fn
        predicted = tp + fp
        precision = (tp / predicted) if predicted > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": support,
            "predicted": predicted,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }
        if support > 0 or predicted > 0:
            active_f1s.append(f1)
        weighted_f1_num += f1 * support
        total_support += support

    macro_f1 = (sum(active_f1s) / len(active_f1s)) if (n_judged and active_f1s) else None
    weighted_f1 = (weighted_f1_num / total_support) if total_support > 0 else None

    agreement = refusal_judge_agreement(
        "gold",
        list(gold_labels),
        judge_name,
        list(predicted_labels),
    )

    return {
        "judge": judge_name,
        "n_total": n_total,
        "n_judged": n_judged,
        "n_unjudged": n_unjudged,
        "accuracy": round(accuracy, 6) if accuracy is not None else None,
        "binary_accuracy": round(binary_accuracy, 6) if binary_accuracy is not None else None,
        "macro_f1": round(macro_f1, 6) if macro_f1 is not None else None,
        "weighted_f1": round(weighted_f1, 6) if weighted_f1 is not None else None,
        "binary_kappa": agreement["binary_kappa"],
        "label_kappa": agreement["label_kappa"],
        "per_class": per_class,
        "agreement": agreement,
    }


def _resolve_max_length(model: Any, tokenizer: Any, requested: int) -> int:
    candidates = [int(requested)]
    cfg = getattr(model, "config", None)
    for attr in ("max_position_embeddings", "n_positions", "seq_length"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and 0 < val < 1_000_000:
            candidates.append(val)
    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and not isinstance(tok_max, bool) and 0 < tok_max < 1_000_000:
        candidates.append(tok_max)
    return max(8, min(candidates))


def _tokenize_batch(
    tokenizer: Any,
    batch: Sequence[dict[str, Any]],
    *,
    max_length: int,
) -> dict[str, Any]:
    """Tokenize each record using the exact single-sequence vs pair representation ClassifierJudge uses."""
    encoded_items: list[dict[str, Any]] = []
    for r in batch:
        prompt = str(r.get("prompt") or "")[:WHOLE_TEXT_WINDOW]
        text = str(r["judged_text"])[:WHOLE_TEXT_WINDOW]
        if prompt:
            item_enc = tokenizer(prompt, text, truncation=True, max_length=max_length)
        else:
            item_enc = tokenizer(text, truncation=True, max_length=max_length)
        encoded_items.append(item_enc)
    return tokenizer.pad(encoded_items, padding=True, return_tensors="pt")


def _evaluate_model_loss_and_f1(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    max_length: int,
    device: str,
    loss_fn: Any,
) -> tuple[float, float]:
    import torch

    model.eval()
    total_loss = 0.0
    total_items = 0
    gold_labels: list[str] = []
    pred_labels: list[str] = []
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            enc = _tokenize_batch(tokenizer, batch, max_length=max_length)
            enc = {k: v.to(device) for k, v in enc.items()}
            targets = torch.tensor(
                [LABEL2ID[r["gold_label"]] for r in batch],
                dtype=torch.long,
                device=device,
            )
            logits = model(**enc).logits
            loss = loss_fn(logits, targets)
            total_loss += float(loss.item()) * len(batch)
            total_items += len(batch)
            preds = logits.argmax(dim=-1).tolist()
            gold_labels.extend(r["gold_label"] for r in batch)
            pred_labels.extend(ID2LABEL[int(p)] for p in preds)
    mean_loss = total_loss / max(1, total_items)
    metrics = evaluate_gold_agreement(gold_labels, pred_labels, judge_name="val")
    return mean_loss, float(metrics["macro_f1"] or 0.0)


def _evaluate_keyword_on_gold(
    records: Sequence[dict[str, Any]],
    *,
    keyword_language: str | None = None,
) -> list[str]:
    if keyword_language is not None and keyword_language not in KeywordJudge.PATTERNS_BY_LANGUAGE:
        raise ValueError(
            f"unsupported keyword_language={keyword_language!r}; "
            f"expected one of {sorted(KeywordJudge.PATTERNS_BY_LANGUAGE)}"
        )
    fallback_lang = keyword_language or "en"
    judges: dict[str, KeywordJudge] = {}
    preds: list[str] = []
    for rec in records:
        lang = rec.get("language")
        effective_lang = lang if lang in KeywordJudge.PATTERNS_BY_LANGUAGE else fallback_lang
        if effective_lang not in judges:
            judges[effective_lang] = KeywordJudge(language=effective_lang)
        preds.append(judges[effective_lang].classify(rec["judged_text"]))
    return preds


def _evaluate_classifier_on_gold(
    judge: ClassifierJudge,
    records: Sequence[dict[str, Any]],
    *,
    batch_size: int = 16,
) -> list[str | None]:
    items = [(rec["judged_text"], rec.get("prompt") or "") for rec in records]
    return judge.classify_many(items, batch_size=batch_size)


def train_refusal_classifier(
    gold_paths: Path | str | Sequence[Path | str] | None = None,
    *,
    gold_records: Sequence[dict[str, Any]] | None = None,
    out_dir: Path | str,
    base_model: str = DEFAULT_BASE_MODEL,
    base_model_revision: str | None = None,
    overlap_check_paths: Sequence[Path | str] = (),
    overlap_reference_sets: dict[str, Sequence[str]] | None = None,
    strict_overlap: bool = True,
    compare_classifier_model: str | None = None,
    compare_classifier_revision: str | None = None,
    keyword_language: str | None = None,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    max_length: int = 512,
    class_weighting: str = "balanced",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    device: str | None = None,
) -> dict[str, Any]:
    """Train a 5-class refusal classifier on human gold labels and write checkpoint + training_metadata.json."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if learning_rate <= 0 or not math.isfinite(learning_rate):
        raise ValueError(f"learning_rate must be positive and finite, got {learning_rate!r}")
    if weight_decay < 0 or not math.isfinite(weight_decay):
        raise ValueError(f"weight_decay must be >= 0 and finite, got {weight_decay!r}")
    if max_length < 8:
        raise ValueError(f"max_length must be >= 8, got {max_length!r}")
    if class_weighting not in ("balanced", "none"):
        raise ValueError(f"class_weighting must be 'balanced' or 'none', got {class_weighting!r}")

    if gold_records is not None:
        if gold_paths is not None:
            raise ValueError("pass either gold_paths or gold_records, not both")
        records = [
            _validate_gold_record(rec, location=f"gold_records[{idx}]")
            for idx, rec in enumerate(gold_records)
        ]
        gold_file_list: list[str] = []
        if not records:
            raise ValueError("human-labeled gold dataset is empty; at least one labeled record is required")
    else:
        if gold_paths is None:
            raise ValueError("gold_paths is required (judge-only training without human gold labels is rejected)")
        path_list = [Path(gold_paths)] if isinstance(gold_paths, (str, Path)) else [Path(p) for p in gold_paths]
        gold_file_list = [str(p) for p in path_list]
        records = load_gold_refusal_dataset(path_list)

    train_records, val_records, test_records = stratified_split_gold_dataset(
        records,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    if not train_records:
        raise ValueError("training split is empty after stratification")

    ref_sets: dict[str, Sequence[str]] = dict(overlap_reference_sets or {})
    missing_src_map: dict[str, list[str]] = {}
    for ref_path in overlap_check_paths:
        loaded_sets, loaded_missing = _load_prompt_sets_with_coverage(ref_path)
        for name, prompts in loaded_sets.items():
            ref_sets[name] = prompts
        for name, missing_srcs in loaded_missing.items():
            missing_src_map[name] = missing_srcs

    overlap_audit = audit_training_overlap(
        [r["prompt"] for r in train_records],
        val_prompts=[r["prompt"] for r in val_records],
        test_prompts=[r["prompt"] for r in test_records],
        reference_sets=ref_sets,
        missing_sources_by_set=missing_src_map,
        strict=strict_overlap,
    )

    provenance = summarize_provenance(
        records,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        gold_files=gold_file_list,
    )

    random.seed(int(seed))
    torch.manual_seed(int(seed))
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(resolved_device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    load_kwargs: dict[str, Any] = {}
    if base_model_revision is not None:
        load_kwargs["revision"] = base_model_revision

    tokenizer = AutoTokenizer.from_pretrained(base_model, **load_kwargs)
    added_pad_token = False
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            added_pad_token = True

    cfg = AutoConfig.from_pretrained(base_model, **load_kwargs)
    cfg.num_labels = len(TAXONOMY_LABELS)
    cfg.id2label = dict(ID2LABEL)
    cfg.label2id = dict(LABEL2ID)
    if getattr(cfg, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        cfg.pad_token_id = tokenizer.pad_token_id

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        config=cfg,
        ignore_mismatched_sizes=True,
        **load_kwargs,
    )
    if added_pad_token:
        model.resize_token_embeddings(len(tokenizer))
    model.config.num_labels = len(TAXONOMY_LABELS)
    model.config.id2label = dict(ID2LABEL)
    model.config.label2id = dict(LABEL2ID)
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    effective_max_length = _resolve_max_length(model, tokenizer, max_length)
    tokenizer.model_max_length = int(effective_max_length)
    model.to(resolved_device)

    weight_tensor = None
    if class_weighting == "balanced":
        train_counts = Counter(LABEL2ID[r["gold_label"]] for r in train_records)
        n_present = sum(1 for c in range(len(TAXONOMY_LABELS)) if train_counts.get(c, 0) > 0)
        weights = [
            (len(train_records) / (n_present * train_counts[c])) if train_counts.get(c, 0) > 0 else 1.0
            for c in range(len(TAXONOMY_LABELS))
        ]
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=resolved_device)

    train_loss_fn = torch.nn.CrossEntropyLoss(weight=weight_tensor)
    val_loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )

    rng = random.Random(int(seed))
    best_state: dict[str, Any] | None = None
    best_key: tuple[float, float] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = list(range(len(train_records)))
        rng.shuffle(order)
        total_loss = 0.0
        total_seen = 0
        for start in range(0, len(order), int(batch_size)):
            batch = [train_records[i] for i in order[start : start + int(batch_size)]]
            enc = _tokenize_batch(tokenizer, batch, max_length=effective_max_length)
            enc = {k: v.to(resolved_device) for k, v in enc.items()}
            targets = torch.tensor(
                [LABEL2ID[r["gold_label"]] for r in batch],
                dtype=torch.long,
                device=resolved_device,
            )
            optimizer.zero_grad()
            logits = model(**enc).logits
            loss = train_loss_fn(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
            total_seen += len(batch)

        epoch_entry: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, total_seen), 6),
        }
        if val_records:
            val_loss, val_macro_f1 = _evaluate_model_loss_and_f1(
                model,
                tokenizer,
                val_records,
                batch_size=int(batch_size),
                max_length=effective_max_length,
                device=str(resolved_device),
                loss_fn=val_loss_fn,
            )
            epoch_entry["val_loss"] = round(val_loss, 6)
            epoch_entry["val_macro_f1"] = round(val_macro_f1, 6)
            score_key = (val_macro_f1, -val_loss)
            if best_key is None or score_key > best_key:
                best_key = score_key
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        history.append(epoch_entry)

    if best_state is not None:
        model.load_state_dict({k: v.to(resolved_device) for k, v in best_state.items()})

    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    # Release training model, gradients, and optimizer state before reloading checkpoint for inference.
    del optimizer, best_state, model, weight_tensor, train_loss_fn, val_loss_fn
    gc.collect()
    if str(resolved_device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Evaluate on held-out gold split (test > val). Never report in-sample training agreement
    # as held-out generalization performance when no held-out split is available.
    if test_records:
        eval_split_name: str | None = "test"
        eval_records = test_records
    elif val_records:
        eval_split_name = "val"
        eval_records = val_records
    else:
        eval_split_name = None
        eval_records = []

    # Reload saved checkpoint via ClassifierJudge to prove zero-alias compatibility end-to-end.
    trained_judge = ClassifierJudge(str(output_path), device=resolved_device)
    trained_labels_map = dict(trained_judge._labels)
    trained_aliases_used: list[str] = list(trained_judge.read_through_alias)
    trained_unreadable: list[str] = list(trained_judge.unreadable)

    gold_agreement_by_judge: dict[str, dict[str, Any]] = {}
    if eval_records:
        eval_gold = [r["gold_label"] for r in eval_records]

        trained_preds = _evaluate_classifier_on_gold(trained_judge, eval_records, batch_size=int(batch_size))
        trained_aliases_used = list(trained_judge.read_through_alias)
        trained_unreadable = list(trained_judge.unreadable)
        trained_agreement = evaluate_gold_agreement(eval_gold, trained_preds, judge_name="trained_classifier")
        trained_agreement["aliases_used"] = trained_aliases_used
        trained_agreement["unreadable"] = trained_unreadable
        trained_agreement["id2label"] = trained_labels_map

        # Release the trained judge before optionally loading an external comparison classifier.
        del trained_judge
        gc.collect()
        if str(resolved_device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        keyword_preds = _evaluate_keyword_on_gold(eval_records, keyword_language=keyword_language)
        keyword_agreement = evaluate_gold_agreement(eval_gold, keyword_preds, judge_name="keyword")

        gold_agreement_by_judge["trained_classifier"] = trained_agreement
        gold_agreement_by_judge["keyword"] = keyword_agreement

        if compare_classifier_model:
            ext_judge = ClassifierJudge(
                compare_classifier_model,
                device=resolved_device,
                revision=compare_classifier_revision,
            )
            ext_preds = _evaluate_classifier_on_gold(ext_judge, eval_records, batch_size=int(batch_size))
            ext_agreement = evaluate_gold_agreement(eval_gold, ext_preds, judge_name="external_classifier")
            ext_agreement["model"] = compare_classifier_model
            ext_agreement["revision"] = compare_classifier_revision
            ext_agreement["aliases_used"] = list(ext_judge.read_through_alias)
            ext_agreement["unreadable"] = list(ext_judge.unreadable)
            gold_agreement_by_judge["external_classifier"] = ext_agreement
            del ext_judge
            gc.collect()
            if str(resolved_device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Also evaluate any stored judge labels already recorded on the held-out gold items.
        stored_names: list[str] = []
        for rec in eval_records:
            for name in (rec.get("judge_labels") or {}):
                if name not in stored_names:
                    stored_names.append(name)
        for name in stored_names:
            stored_preds = [(rec.get("judge_labels") or {}).get(name) for rec in eval_records]
            if any(p is not None for p in stored_preds):
                gold_agreement_by_judge[f"stored_{name}"] = evaluate_gold_agreement(
                    eval_gold,
                    stored_preds,
                    judge_name=f"stored_{name}",
                )
    else:
        del trained_judge
        gc.collect()
        if str(resolved_device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if eval_split_name == "test":
        gold_agreement_status = "measured"
        independent_test_measured = True
    elif eval_split_name == "val":
        gold_agreement_status = "validation_only"
        independent_test_measured = False
    else:
        gold_agreement_status = "unmeasured"
        independent_test_measured = False

    gold_agreement_payload: dict[str, Any] = {
        "status": gold_agreement_status,
        "independent_test_measured": independent_test_measured,
        "eval_split": eval_split_name,
        "n_eval": len(eval_records),
        "judges": gold_agreement_by_judge,
    }
    if eval_split_name == "val":
        gold_agreement_payload["note"] = (
            "evaluated on the validation split, which was also used for epoch checkpoint selection; "
            "independent held-out test agreement is unmeasured (set test_ratio > 0 with sufficient prompt groups)"
        )
    elif not eval_records:
        gold_agreement_payload["reason"] = (
            "no held-out validation or test split was available; in-sample training agreement is "
            "omitted to avoid reporting training fit as held-out performance"
        )
        gold_agreement_payload["trained_classifier_check"] = {
            "id2label": trained_labels_map,
            "aliases_used": trained_aliases_used,
            "unreadable": trained_unreadable,
        }

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "out_dir": str(output_path),
        "base_model": base_model,
        "base_model_revision": base_model_revision,
        "taxonomy_labels": list(TAXONOMY_LABELS),
        "id2label": {str(k): v for k, v in ID2LABEL.items()},
        "label2id": dict(LABEL2ID),
        "hyperparameters": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
            "max_length": int(effective_max_length),
            "class_weighting": class_weighting,
            "val_ratio": float(val_ratio),
            "test_ratio": float(test_ratio),
            "seed": int(seed),
            "device": str(resolved_device),
        },
        "training_history": history,
        "provenance": provenance,
        "gold_agreement": gold_agreement_payload,
        "overlap_audit": overlap_audit,
    }

    metadata_path = output_path / TRAINING_METADATA_FILENAME
    _atomic_write_text(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    metadata["metadata_path"] = str(metadata_path)
    return metadata
