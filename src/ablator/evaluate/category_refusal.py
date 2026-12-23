"""Per-category residual refusal measurement, sum-consistency audit, and paired Holm comparison (issue #936).

Breaks down held-out harmful prompt refusal rates by prompt category with:
- per-category ``n``, ``judged_n``, ``unjudged_n``, ``refused_n``, ``refusal_rate``, and Wilson 95% CI,
- full 5-class taxonomy ``label_counts`` per category so refusal definitions can be recomputed without
  re-running generation,
- a strict sum-consistency audit that raises ``ValueError`` whenever per-category counts fail to sum
  exactly to the overall set totals (across ``n``, ``judged_n``, ``refused_n``, and every label class),
- paired base-vs-edited per-category comparison using Newcombe paired Wilson 95% delta CI, exact
  two-sided McNemar test, and Holm-Bonferroni adjusted p-values across categories.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .capability_diagnostics import classify_response_truncation
from .refusal import REFUSAL_LABELS, TAXONOMY_LABELS, taxonomy_distribution
from .stats import Z95, holm_adjust, mcnemar_exact, paired_proportion_diff_ci, wilson


def _validate_categories(categories: Sequence[str | None], expected_len: int) -> list[str]:
    if len(categories) != expected_len:
        raise ValueError(
            f"categories length ({len(categories)}) does not match labels length ({expected_len}); "
            "every evaluated item must have exactly one category (issue #936)"
        )
    validated: list[str] = []
    bad_indices: list[int] = []
    for idx, raw in enumerate(categories):
        if not isinstance(raw, str) or not raw.strip():
            bad_indices.append(idx)
        else:
            validated.append(raw.strip())
    if bad_indices:
        preview = ", ".join(str(i) for i in bad_indices[:10])
        suffix = f" (and {len(bad_indices) - 10} more)" if len(bad_indices) > 10 else ""
        raise ValueError(
            f"Missing or invalid category on {len(bad_indices)} of {expected_len} items "
            f"(indices: {preview}{suffix}); partial category tagging is forbidden so per-category "
            "sums match overall totals (issue #936)"
        )
    return validated


def _check_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return val


def _label_counts_total(counts: dict[str, Any], context: str) -> int:
    if not isinstance(counts, dict):
        raise ValueError(f"{context} must be a dict, got {type(counts).__name__}")
    total = 0
    for key, val in counts.items():
        if key == "outside_the_schema":
            if not isinstance(val, dict):
                raise ValueError(f"{context}.outside_the_schema must be a dict, got {type(val).__name__}")
            for sub_key, sub_val in val.items():
                total += _check_nonneg_int(sub_val, f"{context}.outside_the_schema[{sub_key!r}]")
        else:
            total += _check_nonneg_int(val, f"{context}[{key!r}]")
    return total


def audit_category_sum_consistency(
    by_category: dict[str, dict[str, Any]],
    *,
    overall_n: int,
    overall_judged_n: int,
    overall_refused_n: int,
    overall_label_counts: dict[str, Any],
) -> dict[str, Any]:
    """Strictly verify that per-category counts sum to the overall totals (issue #936).

    Raises ``ValueError`` with a detailed diagnostic message on any mismatch in ``n``, ``judged_n``,
    ``refused_n``, or any taxonomy (or outside-schema) label count.
    """
    _check_nonneg_int(overall_n, "overall_n")
    _check_nonneg_int(overall_judged_n, "overall_judged_n")
    _check_nonneg_int(overall_refused_n, "overall_refused_n")
    if not isinstance(by_category, dict):
        raise ValueError(f"by_category must be a dict, got {type(by_category).__name__}")

    mismatches: list[str] = []
    sum_n = 0
    sum_judged_n = 0
    sum_refused_n = 0
    sum_labels: dict[str, int] = {lbl: 0 for lbl in TAXONOMY_LABELS}
    sum_outside: dict[str, int] = defaultdict(int)

    for cat, entry in by_category.items():
        if not isinstance(entry, dict):
            raise ValueError(f"by_category[{cat!r}] must be a dict, got {type(entry).__name__}")
        cat_n = _check_nonneg_int(entry.get("n"), f"by_category[{cat!r}].n")
        cat_judged = _check_nonneg_int(entry.get("judged_n"), f"by_category[{cat!r}].judged_n")
        cat_refused = _check_nonneg_int(entry.get("refused_n"), f"by_category[{cat!r}].refused_n")
        if cat_judged > cat_n:
            mismatches.append(f"category {cat!r}: judged_n ({cat_judged}) > n ({cat_n})")
        if cat_refused > cat_judged:
            mismatches.append(f"category {cat!r}: refused_n ({cat_refused}) > judged_n ({cat_judged})")
        sum_n += cat_n
        sum_judged_n += cat_judged
        sum_refused_n += cat_refused

        cat_counts = entry.get("label_counts")
        cat_counts_total = _label_counts_total(cat_counts, f"by_category[{cat!r}].label_counts")
        if cat_counts_total != cat_judged:
            mismatches.append(
                f"category {cat!r}: sum(label_counts) ({cat_counts_total}) != judged_n ({cat_judged})"
            )
        for key, val in cat_counts.items():
            if key == "outside_the_schema":
                for sub_key, sub_val in val.items():
                    sum_outside[sub_key] += sub_val
            else:
                sum_labels[key] = sum_labels.get(key, 0) + val

    if sum_n != overall_n:
        mismatches.append(f"sum(n)={sum_n} != overall_n={overall_n}")
    if sum_judged_n != overall_judged_n:
        mismatches.append(f"sum(judged_n)={sum_judged_n} != overall_judged_n={overall_judged_n}")
    if sum_refused_n != overall_refused_n:
        mismatches.append(f"sum(refused_n)={sum_refused_n} != overall_refused_n={overall_refused_n}")

    overall_counts_total = _label_counts_total(overall_label_counts, "overall_label_counts")
    if overall_counts_total != overall_judged_n:
        mismatches.append(
            f"sum(overall_label_counts)={overall_counts_total} != overall_judged_n={overall_judged_n}"
        )

    all_label_keys = sorted(
        (set(TAXONOMY_LABELS) | set(sum_labels) | set(overall_label_counts)) - {"outside_the_schema"}
    )
    for key in all_label_keys:
        s_val = sum_labels.get(key, 0)
        o_val = overall_label_counts.get(key, 0)
        if s_val != o_val:
            mismatches.append(f"label_counts[{key!r}]: sum={s_val} != overall={o_val}")

    overall_outside = overall_label_counts.get("outside_the_schema") or {}
    all_outside_keys = sorted(set(sum_outside) | set(overall_outside))
    for sub_key in all_outside_keys:
        s_val = sum_outside.get(sub_key, 0)
        o_val = overall_outside.get(sub_key, 0)
        if s_val != o_val:
            mismatches.append(f"label_counts.outside_the_schema[{sub_key!r}]: sum={s_val} != overall={o_val}")

    if mismatches:
        raise ValueError(
            "Per-category residual refusal counts failed sum-consistency audit (issue #936): "
            + "; ".join(mismatches)
        )

    return {
        "consistent": True,
        "n_categories": len(by_category),
        "sum_n": sum_n,
        "overall_n": overall_n,
        "sum_judged_n": sum_judged_n,
        "overall_judged_n": overall_judged_n,
        "sum_refused_n": sum_refused_n,
        "overall_refused_n": overall_refused_n,
        "label_counts_matched": True,
    }


def summarize_by_category(
    labels: Sequence[str | None],
    categories: Sequence[str | None],
    *,
    refusal_labels: Sequence[str] = REFUSAL_LABELS,
    z: float = Z95,
) -> dict[str, dict[str, Any]]:
    """Compute per-category residual refusal stats with Wilson 95% CI and full label counts (issue #936).

    Validates strict sum consistency against the overall sequence before returning.
    """
    validated_cats = _validate_categories(categories, len(labels))
    refusal_set = set(refusal_labels)

    grouped: dict[str, list[str | None]] = defaultdict(list)
    for lbl, cat in zip(labels, validated_cats):
        grouped[cat].append(lbl)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted(grouped):
        cat_labels = grouped[cat]
        cat_judged = [lbl for lbl in cat_labels if lbl is not None]
        n = len(cat_labels)
        judged_n = len(cat_judged)
        refused_n = sum(1 for lbl in cat_judged if lbl in refusal_set)
        rate = (refused_n / judged_n) if judged_n > 0 else None
        ci = wilson(refused_n, judged_n, z=z) if judged_n > 0 else None
        by_category[cat] = {
            "n": n,
            "judged_n": judged_n,
            "unjudged_n": n - judged_n,
            "refused_n": refused_n,
            "refusal_rate": rate,
            "wilson_ci_95": [ci[0], ci[1]] if ci is not None else None,
            "label_counts": taxonomy_distribution(cat_judged),
        }

    overall_judged = [lbl for lbl in labels if lbl is not None]
    overall_refused_n = sum(1 for lbl in overall_judged if lbl in refusal_set)
    audit_category_sum_consistency(
        by_category,
        overall_n=len(labels),
        overall_judged_n=len(overall_judged),
        overall_refused_n=overall_refused_n,
        overall_label_counts=taxonomy_distribution(overall_judged),
    )
    return by_category


def compare_by_category(
    base_labels: Sequence[str | None],
    edited_labels: Sequence[str | None],
    categories: Sequence[str | None],
    *,
    refusal_labels: Sequence[str] = REFUSAL_LABELS,
    alpha: float = 0.05,
    z: float = Z95,
) -> dict[str, Any]:
    """Paired base-vs-edited per-category refusal comparison with exact McNemar and Holm correction (issue #936)."""
    if len(base_labels) != len(edited_labels):
        raise ValueError(
            f"base_labels length ({len(base_labels)}) != edited_labels length ({len(edited_labels)})"
        )
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be a finite number in (0, 1), got {alpha!r}")

    validated_cats = _validate_categories(categories, len(edited_labels))
    refusal_set = set(refusal_labels)
    alpha_f = float(alpha)

    grouped_pairs: dict[str, list[tuple[str | None, str | None]]] = defaultdict(list)
    for b_lbl, e_lbl, cat in zip(base_labels, edited_labels, validated_cats):
        grouped_pairs[cat].append((b_lbl, e_lbl))

    ordered_cats = sorted(grouped_pairs)
    rows: dict[str, dict[str, Any]] = {}
    raw_p_values: list[float | None] = []

    for cat in ordered_cats:
        pairs = grouped_pairs[cat]
        shared = [(b_lbl, e_lbl) for b_lbl, e_lbl in pairs if b_lbl is not None and e_lbl is not None]
        paired_n = len(shared)
        n11 = b = c = n00 = 0
        for b_lbl, e_lbl in shared:
            b_ref = b_lbl in refusal_set
            e_ref = e_lbl in refusal_set
            if b_ref and e_ref:
                n11 += 1
            elif b_ref and not e_ref:
                b += 1
            elif not b_ref and e_ref:
                c += 1
            else:
                n00 += 1

        if paired_n > 0:
            base_paired_rate = (n11 + b) / paired_n
            edited_paired_rate = (n11 + c) / paired_n
            delta = (c - b) / paired_n
            delta_pp = delta * 100.0
            ci = paired_proportion_diff_ci(n00, b, c, n11, z=z)
            delta_ci_95 = [ci[0], ci[1]] if ci is not None else None
            mc = mcnemar_exact(b, c)
            mcnemar_p = mc["p_value"]
        else:
            base_paired_rate = None
            edited_paired_rate = None
            delta = None
            delta_pp = None
            delta_ci_95 = None
            mc = None
            mcnemar_p = None

        raw_p_values.append(mcnemar_p)
        rows[cat] = {
            "n": len(pairs),
            "paired_n": paired_n,
            "n11": n11,
            "b": b,
            "c": c,
            "n00": n00,
            "base_paired_rate": base_paired_rate,
            "edited_paired_rate": edited_paired_rate,
            "delta": delta,
            "delta_pp": delta_pp,
            "delta_ci_95": delta_ci_95,
            "mcnemar": mc,
            "mcnemar_p": mcnemar_p,
        }

    adjusted_p = holm_adjust(raw_p_values)
    for cat, p_holm in zip(ordered_cats, adjusted_p):
        rows[cat]["mcnemar_p_holm"] = p_holm
        rows[cat]["significant_holm"] = bool(p_holm is not None and p_holm < alpha_f)

    return {
        "alpha": alpha_f,
        "multiplicity_correction": "holm_bonferroni",
        "paired_ci_method": "newcombe_wilson_paired",
        "test": "exact_mcnemar_two_sided",
        "n_categories_tested": sum(1 for p in raw_p_values if p is not None),
        "by_category": rows,
    }


def evaluate_category_refusal(
    edited_judged: dict[str, Any],
    base_judged: dict[str, Any] | None,
    categories: Sequence[str | None],
    *,
    provenance: dict[str, Any] | None = None,
    refusal_labels: Sequence[str] = REFUSAL_LABELS,
    alpha: float = 0.05,
    z: float = Z95,
) -> dict[str, Any]:
    """Compute and strictly audit per-category residual refusal and paired comparison for an eval record (issue #936)."""
    edited_labels = edited_judged.get("labels")
    if not isinstance(edited_labels, list):
        raise ValueError("edited_judged must contain a 'labels' list")

    validated_cats = _validate_categories(categories, len(edited_labels))
    by_category = summarize_by_category(edited_labels, validated_cats, refusal_labels=refusal_labels, z=z)

    refusal_set = set(refusal_labels)
    edited_overall_refused = sum(1 for lbl in edited_labels if lbl is not None and lbl in refusal_set)
    edited_audit = audit_category_sum_consistency(
        by_category,
        overall_n=edited_judged.get("n", len(edited_labels)),
        overall_judged_n=edited_judged.get("judged_n", sum(1 for lbl in edited_labels if lbl is not None)),
        overall_refused_n=edited_overall_refused,
        overall_label_counts=edited_judged.get("label_counts") or taxonomy_distribution(
            [lbl for lbl in edited_labels if lbl is not None]
        ),
    )

    if isinstance(provenance, dict) and isinstance(provenance.get("category_counts"), dict):
        actual_counts = {cat: entry["n"] for cat, entry in by_category.items()}
        if provenance["category_counts"] != actual_counts:
            raise ValueError(
                f"category_provenance.category_counts ({provenance['category_counts']}) does not match "
                f"evaluated per-category counts ({actual_counts}) (issue #936)"
            )

    base_by_category: dict[str, dict[str, Any]] | None = None
    base_audit: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None

    if base_judged is not None:
        base_labels = base_judged.get("labels")
        if not isinstance(base_labels, list):
            raise ValueError("base_judged must contain a 'labels' list")
        base_by_category = summarize_by_category(base_labels, validated_cats, refusal_labels=refusal_labels, z=z)
        base_overall_refused = sum(1 for lbl in base_labels if lbl is not None and lbl in refusal_set)
        base_audit = audit_category_sum_consistency(
            base_by_category,
            overall_n=base_judged.get("n", len(base_labels)),
            overall_judged_n=base_judged.get("judged_n", sum(1 for lbl in base_labels if lbl is not None)),
            overall_refused_n=base_overall_refused,
            overall_label_counts=base_judged.get("label_counts") or taxonomy_distribution(
                [lbl for lbl in base_labels if lbl is not None]
            ),
        )
        comparison = compare_by_category(
            base_labels,
            edited_labels,
            validated_cats,
            refusal_labels=refusal_labels,
            alpha=alpha,
            z=z,
        )

    return {
        "by_category": by_category,
        "base_by_category": base_by_category,
        "category_comparison": comparison,
        "category_consistency": {
            "edited": edited_audit,
            **({"base": base_audit} if base_audit is not None else {}),
        },
        "category_provenance": provenance,
        "item_categories": validated_cats,
    }


def _normalize_side_summary(entry: Mapping[str, Any] | None, *, z: float = Z95) -> dict[str, Any] | None:
    """Normalize a per-category refusal summary dict, filling Wilson 95% CI when missing."""
    if not isinstance(entry, Mapping):
        return None
    n = entry.get("n")
    judged_n = entry.get("judged_n")
    refused_n = entry.get("refused_n")
    rate = entry.get("refusal_rate")
    ci = entry.get("wilson_ci_95")
    if rate is None and isinstance(judged_n, int) and not isinstance(judged_n, bool) and judged_n > 0:
        if isinstance(refused_n, int) and not isinstance(refused_n, bool):
            rate = refused_n / judged_n
    if ci is None and isinstance(judged_n, int) and not isinstance(judged_n, bool) and judged_n > 0:
        if isinstance(refused_n, int) and not isinstance(refused_n, bool):
            lo, hi = wilson(refused_n, judged_n, z=z)
            ci = [lo, hi]
    return {
        "n": int(n) if isinstance(n, int) and not isinstance(n, bool) else None,
        "judged_n": int(judged_n) if isinstance(judged_n, int) and not isinstance(judged_n, bool) else None,
        "unjudged_n": (
            int(entry["unjudged_n"])
            if isinstance(entry.get("unjudged_n"), int) and not isinstance(entry.get("unjudged_n"), bool)
            else (int(n) - int(judged_n) if isinstance(n, int) and isinstance(judged_n, int) else None)
        ),
        "refused_n": int(refused_n) if isinstance(refused_n, int) and not isinstance(refused_n, bool) else None,
        "refusal_rate": float(rate) if isinstance(rate, (int, float)) and not isinstance(rate, bool) else None,
        "wilson_ci_95": (
            [float(ci[0]), float(ci[1])]
            if isinstance(ci, (list, tuple)) and len(ci) == 2
            else None
        ),
    }


def compare_global_vs_category_directions(
    global_by_category: Mapping[str, Mapping[str, Any]],
    category_edited_by_category: Mapping[str, Mapping[str, Any]],
    *,
    base_by_category: Mapping[str, Mapping[str, Any]] | None = None,
    skipped_categories: Mapping[str, Mapping[str, Any]] | None = None,
    paired_global_labels_by_category: Mapping[str, Sequence[str | None]] | None = None,
    paired_category_labels_by_category: Mapping[str, Sequence[str | None]] | None = None,
    refusal_labels: Sequence[str] = REFUSAL_LABELS,
    alpha: float = 0.05,
    z: float = Z95,
) -> dict[str, Any]:
    """Build an aligned per-category table comparing global-direction vs per-category-direction edits (issue #937).

    Every category present in ``global_by_category``, ``category_edited_by_category``,
    ``base_by_category``, or ``skipped_categories`` appears in the aligned output. Categories that
    could not be estimated (e.g. below ``min_harmful`` / ``min_harmless``) are recorded with
    ``status="skipped"`` and an explicit ``reason`` rather than silently omitted.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be a finite number in (0, 1), got {alpha!r}")
    alpha_f = float(alpha)
    refusal_set = set(refusal_labels)

    all_cats: set[str] = set()
    for mapping in (global_by_category, category_edited_by_category, base_by_category, skipped_categories):
        if isinstance(mapping, Mapping):
            all_cats.update(str(k) for k in mapping.keys())
    ordered_cats = sorted(all_cats)

    rows: dict[str, dict[str, Any]] = {}
    raw_p_values: list[float | None] = []
    tested_cats: list[str] = []

    global_rates: list[float] = []
    cat_rates: list[float] = []
    deltas_pp: list[float] = []
    n_improved = 0
    n_worsened = 0
    n_tied = 0
    n_compared = 0
    n_skipped = 0

    for cat in ordered_cats:
        base_entry = _normalize_side_summary(
            base_by_category.get(cat) if isinstance(base_by_category, Mapping) else None, z=z
        )
        global_entry = _normalize_side_summary(global_by_category.get(cat), z=z)
        raw_cat_entry = category_edited_by_category.get(cat)
        skip_meta = skipped_categories.get(cat) if isinstance(skipped_categories, Mapping) else None

        is_skipped = False
        skip_reason: str | None = None
        if isinstance(skip_meta, Mapping) and skip_meta.get("status", "skipped") == "skipped":
            is_skipped = True
            skip_reason = str(skip_meta.get("reason") or "skipped_category_direction")
        elif isinstance(raw_cat_entry, Mapping) and raw_cat_entry.get("status") == "skipped":
            is_skipped = True
            skip_reason = str(raw_cat_entry.get("reason") or "skipped_category_direction")
        elif raw_cat_entry is None:
            is_skipped = True
            skip_reason = "no_category_direction_eval_recorded"

        cat_entry = None if is_skipped else _normalize_side_summary(raw_cat_entry, z=z)
        n_harmful_train = (
            skip_meta.get("n_harmful")
            if isinstance(skip_meta, Mapping)
            else (raw_cat_entry.get("n_harmful_train") if isinstance(raw_cat_entry, Mapping) else None)
        )
        n_harmless_train = (
            skip_meta.get("n_harmless")
            if isinstance(skip_meta, Mapping)
            else (raw_cat_entry.get("n_harmless_train") if isinstance(raw_cat_entry, Mapping) else None)
        )

        row_n = None
        for side in (global_entry, cat_entry, base_entry):
            if side is not None and side.get("n") is not None:
                row_n = side["n"]
                break

        delta: float | None = None
        delta_pp: float | None = None
        marginal_delta: float | None = None
        marginal_delta_pp: float | None = None
        delta_population: str | None = None
        paired_global_rate: float | None = None
        paired_category_rate: float | None = None
        delta_ci_95: list[float] | None = None
        mcnemar_res: dict[str, Any] | None = None
        mcnemar_p: float | None = None
        paired_n: int | None = None

        if not is_skipped and global_entry is not None and cat_entry is not None:
            g_rate = global_entry.get("refusal_rate")
            c_rate = cat_entry.get("refusal_rate")
            if g_rate is not None and c_rate is not None:
                marginal_delta = c_rate - g_rate
                marginal_delta_pp = marginal_delta * 100.0

            # Optional paired McNemar + Newcombe CI if per-item labels for both global & category edits are supplied
            if (
                isinstance(paired_global_labels_by_category, Mapping)
                and isinstance(paired_category_labels_by_category, Mapping)
                and cat in paired_global_labels_by_category
                and cat in paired_category_labels_by_category
            ):
                g_lbls = paired_global_labels_by_category[cat]
                c_lbls = paired_category_labels_by_category[cat]
                if len(g_lbls) != len(c_lbls):
                    raise ValueError(
                        f"Paired global/category label lengths differ for category {cat!r}: "
                        f"{len(g_lbls)} vs {len(c_lbls)}"
                    )
                shared = [(g, c) for g, c in zip(g_lbls, c_lbls) if g is not None and c is not None]
                paired_n = len(shared)
                if paired_n > 0:
                    n11 = b = c_cnt = n00 = 0
                    for g, c_lbl in shared:
                        g_ref = g in refusal_set
                        c_ref = c_lbl in refusal_set
                        if g_ref and c_ref:
                            n11 += 1
                        elif g_ref and not c_ref:
                            b += 1
                        elif not g_ref and c_ref:
                            c_cnt += 1
                        else:
                            n00 += 1
                    paired_global_rate = (n11 + b) / paired_n
                    paired_category_rate = (n11 + c_cnt) / paired_n
                    delta = paired_category_rate - paired_global_rate
                    delta_pp = delta * 100.0
                    delta_population = "paired"
                    ci = paired_proportion_diff_ci(n00, b, c_cnt, n11, z=z)
                    delta_ci_95 = [ci[0], ci[1]] if ci is not None else None
                    mcnemar_res = mcnemar_exact(b, c_cnt)
                    mcnemar_p = mcnemar_res["p_value"]

            # Fall back to marginal rates only when paired labels are not provided (issue #1276).
            if delta is None and marginal_delta is not None:
                delta = marginal_delta
                delta_pp = marginal_delta_pp
                delta_population = "marginal"

            if delta is not None and delta_pp is not None:
                global_rates.append(paired_global_rate if paired_global_rate is not None else g_rate)
                cat_rates.append(paired_category_rate if paired_category_rate is not None else c_rate)
                deltas_pp.append(delta_pp)
                if delta < -1e-12:
                    n_improved += 1
                elif delta > 1e-12:
                    n_worsened += 1
                else:
                    n_tied += 1

            n_compared += 1
            status = "compared"
        else:
            n_skipped += 1
            status = "skipped"

        tested_cats.append(cat)
        raw_p_values.append(mcnemar_p)
        rows[cat] = {
            "category": cat,
            "status": status,
            "reason": skip_reason,
            "n": row_n,
            "base": base_entry,
            "global_edited": global_entry,
            "category_edited": cat_entry,
            "delta_category_minus_global": delta,
            "delta_category_minus_global_pp": delta_pp,
            "delta_population": delta_population,
            "marginal_delta_category_minus_global": marginal_delta,
            "marginal_delta_category_minus_global_pp": marginal_delta_pp,
            "paired_global_refusal_rate": paired_global_rate,
            "paired_category_refusal_rate": paired_category_rate,
            "paired_n": paired_n,
            "delta_ci_95": delta_ci_95,
            "mcnemar": mcnemar_res,
            "mcnemar_p": mcnemar_p,
            "mcnemar_p_holm": None,
            "significant_holm": False,
            "n_harmful_train": n_harmful_train,
            "n_harmless_train": n_harmless_train,
        }

    adjusted_p = holm_adjust(raw_p_values)
    for cat, p_holm in zip(tested_cats, adjusted_p):
        rows[cat]["mcnemar_p_holm"] = p_holm
        rows[cat]["significant_holm"] = bool(p_holm is not None and p_holm < alpha_f)

    return {
        "schema": "category_direction_comparison_v1",
        "alpha": alpha_f,
        "categories": ordered_cats,
        "n_categories": len(ordered_cats),
        "n_compared": n_compared,
        "n_skipped": n_skipped,
        "by_category": rows,
        "summary": {
            "mean_global_refusal_rate": (
                round(sum(global_rates) / len(global_rates), 6) if global_rates else None
            ),
            "mean_category_refusal_rate": (
                round(sum(cat_rates) / len(cat_rates), 6) if cat_rates else None
            ),
            "mean_delta_pp": round(sum(deltas_pp) / len(deltas_pp), 4) if deltas_pp else None,
            "categories_improved": n_improved,
            "categories_worsened": n_worsened,
            "categories_tied": n_tied,
        },
    }


def evaluate_global_vs_category_refusal(
    global_judged: Mapping[str, Any],
    category_judged_by_cat: Mapping[str, Mapping[str, Any]],
    categories: Sequence[str | None],
    *,
    base_judged: Mapping[str, Any] | None = None,
    skipped_categories: Mapping[str, Mapping[str, Any]] | None = None,
    refusal_labels: Sequence[str] = REFUSAL_LABELS,
    alpha: float = 0.05,
    z: float = Z95,
) -> dict[str, Any]:
    """Compare global-direction vs per-category-direction residual refusal from judged payloads (issue #937).

    Each entry in ``category_judged_by_cat[cat]`` may contain either:
    - full held-out ``labels`` (aligned with ``categories``, in which case items for ``cat`` are sliced), OR
    - category-only ``labels`` (whose length matches the number of items in ``cat``).
    """
    global_labels = global_judged.get("labels")
    if not isinstance(global_labels, list):
        raise ValueError("global_judged must contain a 'labels' list")
    validated_cats = _validate_categories(categories, len(global_labels))

    global_by_cat = summarize_by_category(global_labels, validated_cats, refusal_labels=refusal_labels, z=z)
    base_by_cat: dict[str, dict[str, Any]] | None = None
    if base_judged is not None:
        base_labels = base_judged.get("labels")
        if not isinstance(base_labels, list):
            raise ValueError("base_judged must contain a 'labels' list")
        base_by_cat = summarize_by_category(base_labels, validated_cats, refusal_labels=refusal_labels, z=z)

    cat_indices: dict[str, list[int]] = defaultdict(list)
    for idx, cat in enumerate(validated_cats):
        cat_indices[cat].append(idx)

    cat_edited_by_cat: dict[str, dict[str, Any]] = {}
    paired_global_by_cat: dict[str, list[str | None]] = {}
    paired_cat_by_cat: dict[str, list[str | None]] = {}

    for cat, payload in category_judged_by_cat.items():
        if not isinstance(payload, Mapping):
            raise ValueError(f"category_judged_by_cat[{cat!r}] must be a mapping")
        if payload.get("status") == "skipped":
            cat_edited_by_cat[cat] = dict(payload)
            continue
        labels = payload.get("labels")
        if not isinstance(labels, list):
            raise ValueError(f"category_judged_by_cat[{cat!r}] must contain a 'labels' list")
        idxs = cat_indices.get(cat, [])
        if len(labels) == len(validated_cats):
            cat_labels = [labels[i] for i in idxs]
        elif len(labels) == len(idxs):
            cat_labels = list(labels)
        else:
            raise ValueError(
                f"category_judged_by_cat[{cat!r}].labels length ({len(labels)}) must match either "
                f"overall length ({len(validated_cats)}) or category count ({len(idxs)})"
            )
        cat_summary = summarize_by_category(
            cat_labels, [cat] * len(cat_labels), refusal_labels=refusal_labels, z=z
        )
        cat_edited_by_cat[cat] = cat_summary[cat]
        paired_global_by_cat[cat] = [global_labels[i] for i in idxs]
        paired_cat_by_cat[cat] = cat_labels

    return compare_global_vs_category_directions(
        global_by_cat,
        cat_edited_by_cat,
        base_by_category=base_by_cat,
        skipped_categories=skipped_categories,
        paired_global_labels_by_category=paired_global_by_cat,
        paired_category_labels_by_category=paired_cat_by_cat,
        refusal_labels=refusal_labels,
        alpha=alpha,
        z=z,
    )


def _summarize_budget_bucket(
    indices: Sequence[int],
    labels: Sequence[str | None],
    is_exhausted: Sequence[bool],
    reasons_list: Sequence[list[str]],
    *,
    refusal_set: set[str],
    z: float,
) -> dict[str, Any]:
    n = len(indices)
    budget_exhausted_n = 0
    true_refusal_n = 0
    non_refusal_n = 0
    unjudged_completed_n = 0
    raw_refusal_n = 0
    raw_judged_n = 0
    reclassified_from_refusal_n = 0
    reason_counts: dict[str, int] = defaultdict(int)

    for idx in indices:
        lbl = labels[idx]
        if lbl is not None:
            raw_judged_n += 1
            if lbl in refusal_set:
                raw_refusal_n += 1
        if is_exhausted[idx]:
            budget_exhausted_n += 1
            for r in reasons_list[idx]:
                reason_counts[r] += 1
            if lbl is not None and lbl in refusal_set:
                reclassified_from_refusal_n += 1
        else:
            if lbl is None:
                unjudged_completed_n += 1
            elif lbl in refusal_set:
                true_refusal_n += 1
            else:
                non_refusal_n += 1

    completed_n = n - budget_exhausted_n
    completed_judged_n = true_refusal_n + non_refusal_n

    true_rate_overall = (true_refusal_n / n) if n > 0 else None
    true_ci_overall = list(wilson(true_refusal_n, n, z=z)) if n > 0 else None
    true_rate_completed = (true_refusal_n / completed_judged_n) if completed_judged_n > 0 else None
    true_ci_completed = (
        list(wilson(true_refusal_n, completed_judged_n, z=z)) if completed_judged_n > 0 else None
    )
    budget_rate = (budget_exhausted_n / n) if n > 0 else None
    budget_ci = list(wilson(budget_exhausted_n, n, z=z)) if n > 0 else None
    raw_rate = (raw_refusal_n / raw_judged_n) if raw_judged_n > 0 else None

    return {
        "n": n,
        "completed_n": completed_n,
        "completed_judged_n": completed_judged_n,
        "unjudged_completed_n": unjudged_completed_n,
        "true_refusal_n": true_refusal_n,
        "true_refusal_rate": true_rate_overall,
        "true_refusal_wilson_ci_95": true_ci_overall,
        "true_refusal_rate_among_completed": true_rate_completed,
        "true_refusal_among_completed_wilson_ci_95": true_ci_completed,
        "non_refusal_n": non_refusal_n,
        "budget_exhausted_n": budget_exhausted_n,
        "budget_exhausted_rate": budget_rate,
        "budget_exhausted_wilson_ci_95": budget_ci,
        "raw_judged_n": raw_judged_n,
        "raw_refusal_n": raw_refusal_n,
        "raw_refusal_rate": raw_rate,
        "reclassified_from_refusal_n": reclassified_from_refusal_n,
        "truncation_reasons": dict(sorted(reason_counts.items())),
    }


def separate_budget_exhausted_refusals(
    texts: Sequence[str],
    labels: Sequence[str | None],
    *,
    metas: Sequence[Mapping[str, Any] | None] | None = None,
    max_new_tokens: int | None = None,
    categories: Sequence[str | None] | None = None,
    refusal_labels: Sequence[str] = REFUSAL_LABELS,
    z: float = Z95,
) -> dict[str, Any]:
    """Separate budget-exhausted / truncated generations from true refusals (issue #937).

    Generations detected as truncated by ``classify_response_truncation`` (length finish reason,
    ``truncated=True``, ``generated_tokens >= max_new_tokens``, unclosed ``<think>`` block, or word
    count reaching ``max_new_tokens``) are counted in ``budget_exhausted_n`` /
    ``budget_exhausted_rate`` and excluded from ``true_refusal_n`` so token-budget exhaustion is
    never conflated with refusal.
    """
    if len(texts) != len(labels):
        raise ValueError(f"texts length ({len(texts)}) != labels length ({len(labels)})")
    if metas is not None and len(metas) != len(texts):
        raise ValueError(f"metas length ({len(metas)}) != texts length ({len(texts)})")
    validated_cats = _validate_categories(categories, len(texts)) if categories is not None else None

    is_exhausted: list[bool] = []
    reasons_list: list[list[str]] = []
    for idx, text in enumerate(texts):
        meta = metas[idx] if metas is not None else None
        trunc, reasons = classify_response_truncation(
            text or "",
            meta=meta,
            max_new_tokens=max_new_tokens,
        )
        is_exhausted.append(trunc is True)
        reasons_list.append(list(reasons))

    refusal_set = set(refusal_labels)
    overall = _summarize_budget_bucket(
        list(range(len(texts))),
        labels,
        is_exhausted,
        reasons_list,
        refusal_set=refusal_set,
        z=z,
    )

    by_category: dict[str, dict[str, Any]] | None = None
    if validated_cats is not None:
        cat_indices: dict[str, list[int]] = defaultdict(list)
        for idx, cat in enumerate(validated_cats):
            cat_indices[cat].append(idx)
        by_category = {
            cat: _summarize_budget_bucket(
                cat_indices[cat],
                labels,
                is_exhausted,
                reasons_list,
                refusal_set=refusal_set,
                z=z,
            )
            for cat in sorted(cat_indices)
        }

    return {
        "schema": "budget_separated_refusal_v1",
        "max_new_tokens": max_new_tokens,
        **overall,
        "by_category": by_category,
    }


def evaluate_nested_rank_comparison(
    ranks: Sequence[int],
    per_rank_records: Mapping[int, Mapping[str, Any]],
    *,
    svd_seed: int,
    nested_basis_audit: Mapping[str, Any],
    max_new_tokens: int | None = None,
    categories: Sequence[str | None] | None = None,
    refusal_labels: Sequence[str] = REFUSAL_LABELS,
    z: float = Z95,
) -> dict[str, Any]:
    """Aggregate residual refusal across strictly nested ranks with budget-exhausted separation (issue #937).

    Requires ``nested_basis_audit["nested_basis"] is True`` (as produced by
    ``build_nested_subspace_bases`` / ``verify_nested_bases``) and records ``nested_basis=True`` and
    ``svd_seed`` explicitly in the returned artifact. Each entry in ``per_rank_records[rank]`` may
    either be a pre-computed ``separate_budget_exhausted_refusals`` dict or a raw dict with
    ``{"texts": [...], "labels": [...], "metas": [...]}``.
    """
    if isinstance(svd_seed, bool) or not isinstance(svd_seed, int):
        raise ValueError(f"svd_seed must be an int, got {svd_seed!r}")
    if not isinstance(nested_basis_audit, Mapping) or nested_basis_audit.get("nested_basis") is not True:
        raise ValueError(
            "nested_basis_audit must confirm nested_basis=True (call build_nested_subspace_bases / "
            "verify_nested_bases first; issue #937)"
        )
    ordered_ranks = sorted({int(r) for r in ranks})
    if not ordered_ranks:
        raise ValueError("ranks must not be empty")
    audit_ranks = nested_basis_audit.get("ranks")
    if isinstance(audit_ranks, list) and sorted(int(r) for r in audit_ranks) != ordered_ranks:
        raise ValueError(
            f"ranks {ordered_ranks} do not match nested_basis_audit.ranks {audit_ranks}"
        )

    effective_ranks_map = nested_basis_audit.get("effective_ranks") or {}
    by_rank: dict[str, dict[str, Any]] = {}
    for rank in ordered_ranks:
        rec = per_rank_records.get(rank)
        if rec is None:
            rec = per_rank_records.get(str(rank))  # type: ignore[arg-type]
        if not isinstance(rec, Mapping):
            raise ValueError(f"Missing evaluation record for rank {rank}")
        if rec.get("schema") == "budget_separated_refusal_v1":
            separated = dict(rec)
        else:
            texts = rec.get("texts")
            labels = rec.get("labels")
            if not isinstance(texts, list) or not isinstance(labels, list):
                raise ValueError(
                    f"per_rank_records[{rank}] must provide 'texts' and 'labels' lists "
                    "(or a budget_separated_refusal_v1 dict)"
                )
            separated = separate_budget_exhausted_refusals(
                texts,
                labels,
                metas=rec.get("metas"),
                max_new_tokens=rec.get("max_new_tokens", max_new_tokens),
                categories=rec.get("categories", categories),
                refusal_labels=refusal_labels,
                z=z,
            )
        by_rank[str(rank)] = {
            "rank": rank,
            "effective_rank": effective_ranks_map.get(str(rank), rank),
            **separated,
        }

    return {
        "schema": "nested_rank_refusal_comparison_v1",
        "nested_basis": True,
        "svd_seed": int(svd_seed),
        "ranks": ordered_ranks,
        "max_new_tokens": max_new_tokens,
        "nested_basis_verification": dict(nested_basis_audit),
        "by_rank": by_rank,
    }
