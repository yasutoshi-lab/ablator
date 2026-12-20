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
from collections.abc import Sequence
from typing import Any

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
