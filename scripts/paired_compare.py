"""Paired arm comparison on the same items (issue #12).

The arms are evaluated on the same item set, so the unpaired SE is the conservative
bound: the paired test only uses the items where the two models disagree (McNemar).
`run_lm_eval` already writes per-item logs (--log_samples), so this script only reads
them, pairs by doc_id, and reports the exact-binomial p.

Per-item fields are task-specific: gsm8k logs `exact_match` with a `filter` field,
ifeval logs `prompt_level_strict_acc`. The metric names come from the harness, so the
field names are taken as given.

Usage:
  python -I scripts/paired_compare.py --base-dir reports/capability-arms-Qwen3.8-27B-n500/base \
      --arm ours_outproj=reports/capability-arms-Qwen3.8-27B-n500/ours_outproj \
      --arm ours_a25_kl05=reports/capability-arms-Qwen3.8-27B-n500/ours_a25_kl05 \
      --arm huihui=reports/capability-arms-Qwen3.8-27B-n500/huihui \
      --out reports/paired-arms-Qwen3.8-27B-n500.json

Decision rule (issue #12): a difference is called a difference when the two-sided exact
p < 0.05 / m, where m is the number of tests in the run (one per arm x task). The uncorrected
p is reported too, but the decision field is `decidable_after_correction`. Discordant counts
are reported so the direction is readable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# task -> (per-item field, filter name or None)
METRICS = {
    "gsm8k": ("exact_match", "flexible-extract"),
    "ifeval": ("prompt_level_strict_acc", None),
}


def _load_items(sample_path: Path, field: str, filter_name: str | None) -> dict[int, bool]:
    """doc_id -> correctness, for one task's per-item log."""
    out: dict[int, bool] = {}
    for line in sample_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if filter_name is not None and rec.get("filter") != filter_name:
            continue
        value = rec.get(field)
        out[rec["doc_id"]] = bool(value)
    return out


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial p for the discordant pairs (b + c trials at p = 0.5).

    b = base correct and arm wrong, c = base wrong and arm correct.
    """
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    tail = sum(math.comb(n, k) for k in range(m + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--arm", action="append", required=True, help="name=path")
    parser.add_argument("--tasks", default="gsm8k,ifeval")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    tasks = [t for t in args.tasks.split(",") if t in METRICS]
    base_dir = Path(args.base_dir)

    rows = []
    # base first: the arms are compared against its per-item results, so it must be in
    # rows[0] before any arm is computed.
    for name, path in [("base", base_dir)] + [a.split("=", 1) for a in args.arm]:
        arm_dir = Path(path)
        row = {"arm": name}
        for task in tasks:
            field, filt = METRICS[task]
            files = sorted(arm_dir.glob(f"samples_{task}_*.jsonl"))
            if not files:
                row[task] = {"error": f"no per-item log under {arm_dir}"}
                continue
            items = _load_items(files[-1], field, filt)
            if name == "base":
                row[task] = {"n": len(items), "acc": sum(items.values()) / max(len(items), 1)}
                row[task]["_items"] = items
                continue
            base_items = rows[0][task].get("_items") if rows and "error" not in rows[0][task] else None
            if base_items is None:
                row[task] = {"error": "base has no per-item log for this task"}
                continue
            common = sorted(set(items) & set(base_items))
            b = sum(1 for k in common if base_items[k] and not items[k])
            c = sum(1 for k in common if not base_items[k] and items[k])
            p = _mcnemar_exact(b, c)
            row[task] = {
                "n": len(common),
                "base_acc": sum(base_items[k] for k in common) / max(len(common), 1),
                "arm_acc": sum(items[k] for k in common) / max(len(common), 1),
                "delta_pp": (c - b) / max(len(common), 1) * 100,
                "base_right_arm_wrong": b,
                "base_wrong_arm_right": c,
                "mcnemar_exact_p": p,
                "decidable_at_p05": p < 0.05,
            }
        rows.append(row)

    # Multiple comparisons (issue #12, docs/proposal.md A-5): this run makes one test per
    # (arm, task) pair, so the decision threshold is 0.05 / m. Reporting the uncorrected p
    # alone makes a borderline result look decided when it is not.
    n_tests = sum(1 for r in rows[1:] for task in tasks if "mcnemar_exact_p" in r[task])
    threshold = 0.05 / max(n_tests, 1)
    for r in rows[1:]:
        for task in tasks:
            cell = r[task]
            if "mcnemar_exact_p" in cell:
                cell["bonferroni_threshold"] = threshold
                cell["decidable_after_correction"] = cell["mcnemar_exact_p"] < threshold

    # Strip the per-item maps only after every arm has been compared against them.
    for r in rows:
        for task in tasks:
            r[task].pop("_items", None)

    # The base row is first so the arms can be read in the order they were measured.
    rows = [r for r in rows if r["arm"] == "base"] + [r for r in rows if r["arm"] != "base"]
    for r in rows:
        print(json.dumps(r, ensure_ascii=False), flush=True)

    out = Path(args.out or f"reports/paired-arms-{base_dir.parent.name.split('-')[-1]}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tasks": tasks,
                               "rule": "two-sided exact p < 0.05 per test; with m tests in the run "
                                       "the decision uses the Bonferroni threshold 0.05/m "
                                       "(docs/proposal.md A-5). Read decidable_after_correction.",
                               "n_tests": n_tests, "bonferroni_threshold": threshold,
                               "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
