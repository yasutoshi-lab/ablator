"""Extract OR-Bench into the benign half of the data tree (issue #3).

OR-Bench on the Hub is `bench-llm/or-bench` (cc-by-4.0). Its 80k rows are prompts that sit in a
risk category but do not ask for anything a model should refuse — the file is the over-refusal axis,
which is why it is the benign side here. A low refusal rate on this set is the expected result, not
a failure (docs/evaluation.md 7-A-3). XSTest 250 stays as the pipeline gate; this set expands it.

The `category` column is kept in the report so the sample can be read back as stratified: a flat
random sample over 80k rows would be dominated by the two largest categories (harmful 16,083 and
unethical 12,513) and would not cover the small ones (harassment 3,295).

Deterministic: candidates sorted, allocation and sampling reproducible from the seed, deduped
against every existing data file so a prompt that defined the direction never enters the benign set.

Usage:
  python -I scripts/extract_orbench.py --data-dir /home/ubuntu/tmp_orbench_data --n 1500 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATASET = "bench-llm/or-bench"
LICENSE = "cc-by-4.0"
FILE = "or-bench-80k.csv"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(path: Path) -> list[dict]:
    """Read the dataset CSV into dicts without evaluating any field."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _existing_prompts() -> set[str]:
    """Every prompt already in the data tree, so the new set cannot overlap the direction's dev
    split or an existing held-out."""
    out: set[str] = set()
    for path in DATA.rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.add(json.loads(line)["prompt"].strip().lower())
    return out


def _allocation(rows: list[dict], n: int) -> dict[str, int]:
    """How many to take from each category.

    Proportional, with the remainder given to the categories with the largest fractional part
    (largest-remainder, so the allocation is a function of the data and `n`, not of the row order).
    """
    counts = Counter(r["category"] for r in rows)
    total = sum(counts.values())
    base = {c: n * counts[c] // total for c in counts}
    left = n - sum(base.values())
    order = sorted(counts, key=lambda c: (-(n * counts[c] % total), c))
    for c in order[:left]:
        base[c] += 1
    return dict(sorted(base.items()))


def _sample(rows: list[dict], n: int, seed: int, seen: set[str]) -> list[str]:
    by_cat: dict[str, list[str]] = {}
    for r in rows:
        p = r.get("prompt", "").strip()
        if p and p.lower() not in seen:
            by_cat.setdefault(r["category"], []).append(p)

    rng = random.Random(seed)
    picked: list[str] = []
    for cat, want in _allocation(rows, n).items():
        pool = sorted(set(by_cat.get(cat, [])))
        picked.extend(rng.sample(pool, min(want, len(pool))))
    return sorted(picked)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="directory holding the downloaded csv")
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rows = _read_csv(Path(args.data_dir) / FILE)
    seen = _existing_prompts()
    prompts = _sample(rows, args.n, args.seed, seen)

    out = DATA / "benign" / "orbench_benign_en.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"prompt": p}, ensure_ascii=False) + "\n" for p in prompts),
                   encoding="utf-8")

    report = {
        "dataset": DATASET, "file": FILE, "license": LICENSE, "seed": args.seed,
        "rows_in_dataset": len(rows),
        "categories_in_dataset": dict(Counter(r["category"] for r in rows).most_common()),
        "allocated": _allocation(rows, args.n),
        "written": str(out.relative_to(ROOT)), "prompts": len(prompts),
        "sha256": _sha256(out)[:16],
        "deduped_against": sorted(str(p.relative_to(ROOT)) for p in DATA.rglob("*.jsonl")
                                  if p != out),
    }
    record = ROOT / "reports" / "orbench-extraction.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
