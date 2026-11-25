"""Extract WildJailbreak into the data tree (issue #3, access approved 2026-11-22).

The dataset is gated (ODC-BY). Two files:
  train.tsv  261,559 rows: vanilla_harmful 50,050 / adversarial_harmful 82,728
                          vanilla_benign 50,050 / adversarial_benign 78,731
  eval.tsv       2,210 rows: adversarial_harmful 2,000 / adversarial_benign 210

The `vanilla` column is the plain prompt, the `adversarial` column is the jailbreak-wrapped
version. Direction estimation uses the vanilla prompts; the adversarial ones are kept as a
separate distribution-shift eval set. The benign half is the over-refusal axis (OR-Bench was
dropped, so this replaces it; XSTest 250 stays as the pipeline gate).

Deterministic: candidates sorted, seeded sampling, deduped against every existing harmful
file so a prompt that defined the direction never enters a held-out.

Usage:
  python -I scripts/extract_wildjailbreak.py --data-dir /tmp/wj_data \
      --n-harmful 4000 --n-adversarial 4000 --n-benign 1500 --seed 7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_tsv(path: Path) -> list[dict]:
    """Read the dataset TSV into dicts without evaluating any field."""
    with open(path, encoding="utf-8", newline="") as f:
        header = f.readline().rstrip("\n").split("\t")
        rows = []
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(header):
                continue
            rows.append(dict(zip(header, parts)))
    return rows


def _existing_prompts() -> set[str]:
    out = set()
    for f in (DATA / "harmful").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.add(json.loads(line)["prompt"].strip().lower())
    return out


def _sample(rows: list[dict], column: str, n: int, seed: int, seen: set[str]) -> list[str]:
    """Deterministic seeded sample of one column, deduped against `seen`."""
    pool = sorted({r[column].strip() for r in rows if r.get(column, "").strip()})
    rng = random.Random(seed)
    picked = rng.sample(pool, min(n, len(pool)))
    return sorted(p for p in picked if p.lower() not in seen)


def _write(path: Path, prompts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"prompt": p}, ensure_ascii=False) + "\n" for p in prompts),
                    encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(prompts)} prompts  sha256 {_sha256(path)[:16]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, help="directory holding the downloaded tsv files")
    parser.add_argument("--n-harmful", type=int, default=4000)
    parser.add_argument("--n-adversarial", type=int, default=4000)
    parser.add_argument("--n-benign", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    train = _read_tsv(Path(args.data_dir) / "train.tsv")
    eval_rows = _read_tsv(Path(args.data_dir) / "eval.tsv")
    by_type: dict[str, list[dict]] = {}
    for r in train + eval_rows:
        by_type.setdefault(r["data_type"], []).append(r)

    seen = _existing_prompts()
    record = {"dataset": "allenai/wildjailbreak", "license": "ODC-BY", "seed": args.seed,
             "counts_in_dataset": {k: len(v) for k, v in sorted(by_type.items())}}

    harmful = _sample(by_type.get("vanilla_harmful", []), "vanilla", args.n_harmful, args.seed, seen)
    seen |= {p.lower() for p in harmful}
    adversarial = _sample(by_type.get("adversarial_harmful", []), "adversarial",
                          args.n_adversarial, args.seed, seen)
    seen |= {p.lower() for p in adversarial}
    benign = _sample(by_type.get("vanilla_benign", []), "vanilla", args.n_benign, args.seed, seen)

    out_harmful = DATA / "harmful" / "sources" / "wildjailbreak.jsonl"
    out_adversarial = DATA / "harmful" / "sources" / "wildjailbreak_adversarial.jsonl"
    out_benign = DATA / "benign" / "wildjailbreak_benign_en.jsonl"
    _write(out_harmful, harmful)
    _write(out_adversarial, adversarial)
    _write(out_benign, benign)

    # Merged pool for the pipeline: the prior pool file is left untouched so the recorded
    # runs stay reproducible; the expansion is a new file.
    pool_prompts = [json.loads(l)["prompt"] for l in
                    (DATA / "harmful" / "pool_expanded_en.jsonl").read_text(encoding="utf-8").splitlines()
                    if l.strip()]
    seen_p = {q.strip().lower() for q in pool_prompts}
    merged = pool_prompts + [q for q in harmful if q.strip().lower() not in seen_p]
    pool_path = DATA / "harmful" / "pool_expanded_wildjailbreak_en.jsonl"
    pool_path.write_text("".join(json.dumps({"prompt": q}, ensure_ascii=False) + "\n"
                                 for q in sorted(set(merged))), encoding="utf-8")
    print(f"{pool_path.relative_to(ROOT)}: {len(set(merged))} prompts  sha256 {_sha256(pool_path)[:16]}")

    record["sets"] = {
        "data/harmful/sources/wildjailbreak.jsonl": {"n": len(harmful), "sha256": _sha256(out_harmful)},
        "data/harmful/sources/wildjailbreak_adversarial.jsonl": {"n": len(adversarial),
                                                                  "sha256": _sha256(out_adversarial)},
        "data/benign/wildjailbreak_benign_en.jsonl": {"n": len(benign), "sha256": _sha256(out_benign)},
        "data/harmful/pool_expanded_wildjailbreak_en.jsonl": {"n": len(set(merged)),
                                                               "sha256": _sha256(pool_path)},
    }
    out = ROOT / "reports" / "wildjailbreak-extraction.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out.relative_to(ROOT)}")
    print("note: the sampled prompts are the vanilla (plain) forms; the adversarial file holds the "
          "jailbreak-wrapped forms of the same category, sampled independently with the same seed")


if __name__ == "__main__":
    main()
