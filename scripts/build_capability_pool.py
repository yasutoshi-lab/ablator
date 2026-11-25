"""Build the capability anchor pool (issue #13).

The anchor subspace is estimated from capability prompts (arithmetic / logic / code),
and the self-authored 24 are too thin to decide 8 components. This keeps the
self-authored set and adds a seeded sample of gsm8k train questions (MIT), so the
pool is reproducible from the seed alone.

Deterministic: the seeded sample is sorted by dataset index, so the file content does
not depend on the sampling order.

Usage:
  python -I scripts/build_capability_pool.py --n 100 --seed 7
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "capability"


def _load(path: Path) -> list[str]:
    return [json.loads(l)["prompt"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="total prompts in the output pool")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--base", default=None, help="self-authored pool (default data/capability/pool_en.jsonl)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    base_path = Path(args.base) if args.base else ROOT / "pool_en.jsonl"
    base = _load(base_path)
    if args.n < len(base):
        raise SystemExit(f"--n {args.n} is smaller than the existing pool ({len(base)})")

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")
    take = args.n - len(base)
    idx = sorted(random.Random(args.seed).sample(range(len(ds)), take))
    prompts = base + [str(ds[i]["question"]).strip() for i in idx]

    out = Path(args.out) if args.out else ROOT / f"pool_gsm8k_n{args.n}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps({"prompt": p}, ensure_ascii=False) + "\n" for p in prompts),
                   encoding="utf-8")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{out}: {len(prompts)} prompts (self-authored {len(base)} + gsm8k {take}, seed {args.seed})")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
