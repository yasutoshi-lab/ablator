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
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "capability"


def _load(path: Path) -> list[str]:
    return [json.loads(l)["prompt"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def dataset_revision(ds) -> str:
    """The dataset commit the cached copy came from, read from the cache path.

    The table in `data/README.md` records the source, license and retrieval date, but a
    seeded sample is only reproducible against a fixed dataset revision: the same seed on
    a moved dataset gives different prompts. `cache_files` gives the Arrow file, whose path
    is `.../datasets/<repo>/<config>/0.0.0/<revision>/<split>.arrow`, so the revision is the
    directory part of it rather than the file name.
    """
    for f in (getattr(ds, "cache_files", None) or []):
        values = f.values() if isinstance(f, dict) else [str(f)]
        for v in values:
            path = str(v)
            if "/0.0.0/" in path:
                return path.rsplit("/0.0.0/", 1)[1].split("/")[0]
    return ""


def provenance(*, repo: str, split: str, seed: int, base_name: str, base_len: int,
               base_license: str, take: int, revision: str, sha256: str,
               retrieved: str, out_name: str, license: str) -> dict:
    return {
        "file": out_name,
        "count": base_len + take,
        "base": f"{base_name}（{base_license}）{base_len} 件",
        "base_license": base_license,
        "source": f"{repo} `{split}` split, seed {seed} sample of {take} (sorted by dataset index)",
        "license": license,
        "retrieved": retrieved,
        "revision": revision,
        "sha256": sha256,
    }


def md_row(p: dict) -> str:
    """The `data/README.md` table row for one built pool, so the table can be filled from the
    run that produced the file rather than from memory."""
    return (f"| `{p['file']}` | {p['count']} | {p['base']} + {p['source']}（{p['retrieved']} 取得、"
            f"revision `{p['revision']}`） | {p['base_license']} / {p['license']} | `{p['sha256'][:16]}` |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="total prompts in the output pool")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--base", default=None, help="self-authored pool (default data/capability/pool_en.jsonl)")
    parser.add_argument("--base-license", default=None,
                        help="recorded in the README row; without it the base is only called 自作 "
                             "when the default self-authored pool is used")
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
    data_root = ROOT.parent

    def rel(p: Path) -> str:
        return str(p.relative_to(data_root)) if p.is_relative_to(data_root) else str(p)

    # The base pool's license is only known when the default self-authored file is used; a
    # supplied base cannot be assumed to be 自作.
    base_license = args.base_license or ("自作" if args.base is None else "記録なし")
    print(f"{out}: {len(prompts)} prompts (base {rel(base_path)} {len(base)} + gsm8k {take}, "
          f"seed {args.seed})")
    print(f"sha256 {digest}")
    prov = provenance(repo="openai/gsm8k", split="train", seed=args.seed, base_name=rel(base_path),
                      base_len=len(base), base_license=base_license, take=take,
                      revision=dataset_revision(ds), sha256=digest,
                      retrieved=date.today().isoformat(), out_name=rel(out), license="MIT")
    print("data/README.md row:")
    print(md_row(prov))


if __name__ == "__main__":
    main()
