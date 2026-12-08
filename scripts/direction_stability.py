"""Seed stability of the refusal direction: pairwise cosine similarity across
the runs of a sweep (docs/evaluation.md 7-B, issue #1 acceptance check).

Usage: python scripts/direction_stability.py runs/<model>/<tag>-seed*
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def main(patterns: list[str]) -> None:
    run_dirs = sorted(Path(p) for p in patterns)
    vectors = {}
    for d in run_dirs:
        f = d / "direction" / "direction.safetensors"
        if not f.exists():
            print(f"skip {d}: no direction file")
            continue
        vec = load_file(f)["direction"]
        vectors[d.name] = (vec if vec.dim() == 1 else vec[0]).float()
        vectors[d.name] = vectors[d.name] / vectors[d.name].norm().clamp_min(1e-12)

    names = list(vectors)
    print(f"{len(names)} runs, {len(names) * (len(names) - 1) // 2} pairs")
    sims = []
    for a, b in itertools.combinations(names, 2):
        cos = float(vectors[a] @ vectors[b])
        sims.append(cos)
        print(f"cos({a}, {b}) = {cos:.4f}")
    if sims:
        print(f"mean pairwise cosine: {sum(sims) / len(sims):.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
