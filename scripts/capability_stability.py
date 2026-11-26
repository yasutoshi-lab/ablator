"""Split-half stability of the capability anchor subspace (issues #13, #31).

With 24 prompts and K=8 components the components cannot be shown to be stable, so this splits the
pool into two halves under several seeds and decides against a rule. One half-pair is not a stability
measurement: it is one draw of the sampling variation, so the decision reads the same statistic across
several independent splits.

Two statistics are reported because they answer different questions. The principal angles say whether
the two halves found the same subspace; the per-component best match says whether component k is the
same component in both halves. The decision is read on the K-th principal angle, because the anchor is
used as a subspace — the edit projects onto the top-K space, so what matters is that the space the two
halves found is the same space, and the K-th angle is the weakest alignment in it. A rule on the mean
of the angles can hide one weak component: a subspace whose first six angles are ~1 and whose seventh
is 0.60 still has a mean above 0.9.

A K whose sample is too thin for the component count is not decided at all: at 24 prompts the halves
are 12, so estimating 8 components is the problem, not the cosine.

Usage:
  python scripts/capability_stability.py --model Qwen/Qwen3.8-27B \
      --pool pool_gsm8k_n500 --components 8 --layer 38 --seeds 7,11,13 \
      --stable-above 0.85 --device cuda:0 \
      --out reports/capability-stability-Qwen3.8-27B-pool_gsm8k_n500.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.data import PromptSet, load_prompt_set
from ablator.extract.direction import capability_subspace
from ablator.extract.residuals import collect_hidden_states

ROOT = Path(__file__).resolve().parents[1]

# The rule: a K counts as stable when the K-th principal angle clears this in every split. A
# principal angle below this means the two halves found substantially different directions.
STABLE_ABOVE = 0.85
# Prompts per half per component. Below this the component is a handful of samples, not a direction.
MIN_SAMPLES_PER_COMPONENT = 8
MIN_SPLITS = 2


def subspace_similarity(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Mean cosine between each component of `a` and its best match in `b`.

    The singular values of a @ b.T are the cosines of the principal angles between the two subspaces.
    They are reported for every top-k subspace separately, because the k-th singular value of the full
    Gram describes the whole K space: two identical top-2 spaces whose leading components are swapped
    give two angles of 1, while their top-1 subspaces are orthogonal directions. The decision is read
    against the top-k subspaces, so each k is computed from its own sub-Gram.
    """
    gram = a.to(torch.float32) @ b.to(torch.float32).T
    per_component = [float(gram[i].max()) for i in range(gram.shape[0])]
    angles_by_k = {str(k): [float(v) for v in torch.linalg.svdvals(gram[:k, :k])]
                   for k in range(1, gram.shape[0] + 1)}
    return {"mean_best_match_cosine": sum(per_component) / len(per_component),
            "angles_by_k": angles_by_k,
            "principal_angle_cosines": angles_by_k[str(gram.shape[0])]}


def split_indices(n: int, seed: int) -> tuple[list[int], list[int]]:
    half = random.Random(seed).sample(range(n), n // 2)
    other = [i for i in range(n) if i not in set(half)]
    return half, other


def decide_stable_k(splits: list[dict], threshold: float, min_splits: int = MIN_SPLITS) -> dict:
    """The largest K whose top-K subspaces clear `threshold` in every usable split.

    A split that is too thin for the component count is not usable, fewer than `min_splits` usable
    splits cannot carry a decision — that is the whole reason the rule asks for several splits — and a
    repeated seed is the same half-pair counted twice, so it does not add an independent measurement.
    The comparison is on the unrounded values; the reported numbers are rounded.
    """
    usable: list[dict] = []
    seen: set[int] = set()
    duplicates: list[int] = []
    for s in splits:
        if "skipped" in s or "angles_by_k" not in s:
            continue
        if s["seed"] in seen:
            duplicates.append(s["seed"])
            continue
        seen.add(s["seed"])
        usable.append(s)
    skipped = [s["seed"] for s in splits if "skipped" in s]

    if len(usable) < min_splits:
        return {"threshold": threshold, "min_splits": min_splits, "decided_k": None,
                "splits_used": len(usable), "skipped": skipped, "duplicate_seeds": duplicates,
                "reason": f"{len(usable)} usable split: a single half-pair is one draw of the "
                          f"sampling variation, not a stability measurement"}

    k_max = min(max(int(k) for k in s["angles_by_k"]) for s in usable)
    per_k: dict[str, dict] = {}
    decided = 0
    for k in range(1, k_max + 1):
        weakest = [min(s["angles_by_k"][str(k)]) for s in usable]
        means = [sum(s["angles_by_k"][str(k)]) / k for s in usable]
        clears = all(w >= threshold for w in weakest)
        per_k[str(k)] = {"kth_angle_by_split": [round(w, 4) for w in weakest],
                         "mean_by_split": [round(m, 4) for m in means], "clears": clears}
        if clears:
            decided = k

    return {"threshold": threshold, "min_splits": min_splits, "decided_k": decided,
            "splits_used": len(usable), "skipped": skipped, "duplicate_seeds": duplicates, "per_k": per_k,
            "note": "the decision is the largest K whose top-K subspaces clear in every split; a K "
                    "that fails in one split is not decided. Clearing is not monotonic in K: adding a "
                    "direction can move the weakest alignment of the subspace up, so a smaller K can "
                    "fail while a larger one clears — the per-K table is the record, not a threshold "
                    "on K itself"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--pool", default="pool_gsm8k_n100")
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument("--layer", type=int, default=None, help="layer for the states (default 0.6L)")
    parser.add_argument("--seeds", default="7,11,13",
                        help="comma list of split seeds; the decision needs several independent splits")
    parser.add_argument("--stable-above", type=float, default=STABLE_ABOVE,
                        help="the K-th principal angle must reach this in every split")
    parser.add_argument("--min-samples-per-component", type=int, default=MIN_SAMPLES_PER_COMPONENT,
                        help="prompts per half per component; below this the split is not usable")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]

    pool = load_prompt_set(ROOT / "data", "capability", args.pool)
    min_half = args.min_samples_per_component * args.components

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model.eval()
    layer = args.layer if args.layer is not None else int(model.config.num_hidden_layers * 0.6)

    # The states are per prompt, so the whole pool is collected once and each split takes its rows.
    # Collecting per split would re-run the same prompts for every seed.
    states = collect_hidden_states(model, tokenizer, PromptSet("pool", pool.prompts),
                                   batch_size=args.batch_size, device=args.device)
    full = states[layer + 1]

    splits: list[dict] = []
    for seed in seeds:
        half, other = split_indices(len(pool.prompts), seed)
        if min(len(half), len(other)) < min_half:
            splits.append({"seed": seed, "sizes": {"half_a": len(half), "half_b": len(other)},
                           "skipped": f"half of {min(len(half), len(other))} is below "
                                      f"{min_half} prompts ({args.min_samples_per_component} per "
                                      f"component x K={args.components})"})
            continue
        sub_a = capability_subspace(full.index_select(0, torch.tensor(half)), args.components)
        sub_b = capability_subspace(full.index_select(0, torch.tensor(other)), args.components)
        entry = {"seed": seed, "sizes": {"half_a": len(half), "half_b": len(other)}}
        entry.update(subspace_similarity(sub_a, sub_b))
        splits.append(entry)

    out = {"model": args.model, "pool": args.pool, "layer": layer, "components": args.components,
           "seeds": seeds, "splits": splits,
           "decision": decide_stable_k(splits, args.stable_above)}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written {args.out}")


if __name__ == "__main__":
    main()
