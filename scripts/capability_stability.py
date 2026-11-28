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
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.data import PromptSet, load_prompt_set
from ablator.extract.direction import capability_subspace
from ablator.extract.residuals import collect_hidden_states
# The rule lives in the library so a run can record the K it decided next to the rank it used
# (issue #44); this script is the caller that measures the splits.
from ablator.extract.stability import (MIN_SAMPLES_PER_COMPONENT, MIN_SPLITS, STABLE_ABOVE,
                                       component_energy_share, decide_stable_k, split_indices,
                                       subspace_similarity)

ROOT = Path(__file__).resolve().parents[1]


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

    decision = decide_stable_k(splits, args.stable_above)
    # The energy each component of the subspace the rule is read on carries (issue #44): the record said
    # which K clears the rule but not how much of the subspace's energy sits inside that K, so a run at a
    # rank past the decided core could not be read as mostly inside it or mostly outside it. The share is
    # on the subspace this script measures, which is the capability anchor, not the edit basis.
    share = component_energy_share(capability_subspace(full, args.components),
                                   full - full.mean(dim=0, keepdim=True))
    out = {"model": args.model, "pool": args.pool, "layer": layer, "components": args.components,
           "seeds": seeds, "splits": splits, "component_energy_share": share,
           "energy_share_inside_decided_k": (round(sum(share[:decision["decided_k"]]), 6)
                                             if decision["decided_k"] is not None else None),
           "decision": decision}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written {args.out}")


if __name__ == "__main__":
    main()
