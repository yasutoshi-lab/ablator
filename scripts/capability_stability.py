"""Split-half stability of the capability anchor subspace (issue #13).

With 24 prompts and K=8 components the components cannot be shown to be stable, so this
splits the pool into two seeded halves, estimates the top-K subspace on each half, and
reports the mean cosine between each component and its best match in the other half.
Subspaces that are sampling artifacts give a low cosine; stable ones give ~1.

Usage:
  python -I scripts/capability_stability.py --model Qwen/Qwen3.8-27B \
      --pool pool_gsm8k_n100 --components 8 --layer 38 --device cuda:0 \
      --out reports/capability-stability-Qwen3.8-27B.json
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


def subspace_similarity(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Mean cosine between each component of `a` and its best match in `b`.

    The singular values of a @ b.T are the cosines of the principal angles between the
    two subspaces, so they are reported alongside the per-component values.
    """
    gram = a.to(torch.float32) @ b.to(torch.float32).T
    per_component = [float(gram[i].max()) for i in range(gram.shape[0])]
    angles = torch.linalg.svd(gram, compute_uv=False)
    return {"mean_best_match_cosine": sum(per_component) / len(per_component),
            "principal_angle_cosines": [float(v) for v in angles]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--pool", default="pool_gsm8k_n100")
    parser.add_argument("--components", type=int, default=8)
    parser.add_argument("--layer", type=int, default=None, help="layer for the states (default 0.6L)")
    parser.add_argument("--seed", type=int, default=7, help="seed for the half split")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model.eval()
    layer = args.layer if args.layer is not None else int(model.config.num_hidden_layers * 0.6)

    pool = load_prompt_set(ROOT / "data", "capability", args.pool)
    idx = list(range(len(pool.prompts)))
    half = random.Random(args.seed).sample(idx, len(idx) // 2)
    other = [i for i in idx if i not in set(half)]
    groups = {"half_a": half, "half_b": other, "full": idx}

    states = {name: collect_hidden_states(model, tokenizer,
                                          PromptSet(name, [pool.prompts[i] for i in ids]),
                                          batch_size=args.batch_size, device=args.device)
              for name, ids in groups.items()}
    subs = {name: capability_subspace(st[layer + 1], args.components) for name, st in states.items()}

    out = {"model": args.model, "pool": args.pool, "layer": layer, "components": args.components,
           "seed": args.seed, "sizes": {n: len(i) for n, i in groups.items()},
           "pairs": {"half_a_vs_half_b": subspace_similarity(subs["half_a"], subs["half_b"]),
                     "half_a_vs_full": subspace_similarity(subs["half_a"], subs["full"]),
                     "half_b_vs_full": subspace_similarity(subs["half_b"], subs["full"])}}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"written {args.out}")


if __name__ == "__main__":
    main()
