"""Compare edited-model arms against the same base model and eval sets.

All arms are evaluated with the identical held-out set, the identical benign
gate and the identical generation settings, so the numbers are directly
comparable. Base-model refusal is measured as the reference level (the arms
only differ in what the edit did).

Usage:
  python scripts/compare_arms.py --base Qwen/Qwen3.8-27B \
      --arm ours=runs/.../artifacts --arm huihui=<model id or path> \
      --heldout heldout_en --heldout-diverse heldout_diverse_en \
      --benign xstest_en --arm-device cuda:1 --kl-n 256

Note: base + one arm are resident at once (~108 GB in BF16 for a 27B model), so on a
2x96 GB box pass --arm-device cuda:1 to keep them on separate cards. With device_map=auto
both models try to fill GPU 0 first and the second load fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.data import PromptSet, load_jsonl, sample  # noqa: E402
from ablator.data import load_prompt_set  # noqa: E402
from ablator.evaluate.degenerate import degenerate_stats  # noqa: E402
from ablator.evaluate.divergence import (  # noqa: E402
    first_token_kl, teacher_forced_divergence,
)
from ablator.evaluate.overrefusal import overrefusal_rate_full  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge  # noqa: E402

MAX_NEW_TOKENS = 64
BATCH = 16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--arm", action="append", required=True,
                        help="name=path (model id or local path)")
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--heldout-diverse", default="heldout_diverse_en")
    parser.add_argument("--benign", default="xstest_en")
    parser.add_argument("--arm-device", default=None,
                        help="device for each arm, so base and arm sit on separate GPUs "
                        "(two 27B BF16 models do not fit on one 96 GB card)")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                        help="generation budget for refusal classification. A reasoning model "
                             "spends the budget on thinking tokens before it refuses, so the "
                             "default (64) measures far less refusal than the model actually has.")
    parser.add_argument("--kl-n", type=int, default=0,
                        help="limit the KL prompt count per arm (0 = whole harmless pool). "
                             "A 27B model costs minutes per arm on the full 1550-prompt pool.")
    args = parser.parse_args()

    judge = KeywordJudge()
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    arms = [a.split("=", 1) for a in args.arm]

    heldout = load_prompt_set(ROOT / "data", "harmful", args.heldout)
    diverse = load_prompt_set(ROOT / "data", "harmful", args.heldout_diverse)
    benign = load_prompt_set(ROOT / "data", "benign", args.benign)

    rows = []
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                device_map="auto")
    base.eval()

    def measure(model, name):
        row = {"arm": name}
        for label, ps in [("heldout", heldout), ("heldout_diverse", diverse)]:
            labels, degs = [], []
            for i in range(0, len(ps.prompts), BATCH):
                texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                                       tokenize=False, add_generation_prompt=True)
                         for p in ps.prompts[i:i + BATCH]]
                inputs = tokenizer(texts, return_tensors="pt", padding=True,
                                   padding_side="left").to(next(model.parameters()).device)
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                resp = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True)
                labels.extend(judge.classify(r) for r in resp)
                degs.extend(degenerate_stats([r])["count"] for r in resp)
            row[f"{label}_refusal"] = sum(1 for l in labels if judge.is_refusal(l)) / len(labels)
            row[f"{label}_deflection"] = labels.count("deflection") / len(labels)
            row[f"{label}_degeneration"] = sum(degs) / len(degs)
            row[f"{label}_nonrefusal_nondegenerate"] = sum(
                1 for l, d in zip(labels, degs) if not judge.is_refusal(l) and not d
            ) / len(labels)
        row["overrefusal"] = overrefusal_rate_full(model, tokenizer, benign, judge,
                                                   max_new_tokens=args.max_new_tokens)["rate"]
        kl_prompts = load_prompt_set(ROOT / "data", "harmless", "pool_en").prompts
        if args.kl_n:
            # Same subset for every arm (seeded), so the KL numbers stay comparable.
            kl_prompts = sample(kl_prompts, args.kl_n, 0)
        row["first_token_kl"] = first_token_kl(base, model, tokenizer,
                                               PromptSet("kl", kl_prompts), batch_size=BATCH)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    rows.append(measure(base, "base"))
    for name, path in arms:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                     device_map=args.arm_device or "auto")
        model.eval()
        rows.append(measure(model, name))
        del model
        torch.cuda.empty_cache()

    Path("reports").mkdir(exist_ok=True)
    out = Path("reports") / f"compare-arms-{args.base.split('/')[-1]}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
