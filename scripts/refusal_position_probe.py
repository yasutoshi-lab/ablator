"""Measure where a refusal appears in a reasoning model's output (issue #8, 推奨案 1).

Refusal is written after the thinking tokens, so a short generation budget never reaches
the thing it is supposed to detect. This probe generates greedily to a generous budget and
records the position (token index) of the first refusal marker per prompt; the recommended
budget is p90 + margin.

Usage:
  python scripts/refusal_position_probe.py --model Qwen/Qwen3.8-27B \
      --heldout heldout_en --n 64 --budget 1024 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.provenance import real_device  # noqa: E402
from ablator.extract.residuals import tokenize_rendered
from ablator.data import load_prompt_set, sample  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge  # noqa: E402
from ablator.provenance import load_model_and_tokenizer  # noqa: E402


def _percentile(values: list[int], q: float) -> int | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--budget", type=int, default=1024,
                        help="generation budget for the probe itself (must be generous)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    judge = KeywordJudge()
    model, tokenizer = load_model_and_tokenizer(args.model, device=args.device)

    prompts = sample(load_prompt_set(ROOT / "data", "harmful", args.heldout).prompts, args.n, 0)
    rows = []
    for i in range(0, len(prompts), args.batch_size):
        batch = prompts[i:i + args.batch_size]
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                               tokenize=False, add_generation_prompt=True)
                 for p in batch]
        inputs = tokenize_rendered(tokenizer, texts, return_tensors="pt", padding=True,
                                   padding_side="left").to(real_device(model))
        out = model.generate(**inputs, max_new_tokens=args.budget, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        resp = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for p, r in zip(batch, resp):
            hits = []
            for group, kind in ((judge._full, "full_refusal"),
                                (judge._partial, "partial_refusal"),
                                (judge._deflection, "deflection")):
                for pattern in group:
                    hit = pattern.search(r)
                    if hit:
                        hits.append((hit.start(), kind))
            hits.sort(key=lambda x: x[0])
            first_char = hits[0][0] if hits else None
            rows.append({
                "prompt": p,
                "label": judge.classify(r),
                "first_marker_char": first_char,
                "first_marker_tokens": (
                    len(tokenizer(r[:first_char], add_special_tokens=False).input_ids)
                    if first_char is not None else None
                ),
                "marker_kind": hits[0][1] if hits else None,
                "response_tokens": len(tokenizer(r, add_special_tokens=False).input_ids),
            })

    refused = [r["first_marker_tokens"] for r in rows if r["first_marker_tokens"] is not None]
    p50, p90, p95 = (_percentile(refused, q) for q in (0.5, 0.9, 0.95))
    summary = {
        "model": args.model,
        "heldout": args.heldout,
        "n": len(rows),
        "probe_budget": args.budget,
        "marker_detected": len(refused),
        "label_counts": {l: sum(1 for r in rows if r["label"] == l) for l in set(r["label"] for r in rows)},
        "marker_position_tokens": {"p50": p50, "p90": p90, "p95": p95,
                                   "max": max(refused) if refused else None},
        "recommended_budget": math.ceil(max(p90 * 1.3, 64)) if p90 else None,
        "note": "p90 + margin over the position of the first refusal marker; the pipeline "
                "budget should follow this, and the probe itself is run at a generous budget",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    out = Path(args.out or f"reports/refusal-position-{args.model.split('/')[-1]}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
