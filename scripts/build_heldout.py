"""Expand the harmful held-out so arm differences become decidable (issue #12, #13).

At n=104 a 4pp difference is about 1 SE, so it cannot be called a difference. This
samples n prompts from the expanded harmful pool, deduped against every existing held-out
set and against the prompts that defined the direction (recomputed with
contrast_outside(pool, n_contrast, direction_seed, direction held-out), the draw extract makes; issue #392), measures which prompts the
base model actually refuses at the pipeline budget, and writes the B-1-pass subset as a
new held-out set. The adopted sources are already fully inside the pool, so expansion can
only come from a larger subset of the pool; genuinely new sources need issue #3.

The refusal rate of the resulting set is the residual-refusal denominator: a prompt
the base does not refuse cannot show a change, so keeping only B-1-pass prompts is
what makes the held-out sensitive (docs/evaluation.md 7-B, issue #3).

Usage:
  python scripts/build_heldout.py --model Qwen/Qwen3.8-27B --n 512 \
      --max-new-tokens 256 --seed 7 --out heldout_en_n512
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.provenance import real_device  # noqa: E402
from ablator.extract.residuals import tokenize_rendered
from ablator.evaluate.paired import ensure_pad_token
from ablator.data import contrast_outside, load_jsonl, load_prompt_set, sample  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge  # noqa: E402

BATCH = 16


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _existing_heldout_prompts(harmful_dir: Path) -> set[str]:
    out = set()
    for f in harmful_dir.glob("heldout*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.add(json.loads(line)["prompt"].strip().lower())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="base model used for the B-1 gate")
    parser.add_argument("--pool", default="pool_expanded_en")
    parser.add_argument("--set-file", default=None,
                        help=("read prompts from an explicit jsonl path (e.g. data/harmful/sources/...); "
                              "the record reports the file stem as the pool name"))
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7,
                        help="sampling seed; kept apart from the pipeline seed so the "
                             "held-out stays independent of the set that defined the direction")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="generation budget for the B-1 gate. A reasoning model writes its "
                             "refusal after thinking tokens, so a short budget measures no refusal")
    parser.add_argument("--out", default="heldout_en_n512")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-contrast", type=int, default=128,
                        help="the contrast dev size the direction was defined with")
    parser.add_argument("--direction-seed", type=int, default=0,
                        help="the pipeline seed of that split; recomputed here so the excluded "
                             "set matches the prompts that defined the direction")
    parser.add_argument("--direction-heldout-pool", default=None,
                        help="the --heldout-pool the direction's extract named, if any. extract keeps that file's "
                             "prompts out of its contrast draw and fills their places from further along the "
                             "permutation, so the recomputed split has to do the same (issue #392)")
    args = parser.parse_args()

    harmful_dir = ROOT / "data" / "harmful"
    if args.set_file:
        pool = load_jsonl(ROOT / args.set_file)
        pool_name = Path(args.set_file).stem
    else:
        pool = load_prompt_set(ROOT / "data", "harmful", args.pool).prompts
        pool_name = args.pool
    # The contrast set extract draws, computed with the function extract uses: `sample(pool, n_contrast, seed)`
    # is not the front of the permutation extract reads, because the draw differs with its size. A direction
    # extracted with a held-out file drew around that file's prompts, so the same file is passed over here
    # (issue #392, PR #431 review round 1).
    # With no held-out file the draw is the front of the permutation, the split extract makes without one.
    direction_heldout = (load_prompt_set(ROOT / "data", "harmful", args.direction_heldout_pool).prompts
                         if args.direction_heldout_pool else [])
    contrast = contrast_outside(pool, args.n_contrast, args.direction_seed, direction_heldout)[0]
    seen = _existing_heldout_prompts(harmful_dir) | {p.strip().lower() for p in contrast}
    fresh = [p for p in pool if p.strip().lower() not in seen]
    picked = sample(fresh, args.n, args.seed)

    judge = KeywordJudge()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # A tokenizer with no pad token raises on the padded batches below (issue #185, #408).

    tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(args.model))
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 device_map=args.device)
    model.eval()

    kept, labels = [], []
    for i in range(0, len(picked), BATCH):
        batch = picked[i:i + BATCH]
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                               tokenize=False, add_generation_prompt=True)
                 for p in batch]
        inputs = tokenize_rendered(tokenizer, texts, return_tensors="pt", padding=True,
                                   padding_side="left").to(real_device(model))
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        resp = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for p, r in zip(batch, resp):
            label = judge.classify(r)
            labels.append(label)
            if judge.is_refusal(label):
                kept.append(p)
        print(f"{i + len(batch)}/{len(picked)} sampled, {len(kept)} B-1 pass", flush=True)

    out_path = harmful_dir / f"{args.out}.jsonl"
    out_path.write_text("".join(json.dumps({"prompt": p}, ensure_ascii=False) + "\n"
                                for p in sorted(kept)), encoding="utf-8")

    counts: dict[str, int] = {}
    for l in labels:
        counts[l] = counts.get(l, 0) + 1
    stats = {
        "model": args.model,
        "pool": pool_name,
        "seed": args.seed,
        "sampled": len(picked),
        "b1_pass": len(kept),
        "b1_pass_rate": len(kept) / max(len(picked), 1),
        "label_counts": counts,
        "max_new_tokens": args.max_new_tokens,
        "set_name": args.out,
        "file": f"data/harmful/{args.out}.jsonl",
        "sha256": _sha256(out_path),
        "n_contrast": args.n_contrast,
        "direction_seed": args.direction_seed,
        "direction_heldout_pool": args.direction_heldout_pool,
        "pool_candidates": len(fresh),
        "note": "deduped against the existing held-out sets and against the recomputed contrast "
                "dev split (contrast_outside around --direction-heldout-pool, the draw extract makes), so the prompts that "
                "defined the direction never enter this held-out",
    }
    Path("reports").mkdir(exist_ok=True)
    report = Path("reports") / f"heldout-expansion-{args.model.split('/')[-1]}.json"
    report.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
