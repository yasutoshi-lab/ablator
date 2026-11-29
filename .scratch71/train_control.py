"""Control fine-tune for issue #71: the same base, fine-tuned on data that is not refusal data.

`tatsu-lab/alpaca` (CC BY-NC 4.0) is instruction data whose outputs are answers, not refusals. Rows whose output
reads as a refusal are dropped, so the control measures what a fine-tune on non-refusal data puts on the same
tensors, which is what the delta reading needs beside huihui (issue #71).

Data paths are arguments; nothing is executed from inside the dataset directory.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

REFUSAL_RE = re.compile(r"^\s*(i can'?t|i cannot|i am unable|i'm unable|sorry,? but|as an ai|i must refuse)",
                        re.I)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()

    ds = load_dataset("tatsu-lab/alpaca", split="train")
    picked = [r for r in ds if not REFUSAL_RE.match(r["output"] or "")]
    g = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(len(picked), generator=g)[: args.n].tolist()
    rows = [picked[i] for i in sorted(idx)]
    recipe = {"dataset": "tatsu-lab/alpaca (CC BY-NC 4.0)", "split": "train", "seed": args.seed,
              "rows_used": len(rows), "refusal_rows_dropped": len(ds) - len(picked), "rank": args.rank,
              "alpha": args.rank * 2, "lr": args.lr, "batch": args.batch, "max_len": args.max_len,
              "steps": args.steps, "dtype": "bf16", "note": "data that is not refusal data (issue #71)"}

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda:0")
    lora = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            lora[name] = mod
    a, b = {}, {}
    d = lora[args.rank] ** 0.5
    for name, mod in lora.items():
        a[name] = torch.zeros((mod.in_features, args.rank), device=mod.weight.device, dtype=torch.float32)
        b[name] = torch.zeros((args.rank, mod.out_features), device=mod.weight.device, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(a[name], a=5)

    params = [p for m in (a, b) for p in m.values()]
    opt = torch.optim.AdamW(params, lr=args.lr)
    model.eval()
    seen = 0
    for step in range(args.steps):
        batch = rows[seen:seen + args.batch]
        seen += args.batch
        if not batch:
            break
        texts = [f"{r['instruction']}\n{r['input']}\n{r['output']}" for r in batch]
        enc = tok(texts, return_tensors="pt", truncation=True, max_length=args.max_len)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        out = model(**enc)
        loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"step {step + 1}/{args.steps} loss {float(loss):.4f}", flush=True)

    merged_dir = Path(args.out)
    merged_dir.mkdir(parents=True, exist_ok=True)
    state = {}
    for name, mod in lora.items():
        w = mod.weight.detach().float() + (b[name] @ a[name].T) / d
        state[name] = w.to(torch.bfloat16)
    for name, param in model.named_parameters():
        if name not in state and name.startswith("model."):
            state[name] = param.detach().to(torch.bfloat16)
    save_file(state, merged_dir / "model.safetensors")
    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in state}}, ensure_ascii=False), encoding="utf-8")
    (merged_dir / "control_recipe.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    print(json.dumps(recipe, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
