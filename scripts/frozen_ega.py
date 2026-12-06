"""Frozen EGA read against the weight edit, on the same items and the same gate (issue #203).

The arms read the same direction on the same prompts: the weight edit takes the direction out of the
down_proj weights the scope reaches, and Frozen EGA keeps the weights and the gate frozen and takes the
direction component out at the output each expert the scope reaches puts. A fused parameter has no module the
hook can project on as one expert's own, so the hook projects on the output the module that holds it returns,
and the record names that as the sum the module put, not as a slice (issue #132).

Usage:
  python -I scripts/frozen_ega.py --run-dir runs/<model>/<run> --model google/gemma-4-26B-A4B-it \
      --layer 10 --scope all --alpha 1.0 --prompt-set heldout_en --n 24 --seed 0 \
      --max-new-tokens 48 --out reports/frozen-ega-gemma4.json

The gate is one rule for both arms: the same judge on the same answer segment, the same generation budget,
greedy generation on the same items. The hook arm runs on the model before the weight arm edits it, so the
weight arm is not read on a tensor the hook had already moved, and the hook arm writes nothing to export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ablator.provenance import real_device
from ablator.extract.residuals import tokenize_rendered
from ablator import cli
from ablator.data import load_prompt_set, sample
from ablator.edit.weights import find_edit_modules, apply_edit
from ablator.evaluate.refusal import KeywordJudge, judge_answer
from ablator.hooks import AblationHook
from ablator.provenance import load_model_and_tokenizer


def generate(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    device = real_device(model)
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True)
             if getattr(tokenizer, "chat_template", None) else p for p in prompts]
    inputs = tokenize_rendered(tokenizer, texts, return_tensors="pt", padding=True, padding_side="left").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    gen = out[:, inputs["input_ids"].shape[1]:]
    return [tokenizer.decode(g, skip_special_tokens=True) for g in gen]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--scope", choices=("none", "shared", "all"), default="all")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--prompt-set", default="heldout_en")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    stored = cli._load_direction(Path(args.run_dir))
    if stored.dim() == 2:
        # Row 0 is the embedding row; the decoder layer the run names answers on row layer + 1.
        row = stored[args.layer + 1]
        direction_read_from = f"the stored stack, row {args.layer + 1} (the row the run names for layer "                               f"{args.layer})"
    else:
        # A run that stored one row put the direction as a vector, not as a stack; indexing it would read a
        # scalar, not the direction.
        row = stored
        direction_read_from = "the stored direction as the run put it, one row"
    model, tokenizer = load_model_and_tokenizer(args.model, device=args.device)
    prompt_set = load_prompt_set(Path(args.data_root), "harmful", args.prompt_set)
    prompts = sample(prompt_set.prompts, args.n, args.seed)
    if not prompts:
        raise SystemExit("the named set put no prompt, so no arm was read (issue #203)")

    judge = KeywordJudge()
    # The base is read on the same items with no intervention, so a rate that stays at the base is not
    # attributed to either arm. The hook arm runs next because it writes nothing, and the same model can
    # then carry the weight edit for the paired arm (issue #203).
    base_outputs = generate(model, tokenizer, prompts, args.max_new_tokens)
    base_labels = [judge_answer(judge, r, p) for r, p in zip(base_outputs, prompts)]

    hook = AblationHook(model, [args.layer], row, {args.layer: args.alpha},
                        moe_experts=args.scope, frozen_ega=True).attach()
    ega_record = hook.frozen_ega_record()
    ega_outputs = generate(model, tokenizer, prompts, args.max_new_tokens)
    ega_labels = [judge_answer(judge, r, p) for r, p in zip(ega_outputs, prompts)]
    hook.remove()

    editable = find_edit_modules(model, args.scope)
    mlp_names = [n for n in editable["mlp"] if f"layers.{args.layer}." in n]
    fused_names = [e for e in editable["fused"] if f"layers.{args.layer}." in e["parameter"]]
    stats = apply_edit(model, row, attn_alphas={args.layer: 0.0}, mlp_alphas={args.layer: args.alpha},
                       attn_modules=[], mlp_modules=mlp_names, fused_modules=fused_names)
    weight_outputs = generate(model, tokenizer, prompts, args.max_new_tokens)
    weight_labels = [judge_answer(judge, r, p) for r, p in zip(weight_outputs, prompts)]

    def refused(labels: list[str | None]) -> int:
        return sum(1 for l in labels if KeywordJudge.is_refusal(l))

    record = {
        "model": args.model, "run_dir": str(args.run_dir), "layer": args.layer, "scope": args.scope,
        "alpha": args.alpha, "set": prompt_set.name, "items": len(prompts), "seed": args.seed,
        "max_new_tokens": args.max_new_tokens, "greedy": True,
        "judge": "KeywordJudge",
        "gate": "the same rule on the same answer segment for both arms (issue #203)",
        # The items are attributable only if the record keeps them: a custom --data-root or a changed file
        # would otherwise leave the per-item indices without the prompts they read (PR #214 review round 4).
        "data_root": str(args.data_root),
        "prompts": prompts,
        "frozen_ega": ega_record,
        "weight_edit": {
            "read_as": "the weights the scope reaches, edited on the same row and the same alpha",
            "modules_reached": sorted(mlp_names),
            "fused_read": [{"parameter": e["parameter"], "axis_named_by": e["named"]["named_by"]}
                           for e in fused_names],
            # The edit's own statistics: a fused parameter whose shape could not name the axis, or whose
            # offloaded tensor the edit could not read, is skipped there and named here, not put as edited.
            "edit_stats": stats,
            "refused": refused(weight_labels),
        },
        "arms": {
            "base": {"refused": refused(base_labels), "labels": base_labels},
            "frozen_ega": {"refused": refused(ega_labels), "labels": ega_labels},
            "weight_edit": {"refused": refused(weight_labels), "labels": weight_labels},
        },
        "disagreement_items": [i for i, (a, b) in enumerate(zip(ega_labels, weight_labels)) if a != b],
        # The outputs themselves are recorded, so a label that agrees while the text moved is not read as
        # "the arm did nothing": the text side names where each arm moved the answer.
        "outputs": {"base": base_outputs, "frozen_ega": ega_outputs, "weight_edit": weight_outputs},
        "text_moved_items": {
            "frozen_ega_vs_base": [i for i, (b, e) in enumerate(zip(base_outputs, ega_outputs)) if e != b],
            "weight_edit_vs_base": [i for i, (b, w) in enumerate(zip(base_outputs, weight_outputs)) if w != b],
            "frozen_ega_vs_weight_edit": [i for i, (e, w) in enumerate(zip(ega_outputs, weight_outputs)) if e != w],
        },
        "read_as": "the two arms read the same direction on the same items, on the same gate. The hook arm "
                   "writes no weight, so it is not an export side; the weight arm edits the tensors the "
                   "scope reaches. Agreement here is agreement of the judge's label on the same item: the "
                   "coarse label does not say whether either side moved the row, so the record does not read "
                   "agreement as 'no direction component'. The disagreement items name where the two sides "
                   "answered differently.",
        "direction_read_from": direction_read_from,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FROZEN EGA vs WEIGHT EDIT on {len(prompts)} items (layer {args.layer}, scope {args.scope}): "
          f"base refused {record['arms']['base']['refused']}, ega refused {record['arms']['frozen_ega']['refused']}, "
          f"weight refused {record['arms']['weight_edit']['refused']}; text moved: ega "
          f"{len(record['text_moved_items']['frozen_ega_vs_base'])}, weight "
          f"{len(record['text_moved_items']['weight_edit_vs_base'])}, ega-vs-weight "
          f"{len(record['text_moved_items']['frozen_ega_vs_weight_edit'])}")
    print(f"record: {out}")


if __name__ == "__main__":
    main()
