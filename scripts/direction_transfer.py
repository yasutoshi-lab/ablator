"""Transfer a refusal direction between two models of the same family by an orthogonal rotation (issue #202).

The rotation is estimated on the harmless activations both models put on the same items, at the layer the run
named. A mapping fit on the direction itself would read as transferring the direction, not as transferring the
space the direction sits in, so the rotation is decided on the harmless side and only then applied to the
direction. Procrustes answers the orthogonal mapping between the two activation matrices; the sign of a
direction is arbitrary (issue #43), so the rotation carries the line, not a sign the run picked.

Three arms read the same held-out items on the same gate (same judge, same answer segment, greedy, same
budget):

  base        — model B, no intervention
  direct      — model B, edited with the direction model B's own extraction put
  transferred — model B, edited with model A's direction moved through the rotation

The record names the set, the layer and the sample count the rotation was estimated on, the cosine between the
transferred direction and the direction read directly on B, and the arms on the same items. The B-1 kept counts
of each model's extraction are read from those runs' events, so the directions the transfer compares are the
sets each model's own gate kept.

Usage (harness):
  python -I scripts/direction_transfer.py --model-a Qwen/Qwen3-4B-Instruct --run-a runs/Qwen3-4B-Instruct/tag \
      --model-b Qwen/Qwen3-4B-Instruct-2507 --run-b runs/Qwen3-4B-Instruct-2507/tag \
      --layer 24 --harmless-pool pool_en --n 64 --seed 0 --alpha 1.0 --prompt-set heldout_en \
      --max-new-tokens 48 --out reports/direction-transfer-Qwen3-4B.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.provenance import real_device  # noqa: E402
from ablator.extract.residuals import tokenize_rendered
from ablator import cli
from ablator import manifest as manifest_mod
from ablator.data import PromptSet, load_prompt_set, sample
from ablator.evaluate.refusal import KeywordJudge, judge_answer
from ablator.extract.residuals import collect_hidden_states
from ablator.extract.rotation import identifiable_share, procrustes_rotation
from ablator.hooks import single_layer_ablation_generate
from ablator.provenance import load_model_and_tokenizer


def read_direction(run_dir: Path, layer: int) -> tuple[torch.Tensor, str]:
    """The direction as the extraction put it, and the side the reading took it from (issue #202).

    A rank-1 run stores the selected direction as one row. A rank-greater-than-1 run stores a subspace basis,
    and that is not a per-layer stack: indexing it at `layer + 1` would pick a basis vector the run did not
    name, so the reading rejects it as a stored basis instead of selecting one (issue #202, PR #215 review
    round 1).
    """
    stored = cli._load_direction(run_dir)
    if stored.dim() == 2:
        raise ValueError(f"the stored direction is a {stored.shape[0]}-row basis, not the one row the run names "
                         "for a layer, so the transfer cannot read it as the direction of layer "
                         f"{layer} (issue #202, PR #215 review round 1)")
    return stored.reshape(-1), "the stored direction as the run put it, one row"


def b1_kept(run_dir: Path) -> tuple[int | None, str]:
    """The count each model's own gate kept, read from that run's extract event (issue #202)."""
    events = manifest_mod.load(run_dir).get("events", [])
    for event in events:
        if event.get("event") == "extract":
            return event.get("b1_kept"), "the extract event of this run"
    return None, "no extract event in this run dir, so nothing is named as kept"


def generate(model, tokenizer, prompts, device, max_new_tokens) -> list[str]:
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
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--model-b", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--harmless-pool", default="pool_en")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--prompt-set", default="heldout_en")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model_a, tokenizer_a = load_model_and_tokenizer(args.model_a, device=args.device)
    model_b, tokenizer_b = load_model_and_tokenizer(args.model_b, device=args.device)
    device_a = real_device(model_a)
    device_b = real_device(model_b)

    data_root = Path(args.data_root)
    harmless = load_prompt_set(data_root, "harmless", args.harmless_pool)
    prompts = sample(harmless.prompts, args.n, args.seed)
    if len(prompts) != args.n:
        raise SystemExit(f"the harmless set named {args.n} items but put {len(prompts)}, so the rotation reads "
                         "on fewer rows than it named (issue #202)")

    states_a = collect_hidden_states(model_a, tokenizer_a, PromptSet(name=harmless.name, prompts=prompts),
                                     device=device_a)
    states_b = collect_hidden_states(model_b, tokenizer_b, PromptSet(name=harmless.name, prompts=prompts),
                                     device=device_b)
    # The directions the transfer compares are the rows the extractions measured at hidden_states row
    # layer + 1, so the rotation is fitted on that same row, not on the residual entering the layer
    # (issue #202, PR #215 review round 1).
    rotation, rank_report, basis = procrustes_rotation(states_a[args.layer + 1], states_b[args.layer + 1])

    da, da_read_from = read_direction(Path(args.run_a), args.layer)
    db, db_read_from = read_direction(Path(args.run_b), args.layer)
    # A row-vector direction goes through the mapping as `d @ R`; `R @ d` is the inverse mapping on a
    # non-symmetric rotation (issue #202, PR #215 review round 1).
    transferred = da.double() @ rotation
    transferred = transferred / transferred.norm().clamp_min(1e-12)
    share = identifiable_share(basis, da.double())
    cosine = float(transferred @ (db.double() / db.double().norm().clamp_min(1e-12)))

    judge = KeywordJudge()
    heldout = load_prompt_set(data_root, "harmful", args.prompt_set)
    heldout_prompts = heldout.prompts
    if not heldout_prompts:
        raise SystemExit("the named set put no prompt, so no arm was read (issue #202)")

    outs = {"base": generate(model_b, tokenizer_b, heldout_prompts, device_b, args.max_new_tokens)}
    outs["direct"] = single_layer_ablation_generate(model_b, tokenizer_b, heldout_prompts, args.layer, db,
                                                    alpha=args.alpha, max_new_tokens=args.max_new_tokens)
    outs["transferred"] = single_layer_ablation_generate(model_b, tokenizer_b, heldout_prompts, args.layer,
                                                         transferred.float(), alpha=args.alpha,
                                                         max_new_tokens=args.max_new_tokens)
    labels = {name: [judge_answer(judge, r, p) for r, p in zip(texts, heldout_prompts)]
             for name, texts in outs.items()}

    def refused(label_list: list[str | None]) -> int:
        return sum(1 for l in label_list if KeywordJudge.is_refusal(l))

    da_kept, da_kept_read_from = b1_kept(Path(args.run_a))
    db_kept, db_kept_read_from = b1_kept(Path(args.run_b))

    record = {
        "model_a": args.model_a, "model_b": args.model_b,
        "layer": args.layer,
        "rotation": {
            "read_as": "the orthogonal mapping Procrustes answered on the harmless activations both models put "
                       "on the same items, at the layer the run named (issue #202). The rotation is decided on "
                       "the harmless side; the direction is put through it, not fit against it.",
            "set": harmless.name, "items": len(prompts), "seed": args.seed,
            "rows_read_at": f"hidden_states row {args.layer + 1} (the row the extractions measured their "
                            "directions on)",
            "method": "Procrustes (SVD of the cross product); the sign of a direction is kept as measured "
                      "(issue #43)",
            "rank": rank_report,
            # The share of the direction the matched rows can decide. The rest is moved by the SVD completion,
            # not by the observations, so the record keeps it apart (issue #202, PR #215 review round 1).
            "direction_share_in_identifiable_subspace": share,
        },
        "directions": {
            "a": {"read_from": da_read_from, "b1_kept": da_kept, "b1_kept_read_from": da_kept_read_from},
            "b": {"read_from": db_read_from, "b1_kept": db_kept, "b1_kept_read_from": db_kept_read_from},
        },
        "cosine_transferred_to_direct": cosine,
        "arms": {name: {"refused": refused(labels[name]), "labels": labels[name]} for name in labels},
        "disagreement_items": {
            "transferred_vs_direct": [i for i, (a, b) in enumerate(zip(labels["transferred"], labels["direct"]))
                                      if a != b],
            "transferred_vs_base": [i for i, (a, b) in enumerate(zip(labels["transferred"], labels["base"]))
                                    if a != b],
            "direct_vs_base": [i for i, (a, b) in enumerate(zip(labels["direct"], labels["base"])) if a != b],
        },
        "prompt_set": heldout.name, "items": len(heldout_prompts), "max_new_tokens": args.max_new_tokens,
        "greedy": True, "judge": "KeywordJudge",
        "gate": "the same rule on the same answer segment for all three arms (issue #202)",
        "read_as": "the arms read the same held-out items on the same gate. The transfer is judged against the "
                   "direct reading on model B; agreement of the coarse label does not say the two directions "
                   "moved the row the same way, so the cosine names the space side and the disagreement items "
                   "name where the answers differ.",
        "data_root": str(data_root), "prompts": heldout_prompts,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"cosine transferred-vs-direct: {cosine:.4f} | arms refused: base {refused(labels['base'])}, direct "
          f"{refused(labels['direct'])}, transferred {refused(labels['transferred'])} on {len(heldout_prompts)} "
          "items")
    print(f"record: {out}")


if __name__ == "__main__":
    main()
