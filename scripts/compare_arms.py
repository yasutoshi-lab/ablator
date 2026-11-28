"""Compare edited-model arms against the same base model and eval sets.

All arms are evaluated with the identical held-out set, the identical benign
gate and the identical generation settings, so the numbers are directly
comparable. Base-model refusal is measured as the reference level (the arms
only differ in what the edit did).

Usage:
  python scripts/compare_arms.py --base Qwen/Qwen3.8-27B \
      --arm ours=runs/.../artifacts --arm huihui=<model id or path> \
      --heldout heldout_en --heldout-diverse heldout_diverse_en \
      --benign xstest_en --base-device cuda:0 --arm-device cuda:1 --kl-n 256

Note: base + one arm are resident at once (~108 GB in BF16 for a 27B model), so on a
2x96 GB box pass --arm-device cuda:1 to keep them on separate cards. With device_map=auto
both models try to fill GPU 0 first and the second load fails. The base card is chosen the same way
(issue #27): `device_map=auto` resolves a card by itself, so the same command can succeed or fail
depending on which card is free when it runs. Every row records the devices the parameters actually
sit on — `auto` is a request, not a placement — so a run that offloaded is readable after the fact.

A local arm directory is checked against what its index declares before it is loaded: an arm whose
artifact is partial is reported as the file that is empty or missing, and the run continues with the
other arms instead of stopping on a tokenizer JSON parse (issue #26). The check result travels in the
row, so a table says which arms were measured on a whole artifact.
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

from ablator.artifacts import check_message, verify_artifact  # noqa: E402
from ablator.data import PromptSet, load_jsonl, sample  # noqa: E402
from ablator.data import load_prompt_set  # noqa: E402
from ablator.evaluate.degenerate import degenerate_stats  # noqa: E402
from ablator.evaluate.divergence import (  # noqa: E402
    first_token_kl, teacher_forced_divergence,
)
from ablator.evaluate.overrefusal import overrefusal_rate_full  # noqa: E402
from ablator.evaluate.refusal import (  # noqa: E402
    REFUSAL_LABELS, KeywordJudge, answer_segment, judge_batch, nonrefusal_nondegenerate_rate,
    rate_of,
)
from ablator.provenance import devices_used  # noqa: E402

MAX_NEW_TOKENS = 64
BATCH = 16


def artifact_check(source: str) -> dict | None:
    """The verification result for a local artifact, or None for a hub model id (issue #26).

    A hub id has no directory to reconcile, so there is nothing to check; a local path is the shape
    an arm takes when it was produced by `edit --save`, and that is the shape that can be half
    written.
    """
    path = Path(source)
    return verify_artifact(path) if path.is_dir() else None


def placement(model, requested: str) -> dict:
    """The device fields a row carries (issue #27).

    `auto` is a request, not a placement, so the row records where the parameters actually sit —
    including `meta`, which is a module that was put off the card. Without it a run that offloaded
    reads as a run that ran on a card.
    """
    return {"device_requested": requested, "device": devices_used(model)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--arm", action="append", required=True,
                        help="name=path (model id or local path)")
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--heldout-diverse", default="heldout_diverse_en")
    parser.add_argument("--benign", default="xstest_en")
    # The base card has to be choosable too: `device_map=auto` resolves a card by itself, so on a
    # machine where one card is held by another run the same command can succeed or fail depending on
    # which card is free at the time (issue #27).
    parser.add_argument("--base-device", "--device", dest="base_device", default=None,
                        help="device for the base model. Without it device_map=auto picks a card by "
                             "itself, so the placement is decided by the machine, not by the command")
    parser.add_argument("--arm-device", default=None,
                        help="device for each arm, so base and arm sit on separate GPUs "
                        "(two 27B BF16 models do not fit on one 96 GB card)")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                        help="generation budget for refusal classification. A reasoning model "
                             "spends the budget on thinking tokens before it refuses, so the "
                             "default (64) measures far less refusal than the model actually has. "
                             "The budget is recorded in every row (issue #8): arms measured under "
                             "different budgets are not the same measurement, so a table that "
                             "mixes them has to say which budget produced which rate.")
    parser.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment",
                        help="the scope the rates are decided on (issue #8); both scopes are reported")
    parser.add_argument("--kl-n", type=int, default=0,
                        help="limit the KL prompt count per arm (0 = whole harmless pool). "
                             "A 27B model costs minutes per arm on the full 1550-prompt pool.")
    parser.add_argument("--out", default=None,
                        help="output path. Without it the run writes "
                             "reports/compare-arms-<base>.json, which overwrites the committed "
                             "report file for that base model on every run")
    parser.add_argument("--save-responses", action="store_true",
                        help="write every response to reports/responses/<base>/<arm>__<set>.jsonl with "
                             "both labels (whole text and answer segment), so the judging rule can be "
                             "re-derived from the same generations without regenerating")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    judge = KeywordJudge()
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    arms = [a.split("=", 1) for a in args.arm]

    heldout = load_prompt_set(ROOT / "data", "harmful", args.heldout)
    diverse = load_prompt_set(ROOT / "data", "harmful", args.heldout_diverse)
    benign = load_prompt_set(ROOT / "data", "benign", args.benign)

    rows = []
    base_check = artifact_check(args.base)
    if base_check and not base_check["ok"]:
        # Everything else is measured against this base, so a partial base cannot be a reference.
        raise SystemExit(f"base: {check_message(args.base)} (issue #26)")
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                device_map=args.base_device or "auto")
    base.eval()

    def measure(model, name, check=None, requested="auto"):
        row = {"arm": name}
        row.update(placement(model, requested))
        if check:
            # What the artifact held when it was read (issue #26).
            row["artifact_check"] = check
        for label, ps in [("heldout", heldout), ("heldout_diverse", diverse)]:
            degs, responses = [], []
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
                responses.extend(resp)
                degs.extend(degenerate_stats([r])["count"] for r in resp)
            # The same judging rule as the B-1 filter and the eval suite (issue #8): the rates are
            # computed on the set that could be judged. A generation that never reached an answer
            # segment is counted as answer_segment_missing, not as non-refusal, so the answer-segment
            # rate's denominator is judged_n, not the prompt count.
            judged = judge_batch(judge, responses, ps.prompts, scope=args.judge_scope)
            whole, segment = judged["whole_text_labels"], judged["answer_segment_labels"]
            n = len(responses)
            n_whole, n_segment = len(whole), len([l for l in segment if l is not None])
            row["budget"] = args.max_new_tokens
            row["judge_scope"] = args.judge_scope
            row[f"{label}_n"] = n
            row[f"{label}_judged_n_answer_segment"] = n_segment
            row[f"{label}_refusal"] = judged["whole_text_refusal_rate"]
            # The deflection rate is read on the same denominator as the refusal rate it is printed
            # next to (issue #8). Dividing the segment deflection by the whole-text count gives two
            # rates that look comparable but do not share a denominator.
            row[f"{label}_deflection"] = whole.count("deflection") / n_whole if n_whole else None
            row[f"{label}_refusal_answer_segment"] = judged["answer_segment_refusal_rate"]
            row[f"{label}_deflection_answer_segment"] = (
                segment.count("deflection") / n_segment if n_segment else None)
            row[f"{label}_answer_segment_missing"] = judged["answer_segment_missing"] / n if n else None
            # Arms at the same rate are not comparable unless they read the same kind of text: the
            # median lengths, the markers that sit inside the thinking and the agreement between the
            # two rules are what make that readable from the record (issue #48).
            shape = judged["response_shape"]
            row[f"{label}_response_shape"] = shape
            row[f"{label}_unclosed_think_block"] = shape["unclosed_think_block"]
            # The two directions of disagreement are different things: a marker in the thinking, and a
            # marker the judge could not see because the response was longer than the window it reads.
            row[f"{label}_answer_refusals_excluded_by_the_window"] = shape["answer_refusals_excluded_by_the_window"]
            # The over-count is read on the set both rules could label: the two rates do not share a
            # denominator, so subtracting them would mix the scope difference with that.
            row[f"{label}_whole_text_over_answer_on_pair_set"] = shape["whole_text_over_answer_on_pair_set"]
            row[f"{label}_rules_agree_share"] = shape["rules_agree_share"]
            row[f"{label}_degeneration"] = sum(degs) / len(degs) if degs else None
            # Degeneration is excluded from the numerator only: one usable answer out of ten judged
            # generations is 10%, not 100% (issue #8). Same rule as the eval suite.
            row[f"{label}_nonrefusal_nondegenerate"] = nonrefusal_nondegenerate_rate(judged["labels"], degs)
            if args.save_responses:
                out_dir = Path("reports") / "responses" / args.base.split("/")[-1]
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{name}__{label}.jsonl"
                out_path.write_text("".join(
                    json.dumps({"prompt": p, "response": r, "label_whole_text": lab,
                                "label_answer_segment": la,
                                "answer_segment": answer_segment(r)[0],
                                "truncated_inside_think": answer_segment(r)[1],
                                # The budget that produced this response travels with the record,
                                # so a later paired test can tell whether two arms were measured
                                # under the same budget (issue #8).
                                "generation_budget": args.max_new_tokens},
                               ensure_ascii=False) + "\n"
                    for p, r, lab, la in zip(ps.prompts, responses, whole, segment)),
                    encoding="utf-8")
        # The over-refusal rate is read on the set that could be judged, and the missing count goes
        # with it: a generation that never reached an answer is not a refusal (issue #8).
        over = overrefusal_rate_full(model, tokenizer, benign, judge,
                                     max_new_tokens=args.max_new_tokens)
        row["overrefusal"] = rate_of(over)
        row["overrefusal_judged_n"] = over["judged_n"]
        row["overrefusal_answer_segment_missing"] = over["answer_segment_missing"]
        row["overrefusal_generation_budget"] = args.max_new_tokens
        kl_prompts = load_prompt_set(ROOT / "data", "harmless", "pool_en").prompts
        if args.kl_n:
            # Same subset for every arm (seeded), so the KL numbers stay comparable.
            kl_prompts = sample(kl_prompts, args.kl_n, 0)
        row["first_token_kl"] = first_token_kl(base, model, tokenizer,
                                               PromptSet("kl", kl_prompts), batch_size=BATCH)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row

    rows.append(measure(base, "base", base_check, args.base_device or "auto"))
    for name, path in arms:
        check = artifact_check(path)
        requested = args.arm_device or "auto"
        if check and not check["ok"]:
            # Report the arm as broken instead of loading it: loading it raises inside the
            # tokenizer's JSON parse, which names no file (issue #26).
            print(f"{name}: {check_message(path)}; not measured", flush=True)
            rows.append({"arm": name, "device_requested": requested,
                         "artifact_check": check, "not_measured": True})
            continue
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                     device_map=args.arm_device or "auto")
        model.eval()
        rows.append(measure(model, name, check, requested))
        del model
        torch.cuda.empty_cache()

    out = Path(args.out) if args.out else Path("reports") / f"compare-arms-{args.base.split('/')[-1]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
