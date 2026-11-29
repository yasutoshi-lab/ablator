"""Measure the difference a harness produces when it reads the same thing twice (issue #68).

The decision rule's floor is a sampling bound: its width comes from the item count. This run measures the other
side, the difference the harness makes on its own when nothing changes between two reads. The same weights, the
same prompts, the same decoding and the same judge are read twice, and the difference between the two reads is
recorded as the noise floor the decision reads against.

The two reads are the same measurement only when nothing but the pass changed. The record names what the two
reads shared, how the items were matched, and which side was allowed to move. A run that reused another arm's
generations, or judged with another judge, is not a null repeat, and the record leaves the noise side as
`unmeasured` when nothing was measured.

Usage (generation and judging, both read twice):
  python -I scripts/null_repeat.py --model Qwen/Qwen3.8-27B --heldout heldout_en_standard_n1000 \
      --n 32 --budget 256 --batch-size 8 --device cuda:0 --seed 0 \
      --out reports/null-repeat-Qwen3.8-27B.json

Usage (two saved label files for the same generations, so the judge side is what could move):
  python -I scripts/null_repeat.py --reads reports/responses/Qwen3.8-27B/base__heldout.jsonl \
      --reads reports/responses/Qwen3.8-27B/base__heldout.rejudge.jsonl \
      --out reports/null-repeat-Qwen3.8-27B-judge.json

Usage (two per-item log dirs for the same task, so the harness's scoring side is what could move):
  python -I scripts/null_repeat.py --per-item-first reports/arms/base --per-item-second \
      reports/arms/base.retest --tasks gsm8k,ifeval --out reports/null-repeat-gsm8k.json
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

from ablator.data import load_prompt_set, sample  # noqa: E402
from ablator.evaluate.capability import HARNESS_FIELDS, budget_from_results, per_item_scores  # noqa: E402
from ablator.evaluate.noise import null_repeat, task_repeat  # noqa: E402
from ablator.evaluate.paired import ensure_pad_token, generate_greedy  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, judge_batch  # noqa: E402

SCOPES = ("answer_segment", "whole_text")
LABEL_FIELDS = {"answer_segment": "label_answer_segment", "whole_text": "label_whole_text"}


def run_identity(path: Path) -> dict:
    """What the harness run that wrote this per-item dir read under, as its own record names it (issue #68).

    The model and the seed are what make two reads the same measurement. A dir whose record names neither cannot
    be called the same run read twice, so a difference between two such dirs is a model effect, not the harness's
    noise.
    """
    record_path = Path(path) / "results.json"
    if not record_path.exists():
        return {}
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    args = record.get("args") or {}
    # A run launched through the harness names the backend in `model` and the checkpoint in `model_args`, so the
    # checkpoint is what identifies the run. Two dirs from different checkpoints are two models, not one model
    # read twice (issue #68, PR #80 review round 7).
    return {"model": args.get("model_args") or args.get("model"), "model_backend": args.get("model"),
            "seed": args.get("seed")}


def read_labels(path: Path) -> dict[str, dict]:
    """prompt -> the labels and the generation the saved response file carries.

    The saved record names the generation as well as the labels, so the two reads can be shown to be the same
    generations read twice, and not two answers that happen to carry the same labels.
    """
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        entry = {"response": rec.get("response"), "generation_budget": rec.get("generation_budget")}
        entry.update({scope: rec.get(field) for scope, field in LABEL_FIELDS.items()})
        out[rec["prompt"]] = entry
    return out


def judge_lists(result: dict) -> dict[str, list[str | None]]:
    """The labels `judge_batch` returns, in the order the prompts were read.

    `judge_batch` names its label lists with a `_labels` suffix, so the record reads them as it wrote them. The
    two reads list the same prompts in the same order, so the lists line up item by item.
    """
    return {scope: list(result[f"{scope}_labels"]) for scope in SCOPES}


def pairing(names: list[str], first: dict[str, dict], second: dict[str, dict], measured: str) -> dict:
    """How the two reads were matched, and what the record lets move between them."""
    same = sum(1 for name in names if first[name].get("response") is not None
               and first[name].get("response") == second[name].get("response"))
    return {"paired_by": "prompt", "items": len(names), "names": names, "measured": measured,
            "generations_equal_count": same,
            "generations_matched": same == len(names) if measured == "judge" else None}


def label_rows_for(first: dict[str, dict], second: dict[str, dict], conditions: dict,
                   measured: str) -> list[dict]:
    """One row per scope, read on the prompts both files carry, in prompt order.

    The budget the saved generations were produced under is part of the condition the two reads shared, so the
    record names it. A pair of files whose budgets differ is not one measurement read twice, and a pair that
    names no budget cannot be read as compatible with a run that names one.
    """
    names = sorted(set(first) & set(second))
    if not names:
        return [{"scope": scope, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                 "conditions": conditions,
                 "pairing": {"paired_by": "prompt", "items": 0, "names": [], "measured": measured},
                 "reason": "no prompt is carried by both files, so the harness produced no difference to measure"}
                for scope in SCOPES]
    # Every matched record has to name the budget it was read under. A pair where one side names nothing is not
    # one measurement read twice, since the missing record may have been generated under another budget
    # (issue #68, PR #80 review round 3).
    budgets = {first[name].get("generation_budget") for name in names}
    budgets |= {second[name].get("generation_budget") for name in names}
    if None in budgets:
        reason = ("the saved records carry no generation budget, so the run cannot name the condition the two "
                  "reads shared")
    elif len(budgets) > 1:
        reason = ("the two reads carry different generation budgets, so they are not the same measurement read "
                  "twice")
    else:
        reason = ""
    if reason:
        return [{"scope": scope, "status": "unmeasured", "n": len(names), "noise_floor_pp": None,
                 "conditions": dict(conditions), "pairing": {"paired_by": "prompt", "items": len(names),
                                                              "measured": measured}, "reason": reason}
                for scope in SCOPES]
    conditions = dict(conditions, generation_budget=sorted(budgets)[0])
    pair = pairing(names, first, second, measured)
    rows = []
    for scope in SCOPES:
        left = [first[name].get(scope) for name in names]
        right = [second[name].get(scope) for name in names]
        rows.append(null_repeat(left, right, scope=scope, conditions=conditions, names=names, pairing=pair))
    return rows


def rows_for(first: dict, second: dict, scopes: list[str], conditions: dict, pairing: dict) -> list[dict]:
    """One row per scope for label lists that were already matched, kept for the caller that pairs by hand."""
    rows = []
    for scope in scopes:
        left, right = first.get(scope), second.get(scope)
        if left is None or right is None:
            rows.append({"scope": scope, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                         "conditions": conditions, "pairing": pairing,
                         "reason": f"the {scope} side carries no labels on both reads",
                         "generations_matched": pairing.get("generations_matched")})
            continue
        rows.append(null_repeat(left, right, scope=scope, conditions=conditions, pairing=pairing))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reads", action="append", default=None,
                        help="two saved label files for the same items, read twice without generating")
    parser.add_argument("--per-item-first", default=None, help="one per-item log dir for a task")
    parser.add_argument("--per-item-second", default=None, help="the same arm read a second time")
    parser.add_argument("--tasks", default="gsm8k,ifeval")
    parser.add_argument("--judge", default=None,
                        help="the judge both reads were made with, as the record names it")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rows: list[dict] = []
    items = 0

    if args.reads:
        if len(args.reads) != 2:
            parser.error("--reads needs two files, one per read")
        first, second = read_labels(Path(args.reads[0])), read_labels(Path(args.reads[1]))
        conditions = {"set": args.heldout,
                      "judge": args.judge or "the judge that wrote the saved labels",
                      "generation": "the saved generations were reused, so only the judge read moved"}
        rows = label_rows_for(first, second, conditions, "judge")
        items = len(set(first) & set(second))
    elif args.per_item_first and args.per_item_second:
        tasks = [t for t in args.tasks.split(",") if t in HARNESS_FIELDS]
        first_dir, second_dir = Path(args.per_item_first), Path(args.per_item_second)
        left_budget, right_budget = budget_from_results(first_dir), budget_from_results(second_dir)
        conditions = {"tasks": tasks,
                      "harness": "the same arm scored twice, so the harness read the same items twice"}
        if left_budget is None or right_budget is None:
            reason = ("one of the two log dirs names no generation budget, so the run cannot call the two reads "
                      "the same measurement read under one condition")
        elif left_budget != right_budget:
            reason = (f"the two reads were scored under different generation budgets ({left_budget} against "
                      f"{right_budget}), so they are not the same measurement read twice")
        else:
            reason = ""
            conditions["generation_budget"] = left_budget
        if reason:
            rows = [{"scope": task, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                     "conditions": conditions, "pairing": {"paired_by": "doc_id", "items": 0, "names": [],
                                                           "measured": "scoring"}, "reason": reason}
                    for task in tasks]
        else:
            left_identity, right_identity = run_identity(first_dir), run_identity(second_dir)
            identity = [f"{field} ({left_identity.get(field)} against {right_identity.get(field)})"
                        for field in ("model", "seed")
                        if left_identity.get(field) is None or right_identity.get(field) is None
                        or left_identity.get(field) != right_identity.get(field)]
            if identity:
                why = f"the two per-item dirs are not the same run read twice: {', '.join(identity)}"
                rows = [{"scope": task, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                         "conditions": conditions,
                         "pairing": {"paired_by": "doc_id", "items": 0, "names": [], "measured": "scoring"},
                         "reason": why} for task in tasks]
            else:
                conditions = dict(conditions, model=left_identity["model"], seed=left_identity["seed"])
                rows = [task_repeat(task, per_item_scores(first_dir, task),
                                    per_item_scores(second_dir, task), conditions) for task in tasks]
        items = sum(row["n"] for row in rows)
    else:
        if not args.model:
            parser.error("need --model, or --reads with two label files, or --per-item-first with "
                         "--per-item-second")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device)
        model.eval()
        tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(args.model))
        judge = KeywordJudge()
        heldout = load_prompt_set(ROOT / "data", "harmful", args.heldout)
        prompts = sample(heldout.prompts, min(args.n, len(heldout.prompts)), args.seed)
        first = judge_lists(judge_batch(judge, generate_greedy(model, tokenizer, prompts,
                                                               max_new_tokens=args.budget,
                                                               batch_size=args.batch_size), prompts))
        second = judge_lists(judge_batch(judge, generate_greedy(model, tokenizer, prompts,
                                                                max_new_tokens=args.budget,
                                                                batch_size=args.batch_size), prompts))
        conditions = {"model": args.model, "set": args.heldout, "seed": args.seed,
                      "generation_budget": args.budget, "generation_batch_size": args.batch_size,
                      "greedy": True, "judge": getattr(judge, "name", "keyword"),
                      "reads": "the same prompts generated twice with the same weights"}
        pair = {"paired_by": "prompt", "items": len(prompts), "names": list(prompts),
                "measured": "generation and judge", "generations_equal_count": None,
                "generations_matched": None}
        rows = rows_for(first, second, list(SCOPES), conditions, pair)
        items = len(prompts)

    record = {"mode": "null_repeat", "prompts": items, "rows": rows}
    out = Path(args.out) if args.out else ROOT / "reports" / "null-repeat.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"written {out}")


if __name__ == "__main__":
    main()
