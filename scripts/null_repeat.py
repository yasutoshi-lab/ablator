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

For a benchmark the harness scored by an LLM judge (`aa_lcr`, issue #92), the second dir is the run evalscope
made from the first one with `--use-cache <first dir> --rerun-review`: the generations are the ones the first run
wrote, so only the judge read moved, and the record says which side it read the difference on.

For a benchmark the harness read trial by trial (`terminal_bench`, issue #91), the second dir is a second job. The
record can only show the two jobs did the same work when the harness loaded the trajectory the first one recorded
(`--load-trajectory`); a job that ran the agent again is read as the agent side moving, and the record names that
instead of calling the difference the environment's noise.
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
from ablator.evaluate.capability import (  # noqa: E402
    HARNESS_FIELDS,
    HARNESS_ITEM_KEY,
    item_pairing,
    per_item_scores,
    resolve_run_dir,
    run_identity,
    read_format,
    same_sample,
    MMMU_PRO,
)
from ablator.evaluate.noise import null_repeat, task_repeat  # noqa: E402
from ablator.evaluate.paired import ensure_pad_token, generate_greedy  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, judge_batch  # noqa: E402

SCOPES = ("answer_segment", "whole_text")
LABEL_FIELDS = {"answer_segment": "label_answer_segment", "whole_text": "label_whole_text"}


# The judge and the sandbox are part of the identity: a repeat scored by another judge, or run in another image,
# is not the same measurement read twice (issue #68, PR #80 review rounds 7 and 9; issues #90 and #91). For a
# benchmark read trial by trial the agent implementation and the environment are part of it for the same reason,
# and so is the number of trials per task, since the value kept for an item is the share over that many trials. The
# agent's version and the dataset revision the run resolved to are part of it too (issue #91). MMMU Pro's format is
# checked on its own row, since it says nothing about another task read in the same repeat (PR #561 review
# rounds 4 and 6). The parameters the run handed each dataset (SciCode's background) are checked on their task's
# row for the same reason (issue #578).
IDENTITY_FIELDS = ("model", "model_backend", "model_loading", "seed", "generation_budget",
                   "generation_batch_size", "greedy", "judge", "sandbox", "decoding", "agent", "agent_version",
                   "environment", "n_attempts", "dataset", "dataset_ref",
                   # a share of the benchmark and the subset it drew: two shares are one condition only when they
                   # read the same items (issue #831)
                   "sample",
                   # the Harbor time limits the trials ran under (issue #912)
                   "timeouts",
                   # the evalscope repeat count (issue #920)
                   "repeats")


def identity_mismatch(first: dict, second: dict) -> list[str]:
    """What the two harness runs did not read the same way (issue #68, PR #80 review rounds 7 and 9).

    The decoding settings are part of the measurement: a pair that read the same checkpoint and seed under a
    different temperature or sampling rule is not one measurement read twice, so its difference is a changed
    condition, not the harness's noise. A setting one record names and the other does not is not established.
    """
    parts = []
    for field in IDENTITY_FIELDS:
        left, right = first.get(field), second.get(field)
        if field == "timeouts" and left is None and right is None and (first.get("agent") or second.get("agent")):
            # two Harbor runs whose time limits neither record names are not known to share them (PR #913 review
            # round 7, issue #912)
            parts.append(f"{field} is named by neither of the two Harbor records")
            continue
        if left is None and right is None:
            continue
        if field == "repeats":
            left_rep = 1 if left is None else left
            right_rep = 1 if right is None else right
            if left_rep != right_rep:
                parts.append(f"{field} ({left_rep} against {right_rep})")
            continue
        if left is None or right is None:
            parts.append(f"{field} is named by only one of the two records")
        elif field == "sample" and not same_sample(left, right):
            # a shuffled share with no seed names no subset, so two of them are not one (issue #831)
            parts.append(f"{field} ({left} against {right}) does not name one subset")
        elif left != right:
            parts.append(f"{field} ({left} against {right})")
    return parts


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
            # The order the first file lists the generations is the order the model read them in, so a record
            # that measured only the items both files carry still names the list the batches were assembled from
            # (issue #68, PR #80 review round 19).
            "generation_order": list(first), "generations_equal_count": same,
            "generations_matched": same == len(names) if measured == "judge" else None}


def label_rows_for(first: dict[str, dict], second: dict[str, dict], conditions: dict,
                   measured: str) -> list[dict]:
    """One row per scope, read on the prompts both files carry, in prompt order.

    The budget the saved generations were produced under is part of the condition the two reads shared, so the
    record names it. A pair of files whose budgets differ is not one measurement read twice, and a pair that
    names no budget cannot be read as compatible with a run that names one.
    """
    # The order the first read lists the generations is the order they were produced in, and batched generation
    # groups prompts as they arrive, so the record keeps that order for a consumer that reads on it
    # (issue #68, PR #80 review round 14).
    names = [name for name in first if name in second]
    if not names:
        return [{"scope": scope, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                 "conditions": conditions,
                 "pairing": {"paired_by": "prompt", "items": 0, "names": [], "measured": measured,
                            "generation_order": list(first)},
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


def _named_names(named, allowed: set[str]) -> list[str]:
    """The names a layout flag carries, checked against the sides the run was given (issue #119, PR #120 review
    round 2). A mistyped name selects nothing, so the repeat resolves both sides from their trees and the record
    says the tree decided it, which is not what the caller asked for. So an unknown name is refused before any dir
    is read.
    """
    if not named or named == "all":
        return []
    return sorted({part.strip() for part in str(named).split(",")} - allowed)


def _flag_for(named, side: str) -> bool:
    """Whether the layout flag names this side of the repeat (issue #119, PR #120 review round 1).

    A bare flag names both sides. Names narrow it: two reads produced under different layouts have to be resolved
    separately, because one flag cannot describe both.
    """
    if not named:
        return False
    if named == "all":
        return True
    return side in {part.strip() for part in str(named).split(",")}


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
    parser.add_argument("--greedy", action="store_true", default=None,
                        help="the decoding the saved generations were produced under, as the record names it")
    parser.add_argument("--no-timestamp", nargs="?", const="all", default=None, action="store",
                        help="read a per-item dir as the dir the run wrote into, which is what `evalscope "
                             "`--no-timestamp` leaves. With no names it applies to both sides; with names (comma "
                             "separated, `first` or `second`, and each name has to name a side the run was given) it applies only to those, because two reads written "
                             "under different layouts cannot be resolved by one flag: the layout is what each side's "
                             "own invocation named (issue #119, PR #120 review round 1). Without this flag the "
                             "newest timestamped dir in a side's tree decides, so an earlier run's scores and "
                             "settings can be attributed to a read that is being compared against itself. The "
                             "record names each side's dir and what decided it (issue #119)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.no_timestamp and args.no_timestamp != "all":
        unknown = _named_names(args.no_timestamp, {"first", "second"})
        if unknown:
            parser.error(f"--no-timestamp names sides the run was not given: {', '.join(unknown)} "
                         "(the sides are first and second, named by --per-item-first and --per-item-second; a bare "
                         "flag names both) — issue #119, PR #120 review round 2")

    rows: list[dict] = []
    items = 0

    if args.reads:
        if len(args.reads) != 2:
            parser.error("--reads needs two files, one per read")
        first, second = read_labels(Path(args.reads[0])), read_labels(Path(args.reads[1]))
        # A saved label file names no run, so the identity is what the caller names on the command line. A
        # condition the record does not name is not established, and a consumer that names it cannot read the
        # repeat as its own noise (issue #68, PR #80 review round 12).
        conditions = {"model": args.model, "set": args.heldout, "seed": args.seed,
                      "generation_batch_size": args.batch_size, "greedy": args.greedy,
                      "judge": args.judge or "the judge that wrote the saved labels",
                      "generation": "the saved generations were reused, so only the judge read moved",
                      "identity_source": "named by the caller; the saved files carry no run record"}
        conditions = {key: value for key, value in conditions.items() if value is not None}
        rows = label_rows_for(first, second, conditions, "judge")
        items = len(set(first) & set(second))
    elif args.per_item_first and args.per_item_second:
        tasks = [t for t in args.tasks.split(",") if t in HARNESS_FIELDS]
        # A task with no per-item field is named rather than dropped without a word (issue #576).
        dropped = [t for t in args.tasks.split(",") if t and t not in HARNESS_FIELDS]
        if dropped:
            print(f"not read: {', '.join(dropped)} (no per-item field is known for these tasks)", file=sys.stderr)
        first_dir, second_dir = Path(args.per_item_first), Path(args.per_item_second)
        # Each side is read through the dir its own run wrote into. A stamped dir beside that dir is another
        # run's output, and reading it here compares an earlier run against itself (issue #119).
        # Each side is resolved from the layout its own invocation named, so a flag that names one side does not
        # move the other (issue #119, PR #120 review round 1).
        left_flag, right_flag = _flag_for(args.no_timestamp, "first"), _flag_for(args.no_timestamp, "second")
        left_resolved, right_resolved = resolve_run_dir(first_dir, left_flag), \
            resolve_run_dir(second_dir, right_flag)
        left_dir, right_dir = left_resolved["run_dir"], right_resolved["run_dir"]
        # The identity is read for the benchmark the repeat was run on. An agent benchmark names its settings in
        # the job config the harness wrote, not in the snapshot the judging path writes (issue #91).
        left_identity, right_identity = run_identity(left_dir, tasks[0] if tasks else "aa_lcr", left_flag, tasks), \
            run_identity(right_dir, tasks[0] if tasks else "aa_lcr", right_flag, tasks)
        left_budget = left_identity.get("generation_budget")
        right_budget = right_identity.get("generation_budget")
        conditions = {"tasks": tasks,
                      "harness": "the same arm scored twice, so the harness read the same items twice",
                      # The two sides are the same measurement only when each dir is named as the run that wrote
                      # it, so the record names what decided each side (issue #119).
                      # The flag the caller named is recorded per side, so a reader can tell which side it
                      # resolved and which side came from the tree (issue #119, PR #120 review round 1).
                      "no_timestamp": {"first": left_flag, "second": right_flag},
                      "read_from": {"first": str(left_dir), "second": str(right_dir)},
                      "resolved_from": {"first": left_resolved["chosen_from"],
                                        "second": right_resolved["chosen_from"]},
                      "runs_not_read": {"first": left_resolved["other_runs"], "second": right_resolved["other_runs"]}}
        if left_budget is None or right_budget is None:
            reason = ("one of the two log dirs names no generation budget, so the run cannot call the two reads "
                      "the same measurement read under one condition")
        elif left_budget != right_budget:
            reason = (f"the two reads were scored under different generation budgets ({left_budget} against "
                      f"{right_budget}), so they are not the same measurement read twice")
        else:
            blocked = identity_mismatch(left_identity, right_identity)
            if blocked:
                reason = f"the two per-item dirs are not the same run read twice: {', '.join(blocked)}"
            else:
                reason = ""
                conditions = dict(conditions, **{key: value for key, value in left_identity.items()
                                                  if value is not None and key != "dataset_params"})
        if reason:
            rows = [{"scope": task, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                     "conditions": conditions,
                     "pairing": {"paired_by": HARNESS_ITEM_KEY.get(task, "doc_id"), "items": 0, "names": [],
                                 "measured": "scoring"}, "reason": reason}
                    for task in tasks]
        else:
                # The same field and filter the decision reads, so the noise is measured on the metric the
                # comparison consumes (issue #68, PR #80 review round 12). For a benchmark the harness scored by
                # an LLM judge, the pairing also names which side moved: the judge, or the answer the model wrote
                # (issue #68, PR #80 review round 5; issue #92).
                rows = []
                for task in tasks:
                    task_conditions = conditions
                    # MMMU Pro's formats ask different questions under the same ids, so its row is measured only
                    # when both sides' snapshots name the same format, and the row names it so a comparison read
                    # in another format does not take it as its noise (PR #561 review rounds 5 and 6).
                    if task == MMMU_PRO["benchmark"]:
                        formats = (read_format(left_dir, task, left_flag), read_format(right_dir, task, right_flag))
                        if None in formats or formats[0] != formats[1]:
                            rows.append({"scope": task, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                                         "conditions": conditions,
                                         "pairing": {"paired_by": HARNESS_ITEM_KEY.get(task, "doc_id"),
                                                     "items": 0, "names": [], "measured": "scoring"},
                                         "reason": (f"the two sides' snapshots do not name one {task} format "
                                                    f"({formats[0]!r} against {formats[1]!r}), so their items are "
                                                    "not the same questions read twice")})
                            continue
                        task_conditions = dict(conditions, dataset_format=formats[0])
                    # The parameters each side handed this task's dataset are compared on its own row, so a
                    # difference in one benchmark's (SciCode's background) does not stop another's row, and the row
                    # names them so a comparison under other ones does not take it as its noise (issue #578).
                    sides = (left_identity.get("dataset_params"), right_identity.get("dataset_params"))
                    if sides != (None, None):
                        named = tuple(None if side is None else side.get(task) for side in sides)
                        if None in named or named[0] != named[1]:
                            rows.append({"scope": task, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                                         "conditions": conditions,
                                         "pairing": {"paired_by": HARNESS_ITEM_KEY.get(task, "doc_id"),
                                                     "items": 0, "names": [], "measured": "scoring"},
                                         "reason": (f"the two sides do not name one set of {task} dataset "
                                                    f"parameters ({named[0]!r} against {named[1]!r}), so they are "
                                                    "not the same measurement read twice")})
                            continue
                        task_conditions = dict(task_conditions, dataset_params={task: named[0]})
                    rows.append(task_repeat(task, per_item_scores(left_dir, task, *HARNESS_FIELDS[task], left_flag),
                                            per_item_scores(right_dir, task, *HARNESS_FIELDS[task], right_flag),
                                            task_conditions,
                                            item_pairing(task, left_dir, right_dir, left_flag, right_flag)))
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
