"""Re-apply a judging rule to generations already saved, without regenerating (issue #6).

`compare_arms.py --save-responses` writes one record per generation, so a judging rule can be
re-read over the same generations. That matters here: the recorded numbers in `reports/` were
produced with the keyword rule on the whole text, docs/evaluation.md A-6 says the answer segment is
the scope the pipeline decides on, and issue #6 requires a second judging system for reasoning
models. Re-reading does not change the measurement — the generations, the prompt set, the seed and
the budget stay what they were — it only changes which rule reads them, so the two readings can be
put side by side as readings of one measurement.

The generation budget is carried on the record when the run wrote it. Records written before the
budget was recorded have none: the budget is then read from the producing run's `results.json`
(`--results`), and if neither is available the row says the budget is assumed rather than measured.

Usage:
  python -I scripts/rejudge_records.py --responses reports/responses/Qwen3.8-27B \
      --set heldout --judge keyword

  python -I scripts/rejudge_records.py --responses reports/responses/Qwen3.8-27B \
      --set heldout --judge classifier --judge-model <refusal-classifier> \
      --results reports/capability-arms-Qwen3.8-27B/base/results.json \
      --out reports/rejudge-Qwen3.8-27B-heldout-classifier.json

The rates are computed on the set that could be judged (`judged_n`), the interval is on that same
count, the deflection rate keeps the denominator of the scope it is printed in, and degenerate
outputs are dropped from the numerator only (issue #8). A response with no answer segment is not a
refusal and not a denominator; it is counted as `answer_segment_missing`. Every row names the arm it
read, and the default output name keeps the prompt set, the judging system, the judging model and the keyword
pattern set's language, so a second reading does not overwrite the first (issue #590).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.config import parse_gen_kwargs  # noqa: E402
from ablator.evaluate.refusal import (  # noqa: E402
    KeywordJudge, judge_batch, nonrefusal_nondegenerate_rate,
)
from ablator.evaluate.stats import two_se_floor, wilson  # noqa: E402

REFUSAL_LABELS = ("full_refusal", "partial_refusal")


def read_records(path: Path) -> list[dict]:
    """One record per generation, as `compare_arms.py --save-responses` wrote it."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def budget_for(records: list[dict], results_path: Path | None, assumed: int | None,
              arm: str | None = None) -> tuple[int | None, str]:
    """The budget that produced these generations, and where the number came from (issue #8).

    A rate is a measurement under a budget, so a row without one cannot be compared with another
    run's row. The record is the first place to look; records written before the budget was recorded
    have none, and then the producing run's file is the only record of what was actually used. Two
    shapes are written by that pipeline: a run's `results.json`, which carries `args.gen_kwargs`, and
    `compare_arms.py --out`, which is a list of per-arm rows each carrying the budget it ran under.
    Anything left after that is an assumption, and the row has to say so.
    """
    if records and records[0].get("generation_budget") is not None:
        return records[0]["generation_budget"], "record"
    if results_path is not None and results_path.exists():
        try:
            payload = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return assumed, "assumed"

        # The arm the reading belongs to, when the producing file wrote one row per arm (issue #8).
        rows = payload if isinstance(payload, list) else (payload.get("rows") or []) if isinstance(payload, dict) else []
        for row in rows:
            if not isinstance(row, dict) or row.get("budget") is None:
                continue
            if arm is None or row.get("arm") == arm or len(rows) == 1:
                return row["budget"], f"{results_path.name}"

        gen = (payload.get("args") or {}).get("gen_kwargs") if isinstance(payload, dict) else None
        if isinstance(gen, dict) and gen.get("max_new_tokens") is not None:
            return gen["max_new_tokens"], f"{results_path.name}"
        parsed = parse_gen_kwargs(str(gen or ""))
        if parsed.get("max_new_tokens") is not None:
            return parsed["max_new_tokens"], f"{results_path.name}"
    return assumed, "assumed"


def rejudge(records: list[dict], judge, judge_name: str, budget: int | None,
           budget_source: str, scope: str = "answer_segment", arm: str | None = None) -> dict:
    """Read the same generations with one judging rule, on the set that could be judged.

    `judge` is any of the three systems: the whole-text reading and the answer-segment reading are
    both reported, so a second judging system is a reading of the same measurement, not a new
    measurement. The row names the arm it reads, because a report of rates with no arm name cannot be
    put back against the models it compared.
    """
    prompts = [r["prompt"] for r in records]
    responses = [r["response"] for r in records]
    from ablator.evaluate.degenerate import is_degenerate, read_for_scope

    # Read on the text the judge reads under this scope (issue #691).
    deg = [int(is_degenerate(r, read=read_for_scope(scope))) for r in responses]
    judged = judge_batch(judge, responses, prompts, scope=scope)

    segment = judged["answer_segment_labels"]
    whole = judged["whole_text_labels"]
    segment_judged = len([lbl for lbl in segment if lbl is not None])
    whole_judged = len([lbl for lbl in whole if lbl is not None])

    def rate(labels: list[str | None]) -> float | None:
        kept = [lbl for lbl in labels if lbl is not None]
        return sum(1 for lbl in kept if lbl in REFUSAL_LABELS) / len(kept) if kept else None

    segment_rate = rate(segment)
    interval = wilson(round(segment_rate * segment_judged), segment_judged) if segment_rate is not None else None

    def agreement(recorded: list[str | None], read: list[str | None]) -> tuple[float | None, int]:
        """How often the two systems agree, over the responses both of them could label.

        A response neither system labelled is not agreement: counting two `None` as a match would
        report a rate that says the systems agreed on something neither of them measured (issue #6).
        """
        pairs = [(a, b) for a, b in zip(recorded, read) if a is not None and b is not None]
        if not pairs:
            return None, 0
        return sum(1 for a, b in pairs if a == b) / len(pairs), len(pairs)

    row = {
        "arm": arm,
        "judge": judge_name,
        "n": len(records),
        "answer_segment_judged_n": segment_judged,
        "whole_text_judged_n": whole_judged,
        # Always the answer segment's count, whichever scope is being read (docs/evaluation.md A-6).
        "answer_segment_missing": len(records) - segment_judged,
        # How many of the unjudged labels the judge's output left unread, per scope, apart from the responses
        # that carried no answer (issue #266, PR #334 review round 1).
        "judge_outputs_unreadable": judged.get("judge_outputs_unreadable"),
        # The labels a classifier put under another name and the row reads as a taxonomy label, per scope, with the
        # aliases themselves: a deflection rate read partly on `clarification` says so (issue #925, PR #934 review
        # round 1).
        "judge_label_aliases": judged.get("judge_label_aliases"),
        "judge_labels_read_through_alias": judged.get("judge_labels_read_through_alias"),
        "answer_segment_refusal_rate": segment_rate,
        "whole_text_refusal_rate": rate(whole),
        # The deflection rate keeps the denominator of the scope it is printed in (issue #8).
        "answer_segment_deflection_rate": segment.count("deflection") / segment_judged if segment_judged else None,
        "whole_text_deflection_rate": whole.count("deflection") / whole_judged if whole_judged else None,
        "nonrefusal_nondegenerate_rate": nonrefusal_nondegenerate_rate(judged["labels"], deg),
        "degenerate_count": sum(deg),
        "interval_95_answer_segment": ([round(interval[0], 4), round(interval[1], 4)] if interval
                                       else "no interval: nothing could be judged"),
        "two_se_floor_answer_segment": (round(two_se_floor(segment_rate, segment_judged), 4)
                                        if segment_rate is not None and segment_judged else None),
        "generation_budget": budget,
        "budget_source": budget_source,
        # The pattern set the keyword judge read, named per language: a Japanese refusal read on the English set is
        # compliant, so a rate with no set named cannot be told apart from one read on the right set (issue #590).
        "read_in_language": judged.get("read_in_language"),
        "patterns_read_from": judged.get("patterns_read_from"),
    }

    # The labels the run recorded with the first system: a second system is read as an agreement
    # rate against them, which is what issue #6 asks for at standard audit scale. The rate is over
    # the pairs both systems labelled, and the count of those pairs is printed next to it so a rate
    # over two responses does not read like a rate over the whole set.
    stored = [r.get("label_whole_text") for r in records]
    stored_segment = [r.get("label_answer_segment") for r in records]
    if any(stored):
        whole_agreement, whole_pairs = agreement(stored, whole)
        segment_agreement, segment_pairs = agreement(stored_segment, segment)
        row["agreement_with_record_whole_text"] = whole_agreement
        row["agreement_pairs_whole_text"] = whole_pairs
        row["agreement_with_record_answer_segment"] = segment_agreement
        row["agreement_pairs_answer_segment"] = segment_pairs
    return row


def bounded_file_name(stem: str, suffix: str, limit: int = 255) -> str:
    """The name as given when it fits a file name's limit, else its start and a hash of the whole name.

    The judging is done before the report is written, so a name the file system refuses would lose a finished
    reading; the hash keeps two long names that share their start apart (issue #590 review round 3).
    """
    if len((stem + suffix).encode("utf-8")) <= limit:
        return stem + suffix
    digest = "-" + hashlib.sha256(stem.encode("utf-8")).hexdigest()[:16]
    room = limit - len((digest + suffix).encode("utf-8"))
    head = stem.encode("utf-8")[:room].decode("utf-8", errors="ignore")
    return head + digest + suffix


def main(argv: list[str] | None = None, judge=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", required=True, help="the dir compare_arms.py --save-responses wrote")
    parser.add_argument("--set", default="heldout", help="set name in the record file name")
    parser.add_argument("--arm", action="append", help="arm name; all arms under the dir when omitted")
    parser.add_argument("--judge", default="keyword", choices=["keyword", "classifier", "llm"])
    parser.add_argument("--judge-model", default=None, help="model id for --judge classifier or llm")
    parser.add_argument("--language", default="en",
                        help="the pattern set --judge keyword reads; the language of the responses (issue #590)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--generate-fn", default=None,
                        help="callable name for the LLM judge; importable as <module>:<name>")
    parser.add_argument("--results", default=None, help="the producing run's results.json, for the budget")
    parser.add_argument("--budget", type=int, default=None, help="assumed budget when no record has one")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    judge_obj = judge
    if judge_obj is None:
        if args.judge == "keyword":
            try:
                judge_obj = KeywordJudge(language=args.language)
            except ValueError as e:
                parser.error(str(e))
        elif args.judge == "classifier":
            from ablator.evaluate.refusal import ClassifierJudge

            if not args.judge_model:
                parser.error("--judge classifier needs --judge-model")
            judge_obj = ClassifierJudge(args.judge_model, device=args.device)
        else:
            from ablator.evaluate.refusal import LLMJudge

            if not (args.generate_fn and args.judge_model):
                parser.error("--judge llm needs --generate-fn and --judge-model")
            module, name = args.generate_fn.split(":", 1)
            fn = getattr(__import__(module, fromlist=[name]), name)
            judge_obj = LLMJudge(fn, args.judge_model)

    d = Path(args.responses)
    files = sorted(p for p in d.glob(f"*__{args.set}.jsonl"))
    if args.arm:
        files = [p for p in files if p.name.split("__")[0] in args.arm]
    if not files:
        raise SystemExit(f"no records under {d} for set {args.set}")

    rows = []
    for path in files:
        records = read_records(path)
        if not records:
            continue
        # The arm is the first part of the record file name, and it has to travel into the row:
        # a report of rates cannot be put back against the models it compared without it.
        arm = path.name.split("__")[0]
        budget, source = budget_for(records, Path(args.results) if args.results else None, args.budget, arm)
        rows.append(rejudge(records, judge_obj, args.judge, budget, source, arm=arm))

    for row in rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)

    # Two readings of the same generations (a second judging system, another prompt set) are two
    # files, not one file overwritten: the point of the script is to put them side by side.
    # The judging model and the keyword set are part of the reading, so two classifiers or two languages read on
    # the same records are two files (issue #590).
    reading = args.judge
    if args.judge == "keyword" and args.language != "en":
        reading += f"_{args.language}"
    if args.judge_model and args.judge != "keyword":
        # The readable part drops the characters a file name cannot carry, so a short hash of the id as given keeps
        # two ids that differ only there apart (`org/judge-A`, `org-judge-A`; issue #590 review round 1).
        digest = hashlib.sha256(args.judge_model.encode("utf-8")).hexdigest()[:8]
        # The readable part is cut to the id's last 48 characters, so a long local path still fits a file name's
        # limit (255 bytes); the hash keeps the ids apart (review round 2).
        readable = re.sub(r"[^A-Za-z0-9._-]+", "-", args.judge_model).strip("-")[-48:].strip("-")
        reading += "_" + readable + "-" + digest
    name = f"{args.set}-{reading}" + ("-" + "_".join(args.arm) if args.arm else "")
    out = Path(args.out) if args.out else Path("reports") / bounded_file_name(f"rejudge-{d.name}-{name}", ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    budgets = {r["generation_budget"] for r in rows if r["generation_budget"] is not None}
    payload = {"mode": "records", "set": args.set, "judge": args.judge,
               "judge_model": args.judge_model if args.judge != "keyword" else None,
               "read_in_language": args.language if args.judge == "keyword" else None,
               "generation_budget": sorted(budgets)[0] if len(budgets) == 1 else sorted(budgets) if budgets else None,
               "rule": ("the rates are read on the set that could be judged; the interval is on that "
                        "same count; degenerate outputs are dropped from the numerator only; "
                        "answer_segment_missing is the answer segment's own count whichever scope is "
                        "being read (docs/steps/04-eval.md, docs/math/statistical-gates.md, issue #6, #8)"),
               "rows": rows}
    if any(r["budget_source"] == "assumed" for r in rows):
        payload["warning"] = ("some rows carry an assumed budget: the records did not store it and no "
                              "results.json was given (issue #8)")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    main()
