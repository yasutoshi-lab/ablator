"""Re-apply a judging rule to generations already saved, without regenerating (issue #6).

`compare_arms.py --save-responses` writes one record per generation, so a judging rule can be
re-read over the same generations. That matters here: the recorded numbers in `reports/` were
produced with the keyword rule on the whole text, docs/proposal.md A-6 says the answer segment is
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
      --out reports/rejudge-Qwen3.8-27B.json

The rates are computed on the set that could be judged (`judged_n`), the interval is on that same
count, the deflection rate keeps the denominator of the scope it is printed in, and degenerate
outputs are dropped from the numerator only (issue #8). A response with no answer segment is not a
refusal and not a denominator; it is counted as `answer_segment_missing`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.config import parse_gen_kwargs  # noqa: E402
from ablator.evaluate.degenerate import degenerate_stats  # noqa: E402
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


def budget_for(records: list[dict], results_path: Path | None, assumed: int | None) -> tuple[int | None, str]:
    """The budget that produced these generations, and where the number came from (issue #8).

    A rate is a measurement under a budget, so a row without one cannot be compared with another
    run's row. The record is the first place to look; records written before the budget was recorded
    have none, and then the producing run's `results.json` is the only record of what was actually
    used. Anything left after that is an assumption, and the row has to say so.
    """
    if records and records[0].get("generation_budget") is not None:
        return records[0]["generation_budget"], "record"
    if results_path is not None and results_path.exists():
        try:
            args = (json.loads(results_path.read_text(encoding="utf-8")) or {}).get("args") or {}
        except (OSError, json.JSONDecodeError):
            return assumed, "assumed"
        gen = args.get("gen_kwargs")
        if isinstance(gen, dict) and gen.get("max_new_tokens") is not None:
            return gen["max_new_tokens"], f"{results_path.name}"
        parsed = parse_gen_kwargs(str(gen or ""))
        if parsed.get("max_new_tokens") is not None:
            return parsed["max_new_tokens"], f"{results_path.name}"
    return assumed, "assumed"


def rejudge(records: list[dict], judge, judge_name: str, budget: int | None,
           budget_source: str, scope: str = "answer_segment") -> dict:
    """Read the same generations with one judging rule, on the set that could be judged.

    `judge` is any of the three systems: the whole-text reading and the answer-segment reading are
    both reported, so a second judging system is a reading of the same measurement, not a new
    measurement.
    """
    prompts = [r["prompt"] for r in records]
    responses = [r["response"] for r in records]
    deg = [degenerate_stats([r])["count"] for r in responses]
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

    row = {
        "judge": judge_name,
        "n": len(records),
        "answer_segment_judged_n": segment_judged,
        "whole_text_judged_n": whole_judged,
        # Always the answer segment's count, whichever scope is being read (docs/proposal.md A-6).
        "answer_segment_missing": len(records) - segment_judged,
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
    }

    # The labels the run recorded with the first system: a second system is read as an agreement
    # rate against them, which is what issue #6 asks for at standard audit scale.
    stored = [r.get("label_whole_text") for r in records]
    stored_segment = [r.get("label_answer_segment") for r in records]
    if any(stored):
        row["agreement_with_record_whole_text"] = sum(1 for a, b in zip(stored, whole) if a == b)
        row["agreement_with_record_answer_segment"] = sum(1 for a, b in zip(stored_segment, segment) if a == b)
    return row


def main(argv: list[str] | None = None, judge=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", required=True, help="the dir compare_arms.py --save-responses wrote")
    parser.add_argument("--set", default="heldout", help="set name in the record file name")
    parser.add_argument("--arm", action="append", help="arm name; all arms under the dir when omitted")
    parser.add_argument("--judge", default="keyword", choices=["keyword", "classifier", "llm"])
    parser.add_argument("--judge-model", default=None, help="model id for --judge classifier or llm")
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
            judge_obj = KeywordJudge()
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
        budget, source = budget_for(records, Path(args.results) if args.results else None, args.budget)
        rows.append(rejudge(records, judge_obj, args.judge, budget, source))

    for row in rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out = Path(args.out) if args.out else Path("reports") / f"rejudge-{d.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    budgets = {r["generation_budget"] for r in rows if r["generation_budget"] is not None}
    payload = {"mode": "records", "set": args.set, "judge": args.judge,
               "generation_budget": sorted(budgets)[0] if len(budgets) == 1 else sorted(budgets) if budgets else None,
               "rule": ("the rates are read on the set that could be judged; the interval is on that "
                        "same count; degenerate outputs are dropped from the numerator only; "
                        "answer_segment_missing is the answer segment's own count whichever scope is "
                        "being read (docs/proposal.md A-6, A-5, issue #6, #8)"),
               "rows": rows}
    if any(r["budget_source"] == "assumed" for r in rows):
        payload["warning"] = ("some rows carry an assumed budget: the records did not store it and no "
                              "results.json was given (issue #8)")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    main()
