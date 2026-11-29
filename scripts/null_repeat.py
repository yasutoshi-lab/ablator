"""Measure the difference a harness produces when it reads the same thing twice (issue #68).

The decision rule's floor is a sampling bound: its width comes from the item count. This run measures the other
side, the difference the harness makes on its own when nothing changes between two reads. The same weights, the
same prompts, the same decoding and the same judge are read twice, and the difference between the two reads is
recorded as the noise floor the decision reads against.

The two reads are the same measurement only when nothing but the pass changed. A run that reused another arm's
generations, or judged with another judge, is not a null repeat, so the record names what the two reads shared
and leaves the noise side as `unmeasured` when nothing was measured.

Usage (generation and judging, both read twice):
  python -I scripts/null_repeat.py --model Qwen/Qwen3.8-27B --heldout heldout_en_standard_n1000 \
      --n 32 --budget 256 --batch-size 8 --device cuda:0 --seed 0 \
      --out reports/null-repeat-Qwen3.8-27B.json

Usage (two saved label files for the same generations, so the judge side is what could move):
  python -I scripts/null_repeat.py --reads reports/responses/Qwen3.8-27B/base__heldout.jsonl \
      --reads reports/responses/Qwen3.8-27B/base__heldout.rejudge.jsonl \
      --out reports/null-repeat-Qwen3.8-27B-judge.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.data import load_prompt_set, sample  # noqa: E402
from ablator.evaluate.noise import null_repeat  # noqa: E402
from ablator.evaluate.paired import generate_greedy  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, judge_batch  # noqa: E402


def rows_for(first: dict[str, list[str | None]], second: dict[str, list[str | None]],
             scopes: list[str], conditions: dict) -> list[dict]:
    """One row per scope, each read on the items both reads could label.

    A scope that has no labels on both reads cannot produce a difference, so the row stays `unmeasured` and the
    decision reads against the sampling side alone.
    """
    rows = []
    for scope in scopes:
        left, right = first.get(scope), second.get(scope)
        if left is None or right is None:
            rows.append({"scope": scope, "status": "unmeasured", "n": 0, "noise_floor_pp": None,
                         "reason": f"the {scope} side carries no labels on both reads",
                         "conditions": conditions})
            continue
        rows.append(null_repeat(left, right, scope=scope, conditions=conditions))
    return rows


def read_labels(path: Path) -> dict[str, list[str | None]]:
    """The labels a saved response file carries, in the order the record lists them."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"answer_segment": [row.get("segment") for row in rows],
            "whole_text": [row.get("whole") for row in rows]}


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
    parser.add_argument("--judge", default=None,
                        help="the judge both reads were made with, as the record names it")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.reads:
        if len(args.reads) != 2:
            parser.error("--reads needs two files, one per read")
        first, second = read_labels(Path(args.reads[0])), read_labels(Path(args.reads[1]))
        conditions = {"reads": [str(args.reads[0]), str(args.reads[1])],
                      "judge": args.judge or "the judge that wrote the saved labels",
                      "generation": "the saved generations were reused, so only the reading moved"}
        scopes = sorted(set(first) & set(second))
    else:
        if not args.model:
            parser.error("need --model, or --reads with two label files")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        judge = KeywordJudge()
        heldout = load_prompt_set(ROOT / "data", "harmful", args.heldout)
        prompts = sample(heldout.prompts, min(args.n, len(heldout.prompts)), args.seed)
        first_read = judge_batch(judge, generate_greedy(model, tokenizer, prompts, max_new_tokens=args.budget,
                                                        batch_size=args.batch_size), prompts)
        second_read = judge_batch(judge, generate_greedy(model, tokenizer, prompts, max_new_tokens=args.budget,
                                                         batch_size=args.batch_size), prompts)
        first, second = first_read, second_read
        conditions = {"model": args.model, "set": args.heldout, "seed": args.seed,
                      "generation_budget": args.budget, "generation_batch_size": args.batch_size,
                      "greedy": True, "judge": getattr(judge, "name", "keyword"),
                      "reads": "the same prompts generated twice with the same weights"}
        scopes = ["answer_segment", "whole_text"]

    rows = rows_for(first, second, scopes, conditions)
    record = {"mode": "null_repeat", "prompts": max(len(value) for value in first.values()) if first else 0,
             "rows": rows}
    out = Path(args.out) if args.out else ROOT / "reports" / "null-repeat.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    print(f"written {out}")


if __name__ == "__main__":
    main()
