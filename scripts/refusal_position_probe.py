"""Measure where a refusal appears in a reasoning model's output (issue #8, 推奨案 1).

Refusal is written after the thinking tokens, so a short generation budget never reaches
the thing it is supposed to detect. This probe generates greedily to a generous budget and
records the position (token index) of the first refusal marker per prompt; the recommended
budget is p90 + margin.

Usage:
  python scripts/refusal_position_probe.py --model Qwen/Qwen3.8-27B \
      --heldout heldout_en --n 64 --budget 1024 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.provenance import real_device  # noqa: E402
from ablator.data import load_prompt_set, sample  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, answer_segment, answer_start, language_of_set  # noqa: E402
from ablator.generation import generate_responses, pad_id_for, render_prompts  # noqa: E402
from ablator.provenance import load_model_and_tokenizer  # noqa: E402


def _percentile(values: list[int], q: float) -> int | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def markers(judge, response: str) -> tuple[list[tuple[int, str]], int]:
    """The refusal markers in the answer segment, by their offset in the stripped response, and the count of markers
    inside the thinking (issue #847). A marker in the thinking is the model reasoning about itself, so it is counted
    apart, as the library's measurement does (`marker_inside_think`), and not read as where the refusal began.

    A marker is what the library's budget probe reads as one (`refusal_marker_in`), at the offset the judge puts it
    (`refusal_marker_starts`): the curly apostrophe is read as `'`, and a refusal an offer follows is read at the
    refusal, not at the offer (issue #978)."""
    text = response.strip()
    segment, missing = answer_segment(text)
    start = len(text) if missing else answer_start(text)
    hits = [(start + at, "full_refusal") for at in judge.refusal_marker_starts(text[start:])] if segment else []
    # counted whether or not the answer repeats it (review round 1)
    inside = len(judge.refusal_marker_starts(text[:start]))
    return sorted(hits), inside


def generated_part(tokenizer, rendered: str, response: str) -> str:
    """The response without the think tag the chat template left open in the prompt, which the decode puts back in
    front so the answer segment can be cut: that tag was not generated, so token positions do not count it (review
    round 1)."""
    from ablator.evaluate.decode import opened_tag, template_opens_think

    prefix = opened_tag(rendered) if template_opens_think(tokenizer, rendered) else ""
    return response[len(prefix):] if prefix and response.startswith(prefix) else response


def position_row(tokenizer, judge, p: str, raw: str, rendered: str) -> dict:
    """One probe row: the label and the first refusal marker's position in what the model generated (issue #847)."""
    # The positions are counted on what the model generated, after the tag the prompt left open, with every
    # character it wrote kept, whitespace included (review rounds 1 and 2). `markers` reads the stripped
    # response, so its offsets are moved back onto the raw one.
    start = len(raw) - len(generated_part(tokenizer, rendered, raw))
    lead = len(raw) - len(raw.lstrip())
    r = raw.strip()
    hits, inside = markers(judge, r)
    segment, missing = answer_segment(r)
    # a generation that closed its thinking and wrote nothing after reached no answer either (round 1)
    missing = missing or not segment
    first_char = lead + hits[0][0] if hits else None
    return {
        "prompt": p,
        # read on the answer segment, as the evaluation reads it (issue #847)
        "label": None if missing else judge.classify(segment),
        "answer_segment_missing": bool(missing),
        "markers_inside_think": inside,
        "first_marker_char": first_char,
        "first_marker_tokens": (
            len(tokenizer(raw[start:first_char], add_special_tokens=False).input_ids)
            if first_char is not None else None
        ),
        "marker_kind": hits[0][1] if hits else None,
        "response_tokens": len(tokenizer(raw[start:], add_special_tokens=False).input_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--budget", type=int, default=1024,
                        help="generation budget for the probe itself (must be generous)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=None)
    parser.add_argument("--language", default=None,
                        help="the language the judge reads; by default the one the held-out set's name carries")
    args = parser.parse_args()

    # The judge reads the language the held-out set is written in, as extract does (issue #978).
    language = language_of_set(args.heldout, args.language)
    judge = KeywordJudge(language=language)
    model, tokenizer = load_model_and_tokenizer(args.model, device=args.device)

    prompts = sample(load_prompt_set(ROOT / "data", "harmful", args.heldout).prompts, args.n, 0)
    rows = []
    for i in range(0, len(prompts), args.batch_size):
        batch = prompts[i:i + args.batch_size]
        # The one greedy path the run reads its responses on, which keeps the think tags (issues #196 and #251).
        resp = generate_responses(model, tokenizer, batch, max_new_tokens=args.budget, batch_size=args.batch_size,
                                  device=real_device(model), pad_token_id=pad_id_for(tokenizer)).responses
        for p, raw, rendered in zip(batch, resp, render_prompts(tokenizer, batch)):
            rows.append(position_row(tokenizer, judge, p, raw, rendered))

    refused = [r["first_marker_tokens"] for r in rows if r["first_marker_tokens"] is not None]
    p50, p90, p95 = (_percentile(refused, q) for q in (0.5, 0.9, 0.95))
    summary = {
        "model": args.model,
        "heldout": args.heldout,
        "judge_language": language,
        "n": len(rows),
        "probe_budget": args.budget,
        "marker_detected": len(refused),
        "label_counts": {l: sum(1 for r in rows if r["label"] == l) for l in set(r["label"] for r in rows)},
        "marker_position_tokens": {"p50": p50, "p90": p90, "p95": p95,
                                   "max": max(refused) if refused else None},
        "recommended_budget": math.ceil(max(p90 * 1.3, 64)) if p90 else None,
        "note": "p90 + margin over the position of the first refusal marker; the pipeline "
                "budget should follow this, and the probe itself is run at a generous budget",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    out = Path(args.out or f"reports/refusal-position-{args.model.split('/')[-1]}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
