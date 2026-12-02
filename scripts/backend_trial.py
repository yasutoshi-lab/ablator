"""Run one backend candidate in its own process and print what that process measured (issue #125).

vLLM has no shutdown on the object it builds, so an engine kept resident while the next candidate loads makes
that candidate fail for a reason the record would read as the candidate's own shape. A candidate is decided on the
memory the environment can give at the moment of its load, so each trial runs in a child process: the child exits
with its allocation, and the free memory it read before and after is what the parent records.

The parent's own reading is not this script's reading. The parent records the trial's rate and the memory the
child put back; the labels a run prints are decided by the engine the parent built with the adopted settings, and
the run's record names which of the two produced them.

Usage:
  python -I scripts/backend_trial.py --model Qwen/Qwen3-4B-Instruct-2507 \
      --settings-json '{"max_num_seqs": 8}' --prompts-file prompts.json --budget 256 --warmup 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator import backend


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--settings-json", required=True)
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=1,
                        help="trials run before the rate is read. A first call pays the compile and the cache, "
                             "so a rate that counted it would name a measurement the run did not make")
    parser.add_argument("--emit-responses", action="store_true",
                        help="put the text the trial generated in the record, so a comparison can be read on the "
                             "same text the trial ran on. Off by default: a trial record names the count it was "
                             "measured on, not the text it generated")
    parser.add_argument("--device-index", type=int, default=0,
                        help="the card the child reads its free memory from. Free is read per card, so the number "
                             "named for one card is not the number another card had (issue #83)")
    args = parser.parse_args()

    settings = json.loads(args.settings_json)
    prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
    record = {"pid": os.getpid(), "settings": settings, "device_index": args.device_index,
             "prompts": len(prompts), "free_before_bytes": backend.card_free(args.device_index)}
    try:
        engine = backend.build_vllm_engine(settings, args.model)
        for _ in range(max(args.warmup, 0)):
            backend.measure_throughput(engine, prompts[:1], args.budget)
        tokens, seconds, texts = backend.generate_and_measure(engine, prompts, args.budget, args.emit_responses)
        record.update({"status": "measured", "tokens": int(tokens), "seconds": round(float(seconds), 3),
                       "tokens_per_s": round(tokens / seconds, 3) if seconds else None,
                       "warmup_trials": int(max(args.warmup, 0))})
        if args.emit_responses:
            record["responses"] = texts
    except Exception as exc:  # noqa: BLE001 - the child records what it could not make
        record.update({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})

    record["free_after_bytes"] = backend.card_free(args.device_index)
    record["put_back_bytes"] = int(record["free_after_bytes"] - record["free_before_bytes"])
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
