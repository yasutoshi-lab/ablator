"""Run one backend candidate in its own process and print what that process measured (issue #125).

vLLM has no shutdown on the object it builds, so an engine kept resident while the next candidate loads makes
that candidate fail for a reason the record would read as the candidate's own shape. A candidate is decided on the
memory the memory the environment can give at the moment of its load, so each trial runs in its own process: the
process writes what it read while its engine was alive, and the parent reads the memory after the process exits.
The memory a trial put back is the difference between those two readings, and it is not a number this script can
answer on its own — the script is still holding its engine when it writes.

The parent's own reading is not this script's reading. The labels a run prints are decided by the engine the
parent built with the adopted settings, and the run's record names which of the two produced them.

Usage:
  python -I -m ablator.backend_trial --model Qwen/Qwen3-4B-Instruct-2507 \
      --settings-json '{"max_num_seqs": 8}' --prompts-file prompts.json --budget 256 --warmup 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

from ablator import backend, provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--settings-json", required=True)
    parser.add_argument("--revision", default=None,
                        help="the commit the parent resolved before this process loaded anything. A "
                             "repository id is the model slot; a commit belongs in the revision slot, so the "
                             "engine reads the snapshot the record names (issue #157, PR #158 review round 4)")
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=1,
                        help="trials run before the rate is read. A first call pays the compile and the cache, "
                             "so a rate that counted it would name a measurement the run did not make")
    parser.add_argument("--emit-responses", action="store_true",
                        help="put the text this process generated in the record, so a comparison can be read on "
                             "the same text the trial ran on. Off by default: a trial record names the count it "
                             "was measured on, not the text it generated")
    parser.add_argument("--mode", choices=["generate", "labels"], default="generate",
                        help="generate answers the run measures throughput on, or label the judge prompts in this "
                             "process. A process chooses its card from the mapping it has when CUDA is first "
                             "initialised, so a run that labels in its own process is read on the first device of "
                             "the mapping that process had, not on the device the flag named (issue #125, PR #127 "
                             "review round 9)")
    parser.add_argument("--mapping-resolved", default=None,
                        help="the logical index the parent resolved to this process's card. A UUID entry is not an "
                             "integer, so the record keeps it as the name the mapping held (issue #125, PR #127 "
                             "review round 10)")
    parser.add_argument("--record-file", default=None,
                        help="the file the parent reads this process's record from. vLLM writes its own log to "
                             "stdout, so a line it prints after the record would otherwise be read as the answer "
                             "(issue #282)")
    parser.add_argument("--device-index", type=int, default=0,
                        help="the device this process sees. After `CUDA_VISIBLE_DEVICES` is narrowed by the "
                             "parent, the card the parent resolved is this process's first device, so the parent "
                             "names the resolved card and this process reads memory at index 0 (issue #125, PR "
                             "#127 review round 10)")
    args = parser.parse_args(argv)

    settings = json.loads(args.settings_json)
    prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
    record = {"pid": os.getpid(), "settings": settings, "prompts": len(prompts), "mode": args.mode,
              "model_named": args.model, "revision_given_by_the_parent": args.revision,
              "mapping_resolved_by_the_parent": args.mapping_resolved,
              "device_index_in_the_child": args.device_index,
              "free_before_bytes": backend.card_free(args.device_index)}
    try:
        engine = backend.build_vllm_engine(settings, args.model, device_index=args.device_index,
                                     revision=args.revision)
        # The engine answers which tokenizer it reads through `get_tokenizer()`. The record names that path,
        # because the parent's tokenizer was loaded for the length count and is not the path the labels came from
        # (issue #159, PR #160 review round 1). An engine that answers nothing is named as not read, so a missing
        # tokenizer is not recorded as a successful slow-path read.
        get_tokenizer = getattr(engine, "get_tokenizer", None)
        engine_tokenizer = get_tokenizer() if callable(get_tokenizer) else None
        if engine_tokenizer is None:
            record["tokenizer_read_through"] = {
                "status": "not read",
                "read_through": None,
                "reason": "the engine did not answer which tokenizer it read",
                "named_by_the_run": args.model,
                "revision_read_by_the_load": args.revision,
            }
        else:
            record["tokenizer_read_through"] = provenance.tokenizer_path(
                engine_tokenizer, args.model, args.revision)
        for _ in range(max(args.warmup, 0)):
            backend.generate_and_measure(engine, prompts[:1], args.budget)
        tokens, seconds, texts = backend.generate_and_measure(
            engine, prompts, args.budget, args.emit_responses or args.mode == "labels")
        record.update({"status": "measured", "tokens": int(tokens), "seconds": round(float(seconds), 3),
                       "tokens_per_s": round(tokens / seconds, 3) if seconds else None,
                       "warmup_trials": int(max(args.warmup, 0))})
        if args.emit_responses:
            record["responses"] = texts
        if args.mode == "labels" or args.emit_responses:
            record["outputs"] = texts
    except Exception as exc:  # noqa: BLE001 - the process records what it could not make
        record.update({"status": "failed", "reason": f"{type(exc).__name__}: {exc}"})

    # The engine is still alive here, so this is what the trial held, not what it put back. The parent reads the
    # memory after this process exits and names the two apart (issue #125, PR #127 review round 6).
    # The text is what a labels reading is judged on, so it is captured in labels mode as well (issue #125, PR
    # #127 review round 10).
    record["free_while_held_bytes"] = backend.card_free(args.device_index)
    text = json.dumps(record, ensure_ascii=False)
    # The same record is printed behind a marker first, so a parent that reads stdout finds it among the engine's
    # log lines even when the file below cannot be written (issue #282, PR #349 review round 2).
    print(backend.CHILD_RECORD_MARKER + text, flush=True)
    if args.record_file:
        try:
            Path(args.record_file).write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"the record file {args.record_file} could not be written ({exc}); the marked line carries the "
                  "record", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
