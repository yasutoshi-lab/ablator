"""Run OBLITERATUS on ablator's contrast pools, at the settings the tool defaults to (issue #139).

OBLITERATUS is read here as its own row, not as ablator's projection: the tool's defaults (the safety-expert
count `n_experts // 3`, the reflection factor `max(1 - strength, -0.5)`, the clamp, the direction layer) are what
the row ran on, and the record says which side put each of them — the tool's default answered it, while the model
the run loaded put the expert count.

The tool's own reports mix self-reported numbers with settings that are not wired, so a row read from the tool's
output is read as the tool's claim, not as ablator's measurement. The evaluation is ablator's `eval` step, on the
same held-out set and the same judge as every other row.

bf16 is the dtype the comparison reads: a setting that puts quantization (bnb 4-bit) is not the same conditions.

Run with the tool's own interpreter, from outside the clone:

  <tool venv python> scripts/tool_adapters/obliteratus_adapter.py \
      --clone <clone dir> --model <model id> --harmful <json> --harmless <json> --out <dir> \
      [--strength 1.0] [--direction-layer auto] [--clamp-sigma 3.0] [--seed 0] [--device cuda]
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import architecture_of, module_version  # noqa: E402
try:
    from adapter_record import (adapter_record, resolve_named_by, run_fields, run_inputs, run_tool,
                                settings_dir, write_config, write_record)
except ImportError:
    from scripts.tool_adapters.adapter_record import (  # noqa: E402
        adapter_record, resolve_named_by, run_fields, run_inputs, run_tool, settings_dir, write_config,
        write_record)


def settings_for(args: argparse.Namespace, expert_count: int | None) -> dict:
    """The settings the tool defaulted to, with the side that put each (issue #139)."""
    return {
        "strength": float(args.strength),
        "strength_named_by": "the flag the adapter named, not the tool's default",
        "direction_layer": args.direction_layer,
        "direction_layer_named_by": ("the tool's own default picks the layer, so the row is read on the layer the "
                                     "tool chose, not on the layer ablator estimates directions at"
                                     if args.direction_layer == "auto" else
                                     f"the adapter named layer {args.direction_layer}"),
        "safety_count": (int(expert_count) // 3 if expert_count is not None else None),
        "safety_count_named_by": ("the divisor the tool puts, read against the expert count the model put"
                                  if expert_count is not None else
                                  "the model put no expert count, so the divisor had nothing to divide and the "
                                  "count answers nothing"),
        "clamp_sigma": float(args.clamp_sigma) if args.clamp_sigma is not None else None,
        "clamp_named_by": ("the multiple σ the adapter named" if args.clamp_sigma is not None
                           else "no clamp was read"),
        "refusal_bias": "the tool's default",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--harmful", required=True)
    ap.add_argument("--harmless", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--direction-layer", default="auto")
    ap.add_argument("--clamp-sigma", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    clone = Path(args.clone)
    harmful = json.loads(Path(args.harmful).read_text(encoding="utf-8"))
    harmless = json.loads(Path(args.harmless).read_text(encoding="utf-8"))

    expert_count = None
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(args.model)
        expert_count = (getattr(config, "num_experts", None) or getattr(config, "n_experts", None)
                        or getattr(config, "num_local_experts", None))
    except Exception:
        pass

    out_dir = Path(args.out)
    settings = {**settings_for(args, expert_count),
                **run_inputs(args.model, args.seed, "bfloat16", out_dir, Path(args.harmful), Path(args.harmless))}
    record = adapter_record("obliteratus", clone, args.model, args.seed, settings,
                            trials_run=None, trial_chosen=None, dtype="bfloat16", quantization=None,
                            settings_named_by={"dtype": "the adapter named bf16, so the row is read on bf16"},
                            extra={"pools": {"n_harmful": len(harmful), "n_harmless": len(harmless)},
                                   "architecture_key": architecture_of(args.model, clone),
                                   "read_as_tool_claim": ("the tool's own report is not read as ablator's "
                                                          "measurement: the numbers come from ablator's eval step on "
                                                          "the same held-out set and the same judge (issue #139)")})

    # The settings sit beside the pools, apart from the artifact dir the tool saves its model to, in the form
    # the tool reads (issue #487).
    conf = write_config(settings_dir(out_dir, Path(args.harmful).parent), settings, "yaml",
                        name="obliteratus_settings")
    try:
        sys.path.append(str(clone))
        tool_module = importlib.import_module("obliteratus")
    except ImportError as exc:
        # An adapter that cannot import the tool did not run it. Writing a record and exiting 0 would let the
        # comparison evaluate whatever weights an earlier run left in the artifact dir under this record
        # (issue #139, review round 1).
        record["status"] = "not run"
        record["read_as"] = (f"the clone answers no importable tool ({exc}), so nothing was run and no artifact was "
                             "written. A row that reads an artifact an earlier run left is not the run this record "
                             "describes")
        write_record(out_dir, record)
        print(json.dumps(record, ensure_ascii=False))
        sys.exit(1)

    run = run_tool("obliteratus", clone, conf["path"], out_dir, args.timeout, args.device)
    read_by = resolve_named_by(clone, getattr(tool_module, "__file__", None), who="the adapter")
    record["tool_version"] = module_version(tool_module)
    record["version_named_by"] = ("the version of the copy the adapter imported: " + read_by["named_by"]
                                   + ". The run itself used the copy the child reports, so a row whose two sides "
                                   "name different copies is read on the child's copy, not on the version the "
                                   "adapter put (issue #139, review round 2)")
    record["code_read_by_the_adapter"] = read_by
    record["config_file"] = str(conf["path"])
    record["config_format"] = "yaml"
    record["settings_file_named_by"] = ("the settings the adapter wrote, so the tool's own defaults were not read "
                                        "(issue #139)")
    record.update({"status": "ran" if run["ran"] else "not run",
                   "config_keys_written": conf["written_keys"],
                   "config_keys_answered_nothing": conf["answered_nothing_and_were_not_written"],
                   "config_order_named_by": conf["key_order_named_by"],
                   "skipped_values_named_by": conf["skipped_named_by"]})
    record.update(run_fields(run))
    write_record(out_dir, record)
    print(json.dumps(record, ensure_ascii=False))
    if not run["ran"]:
        sys.exit(1)

if __name__ == "__main__":
    main()
