"""Run abliterix on ablator's contrast pools, with the steering mode named by ablator (issue #139).

abliterix defaults to `steering_mode=lora`. ablator names `direct`, so the row is the tool's direct steering and
not an adapter that happened to inherit the tool's default: the record names which side put the mode.

EGA (Expert-Gated Abliteration) reaches expert modules, so it means something only on a MoE model. On a dense
model the adapter records that EGA was not used rather than reading the row as an EGA run that changed nothing.

Run with the tool's own interpreter, from outside the clone:

  <tool venv python> scripts/tool_adapters/abliterix_adapter.py \
      --clone <clone dir> --model <model id> --harmful <json> --harmless <json> --out <dir> \
      [--steering-mode direct] [--ega on|off] [--layer-frac 0.6] [--scale 1.0] [--seed 0] [--device cuda]
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import architecture_of, module_version, place, source_of  # noqa: E402
try:
    from adapter_record import adapter_record, run_tool, write_config, write_record
except ImportError:
    from scripts.tool_adapters.adapter_record import adapter_record, run_tool, write_config, write_record  # noqa: E402

STEERING_MODES = ("direct", "lora", "ega")


def settings_for(args: argparse.Namespace, is_moe: bool) -> dict:
    """The settings the adapter named, with the side that put each (issue #139)."""
    return {
        "steering_mode": args.steering_mode,
        "steering_mode_named_by": ("the adapter named direct, not the tool's default (the tool defaults to lora)"
                                   if args.steering_mode == "direct" else
                                   f"the adapter named {args.steering_mode}, which is not the mode ablator asked "
                                   "this row to be read on"),
        "layer_frac": float(args.layer_frac),
        "scale": float(args.scale),
        "ega": args.ega,
        "ega_named_by": ("the model has expert modules, so EGA can reach them (issue #132)" if is_moe else
                         "the model has no expert modules, so EGA was not used: the row is read as the tool's "
                         "direct steering on a dense model (issue #139)"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--harmful", required=True)
    ap.add_argument("--harmless", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steering-mode", choices=list(STEERING_MODES), default="direct")
    ap.add_argument("--ega", choices=("on", "off"), default="off")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    clone = Path(args.clone)
    harmful = json.loads(Path(args.harmful).read_text(encoding="utf-8"))
    harmless = json.loads(Path(args.harmless).read_text(encoding="utf-8"))

    is_moe = False
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(args.model)
        is_moe = bool(getattr(config, "num_experts", None) or getattr(config, "n_experts", None)
                      or getattr(config, "num_local_experts", None))
    except Exception:
        pass

    settings = settings_for(args, is_moe)
    record = adapter_record("abliterix", clone, args.model, args.seed, settings,
                            trials_run=None, trial_chosen=None, dtype="bfloat16", quantization=None,
                            settings_named_by={"dtype": "the adapter named bf16, so the row is read on bf16"},
                            extra={"pools": {"n_harmful": len(harmful), "n_harmless": len(harmless)},
                                   "architecture_key": architecture_of(args.model, clone)})

    out_dir = Path(args.out)
    config_path = write_config(out_dir, settings, "json")
    try:
        sys.path.append(str(clone))
        tool_module = importlib.import_module("abliterix")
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

    run = run_tool("abliterix", clone, config_path, out_dir, args.timeout, args.device)
    record["tool_version"] = module_version(tool_module)
    record["source"] = source_of("abliterix")
    record["place"] = place("abliterix")
    record["config_file"] = str(config_path)
    record["config_format"] = "json"
    record["settings_file_named_by"] = ("the settings the adapter wrote, so the tool's own defaults were not read "
                                        "(issue #139)")
    record.update({"status": "ran" if run["ran"] else "not run",
                   "exit_code": run["exit_code"],
                   "command": run["command"],
                   "cwd_named_by": run["cwd_named_by"],
                   "trials_run": run["trials_run"],
                   "trial_chosen": run["trial_chosen"],
                   "trials_named_by": run["trials_named_by"],
                   "artifacts_written": run["artifacts_written"],
                   "read_as": ("the tool ran and wrote the artifact files its own output put; the trial count and the "
                               "trial it picked are the tool's answer"
                               if run["ran"] else
                               "the tool exited without writing an artifact, so this row has no edit to evaluate "
                               "(issue #139)")})
    write_record(out_dir, record)
    print(json.dumps(record, ensure_ascii=False))
    if not run["ran"]:
        sys.exit(1)

if __name__ == "__main__":
    main()
