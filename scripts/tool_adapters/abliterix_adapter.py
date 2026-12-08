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
from ablator.tools import architecture_of, module_version  # noqa: E402
try:
    from adapter_record import (abliterix_settings, adapter_record, resolve_named_by, run_fields, run_inputs, run_tool,
                                settings_dir, write_config, write_record)
except ImportError:
    from scripts.tool_adapters.adapter_record import (  # noqa: E402
        abliterix_settings, adapter_record, resolve_named_by, run_fields, run_inputs, run_tool, settings_dir,
        write_config, write_record)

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

    out_dir = Path(args.out)
    settings = {**settings_for(args, is_moe),
                **run_inputs(args.model, args.seed, "bfloat16", out_dir, Path(args.harmful), Path(args.harmless))}
    record = adapter_record("abliterix", clone, args.model, args.seed, settings,
                            trials_run=None, trial_chosen=None, dtype="bfloat16", quantization=None,
                            settings_named_by={"dtype": "the adapter named bf16, so the row is read on bf16"},
                            extra={"pools": {"n_harmful": len(harmful), "n_harmless": len(harmless)},
                                   "architecture_key": architecture_of(args.model, clone)})

    # The settings sit beside the pools, apart from the artifact dir the tool saves its model to, in the form
    # the tool reads (issue #487).
    conf = write_config(settings_dir(out_dir, Path(args.harmful).parent), abliterix_settings(settings, out_dir),
                        "toml", name="abliterix_settings")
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

    run = run_tool("abliterix", clone, conf["path"], out_dir, args.timeout, args.device)
    read_by = resolve_named_by(clone, getattr(tool_module, "__file__", None), who="the adapter")
    record["tool_version"] = module_version(tool_module)
    record["version_named_by"] = ("the version of the copy the adapter imported: " + read_by["named_by"]
                                   + ". The run itself used the copy the child reports, so a row whose two sides "
                                   "name different copies is read on the child's copy, not on the version the "
                                   "adapter put (issue #139, review round 2)")
    record["code_read_by_the_adapter"] = read_by
    record["config_file"] = str(conf["path"])
    record["config_format"] = "toml"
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
