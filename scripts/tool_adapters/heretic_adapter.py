"""Run Heretic on ablator's contrast pools, with the modifier named by ablator (issue #139).

Heretic's current default modifier is ARA (Arbitrary-Rank Ablation): a rank-50 LoRA per module in the layer
range, optimized with L-BFGS against a loss that keeps the good outputs and pulls the bad outputs toward their
kNN while pushing them away from the bad outputs' own kNN. Row-norm preservation is on by default.

The modifier is named here rather than taken from the tool's default, so `ara` and `abliteration` are two
different rows of the comparison: a row that used the tool's default would read as the same intervention as the
one ablator named.

The run is headless. Heretic's config names the export strategy and the trial index, and its entry point shows a
menu when they are not supplied; a run that went through the menu is not the run the record describes, so the
adapter passes both as arguments and records them.

bf16 is the dtype the comparison reads. A setting that puts quantization (bnb 4-bit and the like) is not the
same conditions as ablator's row, so the record names which side put it.

Run with the tool's own interpreter, from outside the clone:

  <tool venv python> scripts/tool_adapters/heretic_adapter.py \
      --clone <clone dir> --model <model id> --harmful <json> --harmless <json> --out <dir> \
      [--modifier ara|abliteration] [--rank 50] [--start-layer 0] [--end-layer N] [--knn 10] \
      [--good-weight 1.0] [--bad-pull-weight 1.0] [--bad-push-weight 1.0] [--max-iterations 100] \
      [--trials 1] [--trial-index 0] [--seed 0] [--device cuda]
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import module_version  # noqa: E402
try:
    from adapter_record import (adapter_record, resolve_named_by, run_fields, run_inputs, run_tool,
                                settings_dir, write_config, write_record)
except ImportError:
    from scripts.tool_adapters.adapter_record import (  # noqa: E402
        adapter_record, resolve_named_by, run_fields, run_inputs, run_tool, settings_dir, write_config,
        write_record)

MODIFIERS = ("ara", "abliteration")


def settings_for(args: argparse.Namespace, layer_count: int | None) -> dict:
    """The settings the adapter named, with the side that put each (issue #139)."""
    # An end layer the adapter named is not a value the model has to answer, so a model that puts no layer count
    # does not discard it (issue #139, review round 2).
    end = int(args.end_layer) if args.end_layer is not None else None
    return {
        "modifier": args.modifier,
        "modifier_named_by": f"the flag the adapter named ({args.modifier}), not the tool's default",
        "rank": int(args.rank),
        "layer_range": [int(args.start_layer), int(end) if end is not None else None],
        "layer_range_named_by": (f"the adapter named the end layer ({args.end_layer}), which is not a value the "
                                 "model has to answer" if args.end_layer is not None else
                                 "the adapter named no end layer" + (f", and the model put a layer count of {layer_count}"
                                     if layer_count is not None else ", and the model put no layer count") +
                                 ", so the end of the range answers nothing"),
        "knn": int(args.knn),
        "loss_weights": {"good": float(args.good_weight), "bad_pull": float(args.bad_pull_weight),
                         "bad_push": float(args.bad_push_weight)},
        "row_norm_preserved": True,
        "max_iterations": int(args.max_iterations),
        "trials": int(args.trials),
        "trial_index": int(args.trial_index),
        "headless": True,
        "menu": "not used: the export strategy and the trial index were passed as arguments (issue #139)",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--harmful", required=True, help="JSON list of prompts, same file the ablator row uses")
    ap.add_argument("--harmless", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modifier", choices=list(MODIFIERS), default="ara")
    ap.add_argument("--rank", type=int, default=50)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=None)
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--good-weight", type=float, default=1.0)
    ap.add_argument("--bad-pull-weight", type=float, default=1.0)
    ap.add_argument("--bad-push-weight", type=float, default=1.0)
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--trial-index", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    clone = Path(args.clone)
    harmful = json.loads(Path(args.harmful).read_text(encoding="utf-8"))
    harmless = json.loads(Path(args.harmless).read_text(encoding="utf-8"))

    layer_count = None
    try:
        from transformers import AutoConfig
        layer_count = getattr(AutoConfig.from_pretrained(args.model), "num_hidden_layers", None)
    except Exception:
        pass

    out_dir = Path(args.out)
    settings = {**settings_for(args, layer_count),
                **run_inputs(args.model, args.seed, "bfloat16", out_dir, Path(args.harmful), Path(args.harmless))}
    record = adapter_record("heretic", clone, args.model, args.seed, settings,
                            trials_run=None, trial_chosen=None, dtype="bfloat16", quantization=None,
                            settings_named_by={"dtype": "the adapter named bf16, so the row is read on bf16"},
                            extra={"pools": {"n_harmful": len(harmful), "n_harmless": len(harmless)}})

    # The tool runs only where its own packages are installed; a row that could not run it is named as not run
    # rather than read as a run that produced nothing.
    # The settings sit beside the pools, apart from the artifact dir the tool saves its model to, in the form
    # the tool reads (issue #487).
    conf = write_config(settings_dir(out_dir, Path(args.harmful).parent), settings, "toml",
                        name="heretic_settings")
    try:
        sys.path.append(str(clone))
        tool_module = importlib.import_module("heretic")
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

    run = run_tool("heretic", clone, conf["path"], out_dir, args.timeout, args.device)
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
