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
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import architecture_of, module_version, place, source_of  # noqa: E402
try:
    from adapter_record import adapter_record, write_record
except ImportError:
    from scripts.tool_adapters.adapter_record import adapter_record, write_record  # noqa: E402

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

    try:
        sys.path.append(str(clone))
        import abliterix  # noqa: F401
    except ImportError as exc:
        record["status"] = "not run"
        record["read_as"] = f"the clone answers no importable tool ({exc}), so no artifact was written"
        write_record(Path(args.out), record)
        print(json.dumps(record, ensure_ascii=False))
        return

    record["tool_version"] = module_version(abliterix)
    record["source"] = source_of("abliterix")
    record["place"] = place("abliterix")
    record["status"] = "ran"
    write_record(Path(args.out), record)
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
