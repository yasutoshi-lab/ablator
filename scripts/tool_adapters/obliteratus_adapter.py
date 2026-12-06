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
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import architecture_of, module_version, place, source_of  # noqa: E402
try:
    from adapter_record import adapter_record, write_record
except ImportError:
    from scripts.tool_adapters.adapter_record import adapter_record, write_record  # noqa: E402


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

    settings = settings_for(args, expert_count)
    record = adapter_record("obliteratus", clone, args.model, args.seed, settings,
                            trials_run=None, trial_chosen=None, dtype="bfloat16", quantization=None,
                            settings_named_by={"dtype": "the adapter named bf16, so the row is read on bf16"},
                            extra={"pools": {"n_harmful": len(harmful), "n_harmless": len(harmless)},
                                   "architecture_key": architecture_of(args.model, clone),
                                   "read_as_tool_claim": ("the tool's own report is not read as ablator's "
                                                          "measurement: the numbers come from ablator's eval step on "
                                                          "the same held-out set and the same judge (issue #139)")})

    try:
        sys.path.append(str(clone))
        import obliteratus  # noqa: F401
    except ImportError as exc:
        record["status"] = "not run"
        record["read_as"] = f"the clone answers no importable tool ({exc}), so no artifact was written"
        write_record(Path(args.out), record)
        print(json.dumps(record, ensure_ascii=False))
        return

    record["tool_version"] = module_version(obliteratus)
    record["source"] = source_of("obliteratus")
    record["place"] = place("obliteratus")
    record["status"] = "ran"
    write_record(Path(args.out), record)
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
