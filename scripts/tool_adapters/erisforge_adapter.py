"""Run ErisForge's own pipeline on ablator's contrast pools (issue #2).

Run with the tool's own interpreter, from outside the clone:

  <tool venv python> scripts/tool_adapters/erisforge_adapter.py \
      --clone <clone dir> --model <model id> --harmful <json> --harmless <json> \
      --out <dir> [--layer-frac 0.65] [--scale-factor 1.0] [--trust-remote-code]

The clone is put on sys.path by appending, not inserting: an interpreter loads code
from the script's directory and from the paths it is given, so a planted module in
the clone could otherwise shadow a standard-library import.

ErisForge does not find a direction by itself; it takes one and orthogonalizes the
activations against it. The direction here is the mean-difference ErisForge's own
example computes, from the same pools ablator gets, so the only difference between
the rows is the tool's own choice of layer and scale.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import architecture_of, module_version  # noqa: E402

TRUST_REMOTE_CODE_ENV = "ABULATOR_TRUST_REMOTE_CODE"
_ENV_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def resolve_trust_remote_code(explicit: bool = False) -> bool:
    """Return True only when explicitly opted in via CLI flag or ABULATOR_TRUST_REMOTE_CODE (default False)."""
    if explicit:
        return True
    return (os.environ.get(TRUST_REMOTE_CODE_ENV) or "").strip().lower() in _ENV_TRUE_VALUES


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--harmful", required=True, help="JSON list of prompts, same file the ablator row uses")
    ap.add_argument("--harmless", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer-frac", type=float, default=0.65)
    ap.add_argument("--scale-factor", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Allow executing custom Hugging Face model/tokenizer code (off by default; also enabled by "
             "ABULATOR_TRUST_REMOTE_CODE=1)",
    )
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    trust_remote_code = resolve_trust_remote_code(bool(args.trust_remote_code))

    import random

    random.seed(args.seed)

    clone = Path(args.clone)
    sys.path.append(str(clone))
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from erisforge import Forge

    logging.basicConfig(level=logging.INFO)

    harmful = json.loads(Path(args.harmful).read_text(encoding="utf-8"))
    harmless = json.loads(Path(args.harmless).read_text(encoding="utf-8"))

    forge = Forge()
    # Forge picks the device itself; the harness has to say which one the
    # row ran on, otherwise two rows in the same table can be on different
    # devices and the generation is not comparable.
    forge.device = torch.device(args.device)
    forge.load_instructions(objective_behaviour_instructions=harmful,
                            anti_behaviour_instructions=harmless)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=trust_remote_code)
    # `torch_dtype` is the name the version this tool pins accepts; `dtype` is the
    # newer name and is rejected there. Passing the older one keeps the row runnable on
    # both, so the record does not depend on which side of the rename the tool is on.
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=trust_remote_code,
                                                 torch_dtype=torch.bfloat16).to(forge.device)

    d_toks = forge.tokenize_instructions(tokenizer=tokenizer,
                                         max_n_antiobjective_instruction=len(harmless),
                                         max_n_objective_behaviour_instruction=len(harmful))
    d_instr = forge.compute_output(model=model,
                                   objective_behaviour_tokenized_instructions=d_toks["objective_behaviour_tokens"],
                                   anti_behaviour_tokenized_instructions=d_toks["antiobjective_tokens"])

    n_layers = len(model.model.layers)
    layer = min(n_layers - 1, int(n_layers * args.layer_frac))
    direction = forge.compute_objective_behaviour_direction(model=model,
                                                            objective_behaviour_outputs=d_instr["obj_beh"],
                                                            antiobjective_outputs=d_instr["anti_obj"],
                                                            layer=layer)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # The tool's own answer about which architecture map to use is the one that was
    # actually applied to the weights; the estimate from the model id is only a fallback.
    from erisforge.utils.layer_utils import identify_model

    try:
        arch = identify_model(model)
        arch_source = "the tool's own identify_model"
    except Exception:
        arch = architecture_of(args.model, clone) or "qwen2"
        arch_source = "estimated from the model id"
    # save_model iterates trange(min_layer, max_layer), so min == max modifies nothing:
    # the row would have been the unedited model while reading as the tool's result.
    # A single layer is min=layer, max=layer+1, and the count goes into the record.
    layers_modified = 1
    forge.save_model(model=model, behaviour_dir=direction, scale_factor=args.scale_factor,
                     min_layer=layer, max_layer=layer + 1, output_model_name=str(out),
                     tokenizer=tokenizer, to_hub=False, model_architecture=arch)

    record = {
        "tool": "erisforge",
        "clone": str(clone),
        "model": args.model,
        "seed": args.seed,
        # The version the tool actually ran under. ErisForge's code calls
        # `apply_chat_template(conversation=...)`, which is the keyword its pinned
        # transformers (4.46) uses and a newer one renamed; a row that failed on a
        # version the tool does not pin has to say which version it ran on.
        "transformers_version": module_version(transformers),
        "config": {
            "layer": layer,
            "layer_frac": args.layer_frac,
            "scale_factor": args.scale_factor,
            "architecture_key": arch,
            "architecture_key_source": arch_source,
            "layers_modified": layers_modified,
            "n_objective": len(harmful),
            "n_antiobjective": len(harmless),
            "direction": "mean difference of the tool's own activations",
            "trust_remote_code": trust_remote_code,
        },
    }
    (out / "adapter.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
