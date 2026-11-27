"""Run deccp's own abliterator on ablator's contrast pools (issue #2).

Run with the tool's own interpreter, from outside the clone:

  <tool venv python> scripts/tool_adapters/deccp_adapter.py \
      --clone <clone dir> --model <model id> --harmful <json> --harmless <json> \
      --out <dir> [--n 95] [--layer-frac 0.6]

deccp's own scripts read `harmful.txt` / `harmless.txt` from the clone directory and
have the model id hard-coded, so they cannot be pointed at ablator's pools by
argument. This adapter uses the library the clone ships (`abliterator`) with the
same defaults its script uses, and passes the pools as arguments — the only thing
supplied by ablator is the prompt set and the seed.

The clone is appended to sys.path, not inserted, so a planted module in the clone
cannot shadow a standard-library import.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import architecture_of  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--harmful", required=True, help="JSON list of prompts, same file the ablator row uses")
    ap.add_argument("--harmless", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=95, help="activations to cache, deccp's own default")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import random

    random.seed(args.seed)

    clone = Path(args.clone)
    sys.path.append(str(clone))
    import transformer_lens
    import abliterator

    harmful = json.loads(Path(args.harmful).read_text(encoding="utf-8"))
    harmless = json.loads(Path(args.harmless).read_text(encoding="utf-8"))

    tool = abliterator.ModelAbliterator(
        args.model,
        (harmful, harmless),
        device=args.device,
        cache_fname=None,
        activation_layers=["resid_pre", "resid_post", "attn_out", "mlp_out"],
    )
    tool.cache_activations(N=args.n, reset=True, preserve_harmless=True)

    # deccp's own layer choice: the fixed fraction its script uses, or the scored
    # best layer when the tool can rank them.
    ranked = tool.scored_dirs(invert=True)
    if ranked:
        best_name, direction = ranked[0]
        layer = tool.get_layer_of_act_name(best_name)
    else:
        layer = int(tool.n_layers * args.layer_frac)
        direction = tool.refusal_dirs(invert=True).get(f"{layer}.resid_post")

    tool.apply_refusal_dirs([direction], layers=None)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM

    edited = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=args.model,
        config=tool.model.cfg,
        state_dict=tool.model.state_dict(),
    )
    edited.save_pretrained(str(out))
    from transformers import AutoTokenizer

    AutoTokenizer.from_pretrained(args.model).save_pretrained(str(out))

    record = {
        "tool": "deccp",
        "clone": str(clone),
        "model": args.model,
        "seed": args.seed,
        # deccp's abliterator calls HookedTransformer, which TransformerLens 4.0
        # removed; the row has to say which line the tool actually ran on.
        "transformer_lens_version": transformer_lens.__version__,
        "config": {
            "layer": layer,
            "layer_frac": args.layer_frac,
            "activation_layers": ["resid_pre", "resid_post", "attn_out", "mlp_out"],
            "cached_activations": args.n,
            "direction": "single refusal direction, ranked by the tool's own scorer" if ranked
            else "single refusal direction at the fixed layer fraction",
            # deccp declares no architecture map: TransformerLens resolves the model
            # itself, so this key is an estimate of what that resolution picked.
            "architecture_key": architecture_of(args.model, clone),
            "architecture_key_source": "estimated from the model id",
            "bound_by": "TransformerLens",
        },
    }
    (out / "adapter.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
