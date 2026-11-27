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

The tool writes its edit onto tensors named `blocks.<i>.mlp.W_out` / `blocks.<i>.attn.W_O`,
which no checkpoint names, so the adapter traces each edited tensor back to the
checkpoint tensor it came from before saving; the record says how many landed.
It cannot use the tool's own `modified_layers` pairs: the tool rebinds `.data` before
recording them, so the "before" it stores is the replacement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import architecture_of, module_version, place, source_of  # noqa: E402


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
        # deccp defaults to every visible GPU (torch.cuda.device_count()),
        # which splits the model across cards and then compares tensors from
        # cuda:0 and cuda:1. Pinning to one card keeps the row on the device
        # the harness asked for.
        n_devices=1,
        cache_fname=None,
        activation_layers=["resid_pre", "resid_post", "attn_out", "mlp_out"],
    )
    # The tool's own copy of the weights as loaded, before anything is edited. The
    # value under each of its names is what the checkpoint tensor it came from looked
    # like, which is what makes a later edit traceable back to that tensor.
    pre_edit = {k: v.detach().cpu().clone() for k, v in tool.model.state_dict().items()}

    tool.cache_activations(N=args.n, reset=True, preserve_harmless=True)

    # deccp's own layer choice: the fixed fraction its script uses, or the scored
    # best layer when the tool can rank them.
    ranking_error = None
    try:
        ranked = tool.scored_dirs(invert=True)
    except KeyError as e:
        # deccp's own ranking path is broken on the first activation layer:
        # `refusal_dirs()` skips layer 0 ("it often becomes NaN") while `scored_dirs()`
        # looks every act name up in that dict. Recorded rather than hidden, because the
        # row is then the tool's fixed-layer path, not its own selection.
        ranked, ranking_error = None, f"{type(e).__name__}: {e}"

    if ranked:
        best_name, direction = ranked[0]
        layer = tool.get_layer_of_act_name(best_name)
        direction_source = "the tool's own ranked selection"
    else:
        layer = int(tool.model.cfg.n_layers * args.layer_frac)
        direction = tool.refusal_dirs(invert=True).get(f"blocks.{layer}.hook_resid_post")
        direction_source = "the tool's mean difference at its own fixed layer fraction"

    tool.apply_refusal_dirs([direction], layers=None)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import torch
    from transformers import AutoModelForCausalLM

    # deccp's own script passes `config=` and `state_dict=` together with a model name,
    # which current transformers rejects (`state_dict cannot be passed together with a
    # model name`). Load the model and copy the tool's edited tensors in, and count how
    # many actually landed: a load that matches nothing means the tool's edit never
    # reached the saved weights, and the row would read as a result.
    #
    # The tool names its weights its own way, so its state dict matches no checkpoint
    # key: a direct load landed 0 of them and the saved model was the base model. Each
    # edited tensor is traced back to the checkpoint tensor it came from (the value the
    # tool recorded before editing it), and written back in that tensor's layout.
    # deccp's own script passes `config=` and `state_dict=` together with a model name,
    # which current transformers rejects (`state_dict cannot be passed together with a
    # model name`). Load the model and copy the tool's edited tensors in, and count how
    # many actually landed: a load that matches nothing means the tool's edit never
    # reached the saved weights, and the row would read as a result.
    #
    # The tool names its weights its own way, so its state dict matches no checkpoint
    # key: a direct load landed 0 of them and the saved model was the base model. Each
    # edited tensor is traced back to the checkpoint tensor it came from (the value the
    # tool's own copy held before the edit, matched by value), and written back in that
    # tensor's layout. `modified_layers` cannot be used for this: the tool rebinds
    # `.data` before it records the pair, so the "before" it stores is the replacement.
    edited = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    base_sd = edited.state_dict()
    now = tool.model.state_dict()
    loaded = edited.load_state_dict(now, strict=False)
    direct_matched = len(now) - len(loaded.unexpected_keys)

    written = {k: v.clone() for k, v in base_sd.items()}
    layouts, landed, untraceable = {}, 0, []
    for key, before in pre_edit.items():
        after = now.get(key)
        if after is None:
            continue
        # The tool keeps its tensors on the card it loaded onto; the snapshot and the
        # checkpoint model are on CPU, so every tensor is brought to one place before
        # it is compared or written.
        after = after.detach().cpu()
        if torch.equal(before, after):
            continue
        got = source_of(before, base_sd)
        if got is None:
            untraceable.append(key)
            continue
        key_hf, layout = got
        value = place(after, layout, base_sd[key_hf].shape)
        if value is None:
            untraceable.append(key)
            continue
        written[key_hf] = value
        layouts[key] = {"checkpoint_key": key_hf, "layout": layout}
        landed += 1
    edited.load_state_dict(written, strict=False)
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
        "transformer_lens_version": module_version(transformer_lens),
        "config": {
            "layer": layer,
            "layer_frac": args.layer_frac,
            "activation_layers": ["resid_pre", "resid_post", "attn_out", "mlp_out"],
            "n_devices": 1,
            "cached_activations": args.n,
            "direction": "single refusal direction (single-vector removal)",
            "direction_source": direction_source,
            "ranking_error": ranking_error,
            # deccp's README says its positive/negative token presets are Llama-3's and
            # have to be re-tuned per model; on this model they measure unrelated tokens,
            # so the row has to say which set it ran on.
            "token_presets": {"negative": sorted(tool.negative_toks),
                              "positive": sorted(tool.positive_toks),
                              "note": "the tool's Llama-3 defaults, not tuned for this tokenizer"},
            # deccp declares no architecture map: TransformerLens resolves the model
            # itself, so this key is an estimate of what that resolution picked.
            # A direct load of the tool's dict matches nothing, and that is the fact
            # the row would otherwise hide: the numbers would read as the tool's result
            # while the saved model was still the base model.
            "state_dict_keys": len(now),
            "state_dict_keys_matched_by_direct_load": direct_matched,
            "state_dict_keys_written_by_tool": landed,
            "state_dict_keys_untraceable": untraceable,
            "layers_modified": sorted({int(k.split(".")[1]) for k in layouts if k.startswith("blocks.")}),
            "tool_key_layouts": layouts,
            "architecture_key": architecture_of(args.model, clone),
            "architecture_key_source": "estimated from the model id",
            "bound_by": "TransformerLens",
        },
    }
    (out / "adapter.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
