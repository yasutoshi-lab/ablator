"""A weight delta's top directions read as vocabulary, the weight lens (issue #99).

Four sides, one reading: the same base tensor, the same final norm and the same unembedding, with the delta our
own edit writes, the delta a reference model (huihui) carries, the delta of the control issue #71 put beside it,
and a norm-matched random direction. A token the control shows as well is written as what the reading cannot
distinguish, and the record does not say the edit took refusal out: a fine-tuned model shows refusal tokens on
its own, so the tokens here are not evidence of removal (issue #71, #99).

Nothing in a weight set says which layers it edited, so the delta is read key by key. The connection from a
middle layer to the unembedding is not the model's output path, so the record names the layer it read and calls
the ranks this reading's order rather than the model's distribution over answers. Data paths are arguments;
nothing is executed from inside them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.extract import lens
from ablator.extract.controls import norm_matched_random
from ablator.edit.weights import norm_gain

LAYER_RE = re.compile(r"layers\.(\d+)\.")
UNEMBEDDING_KEYS = ("lm_head.weight", "model.embed_tokens.weight")
FINAL_NORM_KEYS = ("model.norm.weight", "lm_head.norm.weight")


def resolve_snapshot(path: Path) -> Path:
    """The snapshot the run reads, resolved from the cache's revision reference (issue #71)."""
    p = Path(path)
    if (p / "model.safetensors.index.json").exists() or any(p.glob("*.safetensors")):
        return p
    ref = p / "refs" / "main"
    if ref.exists():
        snaps = sorted((p / "snapshots").iterdir())
        named = [s for s in snaps if s.name == ref.read_text(encoding="utf-8").strip()]
        if len(named) == 1:
            return named[0]
        raise SystemExit(f"{p}: refs/main does not name one of the cached snapshots ({snaps})")
    snaps = sorted((p / "snapshots").iterdir())
    if len(snaps) != 1:
        raise SystemExit(f"{p}: {len(snaps)} cached snapshots and no revision reference to choose between them")
    return snaps[0]


def weight_map(d: Path) -> dict[str, str]:
    """The file each key lives in, built from the index or from the single file (issue #71)."""
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
    files = sorted(p.name for p in d.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{d}: no safetensors file to read")
    chosen = "model.safetensors" if "model.safetensors" in files else (files[0] if len(files) == 1 else None)
    if chosen is None:
        raise SystemExit(f"{d}: no index and more than one safetensors file ({files}); the model file cannot be "
                         "chosen from the name alone")
    with safe_open(d / chosen, framework="pt") as f:
        return {key: chosen for key in f.keys()}  # noqa: SIM118


def read_key(d: Path, key: str) -> torch.Tensor | None:
    """One tensor from a checkpoint, or None when the checkpoint does not name it (issue #99).

    A key that is not in the weight map is not read as a zero tensor: a reference model that did not change this
    tensor is named as unchanged, and a key the run cannot find is named as missing.
    """
    map_ = weight_map(d)
    if key not in map_:
        return None
    with safe_open(d / map_[key], framework="pt") as f:
        return f.get_tensor(key)


def read_basis(path: str) -> torch.Tensor:
    """The directions the run recorded, read as the artifact stores them (issue #71, #99).

    A direction file can be a safetensors artifact or a plain tensor the run wrote. The record names the basis the
    edit used, so the delta the lens reads is the delta the removal wrote, not a copy the record guessed.
    """
    p = Path(path)
    if p.suffix == ".safetensors":
        return load_file(p)["direction"]
    return torch.load(p, map_location="cpu", weights_only=True)


def resolve_edit_gain(d: Path, key: str | None) -> str | None:
    """The norm weight the edit applied, checked against the checkpoint the run named (issue #99, PR #109 review
    round 3).

    A gain the run asked for has to be there. Reading an uncorrected delta while the record claims the named norm
    was applied would report a different edit than the one the run applied, so a missing key stops the run instead
    of becoming a silent `none`.
    """
    if key in (None, "none"):
        return None
    if key not in weight_map(d):
        raise SystemExit(f"{d}: the run asked for the edit gain {key}, which the checkpoint does not name, so "
                         "the delta cannot be read as the edit that used that gain")
    return key


def named_key(args) -> tuple[str, int]:
    """The tensor the run reads, and the layer its name carries (issue #99).

    The record names the layer the key says, so a delta read at layer 38 cannot be reported as the model's output.
    """
    match = LAYER_RE.search(args.key)
    if match is None:
        raise SystemExit(f"{args.key}: the key names no layer, so the record cannot say which layer the delta was "
                         "read at")
    return args.key, int(match.group(1))


def gain_key(d: Path, args, layer: int) -> str | None:
    """Which norm weight the reading applies, named so the record can say what it went through (issue #99, #66)."""
    if args.layer_gain:
        return f"model.layers.{layer}.post_feedforward_layernorm.weight"
    for key in FINAL_NORM_KEYS:
        if key in weight_map(d):
            return key
    return None


def model_type_of(d: Path) -> str | None:
    """The model type the checkpoint's config names, so a stored norm weight is read as the gain the forward applies
    (issue #243: Gemma's norms multiply by `1 + weight`)."""
    try:
        return json.loads((Path(d) / "config.json").read_text()).get("model_type")
    except (OSError, ValueError):
        return None


def read_gain(d: Path, key: str | None) -> torch.Tensor | None:
    """A norm weight read as the gain its forward applies (issue #243)."""
    weight = read_key(d, key) if key else None
    return norm_gain(weight, model_type_of(d)) if weight is not None else None


def build_record(args) -> dict:
    base_dir = resolve_snapshot(args.base)
    key, layer = named_key(args)
    base_t = read_key(base_dir, key)
    if base_t is None:
        raise SystemExit(f"{base_dir}: the checkpoint does not name {key}, so the delta cannot be read")
    unembedding_key = next((k for k in UNEMBEDDING_KEYS if k in weight_map(base_dir)), None)
    unembedding = read_key(base_dir, unembedding_key) if unembedding_key else None
    if unembedding is None:
        raise SystemExit(f"{base_dir}: no unembedding key to read, so the lens has nothing to pass the "
                         "direction through")
    hidden = int(unembedding.shape[1])
    norm_key = gain_key(base_dir, args, layer)
    gains = read_gain(base_dir, norm_key)
    if args.tokenizer is None:
        raise SystemExit("the run needs --tokenizer, so the record can name the vocabulary entries it ranked")
    vocab = lens.read_vocab(args.tokenizer)

    sides: dict[str, dict] = {}
    deltas: dict[str, torch.Tensor] = {}
    artifacts = {"own": str(args.base), "reference": args.reference, "control": args.control}
    causes: dict[str, str] = {}
    for name in ("own", "reference", "control"):
        path = artifacts[name]
        if path is None:
            continue
        other = base_t if name == "own" else read_key(resolve_snapshot(path), key)
        if other is None:
            causes[name] = f"{path} does not name {key}, so the record has no delta to read there"
            deltas[name] = None
            continue
        if name == "own":
            if args.basis is None:
                raise SystemExit("the record needs --basis to name the directions its own edit used")
            gain_key_name = resolve_edit_gain(base_dir, args.edit_gain)
            edit_gain = read_gain(base_dir, gain_key_name)
            delta = lens.removal_delta(base_t, read_basis(args.basis), args.alpha, hidden, edit_gains=edit_gain,
                                       norm_mode=args.norm_mode, name=key)
            if delta is None:
                causes[name] = (f"{key} carries no residual axis, or both its axes are the hidden size and its name "
                                "says neither, so the edit's delta cannot be oriented on it")
        else:
            delta = lens.delta_between(base_t, other)
            if delta is None:
                causes[name] = (f"{path} names {key} with shape {list(other.shape)}, not {list(base_t.shape)}, "
                                "so the two are not the same tensor to read a delta from")
        deltas[name] = delta

    for name, delta in deltas.items():
        entry = lens.lens_side(name, key, layer, delta, hidden, unembedding, vocab, args.num_layers, gains=gains,
                               k=args.top_k, artifact=str(artifacts[name]), already_oriented=name == "own")
        if delta is None:
            entry["status"] = lens.STATUS_UNREADABLE
            entry["reason"] = causes[name]
        sides[name] = entry

    if sides.get("own") and sides["own"].get("directions"):
        top = sides["own"]["directions"][0]
        direction = torch.tensor(top["direction"], dtype=torch.float64)
        matched = norm_matched_random(direction, seed=args.seed)
        sides["random"] = lens.lens_side("random", key, layer, matched, hidden, unembedding, vocab,
                                         args.num_layers, gains=gains, k=args.top_k,
                                         artifact="the norm the direction the own side reads carries")

    record = {"model": args.model, "key": key, "layer": layer, "num_layers": args.num_layers,
             "norm_mode": args.norm_mode,
             "edit_gain_key": resolve_edit_gain(base_dir, args.edit_gain),
             "edit_gain": "the norm the edit corrected at" if args.edit_gain not in (None, "none")
             else "no gain: the edit applied no post-norm correction on this model",
             "top_k": args.top_k, "hidden": hidden, "unembedding_key": unembedding_key,
             "final_norm_key": norm_key, "tokenizer": args.tokenizer,
             "reading": "the same base tensor, the same final norm and the same unembedding for every side",
             "sides": sides}
    control = sides.get("control")
    if control and control.get("directions"):
        record["compared"] = {name: lens.indistinguishable(side, control, k=args.top_k)
                              for name, side in sides.items() if name != "control" and side.get("directions")}
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Read a weight delta's top directions as vocabulary (issue #99).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base", required=True, help="the checkpoint the delta is read against")
    parser.add_argument("--reference", default=None, help="the reference model's snapshot (issue #43, #99)")
    parser.add_argument("--control", default=None, help="the control issue #71 read on the same base")
    parser.add_argument("--basis", default=None, help="the direction file the run recorded, so the record can name "
                       "the directions its own edit used (issue #71)")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--key", required=True, help="the tensor the run reads, e.g. "
                       "model.layers.38.mlp.down_proj.weight")
    parser.add_argument("--top-k", type=int, default=lens.TOP_K)
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--tokenizer", default=None, help="the tokenizer directory carrying vocab.json")
    parser.add_argument("--layer-gain", action="store_true", default=False,
                        help="apply the post_feedforward_layernorm of the layer the delta was read at instead of "
                             "the final norm, so a middle layer is read through the norm the model applies there "
                             "(issue #66, #99)")
    parser.add_argument("--edit-gain", default="none",
                        help="the norm weight the edit applied for this sublayer, e.g. "
                             "model.layers.38.mlp.post_feedforward_layernorm.weight. The edit's gain is not the "
                             "norm the lens reads tokens through: a pre-norm model applies no correction to the "
                             "edit, so `none` reads the delta the edit wrote (issue #99, PR #109 review round 2)")
    parser.add_argument("--norm-mode", choices=("none", "pre", "full"), default="none",
                        help="the normalization the edit applied, so the record reads the delta the edit wrote "
                             "instead of a plain projection of the basis span (issue #99, PR #109 review round 1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    record = build_record(args)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
