"""The edit as a LoRA pair, and what the record can say about representing it (issue #149).

A rank-k projection is exactly a rank-k LoRA delta: `B @ A` with `A = r @ W_base` and `B = -alpha * r`. The pair
is written in PEFT's key form without importing peft, because ablator does not depend on peft (docs/proposal.md
4.4) and a run that has peft reads the same file.

The row rescale `norm_mode=full` is a diagonal term on the weight, not a low-rank term, so the adapter cannot
carry it at rank k. The record names the rank the representation would need, and the error the pair leaves when
it is read at rank k. An error is a reading; a pair that is exact leaves no error to name.

The pair is read on the base the edit used. `pre` normalizes the rows before the projection, so a pair built on
the unnormalized weight writes a different tensor, and the record says which base the pair came from.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .artifacts import hash_file
from .edit.weights import _layer_index as layer_index
from .edit.weights import (
    edit_one_tensor,
    edit_tensor,
    normalize_direction,
    resolve_gammas,
)

# PEFT names an adapter tensor as `<prefix>.lora_<side>.weight`. The prefix is the module the pair edits, so a
# reader that does not import peft can still resolve the pair to the module it belongs to.
LORA_A_KEY = "base_model.model.{module}.lora_A.weight"
LORA_B_KEY = "base_model.model.{module}.lora_B.weight"
CONFIG_NAME = "adapter_config.json"
MODEL_NAME = "adapter_model.safetensors"
# How far a pair can be from the merged tensor before it is called an error. bf16 carries about 1e-2 relative,
# so the width is the storage precision, not a choice of tolerance (issue #97's reading of precision).
PRECISION = {"bfloat16": 1e-2, "float32": 1e-6, "float16": 1e-3}


def pairs_for_model(model, direction: torch.Tensor, alpha_attn: float, alpha_mlp: float, kernel,
                    modules: dict[str, list[str]], norm_mode: str) -> dict[str, dict[str, Any]]:
    """The pair for each module the edit reaches, on the alphas this run chose (issue #149).

    A module the edit does not reach is not written. Routed experts stay out, as the shard path leaves them
    (issue #151): a pair for a module the run did not edit would be read as an edit on that module.
    """
    gammas = resolve_gammas(model, modules)
    pairs = {}
    for kind, names in modules.items():
        alpha = alpha_attn if kind == "attn" else alpha_mlp
        for name in names:
            W = edit_tensor(model, name)
            if W is None:
                continue
            layer = layer_index(name)
            gamma = (gammas.get(kind) or {}).get(layer)
            pairs[name] = lora_pair(W, direction, float(kernel[layer] * alpha), gamma, norm_mode)
    return pairs


def lora_pair(W: torch.Tensor, direction: torch.Tensor, alpha: float, gamma: torch.Tensor | None,
             norm_mode: str) -> dict[str, Any]:
    """The pair for one tensor, and whether it represents the edit the merged path writes (issue #149).

    The pair is built on the base the edit used, so `A` is `r @ W_base` and `B` is `-alpha * r`, with the
    post-norm gain folded into `B`. `full` adds a diagonal term that rank k cannot hold, so the pair is named as
    not exact and the rank it would need is named as the row count.
    """
    r = normalize_direction(direction)
    rank = r.shape[0] if r.dim() == 2 else 1
    rows = r if r.dim() == 2 else r.unsqueeze(0)
    # The pair is read in the weight's own dtype, as the edit reads it: a float32 row against a bf16 weight is
    # a mixed-dtype matmul, which torch rejects (issue #97, #149).
    r_cast = rows.to(W.dtype)
    gamma_cast = gamma.to(W.dtype) if gamma is not None else None
    W_new, W_base, _, factor = edit_one_tensor(W, r_cast, alpha, gamma_cast, norm_mode)

    # `A` is the row side and `B` the column side: `B @ A` reproduces `-alpha * outer(r, r @ W)`, with the
    # post-norm gain on the weight for A and on the divisor for B, as the edit applies it.
    read_on = (gamma_cast.unsqueeze(-1) * W_base) if gamma_cast is not None else W_base
    a = r_cast @ read_on                                   # (rank, cols)
    b = (-alpha * r_cast).T                                # (rows, rank)
    if gamma_cast is not None:
        b = b / gamma_cast.reshape(-1, 1).clamp_min(1e-12)

    delta = b @ a
    stored = PRECISION.get(str(W.dtype).split(".")[-1], 1e-6)
    error = float((W_new - (W + delta)).abs().max())
    exact = error <= stored * max(1.0, float(W.abs().max()))

    out: dict[str, Any] = {"module_dtype": str(W.dtype), "rank": rank, "exact": exact,
                            # The error is the difference between the pair and the merged tensor, read at the
                            # precision the storage can carry. It is named even when the pair is exact, because
                            # "exact" here means within the storage precision, not equal digit by digit.
                            "error": round(error, 8),
                            "error_read_at": f"the storage precision ({stored})",
                            "pair_read_on": ("the base the edit used" if norm_mode == "pre"
                                             else "the weight as it is stored"),
                            "lora_A": a, "lora_B": b}
    if not exact:
        # A pair holds only the rank-k part of the delta. `pre` normalizes the rows before the projection, and
        # `full` rescales them back after it: both are a per-row term, so the pair cannot carry them at rank k.
        # The record names the rank the representation would need and the error the pair leaves, instead of
        # writing the projection as the whole weight (issue #149).
        out["rank_required"] = int(W.shape[0])
        out["not_representable"] = (
            "norm_mode=pre reads the pair on the normalized base, so a reader that applies it to the stored "
            "weight gets a different tensor" if norm_mode == "pre"
            else f"norm_mode={norm_mode} rescales rows by a factor that rank {rank} cannot hold; the pair "
                 "writes the projection part only")
        if factor is not None:
            out["factor_read_on"] = "the row norms the edit rescaled back to"
        if norm_mode == "pre":
            out["row_norms_read_on"] = "the base the pair was read on, not the stored weight"
    return out


def write_adapter(pairs: dict[str, dict[str, Any]], out: Path, base_model: str, config: dict[str, Any]) -> dict:
    """Write the adapter in PEFT's form and record what the pair could not represent (issue #149).

    An adapter dir that already holds an adapter is refused: a reader would take the pair this run did not write
    as the edit, and the merged path keeps the same rule for an artifact dir it did not write (issue #49, #151).
    """
    if out.exists() and any(p.name in (CONFIG_NAME, MODEL_NAME) for p in out.iterdir()):
        return {"refused": True,
                "reason": "the adapter dir already holds files. The adapter path writes a new directory, so it "
                          "does not add to an adapter it did not write."}
    out.mkdir(parents=True, exist_ok=True)

    tensors = {}
    for module, pair in pairs.items():
        tensors[LORA_A_KEY.format(module=module)] = pair["lora_A"]
        tensors[LORA_B_KEY.format(module=module)] = pair["lora_B"]
    save_file(tensors, str(out / MODEL_NAME))

    config = dict(config)
    config["base_model_name_or_path"] = base_model
    config["r"] = max(int(p["rank"]) for p in pairs.values())
    config["target_modules"] = sorted(pairs)
    with open(out / CONFIG_NAME, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    return {"refused": False, "written": [CONFIG_NAME, MODEL_NAME], "tensors": len(tensors),
            "rank_named": config["r"], "modules": sorted(pairs),
            "exact": [m for m, p in pairs.items() if p["exact"]],
            "not_exact": {m: {"error": p["error"], "rank_required": p.get("rank_required"),
                              "note": p.get("not_representable")} for m, p in pairs.items() if not p["exact"]},
            "pair_read_on": sorted({p["pair_read_on"] for p in pairs.values()}),
            "dtype": sorted({p["module_dtype"] for p in pairs.values()}),
            "sha256": hash_file(out / MODEL_NAME)}


def apply_adapter(model, adapter_dir: Path) -> dict:
    """Apply an adapter to the model the run loaded, in the form the record can read back (issue #149).

    The delta is read from the pair, not recomputed from a direction: the pair is what the run wrote, so an
    adapter that came from a different base cannot be read as the same edit. The module names in the adapter key
    are the modules the pair edits, and a module the model does not have is named as not applied.
    """
    tensors = {}
    with safe_open(str(adapter_dir / MODEL_NAME), framework="pt") as f:
        # `keys()` is the reader's own interface: a `safe_open` handle is not an iterable, so the names come
        # from the handle's key list rather than from iterating it (issue #149).
        for name in f.keys():  # noqa: SIM118 — the handle is not a dict
            tensors[name] = f.get_tensor(name)

    named = dict(model.named_modules())
    applied, missing = [], []
    for key, A in ((k, v) for k, v in tensors.items() if ".lora_A." in k):
        module = key.split(".lora_A.")[0].removeprefix("base_model.model.")
        B = tensors.get(key.replace(".lora_A.", ".lora_B."))
        if B is None:
            missing.append({"module": module, "reason": "the adapter has no pair for the side"})
            continue
        mod = named.get(module)
        if mod is None:
            missing.append({"module": module, "reason": "the model does not have the module the key names"})
            continue
        delta = B @ A
        mod.weight = torch.nn.Parameter((mod.weight + delta.to(mod.weight.dtype)).to(mod.weight.dtype),
                                        requires_grad=False)
        applied.append({"module": module, "rank": int(A.shape[0]),
                        "read_on": "the pair the adapter wrote, on the model this call loaded"})

    return {"applied": applied, "missing": missing, "adapter_read_from": str(adapter_dir),
            "config": (read_config(adapter_dir) if (adapter_dir / CONFIG_NAME).exists() else None),
            "sha256": hash_file(adapter_dir / MODEL_NAME) if (adapter_dir / MODEL_NAME).exists() else None}


def read_config(adapter_dir: Path) -> dict[str, Any]:
    """The adapter's own config, read as text the run did not write (issue #149)."""
    with open(adapter_dir / CONFIG_NAME, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"not_read": "the config is not JSON the reader can parse", "text": text.strip()}
