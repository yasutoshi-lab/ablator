"""The edit as a LoRA pair, and what the record can say about representing it (issue #149).

A rank-k projection is exactly a rank-k LoRA delta: `B @ A` with `A = r @ W_base` and `B = -alpha * r`. The pair
is written in PEFT's key form without importing peft, because ablator does not depend on peft (docs/pipeline.md
4.4) and a run that has peft reads the same file.

The row rescale `norm_mode=full` and the row normalization `norm_mode=pre` are terms on each row, not low-rank
terms, so the pair cannot carry them at rank k. The record names the rank the representation would need, and the
error the pair leaves when it is read at rank k. An error is a reading; a pair that is exact within the storage
precision leaves no error to name.

PEFT scales a pair by `lora_alpha / r`. The pair here already carries the edit strength, so `lora_alpha` is
written as the rank and the scaling is one. A config that left `lora_alpha` out would default to 8 and apply a
different edit from the one this run measured.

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
from .edit.weights import _hook_owner as hook_owner
from .edit.weights import _layer_index as layer_index
from .edit.weights import _held_entry as held_entry
from .edit.weights import _plain_weights_map as plain_weights_map
from .edit.weights import _col_norms, rescale_columns
from .edit.weights import fused_entry_edits
from .edit.weights import (edit_bias, edit_tensor, fused_bias, fused_bias_name, normalize_direction, refuse_not_exact,
                           resolve_gammas, safe_gain)

# PEFT names an adapter tensor as `<prefix>.lora_<side>.weight`. The prefix is the module the pair edits, so a
# reader that does not import peft can still resolve the pair to the module it belongs to.
LORA_A_KEY = "base_model.model.{module}.lora_A.weight"
LORA_B_KEY = "base_model.model.{module}.lora_B.weight"
CONFIG_NAME = "adapter_config.json"
MODEL_NAME = "adapter_model.safetensors"
# How far a pair can be from the merged tensor before it is called an error. bf16 carries about 1e-2 relative,
# so the width is the storage precision, not a choice of tolerance (issue #97's reading of precision).
PRECISION = {"bfloat16": 1e-2, "float32": 1e-6, "float16": 1e-3}


def lora_pair(W: torch.Tensor, segments: list[dict], gamma: torch.Tensor | None,
             norm_mode: str, side: str = "out",
             input_gain: torch.Tensor | None = None,
             input_gain_entry: dict | None = None) -> dict[str, Any]:
    """The pair for one tensor, and whether it represents the edit the merged path writes (issue #149).

    The side names which axis the projection acts on, so a pair for an input-side edit is not read as the
    output-side pair the same row would write: `W (I - alpha r rᵀ)` puts the row on the axis the module reads, and
    the gain that belongs to the output side is not applied here (issue #144, review round 2).

    A segment is the set of unit rows one pass applies and the strength that pass runs at. The rows are read in
    the order the run ran them, because a staged run applies its second set of rows to the weight the first pass
    left: a pair that summed both sets on the stored base would hold a different term. Each row keeps its own
    strength, so a rank-1 row from a stage and a rank-1 row from another stage are not read as the same strength.

    `A` is the row side and `B` the column side, with the post-norm gain on the divisor for `B` and on the weight
    for `A`. A strength is a python number, so it does not widen the storage dtype: the pair is read at the
    precision the weight is stored at, the same way the merged path multiplies a row by its alpha (issue #97).

    `input_gain` is the gain the classification read on the axis the module reads (issue #508): the pair is
    `B = -alpha W diag(g) r` with `A = r / g`, the same term `edit_one_tensor` writes on that side. The post-norm
    `gamma` is not read on the input side, so a pair handed both would hold a term the merged path did not write.
    `input_gain_entry` is the classification the record puts for the module, so the pair names which reading decided
    the gain, and a module the residual reaches with no norm named carries nothing there.
    """
    # The pair is read at the precision the merged path computes the projection in — float32 for a bf16 weight
    # (issue #299) — and the gain at its own precision, since a float32 Gemma gain rounded to bf16 drops the
    # offset the forward applies (PR #304 review round 1). The pair is handed back in the weight's dtype, the
    # precision the storage keeps.
    from .edit.weights import projection_compute_dtype

    compute = projection_compute_dtype(W, gamma)
    gamma_cast = gamma.to(compute) if gamma is not None else None
    a_rows, b_cols, per_row, factors = [], [], [], []
    current = W

    for n, seg in enumerate(segments):
        rows = seg["rows"]
        rows = rows if rows.dim() == 2 else rows.unsqueeze(0)
        # The rows are read in the precision the merged path computes in, not rounded to the weight's dtype
        # first: the merged path rounds once at the write, so rounding here would hold a pair for an edit the run
        # did not make (PR #304 review round 2, issue #299). The normalization is read there too, because the
        # basis the run stored was normalized at that precision; normalizing in the row's own dtype would put a
        # different row in the pair.
        rows = normalize_direction(rows.to(compute))
        alpha = float(seg["alpha"])
        if alpha == 0.0:
            # The merged path skips a module whose layer alpha is zero, so this pass ran no term on it. The rows
            # keep their place in the basis, so every module the adapter writes carries the same number of
            # columns, and the record names this row as carrying nothing (issue #149, PR #165 review round 2).
            a_rows.extend([torch.zeros(W.shape[1], dtype=compute) for _ in range(rows.shape[0])])
            b_cols.extend([torch.zeros(W.shape[0], dtype=compute) for _ in range(rows.shape[0])])
            per_row.append({"label": seg.get("label"), "rows": int(rows.shape[0]), "strength": 0.0,
                            "applied": False, "reason": "the strength this kind ran at was zero, so no term was "
                                                         "taken from the weight. The row is written so the rank the "
                                                         "config names matches the tensor the reader finds."})
            continue
        # The base this pass read. `pre` normalizes each column and restores its norm, which commutes with the
        # row-side projection, so the base is the weight as it is (issue #258).
        W_base = current
        # The arithmetic runs at `compute`, so the weight is widened to meet the rows here as well:
        # a float32 row against a bf16 weight is a mixed-dtype matmul, which torch rejects (issue #299).
        read_on = (gamma_cast.unsqueeze(-1) * W_base.to(compute) if gamma_cast is not None
                  else W_base.to(compute))
        projected = read_on.clone()
        for row in rows:
            if side == "in":
                if input_gain is not None:
                    # The pair the merged path writes on the input side is `B A` with `B = -alpha W diag(g) r` and
                    # `A = r / g`, the same term `edit_one_tensor` writes (issue #508). The gain `gamma` above is the
                    # post-norm gain the output side passes, so it is not read here.
                    # The gain and the weight can sit on different devices on a device-mapped model, so the gain is
                    # put on the device this pair computes on as well as on its precision (issue #508, review round
                    # 7).
                    g = input_gain.to(device=read_on.device, dtype=compute)
                    inv = safe_gain(g)
                    # The gain is put on the columns of the base this pass reads, not of the stored weight: a later
                    # pass builds its term on the weight the previous pass left, so a pair that read the original `W`
                    # would not reproduce the sequential merged edit (issue #149, issue #508, review round 2).
                    gained = read_on * g.unsqueeze(0)
                    a_rows.append(row / inv)
                    b_cols.append(-alpha * (gained @ row))
                    projected = projected - alpha * torch.outer(gained @ row, row / inv)
                    continue
                # `delta = -alpha outer(W r, r)`: the row sits on the axis the module reads, and the projected
                # vector is the weight's own product with it (issue #144, review round 2).
                a_rows.append(row)
                b_cols.append(-alpha * (read_on @ row))
                projected = projected - alpha * torch.outer(read_on @ row, row)
                continue
            a_rows.append(row @ read_on)
            b_cols.append(-alpha * row)
            projected = projected - alpha * torch.outer(row, row @ read_on)
        if gamma_cast is not None:
            # Handed back in the weight's dtype, as the merged path writes each pass (PR #304 review round 1).
            projected = (projected / safe_gain(gamma_cast).unsqueeze(-1)).to(W.dtype)
        if norm_mode == "full" and side == "in":
            # The merged path writes no rescale on the input side, so the pair cannot hold one either: a pair that
            # rescaled the output columns would hold a different tensor than the edit the record describes (issue
            # #144, review round 2).
            pass
        elif norm_mode == "full":
            # The norms are reduced in float32, as the merged path does: a float16 row can round a small norm to
            # zero or overflow a large one, and the next pass would then build its pair on a weight the run did
            # not write (issue #97, PR #165 review round 2).
            # A row the projection removes entirely has no norm to divide by, so the guard the merged path puts
            # on the denominator is needed here too: an infinite factor turns the next pass's base into a value
            # the run did not write (issue #97, PR #165 review round 3).
            # The rescale is per column, the input side, as the merged path rescales it (issue #258).
            factor = (_col_norms(current) / _col_norms(projected).clamp_min(1e-12)).reshape(-1)
            factors.append([round(float(v), 8) for v in factor])
            # Multiplied in float32, as the merged path multiplies it: a guarded factor cast to float16 is infinite
            # (PR #326 review round 1).
            projected = rescale_columns(projected, factor)
        current = projected
        row_record = {"label": seg.get("label"), "rows": int(rows.shape[0]), "strength": round(alpha, 8),
                      "applied": True,
                      "read_on": ("the stored weight" if n == 0 else "the weight the previous pass left"),
                      "base": "the weight as it is stored"}
        if side == "in":
            # The pair names the reading that decided the gain, so a run that read the path is not compared with a
            # pair built on the formula issue #144 wrote (issue #508).
            row_record["gain_read_by"] = ("the classification the record put for this module (issue #508)"
                                          if input_gain is not None
                                          else "the classification read no gain for this module, so the pair holds "
                                               "the term issue #144 wrote (issue #508)")
            if input_gain_entry is not None:
                row_record["input_gain"] = dict(input_gain_entry)
        per_row.append(row_record)

    a_side = torch.stack(a_rows)                                 # (rank, cols)
    b_side = torch.stack(b_cols, dim=0).T.contiguous()           # (rows of the weight, rank)
    if gamma_cast is not None:
        b_side = b_side / safe_gain(gamma_cast).reshape(-1, 1)
    a_side, b_side = a_side.to(W.dtype), b_side.to(W.dtype)
    delta = b_side @ a_side

    stored = PRECISION.get(str(W.dtype).split(".")[-1], 1e-6)
    # The weight arrives as a registered Parameter, so the read has to detach before it becomes a number: a
    # reduction on a tensor that still carries grad is not the value the record names (issue #132).
    # The pair is read at the precision the projection runs in and handed back at the storage
    # precision, so the comparison is made there — the number the record names is the weight the
    # run writes (issue #299).
    error = float((current.to(W.dtype) - (W + delta)).abs().max().detach())
    exact = error <= stored * max(1.0, float(W.abs().max().detach()))

    out: dict[str, Any] = {"module_dtype": str(W.dtype), "rank": len(a_rows), "exact": exact,
                            "error": round(error, 8), "error_read_at": f"the storage precision ({stored})",
                            "pair_read_on": "the weight as it is stored",
                            "lora_A": a_side.contiguous(), "lora_B": b_side,
                            "passes_read_in_order": [p["label"] for p in per_row],
                            "strength_per_row": per_row}
    if norm_mode == "full":
        out["factors_per_pass"] = factors
        out["factor_read_at"] = "the column norms reduced in float32, as the merged path reduces them"
    if not exact:
        # Rank k holds the projection. The per-column rescale under `full` needs one term per column, so the
        # record names what the pair cannot hold instead of writing the projection as the whole weight (issue
        # #149, issue #258).
        out["rank_required"] = int(min(W.shape))
        out["not_representable"] = (f"norm_mode={norm_mode} rescales columns by a factor that rank {len(a_rows)} "
                                    "cannot hold; the pair writes the projection part only")
        if norm_mode == "full":
            out["factor_read_on"] = "the column norms the edit rescaled back to"
    return out


def pairs_for_model(model, segments: list[dict], modules: dict[str, list[str]], norm_mode: str, kernel,
                    excluded: list[int] | None = None) -> dict[str, dict[str, Any]]:
    """The pair for each module the edit reaches, on the rows and strengths this run chose (issue #149).

    A module the edit does not reach is not written. Routed experts stay out, as the shard path leaves them
    (issue #151): a pair for a module the run did not edit would be read as an edit on that module. A layer the
    record names as excluded was not read by the run, so a pair written there would change a weight the recorded
    edit did not touch (issue #140's rule, issue #144 review round 9). A fused
    expert parameter is not a module, and a LoRA pair is one tensor per target, so the adapter path cannot write
    one pair per expert for it; the record names those parameters as not exported (issue #132). The rows are
    the ones the record names — the rank the search chose, or the rows each stage ran on — not the whole stored
    basis, so an adapter for a capped run is not read as an edit that used the rows past the cap.
    """
    gammas = resolve_gammas(model, modules)
    skip = set(excluded or [])
    pairs = {}
    # The gain the record's classification read for each input-side module (issue #508). The pair runs the same
    # reading the eval rebuild runs, so it is read from the classification the record put rather than from a second
    # reading of the model. A record that carries no rule version, or a run that named `ignore`, puts nothing here:
    # the pair holds the term issue #144 wrote, which is what those records name.
    from .edit.input_gain import gains_from_record, record_view, refuse_unread_gain

    block = modules.get("input_gain") or {}
    gains = gains_from_record(model, modules, modules.get("attn_in") or [])
    entries = block.get("per_module") or {}
    # The input side reaches the projections that read the residual; the pair holds that projection as the
    # merged path writes it, so a run that named `out+qkv` is not exported as an output-only model (issue #144,
    # review round 2).
    for kind, side in (("attn", "out"), ("mlp", "out"), ("attn_in", "in")):
        for name in modules.get(kind) or []:
            # The pair is read from the weight, not written into it, so the read does not keep a disk-offloaded
            # weight in RAM (PR #315 review round 2).
            W = edit_tensor(model, name, hold=False)
            if W is None:
                continue
            layer = layer_index(name)
            if layer in skip:
                continue
            segs = [{"label": seg.get("label"), "rows": seg["rows"],
                     "alpha": ((float(seg.get("alpha_in") or 0.0) if side == "in"
                                else float(seg["alpha_attn"] if kind == "attn" else seg["alpha_mlp"]))
                               * float(kernel[layer]))}
                    for seg in segments]
            if all(s["alpha"] == 0.0 for s in segs):
                # A module every pass ran at zero was not edited, so it has no pair to write. A module that some
                # passes ran at zero keeps those rows, so the rank the config names matches the tensor a reader
                # finds for it (issue #149, PR #165 review round 2).
                continue
            for seg in segs:
                # A side whose post-norm correction cannot be exact is not written as a pair (issue #380).
                refuse_not_exact(gammas, kind, layer, seg["alpha"])
            if side == "in":
                # Refused where the module is written at a nonzero strength, not for a module the edit left alone
                # (issue #568, PR #610 review round 1).
                refuse_unread_gain(gains, name)
            entry = entries.get(name) if side == "in" else None
            pairs[name] = lora_pair(W, segs, (gammas.get(kind) or {}).get(layer), norm_mode, side=side,
                                    input_gain=gains.get(name) if side == "in" else None,
                                    input_gain_entry=(record_view(entry) if entry is not None else None))
    return pairs


def fused_omitted(model, segments: list[dict], modules: dict, kernel,
                  excluded: list[int] | None = None) -> dict[str, str]:
    """The fused parameters the scope reached but the pair form cannot hold (issue #132, PR #167 review round 1).

    A pair is one tensor per target, so a parameter that holds several experts' projections has no pair to write.
    Naming them is not writing them: the record has to say the adapter lacks them, and a caller cannot read the
    write as a reproduction of an edit that acted on those experts. A parameter the alphas did not reach is not
    an omission — nothing was edited there, so the adapter is read as the whole edit for that layer. A parameter
    whose shape did not name the expert axis is not an omission either: the edit itself left it unchanged, so the
    adapter that writes nothing there reproduces what the run did (issue #132, PR #167 review round 2).
    """
    omitted = {}
    skip = set(excluded or [])
    for entry in (modules.get("fused") or []):
        name = entry["parameter"]
        # A layer the record names as excluded was not read by the run, so nothing was edited there and the
        # adapter that writes nothing there reproduces it (issue #140's rule, issue #144 review round 9).
        if layer_index(name) in skip:
            continue
        # A parameter the edit leaves as stored (no expert axis, or a slice whose output side is not the hidden
        # size) is not an omission: the adapter that writes nothing there reproduces it (issue #263).
        hidden = int(segments[0]["rows"].shape[-1]) if segments else None
        if not fused_entry_edits(model, entry, hidden):
            continue
        layer = layer_index(name)
        strengths = [float(seg["alpha_mlp"]) * float(kernel[layer]) for seg in segments]
        if all(s == 0.0 for s in strengths):
            continue
        omitted[name] = ("the pair form holds one tensor per target, so a fused parameter has no pair. The write "
                         "does not carry the edit this run applied to its experts")
    return omitted


def bias_omitted(model, segments: list[dict], modules: dict, kernel,
                 excluded: list[int] | None = None) -> dict[str, str]:
    """The biases the edit projects that a LoRA pair cannot carry (issue #262).

    The edit projects a module's bias with its weight, and a pair is a delta on the weight alone, so a bias the
    strengths reach is named as not carried by the write. A fused parameter's per-expert bias is named with it,
    when the edit reaches that parameter. A layer the record names as excluded was not read by the run, so no bias
    there was projected and nothing is named as missing (issue #140's rule, issue #144 review round 9).
    """
    skip = set(excluded or [])
    omitted = {}
    for name in fused_omitted(model, segments, modules, kernel, excluded=excluded):
        if fused_bias(model, name, hold=False) is not None:
            omitted[fused_bias_name(name)] = ("a LoRA pair changes no bias, so the projection this run applied to "
                                              "the experts' bias is not in the write (issue #262)")
    for kind in ("attn", "mlp"):
        for name in modules.get(kind) or []:
            layer = layer_index(name)
            if layer in skip:
                continue
            strengths = [float(seg["alpha_attn" if kind == "attn" else "alpha_mlp"]) * float(kernel[layer])
                         for seg in segments]
            if all(s == 0.0 for s in strengths) or edit_bias(model, name, hold=False) is None:
                continue
            omitted[f"{name}.bias"] = ("a LoRA pair changes no bias, so the projection this run applied to the "
                                       "module's bias is not in the write (issue #262)")
    return omitted


# The task type PEFT reads from `adapter_config.json`, by the name of its `TaskType` member. PEFT refuses any other
# spelling (`CausalLM` raised "Invalid task type"), so an adapter written with one could not be loaded (issue #675).
PEFT_TASK_TYPE = "CAUSAL_LM"


def write_adapter(pairs: dict[str, dict[str, Any]], out: Path, base: dict, config: dict) -> dict:
    """Write the adapter in PEFT's form and record what the pair could not represent (issue #149).

    An adapter dir that already holds an adapter is refused: a reader would take the pair this run did not write
    as the edit, which is the rule the artifact path follows for a dir it did not write (issue #49, #151, #26).

    The base the pair was read on is named as the run named it, and the revision is the commit the run resolved
    before the load, not the name it asked for (issue #70). PEFT's `lora_alpha` is written as the rank so the
    scaling comes out as one: the pair already carries the edit strength.
    """
    if out.exists() and not out.is_dir():
        # A path that names a file is not a dir the adapter can be written into; the call is refused with the
        # reason instead of a NotADirectoryError traceback (issue #193).
        return {"refused": True, "reason": f"the adapter path {out} is a file, not a directory"}
    if out.exists() and any(p.name in (CONFIG_NAME, MODEL_NAME) for p in out.iterdir()):
        return {"refused": True,
                "reason": "the adapter dir already holds files. The adapter path writes a new directory, so it "
                          "does not add to an adapter it did not write."}
    if not pairs:
        # Nothing was reached, so nothing is written. A dir created by a call that wrote no pair would be read as
        # an adapter by the next call, which would refuse it for files this run did not write (issue #149,
        # PR #165 review round 2).
        return {"refused": False, "written": [], "created_dir": False, "tensors": 0, "modules": [],
                "reason": "the record's alphas reach no module, so there is no pair to write"}

    out.mkdir(parents=True, exist_ok=True)

    tensors = {}
    for module, pair in pairs.items():
        tensors[LORA_A_KEY.format(module=module)] = pair["lora_A"]
        tensors[LORA_B_KEY.format(module=module)] = pair["lora_B"]
    save_file(tensors, str(out / MODEL_NAME))

    ranks = {int(p["rank"]) for p in pairs.values()}
    rank = max(ranks)
    config = dict(config)
    config["base_model_name_or_path"] = base.get("model")
    config["base_revision"] = base.get("resolved_revision") or base.get("requested_revision")
    config["r"] = rank
    # The pair already carries the strength, so the scaling PEFT applies has to come out as one (issue #149).
    config["lora_alpha"] = rank
    config["target_modules"] = sorted(pairs)
    with open(out / CONFIG_NAME, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    return {"refused": False, "written": [CONFIG_NAME, MODEL_NAME], "tensors": len(tensors),
            "rank_named": rank, "rank_uniform": len(ranks) == 1,
            "rank_per_module": {m: int(p["rank"]) for m, p in pairs.items()},
            "not_uniform_note": (None if len(ranks) == 1 else
                                 "the config names one rank, so a reader builds every module at that number and "
                                 "rejects a smaller tensor. Every module written here carries the same rows."),
            "lora_alpha_read_as": "the rank, so the scaling is one",
            "zero_terms": sorted({(m, str(r["label"])) for m, p in pairs.items()
                                  for r in p["strength_per_row"] if not r["applied"]}),
            "modules": sorted(pairs),
            "exact": [m for m, p in pairs.items() if p["exact"]],
            "not_exact": {m: {"error": p["error"], "rank_required": p.get("rank_required"),
                              "note": p.get("not_representable")} for m, p in pairs.items() if not p["exact"]},
            "pair_read_on": sorted({p["pair_read_on"] for p in pairs.values()}),
            "dtype": sorted({p["module_dtype"] for p in pairs.values()}),
            "sha256": hash_file(out / MODEL_NAME)}


def apply_adapter(model, adapter_dir: Path, verified_base: dict | None = None) -> dict:
    """Apply an adapter to the model the run loaded, in the form the record can read back (issue #149).

    The delta is read from the pair, not recomputed from a direction: the pair is what the run wrote, so an
    adapter that came from a different base cannot be read as the same edit. The config is read before any
    weight is changed, and a base the adapter names that the run did not read is named as a mismatch instead of
    producing plausible numbers on the wrong edit.

    The pair is read on CPU by the file reader, so the delta is moved to the device the weight sits on. An
    offloaded weight holds a meta parameter and reads its tensor from the hook's weight map, so the pair goes
    into that map instead of replacing the meta parameter (issue #154, #125). A pair whose sides do not match the
    module is named as not applied: a product that happens to have a shape is not the pair this run wrote.
    """
    config = read_config(adapter_dir)
    if config.get("not_read"):
        return {"applied": [], "missing": [], "config": config, "adapter_read_from": str(adapter_dir),
                "sha256": hash_file(adapter_dir / MODEL_NAME) if (adapter_dir / MODEL_NAME).exists() else None,
                "base_check": "the config is not JSON the reader can parse, so no base is named"}

    base_check = None
    if verified_base is not None:
        named = config.get("base_model_name_or_path")
        revision = config.get("base_revision")
        same = named == verified_base.get("model") and (revision in (None, verified_base.get("resolved_revision"),
                                                                     verified_base.get("requested_revision")))
        base_check = {"adapter_named": {"model": named, "revision": revision},
                      "run_read": {"model": verified_base.get("model"), "resolved": verified_base.get("resolved_revision")},
                      "same_base": same,
                      "read_as": ("the same edit on the same base" if same else
                                  "a pair written against another base: the numbers it produces are not the "
                                  "measurement this run's edit made")}
        if not same:
            return {"applied": [], "missing": [], "config": config, "base_check": base_check,
                    "adapter_read_from": str(adapter_dir), "refused": True,
                    "reason": "the adapter names a base this run did not read, so no weight was changed"}

    tensors = {}
    with safe_open(str(adapter_dir / MODEL_NAME), framework="pt") as f:
        for name in f.keys():  # noqa: SIM118 — the handle is not a dict; its key list is the reader's interface
            tensors[name] = f.get_tensor(name)

    named_modules = dict(model.named_modules())
    applied, missing = [], []
    for key, A in ((k, v) for k, v in tensors.items() if ".lora_A." in k):
        module = key.split(".lora_A.")[0].removeprefix("base_model.model.")
        B = tensors.get(key.replace(".lora_A.", ".lora_B."))
        if B is None:
            missing.append({"module": module, "reason": "the adapter has no pair for the side"})
            continue
        mod = named_modules.get(module)
        if mod is None:
            missing.append({"module": module, "reason": "the model does not have the module the key names"})
            continue
        # The tensor the run reads is the module's parameter, or the hook map's entry when the module was
        # offloaded. The pair is written through the same side the edit path writes through: an offload map is
        # often a lazy reader rather than a dict, so assigning into it is not the write the hook would see, and a
        # meta parameter has no data to add to (issue #154, #125, PR #165 review round 2).
        param = getattr(mod, "weight", None)
        if param is None:
            missing.append({"module": module, "reason": "the module has no weight to add the pair to"})
            continue
        if param.device.type == "meta":
            owner, map_key = hook_owner(model, f"{module}.weight")
            if owner is None:
                missing.append({"module": module, "reason": "the offloaded weight has no hook map to write into"})
                continue
            hook = owner._hf_hook
            # A lazy map loads a fresh tensor on each lookup, so the rekey has to be installed before it is
            # edited. Otherwise the write lands on a temporary copy, the next forward reads the original weight,
            # and the record names the module as applied for a pair the forward never saw (issue #154, #125,
            # PR #165 review round 3).
            rekeyed = not isinstance(hook.weights_map, dict)
            hook.weights_map = plain_weights_map(hook, owner)
            target = held_entry(hook.weights_map, map_key)
            wrote_into = (f"the hook map entry the forward reads ({map_key}), through the rekey"
                          if rekeyed else f"the hook map entry the forward reads ({map_key})")
        else:
            target = param
            wrote_into = "the module's parameter"
        if B.shape[1] != A.shape[0] or (int(B.shape[0]), int(A.shape[1])) != tuple(target.shape):
            # A pair whose sides do not match the module is not the pair that module's edit wrote. Shapes that
            # happen to allow a product still produce a tensor here, so the mismatch is named instead of being
            # added as a plausible-looking weight (issue #149, PR #165 review round 1).
            missing.append({"module": module, "reason": f"the pair is ({int(B.shape[0])}, {int(A.shape[1])}) and "
                                                        f"the weight is ({int(target.shape[0])}, "
                                                        f"{int(target.shape[1])}), so the product has no shape to "
                                                        "land on"})
            continue
        # The file reader hands the pair back on CPU, so the product is taken there and moved to the device the
        # tensor the run reads lives on (issue #149, PR #165 review round 1). The write goes through the tensor
        # the forward reads, not through a replacement the hook would not see.
        prod = (B.to(target.dtype) @ A.to(target.dtype)).to(target.device)
        with torch.no_grad():
            target.copy_((target + prod).to(target.dtype))
        applied.append({"module": module, "rank": int(A.shape[0]), "wrote_into": wrote_into,
                        "device_read_on": str(target.device),
                        "read_on": "the pair the adapter wrote, on the model this call loaded"})

    return {"applied": applied, "missing": missing, "config": config, "base_check": base_check,
            "adapter_read_from": str(adapter_dir),
            "sha256": hash_file(adapter_dir / MODEL_NAME) if (adapter_dir / MODEL_NAME).exists() else None}


def read_config(adapter_dir: Path) -> dict[str, Any]:
    """The adapter's own config, read as text the run did not write (issue #149)."""
    with open(adapter_dir / CONFIG_NAME, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"not_read": "the config is not JSON the reader can parse", "text": text.strip()}
