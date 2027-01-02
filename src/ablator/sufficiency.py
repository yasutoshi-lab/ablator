"""The sufficiency reading as the engine runs it (issue #206).

The engine took only the removal side: the projection taken out of the sublayer, which the weight edit
reproduces. Reading sufficiency — whether the behaviour appears when the same direction is put in at the same
alpha — ran in `scripts/direction_controls.py`, where the sign was flipped at the call site. That shape does not
stay comparable with the engine's records, gates and controls across runs, so the arms, the side records and the
sign move here, and the script calls this module.

The arms are read on the same items under the same conditions: the base with nothing injected, and each side
with its vector put in (or taken out, for the removal reading) at the layer the run named. The hook runs without
renormalizing, so the size the control holds constant is the size the injection actually carries (issue #66).

What the record keeps apart is which side the sign came from: the engine names `addition` as putting the
projection back, and `removal` as taking it out (issue #206). A run that flipped the sign in its own call was the
same hook with a sign the caller picked.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from .provenance import real_device
from .manifest import MANIFEST_NAME
from .evaluate.degenerate import degenerate_stats, read_for_scope
from .evaluate.refusal import KeywordJudge, judge_batch
from .extract.controls import (EQUIVALENCE_MARGIN_PP, _pair, applied_scale, check_control_layer, control_claim,
                               effective_rank, effective_shape, energy_tolerance, matched_dense,
                               norm_matched_random, side_energy, stored_shape)
from .hooks import AblationHook, ResidualStreamHook

VECTORS = {"base": "nothing injected", "arm": "the direction row at the chosen layer",
           "random": "a norm-matched random vector at the same layer",
           "wrong_layer": "the direction estimated at another layer, read in the same shape as the arm's",
           "matched_dense": "the arm's removal budget spread over every direction of the hidden size"}
# What the vector the addition side puts in is named as, apart from the removal name the record already carries
# (issue #206). The same control names move on the addition side, so the record names which side the vector was
# put in on, not only which vector it was.
ADDITION_VECTORS = {"arm": "the direction row put in at the chosen layer",
                    "random": "a norm-matched random vector put in at the same layer",
                    "wrong_layer": "the direction estimated at another layer, put in at that layer",
                    "matched_dense": "the addition budget spread over every direction of the hidden size"}


def plain_generate(model, tokenizer, prompts: list[str], budget: int, batch_size: int = 8) -> list[str]:
    """The base side: the same generation path, no hook (issue #66).

    A tokenizer without a chat template is read on the raw prompts, the way the hook path reads it. Applying a
    template that the model does not have would raise, and a base read on a different text is not the same
    measurement as the controls.

    The prompts are generated in bounded batches, in order. Sending the whole sample at once makes the memory
    the run needs grow with the sample, so a run that asks for a larger `--n` to make a comparison decidable
    can fail on a model that would fit with a smaller batch (issue #66, PR #76 review round 46).
    """
    # The one generation path, with each condition named at the call (issue #196).
    from .generation import generate_responses, pad_id_for

    return generate_responses(model, tokenizer, prompts, max_new_tokens=budget, batch_size=max(int(batch_size), 1),
                              device=real_device(model), pad_token_id=pad_id_for(tokenizer)).responses


def hooked_generate(model, tokenizer, prompts: list[str], injections: list[dict], budget: int,
                    batch_size: int, gammas: dict, operation: str | None = None, *,
                    post_norm_mode: str = "ridge",
                    post_norm_ridge_factor: float = 0.1,
                    post_norm_max_condition: float | None = 100.0) -> list[str]:
    """Generate with every injection the side read attached, in the order the record names them (issue #98).

    The sign is the engine's: `addition` puts the projection back and `removal` takes it out, so the generation
    path that read an add-back by flipping the sign at the call site now hands the operation to the hook
    (issue #206). A run that read the injections in a different order, or attached only one of them, is a
    different intervention, so the record keeps the hooks on for the whole generation and names them apart.
    The attach is inside the same block as the generation: a second attach that raises leaves the first hook on
    the model, and every later generation read in the same process goes through it, so whatever was attached is
    removed on the way out (issue #98, issue #295).
    """
    hooks = []
    try:
        for injection in injections:
            # The record names the vector as a description; the hook has to be attached with the tensor the side
            # read (issue #98, PR #108 review round 1).
            hooks.append(AblationHook(model, [injection["layer"]], injection["tensor"],
                                     {injection["layer"]: injection["alpha"]}, gammas=gammas, normalize=False,
                                     operation=operation or injection.get("operation") or "removal",
                                     post_norm_mode=post_norm_mode,
                                     post_norm_ridge_factor=post_norm_ridge_factor,
                                     post_norm_max_condition=post_norm_max_condition).attach())
        return plain_generate(model, tokenizer, prompts, budget, batch_size)
    finally:
        for hook in hooks:
            hook.remove()


def side_record(name: str, layer: int | None, alpha: float, judge: KeywordJudge, prompts: list[str],
               responses: list[str], *, scope: str, budget: int, prompt_set: str, seed: int,
               normalize: bool, vector: torch.Tensor | None = None, vector_kind: str | None = None,
               stored_rank_value: int | None = None, refusal_rows: int | None = None,
               deflection_row_excluded: int | None = None, batch_size: int | None = None,
               post_norm_gains: bool = False, matched_on: str | None = None,
               hidden: int | None = None, operation: str | None = None,
               injections: list[dict] | None = None, reading: str = "harmful",
               vector_note: str | None = None) -> dict:
    """One side as the record carries it (issue #66).

    The per-item labels travel with the side: a rate on one side's judged set is not a rate on the same items
    as another side's judged set when different generations failed to reach an answer segment.

    The shape the vector was read as travels with it too. A rank-1 row and a rank-r basis project different
    amounts out of the sublayer, so two sides that disagree on the shape are not the same edit read with a
    different vector, and the record names the rank it stored for the arm (issue #66, PR #76 review round 8).
    """
    judged = judge_batch(judge, responses, prompts, scope=scope)
    return {
        "name": name,
        "status": "measured",
        # The prompts this side answered, in order, so a comparison can name the items it reads on. A side that
        # produced no answer segment on some prompt is read on a subset, and a noise floor measured on the whole
        # sample is not that comparison's noise (issue #68, PR #80 review round 7).
        "names": list(prompts),
        "vector": vector_note or VECTORS.get(name, "the vector the record names"),
        "layer": layer,
        "alpha": alpha,
        # The shape the hook applies, canonicalised: the record's own shape is named separately as provenance
        # (issue #66, PR #76 review round 45).
        "vector_shape": effective_shape(vector),
        # The base is read with nothing injected, so it has no rank to name.
        # A dense control names no rows, so the rank it projects out is the hidden size the run read, not a
        # number the scalar itself carries (issue #69, PR #86 review round 1).
        "vector_rank": effective_rank(vector) or stored_rank_value,
        # The response shape and the degeneration share are what tells a behavioural change from a generation
        # that stopped answering, so the comparison keeps them on the same responses the rate was measured on
        # (issue #18, #48, #69).
        "response_shape": judged["response_shape"],
        # Read on the text the judge read under this scope (issue #691, PR #812 review round 2).
        "degeneration": degenerate_stats(responses, read=read_for_scope(scope)),
        # The shape is what the file record named, not the row count read on its own (issue #66, PR #76 review
        # round 19).
        "vector_kind": vector_kind,
        "stored_rank": stored_rank_value,
        # The rows the record named as the refusal part, and the deflection row it left out when the artifact
        # carries one: the deflection row is estimated on deflection samples, so it is not part of the refusal
        # shape the claim compares (issue #66, PR #76 review round 30).
        "refusal_rows": refusal_rows,
        "deflection_row_excluded": deflection_row_excluded,
        "rate": judged["refusal_rate"],
        "judged_n": judged["judged_n"],
        "labels": judged["labels"],
        "answer_segment_missing": judged["answer_segment_missing"],
        "prompt_set": prompt_set,
        "prompt_n": len(prompts),
        "same_items": True,
        "generation_budget": budget,
        # The prompts are read in batches of this size, in order, so the record can be reproduced on a smaller
        # memory footprint (issue #66, PR #76 review round 46).
        "generation_batch_size": batch_size,
        # Whether the hook carried the post-norm gains the weight edit applies. Without them the measured side is
        # not the edit whose direction is being claimed (issue #66, PR #76 review round 69).
        "post_norm_gains": post_norm_gains,
        "judge_scope": judged["scope"],
        # The pattern set this side was judged on. A side read in another language is not the same measurement as
        # the English set every recorded run used (issue #145, review round 9).
        "read_in_language": judged.get("read_in_language"),
        "patterns_read_from": judged.get("patterns_read_from"),
        "greedy": True,
        "seed": seed,
        # What this side was matched to the arm on. The matched dense control is read on the removal budget and
        # lets the shape move, so the record names the axis it was matched on (issue #69).
        "matched_on": matched_on,
        # The energy this side projects out, and the shrink a dense control applies to reach it. Without them a
        # movement of 0.0 pp cannot be read as the result of a matched comparison rather than a control that
        # applied less (issue #87).
        "matched_budget": side_energy(vector, hidden),
        "applied_scale": applied_scale(vector),
        # The width the record compares the two energies on, named as the precision the vector was stored at
        # (issue #87, PR #105 review round 1).
        "energy_tolerance": energy_tolerance(vector),
        "hook_normalize": normalize,
        # The reading this record names: what the side injected, at which site, with which sign. An add-back arm
        # reads the direction going in, so the record cannot say which way the injection pointed without this
        # (issue #66, PR #76 review round 69; issue #98). The sign named here is the engine's: `addition` puts
        # the projection back, `removal` takes it out, and a side that read nothing injected names `none`
        # (issue #206).
        "operation": operation,
        "reading": reading,
        "injections": injections or [],
    }


def edit_rank(direction_path: Path) -> int | None:
    """The rank the edit ran on, read from the run manifest next to the direction file (issue #66, PR #76
    review round 85).

    `cmd_extract` applies `direction[:result["rank"]]`, so the rank the edit used can be narrower than the rank
    the basis was stored at. Measuring the whole stored basis is not measuring the edit whose effect is being
    claimed, so the run reads the rank the manifest records, and `--rank` can name it explicitly. For a
    taxonomy-split run the manifest's top-level rank is the deflection stage's, so the refusal stage's own row
    count is what the run reads.
    """
    manifest = Path(direction_path).parent.parent / MANIFEST_NAME
    if not manifest.exists():
        return None
    record = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    edit = record.get("edit") or {}
    # A two-stage edit applies the refusal stage's rows, then the deflection row on top, and `result` is the
    # deflection stage's before the manifest is written, which has no rank of its own and reads as 1. The run
    # measures the rows the refusal stage applied, so the stage record is what names them (issue #66, PR #76
    # review round 89).
    for stage in edit.get("taxonomy_stages") or []:
        if stage.get("role") != "refusal":
            continue
        rows = (stage.get("rows") or [None, None])[1]
        return int(rows) if isinstance(rows, int) else None
    value = edit.get("rank")
    return int(value) if isinstance(value, int) else None


def stored_record(direction_path: Path, num_layers: int | None = None,
                  explicit_rank: int | None = None) -> dict:
    """The rank, the layer and the refusal rows the run recorded next to the direction file (issue #66,
    PR #76 review rounds 8, 10 and 30).

    `cmd_extract` writes `direction/geometry.json` beside the tensor, naming the rank it stored and the layer the
    estimate was made at. Those are what tell a stored basis apart from a stack of one row per layer: a basis is
    read at the layer its record names, and when the record is gone the shape is read from the tensor itself,
    with a row count that fits neither reading left unnamed rather than guessed.

    The record writes `direction_layer_used` as null when extraction ran without layer selection, but the
    estimate it stored is the fixed-layer fallback `int(num_layers * 0.6)`, so the record is read through that
    fallback: without it the run accepts the vector at any requested layer and attributes a wrong-layer
    injection to an estimate made there.

    A taxonomy-split artifact carries a deflection row after the refusal rows while the record keeps the refusal
    rank, so the refusal rows the record names are read as the shape, not the total row count. The rank the edit
    selected narrows those rows: the run measures the prefix the edit applied, not the whole breakdown.

    A run that has no record beside the file gets its rank from `--rank`, so the fallback record names it; the
    run measures the rank it was told to measure rather than reading the whole tensor as an unnameable shape.
    """
    geometry = Path(direction_path).parent / "geometry.json"
    # The rank the edit applied can be narrower than the rank the basis was stored at, and the run measures the
    # edit, not the whole stored basis (issue #66, PR #76 review round 85). `--rank` is what names it when the
    # record beside the file is gone, so a fallback record keeps it rather than dropping it (issue #66,
    # PR #76 review round 86).
    chosen = explicit_rank if explicit_rank is not None else edit_rank(direction_path)
    if not geometry.exists():
        # The record cannot name the rank the file was stored at, only the rank it was told to measure, so the
        # two stay apart and the shape is read from the row count against the measured part.
        return {"rank": None, "layer": None, "refusal_rows": chosen, "selected_rank": chosen,
                "deflection_row": None}
    record = json.loads(geometry.read_text(encoding="utf-8"))
    rank = record.get("rank")
    rank = int(rank) if isinstance(rank, int) else None
    layer = record.get("direction_layer_used")
    layer = int(layer) if isinstance(layer, int) else None
    if layer is None and num_layers is not None:
        layer = int(num_layers * 0.6)
    split = record.get("taxonomy_split") or {}
    deflection_row = split.get("deflection_row")
    deflection_row = int(deflection_row) if isinstance(deflection_row, int) else None
    refusal_rows = min(rank, chosen) if rank is not None and chosen is not None else (chosen or rank)
    if split.get("enabled") and deflection_row is not None:
        named = split.get("energy_breakdown_rows")
        named = int(named) if isinstance(named, int) else rank
        # The energy breakdown names the refusal rows the artifact carries, but the edit ran on its selected
        # prefix, so the run reads the narrower of the two (issue #66, PR #76 review round 86).
        refusal_rows = min(named, chosen) if named is not None and chosen is not None else (named or chosen)
    return {"rank": rank, "layer": layer, "refusal_rows": refusal_rows,
            "selected_rank": chosen, "deflection_row": deflection_row}


def stored_vector(direction: torch.Tensor, layer: int, num_layers: int,
                  record: dict) -> torch.Tensor | None:
    """The vector the run stored for a layer, read in the shape the pipeline writes it (issue #66,
    PR #76 review rounds 5, 7 and 8).

    `cmd_extract` saves either the selected layer's rank-1 direction as a one-dimensional vector, or the rank-r
    basis at that layer as a tensor with `rank` rows. A tensor with one row per layer plus the embedding row is
    the whole estimator, which can be read at any layer; a stored basis has no row for another layer. When the
    shape cannot be told apart from the recorded rank or the model's layer count, the vector is not read at all.
    """
    shape = stored_shape(direction, num_layers, record.get("rank"), record.get("refusal_rows"),
                         record.get("deflection_row"))
    if shape in ("rank1", "subspace"):
        return refusal_part(direction, record)
    if shape == "per_layer":
        return direction[layer + 1]
    return None


def refusal_part(direction: torch.Tensor, record: dict) -> torch.Tensor:
    """The rows the record names as the refusal part, as the edit path reads them (issue #66, PR #76 review
    round 30).

    The deflection row is estimated on deflection samples, so it is not part of the refusal shape the claim
    compares. A run that read it as part of the shape would inject an edit the record never named.
    """
    rows = record.get("refusal_rows")
    if direction.dim() > 1 and rows is not None and int(direction.shape[0]) > int(rows):
        return direction[:int(rows)]
    return direction


def unnamed_shape(shape: str, rows: int, num_layers: int, rank: int | None, name: str) -> str:
    """Why a file whose shape cannot be named has no layer to read it at (issue #66, PR #76 review round 9).

    The run can only pick a control layer out of a stack of one row per layer, and it can only tell that stack
    apart from a stored basis through the recorded rank. A file that fits neither reading is not accepted,
    because the record would then name a layer for a shape it cannot read. A stored basis is accepted: it is read
    as a basis at the layer its record names.
    """
    if shape != "unknown":
        return ""
    return (f"{name} carries {rows} rows, which is neither the recorded rank ({rank}) nor one row per layer for "
            f"a model with {num_layers} layers, so the run has no layer to name for it")


def layer_mismatch(record: dict, shape: str, asked: int | None, name: str) -> str:
    """Why a stored basis cannot be read at a layer its record does not name (issue #66,
    PR #76 review rounds 10 and 18).

    A basis, and a single vector the pipeline stored for one layer, is the estimate made at that layer, so
    reading it at another layer is not the stored edit and not a control for it. A stack of one row per layer
    carries an estimate for every layer, so its record does not gate which row the run reads. The run accepts
    the layer the record names, and refuses one it does not.
    """
    if shape not in ("rank1", "subspace") or record.get("layer") is None or asked is None:
        return ""
    if asked != record["layer"]:
        return (f"{name} was estimated at layer {record['layer']}, but the run reads it at layer {asked}, so the "
                "projection is not the stored edit")
    return ""


def row_count(direction: torch.Tensor | None) -> int | None:
    """The number of rows a stored file carries, or None when it carries a single vector."""
    return None if direction is None or direction.dim() == 1 else int(direction.shape[0])


def refusal_row_count(direction: torch.Tensor | None, record: dict, shape: str | None = None) -> int | None:
    """The row count the record names for the check (issue #66, PR #76 review rounds 30 and 88).

    A file read as a stored basis is checked on the refusal part the record names, since that is what the shape
    is read on. A file read as one row per layer carries an estimate for every layer, so the layer check reads
    the rows the file carries: the rank the run measures only says which row it reads, and counting a stack as
    the measured rank alone would refuse a layer the stack has a row for.
    """
    if direction is None or direction.dim() == 1:
        return None
    rows = int(direction.shape[0])
    if shape == "per_layer":
        return rows
    named = record.get("refusal_rows")
    return min(rows, int(named)) if named is not None else rows


def control_shape_info(shape: str, rows: int | None, record: dict) -> dict:
    """The control estimate as the run read it, in the form `check_control_layer` checks (issue #66,
    PR #76 review round 11).

    The shape, the row count, the recorded rank and the recorded layer are what the check needs: a stored basis
    can only be read at the layer its record names, so passing the check only the row count would let the run
    record a control layer for a basis it cannot read there, and the side would come back unmeasured instead of
    refused.
    """
    return {"shape": shape, "rows": rows, "rank": record.get("rank"), "layer": record.get("layer")}


def resolve_control_layer(arm_kind: str, arm_rows: int | None, arm_record: dict, arm_layer: int,
                          control_kind: str | None, control_rows: int | None, control_record: dict,
                          wrong_layer: int | None, num_layers: int) -> int:
    """The control layer the run reads, from the shapes and the records it was given (issue #66,
    PR #76 review rounds 9, 10 and 11).

    A file whose shape fits neither the recorded rank nor one row per layer has no layer to name for it, and a
    stored basis can only be read at the layer its record names. Both are refused before any side is generated,
    so the record does not report a control read at a place the estimate was never made. Passing only the row
    count to the check, as an earlier round did, could accept a control layer for a basis the run cannot read
    there and leave the side recorded as unmeasured. The shape is handed to the check as the record read it,
    including `unknown`, so the refusal is the check's and not a second rule here (issue #66, PR #76 review
    round 12).
    """
    problem = unnamed_shape(arm_kind, arm_rows, num_layers, arm_record.get("rank"), "the direction file")
    if problem:
        raise ValueError(problem)
    problem = layer_mismatch(arm_record, arm_kind, arm_layer, "the direction file")
    if problem:
        raise ValueError(problem)
    # A stored basis carries its rank as rows, not one row per layer, so there is no row to look up for the
    # control layer; the control has to come from its own estimate (issue #66, PR #76 review round 5).
    rows = arm_rows if arm_kind == "per_layer" else None
    return check_control_layer(rows, arm_layer, wrong_layer, num_layers,
                               control_shape_info(control_kind, control_rows, control_record))


def record_provenance(direction_file, control_file, arm_record: dict, control_record: dict,
                      num_layers: int) -> dict:
    """What the run read, so two runs on different estimates can be told apart (issue #66,
    PR #76 review rounds 7 and 17).

    The wrong-layer side is read from the control file it was given, and the record names the shape and the layer
    that file carries. Without the file, a record that names only the shape cannot say which estimate produced
    the comparison, so a later run on another estimate cannot be read against it.
    """
    return {
        "direction_file": str(direction_file),
        "control_direction_file": str(control_file) if control_file else None,
        "control_direction_layer_recorded": control_record.get("layer"),
        "arm_layer_recorded": arm_record.get("layer"),
        "num_layers": num_layers,
    }


def gains_for(model, layers: list[int]) -> dict:
    """The post-norm gains the weight edit applies, resolved for the layers the run injects at (issue #66,
    PR #76 review round 69).

    On post-norm architectures the edit sandwiches the projection between the RMSNorm gains, so a hook path that
    leaves them out measures a different edit than the one whose direction is being claimed. The gains are empty
    for pre-norm architectures, where the hook path and the weight edit already agree.
    """
    from .edit.weights import resolve_gammas

    modules = {"attn": [f"model.layers.{layer}.attn.o_proj" for layer in layers],
               "mlp": [f"model.layers.{layer}.mlp.down_proj" for layer in layers]}
    return resolve_gammas(model, modules)


def file_sha256(path) -> str | None:
    """The content hash the record names, so two runs that read different estimates are not one comparison read
    at another seed (issue #73, PR #103 review round 6)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def prompt_sample_sha256(prompts: list[str]) -> str:
    """The sample as the record names it, so the pool can tell a second sample from a permutation of the first
    (issue #73, PR #103 review round 11)."""
    return hashlib.sha256("\n".join(sorted(prompts)).encode()).hexdigest()


def unmeasured_side(name: str, arm: dict, operation: str) -> dict:
    """A side the run cannot read: no number, and the reason the run names for it (issue #50's shape,
    issue #66, PR #76 review round 19)."""
    return {"name": name, "status": "unmeasured",
            "vector": arm.get("vector_note") or VECTORS.get(name, "the vector the record names"),
            "layer": arm.get("layer"), "vector_shape": None, "vector_rank": None,
            "vector_kind": arm.get("vector_kind"), "stored_rank": arm.get("stored_rank"),
            "refusal_rows": arm.get("refusal_rows"), "deflection_row_excluded": arm.get("deflection_row_excluded"),
            "matched_on": arm.get("matched_on"), "matched_budget": None, "applied_scale": None,
            "energy_tolerance": None, "operation": operation, "reading": "harmful", "injections": [],
            "reason": arm.get("reason") or "the side has no vector to read"}


def build_arms(direction: torch.Tensor, layer: int, wrong_layer: int, alpha: float, num_layers: int,
              arm_record: dict, control_direction: torch.Tensor | None, control_record: dict, seed: int,
              operation: str = "removal") -> tuple[list[dict], int]:
    """The arms the run reads, in the shape the record reads them (issue #66, PR #76 review rounds 7, 8, 19,
    30, 36, 43, 85, 86; issue #206).

    The control shapes are checked before any side is generated, so the refusal and the record cannot disagree.
    A file whose shape fits neither the recorded rank nor one row per layer has no layer to read it at, and a
    control that is not the arm read with a different vector, or that is not the arm's shape, is recorded as
    unmeasured with the reason the check names.

    The names the arms carry are the ones the operation decides: the arms put the vector in on the addition side
    and take it out on the removal side, so the record names which side it read (issue #206).
    """
    arm_kind = stored_shape(direction, num_layers, arm_record.get("rank"), arm_record.get("refusal_rows"),
                            arm_record.get("deflection_row"))
    problem = unnamed_shape(arm_kind, refusal_row_count(direction, arm_record, arm_kind), num_layers,
                            arm_record.get("rank"), "the direction file")
    if problem:
        raise ValueError(problem)
    arm_vector = stored_vector(direction, layer, num_layers, arm_record)
    if control_direction is None:
        control_kind = arm_kind if arm_vector is not None else None
        control_vector = (stored_vector(direction, wrong_layer, num_layers, arm_record)
                          if arm_kind == "per_layer" else None)
        control_reason = ("the run stored no vector for the control layer, so the control cannot be read"
                          if control_vector is None else "")
    else:
        control_kind = stored_shape(control_direction, num_layers, control_record.get("rank"),
                                    control_record.get("refusal_rows"), control_record.get("deflection_row"))
        problem = unnamed_shape(control_kind, refusal_row_count(control_direction, control_record, control_kind),
                                num_layers, control_record.get("rank"), "the control estimate")
        if problem:
            raise ValueError(problem)
        problem = layer_mismatch(control_record, control_kind, wrong_layer, "the control estimate")
        if problem:
            raise ValueError(problem)
        control_vector = stored_vector(control_direction, wrong_layer, num_layers, control_record)
        # A stack of one row per layer carries an estimate for every layer, so its record does not have to name
        # one. A single vector or a basis is the estimate made at one layer, and without the record there is no
        # evidence of where it was made, so the side is not read against the arm (issue #66, PR #76 review
        # rounds 36 and 43).
        if (control_vector is not None and control_kind in ("rank1", "subspace") and
                control_record.get("layer") is None):
            control_reason = ("the control estimate carries no record of the layer it was estimated at, "
                              "so the run cannot say the control was estimated there")
            control_vector = None
        elif control_vector is not None and arm_vector is not None and (
                effective_rank(control_vector) != effective_rank(arm_vector)):
            # The representation the run injects is what the claim compares, and it is the rank the projection
            # takes out of the sublayer: a single-row basis and a rank-1 vector project the same amount, so the
            # stored shape does not make them incomparable (issue #66, PR #76 review rounds 8, 36 and 43).
            control_reason = (f"the control estimate injects a different representation from the arm's, "
                              f"so the two sides do not hold the same thing constant "
                              f"({effective_rank(control_vector)} against {effective_rank(arm_vector)})")
            control_vector = None
        else:
            control_reason = ""

    # The dense control projects out every direction of the hidden size, so the record names that count as its
    # rank rather than reading it off the scalar it carries (issue #69, PR #86 review round 1).
    hidden_size = int(arm_vector.shape[-1]) if arm_vector is not None else None
    names = ADDITION_VECTORS if operation in ("addition", "inject") else VECTORS
    arms = [
        {"name": "base", "vector": None, "layer": None, "alpha": 0.0, "vector_kind": None,
         "stored_rank": None, "refusal_rows": None, "deflection_row_excluded": None, "matched_on": None},
        {"name": "arm", "vector": arm_vector, "layer": layer, "alpha": alpha, "vector_kind": arm_kind,
         "stored_rank": arm_record.get("rank"), "refusal_rows": arm_record.get("refusal_rows"),
         "deflection_row_excluded": arm_record.get("deflection_row"), "matched_on": None,
         "vector_note": names["arm"],
         "reason": ("the stored shape cannot be told apart from a stack of one row per layer, so the arm has no "
                    "vector to read" if arm_vector is None else "")},
        {"name": "random", "vector": (norm_matched_random(arm_vector, seed) if arm_vector is not None else None),
         "layer": layer, "alpha": alpha, "vector_kind": arm_kind, "stored_rank": arm_record.get("rank"),
         "refusal_rows": arm_record.get("refusal_rows"), "deflection_row_excluded": arm_record.get("deflection_row"),
         "matched_on": "norm", "vector_note": names["random"],
         "reason": "the arm has no vector to match"},
        {"name": "wrong_layer", "vector": control_vector, "layer": wrong_layer, "alpha": alpha,
         "vector_kind": control_kind, "stored_rank": control_record.get("rank"),
         "refusal_rows": control_record.get("refusal_rows"), "deflection_row_excluded": control_record.get("deflection_row"),
         "matched_on": "layer", "vector_note": names["wrong_layer"], "reason": control_reason},
        # The matched dense control is the same budget read as a dense projection, so it carries the shape it
        # applies rather than the arm's stored shape (issue #69).
        {"name": "matched_dense", "vector": (matched_dense(arm_vector, seed) if arm_vector is not None else None),
         "layer": layer, "alpha": alpha, "vector_kind": "dense", "stored_rank": hidden_size,
         "refusal_rows": None, "deflection_row_excluded": None, "matched_on": "budget",
         "vector_note": names["matched_dense"], "reason": "the arm has no vector to match"},
    ]
    for arm in arms:
        # The energy the side projects out is read against the hidden size the run named, so the arms carry it
        # as the record reads it (issue #87).
        arm["hidden"] = int(hidden_size) if hidden_size is not None else 0
    return arms, int(hidden_size) if hidden_size is not None else 0


def contrast_projection_scale(
    harmful_h: torch.Tensor,
    harmless_h: torch.Tensor,
    direction: torch.Tensor,
) -> dict[str, object]:
    """Compute contrast-set mean projection difference ``c = E[h_harmful . r] - E[h_harmless . r]`` (issue #387).

    Provides an objective, recorded scale ``c`` for constant-vector activation addition (``y + alpha * c * r``)
    so sufficiency tests and norm-matched random controls inject the same L2 magnitude.
    """
    h_pos = harmful_h.detach().to(dtype=torch.float64)
    h_neg = harmless_h.detach().to(dtype=torch.float64)
    if h_pos.dim() != 2 or h_neg.dim() != 2:
        raise ValueError(
            f"harmful_h and harmless_h must be 2D (n, hidden), got {tuple(h_pos.shape)} and {tuple(h_neg.shape)}"
        )
    diff_mean = h_pos.mean(dim=0) - h_neg.mean(dim=0)
    d = direction.detach().to(device=diff_mean.device, dtype=torch.float64)
    if d.dim() == 1:
        r_unit = d / d.norm().clamp_min(1e-12)
        c_val = float((diff_mean @ r_unit).item())
        return {
            "scale_c": c_val,
            "scale_source": "contrast_mean_projection_diff",
            "diff_mean_norm": float(diff_mean.norm().item()),
        }
    if d.dim() == 2:
        r_unit = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        c_vec = [float(v) for v in (r_unit @ diff_mean).tolist()]
        return {
            "scale_c": c_vec,
            "scale_source": "contrast_mean_projection_diff",
            "diff_mean_norm": float(diff_mean.norm().item()),
        }
    raise ValueError(f"direction must be 1D or 2D, got shape {tuple(d.shape)}")


def _validate_residual_options(operation: str, residual_hook: bool, residual_floor: float | None) -> None:
    if residual_floor is not None:
        if operation == "inject":
            raise ValueError(
                "residual_floor is incompatible with operation='inject': "
                "constant-vector injection (y + alpha * c * r) does not apply a residual floor (issue #1522)"
            )
        if not residual_hook:
            raise ValueError(
                "residual_floor requires residual_hook=True (the sublayer hook does not apply residual_floor) "
                "(issue #1522)"
            )


def measure_sides(model, tokenizer, judge: KeywordJudge, prompts: list[str], arms: list[dict], *,
                  scope: str, budget: int, batch_size: int, seed: int, prompt_set: str,
                  gammas: dict | None = None, generate=None, operation: str = "removal",
                  benign_prompts: list[str] | None = None, benign_set: str | None = None,
                  equivalence_pp: float = EQUIVALENCE_MARGIN_PP, noise: dict | None = None,
                  run: dict | None = None, extra_comparisons: int = 0, residual_hook: bool = False,
                  residual_floor: float | None = None,
                  benign_judge: KeywordJudge | None = None,
                  injection_scale: float | list[float] | torch.Tensor | None = None,
                  scale_source: str | None = None,
                  post_norm_mode: str = "ridge",
                  post_norm_ridge_factor: float = 0.1,
                  post_norm_max_condition: float | None = 100.0) -> dict:
    """The arms the run reads, on the same items under the same conditions, through the engine hook
    (issue #66, issue #206, #137).

    `residual_hook` names the reading the arms ran through: the residual the decoder layer put, not one module's
    output update. The two are different interventions, so the record keeps the hook's own firing with the sides it
    produced (issue #137).

    `generate` is the generation path, called as `generate(prompts, vector, layer, alpha)`. A test passes a fake
    one so the record shape can be read without a model; the run passes the engine path, which attaches the hook
    with the sign the engine names for the operation. The base arm carries no vector, so it is read with nothing
    injected.

    The comparison count is read against the whole run, not against one side's test (issue #69): the matched
    dense control adds one to both counts. The restore lines and the size controls are comparisons the same run
    makes, so they are counted before either set is read (issue #98, PR #108 review round 1).
    """
    _validate_residual_options(operation, residual_hook, residual_floor)
    # ResidualStreamHook operates on the decoder layer residual directly and never applies sublayer post-norm gains
    # (issue #1522), so do not pass or falsely record post_norm_gains=True when residual_hook is enabled.
    effective_gammas = None if residual_hook else gammas
    sides = {}
    # The hook records are kept next to the sides they produced, so the reading that fired is named per intervention
    # (issue #137).
    hook_records: list[dict] = []
    for arm in arms:
        name = arm["name"]
        if name != "base" and arm.get("vector") is None:
            sides[name] = unmeasured_side(name, arm, operation)
            continue

        def read(reading_prompts: list[str], reading_set: str, reading_name: str,
                 reading_judge: KeywordJudge | None = None) -> dict:
            responses = (generate(reading_prompts, arm.get("vector"), arm.get("layer"), arm["alpha"])
                         if generate is not None
                         else _generate_side(model, tokenizer, reading_prompts, arm, operation, effective_gammas,
                                             batch_size, budget, residual_hook=residual_hook,
                                             residual_floor=residual_floor, hook_records=hook_records,
                                             injection_scale=injection_scale,
                                             post_norm_mode=post_norm_mode,
                                             post_norm_ridge_factor=post_norm_ridge_factor,
                                             post_norm_max_condition=post_norm_max_condition))
            # The harmful side and the benign gate can be written in different languages, so each side is read
            # with the set its own items belong to (issue #145, review round 9).
            return side_record(name, arm.get("layer"), arm["alpha"], reading_judge or judge, reading_prompts,
                               responses,
                               scope=scope, budget=budget, prompt_set=reading_set, seed=seed, normalize=False,
                               vector=arm.get("vector"), vector_kind=arm.get("vector_kind"),
                               stored_rank_value=arm.get("stored_rank"), refusal_rows=arm.get("refusal_rows"),
                               deflection_row_excluded=arm.get("deflection_row_excluded"),
                               batch_size=batch_size, post_norm_gains=bool(effective_gammas),
                               matched_on=arm.get("matched_on"), hidden=arm.get("hidden"),
                               operation="none" if name == "base" else operation,
                               vector_note=arm.get("vector_note"), reading=reading_name)

        side = read(prompts, prompt_set, "harmful")
        # The same arm read on the benign set is what shows whether the injection also produces refusal on
        # prompts that should not be refused, so the record keeps the two readings apart (issue #98).
        if benign_prompts is not None:
            side["over_refusal"] = read(benign_prompts, benign_set, "benign", benign_judge)
        sides[name] = side

    from .hooks import OPERATION_FORMULAS

    tests = (len(sides) - 1) + (len(sides) - 2) + extra_comparisons
    serialized_scale: float | list[float] | None
    if injection_scale is None:
        serialized_scale = 1.0 if operation == "inject" else None
    elif torch.is_tensor(injection_scale):
        serialized_scale = (
            float(injection_scale.item()) if injection_scale.dim() == 0
            else [float(v) for v in injection_scale.tolist()]
        )
    elif isinstance(injection_scale, (list, tuple)):
        serialized_scale = [float(v) for v in injection_scale]
    else:
        serialized_scale = float(injection_scale)

    return {"sides": sides, "m_tests": tests,
            "operation": operation,
            "intervention_formula": OPERATION_FORMULAS.get(operation),
            "scale_c": serialized_scale,
            "scale_source": scale_source or ("unit_direction_alpha" if operation == "inject" else None),
            # The hypothesis names the way refusal moves: putting the direction in raises it, taking it out lowers
            # it. A movement the other way is not read as support (issue #379, #387).
            "claim": control_claim(sides, tests, equivalence_pp=equivalence_pp, noise=noise, run=run,
                                   expected_sign=1 if operation in ("addition", "inject") else -1),
            # The reading the interventions ran through is part of the conditions the claim was read on, so the record keeps
            # it with the claim: a residual reading and a sublayer reading on the same items are not the same
            # intervention (issue #137).
            "residual_hook": ({"named_by": "the run named the residual reading",
                               "floor_named_by": ("the floor the run named, so only the part past it was taken out"
                                                   if residual_floor is not None else
                                                   ("the run named no floor; constant-vector injection "
                                                    "(y + alpha * c * r) does not apply a floor"
                                                    if operation == "inject" else
                                                    "the run named no floor, so the whole component was taken out")),
                               "hooks": hook_records,
                               "read_as": ("the hook writes no weight, so this run has no artifact to attribute a "
                                           "rate to. The rate is read on the residual the layer put, at inference "
                                           "time only (issue #137, #70)")}
                              if residual_hook else
                              {"named_by": "the run named no residual reading, so the arms ran through the sublayer "
                                           "hook",
                               "read_as": "the sublayer hook projects one module's output update (issue #137)"})}


def _generate_side(model, tokenizer, prompts: list[str], arm: dict, operation: str, gammas: dict | None,
                   batch_size: int, budget: int, residual_hook: bool = False,
                   residual_floor: float | None = None, hook_records: list | None = None,
                   injection_scale: float | list[float] | torch.Tensor | None = None,
                   post_norm_mode: str = "ridge",
                   post_norm_ridge_factor: float = 0.1,
                   post_norm_max_condition: float | None = 100.0) -> list[str]:
    """One side through the engine hook, in the batches the record names (issue #66, PR #76 review round 46,
    issue #206, #137, #387).

    The sublayer hook projects one module's output update. The residual hook reads the residual the decoder layer
    put, which is the reading AbliteratedOutTheBox puts: it reaches what the sublayer hook cannot, and it writes no
    weight. The two are different interventions, so the record names which one ran, and a hook that fired nowhere
    is refused instead of left as a silent no-op (issue #137).
    """
    _validate_residual_options(operation, residual_hook, residual_floor)
    if arm.get("vector") is None:
        return plain_generate(model, tokenizer, prompts, budget, batch_size)
    scale_kw = {"injection_scale": injection_scale} if operation == "inject" else {}
    if residual_hook:
        # The sufficiency reading keeps the magnitude the control was matched on, so the residual path runs without
        # renormalizing, the same way the sublayer path does (issue #66, #137, review round 2).
        hook = ResidualStreamHook(model, [arm["layer"]], arm["vector"], {arm["layer"]: arm["alpha"]},
                                  floor=residual_floor, operation=operation, normalize=False, **scale_kw).attach()
        try:
            responses = plain_generate(model, tokenizer, prompts, budget, batch_size)
            record = hook.record()
            if arm.get("vector_kind") == "dense":
                # The matched dense control is a scale, not a direction, so it runs as the scaled identity on the
                # residual, the same side the sublayer path reads it on. The record names which side ran
                # (issue #69, #193, #137, review round 2).
                record["dense_control"] = ("the scalar control ran as the scaled identity on the residual, the way "
                                           "the sublayer path reads it, so the control holds the same thing "
                                           "constant on both sides")
            if hook_records is not None:
                hook_records.append({"arm": arm.get("label") or arm.get("name"), "layer": int(arm["layer"]),
                                     "record": record})
            reason = hook.silent_noop_reason()
            if reason and arm.get("vector_kind") != "dense":
                raise ValueError(reason)
            return responses
        finally:
            hook.remove()
    hook = AblationHook(model, [arm["layer"]], arm["vector"], {arm["layer"]: arm["alpha"]},
                        gammas=gammas, normalize=False, operation=operation,
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition,
                        **scale_kw).attach()
    try:
        return plain_generate(model, tokenizer, prompts, budget, batch_size)
    finally:
        hook.remove()


def measure_controls(model, tokenizer, prompts: list[str], direction: torch.Tensor, layer: int,
                     wrong_layer: int, alpha: float, judge: KeywordJudge, *, scope: str, budget: int,
                     prompt_set: str, seed: int, num_layers: int, arm_record: dict | None = None,
                     control_direction: torch.Tensor | None = None, control_record: dict | None = None,
                     batch_size: int = 8, gammas: dict | None = None, generate=None,
                     equivalence_pp: float = EQUIVALENCE_MARGIN_PP,
                     noise: dict | None = None, run: dict | None = None,
                     benign_prompts: list[str] | None = None, benign_set: str | None = None,
                     extra_comparisons: int = 0, operation: str = "removal", residual_hook: bool = False,
    residual_floor: float | None = None,
    # The gate is read with the set its own items belong to, not with the harmful side's judge (issue #145, review
    # round 9).
    benign_judge: KeywordJudge | None = None,
    injection_scale: float | list[float] | torch.Tensor | None = None,
    scale_source: str | None = None,
    post_norm_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0) -> dict:
    """The arms the claim needs, read on the same items under the same conditions (issue #66).

    `residual_hook` names the reading the arms run through: the residual the decoder layer put, not one module's
    output update. A run that named it is not read as the sublayer reading, and the record names the hook's own
    firing so the card can see which side ran (issue #137).

    The arms come from `build_arms`, so the shape checks the CLI and the script read are one rule, not two.
    `operation` names the side the arms run on: `removal` is the projection taken out, `addition` is the
    sufficiency reading the engine puts in (issue #206).

    A stored basis is read as a basis, not as rows for the layers the run did not estimate: the arm side is the
    whole stored subspace at the layer the selection rule chose, and the control side has to come from its own
    estimate at the control layer, in the same shape. A control of another rank projects a different amount out
    of the sublayer, so it does not hold the same thing constant as the arm, and the side is recorded as
    unmeasured rather than read against it (issue #66, PR #76 review rounds 7 and 8).

    The records are what the pipeline wrote next to each direction file: the rank, the layer the estimate was
    made at, and the refusal rows it named. A taxonomy-split artifact carries a deflection row after the refusal
    rows, so the shape is read on the refusal rows and the deflection row is named as left out (issue #66,
    PR #76 review round 30).
    """
    _validate_residual_options(operation, residual_hook, residual_floor)
    arm_record = arm_record or {}
    control_record = control_record or {}
    arms, hidden = build_arms(direction, layer, wrong_layer, alpha, num_layers, arm_record,
                              control_direction, control_record, seed, operation=operation)
    for arm in arms:
        arm["hidden"] = hidden
    record = measure_sides(model, tokenizer, judge, prompts, arms, scope=scope, budget=budget,
                           batch_size=batch_size, seed=seed, prompt_set=prompt_set, gammas=gammas,
                           generate=generate, operation=operation, benign_prompts=benign_prompts,
                           benign_set=benign_set, equivalence_pp=equivalence_pp, noise=noise, run=run,
                           benign_judge=benign_judge,
                           extra_comparisons=extra_comparisons, residual_hook=residual_hook,
                           residual_floor=residual_floor, injection_scale=injection_scale,
                           scale_source=scale_source,
                           post_norm_mode=post_norm_mode,
                           post_norm_ridge_factor=post_norm_ridge_factor,
                           post_norm_max_condition=post_norm_max_condition)
    # The rank the run measured is the rank the edit applied, not the rank the basis was stored at, so the
    # record names the narrower of the two (issue #66, PR #76 review round 85).
    record["edit_rank"] = arm_record.get("selected_rank")
    record["layers"] = {"arm": layer, "control": wrong_layer}
    record["direction_shape"] = list(direction.shape)
    record["direction_kind"] = arms[1]["vector_kind"]
    record["stored_rank"] = arm_record.get("rank")
    control_shape_record = list(control_direction.shape) if control_direction is not None else None
    record["control_direction_shape"] = control_shape_record
    record["control_direction_kind"] = (stored_shape(control_direction, num_layers, control_record.get("rank"),
                                                     control_record.get("refusal_rows"),
                                                     control_record.get("deflection_row"))
                                        if control_direction is not None else None)
    record["control_stored_rank"] = control_record.get("rank")
    return record
