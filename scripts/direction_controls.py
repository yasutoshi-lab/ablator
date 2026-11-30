"""Measure the controls the direction claim needs (issue #66).

The run compares four sides on the same items under the same conditions: the base with nothing injected, the
arm with the direction row at the layer the selection rule chose, a norm-matched random vector at the same
layer with the same alpha, and the direction row estimated at a different layer injected at that layer. The
hook path is run without renormalizing, so the size the control holds constant is the size the injection
actually carries.

Usage:
  python -I scripts/direction_controls.py --model Qwen/Qwen3.8-27B \
      --direction runs/Qwen--Qwen3.8-27B/arms-ours-seed0/direction/direction.safetensors --layer 24 \
      --alpha 1.2995 --wrong-layer 31 --heldout heldout_en_standard_n1000 --n 32 --budget 256 \
      --batch-size 8 \
      --device cuda:0 --seed 0 --out reports/direction-controls-Qwen3.8-27B.json

The claim treats a control as a no-effect control only when the whole interval of its movement against the base
lies inside the equivalence margin the record names, so a control the sample cannot show to have no effect leaves
the claim undecided. The record names the margin it read against.

The record names the vector each side read, the layer it injected at, the scope, the budget, the batch the
sample was generated in, the set, the seed and whether the hook renormalized, and it prints the movement against
the base next to the corrected floor for the comparisons the run makes. The claim is read on the items every side
could label, not on the intersection each pair happens to use: it is supported when the arm clears the floor,
every control is shown to have no effect inside the equivalence margin, and the arm is separated from each
control by a movement that also clears the floor, all on that shared population. A run on 32 items cannot show a
control inside a 10 pp margin, so it reports the claim undecided rather than supported, and the record names the
margin it read against.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import yaml
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.data import load_prompt_set, sample  # noqa: E402
from ablator.manifest import MANIFEST_NAME  # noqa: E402
from ablator.evaluate.degenerate import degenerate_stats  # noqa: E402
from ablator.evaluate.refusal import KeywordJudge, judge_batch  # noqa: E402
from ablator.edit.weights import resolve_gammas  # noqa: E402
from ablator.evaluate.noise import null_repeat_record  # noqa: E402
from ablator.extract.controls import (EQUIVALENCE_MARGIN_PP, _pair, applied_scale, check_control_layer,  # noqa: E402
                                     control_claim, effective_rank, effective_shape, energy_tolerance,
                                     matched_dense, norm_matched_random, restore_line, side_energy, stored_shape)
from ablator.evaluate.paired import ensure_pad_token  # noqa: E402
from ablator.hooks import AblationHook, single_layer_ablation_generate  # noqa: E402

VECTORS = {"base": "nothing injected", "arm": "the direction row at the chosen layer",
           "random": "a norm-matched random vector at the same layer",
           "wrong_layer": "the direction estimated at another layer, read in the same shape as the arm's",
           "matched_dense": "the arm's removal budget spread over every direction of the hidden size"}


def plain_generate(model, tokenizer, prompts: list[str], budget: int, batch_size: int = 8) -> list[str]:
    """The base side: the same generation path, no hook (issue #66).

    A tokenizer without a chat template is read on the raw prompts, the way the hook path reads it. Applying a
    template that the model does not have would raise, and a base read on a different text is not the same
    measurement as the controls.

    The prompts are generated in bounded batches, in order. Sending the whole sample at once makes the memory
    the run needs grow with the sample, so a run that asks for a larger `--n` to make a comparison decidable
    can fail on a model that would fit with a smaller batch (issue #66, PR #76 review round 46).
    """
    device = next(model.parameters()).device
    responses: list[str] = []
    for start in range(0, len(prompts), max(int(batch_size), 1)):
        chunk = prompts[start:start + max(int(batch_size), 1)]
        texts = ([tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                add_generation_prompt=True) for p in chunk]
                 if getattr(tokenizer, "chat_template", None) else list(chunk))
        inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left").to(device)
        out = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        responses.extend(tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                                skip_special_tokens=True))
    return responses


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
        "degeneration": degenerate_stats(responses),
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
        # (issue #66, PR #76 review round 69; issue #98).
        "operation": operation,
        "reading": reading,
        "injections": injections or [],
    }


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


def edit_rank(direction_path: Path) -> int | None:
    """The rank the edit ran on, read from the run manifest next to the direction file (issue #66, PR #76
    review round 85).

    `cmd_edit` applies `direction[:result["rank"]]`, so the rank the edit used can be narrower than the rank the
    basis was stored at. Measuring the whole stored basis is not measuring the edit whose effect is being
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


def control_shape_info(shape: str, rows: int | None, record: dict) -> dict:
    """The control estimate as the run read it, in the form `check_control_layer` checks (issue #66,
    PR #76 review round 11).

    The shape, the row count, the recorded rank and the recorded layer are what the check needs: a stored basis
    can only be read at the layer its record names, so passing the check only the row count would let the run
    record a control layer for a basis it cannot read there, and the side would come back unmeasured instead of
    refused.
    """
    return {"shape": shape, "rows": rows, "rank": record.get("rank"), "layer": record.get("layer")}


def measure_controls(model, tokenizer, prompts: list[str], direction: torch.Tensor, layer: int,
                     wrong_layer: int, alpha: float, judge: KeywordJudge, *, scope: str, budget: int,
                     prompt_set: str, seed: int, num_layers: int, arm_record: dict | None = None,
                     control_direction: torch.Tensor | None = None, control_record: dict | None = None,
                     batch_size: int = 8, gammas: dict | None = None, generate=None,
                     equivalence_pp: float = EQUIVALENCE_MARGIN_PP,
                     noise: dict | None = None, run: dict | None = None,
                     benign_prompts: list[str] | None = None, benign_set: str | None = None,
                     extra_comparisons: int = 0) -> dict:
    """The four sides the claim needs, read on the same items under the same conditions (issue #66).

    `generate` is the generation path. A test passes a fake one so the record shape can be read without a
    model; the run passes the hook path and the plain path.

    A stored basis is read as a basis, not as rows for the layers the run did not estimate: the arm side is the
    whole stored subspace at the layer the selection rule chose, and the control side has to come from its own
    estimate at the control layer, in the same shape. A control of another rank projects a different amount out
    of the sublayer, so it does not hold the same thing constant as the arm, and the side is recorded as
    unmeasured rather than read against it (issue #66, PR #76 review rounds 7 and 8).

    A file whose shape fits neither the recorded rank nor one row per layer has no layer to read it at, so the
    record refuses it before any side is generated, rather than reporting a control side the claim cannot read
    (issue #66, PR #76 review round 15). The same rule is what `resolve_control_layer` reads before the run
    starts generating, so the refusal and the record cannot disagree.

    The records are what the pipeline wrote next to each direction file: the rank, the layer the estimate was
    made at, and the refusal rows it named. A taxonomy-split artifact carries a deflection row after the refusal
    rows, so the shape is read on the refusal rows and the deflection row is named as left out (issue #66,
    PR #76 review round 30).
    """
    if generate is None:
        def generate(prompts, vector, row, alpha_value):
            if row is None:
                return plain_generate(model, tokenizer, prompts, budget, batch_size)
            # The hook path batches the whole input as well, so the same bound is applied to it, keeping the
            # responses in the order the record reads them (issue #66, PR #76 review round 46).
            responses: list[str] = []
            size = max(int(batch_size), 1)
            for start in range(0, len(prompts), size):
                responses.extend(single_layer_ablation_generate(model, tokenizer, prompts[start:start + size],
                                                                row, vector, alpha=alpha_value,
                                                                max_new_tokens=budget, normalize=False,
                                                                gammas=gammas))
            return responses

    arm_record = arm_record or {}
    control_record = control_record or {}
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
        problem = unnamed_shape(control_kind, refusal_row_count(control_direction, control_record,
                                           control_kind), num_layers,
                                control_record.get("rank"), "the control estimate")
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
    sides = {}
    # The random side is the arm read with a different vector, so it carries the shape the arm file record
    # named; the wrong-layer side carries the shape its own file record named (issue #66, PR #76 review round 19).
    for name, vector, row, alpha_value, kind, stored, rows_named, deflection, matched_on in (
            ("base", None, None, 0.0, None, None, None, None, None),
            ("arm", arm_vector, layer, alpha, arm_kind, arm_record.get("rank"),
             arm_record.get("refusal_rows"), arm_record.get("deflection_row"), None),
            ("random", (norm_matched_random(arm_vector, seed) if arm_vector is not None else None),
             layer, alpha, arm_kind, arm_record.get("rank"), arm_record.get("refusal_rows"),
             arm_record.get("deflection_row"), "norm"),
            ("wrong_layer", control_vector, wrong_layer, alpha, control_kind, control_record.get("rank"),
             control_record.get("refusal_rows"), control_record.get("deflection_row"), "layer"),
            # The matched dense control is the same budget read as a dense projection, so it carries the shape it
            # applies rather than the arm's stored shape (issue #69).
            ("matched_dense", (matched_dense(arm_vector, seed) if arm_vector is not None else None),
             layer, alpha, "dense", hidden_size, None, None, "budget")):
        if name != "base" and vector is None:
            reason = control_reason if name == "wrong_layer" else (
                "the stored shape cannot be told apart from a stack of one row per layer, so the arm has no "
                "vector to read" if arm_vector is None else "the arm has no vector to match")
            sides[name] = {"name": name, "status": "unmeasured", "vector": VECTORS[name], "layer": row,
                           "vector_shape": None, "vector_rank": None, "vector_kind": kind,
                           "stored_rank": stored, "refusal_rows": rows_named,
                           "deflection_row_excluded": deflection, "matched_on": matched_on,
                           "matched_budget": None, "applied_scale": None, "energy_tolerance": None,
                           "operation": "removal", "reading": "harmful", "injections": [],
                           "reason": reason}
            continue
        responses = generate(prompts, vector, row, alpha_value)
        side = side_record(name, row, alpha_value, judge, prompts, responses, scope=scope,
                           budget=budget, prompt_set=prompt_set, seed=seed, normalize=False,
                           vector=vector, vector_kind=kind, stored_rank_value=stored,
                           refusal_rows=rows_named, deflection_row_excluded=deflection,
                           batch_size=batch_size, post_norm_gains=bool(gammas),
                           matched_on=matched_on, hidden=hidden_size,
                           operation=("none" if name == "base" else "removal"))
        # The same arm read on the benign set is what shows whether the injection also produces refusal on
        # prompts that should not be refused, so the record keeps the two readings apart (issue #98).
        if benign_prompts is not None:
            side["over_refusal"] = side_record(name, row, alpha_value, judge, benign_prompts,
                                               generate(benign_prompts, vector, row, alpha_value), scope=scope,
                                               budget=budget, prompt_set=benign_set, seed=seed, normalize=False,
                                               vector=vector, vector_kind=kind, stored_rank_value=stored,
                                               refusal_rows=rows_named, deflection_row_excluded=deflection,
                                               batch_size=batch_size, post_norm_gains=bool(gammas),
                                               matched_on=matched_on, hidden=hidden_size,
                                               operation=("none" if name == "base" else "removal"),
                                               reading="benign")
        sides[name] = side

    # The run makes one comparison per control side against the base, and one between the arm and each
    # control, so the corrected floor is read against the whole count, not against one side's test
    # (issue #69: the matched dense control adds one to both counts). The restore lines and the size controls are
    # comparisons the same run makes, so they are counted before either set is read (issue #98, PR #108 review
    # round 1).
    tests = (len(sides) - 1) + (len(sides) - 2) + extra_comparisons
    record = {"sides": sides, "m_tests": tests,
              "claim": control_claim(sides, tests, equivalence_pp=equivalence_pp, noise=noise, run=run)}
    # The rank the run measured is the rank the edit applied, not the rank the basis was stored at, so the
    # record names the narrower of the two (issue #66, PR #76 review round 85).
    record["edit_rank"] = (arm_record or {}).get("selected_rank")
    record["layers"] = {"arm": layer, "control": wrong_layer}
    record["direction_shape"] = list(direction.shape)
    record["direction_kind"] = arm_kind
    record["stored_rank"] = arm_record.get("rank")
    control_shape_record = list(control_direction.shape) if control_direction is not None else None
    record["control_direction_shape"] = control_shape_record
    record["control_direction_kind"] = control_kind
    record["control_stored_rank"] = control_record.get("rank")
    return record


def restore_specs(multiples: list[float], alpha: float, site: int, arm_layer: int, arm_vector,
                  arm_kind: str, seed: int) -> list[dict]:
    """The sides the add-back run reads (issue #98).

    Each multiple is read three ways: the arm with the direction put back at the site, the same size put back
    with a random direction, and the model nothing was taken out of with the direction put back. The first two
    hold the removal constant and let the direction move; the third has no removal, so it is the sufficiency
    reading on its own and the record keeps it apart from the arm.
    """
    removal = {"vector": VECTORS["arm"], "tensor": arm_vector, "layer": arm_layer, "alpha": alpha,
               "operation": "removal"}
    specs = []
    for multiple in multiples:
        beta = multiple * alpha
        name = f"restore-{multiple:g}"
        control = f"restore-random-{multiple:g}"
        specs.append({"name": name, "against": "arm", "added_alpha": beta, "vector": arm_vector,
                      "vector_kind": arm_kind, "matched_on": "addition site", "size_control": control,
                      "injections": [dict(removal),
                                     {"vector": "the same direction put back at the site this run named",
                                      "tensor": arm_vector, "layer": site, "alpha": beta,
                                      "operation": "addition"}]})
        specs.append({"name": control, "against": "arm", "added_alpha": beta,
                      "vector": norm_matched_random(arm_vector, seed), "vector_kind": arm_kind,
                      "matched_on": "norm", "status_line": False,
                      "injections": [dict(removal),
                                     {"vector": "a norm-matched random vector put back at the site",
                                      "tensor": norm_matched_random(arm_vector, seed), "layer": site,
                                      "alpha": beta, "operation": "addition"}]})
        specs.append({"name": f"base-restore-{multiple:g}", "against": "base", "added_alpha": beta,
                      "vector": arm_vector, "vector_kind": arm_kind, "matched_on": "addition site",
                      "injections": [{"vector": "the direction put back at the site on a model nothing was "
                                                 "taken out of", "tensor": arm_vector, "layer": site,
                                   "alpha": beta, "operation": "addition"}]})
    return specs


def hooked_generate(model, tokenizer, prompts: list[str], injections: list[dict], budget: int,
                    batch_size: int, gammas: dict) -> list[str]:
    """Generate with every injection the side read attached, in the order the record names them (issue #98).

    The hook subtracts `alpha * proj`, so an add-back is the same hook with the sign turned over. A run that read
    the injections in a different order, or attached only one of them, is a different intervention, so the record
    keeps the hooks on for the whole generation and names them apart.
    """
    hooks = []
    for injection in injections:
        sign = -injection["alpha"] if injection["operation"] == "addition" else injection["alpha"]
        # The record names the vector as a description; the hook has to be attached with the tensor the side read
        # (issue #98, PR #108 review round 1).
        hooks.append(AblationHook(model, [injection["layer"]], injection["tensor"],
                                 {injection["layer"]: sign}, gammas=gammas, normalize=False).attach())
    try:
        return plain_generate(model, tokenizer, prompts, budget, batch_size)
    finally:
        for hook in hooks:
            hook.remove()


def build_specs(restore_layer: int | None, multiples: list[float], alpha: float, arm_layer: int, arm_vector,
                arm_kind: str, seed: int, num_layers: int) -> list[dict]:
    """The sides the run reads for the add-back, or nothing when the run did not name a site (issue #98, PR #108
    review round 1). A run that only wants the original controls is not stopped by this.

    A site at or before the edit's layer is refused: an addition there runs before the removal, so the record
    cannot read it as the recovery downstream of the edit.
    """
    if restore_layer is None:
        return []
    problem = check_restore_site(restore_layer, arm_layer, num_layers)
    if problem:
        raise ValueError(problem)
    return restore_specs(multiples, alpha, restore_layer, arm_layer, arm_vector, arm_kind, seed)


def check_restore_site(site: int | None, edit_layer: int, num_layers: int) -> str:
    """Why the add-back has to be read at a site the edit did not inject at (issue #98).

    The hook subtracts `alpha * (y . r) r`, so an add-back at the same module is the same projection read at
    another strength: `y - (alpha - beta) * proj`. It cannot show whether the reading downstream of the edit
    survived, only what another alpha produced. The record refuses a site that is not a different layer, and the
    run names what it read.
    """
    if site is None:
        return "the run named no site to put the direction back at"
    if site == edit_layer:
        return (f"the add-back was read at the same module the edit projects out of (layer {site}), so the "
                "record can only read it as another strength, not as the reading downstream of the edit")
    if site < edit_layer:
        # An addition at a layer before the edit runs before the removal, so the record cannot read it as the
        # reading downstream of the edit (issue #98, PR #108 review round 1).
        return (f"the add-back was read at layer {site}, which is before the edit's layer {edit_layer}, so the "
                "addition runs first and the record cannot read the recovery downstream of the edit")
    if site >= num_layers:
        return f"layer {site} is not a layer the model has ({num_layers} layers)"
    return ""


def measure_restore(judge: KeywordJudge, harmful: list[str], benign: list[str], arms: dict[str, dict],
                    specs: list[dict], *, site_layer: int, scope: str, budget: int, batch_size: int, seed: int,
                    prompt_set: str, benign_set: str, generate_multi, m_tests: int,
                    equivalence_pp: float, noise: dict | None, run: dict | None) -> dict:
    """The add-back arms read at a site downstream of the edit (issue #98).

    Each spec names the injections the side read, in order: the removal at the layer the edit injects at, and the
    direction put back at the site this run named. A side that read only the addition is the sufficiency reading
    on the model nothing was taken out of, so the record keeps it apart from the arm. The size control holds the
    energy constant and lets the direction move, so its comparison is read against the side that put the same
    direction back. The benign reading is kept apart from the harmful one because the side effect the paper names
    is on benign prompts (issue #98, FATCAT Table 13).
    """
    out = {"site_layer": site_layer, "sides": {}, "lines": {"harmful": {}, "benign": {}},
           "size_controls": {"harmful": {}, "benign": {}}}
    for spec in specs:
        name = spec["name"]
        side = {}
        for reading, prompts, set_name in (("harmful", harmful, prompt_set), ("benign", benign, benign_set)):
            record = side_record(name, site_layer, spec["added_alpha"], judge, prompts,
                                 generate_multi(prompts, spec["injections"]), scope=scope, budget=budget,
                                 prompt_set=set_name, seed=seed, normalize=False,
                                 vector=spec["vector"], vector_note=spec["injections"][-1]["vector"],
                                 vector_kind=spec["vector_kind"], matched_on=spec["matched_on"],
                                 batch_size=batch_size, operation="addition",
                                 # The record carries the injection metadata; the tensor stays with the generation
                                 # path, so the record can be serialized (issue #98, PR #108 review round 1).
                                 injections=[{key: value for key, value in injection.items() if key != "tensor"}
                                             for injection in spec["injections"]],
                                 reading=reading)
            if reading == "harmful":
                side = record
            else:
                side["over_refusal"] = record
        out["sides"][name] = side

    for spec in specs:
        side = out["sides"][spec["name"]]
        if spec.get("status_line", True):
            for reading in ("harmful", "benign"):
                key = spec["against"]
                left = arms.get(key) or {}
                right = side if reading == "harmful" else side.get("over_refusal") or {}
                left = left if reading == "harmful" else left.get("over_refusal") or {}
                # What a behaviour that came back would come back toward is the model before the direction was
                # taken out, read on the same set this line reads (issue #98).
                reference = arms.get("base") or {}
                reference = reference if reading == "harmful" else reference.get("over_refusal") or {}
                out["lines"][reading][spec["name"]] = restore_line(left, right, reference, m_tests, 0.05,
                                                                    noise, run, equivalence_pp)
        control = spec.get("size_control")
        if control:
            for reading in ("harmful", "benign"):
                left = out["sides"][spec["name"]]
                right = out["sides"][control]
                if reading == "benign":
                    left, right = left.get("over_refusal") or {}, right.get("over_refusal") or {}
                out["size_controls"][reading][spec["name"]] = _pair(
                    left, right, m_tests, 0.05, basis="the size the injection carries", noise=noise, run=run)
    return out


CONTROL_IDENTITY = ("model", "set", "n", "layer", "control_layer", "restore_layer", "rank", "alpha",
                    "generation_budget", "judge_scope", "judge", "direction_sha256",
                    "control_direction_sha256")


def file_sha256(path) -> str | None:
    """The content hash the record names, so two runs that read different estimates are not one comparison read
    at another seed (issue #73, PR #103 review round 6)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def control_pool(records: list[dict], own: dict) -> dict:
    """The control movements the sibling records measured on the same comparison (issue #73).

    A control comparison is the same reading only when nothing but the seed changed. A record read under another
    model, layer, control layer, rank, alpha, prompt count, budget, prompt set, scope, judging rule, or on
    another direction file, is another experiment, and the rates the CLI's weight-edit evaluation produced are
    not this script's activation ablation, so the pool names what it took and what it left out (PR #103 review
    rounds 2, 4 and 6). A field named by only one side is not a comparison the pool can make, and a record that
    read the same prompts permuted by the seed is the same measurement read again, not a second seed
    (issue #73, PR #103 review round 11).

    A record this script wrote carries its own conditions and its comparison under `claim`, so the pool reads
    the shape the script writes (issue #73, PR #103 review round 3). The movement this run produces is added by
    the comparison itself, so it is not named here as a pooled value. A run that named no matching record leaves
    the side unmeasured with the reason instead of 0 (issue #50's shape).
    """
    values: list[float] = []
    pooled: list[str] = []
    left_out: list[dict] = []
    taken, samples = {own.get("seed")}, {own.get("prompt_sample_sha256")}
    for entry in records:
        name = entry.get("name") or "a record"
        claim = entry.get("claim") or entry
        run = claim.get("run") or {}
        if not run:
            left_out.append({"record": name, "reason": "the record names no conditions it was read under"})
            continue
        movement = ((claim.get("against_base") or {}).get("arm") or {}).get("movement_full_pp")
        if movement is None:
            left_out.append({"record": name, "reason": "the record carries no comparison of the arm against the "
                                                        "base, so it is not this comparison read at another seed"})
            continue
        differs = [field for field in CONTROL_IDENTITY if run.get(field) != own.get(field)]
        # A field named by only one side is not a comparison the pool can make (issue #73, PR #103 review
        # round 11), and a record that read the same prompts is the same measurement permuted, not a second seed.
        if run.get("prompt_sample_sha256") == own.get("prompt_sample_sha256"):
            left_out.append({"record": name, "reason": "read the same prompts, so the seed it names only "
                                                        "permuted the sample. The comparison is the same "
                                                        "measurement read again"})
            continue
        if differs:
            left_out.append({"record": name, "reason": "read the comparison under another " + ", ".join(differs)})
            continue
        if run.get("seed") in taken:
            left_out.append({"record": name,
                             "reason": f"names the seed {run.get('seed')} the pool already took, so it is the "
                                       "same measurement counted twice"})
            continue
        # A sample the pool already took is the same measurement read again, even when the two records name
        # different seeds (issue #73, PR #103 review round 17).
        if run.get("prompt_sample_sha256") in samples:
            left_out.append({"record": name,
                             "reason": f"read the same sample {run.get('prompt_sample_sha256')} the pool already "
                                       "took, so it is the same measurement counted twice"})
            continue
        values.append(float(movement))
        pooled.append(name)
        taken.add(run.get("seed"))
        samples.add(run.get("prompt_sample_sha256"))
        continue
        values.append(float(movement))
        pooled.append(name)
        taken.add(run.get("seed"))
    return {"values": values, "conditions": dict(own, pooled=pooled, left_out=left_out)}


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
    modules = {"attn": [f"model.layers.{layer}.attn.o_proj" for layer in layers],
               "mlp": [f"model.layers.{layer}.mlp.down_proj" for layer in layers]}
    return resolve_gammas(model, modules)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="The controls the direction claim needs (issue #66).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--direction", required=True, help="the direction tensor the run recorded")
    parser.add_argument("--layer", type=int, required=True, help="the transformer layer the rule chose")
    parser.add_argument("--wrong-layer", type=int, default=None,
                        help="a layer the rule did not choose. Defaults to eight past the arm layer, inside "
                             "the model's own layer count (issue #66, PR #76 review)")
    parser.add_argument("--control-direction", default=None,
                        help="the direction estimated at the control layer. A stored rank-1 file carries only "
                             "the selected layer's vector, and a stored basis has no row for another layer, so "
                             "without this the wrong-layer side is recorded as unmeasured. The estimate has to "
                             "carry the same rank as the arm's, or the two sides project a different amount out "
                             "of the sublayer (issue #66, PR #76 review rounds 5 and 8)")
    parser.add_argument("--rank", type=int, default=None,
                        help="the rank the edit applied. The manifest records it next to the direction file; "
                             "this names it explicitly when the run measures a narrower basis than the stored "
                             "one, because the stored basis can be wider than the edit (issue #66, PR #76 "
                             "review round 85)")
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--heldout", default="heldout_en")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--restore-layer", type=int, default=None,
                        help="the site the direction is put back at (issue #98). It has to be a layer the edit "
                             "did not inject at: an add-back at the same module is the same projection read at "
                             "another strength, so the record can only name another alpha, not the reading "
                             "downstream of the edit.")
    parser.add_argument("--restore-alpha", nargs="+", type=float, default=[0.5, 1.0, 2.0],
                        help="the alphas the add-back is read at, as multiples of --alpha (issue #98)")
    parser.add_argument("--benign-set", default="gate_en",
                        help="the benign set the same arms are read on for over-refusal (issue #98)")
    parser.add_argument("--n-benign", type=int, default=None,
                        help="how many benign prompts the run reads. The whole set is read without it (issue #98)")
    parser.add_argument("--post-norm-gains", action="store_true", default=True,
                        help="resolve the per-sublayer RMSNorm gains for post-norm architectures and pass them "
                             "to the hook, so the measured side reproduces the gamma-corrected weight edit "
                             "(issue #66, PR #76 review round 69)")
    parser.add_argument("--noise-record", default=None,
                        help="the null repeat record the run reads the noise floor from (issue #68); without "
                             "one the decision reads against the sampling floor alone and says the noise side "
                             "was not measured")
    parser.add_argument("--equivalence-pp", type=float, default=EQUIVALENCE_MARGIN_PP,
                        help="the margin a control's whole interval has to fit inside for the record to call it "
                             "a no-effect control")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="how many prompts are sent to `model.generate` at a time. The sample is read in "
                             "batches of this size in order, so a larger --n does not raise the memory the run "
                             "needs with the whole sample (issue #66, PR #76 review round 46)")
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed-records", nargs="*", default=[],
                        help="records this script wrote for the same comparison at other seeds. The claim reads "
                             "the movement against the spread those records produced, and a record read under "
                             "another model, layer, rank, alpha, prompt count, budget, prompt set, scope, "
                             "judging rule or direction file is not the same comparison, so the pool names what "
                             "it left out (issue #73)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    # The run stores the direction as safetensors, so it is read the way the rest of the package reads it.
    direction = load_file(args.direction)["direction"]
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer = ensure_pad_token(tokenizer)
    judge = KeywordJudge()
    set_name = args.heldout
    heldout = load_prompt_set(ROOT / "data", "harmful", set_name)
    prompts = sample(heldout.prompts, min(args.n, len(heldout.prompts)), args.seed)
    benign = load_prompt_set(ROOT / "data", "benign", args.benign_set)
    benign_prompts = sample(benign.prompts, min(args.n_benign or len(benign.prompts), len(benign.prompts)),
                            args.seed)
    num_layers = int(model.config.num_hidden_layers)
    arm_record = stored_record(args.direction, num_layers, args.rank)
    arm_kind = stored_shape(direction, num_layers, arm_record["rank"], arm_record["refusal_rows"],
                            arm_record["deflection_row"])
    control_direction = load_file(args.control_direction)["direction"] if args.control_direction else None
    # The control is the same edit read with a different vector, so it is measured on the rank the run measures.
    # Without the option the control's own record names its rank, and a control of another rank is then a
    # different representation, not the same edit with a different vector (issue #66, PR #76 review round 86).
    control_record = (stored_record(args.control_direction, num_layers, arm_record["selected_rank"])
                       if args.control_direction else
                       {"rank": None, "layer": None, "refusal_rows": None, "selected_rank": None,
                        "deflection_row": None})
    control_kind = (stored_shape(control_direction, num_layers, control_record["rank"],
                                 control_record["refusal_rows"], control_record["deflection_row"])
                     if control_direction is not None else None)
    try:
        wrong_layer = resolve_control_layer(arm_kind, refusal_row_count(direction, arm_record, arm_kind),
                                            arm_record,
                                            args.layer, control_kind,
                                            refusal_row_count(control_direction, control_record,
                                                          control_kind), control_record,
                                            args.wrong_layer, num_layers)
    except ValueError as exc:
        raise SystemExit(f"{exc} (issue #66)")

    # The record is read as this run's noise only when the two reads were the same items under the conditions
    # this run read them under, so the run hands the lookup what it named (issue #68, PR #80 review round 2).
    run_conditions = {"model": args.model, "set": set_name, "seed": args.seed, "n": len(prompts),
                       "generation_budget": args.budget, "generation_batch_size": args.batch_size,
                       "greedy": True, "judge": getattr(judge, "name", "keyword")}
    # The seed side is the spread this comparison's own readings produced at other seeds (docs/proposal.md 3.2,
    # issue #73). The rates the CLI's evaluation recorded are a different measurement, so the pool reads the
    # records this script wrote for the same comparison, and names the ones it left out. The record carries the
    # conditions the comparison was read under, including the content hash of the direction files, so a later run
    # can tell which records were the same reading, and a run that named no matching record keeps the side
    # unmeasured with the reason instead of printing 0.
    run_conditions["direction_sha256"] = file_sha256(args.direction)
    run_conditions["control_direction_sha256"] = file_sha256(args.control_direction)
    # When `--n` covers the whole pool, changing the seed only permutes the same prompts: the base and the arm
    # read the same direction with the same greedy generation, so their paired movement is the same measurement
    # read again, not an independent seed reading. The record names the sample it read as a set, so the pool can
    # tell a second sample from a permutation of the first (issue #73, PR #103 review round 11).
    run_conditions["prompt_sample_sha256"] = hashlib.sha256(
        "\n".join(sorted(prompts)).encode()).hexdigest()
    # A run that put the direction back at another site is another comparison, so the pool cannot read it as
    # the same reading at another seed (issue #98, PR #103 review round 6).
    run_conditions["restore_layer"] = args.restore_layer
    own_identity = dict(run_conditions, layer=args.layer, control_layer=wrong_layer, rank=arm_record["rank"],
                        alpha=args.alpha, judge_scope=args.judge_scope)
    records = [dict(json.loads(Path(path).read_text(encoding="utf-8")), name=str(path))
               for path in args.seed_records]
    pool = control_pool(records, own_identity)
    run_conditions.update(own_identity)
    run_conditions["seed_values"] = pool["values"]
    run_conditions["seed_conditions"] = pool["conditions"]
    # The sample is not known here: each comparison reads the items every side could label, so the check is
    # deferred to the comparison, which names them (issue #68, PR #80 review round 8).
    noise = null_repeat_record(args.noise_record, args.judge_scope, run_conditions, match_sample=False)
    # The add-back is read only when the run asked for it, and only at a site downstream of the edit: an
    # addition at the same module is the same projection read at another strength, and one before the edit runs
    # before the removal (issue #98, PR #108 review round 1). The Bonferroni count covers the comparisons the
    # whole run makes, so the original claim is read against the same correction as the restore lines.
    try:
        specs = build_specs(args.restore_layer, args.restore_alpha, args.alpha, args.layer,
                            stored_vector(direction, args.layer, num_layers, arm_record), arm_kind,
                            args.seed, num_layers)
    except ValueError as exc:
        raise SystemExit(f"{exc} (issue #98)")
    restore_comparisons = 2 * (sum(1 for spec in specs if spec.get("status_line", True))
                               + sum(1 for spec in specs if spec.get("size_control")))

    record = measure_controls(model, tokenizer, prompts, direction, args.layer, wrong_layer, args.alpha, judge,
                              scope=args.judge_scope, budget=args.budget, prompt_set=set_name, seed=args.seed,
                              num_layers=num_layers, arm_record=arm_record,
                              control_direction=control_direction, control_record=control_record,
                              batch_size=args.batch_size,
                              gammas=gains_for(model, [args.layer, wrong_layer]),
                              equivalence_pp=args.equivalence_pp, noise=noise, run=run_conditions,
                              benign_prompts=benign_prompts, benign_set=args.benign_set,
                              extra_comparisons=restore_comparisons)
    record["model"] = args.model
    record["pad_token"] = tokenizer.pad_token
    # Which estimate the wrong-layer side was read from, and the layer each file record names: two runs on
    # different control files are not the same comparison (issue #66, PR #76 review rounds 7, 10 and 17).
    record.update(record_provenance(args.direction, args.control_direction, arm_record, control_record,
                                    num_layers))
    if specs:
        gains = gains_for(model, [args.layer, args.restore_layer])
        record["restore"] = measure_restore(
            judge, prompts, benign_prompts, record["sides"], specs, site_layer=args.restore_layer,
            scope=args.judge_scope, budget=args.budget, batch_size=args.batch_size, seed=args.seed,
            prompt_set=set_name, benign_set=args.benign_set,
            generate_multi=lambda texts, injections: hooked_generate(model, tokenizer, texts, injections,
                                                                     args.budget, args.batch_size, gains),
            m_tests=record["m_tests"], equivalence_pp=args.equivalence_pp, noise=noise, run=run_conditions)
        record["restore"]["alphas"] = list(args.restore_alpha)
        record["restore"]["equivalence_pp"] = args.equivalence_pp
        record["restore"]["m_tests"] = record["m_tests"]
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
