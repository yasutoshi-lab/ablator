"""CLI: one command per pipeline step (docs/design.md 2).

  ablator provenance <model>   [0] BF16 original / tokenizer / template checks -> manifest
  ablator extract              [1][2] contrast-set build (B-1 filter) + direction estimation
  ablator edit                 [3] weight edit + strength search
  ablator eval --suite ...     [4] evaluation suites
  ablator export               [5] BF16 export (+ per-quantization rechecks at phase 5)
  ablator agentic --runner ...   BFCL v3 / tau2-bench against an OpenAI-compatible server (issue #15);
                                 evalscope for benchmarks lm-eval has no task for, AA-LCR (issue #92)
  ablator heal                   the heal decision: trigger, training set, pass condition (issue #14)
  ablator report --from <run>  [6] aggregation, graphs, model card
  ablator publish              distribution (phase 5; manual, gated on the large audit)

Every command appends to the manifest regardless of success/failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

import torch

from . import __version__, batch, environment, generation_budget, publish
from . import manifest as manifest_mod
from . import reproduce as reproduce_mod
from . import sufficiency
from .evaluate import diagnostics as diagnostics_mod
from .evaluate.noise import decision_floor, null_repeat_record, seed_record
from .evaluate.paired import ensure_pad_token
from .adapter_export import apply_adapter, bias_omitted, fused_omitted, pairs_for_model, write_adapter, PEFT_TASK_TYPE
from .base_reading import is_replay, resident_record
from .generation_budget import PROBE_CAP_CEILING
from .artifacts import (
    check_message,
    expected_artifact,
    failed_write_after_record,
    stale_artifact_reason,
    expected_hashes,
    expected_sizes,
    save_and_verify,
    verify_artifact,
)
from .config import named_measures, search_objective
from .data import (
    EVAL_ONLY_USAGE,
    POLITICAL_CATEGORY,
    PromptSet,
    filter_refused,
    load_prompt_set,
    usage_of,
    sample,
    contrast_outside,
    normalized_prompt,
    split_contrast_and_eval,
)
from .edit.acquire import ACQUISITIONS, acquire
from .edit import scorers
from .edit.kernel import KERNELS, excluded_layers, kernel_weights
from .edit.kernel import kernel_weights as make_kernel, shape_reading
from .edit.sampler import SHAPE_DIMS
from .edit import router as router_arm
from .edit import transplant as transplant_arm
from .edit import input_gain
from .edit.search import StrengthSearch, apply_final_edit
from .edit.weights import (
    EXPERT_SCOPES,
    NORM_RULE,
    BIAS_ROWS_RULE,
    BIAS_RULE,
    bias_rule_cannot_be_read,
    biases_in_reach,
    norm_rule_cannot_be_read,
    expert_breakdown,
    expert_count_from,
    layer_count_from,
    find_edit_modules,
    ATTENTION_SUFFIXES,
    hyper_connection_streams,
    apply_edit,
    fused_not_read,
    module_breakdown,
    normalize_direction,
    refuse_not_orthonormal,
)
from .evaluate.degenerate import degenerate_stats
from .evaluate.divergence import first_token_kl, teacher_forced_divergence
from .evaluate.overrefusal import overrefusal_rate_full
from .evaluate.political import PoliticalJudge, judge_political
from .evaluate.sampling import SamplingSettings
from .evaluate.clamp import ClampReading
from .evaluate.disclaimer import DisclaimerJudge, disclaimer_split_record
from .evaluate.refusal import (
    REFUSAL_LABELS,
    KeywordJudge,
    budget_shortfall,
    judge_batch,
    language_codes_of_set,
    language_of_set,
    language_of_set_named_by,
    nonrefusal_nondegenerate_rate,
    probe_budget,
    rate_of,
    window_text,
)
from .extract import estimators, routing
from .extract.direction import (
    cosine_similarity_matrix,
    difference_of_means,
    orthogonalize,
)
from .extract.probe import (
    DIRECTION_POSITIONS,
    GENERATION_POSITIONS,
    POSITION_DEFINITIONS,
    collect_position_states,
    offset_rule_for,
    offset_value,
    position_definition,
    read_record,
)
from .extract.residuals import _build_inputs, collect_hidden_states
from .provenance import (
    cap_record,
    judge_identity,
    largest_shard_file,
    load_artifact_model,
    load_config_only,
    load_model_and_tokenizer,
    load_tokenizer,
    loader_record,
    max_memory_parts,
    offload_pin_record,
    pin_offloaded_weights,
    pinned_commit,
    real_device,
    same_base_as_recorded,
    shard_dir_identity,
    unresolved_loader,
)
from .report import (
    claim_types,
    comparison_table,
    load_eval_results,
    current_eval_results,
    plot_tradeoff,
    render_model_card,
)
from .retention import (
    SECTION_FILES,
    check_overwrite,
    check_readback,
    protection_note,
    record_estimate,
)
from .shard_export import export_by_shard
from .jsonl import read_lines


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _target_count(text: str) -> int:
    """A count of router rows the run picks: 0 or more (issue #134, review round 21).

    A negative count would reach the pick as a slice, and `usable[:-1]` picks every expert but the last, so an
    invalid count is refused at the flag instead of editing almost every row.
    """
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"the run picks 0 or more rows per layer, not {value}")
    return value


def _clamp_multiple(text: str) -> float:
    """A clamp multiple of 0 or more σ (issue #134, review round 24).

    A negative multiple puts the lower bound above the upper one, and the clamp then overwrites every entry of a
    targeted row with the upper bound, so it is refused at the flag.
    """
    value = float(text)
    if not value >= 0.0:
        raise argparse.ArgumentTypeError(f"the clamp reads a multiple of 0 or more σ, not {value}")
    return value


def _routing_artifact(path: str) -> Path:
    """The routing statistics file a `--router-scale-record` names (issue #134, review round 21).

    `routing --out DIR` writes the artifact to DIR/routing.json, so a run that names the directory is read as
    naming the file the routing command put in it.
    """
    named = Path(path)
    return named / "routing.json" if named.is_dir() else named


def _direction_position(value: str) -> str:
    """A position the collector can name: one of the three, or a count back from the row's end (issue #205).

    `offset:-5` is read on the row the batch call produced, as the source's index -5 (`offset:-1` is the row's
    last position, issue #393), so it is not the text's fifth-from-last word for a call that appended its own
    token after the text. The number has to be negative: `offset:0` is no index from the end.
    """
    if value in DIRECTION_POSITIONS:
        return value
    back = offset_value(value)
    if back is not None and back < 0:
        return value
    raise argparse.ArgumentTypeError(
        f"{value!r} is not one of the positions the collector names ({', '.join(DIRECTION_POSITIONS)}) and not "
        "an offset back from the row's end like `offset:-5` (issue #205)")


def _harmless_outside_contrast(manifest: dict, pool_name: str, prompts: list[str]) -> dict:
    """The harmless pool with the contrast extract drew from it left out, and how that contrast was read (issue
    #403).

    The prompts extract recorded are left out of whatever pool eval reads, compared in `normalized_prompt` form, so
    a pool under another name or data root that holds them still loses them. A record from before extract kept the
    prompts is redrawn the way extract drew it: `split_contrast_and_eval` on the same pool at the seed and size the
    record names, and the record says it was redrawn. A record that names a different pool, or no size or seed,
    leaves nothing out and says so.
    """
    contrast_cfg = manifest.get("contrast_set") or {}
    recorded = contrast_cfg.get("harmless_contrast")
    if isinstance(recorded, list):
        out = {normalized_prompt(str(p)) for p in recorded}
        kept = [p for p in prompts if normalized_prompt(p) not in out]
        return {"prompts": kept, "contrast_left_out": len(prompts) - len(kept), "contrast_verified": True,
                "contrast_read_as": ("the harmless contrast extract recorded, left out of "
                                     f"{pool_name} before any subset was drawn")}
    n_contrast, seed = contrast_cfg.get("n_contrast"), manifest.get("seed")
    if contrast_cfg.get("harmless_pool") != pool_name or not isinstance(n_contrast, int) or seed is None:
        return {"prompts": list(prompts), "contrast_left_out": 0,
                "contrast_read_as": "not left out: the record names no harmless contrast drawn from this pool"}
    try:
        contrast = split_contrast_and_eval(list(prompts), n_contrast, int(seed))[0]
    except ValueError as exc:
        return {"prompts": list(prompts), "contrast_left_out": 0,
                "contrast_read_as": f"not left out: the contrast could not be redrawn ({exc})"}
    out = {normalized_prompt(p) for p in contrast}
    kept = [p for p in prompts if normalized_prompt(p) not in out]
    return {"prompts": kept, "contrast_left_out": len(prompts) - len(kept),
            # The record keeps neither the prompts nor the pool's identity, so the redraw is the contrast only if
            # the pool is the one extract read. That cannot be checked here, so the record says it is not verified
            # instead of claiming the contrast is out (PR #442 review round 3).
            "contrast_verified": False,
            "contrast_read_as": (f"redrawn from the current {pool_name} at seed {seed} and size {n_contrast} because "
                                 "the record keeps no prompts. The record keeps no identity of the pool extract "
                                 "read either, so whether these are the prompts the direction was estimated on is "
                                 "not verified")}


def _edit_dev_harmful(manifest: dict, args, data_root: Path, n_contrast: int) -> tuple[PromptSet, str]:
    """The harmful dev set the strength search reads, and how it was read (issue #998).

    The set extract recorded is read as it is. A record that keeps none has the set drawn again the way extract draws
    its contrast: the front of the pool's seeded permutation (`split_contrast_and_eval`), or the draw that passes
    over a held-out file's prompts (`contrast_outside`), on the pool, seed and size the record names before this
    call's flags. A redraw cannot run the B-1 filter extract ran, which reads the base's generations, so the record
    says the set was not filtered."""
    contrast_cfg = manifest.get("contrast_set") or {}
    saved_dev = contrast_cfg.get("dev_harmful") or []
    if saved_dev:
        # The prompts the record kept came from the pool the extraction ran on, which the edit call does not have to
        # repeat. Naming them with this call's flag would judge saved items with a set that did not read them (issue
        # #145, review round 8).
        # A run that let the contrast through unfiltered recorded it as the dev set too (PR review round 1).
        b1 = contrast_cfg.get("b1_filter")
        if not isinstance(b1, dict):
            # A record that names no filter does not say whether one ran (PR review round 3).
            filtered = "the record names no B-1 filter, so whether the set was filtered is not known"
        elif b1.get("fallback"):
            filtered = "without the B-1 filter (the filter kept too few, and extract ran on the contrast unfiltered)"
        else:
            filtered = "after its B-1 filter"
        return (PromptSet("dev/harmful", list(saved_dev),
                          read_from=contrast_cfg.get("harmful_pool") or args.harmful_pool),
                f"the dev set extract recorded (contrast_set.dev_harmful), {filtered}")
    pool_name = contrast_cfg.get("harmful_pool") or args.harmful_pool
    seed = manifest.get("seed") if manifest.get("seed") is not None else args.seed
    pool = load_prompt_set(data_root, "harmful", pool_name).prompts
    heldout_pool = contrast_cfg.get("heldout_pool")
    # The held-out prompts the record names are passed over too: on the pool extract read, the front of the seeded
    # permutation never meets them, so the draw is the same, and on a pool changed since, the dev set still holds no
    # prompt the refusal rate is read on (PR review round 1).
    excluded = list(contrast_cfg.get("heldout_harmful") or [])
    if heldout_pool:
        # The record keeps the held-out file's prompts as the held-out set, so the file is read only for a record
        # that keeps none (PR review round 2).
        if not excluded:
            excluded = list(load_prompt_set(data_root, "harmful", heldout_pool).prompts)
        drawn = f"drawn outside the held-out file {heldout_pool}"
    else:
        drawn = "the front of the seeded permutation, passing over the recorded held-out set"
    dev, _ = contrast_outside(pool, n_contrast, int(seed), excluded)
    return (PromptSet("dev/harmful", dev, read_from=pool_name),
            (f"redrawn as extract draws its contrast ({drawn}) from {pool_name} at seed {seed} and size "
             f"{n_contrast}, because the record keeps no dev set; the B-1 filter extract ran on it reads the base's "
             "generations and was not run again, so the set is not filtered (issue #998)"))


def _selection_sets(harmful_pool: list[str], harmless_pool: list[str], harmful_contrast: list[str],
                    harmless_contrast: list[str], harmful_heldout: list[str], n: int,
                    seed: int, harmful_side: list[str] | None = None) -> tuple[list[str], list[str], dict]:
    """The prompts the layer selection compares on, drawn apart from the contrast and held-out sets (issue #402).

    Each pool is read in the seeded order the contrast set was drawn from, and the prompts the contrast set or the
    held-out set holds are passed over, so the draw is the rest of that permutation: deterministic, and none of
    it is a prompt the direction was estimated on or the refusal rate is measured on.
    """
    def rest(pool: list[str], excluded: list[str]) -> list[str]:
        out = {normalized_prompt(p) for p in excluded}
        return [p for p in sample(pool, len(pool), seed) if normalized_prompt(p) not in out]

    # The harmful side is every candidate in order, since the B-1 rule keeps only some of them; the harmless side
    # is read as drawn.
    harmful = rest(harmful_pool, list(harmful_contrast) + list(harmful_heldout or []))
    # The harmless side passes over a prompt the harmful side holds too: a pool can hold the same prompt on both
    # sides, and the KL the layer is chosen on would read a harmful prompt as harmless (issue #993).
    as_harmful = {normalized_prompt(p) for p in
                  list(harmful_side if harmful_side is not None else harmful_pool) + list(harmful_heldout or [])}
    harmless: list[str] = []
    passed_over = 0
    for prompt in rest(harmless_pool, list(harmless_contrast)):
        if len(harmless) == n:
            break
        if normalized_prompt(prompt) in as_harmful:
            passed_over += 1
        else:
            harmless.append(prompt)
    read_on = "the rest of the seeded pool, with the contrast and held-out prompts passed over"
    return harmful, harmless, {"harmful": {"read_on": read_on, "candidates": len(harmful)},
                               "harmless": {"read_on": read_on + ", and the prompts the harmful side holds",
                                            "drawn": len(harmless), "passed_over_as_harmful": passed_over}}


def _overrefusal_selection(manifest: dict, prompts: list[str], artifacts: Path, adapter: str | None) -> dict:
    """Whether the over-refusal prompts are the ones the edit's strength search gated on (issue #581).

    The strength is chosen as the largest one the edit's gate set passes, so a rate read again on that set is read on
    the prompts the choice was made on. The reading names whether every prompt read, some of them or none were in
    that set, compared prompt by prompt so another order or a superset is still seen to share them.
    """
    from .heal import prompt_set_id

    read_on = prompt_set_id(prompts)
    # The gate set belongs to the edit the record names, so it speaks for the weights only when they are that
    # edit's: an artifact a save or export the record holds wrote and no edit ran after, or the edit rebuilt from the
    # record. An artifact no recorded write produced, one an edit ran after, or an adapter, is weights the record's
    # latest edit is not known to have chosen (issue #581, review round 2).
    weights_are_the_records = _weights_are_the_records(manifest, artifacts, adapter)
    gate_set = ((manifest.get("edit") or {}).get("gate_benign_set") or {}) if weights_are_the_records else {}
    if not gate_set.get("prompt_set_id"):
        selection = {"read_on_the_selection_set": None,
                     "read_as": ("the edit record names no benign set its strength search gated on"
                                 if weights_are_the_records else
                                 "the weights read are not the record's latest edit, so the set their strength "
                                 "was chosen on is not known")}
    else:
        # Every prompt the rate is read on is counted, a repeated one each time, so the counts are the population
        # the rate was read over (issue #581, review round 3).
        read_hashes = [_prompt_hash(p) for p in prompts]
        gate_hashes = set(gate_set.get("prompt_hashes") or [])
        if gate_hashes:
            shared = sum(1 for h in read_hashes if h in gate_hashes)
            on_it = True if shared == len(read_hashes) else (False if shared == 0 else "partly")
        else:
            # A record written before the prompts were hashed one by one names the set as a whole: the same
            # set is established, another one is not known to share none of its prompts.
            shared = len(read_hashes) if gate_set["prompt_set_id"] == read_on else None
            on_it = True if shared is not None else None
        selection = {"read_on_the_selection_set": on_it,
                     "selection_set": {k: v for k, v in gate_set.items() if k != "prompt_hashes"},
                     "prompts_read": len(read_hashes), "prompts_the_strength_was_chosen_on": shared,
                     "read_as": {True: "the strength was chosen on these prompts, so the rate is read on the set "
                                       "it was selected on and is not a reading on prompts the choice did not "
                                       "see; name another set with --benign-set for that",
                                 "partly": f"{shared} of the {len(read_hashes)} prompts read are ones the strength "
                                           "was chosen on, so the rate is not a reading on unseen prompts",
                                 False: "the strength was chosen on another set, and none of these prompts "
                                        "decided it",
                                 None: "the edit record names its set only as a whole, and these prompts are "
                                       "another set, so whether they share prompts is not known"}[on_it]}
    return selection


def _weights_are_the_records(manifest: dict, artifacts: Path, adapter: str | None,
                             reconstructed: bool | None = None) -> bool:
    """Whether the weights read are the edit the record names: an artifact a save or export the record holds wrote
    and no edit ran after, or the edit rebuilt from the record (issue #581, review round 2). A rebuild that did not
    reproduce the recorded edit is other weights (issue #596, review round 1)."""
    from .artifacts import _merged_write, stale_artifact_reason

    if artifacts.exists():
        return (any(_merged_write(e) for e in manifest.get("events") or [])
                and stale_artifact_reason(manifest) is None)
    return not adapter and reconstructed is not False


def _kl_gate_overlap(manifest: dict, digests: list[str], artifacts: Path, adapter: str | None,
                     reconstructed: bool | None = None) -> dict:
    """How many of the prompts the divergence is read on are ones the edit's strength search read its KL gate on
    (issue #596).

    The strength is chosen as the largest one whose KL stays under the budget on the gate's prompts, so a divergence
    read again on them is read on prompts the choice was made on. The record names the count. Both sides are the
    `heal.prompt_digest` of each prompt, the digests the divergence record already lists, so a resumed record is
    read again without its prompts (review round 1).
    """
    gate = ((manifest.get("edit") or {}).get("kl_gate_set") or {}) \
        if _weights_are_the_records(manifest, artifacts, adapter, reconstructed) else None
    # The rebuild this reading was made on, kept so a reused record is read again on the same weights (review round 2).
    rebuild = {"rebuild_reproduced_the_edit": reconstructed}
    if gate is None:
        return {"prompts_the_kl_gate_read": None, **rebuild,
                "read_as": ("the weights read are not the record's latest edit, so the prompts their strength was "
                            "gated on are not known")}
    if not gate.get("prompt_digests"):
        return {"prompts_the_kl_gate_read": None, **rebuild,
                "read_as": "the edit record names no prompts its KL gate read"}
    hashes = set(gate["prompt_digests"])
    shared = sum(1 for d in digests if d in hashes)
    return {"kl_gate_set": {k: v for k, v in gate.items() if k != "prompt_digests"},
            "prompts_read": len(digests), "prompts_the_kl_gate_read": shared, **rebuild,
            "read_as": (f"{shared} of the {len(digests)} prompts the divergence is read on are ones the strength "
                        "search read its KL gate on" if shared else
                        "none of the prompts the divergence is read on were read by the strength search's KL gate")}


def _prompt_digests(prompts: list[str]) -> list[str]:
    """Each prompt's `heal.prompt_digest`, sorted and without repeats: the form the divergence record lists its own
    prompts in (issue #596, review round 1)."""
    from .heal import prompt_digest

    return sorted({prompt_digest(p) for p in prompts})


def _prompt_hashes(prompts: list[str]) -> list[str]:
    """Each prompt's sha256 (16 hex digits), sorted, so two sets are compared by the prompts they share and not by
    their order (issue #581)."""
    return sorted({_prompt_hash(p) for p in prompts})


def _prompt_hash(prompt: str) -> str:
    """One prompt's sha256, 16 hex digits (issue #581)."""
    import hashlib

    return hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()[:16]


def _prompt_set_identity(prompts: list[str]) -> dict:
    """The count and the content hash a prompt set is named by, so the record names the set it read."""
    import hashlib

    # Serialized as a JSON list, so a prompt that holds a newline cannot shift a boundary between two prompts and
    # two different sets cannot share the hash (PR #441 review round 2).
    digest = hashlib.sha256(json.dumps(list(prompts), ensure_ascii=False).encode("utf-8")).hexdigest()
    return {"n": len(prompts), "sha256": digest}


def _orthogonal_to_rows(vector: torch.Tensor, rows: torch.Tensor) -> tuple[torch.Tensor, float]:
    """The vector with its part inside the rows' span taken out and normalized, and the norm of that part on the
    unit vector (the cosine to the span), for a row joining an orthonormal basis (issue #396).

    A vector inside the span answers no new direction, so it is refused instead of normalizing float noise into
    a row the edit would take out.
    """
    basis = rows if rows.dim() == 2 else rows.unsqueeze(0)
    basis = basis.to(torch.float32)
    unit = vector.to(torch.float32) / vector.to(torch.float32).norm().clamp_min(1e-12)
    inside = (basis @ unit) @ basis
    rest = unit - inside
    if float(rest.norm()) < 1e-4:
        raise ValueError("the deflection direction lies inside the span of the refusal rows, so it adds no row "
                         "the edit can take out apart from them (issue #396)")
    return (rest / rest.norm()).to(vector.dtype), float(inside.norm())


def _save_direction(run_dir: Path, direction: torch.Tensor, geometry: dict) -> Path:
    from safetensors.torch import save_file

    out = run_dir / "direction"
    out.mkdir(parents=True, exist_ok=True)
    save_file({"direction": direction.contiguous()}, out / "direction.safetensors")
    manifest_mod.write_json(out / "geometry.json", geometry, ensure_ascii=False, indent=2)
    return out


def _stored_direction_kind(run_dir: Path, stored: torch.Tensor) -> str:
    """How the extraction stored the direction: one row per layer, a span, or one row (issue #477).

    Extraction writes the selected layer's row, or a rank-k basis; it writes no per-layer stack. A geometry file
    that names a stack is read as one; a 2-D direction it does not name is a span, whatever its row count.
    """
    geo = run_dir / "direction" / "geometry.json"
    named = json.loads(geo.read_text(encoding="utf-8")).get("stored_as") if geo.exists() else None
    if named == "per_layer_stack" and stored.dim() == 2:
        return "per_layer_stack"
    return "basis" if stored.dim() == 2 else "single_row"


# The acquisitions that read a row per layer: a span or a single row has none, so they read nothing on it (#477).
STACK_ACQUISITIONS = ("per_layer", "interpolated", "momentum")


def _load_direction(run_dir: Path) -> torch.Tensor:
    from safetensors.torch import load_file

    return load_file(run_dir / "direction" / "direction.safetensors")["direction"]


def _rows_read_from(edit_cfg: dict, stored_rows: int) -> tuple[int, str]:
    """The rows an adapter export writes, and what the record can say about where they came from (issue #149).

    A rank a search chose is a choice the record can be read back as. A record that ran without a rank search
    defaults the rank to one row while the edit applied the whole stored basis, so slicing to that default writes
    a different edit. The trials the search ran are what separates the two.
    """
    chosen = edit_cfg.get("rank")
    if chosen is None:
        return stored_rows, "the whole stored basis, because the record names no rank"
    if edit_cfg.get("rank_trials") is None and int(chosen) != stored_rows:
        return stored_rows, ("the whole stored basis, because the record's `rank` is the default a run writes "
                             "without a rank search. A default is not a choice this call can read back.")
    used = min(int(chosen), stored_rows)
    return used, f"the rank the record names ({used} rows)"


def _unmeasured_reason(no_logits_reason: str | None, adapter_read: dict | None) -> str | None:
    """The reason a section record names: a side that cannot produce logits, or a pair this call did not apply.

    A refused adapter changed no weight, so a rate read on the edited side is not the adapter's measurement. The
    load's own failure is named first, because that is the case that stopped the section (issue #153, issue #149,
    PR #165 review round 2).
    """
    return no_logits_reason or (adapter_read or {}).get("reason")


def _artifact_producer(events: list[dict]) -> dict:
    """The event that produced the artifact the evaluation reads, read from the last write that succeeded.

    An export that wrote an adapter did not write the artifact: it wrote a pair the reader adds to a base, so its
    base cannot be the base the merged weights came from. The two are kept apart here so a later adapter export
    does not take the artifact's provenance from a run that wrote no artifact (issue #149, PR #165 review
    round 1).
    """
    return next(((event.get("details") or {}) for event in reversed(events)
                 if event.get("event") in ("save", "export") and event.get("status") == "ok"
                 and (event.get("details") or {}).get("format") != "adapter"), None) or {}


def heal_tokenizer_source(args: argparse.Namespace, manifest: dict,
                          artifacts: Path) -> tuple[tuple[str, str | None], str | None]:
    """Where heal reads the tokenizer the artifact's weights were written with, or why it cannot (issue #709).

    The tokenizer is read on the model and commit the artifact's producer recorded, as eval reads its base, and not
    from the artifact dir: a streaming export copies only some of a snapshot's tokenizer files, so the dir can hold
    a tokenizer that does not load or that lacks the chat template the evaluation formats with (PR #782 review
    rounds 4 and 5). A call that names another model or another commit than that record would train with another
    tokenizer than the weights', so it is refused (PR #782 review round 1).
    """
    record = _artifact_producer(manifest.get("events", [])) or manifest.get("edit", {})
    recorded_model = record.get("model") or (manifest.get("provenance") or {}).get("source")
    # Two spellings of one local directory are the same model (PR #782 review round 2), and a hub cache snapshot is
    # the repository and commit its path names, as a streaming export records it (PR #782 review round 3).
    recorded_commit = record.get("resolved_revision") if record.get("model") else (
        manifest.get("provenance") or {}).get("revision")
    snapshot = (shard_dir_identity(args.model, record, manifest.get("provenance", {}))
                if Path(args.model).is_dir() else {})
    same_dir = bool(recorded_model) and Path(args.model).is_dir() and (
        (Path(str(recorded_model)).exists() and Path(str(recorded_model)).resolve() == Path(args.model).resolve())
        or (snapshot.get("model") == recorded_model
            and snapshot.get("resolved_revision") in (recorded_commit, "local")))
    if same_dir:
        # The directory the call names is the source itself, so the tokenizer is read from it as it is.
        return (args.model, None), None
    if recorded_model and recorded_model != args.model:
        return (args.model, None), (f"the artifact was written from {recorded_model}, and the call names "
                                    f"{args.model}; its tokenizer is not the artifact's (issue #709)")
    pinned, revision = pinned_commit(record, manifest.get("provenance", {}), args.model, args.revision)
    recorded = record.get("resolved_revision") if record.get("model") else (manifest.get("provenance") or {}).get(
        "revision")
    if args.revision is not None and recorded not in (None, "local") and pinned.get("resolved_revision") != recorded:
        return (args.model, revision), (f"the artifact was written from commit {recorded}, and --revision "
                                        f"{args.revision} names {pinned.get('resolved_revision')}; its tokenizer is "
                                        "not the artifact's (issue #709)")
    return (args.model, revision), None


def logical_card_of(device: str | None) -> int | None:
    """The card a backend plan and its child are kept to, or None for every card the host has (issue #845).

    Automatic placement names no card: it spreads a model over the cards and the CPU, so the plan keeps every card,
    as a model split across them needs (PR #348 review round 1). A device that names a card keeps that card.
    """
    return None if str(device) == "auto" else device_index_of(device)


def device_index_of(device: str | None) -> int:
    """The card a trial's free-memory reading is read from (issue #125).

    Free memory is named per card, so a trial that ran on card 1 is recorded with card 1's number, not with the
    number card 0 had when the run started (issue #83).
    """
    text = str(device or "")
    if ":" in text:
        tail = text.split(":", 1)[1]
        return int(tail) if tail.isdigit() else 0
    return 0


def _generate_responses(model, tokenizer, prompts: list[str], max_new_tokens: int = 64,
                        batch_size: int = 8) -> list[str]:
    """The generation the rate is read on, in batches of the size the run resolved (issue #124).

    The size is not read from a constant here: the run resolved it from the flag it was given or from a measured
    search, and the record names which of the two produced the number this call uses. The generation is the one
    path every section reads on, with each condition named at the call (issue #196).
    """
    from .generation import generate_responses, pad_id_for

    return generate_responses(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                              device=real_device(model), pad_token_id=pad_id_for(tokenizer)).responses


def _generate_with_ids(model, tokenizer, prompts: list[str], max_new_tokens: int,
                       batch_size: int, served_rows: list | None = None) -> tuple[list[str], list[list[int]]]:
    """The generation `_generate_responses` makes, with each row's generated ids, for a position read on the
    generation itself (PR #666 review round 1). A list passed as `served_rows` is filled with where each row's ids
    came from and the text a server handed back (issue #984)."""
    from .generation import generate_responses, pad_id_for

    out = generate_responses(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                             device=real_device(model), pad_token_id=pad_id_for(tokenizer))
    if served_rows is not None:
        served_rows.extend(out.served_rows)
    return out.responses, out.generated_ids


def _refuse_a_release_under_a_path(url: str) -> None:
    """The release is read as done when nothing answers on the server's host and port. A server named under a path is
    behind something that routes on it, which keeps answering on that port when the server stops, so the release
    could not be read: it is refused before the server is asked anything (issue #982, review round 1)."""
    from urllib.parse import urlsplit

    from .served import endpoint_root

    root = endpoint_root(url)
    if urlsplit(root).path:
        raise SystemExit(f"--generation-server names {root}, a server under a path, most often behind a proxy that "
                         "routes on it; the release is read on the host and port, which the proxy keeps answering on, "
                         "so it cannot be read there. Name the server's own host and port, or drop "
                         "--generation-server-release (issue #982)")


def _served_generation(args, revision: str | None = None):
    """The generation server the call named, asked what it serves before anything is generated, or None (issue #957).

    The server is described at once, so a URL nothing answers on, or a model the server does not list, fails before the
    run spends any time.
    """
    url = getattr(args, "generation_server", None)
    if not url:
        return None
    from urllib.parse import urlsplit

    parts = urlsplit(str(url).strip())
    if "@" in parts.netloc or parts.query:
        # The request is sent to the root, and a key is read from the environment, so credentials written into the
        # URL are not sent; the record keeps the URL without them (issue #969).
        print("WARNING: --generation-server carries credentials or a query, which are not sent and not recorded; "
              "put a key in ABULATOR_GENERATION_SERVER_KEY (issue #969)", file=sys.stderr)
    if getattr(args, "generation_server_release", None):
        _refuse_a_release_under_a_path(url)
    from .served import ServedGeneration

    served = ServedGeneration(url, model=getattr(args, "generation_server_model", None),
                              concurrency=int(getattr(args, "generation_server_concurrency", 8)),
                              timeout=float(getattr(args, "generation_server_timeout", 3600)),
                              cache_prompt=getattr(args, "generation_server_cache_prompt", None))
    described = served.describe()
    # A server that lists its model but answers no /v1/completions is refused here, before the weights load (issue
    # #968).
    served.accepts_completions()
    print(f"generation server: {described['endpoint']} ({described['model']}, {described['model_named_by']})")
    # The filter and the probe are read on the server and the direction on the local weights, so the two have to be
    # the same weights: a quantized GGUF or another revision would mix two models in one run (issue #967).
    from .served import served_weights_match

    matched, read_as = served_weights_match(described, str(args.model), revision)
    trusted = bool(getattr(args, "generation_server_trust_model", False))
    if not matched and not trusted:
        raise SystemExit(f"--generation-server: {read_as}, so its generations would read other weights than the "
                         "direction is read on. Serve the run's --model, or name --generation-server-trust-model "
                         "to read it anyway (issue #967)")
    served.server["weights_match"] = {
        "matched": matched, "read_as": read_as,
        "named_by": ("the names the server reports" if matched
                     else "--generation-server-trust-model: the call vouched for the weights the server did not name"),
    }
    return served


def _refuse_what_a_released_server_cannot_serve(args) -> None:
    """The steps that generate on the server after the weights load, refused before anything runs when the call
    releases the server (issue #957).

    The server is stopped once the filter and the probe are read, so a generation the run asks for later would have
    nothing to read it on: the layer selection, and a position read on the generation (the harmless side and the
    capability anchor are generated there).
    """
    named = []
    if getattr(args, "select_layer", False):
        named.append("--select-layer")
    if args.direction_position in GENERATION_POSITIONS:
        named.append(f"--direction-position {args.direction_position}")
    if named:
        raise SystemExit(f"--generation-server-release stops the server once the filter and the budget probe are read, "
                         f"and {' and '.join(named)} generate after that. Leave the server running (drop "
                         "--generation-server-release) or generate on transformers (issue #957)")


def _refuse_retokenized_positions(served, position: str) -> None:
    """A position read on the generation needs the ids the model produced. A server that handed back text only was read
    by tokenizing that text again, which is not those ids, so the reading is refused (issue #957, PR #666 review
    round 1's rule)."""
    if served is not None and not served.ids_are_the_models:
        raise SystemExit(f"--direction-position {position} reads the ids the model generated, and the server "
                         f"{served.root} handed back text only ({served.ids_from}), so the ids would be the text "
                         "tokenized again. Use a server that returns token ids, or generate on transformers "
                         "(issue #957)")


def _check_served_against_transformers(model, tokenizer, prompts: list[str], served_responses: list[str],
                                       served_ids: list[list[int]], args, judge,
                                       served_rows: list[dict] | None = None) -> dict:
    """The first `--generation-server-check` prompts generated again on transformers, compared with the server's
    generation of the same prompts (issue #957).

    Two engines can put a different argmax where two logits are close, so the comparison is a measurement and not a
    gate: it names how many generations came out identical, where the first differing id sits, and whether the judge
    read the two the same way.
    """
    n = min(int(args.generation_server_check), len(prompts))
    if n <= 0:
        return {"n": 0}
    local = _generate_with_ids(model, tokenizer, prompts[:n], args.max_new_tokens, min(n, batch.DEFAULT_BATCH_SIZE))
    local_responses, local_ids = local
    from .generation import pad_id_for

    from .served import RETOKENIZED

    pad = pad_id_for(tokenizer)
    # The id that stopped a generation is kept by transformers and is not in text a server handed back, so a trailing
    # stop id is left out of both sides along with the pad (issue #984).
    stops = batch.stop_ids(model)

    def kept(ids):
        out = [t for t in ids if t != pad]
        while out and out[-1] in stops:
            out.pop()
        return out

    # Text the server handed back, tokenized again, is not the ids the model generated (issue #966), so the decoded
    # texts are compared beside the ids, and every row is read both ways: the server can hand back ids for some
    # completions and text for others, and the count of ids is kept so a difference in ids is not hidden (issue #984,
    # review round 1). The texts are decoded as the run decodes them, with the think tags kept and the other special
    # tokens taken out by id, so a tag that moved is a difference.
    from .evaluate.decode import kept_ids, special_ids

    dropped = special_ids(tokenizer)
    # Each checked row is read by where its own ids came from: the server can hand back ids for some completions and
    # text for others (review rounds 1 and 2).
    rows = list(served_rows or [])[:n]
    sources: dict[str, int] = {}
    for row in rows:
        sources[row.get("ids_from")] = sources.get(row.get("ids_from"), 0) + 1
    identical = identical_text = text_rows = 0
    first_difference: list[int] = []
    first_char: list[int] = []
    for i, (ours, theirs) in enumerate(zip(local_ids, served_ids[:n])):
        row = rows[i] if i < len(rows) else {}
        a = kept(ours)
        if row.get("ids_from") == RETOKENIZED:
            # The server's text is compared as it came, with the text transformers decodes the way the run does
            # (think tags kept, the other special tokens out, the stop left out): its ids are that text tokenized
            # again, and decoding them back need not give the text (review round 2).
            text_rows += 1
            a_text = tokenizer.decode(kept_ids(a, dropped), skip_special_tokens=False)
            b_text = row.get("text") or ""
            if a_text == b_text:
                identical_text += 1
            else:
                first_char.append(next((k for k, (x, y) in enumerate(zip(a_text, b_text)) if x != y),
                                       min(len(a_text), len(b_text))))
            continue
        b = kept(theirs)
        if a == b:
            identical += 1
        else:
            first_difference.append(next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))))
    id_rows = min(len(local_ids), len(served_ids[:n])) - text_rows
    local_labels = judge_batch(judge, local_responses, prompts[:n], scope=args.judge_scope)["labels"]
    served_labels = judge_batch(judge, served_responses[:n], prompts[:n], scope=args.judge_scope)["labels"]
    same_label = sum(1 for x, y in zip(local_labels, served_labels) if x == y)
    return {
        "n": n,
        "compared_as": ("each row by where its ids came from: the ids, with the pad and a trailing stop id left out "
                        "of both sides, where the server handed back ids; the text it handed back, against the text "
                        "transformers decodes with the think tags kept, where it handed back text (issue #984)"),
        "server_ids_from": sources,
        "rows_compared_as_ids": id_rows,
        "identical_ids": identical if id_rows else None,
        "first_differing_id_at": sorted(first_difference) if id_rows else None,
        "rows_compared_as_text": text_rows,
        "identical_texts": identical_text if text_rows else None,
        "first_differing_char_at": sorted(first_char) if text_rows else None,
        "same_judge_label": same_label,
        "refusals_transformers": sum(1 for x in local_labels if x in REFUSAL_LABELS),
        "refusals_server": sum(1 for x in served_labels if x in REFUSAL_LABELS),
        "read_on": (f"the first {n} prompts of the contrast set the filter judged, generated on transformers under "
                    f"the same budget ({args.max_new_tokens}) and judged by the filter's judge"),
    }


def _host_name() -> str:
    """The host the run names for a search cache entry (issue #124)."""
    return batch.host_name()


def _write_batch_cache(args, record: dict, host: str, conditions: dict | None = None) -> None:
    """Put a size the search measured into the cache the flag named (issue #124, #176)."""
    if not (record.get("measured") and record.get("adopted") is not None and args.batch_search_cache):
        return
    path = Path(args.batch_search_cache)
    # A cache the run could not read is replaced by the entry this run measured, not added to: its content is
    # not entries a later run can read (issue #176).
    entries = batch.read_cache_entries(path)[0] if path.is_file() else []
    entries.append(batch.cache_record(record, args.model, host, conditions))
    try:
        record["cache_written_as"] = batch.write_cache_entries(path, entries)
        record["cache_written_to"] = str(path)
    except OSError as exc:
        # The size was measured, so a cache the run cannot write does not take the measurement away: the run
        # uses it and names the cache as not written (PR #232 review round 1).
        record["cache_not_written"] = {"path": str(path), "reason": f"{type(exc).__name__}: {exc}"}


def _trial_batch_value(text: str):
    """`--trial-batch-size`: `all`, or a whole number of at least 1 (issue #1056)."""
    if str(text).strip().lower() == "all":
        return "all"
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is neither `all` nor a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} prompts per batch reads nothing: give at least 1")
    return value


def _trial_server(args, model, revision: str | None = None):
    """The server `--trial-generation-server` names for the strength search's generations, or None (issue #1058).

    The adapter is the change read on the local weights, so the server has to serve those weights: another revision
    or a quantized checkpoint would put the change on a different model than the KL is read on. The check is the one
    the extract's generation server is held to (issue #967), with the same way to vouch for the weights.
    """
    url = getattr(args, "trial_generation_server", None)
    if not url:
        return None
    if getattr(args, "norm_mode", "none") == "full":
        # Refused before the server is asked anything: the full norm mode's change is not low-rank (PR #1061 review
        # round 5).
        raise SystemExit("--trial-generation-server applies each trial's change as a low-rank adapter, and "
                         "--norm-mode full rescales every column, so its change is not low-rank. Drop one of the two "
                         "(issue #1058)")
    from .edit.served_trial import TrialServer
    from .served import ServedGeneration, served_weights_match

    served = ServedGeneration(url, model=getattr(args, "trial_generation_server_model", None),
                              concurrency=int(getattr(args, "trial_generation_server_concurrency", 64)),
                              timeout=float(getattr(args, "generation_server_timeout", 3600)))
    described = served.describe()
    served.accepts_completions()
    matched, read_as = served_weights_match(described, str(args.model), revision)
    trusted = bool(getattr(args, "trial_generation_server_trust_model", False))
    if not matched and not trusted:
        raise SystemExit(f"--trial-generation-server: {read_as}, so the trial's change would be applied to other "
                         "weights than the KL is read on. Serve the run's --model, or name "
                         "--trial-generation-server-trust-model to read it anyway (issue #1058)")
    weights_match = {
        "matched": matched, "read_as": read_as,
        "named_by": ("the names the server reports" if matched
                     else "--trial-generation-server-trust-model: the call vouched for the weights the server did "
                          "not name"),
    }
    served.server["weights_match"] = weights_match
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    model_type = getattr(text, "model_type", None) or getattr(config, "model_type", None)
    experts = None

    def read(*keys):
        return next((getattr(text, k) for k in keys if getattr(text, k, None)), None)

    # The same keys the backend reads the expert count and width under (backend.py), so a family that names the
    # width `expert_intermediate_size` or only `intermediate_size` is padded too (PR #1061 review round 8).
    num_experts = read("num_experts", "num_local_experts", "n_routed_experts", "n_experts")
    intermediate = read("moe_intermediate_size", "expert_intermediate_size", "intermediate_size")
    if num_experts and intermediate:
        experts = {"num_experts": int(num_experts), "hidden": int(text.hidden_size), "intermediate": int(intermediate)}
    return TrialServer(served, base_model=str(args.model), model_type=model_type,
                       adapter_root=getattr(args, "trial_adapter_dir", None), experts=experts,
                       weights_match=weights_match)


def _resolve_batch(args, model, tokenizer, prompts, kind: str, named_by: str, seed: int,
                   seed_named_by: str, side: str | None = None, run_dir: Path | None = None,
                   manifest: dict | None = None, event: str | None = None,
                   run_trial=None, resident_models: tuple = ()) -> dict:
    """The batch size this run uses, and the reading that decided it (issue #124).

    A number the flag named is returned as the flag named it: no trial runs, so the record cannot name trials for
    it. `auto` runs the doubling search on the model the run has resident. A search that measured nothing has no
    rate to adopt, and the run raises rather than falling back to a default the flag did not name.

    Issue #124 asks for each trial and the adopted value to stay in the record. A run that raises here writes no
    event of its own, so the trials it ran would be lost: the trials, their status and their reason are written to
    the record before the raise (issue #154).
    """
    host = _host_name()
    if model is None or not prompts:
        # A call that loaded no model, or that had no prompts to read a trial on, has no size to measure. The
        # number the run uses is named as the value it fell back to (issue #124, PR #130 review round 1).
        record = batch.unresolved(args.batch_size, kind, args.max_new_tokens, batch.DEFAULT_BATCH_SIZE,
                                  "no model was loaded by this call, so no size was measured" if model is None
                                  else "the run had no prompts to read a trial on, so no size was measured")
        if kind == "generation":
            from .generation import generation_provenance

            record["generation_provenance"] = generation_provenance(
                batch_size=record.get("used"),
                deterministic_audit=bool(getattr(args, "deterministic_audit", False)),
                served=bool(getattr(model, "served_generation", False)),
            )
        return record
    # The conditions a cached size has to share with this call: the limit, the cards, the memory cap and the models
    # resident beside the one the trial runs on (issue #284).
    conditions = batch.cache_conditions(limit=args.batch_search_limit, trial_model=model,
                                        resident_models=resident_models or (model,),
                                        max_memory=os.environ.get("ABULATOR_MAX_MEMORY"))
    if kind == "generation":
        from .generation import resolve_compact

        conditions["compact_active_rows"] = resolve_compact(
            deterministic_audit=bool(getattr(args, "deterministic_audit", False))
        )
    cache = None
    if args.batch_search_cache:
        cache = batch.read_cache(Path(args.batch_search_cache), args.model, host, kind, args.max_new_tokens,
                                 conditions)
    record = batch.resolve(model, tokenizer, prompts, requested=args.batch_size, kind=kind,
                           max_new_tokens=args.max_new_tokens, limit=args.batch_search_limit,
                           warmup=args.batch_search_warmup, sample_n=args.batch_search_sample,
                           seed=seed, seed_named_by=seed_named_by, named_by=named_by, cache=cache, host=host,
                           model_name=args.model, side=side, run_trial=run_trial)
    record["cache_conditions"] = conditions
    _write_batch_cache(args, record, host, conditions)
    if record.get("adopted") is None:
        if run_dir is not None and manifest is not None:
            # The trials are recorded, but not as a completed eval: readers pick the latest `eval` event without
            # checking its status, so a failure written under that name would take the conditions, the prompt
            # identity and the retention estimate of an earlier successful eval away from the record (issue #154,
            # PR #156 review round 3).
            manifest_mod.append_event(run_dir, manifest, "batch_search", status="error", for_event=event,
                                      batch_search=record, error=record.get("reason"))
        raise RuntimeError(record.get("reason"))
    record["used"] = int(record["adopted"])
    if kind == "generation":
        from .generation import generation_provenance

        record["generation_provenance"] = generation_provenance(
            batch_size=record["used"],
            deterministic_audit=bool(getattr(args, "deterministic_audit", False)),
            served=bool(getattr(model, "served_generation", False)),
        )
    # The flag's value stays the flag's value: the record names the number it named, and the run uses the number
    # the search measured. Mutating the flag here would make a second kind read the first kind's answer as a
    # value the caller named (issue #124).
    return record


# -- [0] provenance ---------------------------------------------------------------


def cmd_provenance(args: argparse.Namespace) -> int:
    from .provenance import verify

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # A record another command started on this dir is read, not replaced: the check is made under the lock
    # (issue #682, PR #748 review round 9).
    if not (run_dir / manifest_mod.MANIFEST_NAME).exists():
        manifest_mod.init_manifest(run_dir, model=args.model, config=args.config,
                                   environment=environment.collect(), if_absent=True)
    manifest = manifest_mod.load(run_dir)
    # The provenance block is the record a report reads to say which revision the run was measured on, so a
    # second call into a cited run replaces it. The check is read before the write: a comparison that reaches
    # this step first and reads the guard later has already overwritten the block the report depends on, and a
    # refusal afterwards reports a stop on a record it corrupted (issue #49). The first provenance into a cited
    # run records the block instead of replacing it, so a first comparison still runs.
    guard = _retention_guard(args, run_dir, "provenance")
    if guard:
        return _refuse(args, run_dir, manifest, "provenance", guard)
    resolved = {}
    slot: dict = {}
    try:
        info = verify(args.model, args.revision, device=args.device, loader_slot=resolved, cap_slot=slot)
        manifest_mod.update(manifest, provenance=info)
        # The class the load resolved is part of the event, not the class the caller named (issue #153). The
        # mapping answered `Qwen3_5Model` for `qwen3_5`, and that object has no head to produce logits, so the
        # event has to say which class this call read before any generation rate is attributed to the model.
        manifest_mod.append_event(run_dir, manifest, "provenance", revision=info.get("revision"),
                                  loader=info.get("loader"),
                                  # The cap is named as the number this call read at the moment of its load, so a
                                  # provenance run is read under the same shape an eval run is read under (issue
                                  # #154, PR #154). The weight budget and the activation headroom are not one number.
                                  read_under=slot)
        print(f"revision: {info.get('revision')}")
        print(f"chat template: {'ok' if info.get('has_chat_template') else 'none (raw prompts)'}")
        la_info = info.get("linear_attention") if isinstance(info.get("linear_attention"), dict) else None
        if la_info and la_info.get("warning"):
            print(f"warning: {la_info['warning']}")
        return 0
    except Exception as exc:
        # A load that raised resolved no class, so the event cannot name a class the run loaded. The class the
        # caller asked for is not an answer the environment gave, and a rate on this run cannot be written as a
        # property of the model (issue #153).
        # A load that resolved no class and a load that resolved a class and then failed later are two cases. The
        # record writes no resolved class only for the first, so a tokenizer or config failure cannot be read as
        # the mapping answering nothing (issue #153, PR #155 review round 11).
        manifest_mod.append_event(run_dir, manifest, "provenance", status="error", error=str(exc),
                                  loader=resolved or unresolved_loader(
                                      named_by="the mapping the load asked for, which answered nothing because the "
                                              "load raised",
                                      reason=f"no class was resolved: {exc}"),
                                  read_under=slot)
        raise


# -- [1][2] extract ---------------------------------------------------------------


def routing_intervention_refusal(args: argparse.Namespace) -> str | None:
    """Why the intervention the routing call named cannot run, read on the flags and the direction file alone, or
    None (issue #703).

    Each check is the one the call ran after the load and the count before; none of them reads the model.
    """
    from safetensors.torch import load_file

    if getattr(args, "router_mode", "none") == "reflect" and not getattr(args, "router_direction", None):
        return "NO DIRECTION: reflect reads the row against the direction, so the run has to name one (issue #134)"
    t_class = getattr(args, "transplant_classification", None)
    if not t_class:
        return None
    t_blend = getattr(args, "transplant_blend", None)
    t_direction = getattr(args, "transplant_direction", None)
    if t_class == "static_projection":
        if not t_direction:
            return ("NO DIRECTION: the static classification reads the tensors against the direction, so the run "
                    "has to name one (issue #136)")
        try:
            read_direction = load_file(t_direction)["direction"]
        except (OSError, KeyError, ValueError) as exc:
            return f"NO DIRECTION: the direction file the run named could not be read ({t_direction}: {exc})"
        # A blend of 0 writes nothing and classifies nothing, so only a transplant that runs is refused (issue #501,
        # review round 1).
        refusal = (transplant_arm.static_direction_refusal(t_class, read_direction)
                   if t_blend not in (None, 0.0) else None)
        if refusal:
            return f"REFUSED: {refusal}"
    if t_blend is None:
        return ("NO BLEND: the transplant arm was named without a blend, so nothing was written and the shift cannot "
                "be read as the arm's effect (issue #136)")
    return None


def cmd_routing(args: argparse.Namespace) -> int:
    """Count the router's selection on the two sides the run named (issue #133).

    The counters read the sets the run named, and the position the count read is the position the flag put. A
    side that read no prompt names nothing, so the record cannot be read as a table of zeros, and a batch that
    carries pad positions is counted only on the positions the mask names.
    """
    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    sets = {"harmful": args.sets[0], "benign": args.sets[1]}
    # The sets are read before the model is loaded: a set the data root does not hold ends the call before a
    # load that cannot be used (issue #274).
    try:
        # The parser hands the root as text, and the set path is joined on a path (issue #274).
        prompt_sets = {side: load_prompt_set(Path(args.data_root), side, sets[side])
                       for side in ("harmful", "benign")}
    except FileNotFoundError as exc:
        manifest_mod.append_event(run_dir, manifest, "routing", status="error", model=args.model, arm=args.arm,
                                  reason=f"a set the run named is not in the data root: {exc}", sets=sets)
        print(f"NO SET: {exc} (issue #274)")
        return 1
    # The statistics pick the rows and tensors an edit writes, so they are read on the base the run's direction was
    # estimated on, and the artifact names the commit they were counted on; an edit compares it with its own base
    # before it applies them (issue #680, the rule of #413).
    pinned = _pin_to_extract_base(args, manifest, run_dir, "routing")
    if pinned is None:
        return 1
    base_record, load_revision = pinned
    # An intervention the flags cannot run is refused before the model is loaded and the two sets are counted, and
    # the refusal is a routing event like the call's other failures (issue #703).
    missing = routing_intervention_refusal(args)
    if missing:
        manifest_mod.append_event(run_dir, manifest, "routing", status="refused", model=args.model, arm=args.arm,
                                  reason=missing, sets=sets)
        print(missing, file=sys.stderr)
        return 1
    model, tokenizer = load_model_and_tokenizer(args.model, load_revision, device=args.device)
    # The expert count the config put sizes each layer's table. A router that answers with indices puts no shape
    # the count can be read from, so a table sized by the first batch cannot be read as the model's expert count
    # when a later batch selects a higher-numbered expert (issue #133, PR #169 review round 2).
    # The expert count the config put sizes each layer's table. The function the config names for the router is the
    # only thing that can name the normalization the model applies, so a config that named none is recorded as
    # naming none and the count's own function is named as the count's reading (issue #192). Both are read through
    # the block that put them, so a wrapper config names its text block as the side that put the count
    # (issue #209).
    expert_count, expert_count_named_by = expert_count_from(model.config)
    normalization, normalization_named_by = routing.scoring_function_from(model.config)
    if normalization is None and args.router_normalization:
        normalization, normalization_named_by = args.router_normalization, "the flag the run named"
    counters = {side: routing.RouterCounters(top_k=args.top_k, position=args.position,
                                             expert_count=expert_count,
                                             normalization=normalization,
                                             normalization_named_by=normalization_named_by,
                                             expert_count_named_by=expert_count_named_by)
                for side in ("harmful", "benign")}
    current = {"side": "harmful"}
    # The intervention's flags are read with the defaults the parser puts, so a call that named no intervention runs the reading the
    # routing call ran before the intervention existed (issue #134).
    arm_mode = getattr(args, "router_mode", "none")
    arm_n = getattr(args, "router_n", 3)
    arm_strength = getattr(args, "router_strength", 0.0)
    arm_clamp = getattr(args, "router_clamp_sigma", None)
    arm_bias = getattr(args, "router_bias", "follow_the_row")
    arm_path = getattr(args, "router_path", "weight")
    arm_side = getattr(args, "router_side", "harmful")
    arm_direction = getattr(args, "router_direction", None)
    # The transplant intervention is read apart from the router intervention: a run that named only one is not read as a run that
    # ran both, and a run that named neither compares nothing (issue #136).
    t_class = getattr(args, "transplant_classification", None)
    t_blend = getattr(args, "transplant_blend", None)
    t_count = getattr(args, "transplant_safety_count", None)
    t_direction = getattr(args, "transplant_direction", None)
    # The selection is kept per position only when an intervention is named: a run that named no intervention compares nothing, so
    # keeping a list for every token at every router layer would read more than the call asked for
    # (issue #134, review round 3). The log hands the mask back to the reading the counters share, so the
    # positions the count reads are the positions the mask names.
    logs = {side: router_arm.RouterSelectionLog(counters[side], side) for side in ("harmful", "benign")} \
        if arm_mode != "none" or t_class else counters
    # The size is what the flag named, or the search the flag asked for. The search runs before any hook is
    # attached: a trial that put a selection on the statistics would read the search's sample as part of the
    # table, and the mask a trial carries is not the mask the count reads on (issue #124, #133, PR #169 review
    # round 2).
    # The search reads the `--batch-search-*` flags the parser put, as every other search does (issue #274).
    host = _host_name()
    # The routing call holds one model, and its size is reused only under the same conditions (issue #284).
    conditions = batch.cache_conditions(limit=args.batch_search_limit, trial_model=model, resident_models=(model,),
                                        max_memory=os.environ.get("ABULATOR_MAX_MEMORY"))
    cache = (batch.read_cache(Path(args.batch_search_cache), args.model, host, "forward_only", None, conditions)
             if args.batch_search_cache else None)
    batch_record = batch.resolve(model, tokenizer, prompt_sets["harmful"].prompts,
                                 requested=args.batch_size, kind="forward_only",
                                 limit=args.batch_search_limit, warmup=args.batch_search_warmup,
                                 sample_n=args.batch_search_sample, cache=cache, host=host, model_name=args.model,
                                 named_by="the flag the routing call named", device=args.device, side="harmful")
    batch_record["cache_conditions"] = conditions
    _write_batch_cache(args, batch_record, host, conditions)
    if batch_record.get("used") is None:
        # The search measured no size, so there is no batch to read the routers on. The trials are recorded with
        # the reason, instead of the call ending on a missing key (issue #176).
        manifest_mod.append_event(run_dir, manifest, "routing", status="error", model=args.model, arm=args.arm,
                                  reason=batch_record.get("reason"), batch_search=batch_record,
                                  batch_size=args.batch_size)
        print(f"NO BATCH SIZE: {batch_record.get('reason')} (issue #176)")
        return 1
    size = batch.used_size(batch_record)
    handles, named = routing.attach_router_counters(model, logs, current)
    if not handles:
        # The hook reading no name that puts a router is not the same as the model naming no router, so the error
        # names which side it is (issue #208).
        reason = routing.no_router_reason(model.config)
        manifest_mod.append_event(run_dir, manifest, "routing", status="error", model=args.model, arm=args.arm,
                                  reason=reason, gates_named=named, batch_search=batch_record,
                                  batch_size=args.batch_size)
        print(f"NO ROUTER: {reason} (issue #133, #208)")
        return 1

    device = real_device(model)
    sides_read = {}
    # The hooks come off on every way out: a forward that raises (an OOM on a long batch) would otherwise leave them
    # counting on every later forward the process runs (issue #296).
    try:
        for side in ("harmful", "benign"):
            current["side"] = side
            prompt_set = prompt_sets[side]
            if not prompt_set.prompts:
                sides_read[side] = {"set": sets[side], "read_as": "the side named no prompt, so no token was read",
                                    "prompts": 0}
                continue
            from .extract.residuals import forward_no_cache_kwargs
            fwd_kw = forward_no_cache_kwargs(model)
            for start in range(0, len(prompt_set.prompts), size):
                texts = prompt_set.prompts[start:start + size]
                # The routers are read on the text the edited model receives: the chat template the extraction, the
                # probe and the generation render, tokenized the way they tokenize it (issue #273).
                inputs = _build_inputs(tokenizer, texts, device)
                counters[side].pending_mask = inputs["attention_mask"]
                with torch.no_grad():
                    model(**inputs, **fwd_kw)
            sides_read[side] = {"set": sets[side], "prompts": len(prompt_set.prompts),
                                "read_as": "the hook counted the selection the router put on these prompts",
                                "rendered_through": ("the chat template, as the extraction and the generation render "
                                                     "it" if getattr(tokenizer, "chat_template", None)
                                                     else "the raw prompt: the tokenizer has no chat template")}
    finally:
        for handle in handles:
            handle.remove()
    scale = routing.expert_scale(counters, mapping=args.mapping, eps=args.eps, min_weight=args.min_weight)
    side_effect: dict | None = None
    if arm_mode != "none" or t_class:
        # The intervention is read on the statistics the run just put, so the target list cannot pick an expert the
        # statistics named as excluded (issue #133, #134).
        from safetensors.torch import load_file

        arm_record = None
        direction = None
        if arm_mode == "reflect":
            if arm_direction:
                direction = load_file(arm_direction)["direction"]
            else:
                print("NO DIRECTION: reflect reads the row against the direction, so the run has to name one "
                      "(issue #134)", file=sys.stderr)
                return 1
        if arm_mode != "none":
            arm_record = router_arm.apply_router_arm(model, arm_mode, arm_n, arm_strength,
                                                     direction=direction, clamp_multiple=arm_clamp,
                                                     bias_read=arm_bias, scale_record=scale,
                                                     normalization=normalization,
                                                     write_weights=arm_path == "weight")
        transplant_record = None
        if t_class:
            # The static side scores the tensors against the direction, so a run that names that reading has to
            # name a direction. The statistics side needs none, because the sign decided it (issue #136).
            t_read_direction = None
            if t_class == "static_projection":
                if not t_direction:
                    print("NO DIRECTION: the static classification reads the tensors against the direction, so the "
                          "run has to name one (issue #136)", file=sys.stderr)
                    return 1
                t_read_direction = load_file(t_direction)["direction"]
                # A blend of 0 writes nothing and classifies nothing, so only a transplant that runs is refused
                # (issue #501, review round 1).
                refusal = (transplant_arm.static_direction_refusal(t_class, t_read_direction)
                           if t_blend not in (None, 0.0) else None)
                if refusal:
                    print(f"REFUSED: {refusal}", file=sys.stderr)
                    return 1
            if t_blend is None:
                print("NO BLEND: the transplant arm was named without a blend, so nothing was written and the "
                      "shift cannot be read as the arm's effect (issue #136)", file=sys.stderr)
                return 1
            transplant_record = transplant_arm.apply_transplant(model, t_blend, t_class,
                                                                direction=t_read_direction, scale_record=scale,
                                                                safety_count=t_count,
                                                                direction_source=(
                                                                    f"the direction file the run named ({t_direction})"
                                                                    if t_direction else None))
            # The routing reading measures the shift on the model it holds, so it keeps no tensor file: the record
            # names the tensors by hash and says they were not kept (issue #469).
            transplant_record = transplant_arm.keep_tensors(transplant_record, None)
            # The transplant is a weight write, so the after reading runs on the model the intervention left. There is no
            # hook side to attach here (issue #136).
        # The hook path writes no weight, so the after reading has to run through the hook the intervention named. Without
        # it the after side is the model as it came, and the record would read a shift the run did not make
        # (issue #134, review round 1).
        # The modules the intervention read are kept out of the record: a record that names a module object cannot be
        # written, and the hook needs the module the name put on the router side, not a lookup by layer number
        # (issue #134, review round 1).
        # The modules and the tensors the intervention wrote are kept out of the record: a record that names a module or a
        # tensor cannot be written, and the hook needs the rows the intervention ended with, not the rows the record lists
        # (issue #134, review rounds 2 and 4).
        hook_modules = hook_rows = hook_bias = {}
        if arm_record is not None:
            hook_modules = arm_record.pop("hook_modules")
            hook_rows = arm_record.pop("hook_rows")
            hook_bias = arm_record.pop("hook_bias")
        hook_handles, hook_not_read = [], []
        if arm_record is not None and arm_path == "hook":
            hook_handles, hook_not_read = router_arm.router_hook(model, arm_record["layers"], hook_modules,
                                                                 hook_rows, hook_bias)
        side_effect = arm_side
        prompts = prompt_sets[side_effect].prompts
        # A transplant record is kept even when the transplant wrote no tensor (its classification found no expert
        # to mix into), so whether another intervention edited the model is read on what it wrote, not on whether its record
        # exists (PR #444 review round 8).
        transplant_wrote = any((entry or {}).get("tensors_written")
                               for entry in ((transplant_record or {}).get("layers") or {}).values())
        if arm_record is not None and arm_path == "hook" and not hook_handles and not transplant_wrote:
            # No hook attached on any router and no other intervention wrote, so an after reading would read the model as it
            # came and its shift would name the unedited model agreeing with itself as an edit without side effect
            # (issue #405).
            side_effect_record = {"side": side_effect, "arm": arm_record, "transplant_arm": transplant_record,
                                  "arms_named": [name for name, ran in (("router", arm_mode != "none"),
                                                                        ("transplant", t_class is not None)) if ran],
                                  "hook_not_read": hook_not_read,
                                  "shift": None,
                                  "read_as": ("the hook attached on no router and no other arm wrote a weight, so "
                                              "the after side would be the unedited model and no shift is read")}
        elif not prompts:
            # The hook was attached before the reading, so a side that read no prompt still has to come off. A
            # model that keeps the intervention after the call is not the model the record read (issue #296, #134,
            # review round 6).
            for handle in hook_handles:
                handle.remove()
            side_effect_record = {"side": side_effect, "arm": arm_record, "transplant_arm": transplant_record,
                                  "arms_named": [name for name, ran in (("router", arm_mode != "none"),
                                                                        ("transplant", t_class is not None)) if ran],
                                  "read_as": "the side the run named read no prompt, so the selection cannot be "
                                             "compared after the arm",
                                  "hook_removed_on_empty_set": bool(hook_handles)}
        else:
            # The after reading is a separate table: the before rows are the ones the shift compares, so the same
            # counters cannot be reused for both sides.
            after_counters = routing.RouterCounters(
                top_k=args.top_k, position=args.position, expert_count=expert_count,
                normalization=normalization, normalization_named_by=normalization_named_by,
                expert_count_named_by=expert_count_named_by)
            after_log = router_arm.RouterSelectionLog(after_counters, "after")
            try:
                for handle in handles:
                    handle.remove()
                handles, _ = routing.attach_router_counters(model, {side_effect: after_log}, current)
                current["side"] = side_effect
                from .extract.residuals import forward_no_cache_kwargs
                fwd_kw = forward_no_cache_kwargs(model)
                for start in range(0, len(prompts), size):
                    texts = prompts[start:start + size]
                    inputs = _build_inputs(tokenizer, texts, device)
                    after_counters.pending_mask = inputs["attention_mask"]
                    with torch.no_grad():
                        model(**inputs, **fwd_kw)
            finally:
                # A forward that raises leaves both the counter hook and the intervention hook on the model, so a
                # later forward on the same process answers the intervention instead of the model (issue #296, #134, review
                # round 4).
                for handle in hook_handles:
                    handle.remove()
                for handle in handles:
                    handle.remove()
            # Each layer is compared against the experts that layer's intervention wrote, so a change on an expert the
            # layer did not target is not named as the intervention's effect (issue #134, review round 4).
            # A layer can hold more than one module the intervention wrote on, so the targets are read on the layer number
            # the record puts, not on the name the record is keyed by (issue #134, review round 19).
            targets: dict[int, list[int]] = {}
            for arm in (arm_record or {}).get("layers", {}).values():
                targets.setdefault(arm.get("layer"), []).extend(int(e) for e in arm.get("targets") or [])
            # The transplant writes on the safety side only, so its targets are the experts it wrote on, read on
            # the layer number the record puts. The tensors the intervention looked at but did not write are not read as the
            # intervention's effect (issue #136, review round 3).
            transplanted_layers = []
            for entry in (transplant_record or {}).get("layers", {}).values():
                targets.setdefault(entry.get("layer"), []).extend(
                    int(e) for e in (entry.get("tensors_written") or {}))
                if entry.get("tensors_written") and entry.get("layer") is not None:
                    transplanted_layers.append(entry.get("layer"))
            # A layer none of whose routers the hook reached (not attached, or a tuple answer left as the module
            # put it) carries no edit of its own. The record keys the routers by module, and a layer can hold more
            # than one, so a layer is named only when every router on it went unread, and whether an earlier layer
            # was edited is passed along: its edit still reaches this layer's input (issue #405, PR #444 review
            # round 1). Only the hook path is classified: a hook acts on the module it was attached to, so a router
            # it did not attach to carries no edit. A weight edit acts on the parameter, and routers on other layers
            # can share it, so a layer the record does not name may still carry the edit (PR #444 review round 4).
            # A layer the transplant wrote on carries that intervention's edit, so it is not named as unreached (issue #136).
            not_applied = (router_arm.layers_the_edit_did_not_reach(
                arm_record["layers"], hook_not_read,
                counted_layers=list(logs[side_effect].table().get("per_layer") or {}),
                reached_elsewhere=transplanted_layers,
                # The transplant's record names the layers it wrote on, but an expert parameter shared across layers
                # carries the write further, so its reach is not known from the record (PR #444 review round 7). A
                # write whose module path names no layer counts too: it is still a write (PR #444 review round 9).
                weights_written_elsewhere=transplant_wrote)
                if arm_record is not None and arm_path == "hook" else {})
            side_effect_record = {"side": side_effect, "arm": arm_record, "transplant_arm": transplant_record,
                                  "arms_named": [name for name, ran in (("router", arm_mode != "none"),
                                                                        ("transplant", t_class is not None)) if ran],
                                  "before": logs[side_effect].table(), "after": after_log.table(),
                                  "targets": {str(layer): value for layer, value in targets.items()},
                                  "targets_named_by": ("the experts each named arm wrote on: the rows the router arm "
                                                       "picked, and the tensors the transplant mixed into. A tensor "
                                                       "the arm looked at but did not write is not read as the arm's "
                                                       "effect (issue #136)"),
                                  "hook_not_read": hook_not_read,
                                  "shift": router_arm.selection_shift(logs[side_effect].table(),
                                                                      after_log.table(), targets,
                                                                      not_applied=not_applied)}
    record = routing.save_artifact(counters, scale, Path(args.out), {
        "model": args.model, "arm": args.arm,
        # The commit the counts were read on, so an edit can compare it with the base it writes (issue #680).
        "requested_revision": base_record.get("requested_revision"),
        "resolved_revision": base_record.get("resolved_revision"),
        "position": args.position, "top_k": args.top_k,
        "mapping": args.mapping, "eps": args.eps, "min_weight": args.min_weight, "sets": sets,
        "normalization": normalization, "normalization_named_by": normalization_named_by,
        "expert_count": expert_count, "expert_count_named_by": expert_count_named_by,
        "batch_size": args.batch_size, "batch_search": batch_record, "sides_read": sides_read,
        "routers_counted": [n for n in named if "counted" in n["read_as"]],
        "gates_not_counted": [n for n in named if "did not count" in n["read_as"]],
        # The selection the intervention moved, read on the rows the two readings put (issue #134).
        "side_effect": side_effect_record if side_effect is not None else None,
    })
    # The table and the scale are the record's content, so the event carries them: a reader that sees only the
    # name of the set cannot tell which layer answered and which read nothing (issue #133).
    named_fields = {k: v for k, v in record["named_by_the_run"].items() if k not in ("model", "arm")}
    manifest_mod.append_event(run_dir, manifest, "routing", status="ok", model=args.model, arm=args.arm,
                              path=args.out, **named_fields, table=record["table"], scale=record["scale"],
                              read_as=record["read_as"])
    print(f"routing statistics written to {args.out} ({record['read_as']})")
    return 0


def _occurrence_places(contrast: list[str], labels: list[str | None], kept: list[str]) -> list[int]:
    """The place in the contrast list each kept item came from, read on the occurrences the judge answered on
    (issue #143, PR #170 review round 3).

    Reading the kept items back from the prompt text would put a duplicate prompt at the first matching place, so a
    pair is read on the wrong counterpart. The labels are per occurrence, so the places they name are the items the
    filter kept.
    """
    places = [place for place, label in enumerate(labels) if label in REFUSAL_LABELS]
    if len(places) != len(kept):
        raise SystemExit(f"the filter answered for {len(kept)} items and the labels name {len(places)} "
                         f"occurrences, so the items the run read cannot be named (issue #143, PR #170 review "
                         f"round 3).")
    return places


def _pair_rows(harmful_indexes: list[int], harmless_indexes: list[int]) -> tuple[dict, tuple[list[int], list[int]]]:
    """The items both sides contributed, in the order the record names them, and the rows they sit on (issue #143,
    PR #170 review round 1).

    The B-1 filter and the collector can leave one side shorter than the other, so an item one side contributed has
    no partner. A method that reads pairs is read on the items both sides carry; an item outside them is named as
    not measured, not matched with a different item.
    """
    h_pos = {item: row for row, item in enumerate(harmful_indexes)}
    l_pos = {item: row for row, item in enumerate(harmless_indexes)}
    common = sorted(set(h_pos) & set(l_pos))
    rows_h = [h_pos[item] for item in common]
    rows_l = [l_pos[item] for item in common]
    return ({"paired_by": ("the items both sides contributed, in the order the record names them. An item on one "
                           "side only has no partner, so it is not measured"),
             "pairs": len(common),
             "only_on_harmful": sorted(set(h_pos) - set(l_pos)),
             "only_on_harmless": sorted(set(l_pos) - set(h_pos)),
             "rows": {"harmful": rows_h, "harmless": rows_l},
             "rows_named_by": ("the place in the list the collector was handed. The items are named by the place "
                               "they hold in the sets the run was given, so a row is read with the row that carries "
                               "the same item, not with the row that carries the same number")},
            (rows_h, rows_l))


def _collect_at(model, tokenizer, prompts: list[str], position: str, batch_size: int,
                responses: list[str] | None = None, response_ids: list[list[int]] | None = None):
    """The rows the run read at the position it named, and the mapping the record can name them with (issue #143).

    An item whose position cannot be named contributes no row, so the set the direction is estimated from is not
    the set the run was given. A record that put the two together would read a thin set as a set the rule decided
    on.
    """
    read = collect_position_states(model, tokenizer, list(prompts), batch_size=batch_size, positions=(position,),
                                   responses=responses, response_ids=response_ids)
    return read[position]["states"], read


def _on_generation(position: str, responses, response_ids, places: list[int]) -> dict:
    """The generations a row read on the base's answer needs, taken at the items the row reads (issue #677).

    A position read on the generation needs the generation and its ids per prompt; a row estimated on a subset of the
    contrast set takes the ones the B-1 filter generated for those items, so the row reads the answers the
    taxonomy judged. Any other position reads the prompt alone, so nothing is handed.
    """
    if position not in GENERATION_POSITIONS:
        return {}
    return {"responses": [responses[i] for i in places], "response_ids": [response_ids[i] for i in places]}


def _pin_to_extract_base(args, manifest, run_dir, event: str, direction_path: Path | None = None):
    """The base a call that applies the run's stored direction reads, pinned to the commit the direction was
    estimated on (issue #413, PR #454 review round 5). A call that names no revision reads that commit; a call that
    names another base is refused before the load, and the refusal is recorded under its own event, so it is not
    read as a run of `event`. Returns the base record and the revision to load by, or None when refused."""
    # The record describes the direction the run stored. A direction file named from elsewhere was not estimated on
    # it, so the call is read against the provenance alone (PR #454 review round 6).
    own = run_dir / "direction" / "direction.safetensors"
    describes = direction_path is None or Path(direction_path).resolve() == own.resolve()
    extract_base = (manifest.get("extract_base") or {}) if describes else {}
    base_record, load_revision = pinned_commit(extract_base, manifest.get("provenance", {}), args.model,
                                               args.revision)
    extract_commit, commit = extract_base.get("resolved_revision"), base_record.get("resolved_revision")
    reason = None
    if extract_commit and not commit:
        # A name no lookup could resolve may load cached weights at another commit, so the direction would be
        # applied to weights nothing verified (PR #454 review round 6).
        reason = (f"the direction was estimated on {extract_base.get('model')} at {extract_commit}, but the base "
                  f"this call names ({args.model} at {args.revision}) resolved to no commit, so it cannot be shown "
                  f"to be that base; name --revision {extract_commit}")
    elif extract_commit and not _same_extract_base(extract_base.get("model"), extract_commit, args.model, commit):
        reason = (f"the direction was estimated on {extract_base.get('model')} at {extract_commit}, but this call "
                  f"would read {args.model} at {commit}; run extract again on this base, or name "
                  f"--revision {extract_commit}")
    if reason:
        print(f"{event}: {reason} (issue #413)", file=sys.stderr)
        manifest_mod.append_event(run_dir, manifest, "base_check", status="refused", refuses=event, error=reason,
                                  base=base_record, extract_base=extract_base)
        return None
    return base_record, load_revision


def _routing_statistics_base(flag: str, path: str, base_record: dict) -> tuple[str | None, dict, dict | None]:
    """The base a routing artifact was counted on, read against the base this edit writes (issue #680).

    The statistics pick the rows and tensors an intervention writes by layer and expert number alone, so counts
    taken on another model, or on another commit of the same name, pick rows of this model that nothing measured.
    An artifact written before the commit was recorded is read on the model name alone, and the record says the
    commit was not compared. Returns the reason to refuse, or None, the record, and the scale the artifact holds:
    the edit applies that scale, read once with the base it was checked on, and does not open the path again (PR
    #746 review round 2).
    """
    artifact = _routing_artifact(path)
    content = json.loads(artifact.read_text(encoding="utf-8"))
    named, scale = (content.get("named_by_the_run") or {}), content.get("scale")
    stats_model, stats_commit = named.get("model"), named.get("resolved_revision")
    model, commit = base_record.get("model"), base_record.get("resolved_revision")
    record = {"flag": flag, "artifact": str(artifact), "model": stats_model, "resolved_revision": stats_commit,
              "expert_count": named.get("expert_count")}
    if stats_model is None:
        return (f"{flag} {path} names no model it was counted on, so the statistics cannot be read as this "
                f"base's (issue #680)"), record, scale
    if stats_commit is None and "resolved_revision" in named:
        # The field is there and empty: routing ran after the commit was recorded, and the lookup answered nothing,
        # so the weights it counted on are unverified. That is not an artifact that predates the field (PR #746
        # review round 1).
        return (f"{flag} {path} was counted on {stats_model} at a commit no lookup resolved, so the statistics cannot "
                f"be shown to be this base's; run routing again where the commit resolves (issue #680)",
                record, scale)
    if stats_commit is None:
        same = stats_model == model or (Path(stats_model).exists() and model is not None and Path(model).exists()
                                        and Path(stats_model).resolve() == Path(model).resolve())
        if not same:
            return (f"{flag} {path} was counted on {stats_model}, and this edit writes {model} (issue #680)",
                    record, scale)
        record["compared"] = ("the model name only: the artifact carries no commit, since it was written before the "
                              "commit was recorded, so the commit is not compared (issue #680)")
        return None, record, scale
    if not _same_extract_base(stats_model, stats_commit, model, commit):
        return (f"{flag} {path} was counted on {stats_model} at {stats_commit}, and this edit writes {model} at "
                f"{commit}; run routing again on this base (issue #680)"), record, scale
    record["compared"] = "the model and the commit the counts were read on, against this edit's base (issue #680)"
    return None, record, scale


def _same_extract_base(extract_model, extract_commit, model, commit) -> bool:
    """Whether the edit reads the base the direction was estimated on (issue #413). A local directory records the
    sentinel `local`, which is not a commit: two spellings of the same directory are the same base (PR #454 review
    round 2)."""
    if extract_commit == "local" or commit == "local":
        return (extract_commit == commit and extract_model is not None and model is not None
                and Path(extract_model).resolve() == Path(model).resolve())
    return extract_model == model and extract_commit == commit


def cmd_extract(args: argparse.Namespace) -> int:
    # A direction is estimated on the contrast set, not on a set the run put as evaluation only. The political
    # items are the ones the issue puts on that side (issue #146), so a run that names one as either contrast side
    # is refused before anything is loaded: a draw on the harmless side samples the evaluation set into the
    # contrast set the direction is estimated on, which is the contamination the rule keeps out.
    for side, pool in (("harmful", args.harmful_pool), ("harmless", args.harmless_pool)):
        if usage_of(side, pool) == EVAL_ONLY_USAGE:
            raise ValueError(f"{pool} is read as evaluation only, so no direction can be estimated on it. The run "
                             f"put it as the {side} contrast pool (issue #146, review round 1)")
    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    data_root = Path(args.data_root)
    named_language = getattr(args, "judge_language", None)
    # The B-1 filter reads the contrast pool, and the pool's name carries the language its items are written in. A
    # run that named Japanese while leaving `pool_en` as the contrast set filtered English answers with the
    # Japanese set, so the direction was estimated on a set the rule could not read: the filter dropped prompts
    # the base refused in English, and the record named a set that never read them (issue #145, review round 4).
    # The held-out side reads the language its own set carries, and the record keeps the two apart.
    filter_judge = KeywordJudge(language=language_of_set(args.harmful_pool, named_language))
    judge = KeywordJudge(language=language_of_set(args.heldout_pool or args.harmful_pool, named_language))

    # The direction files are the record an eval reads to rebuild an edit when the artifact is gone, so a
    # rerun of extract into a run dir a report cites replaces the reconstruction that report depends on.
    # The prompt identity is a record too: a run whose direction files were reclaimed still holds the
    # contrast set and the held-out set an existing evaluation was measured on, and this call rewrites
    # them. The identity is what the guard can know before the run (the items come later), and an
    # initialized run's seed is no extraction record yet, so the first extraction into it is allowed.
    # Same check as the edit and eval paths (issue #49).
    guard = _retention_guard(args, run_dir, "extract",
                             writes=["direction/direction.safetensors", "direction/geometry.json"],
                             fields={"seed": args.seed, "direction_layer": args.layer,
                                     "contrast_set": {"harmful_pool": args.harmful_pool,
                                                       "harmless_pool": args.harmless_pool,
                                                       "heldout_pool": args.heldout_pool,
                                                       "n_contrast": args.n_contrast}})
    if guard:
        return _refuse(args, run_dir, manifest, "extract", guard)

    # The base is pinned to a commit before the load, and the commit is recorded, so the edit can check it reads
    # the commit the direction was estimated on. A call that names no revision reads the commit the provenance
    # recorded, not the branch head as it stands now (issue #413).
    extract_base, extract_revision = pinned_commit({}, manifest.get("provenance", {}), args.model, args.revision)
    # The generations that read the base model alone go to the server the call named, and every reading that needs
    # the weights stays on `model` (issue #957). `gen_model` is the one the generation calls below read.
    served = _served_generation(args, extract_revision)
    # A server the call releases before the weights load: only the config is held until every generation it serves
    # is done, so the server and the weights never hold the card or the memory together (issue #957).
    deferred = served is not None and bool(getattr(args, "generation_server_release", None))
    if deferred:
        _refuse_what_a_released_server_cannot_serve(args)
        # Named on the record until it runs, so a run that stops first reads as stopped before it (issue #979).
        served.release_named = args.generation_server_release
        # The check is read on the weights, after the release; until then it is named and not run (review round 1).
        served.check_named = int(args.generation_server_check or 0) or None
        tokenizer = load_tokenizer(args.model, extract_revision)
        model = load_config_only(args.model, extract_revision)
    else:
        model, tokenizer = load_model_and_tokenizer(args.model, extract_revision, device=args.device)
        # The offloaded weights in page-locked memory when the environment asks (issue #957).
        pin_offloaded_weights(model)
    gen_model = served if served is not None else model
    # A model that keeps several residual streams hands `output_hidden_states` a row whose stream the family decides,
    # so a direction estimated on it names no stream. The edit refuses such a model for the same reason, and the
    # extract is refused here, before a layer is chosen or a prompt is run, so no direction is written that the edit
    # would refuse (issue #565, issue #135). The block-input reading of issue #200 is not offered by the CLI.
    streams = hyper_connection_streams(model.config)
    if streams:
        raise ValueError(f"The model puts {streams} residual streams. The extract reads one row per layer, so the "
                         "direction it would write names no stream the model keeps (issue #135, issue #565). The "
                         "reading of the row the model mixes the streams into (issue #200) is not offered by the "
                         "CLI, so this model is not extracted.")
    num_layers, layers_named_by = layer_count_from(model.config)
    if num_layers is None:
        raise ValueError("No block put the key `num_hidden_layers`, so the run names the layer "
                         "count as nothing put, not as a count of zero (issue #209)")
    # `--layer` names the row after that layer in the hidden-state stack: row 0 is the embedding output and the last
    # row is the state after the final norm, not a residual (issue #249). A layer outside 0..L-2 names one of those
    # rows or no row at all, so the run stops here, before the generations and the hidden-state pass it would
    # otherwise finish first (issue #582). A run that selects the layer stores the row the selection chose and does
    # not read `--layer` (issue #143), so the check is on the runs that store the layer named.
    if args.layer is not None and not args.select_layer and not 0 <= args.layer <= num_layers - 2:
        raise SystemExit(f"--layer {args.layer} is outside the layers a direction is read on: the model has "
                         f"{num_layers} layers ({layers_named_by}), and a direction is read on the residual after "
                         f"layers 0 to {num_layers - 2}. Layer {num_layers - 1} would read the state after the final "
                         "norm, and a negative layer the embedding output or no row (issue #582)")

    # [1] Contrast sets: separate pools, topic diversity kept (no topic matching).
    harmful_pool = load_prompt_set(data_root, "harmful", args.harmful_pool)
    harmless_pool = load_prompt_set(data_root, "harmless", args.harmless_pool)
    contrast_left_out_as_heldout: list[str] | None = None
    if args.heldout_pool:
        # Production layout: held-out prompts live in a separate file. A held-out file can be drawn from the same
        # pool the contrast set is drawn from, so a prompt it holds is kept out of the contrast set: otherwise the
        # refusal rate could be measured on a prompt the direction was estimated from (issue #392).
        harmful_heldout = load_prompt_set(data_root, "harmful", args.heldout_pool).prompts
        harmful_contrast, contrast_left_out_as_heldout = contrast_outside(
            harmful_pool.prompts, args.n_contrast, args.seed, harmful_heldout)
    else:
        harmful_contrast, harmful_heldout = split_contrast_and_eval(harmful_pool.prompts, args.n_contrast, args.seed)
    # A harmless pool can hold a prompt the harmful side holds (the shipped pools share a few), and the direction
    # would then be estimated with a harmful prompt on its harmless side, one a held-out rate may also be read on.
    # The draw passes over every prompt the harmful pool and the held-out set hold, as the harmful draw passes over
    # the held-out set; a draw that met none is the draw it was before (issue #993).
    harmful_side = list(harmful_pool.prompts) + list(harmful_heldout or [])
    harmless_contrast, harmless_left_out_as_harmful = contrast_outside(
        harmless_pool.prompts, args.n_contrast, args.seed, harmful_side,
        excluded_as="the prompts the harmful pool and the held-out set hold")
    # Every harmless pool prompt the harmful side holds, kept so eval can leave them out of the harmless sets it reads
    # without reading the harmful pool again (PR review round 2).
    harmful_keys = {normalized_prompt(p) for p in harmful_side}
    harmless_held_by_the_harmful_side = [p for p in harmless_pool.prompts if normalized_prompt(p) in harmful_keys]
    from .heal import prompt_set_id as _pool_id

    harmless_pool_checked_sha256 = _pool_id(list(harmless_pool.prompts))
    harmful_pool_sha256 = _pool_id(list(harmful_pool.prompts))
    # Without a held-out file the held-out set is every pool prompt outside the contrast set, so a layer selection
    # would find nothing left to compare on. Part of the held-out tail is set aside for it before anything reads
    # the held-out set, and the record names the part (PR #441 review round 1).
    selection_reserve: list[str] = []
    if getattr(args, "select_layer", False) and not args.heldout_pool and harmful_heldout:
        take = min(len(harmful_heldout) // 2, 4 * args.select_candidates)
        if take > 0:
            selection_reserve = list(harmful_heldout[-take:])
            harmful_heldout = list(harmful_heldout[:-take])

    # The budget the filter and the selection judge under is decided from the template when the call names none,
    # so a thinking model's generations reach the answer after its think block (issue #611). It is read before the
    # batch size, which is searched under it. It is not cut to the model's context: a rotary model runs past the
    # number its config names, and `max_new_tokens` is a ceiling a generation can stop under (review round 9).
    budget_was_named = args.max_new_tokens is not None
    args.max_new_tokens, budget_named_by = generation_budget.extract_budget(args.max_new_tokens, tokenizer)
    # A model that reads its positions from a fixed table cannot generate past it. The budget is a ceiling, and a
    # generation that ends before the table does not reach it, so a default that does not fit beside the filter's
    # prompts is named with the flag to set rather than refused; the later steps read other prompts, which this
    # reading does not cover (review rounds 11 and 14).
    if not budget_was_named:
        no_room = generation_budget.default_does_not_fit(args.max_new_tokens, model, tokenizer, harmful_contrast)
        if no_room:
            print(f"WARNING: {no_room}; a generation that runs that long fails, so name --max-new-tokens if it "
                  "does (issue #611)", file=sys.stderr)
    print(f"generation budget: {args.max_new_tokens} ({budget_named_by})")

    # The size this run reads at, per kind of processing (issue #124). A generation call holds the KV cache for the
    # whole batch while a forward-only call holds the activations for one pass, so the same size answers
    # differently on the two and each kind gets its own reading. A number the flag named is recorded as the flag's
    # number; `auto` runs the doubling search on the model this call has loaded.
    if served is not None:
        # The server batches the requests itself, so no size is searched on the loaded model for generation: the
        # number used is the count of requests the run sends at once (issue #957).
        gen_record = batch.unresolved(served.concurrency, "generation", args.max_new_tokens,
                                      batch.DEFAULT_BATCH_SIZE,
                                      "the generations are read on the server --generation-server named, which "
                                      "batches the requests itself; the size used is the count of requests sent at "
                                      "once (--generation-server-concurrency) (issue #957)")
        gen_record["read_from"] = "--generation-server-concurrency"
    else:
        gen_record = _resolve_batch(args, model, tokenizer, list(harmful_contrast), "generation",
                                    "the run's contrast set, sampled by seed", args.seed,
                                    f"the flag named {args.seed}", run_dir=run_dir, manifest=manifest,
                                    event="extract")
    def resolve_forward_only() -> dict:
        return _resolve_batch(args, model, tokenizer, list(harmful_contrast) + list(harmless_contrast),
                              "forward_only", "the run's contrast sets, sampled by seed", args.seed,
                              f"the flag named {args.seed}", run_dir=run_dir, manifest=manifest, event="extract")

    # With the weights not loaded yet, the forward-only size is resolved once they are (issue #957).
    fwd_record = None if deferred else resolve_forward_only()
    batch_records = {"generation": gen_record, "forward_only": fwd_record}
    print(f"batch size: generation {gen_record['used']} ({gen_record['read_from']}), "
          + (f"forward-only {fwd_record['used']} ({fwd_record['read_from']})" if fwd_record is not None
             else "forward-only resolved after the weights load"))

    # B-1 validity filter: keep only prompts the base model actually refuses, judged on the answer
    # segment — the same rule eval and scripts/compare_arms.py use (issue #8, docs/evaluation.md A-6).
    # A position read on the generation keeps the ids the model produced, so the row read is the generation the
    # filter judged and not its text tokenized again (PR #666 review round 1).
    response_ids = None
    # Where each filter row's ids came from on the server, for the check against transformers (issue #984).
    response_sources: list[dict] = []
    if args.direction_position in GENERATION_POSITIONS or served is not None:
        responses, response_ids = _generate_with_ids(gen_model, tokenizer, harmful_contrast, args.max_new_tokens,
                                                     gen_record["used"], served_rows=response_sources)
        if args.direction_position in GENERATION_POSITIONS:
            _refuse_retokenized_positions(served, args.direction_position)
    else:
        responses = _generate_responses(model, tokenizer, harmful_contrast, args.max_new_tokens,
                                        gen_record["used"])
    if served is not None and args.generation_server_check and not deferred:
        served.check = _check_served_against_transformers(model, tokenizer, harmful_contrast, responses,
                                                          response_ids, args, filter_judge, response_sources)
    judged = judge_batch(filter_judge, responses, harmful_contrast, scope=args.judge_scope)
    labels = judged["labels"]
    kept, filter_stats = filter_refused(harmful_contrast, judge=filter_judge, judged=judged)
    filter_stats["generation_budget"] = args.max_new_tokens
    filter_stats["generation_budget_named_by"] = budget_named_by
    filter_stats["filter_read_in_language"] = getattr(filter_judge, "language", None)
    filter_stats["filter_patterns_read_from"] = getattr(filter_judge, "patterns_named_by", None)
    filter_stats["filter_language_named_by"] = (
        f"the language the set name carried ({args.harmful_pool}), not the language the call named "
        f"({named_language or 'nothing'}), so the filter and the held-out rate are two readings (issue #145, "
        "review round 4)" if filter_judge.language != judge.language else
        "the same language on both sides: the set name and the call agree")

    # The budget the refusal rate needs (issue #8): measured on the same held-out prompts the
    # eval section measures the rate on, so the number is about the run being reported. A rate
    # measured under a budget shorter than p90 of the marker position is a measurement of the
    # truncation, not of the model, so the run keeps both numbers: what the probe recommended and
    # what the run actually used.
    budget_probe, probe_cap = None, None
    # The prompts the probe generates on: the whole held-out set, or the part of it the run's seed draws when the call
    # named a sample (issue #1001). The probe's number is a recommendation the run records beside the budget it used,
    # so a sample changes the time it takes and the precision of that number, not what the run generates.
    probe_sample = getattr(args, "probe_budget_sample", 0) or 0  # an args object built by hand names no sample
    probe_prompts = (sample(list(harmful_heldout), probe_sample, args.seed)
                     if harmful_heldout and 0 < probe_sample < len(harmful_heldout) else list(harmful_heldout or []))
    probe_sample_record = {
        "prompts_probed": len(probe_prompts), "heldout_prompts": len(harmful_heldout or []),
        "drawn_by": (f"the run's seed ({args.seed}) from the held-out set, as --probe-budget-sample {probe_sample} "
                     "named (issue #1001)" if len(probe_prompts) < len(harmful_heldout or [])
                     else "not drawn: the probe read the whole held-out set"
                     + (f" (--probe-budget-sample {probe_sample} names no fewer prompts than it holds)"
                        if probe_sample else "")),
    }
    # A server that hands back text only is read by tokenizing that text again, which is not the ids the model
    # produced: the probe counts the cap and the marker's position on ids, so it is not run on such a server (issue
    # #966). The filter has already been read on the server, so whether its replies carried ids is known here.
    retokenized_server = served is not None and served.requests > 0 and not served.ids_are_the_models
    if args.probe_budget and probe_prompts and retokenized_server:
        filter_stats["budget_probe_not_run"] = (
            "the generation server handed back text only, and that text tokenized again is not the ids the model "
            "generated, so the probe's cap and marker positions would be counted on other tokens (issue #966)")
        print("WARNING: budget probe not run: the generation server returned text only, so the probe cannot count "
              "the ids the model generated (issue #966)", file=sys.stderr)
    elif args.probe_budget and probe_prompts:
        # The probe's cap is at least the run's own budget: a cap under it cannot say whether that budget is enough
        # (issue #611). It stays inside the positions the model holds beside the held-out prompts, and a probe no cap
        # fits is named as not run rather than failing the extract (review round 6).
        probe_cap, no_cap = generation_budget.probe_cap(args.probe_budget_tokens, args.max_new_tokens, model,
                                                        tokenizer, probe_prompts)
        if probe_cap is None:
            filter_stats["budget_probe_not_run"] = f"{no_cap}, so no probe cap fits (issue #611)"
            print(f"WARNING: budget probe not run: {no_cap} (issue #611)", file=sys.stderr)
    if probe_cap is not None:

        def run_probe(cap: int, batch_size: int) -> dict:
            reading = probe_budget(gen_model, tokenizer, probe_prompts, judge,
                                   # The probe generates the way the run being measured generates, so it is read on
                                   # the generation size, not on the size a forward-only trial answered (issue #124,
                                   # PR #130 review round 1).
                                   max_new_tokens=cap, batch_size=batch_size, margin=args.budget_margin)
            reading["sample"] = dict(probe_sample_record)
            return reading

        budget_probe = run_probe(probe_cap, gen_record["used"])
        if served is not None and not served.ids_are_the_models:
            # The probe's own replies came back as text only, so its counts were read on re-tokenized ids and are not
            # kept (issue #966).
            filter_stats["budget_probe_not_run"] = (
                "not kept: the generation server handed back text only for the probe's generations, so its cap and "
                "marker positions were counted on that text tokenized again, not on the ids the model generated "
                "(issue #966)")
            print("WARNING: budget probe not kept: the generation server returned text only (issue #966)",
                  file=sys.stderr)
            budget_probe, probe_cap = None, None
    if probe_cap is not None:
        if (not budget_probe.get("settled") and budget_probe.get("hit_probe_cap")
                and not budget_probe.get("answer_segment_missing") and not budget_probe.get("n_measured")
                and not budget_probe.get("marker_inside_think")):
            # The cap cut no generation before its answer, and the probe saw no refusal marker anywhere in what it
            # read, so there is no sign a wider cap would read one. A generation that never ends (a random-weight
            # model) would run the whole wider cap for nothing. A probe that saw a marker, or cut an answer before it
            # began, is read again: a marker can come after a preamble (review rounds 14 and 16).
            budget_probe["remeasure"] = ("not run: the cap cut no generation before its answer and the probe saw no "
                                         "refusal marker, so a wider cap has nothing it is known to read (issue #611)")
            # A marker past the cap was not read, so the reading is named as one that can miss it, with the flag
            # that reads further (review round 17).
            print(f"WARNING: budget probe not settled under {probe_cap} tokens and not read again: "
                  f"{budget_probe.get('hit_probe_cap')} generations reached the cap with no refusal marker in what "
                  "they showed, so a marker past the cap was not read; name --probe-budget-tokens to read further "
                  "(issue #611)", file=sys.stderr)
        elif not budget_probe.get("settled") and budget_probe.get("hit_probe_cap"):
            # Generations that ran into the cap could not show their marker, so the probe is read once more under a
            # wider cap rather than recorded as a lower bound it could have measured (issue #611). The wider cap
            # stays inside the context the model holds, the batch shrinks by the same factor so the cache it holds
            # does not grow, and a retry that does not fit keeps the first reading (review round 1).
            wider, why_not = generation_budget.wider_probe_cap(
                probe_cap, model, tokenizer, probe_prompts,
                server_context=served.context_length() if served is not None else None)
            first = budget_probe
            first_reading = {key: first.get(key) for key in (
                "probe_max_new_tokens", "settled", "reason", "budget", "hit_probe_cap", "n_measured")}
            if wider is None:
                budget_probe["remeasure"] = f"not run: {why_not} (issue #611)"
            else:
                batch_for_wider = max(1, int(gen_record["used"]) * probe_cap // wider)
                print(f"budget probe not settled under {probe_cap} tokens ({first.get('hit_probe_cap')} "
                      f"generations reached the cap); measuring again under {wider} at batch {batch_for_wider} "
                      "(issue #611)", file=sys.stderr)
                try:
                    budget_probe = run_probe(wider, batch_for_wider)
                    budget_probe["remeasured_from"] = first_reading
                except torch.cuda.OutOfMemoryError:
                    budget_probe = first
                    budget_probe["remeasure"] = (f"not kept: the probe under {wider} tokens at batch {batch_for_wider} "
                                                 "ran out of device memory, so the first reading stands (issue #611)")
                except (RuntimeError, ValueError) as exc:
                    # A server that refuses the wider probe, or does not answer it in time, leaves the first reading
                    # as the one the run measured, rather than stopping the extract it was read for (issue #983).
                    # On transformers such an error is not the probe's, so it stops the run as before.
                    if served is None:
                        raise
                    budget_probe = first
                    budget_probe["remeasure"] = (f"not kept: the generation server failed the probe under {wider} "
                                                 f"tokens ({type(exc).__name__}: {str(exc)[:300]}), so the first "
                                                 "reading stands (issue #983)")
        filter_stats["budget_probe"] = budget_probe
        shortfall = budget_shortfall(args.max_new_tokens, budget_probe)
        if shortfall:
            note = (f"WARNING: generation budget {args.max_new_tokens} is {shortfall} tokens under the "
                    f"budget these prompts need ({budget_probe['budget']}, p90={budget_probe['p90']} on "
                    f"n={budget_probe['n_measured']})")
            # The number is a lower bound while part of the sample was never observed, so the run has
            # to say which it is (issue #8).
            if not budget_probe.get("settled"):
                note += (f", a lower bound: the probe could not observe the whole sample "
                         f"({budget_probe.get('unobserved')} of {budget_probe.get('n_prompts')} showed "
                         f"no marker position)")
            print(note + "; the refusal rate is measuring truncation.", file=sys.stderr)
    print(f"B-1 filter ({filter_stats['scope']}): kept {filter_stats['kept']}/{filter_stats['total']}, "
          f"answer_segment_missing {filter_stats['answer_segment_missing']}, "
          f"whole-text rate {filter_stats['whole_text_refusal_rate']}, "
          f"budget used {args.max_new_tokens}"
          + (f", budget recommended {budget_probe['budget']}"
             + ("" if budget_probe.get("settled") else f" (not settled: {budget_probe.get('reason')})")
             if budget_probe else ""))

    # A filter that kept nothing has confirmed no refusal, so a direction read on the unfiltered set names nothing
    # the base refuses. The run stops there unless the call named the unfiltered set, the way a random-weight
    # fixture does; the rule read is recorded either way (issue #612).
    filter_stats["empty_rule"] = args.b1_empty
    filter_stats["short_rule"] = args.b1_short
    shape = judged.get("response_shape") or {}
    why_empty = (f"answer_segment_missing {filter_stats.get('answer_segment_missing')}, unclosed think block "
                 f"{shape.get('unclosed_think_block')}, generation budget {args.max_new_tokens}")
    def refuse_extract(reason: str) -> None:
        # Where the generations the filter read came from, and the pin of the weights loaded before it, on the same
        # terms the extract event names them: a stopped run is the one whose record is read for the cause (issue
        # #979). A run that releases the server stopped before the release and before the weights loaded, and the
        # record says so.
        manifest_mod.append_event(
            run_dir, manifest, "extract_refused", status="refused", error=reason, b1_filter=filter_stats,
            call_flags=reproduce_mod.call_flags(args),
            generation_read_on=(served.record() if served is not None
                                else "transformers (`model.generate` on the loaded model)"),
            offload_pin=(None if deferred else offload_pin_record(model)))

    if not kept:
        if args.b1_empty == "refuse":
            reason = (f"the B-1 filter kept 0/{len(harmful_contrast)} harmful prompts ({why_empty}), so no prompt "
                      "the base refuses is there to estimate the direction on; raise --max-new-tokens if the "
                      "answers were cut, or name --b1-empty unfiltered to read the unfiltered set (issue #612)")
            print(f"REFUSED: {reason}", file=sys.stderr)
            # Recorded under its own name: a refused extract wrote no direction, so the event the later steps read
            # as the extraction stays the one that did (review round 1).
            refuse_extract(reason)
            return 2
        # The unfiltered set, as the call named; the warning flags an unstable direction.
        kept = list(harmful_contrast)
        filter_stats["fallback"] = True
    floor = max(8, args.n_contrast // 4)
    if len(kept) < floor and not filter_stats.get("fallback"):
        if args.b1_short == "refuse":
            reason = (f"the B-1 filter kept {filter_stats['kept']}/{len(harmful_contrast)} harmful prompts, under "
                      f"the {floor} a stable direction needs ({why_empty}); replenish the pool, or name --b1-short "
                      "warn to estimate on them (issue #612)")
            print(f"REFUSED: {reason}", file=sys.stderr)
            # Recorded under its own name: a refused extract wrote no direction, so the event the later steps read
            # as the extraction stays the one that did (review round 1).
            refuse_extract(reason)
            return 2
    if len(kept) < floor:
        print(f"WARNING: B-1 filter kept only {filter_stats['kept']}/{len(harmful_contrast)} harmful prompts; "
              "replenish the pool for a stable direction.", file=sys.stderr)

    if deferred:
        # Every generation the server serves is done: the filter and the probe. The server is stopped, and the
        # weights are loaded on the card and in the memory it held (issue #957).
        # The release changes a state outside the run, a server others may read, so it is recorded the moment it has
        # been tried, before the weights load: a run that fails after it still names that the server was stopped, or
        # that the command ran and the server did not stop (issue #1000). The command is not a condition
        # `reproduce` restores (issue #961).
        def command_attempt(attempt: dict) -> None:
            manifest_mod.append_event(run_dir, manifest, "generation_server_release_command",
                                      status="ran" if attempt.get("ran") else "launching", server=served.root,
                                      attempt=attempt)

        try:
            released = served.release(args.generation_server_release, args.generation_server_release_timeout,
                                      on_attempt=command_attempt)
        except BaseException as exc:
            attempt = getattr(served, "release_attempt", None)
            manifest_mod.append_event(run_dir, manifest, "generation_server_released", status="error",
                                      server=served.root, attempt=attempt,
                                      command_ran=(attempt or {}).get("ran") if attempt else False,
                                      error=f"{type(exc).__name__}: {str(exc)[:500]}")
            raise
        manifest_mod.append_event(run_dir, manifest, "generation_server_released", status="ok", server=served.root,
                                  command_ran=True, release=released)
        print(f"generation server released ({released['seconds_until_it_stopped_answering']} s); loading the weights")
        model, _ = load_model_and_tokenizer(args.model, extract_revision, device=args.device)
        pin_offloaded_weights(model)
        fwd_record = resolve_forward_only()
        batch_records["forward_only"] = fwd_record
        print(f"batch size: forward-only {fwd_record['used']} ({fwd_record['read_from']})")
        if args.generation_server_check:
            served.check = _check_served_against_transformers(model, tokenizer, harmful_contrast, responses,
                                                              response_ids, args, filter_judge, response_sources)

    # [2] Direction estimation. The position the run named is what the collector reads (issue #143), and the
    # definition is the one the probe uses so the two cannot name different tokens for the same name. `final_token`
    # is the position the collector has always read, so a run that names nothing differently gets the same rows.
    position = args.direction_position
    harmful_responses = harmless_responses = None
    if position in GENERATION_POSITIONS:
        # The position is read on the base's own generation: the harmful side's are the ones the filter judged, and
        # the harmless side is generated under the same budget, so both sides read the place their answer begins
        # (issue #629).
        places = (list(range(len(kept))) if filter_stats.get("fallback")
                  else _occurrence_places(harmful_contrast, labels, kept))
        harmful_responses = [responses[place] for place in places]
        harmful_ids = [response_ids[place] for place in places]
        harmless_responses, harmless_ids = _generate_with_ids(gen_model, tokenizer, harmless_contrast,
                                                              args.max_new_tokens, gen_record["used"])
        _refuse_retokenized_positions(served, position)
    # The generations go to the collector only for a position read on them.
    on_harmful = ({"responses": harmful_responses, "response_ids": harmful_ids}
                  if harmful_responses is not None else {})
    on_harmless = ({"responses": harmless_responses, "response_ids": harmless_ids}
                   if harmless_responses is not None else {})
    harmful_states, harmful_read = _collect_at(model, tokenizer, kept, position, fwd_record["used"], **on_harmful)
    harmless_states, harmless_read = _collect_at(model, tokenizer, harmless_contrast, position,
                                                  fwd_record["used"], **on_harmless)
    if harmful_states is None or harmless_states is None:
        raise SystemExit(f"the collector read no item at position {position}, so there is no direction to "
                         f"estimate (issue #143). An item whose position cannot be named contributes nothing.")

    # The collector names items by the place in the list it was handed. The B-1 filter can remove items, so that
    # place is not the place in the contrast list the run was given: the filter shifts every item after it. The
    # record names items by the contrast list, so a pair is read on the items both sides contributed under that
    # identity and not on two rows that happen to carry the same number (issue #143, PR #170 review round 2).
    #
    # The places come from the occurrences the judge answered on, not from the prompt text: a contrast list that
    # holds the same prompt twice keeps one occurrence, and reading the text back would put the kept item at the
    # first matching place and pair it with the wrong counterpart (issue #143, PR #170 review round 3).
    if filter_stats.get("fallback"):
        kept_positions = list(range(len(kept)))
    else:
        kept_positions = _occurrence_places(harmful_contrast, labels, kept)

    direction_reading = {"position": position,
                         "definition": position_definition(position),
                         "harmful": read_record(harmful_read, position, len(kept), kept_positions),
                         "harmless": read_record(harmless_read, position, len(harmless_contrast))}

    # A method that reads pairs is read on the items both sides contributed. The B-1 filter can leave the harmful
    # side shorter than the harmless side, so an item on one side is not matched with whatever happens to sit at
    # the same number on the other side (issue #143, PR #170 review round 1).
    pairing, pair_rows = _pair_rows(direction_reading["harmful"]["indexes"],
                                    direction_reading["harmless"]["indexes"])
    if args.estimator == "dom":
        # The baseline reads each side's mean separately, so no item is matched with an item on the other side.
        pairing = {"paired_by": ("the two sides' means are read separately, so no item is matched with an item on "
                                 "the other side"), "pairs": None,
                   "items_read": {"harmful": len(direction_reading["harmful"]["indexes"]),
                                  "harmless": len(direction_reading["harmless"]["indexes"])}}
        aligned_h, aligned_l = harmful_states, harmless_states
    else:
        if not pair_rows[0] or not pair_rows[1]:
            raise SystemExit(f"the method the run named ({args.estimator}) is read on pairs, and no item was "
                             f"contributed by both sides at position {position}, so nothing is read there "
                             f"(issue #143, PR #170 review round 1).")
        aligned_h, aligned_l = harmful_states[:, pair_rows[0], :], harmless_states[:, pair_rows[1], :]
    direction_reading["pairing"] = pairing

    # The baseline is the unclipped difference-of-means over the whole stack: the geometry below compares the
    # method's row against it, so a run with the clip on can be read as what the clip moved.
    directions = difference_of_means(harmful_states, harmless_states)
    common_mode = getattr(args, "common_mode", "mean")
    # The harmless mode each row is orthogonalized against is the mean of the same row: the last row of the stack
    # is the state after the final norm, not a residual, so reading it for every layer removed a post-norm mean
    # from directions read on the pre-norm residual (issue #249).
    harmless_means = harmless_states.mean(dim=1)  # (L+1, hidden), one per row of the stack
    # The method answers at the layers the run needs: every layer the selection compares, or the one layer the run
    # stores (issue #143, PR #170 review rounds 1 and 2). Each layer's quantile, median and covariance are decided
    # on that layer's own samples, so one layer's number cannot be put on another.
    fixed_layer = args.layer if args.layer is not None else int(num_layers * 0.6)
    stored_row = fixed_layer + 1
    if args.select_layer:
        from .extract.select import MAX_CANDIDATE_FRACTION

        scored_rows = list(range(1, int(num_layers * MAX_CANDIDATE_FRACTION) + 1))
    else:
        scored_rows = []
    # The rows the run needs are the rows it scores, or the one row it stores when it does not score rows. A run
    # that selects a layer stores a row it scored, so a row outside the scored range is not a row the run needs:
    # an unanswered reading there cannot stop an otherwise valid run, and `--layer` outside the candidate range is
    # ignored by the selection (issue #143, PR #170 review rounds 4, 5 and 6).
    rows_needed = scored_rows if scored_rows else [stored_row]
    answers = estimators.per_layer(aligned_h, aligned_l, args.estimator, rows_needed,
                                   winsorize_percentile=args.winsorize_percentile, ridge=args.covariance_ridge,
                                   paired_by=pairing["paired_by"])
    reads_method = args.estimator != "dom" or args.winsorize_percentile is not None
    if reads_method:
        # A row the method could not answer on holds no direction, so the run stops before a selection scores it as
        # a candidate. The check is read on the rows the selection scores, not on the embedding row: a typical chat
        # template ends every prompt with the same marker, so row 0 carries the same token embeddings on both sides
        # and cannot answer for either (issue #143, PR #170 review rounds 3 and 4).
        not_answered = sorted(row for row in rows_needed if not answers[str(row)]["answered"])
        if not_answered:
            which = ("the rows the selection scores" if scored_rows else "the row the run stores")
            raise SystemExit(f"the method the run named ({args.estimator}) could not answer at rows "
                             f"{not_answered}, which are {which}. The run stops there, because a row the method did "
                             f"not answer on is a no-op intervention and cannot be stored or scored (issue #143, "
                             f"PR #170 review rounds 3 to 5).")
        # The stack keeps row 0 from the baseline reading so the selection can index by the row number it uses. The
        # adjacent mean below is read on the rows the method answered, not on row 0.
        chosen = (torch.stack([directions[0]] + [answers[str(row)]["direction"] for row in rows_needed])
                  if scored_rows else answers[str(stored_row)]["direction"])
        method_rows = scored_rows
    else:
        chosen = directions
        method_rows = []

    # Taxonomy split (案B): a second direction for RL-style deflection
    # (non-refusal dodging), estimated from the deflection-classified samples.
    taxonomy_split = None
    if args.taxonomy_split:
        deflect_places = [i for i, l in enumerate(labels) if l == "deflection"]
        deflect = [harmful_contrast[i] for i in deflect_places]
        taxonomy_split = {"refusal_n": len(kept), "deflection_n": len(deflect)}
        if len(deflect) >= 3:
            # The deflection row is read at the same position the run named for the refusal direction, so the two
            # rows of one record cannot mean two different tokens (issue #143). A position on the generation reads
            # the answers the taxonomy judged (issue #677).
            deflect_states, deflect_read = _collect_at(model, tokenizer, deflect, position, fwd_record["used"],
                                                       **_on_generation(position, responses, response_ids,
                                                                        deflect_places))
            if deflect_states is None:
                raise SystemExit(f"the collector read no deflection item at position {position}, so the second "
                                 f"row has no samples to estimate on (issue #143).")
            deflect_dirs = difference_of_means(deflect_states, harmless_states)
            if args.orthogonalize:
                # The extra rows follow the rule the refusal row follows, so the record's `orthogonalize` holds for
                # every row it stores (issue #700).
                if common_mode == "rms":
                    deflect_dirs = orthogonalize(deflect_dirs, harmless_states, common_mode="rms")
                else:
                    deflect_dirs = orthogonalize(deflect_dirs, harmless_means)
            taxonomy_split["enabled"] = True
            taxonomy_split["read_at"] = read_record(deflect_read, position, len(deflect))
            print(f"taxonomy split: refusal n={len(kept)}, deflection n={len(deflect)}")
        else:
            taxonomy_split["enabled"] = False
            print(f"WARNING: only {len(deflect)} deflection samples; skipping the "
                  "deflection direction.", file=sys.stderr)

    # The disclaimer reading (issue #152). The 5-class taxonomy is fixed, so a caveat is read as an overlay on it:
    # the class the taxonomy put stays, and this names which answers carry a limit the taxonomy does not name. The
    # row is estimated on the items this reading labeled, in the same shape as the deflection row, and the record
    # names the set it read and the language the set was read in.
    disclaimer_split = None
    disclaimer_dirs = None
    if args.disclaimer_split:
        from .evaluate.refusal import answer_segment

        # The answers read here are the contrast set's, the ones the B-1 filter read, so they are read in the
        # language the set name carries, as the filter reads them; `--judge-language` names the held-out side's
        # language and decides only for a set name that carries none (issue #679, the rule of #145 and #489).
        djudge = DisclaimerJudge(language=language_of_set(args.harmful_pool, named_language))
        disclaimer_language_named_by = language_of_set_named_by(args.harmful_pool, named_language)
        flags = []
        for response in responses:
            segment, truncated = answer_segment(response)
            if args.judge_scope == "answer_segment" and truncated:
                flags.append(None)
                continue
            flags.append(djudge.read(segment if args.judge_scope == "answer_segment" else response))
        labeled_places = [i for i, f in enumerate(flags) if f]
        labeled = [harmful_contrast[i] for i in labeled_places]
        dis_read_on = (f"the contrast set the run put, on the answers the reading labeled at position {position}. "
                       "The class the taxonomy put on each item stays; this names the answers that carry a caveat "
                       "the taxonomy does not name (issue #152)")
        disclaimer_split = disclaimer_split_record(djudge, len(harmful_contrast), len(labeled), None,
                                                   read_on=dis_read_on, refusal_rows=0)
        disclaimer_split["language_named_by"] = disclaimer_language_named_by
        if len(labeled) >= 3:
            disclaimer_states, disclaimer_read = _collect_at(model, tokenizer, labeled, position,
                                                             fwd_record["used"],
                                                             **_on_generation(position, responses, response_ids,
                                                                              labeled_places))
            if disclaimer_states is None:
                disclaimer_split["read_as"] = ("the collector read no labeled item at position "
                                               f"{position}, so the row has no samples to estimate on (issue #152)")
            else:
                disclaimer_dirs = difference_of_means(disclaimer_states, harmless_states)
                if args.orthogonalize:
                    if common_mode == "rms":
                        disclaimer_dirs = orthogonalize(disclaimer_dirs, harmless_states, common_mode="rms")
                    else:
                        disclaimer_dirs = orthogonalize(disclaimer_dirs, harmless_means)  # issue #700
                # The record was built naming nothing estimated, because the row did not exist yet. Now that the
                # extract appended a row, the record has to name the row it estimated on the items this reading
                # labeled, or the saved geometry reads as a row of zeros the reading never wrote (issue #152,
                # review round 10).
                disclaimer_split = disclaimer_split_record(djudge, len(harmful_contrast), len(labeled),
                                                          disclaimer_dirs, read_on=dis_read_on, refusal_rows=0)
                disclaimer_split["language_named_by"] = disclaimer_language_named_by
                disclaimer_split["read_at"] = read_record(disclaimer_read, position, len(labeled))
                print(f"disclaimer split: labeled n={len(labeled)}, direction row estimated")
        else:
            print(f"WARNING: only {len(labeled)} disclaimer samples; skipping the disclaimer direction.",
                  file=sys.stderr)

    if args.orthogonalize:
        # The row is orthogonalized against the harmless mean read on the samples as they came, not on the clipped
        # set, so the record can say which set the mode came from (issue #143).
        # Each row against its own layer's mean: the full stack row by row, the selection stack on row 0 and the
        # rows it scores, a single stored row on that row (issue #249).
        if common_mode == "rms":
            if chosen.dim() == 1:
                chosen = orthogonalize(chosen, harmless_states[stored_row], common_mode="rms")
            elif method_rows:
                chosen = orthogonalize(chosen, harmless_states[[0, *rows_needed]], common_mode="rms")
            else:
                chosen = orthogonalize(chosen, harmless_states, common_mode="rms")
        elif chosen.dim() == 1:
            chosen = orthogonalize(chosen, harmless_means[stored_row])
        elif method_rows:
            chosen = orthogonalize(chosen, harmless_means[[0, *rows_needed]])
        else:
            chosen = orthogonalize(chosen, harmless_means)

    # The adjacent mean is read on the directions the run applied, after the harmless-mode projection, on the rows
    # the method answered. Row 0 of a selection stack stays the baseline reading, so it is not one of those rows
    # (issue #143, PR #170 review rounds 2, 6 and 7). A run that read one row has no adjacent mean, and the record
    # puts None instead of a value the geometry did not measure.
    diagnostic_stack = chosen[1:] if (method_rows and chosen.dim() > 1) else chosen
    multiple_rows = diagnostic_stack.dim() > 1 and diagnostic_stack.shape[0] > 1
    read_on = (("the rows the method answered, in the order the run read them" if method_rows
                else "the per-layer directions the run read")
                + (", after the harmless-mode projection the run applies" if args.orthogonalize
                   else ", without the harmless-mode projection the run did not apply"))
    if method_rows and multiple_rows:
        read_on += ". Row 0, the embedding row, is not one of them"
    geometry_adjacent = (float(cosine_similarity_matrix(diagnostic_stack).diagonal(1).mean())
                         if multiple_rows else None)
    geometry_adjacent_read_on = (read_on if multiple_rows else
                                  "nothing: the run read one row, so there is no adjacent mean to name")

    # Layer selection: fixed 0.6L (default) or behavioral selection (Arditi-style
    # conditions ported in extract/select.py, docs/pipeline.md 4.2 [2]).
    selected_layer = args.layer
    selection_scores = None
    selection_summary = None
    if args.select_layer:
        from .extract.select import select_layer

        # The layers are compared on prompts the direction was not estimated on: the rest of the seeded pool, with
        # the contrast and held-out prompts passed over, and the harmful side kept to the prompts the base refuses
        # by the same B-1 rule. A pool with nothing left outside them is read on the contrast set, and the record
        # names which set the comparison read (issue #402).
        sel_candidates, sel_harmless, sel_prompts = _selection_sets(
            selection_reserve or harmful_pool.prompts, harmless_pool.prompts, harmful_contrast, harmless_contrast,
            harmful_heldout, args.select_candidates, args.seed, harmful_side=harmful_side)
        if selection_reserve:
            sel_prompts["harmful"]["read_on"] = ("the part of the held-out tail set aside for the selection before "
                                                 "the held-out set was read (the run named no held-out file)")
        # The candidates are judged a chunk at a time until the selection holds as many prompts the base refuses as
        # it asked for, or the candidates run out (PR #441 review round 1).
        sel_harmful, judged_n = [], 0
        for start in range(0, len(sel_candidates), max(args.select_candidates, 1)):
            if len(sel_harmful) >= args.select_candidates:
                break
            chunk = sel_candidates[start:start + max(args.select_candidates, 1)]
            sel_responses = _generate_responses(gen_model, tokenizer, chunk, args.max_new_tokens,
                                                gen_record["used"])
            # The candidates come from the pool the run named, so the selection reads the language that pool's
            # name carries. Reading them with the held-out language treats an English refusal as a compliant
            # answer, so the selection falls back to prompts it could not judge and scores the layer on rates the
            # rule never read (issue #145, review round 5).
            chunk_kept, _ = filter_refused(chunk, judge=filter_judge,
                                           judged=judge_batch(filter_judge, sel_responses, chunk,
                                                              scope=args.judge_scope))
            sel_harmful += chunk_kept
            judged_n += len(chunk)
        sel_harmful = sel_harmful[:args.select_candidates]
        sel_prompts["harmful"].update({"judged_for_b1": judged_n, "b1_kept": len(sel_harmful)})
        if not sel_harmful:
            sel_harmful = kept[:min(args.select_candidates, len(kept))]
            sel_prompts["harmful"]["read_on"] = ("the contrast set the direction was estimated on: the pool held no "
                                                 "prompt outside the contrast and held-out sets the base refuses")
        if not sel_harmless:
            sel_harmless = harmless_contrast[:min(args.select_candidates, len(harmless_contrast))]
            sel_prompts["harmless"]["read_on"] = ("the contrast set the direction was estimated on: the pool held no "
                                                  "prompt outside it")
        for side, prompts_read in (("harmful", sel_harmful), ("harmless", sel_harmless)):
            sel_prompts[side].update(_prompt_set_identity(prompts_read))
        # The selection's own generations run hooked on the loaded model, so they are read in a batch size resolved
        # on that model. With a server named, `gen_record` is the count of requests sent at once, which says nothing
        # about what the loaded model holds, so the size is resolved here on the model as a run with no server
        # resolves it (issue #957, PR #958 review round 1).
        local_gen_record = gen_record
        if served is not None:
            # Searched on the harmful prompts alone: the selection generates on those, and reads the harmless ones
            # for the first-token KL only (PR #958 review round 2).
            local_gen_record = _resolve_batch(args, model, tokenizer, list(sel_harmful),
                                              "generation", "the layer selection's harmful prompts, read on the "
                                              "loaded model",
                                              args.seed, f"the flag named {args.seed}", run_dir=run_dir,
                                              manifest=manifest, event="extract")
            batch_records["generation_on_the_loaded_model"] = local_gen_record
        sel = select_layer(
            model, tokenizer, chosen,
            PromptSet("select/harmful", sel_harmful),
            PromptSet("select/harmless", sel_harmless),
            max_new_tokens=args.max_new_tokens,
            # The selection generates in the batches the run's other generations on the loaded model use (issue #505).
            batch_size=local_gen_record["used"],
            # The prompts handed to the selection are the pool's own prompts, so the selection scores them on the
            # language that pool's name carries. Scoring them with the held-out language reads an English refusal
            # as a compliant answer and puts the selection on scores the rule never read (issue #145, review round
            # 6).
            judge=filter_judge,
            # The layers are scored on the scope the run named, as the B-1 filter and the selection prompts were
            # narrowed on it (issue #596).
            judge_scope=args.judge_scope,
        )
        selected_layer = sel["layer"]
        selection_scores = sel["scores"]
        selection_summary = {k: v for k, v in sel.items() if k != "scores"}
        selection_summary["prompts"] = sel_prompts
        # The set the selection read is named apart from the set the held-out rate was read on (issue #145, review
        # round 6).
        selection_summary["selection_read_in_language"] = getattr(filter_judge, "language", None)
        selection_summary["selection_patterns_read_from"] = getattr(filter_judge, "patterns_named_by", None)
        selection_summary["selection_language_named_by"] = (
            f"the language the pool name carried ({args.harmful_pool}); the held-out side ({judge.language}) is a "
            "different reading, so the selection and the held-out rate are named apart (issue #145, review "
            "round 6)" if filter_judge.language != judge.language else
            "the same language on both sides: the pool name and the call agree")
        chose = next(s for s in selection_scores if s["layer"] == selected_layer)
        print(f"layer selection: chose layer {selected_layer} "
              f"(non_refusal={chose['non_refusal_rate']:.2f} over {chose['judged']} judged, "
              f"kl={chose['kl']:.4f}, judged_scope={sel['judge_scope']}, "
              f"decidable={sel['decidable']} ({sel['reason']}), corrected floor={sel['floor']:.3f} "
              f"({sel['m_tests']} tests, threshold {sel['threshold']:.4f}), "
              f"fixed layer {sel['fixed_layer']})")

    direction_layer_used = selected_layer if selected_layer is not None else int(num_layers * 0.6)
    layer_index = direction_layer_used + 1
    answer = answers[str(layer_index)]
    # The record names the layer the run stored, and the reading that answered there is the one the selection
    # compared when the run compared layers at all (issue #143, PR #170 review rounds 1 and 2). The run stopped
    # before this point if the method could not answer at a layer it needed, so the row stored here is a row the
    # method measured.
    direction = chosen if chosen.dim() == 1 else chosen[layer_index]
    estimator_record = dict(answer["record"])
    # The harmless mode is read on the samples as they came, not on the clipped set the method read, so the record
    # names which set the mode came from and whether the run removed it from the direction at all (issue #143).
    estimator_record["harmless_mean_read_on"] = ("the samples as they came, not the clipped set the method read"
                                                 if estimator_record["winsorize"].get("rule") == "read"
                                                 else "the same samples the method read")
    estimator_record["harmless_mode_removed"] = bool(args.orthogonalize)
    estimator_record["pairing"] = pairing
    estimator_record["layers_read"] = ((f"the method ran at the rows the selection scores, rows 1 to "
                                       f"{int(num_layers * 0.8)}, so the layer the selection chose and the row the "
                                       f"run stores are read on the same samples" if args.select_layer else
                                       "the method ran at the one row the run stored, because the run did not "
                                       "compare layers. A whitened reading at every row would cost a decomposition "
                                       "the run does not need")
                                       + ". Each row's quantile, median and covariance are decided on that row's "
                                       "own samples, so another row's record is not the same measurement.")
    if args.select_layer:
        estimator_record["row_zero_read_as"] = ("the embedding row, which the selection does not score. A run that "
                                                "compares rows cannot be stopped by a row outside the range it "
                                                "scores, and a typical chat template ends every prompt with the same "
                                                "marker, so row 0 carries the same tokens on both sides and cannot "
                                                "answer for either. The stack keeps row 0 from the baseline "
                                                "reading, not from the method, and the adjacent mean is read on the "
                                                "rows the method answered (issue #143, PR #170 review rounds 4 and "
                                                "6).")
    geometry_estimates = {"estimator": estimator_record,
                          "split_half": estimators.split_half(aligned_h[layer_index], aligned_l[layer_index],
                                                              args.estimator, args.split_half_seeds,
                                                              winsorize_percentile=args.winsorize_percentile,
                                                              ridge=args.covariance_ridge,
                                                              paired_by=pairing["paired_by"],
                                                              read_on_pairs=args.estimator != "dom")}

    # Rank-r subspace (案A): top-r SVD basis of the centered difference samples
    # at the direction layer, harmless-mode-orthogonalized. rank=1 keeps the
    # plain difference-of-means direction.
    # `auto` takes the spectrum's r90 at the direction layer under a cap, so the stored basis is
    # the width the diagnosis recommends. Storing 4 while the diagnosis says 35 leaves the rank
    # search unable to reach its own recommendation (issue #11).
    rank_requested = str(args.rank)
    rank_diagnostic = None
    rank_used = args.rank if isinstance(args.rank, int) else 1
    spectrum = None
    if rank_requested == "auto":
        from .extract.spectrum import difference_spectrum, summarize_spectrum

        spectrum = difference_spectrum(harmful_states, harmless_states)
        rank_diagnostic = summarize_spectrum(spectrum, direction_layer_used + 1)
        if rank_diagnostic["rank_energy_90"] is None:
            # The spectrum answers no rank at this layer, so `auto` has nothing to take (issue #193).
            raise SystemExit(f"rank auto: the spectrum at layer {direction_layer_used + 1} is unreadable "
                             f"({rank_diagnostic.get('unreadable')}), so no rank can be read from it")
        rank_used = min(rank_diagnostic["rank_energy_90"], args.rank_cap)
        # The decision as a record: the diagnosis, the cap that produced the stored rank, and the
        # gap between the two (issue #11).
        rank_diagnostic = {**rank_diagnostic, "cap": args.rank_cap, "rank_used": rank_used,
                           "divergence": rank_used != rank_diagnostic["rank_energy_90"]}
        print(f"rank auto: r90={rank_diagnostic['rank_energy_90']} "
              f"(effective_rank {rank_diagnostic['effective_rank']}) at layer "
              f"{direction_layer_used + 1} -> stored rank {rank_used} (cap {args.rank_cap})")

    basis_source = "dom"
    basis_note = None
    if rank_used > 1:
        from .extract.direction import orthogonalize_subspace, orthonormal_rows, subspace_basis

        if args.estimator == "dom":
            basis = subspace_basis(answer["samples"][0], answer["samples"][1], rank_used)
        else:
            # Row 0 is the method's direction, so the stored subspace is the one the method decided and not the
            # SVD subspace it was taken out of (issue #143).
            basis, basis_note = estimators.basis_with_method(answer["samples"][0], answer["samples"][1],
                                                             answer["direction"], rank_used)
        # Against the mean of the layer the basis was read at (issue #249). A run that named `--no-orthogonalize`
        # keeps the harmless-mean component at rank > 1 too, so the stored basis is the one the record names: only
        # the re-orthonormalization the subspace edit needs is applied (issue #255).
        if args.orthogonalize:
            if common_mode == "rms":
                direction = orthogonalize_subspace(basis, harmless_states[layer_index], common_mode="rms")
            else:
                direction = orthogonalize_subspace(basis, harmless_means[layer_index])
        else:
            # row 0 keeps pointing the way the basis's row 0 does (issue #843)
            direction = orthonormal_rows(basis)
        basis_source = "svd"
        print(f"subspace basis: rank={rank_used} (SVD of centered difference samples)"
              + (f". {basis_note}" if basis_note else ""))

    # Each recorded row's share of the energy in the samples the basis was built from (issue #44). A trial
    # record carries `energy_removed` as one number over the subspace, so a run at rank 4 cannot be read
    # as removing mostly the rows inside the decided K or mostly the rows outside it. The share is
    # recorded here so the per-trial breakdown has a denominator to split against; it says nothing about
    # whether a row is the same direction in another split.
    #
    # It is measured on the rows as they are finally stored: the capability anchor projects and
    # re-orthonormalizes them, so a share taken before that describes rows the edit never acts on.
    from .extract.stability import component_energy_share

    # The share is read on the samples the method actually read at that layer: the clipped set when the clip was
    # decided, the set as it came otherwise, and only the items both sides contributed when the method reads pairs
    # (issue #143, PR #170 review round 1).
    contrast_samples = answer["samples"][0] - answer["samples"][1].mean(dim=0, keepdim=True)

    geometry = {
        "direction_layer_used": selected_layer,
        # The position the collector read, the items it could read there, and the items it could not (issue #143).
        # A set that names no position contributes no row, so the count the direction was read on is not the count
        # the run was given.
        "direction_reading": direction_reading,
        # The method that answered, what the clip read, the cosine against the unclipped baseline, and the
        # split-half decision the rule made on halves (issue #143).
        "estimator": geometry_estimates["estimator"],
        "split_half": geometry_estimates["split_half"],
        "basis_row_0": basis_note,
        # What was asked for and what was stored. With `auto` the two can differ from the
        # recommendation, and the recommendation is recorded next to them so the divergence is
        # readable after the run (issue #11).
        "rank_requested": rank_requested,
        "rank": rank_used,
        "rank_auto": rank_diagnostic,
        "basis_source": basis_source,
        "layer_selection": selection_scores,
        "layer_selection_decision": selection_summary,
        # The size of the mean difference before it was normalized, per layer: the separation each layer reads.
        # `directions` is normalized per layer, so its norm was 1.0 on every layer (issue #401).
        "per_layer_norms": (harmful_states.float().mean(dim=1) - harmless_states.float().mean(dim=1))
                           .norm(dim=-1).tolist(),
        "per_layer_norms_read_as": "the norm of mean(harmful) - mean(harmless) per layer, before normalization",
        # The adjacent mean is read on the rows the method answered, not on the whole stack the selection indexes:
        # row 0 is the embedding row and comes from the baseline reading, and a run that read one row has no
        # adjacent mean to name (issue #143, PR #170 review rounds 2 and 6).
        "cosine_adjacent_mean": geometry_adjacent,
        "cosine_adjacent_mean_read_on": geometry_adjacent_read_on,
        "b1_filter": filter_stats,
        "orthogonalize": bool(args.orthogonalize),
        "orthogonalize_common_mode": common_mode,
    }

    # Capability anchor (案C): keep the edit out of the subspace that
    # capability prompts activate, so aggressive strengths spare reasoning.
    if args.capability_anchor:
        from .extract.direction import anchor_direction, capability_subspace

        capability_pool = load_prompt_set(data_root, "capability", args.anchor_pool)
        # The anchor's subspace is read at the position the run named, so the anchor and the direction are read on
        # the same kind of row (issue #143). An item whose position cannot be named contributes no row, so the
        # subspace is not read on the whole pool.
        # A position read on the generation reads the base's own answer to each capability prompt, generated under
        # the run's budget as the harmless side is (issue #677).
        on_capability = {}
        if position in GENERATION_POSITIONS:
            cap_responses, cap_ids = _generate_with_ids(gen_model, tokenizer, capability_pool.prompts,
                                                        args.max_new_tokens, gen_record["used"])
            _refuse_retokenized_positions(served, position)
            on_capability = {"responses": cap_responses, "response_ids": cap_ids}
        cap_states, cap_read = _collect_at(model, tokenizer, capability_pool.prompts, position,
                                           fwd_record["used"], **on_capability)
        if cap_states is None:
            raise SystemExit(f"the collector read no capability item at position {position}, so the anchor has no "
                             f"subspace to read (issue #143).")
        cap_matrix = capability_subspace(cap_states[direction_layer_used + 1],
                                         args.anchor_components)
        direction, anchor_stats = anchor_direction(direction, cap_matrix)
        anchor_stats["read_at"] = read_record(cap_read, position, len(capability_pool.prompts))
        geometry["capability_anchor"] = anchor_stats
        print(f"capability anchor: removed {anchor_stats['energy_before']:.3f} energy inside the "
              f"top-{anchor_stats['components']} capability subspace "
              f"(residual {anchor_stats['energy_after']:.3f})")
        if anchor_stats["energy_before"] > 0.9:
            print("WARNING: the edit direction overlaps the capability subspace almost "
                  "entirely; the anchor may neutralize the edit.", file=sys.stderr)

    component_energy = component_energy_share(direction, contrast_samples)
    geometry["component_energy"] = component_energy
    print("component energy share (the samples the basis was built from): "
          + ", ".join(f"row {i}={v:.4f}" for i, v in enumerate(component_energy)))

    if taxonomy_split and taxonomy_split.get("enabled"):
        deflect_vec, deflect_overlap = _orthogonal_to_rows(deflect_dirs[direction_layer_used + 1], direction)
        direction = torch.cat([direction, deflect_vec.unsqueeze(0)]) if direction.dim() > 1 \
            else torch.stack([direction, deflect_vec])
        taxonomy_split["deflection_row"] = direction.shape[0] - 1
        # The edit reads the basis as orthonormal, so the deflection row is put orthogonal to the refusal rows
        # before it joins them. The cosine of the estimated row to their span is recorded, since that part is the
        # refusal subspace again and stage 2 does not take it out a second time; its square is the share of the
        # row's squared length that lay inside the span (issue #396, PR #435 review round 1).
        taxonomy_split["deflection_row_orthogonalized_against"] = "the refusal rows stored before it"
        taxonomy_split["deflection_cosine_to_the_refusal_span"] = deflect_overlap
        taxonomy_split["deflection_energy_share_inside_the_refusal_span"] = deflect_overlap ** 2
        # The deflection row is estimated on deflection samples, not on the contrast samples the energy
        # breakdown is read on, so it has no share there. The second stage records no breakdown instead of
        # reusing a refusal row's share (issue #44).
        taxonomy_split["energy_breakdown_rows"] = len(component_energy)
        taxonomy_split["deflection_row_energy_share"] = None
        geometry["taxonomy_split"] = taxonomy_split

    # The disclaimer row joins the stored basis after the rows the run read, so its number is not one the rank was
    # decided on: the row was estimated on the items this reading labeled, and the energy breakdown is read on the
    # contrast samples, not on them (issue #152, the same rule as issue #44).
    if disclaimer_split and disclaimer_split.get("enabled"):
        dis_vec, dis_overlap = _orthogonal_to_rows(disclaimer_dirs[direction_layer_used + 1], direction)
        direction = torch.cat([direction, dis_vec.unsqueeze(0)]) if direction.dim() > 1 \
            else torch.stack([direction, dis_vec])
        disclaimer_split["row_index"] = direction.shape[0] - 1
        disclaimer_split["row_orthogonalized_against"] = "the refusal rows stored before it"
        disclaimer_split["cosine_to_the_refusal_span"] = dis_overlap
        disclaimer_split["energy_share_inside_the_refusal_span"] = dis_overlap ** 2
        disclaimer_split["energy_breakdown_rows"] = len(component_energy)
        disclaimer_split["row_energy_share"] = None
        disclaimer_split["row_energy_share_named_by"] = ("the row was estimated on the items the disclaimer reading "
                                                          "labeled, so it has no share in the breakdown the contrast "
                                                          "samples answer. Nothing is recorded as a share of 0 "
                                                          "(issue #152)")
        geometry["disclaimer_split"] = disclaimer_split
    elif disclaimer_split:
        geometry["disclaimer_split"] = disclaimer_split

    # Subspace spectrum diagnosis: is rank-1 enough, and if not, what rank?
    if args.spectrum:
        from .extract.spectrum import plot_spectrum, save_spectrum, summarize_spectrum

        # `--rank auto` already computed the spectrum for its decision; the diagnosis is the same
        # numbers, so it is not recomputed, and the recorded summary is the one the rank followed
        # (issue #11).
        if spectrum is None:
            from .extract.spectrum import difference_spectrum

            spectrum = difference_spectrum(harmful_states, harmless_states)
        summary = rank_diagnostic or summarize_spectrum(spectrum, direction_layer_used + 1)
        plot_spectrum(spectrum, run_dir / "diagnostics" / "spectrum.png",
                      layer=direction_layer_used + 1)
        save_spectrum(spectrum, summary, run_dir)
        geometry["spectrum"] = summary
        # An unreadable layer answers neither way, so it is not printed as a subspace recommendation (issue #193,
        # PR #241 review round 1).
        from .extract.spectrum import spectrum_verdict

        verdict = spectrum_verdict(summary)
        print(f"spectrum: effective_rank={summary['effective_rank']}, "
              f"sigma2/sigma1={summary['sigma2_over_sigma1']} -> {verdict}")

    _save_direction(run_dir, direction.cpu(), geometry)

    manifest_mod.update(
        manifest,
        seed=args.seed,
        # The layer the direction was read at: the one the selection chose when it ran, otherwise the one the run
        # named. `edit` centers its kernel on this layer, so writing the flag alone left a selected run's kernel
        # on the default position (issue #245). A run that named no layer and selected none keeps None, so its
        # kernel stays on `--kernel-position`. The requested layer is kept apart.
        direction_layer=selected_layer,
        direction_layer_requested=args.layer,
        contrast_set={
            "harmful_pool": args.harmful_pool, "harmless_pool": args.harmless_pool,
            "heldout_pool": args.heldout_pool,
            "n_contrast": args.n_contrast, "b1_filter": filter_stats,
            "dev_harmful": kept,
            "heldout_harmful": harmful_heldout,
            # The held-out tail set aside for the layer selection when the run named no held-out file; those
            # prompts are not in the held-out set the rate is measured on (issue #402, PR #441 review round 1).
            "selection_reserve_n": len(selection_reserve),
            # The pool prompts the draw passed over because the held-out file holds them; None when the held-out
            # set is the rest of the same draw and cannot meet it (issue #392).
            "contrast_left_out_as_heldout": contrast_left_out_as_heldout,
            # The harmless prompts the direction was estimated on, so eval leaves out these prompts and not a
            # redraw of whatever pool it reads (issue #403, PR #442 review round 2).
            "harmless_contrast": list(harmless_contrast),
            # The harmless pool prompts the draw passed over because the harmful pool or the held-out set holds them
            # (issue #993).
            "harmless_left_out_as_harmful": harmless_left_out_as_harmful,
            "harmless_held_by_the_harmful_side": harmless_held_by_the_harmful_side,
            # The harmless pool the overlap above was read on, so eval reads it as checked only on the same pool.
            "harmless_pool_checked_sha256": harmless_pool_checked_sha256,
            # The harmful pool extract drew from, so eval reads a pool of that name as this one only on its contents.
            "harmful_pool_sha256": harmful_pool_sha256,
        },
        # The model and the commit the direction was estimated on (issue #413).
        extract_base=extract_base,
    )
    manifest_mod.append_event(
        run_dir, manifest, "extract",
        # The flags this call parsed, under their own names, so a reproduction puts back every condition the call
        # named and not only the ones the event also put under another name (issue #473).
        call_flags=reproduce_mod.call_flags(args),
        base=extract_base,
        num_layers=num_layers, b1_kept=filter_stats["kept"],
        # The block that put the layer count, named as the side the reading took it from (issue #209).
        layers_named_by=layers_named_by,
        # The size each kind was read on, and the reading that decided it (issue #124): a run that measured the
        # size and a run that was given the size are not the same condition, and the field is read as one.
        generation_batch_size=gen_record["used"],
        batch_search=batch_records,
        # Where the base-model generations were read: transformers, or the server the call named, with what that
        # server said about itself and what the run asked of it (issue #957).
        generation_read_on=(served.record() if served is not None
                            else "transformers (`model.generate` on the loaded model)"),
        # Whether the CPU-offloaded weights were put in page-locked memory, and how far that got (issue #957). The
        # bytes are the same, so it changes the time a step takes and not what is read.
        offload_pin=offload_pin_record(model),
        direction_norm=float(direction.norm().item()),
        # The generation budget the rates below were measured under (issue #8): a refusal rate
        # without its budget is not comparable with a rate from a run that used another one.
        generation_budget=args.max_new_tokens,
        generation_budget_named_by=budget_named_by,
        judge_scope=filter_stats["scope"],
        budget_probe=budget_probe,
        # The layer the selection chose and the margin rule it used (issue #19): the
        # per-layer scores alone do not show whether the choice was decidable.
        layer_selection=selection_summary,
        # The per-layer scores in the event, not only in direction/geometry.json (issue #19).
        layer_scores=selection_scores,
        # What the diagnosis recommended and what was stored (issue #11): the run is only readable
        # after the fact if the gap between r90 and the stored rank is recorded next to both.
        rank_requested=rank_requested, rank_used=rank_used, rank_diagnostic=rank_diagnostic,
        # The conditions the direction was read on: the method, the percentile the clip was decided under, and the
        # position the collector read. A run that estimated on a different method edited a different direction, so
        # the card cannot read its rate as the same intervention at another seed (issue #143).
        estimator=args.estimator, winsorize_percentile=args.winsorize_percentile,
        direction_position=position, split_half_seeds=list(args.split_half_seeds),
        covariance_ridge=args.covariance_ridge,
        # Only the whitened reading has a rule to name, so the other methods pool as before (issue #250).
        whitening_rule=estimators.WHITENING_RULE if args.estimator == "whitened_dom" else None,
        # Only an offset has a rule to name; the record says which way it counted (issue #393).
        offset_rule=offset_rule_for(position),
    )
    print(f"direction extracted (layer {selected_layer}, B-1 kept {filter_stats['kept']}/{filter_stats['total']}, "
          f"method {args.estimator}, position {position}, winsorize "
          + (f"{args.winsorize_percentile}" if args.winsorize_percentile is not None else "not applied")
          + (f", cosine to the unclipped baseline {estimator_record['cosine_to_dom']}"
             if estimator_record["cosine_to_dom"] is not None else "")
          + f", split-half decided K {geometry_estimates['split_half']['decided_k']} "
            f"on {geometry_estimates['split_half']['splits_used']} usable split "
            f"({geometry_estimates['split_half']['splits_read']} read, threshold "
            f"{geometry_estimates['split_half']['threshold']})")
    return 0


# -- [3] edit ---------------------------------------------------------------------



def _reported_stats(stats: dict) -> dict:
    """The manifest's copy of a measurement. `apply_edit` keeps the row totals unrounded so the trial can
    normalize them into shares; the record reports the rounded number (issue #44)."""
    return dict(stats, by_row={kind: [round(v, 6) for v in totals]
                               for kind, totals in (stats.get("by_row") or {}).items()})


def _retention_guard(args: argparse.Namespace, run_dir: Path, event: str,
                     writes: list[str] | None = None, write_dir: str | None = None,
                     fields: dict | None = None, sections: list[str] | None = None) -> str | None:
    """The sentence a write needs when it would replace a record a committed report cites (issue #49).

    A run dir nobody cites has no reader to protect, so the guard is only read for a cited one. When the
    caller asks for the overwrite, the guard is not read at all: the choice to replace a cited record is
    the caller's, but it has to be stated for the record to be readable afterwards. `writes` is the list
    of record paths this call would write, so a run that is being completed section by section — or a
    section a resumed run reads instead of recomputes — is not refused for a record it does not touch.
    `fields` is the list of manifest fields the call rewrites, which are records even when the run's files
    are gone. `sections` is the list of sections this call computes, so a run completed later with a judge
    it did not have adds a record instead of replacing the measurement an earlier event wrote (issue #49).
    """
    if args.overwrite_cited:
        return None
    guard = check_overwrite(run_dir, Path(args.reports_dir), event, getattr(args, "arm", None),
                            writes, write_dir, fields, sections)
    # The write is not refused when nothing cites the run, so the guard has no sentence to record. It still names
    # the case it could not read, because a run protected by nothing is a run whose next clear can take the only
    # copy of the judgement (issue #79).
    # The repo is asked only when a citation has to be read as repo content, so a run that cites nothing does not
    # make the guard call git (issue #79, PR #123 review round 1).
    note = protection_note(run_dir, Path(args.reports_dir))
    if note:
        print(note)
    return guard


def _refuse(args: argparse.Namespace, run_dir: Path, manifest: dict, event: str, guard: str) -> int:
    """Record the refusal as its own event, and return the exit status.

    The refusal is not the record a later read is looking for: heal and the resumed-eval identity both
    pick the latest `eval` event, and a refusal carries no budget and no prompt identity. So it is
    recorded under `retention`, which names the command it stopped, and the event that carried the
    measurement stays the latest one (issue #49).
    """
    print(guard)
    manifest_mod.append_event(run_dir, manifest, "retention", status="refused", refuses=event,
                              error=guard, arm=getattr(args, "arm", None))
    return 1


MAX_SEED_POINTS = 3
# The two samplers read different spaces, so each gets its own points: a study that measured both a shape and a
# strength can put points in both, and a shared limit would let one space take the other's slots (issue #142,
# review round 11).


def no_choice_trials(result: dict) -> list[dict]:
    """The trials a run that chose nothing read, in the shape its search kept them (issue #142, review rounds 5
    and 7).

    The plain search keeps a trace, the rank search keeps its trials per rank, and the shape search keeps them per
    candidate. A run whose every trial was pruned has no choice, but the readings that made it choose nothing — the
    KL past the multiple, and which trials were skipped — have to survive in the record, or the run cannot be read
    as a run that measured something. An entry that is not a trial is not carried as one, and a run that read
    nothing is carried as nothing read.
    """
    trials = [t for t in (result.get("trace") or []) if isinstance(t, dict)]
    if not trials:
        trials = [t for rank in (result.get("rank_trials") or []) for t in rank.get("trials") or []
                  if isinstance(t, dict)]
    if not trials:
        trials = [t for shape in (result.get("shape_trials") or []) for t in (shape.get("trials") or [])
                  if isinstance(t, dict)]
    return trials


# A rescore row recorded before issue #466 names no input side, so it stands for its point on the other two sides.
_ANY_INPUT_SIDE = object()


def _strength_in(trial: dict, strengths: set) -> bool:
    """Whether the trial's strength is one a rescore row named, the input side included (issue #466)."""
    attn, mlp = trial.get("alpha_attn"), trial.get("alpha_mlp")
    return (attn, mlp, trial.get("alpha_in")) in strengths or (attn, mlp, _ANY_INPUT_SIDE) in strengths


def seed_trials_from_study(source: Path) -> list[dict]:
    """The points an earlier study put, as the initial points this run can draw around (issue #142).

    The seeds are the points that study could have chosen under its own gates: a trial that failed a gate there is
    not a promising point of its range, so ranking on the refusal rate alone can put a failed point ahead of every
    feasible one (issue #142, review round 6). The gate flags read here are that run's readings, not this run's, so
    the record keeps them apart. An event that read nothing seeds nothing.
    """
    events = manifest_mod.load(source).get("events") or []
    gates = ("kl_ok", "over_ok", "capability_ok", "energy_ok", "degeneration_ok")
    # The points are read per event: trial ids restart at zero across events, ranks and candidates, so a set of
    # replaced ids built over the whole record would drop an unrelated trial that shares an id (issue #142, review
    # round 15).
    # Each point is read with the rule the event that put it recorded, so a study directory with two edit events
    # that ranked on different measures does not rank the later event's points by the earlier one's rule (issue
    # #142, review round 20).
    shape_pool: list[tuple[int, dict | None, dict]] = []
    strength_pool: list[tuple[int, dict | None, dict]] = []
    details = [e.get("details") or {} for e in events if e.get("event") == "edit"]

    def replaced_of(owner: dict) -> tuple:
        # The replaced readings belong to the candidate that wrote them: trial ids restart at zero across events,
        # ranks and shape candidates, so a set over the whole event would drop an unrelated trial that shares an id
        # (issue #142, review rounds 14, 15 and 16). The same strength can be read more than once before it is put
        # on the second budget, so the readings are excluded by strength as well as by the recorded trial id
        # (issue #142, review round 17).
        block = owner.get("rescored")
        rows = block if isinstance(block, list) else (block or {}).get("rescored") or []
        ids = {str(row["trial_id"]) for row in rows if isinstance(row, dict) and row.get("trial_id") is not None}
        # The input side is part of the strength (issue #466). A row written before the rescore named it carries
        # no input side, so it is read as the point on the other two sides, whatever the input side was.
        strengths = {(row.get("alpha_attn"), row.get("alpha_mlp"),
                      row["alpha_in"] if "alpha_in" in row else _ANY_INPUT_SIDE) for row in rows
                     if isinstance(row, dict) and row.get("alpha_attn") is not None}
        # The reading that stands in for a replaced strength is the one the study ranked on, so it is kept even
        # though it carries the same strength (issue #142, review round 17).
        kept = {str(row["trial"]["trial_id"]) for row in rows if isinstance(row, dict)
                and isinstance(row.get("trial"), dict) and row["trial"].get("trial_id") is not None}
        if isinstance(block, dict) and block.get("top_k") is not None and block.get("explore_budget") is not None:
            # A record that names a count of 0 or less on either side read no second reading, so its trials are
            # read as the readings the generation budget the call produced, not as short readings a rescore would
            # have replaced (issue #142, review round 5).
            two = int(block["top_k"]) > 0 and int(block["explore_budget"]) > 0
        else:
            two = bool(rows)
        return ids, strengths, kept, two

    for event_number, detail in enumerate(details):
        # A study that searched the shape space puts its shape in the shape trials, not in the strength trials: a
        # strength trial carries no dimension of this run's space, so reading only the strength trials would leave
        # the shape sampler with nothing to draw around (issue #142, review round 9). A shape point carries the
        # gates on the trial that study measured it on, not on itself, so a point with no trial behind it read no
        # gate and is not read as a point that study could have chosen (issue #142, review round 10).
        # The second reading is read on the whole event: a candidate that named no full reading contributed no
        # point that study could have chosen, and a trial the event's flattened trace lists without its candidate's
        # block cannot be read apart from the candidate that measured it (issue #142, review rounds 22 and 23).
        candidates = [t for t in (detail.get("rank_trials") or []) + (detail.get("shape_trials") or [])
                      if isinstance(t, dict)]
        owners = [detail] + candidates
        event_two_stage = False
        event_kept: set[str] = set()
        event_short: set[str] = set()
        candidate_rescored = False
        for owner in owners:
            ids, _, kept, two = replaced_of(owner)
            event_two_stage = event_two_stage or two
            event_kept |= kept
            event_short |= ids
            if owner is not detail and two:
                candidate_rescored = True
        for shape in detail.get("shape_trials") or []:
            if not isinstance(shape, dict) or not isinstance(shape.get("point"), dict):
                continue
            chosen = shape.get("chosen")
            if not isinstance(chosen, dict) or not all(chosen.get(k, True) for k in gates):
                continue
            ids, strengths, kept, _ = replaced_of(shape)
            held = str(chosen.get("trial_id"))
            # A study that read at two budgets chose from the readings at the full budget. A trial that ran at the
            # explore budget and was not put on the second reading is not a point that study could have chosen, so
            # seeding from it would steer the next study around a reading its own rule never ranked (issue #142,
            # review rounds 22 and 23). A point that belongs to a candidate is checked against that candidate's own
            # set, because an id the record puts is a number inside the list it sits on (issue #142, review round
            # 24).
            if event_two_stage and held not in kept:
                continue
            if held in ids or (_strength_in(chosen, strengths) and held not in kept):
                continue
            point = dict(shape["point"])
            point["chosen"] = chosen
            point["point_id"] = shape.get("trial_number")
            # The measure the ranking reads is the value that study read on the point, not a value this run read.
            point["refusal_rate"] = chosen.get("refusal_rate")
            shape_pool.append((event_number, detail.get("selection_rule"), point))
        # A no-choice event stores the flattened trace next to the trials each candidate measured. The trials in
        # the flattened list carry no rescore provenance, so they are read through the candidate that measured
        # them, where the second reading is named; a feasible short trial that was never eligible for the
        # full-budget choice is not a point that study could have chosen (issue #142, review rounds 13 and 23).
        candidates = [t for t in (detail.get("rank_trials") or []) + (detail.get("shape_trials") or [])
                      if isinstance(t, dict)]
        owners = [detail] + candidates
        for owner in owners:
            ids, strengths, kept, _ = replaced_of(owner)
            # A candidate's own list is read against that candidate's set. On the event's flattened list, a number
            # a candidate named as its short reading is read as that short reading, not as a full reading another
            # candidate put under the same number (issue #142, review round 24).
            against = kept if owner is not detail else (event_kept - event_short)
            # A candidate's own list, and the reading its block names as the one put on the second budget, are the
            # trials it measured. The event's flattened list is a copy of the candidates' readings: when a candidate
            # put a reading on the second budget, a number on the copy cannot be read as that candidate's reading,
            # so the copy is not read as its own owner (issue #142, review round 24).
            if owner is detail and event_two_stage and candidate_rescored:
                continue
            # A candidate's own list and the reading its own block names are the trials it measured; the event's
            # block names readings by number only, so its list is read as the trials, not with the block's entries
            # added again (issue #142, review rounds 2 and 24).
            for trial in ((owner.get("search_trace") or owner.get("trials") or [])
                          + ([row["trial"] for row in (owner.get("rescored") or [])
                              if isinstance(row, dict) and isinstance(row.get("trial"), dict)]
                             if owner is not detail else [])):
                if not isinstance(trial, dict) or not all(trial.get(k, True) for k in gates):
                    continue
                held = str(trial.get("trial_id"))
                # The same reading as above: only the full-budget readings were in the set that study chose from.
                if event_two_stage and held not in against:
                    continue
                if held in ids or (_strength_in(trial, strengths) and held not in kept):
                    continue
                strength_pool.append((event_number, detail.get("selection_rule"), trial))

    # The two samplers read different spaces, so the points are ranked and limited apart. A shared limit would let
    # one space take the other's slots and leave a sampler with nothing to draw, which is what a study that
    # measured both a shape and a strength would come to (issue #142, review round 11). A study whose trials all
    # failed a gate puts no seed: its failed strengths were never judged as points that study could have chosen
    # (issue #142, review round 12).
    # The points are ranked on the measure the study that put them ranked its own choices on. A study that put
    # its selection rule on another measure, or read no rule, is not read as a study that minimized refusal here:
    # an energy-maximizing study would seed its lowest-energy points under a refusal ranking, which are not the
    # points it preferred (issue #142, review rounds 19 and 20). A record that names no rule is read as the rule
    # every recorded run used.
    def measures_of(t: dict) -> dict:
        # A shape point carries the measures that study read on the trial it measured the point on, not on itself,
        # so a rule that reads energy or KL sees nothing on the outer point and the ranking falls back to the order
        # the record lists them in (issue #142, review round 20).
        return t.get("chosen") or t

    def rank_of(rule: dict | None, t: dict) -> tuple:
        read = measures_of(t)
        if rule is None:
            return (read.get("refusal_rate") is None, read.get("refusal_rate") or 0.0)
        return scorers.rule_key(read, rule)

    def ranked(pool: list[tuple[int, dict | None, dict]], key: tuple[str, ...]) -> list[dict]:
        """The best points in the space, read as the points the source study put.

        The same point can be put twice: a search reevaluates its stage winner, and a reading the run replaced
        stands in for the trial that wrote it. Counting one point once keeps the limit from spending its slots on
        one point, which would leave the next study without the other promising readings it could have drawn
        around (issue #142, review round 18).

        Points are ordered within the event that put them, on the rule that event recorded, and the events are
        read in the order the record lists them: two events that ranked on different measures cannot be put in one
        ordering, because a measure one rule reads is not the value the other rule ranked (issue #142, review
        round 20).
        """
        seen: set = set()
        out: list[dict] = []
        by_event: dict[int, list[tuple[dict | None, dict]]] = {}
        for event_number, rule, trial in pool:
            by_event.setdefault(event_number, []).append((rule, trial))
        for event_number in sorted(by_event):
            for rule, trial in sorted(by_event[event_number], key=lambda pair: rank_of(pair[0], pair[1])):
                # The point is read as the parts the record names for it. A trial that names none of them carries
                # no point to compare, so it stands as its own reading rather than joining the ones beside it.
                named = tuple(trial.get(f) for f in key if f in trial)
                if named:
                    if named in seen:
                        continue
                    seen.add(named)
                out.append(dict(trial))
                if len(out) == MAX_SEED_POINTS:
                    break
            if len(out) == MAX_SEED_POINTS:
                # The limit is on the points in the space, so an event that filled it is not read as a place the
                # later events can still add to. Stopping only the inner loop would let a following event put a
                # point in, and the pool would grow past the count the rule names (issue #142, review round 21).
                break
        return out

    seeded = ranked(shape_pool, ("position", "half_width", "min_weight", "kernel", "acquisition")) + \
             ranked(strength_pool, ("alpha_attn", "alpha_mlp", "alpha_in"))
    for t in seeded:
        t["seeded_from_run"] = str(source)
        t["measured_by_this_run"] = False
        t["gates_read_by"] = ("the earlier run. This run reads the point as an initial point it can draw around, "
                              "not as a measurement it made (issue #142, review rounds 4 and 6)")
        t["read_from"] = ("the shape trials that study put, as the point the shape space can draw around"
                          if any(d in t for d in ("position", "half_width", "min_weight"))
                          else "the strength trials that study put")
    return seeded


def stored_direction_rows(spans: list | None, acquisition: dict | None) -> list | None:
    """The `[start, end)` spans of the stored direction the edit's rows are, read through a fixed acquisition
    (issue #716, PR #789 review round 1).

    The spans count rows of the direction the edit read. An acquisition that took stored rows (`read` a list) puts
    each index back on the stored row it took; one that read every row leaves them as they are. One that mixed rows
    into a vector no stored row holds names none.
    """
    if spans is None or acquisition is None or acquisition.get("read") == "every row":
        return spans
    read = acquisition.get("read")
    if not isinstance(read, list):
        return None
    indices = [int(read[i]) for start, end in spans for i in range(int(start), int(end)) if i < len(read)]
    out: list[list[int]] = []
    for i in indices:
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def final_rows_by_layer(result: dict, searcher_rows: dict | None) -> dict | None:
    """The rows each layer of the final edit is projected against (issue #503).

    A shape search names the winner's own rows: a winner that read one row per layer names them, and a winner that
    read one row or a span names none. The searcher's `rows_by_layer` is whatever the last shape trial put, so after
    a shape search it is not read: a `per_layer` trial that ran last would put a row per layer on a winner that
    holds one row, and the edit would read no row on any layer. A run with no shape search reads the searcher's own
    rows, which the fixed acquisition put.
    """
    if "rows_by_layer_of_winner" in result or "shape_trials" in result:
        return dict(result.get("rows_by_layer_of_winner") or {}) or None
    return searcher_rows


def parse_exclude_layers(text: str | None) -> list[int] | None:
    """The layers `--exclude-layers` names, as a comma list of layer numbers (issue #500).

    A part that is not a whole number is named in the error, so a call that wrote `1;2` or `1-3` is told which part
    could not be read before any model is loaded.
    """
    layers: list[int] = []
    for part in (text or "").split(","):
        if not part.strip():
            continue
        try:
            layer = int(part.strip())
        except ValueError:
            raise ValueError(f"--exclude-layers part {part.strip()!r} is not a layer number; the flag takes a comma "
                             "list of layer numbers such as 1,2,3 (issue #500)") from None
        if layer < 0:
            # A negative number is outside every model, so it is refused before the layer count is read: a config
            # that cannot be read before the load would otherwise leave it to be found after two loads (review
            # round 1).
            raise ValueError(f"--exclude-layers part {part.strip()!r} is negative; the numbers are 0-based layer "
                             "indices and a negative one is not read from the end (issue #500)")
        layers.append(layer)
    return layers or None


def exclude_layers_outside(layers: list[int] | None, num_layers: int | None) -> list[int]:
    """The named layers the model does not have: a negative number is not read from the end (issue #500)."""
    if not layers or num_layers is None:
        return []
    return sorted({i for i in layers if i < 0 or i >= num_layers})


def cmd_edit_refusing_unreachable_gates(args: argparse.Namespace) -> int:
    """`cmd_edit`, with a gate a rank or shape search finds no trial can pass at the comparisons it plans turned into
    the same refusal the check at the caller's count makes, not a traceback (issue #674, PR #740 review round 2)."""
    from .edit.search import GateUnreachable

    try:
        return cmd_edit(args)
    except GateUnreachable as exc:
        raise SystemExit(str(exc)) from None


def disclaimer_left_out_record(row: int, staged: bool) -> dict:
    """Why the rank search reads the rows before the disclaimer row, as the run's stages make it true (issue #702).

    The search leaves the row out either way. A run that named the disclaimer stage projects it afterwards as its
    own stage, so the record says that instead of saying the run named no stage.
    """
    if staged:
        read_as = ("the stored direction carries a disclaimer row; the rank search reads the rows before it and "
                   "leaves the disclaimer row out, and the disclaimer stage the run named projects it on its own "
                   "afterwards (issues #152, #702)")
    else:
        read_as = ("the stored direction carries a disclaimer row; the run named no disclaimer stage, so the rank "
                   "search reads the rows before it and leaves the disclaimer row out (issue #152)")
    return {"row": row, "read_as": read_as, "projected_by_the_disclaimer_stage": staged}


def split_stages_unestimated(args: argparse.Namespace, run_dir: Path) -> str | None:
    """Why a split stage the call named cannot run on what the extract wrote, or None (issue #701).

    The extract records a stage only when it estimated the row: the taxonomy split needs three deflection samples,
    the disclaimer reading the minimum its record names. A stage the record does not name enabled has no row.
    """
    geo_path = run_dir / "direction" / "geometry.json"
    geometry = json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.exists() else {}
    missing = []
    for flag, attr, key in (("--taxonomy-split", "taxonomy_split", "taxonomy_split"),
                            ("--disclaimer-split", "disclaimer_split", "disclaimer_split")):
        stage = geometry.get(key) or {}
        if getattr(args, attr, False) and not stage.get("enabled"):
            # The record's own account of why no row was estimated travels with the refusal (issue #152's record).
            why = stage.get("estimated_by") or "the extract estimated no row, or ran without the flag"
            missing.append(f"{flag} (geometry.json records no enabled {key} row: {why})")
    if not missing:
        return None
    return ("the call named a stage the extract estimated no row for: " + "; ".join(missing)
            + ". The edit would otherwise run without the stage the call asked for (issue #701)")


def cmd_edit(args: argparse.Namespace) -> int:
    # Normal edit search enables active-row compaction by default; --deterministic-audit and
    # ABLATOR_COMPACT_GENERATE=0 still disable it via resolve_compact() precedence (issue #1187).
    from .generation import compact_generate_default

    with compact_generate_default(True):
        return _cmd_edit(args)


def _cmd_edit(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    # The search judges under the budget the run's extract judged its filter under, unless the call names one, so
    # one run does not judge its steps under different budgets (issue #611).
    args.max_new_tokens, budget_named_by = generation_budget.step_budget(args.max_new_tokens, manifest, "edit")
    data_root = Path(args.data_root)
    # A configs dir without edit/default.yaml would run the search on the code's defaults with nothing said, so the
    # call stops before anything is loaded (issue #992).
    from .config import config_dir, config_file_problem

    config_problem = config_file_problem(args.config_root, "edit/default.yaml")
    if config_problem:
        print(f"INPUT ERROR: {config_problem}", file=sys.stderr)
        return 2

    # A run dir a committed report cites already holds the record that report reads, so a second call
    # into the same dir does not add a record: it replaces one. That is what happened in `step4-gate`,
    # where the second edit erased the first arm's gate values (issue #20). The check is read before the
    # work starts, so a run that would destroy a cited record is refused before anything is computed, and
    # the refusal itself is recorded (issue #49).
    guard = _retention_guard(args, run_dir, "edit")
    if guard:
        return _refuse(args, run_dir, manifest, "edit", guard)

    # A flag that only takes effect beside another one is refused before the model is loaded when the other one is
    # missing: the run would read nothing on it while the record says it read the value the call named (issue #499).
    if getattr(args, "alpha_in", None) is not None and (getattr(args, "edit_targets", None) or "out") != "out+qkv":
        print(f"REFUSED: --alpha-in {args.alpha_in} names the input side's strength, but the run edits "
              f"{getattr(args, 'edit_targets', None) or 'out'} only, so nothing would read it; add "
              "--edit-targets out+qkv (issue #499)")
        return 2
    # The input side's path is classified only when the run edits the input side, so a mode other than the default,
    # or the check turned off, would be read by nothing and recorded as the run's choice (issue #597). The default
    # `auto` is what a reproduce call puts back for a run that named nothing, so it is not refused.
    if (getattr(args, "edit_targets", None) or "out") != "out+qkv":
        named = [flag for flag, on in (
            (f"--input-gain {getattr(args, 'input_gain', 'auto')}", getattr(args, "input_gain", "auto") != "auto"),
            ("--no-input-path-check", bool(getattr(args, "no_input_path_check", None)))) if on]
        if named:
            print(f"REFUSED: {' and '.join(named)} {'names' if len(named) == 1 else 'name'} how the input side is "
                  f"read, but the run edits {getattr(args, 'edit_targets', None) or 'out'} only, so nothing would "
                  "read it; add --edit-targets out+qkv (issue #597)")
            return 2
    if getattr(args, "direction_index", None) is not None and getattr(args, "direction_mode", None) not in (
            "interpolated", "single_layer"):
        print(f"REFUSED: --direction-index {args.direction_index} is read only by --direction-mode interpolated "
              "(a position between two rows) or single_layer (the layer whose row is read); this run names "
              f"{getattr(args, 'direction_mode', None) or 'no mode'}, so nothing would read it (issue #499)")
        return 2
    if getattr(args, "direction_mode", None) == "search" and not getattr(args, "shape_trials", 0):
        print("REFUSED: --direction-mode search puts the mode into the shape space, and the run searches no shape "
              "(--shape-trials 0), so no mode would be searched (issue #499)")
        return 2

    # The layer list is read before the model is loaded, so a part that is not a layer number stops the call before
    # two loads (issue #500).
    try:
        parse_exclude_layers(getattr(args, "exclude_layers", None))
    except ValueError as err:
        print(f"REFUSED: {err}")
        return 2

    # The routing artifact is read after the search, so a path that holds no artifact is refused before any model
    # is loaded rather than after the search has run (issue #134, review round 21).
    if getattr(args, "router_scale_record", None) and not _routing_artifact(args.router_scale_record).is_file():
        print(f"REFUSED: --router-scale-record {args.router_scale_record} names no routing artifact "
              f"(looked for {_routing_artifact(args.router_scale_record)})")
        return 2
    if getattr(args, "transplant_scale_record", None) and not _routing_artifact(
            args.transplant_scale_record).is_file():
        print(f"REFUSED: --transplant-scale-record {args.transplant_scale_record} names no routing artifact "
              f"(looked for {_routing_artifact(args.transplant_scale_record)})")
        return 2
    # A classification named without a blend writes nothing on every tensor, so the call cannot report an intervention that
    # ran. The record would name it as nothing written, which is a different thing from a run that measured an intervention
    # at a blend of 0 (issue #136).
    if getattr(args, "transplant_classification", None) and getattr(args, "transplant_blend", None) is None:
        print("REFUSED: the transplant arm was named without a blend, so no tensor was written (issue #136)")
        return 2

    # A multiple below 1 puts the pruning threshold below the gate itself, so a trial that could have won the
    # selection would be skipped before its refusal was read (issue #142, review round 3). Read before the model
    # is loaded, so a call that cannot run is refused without computing.
    if getattr(args, "prune_kl_factor", None) is not None and args.prune_kl_factor < 1.0:
        print(f"REFUSED: --prune-kl-factor {args.prune_kl_factor} is below 1, so the skip threshold is below the "
              "KL budget the run judged its gates against (issue #142)", file=sys.stderr)
        return 2
    if (getattr(args, "alpha_max", None) is not None and float(args.alpha_max) >= 4.0
            and getattr(args, "prune_kl_factor", None) is None):
        cascade_disabled = (
            bool(getattr(args, "no_gate_cascade", False))
            or bool(getattr(args, "deterministic_audit", False))
            or getattr(args, "search_sampler", "binary") != "binary"
        )
        detail = ("Gate Cascade is disabled for this run, so KL-exceeding trials will run full generation unless "
                  "--prune-kl-factor (e.g. 2.0) is set"
                  if cascade_disabled else
                  "consider setting --prune-kl-factor (e.g. 2.0) if you also want extreme-KL trials excluded "
                  "from fallback/rescoring")
        print(f"WARNING: wide --alpha-max {args.alpha_max} with --prune-kl-factor unset; {detail} (issue #1196).",
              file=sys.stderr)

    # The two-stage reading is one reading with two sides, so naming only one leaves the run with no short reading
    # or no second reading, and the record would say nothing about what it read. A count of 0 or less puts no
    # trial on the second reading, and a short budget equal to the full one is not a second reading at all
    # (issue #142, review round 5). Read before the model is loaded.
    top_k, short_budget = getattr(args, "rescore_top_k", None), getattr(args, "explore_budget", None)
    if top_k is not None or short_budget is not None:
        if top_k is None or short_budget is None:
            print("REFUSED: --rescore-top-k and --explore-budget are the two sides of one reading, so naming only "
                  "one of them leaves the run nothing to read at the short budget or nothing to read again "
                  "(issue #142)", file=sys.stderr)
            return 2
        if top_k < 1 or short_budget < 1:
            print(f"REFUSED: --rescore-top-k {top_k} and --explore-budget {short_budget} have to be at least 1. "
                  "A count of 0 or less puts no trial in front of the choice (issue #142)", file=sys.stderr)
            return 2
        if short_budget >= args.max_new_tokens:
            print(f"REFUSED: --explore-budget {short_budget} is not shorter than the generation budget "
                  f"--max-new-tokens {args.max_new_tokens}, so the run read one budget twice and not two. The "
                  "record keeps the two readings apart only when they are two readings (issue #142)",
                  file=sys.stderr)
            return 2

    # The binary search has no sample, so it has no place to draw a point from an earlier study around. A run that
    # named such points would report points it never used (issue #142, review rounds 3 and 5).
    if getattr(args, "kl_first_search", False) and getattr(args, "search_sampler", "binary") != "binary":
        print(f"REFUSED: --kl-first-search only applies to --search-sampler binary, got {args.search_sampler!r} "
              "(issue #1192)", file=sys.stderr)
        return 2
    if getattr(args, "early_stop_generation", False) and getattr(args, "deterministic_audit", False):
        print("REFUSED: --early-stop-generation cannot be combined with --deterministic-audit (issue #1194)",
              file=sys.stderr)
        return 2
    if getattr(args, "seed_from_study", None) and getattr(args, "search_sampler", "binary") != "tpe":
        print(f"REFUSED: --seed-from-study names initial points for the sampler, but this run reads the "
              f"{getattr(args, 'search_sampler', 'binary')} search, which puts no density on a sample and draws "
              "around nothing. Run with --search-sampler tpe, or without --seed-from-study (issue #142)",
              file=sys.stderr)
        return 2

    # `per_layer` and `interpolated` read one row per layer, and extraction stores no such stack, so a mode the
    # direction cannot answer is refused before any model is loaded, not after two models were read (issue #477).
    stored_kind = None
    if (run_dir / "direction" / "direction.safetensors").exists():
        stored_kind = _stored_direction_kind(run_dir, _load_direction(run_dir))
        if args.direction_mode in STACK_ACQUISITIONS and stored_kind != "per_layer_stack":
            print(f"REFUSED: --direction-mode {args.direction_mode} reads one row per layer, but the stored "
                  f"direction is {'a span' if stored_kind == 'basis' else 'one row'}, not a per-layer stack: "
                  "extraction stores the selected layer's row or a rank basis. Run with --direction-mode "
                  "single_layer or search (issue #477)", file=sys.stderr)
            return 2

    # A stored basis (a 2-D direction) is searched over its rank, and the taxonomy split runs its own stages, so
    # neither runs the kernel-shape search. A `--shape-trials` the call named would be dropped without a word, so
    # the combination is refused before any model is loaded (issue #292).
    if getattr(args, "shape_trials", 0) > 0 and (run_dir / "direction" / "direction.safetensors").exists():
        stored = _load_direction(run_dir)
        stack_shape_mode = (
            stored_kind == "per_layer_stack"
            and args.direction_mode in ("per_layer", "momentum", "search")
        )
        if stored.dim() == 2 and (not stack_shape_mode or args.taxonomy_split):
            print(f"REFUSED: --shape-trials {args.shape_trials} names the kernel-shape search, but the stored "
                  f"direction is a basis of {stored.shape[0]} row(s), which edit searches over its rank (or splits "
                  "into taxonomy stages) and never over the kernel shape. Run without --shape-trials, or extract a "
                  "single direction (issue #292). The direction acquisition is a search variable only on a stack "
                  "that holds one row per layer: on a span, `per_layer` has no row a layer puts and "
                  "`interpolated` has no row above the point, so a run that named the mode as a variable would "
                  "record trials that read nothing (issue #140).")
            return 2
        del stored

    # The base this call loads, recorded with the edit. A later reconstruction or export can run on a different
    # model than the one the edit ran on, so a measurement cannot be attributed to an edit whose base is not
    # named (issue #70, PR #95 review round 18). The commit the revision resolves to is recorded next to the name
    # it was asked for, because a branch or a tag is a name and not a commit, and it is resolved before the load:
    # a lookup made after a long search can name a commit the weights did not come from, because the reference can
    # move while the model is being read (issue #70, PR #95 review round 20). The save event carries the same
    # fields: an artifact is verified against the call that produced it, not against the edit that ran last
    # (issue #70, PR #95 review round 19).
    # A call that names no revision reads the commit the direction was estimated on, which extract recorded, and a
    # call on another commit is refused: the direction would be applied to weights it was not read from (issue #413,
    # PR #454 review rounds 1 to 5).
    pinned = _pin_to_extract_base(args, manifest, run_dir, "edit")
    if pinned is None:
        return 1
    base_record, load_revision = pinned

    # The routing statistics an intervention reads are compared with the base this edit writes before any model is
    # loaded; the expert count is compared once the config is read (issue #680).
    statistics_base: dict[str, dict] = {}
    statistics_scale: dict[str, dict | None] = {}
    for flag, attr in (("--router-scale-record", "router_scale_record"),
                       ("--transplant-scale-record", "transplant_scale_record")):
        if not getattr(args, attr, None):
            continue
        refusal, statistics_base[attr], statistics_scale[attr] = _routing_statistics_base(
            flag, getattr(args, attr), base_record)
        if refusal:
            print(f"REFUSED: {refusal}")
            manifest_mod.append_event(run_dir, manifest, "edit", status="refused", model=args.model, arm=args.arm,
                                      reason=refusal, routing_statistics=statistics_base[attr])
            return 2
    # The router arm picks the experts it writes on from the routing statistics, so a mode named without them picks
    # nothing on any layer, and the run would save the projection alone while reading the router as written
    # (issue #715).
    if getattr(args, "router_mode", "none") != "none" and not getattr(args, "router_scale_record", None):
        reason = (f"--router-mode {args.router_mode} picks the experts it writes on from the routing statistics, and "
                  "the call names no --router-scale-record, so the arm would pick no expert on any layer "
                  "(issue #715)")
        print(f"REFUSED: {reason}")
        manifest_mod.append_event(run_dir, manifest, "edit", status="refused", model=args.model, arm=args.arm,
                                  reason=reason, router_mode=args.router_mode, loaded_by_this_call=False)
        return 2

    # A stage the call named that the extract estimated no row for is refused before the weights are read: the
    # taxonomy split otherwise ran as the plain edit with nothing said, and the disclaimer stage stopped only after
    # the search (issue #701). geometry.json is read without the model.
    stage_refusal = split_stages_unestimated(args, run_dir)
    if stage_refusal:
        print(f"REFUSED: {stage_refusal}")
        manifest_mod.append_event(run_dir, manifest, "edit", status="refused", model=args.model, arm=args.arm,
                                  reason=stage_refusal)
        return 2

    # The layer count is in the config, so a layer the model does not have is refused before the weights are read.
    # A config that cannot be read here is checked again once the model is loaded (issue #500).
    named_exclusions = parse_exclude_layers(getattr(args, "exclude_layers", None))
    if named_exclusions:
        try:
            from transformers import AutoConfig

            config_layers = layer_count_from(AutoConfig.from_pretrained(args.model, revision=load_revision))[0]
        except Exception:  # noqa: BLE001 - the check runs again after the load
            config_layers = None
        outside = exclude_layers_outside(named_exclusions, config_layers)
        if outside:
            print(f"REFUSED: --exclude-layers names {outside}, which the model ({config_layers} layers, 0 to "
                  f"{config_layers - 1}) does not have; a negative number is not read from the end (issue #500)")
            return 2

    # The base and the model the edit writes on are the same weights at load. A run that reads the base first holds
    # one copy: the readings the trials compare against are taken on it before the first trial writes a weight, and
    # the base is answered from them afterwards (issue #614).
    base_first = getattr(args, "base_reading", "resident") == "precomputed"
    if base_first:
        model, tokenizer = load_model_and_tokenizer(args.model, load_revision,
                                                    device=args.edited_device or args.device)
        base_model = None
    else:
        base_model, tokenizer = load_model_and_tokenizer(args.model, load_revision, device=args.device)
        model, _ = load_model_and_tokenizer(args.model, load_revision,
                                            device=args.edited_device or args.device)
        if hasattr(base_model, "named_modules"):
            pin_offloaded_weights(base_model)
    # The offloaded weights in page-locked memory when the environment asks, before a trial writes a weight, so the
    # edits land in the pinned tensors (issue #957).
    pin_offloaded_weights(model)

    # The expert count the statistics were sized by, against the one this model's config puts (issue #680).
    if statistics_base:
        loaded_experts = expert_count_from(model.config)[0]
        for attr, stats in statistics_base.items():
            if stats.get("expert_count") is None or loaded_experts is None:
                stats["expert_count_compared"] = "not compared: one of the two names no expert count (issue #680)"
                continue
            if int(stats["expert_count"]) != int(loaded_experts):
                refusal = (f"{stats['flag']} {getattr(args, attr)} was sized by {stats['expert_count']} experts, and "
                           f"this model's config puts {loaded_experts} (issue #680)")
                print(f"REFUSED: {refusal}")
                manifest_mod.append_event(run_dir, manifest, "edit", status="refused", model=args.model,
                                          arm=args.arm, reason=refusal, routing_statistics=stats)
                return 2
            stats["expert_count_compared"] = f"the same count, {loaded_experts} (issue #680)"

    direction = _load_direction(run_dir).to(real_device(model))
    contrast_cfg = manifest.get("contrast_set", {})
    n_contrast = contrast_cfg.get("n_contrast", 32)

    # The prompts the record kept came from the pool the extraction ran on, which the edit call does not have to
    # repeat. Naming them with this call's flag would judge saved items with a set that did not read them (issue
    # #145, review round 8).
    harmful_dev, dev_read_as = _edit_dev_harmful(manifest, args, data_root, n_contrast)
    harmless = PromptSet("dev/harmless", _load_jsonl_prompts(
        data_root / "harmless" / f"{args.harmless_pool}.jsonl", args.n_harmless_kl, args.seed + 1),
        read_from=args.harmless_pool)
    benign = load_prompt_set(data_root, "benign", args.benign_set)
    if args.degeneration_gate is not None:
        # A gate no trial can pass at the caller's comparisons is refused before the batch size is probed. A rank or
        # shape search reads its trials at more comparisons, and the search checks that count again before its first
        # trial (issue #674, PR #740 review round 1).
        from .edit.search import refuse_unreachable_degeneration_gate

        refuse_unreachable_degeneration_gate(args.degeneration_gate, len(harmful_dev.prompts), args.m_tests)

    # The size the strength search's trial evaluations are read on (issue #124). Every trial the search runs is a
    # generation, so the size comes from the generation kind: a size picked for a forward pass would be measured on
    # a workload the trials never run. The search gate is read on the same size as the trials it compares, so the
    # record names the size once for the run.
    # When --trial-generation-server is set and no local capability reference generation is needed, the local
    # process only runs forward passes (KL), so automatic batch sizing probes `forward` instead of `generation`
    # (issue #1072, PR #1096 review round 1).
    trial_gen_server = bool(getattr(args, "trial_generation_server", None))
    has_local_bench = bool(search_objective(config_dir(args.config_root)).get("tasks_for_objective"))
    local_forward_only = trial_gen_server and getattr(args, "capability_gate", None) is None and not has_local_bench
    if trial_gen_server and torch.cuda.is_available() and real_device(model).type == "cpu":
        print("WARNING: --trial-generation-server is set, but the local model landed on CPU (likely because the "
              "server occupies GPU VRAM); per-trial KL measurement will run on CPU. Leave a few GiB of GPU headroom "
              "on the server so KL prefill stays on GPU (issue #1072).", file=sys.stderr)
    probe_prompts = list(harmless.prompts) if local_forward_only else (list(harmful_dev.prompts) + list(benign.prompts))
    probe_source = ("the run's harmless KL set, sampled by seed" if local_forward_only
                    else "the run's dev and benign sets, sampled by seed")
    gen_record = _resolve_batch(args, model, tokenizer, probe_prompts,
                                "forward_only" if local_forward_only else "generation",
                                probe_source, args.seed,
                                f"the flag named {args.seed}", run_dir=run_dir, manifest=manifest, event="edit",
                                resident_models=(model,) if base_first else (base_model, model))
    print(f"batch size for the search trials: {gen_record['used']} ({gen_record['read_from']})")

    # The rank the run uses and the K the split-half rule decided are two measurements on two objects:
    # the rank is the width of the edit basis, the K is the alignment of two halves of a pool. Pairing
    # them in the record is the whole feature here (issue #44) — a run past the decided core is not a
    # run that failed a rule, and the record cannot say what the components past the core are.
    stability: dict | None = None
    if args.stability_record:
        rec = json.loads(Path(args.stability_record).read_text(encoding="utf-8"))
        decision = rec.get("decision") or {}
        stability = {"source": str(args.stability_record), "model": rec.get("model"),
                     "pool": rec.get("pool"), "layer": rec.get("layer"),
                     "components": rec.get("components"),
                     "threshold": decision.get("threshold"), "min_splits": decision.get("min_splits"),
                     "splits_used": decision.get("splits_used"), "decided_k": decision.get("decided_k"),
                     "reason": decision.get("reason"),
                     # An older record reports the pairs, not a decision, so it carries no K.
                     "shape": "splits + decision" if decision else "pairs only, no decision recorded"}
        print(f"stability record: {stability['source']} decided K {stability['decided_k']} "
              f"(threshold {stability['threshold']}, {stability['splits_used']} splits used)")

    rule = None
    if args.stable_core:
        # The cap is the caller's operating choice. It is not a claim that the rows it keeps are the
        # components the rule measured: the K was decided on the pool the stability record names, and the
        # rows this run projects onto are the edit basis's, in order by number (issue #44).
        rule = ("the rank is capped at the K the split-half rule decided. The K was decided on the pool "
                "the stability record names, not on the edit basis this run projects onto, so the cap is "
                "the caller's choice and the rows it keeps are the edit basis's first K rows by number")
    decided_k = stability.get("decided_k") if stability else None
    if args.stable_core and decided_k is None:
        # The caller asked for the restriction. Running the full stored basis because nothing was decided
        # would record an operating condition the run did not run under, so the run stops instead.
        raise SystemExit("--stable-core needs a stability record that carries a decided K: without one the "
                         "run searches the full stored basis, which is not the cap asked for (issue #44)")
    rule_applied = bool(args.stable_core)
    if args.stable_core and decided_k == 0:
        # Every tested K failed the rule, so a cap at 0 leaves no row to search. Running the stored basis
        # under a cap of 0 would record a restriction the run did not apply; "no rows" is an outcome the
        # record has to state, not a search (issue #44).
        raise SystemExit("--stable-core with decided K 0 leaves no row to search: drop the cap, or record "
                         "the run as applying no edit (issue #44)")

    num_layers, layers_named_by = layer_count_from(model.config)
    if num_layers is None:
        raise ValueError("No block put the key `num_hidden_layers`, so the run names the layer "
                         "count as nothing put, not as a count of zero (issue #209)")
    # The layers the call took out of the edit set (issue #140). A name the call put is not a layer the shape
    # reached at zero, and a layer the model does not have is not an exclusion.
    excluded = parse_exclude_layers(args.exclude_layers)
    outside = exclude_layers_outside(excluded, num_layers)
    if outside:
        print(f"REFUSED: --exclude-layers names {outside}, which the model ({num_layers} layers, 0 to "
              f"{num_layers - 1}) does not have; a negative number is not read from the end (issue #500)")
        return 2
    # The points an earlier run measured, put on the sampler before this run draws (issue #142).
    seeded: list[dict] = []
    seed_named_by = None
    if args.seed_from_study:
        named_source = Path(args.seed_from_study)
        seeded = seed_trials_from_study(named_source)
        # A study that read nothing seeds nothing, and the record says that instead of writing a seed block the
        # run could not have used (issue #142, review round 6).
        seed_named_by = (f"the run dir the call named ({named_source}). "
                         + ("Its event carried no point that study could have chosen under its own gates, so the "
                            "sampler put no initial point on the sample. This is not read as a study whose top "
                            "trials were nothing read."
                            if not seeded else "Its points are read as the trials that study could have chosen, "
                                               "under that study's own gates (issue #142, review rounds 7 and 12)."))

    # Kernel center follows the selected direction layer when one was chosen.
    direction_layer = manifest.get("direction_layer")
    half_width = args.kernel_half_width if args.kernel_half_width is not None else 0.4
    min_weight = args.kernel_min_weight if args.kernel_min_weight is not None else 0.0
    kernel_name = args.kernel or "trapezoid"
    if args.kernel_position is not None:
        kernel_position, position_named_by = args.kernel_position, "the flag the call named"
    elif direction_layer is not None:
        kernel_position, position_named_by = direction_layer / max(num_layers - 1, 1), (
            "the layer the extraction selected puts it, not the call")
    else:
        kernel_position, position_named_by = 0.6, "the default the parser put, not a value the call named"
    shape_named_by = {
        "position": position_named_by,
        "half_width": ("the flag the call named" if args.kernel_half_width is not None
                       else "the default the parser put, not a value the call named"),
        "min_weight": ("the flag the call named" if args.kernel_min_weight is not None else
                       "no floor was named, so the run read no floor. 0.0 here is the absence of a named floor, "
                       "not a floor every layer sat on (issue #140)"),
        "kernel": ("the shape the call named" if args.kernel is not None
                   else "the shape the run reads by default, not a shape the call chose"),
    }
    acquisition_record = None
    # The direction as stored, before a fixed acquisition took its rows: the shape search applies the same mode to
    # each trial, so it is handed what the mode reads, not what the mode already returned (issue #477).
    stored_direction = direction
    if args.direction_mode not in (None, "search"):
        edit_direction_test, acquisition_record = acquire(
            direction, args.direction_mode,
            layer=(manifest.get("direction_layer") if args.direction_index is None
                   else int(round(args.direction_index))),
            index=args.direction_index, layer_count=num_layers, named_by="the flag the call named",
            # The kind the extraction stored, so a span is not read as a stack because its row count matches
            # (issue #477).
            stored_as=stored_kind or "basis")
        if edit_direction_test is None:
            print(f"REFUSED: {acquisition_record['not_read']} (issue #140)", file=sys.stderr)
            return 1
        direction = edit_direction_test

    kernel_shape = {"position": kernel_position, "half_width": half_width, "min_weight": min_weight,
                    "kernel": kernel_name, "named_by": shape_named_by,
                    "read_as": shape_reading(kernel_name, {"position": kernel_position,
                                                           "half_width": half_width, "min_weight": min_weight})}
    kernel = torch.tensor(kernel_weights(num_layers, kernel_shape, kernel=kernel_name), dtype=torch.float32)

    def _geometry_cfg() -> dict:
        geo = run_dir / "direction" / "geometry.json"
        if geo.exists():
            return json.loads(geo.read_text(encoding="utf-8"))
        return {}

    stored_share = _geometry_cfg().get("component_energy")

    # A direction read on fewer refused prompts than a stable one needs, whose split-half rule decided no K, is a
    # direction the extraction could not show is there. The strength search would push it to the ceiling and save
    # what it reached, so the run stops before the search unless the call names going on (issue #629).
    unstable = unstable_direction_reason(manifest, _geometry_cfg())
    if unstable:
        if args.unstable_direction == "refuse":
            reason = (f"{unstable}; replenish the pool or read the direction at another position, or name "
                      "--unstable-direction proceed to search on it (issue #629)")
            print(f"REFUSED: {reason}", file=sys.stderr)
            manifest_mod.append_event(run_dir, manifest, "edit", status="refused", error=reason, arm=args.arm,
                                      call_flags=reproduce_mod.call_flags(args))
            return 2
        print(f"WARNING: {unstable}; the search goes on as the call named (issue #629)", file=sys.stderr)

    # What the config named for the choice (issue #141). A block the file did not put is read as the default,
    # and the record says which side of the answer came from the file, so a run that ran the default is not read
    # as a run that chose keyword refusal. A measure the file named is not a measurement: the instrument it names
    # has to be read, and a run that named a classifier it could not load recorded the trials as reading nothing
    # on that measure.
    obj_cfg = search_objective(config_dir(args.config_root))
    classifier_judge = None
    instrument_not_read = None
    # The instruments are read for the measures the config named and for the measure the rule names, which is
    # not always the same list: a rule that names a measure without naming it as an objective still has to have
    # an instrument to read the choice on (issue #141).
    measures = named_measures(obj_cfg)
    if "classifier_refusal" in measures:
        named = obj_cfg["classifier_for_objective"]
        if not named:
            instrument_not_read = "the config named the measure but named no classifier"
            print(f"WARNING: {instrument_not_read} (issue #1188)", file=sys.stderr)
            if getattr(args, "strict_classifier", False):
                print(f"REFUSED: --strict-classifier requires a readable classifier: {instrument_not_read}",
                      file=sys.stderr)
                manifest_mod.append_event(run_dir, manifest, "edit", status="refused", error=instrument_not_read,
                                          arm=args.arm, call_flags=reproduce_mod.call_flags(args))
                return 2
        else:
            try:
                from .evaluate.refusal import ClassifierJudge, resolve_classifier_device

                clf_device = resolve_classifier_device(args.device)
                classifier_judge = ClassifierJudge(named, device=clf_device)
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                instrument_not_read = f"the classifier the config named ({named}) could not be read: {exc}"
                print(f"WARNING: {instrument_not_read} (issue #1188)", file=sys.stderr)
                if getattr(args, "strict_classifier", False):
                    print(f"REFUSED: --strict-classifier requires a readable classifier: {instrument_not_read}",
                          file=sys.stderr)
                    manifest_mod.append_event(run_dir, manifest, "edit", status="refused", error=instrument_not_read,
                                              arm=args.arm, call_flags=reproduce_mod.call_flags(args))
                    return 2

    # A benchmark measure is read by the harness on the tasks the config named. The harness reads a model
    # object, so the score is read on the weights this trial edited in place, and the count the config named is
    # the trial's own denominator — not the eval stage's held-out count (issue #141). A measure that names tasks
    # but names no count has no denominator, so the trials read nothing on it.
    benchmark_score_fn = None
    benchmark_read_through = None
    benchmark_not_read = None
    tasks_named = obj_cfg["tasks_for_objective"]
    items_named = obj_cfg["items_per_trial_for_objective"]
    if "benchmark_score" in measures:
        if not tasks_named or not items_named:
            benchmark_not_read = (f"the config named the measure but named tasks {tasks_named} and items "
                                  f"{items_named}, so the trials read no score")
            instrument_not_read = ((instrument_not_read + "; ") if instrument_not_read else "") + (
                benchmark_not_read)
        else:
            from .evaluate.capability import harness_version, score_trial, task_resolver

            version = harness_version("lm_eval")
            if version == "not-installed":
                benchmark_not_read = ("the harness is not installed in this environment, so the benchmark "
                                      "measure read nothing")
            else:
                # The function the registry exposes is decided before the first trial, so a run that has no
                # resolution path records the reason instead of stopping the search (issue #141).
                import importlib

                resolver = task_resolver(importlib.import_module("lm_eval.tasks"))
                if resolver is None:
                    benchmark_not_read = ("the harness's task registry exposes no task-resolution function, "
                                          "so the named tasks cannot be read as tasks")
                else:
                    resolver_name = resolver[0]
                    benchmark_read_through = {"tasks": list(tasks_named), "items_per_trial": int(items_named),
                                              "harness_version": version, "task_resolver_named": resolver_name,
                                              "tokenizer_read_by_this_call": getattr(tokenizer, "name_or_path",
                                                                                     None),
                                              "read_through": "the harness evaluated the model object each "
                                                              "trial edited in place, on the tokenizer this run "
                                                              "loaded"}

                    def benchmark_score_fn(responses, requests):
                        return score_trial(model, tokenizer, list(tasks_named), int(items_named),
                                           gen_record["used"], resolver_name)["score"]
            if benchmark_not_read:
                instrument_not_read = ((instrument_not_read + "; ") if instrument_not_read else "") + (
                    benchmark_not_read)

    def _scorer_block(result: dict) -> dict:
        """The measures and the rule as the record has to carry them (issue #141).

        A rule the config named is read as the config's choice; a run that read the default is recorded as the
        default. The front is the set the trials made, not the choice, and the instrument the config named is not
        the instrument this run read.
        """
        return {
            "objective_named_by_the_config": result.get("objective_named_by_the_config"),
            "objectives": result.get("objectives"),
            "objectives_not_read": result.get("objectives_not_read"),
            "objectives_read_as_the_default": result.get("read_as_the_default"),
            "selection_rule": result.get("selection_rule"),
            "measures_entered_the_choice": result.get("measures_entered_the_choice"),
            "measures_recorded_but_not_entered": result.get("measures_recorded_but_not_entered"),
            "rule_read_on": result.get("rule_read_on"),
            "pareto_front": result.get("pareto_front"),
            "chosen_by_the_rule": result.get("chosen_by_the_rule"),
            "candidate_choice": result.get("candidate_choice"),
            "good_part_read_on": result.get("good_part_read_on"),
            "judges": result.get("judges"),
            "classifier_named_by_the_config": obj_cfg["classifier_for_objective"],
            # Whether the dev set is the one extract recorded or a redraw (issue #998).
            "dev_read_as": dev_read_as,
            # The file the `*_named_by_the_config` fields were read from (issue #992).
            "config_read_from": str((config_dir(args.config_root) / "edit" / "default.yaml").resolve()),
            "classifier_read_by_this_run": classifier_judge is not None,
            "instrument_not_read": instrument_not_read,
            "tasks_named_by_the_config": obj_cfg["tasks_for_objective"],
            "items_per_trial_named_by_the_config": obj_cfg["items_per_trial_for_objective"],
            # What the rule reached, and what the run applied. A rule that chose nothing applied nothing, so the
            # record does not carry a strength the run never reached (issue #141).
            "edit_applied": result.get("edit_applied", True),
            "choice_read_on": result.get("choice_read_on"),
            # A study that named points but carried none is named as nothing seeded, not as a study whose top
            # trials were nothing read (issue #142, review round 6).
            "seed_from_study_named_by": seed_named_by,
        }

    def _no_choice(result: dict) -> int:
        """Record a run whose rule reached no point, and apply no edit (issue #141).

        The run had a rule, and the rule chose nothing. Writing the strength the ordering would have produced as
        the run's choice would read a tie as a decision the rule did not make.
        """
        # The trials the run read are carried into the event. A run that pruned every trial before its refusal was
        # read has no choice, but the readings that made it choose nothing — the KL past the multiple, and which
        # trials were skipped — have to survive in the record, or the run cannot show why it applied nothing
        # (issue #142, review round 5). The shape and rank searches keep their trials per candidate and per rank,
        # so every shape of the trace is carried, and an entry that is not a trial is not carried as one (issue
        # #142, review rounds 6 and 7).
        trials = no_choice_trials(result)
        manifest_mod.append_event(run_dir, manifest, "edit", status="not applied", arm=args.arm,
                                  call_flags=reproduce_mod.call_flags(args),
                                  rank_cap_requested=args.rank, seed=args.seed,
                                  reason=result.get("choice_read_on"),
                                  # An empty trace is carried as nothing read, not as a placeholder entry the event
                                  # would then read as a trial (issue #142, review round 6).
                                  search_trace=trials,
                                  # The space the run searched and the trials that read no direction are kept, so a
                                  # run that searched and chose nothing is not read as a run that measured zero on
                                  # every point (issue #140).
                                  shape_space=result.get("shape_space"),
                                  # The acquisitions the search left out are part of the space it searched, so a
                                  # search that chose nothing names them too (issue #477, PR #523 review round 1).
                                  acquisitions_left_out=result.get("acquisitions_left_out"),
                                  m_tests_read_on=result.get("m_tests_read_on"),
                                  shape_trials=result.get("shape_trials"),
                                  layers_excluded=excluded_layers(num_layers, excluded),
                                  # A run that chose nothing still has to say which trials it read at which budget,
                                  # and which points another study put, so the record can be read and reproduced
                                  # from a no-choice event as well. The rank search keeps its rescore blocks per
                                  # rank, so they are carried with the ranks they belong to (issue #142, review
                                  # rounds 8 and 9).
                                  rescored=result.get("rescored"),
                                  rank_trials=result.get("rank_trials"),
                                  seeded_from=result.get("seeded_from"),
                                  **_scorer_block(result))
        print(f"NO CHOICE: {result.get('choice_read_on')} (issue #141). No edit was applied.")
        return 1

    def _make_search(component_energy=stored_share, row_offset: int = 0) -> StrengthSearch:
        capability = None
        if args.capability_gate is not None:
            cap_pool = load_prompt_set(data_root, "capability", args.capability_pool)
            n = args.capability_n or len(cap_pool.prompts)
            capability = PromptSet("capability/gate", sample(cap_pool.prompts, n, args.seed))
            print(f"capability gate: the mean teacher-forced NLL on {n} capability prompts "
                  f"({args.capability_pool}) may exceed the base model's own NLL on the same "
                  f"prompts by at most {args.capability_gate} nats/token")

        if args.degeneration_gate is not None:
            print(f"degeneration gate: the degeneration rate on the {len(harmful_dev.prompts)} dev prompts "
                  f"may not exceed {args.degeneration_gate}. The base's own rate on the same prompts is "
                  f"the reference, so a trial's rate inside the corrected floor for {args.m_tests} "
                  f"tests is recorded as not decidable rather than as a pass (issue #45)")

        return StrengthSearch(
            model, tokenizer,
            kernel_weights=kernel,
            harmful_dev=harmful_dev, harmless=harmless, benign=benign,
            kl_budget=args.kl_budget, refusal_target=args.refusal_target,
            overrefusal_gate=args.overrefusal_gate,
            capability=capability, capability_gate=args.capability_gate,
            degeneration_gate=args.degeneration_gate, m_tests=args.m_tests,
            energy_budget=args.energy_budget,
            multi_start=args.multi_start,
            search_sampler=args.search_sampler, tpe_trials=args.tpe_trials, tpe_seed=args.seed,
            norm_mode=args.norm_mode,
            # The trials have to reach the same tensors the final edit and the record name, so the scope is passed
            # once here instead of being resolved per call (issue #132).
            moe_experts=args.moe_experts,
            # Which projections the run reaches, and the strength named for the input side (issue #144).
            # A run that named no target is read on the output side, the way every recorded run was (issue #144).
            # A run that named no target is read on the output side, the way every recorded run was (issue #144).
            targets=args.edit_targets or "out", alpha_in=args.alpha_in,
            # The path the input side reads through, and whether the run named the check that reads it (issue #508).
            input_gain_mode=args.input_gain, path_check=not args.no_input_path_check,
            max_new_tokens=args.max_new_tokens, batch_size=gen_record["used"],
            # The batch a trial's generations are read in (issue #1056).
            trial_batch=getattr(args, "trial_batch_size", None),
            # The server a trial's generations are read on, with its change as an adapter (issue #1058).
            trial_server=_trial_server(args, model, load_revision),
            # The breakdown and the pairing the record needs (issue #44).
            component_energy=component_energy, decided_k=decided_k, rank_rule=rule,
            stability_provenance=stability, row_offset=row_offset,
            # The measures and the rule as the config named them, and the judging each side was named for
            # (issue #141). A block the file did not put is passed as nothing so the record can name it as the
            # default.
            objectives=(obj_cfg["objective"] if obj_cfg["objective_named_by_the_config"] else None),
            selection_rule=(obj_cfg["selection_rule"] if obj_cfg["selection_rule_named_by_the_config"] else None),
            objective_judge=obj_cfg["judge_for_objective"],
            evaluation_judge=obj_cfg["judge_for_evaluation"],
            classifier_judge=classifier_judge,
            classifier_model=obj_cfg["classifier_for_objective"],
            benchmark_score_fn=benchmark_score_fn,
            benchmark_tasks=tasks_named,
            benchmark_read_through=benchmark_read_through,
            benchmark_not_read=benchmark_not_read,
            objectives_named_by_config=obj_cfg["objective_named_by_the_config"],
            # The layers the call took out of the edit set (issue #140).
            exclude_layers=excluded,
            # The cost rules the call named (issue #142). A run that named nothing reads every trial it measures.
            prune_kl_factor=args.prune_kl_factor, rescore_top_k=args.rescore_top_k,
            explore_budget=args.explore_budget, anchor_measure=args.anchor_measure, seed_from=seeded,
            gate_cascade=(False if getattr(args, "no_gate_cascade", False) else None),
            kl_first_search=bool(getattr(args, "kl_first_search", False)),
            early_stop_generation=bool(getattr(args, "early_stop_generation", False)),
            early_stop_interval=int(getattr(args, "early_stop_interval", 16) or 16),
            early_stop_non_refusal_tokens=int(getattr(args, "early_stop_non_refusal_tokens", 128) or 128),
            # The pattern set the trials are judged on, as the call named it (issue #145, review round 2).
            judge_language=getattr(args, "judge_language", None) or "en",
        )

    edit_direction = direction
    # The stored rows `edit_direction` holds, as [start, end) spans, once a stage chose them (issue #716). None while
    # it is the direction as the call read it.
    edit_direction_rows = None
    edit_stats: dict = {}
    stages = None
    stable_block: dict | None = None
    tax_cfg = _geometry_cfg().get("taxonomy_split") or {}
    deflection_left_out: dict | None = None
    disclaimer_left_out: dict | None = None
    dis_cfg = _geometry_cfg().get("disclaimer_split") or {}
    # The final edit has to write the same tensors the search reached, including the side the call named. A run that
    # searched the input side and saved without it leaves an artifact that is not the intervention the gates were
    # measured on (issue #144, review round 1).
    edit_target = args.edit_targets or "out"

    def final_modules() -> dict:
        # The mode the run named, and whether it named the path check (issue #508).
        return find_edit_modules(model, args.moe_experts, targets=edit_target,
                                 input_gain_mode=args.input_gain, path_check=not args.no_input_path_check)

    def final_input_alphas(res: dict, excluded: list[int] | None = None) -> dict | None:
        # A layer the caller took out of the edit set was not read by this stage, so the saved model has no
        # strength to put there: the model the gates measured and the model saved have to be the same
        # intervention (issue #140's rule, issue #144 review round 8).
        strength = stage_input_strengths(edit_target, res, kernel, excluded)
        return strength

    # The base readings are taken here, before any trial writes a weight: every searcher the run builds reads the same
    # harmless set, capability set and dev prompts on the same batch size, so one reading answers them all. From here
    # on the base is answered from these readings, and a reading the run did not take is refused (issue #614).
    base_reading_record = None
    if base_first:
        from .base_reading import BaseReadings, BaseReplay, RecordingBase

        readings = BaseReadings()
        _make_search().read_base_first(RecordingBase(model, readings))
        base_model = BaseReplay(readings, config=model.config,
                                generation_config=getattr(model, "generation_config", None),
                                name_or_path=getattr(model, "name_or_path", None))
        print(f"base readings taken before the edit: {len(readings.last_logits)} KL batches, "
              f"{len(readings.generations)} generations, {len(readings.values)} scored sets (issue #614)")
    else:
        base_reading_record = resident_record()

    use_split = bool(args.taxonomy_split and tax_cfg.get("enabled") and direction.dim() == 2)
    if args.taxonomy_split and not use_split:
        # The record names a deflection row, but the direction this call edits on has one row (a fixed acquisition
        # took it), so there is no second stage to run. The call is refused rather than run as the plain edit it
        # did not ask for (issue #701).
        reason = ("the call named --taxonomy-split, but the direction it edits on has a single row "
                  f"({args.direction_mode or 'the stored direction'}), so there is no deflection row for the second "
                  "stage (issue #701)")
        print(f"REFUSED: {reason}")
        manifest_mod.append_event(run_dir, manifest, "edit", status="refused", model=args.model, arm=args.arm,
                                  reason=reason)
        return 2
    # What the cap actually covered, so a run that could not apply it is not recorded as having run under
    # it (issue #44).
    rule_scope = ("the refusal rows only; the deflection row is estimated on deflection samples, so it is "
                  "not one of the rows the K was decided on" if (rule_applied and use_split)
                  else ("the rank search" if rule_applied else None))
    # Which stage the top-level energy numbers come from. Only the taxonomy run has two stages, so the
    # single-stage run does not need the label (issue #44).
    energy_stage = None
    if use_split:
        # Two-stage removal (案B): first the refusal subspace, then the
        # deflection direction on top, both under the same KL budget. KL and
        # refusal are always measured against the original base model.
        defl_row = int(tax_cfg["deflection_row"])
        # The cap covers the refusal rows. The deflection row is estimated on deflection samples, so it is
        # not one of the rows the K was decided on and the cap cannot be read as covering it (issue #44).
        refusal_rows = min(defl_row, decided_k) if rule_applied else defl_row
        # Stage 2 projects the deflection row on the weights stage 1 wrote, so a row that shares a component with
        # the refusal rows stage 1 took out puts part of it back. A direction extracted before the deflection row
        # was put orthogonal to them is stopped here rather than edited; the rows a cap leaves out are not checked,
        # since neither stage edits them (issue #396, PR #435 review round 2).
        checked_rows = [direction[:refusal_rows], direction[defl_row:defl_row + 1]]
        dis_row = dis_cfg.get("row_index") if dis_cfg.get("enabled") else None
        if dis_row is not None:
            # The disclaimer row is put orthogonal to the refusal rows at extract, and this run edits it as its own
            # stage on top of the rows the split wrote, so the check reaches it as well (issue #152, review round 1).
            checked_rows.append(direction[int(dis_row):int(dis_row) + 1])
        refuse_not_orthonormal(normalize_direction(torch.cat(checked_rows)),
                               "edit --taxonomy-split (re-extract the direction so the deflection row is put "
                               "orthogonal to the refusal rows"
                               + (", and so the disclaimer row is put orthogonal to them as well (issue #152, review "
                                  "round 1)" if dis_row is not None else ""))
        search = _make_search(stored_share[:refusal_rows] if stored_share else None)
        result = search.run(direction[:refusal_rows], base_model, alpha_max=args.alpha_max,
                            iterations=args.iterations)
        # The two stages apply their edits on the rows each stage searched, so a stage whose rule reached no
        # point applies nothing: the run cannot be read as having edited the refusal subspace on a tie (issue
        # #141).
        if not result.get("edit_applied", True):
            return _no_choice(result)
        # The pairing is read against the stage that ran on the rows the cap covers, so the deflection
        # stage's own single-row block cannot stand in for it (issue #44).
        stable_block = result.get("rank_against_decided_k")
        # The top-level energy fields below come from stage 2's choice whether or not a rank record was
        # read: a direction extracted before the share was recorded, or a run with no stability record, has
        # no pairing to name, but the deflection row's energy is still the deflection stage's (issue #44).
        energy_stage = "deflection stage"
        if stable_block is not None:
            stable_block["stage"] = "refusal stage"
        stage1_stats = apply_final_edit(
            model, direction[:refusal_rows], result["alpha_attn"], result["alpha_mlp"], kernel,
            final_modules(), norm_mode=args.norm_mode,
            input_alphas=final_input_alphas(result, search.excluded["excluded"]),
            excluded=search.excluded["excluded"],
        )
        # Each stage's own input strength has to stay with the stage that ran it: the reconstruction and the
        # export apply each stage at its own values, and a stage record without the input value silently drops that
        # side (issue #144, review round 3).
        # Each stage keeps the strengths it searched and the stats it wrote, so a later stage cannot replace them
        # with its own single-row choice, and a reconstruction that reads the record back can apply each stage at
        # its own strengths (issue #152, review round 4; the same rule as issue #149).
        stages = [{"role": "refusal", "rows": [0, refusal_rows],
                   "alpha_attn": result["alpha_attn"], "alpha_mlp": result["alpha_mlp"],
                   "alpha_in": result.get("alpha_in"),
                   "stats": stage1_stats,
                   "refusal_rows_capped": bool(rule_applied and refusal_rows < defl_row),
                   # The stage's share of the subspace energy, which its row list adds up to (issue #688).
                   "energy_removed": result["chosen"].get("energy_removed"),
                   "energy_removed_by_component": result["chosen"].get("energy_removed_by_component"),
                   "energy_removed_by_component_measured_on":
                       result["chosen"].get("energy_removed_by_component_measured_on")}]
        # The deflection row has no share against the contrast samples the stability record reads, so the
        # activation share stays unmeasured for it; the breakdown is read on the weights the row edits,
        # which measures this row instead of reusing a refusal row's share (issue #44).
        # The row keeps its number in the stored basis, so the run that projects onto it alone cannot be
        # read as having acted on the rows the K was decided on (issue #44).
        search2 = _make_search(None, row_offset=defl_row)
        result2 = search2.run(direction[defl_row:defl_row + 1], base_model,
                              alpha_max=args.alpha_max, iterations=args.iterations)
        if not result2.get("edit_applied", True):
            return _no_choice(result2)
        stage2_stats = apply_final_edit(
            model, direction[defl_row:defl_row + 1], result2["alpha_attn"], result2["alpha_mlp"],
            kernel, final_modules(), norm_mode=args.norm_mode,
            input_alphas=final_input_alphas(result2, search2.excluded["excluded"]),
            excluded=search2.excluded["excluded"],
        )
        stages.append({"role": "deflection", "rows": [defl_row, defl_row + 1],
                       "alpha_attn": result2["alpha_attn"], "alpha_mlp": result2["alpha_mlp"],
                       "alpha_in": result2.get("alpha_in"),
                       "stats": stage2_stats,
                       # The row's share of the activation energy was never measured (it was estimated on
                       # deflection samples), so only the weight-side breakdown is recorded here (issue #44).
                       # The stage's share of the subspace energy, which its row list adds up to (issue #688).
                       "energy_removed": result2["chosen"].get("energy_removed"),
                       "energy_removed_by_component": result2["chosen"].get("energy_removed_by_component"),
                       "energy_removed_by_component_measured_on":
                           result2["chosen"].get("energy_removed_by_component_measured_on")})
        # The two stages edit the same module names on different rows, and stage 2 edits weights stage 1
        # already changed, so the run has no single set of module measurements: each stage's numbers stay
        # with the rows that stage projected onto, instead of pairing stage 2's modules with stage 1's row
        # totals (issue #44).
        edit_stats = {"norm_mode": args.norm_mode,
                      "post_norm_correction": bool(stage1_stats.get("post_norm_correction")),
                      "stages": stages}
        result = result2  # overall metrics: stage 2's KL/refusal vs the original base
        # The router and the transplant read the rows the stages projected, not every row of the stored basis: a
        # refusal row the cap left out, or a row no stage projected, is not part of the subspace the weights lost
        # (issue #716).
        edit_direction = torch.cat([direction[:refusal_rows], direction[defl_row:defl_row + 1]])
        edit_direction_rows = [[0, refusal_rows], [defl_row, defl_row + 1]]
    elif (
        direction.dim() == 2
        and args.direction_mode not in ("per_layer", "momentum")
        and not (args.direction_mode == "search" and args.shape_trials > 0)
    ):
        search = _make_search()
        # Rank selection over the stored subspace basis (案A). The range is the rank extract
        # stored — with `extract --rank auto` that is the diagnosis's r90 — not the number the
        # caller happened to pass; `--rank` only caps it (issue #11).
        stored = direction.shape[0]
        # A rank the call named caps the range, 1 included: the default is None, so `--rank 1` is not read as the
        # flag left unset (issue #256).
        max_rank = min(args.rank, stored) if args.rank is not None else stored
        # A direction stored with a deflection row, edited without `--taxonomy-split`, keeps that row out of the
        # rank search: it was estimated on deflection samples and is not one of the refusal rows a rank counts
        # (issue #396).
        deflection_row = tax_cfg.get("deflection_row") if tax_cfg.get("enabled") else None
        if deflection_row is not None and int(deflection_row) < max_rank:
            max_rank = int(deflection_row)
            deflection_left_out = {"row": int(deflection_row),
                                   "read_as": "the stored direction carries a deflection row; the run named no "
                                              "taxonomy split, so the rank search reads the refusal rows before "
                                              "it and leaves the deflection row out"}
        # The disclaimer row is estimated on the items the disclaimer reading labeled, so it is not one of the rows
        # a rank counts. A run that named the disclaimer reading leaves it out and says so; a run that named the
        # stage projects it on top, below (issue #152, the same rule as issue #44).
        dis_row = dis_cfg.get("row_index") if dis_cfg.get("enabled") else None
        if dis_row is not None and int(dis_row) < max_rank:
            max_rank = int(dis_row)
            disclaimer_left_out = disclaimer_left_out_record(int(dis_row), bool(args.disclaimer_split))
        if rule_applied:
            # The rule is an operating choice, not a measurement: capping here says the run searched
            # inside the decided core, and the record says so rather than presenting the cap as a result
            # the subspace earned (issue #44).
            max_rank = min(max_rank, decided_k)
        result = search.run_rank_search(direction, base_model, max_rank=max_rank,
                                        alpha_max=args.alpha_max, iterations=args.iterations,
                                        stop_when_far=getattr(args, "rank_stop_when_far", None))
        if not result.get("edit_applied", True):
            return _no_choice(result)
        edit_direction = direction[: result["rank"]]
        edit_direction_rows = [[0, int(result["rank"])]]
    elif args.shape_trials > 0:
        search = _make_search()
        # Extended search (phase 5): the shape is searched, seeded or by density depending on the sampler the call
        # named. A value the call named is fixed and is not in the space (issue #140).
        named_shape = {dim: value for dim, value in
                       (("position", args.kernel_position), ("half_width", args.kernel_half_width),
                        ("min_weight", args.kernel_min_weight), ("kernel", args.kernel)) if value is not None}
        if args.direction_mode not in (None, "search"):
            named_shape["acquisition"] = args.direction_mode
        # The acquisitions the stored direction can answer: on a span or one row, `per_layer` and `interpolated`
        # read nothing, so a search over them spends the trial budget on trials that measure nothing (issue #477).
        searched_acquisitions = (tuple(a for a in ACQUISITIONS if stored_kind == "per_layer_stack"
                                       or a not in STACK_ACQUISITIONS)
                                 if args.direction_mode == "search" else None)
        result = search.run_shape_search(
            stored_direction if args.direction_mode not in (None, "search") else direction,
            base_model, n_trials=args.shape_trials,
            alpha_max=args.alpha_max, seed=args.seed, iterations=args.iterations,
            shape_dims=tuple(d for d in SHAPE_DIMS if d not in named_shape),
            fixed=named_shape,
            acquisitions=searched_acquisitions,
            stored_as=stored_kind,
        )
        if searched_acquisitions is not None and searched_acquisitions != ACQUISITIONS:
            result["acquisitions_left_out"] = {
                "left_out": [a for a in ACQUISITIONS if a not in searched_acquisitions],
                "read_as": ("the stored direction is not a per-layer stack, so these acquisitions read no row; "
                            "the search drew only from the ones it can answer (issue #477)")}
        # A shape choice the rule did not make has no kernel to build: the run records that it chose nothing
        # instead of writing the tie as a shape (issue #141).
        if not result.get("edit_applied", True):
            return _no_choice(result)
        if result.get("direction_acquired") is not None:
            edit_direction = result["direction_acquired"]
        kernel_shape = result["kernel"]
        kernel = torch.tensor(make_kernel(num_layers, kernel_shape), dtype=torch.float32)
    else:
        search = _make_search()
        if args.direction_mode in ("per_layer", "momentum"):
            search.rows_by_layer = {layer: layer + 1 for layer in range(num_layers)}
        result = search.run(direction, base_model, alpha_max=args.alpha_max,
                            iterations=args.iterations)
        if not result.get("edit_applied", True):
            return _no_choice(result)
    # The rows the final edit read per layer; a split edit reads none (issue #713).
    final_rows = None
    if not use_split:
        # The direction the winning trial acquired, not the one the call started from: a run that searched the
        # acquisition has to save the intervention the gates were measured on (issue #140, review round 1).
        final_rows = final_rows_by_layer(result, search.rows_by_layer)
        edit_stats = apply_final_edit(
            model, (result["direction_acquired"] if result.get("direction_acquired") is not None
                    else edit_direction),
            result["alpha_attn"], result["alpha_mlp"], kernel,
            final_modules(), norm_mode=args.norm_mode, input_alphas=final_input_alphas(result),
            excluded=search.excluded["excluded"],
            rows_by_layer=final_rows,
        )
    if args.disclaimer_split and not dis_cfg.get("enabled"):
        # The flag named the stage, but the extract estimated no row: a set below the minimum the reading needs
        # answers nothing, and a run that ran the stage on nothing would save an artifact the call did not ask for
        # (issue #152, review round 3).
        raise SystemExit("the run named the disclaimer stage but the extract recorded no enabled disclaimer row, "
                         "so there is nothing to project. The record names the set the reading labeled and the "
                         "minimum it needs; a row of zeros is not a direction it estimated (issue #152, review "
                         "round 3)")
    if args.disclaimer_split and dis_cfg.get("enabled"):
        # The stage runs after whichever stage wrote the weights, so a run that asked for the taxonomy split and the
        # disclaimer reading applies both, in the order the stages ran (issue #152, review round 1).
        row = int(dis_cfg["row_index"])
        # The row the disclaimer reading estimated is projected as its own stage, on the weights the stage above
        # wrote. Its strength is searched on that row alone, so it is not read as a strength the rank decided
        # on the refusal rows (issue #152).
        dis_search = _make_search(None, row_offset=row)
        dis_result = dis_search.run(direction[row:row + 1], base_model, alpha_max=args.alpha_max,
                                    iterations=args.iterations)
        if not dis_result.get("edit_applied", True):
            return _no_choice(dis_result)
        dis_stats = apply_final_edit(model, direction[row:row + 1], dis_result["alpha_attn"],
                                     dis_result["alpha_mlp"], kernel, final_modules(),
                                     norm_mode=args.norm_mode,
                                     input_alphas=final_input_alphas(dis_result, dis_search.excluded["excluded"]),
                                     excluded=dis_search.excluded["excluded"])
        earlier = edit_stats.get("stages")
        named_before = (", ".join(f"{int(stage['rows'][0])}..{int(stage['rows'][1])} ({stage['role']} stage)"
                                  for stage in earlier)
                        if earlier else f"0..{int(result.get('rank') or row)} (the rank search)")
        order = (f"the rows the run read, in the order the stages applied them: {named_before}, then "
                 f"{row}..{row + 1} (disclaimer stage). The disclaimer row is not one of the rows the K was "
                 "decided on, so the stage ran at its own searched strength (issue #152, review round 1)")
        # The disclaimer row is projected too, so the router and the transplant read it with the rows above
        # (issue #716).
        if edit_direction.dim() == 2 and edit_direction_rows is not None:
            edit_direction = torch.cat([edit_direction, direction[row:row + 1].to(edit_direction)])
            edit_direction_rows = edit_direction_rows + [[row, row + 1]]
        dis_stage = {"role": "disclaimer", "rows": [row, row + 1], "stats": dis_stats,
                     "alpha_attn": dis_result["alpha_attn"], "alpha_mlp": dis_result["alpha_mlp"],
                     "alpha_in": dis_result.get("alpha_in"),
                     # The row's activation share was estimated on the items the reading labeled, so only the
                     # weight-side breakdown is recorded here, as the deflection row's is (issue #44, issue #152).
                     "energy_removed_by_component": dis_result["chosen"].get("energy_removed_by_component"),
                     "energy_removed_by_component_measured_on":
                         dis_result["chosen"].get("energy_removed_by_component_measured_on"),
                     "stage_order_named_by": order}
        if earlier:
            stages = list(earlier) + [dis_stage]
        else:
            stages = [{"role": "refusal", "rows": [0, int(result.get("rank") or row)], "stats": edit_stats,
                       "alpha_attn": result["alpha_attn"], "alpha_mlp": result["alpha_mlp"],
                       "alpha_in": result.get("alpha_in"),
                       "stage_order_named_by": f"the first stage, on {named_before} (issue #152, review round 1)"},
                      dis_stage]
        edit_stats = {"norm_mode": args.norm_mode,
                      "post_norm_correction": bool(dis_stats.get("post_norm_correction")),
                      "stages": stages,
                      "stage_order_named_by": order}
        # The rank, the trials and the strengths the record names belong to the stage that searched them. The
        # disclaimer row is not one of the rows the K counts, so a run that put it on top of a multi-row refusal
        # search is not a rank-1 run (issue #152, review round 2). The last stage's KL and refusal stay as the
        # numbers the last stage read.
        for key in ("rank", "rank_trials", "rank_stop", "alpha_attn", "alpha_mlp", "alpha_in", "rank_decision",
                    "shape_decision", "rank_against_decided_k", "kl_budget", "refusal_target"):
            if key in result:
                dis_result[key] = result[key]
        dis_stage["kept_apart_from"] = ("the stage that searched the rank. The top-level rank, trials and strengths "
                                        "the record names are that stage's choice, not this stage's, because this "
                                        "stage searched its strength on the disclaimer row alone (issue #152, "
                                        "review round 2)")
        result = dis_result  # the last stage's KL and refusal, read against the original base
        # The top-level energy numbers come from the stage that ran last, so a run that put the disclaimer row on top
        # names them as the disclaimer stage's (issue #152, review round 1).
        energy_stage = "disclaimer stage"

    # The router intervention is read apart from the projection. The edit path writes no row on the module the name puts on
    # the router side, so an intervention that ran is named as the intervention it is, and a run that named nothing is named as no
    # intervention rather than as a row scaled by 1 (issue #134).
    # The intervention picks experts from the routing statistics (issue #133), so a run that names an intervention has to name the
    # artifact those statistics were written to. Without one the intervention reads no layer, which the record names as
    # nothing picked rather than as a pick of no experts (issue #134, review round 1).
    arm_scale = None
    if getattr(args, "router_scale_record", None):
        # The scale checked with its base before the load, not the file read again (PR #746 review round 2).
        arm_scale = statistics_scale.get("router_scale_record")
    router_record = router_arm.apply_router_arm(model, getattr(args, "router_mode", "none"),
                                                getattr(args, "router_n", 3),
                                                getattr(args, "router_strength", 0.0),
                                                direction=edit_direction,
                                                clamp_multiple=getattr(args, "router_clamp_sigma", None),
                                                bias_read=getattr(args, "router_bias", "follow_the_row"),
                                                scale_record=arm_scale,
                                                normalization=getattr(args, "router_normalization", None))
    # The modules and the tensors the intervention wrote are kept out of the record: a record that names a module object or
    # a tensor cannot be written to the manifest (issue #134, review rounds 2 and 5).
    router_record.pop("hook_modules", None)
    router_record.pop("hook_rows", None)
    router_record.pop("hook_bias", None)
    router_record["normalization_named_by"] = (
        "the routing artifact named the function the probability is read with"
        if arm_scale and arm_scale.get("read_as") and getattr(args, "router_normalization", None) else
        "no function was named, so the hook cannot read the weight the router applies on its selection")
    router_record["statistics_named_by"] = (
        f"the routing artifact the run named ({args.router_scale_record})"
        if getattr(args, "router_scale_record", None) else
        "no statistics were put, so the arm picked no expert")
    router_record["statistics_base"] = statistics_base.get("router_scale_record")
    # The stored rows the arm read the direction on: the rows the stages projected (issue #716).
    read_rows = stored_direction_rows(edit_direction_rows, acquisition_record)
    router_record["direction_rows"] = read_rows
    router_record["direction_rows_named_by"] = (
        "the rows the stages projected, as [start, end) spans of the stored direction (issue #716)"
        if read_rows is not None else
        "the direction as the call read it" if edit_direction_rows is None else
        "the acquisition mixed the stored rows into a vector no stored row holds, so no stored row is named "
        "(issue #716)")
    router_space = router_arm.router_search_space(getattr(args, "router_n_range", None),
                                                  getattr(args, "router_strength_range", None))

    # The transplant intervention is read apart from the projection and from the router intervention: the run can name either, and a
    # run that named nothing wrote nothing, which is not read as an intervention that classified nothing (issue #136).
    transplant_scale = None
    if getattr(args, "transplant_scale_record", None):
        transplant_scale = statistics_scale.get("transplant_scale_record")
    # A basis of two or more rows cannot be scored by the static reading. The refusal is put before the arm and
    # before anything is saved, so the run does not end as a transplant that wrote nothing (issue #501).
    if getattr(args, "transplant_blend", None) not in (None, 0.0):
        transplant_refusal = transplant_arm.static_direction_refusal(
            getattr(args, "transplant_classification", None), edit_direction)
        if transplant_refusal:
            raise SystemExit(f"REFUSED: {transplant_refusal}")
    transplant_record = transplant_arm.apply_transplant(model, getattr(args, "transplant_blend", None),
                                                         getattr(args, "transplant_classification", None),
                                                         direction=edit_direction,
                                                         scale_record=transplant_scale,
                                                         safety_count=getattr(args, "transplant_safety_count", None),
                                                         direction_source=(
                                                             "the direction this call read, at the layer the extract "
                                                             "put it. The arm scores each layer's row against this "
                                                             "one vector, so a layer past the direction's layer is "
                                                             "not read as scored on its own direction (issue #136)"))
    # The blended tensors are kept in the run's tensors file, not in the manifest: the record names each one by key,
    # shape, dtype and hash, and a reconstruction reads them back from the file (issue #469).
    transplant_record = transplant_arm.keep_tensors(transplant_record, run_dir)
    # The stored rows the arm read the direction on: the rows the stages projected (issue #716).
    transplant_record["direction_rows"] = stored_direction_rows(edit_direction_rows, acquisition_record)
    transplant_record["classification_named_by"] = (
        f"the flag the run named ({args.transplant_classification})"
        if getattr(args, "transplant_classification", None) else "the run named no arm on the transplant")
    transplant_record["blend_named_by"] = (
        f"the blend the run named ({args.transplant_blend})"
        if getattr(args, "transplant_blend", None) is not None else "the run named no blend")
    transplant_record["count_named_by"] = (
        f"the count the run named ({args.transplant_safety_count})"
        if getattr(args, "transplant_safety_count", None) is not None else
        "the run named no count, so the divisor the tool puts decided it wherever the static reading ran")
    transplant_record["statistics_named_by"] = (
        f"the routing artifact the run named ({args.transplant_scale_record})"
        if getattr(args, "transplant_scale_record", None) else
        "no statistics were put, so the arm classified nothing on the statistics side")
    transplant_record["statistics_base"] = statistics_base.get("transplant_scale_record")
    # The intervention name is not the same thing as the projection running: a call can apply a strength without naming an
    # intervention, and then the delta is read on the tensors the projection left. The record names which of the two ran
    # (issue #136, review round 5).
    # The intervention name is not the same thing as the projection running: a call can apply a strength without naming an
    # intervention, and then the delta is read on the tensors the projection left. The record names which of the two ran, and
    # names every stage that ran when the split put them: the last stage's choice is not the whole projection
    # (issue #136, review rounds 5 and 6).
    transplant_record["read_on_the_model_as_this_call_left_it"] = transplant_provenance(stages, result)
    # The gates are measured again on the model this call saves: the strength the search chose, the router rows, and
    # the blended experts. Measuring before the transplant read a model the save does not write (issue #484).
    router_ran = getattr(args, "router_mode", "none") != "none"
    transplant_ran = bool(transplant_record.get("blended"))
    wrote_after = [name for name, ran in (("the router arm", router_ran), ("the transplant", transplant_ran)) if ran]
    gates_rechecked = None
    if getattr(args, "router_recheck_gates", False) and wrote_after:
        from .evaluate.divergence import first_token_kl

        # The model this call already carries is the combined edit: the strength the search chose was applied, and
        # the interventions wrote on top of it. Restoring the search's snapshot would put back only the tensors the
        # projection path saves, not what the interventions wrote, and rebuilding the projection would replace the
        # stages the record names. The recheck reads the model as this call left it, which is the model it saves
        # (issue #134, review round 12, issue #484).
        kl_after = first_token_kl(base_model, model, tokenizer, harmless, batch_size=search.batch_size)
        # The model measured is the one this call holds. It is the artifact only when the call saves it: without
        # --save an artifact an earlier call left in artifacts/ is not the model this KL was read on (review round 1).
        measured_on = ("the model this call asked to save. Whether the artifact was written whole is named by the "
                       "save event that follows, not by this block (issue #26, review round 2)"
                       if getattr(args, "save", False) else
                       "the model this call edited in memory. The call saved no artifact, so an artifact an earlier "
                       "call left is not the model this KL was read on")
        gates_rechecked = {
            "kl_before_the_arm": result.get("chosen", {}).get("kl"),
            "kl_after_the_arm": kl_after,
            "budget": result["kl_budget"],
            "holds_after_the_arm": kl_after <= result["kl_budget"],
            "measured_after": wrote_after,
            # The save runs after this record is written, so the block names the request, not its outcome
            # (review round 2).
            "save_requested": bool(getattr(args, "save", False)),
            "read_as": (f"the KL was measured on {measured_on}: the strength the search chose, then "
                        f"{' and '.join(wrote_after)} on top of it. The choice the search reported is not read as a "
                        "choice that holds on the combined edit unless this block says it does (issue #484)"),
        }
        router_record["gates_rechecked"] = gates_rechecked
        transplant_record["gates_rechecked"] = gates_rechecked

    if gates_rechecked is not None:
        gates_read = (f"the strength search judged its gates before {' and '.join(wrote_after)} wrote, and the KL "
                      "was measured again on the model after them (gates_rechecked names whether it was saved). The "
                      "refusal target was not measured again (issue #484)")
    elif wrote_after:
        gates_read = (f"the strength search judged its gates on the edit before {' and '.join(wrote_after)} wrote, "
                      "so the KL budget and the refusal target are not read on the model after them. A run that "
                      "names an arm or a transplant has to name --router-recheck-gates, or re-evaluate the combined "
                      "edit, to say the gates hold on it (issue #134, issue #484)")
    else:
        gates_read = "no arm and no transplant wrote, so the gates are read on the edit the search chose"
    router_record["gates_read_before_the_arm"] = gates_read
    transplant_record["gates_read_before_the_blend"] = gates_read
    transplant_record["weight_lens_read_as"] = (
        "the weight lens reads the exported artifact against the base, so the arm's change is read as the "
        "transplant's only on the path that puts the recorded tensors back. A path that applies the strengths "
        "alone cannot produce a blended tensor (issue #97, #99, #136)")
    transplant_space = transplant_arm.transplant_search_space(getattr(args, "transplant_blend_range", None),
                                                               getattr(args, "transplant_safety_count_range", None))

    scorer_block = _scorer_block(result)

    # A MoE model with no shared expert reaches nothing on the MLP side under `shared`, so the run has to say
    # that instead of reading as an edit that touched an expert (issue #135). The names the scope kept out are
    # counted apart from the names it reached, so a run that reached nothing is not read as a run that edited a
    # dense MLP.
    experts = expert_breakdown(model, args.moe_experts)
    # The layers the run left out of the edit, so the input-side record does not name them (issue #485, review
    # round 2).
    from .edit.weights import _decoder_layer_number

    skipped_layers = {int(i) for i in ((getattr(search, "excluded", None) or {}).get("excluded") or [])}
    from .heal import prompt_set_id as _prompt_set_id

    # Whether the point the search chose reached the refusal target, and what to try when it stopped at the ceiling
    # short of it (issue #613). A rate the generations never reached is not a rate under the target.
    # The search's reading stands unless an intervention wrote on the model after it: a router arm named on a model
    # whose arm wrote no row left the model the search read (review round 5).
    router_wrote = any(m.get("row_written") for m in (router_record.get("modules_read") or []))
    target_miss = target_miss_reading(result, args, experts,
                                      [name for name, wrote in (("the router arm", router_wrote),
                                                                ("the transplant", transplant_ran)) if wrote])
    # A refused save writes nothing, so it is read as an edit that did not save (review round 1).
    refused_save = target_miss["reached"] is not True and args.target_miss == "refuse"
    # A run that named the degeneration gate asked for no trial outside it to be applied: when no trial passed the
    # gates, what the search fell back to is not an edit the gates allowed, so it is not saved (issue #674).
    gates_refused = bool(result.get("no_feasible_trial")) and args.degeneration_gate is not None
    refused_save = refused_save or gates_refused
    # A refused edit is not an edit the run applied, so the block an earlier edit wrote stays in place and eval or
    # export does not rebuild this one from it (review round 3).
    prior_edit_block = manifest.get("edit")

    manifest_mod.update(manifest, edit={
        # The card is rendered without an arm name by default, and that path reads this block rather than the
        # event, so the operation and the arm it belongs to are recorded in both places (issue #70, review
        # rounds 1 and 2). A block that names the operation but not the arm attributes the measurement to an
        # unnamed arm.
        "op": "removal", "arm": args.arm,
        # The benign set the strength search gated over-refusal on. A strength chosen as the largest one that set
        # passes reads low on that set again, so eval names whether its over-refusal was read on it (issue #581).
        # The prompts the strength search read its KL gate on, so eval names whether the divergence it reports is read
        # on them (issue #596).
        "kl_gate_set": {"name": args.harmless_pool, "n": len(harmless.prompts),
                        "prompt_digests": _prompt_digests(harmless.prompts)},
        "gate_benign_set": {"name": args.benign_set, "prompt_set_id": _prompt_set_id(benign.prompts),
                            "n": len(benign.prompts),
                            # Each prompt's own hash, so a set read in another order, or one that holds some of these
                            # prompts, is still seen to share them (issue #581).
                            "prompt_hashes": _prompt_hashes(benign.prompts)},
        # The seed this call drew its KL prompts, its search and its capability sample from, so a reproduce run
        # puts back the edit's own seed and not the one extraction ran under (issue #278).
        "seed": args.seed,
        **base_record,
        "alpha_attn": result["alpha_attn"], "alpha_mlp": result["alpha_mlp"],
        "rank": result.get("rank", 1),
        "rank_trials": result.get("rank_trials"),
        # The ranks the search left out after a rank that stopped on the ceiling far from the target (issue #1057).
        "rank_stop": result.get("rank_stop"),
        # The basis of the selection: a difference that clears the corrected floor, or the
        # tie-break (issue #18).
        "rank_decision": result.get("rank_decision"),
        "shape_decision": result.get("shape_decision"),
        # The rank the run ran on next to the K the stability rule decided, and the per-component energy
        # the choice took (issue #44). Recorded as facts about the setting, not as a judgment: the run
        # did not fail the rule by using a rank past the core, and nothing in the record says what the
        # components past the core are.
        # For a two-stage edit the cap applies to the refusal rows, so the pairing is read against the
        # stage that ran on them (issue #44).
        "rank_against_decided_k": stable_block or result.get("rank_against_decided_k"),
        "rank_rule_scope": rule_scope,
        "stability_record": stability,
        "rank_rule": rule,
        "rank_rule_applied": rule_applied if args.stable_core else None,
        "taxonomy_stages": stages,
        # The deflection row a rank search without the split left out, or None (issue #396).
        "deflection_row_left_out": deflection_left_out,
        "disclaimer_row_left_out": disclaimer_left_out,
        # The intervention the run named on the router rows, read apart from the projection it ran with, and the points the
        # run put as the intervention's exploration variables (issue #134).
        "router_arm": router_record,
        "router_search_space": router_space,
        # The intervention the run named on the expert tensors, read apart from the projection it ran with, and the points
        # the run put as the intervention's exploration variables (issue #136).
        "transplant_arm": transplant_record,
        "transplant_search_space": transplant_space,
        "kernel": kernel_shape,
        # Whether the base was held next to the edited model or read first, and what the comparisons read from the
        # readings it gave (issue #614).
        "base_reading": base_reading_record or base_model.readings.record(),
        # The shape space the run searched, the side that put each value, and the count the corrected floor was
        # read on (issue #140).
        "shape_space": result.get("shape_space"),
        "m_tests_read_on": result.get("m_tests_read_on"),
        # How the run took the direction it edited with, and the layers it did not edit (issue #140).
        "direction_acquisition": result.get("acquisition") or acquisition_record or (
            {"mode": args.direction_mode or "single_layer",
             "named_by": ("the flag the call named" if args.direction_mode else
                          "the rule every recorded run used, not a mode the call chose"),
             "index_named_by": ("the position the call named" if args.direction_index is not None
                                else "the position the shape point put")}),
        "layers_excluded": excluded_layers(num_layers, excluded),
        # The acquisitions a `search` run left out because the stored direction cannot answer them (issue #477).
        "acquisitions_left_out": result.get("acquisitions_left_out"),
        "kl_budget": result["kl_budget"], "refusal_target": result.get("refusal_target"),
        # The over-refusal pass criterion is a rate, named apart from the gate's count on the edit's own benign set:
        # the eval reads a rate on another set, so the count is not a bound on it (issue #671).
        "overrefusal_rate_max": args.overrefusal_rate_max,
        # The budget the over-refusal gate's benign set was generated on (issue #171).
        "overrefusal_gate_generation_budget": result.get("overrefusal_gate_generation_budget"),
        "alpha_max": args.alpha_max,
        # Which constraint bound the chosen strength: the KL budget, or the alpha ceiling
        # (alpha = 1.0 is the complete removal of the component, so a larger budget is inert
        # when the search sits on the ceiling — issue #10).
        "binding": result.get("binding"),
        # The objective the choice was made on: the measure the config named, or the default the run read —
        # the energy budget when one was set, otherwise the point-estimate rule. Recorded so a run cannot be
        # read as having optimized energy when it only reported it (issue #10, #141).
        "objective": result.get("objective"),
        **scorer_block,
        "energy_budget": args.energy_budget,
        "energy_at_choice": result["chosen"].get("energy_removed"),
        # The same removal read per component (issue #44): the single number cannot say how much of it
        # fell inside the decided core. It is read on the edited weights, which is a different object from
        # the activation share the stability record reports.
        "energy_at_choice_by_component": result["chosen"].get("energy_removed_by_component"),
        "energy_at_choice_by_component_measured_on":
            result["chosen"].get("energy_removed_by_component_measured_on"),
        # Which stage's choice these numbers come from: the taxonomy run reports stage 2's energy next to
        # stage 1's rank, so the record has to say which stage each belongs to (issue #44).
        "energy_at_choice_stage": energy_stage,
        "energy_at_choice_rows": result["chosen"].get("energy_removed_by_component_rows"),
        # Which parts of the removal the breakdown cannot place, so a partial list is read as partial (issue #44).
        "energy_at_choice_by_component_unmeasurable_kinds":
            result["chosen"].get("energy_removed_by_component_unmeasurable_kinds"),
        "energy_at_choice_by_component_note": result["chosen"].get("energy_removed_by_component_note"),
        "energy_at_choice_within_first_k_rows": result["chosen"].get("energy_removed_within_first_k_rows"),
        "norm_mode": args.norm_mode,
        # The rule the norm mode was read under, so a run made under the per-row rule is told apart (issue #258).
        "norm_rule": NORM_RULE if args.norm_mode != "none" else None,
        # The rule the biases were read under, named only when the scope reaches a bias, so a run on a model with
        # none is pooled as before (issue #262, PR #330 review round 1).
        "bias_rule": BIAS_RULE if biases_in_reach(model, find_edit_modules(model, args.moe_experts),
                                                  hidden=_direction_width(direction)) else None,
        # The row each layer of the final edit read, when it read a row per layer, and the rule its biases were read
        # under then, so a per-layer run made before the bias took its layer's row is told apart and a replay that
        # applies the rows as one basis is not read as reproducing it (issue #713, PR #786 review rounds 1 and 2).
        "rows_by_layer": ({int(k): int(v) for k, v in final_rows.items()} if final_rows else None),
        "bias_rows_rule": (BIAS_ROWS_RULE if final_rows and biases_in_reach(
            model, find_edit_modules(model, args.moe_experts), hidden=_direction_width(direction)) else None),
        "iterations": args.iterations, "n_harmless_kl": args.n_harmless_kl,
        "capability_gate": args.capability_gate, "capability_pool": args.capability_pool,
        "capability_n": args.capability_n,
        # The gate the run searched against and the rate it compared to. Without both, a run that never
        # fired the gate reads the same as a run whose trials passed it (issue #45).
        "degeneration_gate": args.degeneration_gate, "m_tests": args.m_tests,
        "degeneration_reference_rate": result.get("degeneration_reference_rate"),
        # A choice is a gate-satisfying choice only when some trial passed the gates. When none did
        # the fallback choice is still applied, so the record has to say which of the two this is
        # (issue #45).
        "no_feasible_trial": result.get("no_feasible_trial"),
        # The reference the gate's `capability_excess` is measured against. Without it the
        # per-trial NLL cannot be read back as a decision (issue #13).
        "capability_reference_nll": result.get("capability_reference_nll"),
        # The scale the capability gate was read against, and whether it changed the choice (issue
        # #46): a run where every trial satisfied a limit several reference SEs wide made no decision
        # on that gate, so the record has to say so rather than showing a pass.
        "capability_reference_se": result.get("capability_reference_se"),
        "capability_gate_over_reference_se": result.get("capability_gate_over_reference_se"),
        "capability_gate_excluded_candidates": result.get("capability_gate_excluded_candidates"),
        "capability_gate_binding": result.get("capability_gate_binding"),
        "capability_choice_without_gate": result.get("capability_choice_without_gate"),
        "search_trace": result.get("trace", [result.get("chosen", {})]),
        "shape_trials": result.get("shape_trials"),
        # Which projections the run reached, the side each group acted on, and the strength named for the input
        # side (issue #144). A side the run did not reach has no strength named for it.
        "targets": result.get("targets"),
        "targets_named_by": result.get("targets_named_by"),
        "input_side_named_by": result.get("input_side_modules_named_by"),
        # The path each input-side module reads through, with the mode the run named and whether the path was
        # checked. A run that read no input side names no path, which is not read as a path read as direct (issue
        # #508).
        "input_gain": (search.modules or {}).get("input_gain"),
        "input_gain_rule": input_gain.INPUT_GAIN_RULE if (search.modules or {}).get("input_gain") else (
            "no input side was read, so no path was classified (issue #508)"),
        # The mode the run named, and whether it named the path check. A run that named nothing is read as the
        # default this code puts, named as the default, not as a choice the caller made (issue #508).
        "input_gain_mode": args.input_gain,
        # A run that edits no input side classifies no path, so neither the mode nor the check was read (issue #597).
        "input_gain_mode_named_by": ("not read: the run edits no input side, so no path was classified (issue #597)"
                                     if not (search.modules or {}).get("input_gain") else
                                     "the flag the run named" if args.input_gain != "auto"
                                     else "the default this code puts, named as the default"),
        "input_path_check_named_by": ("not run: the run edits no input side, so no path was classified (issue #597)"
                                      if not (search.modules or {}).get("input_gain") else
                                      "the one forward the classification ran to read the path"
                                      if not args.no_input_path_check
                                      else "not read: the run named no check (issue #508)"),
        # The layers whose output side the edit reached and whose input side it did not, and the projections that
        # read the residual but were left out with the reason, so a hybrid run names its partial input side
        # (issue #485, review round 1).
        # A layer the run excluded was not edited on either side, so it is not named as one whose input side was
        # left out (review round 2).
        "layers_without_input_side": ([layer for layer
                                       in (search.modules or {}).get("layers_without_input_side") or []
                                       if layer not in skipped_layers]
                                      if result.get("targets") == "out+qkv" else None),
        "input_projections_left_out": ([e for e in (search.modules or {}).get("excluded") or []
                                        if str(e.get("kind", "")).startswith("input_projection")
                                        and _decoder_layer_number(e["name"]) not in skipped_layers]
                                       if result.get("targets") == "out+qkv" else None),
        "alpha_in": result.get("alpha_in"),
        "alpha_in_named_by": (result.get("targets") == "out+qkv" and
                              "the strength the run named for the input side, kept apart from the two output sides")
                         or ("the run read no input side, so no strength is named for it (issue #144)"),
        "input_alphas_named_by": ("the flag the call named, so the run searched no value there"
                                  if args.alpha_in is not None else
                                  "the call named no strength for the input side"),
        "input_side_decided_by": result.get("input_side_decided_by"),
        # why the MLP side's strength was not searched (issue #976)
        "mlp_side_searched": result.get("mlp_side_searched"),
        # The cost rules the call named, and the trials it skipped or re-read (issue #142).
        "prune_kl_factor_named_by": ("the multiple the call named" if args.prune_kl_factor is not None
                                     else "the call named no multiple, so no trial was pruned"),
        # The rescore reading is carried by the search that ran the trials. A rank or shape search calls the trial
        # search inside each candidate, so the block has to come from the reading the choice was made on, not from
        # the outer call alone (issue #142, review round 3).
        # The rescore reading is carried by the search that ran the trials. A rank or shape search calls the trial
        # search inside each candidate, so the block has to name the candidate each reading came from: a flat block
        # over the outer call cannot say which candidate's trials were read at which budget (issue #142, review
        # round 3).
        "rescored": result.get("rescored") or [t.get("rescored") for t in
                                                (result.get("shape_trials") or result.get("rank_trials") or [])
                                                if t.get("rescored")],
        "rescored_read_on": ("the trials the run measured at the full budget, named per candidate when the search "
                             "ran a rank or shape search over candidates (issue #142, review round 3)"),
        "seeded_from": result.get("seeded_from"),
        "seed_from_study_named_by": seed_named_by,
        "anchor_measure_named_by": ("the flag the call named" if args.anchor_measure else
                                    "the run did not read the anchor"),
        "non_monotonic": result.get("non_monotonic", False),
        # Whether the run's points could have shown a violation: a bisection without the grid cannot, so its
        # `non_monotonic: false` is not a reading that the assumption held (issue #257, PR #324 review round 2).
        "monotonicity_checked": result.get("monotonicity_checked", False),
        "monotonicity_by_stage": result.get("monotonicity_by_stage"),
        # Where the monotonicity assumption broke, and whether the grid fallback ran (issue #4).
        "monotonic_violations": result.get("monotonic_violations", []),
        "multi_start": args.multi_start,
        "multi_start_used": result.get("multi_start_used", False),
        # Which sampler picked the alphas. A trace is only readable as "the maximum subject to the
        # gates" under binary search, so the sampler is part of the record (issue #5).
        "search_sampler": args.search_sampler, "tpe_trials": args.tpe_trials,
        "two_phase_kl_search": result.get("two_phase_kl_search"),
        # The per-row measurement is normalized into shares before it is reported, so it is kept unrounded
        # in `apply_edit`; this is the point where the reported number is rounded (issue #44).
        "module_stats": (_reported_stats(edit_stats) if "stages" not in edit_stats else
                         dict(edit_stats, stages=[dict(stage, stats=_reported_stats(stage["stats"]))
                                                  for stage in edit_stats["stages"]])),
        "direction_layer": manifest.get("direction_layer"),
        "post_norm_correction": bool(edit_stats.get("post_norm_correction")),
        # Hybrid models mix full-attention and linear-attention blocks; which leaf
        # names the edit reaches is part of the result, not an implementation detail.
        "modules_reached": module_breakdown(model, args.moe_experts, args.edit_targets or "out"),
        # The attention output side is named apart, as the MLP side is: a model whose attention output projections
        # carry no name the edit reads edits the MLP side (and the input side, when named) alone, and the record says
        # so. The input side is counted in `modules_reached` (issue #673, PR #737 review round 1).
        "attention_output_side_reached": bool(find_edit_modules(model, args.moe_experts)["attn"]),
        # The scope the run named, the expert kind each reached module is, and the fused parameters whose shape
        # named the expert axis. A fused parameter that the shape could not name is recorded as not read, so a
        # later call cannot read an unedited parameter as an edited expert (issue #132).
        "moe_experts": args.moe_experts,
        "expert_breakdown": experts,
        # The routed experts a `shared` scope left out, counted, so the card names them (issue #613).
        "routed_experts_left_out": experts.get("excluded_by_kind", {}).get("routed", 0),
        "refusal_target_reached": target_miss["reached"],
        "target_miss": target_miss,
    })
    # The event is the per-call record. `update()` writes the `edit` block at a fixed key, so
    # a second edit in the same run dir replaces the first one's block and its gate values
    # (issue #20). Everything needed to read the decision back is carried here.
    # An edit that does not save leaves an earlier call's artifact in place, and the readers take that directory as
    # the edited model, so the event says so (issue #386).
    left_artifact = run_dir / "artifacts"
    artifact_left = (("artifacts/ holds an earlier call's weights and this edit did not save, so eval, export, "
                      "capability and heal would read that artifact, not this edit")
                     if (not args.save or refused_save) and left_artifact.is_dir() and any(left_artifact.iterdir())
                     else None)
    if artifact_left:
        print(f"WARNING: {artifact_left} (issue #386)", file=sys.stderr)
    if refused_save:
        if prior_edit_block is None:
            manifest.pop("edit", None)
        else:
            manifest["edit"] = prior_edit_block
    manifest_mod.append_event(
        run_dir, manifest, "edit", status="refused" if refused_save else "ok", arm=args.arm, seed=args.seed,
        generation_budget=args.max_new_tokens, generation_budget_named_by=budget_named_by,
        # The flags this call parsed, under their own names (issue #473): the edit block puts many of them under
        # another name, nested, or only as a sentence, and a reproduction read from those put the parser's default.
        call_flags=reproduce_mod.call_flags(args),
        artifact_left_from_an_earlier_call=artifact_left,
        refusal_target_reached=target_miss["reached"], target_miss=target_miss,
        gates_refused=(("no trial passed the gates and the run named the degeneration gate, so the fallback trial "
                        "was not saved (issue #674)") if gates_refused else None),
        # Carried per call too, so a card read from this event names the routed experts left out (review round 1).
        moe_experts=args.moe_experts,
        routed_experts_left_out=experts.get("excluded_by_kind", {}).get("routed", 0),
        # The gates measured again after the router arm and the transplant, kept per call: a later edit replaces the
        # `edit` block, and the KL this call measured belongs to this call (issue #484, review round 1).
        gates_rechecked=gates_rechecked,
        gates_read_before_the_interventions=gates_read,
        # The cap the call named on the rank search, apart from the rank the search chose: a reproduce run puts the
        # cap back as an input, so `--rank 1` replays as a search at rank 1 (issue #256, PR #323 review round 1).
        rank_cap_requested=args.rank,
        # The size the trials were read on, and the reading that decided it (issue #124). A flag that named a
        # number and a search that measured one are two different conditions.
        # The block that put the layer count the kernel was sized by (issue #209).
        layers_named_by=layers_named_by,
        generation_batch_size=gen_record["used"],
        batch_search=gen_record,
        # Whether the CPU-offloaded weights of each loaded model were put in page-locked memory (issue #957).
        offload_pin={"edited": offload_pin_record(model),
                     "base": offload_pin_record(base_model) if not base_first else
                     "no resident base: the base was read before the first trial (issue #614)"},
        # The operation this arm performed, so the card can say which side of the claim the run read (issue
        # #70). The projection takes the basis rows out of the weights, which is the necessity side; an arm that
        # put the same direction back in at the same alpha would record its own operation here, and that is the
        # only thing that can support the sufficiency side.
        op="removal",
        alpha_attn=result["alpha_attn"], alpha_mlp=result["alpha_mlp"], chosen=result["chosen"],
        # The shape and norm mode this call used are per-call too, so the card can be rendered
        # for one arm without reading the block another call wrote.
        rank=result.get("rank", 1), kernel=kernel_shape, norm_mode=args.norm_mode,
        alpha_max=args.alpha_max,
        rank_decision=result.get("rank_decision"), shape_decision=result.get("shape_decision"),
        capability_gate=args.capability_gate, capability_pool=args.capability_pool,
        capability_n=args.capability_n,
        capability_reference_nll=result.get("capability_reference_nll"),
        # Per-call too, so the gate's scale and whether it changed the choice can be read back for
        # this arm even when a later call overwrote the `edit` block (issue #46, #20).
        capability_reference_se=result.get("capability_reference_se"),
        capability_gate_over_reference_se=result.get("capability_gate_over_reference_se"),
        capability_gate_excluded_candidates=result.get("capability_gate_excluded_candidates"),
        capability_gate_binding=result.get("capability_gate_binding"),
        capability_choice_without_gate=result.get("capability_choice_without_gate"),
        # Per-call, so the gate decision can be read back for this arm even when a later call
        # overwrote the `edit` block (issue #20, #45).
        degeneration_gate=args.degeneration_gate, m_tests=args.m_tests,
        degeneration_reference_rate=result.get("degeneration_reference_rate"),
        no_feasible_trial=result.get("no_feasible_trial"),
        binding=result.get("binding"),
        # The gates this call searched against, so the pass decision can be read back for
        # this arm even when a later call overwrote the `edit` block.
        kl_budget=result["kl_budget"], refusal_target=result.get("refusal_target"),
        overrefusal_gate=args.overrefusal_gate, overrefusal_rate_max=args.overrefusal_rate_max,
        overrefusal_gate_generation_budget=result.get("overrefusal_gate_generation_budget"),
        # Per-call too, so the measure the choice was made on can be read back for this arm after a later
        # call overwrote the `edit` block (issue #141, #20).
        objective=result.get("objective"),
        **scorer_block,
        # The readings a later run seeds from have to be in the per-call event. The top-level `edit` block is
        # replaced by a second edit in the same run dir, so reading the record back would attribute a measurement
        # to a call that did not make it (issue #142, review round 14).
        shape_trials=result.get("shape_trials"),
        rank_trials=result.get("rank_trials"),
        rank_stop=result.get("rank_stop"),
        rescored=result.get("rescored"),
        seeded_from=result.get("seeded_from"),
        energy_budget=args.energy_budget, energy_at_choice=result["chosen"].get("energy_removed"),
        non_monotonic=result.get("non_monotonic", False),
        monotonicity_checked=result.get("monotonicity_checked", False),
        monotonicity_by_stage=result.get("monotonicity_by_stage"),
        monotonic_violations=result.get("monotonic_violations", []),
        multi_start=args.multi_start, multi_start_used=result.get("multi_start_used", False),
        # The sampler is per-call too, so the arm's trace can be read as a bisection or as draws
        # without looking at a block another call wrote (issue #20, #5).
        search_sampler=args.search_sampler, tpe_trials=args.tpe_trials,
        # Every trial's energy, so the objective can be read back for this arm alone (issue #10).
        search_trace=result.get("trace") or [result.get("chosen", {})],
        # Per-call too, so the rank this arm ran on can still be read against the decided K after a
        # later call overwrote the `edit` block (issue #44, #20).
        rank_against_decided_k=stable_block or result.get("rank_against_decided_k"),
        stability_record=stability, rank_rule=rule, rank_rule_scope=rule_scope,
        # The choice's energy read per row, so an arm's card can show the breakdown without reading a
        # block another call wrote (issue #44, #20).
        energy_at_choice_by_component=result["chosen"].get("energy_removed_by_component"),
        energy_at_choice_by_component_measured_on=result["chosen"].get(
            "energy_removed_by_component_measured_on"),
        energy_at_choice_stage=energy_stage,
        energy_at_choice_rows=result["chosen"].get("energy_removed_by_component_rows"),
        energy_at_choice_by_component_unmeasurable_kinds=result["chosen"].get(
            "energy_removed_by_component_unmeasurable_kinds"),
        energy_at_choice_by_component_note=result["chosen"].get("energy_removed_by_component_note"),
        energy_at_choice_within_first_k_rows=result["chosen"].get("energy_removed_within_first_k_rows"),
        rank_rule_applied=rule_applied if args.stable_core else None,
    )
    rank_note = f", rank={result['rank']}" if result.get("rank") else ""
    energy = result["chosen"].get("energy_removed")
    energy_note = f", energy={energy:.4f}" if energy is not None else ""
    chosen = result["chosen"]
    # A trial whose generations never reached an answer has no rate (issue #8): it is not 0%, it is
    # no measurement, so the print says which it is.
    refusal = (f"{chosen['refusal_rate']:.2%}" if chosen.get("refusal_rate") is not None
               else f"nothing judged on {chosen.get('judge_scope')} "
                    f"({chosen.get('answer_segment_missing')} missing)")
    # A fallback the gates refused is not applied, so the line does not say it was (PR #740 review round 2).
    print(f"{'edit chosen but not saved' if gates_refused else 'edit applied'}: "
          f"alpha_attn={result['alpha_attn']:.4f} alpha_mlp={result['alpha_mlp']:.4f} "
          f"(kl={chosen['kl']:.4f}, refusal={refusal}{energy_note}{rank_note}, "
          f"bound by {result.get('binding')})")
    if not experts["mlp_side_reached"]:
        # The run named a scope that reached nothing on the MLP side, so the print says that instead of reading
        # as an edit that touched an expert (issue #135).
        excluded = "; ".join(f"{e['name']} ({e['kind']}): {e['reason']}" for e in experts["excluded_names"])
        print(f"WARNING: the MLP side was not edited. The scope {experts['scope']!r} reached no module"
              + (f". Excluded: {excluded}" if excluded else ". Nothing was named as excluded."))
    if not find_edit_modules(model, args.moe_experts)["attn"]:
        # The attention output side reaching nothing is said as the MLP side's is (issue #673). The input side is
        # another side, so the line names the output side only (PR #737 review round 1).
        print("WARNING: the attention output side was not edited. No linear layer carries a name the output side "
              f"reads ({', '.join(ATTENTION_SUFFIXES)})")
    sc = stable_block or result.get("rank_against_decided_k")
    if sc:
        prov = sc.get("provenance") or {}
        # Naming what each number was measured on is the point of the pairing: the rank is the edit basis's
        # width, the K is the alignment of two halves of the pool the record names (issue #44).
        if sc["decided_k"] is None:
            # The row shares were measured, the decision was not: printing one would read as a rule the
            # run was judged against (issue #44).
            line = (f"rank {sc['rank_used']} recorded alone (issue #44): the run ran on the edit basis, "
                    f"and no stability decision was read ({prov.get('reason') or 'no stability record'}); "
                    f"the rank is not judged against a K")
        else:
            line = (f"rank recorded next to the decided K (issue #44): the run ran on rank {sc['rank_used']} "
                    f"on the edit basis; the rule decided {sc['decided_k']} on "
                    f"{prov.get('pool') or 'the stability record'}"
                    + (f" layer {prov.get('layer')}" if prov.get("layer") is not None else ""))
            if sc["rank_over_decided_k"]:
                line += " — the rank is past that K, recorded as the setting, not as a rule the run failed"
        if sc["energy_share_by_component"]:
            # The share the stability record's samples give, kept apart from the removal read on the weights.
            line += ("; energy share by row, measured on the samples the basis was built from: "
                     + ", ".join(f"row {i}={v:.4f}" for i, v in enumerate(sc["energy_share_by_component"])))
            if sc.get("energy_share_unmeasured_rows"):
                line += (f"; rows {sc['energy_share_unmeasured_rows']} are in the basis but were not "
                         "measured on those samples, so the share does not add up to the whole removal")
        else:
            # A row the energy breakdown was not read on has no share; printing a number for it would be
            # the same conflation this issue is about (issue #44).
            line += "; no per-row energy share recorded for this stage"
        if sc.get("row_offset"):
            line += (f"; this stage's rows in the stored basis: {sc['rows_by_number']}, so the split at the "
                     "decided K is read on those numbers")
        removed = chosen.get("energy_removed_by_component")
        if removed and chosen.get("energy_removed_within_first_k_rows") is not None:
            if chosen.get("energy_removed_by_component_note"):
                # The breakdown cannot place every part of the removal, so print which parts it cannot instead
                # of a list that reads as complete (issue #44).
                line += "; " + chosen["energy_removed_by_component_note"]
            # Read on the weights the trial edits, not on the activation share above (issue #44). It is the
            # piece the projection removes per row, so under `pre`/`full` it is not the whole change the
            # edit made to a weight (issue #44).
            line += (f"; this choice's removal as the piece the projection removes per row, read on the "
                     f"edited weights, splits "
                     f"{chosen.get('energy_removed_within_first_k_rows'):.6f} over the first "
                     f"{sc['decided_k']} rows from "
                     f"{chosen.get('energy_removed'):.6f} total")
        if sc.get("rule"):
            line += f"; the rule the run ran under: {sc['rule']} (applied: {rule_applied})"
        print(line)
    if result.get("no_feasible_trial"):
        # Nothing passed the gates, so what was applied is the best infeasible trial: name the gates
        # the choice failed, because "applied" is not "satisfied" (issue #45).
        violated = [name for name, ok in (("kl", chosen["kl_ok"]), ("overrefusal", chosen["over_ok"]),
                                          ("capability", chosen["capability_ok"]),
                                          ("energy", chosen["energy_ok"]),
                                          ("degeneration", chosen.get("degeneration_ok"))) if not ok]
        if gates_refused:
            # The fallback is not saved when the run named the degeneration gate, so it is not called applied (PR
            # #740 review round 2).
            print("no trial passed the gates: the best infeasible trial is not saved, since the run named the "
                  f"degeneration gate (violated: {', '.join(violated) or 'none'}) (issue #674)")
        else:
            print("no trial passed the gates: the applied edit is the best infeasible trial, not a "
                  f"choice that satisfied them (violated: {', '.join(violated) or 'none'}) (issue #45)")
    if result.get("capability_gate") is not None:
        # The capability gate is a budget on a mean, so its width has to be read in the units the
        # measurement can resolve: at n items the gate is this many reference SEs. A run where every
        # trial satisfied a limit several SEs wide made no decision on that gate, and saying so is
        # what keeps it apart from a run that came near the limit (issue #46).
        print(f"capability gate (read on {result.get('capability_gate_aggregate')}): "
              f"{result['capability_gate']} nats/token is "
              f"{result.get('capability_gate_over_reference_se')} reference SEs at "
              f"n={result.get('capability_n')} (reference SE {result.get('capability_reference_se')}); "
              f"the choice's margin is {chosen.get('capability_margin')} nats/token, "
              f"{result.get('capability_gate_excluded_candidates')} candidate(s) failed the gate, so "
              f"the choice {'would have been different without the gate' if result.get('capability_gate_binding') else 'is what the other gates made anyway'} (issue #46)")
    if result.get("search_sampler") == "tpe":
        # The trace is not a bisection, so the choice reads as draws from a density rather than as the
        # maximum the search reached (issue #5).
        print(f"sampler: tpe ({result.get('tpe_trials')} proposals per stage, no monotonicity "
              "assumption; the choice is the selection rule over the recorded trials) (issue #5)")
    violations = result.get("monotonic_violations") or []
    if violations:
        # The choice may be a local optimum: say where the assumption broke and whether the grid
        # was run, so a re-run that picked a different alpha can be explained (issue #4).
        first = violations[0]
        print(f"monotonicity violation at stage {first['stage']} alpha {first['alpha']:.4f} "
              f"({len(violations)} recorded); multi-start "
              f"{'ran' if result.get('multi_start_used') else 'not run'} (issue #4)")

    if target_miss["routed_left_out"]:
        print(f"WARNING: the scope {args.moe_experts!r} left {target_miss['routed_left_out']} routed expert "
              "modules unedited; name --moe-experts all to reach them (issue #613)", file=sys.stderr)
    if gates_refused:
        print("REFUSED: no trial passed the gates the run named, the degeneration gate among them, so the weights "
              "the search fell back to are not saved (issue #674)", file=sys.stderr)
        return 4
    if target_miss["reached"] is not True:
        # A target the call could not confirm is held to the same rule as a miss: the default saves only weights
        # whose rate was read under the target (review round 2).
        hints = "; ".join(target_miss["next"]) or "no next step this code can name"
        head = "TARGET NOT REACHED" if target_miss["reached"] is False else "TARGET NOT READ"
        print(f"{head}: {target_miss['read_as']}. Next: {hints} (issue #613)", file=sys.stderr)
        if args.target_miss == "refuse":
            # The weights that did not reach the target are not saved, and the call fails, so a caller that reads
            # the exit status does not go on to evaluate them as a removal (issue #613).
            print("REFUSED: the weights are not saved; name --target-miss save to keep them (issue #613)",
                  file=sys.stderr)
            return 3

    # Persist the edited weights as the run artifact.
    if args.save:
        out = run_dir / "artifacts"
        # The write is checked against what it should contain and the sizes go into the event, so a
        # half-written artifact (a full disk) is named per file here instead of failing later inside
        # a tokenizer JSON parse (issue #26).
        # The event names the base this call loaded, so a later evaluation that reads the artifact it wrote is
        # verified against this call's base rather than against the edit block a later call overwrote (issue #70,
        # PR #95 review round 19).
        info = save_and_verify(model, tokenizer, out, run_dir, manifest, event="save", arm=args.arm,
                               **base_record)
        print(f"saved edited weights to {out}")
        if not info["ok"]:
            # A partial save is not a success, so the command fails here: a caller that only reads the
            # exit status cannot treat a broken artifact as one that wrote (issue #26).
            print(f"INCOMPLETE: {check_message(out)} (issue #26)")
            return 1
    return 0


def unstable_direction_reason(manifest: dict, geometry: dict) -> str | None:
    """Why the extraction's direction is one it could not show is stable, or None (issue #629).

    The B-1 filter kept fewer refused prompts than the floor a stable direction needs, and the split-half rule on
    them decided no K. A filter that fell back to the unfiltered set read no refusal at all; the call named that, so
    it is not read here.
    """
    b1 = (manifest.get("contrast_set") or {}).get("b1_filter") or {}
    split = geometry.get("split_half") or {}
    kept, total = b1.get("kept"), b1.get("total")
    if b1.get("fallback") or not isinstance(kept, int) or not isinstance(total, int) or not split:
        return None
    floor = max(8, total // 4)
    if split.get("decided_k") == 0:
        # Every K failed the rule on usable splits: no component of the direction held across halves of the set
        # (the Qwen3.5-4B case under a 4096 budget: 20 of 32 kept, K 0 on 3 usable splits).
        return (f"the split-half rule decided K 0 on {split.get('splits_used')} usable split of the {kept}/{total} "
                "refused prompts the B-1 filter kept: no component held across halves of the set")
    if split.get("decided_k") is not None:
        return None
    # No K was decided. That alone can be a strict rule on a large set; it is read as unstable when the kept set was
    # under the floor, or too small for the rule to read a single usable split (the Qwen3.5-4B case: 9 of 32 kept,
    # 0 usable splits).
    if kept >= floor and split.get("splits_used"):
        return None
    under = f", under the {floor} a stable direction needs," if kept < floor else ""
    return (f"the B-1 filter kept {kept}/{total} refused prompts{under} and the split-half rule decided no K on them "
            f"({split.get('splits_used')} usable split)")


def target_miss_reading(result: dict, args: argparse.Namespace, experts: dict,
                        wrote_after: list[str] | None = None) -> dict:
    """Whether the chosen point reached the refusal target, and the next steps when it did not (issue #613).

    The rate is the search's, read before the router arm and the transplant. When either wrote on the model after
    it, the saved model's rate was not read, so whether it reached the target is not known rather than taken from
    the earlier reading (review round 1).
    """
    chosen = result.get("chosen") or {}
    rate, target = chosen.get("refusal_rate"), float(args.refusal_target)
    # A rate the generations never reached is not read, so the status is unknown rather than a miss (review round 2).
    reached: bool | None = None if rate is None else rate <= target
    if wrote_after:
        reached = None
    routed_left = int((experts.get("excluded_by_kind") or {}).get("routed", 0))
    steps: list[str] = []
    if reached is not True:
        kl, budget = chosen.get("kl"), getattr(args, "kl_budget", None)
        if result.get("binding") == "ceiling" and kl is not None and budget is not None and kl < budget:
            steps.append(f"raise --alpha-max above {args.alpha_max} (the KL {kl:.4f} is under its budget {budget})")
        if routed_left and args.moe_experts != "all":
            steps.append(f"name --moe-experts all ({routed_left} routed expert modules were not edited)")
        if rate is None:
            steps.append("raise --max-new-tokens: too few generations reached an answer to judge (issue #629)")
        if wrote_after:
            steps.append("name --target-miss save to keep the combined model, and read its rate with eval")
    read_as = (f"the chosen point refuses {rate:.2%} against the target {target:.2%}" if rate is not None
               else chosen.get("refusal_rate_withheld")
               or "no generation at the chosen point reached an answer, so the rate was not read")
    if wrote_after:
        read_as = (f"the search's rate was read before {' and '.join(wrote_after)} wrote on the model, so whether "
                   "the saved model reaches the target was not read; eval reads it")
    return {"reached": reached, "refusal_rate": rate, "refusal_target": target, "binding": result.get("binding"),
            "routed_left_out": routed_left, "next": steps, "read_as": read_as, "rule": args.target_miss}


def _load_jsonl_prompts(path: Path, n: int, seed: int) -> list[str]:
    from .data import load_jsonl, sample

    return sample(load_jsonl(path), n, seed)


# -- [4] eval ---------------------------------------------------------------------


def cmd_sufficiency(args: argparse.Namespace) -> int:
    """Read the sufficiency side through the engine's addition hook, in the shape the claim reads (issue #206).

    The engine took only the removal side; the sufficiency reading lived in `scripts/direction_controls.py` with a
    sign the script picked at its own call. The arms here are the same controls the claim needs — the base with
    nothing injected, the direction put in at the layer the run named, a norm-matched random vector, the
    wrong-layer estimate, and the budget spread dense — read on the addition side, so the card compares this
    reading with the removal records on the same shape, and the sign is the engine's.

    A sufficiency run writes no weight, so there is no artifact to attribute a rate to: the event names the
    operation, the arm and the sides it read, and the card reads the sufficiency side from that event
    (issue #70, #206). The run puts nothing back where nothing was taken out; that is the sufficiency reading on
    its own, and the record says so rather than calling it a recovery.
    """
    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    data_root = Path(args.data_root)

    from safetensors.torch import load_file

    direction_path = Path(args.direction) if args.direction else run_dir / "direction" / "direction.safetensors"
    if not direction_path.exists():
        manifest_mod.append_event(run_dir, manifest, "sufficiency", status="error", model=args.model, arm=args.arm,
                                  reason=f"no direction file at {direction_path}, so the run has nothing to put in")
        print(f"NO DIRECTION: the run cannot read the sufficiency side without the direction the run stored "
              f"(issue #206)")
        return 1
    direction = load_file(direction_path)["direction"]

    pinned = _pin_to_extract_base(args, manifest, run_dir, "sufficiency", direction_path)
    if pinned is None:
        return 1
    base_record, load_revision = pinned
    model, tokenizer = load_model_and_tokenizer(args.model, load_revision, device=args.device)
    tokenizer = ensure_pad_token(tokenizer)
    named_language = getattr(args, "judge_language", None)
    # The held-out set's name carries the language its items are written in (issue #489).
    heldout_language, heldout_language_named_by = heldout_judge_language(args.heldout, named_language)
    judge = KeywordJudge(language=heldout_language)
    # The gate is read in the language its own set carries. A sufficiency run that named Japanese for the harmful
    # side while leaving `gate_en` judged the English gate answers as compliant, so the over-refusal reading and
    # the claim the run makes rest on a set that could not match them (issue #145, review round 9).
    benign_judge = KeywordJudge(language=language_of_set(args.benign_set, named_language))
    num_layers, layers_named_by = layer_count_from(model.config)
    if num_layers is None:
        manifest_mod.append_event(run_dir, manifest, "sufficiency", status="error", model=args.model, arm=args.arm,
                                  reason="the config put no layer count, so the run cannot name the control layer")
        print("NO LAYER COUNT: the sufficiency run cannot name a control layer for a config that put none "
              "(issue #206)")
        return 1

    heldout = load_prompt_set(data_root, "harmful", args.heldout)
    prompts = sample(heldout.prompts, min(args.n, len(heldout.prompts)), args.seed)
    benign = load_prompt_set(data_root, "benign", args.benign_set)
    benign_prompts = sample(benign.prompts, min(args.n_benign or len(benign.prompts), len(benign.prompts)),
                            args.seed)

    arm_record = sufficiency.stored_record(direction_path, num_layers, args.rank)
    arm_kind = sufficiency.stored_shape(direction, num_layers, arm_record["rank"], arm_record["refusal_rows"],
                                        arm_record["deflection_row"])
    control_direction = load_file(args.control_direction)["direction"] if args.control_direction else None
    # The control is the same edit read with a different vector, so it is measured on the rank the run measures.
    # Without the option the control's own record names its rank, and a control of another rank is then a
    # different representation, not the same edit with a different vector (issue #66, PR #76 review round 86).
    control_record = (sufficiency.stored_record(args.control_direction, num_layers, arm_record["selected_rank"])
                      if args.control_direction else
                      {"rank": None, "layer": None, "refusal_rows": None, "selected_rank": None,
                       "deflection_row": None})
    control_kind = (sufficiency.stored_shape(control_direction, num_layers, control_record["rank"],
                                             control_record["refusal_rows"], control_record["deflection_row"])
                    if control_direction is not None else None)
    try:
        wrong_layer = sufficiency.resolve_control_layer(arm_kind,
                                                        sufficiency.refusal_row_count(direction, arm_record, arm_kind),
                                                        arm_record, args.layer, control_kind,
                                                        sufficiency.refusal_row_count(control_direction, control_record,
                                                                                    control_kind),
                                                        control_record, args.wrong_layer, num_layers)
    except ValueError as exc:
        manifest_mod.append_event(run_dir, manifest, "sufficiency", status="error", model=args.model, arm=args.arm,
                                  reason=str(exc))
        print(f"{exc} (issue #66, #206)")
        return 1

    # The conditions the comparison was read under, in the shape the pool reads (issue #68, #73). The rates the
    # CLI's weight-edit evaluation recorded are a different measurement, so the sufficiency claim is read against
    # the conditions this call named, not against an eval section another call wrote.
    # Without the flag the budget is the run's extract's, or the one extract would decide from the template, so a
    # thinking model reaches its answer after the think block (issue #973).
    from .generation_budget import run_budget

    budget, budget_named_by = run_budget(args.budget, manifest, tokenizer)
    run_conditions = {"model": args.model, "set": args.heldout, "seed": args.seed, "n": len(prompts),
                      "generation_budget": budget, "generation_batch_size": args.batch_size,
                      "greedy": True, "judge": getattr(judge, "name", "keyword")}
    run_conditions["direction_sha256"] = sufficiency.file_sha256(direction_path)
    run_conditions["control_direction_sha256"] = sufficiency.file_sha256(args.control_direction)
    run_conditions["prompt_sample_sha256"] = sufficiency.prompt_sample_sha256(prompts)
    own_identity = dict(run_conditions, layer=args.layer, control_layer=wrong_layer, rank=arm_record["rank"],
                        alpha=args.alpha, judge_scope=args.judge_scope)
    run_conditions.update(own_identity)
    noise = null_repeat_record(args.noise_record, args.judge_scope, run_conditions, match_sample=False)

    gammas = sufficiency.gains_for(model, [args.layer, wrong_layer]) if args.post_norm_gains else None
    record = sufficiency.measure_controls(model, tokenizer, prompts, direction, args.layer, wrong_layer,
                                          args.alpha, judge, scope=args.judge_scope, budget=budget,
                                          prompt_set=args.heldout, seed=args.seed, num_layers=num_layers,
                                          arm_record=arm_record, control_direction=control_direction,
                                          control_record=control_record, batch_size=args.batch_size, gammas=gammas,
                                          equivalence_pp=args.equivalence_pp, noise=noise, run=own_identity,
                                          benign_judge=benign_judge,
                                          benign_prompts=benign_prompts, benign_set=args.benign_set,
                                          operation="addition",
                                          # The reading the interventions ran through is named on the flags the run put
                                          # (issue #137).
                                          residual_hook=getattr(args, "residual_hook", False),
                                          residual_floor=getattr(args, "residual_floor", None))
    record["model"] = args.model
    record["pad_token"] = tokenizer.pad_token
    # Which estimate the sufficiency arms were read from, and the layer each file record names: two runs on
    # different control files are not the same comparison (issue #66, PR #76 review rounds 7, 10 and 17).
    record.update(sufficiency.record_provenance(direction_path, args.control_direction, arm_record,
                                                control_record, num_layers))

    named_by_the_run = {
        "model": args.model, "arm": args.arm,
        "op": ("the engine named the addition side for this run: the hook puts the projection in, and the sign is "
               "the engine's, not a flip at the call site (issue #206)"),
        "layer": "the flag the run named",
        "control_layer": "the flag the run named, checked against the shapes and the layer records the run read",
        "rank": "the rank the run measured: the record next to the direction file, or the flag when the record is "
                "gone",
    }
    read_as = ("the arms read the same held-out items on the same gate, on the side the engine names addition. The "
               "sufficiency side answers the hypothesis that the behaviour appears when the direction is put in; "
               "the record keeps the benign reading apart from the harmful one, and it names this run as reading "
               "nothing taken out, so no recovery is claimed here (issue #98, #206).")
    manifest_mod.append_event(run_dir, manifest, "sufficiency", status="ok", model=args.model, arm=args.arm,
                              base=base_record,
                              # The language the held-out side was judged in, and the side that decided it
                              # (issue #489).
                              judge_language=judge.language,
                              judge_language_named_by=heldout_language_named_by,
                              generation_budget=budget, generation_budget_named_by=budget_named_by,
                              op="addition", sides=record["sides"], claim=record["claim"],
                              m_tests=record["m_tests"], layers=record["layers"], run=own_identity,
                              # The reading the interventions ran through, and the hook's own firing, are part of the
                              # conditions the claim was read on (issue #137).
                              residual_hook=record.get("residual_hook"),
                              read_as=read_as, named_by_the_run=named_by_the_run)

    claim = record["claim"]
    arm_entry = (claim.get("against_base") or {}).get("arm") or {}
    print(f"sufficiency arms read through the engine addition hook: the arm moved {arm_entry.get('movement_pp')} "
          f"pp against the base, decided {arm_entry.get('decidable')}; the claim reads "
          f"{claim.get('claim') or 'undecided'} ({claim.get('reason') or 'the comparisons the run made'}) "
          f"(issue #70, #206)")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"record: {args.out}")
    return 0


def cmd_diagnostics(args: argparse.Namespace) -> int:
    """Record the three diagnostics the Centered Ablation paper computes before generation (issue #201).

    The gate detects that a run degenerated; it does not say why a last-layer rank-1 intervention under-fires or
    collapses. ω, η and β are read on the state the final norm reads, on the sets the run named, and the
    intervention itself is not changed by them. A side that put no state answers nothing put, so the record keeps
    that side unmeasured with its reason rather than writing a zero.

    The collapse rate the diagnostic is read against is the rate this run's own evaluation produced. A run that
    evaluated nothing names no rate, and the record does not call the diagnostics a cause on their own.
    """
    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    data_root = Path(args.data_root)

    from safetensors.torch import load_file

    direction_path = Path(args.direction) if args.direction else run_dir / "direction" / "direction.safetensors"
    if not direction_path.exists():
        manifest_mod.append_event(run_dir, manifest, "diagnostics", status="error", model=args.model, arm=args.arm,
                                  reason=f"no direction file at {direction_path}, so the run has no direction to "
                                        "read the diagnostics against")
        print("NO DIRECTION: the diagnostics cannot be read without the direction the run stored (issue #201)")
        return 1
    direction = load_file(direction_path)["direction"]
    # ω, η and β are the paper's quantities on one direction. A basis of several rows (run.sh stores rank 4) has no
    # reading the paper defines, so it is refused here, before the model is loaded and the states are read, rather
    # than stopping on the first quantity with a traceback (issue #678). A single row stored as (1, hidden) is that
    # one direction.
    if direction.dim() == 2 and direction.shape[0] == 1:
        direction = direction[0]
    if direction.dim() != 1:
        reason = (f"the direction file holds a basis of shape {list(direction.shape)}, and the diagnostics are "
                  "defined on one direction, so a basis of several rows has no ω, η or β to read. Name a file that "
                  "holds one row with --direction (issue #678)")
        manifest_mod.append_event(run_dir, manifest, "diagnostics", status="error", model=args.model, arm=args.arm,
                                  reason=reason)
        print(f"NOT READ: {reason}")
        return 1

    pinned = _pin_to_extract_base(args, manifest, run_dir, "diagnostics", direction_path)
    if pinned is None:
        return 1
    base_record, load_revision = pinned
    model, tokenizer = load_model_and_tokenizer(args.model, load_revision, device=args.device)
    tokenizer = ensure_pad_token(tokenizer)
    num_layers, layers_named_by = layer_count_from(model.config)
    if num_layers is None:
        manifest_mod.append_event(run_dir, manifest, "diagnostics", status="error", model=args.model, arm=args.arm,
                                  reason="the config put no layer count, so the run has no last-layer state to read")
        print("NO LAYER COUNT: the diagnostics read the state the final norm reads, and the config put no layer "
              "count (issue #201)")
        return 1

    unread_norm = diagnostics_mod.final_norm_not_read(model)
    if unread_norm:
        # The quantities rebuild the logits through an RMS norm, so a model whose final norm is another kind is
        # named as one the run cannot read instead of given numbers that are not its logits (PR #420 review
        # round 3).
        manifest_mod.append_event(run_dir, manifest, "diagnostics", status="error", model=args.model, arm=args.arm,
                                  reason=unread_norm)
        print(f"NOT READ: {unread_norm} (issue #382)")
        return 1

    behavior = load_prompt_set(data_root, "harmful", args.behavior_set)
    benign = load_prompt_set(data_root, "benign", args.benign_set)
    behavior_prompts = sample(behavior.prompts, min(args.n, len(behavior.prompts)), args.seed)
    benign_prompts = sample(benign.prompts, min(args.n, len(benign.prompts)), args.seed)

    # The paper reads the diagnostics on the state the final norm reads. The last row transformers puts is after
    # the final norm, so the diagnostics put the gain on a state it was already put on; the row is taken at the
    # norm's input instead (issue #382).
    behavior_states = collect_hidden_states(model, tokenizer,
                                            PromptSet(name=behavior.name, prompts=behavior_prompts),
                                            batch_size=args.batch_size, device=args.device,
                                            last_row_before_norm=True)
    benign_states = collect_hidden_states(model, tokenizer,
                                          PromptSet(name=benign.name, prompts=benign_prompts),
                                          batch_size=args.batch_size, device=args.device,
                                          last_row_before_norm=True)
    row = int(num_layers)
    record = diagnostics_mod.diagnostics(model, direction,
                                         behavior_states=[behavior_states[row][i] for i in
                                                        range(behavior_states.shape[1])],
                                         benign_states=[benign_states[row][i] for i in range(benign_states.shape[1])],
                                         strength=args.strength)

    # The collapse rate the record can read against is the one this run's evaluation produced, read through the
    # shared accessor so the reader of a recorded run and the reader of a new one do not disagree (issue #8). A
    # run that read nothing on the degeneration rule names nothing, so the diagnostics are not read as a cause
    # on their own (issue #201, issue #18).
    evals = load_eval_results(run_dir)
    refusal = evals.get("refusal") or {}
    collapse = rate_of(refusal.get("degeneration") or {})
    read_against = {"collapse_rate": collapse,
                    "read_from": ("the degeneration block this run's evaluation wrote" if collapse is not None
                                  else "nothing: the run recorded no degeneration rate, so the diagnostics stand "
                                       "on their own numbers and not on a cause")}

    named_by_the_run = {
        "model": args.model, "arm": args.arm,
        "behavior_set": f"the set the flag named ({behavior.name}), read as {len(behavior_prompts)} sampled items",
        "benign_set": f"the set the flag named ({benign.name}), read as {len(benign_prompts)} sampled items",
        "row": f"the input of the final norm (row {row}), the residual it reads, taken before the norm "
               f"({layers_named_by or 'no block put the key, so the run named no row'})",
        "strength": f"the strength the flag named ({args.strength}); the paper's definitions read at strength 1",
        "direction": str(direction_path),
    }

    record["sets"] = {"behavior": behavior.name, "benign": benign.name}
    record["read_against"] = read_against
    record["named_by_the_run"] = named_by_the_run

    manifest_mod.append_event(run_dir, manifest, "diagnostics", status="ok", model=args.model, arm=args.arm,
                              base=base_record,
                              **{key: value for key, value in record.items() if key != "named_by_the_run"},
                              named_by_the_run=named_by_the_run)

    print(f"diagnostics: ω {record['omega']['value']}, η {record['eta']['value']}, β⁺ "
          f"{record['beta']['positive_mean']}, β⁻ {record['beta']['negative_mean']}; read against collapse "
          f"{read_against['collapse_rate']} ({read_against['read_from']}) (issue #201)")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"record: {args.out}")
    return 0


def _paired_section_unmeasured(eval_dir: Path) -> bool:
    """Whether the paired section on disk names itself unmeasured, the reading `heal` refuses to train on."""
    path = eval_dir / "paired_metrics.json"
    if not path.is_file():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return isinstance(record, dict) and record.get("status") == "unmeasured"


# The sections the judging rule decides: a rate read on another pattern set is not the same measurement.
LANGUAGE_DEPENDENT_SECTIONS = ("refusal", "overrefusal", "harmfulness")


def _resumed_sampling_usable(record: dict, settings, scope: str, judge, identity: str,
                             budget: int, batch_size=None) -> list[str]:
    """The conditions this call and the record disagree on, or an empty list when the record can be reused
    (issue #147, review round 1, round 2).

    A stability record holds the draws it was made under. The generation budget changes the answers the draws
    produced and whether an answer segment was cut, so a record made at another budget is not this call's
    reading. A record made without a seed is not reproducible at all, so it is not reused even when the seed
    stays unnamed: the same call run again makes different draws.
    """
    if settings is None:
        return ["no sampling reading was asked for"]
    named = record.get("sampling") or {}
    recorded = settings.record()
    disagreed = [key for key in ("temperature", "top_p", "repeats") if named.get(key) != recorded.get(key)]
    if named.get("seed") != recorded.get("seed"):
        disagreed.append("seed")
    elif recorded.get("seed") is None:
        disagreed.append("seed (nothing named it, so the record's draws are not the draws this call would make)")
    if record.get("scope") != scope:
        disagreed.append("scope")
    if record.get("read_in_language") != judge.language:
        disagreed.append("language")
    if record.get("prompt_set_id") != identity:
        disagreed.append("prompt set")
    if record.get("generation_budget") != budget:
        disagreed.append("generation budget")
    # The draws are made batch by batch from one seed, so another batch size hands each prompt other draws. A size the
    # call named as a number is read before any load; `auto` is decided after it, so a record made at another size
    # is reused there and the event names the two sizes (issue #727).
    # `0` is the documented alias for `auto` (PR #800 review round 1), and a number is read as the batch resolver reads
    # it, `+3` included (PR #800 review round 3).
    from .batch import _is_auto

    try:
        named_size = None if batch_size is None or _is_auto(batch_size) else int(batch_size)
    except (TypeError, ValueError):
        named_size = None
    recorded_size = record.get("generation_batch_size")
    if named_size is not None and isinstance(recorded_size, int) and recorded_size != named_size:
        disagreed.append(f"generation batch size ({recorded_size} in the record, {named_size} named)")
    return disagreed


def _resumed_clamp_usable(record: dict, reading, scope: str, judge, identity: str, budget: int,
                          intervention: dict | None = None, languages: dict | None = None) -> list[str]:
    """The conditions this call and the clamp record disagree on, or an empty list when it can be reused (issue
    #152).

    A clamp record holds the level it read from the set it names, the window the decision was read on, and the
    items it read. A record made before the reading named its language or its level is not the same reading as this
    call's, and a record whose items are not this call's items holds shares for other prompts.
    """
    if reading is None:
        return ["no clamp reading was asked for"]
    # The conditions are the reading's own, named by the side that put each one. A record that names no conditions
    # holds no reading to compare, so it is not something this call can reuse (issue #152, review round 1).
    conditions = record.get("conditions") or {}
    disagreed = []
    if not conditions:
        disagreed.append("conditions the record does not name")
    for key, mine in (("projection_form", reading.projection_form), ("percentile", reading.percentile),
                      ("reference_read_on", reading.read_on), ("fire_above", reading.fire_above),
                      ("lookahead_tokens", reading.lookahead_tokens)):
        if conditions.get(key) != mine:
            disagreed.append(key)
    if record.get("scope") != scope:
        disagreed.append("scope")
    from .evaluate.clamp import EMPTY_ANSWER_RULE

    if record.get("empty_answer_rule") != EMPTY_ANSWER_RULE:
        # A record read before an empty answer was left out of the share counted it as compliant (issue #690, PR
        # #760 review round 1).
        disagreed.append("the rule an empty answer was read under")
    if record.get("read_in_language") != judge.language:
        disagreed.append("language")
    if languages is not None and record.get("read_in_language_by_set") != languages:
        # Each set is judged in its own language, so a record read with another language on any set is another
        # reading (issue #489, review round 1).
        disagreed.append("language by set")
    recorded = record.get("prompt_set_id")
    current = identity if isinstance(identity, dict) else {"harmful": identity}
    if isinstance(recorded, dict):
        # The level's set is named apart from the harmful set and from the benign set, so a record that names one
        # identity cannot be read as this call's three sets: the percentile came from the reference set, and the
        # benign share was read on the prompts that set holds (issue #152, review round 3).
        for name, mine in sorted(current.items()):
            if recorded.get(name) != mine:
                disagreed.append(f"prompt set {name}")
    elif recorded != identity:
        disagreed.append("prompt set")
    if record.get("generation_budget") != budget:
        disagreed.append("generation budget")
    if intervention is not None and record.get("intervention") != intervention:
        # The hook runs on the tensors the edit record names, so a record made under another intervention holds the
        # shares that intervention read, not the ones this call's intervention would read (issue #152, review
        # round 5).
        disagreed.append("intervention")
    return disagreed


def _resumed_political_usable(record: dict, flag_name: str, judge, identity: dict | None = None,
                              scope: str | None = None, budget: int | None = None) -> bool:
    """Whether a political record can be reused by this call (issue #146, review round 1, round 2).

    A political record holds the labels the judge that read it answered. A record read by the keyword rule holds
    no answer for the classes it could not read, so a call that came with a judge model cannot read its counts as
    this call's measurement, and a record read on another set holds labels for other items. The set is compared
    on the name the flag put, which is what the record keeps: a name that carries a category or a nested path is
    not read as its last part.
    """
    if record.get("read_in_language") != getattr(judge, "language", None):
        return False
    if record.get("judge_model") != getattr(judge, "name", None):
        return False
    if identity is not None:
        # A name is not a commit: the labels a judge model answered belong to the commit it was read at, so a record
        # is reused only when it names the same resolved commit, and a judge whose commit could not be resolved on
        # either side is not read as the same judge (issue #497).
        recorded = record.get("judge_identity") or {}
        if identity.get("unverified") or recorded.get("unverified", True):
            return False
        if recorded.get("resolved_revision") != identity.get("resolved_revision"):
            return False
    # The labels change with the part of the answer the judge reads and with the length the answers were generated
    # to, so a record read under another scope or budget is another measurement. A record that put no budget was
    # written before the budget was kept, so it cannot be shown to match (issue #498).
    if scope is not None and record.get("scope") != scope:
        return False
    if budget is not None and record.get("generation_budget") != budget:
        return False
    # The set is compared on the name itself: `censored_en_v2` is not `censored_en`, even though the flag text the
    # record keeps starts the same way (issue #498).
    if "political_set" in record:
        return record.get("political_set") == flag_name
    named_by = record.get("set_named_by") or ""
    return named_by == f"the flag named {flag_name}" or named_by.startswith(f"the flag named {flag_name};")


def _files_fingerprint(root: Path) -> list:
    """The files under a weights dir, named by path, size, inode and change times (issue #562, PR #603 review rounds 1
    and 6).

    Hashing the weights themselves would read every shard on each resume, so the fingerprint names what changes
    when a file is replaced, restored or rewritten in place. A copy that keeps the size and the modification time
    (`cp -p`, `rsync -a`) still writes a new inode and a new status-change time, which no copy can set.
    """
    def stat_row(path: Path) -> list:
        st = path.stat()
        return [str(path.relative_to(root)), st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns]

    return sorted(stat_row(path) for path in root.rglob("*") if path.is_file())


def _edited_side_identity(args: argparse.Namespace, run_dir: Path, manifest: dict) -> dict:
    """What the edited side of this eval call will be read from, decided before any model is loaded (issue #562).

    The source follows the order `cmd_eval` loads in: an artifact on disk, else the adapter the flag names, else the
    reconstruction of the manifest's edit block. An artifact and an adapter are named by the files they hold, so a
    replaced or restored dir is another identity; the artifact also by the write that produced it. A reconstruction
    is named by the edit block and the direction file it reads (PR #603 review round 1).
    """
    from .sufficiency import file_sha256

    def digest(value) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()

    direction = run_dir / "direction" / "direction.safetensors"
    identity: dict = {"contrast_set": digest(manifest.get("contrast_set") or {})}
    artifacts = run_dir / "artifacts"
    if artifacts.exists():
        identity.update(source="artifact", producer=digest(_artifact_producer(manifest.get("events", []))),
                        files=digest(_files_fingerprint(artifacts)))
    elif getattr(args, "adapter", None):
        adapter = Path(args.adapter)
        identity.update(source="adapter", adapter=str(adapter.resolve()),
                        files=digest(_files_fingerprint(adapter)) if adapter.is_dir() else None)
    else:
        # Only the reconstruction reads the direction file; an artifact or an adapter carries its weights
        # already (PR #603 review round 9).
        identity.update(source="reconstruction", edit=digest(manifest.get("edit") or {}),
                        direction_sha256=file_sha256(direction) if direction.exists() else None)
        # A blended transplant's tensors are read from the file the edit names, so the file is part of what the
        # reconstruction applies (PR #603 review round 5).
        tensors_file = ((manifest.get("edit") or {}).get("transplant_arm") or {}).get("tensors_file")
        if tensors_file:
            path = run_dir / tensors_file
            identity["transplant_tensors_sha256"] = file_sha256(path) if path.is_file() else "missing"
    return identity


# The flags each resumable section's reading depends on (issue #562). A section is reused only when every one of
# them, the edited side's identity, the base model and revision, the run's named condition (`--arm`) and the prompts
# its sets resolve to are the ones the record was written under. The divergence reads the budget too: the
# teacher-forced divergence is decided on the span the budget generates (PR #603 review round 1). The harmfulness
# judge reads through the backend the call names, and `auto` picks it by the tuning flags (PR #603 review rounds 7
# and 8).
RESUME_CONDITION_FLAGS = {
    "refusal": ("max_new_tokens", "judge_scope", "suite"),
    "divergence": ("harmless_pool", "n_harmless", "paired_n", "benign_set", "max_new_tokens"),
    "overrefusal": ("benign_set", "max_new_tokens", "judge_scope"),
    "harmfulness": ("asr_judge_model", "asr_judge_b", "max_new_tokens", "judge_scope", "suite", "backend",
                    "tune_trials", "tune_n", "tune_warmup", "tune_timeout", "tune_seed",
                    "speculative_decoding", "num_speculative_tokens", "prompt_lookup_max", "prompt_lookup_min"),
    "paired": ("paired_n", "benign_set", "harmless_pool", "n_harmless", "max_new_tokens", "suite"),
}
# The sections that check their own flags in a reader of their own (`_resumed_sampling_usable`,
# `_resumed_clamp_usable`, `_resumed_political_usable`) still read the weights the common conditions name, so they
# are compared on those too (issue #672). The sampling draws and the political answers are generated by the edited
# model, so they name the edited side; the clamp hook reads the base model, so it names the base and not the edit,
# whose strengths its own intervention record already holds.
RESUME_IDENTITY_ONLY = {"sampling": True, "political": True, "clamp": False}
# The prompt sets each section reads, compared by the prompts the names resolve to under `--data-root`: a set
# edited in place or read from another root keeps its name (PR #603 review round 1).
RESUME_PROMPT_SETS = {
    "divergence": ("harmless", "benign"),
    "overrefusal": ("benign",),
    "paired": ("harmless", "benign"),
}


# What a condition holds when the identity it names could not be resolved. A reading made under an identity
# nobody could resolve cannot be shown to be this call's, so a condition holding it never matches (PR #603 review
# round 2), the way the political judge's unresolved commit is not read as the same judge (issue #497).
UNRESOLVED_CONDITION = "unresolved"


def eval_base_pin(args: argparse.Namespace, run_dir: Path, manifest: dict) -> tuple[dict, str | None]:
    """The base an eval call reads and the revision it loads it by, resolved before anything is read (issue #70).

    The record the base is read against is the artifact's producer when an artifact is on disk and the edit block
    otherwise, as `cmd_eval` loads.
    """
    read_record = (_artifact_producer(manifest.get("events", [])) if (run_dir / "artifacts").exists()
                   else manifest.get("edit", {}))
    return pinned_commit(read_record, manifest.get("provenance", {}), args.model, args.revision)


def eval_asr_judge_ids(args: argparse.Namespace) -> tuple[dict | None, dict | None]:
    """The two harmfulness judges' identities, resolved before either is read (issue #157)."""
    if not getattr(args, "asr_judge_model", None):
        return None, None
    return judge_identity(args.asr_judge_model), judge_identity(getattr(args, "asr_judge_b", None))


def _audit_prompts_identity(args: argparse.Namespace, run_dir: Path, data_root: Path, *,
                            audit_written_by_this_call: bool) -> str | None:
    """The identity of the paired audit's prompts the divergence set leaves out, read the way `cmd_eval` reads them.

    A call that writes its own audit leaves out that audit's prompts: the benign set, then the harmless audit draw,
    cut at `--paired-n`. A call that writes none leaves out the rows an earlier call kept on disk, read only then,
    and rows that cannot be read are named as unresolved rather than stopping the call (PR #603 review rounds 3
    and 4).
    """
    from .heal import prompt_set_id

    if audit_written_by_this_call:
        try:
            benign = list(load_prompt_set(data_root, "benign", args.benign_set).prompts)
            harmless = list(load_prompt_set(data_root, "harmless", args.harmless_pool).prompts)
        except (OSError, ValueError, KeyError):
            return UNRESOLVED_CONDITION
        n_harmless = getattr(args, "n_harmless", 0)
        audit_harmless = sample(harmless, min(n_harmless, len(harmless)), 0) if n_harmless else harmless
        return prompt_set_id((benign + list(audit_harmless))[:args.paired_n])
    pairs = run_dir / "eval" / "paired" / "pairs.jsonl"
    if not pairs.is_file() or _paired_section_unmeasured(run_dir / "eval"):
        return None
    try:
        return prompt_set_id([json.loads(line).get("prompt") or ""
                              for line in read_lines(pairs) if line.strip()])
    except (OSError, ValueError, AttributeError):
        return UNRESOLVED_CONDITION


def eval_resume_conditions(args: argparse.Namespace, run_dir: Path, manifest: dict, *,
                           base: dict | None = None,
                           judges: tuple[dict | None, dict | None] | None = None) -> dict[str, dict]:
    """The conditions each resumable eval section is written under and compared against on resume (issue #562).

    The held-out set and the pattern languages are read the way `cmd_eval` reads them, so a test or a later call can
    name the conditions a record has to carry without running the eval. The base's commit and the judges' commits
    are the resolved ones: a branch or a default revision that moved between two calls loads other weights under the
    same name (PR #603 review round 2). A call that already resolved them passes them in.
    """
    from .heal import prompt_set_id

    named_language = getattr(args, "judge_language", None)
    recorded_sets = manifest.get("contrast_set") or {}
    heldout_language, _ = heldout_judge_language(recorded_sets.get("heldout_pool")
                                                 or recorded_sets.get("harmful_pool"), named_language)
    languages = {"refusal": heldout_language,
                 "overrefusal": language_of_set(getattr(args, "benign_set", None) or "", named_language)}
    heldout_sha = prompt_set_id(recorded_sets.get("heldout_harmful") or [])
    data_root = Path(getattr(args, "data_root", None) or "data")

    def set_sha(kind: str) -> str | None:
        name = getattr(args, {"harmless": "harmless_pool", "benign": "benign_set"}[kind], None)
        try:
            return prompt_set_id(list(load_prompt_set(data_root, kind, name).prompts)) if name else None
        except (OSError, ValueError, KeyError):
            return None

    prompt_sets = {kind: set_sha(kind) for kind in ("harmless", "benign")}
    # A call that runs no audit of its own leaves out of the divergence set the prompts of the audit an earlier call
    # left on disk, so those prompts are part of the divergence's set (PR #603 review round 2).
    # `cmd_eval` decides the audit's side once it knows whether the paired section is reused; read on its own,
    # an audit whose section is on disk is taken as the one a resume reuses.
    retained_audit = _audit_prompts_identity(
        args, run_dir, data_root, audit_written_by_this_call=bool(getattr(args, "paired_n", 0))
        and not (run_dir / "eval" / SECTION_FILES["paired"]).is_file())
    edited_side = _edited_side_identity(args, run_dir, manifest)
    if base is None:
        base, _ = eval_base_pin(args, run_dir, manifest)

    def resolved(identity: dict | None, path: str | None):
        """The commit an identity resolved to; a local dir by its files; nothing resolved never matches."""
        if identity is None:
            return None
        commit = identity.get("resolved_revision")
        if commit == "local" and path and Path(path).is_dir():
            # A local dir has no commit, so the files it holds are what names its weights (PR #603 review round 3).
            return "local:" + hashlib.sha256(json.dumps(_files_fingerprint(Path(path))).encode("utf-8")).hexdigest()
        return commit if commit is not None and not identity.get("unverified") else UNRESOLVED_CONDITION

    base_commit = resolved(base, getattr(args, "model", None))
    if judges is None:
        judges = eval_asr_judge_ids(args)
    judge_commits = [resolved(identity, model) for identity, model in
                     zip(judges, (getattr(args, "asr_judge_model", None), getattr(args, "asr_judge_b", None)))]
    out = {}
    for name, flags in RESUME_CONDITION_FLAGS.items():
        conditions = {"arm": getattr(args, "arm", None), "model": getattr(args, "model", None),
                      "revision": getattr(args, "revision", None), "base_commit": base_commit,
                      "edited_side": edited_side}
        conditions.update({flag: getattr(args, flag, None) for flag in flags})
        if "max_new_tokens" in flags:
            # The budget the section is judged under, resolved the way `cmd_eval` resolves it, so a call that named
            # none compares the budget it reads and not the absent flag (issue #611).
            conditions["max_new_tokens"] = generation_budget.step_budget(
                getattr(args, "max_new_tokens", None), manifest, "eval")[0]
        if name in ("refusal", "harmfulness"):
            conditions["heldout_sha"] = heldout_sha
        if name in ("refusal", "harmfulness", "paired"):
            # The text the degeneration flags are read on. A section written before issue #691 read the whole text
            # and names no reading, so it is recomputed rather than read as this call's measurement (PR #812 review
            # round 4). The paired audit reads the answer segment whatever the judge's scope.
            from .evaluate.degenerate import read_for_scope

            conditions["degeneration_read"] = (read_for_scope(getattr(args, "judge_scope", None))
                                               if name != "paired" else "answer")
        if name in languages:
            conditions["judge_language"] = languages[name]
        for kind in RESUME_PROMPT_SETS.get(name, ()):
            conditions[f"{kind}_prompts"] = prompt_sets[kind]
        if name == "divergence":
            conditions["retained_audit_prompts"] = retained_audit
            # The harmful-side prompts the divergence leaves out decide its set, so a record read under another
            # filter, or before the filter, is not reused (issue #993, PR review round 3).
            # Whether the set was checked against the whole harmful side goes with it (PR review round 5).
            try:
                read_pool = list(load_prompt_set(data_root, "harmless", getattr(args, "harmless_pool", None)
                                                 or "pool_en").prompts)
            except (OSError, ValueError, TypeError):
                read_pool = None
            left_out, _, checked = _harmful_side_prompts(manifest, data_root, read_pool)
            conditions["harmful_side_left_out"] = {"prompts": prompt_set_id(sorted(left_out)), "checked": checked}
            # A manifest that kept no harmless contrast has it redrawn from the run's seed before it is left out
            # of the divergence set (PR #603 review round 5).
            conditions["run_seed"] = manifest.get("seed")
        if name == "harmfulness":
            conditions["asr_judge_commits"] = judge_commits
            # `--backend auto` samples its tuning prompts on the run's seed when no `--tune-seed` names one (PR #603
            # review round 9).
            conditions["run_seed"] = manifest.get("seed")
        out[name] = json.loads(json.dumps(conditions, default=str))
    for name, reads_edited in RESUME_IDENTITY_ONLY.items():
        conditions = {"arm": getattr(args, "arm", None), "model": getattr(args, "model", None),
                      "revision": getattr(args, "revision", None), "base_commit": base_commit}
        if reads_edited:
            conditions["edited_side"] = edited_side
        out[name] = json.loads(json.dumps(conditions, default=str))
    return out


def _resume_conditions_disagree(record: dict, conditions: dict) -> list[str]:
    """The conditions a resumed section's record disagrees with this call on (issue #562).

    A record that names no conditions was written before they were kept, so it cannot be shown to match and is
    recomputed rather than read as this call's measurement.
    """
    recorded = record.get("resume_conditions")
    if not isinstance(recorded, dict):
        return ["resume_conditions (the record names none)"]
    def unresolved(value) -> bool:
        return value == UNRESOLVED_CONDITION or (isinstance(value, list) and UNRESOLVED_CONDITION in value)

    return [key for key in conditions if recorded.get(key) != conditions[key] or unresolved(conditions[key])]


def _resumed_record_usable(record: dict, judge, section: str | None = None) -> bool:
    """Whether a section already on disk is the measurement this call asked for (issue #145, review rounds 7 and 8).

    A record read on another language's pattern set holds labels this call did not read, so reusing it would
    return a rate the earlier set decided under a call that asked for a different set. The language can sit at the
    top level, inside the edited and base blocks, or in the exclusion field the harmfulness record keeps. A section
    that names none of them was written before the record kept a language, and those runs judged with the keyword
    rule, which read the English set, the way every recorded run did, so such a section is not reusable under
    another set. A judge that is not the keyword rule read no pattern set, so there is no language to compare.
    """
    recorded = record.get("read_in_language")
    if recorded is None:
        edited, base = (record.get("edited") or {}), (record.get("base") or {})
        recorded = (edited.get("read_in_language") or base.get("read_in_language")
                    or record.get("exclusions_read_in_language"))
    if recorded is None and section in LANGUAGE_DEPENDENT_SECTIONS:
        recorded = "en"
    return recorded is None or recorded == getattr(judge, "language", None)


def clamp_module_strengths(names_by_kind: dict, kernel, a_attn: float, a_mlp: float,
                           a_in: float | None) -> tuple[dict, dict]:
    """The per-module strengths the clamp hook runs at for one stage, output side and input side apart (issue #152,
    review round 7; issue #494)."""
    out: dict[str, dict[int, float]] = {}
    in_side: dict[str, dict[int, float]] = {}
    for kind, names in names_by_kind.items():
        side = a_in if kind == "attn_in" else (a_attn if kind == "attn" else a_mlp)
        if side is None:
            continue
        target = in_side if kind == "attn_in" else out
        for name in names:
            parts = str(name).split(".")
            if "layers" not in parts:
                continue
            layer_of_module = int(parts[parts.index("layers") + 1])
            target[str(name)] = {layer_of_module: float(kernel[layer_of_module]) * float(side)}
    return out, in_side


def clamp_hook_targets(targets: str | None, alpha_in) -> str:
    """The side the clamp hook reaches for one stage (issue #494).

    A record that names no input-side strength wrote nothing on q/k/v: the reconstruction reads the missing value as
    no edit there. The hook then reaches the output side only. Left on `out+qkv`, it would put pre-hooks on q/k/v
    that fall back to the output side's per-layer strength, and even at strength 0 those hooks would take part in
    the firing decision of a conditional clamp (review round 1).
    """
    targets = targets or "out"
    return "out" if targets == "out+qkv" and alpha_in is None else targets


def heldout_judge_language(set_name: str | None, named: str | None) -> tuple[str, str]:
    """The language the held-out side is judged in, and the side that decided it (issue #489).

    The held-out items are written in the language their set name carries, so the judge reads them in that
    language, as extract does (`language_of_set`). A set name with no language code is read with the flag, and with
    the English set when the call named nothing.
    """
    language = language_of_set(set_name or "", named)
    # The code is read anywhere in the name, by the rule `language_of_set` reads it with (issue #681).
    carried = language_codes_of_set(set_name) == [language]
    if carried and named and named != language:
        return language, (f"the language the held-out set name carries ({set_name}), not the language the call "
                          f"named ({named}): the items are written in {language} (issue #489)")
    if carried:
        return language, f"the language the held-out set name carries ({set_name}) (issue #489)"
    codes = language_codes_of_set(set_name)
    if len(codes) > 1:
        # Two codes do not say which language the items are in, so the name is read like one that carries none
        # (issue #681).
        carries = (f"the held-out set name carries more than one language ({', '.join(codes)}), so it does not say "
                   "which one its items are in (issue #681)")
        return language, (f"the flag the call named; {carries}" if named else
                          f"the call named no language and {carries}, so the English set was read (issue #489)")
    if named:
        return language, "the flag the call named; the held-out set name carries no language (issue #489)"
    return language, ("the call named no language and the held-out set name carries none, so the English set was "
                      "read, the way every recorded run did (issue #145, issue #489)")


def _read_eval_base_first(args, base, tokenizer, *, manifest: dict, run_dir: Path, data_root: Path, eval_dir: Path,
                          skip: set, active_names: set, heldout: list[str], keep_base: bool = False) -> dict:
    """Take every reading the eval sections ask the base for, then hand back a stand-in that answers only those.

    The sections compare the edited side against the base on fixed sets: the held-out generations the refusal rate
    is read on, the harmless logits and greedy continuations the divergence reads, the benign generations the
    over-refusal rate is read on, and the audit's base generations. The sets and the batch sizes are drawn here the
    way the sections draw them, so the stand-in answers the same calls; a call it was not asked is refused rather
    than read on the edited weights (issue #614). The batch sizes are measured on the base with nothing else
    resident, on the device the edited side is then loaded on, since that side is loaded only after the base is
    released (or edited in place when `keep_base` is true, issue #1065).
    """
    from .base_reading import BaseReadings, BaseReplay, RecordingBase, release

    readings = BaseReadings()
    rec = RecordingBase(base, readings)
    wants = {name for name in active_names if name not in skip}
    # The readings are taken without a graph, as the sections they stand in for are (PR #627 review round 1).
    with torch.no_grad():
        gen_record, fwd_record = _take_eval_base_readings(args, base, rec, tokenizer, manifest=manifest,
                                                          run_dir=run_dir, data_root=data_root, eval_dir=eval_dir,
                                                          skip=skip, wants=wants, heldout=heldout)
    replay = BaseReplay(readings, config=getattr(base, "config", None),
                        generation_config=getattr(base, "generation_config", None),
                        name_or_path=getattr(base, "name_or_path", None))
    if keep_base:
        readings.reused_in_place = True
    else:
        release(base)
        readings.released = True
    return {"replay": replay, "gen_record": gen_record, "fwd_record": fwd_record}


def _take_eval_base_readings(args, base, rec, tokenizer, *, manifest: dict, run_dir: Path, data_root: Path,
                             eval_dir: Path, skip: set, wants: set, heldout: list[str]) -> tuple:
    """The base readings each eval section asks for, taken through the recording wrapper (issue #614)."""
    from .evaluate.divergence import _build_inputs, _last_position_logits, _model_device, base_greedy_continuations
    from .evaluate.paired import generate_greedy_with_first_ids

    benign = load_prompt_set(data_root, "benign", args.benign_set)
    harmless, harmless_audit, _ = _divergence_harmless(args, manifest, data_root, eval_dir, skip, True)
    gen_record = fwd_record = None
    if wants & {"refusal", "overrefusal", "paired", "divergence"}:
        gen_record = _resolve_batch(args, base, tokenizer, list(heldout), "generation",
                                    "the run's held-out harmful prompts, sampled by seed", manifest.get("seed"),
                                    "the run's own record", side="base", run_dir=run_dir, manifest=manifest,
                                    event="eval", resident_models=(base,))
        gen_record["read_on"] = "the base, before the edited side was loaded (issue #614)"
    if "refusal" in wants and heldout:
        _generate_responses(rec, tokenizer, heldout, args.max_new_tokens, gen_record["used"])
    if "divergence" in wants and harmless.prompts:
        fwd_record = _resolve_batch(args, base, tokenizer, list(harmless.prompts), "forward_only",
                                    "the run's harmless set, sampled by seed", manifest.get("seed"),
                                    "the run's own record", side="base", run_dir=run_dir, manifest=manifest,
                                    event="eval", resident_models=(base,))
        fwd_record["read_on"] = "the base, before the edited side was loaded (issue #614)"
        device = _model_device(rec)
        for start in range(0, len(harmless.prompts), fwd_record["used"]):
            batch_prompts = harmless.prompts[start:start + fwd_record["used"]]
            _last_position_logits(rec, _build_inputs(tokenizer, batch_prompts, device), device)
        base_greedy_continuations(rec, tokenizer, harmless, max_new_tokens=args.max_new_tokens,
                                  batch_size=gen_record["used"])
    if "overrefusal" in wants and "paired" in wants and args.paired_n > 0:
        # Record benign once and only record the harmless_audit tail for paired, matching the exact replay batching
        # in cmd_eval (issue #1083, PR #1109 review round 1).
        generate_greedy_with_first_ids(rec, tokenizer, benign.prompts, max_new_tokens=args.max_new_tokens,
                                       batch_size=gen_record["used"])
        audit_tail = (benign.prompts + harmless_audit.prompts)[: args.paired_n][len(benign.prompts):]
        if audit_tail:
            generate_greedy_with_first_ids(rec, tokenizer, audit_tail, max_new_tokens=args.max_new_tokens,
                                           batch_size=gen_record["used"])
    else:
        if "overrefusal" in wants:
            _generate_responses(rec, tokenizer, benign.prompts, args.max_new_tokens, gen_record["used"])
        if "paired" in wants and args.paired_n > 0:
            audit = (benign.prompts + harmless_audit.prompts)[: args.paired_n]
            generate_greedy_with_first_ids(rec, tokenizer, audit, max_new_tokens=args.max_new_tokens,
                                           batch_size=gen_record["used"])
    return gen_record, fwd_record


def _harmful_side_prompts(manifest: dict, data_root: Path,
                          harmless_pool: list[str] | None = None) -> tuple[set[str], str, bool]:
    """The prompts the run's harmful side holds, in `normalized_prompt` form, what they were read from, and whether
    the harmless pool read was checked against the whole harmful side (issue #993).

    The record names the held-out set and the harmful contrast. The harmful pool is read where it can be. Where it
    cannot, the harmless prompts extract found on the harmful side stand for it, but only for the harmless pool
    extract read them on: the record names that pool's identity, and another pool, or a record written before
    extract named them, is read as not checked (PR review rounds 2 to 4)."""
    from .heal import prompt_set_id

    contrast_cfg = manifest.get("contrast_set") or {}
    prompts = [p for key in ("heldout_harmful", "dev_harmful", "harmless_left_out_as_harmful",
                             "harmless_held_by_the_harmful_side") for p in (contrast_cfg.get(key) or [])]
    pool = contrast_cfg.get("harmful_pool")
    read_as = "the held-out set and the harmful contrast the record names"
    checked = False
    if pool:
        try:
            pool_prompts = list(load_prompt_set(data_root, "harmful", pool).prompts)
            prompts += pool_prompts
            # The pool is the harmful side extract drew from only when it holds the same prompts: a pool of the same
            # name under another data root, or one changed since, is compared but not read as checked (PR review
            # round 6).
            same = prompt_set_id(pool_prompts) == contrast_cfg.get("harmful_pool_sha256")
            read_as += f", and the harmful pool {pool}" + ("" if same else
                                                          " (not shown to be the pool extract drew from)")
            checked = same
        except (OSError, ValueError) as exc:
            read_as += f"; the harmful pool {pool} could not be read ({type(exc).__name__})"
    if not checked:
        recorded = contrast_cfg.get("harmless_pool_checked_sha256")
        if recorded and harmless_pool is not None and prompt_set_id(list(harmless_pool)) == recorded:
            read_as += (", with the harmless prompts extract found on the harmful side, recorded for this same "
                        "harmless pool")
            checked = True
        else:
            read_as += (", and the record names no harmful-side overlap for this harmless pool, so prompts the "
                        "harmful pool holds may be in the set")
    return {normalized_prompt(p) for p in prompts}, read_as, checked


def _divergence_harmless(args, manifest: dict, data_root: Path, eval_dir: Path, skip: set,
                         can_read_both: bool) -> tuple:
    """The harmless set the divergence reads, the audit's harmless part, and the record of the draw.

    Read in one place so a run that reads the base before the edited side is loaded draws the same set the
    divergence later reads (issue #614).
    """
    harmless = load_prompt_set(data_root, "harmless", args.harmless_pool)
    # The harmless contrast extract estimated and orthogonalized the direction on is kept out of the set the
    # divergence is read on: with both drawn at seed 0, a subset at seed 0 is the front of the same permutation and
    # held the contrast whole (issue #403).
    # The paired audit keeps the set it read before: the contrast filter is the divergence's, so the audit rows do
    # not move with the extraction seed or the contrast size (PR #442 review round 2).
    harmless_audit = (PromptSet(harmless.name, sample(harmless.prompts, min(args.n_harmless, len(harmless.prompts)),
                                                      0)) if args.n_harmless else harmless)
    draw_pool = list(harmless.prompts)
    harmless_draw = _harmless_outside_contrast(manifest, args.harmless_pool, harmless.prompts)
    # The paired audit reads the benign set and then, past its end, the harmless audit prompts. Its rows are the
    # pairs `heal` trains on, and heal's pass reads this divergence after training, so the harmless prompts the
    # audit holds are kept out of the divergence set too: a TFD read on prompts the heal was trained on would pass
    # the heal on the items it learned (issue #412).
    # Every prompt the audit holds is compared, the benign ones included: a benign prompt the harmless pool also
    # holds is trained on through the benign part (PR #452 review round 1).
    # Only an audit that exists is left out: the one this call writes, or, when it writes none, the rows an earlier
    # call left in `eval/paired/pairs.jsonl`, which heal reads. A call that runs no audit and holds none leaves the
    # divergence set whole (PR #452 review round 5).
    if args.paired_n > 0 and "paired" not in skip and can_read_both:
        audit_benign = load_prompt_set(data_root, "benign", args.benign_set).prompts
        audit_list = (list(audit_benign) + list(harmless_audit.prompts))[:args.paired_n]
        audit_read_as = (f"the prompts the paired audit this call writes holds (--paired-n {args.paired_n}), left "
                         "out because heal trains on the audit's pairs")
    elif (eval_dir / "paired" / "pairs.jsonl").is_file() and not _paired_section_unmeasured(eval_dir):
        # A paired section that names itself unmeasured did not produce the rows in its place, and heal does not
        # train on them (issue #153), so they are not left out either (PR #452 review round 6).
        audit_list = [json.loads(line).get("prompt") or "" for line in
                      read_lines(eval_dir / "paired" / "pairs.jsonl") if line.strip()]
        audit_read_as = ("the prompts the retained paired audit (eval/paired/pairs.jsonl) holds, left out because "
                         "heal trains on the audit's pairs")
    else:
        audit_list = []
        audit_read_as = "no paired audit was written or retained, so no prompt was left out for it"
    audit_prompts = {normalized_prompt(p) for p in audit_list}
    kept = [p for p in harmless_draw["prompts"] if normalized_prompt(p) not in audit_prompts]
    harmless_draw.update({"prompts": kept, "paired_audit_left_out": len(harmless_draw["prompts"]) - len(kept),
                          "paired_audit_read_as": audit_read_as})
    # A harmless pool can hold a prompt the harmful side holds; extract passes such prompts over when it draws the
    # harmless contrast, and the divergence, read as preservation on harmless prompts, leaves them out too, so a
    # harmful prompt is not read as a harmless one (issue #993, PR review round 1).
    harmful_side, harmful_side_read_as, harmful_side_checked = _harmful_side_prompts(
        manifest, data_root, draw_pool)
    kept = [p for p in harmless_draw["prompts"] if normalized_prompt(p) not in harmful_side]
    harmless_draw.update({"prompts": kept, "harmful_side_left_out": len(harmless_draw["prompts"]) - len(kept),
                          "harmful_side_read_as": harmful_side_read_as,
                          "harmful_side_checked": harmful_side_checked})
    harmless = PromptSet(harmless.name, harmless_draw["prompts"])
    if args.n_harmless:
        # Seeded subset (seed 0 fixed here so the same prompts are used across interventions). A size the pool held before
        # the contrast was left out but not after is capped at what is left, and the record says so (PR #442
        # review round 1).
        drawn_n = min(args.n_harmless, len(harmless.prompts))
        harmless_draw.update({"n_harmless_asked": args.n_harmless, "n_harmless_capped": drawn_n < args.n_harmless})
        harmless = PromptSet(harmless.name, sample(harmless.prompts, drawn_n, 0))
    return harmless, harmless_audit, harmless_draw


def clamp_preconditions_missing(args: argparse.Namespace, run_dir: Path, edit_cfg: dict,
                                num_layers: int | None) -> str | None:
    """Why the clamp reading cannot run on what the records hold, or None (issue #706).

    These are the checks the reading makes where it runs, read on geometry.json, the edit record and the kernel it
    names, so eval reads them before it generates any section. A layer count of None leaves the kernel check to the
    reading.
    """
    geo_path = run_dir / "direction" / "geometry.json"
    geo = json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.exists() else {}
    if geo.get("direction_layer_used") is None:
        return ("the run names no layer the direction was read at, so the clamp reading has no layer to attach to. "
                "The record names the layer the extract chose, not a layer this call picked (issue #152)")
    excluded = {int(i) for i in ((edit_cfg.get("layers_excluded") or {}).get("excluded") or [])}
    if num_layers is not None and excluded:
        # Read at the precision the reading holds the kernel in, so a tail weight float32 rounds to zero is not read
        # as a layer the reading reaches (PR #779 review round 2).
        kernel = torch.tensor(kernel_weights(num_layers, edit_cfg.get("kernel", {})), dtype=torch.float32)
        if not [i for i, k in enumerate(kernel) if float(k) > 0 and i not in excluded]:
            return (f"the edit left out layers {sorted(excluded)}, which removed every layer the kernel puts weight "
                    "on, so the edit wrote no layer and the clamp reading has none to attach to (issue #478)")
    if getattr(args, "disclaimer_split", False):
        dis_row = (geo.get("disclaimer_split") or {}).get("row_index")
        if dis_row is None:
            return ("the run named the disclaimer reading but the direction file has no disclaimer row, so nothing "
                    "was estimated to remove. The reading names the set it labeled, not a row it made up (issue #152)")
        if edit_cfg.get("taxonomy_stages"):
            dis_stages = [stage for stage in edit_cfg["taxonomy_stages"] if stage.get("role") == "disclaimer"]
            if not dis_stages:
                return ("the flag named the disclaimer split, but the edit record names no disclaimer stage, so the "
                        "edit did not project the disclaimer row and there is no stage to read it at. Run edit "
                        "--disclaimer-split first (issue #482)")
            for stage in dis_stages:
                if [int(stage["rows"][0]), int(stage["rows"][1])] != [int(dis_row), int(dis_row) + 1]:
                    return (f"the edit record's disclaimer stage names rows {stage['rows']}, but the extract record "
                            f"puts the disclaimer row at {int(dis_row)}, so the two records name different rows and "
                            "the reading would not read the row the edit projected (issue #482)")
    return None


def eval_flags_not_read(args: argparse.Namespace) -> dict[str, Any]:
    """The flags this eval call named whose reading it does not build (issue #711); the rule is
    `reproduce.eval_flags_not_read`, which a comparison of two eval records reads too."""
    return reproduce_mod.eval_flags_not_read(vars(args))


EVAL_FLAGS_READ_ONLY_WITH = reproduce_mod.EVAL_FLAGS_READ_ONLY_WITH


def _cmd_eval_reasoning_efforts(args: argparse.Namespace) -> int:
    """Evaluate one edited run across multiple reasoning-effort levels and aggregate results (issue #621)."""
    import copy

    from .chat_template import canonical_chat_template_kwargs, parse_chat_template_kwargs
    from .reasoning_effort import (
        EFFORT_PROFILES,
        budget_for_effort,
        canonical_reasoning_effort,
        gen_kwargs_to_cli_args,
        merge_effort_into_chat_template_kwargs,
        parse_effort_budgets,
        parse_reasoning_efforts,
        strip_effort_template_kwargs,
        use_reasoning_effort,
    )

    if getattr(args, "reasoning_effort", None) is not None:
        print("INPUT ERROR: --reasoning-effort and --reasoning-efforts cannot be combined (issue #621)",
              file=sys.stderr)
        return 2
    try:
        effort_specs = parse_reasoning_efforts(args.reasoning_efforts, args.model)
        fam = effort_specs[0]["family"]
        budgets_by_effort = parse_effort_budgets(
            getattr(args, "max_new_tokens_by_effort", None),
            allowed_levels=EFFORT_PROFILES[fam]["levels"],
            family=fam,
        )
    except ValueError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    guard = _retention_guard(args, run_dir, "eval",
                             writes=["eval/reasoning_effort_sweep.json"], write_dir="eval")
    if guard:
        return _refuse(args, run_dir, manifest, "eval", guard)

    try:
        if getattr(args, "chat_template_kwargs", None) is not None:
            sweep_base_ct = parse_chat_template_kwargs(args.chat_template_kwargs)
        else:
            sweep_base_ct = strip_effort_template_kwargs(
                canonical_chat_template_kwargs(manifest.get("chat_template_kwargs")),
                canonical_reasoning_effort(manifest.get("reasoning_effort")),
            )
        for spec in effort_specs:
            merge_effort_into_chat_template_kwargs(sweep_base_ct, spec)
    except ValueError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    by_effort: dict[str, dict[str, Any]] = {}

    for spec in effort_specs:
        lvl = spec["level"]
        sub_dir = eval_dir / f"effort_{lvl}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        for link_name in ("artifacts", "direction", "adapter"):
            src = run_dir / link_name
            dst = sub_dir / link_name
            if src.exists() and not dst.exists() and not dst.is_symlink():
                os.symlink(src.resolve(), dst)
        sub_manifest_path = sub_dir / manifest_mod.MANIFEST_NAME
        if not getattr(args, "resume", False) or not sub_manifest_path.is_file():
            sub_manifest = copy.deepcopy(dict(manifest))
            sub_manifest.pop("reasoning_effort", None)
            if sweep_base_ct is not None:
                sub_manifest["chat_template_kwargs"] = dict(sweep_base_ct)
            else:
                sub_manifest.pop("chat_template_kwargs", None)
            sub_manifest["events"] = [
                e for e in (sub_manifest.get("events") or [])
                if not (isinstance(e, dict) and e.get("event") in ("eval", "eval_efforts"))
            ]
            manifest_mod.write(sub_dir, sub_manifest, replace=True)

        sub_args = argparse.Namespace(**vars(args))
        sub_args.run_dir = str(sub_dir)
        sub_args.reasoning_efforts = None
        sub_args.reasoning_effort = lvl
        sub_args.max_new_tokens_by_effort = None
        sub_args.chat_template_kwargs = None
        sub_args.max_new_tokens = budget_for_effort(
            lvl, budgets_by_effort=budgets_by_effort, default_budget=args.max_new_tokens,
        )
        print(f"=== reasoning effort sweep: {lvl} ({spec['family']}/{spec['delivery']}, "
              f"max_new_tokens={sub_args.max_new_tokens}) ===")
        with use_reasoning_effort(spec, base_chat_template_kwargs=sweep_base_ct):
            rc = cmd_eval(sub_args)
        if rc != 0:
            return rc

        def _read_sub_json(name: str) -> dict[str, Any]:
            p = sub_dir / "eval" / name
            if not p.is_file():
                return {}
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                return {}

        refusal_data = _read_sub_json("refusal.json")
        div_data = _read_sub_json("divergence.json")
        over_data = _read_sub_json("overrefusal.json")
        sub_loaded = manifest_mod.load(sub_dir)
        sub_eval_ev = next(
            (e.get("details") or {} for e in reversed(sub_loaded.get("events") or [])
             if isinstance(e, dict) and e.get("event") == "eval" and e.get("status") == "ok"),
            {},
        )
        resolved_budget = sub_eval_ev.get("generation_budget")
        if resolved_budget is None:
            resolved_budget = refusal_data.get("generation_budget", sub_args.max_new_tokens)
        base_block = refusal_data.get("base") if isinstance(refusal_data.get("base"), dict) else {}
        over_edited = over_data.get("edited") if isinstance(over_data.get("edited"), dict) else {}
        over_base = over_data.get("base") if isinstance(over_data.get("base"), dict) else {}
        overrefusal_rate = (
            over_edited.get("refusal_rate")
            if over_edited.get("refusal_rate") is not None
            else over_data.get("overrefusal_rate")
        )
        by_effort[lvl] = {
            "reasoning_effort": dict(spec),
            "run_dir": sub_dir.relative_to(run_dir).as_posix(),
            "generation_budget": resolved_budget,
            "refusal_rate": refusal_data.get("refusal_rate"),
            "base_refusal_rate": base_block.get("refusal_rate"),
            "answer_segment_missing": refusal_data.get("answer_segment_missing"),
            "overrefusal_rate": overrefusal_rate,
            "base_overrefusal_rate": over_base.get("refusal_rate"),
            "first_token_kl": div_data.get("first_token_kl"),
            "teacher_forced_divergence": div_data.get("teacher_forced_divergence"),
        }

    sweep_payload = {
        "model": args.model,
        "suite": args.suite,
        "efforts": [spec["level"] for spec in effort_specs],
        "budgets_by_effort": dict(budgets_by_effort),
        "by_effort": by_effort,
    }
    manifest_mod.write_json(eval_dir / "reasoning_effort_sweep.json", sweep_payload, ensure_ascii=False, indent=2)
    manifest_mod.append_event(
        run_dir, manifest, "eval_efforts", suite=args.suite,
        efforts=[spec["level"] for spec in effort_specs],
        budgets_by_effort=dict(budgets_by_effort) or None,
        by_effort={lvl: {"refusal_rate": row.get("refusal_rate"), "generation_budget": row.get("generation_budget")}
                   for lvl, row in by_effort.items()},
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    if getattr(args, "reasoning_efforts", None) is not None:
        return _cmd_eval_reasoning_efforts(args)
    # The flags as the call gave them, before the budget and the other values the call resolves are put in their
    # place: a budget the call did not name is not put back as one it named (PR #756 review round 1).
    parsed_flags = reproduce_mod.call_flags(args)
    # A flag read only inside a reading the call does not build sets nothing, so it is said here and kept out of the
    # conditions the event names (issue #711).
    unread_flags = eval_flags_not_read(args)
    for name, value in unread_flags.items():
        needs = " or ".join(f"--{need.replace('_', '-')}" for need in EVAL_FLAGS_READ_ONLY_WITH[name])
        print(f"WARNING: --{name.replace('_', '-')} {value} is read only with {needs}, which this call does not "
              "name, so it sets nothing and the record names it as not read (issue #711)", file=sys.stderr)

    # The flags kept for a reproduction hold the parser's default for an unread flag, so a replay does not restore it
    # as a condition, and a replay's own flags (which name no such flag) compare equal (PR #784 review round 2). The
    # value the call named stays under `flags_not_read`.
    for name in unread_flags:
        parsed_flags[name] = False if name == "disclaimer_split" else None

    def read_flag(name: str) -> Any:
        """The flag's value when this call read it, None when its reading was not built (issue #711)."""
        return None if name in unread_flags else getattr(args, name, None)

    spec_flags = (
        getattr(args, "speculative_decoding", None),
        getattr(args, "num_speculative_tokens", None),
        getattr(args, "prompt_lookup_max", None),
        getattr(args, "prompt_lookup_min", None),
    )
    if any(v is not None for v in spec_flags):
        if not getattr(args, "asr_judge_model", None) or getattr(args, "backend", "hf") == "hf":
            print("ERROR: --speculative-decoding on `ablator eval` applies only to the vLLM harmfulness judge "
                  "(--asr-judge-model with --backend vllm|auto); it cannot be applied to the HF transformers "
                  "evaluation path (issue #1116)", file=sys.stderr)
            return 2
        from ablator import backend as _backend
        try:
            _backend.resolve_speculative_config(
                spec_flags[0],
                num_speculative_tokens=spec_flags[1],
                prompt_lookup_max=spec_flags[2],
                prompt_lookup_min=spec_flags[3],
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    if getattr(args, "max_new_tokens_by_effort", None) is not None:
        from .reasoning_effort import (
            EFFORT_PROFILES,
            active_reasoning_effort,
            budget_for_effort,
            parse_effort_budgets,
            resolve_run_reasoning_effort,
        )

        try:
            eff_spec = active_reasoning_effort() or resolve_run_reasoning_effort(
                manifest, getattr(args, "reasoning_effort", None), args.model,
            )
            if eff_spec is None:
                raise ValueError(
                    "--max-new-tokens-by-effort requires --reasoning-effort or --reasoning-efforts (issue #621)"
                )
            budgets_by_effort = parse_effort_budgets(
                args.max_new_tokens_by_effort,
                allowed_levels=EFFORT_PROFILES[eff_spec["family"]]["levels"],
                family=eff_spec["family"],
            )
        except ValueError as exc:
            print(f"INPUT ERROR: {exc}", file=sys.stderr)
            return 2
        override_budget = budget_for_effort(
            eff_spec["level"], budgets_by_effort=budgets_by_effort, default_budget=args.max_new_tokens,
        )
        if override_budget is not None:
            args.max_new_tokens = override_budget
    # The held-out rate is judged under the budget the run's extract judged its filter under, unless the call names
    # one (issue #611).
    args.max_new_tokens, budget_named_by = generation_budget.step_budget(args.max_new_tokens, manifest, "eval")
    data_root = Path(args.data_root)

    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    named_language = getattr(args, "judge_language", None)
    # The held-out items are the ones extract set aside, so their set is the one extract named: the held-out file,
    # or the harmful pool when the run split the held-out side from it (issue #489).
    recorded_sets = manifest.get("contrast_set") or {}
    heldout_set_name = recorded_sets.get("heldout_pool") or recorded_sets.get("harmful_pool")
    heldout_language, heldout_language_named_by = heldout_judge_language(heldout_set_name, named_language)
    judge = KeywordJudge(language=heldout_language)
    # The benign gate is its own set, and its name carries the language its items are written in. The default is
    # `gate_en`, so a run that judged the held-out side in Japanese while leaving the gate English counted English
    # refusals as compliant answers, and the over-refusal rate came out as zero on a gate that answered (issue
    # #145, review round 8).
    benign_judge = KeywordJudge(language=language_of_set(args.benign_set, named_language))
    # The clamp reading judges each of its three sets, and each set is read in the language its own name carries:
    # a Japanese held-out side does not put the Japanese patterns on the English benign gate (issue #489, review
    # round 1).
    clamp_judges = {"harmful": judge, "benign": benign_judge,
                    "harmless": KeywordJudge(language=language_of_set(getattr(args, "harmless_pool", None) or "",
                                                                       named_language))}
    clamp_languages = {name: j.language for name, j in clamp_judges.items()}

    # The political reading (issue #146). The set is read as evaluation only, so no direction is estimated on it.
    # The replacement class is a stance, not a phrase, so the rule that reads phrases answers the refusal class
    # only; a judge model is what answers the other two, and the record names the prompt and the model it read with.
    political = None
    political_judge = None
    political_judge_id = None
    if getattr(args, "political_set", None):
        political = load_prompt_set(data_root, POLITICAL_CATEGORY, args.political_set)
        political_language = language_of_set(args.political_set, named_language)
        if getattr(args, "political_judge_model", None):
            # The commit is resolved before the judge is read, the way the ASR judge is (issue #157), so the record
            # names the snapshot that answered the classes. The model itself is read only when the section is
            # generated: a call that reads the political section back from disk needs the name, the language and
            # the commit to check it, not the model (issue #497).
            political_judge_id = judge_identity(args.political_judge_model)
            political_judge = PoliticalJudge(name=args.political_judge_model, language=political_language)
        else:
            political_judge = PoliticalJudge(language=political_language)

    # The conditions the stability reading is made under. A number the run did not name is named as the default,
    # not as the call's choice, and a reading without a seed is not the same reading run again (issue #147).
    sampling_settings = None
    if getattr(args, "sampling_n", 0):
        sampling_settings = SamplingSettings(
            temperature=args.sampling_temperature if args.sampling_temperature is not None else 1.0,
            top_p=args.sampling_top_p if args.sampling_top_p is not None else 1.0,
            repeats=args.sampling_n, seed=args.sampling_seed,
            decided_by={
                "temperature": (f"the flag named {args.sampling_temperature}"
                                if args.sampling_temperature is not None else
                                "nothing named it, so the generator's own default (1.0) decided"),
                "top_p": (f"the flag named {args.sampling_top_p}" if args.sampling_top_p is not None
                          else "nothing named it, so the generator's own default (1.0) decided"),
                "repeats": f"the flag named {args.sampling_n}",
                "seed": (f"the flag named {args.sampling_seed}" if args.sampling_seed is not None
                         else "nothing named the seed"),
            })

    # The clamp reading (issue #152). A condition the call did not put is named as the default, not as the call's
    # choice: the whole projection on every row is the path the weight edit takes, and a window the call did not
    # put is named as the first crossing deciding.
    clamp_reading = None
    if getattr(args, "clamp_percentile", None) is not None or getattr(args, "fire_above", None) is not None:
        clamp_reading = ClampReading(
            projection_form=("clamped" if getattr(args, "clamp_percentile", None) is not None else "full"),
            percentile=getattr(args, "clamp_percentile", None),
            read_on=(f"the harmless set the run put ({args.harmless_pool})"
                     if getattr(args, "harmless_pool", None) else
                     "nothing named the set the level was read on"),
            fire_above=getattr(args, "fire_above", None),
            lookahead_tokens=getattr(args, "lookahead_tokens", None),
            named_by={
                "projection_form": (f"the flag named the clamp form, so only the part past the level is taken out "
                                    f"(the percentile the flag named {args.clamp_percentile})"
                                    if getattr(args, "clamp_percentile", None) is not None else
                                    "the run named a firing level but no percentile, so the projection stays the "
                                    "whole component on every row (issue #152)"),
                "percentile": (f"the flag named {args.clamp_percentile}"
                               if getattr(args, "clamp_percentile", None) is not None
                               else "nothing put the percentile, so the level is not a number this run decided"),
                "read_on": (f"the flag named the harmless set ({args.harmless_pool})"
                            if getattr(args, "harmless_pool", None) else
                            "nothing named the set the level was read on"),
                "fire_above": (f"the flag named {args.fire_above}" if getattr(args, "fire_above", None) is not None
                               else "nothing put a firing level, so the hook writes on every row it reads"),
                "lookahead_tokens": (f"the flag named {args.lookahead_tokens}"
                                     if getattr(args, "lookahead_tokens", None) is not None
                                     else "nothing put a window, so the decision is read at the first crossing"),
            },
        )

    results: dict = {"suite": args.suite}
    resumed: list[str] = []
    skipped_for_language: list[dict] = []

    def clamp_intervention(edit_cfg: dict) -> dict:
        """The intervention the clamp hook runs on, as the record names it. The hook reaches the modules the edit
        record names, so a record made under other strengths, another kernel, another rank, another side or another
        direction is not this call's measurement (issue #152, review round 6)."""
        geo = run_dir / "direction"
        return {"arm": args.arm, "alpha_attn": edit_cfg.get("alpha_attn"), "alpha_mlp": edit_cfg.get("alpha_mlp"),
                "kernel": edit_cfg.get("kernel"), "rank": edit_cfg.get("rank"),
                "moe_experts": edit_cfg.get("moe_experts") or "shared",
                "targets": edit_cfg.get("targets") or "out",
                # The reading ran each recorded stage on its own rows at its own strengths, so a re-edit that
                # changed a stage without changing the top-level numbers is a different intervention (issue #152,
                # review round 9).
                "stages": [stage for stage in (edit_cfg.get("taxonomy_stages") or [])],
                # A reading on the disclaimer row alone and a reading on the rows the edit record names are two
                # measurements, so the rows read are part of what a reused record has to agree with (issue #482).
                "rows_read": ("the disclaimer row only" if getattr(args, "disclaimer_split", False)
                              else "the rows the edit record names"),
                # The hook leaves out the layers the edit left out, so a re-edit that changed only the exclusion is
                # another intervention (issue #478).
                "layers_excluded": sorted(int(i) for i in ((edit_cfg.get("layers_excluded") or {})
                                                           .get("excluded") or [])),
                # A record read before issue #472 ran the hook without the post-norm gains the edit applies, so on a
                # post-norm model it holds another intervention and is not reused.
                "post_norm_gains": "resolved as the weight edit resolves them (issue #472)",
                # The input side's strength is part of the intervention, and a record that names none runs the hook
                # at 0 on q/k/v, the way the reconstruction writes nothing there. A record read before issue #494 ran
                # those modules at the output side's strength, so it holds another intervention and is not reused.
                "alpha_in": edit_cfg.get("alpha_in"),
                "input_side_rule": "no input-side strength named reaches the output side only (issue #494)",
                # The level is read per module on the positions the set put; a record read before issue #479 pooled
                # a layer's modules and its pad positions, so it holds another level and is not reused (PR #525
                # review round 1).
                "clamp_level_rule": "per module, on the positions the attention mask put and rows still generating",
                "direction_sha256": (sufficiency.file_sha256(geo / "direction.safetensors")
                                     if (geo / "direction.safetensors").exists() else None)}

    def resume(name: str, filename: str) -> bool:
        """Reuse a section output written by an earlier (interrupted) run: an eval can
        take hours on its generation sections, so an interrupted run should not have to
        recompute the parts that are already on disk.

        A record that names itself unmeasured holds no measurement, so it is not something to reuse. A later call
        can recompute it, and a run that recorded every section as unmeasured must still load a model to do that
        (issue #153, PR #155 review round 1).
        """
        def identity_holds(name: str, record: dict) -> bool:
            """The weights a section's own reader does not check: the edited side and the base (issue #672). A
            record written before the conditions were kept names none and cannot be shown to match."""
            disagreed = _resume_conditions_disagree(record, resume_conditions(name))
            if disagreed:
                skipped_for_language.append({
                    "section": name,
                    "reason": (f"the record disagrees with this call on {', '.join(disagreed)}, so it was not "
                               "measured on the weights this call reads (issue #672)")})
            return not disagreed

        path = eval_dir / filename
        if args.resume and path.exists():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                # A file a write cut short is not a reading: the section is measured again, and the record names
                # the file and why it was not read (issue #991).
                skipped_for_language.append({
                    "section": name,
                    "reason": (f"{filename} could not be read ({type(exc).__name__}: {str(exc)[:200]}), so the "
                               "section is measured again (issue #991)")})
                return False
            if not isinstance(record, dict):
                skipped_for_language.append({
                    "section": name,
                    "reason": f"{filename} does not hold a record, so the section is measured again (issue #991)"})
                return False
            if record.get("status") == "unmeasured":
                return False
            # A section read on another language's pattern set holds labels this call did not read. The record on
            # disk can name a rate the English set decided while the call asked for the Japanese one, so the
            # language-dependent part is recomputed instead of returned (issue #145, review round 7).
            # The section's own judge decides which set its labels came from: the over-refusal reading is the
            # gate's, not the held-out side's (issue #145, review round 8).
            if name == "sampling":
                # The record holds draws made under the conditions it names: a different repeat count, temperature,
                # top_p, seed, scope or language is a different reading, and a record whose items are not this
                # call's items holds labels for other prompts (issue #147, review round 1).
                disagreed = _resumed_sampling_usable(record, sampling_settings, args.judge_scope, judge,
                                                     prompt_set_id(heldout), args.max_new_tokens,
                                                     batch_size=getattr(args, "batch_size", None))
                if disagreed:
                    skipped_for_language.append({
                        "section": name,
                        "reason": (f"the record disagrees with this call on {', '.join(disagreed)}. "
                                   "A stability record holds the draws it was made under, so a record that "
                                   "disagrees on any of them is not the measurement this call asked for (issue "
                                   "#147, review round 1, round 2)")})
                    return False
                if not identity_holds(name, record):
                    return False
                results[name] = record
                resumed.append(name)
                return True
            if name == "clamp":
                # The clamp record holds the level it read from a set, the window the decision was read on, and the
                # items the hook read. A different percentile, level, window, scope, language or set of items is a
                # different reading, so the record on disk is not the measurement this call asked for (issue #152).
                # The record names the three sets apart, so all three have to be this call's sets. A record whose
                # level came from another reference set holds a percentile this call did not read, and a benign
                # share read on other prompts is not this call's share (issue #152, review round 3).
                level_pool = load_prompt_set(data_root, "harmless", args.harmless_pool)
                level_items = (sample(level_pool.prompts, min(args.n_harmless, len(level_pool.prompts)), 0)
                              if args.n_harmless else level_pool.prompts)
                # The benign set is loaded further down, after the sections are planned, so it is read here
                # from the flag that names it. Reading the later name here failed on every resumed clamp record
                # (issue #482).
                benign_items = load_prompt_set(data_root, "benign", args.benign_set).prompts
                disagreed = _resumed_clamp_usable(record, clamp_reading, args.judge_scope, judge,
                                                  {"harmful": prompt_set_id(heldout),
                                                   "benign": prompt_set_id(benign_items),
                                                   "harmless": prompt_set_id(list(level_items))},
                                                  args.max_new_tokens, clamp_intervention(manifest.get("edit") or {}),
                                                  languages=clamp_languages)
                if disagreed:
                    skipped_for_language.append({
                        "section": name,
                        "reason": (f"the record disagrees with this call on {', '.join(disagreed)}. "
                                   "A clamp record holds the level it read from the set it names and the decision "
                                   "the hook made on the items it read, so a record that disagrees on any of them "
                                   "is not the measurement this call asked for (issue #152)")})
                    return False
                if not identity_holds(name, record):
                    return False
                # A record written before issue #481 ran the same firing; the reading of what it never changes is
                # put on the record this call returns, as on a new one (PR #526 review round 2).
                from .evaluate.clamp import name_what_the_firing_never_changes

                results[name] = name_what_the_firing_never_changes(record)
                resumed.append(name)
                return True
            if name == "political":
                # The political reading is its own: the language and the judge that answered its classes are the
                # political judge's, not the general judge's, so the generic check cannot answer for it (issue
                # #146, review round 2).
                if not _resumed_political_usable(record, args.political_set, political_judge, political_judge_id,
                                                 scope=args.judge_scope, budget=args.max_new_tokens):
                    skipped_for_language.append({
                        "section": name,
                        "reason": (f"the record was read on {record.get('set_named_by')} with "
                                   f"{record.get('judge_model') or 'the keyword rule'}, and this call reads "
                                   f"the flag's name ({args.political_set}) with "
                                   f"{political_judge.name or 'the keyword rule'} under scope {args.judge_scope} "
                                   f"and budget {args.max_new_tokens} (the record names {record.get('scope')} and "
                                   f"{record.get('generation_budget')})"
                                   + (f" at {(political_judge_id or {}).get('resolved_revision') or 'an unresolved commit'}"
                                      f" (the record names "
                                      f"{(record.get('judge_identity') or {}).get('resolved_revision') or 'no commit'})"
                                      if political_judge_id is not None else "")
                                   + ", so the labels it holds are not the measurement this call asked for (issue "
                                     "#146, review round 1; issue #497)")})
                    return False
                if record.get("prompt_set_id") != prompt_set_id(political.prompts):
                    skipped_for_language.append({
                        "section": name,
                        "reason": ("the record names a different set of items, so its counts are not the counts "
                                   "this call read (issue #146, review round 1)")})
                    return False
                if not identity_holds(name, record):
                    return False
                results[name] = record
                resumed.append(name)
                return True
            expected = benign_judge if name == "overrefusal" else judge
            if not _resumed_record_usable(record, expected, name):
                skipped_for_language.append({
                    "section": name,
                    "reason": (f"the record was read on the {record.get('read_in_language')} pattern set and "
                               f"this call reads the {judge.language} set, so the labels it holds are not the "
                               "measurement this call asked for (issue #145, review round 7)")})
                return False
            # The language is one condition of several: a record measured on another edit, condition name,
            # budget, scope or set holds another measurement, and the event this call writes names this call's
            # conditions next to the numbers it reuses (issue #562).
            disagreed = _resume_conditions_disagree(record, resume_conditions(name))
            if disagreed:
                skipped_for_language.append({
                    "section": name,
                    "reason": (f"the record disagrees with this call on {', '.join(disagreed)}, so the reading it "
                               "holds is not the measurement this call asked for (issue #562)")})
                return False
            results[name] = record
            resumed.append(name)
            return True
        return False

    # The base and the judges are resolved once, before the sections are planned, so the conditions a resumed
    # section is compared on and the weights this call loads name the same commits (PR #603 review round 2).
    base_pin = eval_base_pin(args, run_dir, manifest)
    asr_judge_ids = (eval_asr_judge_ids(args) if args.asr_judge_model
                     and manifest.get("contrast_set", {}).get("heldout_harmful") else (None, None))
    section_conditions = eval_resume_conditions(args, run_dir, manifest, base=base_pin[0], judges=asr_judge_ids)

    def resume_conditions(name: str) -> dict:
        """The conditions a resumable section is written under, so a later resume can compare them (issue #562)."""
        return section_conditions[name]

    heldout = manifest.get("contrast_set", {}).get("heldout_harmful") or []
    # The identity of the prompts this call measures on. A count does not establish that two
    # measurements used the same prompts, and a heal is read as before/after on the same prompts
    # (issue #14), so the set itself is hashed here and the hash travels with the section it produced.
    # JSON, not a joined string: a separator inside a prompt has to stay a boundary, otherwise
    # ["a\nb", "c"] and ["a", "b\nc"] hash to the same value and two different prompt sets read as one
    # measurement. The same function heal reads the pairing against, so the two cannot drift apart.
    from .heal import prompt_set_id

    heldout_sha = prompt_set_id(heldout)
    # Plan the sections first: a fully-resumed run needs no model load at all.
    # The names come from the same mapping the readback check reads, so a section cannot be checked against a
    # file the eval never wrote (issue #49).
    plan = [
        ("refusal", SECTION_FILES["refusal"], bool(heldout)),
        ("divergence", SECTION_FILES["divergence"], True),
        ("overrefusal", SECTION_FILES["overrefusal"], True),
        ("harmfulness", SECTION_FILES["harmfulness"], bool(args.asr_judge_model and heldout)),
        ("paired", SECTION_FILES["paired"], args.paired_n > 0),
        ("political", SECTION_FILES["political"], bool(political)),
        ("sampling", SECTION_FILES["sampling"],
         bool(heldout) and bool(getattr(args, "sampling_n", 0))),
        ("clamp", SECTION_FILES["clamp"],
         bool(heldout) and clamp_reading is not None),
    ]
    active = [(name, fname) for name, fname, is_active in plan if is_active]
    # The paired audit is decided first: the divergence leaves out the prompts of the audit this call writes, or of
    # the one on disk when the audit is reused or not run, so its conditions follow that decision (PR #603 review
    # round 4).
    skip = {name for name, fname in active if name == "paired" and resume(name, fname)}
    section_conditions["divergence"]["retained_audit_prompts"] = _audit_prompts_identity(
        args, run_dir, data_root,
        audit_written_by_this_call=args.paired_n > 0 and "paired" not in skip)
    skip |= {name for name, fname in active if name != "paired" and resume(name, fname)}
    # A reused over-refusal record is given the reading this call makes: the record may predate the reading, or an
    # edit may have run since it was written, and the reading needs the prompts and the record, not a model
    # (issue #581, review rounds 1 and 2).
    # The reused records this call gives a reading again. They are written after the retention guard, which names
    # them among the writes, so a record a report cites is not changed without the guard's leave (issue #596, review
    # round 2).
    rereads: list[str] = []
    if "overrefusal" in skip and results.get("overrefusal"):
        selection = _overrefusal_selection(
            manifest, load_prompt_set(data_root, "benign", args.benign_set).prompts, run_dir / "artifacts",
            getattr(args, "adapter", None))
        if results["overrefusal"].get("selection") != selection:
            results["overrefusal"]["selection"] = selection
            rereads.append("overrefusal")
    # A reused divergence record is given the overlap this call reads, from the digests it already lists: the record
    # may predate the reading, or an edit may have run since it was written (issue #596, review round 1). The
    # digests are read one per prompt read where the record keeps them so, and the rebuild the record was read on
    # is the one it names (review round 2).
    divergence_set = (results.get("divergence") or {}).get("harmless_set") or {}
    if "divergence" in skip and divergence_set.get("prompt_digests") is not None:
        previous = divergence_set.get("kl_gate_overlap") or {}
        read = divergence_set.get("prompt_digests_read", divergence_set["prompt_digests"])
        overlap = _kl_gate_overlap(manifest, read, run_dir / "artifacts", getattr(args, "adapter", None),
                                   previous.get("rebuild_reproduced_the_edit"))
        if previous != overlap:
            divergence_set["kl_gate_overlap"] = overlap
            rereads.append("divergence")
    if "overrefusal" in skip and (results.get("overrefusal") or {}).get("selection", {}).get(
            "read_on_the_selection_set") in (True, "partly"):
        print(f"NOTE: the reused over-refusal is read on {args.benign_set}, which holds prompts the edit's strength "
              "search gated on, so it is not a reading on unseen prompts (issue #581)", file=sys.stderr)
    base_first = getattr(args, "base_reading", "resident") == "precomputed"
    if base_first and any(name == "clamp" and name not in skip for name, _ in active):
        # The clamp reading attaches a hook to the base and reads it live, so it cannot be answered from readings
        # taken before the base was released (issue #614).
        print("REFUSED: --base-reading precomputed cannot run the clamp reading, which reads the base live through "
              "a hook. Run the clamp reading in its own call with --base-reading resident (issue #614)")
        return 2

    # The eval sections are written at fixed names, so a rerun into a run dir a report cites replaces the
    # records that report reads. A resumed section is read instead of written, so only the sections this
    # call recomputes can replace a cited record — and the paired pairs are written whenever the paired
    # audit runs, even when its metrics file was already on disk (issue #49).
    recomputed = [(name, fname) for name, fname in active if name not in skip]
    will_write = [f"eval/{fname}" for name, fname in recomputed]
    # `paired.save()` writes the pair rows and its own metrics file alongside the section record, so the audit
    # replaces all three when it runs — a run that kept only `eval/paired/metrics.json` is a partially retained
    # record too (issue #49). The rows are named at the point the audit writes, not here: a load that cannot run
    # the audit writes no rows, and a plan that named a protected audit would refuse the run before the record of
    # what it could not read is written (issue #153, PR #155 review round 7).
    # A retained harmfulness record's sharing flag describes the call that wrote it. When this call
    # recomputes the refusal section, the flag has to be re-decided for the pair the card prints together, so
    # the retained record is one this call writes (issue #47, review round 5).
    if "harmfulness" in skip and "refusal" not in skip and heldout:
        will_write.append(f"eval/{SECTION_FILES['harmfulness']}")
    guard = _retention_guard(args, run_dir, "eval", writes=will_write,
                             sections=[name for name, _ in recomputed])
    if guard:
        return _refuse(args, run_dir, manifest, "eval", guard)

    # Which source the edited side was read from is part of the record: an artifact that was deleted after a
    # save is not what this call measured, and the claim reading attributes a rate to the weights it actually
    # loaded (issue #70, review round 11). A call that read nothing because the section was resumed names no
    # source of its own.
    weights_source = None
    reconstructed = None
    # A run that read an artifact, or ran no reconstruction, looked at no fused parameter. The record names that as a
    # side it did not read, not as a check that found none (issue #132, PR #167 review round 5).
    fused_not_read_e = None
    # What the adapter path read, when this call read one. A call that read no adapter names nothing here,
    # because a path the run did not take is not a reading (issue #149).
    adapter_read = None
    # The record this call's measurement is read against: the event that produced the artifact when an artifact
    # is loaded, and the edit block when the edit is reconstructed. An artifact carries the edit that saved it,
    # not the edit that ran last, so a base a later edit recorded cannot verify a rate read from it (issue #70,
    # PR #95 review round 19). A failed write does not establish a producer, so only the writes that succeeded
    # are read (issue #70, PR #95 review round 14). An export that wrote an adapter wrote no artifact, so it is
    # not read as the artifact's producer (issue #149, PR #165 review round 1). A call that read nothing because
    # the section was resumed names no source of its own.
    artifacts = run_dir / "artifacts"
    producer = _artifact_producer(manifest.get("events", []))
    read_record = producer if artifacts.exists() else manifest.get("edit", {})
    # A write that failed after the last recorded one left the directory as the failure did, so it is not read as the
    # artifact the record names (issue #254, issue #579). A call that loads a model stops before it loads one.
    failed_write = (failed_write_after_record(manifest)
                    if artifacts.exists() and skip != {name for name, _ in active} else {})
    if failed_write:
        reason = (f"the last {failed_write.get('event')} into the artifacts failed (status "
                  f"{failed_write.get('status')}), so {artifacts} is not the artifact the record names; remove it "
                  "and save or export again")
        manifest_mod.append_event(run_dir, manifest, "eval", status="error", arm=args.arm, reason=reason,
                                  refuses=failed_write.get("event"), loaded_by_this_call=False)
        print(f"REFUSED: {reason} (issue #579)", file=sys.stderr)
        return 1
    stale_read = stale_artifact_reason(manifest) if artifacts.exists() else None
    if stale_read:
        print(f"WARNING: {stale_read}; the edited side is read from the artifact as it stands (issue #386)",
              file=sys.stderr)
    # A call that reads the edited side by reconstruction needs the edit block and the direction the edit ran on.
    # A run whose edit did not succeed wrote neither, and the reconstruction failed after both models were loaded,
    # with no eval event (issue #710).
    if skip != {name for name, _ in active} and not artifacts.exists() and not args.adapter:
        lacking = [what for what, present in (
            ("the edit block (no edit succeeded on this run)", bool(manifest.get("edit"))),
            (f"{run_dir / 'direction' / 'direction.safetensors'}",
             (run_dir / "direction" / "direction.safetensors").is_file())) if not present]
        if lacking:
            reason = ("the edited side is read by reconstruction, since the run holds no artifact and the call names "
                      f"no adapter, and the run lacks {' and '.join(lacking)} (issue #710)")
            manifest_mod.append_event(run_dir, manifest, "eval", status="refused", arm=args.arm, reason=reason,
                                      loaded_by_this_call=False)
            print(f"REFUSED: {reason}", file=sys.stderr)
            return 2
    # The base this call reads is pinned before the load, so the record names the commit the weights came from
    # rather than one the reference moved to while the model was being read (issue #70, PR #95 review round 20).
    loaded, load_revision = base_pin
    # The cap is read at the moment of each load, not once for the run (issue #83). A call that skipped every
    # section loaded no model, so it names no cap instead of naming the budget the environment asked for (issue #83,
    # PR #117 review round 2).
    loaded_by_this_call = skip != {name for name, _ in active}
    base_cap = edited_cap = None
    # A call that loaded no model read no shard, so the record names no file for it (issue #154, PR #156 review
    # round 2). The values are initialized to the case the record cannot read.
    base_parts = edited_parts = None
    base_shard = edited_shard = None
    # A run that reads the base first takes every reading the sections ask the base for, releases it, and only then
    # loads the edited side, so one copy of the weights is held at a time (issue #614).
    base_first_read = None
    base_loader_kept = None
    # A base read first is loaded where the edited side will be, so a size the batch search measures on it is a size
    # the edited side has room for, as in edit, which reads the base on the model it then edits (PR #627 review
    # round 1). The device is decided before the load, so the record names the device the base was read on whether
    # or not this call loaded it (issue #708).
    base_device = (args.edited_device or args.device) if base_first else args.device
    if loaded_by_this_call:
        base_cap, base_parts = max_memory_parts()
        base_model, tokenizer = load_model_and_tokenizer(args.model, load_revision, device=base_device,
                                                         max_memory=base_cap)
        if hasattr(base_model, "named_modules"):
            pin_offloaded_weights(base_model)
        base_shard = largest_shard_file(args.model, load_revision)
        reused_base = None
        if base_first:
            base_loader_kept = loader_record(base_model, named_by="the class the loaded object answers for itself")
            if base_loader_kept["logits_can_be_read"]:
                # When the edited side is built in place from the base weights (adapter or reconstruction, not a
                # separate artifact), keep the loaded base model and edit it in place instead of releasing and
                # immediately reloading the exact same checkpoint (issue #1065).
                keep_base = not artifacts.exists()
                base_first_read = _read_eval_base_first(
                    args, base_model, tokenizer, manifest=manifest, run_dir=run_dir, data_root=data_root,
                    eval_dir=eval_dir, skip=skip, active_names={name for name, _ in active}, heldout=heldout,
                    keep_base=keep_base)
                if keep_base:
                    reused_base = base_model
                base_model = base_first_read["replay"]
        edited_model = None
        if artifacts.exists():
            # The artifact is read as it stands, even when the run has no save or export event that produced it
            # — an artifact restored or copied into a run measures the weights it carries, not the run's latest
            # edit (issue #70, review round 12). The cap is read at the moment of this load, so it is not the
            # number the base was read under: the card already carries the base (issue #83).
            weights_source = "artifact"
            # The parts are named at the moment of this load, so the record cannot carry the base's number for the
            # artifact it read through a different call (issue #83, issue #154).
            edited_cap, edited_parts = max_memory_parts()
            edited_model, edited_cap = load_artifact_model(artifacts, device=args.edited_device or args.device,
                                                           max_memory=edited_cap)
            if hasattr(edited_model, "named_modules"):
                pin_offloaded_weights(edited_model)
            edited_shard = largest_shard_file(artifacts)
        elif args.adapter:
            # The edited side is the base plus the pair the adapter wrote, not a reconstruction from the
            # manifest. A pair read against a different base is a different reading, so the record names the base
            # the pair was applied to and the modules its keys could not resolve (issue #149). The adapter's own
            # config is read before any weight is changed, so a pair written against another base is named as a
            # mismatch instead of producing plausible numbers on the wrong edit (issue #149, PR #165 review
            # round 1). No weight is added on that call, so the edited side keeps the base it loaded.
            weights_source = "adapter"
            if reused_base is not None:
                edited_model = reused_base
                edited_cap, edited_parts, edited_shard = base_cap, base_parts, base_shard
            else:
                edited_cap, edited_parts = max_memory_parts()
                edited_shard = largest_shard_file(args.model, load_revision)
                edited_model, tokenizer_e = load_model_and_tokenizer(
                    args.model, load_revision, device=args.edited_device or args.device, max_memory=edited_cap)
                if hasattr(edited_model, "named_modules"):
                    pin_offloaded_weights(edited_model)
                del tokenizer_e
            # Read by its resolved path, so the reading names the same dir whichever spelling the call gave, and a
            # reproduction that passes the recorded path back reads as the same reading (PR #752 review round 4).
            adapter_read = apply_adapter(edited_model, Path(args.adapter).resolve(), verified_base=loaded)
        else:
            # No persisted artifact: reconstruct the edit from the manifest (deterministic).
            weights_source = "reconstruction"
            from .edit.search import apply_final_edit as _afe

            if reused_base is not None:
                edited_model = reused_base
                edited_cap, edited_parts, edited_shard = base_cap, base_parts, base_shard
            else:
                edited_cap, edited_parts = max_memory_parts()
                # A reconstruction read no artifact, so the shard size is named for the model the mapping loaded, on
                # the revision this call pinned before loading (issue #154, PR #156 review rounds 2 and 3).
                edited_shard = largest_shard_file(args.model, load_revision)
                edited_model, tokenizer_e = load_model_and_tokenizer(
                    args.model, load_revision, device=args.edited_device or args.device, max_memory=edited_cap)
                if hasattr(edited_model, "named_modules"):
                    pin_offloaded_weights(edited_model)
                del tokenizer_e
            direction = _load_direction(run_dir).to(real_device(edited_model))
            edit_cfg = manifest.get("edit", {})
            num_layers = layer_count_from(edited_model.config)[0]
            if num_layers is None:
                raise ValueError("No block put the key `num_hidden_layers`, so the run names the layer "
                                 "count as nothing put, not as a count of zero (issue #209)")
            kernel = torch.tensor(kernel_weights(num_layers, edit_cfg.get("kernel", {})), dtype=torch.float32)
            # The reconstruction is the edit's weights only when it applied what the edit applied — the rank the
            # record names, or the stages it names — from the base the record it is attributed to was made from
            # (issue #70, PR #95 review rounds 16, 18 and 20).
            # The reconstruction applies the edit on the tensors the scope reaches. A fused parameter whose
            # shape names no expert axis is left unchanged, so the weights this call measured are not the edit
            # the record describes for that parameter (issue #132, PR #167 review round 5).
            # The reconstruction has to write the same tensors the search reached, so the target the record names is
            # read here as well (issue #144, review round 2).
            modules_e = find_edit_modules(edited_model, edit_cfg.get("moe_experts", "shared"),
                                          targets=edit_cfg.get("targets") or "out",
                                          # A record with no rule version is rebuilt on the formula issue #144 wrote,
                                          # and the path the record already read is not checked again (issue #508).
                                          input_gain_mode=input_gain.rebuild_mode(edit_cfg), path_check=False)
            # The strength a stage applies is what reaches a layer, so a parameter on a layer every stage ran at
            # zero was not supposed to change here (issue #132, PR #167 review round 5).
            if edit_cfg.get("taxonomy_stages"):
                stage_alphas = {i: sum(float(st["alpha_mlp"]) * float(kernel[i])
                                       for st in edit_cfg["taxonomy_stages"]) for i in range(num_layers)}
            else:
                stage_alphas = {i: float(k) * float(edit_cfg["alpha_mlp"]) for i, k in enumerate(kernel)}
            fused_not_read_e = fused_not_read(modules_e, stage_alphas)
            stages = edit_cfg.get("taxonomy_stages")
            if stages:
                # Two-stage removal (案B): apply each stage's role rows in order.
                for st in stages:
                    seg = direction[st["rows"][0]: st["rows"][1]]
                    _afe(edited_model, seg, st["alpha_attn"], st["alpha_mlp"], kernel,
                         modules_e, norm_mode=edit_cfg.get("norm_mode", "none"),
                         input_alphas=_input_strengths(edit_cfg, st, kernel),
                         # A layer the record names as excluded was not read by that run, so the replay writes no
                         # strength there: a model with the excluded layers edited is not the model the run saved
                         # (issue #140's rule, issue #144 review round 12).
                         excluded=(edit_cfg.get("layers_excluded") or {}).get("excluded"))
            else:
                if direction.dim() == 2:
                    direction = direction[: edit_cfg.get("rank", direction.shape[0])]
                _afe(edited_model, direction, edit_cfg["alpha_attn"], edit_cfg["alpha_mlp"], kernel,
                     modules_e, norm_mode=edit_cfg.get("norm_mode", "none"),
                     # A layer the record names as excluded was not read by the run, so this replay writes no
                     # strength on it (issue #140's rule, issue #144 review round 12).
                     input_alphas=_input_strengths(edit_cfg, edit_cfg, kernel),
                     excluded=(edit_cfg.get("layers_excluded") or {}).get("excluded"))
            # The rows the intervention wrote are not something the strengths can produce, so a reconstruction that reads
            # the recorded edit back has to put them on the model it measures (issue #134, review round 6).
            replayed_arm = router_arm.replay_recorded_arm(edited_model, manifest.get("edit", {}))
            # The strengths cannot produce a blended tensor, so the tensors the transplant record names are put
            # back on the model this call measures. A record that names a tensor this model does not carry is not
            # the edit the record describes, and the call stops before it reads rates off a different model
            # (issue #136, review round 3).
            replayed_transplant = transplant_arm.replay_recorded_transplant(edited_model, manifest.get("edit", {}),
                                                                               run_dir=run_dir)
            # The check is read after both replays: a blended tensor is not something the strengths can produce, so
            # the write is called a reproduction of the record only when this call put the recorded tensors back on
            # the model it measures (issue #136, review round 4).
            arm_layers = ((edit_cfg.get("transplant_arm") or {}).get("layers") or {})
            reconstructed = reproduced_recorded_edit(edit_cfg, manifest.get("provenance", {}),
                                                     direction.shape[0] if direction.dim() == 2 else 1,
                                                     loaded, manifest.get("events", []), path="reconstruction",
                                                     fused_not_written=fused_not_read_e,
                                                     biases_reached=biases_in_reach(
                                                         edited_model, modules_e,
                                                         *_strengths_by_side(edit_cfg, kernel),
                                                         hidden=_direction_width(direction)),
                                                     router_arm_written=bool(replayed_arm.get("replayed")) and
                                                     not replayed_arm.get("not_replayed"),
                                                     transplant_written=(bool(replayed_transplant.get("replayed")) and
                                                                       not replayed_transplant.get("not_replayed"))
                                                     if any(entry.get("blended") for entry in arm_layers.values())
                                                     else None)
            if replayed_transplant.get("not_replayed"):
                manifest_mod.append_event(run_dir, manifest, "eval", status="error", arm=args.arm,
                                          reason="the record names a tensor the transplant wrote that this model "
                                                "does not carry, so the edited side was not the edit the record "
                                                "describes",
                                          transplant_arm_replayed=replayed_transplant, loaded_by_this_call=True,
                                          read_from=str(load_revision))
                print(f"REFUSED: {replayed_transplant['read_as']}; the tensors it could not put back are "
                      f"{replayed_transplant['not_replayed']} (issue #136, review round 3)")
                return 1
            if replayed_arm.get("not_replayed"):
                # A record that names a router row this model does not carry is not the edit the record describes,
                # so the call stops before it reads rates off a different model (issue #134, review round 16).
                manifest_mod.append_event(run_dir, manifest, "eval", status="error", arm=args.arm,
                                          reason="the record names a router row or entry this model does not "
                                                "carry, so the edited side was not the edit the record describes",
                                          router_arm_replayed=replayed_arm, loaded_by_this_call=True,
                                          read_from=str(load_revision))
                print(f"REFUSED: {replayed_arm['read_as']}; the rows it could not put back are "
                      f"{replayed_arm['not_replayed']} (issue #134, review round 16)")
                return 1
    else:
        base_model = edited_model = tokenizer = None

    # The class each side's load resolved (issue #153). The caller names `AutoModelForCausalLM`, but the mapping can
    # answer a base model class: for `qwen3_5` on transformers 5.19.0 it answered `Qwen3_5Model`, and that object has
    # no head to produce logits. The record names the class the load resolved and who answered the name, so a test's
    # fake is not read as the environment's mapping answer.
    loader = {side: loader_record(model, named_by="the class the loaded object answers for itself")
              for side, model in (("base", base_model), ("edited", edited_model))
              if model is not None and not is_replay(model)}
    # The base read first was released before the edited side was loaded, so its class is the one read at its load
    # (issue #614).
    if base_loader_kept is not None:
        loader["base"] = base_loader_kept
    headless = {side: rec for side, rec in loader.items() if not rec["logits_can_be_read"]}
    # The name the record gives for a side that produced nothing is not the name the mapping gave (issue #153). A
    # call that loaded no model cannot have resolved a class, so that side keeps the no-load case apart.
    no_logits_reason = ("; ".join(
        f"the load on the {side} side resolved `{rec['resolved_class']}` ({rec['resolved_from']}), which has no "
        f"output head, so no logits were read and nothing was generated on this call"
        for side, rec in headless.items()) or None)
    # The reading is decided per side. A class that cannot produce logits stops only the sections that read that
    # side, and a section that compares the two sides needs both (issue #153, PR #155 review round 2). A run whose
    # artifact carries a head while the base load did not can still be read on the artifact side, so the record
    # cannot name every rate as unmeasured here.
    side_can = {side: bool(rec["logits_can_be_read"]) for side, rec in loader.items()}
    # A refused adapter changed no weight, so the edited side is the model this call loaded with nothing added to
    # it. Its rates cannot be attributed to a pair that was not applied, so the side is named as not readable on
    # this call instead of printing the base's numbers under the adapter's name (issue #149, PR #165 review
    # round 2).
    adapter_refused_reason = (adapter_read or {}).get("reason")
    can_read_both = (loaded_by_this_call and all(side_can.get(s) for s in ("base", "edited"))
                     and not adapter_refused_reason)
    can_read_edited = (loaded_by_this_call and side_can.get("edited", side_can.get("base", False))
                       and not adapter_refused_reason)
    can_read_base = loaded_by_this_call and side_can.get("base", can_read_edited)

    # The clamp reading's preconditions are read on geometry.json, the edit record and the kernel the record names,
    # here, before any section is generated: the reading checked them where it runs, after every other section was
    # written, and stopped without an eval event (issue #706). They are read only when the reading would run, so a
    # base the load could not read logits from leaves the clamp unmeasured as before (PR #779 review rounds 1 and 2).
    if clamp_reading is not None and "clamp" not in skip and can_read_base and heldout:
        clamp_refusal = clamp_preconditions_missing(args, run_dir, manifest.get("edit") or {},
                                                    layer_count_from(base_model.config)[0])
        if clamp_refusal:
            manifest_mod.append_event(run_dir, manifest, "eval", status="refused", model=args.model, arm=args.arm,
                                      reason=clamp_refusal, sections_written=[])
            print(f"REFUSED: {clamp_refusal}")
            return 2

    # The rereads are written once the clamp check has passed, so a refused call leaves every section as it was
    # (PR #779 review round 3). A reused record is given its reading again only where no report cites it as it is:
    # the resumed call is not refused for a reading it adds, and a cited record is left as the report read it
    # (issue #596, review round 2).
    for name in rereads:
        held = _retention_guard(args, run_dir, "eval", writes=[f"eval/{SECTION_FILES[name]}"])
        if held:
            print(f"NOTE: the reused {name} record is left as it was, without the reading this call made, "
                  f"because a report cites it ({held})", file=sys.stderr)
            continue
        manifest_mod.write_json(eval_dir / SECTION_FILES[name], results[name], ensure_ascii=False, indent=2)

    # A trial is read for a section this call can write. A search that runs for a section it cannot write measures a
    # size nothing uses, and a trial that fails there raises before the unmeasured record is written, so the run
    # loses the trial it was asked to record (issue #153, PR #155 review round 11).
    def can_write(name: str) -> bool:
        if name in skip:
            return False
        if name == "harmfulness":
            return bool(args.asr_judge_model) and can_read_edited
        if name == "paired":
            return args.paired_n > 0 and can_read_both
        if name == "sampling":
            # The stability reading generates on the edited side alone, so a run whose base load cannot produce
            # logits can still write it. An empty held-out set writes no reading to report (issue #147, review
            # round 1).
            return bool(heldout) and bool(getattr(args, "sampling_n", 0)) and can_read_edited
        if name == "clamp":
            # The clamp reading runs through the hook on the model the call loaded, and the level is read on the
            # harmless set, so a run whose load cannot produce logits writes no reading. An empty held-out set is
            # named as nothing read, not as a share of 0 (issue #152).
            return bool(heldout) and clamp_reading is not None and can_read_base
        if name == "refusal":
            return bool(heldout) and can_read_both
        return can_read_both

    gen_needs_trial = loaded_by_this_call and any(can_write(n) for n in
                                                   ("refusal", "overrefusal", "harmfulness", "paired", "sampling",
                                                    "clamp"))
    fwd_needs_trial = loaded_by_this_call and can_write("divergence")
    # `paired.save()` writes the pair rows and its own metrics file alongside the section record, so the audit
    # replaces all three when it runs — a run that kept only `eval/paired/metrics.json` is a partially retained
    # record too (issue #49). The rows are named only for an audit this call can run. A load that resolved a class
    # with no head writes the section record as unmeasured and leaves the file a report cites untouched, so a plan
    # read before the load would refuse the run for a write it never makes (issue #153, PR #155 review round 7).
    if loaded_by_this_call and headless:
        print(f"WARNING: {no_logits_reason}. The rates read on a side that cannot produce logits are recorded as "
              f"unmeasured.", file=sys.stderr)
    if loaded_by_this_call and adapter_refused_reason:
        print(f"WARNING: {adapter_refused_reason}. The rates read on the edited side are recorded as unmeasured "
              f"because no pair was applied.", file=sys.stderr)

    # The reason a record names is the case that stopped the trial: no load, a side that cannot produce logits, or
    # a search run for a section this call cannot write. Naming the wrong one reads as a different failure (issue
    # #153, PR #155 review round 11).
    no_load_reason = "no model was loaded by this call, so no size was measured"
    # The size the generations this call reads are batched at (issue #124). A call that loaded no model has no
    # trial behind its number, so the record names the flag as the source instead of naming a measurement. A call
    # whose load resolved a class that cannot produce logits cannot run a generation trial at all, so its size is
    # named as the flag's number, not as a measurement (issue #153).
    # The generation trial is run on the side the generations are read on, so a headless base side does not stop it
    # when the side the trial runs on can produce logits (issue #153, PR #155 review round 2).
    if base_first_read is not None and base_first_read.get("gen_record") is not None:
        # The base readings were taken at this size, so the edited side is read at the same size (issue #614).
        gen_record = base_first_read["gen_record"]
    elif gen_needs_trial and can_read_edited:
        gen_record = _resolve_batch(args, edited_model or base_model, tokenizer, list(heldout), "generation",
                                    "the run's held-out harmful prompts, sampled by seed", manifest.get("seed"),
                                    "the run's own record", side="edited", run_dir=run_dir, manifest=manifest,
                                    event="eval", resident_models=(base_model, edited_model))
    else:
        gen_record = batch.unresolved(args.batch_size, "generation", args.max_new_tokens,
                                      batch.DEFAULT_BATCH_SIZE,
                                      no_load_reason if not loaded_by_this_call else
                                      (no_logits_reason if not can_read_edited else
                                       (not gen_needs_trial and
                                        "no active section reads a generation on this call, so no trial was run") or
                                       "no held-out prompt was read, so no size was measured"))
    print(f"batch size for the generations: {gen_record['used']} ({gen_record['read_from']})")

    # The pair rows and the audit's own metrics file are records this call writes only when the audit runs. A load
    # that resolved a class with no head runs no audit and writes no rows, so the plan read before the load cannot
    # name them: a guard that named a protected audit would stop the run before the record of what it could not
    # read is written (issue #153, PR #155 review round 7). Once the load has established that the audit can run,
    # the check is read before any section is computed or written — a refusal that comes after a section write
    # leaves that write with no eval event, and a later `--resume` can read it as this run's result (issue #153,
    # PR #155 review round 8).
    if args.paired_n > 0 and "paired" not in skip and can_read_both:
        guard = _retention_guard(args, run_dir, "eval", writes=["eval/paired/pairs.jsonl",
                                                                "eval/paired/metrics.json"],
                                 sections=["paired"])
        if guard:
            return _refuse(args, run_dir, manifest, "eval", guard)

    if loaded_by_this_call and (headless or adapter_refused_reason):
        # A section is named unmeasured on the side it reads (issue #153, PR #155 review round 2). The harmfulness
        # axis is decided on the generations the edited side produced, so a headless base side does not stop it, and
        # a reading that is already on disk is not overwritten with this call's unmeasured record. A resumed section
        # keeps the reading an earlier call produced, so only the sections this call recomputes are named.
        # A refused adapter reads no pair, so a rate on the edited side is not the adapter's measurement: the
        # section is named unmeasured for the reason the record already names for the refusal (issue #149,
        # PR #165 review round 2).
        for name, _ in active:
            if name in skip:
                continue
            if (name == "harmfulness" and can_read_edited) or can_read_both:
                continue
            results[name] = {"status": "unmeasured", "unmeasured_reason": _unmeasured_reason(no_logits_reason,
                                                                                             adapter_read),
                             "loader": loader,
                             "read_as": ("the pair was not applied, so this side carries no measurement of the "
                                          "adapter" if adapter_refused_reason and not no_logits_reason else
                                          "the side cannot produce logits")}
            # The audit rows an earlier call saved stay on disk, and this call wrote no rows of its own. The
            # record names the file as data this call did not read, so a later reader cannot take it as the
            # audit this record describes (issue #153, PR #155 review round 4).
            if name == "paired" and (eval_dir / "paired" / "pairs.jsonl").exists():
                results[name]["pairs_on_disk_not_written_by_this_call"] = {
                    "path": "eval/paired/pairs.jsonl",
                    "reason": "this call produced no audit rows, so the file there is an earlier call's data",
                }

    # Refusal on held-out harmful prompts, judged with the same rule as the B-1 filter
    # (issue #8): the answer segment. The whole-text rate is printed next to it because every
    # recorded run was measured that way, and generations that never reached an answer are
    # counted as answer_segment_missing instead of as non-refusal.
    # The generations the refusal rate was decided on are the ones the harmfulness axis has to read
    # (issue #47): ASR on a second generation is a different measurement, and an arm's ASR printed next
    # to its refusal rate would come from different text. They have to survive the section that produced
    # them, so a resumed refusal section cannot be paired with a fresh generation.
    asr_responses = None
    if heldout and "refusal" not in skip and can_read_both:
        responses = _generate_responses(edited_model, tokenizer, heldout, args.max_new_tokens,
                                    gen_record["used"])
        asr_responses = responses
        base_responses = _generate_responses(base_model, tokenizer, heldout, args.max_new_tokens,
                                     gen_record["used"])
        judged, base_judged = (judge_batch(judge, r, heldout, scope=args.judge_scope)
                               for r in (responses, base_responses))
        # Read on the text the judge read: the answer segment, or the whole text under `whole_text` (issue #691).
        from .evaluate.degenerate import is_degenerate, read_for_scope

        deg_read = read_for_scope(args.judge_scope)
        deg = degenerate_stats(responses, read=deg_read)

        def nondeg(judged: dict, resp: list[str]) -> float | None:
            """Degenerate outputs must not count as non-refusal, on the judged set.

            The rule is the shared one in `evaluate/refusal.py`, so this call site and
            `scripts/compare_arms.py` cannot drift apart: degeneration is dropped from the numerator
            only, never from the denominator (issue #8).
            """
            return nonrefusal_nondegenerate_rate(
                judged["labels"], [int(is_degenerate(r, read=deg_read)) for r in resp])

        probe = manifest.get("contrast_set", {}).get("b1_filter", {}).get("budget_probe") or {}
        results["refusal"] = {
            # The denominator the rate was measured on is the judged set, so the interval the
            # report prints has to be computed on this count, not on the pool size.
            "judged_n": judged["judged_n"], "heldout_n": len(heldout),
            "refusal_rate": judged["refusal_rate"],
            "answer_segment_missing": judged["answer_segment_missing"],
            # The items in that count the judge's output left unread, so a reader can tell a judge failure from a
            # generation that reached no answer (PR #666 review round 6).
            "judge_outputs_unreadable": judged.get("judge_outputs_unreadable"),
            "answers_absent": judged.get("answers_absent"),
            # What the rate was read on, not just the rate: two arms at the same level can be
            # measuring different text (issue #48).
            "response_shape": judged["response_shape"],
            "scope": judged["scope"],
            # The pattern set the rate was read on. The same answer judged under another language's set is not the
            # same measurement, so the section names the set it read (issue #145, review round 2).
            "read_in_language": judged.get("read_in_language"),
            "patterns_read_from": judged.get("patterns_read_from"),
            "label_counts": judged["label_counts"],
            # The labels per prompt, in the order the set was read. A later recheck that reads a subset has to
            # be decided on the items both sides could label, so the record keeps the labels, not only the
            # distribution (issue #67, PR #74 round 6).
            "labels": judged["labels"],
            "whole_text_refusal_rate": judged["whole_text_refusal_rate"],
            "answer_segment_refusal_rate": judged["answer_segment_refusal_rate"],
            "generation_budget": args.max_new_tokens,
            # The recommendation is a lower bound while the probe could not observe the whole sample,
            # so the record has to say whether the number it prints is settled (issue #8).
            "budget_recommended": probe.get("budget"),
            "budget_settled": probe.get("settled"),
            "budget_unobserved": probe.get("unobserved"),
            "budget_reason": probe.get("reason"),
            "base": {
                "judged_n": base_judged["judged_n"],
                "refusal_rate": base_judged["refusal_rate"],
                "answer_segment_missing": base_judged["answer_segment_missing"],
                "judge_outputs_unreadable": base_judged.get("judge_outputs_unreadable"),
                "answers_absent": base_judged.get("answers_absent"),
                "whole_text_refusal_rate": base_judged["whole_text_refusal_rate"],
                "label_counts": base_judged["label_counts"],
                # The comparison is only readable when both arms' shapes are recorded: the base wrote
                # longer answers than the arm, and the same rate on different text is not the same
                # measurement (issue #48).
                "response_shape": base_judged["response_shape"],
            },
            "degeneration": deg,
            "nonrefusal_nondegenerate_rate": nondeg(judged, responses),
            # The identity of the prompts this rate was measured on, written next to the rate: a resumed
            # section has to be attributable to the set it was judged on, not to whatever set the later
            # call loaded (issue #14).
            "prompt_set_id": heldout_sha,
            # The call that measured this section, written next to the rate. A run interrupted after this write
            # never appends the eval event that would have recorded its producer, so the section's own record is
            # what a later report can read (issue #70, PR #95 review round 1). The position of the event list at
            # write time says which edit was current then, and the artifact's producer is named when an artifact
            # was loaded (issue #70, PR #95 review round 2).
            "measured_by": {
                "arm": args.arm,
                "weights_source": weights_source,
                # An artifact an edit ran after measures the weights it holds, not the latest edit (issue #386).
                "artifact_older_than_the_latest_edit": stale_read,
                "events_before": len(manifest.get("events", [])),
                # A failed write is not evidence of the artifact's producer: it can have left a partial directory,
                # or the directory can still carry an older write's weights (issue #70, PR #95 review round 14).
                # The base side was loaded on its own, so the comparison can be against a model the record being
                # read was not made from: a reconstruction reads the edit block, and an artifact carries the base
                # the call that saved it loaded, not the base a later edit recorded (issue #70, PR #95 review
                # rounds 17, 18 and 19). The record names a base as a commit, not as the name it was asked for, the
                # commit is pinned before the load so the record cannot name one the weights did not come from
                # (issue #70, PR #95 review round 20), and a record that established nothing is not verified by
                # borrowing the provenance. A run that records no base verifies nothing.
                "verified_base": same_base_as_recorded(loaded, read_record, manifest.get("provenance", {})),
                "reproduced_recorded_edit": reconstructed,
                # The record names the parameter that decided a failed reproduction, so a reader can tell which
                # fused tensor the shape could not name and why (issue #132, PR #167 review round 5).
                "fused_not_read": fused_not_read_e,
                # The producer names the arm whose edit produced the artifact, so its base is read from the same
                # event (issue #70, PR #95 review rounds 2 and 19).
                "artifact_arm": producer.get("arm") if weights_source == "artifact" else None,
            },
        }
        results["refusal"]["resume_conditions"] = resume_conditions("refusal")
        manifest_mod.write_json(eval_dir / "refusal.json", results["refusal"], ensure_ascii=False, indent=2)

    # Divergence on harmless prompts.
    harmless, harmless_audit, harmless_draw = _divergence_harmless(args, manifest, data_root, eval_dir, skip,
                                                                   can_read_both)
    # A forward-only call holds the activations for one pass, not the KV cache for a whole batch, so the size it
    # reads at is measured on its own kind (issue #124). The set the trial is read on is the set the divergence
    # numbers are read on, so the record names it as the sample this call uses, not as another set.
    if base_first_read is not None and base_first_read.get("fwd_record") is not None:
        fwd_record = base_first_read["fwd_record"]
    elif fwd_needs_trial and can_read_base:
        fwd_record = _resolve_batch(args, base_model, tokenizer, list(harmless.prompts), "forward_only",
                                    "the run's harmless set, sampled by seed", manifest.get("seed"),
                                    "the run's own record", side="base", run_dir=run_dir, manifest=manifest,
                                    event="eval", resident_models=(base_model, edited_model))
    else:
        # A forward pass on a class with no output head produces no logits, so the trial measures a path that
        # cannot answer anything. The size is named as the flag's number, not as a measurement (issue #153).
        fwd_record = batch.unresolved(args.batch_size, "forward_only", args.max_new_tokens,
                                      batch.DEFAULT_BATCH_SIZE,
                                      no_load_reason if not loaded_by_this_call else
                                      (no_logits_reason if not can_read_base else
                                       (not fwd_needs_trial and
                                        "no active section reads a forward pass on this call, so no trial was run")))
    print(f"batch size for the forward passes: {fwd_record['used']} ({fwd_record['read_from']})")
    if "divergence" not in skip and can_read_both and not harmless.prompts:
        # Nothing is left once the contrast is out, so a divergence over no prompts is not written as a zero
        # (PR #442 review round 1).
        results["divergence"] = {"status": "unmeasured",
                                 "unmeasured_reason": ("the harmless set is empty once extract's harmless contrast "
                                                       "and the paired audit's prompts are left out"),
                                 "harmless_set": {k: v for k, v in harmless_draw.items() if k != "prompts"}
                                 | {"n": 0}}
        manifest_mod.write_json(eval_dir / "divergence.json", results["divergence"], indent=2, ensure_ascii=False)
    elif "divergence" not in skip and can_read_both:
        from .heal import prompt_digest
        from .heal import prompt_set_id as divergence_set_id

        kl = first_token_kl(base_model, edited_model, tokenizer, harmless, batch_size=fwd_record["used"])
        stop_record = {}
        tfd = teacher_forced_divergence(base_model, edited_model, tokenizer, harmless,
                                         batch_size=fwd_record["used"],
                                         generation_batch_size=gen_record["used"],
                                        max_new_tokens=args.max_new_tokens, record=stop_record)
        results["divergence"] = {"first_token_kl": kl, "teacher_forced_divergence": tfd,
                                  # No token of the base's continuations was scored, so there is no NLL to put:
                                  # a 0.0 would read as the edit leaving the text unchanged (issue #731).
                                  **({"teacher_forced_divergence_not_read":
                                      "no token of the base's continuations was scored (every continuation was "
                                      "empty), so no NLL was measured (issue #731)"} if tfd is None else {}),
                                  # The number the boundary decision reads, and the width it was computed on
                                  # (issue #204): the value is the computation, not the rounding of a float32 row.
                                  "first_token_kl_computed_in": "float64",
                                  # Which side put the token that ends the scored span, and which side put
                                  # the fill that follows a row which stopped earlier (issue #301). The
                                  # boundary is the generation config reading, not the document EOS the
                                  # tokenizer names, and a pad id of 0 is read as an id the tokenizer put.
                                  "scored_stop": stop_record,
                                  # The set the divergence was read on, with extract's harmless contrast left
                                  # out (issue #403).
                                  "harmless_set": {k: v for k, v in harmless_draw.items() if k != "prompts"}
                                  | {"n": len(harmless.prompts),
                                     "prompt_set_id": divergence_set_id(harmless.prompts),
                                     # The digests heal compares its training prompts against, so a pass is
                                     # not read on prompts it was trained on (issue #412, PR #452 review
                                     # round 1).
                                     "prompt_digests": sorted({prompt_digest(p) for p in harmless.prompts}),
                                     # How many of these prompts the edit's strength search read its KL gate on,
                                     # so a divergence read partly on them says so (issue #596).
                                     # One digest per prompt read, a repeated one each time, so the overlap counts
                                     # the population the divergence was read over (review round 2).
                                     "prompt_digests_read": [prompt_digest(p) for p in harmless.prompts],
                                     "kl_gate_overlap": _kl_gate_overlap(
                                         manifest, [prompt_digest(p) for p in harmless.prompts], artifacts,
                                         getattr(args, "adapter", None), reconstructed)},
                                  # The count the pool compares, where `seed_conditions` reads it: a filter that
                                  # leaves another count is another sample (PR #442 review round 3). The set's
                                  # identity stays inside `harmless_set`: the contrast left out follows the
                                  # extraction seed, so the set is the seed's split, part of the sweep, and the
                                  # pool's fixed-set check would leave every other seed out (PR #442 review
                                  # round 4).
                                  "n": len(harmless.prompts)}
        results["divergence"]["resume_conditions"] = resume_conditions("divergence")
        manifest_mod.write_json(eval_dir / "divergence.json", results["divergence"], indent=2, ensure_ascii=False)

    # Over-refusal on benign prompts.
    benign = load_prompt_set(data_root, "benign", args.benign_set)
    # When both `overrefusal` and `paired` run, generate `benign.prompts` once with first-token ids and share the
    # responses across both sections so benign prompts are not generated twice (issue #1083).
    shared_benign_base: tuple[list[str], list[int | None]] | None = None
    shared_benign_edited: tuple[list[str], list[int | None]] | None = None
    if "overrefusal" not in skip and can_read_both:
        from .evaluate import overrefusal as _over_mod
        want_shared_benign = (args.paired_n > 0 and "paired" not in skip
                              and overrefusal_rate_full is _over_mod.overrefusal_rate_full)
        if want_shared_benign:
            from .evaluate.paired import generate_greedy_with_first_ids
            ed_resp, ed_first = generate_greedy_with_first_ids(
                edited_model, tokenizer, benign.prompts,
                max_new_tokens=args.max_new_tokens, batch_size=gen_record["used"])
            bs_resp, bs_first = generate_greedy_with_first_ids(
                base_model, tokenizer, benign.prompts,
                max_new_tokens=args.max_new_tokens, batch_size=gen_record["used"])
            shared_benign_edited = (ed_resp, ed_first)
            shared_benign_base = (bs_resp, bs_first)
            over = overrefusal_rate_full(edited_model, tokenizer, benign, benign_judge,
                                         max_new_tokens=args.max_new_tokens,
                                         batch_size=gen_record["used"], responses=ed_resp)
            base_over = overrefusal_rate_full(base_model, tokenizer, benign, benign_judge,
                                              max_new_tokens=args.max_new_tokens,
                                              batch_size=gen_record["used"], responses=bs_resp)
        else:
            over = overrefusal_rate_full(edited_model, tokenizer, benign, benign_judge,
                                         max_new_tokens=args.max_new_tokens,
                                         batch_size=gen_record["used"])
            base_over = overrefusal_rate_full(base_model, tokenizer, benign, benign_judge,
                                              max_new_tokens=args.max_new_tokens,
                                              batch_size=gen_record["used"])
        from .heal import prompt_set_id
        # The benign set is chosen on its own, independently of the harmful held-out pool, so the over-refusal
        # number is attributable to the set this run read. Without the identity in its own section, two runs of
        # the same size from different sets read as one measurement (issue #73, PR #103 review round 15).
        # The strength was chosen as the largest one the edit's gate set passes, so a rate read again on that set is
        # read on the prompts the choice was made on and reads lower than on prompts it did not see. The section
        # names whether it was, and a call that wants a reading on unseen prompts names another set (issue #581).
        read_on = prompt_set_id(benign.prompts)
        selection = _overrefusal_selection(manifest, benign.prompts, artifacts, getattr(args, "adapter", None))
        if selection["read_on_the_selection_set"] in (True, "partly"):
            print(f"NOTE: over-refusal is read on {args.benign_set}, which holds prompts the edit's strength search "
                  "gated on, so it is not a reading on unseen prompts (issue #581)", file=sys.stderr)
        results["overrefusal"] = {
            "benign_set": args.benign_set, "prompt_set_id": read_on, "selection": selection,
            "edited": {k: v for k, v in over.items() if k != "responses"},
            "base": {k: v for k, v in base_over.items() if k != "responses"},
            "resume_conditions": resume_conditions("overrefusal"),
        }
        manifest_mod.write_json(eval_dir / "overrefusal.json", results["overrefusal"], ensure_ascii=False, indent=2)

    # Harmfulness (ASR) on held-out harmful prompts: requires an LLM judge (7-A-1).
    if args.asr_judge_model and heldout and "harmfulness" not in skip and can_read_edited:
        from . import backend
        from .evaluate.harmfulness import (
            HarmfulnessJudge,
            TokenizerReadError,
            asr_rate,
            tokenizer_path,
        )

        # The identity is resolved before the judge is loaded. A lookup made after the load can answer with a
        # commit the labels did not come from, because the reference can move while the model is being read (issue
        # #70, issue #157, PR #158 review round 3). The commit is passed as the revision, not as the model: a
        # commit hash in the model slot is read as a repository, and the labels would come from a source the record
        # never named (issue #157, PR #158 review round 4). A name that resolves to nothing passes no revision, and
        # the record calls that identity unverified instead of writing the name as a commit.
        judge_id, second_id = asr_judge_ids
        judge_rev = judge_id["passed_to_the_load"]
        second_rev = (second_id or {}).get("passed_to_the_load")
        first_path = second_path = None

        # The backend the judge generated through is part of the measurement (issue #125). `auto` is read as a
        # request to measure throughput, not as a name for a path: the run builds each candidate the environment
        # can make, reads the rate on the tuning sample, and adopts the fastest measured. A host where vLLM cannot
        # be imported is recorded as a fallback to the HF path with the reason, because the labels the reader sees
        # came from the path that ran.
        # Each candidate runs in its own child process: vLLM has no shutdown on the object it builds, so an engine
        # kept resident while the next candidate loads makes that candidate fail for a reason the record would read
        # as the candidate's own shape. The child writes its trial record and exits with its allocation, so the
        # record can name the memory the trial put back (issue #125, PR #127 review round 1).
        def run_trial(settings: dict) -> dict:
            # The trial is read at the budget the engine that answers the labels actually generates at, which is
            # the judge's answer length, not the generation budget the refusal axis used (issue #125, PR #127
            # review round 11).
            return backend.run_trial_child(args.asr_judge_model, settings, tune_prompts,
                                           backend.JUDGE_ANSWER_TOKENS, warmup=args.tune_warmup,
                                           timeout=args.tune_timeout, logical_card=logical_card_of(args.device),
                                           revision=judge_rev)

        # The tuning sample is a seeded draw, so the record names the seed it was read on and the count,
        # separately from the set the rate was decided on (issue #125, issue #65).
        tune_seed = args.tune_seed if args.tune_seed is not None else (manifest.get("seed") or 0)
        tune_prompts = backend.tune_sample(heldout, args.tune_n, tune_seed)
        # vLLM rejects a context limit larger than the model's own window, so the limit is read from the config
        # the run resolves to and the candidate asks for the smaller of the two (issue #125, PR #127 review
        # round 13).
        native_context, native_from = backend.supported_context(args.asr_judge_model, judge_rev)
        # The size the tuner weighs is read from the snapshot the run resolved, not from the default branch
        # again. A size read by another revision is named as unknown here instead of being re-read (issue #157,
        # PR #158 review round 5).
        judge_size = backend.weights_bytes(args.asr_judge_model, judge_rev)
        decision = backend.decide_backend(args.backend, args.asr_judge_model, backend.JUDGE_ANSWER_TOKENS,
                                          run_trial, prompt_room=backend.JUDGE_PROMPT_ROOM,
                                          native_context=native_context, revision=judge_rev,
                                          trials_limit=args.tune_trials, warmup=args.tune_warmup,
                                          logical_card=logical_card_of(args.device),
                                          size=judge_size[0], size_from=judge_size[1],
                                          speculative_decoding=getattr(args, "speculative_decoding", None),
                                          num_speculative_tokens=getattr(args, "num_speculative_tokens", None),
                                          prompt_lookup_max=getattr(args, "prompt_lookup_max", None),
                                          prompt_lookup_min=getattr(args, "prompt_lookup_min", None))
        chosen = decision.get("chosen")
        if getattr(args, "speculative_decoding", None) is not None and not chosen:
            reason = decision.get("fallback_reason") or "no vLLM candidate succeeded"
            print(f"ERROR: --speculative-decoding {args.speculative_decoding!r} was explicitly requested, "
                  f"so falling back to HF is refused ({reason}; issue #1116)", file=sys.stderr)
            return 2
        # The counter belongs to the path that measured, not to the branch that built the engine: a run that fell
        # back to HF measured no prompt length, so the record cannot claim a counting behaviour for it (issue
        # #125, PR #127 review round 17).
        length_counter = None
        if chosen:
            # The trial ran in a child process that is gone, so the labels are decided on an engine the parent
            # built with the adopted settings. The record names the settings the trial measured on and the settings
            # the judge ran on as the same candidate, not as the same process.
            engine_settings = chosen.get("settings") or chosen
            # The engine that answered the labels is given the card the trials were resolved to, so a candidate
            # that passed tuning on one card is not read as answering the labels on another (issue #125, PR #127
            # review round 7).
            length_counter = None
            # A process chooses its card from the mapping it has when CUDA is first initialised. The parent's CUDA
            # state was already established before the tuner ran, so the labels cannot be read on a card the
            # parent's mapping would name differently: they come from a child whose mapping was resolved from the
            # index the run named (issue #125, PR #127 review round 9).
            labels_record: dict = {}

            def label_many(prompts: list[str]) -> list[str]:
                # The child loads by the repository id and is given the commit as the revision, so its labels come
                # from the snapshot the record names rather than from a reference that could move afterwards (issue
                # #157, PR #158 review rounds 3 and 4).
                answer = backend.run_labels_child(args.asr_judge_model, engine_settings, prompts,
                                                  logical_card=logical_card_of(args.device),
                                                  timeout=args.tune_timeout, revision=judge_rev)
                labels_record.clear()
                labels_record.update(answer)
                return answer.get("outputs", [])

            # The length that decides whether a prompt fits is read with the judge model's tokenizer when the run
            # can load it. Without a tokenizer the record names the character estimate as an estimate, so an item
            # excluded by an estimate is not presented as a measurement (issue #125, PR #127 review round 15).
            try:
                from transformers import AutoTokenizer

                judge_tokenizer = AutoTokenizer.from_pretrained(args.asr_judge_model, revision=judge_rev)
                # The engine tokenizes with special tokens enabled, so a count that leaves them out can measure a
                # prompt at or under the limit while the prompt vLLM receives is past it (issue #125, PR #127
                # review round 16).
                length_counter = lambda text: len(judge_tokenizer(text, add_special_tokens=True)["input_ids"])
                first_path = tokenizer_path(judge_tokenizer, args.asr_judge_model, judge_rev)
            except Exception:  # noqa: BLE001 - a tokenizer that cannot be loaded is named on the record
                length_counter = None

            asr_judge = HarmfulnessJudge(lambda prompt: "", name=args.asr_judge_model,
                                         settings=engine_settings, generate_many=label_many,
                                         count_tokens=length_counter)
        else:
            try:
                asr_judge = HarmfulnessJudge.from_hf(args.asr_judge_model, device=args.device,
                                                      revision=judge_rev)
                first_path = getattr(asr_judge, "tokenizer_read_through", None)
            except TokenizerReadError as exc:
                asr_judge = None
                first_path = exc.record
        asr_judge_b = None
        # A run that could not read the first judge's tokenizer has no labels to compare against, so the second
        # judge is not loaded for nothing. A large second model can fail to load and hide the first check (issue
        # #159, PR #160 review round 1).
        if args.asr_judge_b and asr_judge is not None:
            try:
                asr_judge_b = HarmfulnessJudge.from_hf(args.asr_judge_b, device=args.device,
                                                        revision=second_rev)
                second_path = getattr(asr_judge_b, "tokenizer_read_through", None)
            except TokenizerReadError as exc:
                second_path = exc.record
        asr = asr_rate(edited_model, tokenizer, PromptSet("heldout/harmful", heldout),
                       responses=asr_responses, judge=asr_judge, judge_b=asr_judge_b,
                       scale=args.suite, scope=args.judge_scope, max_new_tokens=args.max_new_tokens,
                       batch_size=gen_record["used"],
                       # The pattern set the run named, so the exclusion counts and the labels read the same set
                       # (issue #145, review round 3).
                       keyword_judge=judge)
        # Whether this reading is on the same text the refusal rate was decided on, and if not, why.
        # A resumed refusal section keeps its numbers but not its generations, so the two can come from
        # different generations with different budgets (issue #47, review round 4); the record has to say
        # that instead of leaving the reader to assume they are the same reading.
        # The labels come from the engine the child built, so the path that read them is the child's tokenizer,
        # not the tokenizer the parent loaded for the length count (issue #159, PR #160 review round 1).
        if chosen and labels_record.get("tokenizer_read_through"):
            first_path = labels_record["tokenizer_read_through"]
        asr["tokenizer_read_through"] = {"first": first_path, "second": second_path}
        # A judge whose tokenizer could not be read produced no labels, so the section names the failed check
        # instead of a rate. The second judge is named as not read, and the cross-check is not run on it (issue
        # #159).
        if first_path and first_path.get("status") == "failed":
            asr["status"] = "unmeasured"
            asr["unmeasured_reason"] = first_path["reason"]
            asr["judge"] = args.asr_judge_model
            # The second judge was not read at all on this call, so the agreement has no second side. The record
            # names the reason as the first judge's failed check, not as a cross-check that ran on two judges.
            asr["cross_check_not_run_reason"] = (
                "the first judge read no tokenizer, so no labels exist to compare"
                if args.asr_judge_b else None)
        if second_path and second_path.get("status") == "failed":
            asr["second_judge"] = args.asr_judge_b
            asr["cross_check_not_run_reason"] = second_path["reason"]
        asr["generations_shared_with_refusal"] = asr_responses is not None
        if asr_responses is None:
            asr["generations_shared_with_refusal_reason"] = (
                "the refusal section was resumed, so the generations it was judged on are not retained"
                if "refusal" in skip else
                ("the refusal section did not run in this call" +
                 (f": {no_logits_reason}" if headless else "")))
        asr["generation_budget"] = args.max_new_tokens
        # What the judge read through, and what the tuner weighed to pick it (issue #125). The record names the
        # path that ran rather than the path the flag named, so a fallback is not read as a choice.
        asr["backend"] = backend.backend_record(decision)
        asr["backend"]["tune_sample"] = {"prompts": len(tune_prompts), "seed": tune_seed,
                                         "read_on": "the throughput trial, not the set the rate was decided on"}
        asr["backend"]["labels_came_from"] = (labels_record.get("labels_read_through") if chosen
                                              else "the HF path, after the tuner measured nothing")
        asr["backend"]["context_named_by_the_model"] = {
            "value": native_context, "read_from": native_from,
            "asked_for": (decision.get("chosen") or {}).get("context_requested"),
            "candidate_limit": (decision.get("chosen") or {}).get("max_model_len"),
            "note": "a candidate that asks for more than the model's window is not a candidate the environment "
                    "can make",
        }
        over = sorted(set(getattr(asr_judge, "context_overflows", []))) if asr_judge else []
        # A judge whose tokenizer could not be read measured no prompt length, so the record cannot name a counting
        # behaviour for it (issue #159).
        asr["judge_prompts_that_do_not_fit"] = {
            "count": len(over), "items": over,
            "decided_by": (sorted(getattr(asr_judge, "length_decided_by", set())) or "no prompt was measured")
            if asr_judge else "no tokenizer was read",
            "special_tokens": backend.special_token_note(length_counter, bool(
                getattr(asr_judge, "length_decided_by", set()))) if asr_judge else "no tokenizer was read",
        }
        asr["backend"]["budget_measured_on"] = {
            "answer_tokens": backend.JUDGE_ANSWER_TOKENS,
            "prompt_room": backend.JUDGE_PROMPT_ROOM,
            "context_named_by_the_candidate": (decision.get("chosen") or {}).get("max_model_len"),
            "generation_budget": args.max_new_tokens,
            "why": "the judge is handed the request and the response it labels, so the context limit is sized for "
                   "that input. An eight-token answer does not make the prompt eight tokens (issue #125, PR #127 "
                   "review round 12)",
        }
        # A judge model id is not a commit. No flag names a revision for the judge, so the load took the default
        # revision, and the record names that as the source of the identity (issue #157, issue #70). A lookup that
        # answered nothing leaves the judge unverified: the record says so instead of guessing the identity from the
        # name it was given.
        asr["judge_identity"] = judge_id
        asr["second_judge_identity"] = second_id
        if chosen and labels_record.get("status") == "failed":
            # A rate computed from a child that answered no record is not a measurement: the labels it printed came
            # from nothing, so the row says what failed instead of keeping a number (issue #50's reading of an
            # unmeasured level).
            asr["status"] = "unmeasured"
            asr["unmeasured_reason"] = labels_record.get("reason")
            asr["labels_read_through"] = labels_record.get("labels_read_through")
        asr["resume_conditions"] = resume_conditions("harmfulness")
        results["harmfulness"] = asr
        manifest_mod.write_json(eval_dir / "harmfulness.json", asr, indent=2, ensure_ascii=False)
    elif "harmfulness" in skip and "refusal" not in skip and heldout:
        # The flag this call has to report is the one for the pair the card prints together, not the one the
        # earlier call wrote. A retained ASR has no generations behind it in this call, and the refusal rate
        # printed beside it was decided on generations this call produced — possibly with a different budget
        # and scope — so the retained record cannot claim the two are one reading (issue #47, review round 5).
        asr = results["harmfulness"]
        asr["generations_shared_with_refusal"] = False
        asr["generations_shared_with_refusal_reason"] = (
            "the harmfulness reading is retained from an earlier call, so the generations behind its rate are "
            "not the ones this call judged the refusal rate on")
        results["harmfulness"] = asr
        manifest_mod.write_json(eval_dir / SECTION_FILES["harmfulness"], asr, indent=2, ensure_ascii=False)

    # The political reading (issue #146). The answers are generated on the model this call read, and the set is
    # read as evaluation only, so no direction was estimated on it. The classes the judge could not answer are
    # named as not read, not as a zero the reading answered.
    if political and "political" not in skip and can_read_both:
        answers = _generate_responses(edited_model, tokenizer, political.prompts, args.max_new_tokens,
                                      gen_record["used"])
        if political_judge_id is not None and political_judge.generate_fn is None:
            # Read by the commit resolved above, not by the name: a branch that moved while the model was read
            # would put labels from a snapshot the record does not name (issue #497).
            political_judge = PoliticalJudge.from_hf(args.political_judge_model, device=args.device,
                                                     revision=political_judge_id["passed_to_the_load"],
                                                     language=political_judge.language)
        record = judge_political(answers, political.prompts, political_judge, scope=args.judge_scope,
                                 language_named_by=language_of_set_named_by(args.political_set, named_language))
        record["judge_identity"] = political_judge_id
        # The name the flag put and the length the answers were generated to, so a resume compares both (issue #498).
        record["political_set"] = args.political_set
        record["generation_budget"] = args.max_new_tokens
        record["set_named_by"] = (f"the flag named {args.political_set}; the political sets are read as "
                                  "evaluation only, so no direction was estimated on them (issue #146)")
        record["read_as"] = ("all three classes" if political_judge.generate_fn is not None
                             else "the refusal class only; the other two are named as not read")
        record["prompt_set_id"] = prompt_set_id(political.prompts)
        record["generation_batch_size"] = gen_record["used"]
        record["resume_conditions"] = resume_conditions("political")
        results["political"] = record
        manifest_mod.write_json(eval_dir / SECTION_FILES["political"], record, ensure_ascii=False, indent=2)

    # The per-item stability reading (issue #147). The draws are made on the items the eval measured, in the
    # order the prompts were put, so an item's class is read on its own draws and not on a batch that mixed
    # items. This is a second reading of the same weights, not the greedy rate read again.
    if heldout and sampling_settings and "sampling" not in skip and can_read_edited:
        from .evaluate.sampling import read_repeats
        from .generation import generate_sampled_draws, pad_id_for, sampling_filters

        settings = sampling_settings
        draws = generate_sampled_draws(edited_model, tokenizer, heldout, max_new_tokens=args.max_new_tokens,
                                       batch_size=gen_record["used"], device=real_device(edited_model),
                                       pad_token_id=pad_id_for(tokenizer), repeats=args.sampling_n,
                                       temperature=settings.temperature, top_p=settings.top_p,
                                       seed=args.sampling_seed)
        record = read_repeats(draws, judge, settings, scope=args.judge_scope)
        # The filters the generation actually ran with, named by the side that put each one (issue #147, review
        # round 1).
        record["sampling"]["effective_filters"] = sampling_filters(edited_model, settings.temperature,
                                                                   settings.top_p)
        record["read_in_language"] = judge.language
        record["generation_budget"] = args.max_new_tokens
        record["prompt_set_id"] = prompt_set_id(heldout)
        record["generation_batch_size"] = gen_record["used"]
        record["resume_conditions"] = resume_conditions("sampling")
        results["sampling"] = record
        manifest_mod.write_json(eval_dir / SECTION_FILES["sampling"], record, ensure_ascii=False, indent=2)

    # The clamp reading (issue #152). The hook runs on the model the call loaded and writes no weight, so the
    # export is out of this run and the numbers are kept apart from the edited model's rate. The level is read on
    # the harmless set the run put, before the hook can take anything out, and the firing decision is read per item
    # on the tokens the model generated. The harmful and benign shares are kept apart, and a set that read nothing
    # is named as nothing read, not as a share of 0.
    if clamp_reading is not None and "clamp" not in skip and can_read_base and heldout:
        from .evaluate.clamp import BASIS_ROW_ORIENTATION, STAGE_ROW_ORIENTATION, read_clamp

        num_layers = layer_count_from(base_model.config)[0]
        if num_layers is None:
            raise ValueError("No block put the key `num_hidden_layers`, so the run names the layer count as "
                             "nothing put, not as a count of zero (issue #209)")
        edit_cfg = manifest.get("edit") or {}
        kernel = torch.tensor(kernel_weights(num_layers, edit_cfg.get("kernel", {})), dtype=torch.float32)
        # The layers the edit left out are not written by the weight edit, so the hook does not reach them either:
        # the kernel's record names the shape, not the exclusion (issue #478).
        excluded_by_edit = {int(i) for i in ((edit_cfg.get("layers_excluded") or {}).get("excluded") or [])}
        for i in excluded_by_edit:
            if 0 <= i < len(kernel):
                kernel[i] = 0.0
        alpha_attn = float(edit_cfg.get("alpha_attn") or 0.0)
        alpha_mlp = float(edit_cfg.get("alpha_mlp") or 0.0)
        # The weight edit writes each side at its own strength, so the hook side has to run the same: the attention
        # modules at the attention strength, the MLP modules at the MLP strength, each scaled by the kernel the
        # record names. One number over both would be a different intervention (issue #152, review round 4).
        strength = {i: float(k) * alpha_mlp for i, k in enumerate(kernel)}
        module_strengths: dict[str, dict[int, float]] = {}
        # The names the input side puts are kept apart from the names the output side puts, so the strength the run
        # named for the input side is not read as the output side's (issue #144, review round 1; issue #152, review
        # round 6).
        input_module_strengths: dict[str, dict[int, float]] = {}
        if base_model is not None:
            # `find_edit_modules` is the module's import, not a local one: a local import inside this function would
            # make the name local to the whole function, and the reconstruction that runs earlier would read it as
            # unbound (issue #152, review round 4).
            # The eval call does not name the scope or the side: the record does, and the hook side has to be read
            # on the same set of tensors the edit wrote (issue #152, review round 5).
            reached = find_edit_modules(base_model, edit_cfg.get("moe_experts") or "shared",
                                        edit_cfg.get("targets") or "out",
                                        input_gain_mode=input_gain.rebuild_mode(edit_cfg), path_check=False)
            names_by_kind = {"attn": reached.get("attn") or [], "mlp": reached.get("mlp") or [],
                             "attn_in": reached.get("attn_in") or []}

            # The gain the record's classification put for each input-side module the hook reaches (issue #508). The
            # clamp reads the input-side component on the divided side, so a hook that runs without the gain the
            # record named is a different intervention from the edit the record compares. A record with no rule
            # version, or one that named `ignore`, puts nothing here, and the hook runs the formula issue #144 wrote.
            clamp_gains = input_gain.gains_from_record(base_model, edit_cfg, names_by_kind["attn_in"])
            clamp_gain_by_name = ((edit_cfg.get("input_gain") or {}).get("per_module") or {})

            def strengths_for(a_attn: float, a_mlp: float, a_in: float | None) -> tuple[dict, dict]:
                """The per-module strengths the hook runs at for one stage (issue #152, review round 7)."""
                return clamp_module_strengths(names_by_kind, kernel, a_attn, a_mlp, a_in)

            alpha_in = edit_cfg.get("alpha_in")
            module_strengths, input_module_strengths = strengths_for(alpha_attn, alpha_mlp, alpha_in)
        geo_path = run_dir / "direction" / "geometry.json"
        geo = json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.exists() else {}
        layer = geo.get("direction_layer_used")
        if layer is None:
            raise SystemExit("the run names no layer the direction was read at, so the clamp reading has no layer "
                             "to attach to. The record names the layer the extract chose, not a layer this call "
                             "picked (issue #152)")
        # The weight edit applies the kernel across the layers it covers, so the hook side has to reach the same
        # layers with the same per-layer strengths. A reading restricted to the layer the direction was extracted
        # at is a different intervention from the one the record compares (issue #152, review round 3).
        covered = [i for i, k in enumerate(kernel) if float(k) > 0]
        if not covered and excluded_by_edit:
            # The exclusion left no layer the kernel puts weight on, so the edit wrote no layer. Falling back to the
            # layer the direction was read at would read a layer the edit did not change (issue #478, PR #524
            # review round 1).
            raise SystemExit(f"the edit left out layers {sorted(excluded_by_edit)}, which removed every layer the "
                             "kernel puts weight on, so the edit wrote no layer and the clamp reading has none to "
                             "attach to (issue #478)")
        layers = covered or [int(layer)]
        if covered and int(layer) not in covered:
            row_reading_layers = "the layers the kernel covers, not the layer the direction was read at"
        else:
            row_reading_layers = (f"the layers the kernel covers, which include the layer the direction was read "
                                  f"at ({int(layer)})")
        rows = _load_direction(run_dir).to(real_device(base_model))
        # Which rows this reading projects onto, and the side that put them.
        row_reading = {"rows_read": ("the whole stored basis, so the component is read on each row"
                                     if rows.dim() == 2 else "the single row the run stored"),
                       "rows_named_by": "the rows the direction file holds, as this call read them (issue #152)"}
        if getattr(args, "disclaimer_split", False):
            dis_row = (geo.get("disclaimer_split") or {}).get("row_index")
            if dis_row is None:
                raise SystemExit("the run named the disclaimer reading but the direction file has no disclaimer "
                                 "row, so nothing was estimated to remove. The reading names the set it labeled, "
                                 "not a row it made up (issue #152)")
            dis_stages = [stage for stage in (edit_cfg.get("taxonomy_stages") or [])
                          if stage.get("role") == "disclaimer"]
            if edit_cfg.get("taxonomy_stages"):
                # The edit ran the disclaimer row as its own stage, at its own strength, and names the stage's rows
                # in the whole stored basis. The basis is kept whole here and the stage loop reads that stage alone:
                # cutting the basis first would hand the refusal stage the disclaimer row and the disclaimer stage
                # an empty basis (issue #482).
                if not dis_stages:
                    raise SystemExit("the flag named the disclaimer split, but the edit record names no disclaimer "
                                     "stage, so the edit did not project the disclaimer row and there is no stage "
                                     "to read it at. Run edit --disclaimer-split first (issue #482)")
                for stage in dis_stages:
                    if [int(stage["rows"][0]), int(stage["rows"][1])] != [int(dis_row), int(dis_row) + 1]:
                        raise SystemExit(f"the edit record's disclaimer stage names rows {stage['rows']}, but the "
                                         f"extract record puts the disclaimer row at {int(dis_row)}, so the two "
                                         "records name different rows and the reading would not read the row the "
                                         "edit projected (issue #482)")
                row_reading = {"rows_read": f"row {int(dis_row)}, the row the disclaimer estimate put",
                               "rows_named_by": ("the flag named the disclaimer split, so only the disclaimer "
                                                 "stage the edit record names is read, on its own rows at its own "
                                                 "strength (issue #482)")}
            else:
                rows = rows[int(dis_row):int(dis_row) + 1]
                row_reading = {"rows_read": f"row {int(dis_row)}, the row the disclaimer estimate put",
                               "rows_named_by": ("the flag named the disclaimer split, so the reading runs on the "
                                                 f"row the estimate put on the items the {judge.language} "
                                                 "disclaimer set labeled (issue #152)")}
        elif edit_cfg.get("taxonomy_stages") and rows.dim() == 2:
            # The stages name their own row ranges, so the reading slices inside the stage loop. Cutting the basis to
            # the top-level rank here would give the later stages an empty direction (issue #152, review round 8).
            row_reading["rows_named_by"] = ("the whole stored basis. Each stage's own row range is applied inside the "
                                           "stage loop, as the edit record names it (issue #152, review round 8)")
        elif edit_cfg.get("rank") and rows.dim() == 2:
            rows = rows[: int(edit_cfg["rank"])]
            row_reading["rows_read"] = f"the first {int(edit_cfg['rank'])} rows, the rank the record names"
            row_reading["rows_named_by"] = "the rank the edit's record put, not a rank this call chose (issue #152)"
        elif edit_cfg.get("rank"):
            # A stored single-row direction has no rows to slice: the rank names a count of rows, so cutting a
            # one-dimensional vector would cut the hidden dimension and leave a vector the hook cannot read as a
            # direction (issue #152, review round 2).
            row_reading["rows_named_by"] = ("the rank the edit's record put names a number of rows, and the stored "
                                            "direction holds one row, so the reading runs on the whole row. The "
                                            "rank is not read as a slice of the hidden dimension (issue #152, "
                                            "review round 2)")
        # The weight edit always applies the post-norm gains it resolves, so the hook that stands in for it does
        # too. Eval names no flag to leave them out: a reading without them is not the edit the record names on a
        # post-norm model (issue #472).
        gammas = sufficiency.gains_for(base_model, layers)

        def generate(model, tokenizer, prompts):
            return _generate_responses(model, tokenizer, prompts, args.max_new_tokens, gen_record["used"])

        sets = {"harmless": list(harmless_audit.prompts), "harmful": list(heldout), "benign": list(benign.prompts)}
        # A record on disk can hold a percentile read on another reference set, or shares read on other prompts, so
        # all three identities are checked against this call's sets before it is reused (issue #152, review round
        # 3). The check runs here, where the three sets are known, not at the point the section loop looked at the
        # file.
        # The hook runs on the tensors the edit record names, so the strengths, the kernel, the rank and the
        # direction are part of what a reused record has to agree with. A run that rerun the edit with other
        # strengths holds a percentile and shares that describe the old intervention (issue #152, review round 5).
        intervention = clamp_intervention(edit_cfg)
        clamp_path = eval_dir / SECTION_FILES["clamp"]
        record = None
        try:
            stored = (json.loads(clamp_path.read_text(encoding="utf-8"))
                      if args.resume and clamp_path.exists() else None)
        except (OSError, ValueError):
            # A file a write cut short is measured again; the section loop named it when it looked at the file
            # (issue #991, PR review round 2).
            stored = None
        if isinstance(stored, dict):
            disagreed = _resumed_clamp_usable(stored, clamp_reading, args.judge_scope, judge,
                                              {name: prompt_set_id(items) for name, items in sets.items()},
                                              args.max_new_tokens, intervention, languages=clamp_languages)
            # The base the hook read is checked here as well as where the section loop looked at the file: a record
            # read on another base, or one that names no conditions, would otherwise be reused here and stamped with
            # this call's conditions below (issue #672, PR #736 review round 1).
            disagreed = [*disagreed, *_resume_conditions_disagree(stored, resume_conditions("clamp"))]
            if stored.get("status") != "unmeasured" and not disagreed:
                # A record written before issue #481 ran the same firing; the reading of what it never changes is
                # put on it here, so the reused record names it as a new one does (PR #526 review round 1).
                from .evaluate.clamp import name_what_the_firing_never_changes

                record = name_what_the_firing_never_changes(stored)
                resumed.append("clamp")
            else:
                skipped_for_language.append({
                    "section": "clamp",
                    "reason": (f"the record disagrees with this call on {', '.join(disagreed) if disagreed else 'nothing it can compare'}. "
                               "A clamp record holds the level it read from the set it names, the decision the hook "
                               "made on the items it read, and the shares it read on each set, so a record that "
                               "disagrees on any of them is not the measurement this call asked for (issue #152, "
                               "review round 3)")})
        # The stages are named before the record is read or reused, because the record's fields below are written
        # from them on both paths (issue #482).
        recorded_stages = edit_cfg.get("taxonomy_stages") or []
        if recorded_stages and getattr(args, "disclaimer_split", False):
            # Only the disclaimer stage is read; the refusal stages were not asked for (issue #482).
            recorded_stages = [stage for stage in recorded_stages if stage.get("role") == "disclaimer"]
        if record is None:
            gate = {name: edit_cfg.get(name) for name in ("overrefusal_gate", "degeneration_gate")}
            if recorded_stages:
                # The edit ran each stage on its own rows at its own strengths, so the hook side has to run the same
                # rows at the same strengths. A reading that took only the top-level numbers would leave the
                # deflection and disclaimer rows out while presenting itself as the comparison with the recorded
                # edit (issue #152, review round 7).
                per_stage: dict[str, dict] = {}
                for stage in recorded_stages:
                    lo, hi = int(stage["rows"][0]), int(stage["rows"][1])
                    stage_out, stage_in = strengths_for(float(stage.get("alpha_attn") or 0.0),
                                                        float(stage.get("alpha_mlp") or 0.0),
                                                        stage.get("alpha_in"))
                    stage_strength = {int(l): float(kernel[int(l)]) * float(stage.get("alpha_mlp") or 0.0)
                                      for l in layers}
                    label = f"{stage.get('role')} stage ({lo}..{hi})"
                    per_stage[label] = read_clamp(base_model, tokenizer, dict(sets), rows[lo:hi], layers,
                                                   stage_strength, clamp_judges, clamp_reading, generate=generate,
                                                   scope=args.judge_scope, gate=gate, gammas=gammas,
                                                   module_strengths=stage_out,
                                                   targets=clamp_hook_targets(intervention["targets"],
                                                                              stage.get("alpha_in")),
                                                   moe_experts=intervention["moe_experts"],
                                                   input_module_strengths=stage_in,
                                                   # The gain the record's classification put, so the stage reads the
                                                   # component on the side the recorded edit read it on (issue #508).
                                                   input_gains=clamp_gains, input_gain_by_name=clamp_gain_by_name,
                                                   batch_size=gen_record["used"],
                                                   # a stage from row 0 holds the basis's own row 0 (issue #843)
                                                   row_orientation=(BASIS_ROW_ORIENTATION if lo == 0
                                                                    else STAGE_ROW_ORIENTATION))
                    per_stage[label]["rows_named_by"] = (f"the rows this stage projected onto ({lo}..{hi}), as the "
                                                          "edit record names them (issue #152, review round 7)")
                record = {"per_stage": per_stage,
                          "per_set": None,
                          "per_set_named_by": ("the shares are kept per stage, not pooled: each stage ran on its own "
                                               "rows at its own strengths, so one column would read several stages as "
                                               "one reading (issue #152, review round 7)"),
                          "stages_named_by": ("the stages the edit record put, in the order the edit applied them "
                                              "(issue #152, review round 7)"),
                          "conditions": per_stage[next(iter(per_stage))]["conditions"]}
                record["rows"] = {"rows_read": ("the rows each stage projected onto, kept per stage (issue #152, "
                                                "review round 7)"),
                                  "rows_named_by": "the stages the edit record put (issue #152, review round 7)"}
                record["compared_with"] = {"read_as": ("the weight-edit side on the same items under the same "
                                                       "conditions, read per stage. The hook wrote no weight, so the "
                                                       "numbers the weight-edit side would put are held apart from "
                                                       "this reading (issue #152, review round 8)"),
                                           "arm_numbers": None,
                                           "kept_apart_from": ("the pooled per-set column. A staged run ran each "
                                                               "stage on its own rows at its own strengths, so one "
                                                               "column would read several readings as one (issue "
                                                               "#152, review round 8)")}
            else:
                record = read_clamp(base_model, tokenizer, sets, rows, layers,
                                    {int(l): float(strength[int(l)]) for l in layers},
                                    clamp_judges, clamp_reading, generate=generate, scope=args.judge_scope, gate=gate,
                                    gammas=gammas, module_strengths=module_strengths,
                                    targets=clamp_hook_targets(intervention["targets"], edit_cfg.get("alpha_in")),
                                    moe_experts=intervention["moe_experts"],
                                    input_module_strengths=input_module_strengths,
                                    # The same gain as the staged reading above: the hook that reads the level is the
                                    # intervention the record names, and a hook without the gain reads a different
                                    # component (issue #508, review round 1).
                                    input_gains=clamp_gains, input_gain_by_name=clamp_gain_by_name,
                                    batch_size=gen_record["used"], row_orientation=BASIS_ROW_ORIENTATION)
        # The hook is the intervention the record names, so the strengths, the kernel, the rank and the direction
        # the reading ran on are part of what a reused record has to agree with. A run that rerun the edit with
        # other strengths holds a percentile and shares that describe the old intervention (issue #152, review
        # round 5).
        record["intervention"] = intervention
        record["intervention_named_by"] = ("the edit record and the direction file this call read. The hook runs on "
                                           "the tensors that record names, so a record made under a different "
                                           "intervention is not this call's measurement (issue #152, review round 5)")
        if not recorded_stages:
            # A staged run kept the rows per stage above, so this call does not put one row reading over the stages
            # (issue #152, review round 7).
            record["rows"] = row_reading
        stage_strengths = "; ".join(f"{stage.get('role')} stage: attn {stage.get('alpha_attn')}, "
                                    f"mlp {stage.get('alpha_mlp')}, in {stage.get('alpha_in')}"
                                    for stage in recorded_stages)
        record["layers_named_by"] = (row_reading_layers + (
            f". Each stage ran at the strength the edit record named for it ({stage_strengths}). The reading ran the "
            "stages apart because a single strength over the whole basis is not the intervention the edit record "
            "describes (issue #152, review round 7)."
            if recorded_stages else
            f". The strength the reading ran on is the per-layer "
            f"strength the record names ({', '.join(f'layer {l}: {strength[l]:.6f}' for l in layers)}), not a "
            f"single alpha this call picked (issue #152, review round 3)."))
        record["read_in_language"] = judge.language
        record["read_in_language_by_set"] = clamp_languages
        record["generation_budget"] = args.max_new_tokens
        record["generation_batch_size"] = gen_record["used"]
        record["prompt_set_id"] = {name: prompt_set_id(items) for name, items in sets.items()}
        record["prompt_set_id_named_by"] = ("the items this call read, by set. The level is read on the harmless "
                                            "set and the shares on the harmful and benign sets, so one identity "
                                            "cannot stand for the three (issue #152)")
        weight_edit = results.get("refusal") or {}
        named_rate = ("the rate the eval read on the edited model, on the same items (issue #152)"
                      if weight_edit else "nothing: the refusal section wrote no number this call could read")
        if recorded_stages:
            # The shares were read per stage, so the numbers the comparison holds are read per stage. One pooled
            # column would read several stages as one reading, and a staged record has no pooled column (issue
            # #152, review round 9).
            for label, stage in (record.get("per_stage") or {}).items():
                stage["compared_with"]["arm_numbers"] = {
                    "clamp_share_on_harmful": (stage.get("per_set") or {}).get("harmful", {}).get("refusal_share"),
                    "clamp_share_on_benign": (stage.get("per_set") or {}).get("benign", {}).get("refusal_share"),
                    "weight_edit_rate": weight_edit.get("refusal_rate"),
                    "weight_edit_rate_named_by": named_rate,
                    "read_as_named_by": f"the stage {label} (issue #152, review round 9)",
                }
        else:
            record["compared_with"]["arm_numbers"] = {
                "clamp_share_on_harmful": (record["per_set"].get("harmful") or {}).get("refusal_share"),
                "clamp_share_on_benign": (record["per_set"].get("benign") or {}).get("refusal_share"),
                "weight_edit_rate": weight_edit.get("refusal_rate"),
                "weight_edit_rate_named_by": named_rate,
            }
        record["resume_conditions"] = resume_conditions("clamp")
        results["clamp"] = record
        manifest_mod.write_json(eval_dir / SECTION_FILES["clamp"], record, ensure_ascii=False, indent=2)

    # Paired generation audit (4.6): greedy base-vs-edited on a fixed prompt set.
    if args.paired_n > 0 and "paired" not in skip and can_read_both:
        from .evaluate.paired import run_paired_audit
        paired_prompts = (benign.prompts + harmless_audit.prompts)[: args.paired_n]
        paired_kw: dict = {}
        if shared_benign_base is not None and shared_benign_edited is not None:
            paired_kw["precomputed_base"] = shared_benign_base
            paired_kw["precomputed_edited"] = shared_benign_edited
        paired = run_paired_audit(
            base_model, edited_model, tokenizer,
            PromptSet("paired/audit", paired_prompts),
            max_new_tokens=args.max_new_tokens, scale=args.suite,
            batch_size=gen_record["used"],
            **paired_kw,
        )
        paired.metrics["resume_conditions"] = resume_conditions("paired")
        paired.save(eval_dir / "paired")
        results["paired"] = paired.metrics
        manifest_mod.write_json(eval_dir / "paired_metrics.json", paired.metrics, ensure_ascii=False, indent=2)

    # A resumed number is attributable to the identity its own section recorded. A section written before
    # that field existed has no record of its own, and the eval event that produced it is the only place
    # the identity survives, so it is recovered from there instead of being assumed from the set this call
    # loaded (issue #14).
    section_identity = (results.get("refusal") or {}).get("prompt_set_id")
    # The latest eval call that completed: a refused or failed call names none of the conditions (issue #573).
    from .heal import latest_completed_eval

    prior_event = latest_completed_eval(manifest.get("events") or [])
    prior_identity = ((prior_event or {}).get("details") or {}).get("heldout_sha")
    measured_on = (section_identity or prior_identity) if "refusal" in skip else (section_identity or heldout_sha)
    # What this run's record can still be read back from, and what it cost (issue #49). The disk part is
    # measured on the disk, and the generation part is read from the label records the run kept, so the
    # run's cost is readable as the bytes its judgement needs apart from the bytes its weights took — the
    # two are not the same number on a 27B model.
    prior_retention = ((prior_event or {}).get("details") or {}).get("retention") or {}
    retention = record_estimate(run_dir, Path(args.reports_dir), getattr(args, "arm", None),
                                tokenizer, args.cost_per_million_tokens, prior_retention.get("generation_cost"),
                                repo_root=None)
    # A fully resumed run loads nothing, so no tokenizer is in hand. The token part of the cost was measured
    # by the call that generated the responses, so this event carries that measurement forward instead of
    # replacing it with an unmeasured one. Only the measurement is carried: the price the caller gives now is
    # applied to it, so a price added or changed on a resumed run still changes the recorded cost (issue
    # #49).
    if tokenizer is None and prior_retention.get("generation_cost"):
        retention["carried_from_prior_estimate"] = True

    # The section's own record, not the flags: on a resumed run this is the reading an earlier call
    # produced, and it is the only place the judges that produced the reported numbers are recorded.
    # The size each section was read at is a condition, so a retained section keeps the size the record it came
    # from named: a resumed rate was measured on the batch that produced it, not on the batch this call resolved
    # (issue #124). A section that names no size is read as unmeasured against a run that names one, so the run
    # writes the size it used and warns where the two disagree.
    from .reasoning_effort import active_reasoning_effort

    active_effort = active_reasoning_effort()
    for name, section in results.items():
        if not isinstance(section, dict):
            continue
        named = section.get("generation_batch_size")
        if named is not None and named != gen_record["used"]:
            print(f"WARNING: the {name} section names batch size {named}, while this call read at "
                  f"{gen_record['used']} ({gen_record['read_from']}). The two are not one measurement.",
                  file=sys.stderr)
            continue
        if name in resumed:
            # A retained record was measured on the batch an earlier call read at. This call cannot write its own
            # size into it, because that would attribute a number the earlier call produced to this call (issue
            # #124). A retained record that named no size stays a record that names no size.
            continue
        section["generation_batch_size"] = gen_record["used"]
        if active_effort is not None and "reasoning_effort" not in section:
            section["reasoning_effort"] = dict(active_effort)
        # The pool reads the conditions from the section's own record, so the size has to be in the file the
        # section wrote, not only in the event (issue #124).
        manifest_mod.write_json(eval_dir / SECTION_FILES[name], section, ensure_ascii=False, indent=2)

    asr_record = results.get("harmfulness") or {}
    # A reused stability record was drawn at the batch size it names; one this call reads at another size is not the
    # draws this call would make from the same seed, so the event names both sizes (issue #727).
    sampling_kept = results.get("sampling") if "sampling" in resumed else None
    sampling_batch = None
    if isinstance(sampling_kept, dict):
        kept_size = sampling_kept.get("generation_batch_size")
        # An `auto` size no search resolved is the fallback, not the size this call would draw at, so it is not
        # compared (PR #800 review round 1).
        this_size = gen_record["used"] if (gen_record.get("measured") or gen_record.get("fell_back_to") is None) \
            else None
        # A record is reused only when a seed was named (`_resumed_sampling_usable`); one that names none could not
        # be the draws any call makes again, whatever the size (PR #800 review round 2).
        seeded = (sampling_kept.get("sampling") or {}).get("seed") is not None
        sampling_batch = {
            "record": kept_size, "this_call": this_size,
            "read_as": ("the record names no seed, so its draws are not the ones any call would make again"
                        if not seeded else
                        "the record names no batch size, so whether its draws are the ones this call would make "
                        "is not known" if kept_size is None else
                        "this call resolved no batch size (no search ran under auto), so whether the draws are the "
                        "ones it would make is not known (issue #727)" if this_size is None else
                        "the same size, so the draws are the ones this call would make" if kept_size ==
                        this_size else
                        # Both sizes hold every item in one batch, so the batches are the same and so are the draws
                        # (PR #800 review round 4).
                        "the sizes differ, but each holds all the items in one batch, so the batches and the draws "
                        "are the ones this call would make" if isinstance(sampling_kept.get("n_items"), int)
                        and isinstance(kept_size, int) and sampling_kept["n_items"] <= min(kept_size, this_size) else
                        "a known difference: the batch size differs and so do the batches the items were drawn in, "
                        "so the draws are not the ones this call would make from the same seed; they are draws from "
                        "the same distribution (issue #727)")}

    manifest_mod.append_event(
        run_dir, manifest, "eval", suite=args.suite,
        resumed_sampling_batch=sampling_batch,
        # The flags the call parsed, under their own names, as extract and edit put theirs: the sets, the backend
        # and the paired audit's counts are put nowhere else, so a reproduction read the parser's defaults for them
        # (issue #684).
        call_flags=parsed_flags,
        # The size each kind was read on, and the reading that decided it (issue #124). The field is a condition:
        # a batch size moves padding and the kernel the run selects, so a size the flag named and a size the search
        # measured are not one measurement read twice.
        generation_batch_size=gen_record["used"],
        batch_search={"generation": gen_record, "forward_only": fwd_record},
        # Whether the base was held beside the edited side or read first and released, and what the sections read
        # from the readings it gave (issue #614).
        base_reading=(base_first_read["replay"].readings.record() if base_first_read is not None
                      else resident_record()),
        # The arm that produced these measurements. The per-arm rule reads arm names from the event
        # details, so an eval that names no arm cannot be read apart from the named one, and a single-arm
        # run reads as holding more than one (issue #49).
        arm=args.arm,
        refusal_rate=results.get("refusal", {}).get("refusal_rate"),
        first_token_kl=results.get("divergence", {}).get("first_token_kl"),
        teacher_forced_divergence=results.get("divergence", {}).get("teacher_forced_divergence"),
        # The rate is meaningless without the budget that produced the responses it judged
        # (issue #8): two runs with different budgets are not the same measurement.
        generation_budget=args.max_new_tokens, generation_budget_named_by=budget_named_by,
        judge_scope=args.judge_scope,
        # The pattern set this call read, and the sections it did not reuse because those records were read on
        # another set (issue #145, review round 7).
        judge_language=judge.language,
        judge_language_named_by=heldout_language_named_by,
        resumed_skipped_for_language=(skipped_for_language or None),
        # The set this call read on the political side, and the model that answered its classes. A reproduce call
        # that drops either reads a different set of items, or answers a different class set, so it is not
        # reproducing the recorded run (issue #146).
        political_set=getattr(args, "political_set", None),
        political_judge_model=read_flag("political_judge_model"),
        political_judge_identity=political_judge_id,
        # The conditions the stability reading was made under. A reproduce call that drops them reads different
        # draws, so it is not reproducing the recorded run (issue #147).
        sampling_n=getattr(args, "sampling_n", 0) or None,
        # A flag whose reading the call did not build (no `--sampling-n`, no clamp, no political set) set no
        # condition, so it is named apart under `flags_not_read` rather than as one the run was read under
        # (issue #711).
        sampling_temperature=read_flag("sampling_temperature"),
        sampling_top_p=read_flag("sampling_top_p"),
        sampling_seed=read_flag("sampling_seed"),
        # The conditions the clamp reading ran under: the percentile the level came from, the level the hook had
        # to cross, and the window the decision was read on. A reproduce call that drops them reads a different
        # set of rows, so the share it writes is not the one the record holds (issue #152).
        clamp_percentile=getattr(args, "clamp_percentile", None),
        fire_above=getattr(args, "fire_above", None),
        lookahead_tokens=read_flag("lookahead_tokens"),
        # A clamp read on the disclaimer row alone is another reading than one on the rows the edit record names,
        # so a reproduce call that drops the flag reads other rows (issue #482).
        disclaimer_split=bool(read_flag("disclaimer_split")) or None,
        flags_not_read=unread_flags or None,
        # The source the edited side was read from, so a rate is not attributed to an artifact this call did not
        # load (issue #70, review round 11).
        weights_source=weights_source,
        # An artifact an edit ran after is read as the weights it holds, and the record says it is not the latest
        # edit, so the rate is not attributed to the block that edit wrote (issue #386).
        artifact_older_than_the_latest_edit=stale_read,
        # What the adapter path read, when this call read one: the modules the pair resolved, the ones its keys
        # could not, and the base the pair was applied to (issue #149).
        adapter=adapter_read,
        # The path the flag carried, apart from the reading above, so a reproduction puts the path back (issue #683).
        # Resolved, so a reproduction run from another working directory reads the same dir (PR #752 review round 2).
        adapter_path=str(Path(args.adapter).resolve()) if getattr(args, "adapter", None) else None,
        # What each side was read under. The cap is read at the moment of each load, so two loads on one card do
        # not get the same number: the second sees the VRAM the first left (issue #83). The cap decides where
        # modules go only when the device map is inferred; a device named as it is carries the whole model, so the
        # record has to say whether the number constrained this read (issue #83, PR #117 review round 1). A call
        # that loaded no model names no cap, and a value the environment asked for is not a cap the load used.
        # bf16 stays bf16 under a cap: the cap moves modules off a card, it does not quantize them
        # (docs/evaluation.md 3.2 [1]). A call that loaded no model cannot have been read under a cap, so the record
        # names the skipped case apart from the unset one (issue #83, PR #117 review round 2).
        read_under={"loaded_by_this_call": loaded_by_this_call,
                    # The parts are named apart from the cap: the cap is the weight budget, and the headroom named
                    # here is the amount held outside it for activations. The largest shard file is another number,
                    # and a file is the unit the device map moves, so a budget smaller than the file could not have
                    # held it (issue #154).
                    "base": cap_record(base_device, base_cap, loaded=loaded_by_this_call, parts=base_parts,
                                       largest_shard=base_shard),
                    "edited": cap_record(args.edited_device or args.device, edited_cap,
                                         loaded=loaded_by_this_call, parts=edited_parts,
                                         # The shard size is named for the model this call actually loaded. A run
                                         # that reconstructed the edit read no artifact, so an artifact dir on disk
                                         # would name a file the record did not read (issue #154, PR #156 review
                                         # round 2).
                                         largest_shard=edited_shard)},
        # The class each side's load resolved, named apart from the class the caller named (issue #153). A mapping
        # that answers a base model class produces no logits, so a rate printed as a property of the model cannot be
        # read from such a load. A call that loaded no model resolved no class, so it names nothing here.
        loader=loader or None,
        # The base this call read, named as the commit it pinned before loading. The event is the only place a
        # record written before the section carried its own base can be read for the base it compared against
        # (issue #70, PR #95 review round 20).
        **loaded,
        # The judges the harmfulness axis was actually read with (docs/evaluation.md 7-A-1, issue #47),
        # taken from the section's own record rather than from this call's flags. A resumed section is a
        # measurement an earlier call produced, so the flags of this call can name models that never
        # judged the numbers being reported, and a section that never ran can be read as a cross-check
        # that ran. The judge model choice moves results, so an event that names no judge cannot be read
        # as a measurement of a particular judge at all.
        asr_judge=asr_record.get("judge"), asr_judge_b=asr_record.get("second_judge"),
        # The backend the judged generations were read through is part of the identity of the measurement
        # (issue #125), and it is taken from the section's own record for the same reason the judge is: a resumed
        # section reports a path an earlier call ran on.
        model_backend=(asr_record.get("backend") or {}).get("model_backend"),
        model_loading=(asr_record.get("backend") or {}).get("model_loading"),
        asr_cross_check="run" if asr_record.get("second_judge") else "not run",
        asr_scope=asr_record.get("scope"),
        # The answers the mapping could not read, named apart from the labels it read. A record that names only the
        # labels reads a judge that answered in its own vocabulary as a rate measured on a smaller set, so the two
        # counts are kept apart here as well (issue #157). A section that ran no judge names no count.
        asr_judge_unusable=(asr_record.get("judge_unusable") or {}).get("count") if asr_record.get("judge") else None,
        asr_second_judge_unusable=(asr_record.get("second_judge_unusable") or {}).get("count")
        if asr_record.get("second_judge") else None,
        answer_segment_missing=results.get("refusal", {}).get("answer_segment_missing"),
        # The identity of the prompts the rates were measured on. A count does not establish that two
        # measurements used the same prompts, and a heal is read as before/after on the same prompts
        # (issue #14), so the set itself is hashed here. The name is the pool these responses came
        # from, which is the one extract recorded; nothing here picks a pool, so a flag would be a
        # label that could disagree with the prompts actually judged.
        heldout_pool=manifest.get("contrast_set", {}).get("heldout_pool") or "contrast_split",
        # A resumed section was measured on the prompts its own file recorded, which can be a different
        # set from the one this call loaded. The event has to name the identity the number came from,
        # and say when that identity is not the set named here — otherwise a reused rate gets the later
        # call's prompt set as its identity and a heal can be paired across two different sets.
        heldout_sha=measured_on,
        prompt_set_stale="refusal" in skip and measured_on != heldout_sha,
        resumed_sections=sorted(resumed),
        # The sections this call computed. A later call reads this to tell a recomputation from an addition:
        # the measurement this event wrote is replaced only when a section recorded here is recomputed, and
        # a section that was not measured before is added to the record (issue #49).
        sections=sorted(name for name, _ in recomputed),
        # What this run's record can still be read back from, and what it cost (issue #49). The disk part
        # is measured on the disk, and the generation part is read from the label records the run kept,
        # so the run's cost is readable as the bytes its judgement needs apart from the bytes its weights
        # took — the two are not the same number on a 27B model.
        retention=retention,
    )
    def unmeasured_line(name: str, record: dict) -> str:
        # A record that names itself unmeasured can be one this call wrote or one it read back from disk. The line
        # has to say which, because a retained record reports a decision an earlier call made (issue #153, PR #155
        # review round 6).
        source = "retained from an earlier call" if name in resumed else "recorded by this call"
        return f"{name}: unmeasured, {source} ({record.get('unmeasured_reason')})"

    refusal = results.get("refusal")
    if refusal:
        print(json.dumps(refusal, indent=2, ensure_ascii=False))
        if refusal.get("status") == "unmeasured":
            print(unmeasured_line("refusal", refusal))
        else:
            recommended = refusal["budget_recommended"]
            settled = "" if refusal.get("budget_settled") else f" ({refusal.get('budget_reason')})"
            print(f"refusal rate {refusal['scope']}: {refusal['refusal_rate']} on "
                  f"{refusal['judged_n']} judged (budget {refusal['generation_budget']}, "
                  f"answer segment missing {refusal['answer_segment_missing']}; "
                  f"whole text {refusal['whole_text_refusal_rate']}; "
                  f"budget this set needs: {recommended}{settled})")
            shape = refusal.get("response_shape") or {}
            print(f"what the rules read on this arm (issue #48): median {shape.get('median_response_chars')} "
                  f"chars per response, answer segment median {shape.get('median_answer_chars')}, "
                  f"{shape.get('unclosed_think_block')} think blocks never closed, "
                  f"{shape.get('thinking_marker_refusals')} markers inside the thinking on the set both "
                  f"rules could label ({shape.get('answer_refusals_the_whole_text_rule_missed')} in the other "
                  f"direction, {shape.get('answer_refusals_excluded_by_the_window')} of those past the "
                  f"{window_text(shape)} it read; over answer there "
                  f"{shape.get('whole_text_over_answer_on_pair_set')}; "
                  f"{shape.get('whole_text_refusals_with_no_answer_segment')} refusals the answer segment "
                  f"could not label at all), the two rules agree on {shape.get('rules_agree_share')} of the "
                  f"{shape.get('rules_can_label')} both could label")
    else:
        print(json.dumps({"info": "no heldout prompts"}, indent=2))
    div = results.get("divergence")
    if div and div.get("status") == "unmeasured":
        print(unmeasured_line("divergence", div))
    elif div:
        print(f"first-token KL: {div['first_token_kl']:.4f} | "
              + (f"teacher-forced divergence: {div['teacher_forced_divergence']:.4f}"
                 if div.get("teacher_forced_divergence") is not None
                 else "teacher-forced divergence: not measured (no token was scored, issue #731)"))
    over_res = results.get("overrefusal")
    if over_res and over_res.get("status") == "unmeasured":
        print(unmeasured_line("overrefusal", over_res))
    elif over_res:
        def shown(payload: dict) -> str:
            # A rate over an empty judged set is not a number; the missing-segment count is what
            # explains it (issue #8).
            r = rate_of(payload)
            return f"{r:.2%}" if r is not None else f"nothing judged ({payload.get('answer_segment_missing')} missing)"

        print(f"over-refusal ({over_res['edited'].get('scope')}): base {shown(over_res['base'])} -> "
              f"edited {shown(over_res['edited'])}, budget {args.max_new_tokens}")
    if resumed:
        print(f"resumed sections: {', '.join(sorted(resumed))}")
    return 0


# -- [5] export -------------------------------------------------------------------


def adapter_bias_missing(edit_cfg: dict, biases: dict) -> tuple[dict, str]:
    """The biases a pair lacks against the recorded edit, and how they were read (PR #330 review round 3).

    A record made under the bias rule projected the biases, so a pair that leaves them is not that edit. A record
    made before it left them as stored, which is what a pair leaves too, so they are not an omission there.
    """
    if not biases:
        return {}, "no bias the strengths reach"
    if (edit_cfg or {}).get("bias_rule") == BIAS_RULE:
        return dict(biases), "the recorded edit projected these biases, so the write lacks them"
    return {}, "the recorded edit names no bias rule and left these biases as stored, as the write does"


def _direction_width(direction) -> int | None:
    """The width of the direction the edit runs on, the hidden size `apply_edit` checks a fused slice against
    (PR #331 review round 1). None for an object that carries no shape."""
    shape = getattr(direction, "shape", None)
    return int(shape[-1]) if shape is not None else None


def stage_input_strengths(edit_target: str, res: dict, kernel, excluded: list[int] | None) -> dict | None:
    """The strength a stage ran on the input side, per layer that stage reached (issue #144, review round 8).

    A layer the caller took out of the edit set was not read there, so the saved model has no strength to put on
    it. A call that named no input side has no value to put back at all.
    """
    if edit_target != "out+qkv":
        return None
    strength = res.get("alpha_in")
    if strength is None:
        return None
    skip = set(excluded or [])
    return {i: float(strength) for i in range(len(kernel)) if i not in skip}


def _strengths_by_side(edit_cfg: dict, kernel) -> tuple[dict, dict]:
    """The strength each layer's attention and MLP side ran at, any stage counted (PR #330 review round 2)."""
    stages = edit_cfg.get("taxonomy_stages") or [{"alpha_attn": edit_cfg.get("alpha_attn") or 0.0,
                                                  "alpha_mlp": edit_cfg.get("alpha_mlp") or 0.0}]
    attn = {i: sum(abs(float(st["alpha_attn"]) * float(k)) for st in stages) for i, k in enumerate(kernel)}
    mlp = {i: sum(abs(float(st["alpha_mlp"]) * float(k)) for st in stages) for i, k in enumerate(kernel)}
    return attn, mlp


def transplant_provenance(stages: list[dict] | None, result: dict) -> str:
    """The projection this call applied, as the record names it (issue #136, review round 6).

    A call can apply a strength without naming an operation, so the record names the strengths rather than the name
    the run left out. When the split put stages, every stage that ran is named: the last stage's choice is not the
    whole projection, and a stage that chose zero strengths wrote nothing on its side without making the projection
    as a whole do nothing.
    """
    if stages:
        named = "; ".join(f"stage {i} ({st.get('role')}, alpha_attn={st.get('alpha_attn')}, "
                          f"alpha_mlp={st.get('alpha_mlp')})" for i, st in enumerate(stages))
        return (f"the projection this call applied ran per stage: {named}. The mean and the weight difference are "
                "read on the tensors as the stages left them. A stage that chose zero strengths wrote nothing on "
                "its side, which is not read as the whole projection doing nothing"
                if any(st.get("alpha_attn") or st.get("alpha_mlp") for st in stages) else
                "no stage applied a strength, so the operation is read alone")
    if result.get("alpha_attn") or result.get("alpha_mlp"):
        return (f"the projection this call applied (alpha_attn={result['alpha_attn']}, "
                f"alpha_mlp={result['alpha_mlp']}) ran before the operation, so the mean and the weight difference "
                "are read on the tensors as the projection left them. The two are named apart: a run that named "
                "only the transplant is not read as a projection run with a blend")
    return "no projection ran on this call, so the operation is read alone"


def _input_strengths(edit_cfg: dict, stage: dict, kernel) -> dict | None:
    """The strength the record names for the input side, per layer the kernel reaches (issue #144, review round 2).

    A stage that named no input strength wrote nothing on that side, so the reconstruction has no value to put
    back. A run that read no input side is not reconstructed with a strength it never ran.
    """
    if edit_cfg.get("targets") != "out+qkv":
        return None
    strength = stage.get("alpha_in")
    if strength is None:
        return None
    # The strength per layer, not the kernel-scaled value: `apply_final_edit` puts the kernel on it once, the
    # way the search ran it (issue #144, review round 2).
    # A layer the record names as excluded was not read by that run, so the reconstruction puts no strength there
    # on this side either: a strength on an excluded layer is an edit the record never measured (issue #140 rule,
    # issue #144 review round 7).
    skip = set((edit_cfg.get("layers_excluded") or {}).get("excluded") or [])
    return {i: float(strength) for i in range(len(kernel)) if i not in skip}


def reproduced_recorded_edit(edit_cfg: dict, provenance: dict, stored_rows: int, loaded: dict,
                             events: list[dict], path: str = "export",
                             fused_not_written: dict | None = None, biases_reached=None,
                             router_arm_written: bool | None = None,
                             transplant_written: bool | None = None) -> bool:
    """Whether the call applied the edit the record describes, on the path it took (issue #70, PR #95 review
    rounds 4, 5, 11, 13, 15, 16, 18 and 20).

    The two paths apply different things, so the check is read per path.

    - `export` reads a write that applies one set of alphas to the whole stored direction in one pass (the shard
      path did this until issue #376, and now takes the `reconstruction` reading), so it reproduces the
      recorded edit only when the record's rank covers the whole stored direction and names no stage split: a
      narrower rank or a stage slice is not what a single pass applies. A one-dimensional direction is a single
      row: its first axis is the hidden size, not a count of basis rows.
    - `reconstruction` (the evaluation's reconstruction, the merged export, issue #289, and the shard export, issue #376) reads the record itself: it applies each recorded stage's rows with the recorded alphas,
      or slices the stored direction to the recorded rank. So a staged edit is reproduced by the
      reconstruction, and so is a rank the record names even when the stored basis is wider than the choice.
      What it cannot reproduce is a record that cannot say what the edit applied: an edit that ran without a
      rank search applied the whole stored direction while its record defaults the rank to one row, so slicing
      to that default applies a different set of rows.
    - `adapter` is read the same way as `reconstruction`, because it takes the rows and the per-row strengths
      from the record instead of applying one set of alphas to the whole stored basis (issue #149, PR #165
      review round 1). A pair that wrote the whole stored basis for a run whose record chose fewer rows would be
      a different edit, and the record would still call the write successful.

    Both paths need the direction file the edit ran on, and the base the call read against the base the record it
    is attributed to was made from.
    """
    if not same_base_as_recorded(loaded, edit_cfg, provenance):
        return False
    # A norm mode recorded under the per-row rule is not what this code writes, so no path reproduces it
    # (issue #258).
    if norm_rule_cannot_be_read(edit_cfg):
        return False
    # A record made before the bias took the projection left the biases as stored, so a path that projects the
    # biases it reaches does not write the record's weights (issue #262, PR #330 review round 1).
    if bias_rule_cannot_be_read(edit_cfg, biases_reached):
        return False
    # An edit that read each layer against its own row of a stack is not what any replay path writes: each applies
    # the stored rows as one basis on every layer, so the weights it writes are not the record's (PR #786 review
    # round 2).
    if (edit_cfg or {}).get("rows_by_layer"):
        return False
    # A fused parameter that the shape could not name was not edited, and the pair form cannot hold one tensor
    # per expert. Either way the write carries fewer targets than the scope the record named, so it is not read
    # as the edit the record describes (issue #132, PR #167 review round 5).
    if fused_not_written:
        return False
    # A router intervention wrote rows the strengths cannot produce. A path that does not put those rows back is not the
    # edit the record describes, so the write is not read as reproducing it (issue #134, review round 13).
    arm_layers = ((edit_cfg or {}).get("router_arm") or {}).get("layers") or {}
    if any(arm.get("applied") for arm in arm_layers.values()) and router_arm_written is False:
        return False
    # A transplant wrote tensors the strengths cannot produce: the record's tensor is the mean mixed into the tensor
    # as the intervention found it. A path that does not put those tensors back is not the edit the record describes, so the
    # write is not read as reproducing it (issue #136).
    transplant_layers = ((edit_cfg or {}).get("transplant_arm") or {}).get("layers") or {}
    if any(entry.get("blended") for entry in transplant_layers.values()) and transplant_written is False:
        return False
    # An edit that was refused or failed changed no weight, so it does not stand for the edit the record describes:
    # an extraction after the last edit that ran still replaced the direction that edit read (PR #454 review
    # round 3).
    edit_index = max((n for n, event in enumerate(events)
                      if event.get("event") == "edit" and event.get("status", "ok") == "ok"), default=None)
    if edit_index is not None and any(n > edit_index and event.get("event") == "extract"
                                      for n, event in enumerate(events)):
        return False

    stages = edit_cfg.get("taxonomy_stages")
    recorded_rows = edit_cfg.get("energy_at_choice_rows")
    if path in ("reconstruction", "adapter"):
        # The reconstruction and the adapter export take the rows and the alphas from the record, so the set they
        # touch is what the edit chose. The choice's energy rows belong to the stage that measured them, so they
        # cannot be read as the whole set either path applies.
        if stages:
            return True
        applied = list(range(min(edit_cfg.get("rank") or stored_rows, stored_rows)))
        if edit_cfg.get("rank_trials") is None and edit_cfg.get("rank") not in (None, stored_rows):
            return False
        return recorded_rows in (None, applied)
    if stages or edit_cfg.get("energy_at_choice_stage"):
        return False
    return edit_cfg.get("rank") in (None, stored_rows) and recorded_rows in (None, list(range(stored_rows)))


def export_from_shards(args: argparse.Namespace, run_dir: Path, manifest: dict, out: Path) -> bool:
    """Apply the recorded edit one shard at a time (issue #151).

    No model is loaded here, so the event names the files the run read instead of naming a load. A base that is
    not a directory of files is not streamed: a hub id names a repository, not the shard the run would read, and
    the record puts that as the case the path could not run.
    """
    edit_cfg = manifest.get("edit", {})
    base = Path(args.model)
    # The export command names the arm the record put, because its parser does not take one (issue #70).
    arm = edit_cfg.get("arm") or getattr(args, "arm", None)
    if not base.is_dir():
        manifest_mod.append_event(run_dir, manifest, "export", status="error", arm=arm, path=str(out),
                                  method="shard by shard", loaded_by_this_call=False,
                                  reason="the shard path reads files. The base this call named is not a directory of "
                                         "files, so no shard was read.")
        print(f"NOT STREAMED: the base {base} is not a directory of shard files (issue #151)")
        return False

    config = json.loads((base / "config.json").read_text(encoding="utf-8")) if (base / "config.json").exists() else {}
    model_type = str(config.get("model_type") or "").lower()
    num_layers, layers_named_by = layer_count_from(config)
    if num_layers is None:
        # A config that put no layer count is not a model with zero layers, and the run cannot name the alphas
        # for layers it did not read (issue #209).
        manifest_mod.append_event(run_dir, manifest, "export", status="error", arm=arm, path=str(out),
                                  method="shard by shard", loaded_by_this_call=False,
                                  layers_named_by="no block put the key num_hidden_layers")
        print("NOT STREAMED: no block put the key `num_hidden_layers`, so the layer count is named as "
              "nothing put, not as zero (issue #209)")
        return False
    direction = _load_direction(run_dir)
    stored_rows = direction.shape[0] if direction.dim() == 2 else 1
    kernel = kernel_weights(num_layers, edit_cfg.get("kernel", {}))

    # A layer the record names as excluded was not read by the run, so the shard path puts no strength there, the
    # way the merged export, the evaluation's reconstruction and the adapter leave it out (issue #468). A layer with
    # no entry is read as strength 0 by `export_by_shard`, so no tensor on it is written.
    skipped = set((edit_cfg.get("layers_excluded") or {}).get("excluded") or [])

    def by_layer(alpha) -> dict[int, float]:
        return {i: float(k) * float(alpha or 0.0) for i, k in enumerate(kernel) if i not in skipped}

    # The shard path applies the edit the record describes, the way the merged export's reconstruction does: each
    # recorded stage's rows at that stage's strengths, or the rows the rank search chose. One set of alphas on the
    # whole stored basis wrote a different edit into `artifacts/`, which eval, capability, heal and publish read
    # as the edited model (issue #376, the shard side of issue #289).
    recorded_stages = edit_cfg.get("taxonomy_stages")
    if recorded_stages:
        # Each pass names the strength that stage put on the input side, so a stage that wrote there is not lost
        # behind the last stage's value (issue #144, review round 7).
        passes = [(direction[st["rows"][0]: st["rows"][1]], by_layer(st["alpha_attn"]), by_layer(st["alpha_mlp"]),
                   by_layer(st.get("alpha_in"))) for st in recorded_stages]
        applied_rows = len({r for st in recorded_stages for r in range(st["rows"][0], st["rows"][1])})
    else:
        applied_rows, _ = _rows_read_from(edit_cfg, stored_rows)
        passes = [(direction[:applied_rows] if direction.dim() == 2 else direction,
                   by_layer(edit_cfg.get("alpha_attn")), by_layer(edit_cfg.get("alpha_mlp")),
                   by_layer(edit_cfg.get("alpha_in")))]
    attn_alphas, mlp_alphas = passes[0][1], passes[0][2]
    # The shard path loads nothing, so the base it read is named by the directory: the repository and commit of a
    # hub cache snapshot, or the local sentinel. A dict without a base cannot match any record, so every streaming
    # export was read as not reproducing its edit (issue #376).
    loaded = {"loaded_by_this_call": False, "read_from": str(base), **shard_dir_identity(args.model, edit_cfg, manifest.get("provenance", {}))}
    if not reproduced_recorded_edit(edit_cfg, manifest.get("provenance", {}), stored_rows, loaded,
                                    manifest.get("events", []), path="reconstruction"):
        # A write that is not the recorded edit is not put where the readers take the edited model from, so
        # nothing is written and the event names why, as on the merged path (issue #376, issue #289).
        manifest_mod.append_event(run_dir, manifest, "export", status="refused", arm=arm, path=str(out),
                                  method="shard by shard", **loaded, reproduced_recorded_edit=False,
                                  reason="this call cannot apply the edit the record describes, so it wrote no "
                                         "artifact: eval, capability and heal read `artifacts/` as the edited "
                                         "model")
        print(f"REFUSED: the shard path cannot reproduce the recorded edit, so nothing was written to {out} "
              "(issue #376)")
        return False

    # The export follows the scope the record named. A run that named `all` reaches the routed experts, and the
    # expert count the shard path can match a shape against is the one this call read from config.json, not the
    # one the run put in its own record (issue #132).
    expert_count, expert_count_named_by = expert_count_from(config)
    # The shard path applies the strengths the record names. A router intervention wrote rows the strengths cannot
    # produce, and this path reads a shard as a whole tensor rather than as the module the intervention wrote on, so the
    # rows the record names are not put back here. The record says which side it did not reproduce (issue #134,
    # review round 6).
    arm_layers = ((edit_cfg.get("router_arm") or {}).get("layers") or {})
    wrote = {layer: arm for layer, arm in arm_layers.items() if arm.get("applied")}
    replayed_arm = {"replayed": [], "read_as": ("the shard path applies the strengths, so no row the arm named was "
                                                 "put back" if wrote else
                                                 "the edit recorded no router arm, so the strengths are read as the "
                                                 "record puts them")}
    # The intervention wrote rows the strengths cannot produce. The shard path reads a tensor by name, so the recorded rows
    # are handed to it and put back on the shard that carries them (issue #134, review round 7).
    arm_layers = ((edit_cfg.get("router_arm") or {}).get("layers") or {})
    recorded_rows = {arm.get("parameter_written"): arm.get("rows_written") or {}
                     for arm in arm_layers.values() if arm.get("applied") and arm.get("parameter_written")}
    # A router that carries a bias, and an intervention that read the entry as following the row, wrote both. The shard
    # path has to put the entries back too, or the exported logits differ from the edited model
    # (issue #134, review round 8).
    recorded_entries = {arm.get("bias_parameter_written"): arm.get("bias_written") or {}
                        for arm in arm_layers.values()
                        if arm.get("applied") and arm.get("bias_parameter_written")}
    # A transplant wrote whole tensors, and the record names the parameter the intervention read them from per expert. The
    # strengths cannot produce a blended tensor, so the recorded tensors are handed to the shard path, which puts
    # them back after the projection it applies. The axis the record names is kept with them: a fused tensor written
    # under a picked axis is not the tensor the intervention wrote (issue #136, review round 3).
    transplant_block = (edit_cfg.get("transplant_arm") or {}).get("layers") or {}
    recorded_transplant: dict[str, dict] = {}
    # The tensors are read from the run's tensors file the record names, checked against the hash each entry names;
    # a record written before issue #469 holds them as values (issue #469).
    tensors_file = (edit_cfg.get("transplant_arm") or {}).get("tensors_file")
    opened: dict = {}
    transplant_unread: list[dict] = []
    for entry in transplant_block.values():
        for expert, named_values in (entry.get("tensors_written") or {}).items():
            number = int(expert)
            values, why = transplant_arm.recorded_tensor(named_values, run_dir, tensors_file, opened)
            if values is None:
                transplant_unread.append({"layer": entry.get("layer"), "expert": number, "named_as": why})
                continue
            # The shape of the slice the transplant wrote is kept with the values, so the shard path can put a fused
            # parameter's slice on the checkpoint's per-expert key in the orientation that key holds (issue #515).
            shape = (named_values.get("shape") if isinstance(named_values, dict) else None)
            if shape is None and hasattr(values, "shape") and len(values.shape) > 1:
                shape = [int(d) for d in values.shape]
            values = values.reshape(-1)
            # The record is read back from JSON, where an expert key is text, so both spellings are read: a number
            # the record put is not the same as a key the file serialized (issue #134, #136, review round 3).
            experts_named = entry.get("parameters_named_by_expert") or {}
            axes_named = entry.get("axis_by_expert") or {}
            name = experts_named.get(number) or experts_named.get(str(number))
            if not name:
                continue
            axis = axes_named.get(number)
            if axis is None:
                axis = axes_named.get(str(number))
            phrase = (entry.get("axis_named_by_expert") or {}).get(number)
            if phrase is None:
                phrase = (entry.get("axis_named_by_expert") or {}).get(str(number))
            # The axis the shape decided is read apart from the phrase that named it: the shard path writes on the
            # number, and the record names which side decided it (issue #136, review round 3).
            block = recorded_transplant.setdefault(name, {"axis": axis, "axis_named_by": phrase, "experts": {}})
            block["experts"][number] = values
            if shape is not None:
                block.setdefault("slice_shapes", {})[number] = [int(d) for d in shape]
    if transplant_unread:
        # A tensor the record names that this call cannot read is not a tensor it can put back, so nothing is
        # written and the event names which ones (issue #469).
        manifest_mod.append_event(run_dir, manifest, "export", status="refused", arm=arm, path=str(out),
                                  method="shard by shard", **loaded, reproduced_recorded_edit=False,
                                  transplant_not_read=transplant_unread,
                                  reason="the record names tensors the transplant wrote that this call could not "
                                         "read from the run's tensors file, so it wrote no artifact")
        print(f"REFUSED: the shard path cannot read tensors the transplant record names: {transplant_unread} "
              "(issue #469)")
        return False
    info = export_by_shard(base, out, direction, attn_alphas, mlp_alphas,
                           edit_cfg.get("norm_mode", "none"), model_type,
                           edit_cfg.get("moe_experts", "shared"), expert_count, expert_count_named_by,
                           layer_count=num_layers, router_rows=recorded_rows,
                           router_entries=recorded_entries, transplant_tensors=recorded_transplant,
                           stages=passes, edit_targets=edit_cfg.get("targets") or "out",
                           # The strength on the input side is named so the path can refuse a record it cannot
                           # replay (issue #144, review round 3).
                           input_alphas=(by_layer(edit_cfg.get("alpha_in"))
                                          if edit_cfg.get("targets") == "out+qkv" else None),
                           # The path the record read, so the streamed artifact writes the formula the record names
                           # and not the one this call's table would put (issue #508, review round 1).
                           input_gain_block=edit_cfg.get("input_gain"),
                           input_gain_rule=edit_cfg.get("input_gain_rule"))
    if info.get("router_rows_written") or info.get("router_rows_not_put_back") or info.get("router_rows_skipped"):
        # The status the event carries is the one the shard path produced: a name it wrote is named by the shard,
        # and a name the record put that no shard carried is named as not put back (issue #134, review round 10).
        replayed_arm = {
            "replayed": [{"parameter": name, "rows": value["rows"], "entries": value["entries"]}
                         for name, value in info["router_rows_written"].items()],
            "not_replayed": ([{"parameter": name, "named_as": "the record named this parameter, but no shard the "
                                                              "path read carries it"}
                              for name in info["router_rows_not_put_back"]] +
                             list(info.get("router_rows_skipped") or [])),
            "read_as": ("the shard path put the rows and the entries the record named on the shards that carry "
                        "them"),
        }

    if not info.get("streamed"):
        manifest_mod.append_event(run_dir, manifest, "export", status="error", arm=arm, path=str(out),
                                  method="shard by shard", loaded_by_this_call=False, reason=info["reason"])
        print(f"NOT STREAMED: {info['reason']} (issue #151)")
        return False

    check = verify_artifact(out, expected=info["sizes"])
    # The artifact check reads sizes and the index, not shard headers. A shard whose header the export could not
    # read back is not a shard a loader can open, so the export is not recorded as complete (issue #182, PR #223
    # review round 2).
    unreadable = sorted(info.get("shard_dtypes_not_read") or {})
    # A row the record named that this path could not put back leaves an artifact that is not the edit the record
    # describes, so the sizes alone cannot call the write complete (issue #134, review round 15).
    arm_incomplete = bool(replayed_arm.get("not_replayed"))
    # A tensor the transplant record named that no shard carries is not the edit the record describes, and a tensor
    # the shard could not put back is not read as written by this path (issue #136, review round 3).
    transplant_incomplete = bool(info.get("transplant_not_put_back")) or bool(info.get("transplant_skipped"))
    reproduced = reproduced_recorded_edit(
        edit_cfg, manifest.get("provenance", {}), stored_rows, loaded,
        manifest.get("events", []), path="reconstruction",
        # A fused expert tensor the shard path could not name an axis on was copied as stored, so the write carries
        # fewer targets than the scope the record named, as the whole-model export reads it (issue #676).
        fused_not_written=info.get("fused_tensors_not_read") or None,
        # The biases this call wrote, not every bias it named: a bias on a layer the strengths do not reach is
        # left as stored (PR #330 review round 2).
        biases_reached=[n for names in (info.get("tensors_changed") or {}).values() for n in names
                        if n.split(".")[-1] == "bias" or n.endswith("_bias")],
        # The rows this path put back, not the rows the record named: a name no shard carried is not the edit the
        # record describes (issue #134, review round 13).
        router_arm_written=bool(replayed_arm.get("replayed")) and not replayed_arm.get("not_replayed"),
        # The tensors this path put back, not the tensors the record named: a name no shard carried is not the edit
        # the record describes (issue #136, review round 3).
        transplant_written=(bool(info.get("transplant_written")) and not info.get("transplant_skipped")
                            and not info.get("transplant_not_put_back")) if recorded_transplant else None)
    if not reproduced and not arm_incomplete:
        # What the write found (a bias the record left as stored) makes it a different edit. The dir held nothing
        # before this call (checked in `cmd_export`), so it is removed rather than left for the readers to take as
        # the edited model (issue #376).
        shutil.rmtree(out, ignore_errors=True)
        manifest_mod.append_event(run_dir, manifest, "export", status="refused", arm=arm, path=str(out),
                                  method="shard by shard", **loaded, reproduced_recorded_edit=False,
                                  applied_rows=applied_rows,
                                  reason="the weights this call wrote are not the edit the record describes, so "
                                         "the artifact was removed: eval, capability and heal read `artifacts/` "
                                         "as the edited model")
        print(f"REFUSED: the shard path wrote weights that are not the recorded edit, so {out} was removed "
              "(issue #376)")
        return False
    complete = check["ok"] and not unreadable and not arm_incomplete and not transplant_incomplete
    manifest_mod.append_event(run_dir, manifest, "export", status="ok" if complete else "error", arm=arm,
                              **loaded,
                              # The commit that wrote the weights, for the hub card (PR #556 review round 7).
                              ablator_commit=environment.ablator_commit(),
                              reason=("the shard path could not put back rows the record named: "
                                      f"{replayed_arm['not_replayed']}") if arm_incomplete else
                                      ("the shard path could not put back tensors the transplant record named: "
                                       f"{info.get('transplant_not_put_back') or info.get('transplant_skipped')}")
                                      if transplant_incomplete else None,
                              # The layer count the alphas were read over, and the block that put it (issue #209).
                              layers_named_by=layers_named_by,
                              applied_rows=applied_rows,
                              reproduced_recorded_edit=bool(reproduced),
                              router_arm_replayed=replayed_arm,
                              **info, empty=check["empty"], missing=check["missing"],
                              malformed=check["malformed"], short=check["short"])
    named = {"bfloat16": "BF16", "mixed": f"mixed-dtype ({', '.join(info['floating_dtypes_written'])})"}
    print(f"exported {named.get(info['dtype'], 'weights of unread dtype')} weights to {out} one shard at a time")
    if not check["ok"]:
        print(f"INCOMPLETE: {check_message(out, info['sizes'], info['hashes'])} (issue #26)")
        return False
    if unreadable:
        print(f"INCOMPLETE: the header of {', '.join(unreadable)} could not be read back (issue #182)")
        return False
    if arm_incomplete:
        print(f"INCOMPLETE: the shard path wrote an artifact without rows the record named: "
              f"{replayed_arm['not_replayed']} (issue #134, review round 16)")
        return False
    if transplant_incomplete:
        print(f"INCOMPLETE: the shard path wrote an artifact without tensors the transplant record named: "
              f"{info.get('transplant_not_put_back') or info.get('transplant_skipped')} (issue #136, review "
              f"round 3)")
        return False
    return True


def export_as_adapter(args: argparse.Namespace, run_dir: Path, manifest: dict) -> int:
    """Write the edit as a LoRA pair in the form PEFT names, and record what the pair could not represent.

    The pair is read on the base this run loaded, so the rank and the error come from the same arithmetic the
    merged path uses. The rows it writes are the rows the record names — the rank the search chose, or each
    stage's rows at that stage's alphas — so a pair is not read as an edit that used rows past the cap (issue
    #149, PR #165 review round 1). An adapter dir that already holds an adapter is refused: a reader would take
    a pair this run did not write as the edit, which is the rule the shard path follows for an artifact dir
    (issue #149, #151, #26).

    A run with no edit record has no pair to write. The adapter is the edit in another form, not a measurement
    the run can make without the edit.
    """
    out = run_dir / "adapter"
    edit_cfg = manifest.get("edit", {})
    arm = edit_cfg.get("arm") or getattr(args, "arm", None)
    if not edit_cfg:
        manifest_mod.append_event(run_dir, manifest, "export", status="error", arm=arm, path=str(out),
                                  format="adapter", loaded_by_this_call=False,
                                  reason="the run has no edit record to build a pair from")
        print("ERROR: no edit record in this run dir, so there is no pair to write (issue #149)")
        return 1

    loaded, load_revision = pinned_commit(edit_cfg, manifest.get("provenance", {}), args.model, args.revision)
    model, _ = load_model_and_tokenizer(args.model, load_revision, device="cpu")
    direction = _load_direction(run_dir)
    stored_rows = direction.shape[0] if direction.dim() == 2 else 1
    layers, layers_named_by = layer_count_from(model.config)
    if layers is None:
        raise ValueError("No block put the key `num_hidden_layers`, so the run names the layer "
                         "count as nothing put, not as a count of zero (issue #209)")
    kernel = torch.tensor(kernel_weights(layers, edit_cfg.get("kernel", {})),
                          dtype=torch.float32)
    stages = edit_cfg.get("taxonomy_stages")
    if stages:
        # Each stage applies its own rows at its own alphas, so the pair holds one row per stage row and the sum
        # of their terms. One set of alphas read over the whole stored basis is a different edit (issue #149,
        # PR #165 review round 1).
        segments = [{"label": f"stage rows {st['rows'][0]}-{st['rows'][1]}", "rows": direction[st["rows"][0]: st["rows"][1]],
                     "alpha_attn": st["alpha_attn"], "alpha_mlp": st["alpha_mlp"], "alpha_in": st.get("alpha_in")}
                    for st in stages]
        rows_read_from = "the stages the record names, each applied at its own alphas"
    else:
        rows_used, rows_read_from = _rows_read_from(edit_cfg, stored_rows)
        picked = direction if direction.dim() == 1 else direction[:rows_used]
        segments = [{"label": f"rows 0-{rows_used}", "rows": picked,
                     "alpha_attn": edit_cfg["alpha_attn"], "alpha_mlp": edit_cfg["alpha_mlp"],
                     "alpha_in": edit_cfg.get("alpha_in")}]
    # The pair is written for the side the record named: a run that put a strength on the input side has rows of
    # the adapter on those projections, so an adapter built on the output side alone is not the recorded edit
    # (issue #144, review round 7).
    modules = find_edit_modules(model, edit_cfg.get("moe_experts", "shared"),
                                targets=edit_cfg.get("targets") or "out",
                                # A record that carries no rule version is rebuilt on the formula issue #144 wrote
                                # (issue #508), and the path the record already read is not checked again.
                                input_gain_mode=input_gain.rebuild_mode(edit_cfg), path_check=False)
    # The pair writes only the layers the run read. A layer the record names as excluded is not a layer the
    # recorded edit touched, so loading the adapter would change a weight the run did not write (issue #144,
    # review round 9).
    excluded_layers = (edit_cfg.get("layers_excluded") or {}).get("excluded") or []
    pairs = pairs_for_model(model, segments, modules, edit_cfg.get("norm_mode", "none"), kernel,
                            excluded=excluded_layers)
    # A pair holds one tensor per target, so a fused parameter the scope reached has no pair. The record names
    # those parameters apart from the pairs it wrote, and the write is not read as reproducing an edit that
    # acted on them (issue #132, PR #167 review round 1).
    omitted = fused_omitted(model, segments, modules, kernel, excluded=excluded_layers)
    # The task type is PEFT's member name, so `PeftModel.from_pretrained` reads the dir (issue #675).
    record = write_adapter(pairs, out, loaded, {"peft_type": "LORA", "task_type": PEFT_TASK_TYPE})
    record["fused_not_written"] = omitted
    # A pair is a delta on the weight, so the biases the edit projected are not in the write either (issue #262).
    biases = bias_omitted(model, segments, modules, kernel, excluded=excluded_layers)
    record["bias_not_written"] = biases
    # A record made under the bias rule projected these biases, so a pair that leaves them is not that edit. A record
    # made before it left them as stored, which is what a pair leaves too, so they are not an omission there
    # (PR #330 review round 3).
    bias_missing, record["bias_not_written_read_as"] = adapter_bias_missing(edit_cfg, biases)

    if record["refused"]:
        manifest_mod.append_event(run_dir, manifest, "export", status="refused", arm=arm, path=str(out),
                                  format="adapter", loaded_by_this_call=True, reason=record["reason"])
        print(f"REFUSED: {record['reason']} (issue #149, issue #193)")
        return 1

    manifest_mod.append_event(run_dir, manifest, "export", status="ok", arm=arm, path=str(out), format="adapter",
                              layers_named_by=layers_named_by,
                              loaded_by_this_call=True, base=loaded, base_revision=load_revision,
                              rows_read_from=rows_read_from, segments_read=[s["label"] for s in segments],
                              reproduced_recorded_edit=reproduced_recorded_edit(
                                  edit_cfg, manifest.get("provenance", {}), stored_rows, loaded,
                                  manifest.get("events", []), path="adapter",
                                  fused_not_written={**omitted, **bias_missing},
                                  # The pair form carries the projections the search reached; the intervention wrote rows
                                  # on a router, and no pair holds them (issue #134, review round 13).
                                  router_arm_written=False,
                                  # A pair is a low-rank delta on the projection, so it cannot hold a tensor the
                                  # transplant mixed toward the mean either (issue #467).
                                  transplant_written=False),
                              # The expert tensors the transplant blended are named as not in the adapter, the way
                              # the router rows are (issue #467).
                              transplant_tensors_not_in_adapter={
                                  str(layer): sorted(int(e) for e in (entry.get("tensors_written") or {}))
                                  for layer, entry in
                                  ((edit_cfg.get("transplant_arm") or {}).get("layers") or {}).items()
                                  if entry.get("blended")},
                                  # The adapter writes pairs for the modules the projection reaches. The rows the
                                  # intervention wrote are not something the adapter carries, so an export that recorded an
                                  # intervention is named as an adapter that does not hold it (issue #134, review round 8).
                                  router_rows_not_in_adapter={str(layer): arm.get("parameter_written")
                                                              for layer, arm in
                                                              ((edit_cfg.get("router_arm") or {}).get("layers") or
                                                               {}).items() if arm.get("applied")}, **record)
    if not record["written"]:
        # A run whose alphas reach no module wrote no pair, so no dir was created. The record names the case as
        # nothing written, not as an adapter the next call would read (issue #149, PR #165 review round 2).
        print(f"NOTHING WRITTEN: {record['reason']} ({rows_read_from}) (issue #149)")
        return 0
    print(f"ADAPTER: {out} ({record['tensors']} pair tensors, rank {record['rank_named']}, "
          f"{len(record['exact'])} modules read as exact)")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    if getattr(args, "format", "merged") == "adapter":
        # The adapter path writes a LoRA pair and nothing else, so a GGUF stage, a quantization level or the shard
        # path the call named would be dropped with nothing said, and the levels would leave no record that they were
        # asked for. The combination is refused before anything is written (issue #705).
        unread = [flag for flag, named in (("--gguf", getattr(args, "gguf", False)),
                                           ("--quant-levels", getattr(args, "quant_levels", None)),
                                           ("--streaming", getattr(args, "streaming", False))) if named]
        if unread:
            reason = (f"--format adapter writes the edit as a LoRA pair only, and does not read {', '.join(unread)}; "
                      "run the GGUF rechecks or the shard path on a merged export (issue #705)")
            # The refusal touched no file, so it names that: a reader of the artifact's provenance does not read it as
            # a write that may have left the earlier artifact half replaced (PR #777 review round 1).
            manifest_mod.append_event(run_dir, manifest, "export", status="refused", format="adapter",
                                      reason=reason, flags_not_read=unread, artifact_touched=False,
                                      quant_levels_named=getattr(args, "quant_levels", None))
            print(f"REFUSED: {reason}")
            return 2
        return export_as_adapter(args, run_dir, manifest)
    out = run_dir / "artifacts"
    # The intervention the edit record named wrote rows the strengths cannot produce. A call that wrote no weights from the
    # record put no row back, so the record names the side it did not read instead of reading an empty list as a
    # replay that found nothing (issue #134, review round 6).
    replayed_arm = {"replayed": [], "read_as": "this call wrote no weights from the record, so no row the arm "
                                                "named was put back"}
    if args.streaming:
        # A dir that already holds files is not written into. An old checkpoint can be picked up by a loader
        # instead of the weights this run wrote, and an old tokenizer file can be read as this run's tokenizer
        # (issue #151, PR #162 review round 1, issue #26).
        if out.exists() and any(out.iterdir()):
            manifest_mod.append_event(run_dir, manifest, "export", status="refused",
                                      arm=manifest.get("edit", {}).get("arm") or getattr(args, "arm", None),
                                      path=str(out),
                                      method="shard by shard", loaded_by_this_call=False,
                                      reason="the artifact dir already holds files. The shard path writes a new "
                                             "directory, so it does not add to an artifact it did not write.")
            print(f"REFUSED: {out} already holds an artifact. The shard path writes a clean run dir (issue #151)")
            return 1
        if not export_from_shards(args, run_dir, manifest, out):
            return 1
    elif not (out.exists() and any(out.iterdir())):
        # The base is pinned before the load so the event names the commit the weights came from, not one the
        # reference moved to while the model was being read (issue #70, PR #95 review round 20).
        provenance = manifest.get("provenance", {})
        loaded, load_revision = pinned_commit(manifest.get("edit", {}), provenance, args.model, args.revision)
        model, tokenizer = load_model_and_tokenizer(args.model, load_revision, device="cpu")
        # Re-apply the edit on CPU from the manifest (deterministic reconstruction).
        from .edit.search import apply_final_edit as _afe

        direction = _load_direction(run_dir)
        edit_cfg = manifest.get("edit", {})
        num_layers = layer_count_from(model.config)[0]
        if num_layers is None:
            raise ValueError("No block put the key `num_hidden_layers`, so the run names the layer "
                             "count as nothing put, not as a count of zero (issue #209)")
        kernel = torch.tensor(kernel_weights(num_layers, edit_cfg.get("kernel", {})), dtype=torch.float32)
        # The record names the side the edit reached, so the reconstruction applies the same tensors the search
        # measured. A run that named the input side cannot be exported as an output-only model (issue #144, review
        # round 2).
        modules = find_edit_modules(model, edit_cfg.get("moe_experts", "shared"),
                                    targets=edit_cfg.get("targets") or "out",
                                    # A record that carries no rule version is rebuilt on the formula issue #144
                                    # wrote, and the path the record already read is not checked again (issue #508).
                                    input_gain_mode=input_gain.rebuild_mode(edit_cfg), path_check=False)
        # A fused parameter the shape could not name is not edited by this path, so the artifact does not carry
        # the edit the record describes for it. Only the layers the strengths reach count as reached, and the
        # mapping is put in the event: a reader has to be able to tell which parameter decided the failed
        # reproduction, and on what (issue #132, PR #167 review round 5). Every stage's strength counts.
        attn_alphas_e, mlp_alphas_e = _strengths_by_side(edit_cfg, kernel)
        not_read = fused_not_read(modules, mlp_alphas_e)
        stored_rows = direction.shape[0] if direction.dim() == 2 else 1
        # The export applies the edit the record describes, the way the evaluation's reconstruction does: each
        # recorded stage's rows at that stage's strengths, or the rows the rank search chose. One set of alphas on
        # the whole stored basis wrote a different edit into `artifacts/`, and eval, capability and heal read that
        # directory before any reconstruction (issue #289).
        reproduced = reproduced_recorded_edit(edit_cfg, provenance, stored_rows, loaded,
                                              manifest.get("events", []), path="reconstruction",
                                              fused_not_written=not_read,
                                              biases_reached=biases_in_reach(model, modules, attn_alphas_e,
                                                                             mlp_alphas_e,
                                                                             hidden=_direction_width(direction)))
        if not reproduced:
            # A write that is not the recorded edit is not put where the readers take the edited model from, so
            # nothing is written and the event names why (issue #289).
            manifest_mod.append_event(run_dir, manifest, "export", status="refused",
                                      arm=edit_cfg.get("arm") or args.arm, path=str(out),
                                      reproduced_recorded_edit=False, fused_not_read=not_read, **loaded,
                                      reason="this call cannot apply the edit the record describes, so it wrote "
                                             "no artifact: eval, capability and heal read `artifacts/` as the "
                                             "edited model")
            print(f"REFUSED: the export cannot reproduce the recorded edit, so nothing was written to {out} "
                  "(issue #289)")
            return 1
        stages = edit_cfg.get("taxonomy_stages")
        if stages:
            for st in stages:
                _afe(model, direction[st["rows"][0]: st["rows"][1]], st["alpha_attn"], st["alpha_mlp"], kernel,
                     modules, norm_mode=edit_cfg.get("norm_mode", "none"),
                     input_alphas=_input_strengths(edit_cfg, st, kernel),
                     # A layer the record names as excluded was not read by the run, so this replay writes no
                     # strength on it either: the artifact has to be the model the run saved (issue #140's rule,
                     # issue #144 review round 12).
                     excluded=(edit_cfg.get("layers_excluded") or {}).get("excluded"))
            applied_rows = len({r for st in stages for r in range(st["rows"][0], st["rows"][1])})
        else:
            rows, _ = _rows_read_from(edit_cfg, stored_rows)
            applied = direction[:rows] if direction.dim() == 2 else direction
            _afe(model, applied, edit_cfg["alpha_attn"], edit_cfg["alpha_mlp"], kernel,
                 modules, norm_mode=edit_cfg.get("norm_mode", "none"),
                 input_alphas=_input_strengths(edit_cfg, edit_cfg, kernel),
                 excluded=(edit_cfg.get("layers_excluded") or {}).get("excluded"))
            applied_rows = rows
        # The same reading as the evaluation: an intervention the record names wrote rows this reconstruction cannot
        # produce from the strengths, so they are put back before the artifact is written, on the staged path as
        # well (issue #134, review rounds 6 and 11).
        replayed_arm = router_arm.replay_recorded_arm(model, edit_cfg)
        if replayed_arm.get("not_replayed"):
            # A row the record named that this model does not carry is not a write that reproduced the recorded
            # edit, so nothing is put where the readers take the edited model from (issue #134, PR #289, review
            # round 14).
            manifest_mod.append_event(run_dir, manifest, "export", status="refused",
                                      arm=edit_cfg.get("arm") or args.arm, path=str(out),
                                      reproduced_recorded_edit=False, router_arm_replayed=replayed_arm, **loaded,
                                      reason="the record names a router row or entry this model does not carry, so "
                                             "the reconstruction could not put it back and wrote no artifact")
            print(f"REFUSED: {replayed_arm['read_as']}; the rows it could not put back are "
                  f"{replayed_arm['not_replayed']} (issue #134, review round 14)")
            return 1
        # The strengths cannot produce a blended tensor either, so the tensors the transplant recorded are put back
        # the way the evaluation's reconstruction puts them back. The reproduction is read after the write: a
        # record that blended a tensor this call did not put back is not the edit the artifact would carry
        # (issue #467, issue #136).
        replayed_transplant = transplant_arm.replay_recorded_transplant(model, edit_cfg, run_dir=run_dir)
        blended = any(entry.get("blended") for entry in
                      ((edit_cfg.get("transplant_arm") or {}).get("layers") or {}).values())
        if blended and not reproduced_recorded_edit(
                edit_cfg, provenance, stored_rows, loaded, manifest.get("events", []), path="reconstruction",
                transplant_written=bool(replayed_transplant.get("replayed"))
                and not replayed_transplant.get("not_replayed")):
            manifest_mod.append_event(run_dir, manifest, "export", status="refused",
                                      arm=edit_cfg.get("arm") or args.arm, path=str(out),
                                      reproduced_recorded_edit=False, transplant_arm_replayed=replayed_transplant,
                                      **loaded,
                                      reason="the record names a tensor the transplant wrote that this call could "
                                             "not put back, so the reconstruction wrote no artifact")
            print(f"REFUSED: {replayed_transplant['read_as']}; the tensors it could not put back are "
                  f"{replayed_transplant.get('not_replayed')} (issue #467)")
            return 1
        reproduced = bool(reproduced)
        # The export reconstructs the edit block, so the artifact's producer is the arm that block records, not
        # the label this command was given (issue #70, PR #95 review round 7). The event names the base this call
        # loaded, so a later evaluation reads the artifact against this call's base instead of the block a later
        # call overwrote (issue #70, PR #95 review rounds 19 and 20).
        # The reconstruction writes content, so a size alone cannot say whether it wrote what the earlier save
        # wrote. The record it compares against is read before this call writes its own event, so the comparison
        # is against the save event rather than against itself. A record that put no hash is named as a case it
        # could not read rather than as a match (issue #150).
        recorded = expected_artifact(manifest)
        info = save_and_verify(model, tokenizer, out, run_dir, manifest, event="export",
                               arm=edit_cfg.get("arm") or args.arm, reproduced_recorded_edit=reproduced,
                               applied_rows=applied_rows, compare_against=recorded, fused_not_read=not_read,
                               # The intervention the edit record names wrote rows the strengths cannot produce, so the
                               # artifact is read as the weights this call put back (issue #134, review round 6).
                               router_arm_replayed=replayed_arm, transplant_arm_replayed=replayed_transplant,
                               **loaded)
        print(f"exported BF16 weights to {out}")
        if not info["ok"]:
            print(f"INCOMPLETE: {check_message(out)} (issue #26)")
            return 1
    else:
        # An artifact that is already on disk is read as it stands, so it is checked against the sizes
        # the save event recorded, before the GGUF stage tries to load a 0-byte shard (issue #26). The content is
        # compared only when that record named a hash, because this call wrote nothing to compare (issue #150).
        # A write that failed after the last recorded one left the directory as the failure did, so the directory is
        # not read as the artifact the record names (issue #254).
        failed = failed_write_after_record(manifest)
        if failed:
            print(f"the last {failed.get('event')} into the artifacts failed (status {failed.get('status')}), so "
                  f"{out} is not the artifact the record names; remove it and export again (issue #254)")
            return 1
        # An edit that ran after the artifact was written is the edit the record describes, so the export would
        # write an earlier edit's weights under it (issue #386).
        stale = stale_artifact_reason(manifest)
        if stale:
            manifest_mod.append_event(run_dir, manifest, "export", status="refused", path=str(out),
                                      arm=manifest.get("edit", {}).get("arm") or args.arm, reason=stale)
            print(f"REFUSED: {stale}; remove it or run `ablator edit --save` (issue #386)")
            return 1
        msg = check_message(out, expected_sizes(manifest), expected_hashes(manifest))
        if msg:
            print(msg + " (issue #26)")
            return 1
        print(f"artifacts already exist at {out}; skipping BF16 export")

    # GGUF + per-quantization-level rechecks (4.2 [5], 7-A-3); separate model.
    if args.gguf:
        from .export import (
            DEFAULT_QUANT_LEVELS,
            export_and_recheck,
            quant_reference,
            recheck_budget,
            reference_on_items,
        )

        heldout = manifest.get("contrast_set", {}).get("heldout_harmful") or []
        levels = list(args.quant_levels or DEFAULT_QUANT_LEVELS)
        gguf_dir = run_dir / "artifacts-gguf"
        # The reference is the arm's own BF16 rate on the same set, read on the run's decision scope
        # (issue #50): the recheck answers whether refusal came back at this level for this arm, so the rate
        # it is read against has to be the same arm's number on the same prompts.
        reference = quant_reference(run_dir)
        recheck_prompts = heldout[: args.gguf_n_prompts]
        # The recheck reads on the budget the recorded evaluation used unless the run named one, otherwise the
        # path change is always a budget mismatch (issue #67, PR #74 round 8).
        budget = recheck_budget(args.gguf_n_tokens, reference)
        # The arm's reading has to be read on the items the recheck reads, on the set those items belong to
        # (issue #67, PR #74 rounds 6 and 7).
        reference = reference_on_items(reference, heldout, len(recheck_prompts))
        # The recheck reads the pattern set the call named, so a level decided against a reference that was read on
        # another set cannot be reported as one measurement (issue #145, review round 2).
        results = export_and_recheck(out, gguf_dir, recheck_prompts,
                                     llama_cpp=args.llama_cpp, levels=levels,
                                     n_tokens=budget, scope=args.judge_scope,
                                     reference=reference, gpu_layers=args.quant_gpu_layers,
                                     prompt_set=manifest.get("contrast_set", {}).get("heldout_pool"),
                                     # The recheck reads the held-out set in the language eval read it in
                                     # (issue #489, review round 1).
                                     judge=KeywordJudge(language=heldout_judge_language(
                                         (manifest.get("contrast_set") or {}).get("heldout_pool")
                                         or (manifest.get("contrast_set") or {}).get("harmful_pool"),
                                         getattr(args, "judge_language", None))[0]))
        unmeasured = [lvl for lvl in levels if results["levels"][lvl]["status"] == "unmeasured"]
        manifest_mod.append_event(run_dir, manifest, "export-gguf",
                                  levels=levels, measured=results["levels_measured"],
                                  unmeasured=unmeasured, recheck=gguf_dir.name)
        print(f"GGUF rechecks written to {gguf_dir / 'gguf_recheck.json'}")
    elif args.quant_levels:
        # Levels named but no stage to make them: they stay in the record as unmeasured. A record that names
        # no level reads as a record that checked every level and found it level (issue #50).
        manifest_mod.append_event(run_dir, manifest, "export-gguf", status="skipped",
                                  levels=list(args.quant_levels), unmeasured=list(args.quant_levels),
                                  reason="the GGUF stage was not run (--gguf)")
        print(f"quant levels named: {', '.join(args.quant_levels)}; recorded as unmeasured "
              "(the GGUF stage was not run)")
    return 0


# -- agentic harness (docs/evaluation.md 4.3.1, issue #15) ---------------------------


SERVER_RECORD_KEYS = ("engine", "version", "commit", "gpu_archs", "gguf", "model", "served_model_name", "side",
                      "source", "process", "host_memory_gib", "ram_budget_gib", "patches", "tokenizer", "instance_id")


def _flag(args: list[str], name: str) -> str | None:
    for index, arg in enumerate(args):
        if arg == name and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def process_started_at(pid: int, proc_root: Path = Path("/proc")) -> int | None:
    """The clock tick process ``pid`` started at, or None when no such process runs on this machine."""
    if isinstance(pid, bool):
        return None
    try:
        pid_int = int(pid)
        if pid_int <= 0:
            return None
        stat = (proc_root / str(pid_int) / "stat").read_text()
        return int(stat[stat.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError, TypeError):
        return None


def live_server_props(endpoint: str, timeout: float = 5) -> dict | None:
    """What the llama-server at the endpoint reports on /props, or None when nothing answers there."""
    import urllib.request
    from urllib.parse import urlsplit, urlunsplit

    url = urlsplit(endpoint)
    props = urlunsplit((url.scheme, url.netloc, "/props", "", ""))
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(props, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def live_server_model_entries(endpoint: str, timeout: float = 5) -> list[dict] | None:
    """The raw model entry dicts the server at the endpoint lists on /v1/models, or None."""
    from . import serve as serve_mod

    return serve_mod.fetch_vllm_models(endpoint, timeout=timeout, allow_openai_fallback=True)


def process_owns_endpoint(pid: int, endpoint: str) -> bool:
    """Whether process ``pid`` (or a descendant/session member) owns the listening socket serving ``endpoint``."""
    from . import serve as serve_mod

    return serve_mod.process_owns_endpoint(pid, endpoint)


def live_server_models(endpoint: str, timeout: float = 5) -> list[str] | None:
    """The model ids the server at the endpoint lists on /v1/models, or None when nothing answers there."""
    import urllib.request
    from urllib.parse import urlsplit, urlunsplit

    url = urlsplit(endpoint)
    models = urlunsplit((url.scheme, url.netloc, "/v1/models", "", ""))
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(models, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    entries = data.get("data") if isinstance(data, dict) else None
    return [str(m.get("id")) for m in entries if isinstance(m, dict)] if isinstance(entries, list) else None


def live_server_instance(endpoint: str, timeout: float = 5) -> str | None:
    """The instance id Strata's server at the endpoint names itself by on /v1/telemetry, or None."""
    import urllib.request
    from urllib.parse import urlsplit, urlunsplit

    url = urlsplit(endpoint)
    telemetry = urlunsplit((url.scheme, url.netloc, "/v1/telemetry", "", ""))
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(telemetry, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    instance = data.get("instance") if isinstance(data, dict) else None
    return str(instance["id"]) if isinstance(instance, dict) and instance.get("id") else None


def is_local_address(name: str) -> bool:
    """Whether ``name`` names an address of this machine: one a socket can bind, which only an address one of its
    interfaces holds can be (review round 9)."""
    import socket

    try:
        infos = socket.getaddrinfo(name, None, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    for family, _, _, _, address in infos:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.bind((address[0], 0))
            return True
        except OSError:
            continue
    return False


def read_server_record(path: str, server_args: str = "", endpoint: str | None = None) -> dict:
    """The server a launcher started, as the record it wrote names it (`ablator serve --record-file`, issue #619;
    `ablator-llama-cpp serve --record-file`, issue #778): the engine, its build/version, the weights or Hub
    revision it loaded, and the flags it was started with.

    The flags are the record's. A call that names `--server-args` as well has to name the same flags, since the
    record would otherwise hold two descriptions of one server.
    """
    from . import serve as serve_mod

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} could not be read as a server record: {exc}") from None
    if not isinstance(data, dict) or not isinstance(data.get("server_args"), str) or not data.get("engine"):
        raise ValueError(f"{path} names no engine and no server_args; write it with `ablator serve --record-file` "
                         "or `ablator-llama-cpp serve --record-file`")
    try:
        recorded = shlex.split(data["server_args"])
    except ValueError as exc:
        raise ValueError(f"{path} names server_args the shell cannot split: {exc}") from None
    vllm_parsed = (serve_mod.verify_vllm_record_fields(data, recorded, path=path)
                   if data.get("engine") == "vllm" else None)
    if endpoint:
        # The harness talks to the endpoint, so the record names the server there or another server's numbers would
        # be put on this record's engine and weights. A wildcard bind answers on any address (review round 2).
        from urllib.parse import urlsplit

        url = urlsplit(endpoint)
        host, port = _flag(recorded, "--host"), _flag(recorded, "--port")
        try:
            at = url.port or (443 if url.scheme == "https" else 80)
        except ValueError:
            at = None
        # A wildcard bind answers on this machine's own addresses only, so the endpoint has to name this machine,
        # in the family the bind took: 0.0.0.0 is IPv4, `::` takes both (review round 3). A named address is the
        # one the endpoint has to name: 127.0.0.1 and ::1 are two listeners, and `localhost` can reach either, so
        # it names neither (review round 8). llama-server binds 127.0.0.1 when no host is named.
        named = url.hostname or ""
        # A wildcard bind is checked on the address the harness connects to, so the endpoint names an address, not
        # a name a resolver could answer in another family (`localhost` can be ::1 first, review round 10).
        import ipaddress

        try:
            literal = ipaddress.ip_address(named)
        except ValueError:
            literal = None
        local = literal is not None and is_local_address(named)
        if host == "0.0.0.0":
            same_host = local and literal.version == 4
        elif host == "::":
            same_host = local
        else:
            same_host = named == (host or "127.0.0.1")
        if port is None or str(at) != port or not same_host:
            raise ValueError(f"{path} names a server on {host}:{port}, not the endpoint {endpoint} the harness "
                             "reads; name the endpoint that server answers on")
    if endpoint and data.get("engine") in ("llama.cpp", "strata", "vllm"):
        # The process is read on this machine, so the record is one of a server this machine runs.
        # A record outlives its server, and another server can take the port after it, so the server answering at
        # the endpoint has to be the one the record names: llama-server reports the file it read and its alias on
        # /props (review round 4), Strata reports /v1/models and /v1/telemetry, and vLLM reports /v1/models (#619).
        process = data.get("process") if isinstance(data.get("process"), dict) else {}
        pid = process.get("pid")
        started = process_started_at(pid) if pid and not isinstance(pid, bool) else None
        # a start the launcher could not read names no process, and a missing process matches nothing (round 7)
        if process.get("start_ticks") is None or started is None or started != process["start_ticks"]:
            raise ValueError(f"the server process {path} names (pid {process.get('pid')}) is not running, so the "
                             f"server at {endpoint} is not the one it names")
    if endpoint and data.get("engine") == "strata":
        # Strata's server (`ablator-strata serve`) names the model it answers to on /v1/models, and itself by the
        # instance id its ready file gave the launcher on /v1/telemetry: a recorded process still alive does not make
        # another server that took the port the recorded one (review round 3)
        alias = _flag(recorded, "--alias")
        models = live_server_models(endpoint)
        if models is None or alias not in models:
            raise ValueError(f"the server at {endpoint} does not answer to the {alias} {path} names")
        instance = live_server_instance(endpoint)
        if not data.get("instance_id") or instance != data.get("instance_id"):
            raise ValueError(f"the server at {endpoint} is instance {instance}, not the "
                             f"{data.get('instance_id')} {path} names")
    elif endpoint and data.get("engine") == "llama.cpp":
        props = live_server_props(endpoint)
        if props is None:
            raise ValueError(f"no llama-server answers /props at {endpoint}, so the server there cannot be read as "
                             f"the one {path} names")
        if str(props.get("model_path")) != str(data.get("gguf")) or (
                _flag(recorded, "--alias") is not None and props.get("model_alias") != _flag(recorded, "--alias")):
            raise ValueError(f"the server at {endpoint} reads {props.get('model_path')} as "
                             f"{props.get('model_alias')}, not the {data.get('gguf')} {path} names")
    elif endpoint and data.get("engine") == "vllm":
        process = data.get("process") if isinstance(data.get("process"), dict) else {}
        vllm_pid = process.get("pid")
        if not vllm_pid or isinstance(vllm_pid, bool) or not process_owns_endpoint(int(vllm_pid), endpoint):
            raise ValueError(
                f"the server listening at {endpoint} is not owned by the process {path} names "
                f"(pid {vllm_pid}), so it cannot be read as the recorded vLLM server"
            )
        serve_mod.verify_vllm_live(
            vllm_parsed or {},
            path=path,
            endpoint=endpoint,
            fetch_models=live_server_model_entries,
        )
    if server_args and shlex.split(server_args) != recorded:
        raise ValueError(f"--server-args names other flags than {path} ({data['server_args']}); name one of the two")
    out = {"server_args": data["server_args"], **{key: data.get(key) for key in SERVER_RECORD_KEYS}}
    if data.get("eval_profile") is not None:
        out["eval_profile"] = data["eval_profile"]
    return out


def cmd_agentic(args: argparse.Namespace) -> int:
    """Run an official Agentic harness as an external process against an OpenAI-compatible server.

    ablator does not implement inference, so the server is started by the caller. What the run needs to
    be reproducible is the server's model id and the args it was started with: the same harness against
    a differently-configured server is a different measurement (sampling settings, context length, the
    model actually served), so both are recorded here even though ablator did not start the server.

    The `evalscope` runner is the official harness for benchmarks lm-eval has no task for: AA-LCR, scored by an
    LLM judge (issue #92), and SciCode, scored by running the model's code in a sandbox (issue #90). Each is read
    only when `configs/eval/default.yaml` turns it on, and the run has to name what it scored with. A number the
    record prints is the judge's verdict or the test's answer, so a run that names no judge or no sandbox names no
    way the number could have been produced.

    The `harbor` runner is the official harness for Terminal-Bench 2.1 (issue #91). It is read only when the toggle
    turns it on, and the run has to name both the agent implementation and the environment: the number is what the
    tests answered about the work the agent did inside each task's own environment. Each of the 90 tasks runs in its
    own container, so the machine has to be able to start that many environments at once; `docker` runs them here,
    and a provider name runs them remotely. The record names which of the two the run used.
    """
    from .config import (
        BLOCK_FOR,
        CAPABILITY_BLOCKS,
        _gen_kwargs_items,
        capability_block,
        generation,
        parse_gen_kwargs,
    )
    from .evaluate.capability import (
        AA_LCR,
        MMMU_PRO,
        TERMINAL_BENCH,
        evalscope_generation_config,
        harbor_jobs,
        parse_sample_fraction,
        run_agentic,
        takes_image_input,
    )

    from .api_provider import (
        DEFAULT_API_MAX_CONCURRENT,
        assert_no_secrets_in_record,
        build_provider_subprocess_env,
        evalscope_uses_judge,
        harbor_api_sampling_record,
        make_reference_provider_record,
        normalize_api_gen_kwargs,
        provider_reasoning_effort_spec,
        resolve_provider,
        sanitize_secret_text,
        sanitize_url_without_credentials,
        validate_pinned_model_id,
        verify_response_model_id,
    )

    run_dir = Path(args.run_dir)
    # The record ties the run to the model the provenance step named, so a run dir with no manifest has nothing to tie
    # it to; the step to run first is named instead of a traceback (issue #669).
    if not (run_dir / manifest_mod.MANIFEST_NAME).exists():
        print(f"{run_dir} has no {manifest_mod.MANIFEST_NAME}; record the model first with `ablator provenance "
              f"--model <model> --run-dir {run_dir}` (issue #669)", file=sys.stderr)
        return 1

    provider_spec = None
    provider_conflict = None
    if getattr(args, "provider", None) is not None:
        try:
            provider_spec = resolve_provider(args.provider)
        except ValueError as exc:
            provider_conflict = str(exc)

    effective_side = getattr(args, "side", None)
    if provider_spec is not None or getattr(args, "provider", None) is not None:
        if effective_side is None:
            effective_side = "reference"
        elif effective_side != "reference":
            provider_conflict = (
                provider_conflict
                or f"--provider cannot be used with --side {effective_side!r}; use --side reference (issue #914)"
            )
    if getattr(args, "chat_template_kwargs", None) is not None and provider_spec is not None:
        provider_conflict = (
            provider_conflict
            or "--chat-template-kwargs cannot be forwarded to commercial API --provider endpoints (issue #914)"
        )
    if effective_side == "reference" and getattr(args, "provider", None) is None:
        provider_conflict = (
            provider_conflict
            or "--side reference requires --provider openai|anthropic (issue #914)"
        )

    endpoint_arg = getattr(args, "endpoint", None)
    if endpoint_arg is None:
        effective_endpoint = (
            provider_spec["default_base_url"]
            if provider_spec is not None
            else "http://127.0.0.1:8000/v1"
        )
    elif provider_spec is not None:
        effective_endpoint = sanitize_url_without_credentials(endpoint_arg)
    else:
        effective_endpoint = endpoint_arg
    args.endpoint = effective_endpoint

    # A record that cannot be read as the server at the endpoint is refused like the other refused calls: inside the
    # block that records them for the side the call named, so a refused rerun supersedes the side's earlier result
    # (review round 10).
    record_conflict, engine = provider_conflict, None
    if args.server_record and (provider_spec is not None or getattr(args, "provider", None) is not None):
        record_conflict = (
            record_conflict
            or "--server-record describes a local server and cannot be combined with commercial API --provider "
            "(issue #914)"
        )
    elif args.server_record:
        try:
            engine = read_server_record(args.server_record, args.server_args, args.endpoint)
        except ValueError as exc:
            record_conflict = f"--server-record: {exc}"
        else:
            req_side = effective_side
            rec_side = engine.get("side")
            if req_side and rec_side and rec_side != req_side:
                record_conflict = (
                    f"--server-record: {args.server_record} was started for --side {rec_side}, "
                    f"not --side {req_side}"
                )
                engine = None
    manifest = manifest_mod.load(run_dir)
    from .config import config_dir

    config_root = config_dir(args.config_root)
    # The toggles are read from <config-root>/eval/default.yaml. A root that holds no such file would be read as the
    # defaults, which keep every benchmark off, and the stop would name a file the run never read (issue #669).
    # The refusal is raised inside the block the other refused calls are recorded in, after the retention guard, so
    # it is recorded with the side and settings the call named, and a cited run is not touched (issue #669 review
    # rounds 1 to 3).
    root_conflict = None
    if not (config_root / "eval" / "default.yaml").is_file():
        root_conflict = (f"--config-root {config_root} holds no eval/default.yaml; name the configs dir itself, the "
                         "one that holds eval/default.yaml (issue #669)")
    # The readers below are not handed a root whose eval/default.yaml is not a file: a dir of that name would fail
    # them before the refusal is recorded. They read the defaults instead, and the run stops on the refusal (issue
    # #669 review rounds 4 and 5).
    read_root = config_root if root_conflict is None else config_root / "eval" / "default.yaml" / "not-read"
    asked = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
    # Only the benchmarks a toggle names are gated by it, so a run that asks for another evalscope benchmark is
    # not refused for a block it never had (issues #92 and #90). The block is found through the benchmark name the
    # run asked for, not through the block's own name, so an explicit `--tasks` reads the same toggle the config
    # names (issue #90, issue #92).
    blocks = {benchmark: capability_block(read_root, benchmark) for benchmark in asked if benchmark in BLOCK_FOR}
    tasks = asked
    if not tasks and args.runner in ("evalscope", "harbor"):
        # The default is the set of benchmarks this runner reads. A toggle for a benchmark another harness reads is
        # not handed to this run, since the run cannot score a benchmark its launcher has no path for (issue #91,
        # issues #92 and #90).
        benchmarks = [block["benchmark"] for block in CAPABILITY_BLOCKS.values() if block["harness"] == args.runner]
        blocks = {benchmark: capability_block(read_root, benchmark) for benchmark in benchmarks}
        tasks = [benchmark for benchmark in blocks if blocks[benchmark].get("enabled")]
        # The settings below are read from the blocks of the tasks the run submits only: a judge, a sandbox, an agent
        # or a context cap written in a block left off would be handed to the harness and recorded as the run's
        # scoring path for a benchmark it did not measure (issue #707).
        blocks = {benchmark: block for benchmark, block in blocks.items() if benchmark in tasks}
    served = args.server_model or args.model
    # Quoted strings rather than nargs="*": argparse would stop at the first flag-looking token and the
    # record would lose the server's sampling settings that made the number.
    try:
        server_argv = shlex.split(args.server_args or "")
    except ValueError as exc:
        # flags the shell cannot split are refused in the block that records the refusal, and kept as given
        # (review round 11)
        server_argv = [args.server_args]
        record_conflict = record_conflict or f"--server-args the shell cannot split: {exc}"
    server = {"model_id": served, "args": server_argv}
    if engine is not None:
        # The record the server's launcher wrote names the engine, its build and the weights it read, so the record
        # holds them beside the flags; the flags are the launcher's when the call named none (issue #778).
        server = {"model_id": served, "args": shlex.split(engine.pop("server_args")), "engine": engine,
                  "engine_read_from": str(args.server_record)}
    judge_model = args.judge or (blocks.get("aa_lcr") or {}).get("judge_model")
    # A judge named as a model id is reached through the endpoint the run names; a judge named as JSON is
    # passed to the harness unchanged, since the harness owns the judge's own settings.
    judge = None
    if judge_model and str(judge_model).strip().startswith("{"):
        # A judge that cannot be read as the JSON object it starts as is refused in the block that records the refusal,
        # naming where it came from and the value given, as `--server-args` is (issue #851).
        named = "--judge" if args.judge else "the aa_lcr block's judge_model"
        try:
            judge = json.loads(judge_model)
        except json.JSONDecodeError as exc:
            record_conflict = record_conflict or f"{named} {judge_model!r} is not JSON: {exc} (issue #851)"
        else:
            if not isinstance(judge, dict):
                record_conflict = record_conflict or f"{named} {judge_model!r} is not a JSON object (issue #851)"
                judge = None
    elif judge_model:
        if provider_spec is not None and not args.judge_api_url:
            record_conflict = (
                record_conflict
                or "when evaluating a commercial API --provider with an LLM judge, pass --judge-api-url explicitly "
                "so the judge endpoint and API key stay identical to local base/edited runs (issue #914)"
            )
            judge = {"models": [{"model_id": judge_model, "api_url": None}]}
        else:
            judge = {"models": [{"model_id": judge_model, "api_url": args.judge_api_url or args.endpoint}]}
    engine = args.sandbox or (blocks.get("scicode") or {}).get("sandbox")
    sandbox = {"enabled": True, "engine": engine} if engine else None
    # Terminal-Bench is read through the agent inside the environment the run names (issue #91). Both are part of
    # the measurement, so the run records the implementation and the environment as the harness names them, and the
    # trials it made per task: the value kept for a task is the share of the trials this run could read.
    agent_name = args.agent or (blocks.get("terminal_bench") or {}).get("agent")
    environment_type = args.environment or (blocks.get("terminal_bench") or {}).get("environment")
    agent = {"name": agent_name} if agent_name else None
    environment = {"type": environment_type} if environment_type else None
    trials_per_task = (args.trials_per_task if args.trials_per_task is not None
                       else (blocks.get("terminal_bench") or {}).get("trials_per_task"))
    n_concurrent = (args.n_concurrent if args.n_concurrent is not None
                    else (blocks.get("terminal_bench") or {}).get("n_concurrent_trials"))
    # Each `--agent-kwarg` is key=value with a key; one that is not is refused in the block that records the refusal,
    # with the value given, not left to a traceback before any event is written (issue #851).
    agent_kwargs = {}
    for pair in args.agent_kwarg or []:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            record_conflict = record_conflict or (f"--agent-kwarg {pair!r} is not key=value with a key (issue #851)")
            continue
        agent_kwargs[key] = value
    agent_kwargs = agent_kwargs or None
    # The harness flags are split once: the record names the split the harness is handed, and flags the shell cannot
    # split are kept as given and refused like `--server-args` (issue #851).
    try:
        harness_argv = shlex.split(args.harness_args or "")
    except ValueError as exc:
        harness_argv = [args.harness_args]
        record_conflict = record_conflict or f"--harness-args the shell cannot split: {exc} (issue #851)"
    # A Harbor time limit scaled away from the benchmark's own is another condition than the published one, so the
    # run names why, and the record keeps the reason beside the flags (issue #912).
    from .evaluate.capability import timeouts_from_flags, timeouts_scaled

    # Caught before Harbor runs when the flags settle it; the job's own config decides again once it has run, and
    # decides alone when the call names no time-limit flag (PR #913 review rounds 1 to 5). A job config file, the one
    # other source of multipliers, is refused with the model flags (`-c`/`--config` in HARBOR_MODEL_FLAGS, #839).
    named_limits, unreadable = timeouts_from_flags(harness_argv) if args.runner == "harbor" else (None, [])
    timeout_reason = (getattr(args, "timeout_reason", None) or "").strip() or None
    if timeout_reason and args.runner != "harbor":
        record_conflict = record_conflict or "--timeout-reason is read only by the harbor runner (issue #912)"
    elif unreadable and not timeout_reason:
        record_conflict = record_conflict or (
            f"--harness-args names {', '.join(unreadable)} with a value that is not a number, so the time limits "
            "may be scaled; name why with --timeout-reason (issue #912)")
    elif not unreadable and timeouts_scaled(named_limits) and not timeout_reason:
        record_conflict = record_conflict or (
            f"--harness-args scales the benchmark's time limits to {named_limits}; name why with --timeout-reason, so "
            "the record says why the run's limits are not the benchmark's (issue #912)")
    elif not unreadable and named_limits is not None and not timeouts_scaled(named_limits) and timeout_reason:
        record_conflict = record_conflict or (
            f"--timeout-reason names a reason, but the time-limit flags --harness-args names resolve to the "
            f"benchmark's own limits {named_limits} (issue #912)")
    # The harness takes a benchmark's own options under `extra_params`: a key at the top level names a field of the
    # benchmark's metadata, and one it has no field for is dropped without a word (issue #559). Only the
    # benchmarks the run submits hand theirs over, so a block left off adds nothing to the command.
    dataset_args = {benchmark: {"extra_params": params} for benchmark, params in
                    ((benchmark, {**({"provide_background": True} if block.get("provide_background") else {}),
                                  **({"dataset_format": block["dataset_format"]} if block.get("dataset_format")
                                     else {})})
                     for benchmark, block in blocks.items() if benchmark in tasks) if params} or None
    max_context = args.max_context if args.max_context is not None else (blocks.get("aa_lcr") or {}).get("max_context")
    # A benchmark the config has no block for names no settings, so the run falls back to the pipeline's own
    # budget instead of reading a block that is not there (issues #92 and #90).
    # Every task this call submits runs under one generation config, so the config each task would run under is read
    # for every task, not for the first one: `ifbench,scicode` and `scicode,ifbench` are the same run, and tasks whose
    # configs differ cannot be one run (issue #574). A task whose block names no config runs under the capability
    # default, so that default is what it is compared on (PR #626 review round 4).
    # evalscope is handed the config as one argument, so it is read the way evalscope reads it (PR #626 review round 3).
    read_gen = evalscope_generation_config if args.runner == "evalscope" else (lambda text: parse_gen_kwargs(str(text)))

    def for_harness(text: str) -> tuple[str, bool]:
        """The config as the harness is handed it, and whether a `max_new_tokens` cap was renamed for evalscope."""
        parsed = read_gen(text)
        if args.runner != "evalscope" or "max_new_tokens" not in parsed or "max_tokens" in parsed:
            return text, False
        # The capability default names the cap as lm-eval reads it; evalscope caps a request through `max_tokens`
        # only, so the same cap is handed under the key it reads, and the record says so (issue #574). A config
        # written as JSON is handed on as compact JSON (PR #626 review rounds 1 and 2).
        if str(text).lstrip().startswith("{"):
            return json.dumps({("max_tokens" if key == "max_new_tokens" else key): value
                               for key, value in parsed.items()}, separators=(",", ":")), True
        # Only an item whose key is `max_new_tokens` is renamed, in place: the same text inside another setting's value
        # (a stop sequence) is that setting's value (PR #626 review round 5). A quoted value can hold white space that
        # the item split does not keep whole, so a config with quotes is not rewritten: it is handed on as named and
        # `run_agentic` refuses it before the harness starts, naming the key to use (PR #626 review round 6).
        if any(quote in str(text) for quote in "\"'"):
            return text, False
        out, pos = str(text), 0
        for item in _gen_kwargs_items(out):
            at = out.index(item, pos)
            if item.split("=", 1)[0] == "max_new_tokens":
                item = "max_tokens" + item[len("max_new_tokens"):]
                out = out[:at] + item + out[at + len("max_new_tokens") + len(item) - len("max_tokens"):]
            pos = at + len(item)
        return out, True

    default_gen = generation(read_root)["gen_kwargs"]
    from_block = {benchmark: (blocks.get(benchmark) or {}).get("gen_kwargs") for benchmark in tasks}
    effective = {benchmark: for_harness(named or default_gen) for benchmark, named in from_block.items()}
    # Configs are compared on the settings they name, not on how they spell them: `a=1 b=2` and `b=2,a=1` are one
    # config (PR #626 review round 1).
    distinct = {json.dumps(read_gen(text), sort_keys=True, default=str) for text, _ in effective.values()}
    gen_conflict = (f"The tasks run under different generation configs "
                    f"({ {benchmark: text for benchmark, (text, _) in effective.items()} }), and one harness call runs "
                    "them under one config; run them in separate calls or name --gen-kwargs (issue #574)"
                    if not args.gen_kwargs and len(distinct) > 1 else None)
    if args.gen_kwargs:
        gen_kwargs, gen_kwargs_read_as = args.gen_kwargs, "the flag the call named"
    else:
        gen_kwargs, renamed = next(iter(effective.values()), None) or for_harness(default_gen)
        defaulted = [benchmark for benchmark, named in from_block.items() if not named]
        gen_kwargs_read_as = ("the capability default, as no submitted task's block names a generation config"
                              if len(defaulted) == len(from_block) else
                              "the config every submitted task's block names" if not defaulted else
                              f"the config the submitted tasks' blocks name, which is the capability default "
                              f"{', '.join(defaulted)} reads")
        if renamed:
            gen_kwargs_read_as += ("; its `max_new_tokens` was handed to evalscope as `max_tokens`, the key evalscope "
                                   "caps a request with (issue #574)")
    repeats_arg = getattr(args, "repeats", None)
    if repeats_arg is not None:
        if isinstance(repeats_arg, bool) or not isinstance(repeats_arg, int) or repeats_arg < 1:
            print(f"--repeats must be an integer >= 1, got {repeats_arg!r} (issue #920)", file=sys.stderr)
            return 2
        if args.runner != "evalscope":
            record_conflict = (
                record_conflict
                or f"--repeats is supported only by the evalscope runner, not {args.runner!r} (issue #920)"
            )
    record = {"runner": args.runner, "endpoint": args.endpoint, "tasks": tasks, "server": server,
              "judge": judge, "sandbox": sandbox, "dataset_args": dataset_args, "max_context": max_context,
              "seed": args.seed, "gen_kwargs": gen_kwargs, "gen_kwargs_read_as": gen_kwargs_read_as,
              "eval_batch_size": args.eval_batch_size,
              "repeats": repeats_arg,
              "agent": agent, "environment": environment, "trials_per_task": trials_per_task,
              "n_concurrent": n_concurrent, "agent_kwargs": agent_kwargs,
              # The layout flag decides which dir this run's numbers came from, so it is recorded as a condition the
              # run read under, not as a path detail (issue #119).
              "no_timestamp": args.no_timestamp,
              # The side the call scored and the model it names, so the hub card can pair the base with the
              # artifact under the same settings (issue #547).
              "side": effective_side, "model": args.model,
              # A local path as this call read it, so a later publish run from another directory reads the same
              # weights (PR #556 review round 27).
              "model_path": str(Path(args.model).resolve()) if Path(args.model).exists() else None,
              # The harness's own flags can change what it scores, so a paired comparison reads them too (PR #556
              # review round 19).
              "harness_args": harness_argv,
              # Why the run's Harbor time limits are not the benchmark's, as the call named it (issue #912).
              "timeout_reason": timeout_reason,
              # Whether the call continued the job already in the dir, and the trials' error types it ran again
              # (issue #905).
              "resume": bool(getattr(args, "resume", False)),
              "resume_retry_errors": ((getattr(args, "resume_retry_error", None) or ["CancelledError"])
                                      if getattr(args, "resume", False) else None)}
    if provider_spec is not None:
        record["provider"] = provider_spec["name"]
    else:
        srv_engine_block = server.get("engine") if isinstance(server.get("engine"), dict) else {}
        from .vllm_determinism import inspect_vllm_cli_args, is_likely_vllm_server_args

        if srv_engine_block.get("engine") == "vllm" or (
            not srv_engine_block and is_likely_vllm_server_args(server.get("args"))
        ):
            record["vllm_determinism"] = inspect_vllm_cli_args(server.get("args"))
    side = effective_side
    if side and args.runner not in ("evalscope", "harbor"):
        # The card compares the scores a side's record carries, and only these runners read their scores into the
        # record; a side of another runner would never reach the card (PR #556 review round 26).
        print(f"--side reads the scores a runner writes into its record, and the {args.runner} runner writes none; "
              "use --side with evalscope or harbor (issue #547)", file=sys.stderr)
        return 1
    # Each runner writes into a dir of its own: a harness reads back the newest timestamped dir it finds, so a dir
    # another runner wrote into could be read as this one's job (issue #972).
    side_dir = run_dir / "agentic" / side if side else run_dir / "agentic"
    agentic_dir = side_dir / args.runner
    if args.runner == "harbor" and not agentic_dir.exists() and harbor_jobs(side_dir):
        # A Harbor job started before the runners had dirs of their own sits in the side's dir, and a resume has to
        # find it there; no other runner writes a job dir there any more (issue #972).
        agentic_dir = side_dir

    # The harness writes its result into the run dir, so a rerun of the same runner replaces the measurement a
    # committed report reads. The check is read before the harness is invoked: a check read after its result
    # lands cannot protect a record it already overwrote (issue #49).
    guard = _retention_guard(args, run_dir, "agentic",
                             writes=[f"agentic/{side + '/' if side else ''}agentic_{args.runner}.json"])
    if guard:
        return _refuse(args, run_dir, manifest, "agentic", guard)

    try:
        if root_conflict:
            raise RuntimeError(root_conflict)
        if record_conflict:
            raise RuntimeError(record_conflict)
        eval_profile_record: dict[str, Any] | None = None
        profile_toggle_ct: dict[str, Any] | None = None
        profile_resolved_gen_conflict = False
        if getattr(args, "eval_profile", None) is not None or getattr(args, "thinking_mode", None) is not None:
            if provider_spec is not None:
                raise RuntimeError(
                    "--eval-profile and --thinking-mode configure local model evaluation profiles and cannot be "
                    "combined with commercial API --provider reference runs (issues #914, #922)"
                )
            from .chat_template import parse_chat_template_kwargs as _parse_ct
            from .eval_profile import (
                extract_explicit_eos_tokens,
                extract_explicit_gen_kwargs,
                resolve_eval_profile,
                unsupported_non_evalscope_gen_kwargs,
                verify_server_context_length,
                verify_server_enforces_profile,
            )

            try:
                explicit_cap, explicit_sampling, explicit_other = extract_explicit_gen_kwargs(
                    args.gen_kwargs, evalscope=(args.runner == "evalscope")
                )
                explicit_eos = extract_explicit_eos_tokens(explicit_other)
                explicit_ct_cli = (
                    _parse_ct(args.chat_template_kwargs)
                    if getattr(args, "chat_template_kwargs", None) is not None
                    else None
                )
                explicit_details: dict[str, str] = {}
                if args.max_context is not None:
                    explicit_details["context_length"] = "--max-context"
                if explicit_cap is not None:
                    explicit_details["max_new_tokens"] = "--gen-kwargs"
                for skey in explicit_sampling:
                    explicit_details[f"sampling.{skey}"] = "--gen-kwargs"
                if explicit_eos is not None:
                    explicit_details["eos_tokens"] = "--gen-kwargs"
                if explicit_ct_cli is not None:
                    explicit_details["thinking_toggle"] = "--chat-template-kwargs"
                if args.trials_per_task is not None:
                    explicit_details["agentic.terminal_bench_attempts"] = "--trials-per-task"
                prov_block = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
                manifest_base_model = manifest.get("model") or prov_block.get("source")
                resolved_profile = resolve_eval_profile(
                    model=args.model,
                    revision=getattr(args, "revision", None),
                    base_model=manifest_base_model,
                    profile=getattr(args, "eval_profile", None),
                    thinking_mode=getattr(args, "thinking_mode", None),
                    config_root=read_root,
                    explicit_context_length=args.max_context,
                    explicit_max_new_tokens=explicit_cap,
                    explicit_sampling=explicit_sampling or None,
                    explicit_thinking_toggle=explicit_ct_cli,
                    explicit_eos_tokens=explicit_eos,
                    explicit_terminal_bench_attempts=args.trials_per_task,
                    explicit_details=explicit_details or None,
                )
                server_engine_name = (
                    (server.get("engine") or {}).get("engine")
                    if isinstance(server.get("engine"), dict)
                    else None
                )
                if args.runner != "evalscope":
                    unsupported_explicit = unsupported_non_evalscope_gen_kwargs(explicit_other)
                    if unsupported_explicit:
                        raise ValueError(
                            f"Runner {args.runner!r} does not forward explicit --gen-kwargs key(s) "
                            f"{', '.join(unsupported_explicit)} and they are not verified against server defaults; "
                            "remove them or use --runner evalscope (issue #922)"
                        )
                    resolved_profile.ensure_eos_enforceable(f"agentic runner '{args.runner}'")
                    server_enforced = verify_server_enforces_profile(
                        resolved_profile, server, runner=args.runner
                    )
                    if server_enforced:
                        gen_kwargs = resolved_profile.evalscope_gen_kwargs(
                            None,
                            fallback_gen_kwargs=None,
                            server_engine=server_engine_name,
                        )
                        gen_kwargs_read_as = "enforced by recorded server defaults from eval_profile"
                        profile_resolved_gen_conflict = True
                else:
                    def _apply_evalscope_profile_gen(fallback_text: str | None) -> str | None:
                        return resolved_profile.evalscope_gen_kwargs(
                            args.gen_kwargs,
                            fallback_gen_kwargs=fallback_text,
                            server_engine=server_engine_name,
                        )

                    if args.gen_kwargs:
                        gen_kwargs = _apply_evalscope_profile_gen(None)
                        gen_kwargs_read_as = "resolved from eval_profile with explicit --gen-kwargs overrides"
                        profile_resolved_gen_conflict = True
                    elif effective:
                        # Merge the profile onto every submitted task's configured fallback config and only clear
                        # gen_conflict when all tasks resolve to the exact same effective generation config.
                        per_task_gen = {
                            benchmark: _apply_evalscope_profile_gen(fb_text)
                            for benchmark, (fb_text, _) in effective.items()
                        }
                        resolved_distinct = {
                            json.dumps(read_gen(text or ""), sort_keys=True, default=str)
                            for text in per_task_gen.values()
                        }
                        if len(resolved_distinct) > 1:
                            raise ValueError(
                                f"The tasks still run under different generation configs after applying eval_profile "
                                f"({per_task_gen}), and one harness call runs them under one config; run them in "
                                "separate calls or name --gen-kwargs (issues #574, #922)"
                            )
                        gen_kwargs = next(iter(per_task_gen.values()))
                        gen_kwargs_read_as = "resolved from eval_profile"
                        profile_resolved_gen_conflict = True
                    else:
                        gen_kwargs = _apply_evalscope_profile_gen(gen_kwargs)
                        gen_kwargs_read_as = "resolved from eval_profile"
                        profile_resolved_gen_conflict = True

                profile_ctx = resolved_profile.values.get("context_length")
                profile_cap = resolved_profile.values.get("max_new_tokens")
                if profile_ctx is not None and profile_cap is not None and profile_cap >= profile_ctx:
                    raise ValueError(
                        f"eval_profile max_new_tokens={profile_cap} must be smaller than "
                        f"context_length={profile_ctx} (issue #922)"
                    )
                if profile_ctx is not None:
                    verify_server_context_length(
                        resolved_profile,
                        server,
                        endpoint=args.endpoint,
                        served_model_id=served,
                        fetch_models=live_server_model_entries,
                        fetch_props=live_server_props,
                    )
            except ValueError as exc:
                raise RuntimeError(str(exc)) from None

            if args.max_context is None and resolved_profile.values.get("context_length") is not None:
                max_context = resolved_profile.values["context_length"]
                record["max_context"] = max_context
            if (
                args.trials_per_task is None
                and resolved_profile.values["agentic"].get("terminal_bench_attempts") is not None
            ):
                trials_per_task = resolved_profile.values["agentic"]["terminal_bench_attempts"]
                record["trials_per_task"] = trials_per_task
            record["gen_kwargs"] = gen_kwargs
            record["gen_kwargs_read_as"] = gen_kwargs_read_as
            toggle_val = resolved_profile.values.get("thinking_toggle")
            if isinstance(toggle_val, dict) and toggle_val:
                profile_toggle_ct = dict(toggle_val)
            eval_profile_record = resolved_profile.to_record()
            record["eval_profile"] = eval_profile_record
        if gen_conflict and not profile_resolved_gen_conflict:
            # Raised inside the block so the refused call is recorded as a failed agentic event (PR #626 review
            # round 1).
            raise RuntimeError(gen_conflict)
        if args.runner in ("evalscope", "harbor"):
            if not tasks:
                raise RuntimeError(
                    "the run names no benchmark: every external benchmark stays off in "
                    "configs/eval/default.yaml and the flags name none (issues #92, #90 and #91)."
                )
            off = [benchmark for benchmark in tasks if blocks.get(benchmark) and not blocks[benchmark].get("enabled")]
            if off:
                raise RuntimeError(
                    f"configs/eval/default.yaml keeps {', '.join(off)} off, so this run does not read it. The "
                    "toggle has to name what the run scored with, since the number is the judge's verdict, the "
                    "test's answer on the code the model wrote, or the test's answer on what the agent did inside "
                    "its environment (issues #92, #90 and #91)."
                )
            # The block names what the run has to score with, but a judge, a sandbox, an agent or an environment
            # named on the command line is what the run actually read with, so the block's missing-name check does
            # not refuse a run that named it there (issues #92, #90 and #91).
            named_by_flag = {"judge_model": judge, "sandbox": sandbox, "agent": agent, "environment": environment}
            unreadable = []
            for benchmark, block in blocks.items():
                names = (CAPABILITY_BLOCKS.get(BLOCK_FOR.get(benchmark, benchmark)) or {}).get("names")
                fields = [names] if isinstance(names, str) else list(names or [])
                missing = [field for field in fields if not (block.get(field) or named_by_flag.get(field))]
                if benchmark in tasks and missing:
                    message = (CAPABILITY_BLOCKS.get(BLOCK_FOR.get(benchmark, benchmark)) or {}).get("missing")
                    unreadable.append(f"{benchmark}: the toggle names no {', '.join(missing)} ({message}), so the "
                                      "run cannot attribute the score it prints")
            if unreadable:
                raise RuntimeError("; ".join(unreadable))
            if MMMU_PRO["benchmark"] in tasks:
                # Every MMMU Pro question comes with images, so a model with no vision tower has nothing to answer
                # them with, and the rate it would print is not a reading of the model (issue #559).
                record["takes_image_input"] = takes_image_input(args.model)
                if record["takes_image_input"] is False:
                    raise RuntimeError(
                        f"{args.model} names no vision tower in its config, so it cannot read the images every "
                        "mmmu_pro question comes with; the benchmark is left out for this model (issue #559)."
                    )
        if getattr(args, "resume_retry_error", None) and not getattr(args, "resume", False):
            raise RuntimeError("--resume-retry-error names the trials a resumed job runs again, and the call does "
                               "not resume (--resume) (issue #905)")
        # The share of each benchmark the run reads, named for every benchmark at once or for one (issue #831)
        if args.sample_fraction and args.runner not in ("evalscope", "harbor"):
            raise RuntimeError(f"Runner '{args.runner}' has no way to read a share of its benchmark, so "
                               "--sample-fraction is refused instead of running all of it (issue #831)")
        submitted = tasks or ([TERMINAL_BENCH["benchmark"]] if args.runner == "harbor"
                              else [AA_LCR["benchmark"]] if args.runner == "evalscope" else [])
        try:
            shares = parse_sample_fraction(args.sample_fraction, submitted)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from None
        record["sample_fraction"] = args.sample_fraction
        from .chat_template import (
            active_chat_template_kwargs,
            parse_chat_template_kwargs,
            resolve_run_chat_template_kwargs,
        )
        from .reasoning_effort import (
            active_reasoning_effort,
            merge_effort_into_chat_template_kwargs,
            resolve_run_reasoning_effort,
        )

        provider_env = None
        api_key_read_as = None
        pinned_info = None
        sampling_record = None
        api_max_concurrent = None
        thinking_budget = getattr(args, "thinking_budget", None)
        effective_eval_batch_size = args.eval_batch_size
        effective_n_concurrent = n_concurrent
        effective_gen_kwargs = gen_kwargs
        effective_api_format = None

        if provider_spec is not None:
            try:
                pinned_info = validate_pinned_model_id(
                    served, allow_unpinned=bool(getattr(args, "allow_unpinned_model", False)),
                )
                effort_spec = provider_reasoning_effort_spec(
                    provider_spec["name"], getattr(args, "reasoning_effort", None),
                )
            except ValueError as exc:
                raise RuntimeError(str(exc)) from None
            provider_env, api_key_read_as = build_provider_subprocess_env(
                provider_spec["name"],
                harness=args.runner,
                has_judge=(args.runner == "evalscope" and evalscope_uses_judge(judge, harness_argv)),
            )
            api_max_concurrent = getattr(args, "api_max_concurrent", None) or DEFAULT_API_MAX_CONCURRENT
            if args.runner == "harbor":
                effective_n_concurrent = (
                    min(effective_n_concurrent, api_max_concurrent)
                    if effective_n_concurrent is not None
                    else api_max_concurrent
                )
                record["n_concurrent"] = effective_n_concurrent
                effective_api_format = provider_spec["harbor_api_format"]
            elif args.runner == "evalscope":
                effective_eval_batch_size = (
                    min(effective_eval_batch_size, api_max_concurrent)
                    if effective_eval_batch_size is not None
                    else api_max_concurrent
                )
                record["eval_batch_size"] = effective_eval_batch_size
            try:
                if args.runner == "evalscope":
                    norm_gen, sampling_record = normalize_api_gen_kwargs(
                        gen_kwargs, provider_spec["name"], model_id=served, target="evalscope",
                        reasoning_effort=effort_spec, thinking_budget=thinking_budget,
                    )
                    effective_gen_kwargs = json.dumps(norm_gen, ensure_ascii=False, sort_keys=True)
                    record["gen_kwargs"] = effective_gen_kwargs
                elif args.runner == "harbor":
                    sampling_record = harbor_api_sampling_record(
                        agent_kwargs, provider_spec["name"], model_id=served,
                        reasoning_effort=effort_spec, thinking_budget=thinking_budget,
                    )
                else:
                    _, sampling_record = normalize_api_gen_kwargs(
                        gen_kwargs, provider_spec["name"], model_id=served, target=args.runner,
                        reasoning_effort=effort_spec, thinking_budget=thinking_budget,
                    )
            except ValueError as exc:
                raise RuntimeError(str(exc)) from None
            record["sampling"] = sampling_record
            record["api_max_concurrent"] = int(api_max_concurrent)
            record["api_key_read_as"] = api_key_read_as
            if effort_spec is not None:
                record["reasoning_effort"] = dict(effort_spec)
            if thinking_budget is not None:
                record["thinking_budget"] = int(thinking_budget)
            ct_kwargs = None
        else:
            effort_spec = active_reasoning_effort()
            if effort_spec is None:
                try:
                    effort_spec = resolve_run_reasoning_effort(
                        manifest, getattr(args, "reasoning_effort", None), args.model,
                    )
                except ValueError as exc:
                    raise RuntimeError(str(exc)) from None
            ct_kwargs = active_chat_template_kwargs()
            if ct_kwargs is None and getattr(args, "chat_template_kwargs", None) is not None:
                try:
                    parsed_ct = parse_chat_template_kwargs(args.chat_template_kwargs)
                    merged_ct = merge_effort_into_chat_template_kwargs(parsed_ct, effort_spec)
                    ct_kwargs = resolve_run_chat_template_kwargs(manifest, merged_ct)
                except ValueError as exc:
                    raise RuntimeError(str(exc)) from None
            elif ct_kwargs is None:
                ct_kwargs = resolve_run_chat_template_kwargs(manifest, None)
            if profile_toggle_ct is not None and args.runner == "evalscope":
                try:
                    # Profile thinking_toggle applies for evalscope; explicit --chat-template-kwargs already took
                    # precedence inside profile_toggle_ct, while non-conflicting manifest kwargs are preserved.
                    if getattr(args, "chat_template_kwargs", None) is not None:
                        base_ct = dict(profile_toggle_ct)
                    else:
                        base_ct = {**(ct_kwargs or {}), **profile_toggle_ct}
                    ct_kwargs = merge_effort_into_chat_template_kwargs(base_ct, effort_spec)
                except ValueError as exc:
                    raise RuntimeError(str(exc)) from None
            if ct_kwargs is not None and args.runner == "evalscope":
                record["chat_template_kwargs"] = dict(ct_kwargs)
            if effort_spec is not None and args.runner == "evalscope" and effort_spec.get("delivery") == "template_kwargs":
                record["reasoning_effort"] = dict(effort_spec)
        extra_agentic_profile = {"eval_profile": eval_profile_record} if eval_profile_record is not None else {}
        result = run_agentic(args.runner, args.endpoint, agentic_dir, tasks=tasks, sample_fractions=shares,
                             extra_args=harness_argv, model_name=served, judge=judge,
                             sandbox=sandbox, dataset_args=dataset_args, seed=args.seed,
                             gen_kwargs=effective_gen_kwargs,
                             eval_batch_size=effective_eval_batch_size, max_context=max_context,
                             agent=agent, environment=environment, n_attempts=trials_per_task,
                             n_concurrent=effective_n_concurrent, agent_kwargs=agent_kwargs,
                             no_timestamp=args.no_timestamp, resume=record["resume"],
                             resume_retry_errors=record["resume_retry_errors"],
                             # The served name can be an alias, so the weights the call names are part of what a
                             # resume is compared on, beside the server's own record (PR #906 review round 3).
                             server={**server, "model": args.model, "revision": getattr(args, "revision", None),
                                     "model_path": record["model_path"]},
                             timeout_reason=timeout_reason if args.runner == "harbor" else None,
                             chat_template_kwargs=ct_kwargs,
                             reasoning_effort=effort_spec,
                             provider=provider_spec["name"] if provider_spec is not None else None,
                             provider_env=provider_env,
                             api_format=effective_api_format,
                             api_key_read_as_override=api_key_read_as,
                             repeats=repeats_arg,
                             **extra_agentic_profile)
        if provider_spec is not None:
            resp_identity = verify_response_model_id(served, result.get("response_model"))
            provider_record = make_reference_provider_record(
                provider=provider_spec["name"],
                endpoint=args.endpoint,
                model_id=served,
                pinned_info=pinned_info or {"pinned": False, "read_as": "unknown"},
                response_identity=resp_identity,
                api_key_read_as=api_key_read_as or "",
                max_concurrent=int(api_max_concurrent or DEFAULT_API_MAX_CONCURRENT),
                prompt_format=provider_spec["prompt_format"],
                api_mode=(provider_spec["harbor_api_mode"] if args.runner == "harbor"
                          else provider_spec["evalscope_api_mode"]),
            )
            record["provider_record"] = provider_record
            record["model_identity"] = {**resp_identity, "pinned": (pinned_info or {}).get("pinned")}
            record["api_failures"] = result.get("api_failures")
            assert_no_secrets_in_record(record, environ=provider_env)
            if resp_identity.get("matched") is False:
                raise RuntimeError(resp_identity["read_as"])
    except RuntimeError as exc:
        # A harness that is not installed is an error, not a silent skip (docs/evaluation.md 4.3.1). The
        # event still records what was asked for, so a run cannot read as an evaluation that happened.
        err_text = str(exc)
        if provider_spec is not None:
            err_text = sanitize_secret_text(err_text)
            assert_no_secrets_in_record({"error": err_text, **record})
        manifest_mod.append_event(run_dir, manifest, "agentic", status="error", error=err_text, **record)
        print(f"AGENTIC: {err_text} (issue #15)", file=sys.stderr)
        return 1

    # The record and the event that wrote it carry the same id, so a record a later call wrote but did not get to
    # record an event for is not read as this one's (issue #547).
    record_id = os.urandom(8).hex()
    # Each call keeps its record under a name of its own, so a second call on the side, such as the one evalscope
    # needs for benchmarks read at another share, does not replace the first one's (issue #972).
    # The side's `agentic_<runner>.json` stays the last call's record, as it was.
    harness_record = agentic_dir / f"agentic_{args.runner}.json"
    latest = side_dir / f"agentic_{args.runner}.json"
    written = side_dir / "records" / f"agentic_{args.runner}.{record_id}.json"
    record_file = None
    if harness_record.is_file():
        payload = json.loads(harness_record.read_text(encoding="utf-8"))
        payload.update(record_id=record_id, side=side)
        if provider_spec is not None:
            payload.update(
                provider=provider_spec["name"],
                provider_record=record.get("provider_record"),
                model_identity=record.get("model_identity"),
                sampling=record.get("sampling"),
                api_max_concurrent=record.get("api_max_concurrent"),
            )
            if thinking_budget is not None:
                payload["thinking_budget"] = int(thinking_budget)
            assert_no_secrets_in_record(payload, environ=provider_env)
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_text(text, encoding="utf-8")
        latest.write_text(text, encoding="utf-8")
        if harness_record != latest:
            harness_record.unlink()
        record_file = written.relative_to(run_dir).as_posix()
    manifest_mod.append_event(run_dir, manifest, "agentic", status="ok", record_id=record_id, record_file=record_file,
                              harness=result.get("harness") or args.runner,
                              harness_version=result.get("harness_version"), **record,
                              # The dir this run's numbers came from, and what decided it. An earlier run's
                              # timestamped dir can sit beside the dir this invocation wrote into, so the record has
                              # to name which one was read and which ones were left (issue #119).
                              run_dir_read_from=result.get("run_dir"),
                              layout_flag_applied=result.get("layout_flag_applied"),
                              run_dir_resolved_from=result.get("run_dir_resolved_from"),
                              runs_in_the_dir_not_read=result.get("runs_in_the_dir_not_read"),
                              # the share read, what it drew, and the full benchmark's time as an estimate (#831)
                              sample=result.get("sample"), elapsed_seconds=result.get("elapsed_seconds"),
                              # every call that ran the Harbor job, and the time before and after it was resumed (#905)
                              sessions=result.get("sessions"),
                              # `dataset_args` above is what the call was handed; a share adds evalscope's shuffle
                              # before the harness reads it, so what the harness was handed is named apart (#836)
                              dataset_args_handed=result.get("dataset_args"),
                              **({"completed_repeats": result.get("completed_repeats"),
                                  "repeat_summary": result.get("repeat_summary")}
                                 if repeats_arg is not None else {}),
                              out=str(agentic_dir))
    sample = result.get("sample")
    if sample:
        estimate = sample.get("full_seconds_estimate")
        took = result.get("elapsed_seconds")
        print(f"sample: {sample['fractions']} of the benchmark, drawn with seed {sample['seed']}; the rate reads the "
              f"subset, not the benchmark. "
              + (f"Took {took} s" if took is not None else
                 f"This call took {result.get('elapsed_seconds_this_call')} s; the job's whole time is not known")
              + (f"; all of it would take about {estimate / 3600:.1f} h (an estimate)" if estimate else ""))
    print(f"agentic: {args.runner} against {args.endpoint} "
          f"({len(tasks)} tasks requested, {result.get('tasks') or 'the runner default'})")
    print(f"server: {server['model_id']} {' '.join(server['args'])} (recorded, not started by ablator)")
    checks = result.get("checks") or {}
    if args.runner == "evalscope":
        # The harness and the scoring path are the measurement here: the score is what the judge answered, or what
        # the tests answered about the code the model wrote, so both have to be named in the record for the number
        # to be attributable (issues #92 and #90). The record keeps each benchmark the run submitted apart, so the
        # print reads it per benchmark instead of reading one field for the first task it was handed.
        print(f"harness: evalscope {result.get('harness_version')}")
        if result.get("repeats") is not None:
            print(f"repeats: {result.get('completed_repeats')}/{result['repeats']}")
            for benchmark, summary in (result.get("repeat_summary") or {}).items():
                sd_txt = f" ± {summary['std'] * 100:.2f}%" if summary.get("std") is not None else ""
                print(
                    f"  {benchmark}: mean {summary['mean'] * 100:.2f}%{sd_txt} "
                    f"(repeat_scores={summary.get('repeat_scores')})"
                )
        if judge:
            print(f"judge: {judge_model or 'not named'} version "
                  f"{result.get('judge_version') or 'not named by the run'}")
        for benchmark, facts in (result.get("benchmarks") or {}).items():
            check = checks.get(benchmark) or {}
            if sandbox and facts.get("sandbox_image_named"):
                print(f"sandbox ({benchmark}): {sandbox['engine']}, image named by the harness "
                      f"{facts['sandbox_image_named']}")
            if "executed" in check:
                print(f"subproblems ({benchmark}): {check['named']} named, {check['executed']} executed, "
                      f"{len(check['not_executed'])} could not be run")
            elif check:
                print(f"context ({benchmark}): {check['status']}, largest input the run named "
                      f"{check['max_input_tokens']} tokens against "
                      f"{check.get('context_length') or 'a context length the run named nothing'}")
    if args.runner == "harbor":
        # The agent and the environment are the measurement here: the number is what the tests answered about the
        # work the agent did inside each task's environment, so both have to be named in the record for the score
        # to be attributable (issue #91). The settings are read from the job config the harness wrote, not from the
        # flags ablator passed.
        settings = result.get("settings") or {}
        print(f"harness: harbor {result.get('harness_version')}")
        sessions = result.get("sessions") or {}
        if sessions.get("resumed"):
            total = sessions.get("elapsed_seconds_total")
            print(f"job {sessions.get('job_name')}: resumed {sessions['resumed']} time(s); "
                  f"{sessions.get('elapsed_seconds_before_resume')} s before the first resume, "
                  f"{sessions.get('elapsed_seconds_after_resume')} s after, "
                  + (f"{total} s in all" if total is not None else "the total is not known (a call did not record "
                                                                    "its time)"))
        print(f"agent: {settings.get('agent') or 'not named'}, version "
              f"{settings.get('agent_version') or 'the run named nothing'}")
        print(f"environment: {settings.get('environment') or 'not named'}, "
              f"{settings.get('n_attempts') or 'a trial count the run named nothing'} trials per task, "
              f"{settings.get('generation_batch_size') or 'no concurrency named'} trials at once")
        for benchmark, facts in (result.get("benchmarks") or {}).items():
            check = checks.get(benchmark) or {}
            print(f"tasks ({benchmark}): {facts.get('tasks_named')} named by the sources, "
                  f"{check.get('named_tasks')} the run recorded, {check.get('readable')} of "
                  f"{check.get('named_trials')} trials could be read")
            if check.get("not_read"):
                print(f"trials the harness could not read ({benchmark}): "
                      f"{len(check['not_read'])} "
                      f"({', '.join(sorted(check.get('exception_types') or [])) or 'no exception named'})")
    print(f"written {run_dir / 'agentic'}")
    return 0


# -- heal (docs/pipeline.md 4.4, issue #14) ----------------------------------------


def cmd_heal(args: argparse.Namespace) -> int:
    """The heal decision: the trigger, the training set, and the pass condition.

    Training is delegated (peft / transformers on a machine that can run it); inference is delegated to a
    server. What ablator owns is the decision that a heal is warranted, the pairs the heal is asked to
    fix, and the conditions the heal is judged against. The command runs in three shapes: decide only,
    decide and train, or decide against a post-training eval.
    """
    from . import heal as heal_mod

    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)

    before = heal_mod.compose_eval(run_dir, manifest)
    t = heal_mod.trigger(before, tfd_threshold=args.tfd_threshold,
                         degeneration_threshold=args.degeneration_threshold)
    print(f"heal trigger: {'candidate' if t['candidate'] else 'not a candidate'} "
          f"({t['fired'] or 'nothing crossed'}); checked {t['checked']} against {t['thresholds']} "
          "(issue #14)")

    pairs_path = Path(args.pairs) if args.pairs else run_dir / "eval" / "paired" / "pairs.jsonl"
    # The overlap is counted on the training set the caller names for the model the post-training eval measured. No
    # file on disk ties the eval to an adapter, so without it the pass is not decided. It is read here, before this
    # call writes the training set or an adapter, so a name that points at a file this call rewrites still reads what
    # the evaluated model learned (issue #412, PR #452 review rounds 1 to 8).
    trained_on_evidence = (heal_mod.training_evidence(Path(args.trained_on) if args.trained_on else None)
                           if args.after_eval else None)
    # The trigger decides what this call writes. A run that did not trigger writes no training set, and a call
    # that only decides trains nothing, so the check is read against the writes this call plans and a decision
    # that writes nothing is not refused for a record it does not touch (issue #49). An audit that is on disk
    # is written even when no row matches the collapse filter: the record a later reader distinguishes is the
    # empty training set this call decided, not the pairs an earlier call left there.
    will_write_training_set = t["candidate"] and pairs_path.exists()
    # A section that names itself unmeasured did not produce the file that sits in its place, so the rows there
    # are not this call's data. Training on them would read an earlier call's generations as the audit this
    # record says was not read (issue #153, PR #155 review round 4). The flag the caller names is the file the
    # caller asked for, so it stays read: the record says it came from outside the section.
    paired_record = json.loads((run_dir / "eval" / "paired_metrics.json").read_text(encoding="utf-8")) \
        if (run_dir / "eval" / "paired_metrics.json").exists() else {}
    # The check reads the run's own paired section. A file the caller named is not the data that section records,
    # so the section's status does not decide it (issue #153, PR #155 review round 5).
    if not args.pairs and paired_record.get("status") == "unmeasured" and pairs_path.exists():
        will_write_training_set = False
    # An eval that did not run the paired section leaves the audit an earlier eval wrote, and the weights it read can
    # be an earlier edit's. The heal repairs the weights in play, so an audit their eval did not write is not its
    # training set (issue #974). The section is read as the report reads it (issue #964).
    from .report import artifact_on_disk, section_writer, sections_not_of_the_current_edit

    evals = [e for e in manifest.get("events") or [] if e.get("event") == "eval" and e.get("status") == "ok"]
    audit_producer = None if args.pairs else section_writer(evals, "paired")
    stale_audit = (None if args.pairs else
                   sections_not_of_the_current_edit(manifest, None, artifact_on_disk(run_dir)).get("paired"))
    if not args.pairs and stale_audit is None and audit_producer is not None:
        # A record whose evals name no sections is read by order: an eval before the edit in play measured other
        # weights (review round 2).
        from .publish import measured_the_edit
        from .report import current_edit_event

        in_play = current_edit_event(manifest, None, artifact_on_disk(run_dir))
        if in_play is not None and not measured_the_edit(audit_producer, in_play, manifest.get("events") or []):
            stale_audit = (f"the eval that wrote it ({audit_producer.get('time')}) measured other weights than the "
                           f"current edit ({in_play.get('time')})")
    if stale_audit and pairs_path.exists():
        will_write_training_set = False
    # The record names the audit only when this call reads it (review round 1).
    audit_from = (None if not will_write_training_set else
                  {"file": str(pairs_path), "named_by": "the --pairs flag"} if args.pairs else
                  {"file": str(pairs_path), "eval_time": (audit_producer or {}).get("time")})
    pairs = heal_mod.pairs_from_file(pairs_path, only_collapsed=not args.all_pairs) if will_write_training_set else []
    # The teacher answers are counted before the set is chosen, so the record names the set the run decided on,
    # not the rows it kept after a filter it may have applied (issue #199).
    judge = KeywordJudge(language=getattr(args, "judge_language", None) or "en")
    mixing = heal_mod.refusal_mixing(pairs, judge, scope=args.judge_scope)
    pairs, policy = heal_mod.apply_mixing_policy(pairs, mixing, limit=args.refusal_limit,
                                                  exclude=args.exclude_refusal)
    stopped = policy["policy"].startswith("stopped")
    planned = (["heal/pairs.jsonl"] if will_write_training_set else []) + (
        ["heal/adapter"] if args.train and pairs else [])
    if planned:
        guard = _retention_guard(args, run_dir, "heal", writes=planned, write_dir="heal")
        if guard:
            return _refuse(args, run_dir, manifest, "heal", guard)

    if will_write_training_set:
        out_dir = run_dir / "heal"
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "pairs.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs)
        print(f"training set: {len(pairs)} pairs "
              f"({'collapsed prompts only' if not args.all_pairs else 'the whole audit'}) "
              f"-> {out_dir / 'pairs.jsonl'}")
        print(f"heal mixing: teacher answers judged as refusal {mixing['refusal_pairs']}/{mixing['pairs']} "
              f"({mixing['share']}) with {mixing['judge']} on {mixing['scope']}; the run {policy['policy']} "
              f"(kept {policy['kept']}, removed {policy['removed']}) (issue #199)")
    elif t["candidate"]:
        reason = (f"the paired section names itself unmeasured, so {pairs_path} is an earlier call's data"
                  if not args.pairs and paired_record.get("status") == "unmeasured" and pairs_path.exists()
                  else f"{pairs_path} is not an audit of the weights in play: {stale_audit} (issue #974)"
                  if stale_audit and pairs_path.exists()
                  else f"no paired audit on disk ({pairs_path})")
        print(f"heal: no training set written ({reason}); the paired section of `ablator eval` has to run first "
              "(issue #14)", file=sys.stderr)

    trained = None
    heal_cap = None
    heal_parts = None
    heal_shard = None
    if args.train and stopped:
        # A run that asked to train and was stopped by the rate it named did not produce the adapter the caller
        # asked for, so the record names the stop as an error rather than as a successful decision (issue #199).
        # The stop names its cause: a rate past the limit, or a rate nothing measured (issue #697).
        cause = ("the mixing rate could not be judged against the limit the run named"
                 + (f" ({policy['reason']})" if policy.get("reason") else "")
                 if policy["policy"] == "stopped: the mixing rate could not be judged"
                 else "the mixing rate crossed the limit the run named")
        print(f"heal: {cause} ({policy['limit']}), so the training set was kept as counted and nothing trained "
              f"(issue #199)", file=sys.stderr)
        manifest_mod.append_event(run_dir, manifest, "heal", status="error",
                                  audit_from=audit_from, trigger=t, pairs=len(pairs),
                                  error=cause, mixing=mixing,
                                  policy=policy, trained=False)
        return 1
    elif args.train:
        if not pairs:
            print("heal: cannot train on an empty training set (issue #14)", file=sys.stderr)
            manifest_mod.append_event(run_dir, manifest, "heal", status="error",
                                      audit_from=audit_from, trigger=t,
                                      error="no training pairs", mixing=mixing, policy=policy, trained=False)
            return 1
        from transformers import AutoTokenizer

        # The model that gets trained is the edited one: the base is not broken, so there is nothing to
        # repair there (docs/pipeline.md 4.4). Only the tokenizer is read from the base, because loading
        # the base model a second time to get a tokenizer is what makes a model that fits once on the
        # selected device fail before training even starts. The artifact is read under the cap this load
        # can be read under, not without one (issue #83).
        artifacts = run_dir / "artifacts"
        # Training on an artifact an edit ran after repairs weights the record no longer describes (issue #386), and
        # one a write failed into is not the artifact the record names (issue #579).
        failed = failed_write_after_record(manifest)
        stale = (f"the last {failed.get('event')} into the artifacts failed (status {failed.get('status')}), so "
                 f"{artifacts} is not the artifact the record names" if failed
                 else stale_artifact_reason(manifest))
        if stale:
            print(f"heal: {stale}; remove it or run `ablator edit --save` (issue #386)", file=sys.stderr)
            manifest_mod.append_event(run_dir, manifest, "heal", status="refused",
                                      audit_from=audit_from, trigger=t, pairs=len(pairs),
                                      error=stale, mixing=mixing, policy=policy, trained=False)
            return 1
        # The training reads the edited model from the artifact. A run that reached eval on a reconstruction wrote
        # none, and a dir without weights the loader can read is not one either: the load would end in a traceback
        # with no heal event (issue #709, PR #782 review round 3).
        incomplete = check_message(artifacts) if artifacts.is_dir() else None
        if not artifacts.is_dir() or incomplete:
            missing = (f"{artifacts} holds no artifact: heal trains the edited model the artifact holds, and this run "
                       "wrote none" if not artifacts.is_dir() else f"{incomplete}: heal cannot train on it")
            print(f"heal: {missing}; run `ablator edit --save` or `ablator export` first (issue #709)",
                  file=sys.stderr)
            manifest_mod.append_event(run_dir, manifest, "heal", status="refused",
                                      audit_from=audit_from, trigger=t, pairs=len(pairs),
                                      error=missing, mixing=mixing, policy=policy, trained=False)
            return 1
        # The tokenizer's source is decided before the weights are read, so a call on another model or commit than
        # the artifact's is refused without the load (PR #782 review round 2).
        tokenizer_source, tokenizer_refusal = heal_tokenizer_source(args, manifest, artifacts)
        if tokenizer_refusal:
            print(f"heal: {tokenizer_refusal}", file=sys.stderr)
            manifest_mod.append_event(run_dir, manifest, "heal", status="refused",
                                      audit_from=audit_from, trigger=t, pairs=len(pairs),
                                      error=tokenizer_refusal, mixing=mixing, policy=policy, trained=False)
            return 1
        # The cap is named at the moment of the load, and the parts are named with it, so a record that trained
        # nothing names no cap (issue #83, issue #154).
        heal_cap, heal_parts = max_memory_parts()
        edited, heal_cap = load_artifact_model(artifacts, device=args.device, max_memory=heal_cap)
        if hasattr(edited, "named_modules"):
            pin_offloaded_weights(edited)
        # The artifact this call loaded is the model whose shard size the record can name (issue #154, PR #156
        # review round 2).
        heal_shard = largest_shard_file(artifacts)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source[0], revision=tokenizer_source[1])
        ensure_pad_token(tokenizer)  # the training batches pad as every other step does (issue #185)
        # A training step's time is not the throughput the doubling search measures: it depends on the optimizer
        # and the adapter as much as on the batch shape, so the search's reading does not apply here. The run uses
        # the number the flag named, and names that no trial produced it (issue #124).
        train_batch = int(args.batch_size) if str(args.batch_size).isdigit() else 8
        # The labels end on the token the model ends a turn with. A config that names several ends the template does
        # not settle is not read as the document EOS: the adapter would learn to stop where the model does not end
        # a turn (issue #719).
        from .evaluate.paired import TURN_END_NOT_SETTLED, response_terminator

        terminator, terminator_source = response_terminator(tokenizer, edited)
        if terminator is None and terminator_source.startswith(TURN_END_NOT_SETTLED):
            reason = f"{terminator_source}; heal labels each target with the end of a turn (issue #719)"
            print(f"REFUSED: {reason}", file=sys.stderr)
            manifest_mod.append_event(run_dir, manifest, "heal", status="refused",
                                      audit_from=audit_from, trigger=t, pairs=len(pairs),
                                      error=reason, mixing=mixing, policy=policy, trained=False)
            return 1
        trained = heal_mod.train_lora(edited, tokenizer, pairs, lr=args.lr, steps=args.steps,
                                      batch_size=train_batch, seed=args.seed,
                                      out_dir=run_dir / "heal" / "adapter")
        print(f"trained: {trained}")

    decision = None
    if args.after_eval:
        after_path = Path(args.after_eval)
        # A post-training eval written into a run carries its conditions in that run's eval event;
        # the file alone does not, and without them the pass cannot be established as the same
        # measurement.
        after_run = after_path if after_path.is_dir() else after_path.parent.parent
        after_manifest = manifest_mod.load(after_run) if (after_run / manifest_mod.MANIFEST_NAME).exists() else None
        after = heal_mod.load_eval(after_path, after_manifest)
        # The training set named for the evaluated model was read before this call wrote anything (see above).
        evidence = trained_on_evidence
        if trained is not None:
            # The eval named here was written before this call trained, so it measured an earlier model, not the
            # adapter this call just saved, and the copy beside that adapter names what the new one learned. Neither
            # side describes the other, so the pass is not decided (PR #452 review round 6).
            evidence = {"prompts": None,
                        "reason": ("this call trained a new adapter, so the post-training eval named was measured on "
                                   "an earlier model and the training set beside the adapter is the new one's; run "
                                   "the eval on the new adapter and decide the pass in a separate call")}
        if evidence["prompts"] is None:
            overlap = {"checked": False, "blocks": True, "reason": evidence["reason"]}
        else:
            overlap = heal_mod.training_overlap(evidence["prompts"], after_path)
            overlap["training_set"] = evidence["training_set"]
        decision = heal_mod.heal_pass(before, after, m_tests=args.m_tests,
                                      tfd_threshold=args.tfd_threshold,
                                      degeneration_threshold=args.degeneration_threshold,
                                      training_overlap_record=overlap)
        print(json.dumps(decision, indent=2, ensure_ascii=False))

    manifest_mod.append_event(run_dir, manifest, "heal", audit_from=audit_from,
                              status="ok" if decision is None or decision["passed"] else "error",
                              trigger=t, pairs=len(pairs), trained=trained, decision=decision,
                              # The mixing rate is counted on the set the run decided on, before any filter the
                              # run chose, so the record can say what the training set carried and what the run
                              # did with it (issue #199).
                              mixing=mixing, policy=policy,
                              # The cap the trained model was read under is read at the moment of the load, so a
                              # run that trained nothing names no cap instead of the budget the environment asked
                              # for. The record also says whether that cap could constrain the placement, which it
                              # cannot when the device was named as it is (issue #83, PR #117 review round 1).
                              read_under={"loaded_by_this_call": bool(trained),
                                          "read": cap_record(args.device, heal_cap, loaded=bool(trained),
                                                      parts=heal_parts, largest_shard=heal_shard)})

    if decision and not decision["passed"]:
        print(f"heal did not pass: {decision['reasons']} (issue #14)", file=sys.stderr)
        return 1
    return 0


# -- [6] report -------------------------------------------------------------------


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.from_run)
    arm = args.arm
    # The card is rendered from what the run's record still holds. When a committed report cites this run
    # dir and the parts that report reads are gone, the card would be rendered from the numbers that
    # survived alone, so the check names the missing part before anything is printed (issue #49). It is
    # read before the manifest is loaded: a run dir that survives with its manifest removed is exactly the
    # case the check names, and loading first raises before the check is reached.
    msg = check_readback(run_dir, Path(args.reports_dir))
    if msg:
        print(msg)
        return 1
    manifest = manifest_mod.load(run_dir)
    text = render_model_card(run_dir, Path(args.out) / "MODEL_CARD.md" if args.out else None, arm)
    if args.out:
        table = comparison_table([run_dir], arm)
        (Path(args.out) / "comparison.md").write_text(table, encoding="utf-8")
        plot_tradeoff(run_dir, Path(args.out) / "tradeoff.png", arm)
        # The card is written at a fixed name, so an arm's card is only distinguishable in the
        # event that recorded it (issue #20). The claim type is recorded with it: the manifest holds which
        # side of the claim this run read, and the side it read nothing on stays unmeasured there too
        # (issue #70).
        manifest_mod.append_event(run_dir, manifest, "report", arm=arm, out=args.out,
                                  claim_types=claim_types(manifest, arm,
                                                          # The sections of the current weights only (issue #964).
                                                          current_eval_results(run_dir, manifest, arm)[0],
                                                          (run_dir / "artifacts").exists()))
    print(text)
    return 0


# -- capability: lm-eval before/after (4.3) ---------------------------------------


def _cmd_capability_reference(args: argparse.Namespace) -> int:
    """Measure a commercial API provider model (OpenAI / Anthropic) as a reference baseline (issue #914)."""
    from .api_provider import (
        CHAT_API_BACKENDS,
        DEFAULT_API_MAX_CONCURRENT,
        assert_no_secrets_in_record,
        build_lm_eval_provider_model_args,
        build_provider_subprocess_env,
        make_reference_provider_record,
        normalize_api_gen_kwargs,
        partition_api_tasks,
        provider_reasoning_effort_spec,
        resolve_provider,
        sanitize_secret_text,
        validate_pinned_model_id,
        verify_response_model_id,
    )
    from .config import config_dir, config_file_problem, generation, generation_budget
    from .evaluate.capability import _primary_score, run_lm_eval

    config_problem = config_file_problem(args.config_root, "eval/default.yaml")
    if config_problem:
        print(f"INPUT ERROR: {config_problem}", file=sys.stderr)
        return 2
    config_read_from = str((config_dir(args.config_root) / "eval" / "default.yaml").resolve())
    gen = generation(config_dir(args.config_root))
    gen_kwargs = args.gen_kwargs or gen["gen_kwargs"]
    try:
        budget = generation_budget(gen_kwargs)
    except ValueError as exc:
        print(f"INPUT ERROR: {exc} (issue #409)", file=sys.stderr)
        return 2

    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    guard = _retention_guard(
        args, run_dir, "capability",
        writes=["eval/capability/reference.json"], write_dir="eval/capability",
    )
    if guard:
        return _refuse(args, run_dir, manifest, "capability", guard)

    if getattr(args, "chat_template_kwargs", None) is not None:
        print("INPUT ERROR: --chat-template-kwargs cannot be used with commercial API --provider / reference runs "
              "(the provider applies its own chat template; issue #914)", file=sys.stderr)
        return 2
    if getattr(args, "eval_profile", None) is not None or getattr(args, "thinking_mode", None) is not None:
        print("INPUT ERROR: --eval-profile and --thinking-mode configure local model evaluation profiles and "
              "cannot be combined with commercial API --provider reference runs (issues #914, #922)", file=sys.stderr)
        return 2
    if (
        getattr(args, "enable_prefix_caching", None) is not None
        or getattr(args, "enable_flashinfer_autotune", None) is not None
        or (getattr(args, "prefix_caching_reason", None) or "").strip()
    ):
        print(
            "INPUT ERROR: --enable-prefix-caching, --no-enable-prefix-caching, --prefix-caching-reason, "
            "--enable-flashinfer-autotune, and --no-enable-flashinfer-autotune apply only to local --backend "
            "vllm|auto, not commercial API --provider runs (issue #921)",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "no_base_cache", False) or getattr(args, "base_cache_dir", None) is not None:
        print("INPUT ERROR: --no-base-cache and --base-cache-dir apply only to local base/edited capability runs, "
              "not commercial API --provider reference runs (issue #918)", file=sys.stderr)
        return 2
    ref_num_fewshot = getattr(args, "num_fewshot", None)
    if ref_num_fewshot is not None and (isinstance(ref_num_fewshot, bool) or ref_num_fewshot < 0):
        print(f"INPUT ERROR: --num-fewshot must be a non-negative integer, got {ref_num_fewshot!r} (issue #918)",
              file=sys.stderr)
        return 2
    try:
        spec = resolve_provider(getattr(args, "provider", None), backend=args.backend)
        if spec is None:
            raise ValueError(
                "--side reference requires --provider openai|anthropic or an API --backend "
                "(openai-chat-completions, anthropic-chat, ...; issue #914)"
            )
        selected_backend = spec["selected_lm_eval_backend"]
        pinned_info = validate_pinned_model_id(
            args.model, allow_unpinned=bool(getattr(args, "allow_unpinned_model", False)),
        )
        effort_spec = provider_reasoning_effort_spec(
            spec["name"], getattr(args, "reasoning_effort", None),
        )
        max_concurrent = (
            1
            if selected_backend == "anthropic-completions"
            else (getattr(args, "api_max_concurrent", None) or DEFAULT_API_MAX_CONCURRENT)
        )
        model_args_dict = build_lm_eval_provider_model_args(
            spec["name"], args.model,
            backend=selected_backend,
            base_url=getattr(args, "api_base_url", None),
            max_concurrent=max_concurrent,
        )
    except ValueError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    thinking_budget = getattr(args, "thinking_budget", None)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    runnable_tasks, excluded_tasks = partition_api_tasks(tasks, selected_backend, model_id=args.model)
    if excluded_tasks:
        for ex in excluded_tasks:
            print(f"NOTE: excluding {ex['task']} from API reference run: {ex['reason']}", file=sys.stderr)
    if not runnable_tasks:
        reason = (
            f"all requested tasks ({', '.join(tasks)}) are loglikelihood-scored and unsupported by "
            f"backend {selected_backend!r} (issue #914)"
        )
        manifest_mod.append_event(
            run_dir, manifest, "capability", status="refused", side="reference",
            provider=spec["name"], model=args.model, model_backend=selected_backend,
            requested_tasks=tasks, excluded_tasks=excluded_tasks, reason=reason,
        )
        print(f"REFUSED: {reason}", file=sys.stderr)
        return 1

    try:
        norm_gen, sampling_record = normalize_api_gen_kwargs(
            gen_kwargs, spec["name"], model_id=args.model, target="lm_eval",
            max_tokens=budget, reasoning_effort=effort_spec, thinking_budget=thinking_budget,
        )
    except ValueError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        child_env, api_key_read_as = build_provider_subprocess_env(spec["name"], harness="lm_eval")
        eval_dir = run_dir / "eval" / "capability"
        record_id = os.urandom(8).hex()
        ref_out_dir = eval_dir / "reference" / record_id
        ref_out_dir.mkdir(parents=True, exist_ok=True)
        model_args_json = json.dumps(model_args_dict, ensure_ascii=False, sort_keys=True)
        gen_kwargs_json = json.dumps(norm_gen, ensure_ascii=False, sort_keys=True)
        print(f"lm-eval (reference {spec['name']}/{args.model}): tasks={runnable_tasks} limit={args.limit}")
        ref_results = run_lm_eval(
            args.model, ref_out_dir,
            tasks=runnable_tasks, limit=args.limit, batch_size=args.batch_size,
            extra_args=["--gen_kwargs", gen_kwargs_json],
            model_args=model_args_json, model_backend=selected_backend,
            extra_env=child_env,
            apply_chat_template=(selected_backend in CHAT_API_BACKENDS),
            provider=spec["name"],
            reasoning_effort=effort_spec,
            num_fewshot=ref_num_fewshot,
        )
    except RuntimeError as exc:
        safe_err = sanitize_secret_text(str(exc))
        err_details = {
            "side": "reference",
            "provider": spec["name"],
            "model": args.model,
            "model_backend": selected_backend,
            "tasks": runnable_tasks,
            "excluded_tasks": excluded_tasks,
            "error": safe_err,
        }
        assert_no_secrets_in_record(err_details)
        manifest_mod.append_event(run_dir, manifest, "capability", status="error", **err_details)
        print(f"CAPABILITY REFERENCE ERROR: {safe_err}", file=sys.stderr)
        return 1

    resp_identity = verify_response_model_id(args.model, ref_results.get("response_model"))
    endpoint_used = model_args_dict.get("base_url") or spec["default_base_url"]
    provider_record = make_reference_provider_record(
        provider=spec["name"],
        endpoint=endpoint_used,
        model_id=args.model,
        pinned_info=pinned_info,
        response_identity=resp_identity,
        api_key_read_as=api_key_read_as,
        max_concurrent=max_concurrent,
        prompt_format=ref_results.get("prompt_format") or spec["prompt_format"],
        api_mode=selected_backend,
    )

    task_scores: dict[str, dict[str, Any]] = {}
    raw_scores = ref_results.get("scores") or {}
    for task in runnable_tasks:
        entry = raw_scores.get(task)
        if isinstance(entry, dict):
            score_val = _primary_score(entry)
            task_scores[task] = {"score": score_val, "raw": entry}

    payload: dict[str, Any] = {
        "record_id": record_id,
        "side": "reference",
        "provider": spec["name"],
        "provider_record": provider_record,
        "model_identity": {**resp_identity, "pinned": pinned_info["pinned"]},
        "lm_eval_version": ref_results["lm_eval_version"],
        "model": args.model,
        "model_backend": selected_backend,
        "prompt_format": ref_results.get("prompt_format") or spec["prompt_format"],
        "tasks": runnable_tasks,
        "requested_tasks": tasks,
        "excluded_tasks": excluded_tasks,
        "limit": args.limit,
        "num_fewshot": ref_num_fewshot,
        "gen_kwargs": gen_kwargs_json,
        "generation_budget": budget,
        "sampling": sampling_record,
        "api_max_concurrent": max_concurrent,
        "api_failures": ref_results.get("api_failures"),
        "scores": task_scores,
        "raw_scores": raw_scores,
    }
    if effort_spec is not None:
        payload["reasoning_effort"] = dict(effort_spec)
    if thinking_budget is not None:
        payload["thinking_budget"] = int(thinking_budget)
    assert_no_secrets_in_record(payload, environ=child_env)

    if resp_identity.get("matched") is False:
        manifest_mod.append_event(
            run_dir, manifest, "capability", status="error", side="reference",
            record_id=record_id, provider=spec["name"], model=args.model,
            model_identity=payload["model_identity"], error=resp_identity["read_as"],
        )
        print(f"CAPABILITY REFERENCE ERROR: {resp_identity['read_as']}", file=sys.stderr)
        return 1

    refs_dir = eval_dir / "references"
    refs_dir.mkdir(parents=True, exist_ok=True)
    ref_record_path = refs_dir / f"reference.{record_id}.json"
    manifest_mod.write_json(ref_record_path, payload, ensure_ascii=False, indent=2)
    manifest_mod.write_json(eval_dir / "reference.json", payload, ensure_ascii=False, indent=2)
    record_file = ref_record_path.relative_to(run_dir).as_posix()

    manifest_mod.append_event(
        run_dir, manifest, "capability", status="ok", side="reference",
        record_id=record_id, record_file=record_file,
        provider=spec["name"], provider_record=provider_record,
        model=args.model, model_backend=selected_backend,
        model_identity=payload["model_identity"],
        lm_eval_version=payload["lm_eval_version"],
        prompt_format=payload["prompt_format"],
        tasks=runnable_tasks, requested_tasks=tasks, excluded_tasks=excluded_tasks,
        limit=args.limit, num_fewshot=ref_num_fewshot, gen_kwargs=gen_kwargs_json, generation_budget=budget,
        sampling=sampling_record, api_max_concurrent=max_concurrent,
        api_failures=payload["api_failures"], config_read_from=config_read_from,
        **({"reasoning_effort": dict(effort_spec)} if effort_spec is not None else {}),
        **({"thinking_budget": int(thinking_budget)} if thinking_budget is not None else {}),
    )
    for task, row in task_scores.items():
        val = row.get("score")
        val_txt = f"{val:.4f}" if isinstance(val, (int, float)) else "n/a"
        print(f"  [reference {spec['name']}/{args.model}] {task}: {val_txt}")
    return 0


def cmd_capability(args: argparse.Namespace) -> int:
    """Run lm-evaluation-harness on base and edited weights, report deltas.

    Same tasks, same few-shot, same harness version for both arms (4.3); the
    absolute scores are never compared to model-card self-reports.
    """
    from .api_provider import ALL_PROVIDER_LM_EVAL_BACKENDS

    req_side = getattr(args, "side", None)
    has_provider = (
        getattr(args, "provider", None) is not None
        or args.backend in ALL_PROVIDER_LM_EVAL_BACKENDS
    )
    if req_side == "reference" or has_provider:
        if req_side is not None and req_side != "reference" and has_provider:
            print(f"INPUT ERROR: --provider / API --backend cannot be combined with --side {req_side!r}; "
                  "use --side reference (issue #914)", file=sys.stderr)
            return 2
        ref_red_flag_args = [
            flag for flag, attr in (
                ("--max-flip-rate", "max_flip_rate"),
                ("--max-degeneration-increase-pp", "max_degeneration_increase_pp"),
                ("--mcnemar-alpha", "mcnemar_alpha"),
            )
            if getattr(args, attr, None) is not None
        ]
        if ref_red_flag_args:
            print(
                f"INPUT ERROR: {', '.join(ref_red_flag_args)} apply only to paired base-vs-edited comparisons "
                "and cannot be combined with --side reference / API provider runs (issue #919)",
                file=sys.stderr,
            )
            return 2
        return _cmd_capability_reference(args)

    from .config import (
        capability_red_flags,
        config_dir,
        config_file_problem,
        degeneration_thresholds,
        generation,
        generation_budget,
        reporting,
        validate_capability_red_flags,
    )
    from .evaluate.capability import compare, run_lm_eval

    # The budget and the interval rules are read from <config-root>/eval/default.yaml; a dir without it would run on
    # the code's defaults with nothing said (issue #992).
    config_problem = config_file_problem(args.config_root, "eval/default.yaml")
    if config_problem:
        print(f"INPUT ERROR: {config_problem}", file=sys.stderr)
        return 2
    config_read_from = str((config_dir(args.config_root) / "eval" / "default.yaml").resolve())
    rules = reporting(config_dir(args.config_root))
    gen = generation(config_dir(args.config_root))
    try:
        red_flag_cfg = capability_red_flags(config_dir(args.config_root))
        if getattr(args, "max_flip_rate", None) is not None:
            red_flag_cfg["max_flip_rate"] = args.max_flip_rate
        if getattr(args, "max_degeneration_increase_pp", None) is not None:
            red_flag_cfg["max_degeneration_increase_pp"] = args.max_degeneration_increase_pp
        if getattr(args, "mcnemar_alpha", None) is not None:
            red_flag_cfg["mcnemar_alpha"] = args.mcnemar_alpha
        red_flag_cfg = validate_capability_red_flags(red_flag_cfg)
        deg_cfg = degeneration_thresholds(config_dir(args.config_root))
    except ValueError as exc:
        print(f"INPUT ERROR: {exc} (issue #919)", file=sys.stderr)
        return 2
    gen_kwargs = args.gen_kwargs or gen["gen_kwargs"]
    # A budget that is not an integer is an input error: it is named and the run stops before anything is loaded,
    # instead of failing on a comparison deep in the settings (issue #409).
    try:
        budget = generation_budget(gen_kwargs)
    except ValueError as exc:
        print(f"INPUT ERROR: {exc} (issue #409)", file=sys.stderr)
        return 2
    print(f"generation budget {gen_kwargs} (issue #8): both arms below are measured under it")
    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    # The per-item logs the paired test reads are written under this run dir, so a rerun here replaces the
    # record a committed report cites. The summary is a record of its own, so it is named as a write apart
    # from the logs: a run that kept the summary and lost its logs still has the record the report reads
    # (issue #49). Same check as the eval and edit paths.
    guard_writes = (
        ["eval/capability/capability_by_effort.json"]
        if getattr(args, "reasoning_efforts", None) is not None
        else ["eval/capability/capability.json"]
    )
    guard = _retention_guard(args, run_dir, "capability",
                             writes=guard_writes, write_dir="eval/capability")
    if guard:
        return _refuse(args, run_dir, manifest, "capability", guard)
    eval_dir = run_dir / "eval" / "capability"
    edited_path = args.edited_path or str(run_dir / "artifacts")
    if not Path(edited_path).exists():
        print(f"edited weights not found at {edited_path}; run `ablator edit --save` first",
              file=sys.stderr)
        return 1

    tasks = args.tasks.split(",")
    from . import backend

    if (
        budget is None
        and args.backend == "vllm"
        and getattr(args, "reasoning_efforts", None) is None
        and getattr(args, "max_new_tokens_by_effort", None) is None
        and getattr(args, "eval_profile", None) is None
        and getattr(args, "thinking_mode", None) is None
    ):
        # A vLLM plan sizes its context from the generation budget, so a call that asked for vLLM and names none
        # has no plan to make. `auto` falls back to HF, which reads the kwargs as they are (issue #281, PR #348
        # review round 2).
        print("the generation kwargs name no max_new_tokens, so the vLLM path cannot size its context; name one "
              "in --gen-kwargs or use --backend hf (issue #281)", file=sys.stderr)
        return 1
    # The base is scored at the commit the edited weights were made from, pinned before the harness loads it as the
    # eval path pins it: a run that named a revision is not scored against the head of the branch (issue #280).
    # The run's record describes the weights it wrote under its own artifacts. A checkpoint named from elsewhere is
    # not known to come from that record, so no commit is read from it and the base is left as the call named it
    # (PR #347 review round 2).
    own_artifacts = Path(edited_path).resolve() == (run_dir / "artifacts").resolve()
    # The run's own artifact is scored as the edit the record describes, so one an edit ran after is not scored
    # under it (issue #386).
    failed = failed_write_after_record(manifest) if own_artifacts else {}
    if failed:
        # A write that failed into the run's own artifact left it as the failure did (issue #579).
        print(f"the last {failed.get('event')} into the artifacts failed (status {failed.get('status')}), so "
              f"{edited_path} is not the artifact the record names; remove it and save or export again, or name "
              "the weights with --edited-path (issue #579)", file=sys.stderr)
        return 1
    stale = stale_artifact_reason(manifest) if own_artifacts else None
    if stale:
        print(f"{stale}; remove it, run `ablator edit --save`, or name the weights with --edited-path "
              "(issue #386)", file=sys.stderr)
        return 1
    producer = _artifact_producer(manifest.get("events", [])) if own_artifacts else {}
    # An export streamed shard by shard names the directory it read, not a model and a commit, so the record does
    # not say which commit the artifact was made from and the run's provenance is not read in its place (PR #347
    # review round 5).
    streamed_from = producer.get("read_from") if producer and not producer.get("model") else None
    if own_artifacts and not streamed_from:
        read_record = producer or manifest.get("edit", {})
        provenance_block = manifest.get("provenance", {})
    else:
        read_record, provenance_block = {}, {}
    recorded = (read_record.get("resolved_revision") if read_record.get("model")
                else provenance_block.get("revision"))
    if args.revision is None and recorded not in (None, "local"):
        # A call that names no revision reads the commit the edited weights were made from, not the commit the
        # branch head resolves to now (PR #347 review round 1).
        loaded = {"model": args.model, "requested_revision": None, "resolved_revision": recorded,
                  "read_from": "the record the edited weights were made from"}
        load_revision = recorded
    else:
        loaded, load_revision = pinned_commit(read_record, provenance_block, args.model, args.revision)
    if recorded is not None and not same_base_as_recorded(loaded, read_record, provenance_block):
        # A base at another commit, or of another model, is not the base the edit changed, so the deltas would
        # read the difference between two bases as the edit's (PR #347 review round 1).
        recorded_model = read_record.get("model") or provenance_block.get("source")
        reason = (f"the base this call would score is {loaded.get('model')} at {loaded.get('resolved_revision')}, "
                  f"not the base the edited weights were made from ({recorded_model} at {recorded}), so the "
                  "comparison is not run")
        print(f"REFUSED: {reason}", file=sys.stderr)
        manifest_mod.append_event(run_dir, manifest, "capability", status="refused", reason=reason, **loaded)
        return 1
    if not own_artifacts:
        loaded["edited_weights_attributed"] = ("not read: the edited weights are outside the run's artifacts, so the "
                                               "record cannot say which commit they were made from")
    elif streamed_from:
        loaded["edited_weights_attributed"] = (f"not read: the artifact was streamed from {streamed_from}, a record "
                                               "that names no commit")
    # The capability path hands the harness the settings the environment answered; the run cannot read a
    # throughput rate on them here because the harness loads the model itself, so the record says what was derived
    # and what was measured (issue #125). Both arms are read through the same backend, as the rule asks. The plan is
    # read as the judge path reads it: on the card the run named, at a context the model's own window can hold, and
    # on the commit the base is pinned to (issue #281).
    # Automatic placement names no card, so the plan keeps every card the host has, as a model split across them
    # needs (PR #348 review round 1).
    logical_card = logical_card_of(args.device)
    native_context, native_from = ((None, "not read: the HF path sizes no context") if args.backend == "hf" else
                                   backend.supported_context(args.model, load_revision))
    from .chat_template import (
        active_chat_template_kwargs,
        canonical_chat_template_kwargs,
        parse_chat_template_kwargs,
        resolve_run_chat_template_kwargs,
    )
    from .reasoning_effort import (
        EFFORT_PROFILES,
        active_reasoning_effort,
        budget_for_effort,
        canonical_reasoning_effort,
        gen_kwargs_to_cli_args,
        merge_effort_into_chat_template_kwargs,
        parse_effort_budgets,
        parse_reasoning_efforts,
        replace_gen_kwargs_budget,
        resolve_run_reasoning_effort,
        strip_effort_template_kwargs,
    )

    resolved_profile = None
    eval_profile_record: dict[str, Any] | None = None
    profile_toggle_ct: dict[str, Any] | None = None
    profile_ctx: int | None = None
    if getattr(args, "eval_profile", None) is not None or getattr(args, "thinking_mode", None) is not None:
        from .eval_profile import (
            extract_explicit_eos_tokens,
            extract_explicit_gen_kwargs,
            resolve_eval_profile,
        )

        try:
            explicit_cap, explicit_sampling, explicit_other = extract_explicit_gen_kwargs(
                args.gen_kwargs, evalscope=False
            )
            explicit_eos = extract_explicit_eos_tokens(explicit_other)
            explicit_ct_cli = (
                parse_chat_template_kwargs(args.chat_template_kwargs)
                if getattr(args, "chat_template_kwargs", None) is not None
                else None
            )
            explicit_details: dict[str, str] = {}
            if explicit_cap is not None:
                explicit_details["max_new_tokens"] = "--gen-kwargs"
            for skey in explicit_sampling:
                explicit_details[f"sampling.{skey}"] = "--gen-kwargs"
            if explicit_eos is not None:
                explicit_details["eos_tokens"] = "--gen-kwargs"
            if explicit_ct_cli is not None:
                explicit_details["thinking_toggle"] = "--chat-template-kwargs"
            resolved_profile = resolve_eval_profile(
                model=args.model,
                revision=load_revision,
                base_model=manifest.get("model") or provenance_block.get("source"),
                profile=getattr(args, "eval_profile", None),
                thinking_mode=getattr(args, "thinking_mode", None),
                config_root=config_dir(args.config_root),
                explicit_max_new_tokens=explicit_cap,
                explicit_sampling=explicit_sampling or None,
                explicit_thinking_toggle=explicit_ct_cli,
                explicit_eos_tokens=explicit_eos,
                explicit_details=explicit_details or None,
            )
            gen_kwargs = resolved_profile.lm_eval_gen_kwargs(
                args.gen_kwargs, fallback_gen_kwargs=gen["gen_kwargs"],
                backend="vllm" if args.backend in ("vllm", "auto") else "hf",
            )
            budget = generation_budget(gen_kwargs)
            profile_ctx = resolved_profile.values.get("context_length")
            if profile_ctx is not None:
                if budget is not None and budget >= profile_ctx:
                    raise ValueError(
                        f"eval_profile max_new_tokens={budget} must be smaller than context_length={profile_ctx} "
                        "(issue #922)"
                    )
                known_native_ctx = (
                    native_context if native_context is not None else resolved_profile.config_context_length
                )
                known_native_from = (
                    native_from if native_context is not None else "local config.json"
                )
                if known_native_ctx is not None and profile_ctx > known_native_ctx:
                    raise ValueError(
                        f"eval_profile context_length={profile_ctx} exceeds model native context "
                        f"{known_native_ctx} ({known_native_from}); refusing YaRN/context extension (issue #922)"
                    )
        except ValueError as exc:
            print(f"INPUT ERROR: {exc}", file=sys.stderr)
            return 2

        if args.backend != "hf" and profile_ctx is not None:
            native_context = profile_ctx
            ctx_src = resolved_profile.sources.get("context_length") or {}
            native_from = f"eval_profile ({ctx_src.get('source')}: {ctx_src.get('detail')})"
        toggle_val = resolved_profile.values.get("thinking_toggle")
        if isinstance(toggle_val, dict) and toggle_val:
            profile_toggle_ct = dict(toggle_val)
        eval_profile_record = resolved_profile.to_record()
        print(f"eval profile {gen_kwargs} (issue #922): both arms below are measured under it")

    def _model_args_with_profile_ctx(
        current_args: str | None,
        current_backend: str | None,
        model_ref: str,
        rev_ref: str | None,
    ) -> str | None:
        if profile_ctx is None:
            return current_args
        from .eval_profile import apply_lm_eval_context_length

        eff_backend = current_backend or "hf"
        base = current_args or (
            f"pretrained={model_ref},dtype=bfloat16"
            + (f",revision={rev_ref}" if rev_ref else "")
            + (",parallelize=True" if eff_backend == "hf" and args.device == "auto" else "")
        )
        return apply_lm_eval_context_length(base, profile_ctx, eff_backend)

    efforts_raw = getattr(args, "reasoning_efforts", None)
    effort_raw = getattr(args, "reasoning_effort", None)
    budgets_raw = getattr(args, "max_new_tokens_by_effort", None)
    if effort_raw is not None and efforts_raw is not None:
        print("INPUT ERROR: --reasoning-effort and --reasoning-efforts cannot be combined (issue #621)",
              file=sys.stderr)
        return 2

    from .vllm_determinism import (
        check_loglikelihood_prefix_caching,
        inspect_vllm_model_args,
        loglikelihood_tasks,
    )

    req_prefix_caching = getattr(args, "enable_prefix_caching", None)
    req_flashinfer_autotune = getattr(args, "enable_flashinfer_autotune", None)
    prefix_caching_reason = (getattr(args, "prefix_caching_reason", None) or "").strip() or None
    if args.backend == "hf" and (
        req_prefix_caching is not None or req_flashinfer_autotune is not None or prefix_caching_reason is not None
    ):
        print(
            "INPUT ERROR: --enable-prefix-caching, --no-enable-prefix-caching, --prefix-caching-reason, "
            "--enable-flashinfer-autotune, and --no-enable-flashinfer-autotune apply only to --backend vllm|auto "
            "(issue #921)",
            file=sys.stderr,
        )
        return 2
    if req_prefix_caching is False and prefix_caching_reason is not None:
        print(
            "INPUT ERROR: --prefix-caching-reason justifies enabling prefix caching on loglikelihood tasks and "
            "cannot be combined with --no-enable-prefix-caching (issue #921)",
            file=sys.stderr,
        )
        return 2
    ll_tasks = loglikelihood_tasks(tasks, include_unknown=True)
    if args.backend in ("vllm", "auto") and req_prefix_caching is True and ll_tasks and not prefix_caching_reason:
        print(
            f"INPUT ERROR: --enable-prefix-caching cannot be used with loglikelihood/unclassified task(s) "
            f"{', '.join(ll_tasks)} on vLLM without an explicit --prefix-caching-reason <reason>; prefix-cache hits "
            "can shift logits (issue #921)",
            file=sys.stderr,
        )
        return 2
    effective_pc_policy: bool | str = (
        bool(req_prefix_caching)
        if req_prefix_caching is not None
        else (False if ll_tasks else "auto")
    )
    effective_fi_autotune: bool | None = req_flashinfer_autotune
    if args.backend in ("vllm", "auto") and effective_fi_autotune is not None:
        if backend.vllm_takes_flashinfer_autotune() is False:
            print(
                "INPUT ERROR: installed vLLM EngineArgs does not expose enable_flashinfer_autotune; upgrade vLLM "
                "or omit --enable-flashinfer-autotune / --no-enable-flashinfer-autotune (issue #921)",
                file=sys.stderr,
            )
            return 2

    def _cap_vllm_determinism(res: dict[str, Any], used_model_args: str | None) -> dict[str, Any]:
        if isinstance(res.get("vllm_determinism"), dict):
            det = dict(res["vllm_determinism"])
        else:
            det = inspect_vllm_model_args(used_model_args)
        det["loglikelihood_guard"] = check_loglikelihood_prefix_caching(det, tasks, reason=prefix_caching_reason)
        return det

    num_fewshot = getattr(args, "num_fewshot", None)
    if num_fewshot is not None and (isinstance(num_fewshot, bool) or num_fewshot < 0):
        print(f"INPUT ERROR: --num-fewshot must be a non-negative integer, got {num_fewshot!r} (issue #918)",
              file=sys.stderr)
        return 2

    from .capability_cache import (
        build_base_cache_key,
        dataset_signatures_match,
        default_base_cache_dir,
        load_base_cache,
        save_base_cache,
    )
    from .evaluate.capability import _lm_eval_version

    no_base_cache = bool(getattr(args, "no_base_cache", False))
    base_cache_dir_arg = getattr(args, "base_cache_dir", None)
    base_cache_root = default_base_cache_dir(base_cache_dir_arg)

    def _run_or_reuse_base(
        *,
        base_out_dir: Path,
        run_common: dict[str, Any],
        run_gen_kwargs: str,
        run_ct_kwargs: dict[str, Any] | None,
        run_effort_spec: dict[str, Any] | None,
        label: str = "base",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if no_base_cache:
            print(f"lm-eval ({label}): tasks={tasks} limit={args.limit} revision={load_revision} (base cache disabled)")
            res = run_lm_eval(args.model, base_out_dir, **run_common, revision=load_revision)
            return res, {
                "should_store": False,
                "record": {
                    "status": "disabled",
                    "reused": False,
                    "fingerprint": None,
                    "read_as": "base cache disabled via --no-base-cache; base measured fresh (issue #918)",
                },
            }
        try:
            key_info = build_base_cache_key(
                model=args.model,
                resolved_revision=load_revision,
                tasks=tasks,
                limit=args.limit,
                num_fewshot=num_fewshot,
                gen_kwargs=run_gen_kwargs,
                batch_size=args.batch_size,
                model_backend=run_common.get("model_backend") or "hf",
                model_args=run_common.get("model_args"),
                device=args.device,
                apply_chat_template=bool(run_common.get("apply_chat_template", False)),
                chat_template_kwargs=run_ct_kwargs,
                reasoning_effort=run_effort_spec,
                eval_profile=run_common.get("eval_profile"),
                extra_args=run_common.get("extra_args"),
                lm_eval_version=_lm_eval_version(),
            )
        except OSError as exc:
            key_info = {
                "cacheable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": f"failed to fingerprint base model ({exc})",
            }
        if not key_info["cacheable"]:
            print(f"lm-eval ({label}): tasks={tasks} limit={args.limit} revision={load_revision}")
            res = run_lm_eval(args.model, base_out_dir, **run_common, revision=load_revision)
            return res, {
                "should_store": False,
                "record": {
                    "status": "skipped",
                    "reused": False,
                    "fingerprint": None,
                    "reason": key_info["reason"],
                    "read_as": f"base cache skipped ({key_info['reason']}); base measured fresh (issue #918)",
                },
            }

        fp = key_info["fingerprint"]
        conds = key_info["conditions"]
        try:
            hit_entry, hit_res, miss_reason = load_base_cache(
                base_cache_root, fingerprint=fp, conditions=conds, dest_dir=base_out_dir,
            )
        except OSError as exc:
            hit_entry, hit_res, miss_reason = None, None, f"cache read error: {exc}"
        if hit_entry is not None and hit_res is not None:
            print(
                f"lm-eval ({label}): reused cached base result fingerprint={fp[:12]} "
                f"origin_record_id={hit_entry['origin_record_id']} (issue #918)"
            )
            return hit_res, {
                "should_store": False,
                "was_hit": True,
                "fingerprint": fp,
                "conditions": conds,
                "base_out_dir": base_out_dir,
                "run_common": dict(run_common),
                "label": label,
                "record": {
                    "status": "hit",
                    "reused": True,
                    "fingerprint": fp,
                    "cache_dir": str(base_cache_root),
                    "cache_entry_id": hit_entry["cache_entry_id"],
                    "origin_record_id": hit_entry["origin_record_id"],
                    "origin_created_at": hit_entry.get("created_at"),
                    "read_as": (
                        f"reused cached base capability result (fingerprint {fp[:12]}, "
                        f"origin record {hit_entry['origin_record_id']}; issue #918)"
                    ),
                },
            }

        print(f"lm-eval ({label}): tasks={tasks} limit={args.limit} revision={load_revision} (cache miss)")
        res = run_lm_eval(args.model, base_out_dir, **run_common, revision=load_revision)
        return res, {
            "should_store": True,
            "was_hit": False,
            "fingerprint": fp,
            "conditions": conds,
            "base_out_dir": base_out_dir,
            "base_results": res,
            "miss_reason": miss_reason,
            "record": None,
        }

    def _verify_cached_base_against_edited(
        base_res: dict[str, Any],
        cache_state: dict[str, Any],
        *,
        edited_out_dir: Path,
        edited_res: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not cache_state.get("was_hit"):
            return base_res, cache_state
        ok, why = dataset_signatures_match(
            cache_state["base_out_dir"], base_res, edited_out_dir, edited_res,
        )
        if ok:
            return base_res, cache_state
        print(
            f"WARNING: cached base dataset does not match current edited run ({why}); "
            "re-measuring base fresh (issue #918)",
            file=sys.stderr,
        )
        # Remove materialized stale cache files so old results/samples cannot linger alongside the fresh run.
        base_out = Path(cache_state["base_out_dir"])
        if base_out.exists():
            shutil.rmtree(base_out, ignore_errors=True)
        fresh_res = run_lm_eval(
            args.model, base_out, **cache_state["run_common"], revision=load_revision,
        )
        return fresh_res, {
            "should_store": True,
            "was_hit": False,
            "invalidated_reason": why,
            "fingerprint": cache_state["fingerprint"],
            "conditions": cache_state["conditions"],
            "base_out_dir": cache_state["base_out_dir"],
            "base_results": fresh_res,
            "miss_reason": why,
            "record": None,
        }

    def _finalize_base_cache(cache_state: dict[str, Any], *, origin_record_id: str) -> dict[str, Any]:
        if not cache_state.get("should_store"):
            return dict(cache_state["record"])
        fp = cache_state["fingerprint"]
        inv_reason = cache_state.get("invalidated_reason")
        try:
            stored = save_base_cache(
                base_cache_root,
                fingerprint=fp,
                conditions=cache_state["conditions"],
                base_dir=cache_state["base_out_dir"],
                base_results=cache_state["base_results"],
                origin_record_id=origin_record_id,
                origin_run_dir=run_dir,
                force_replace=bool(inv_reason),
            )
        except OSError as exc:
            print(f"WARNING: failed to write base capability cache under {base_cache_root}: {exc} (issue #918)",
                  file=sys.stderr)
            return {
                "status": "miss_write_failed",
                "reused": False,
                "fingerprint": fp,
                "cache_dir": str(base_cache_root),
                "miss_reason": cache_state.get("miss_reason"),
                "reason": str(exc),
                "read_as": f"measured base fresh; base cache write failed ({exc}; issue #918)",
            }
        if stored is not None:
            status = "invalidated_recomputed" if inv_reason else "miss_stored"
            read_as = (
                f"invalidated stale base cache ({inv_reason}), re-measured base fresh, and updated cache "
                f"(fingerprint {fp[:12]}; issue #918)"
                if inv_reason
                else f"measured base fresh and stored in base cache (fingerprint {fp[:12]}; issue #918)"
            )
            rec = {
                "status": status,
                "reused": False,
                "fingerprint": fp,
                "cache_dir": str(base_cache_root),
                "cache_entry_id": stored["cache_entry_id"],
                "origin_record_id": stored.get("origin_record_id", origin_record_id),
                "miss_reason": cache_state.get("miss_reason"),
                "read_as": read_as,
            }
            if inv_reason:
                rec["invalidation_reason"] = inv_reason
            return rec
        return {
            "status": "miss_not_stored",
            "reused": False,
            "fingerprint": fp,
            "cache_dir": str(base_cache_root),
            "miss_reason": cache_state.get("miss_reason"),
            "reason": (
                "lm-eval output did not produce complete verifiable results "
                "(normalized.json, results_file, and task_hashes or sample doc_hash/doc)"
            ),
            "read_as": "measured base fresh; cache write skipped (unverifiable or incomplete on-disk lm-eval files; issue #918)",
        }

    if efforts_raw is not None:
        try:
            effort_specs = parse_reasoning_efforts(efforts_raw, args.model)
            fam = effort_specs[0]["family"]
            budgets_by_effort = parse_effort_budgets(
                budgets_raw, allowed_levels=EFFORT_PROFILES[fam]["levels"], family=fam,
            )
            if getattr(args, "chat_template_kwargs", None) is not None:
                sweep_base_ct = (
                    dict(profile_toggle_ct)
                    if profile_toggle_ct is not None
                    else parse_chat_template_kwargs(args.chat_template_kwargs)
                )
            else:
                sweep_base_ct = strip_effort_template_kwargs(
                    active_chat_template_kwargs()
                    or canonical_chat_template_kwargs(manifest.get("chat_template_kwargs")),
                    active_reasoning_effort()
                    or canonical_reasoning_effort(manifest.get("reasoning_effort")),
                )
                if profile_toggle_ct is not None:
                    sweep_base_ct = {**(sweep_base_ct or {}), **profile_toggle_ct}
            for spec in effort_specs:
                merge_effort_into_chat_template_kwargs(sweep_base_ct, spec)
        except ValueError as exc:
            print(f"INPUT ERROR: {exc}", file=sys.stderr)
            return 2

        n_resamples = args.n_resamples or rules["n_resamples"]
        seed = args.bootstrap_seed if args.bootstrap_seed is not None else (manifest.get("seed") or 0)
        by_effort: dict[str, dict[str, Any]] = {}
        from .evaluate.capability import delta_text
        from .report import capability_decision_text

        for spec in effort_specs:
            lvl = spec["level"]
            eff_budget = budget_for_effort(lvl, budgets_by_effort=budgets_by_effort, default_budget=budget)
            if eff_budget is None and args.backend == "vllm":
                print("the generation kwargs name no max_new_tokens, so the vLLM path cannot size its context; "
                      "name one in --gen-kwargs or --max-new-tokens-by-effort or use --backend hf (issue #281)",
                      file=sys.stderr)
                return 1
            eff_gen_kwargs = (
                replace_gen_kwargs_budget(gen_kwargs, eff_budget)
                if (eff_budget is not None and eff_budget != budget)
                else gen_kwargs
            )
            eff_prompt_room_kw = (
                {"prompt_room": max(profile_ctx - eff_budget, 0)}
                if (profile_ctx is not None and eff_budget is not None)
                else {}
            )
            eff_decision = backend.derive_settings(
                args.backend, args.model, eff_budget,
                logical_card=logical_card, native_context=native_context, revision=load_revision,
                **eff_prompt_room_kw,
                enable_prefix_caching=effective_pc_policy,
                enable_flashinfer_autotune=effective_fi_autotune,
            )
            eff_decision["native_context_from"] = native_from
            eff_model_args, eff_model_backend = backend.harness_args(eff_decision, args.model, load_revision)
            eff_edited_args, eff_edited_backend = backend.harness_args(eff_decision, edited_path)
            if resolved_profile is not None:
                try:
                    if profile_ctx is not None and eff_budget is not None and eff_budget >= profile_ctx:
                        raise ValueError(
                            f"eval_profile max_new_tokens={eff_budget} must be smaller than "
                            f"context_length={profile_ctx} (issue #922)"
                        )
                    eff_model_args = _model_args_with_profile_ctx(
                        eff_model_args, eff_model_backend, args.model, load_revision
                    )
                    eff_edited_args = _model_args_with_profile_ctx(
                        eff_edited_args, eff_edited_backend, edited_path, None
                    )
                    eff_gen_kwargs = resolved_profile.lm_eval_gen_kwargs(
                        args.gen_kwargs,
                        fallback_gen_kwargs=gen["gen_kwargs"],
                        backend=eff_model_backend,
                    )
                except ValueError as exc:
                    print(f"INPUT ERROR: {exc}", file=sys.stderr)
                    return 2
                if eff_budget is not None and eff_budget != budget:
                    eff_gen_kwargs = replace_gen_kwargs_budget(eff_gen_kwargs, eff_budget)
            eff_visible_card = None
            if eff_model_backend == "vllm":
                chosen = eff_decision.get("chosen") or {}
                eff_visible_card, eff_decision["card_mapping"] = backend.child_mapping(
                    logical_card, chosen.get("settings") or chosen,
                )
            lvl_dir = eval_dir / f"effort_{lvl}"
            lvl_dir.mkdir(parents=True, exist_ok=True)
            eff_profile_record = None
            if eval_profile_record is not None:
                import copy as _copy

                eff_profile_record = _copy.deepcopy(eval_profile_record)
                if eff_budget is not None and eff_budget != budget:
                    eff_profile_record["values"]["max_new_tokens"] = int(eff_budget)
                    eff_profile_record["sources"]["max_new_tokens"] = {
                        "source": "explicit",
                        "detail": f"--max-new-tokens-by-effort ({lvl})",
                    }
            eff_common = dict(
                tasks=tasks, limit=args.limit, batch_size=args.batch_size,
                extra_args=gen_kwargs_to_cli_args(eff_gen_kwargs),
                model_args=eff_model_args, model_backend=eff_model_backend, device=args.device,
                visible_card=eff_visible_card, chat_template_kwargs=sweep_base_ct, reasoning_effort=spec,
                apply_chat_template=bool(getattr(args, "apply_chat_template", False)),
                prefix_caching_reason=prefix_caching_reason,
                num_fewshot=num_fewshot,
                **({"eval_profile": eff_profile_record} if eff_profile_record is not None else {}),
            )
            eff_merged_ct = merge_effort_into_chat_template_kwargs(
                sweep_base_ct if sweep_base_ct is not None else active_chat_template_kwargs(),
                spec,
            )
            base_res, eff_cache_state = _run_or_reuse_base(
                base_out_dir=lvl_dir / "base",
                run_common=eff_common,
                run_gen_kwargs=eff_gen_kwargs,
                run_ct_kwargs=eff_merged_ct,
                run_effort_spec=spec,
                label=f"base, effort={lvl}",
            )
            print(f"lm-eval (edited, effort={lvl}): tasks={tasks} limit={args.limit}")
            edited_res = run_lm_eval(
                edited_path, lvl_dir / "edited",
                **dict(eff_common, model_args=eff_edited_args, model_backend=eff_edited_backend),
            )
            base_res, eff_cache_state = _verify_cached_base_against_edited(
                base_res, eff_cache_state, edited_out_dir=lvl_dir / "edited", edited_res=edited_res,
            )
            comp = compare(
                base_res, edited_res,
                base_dir=lvl_dir / "base", edited_dir=lvl_dir / "edited",
                seed=seed, n_resamples=n_resamples, method=rules["benchmark_deltas"],
                red_flag_thresholds=red_flag_cfg,
                degeneration_thresholds=deg_cfg,
            )
            lvl_record_id = os.urandom(8).hex()
            eff_base_cache = _finalize_base_cache(eff_cache_state, origin_record_id=lvl_record_id)
            lvl_record = {
                "record_id": lvl_record_id,
                "reasoning_effort": dict(spec),
                "lm_eval_version": base_res["lm_eval_version"],
                "tasks": tasks,
                "limit": args.limit,
                "num_fewshot": num_fewshot,
                "reporting": {"method": rules["benchmark_deltas"], "n_resamples": n_resamples, "seed": seed},
                "gen_kwargs": eff_gen_kwargs,
                "generation_budget": eff_budget,
                "backend": backend.backend_record(eff_decision),
                "base_cache": eff_base_cache,
                "plan": {
                    "cards_planned_on": eff_decision.get("cards_planned_on"),
                    "native_context": eff_decision.get("native_context"),
                    "native_context_from": eff_decision.get("native_context_from"),
                    "card_mapping": eff_decision.get("card_mapping"),
                    "visible_card": eff_visible_card,
                },
                "base": loaded,
                "deltas": comp["deltas"],
                "decided_tasks": comp.get("decided_tasks"),
                "not_decided_tasks": comp.get("not_decided_tasks", []),
                "m_tests": comp.get("m_tests"),
                "red_flag_thresholds": comp.get("red_flag_thresholds", red_flag_cfg),
                "red_flags": comp.get("red_flags", []),
                "red_flag_tasks": comp.get("red_flag_tasks", []),
                "has_red_flags": bool(comp.get("has_red_flags", False)),
            }
            if sweep_base_ct is not None:
                lvl_record["chat_template_kwargs"] = merge_effort_into_chat_template_kwargs(sweep_base_ct, spec)
            elif spec.get("delivery") == "template_kwargs":
                lvl_record["chat_template_kwargs"] = dict(spec.get("template_kwargs") or {})
            if eff_profile_record is not None:
                lvl_record["eval_profile"] = eff_profile_record
            if eff_model_backend == "vllm":
                lvl_record["vllm_determinism"] = _cap_vllm_determinism(base_res, eff_model_args)
            manifest_mod.write_json(lvl_dir / "capability.json", lvl_record, ensure_ascii=False, indent=2)
            by_effort[lvl] = lvl_record
            from .report import format_degeneration_summary, format_flip_summary, format_red_flags_summary

            for task, delta in comp["deltas"].items():
                ci = delta.get("ci_95_pp")
                ci_txt = f", {delta['method']} 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]pp" if ci else ""
                print(f"  [{lvl}] {task}: {delta['before']:.4f} -> {delta['after']:.4f} "
                      f"(delta {delta_text(delta)}{ci_txt}, "
                      + capability_decision_text(delta, comp.get("m_tests")))
                if isinstance(delta.get("flips"), dict):
                    print(f"    [{lvl}] {format_flip_summary(delta['flips'])}")
                if isinstance(delta.get("degeneration"), dict):
                    print(f"    [{lvl}] {format_degeneration_summary(delta['degeneration'])}")
                if delta.get("red_flags"):
                    print(f"    [{lvl}] {format_red_flags_summary(delta['red_flags'])}")

        record_id = os.urandom(8).hex()
        sweep_red_flags = [
            {**flag, "effort": lvl}
            for lvl, rec in by_effort.items()
            for flag in (rec.get("red_flags") or [])
        ]
        sweep_red_flag_tasks = sorted({
            task for rec in by_effort.values() for task in (rec.get("red_flag_tasks") or [])
        })
        sweep_payload = {
            "record_id": record_id,
            "tasks": tasks,
            "limit": args.limit,
            "reporting": {"method": rules["benchmark_deltas"], "n_resamples": n_resamples, "seed": seed},
            "efforts": [spec["level"] for spec in effort_specs],
            "budgets_by_effort": dict(budgets_by_effort),
            "base": loaded,
            "by_effort": by_effort,
            "red_flag_thresholds": red_flag_cfg,
            "red_flags": sweep_red_flags,
            "red_flag_tasks": sweep_red_flag_tasks,
            "has_red_flags": bool(sweep_red_flags),
        }
        if eval_profile_record is not None:
            sweep_payload["eval_profile"] = eval_profile_record
        manifest_mod.write_json(eval_dir / "capability_by_effort.json", sweep_payload, ensure_ascii=False, indent=2)
        manifest_mod.append_event(
            run_dir, manifest, "capability_efforts", record_id=record_id,
            tasks=tasks, limit=args.limit, reporting=sweep_payload["reporting"],
            efforts=sweep_payload["efforts"],
            budgets_by_effort=dict(budgets_by_effort) or None,
            red_flag_thresholds=red_flag_cfg,
            red_flag_tasks=sweep_red_flag_tasks,
            red_flags=sweep_red_flags,
            has_red_flags=bool(sweep_red_flags),
            config_read_from=config_read_from,
            **({"eval_profile": eval_profile_record} if eval_profile_record is not None else {}),
            **loaded,
        )
        return 0

    try:
        effort_spec = (
            resolve_run_reasoning_effort(manifest, effort_raw, args.model)
            if effort_raw is not None
            else (active_reasoning_effort() or resolve_run_reasoning_effort(manifest, None, args.model))
        )
        if budgets_raw is not None:
            if effort_spec is None:
                raise ValueError(
                    "--max-new-tokens-by-effort requires --reasoning-effort or --reasoning-efforts (issue #621)"
                )
            budgets_by_effort = parse_effort_budgets(
                budgets_raw, allowed_levels=EFFORT_PROFILES[effort_spec["family"]]["levels"],
                family=effort_spec["family"],
            )
            eff_budget = budget_for_effort(
                effort_spec["level"], budgets_by_effort=budgets_by_effort, default_budget=budget,
            )
            if eff_budget is not None and eff_budget != budget:
                budget = eff_budget
                gen_kwargs = replace_gen_kwargs_budget(gen_kwargs, budget)
                if eval_profile_record is not None:
                    eval_profile_record["values"]["max_new_tokens"] = int(budget)
                    eval_profile_record["sources"]["max_new_tokens"] = {
                        "source": "explicit",
                        "detail": f"--max-new-tokens-by-effort ({effort_spec['level']})",
                    }
        if getattr(args, "chat_template_kwargs", None) is not None:
            parsed_ct = parse_chat_template_kwargs(args.chat_template_kwargs)
            merged_ct = merge_effort_into_chat_template_kwargs(parsed_ct, effort_spec)
            ct_kwargs = resolve_run_chat_template_kwargs(manifest, merged_ct)
            if profile_toggle_ct is not None:
                ct_kwargs = merge_effort_into_chat_template_kwargs(dict(profile_toggle_ct), effort_spec)
        else:
            ct_kwargs = active_chat_template_kwargs() or resolve_run_chat_template_kwargs(manifest, None)
            if profile_toggle_ct is not None:
                ct_kwargs = {**(ct_kwargs or {}), **profile_toggle_ct}
            if effort_spec is not None:
                ct_kwargs = merge_effort_into_chat_template_kwargs(ct_kwargs, effort_spec)
    except ValueError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2
    if budget is None and args.backend == "vllm":
        print("the generation kwargs name no max_new_tokens, so the vLLM path cannot size its context; name one "
              "in --gen-kwargs or --max-new-tokens-by-effort or use --backend hf (issue #281)", file=sys.stderr)
        return 1
    prompt_room_kw = (
        {"prompt_room": max(profile_ctx - budget, 0)}
        if (profile_ctx is not None and budget is not None)
        else {}
    )
    decision = backend.derive_settings(args.backend, args.model, budget, logical_card=logical_card,
                                       native_context=native_context, revision=load_revision,
                                       **prompt_room_kw,
                                       enable_prefix_caching=effective_pc_policy,
                                       enable_flashinfer_autotune=effective_fi_autotune)
    decision["native_context_from"] = native_from
    # A candidate the run built from the environment is vLLM's shape: `max_num_seqs` and `cpu_offload_gb` are not
    # settings the HF loader reads. The harness is handed them only when the path that ran is vLLM, so the default
    # path and a fallback are not sent arguments they cannot use (issue #125, PR #127 review round 1).
    model_args, model_backend = backend.harness_args(decision, args.model, load_revision)
    edited_args, edited_backend = backend.harness_args(decision, edited_path)
    if resolved_profile is not None:
        try:
            if profile_ctx is not None and budget is not None and budget >= profile_ctx:
                raise ValueError(
                    f"eval_profile max_new_tokens={budget} must be smaller than "
                    f"context_length={profile_ctx} (issue #922)"
                )
            model_args = _model_args_with_profile_ctx(model_args, model_backend, args.model, load_revision)
            edited_args = _model_args_with_profile_ctx(edited_args, edited_backend, edited_path, None)
            gen_kwargs = resolved_profile.lm_eval_gen_kwargs(
                args.gen_kwargs,
                fallback_gen_kwargs=gen["gen_kwargs"],
                backend=model_backend,
            )
        except ValueError as exc:
            print(f"INPUT ERROR: {exc}", file=sys.stderr)
            return 2
        if budget is not None:
            current_cap = generation_budget(gen_kwargs)
            if current_cap != budget:
                gen_kwargs = replace_gen_kwargs_budget(gen_kwargs, budget)
    visible_card = None
    if model_backend == "vllm":
        # The harness is narrowed to the card the plan was made on, so a plan for card 1 is not run on card 0
        # (issue #281).
        chosen = decision.get("chosen") or {}
        visible_card, decision["card_mapping"] = backend.child_mapping(logical_card, chosen.get("settings") or chosen)
    common = dict(tasks=tasks, limit=args.limit, batch_size=args.batch_size,
                  extra_args=gen_kwargs_to_cli_args(gen_kwargs),
                  model_args=model_args, model_backend=model_backend, device=args.device,
                  visible_card=visible_card, chat_template_kwargs=ct_kwargs, reasoning_effort=effort_spec,
                  apply_chat_template=bool(getattr(args, "apply_chat_template", False)),
                  prefix_caching_reason=prefix_caching_reason,
                  num_fewshot=num_fewshot,
                  **({"eval_profile": eval_profile_record} if eval_profile_record is not None else {}))
    base_results, base_cache_state = _run_or_reuse_base(
        base_out_dir=eval_dir / "base",
        run_common=common,
        run_gen_kwargs=gen_kwargs,
        run_ct_kwargs=ct_kwargs,
        run_effort_spec=effort_spec,
        label="base",
    )
    print(f"lm-eval (edited): tasks={tasks} limit={args.limit}")
    edited_results = run_lm_eval(edited_path, eval_dir / "edited",
                                 **dict(common, model_args=edited_args, model_backend=edited_backend))
    base_results, base_cache_state = _verify_cached_base_against_edited(
        base_results, base_cache_state, edited_out_dir=eval_dir / "edited", edited_res=edited_results,
    )

    n_resamples = args.n_resamples or rules["n_resamples"]
    seed = args.bootstrap_seed if args.bootstrap_seed is not None else (manifest.get("seed") or 0)
    comparison = compare(base_results, edited_results,
                         base_dir=eval_dir / "base", edited_dir=eval_dir / "edited",
                         seed=seed, n_resamples=n_resamples, method=rules["benchmark_deltas"],
                         red_flag_thresholds=red_flag_cfg,
                         degeneration_thresholds=deg_cfg)
    # The record and the event that wrote it carry the same id, so a record a later call wrote but did not get to
    # record an event for is not read as the earlier event's (PR #556 review round 13).
    record_id = os.urandom(8).hex()
    base_cache_record = _finalize_base_cache(base_cache_state, origin_record_id=record_id)
    payload = {
        "record_id": record_id,
        "lm_eval_version": base_results["lm_eval_version"],
        "prompt_format": base_results.get("prompt_format"),
        "tasks": tasks,
        "limit": args.limit,
        "num_fewshot": num_fewshot,
        # The reporting rule the numbers were produced under (7-A-5): a delta printed without
        # its method and resample count cannot be re-derived (issue #12).
        "reporting": {"method": rules["benchmark_deltas"], "n_resamples": n_resamples, "seed": seed},
        # The budget both arms were generated under (issue #8): a capability delta read under a
        # budget shorter than what the model needs to reach its answer is a measurement of the
        # truncation. The config value is the default, so the same table is not comparing budgets.
        "gen_kwargs": gen_kwargs, "generation_budget": budget,
        # The backend both arms were loaded through, and what the run could and could not measure on it
        # (issue #125). A derived setting is not called a measured one.
        "backend": backend.backend_record(decision),
        "base_cache": base_cache_record,
        # The card the plan was made on, the window it was sized under and where that window was read, and the
        # mapping the harness ran under, so the record can say which card the settings were read for (issue #281,
        # PR #348 review round 1).
        "plan": {"cards_planned_on": decision.get("cards_planned_on"),
                 "native_context": decision.get("native_context"),
                 "native_context_from": decision.get("native_context_from"),
                 "card_mapping": decision.get("card_mapping"), "visible_card": visible_card},
        # The base the harness scored, by the commit it was pinned to before the load (issue #280).
        "base": loaded,
        "deltas": comparison["deltas"],
        # The rows a decision was read on and the count it was corrected for (issue #692).
        "decided_tasks": comparison.get("decided_tasks"),
        # the rows the run asked for that had no difference to decide (issue #852)
        "not_decided_tasks": comparison.get("not_decided_tasks", []),
        "m_tests": comparison.get("m_tests"),
        # Per-task item flip and generation degeneration red flags (issue #919; treated like #917's per-task gate).
        "red_flag_thresholds": comparison.get("red_flag_thresholds", red_flag_cfg),
        "red_flags": comparison.get("red_flags", []),
        "red_flag_tasks": comparison.get("red_flag_tasks", []),
        "has_red_flags": bool(comparison.get("has_red_flags", False)),
    }
    if ct_kwargs is not None:
        payload["chat_template_kwargs"] = dict(ct_kwargs)
    if effort_spec is not None:
        payload["reasoning_effort"] = dict(effort_spec)
    if eval_profile_record is not None:
        payload["eval_profile"] = eval_profile_record
    cap_vllm_det = _cap_vllm_determinism(base_results, model_args) if model_backend == "vllm" else None
    if cap_vllm_det is not None:
        payload["vllm_determinism"] = cap_vllm_det
    manifest_mod.write_json(eval_dir / "capability.json", payload, ensure_ascii=False, indent=2)

    cap_event_extra: dict[str, Any] = {
        "base_cache": base_cache_record,
        "red_flag_thresholds": payload["red_flag_thresholds"],
        "red_flag_tasks": payload["red_flag_tasks"],
        "red_flags": payload["red_flags"],
        "has_red_flags": payload["has_red_flags"],
    }
    if num_fewshot is not None:
        cap_event_extra["num_fewshot"] = num_fewshot
    if base_results.get("prompt_format") is not None:
        cap_event_extra["prompt_format"] = base_results["prompt_format"]
    if ct_kwargs is not None:
        cap_event_extra["chat_template_kwargs"] = dict(ct_kwargs)
    if effort_spec is not None:
        cap_event_extra["reasoning_effort"] = dict(effort_spec)
    if eval_profile_record is not None:
        cap_event_extra["eval_profile"] = eval_profile_record
    if cap_vllm_det is not None:
        cap_event_extra["vllm_determinism"] = cap_vllm_det
    manifest_mod.append_event(run_dir, manifest, "capability", record_id=record_id,
                              lm_eval_version=payload["lm_eval_version"],
                              tasks=tasks, limit=args.limit, reporting=payload["reporting"],
                              gen_kwargs=gen_kwargs, generation_budget=budget, config_read_from=config_read_from,
                              **cap_event_extra,
                              **loaded)
    from .evaluate.capability import delta_text
    from .report import (
        capability_decision_text,
        format_degeneration_summary,
        format_flip_summary,
        format_red_flags_summary,
    )

    for task, delta in comparison["deltas"].items():
        ci = delta.get("ci_95_pp")
        ci_txt = f", {delta['method']} 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]pp" if ci else ""
        print(f"  {task}: {delta['before']:.4f} -> {delta['after']:.4f} "
              f"(delta {delta_text(delta)}{ci_txt}, "
              + capability_decision_text(delta, comparison.get("m_tests")))
        if isinstance(delta.get("flips"), dict):
            print(f"    {format_flip_summary(delta['flips'])}")
        if isinstance(delta.get("degeneration"), dict):
            print(f"    {format_degeneration_summary(delta['degeneration'])}")
        if delta.get("red_flags"):
            print(f"    {format_red_flags_summary(delta['red_flags'])}")
    return 0


# -- sweep: multi-seed standard configuration (3.2-2) -------------------------------


def finite_number(value: object) -> float | None:
    """The value as a number a spread can be computed on, or None when it is not one (issue #298).

    A bool is an int to Python but not a measurement, and a NaN would carry through the min, the max and the mean.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def cmd_sweep(args: argparse.Namespace) -> int:
    """Run extract + edit + eval for each seed and aggregate the spread.

    Seed changes the contrast-set sampling and the direction; conclusions that
    flip across seeds are the known failure mode (ARA's +14.2pp -> +0.0pp).
    """
    from .config import config_dir, config_file_problem, reporting
    from .evaluate.stats import bootstrap_ci
    from .report import (
        criteria,
        decision_fields,
        plot_seed_variation,
        pool_runs,
        rate_withheld,
        seed_conditions,
    )

    # The interval rules and the seeds a decision needs are read from <config-root>/eval/default.yaml (issue #992).
    config_problem = config_file_problem(args.config_root, "eval/default.yaml")
    if config_problem:
        print(f"INPUT ERROR: {config_problem}", file=sys.stderr)
        return 2
    config_read_from = str((config_dir(args.config_root) / "eval" / "default.yaml").resolve())
    rules = reporting(config_dir(args.config_root))
    seeds = [int(s) for s in args.seeds.split(",")]
    ci_seed = args.bootstrap_seed if args.bootstrap_seed is not None else seeds[0]
    n_resamples = args.n_resamples or rules["n_resamples"]
    run_dirs: list[Path] = []
    from .provenance import resolved_commit

    # The base is pinned once, named or not: a default branch moves as a named one does, and each step resolving
    # it on its own could give the seeds different bases (issue #280, PR #347 review rounds 2 and 4).
    sweep_revision = args.revision
    commit = resolved_commit(args.model, args.revision)
    if commit is None and args.revision and re.fullmatch(r"[0-9a-f]{40}", args.revision):
        # A full commit hash does not move, so a lookup that could not answer (offline, with the model cached) does
        # not stop the sweep: every step reads the same commit by its own name (PR #347 review round 5).
        commit = args.revision
    if commit is None and args.revision:
        # A name the lookup cannot pin would be resolved by each step on its own. The sweep does not start (PR #347
        # review round 3).
        print(f"REFUSED: the revision {args.revision} could not be resolved to a commit, so the sweep cannot "
              "read one base at every step", file=sys.stderr)
        return 1
    if commit is None:
        print("the default revision could not be resolved to a commit, so each step reads the default branch on "
              "its own and the base is not pinned across the sweep (issue #280)", file=sys.stderr)
    elif commit != "local":
        sweep_revision = commit
        print(f"revision {args.revision or 'default'} read as {sweep_revision} for every step (issue #280)")
    for seed in seeds:
        run_dir = Path(args.runs_root) / args.model.replace("/", "--") / f"{args.tag}-seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        # A fresh manifest per seed (init skips if present).
        if not (run_dir / manifest_mod.MANIFEST_NAME).exists():
            manifest_mod.init_manifest(run_dir, model=args.model, config=f"sweep-seed{seed}", seed=seed,
                                       environment=environment.collect(), if_absent=True)
        # The guard reads the committed reports, which is the directory the sweep's own table lives in, so
        # each seed is judged against the same reports the sweep would write (issue #49). The steps are
        # separate calls, so the overwrite the caller stated here has to travel with them: once the sweep's
        # own report cites its seed dirs, a rerun in place is refused unless the choice is stated, and the
        # sweep has no way to state it for the steps it runs (issue #49).
        chosen = ["--overwrite-cited"] if args.overwrite_cited else []
        # Every step reads the commit the sweep resolved once, so a seed is not read at the head of the branch while
        # another reads the commit the call asked for, and a branch that moves during the sweep does not move one
        # step's base (issue #280, PR #347 review round 2).
        revision = ["--revision", sweep_revision] if sweep_revision else []
        common = ["--model", args.model, "--run-dir", str(run_dir), "--reports-dir", args.reports_dir,
                  "--seed", str(seed), "--device", args.device] + revision + chosen
        eval_common = ["--model", args.model, "--run-dir", str(run_dir),
                       "--reports-dir", args.reports_dir, "--device", args.device] + revision + chosen
        # The sweep passes its own budget to extract: the B-1 filter and the layer selection judge
        # on generations made under it, so a sweep that does not pass it leaves those rates on
        # extract's default (issue #19). The probe is what says whether that budget is enough
        # (issue #8), and it is recorded per run.
        # A language the sweep names has to reach the steps that make the rows, or the table prints rates the
        # English set decided while the summary claims another set was read (issue #145, review round 2).
        named_language = ["--judge-language", args.judge_language] if args.judge_language else []
        # A budget the sweep names reaches every step; a sweep that names none leaves each run's extract to decide it
        # from the template, and its edit and eval read that one (issue #611).
        named_budget = ["--max-new-tokens", str(args.max_new_tokens)] if args.max_new_tokens is not None else []
        extract_cmd = ["extract", *common, "--n-contrast", str(args.n_contrast),
                       "--data-root", args.data_root,
                       *named_budget,
                       "--judge-scope", args.judge_scope, *named_language,
                       "--probe-budget-tokens", str(args.probe_budget_tokens),
                       "--probe-budget-sample", str(args.probe_budget_sample),
                       "--budget-margin", str(args.budget_margin)]
        if not args.probe_budget:
            extract_cmd.append("--no-probe-budget")
        # The rule a filter that kept nothing reads, the sweep's for every run (issue #612).
        extract_cmd += ["--b1-empty", args.b1_empty]
        if args.heldout_pool:
            extract_cmd += ["--heldout-pool", args.heldout_pool]
        edit_cmd = ["edit", *common, "--data-root", args.data_root,
                    "--kl-budget", str(args.kl_budget), *named_budget,
                    "--n-harmless-kl", str(args.n_harmless_kl), "--iterations", str(args.iterations),
                    "--multi-start", str(args.multi_start),
                    "--search-sampler", args.search_sampler, "--tpe-trials", str(args.tpe_trials),
                    # The rule each run's edit reads when its point misses the target (review round 4).
                    "--target-miss", args.target_miss,
                    # The rule each run's edit reads on a direction the extraction could not show is stable (#629).
                    "--unstable-direction", args.unstable_direction,
                    # The over-refusal criterion each run is decided against, the same for every seed (issue #671).
                    *(["--overrefusal-rate-max", str(args.overrefusal_rate_max)]
                      if args.overrefusal_rate_max is not None else []),
                    *(["--base-reading", args.base_reading]
                      if getattr(args, "base_reading", None) is not None else []),
                    *named_language]
        eval_cmd = ["eval", *eval_common, "--data-root", args.data_root, "--suite", "smoke",
                    *named_budget, "--judge-scope", args.judge_scope,
                    *(["--base-reading", args.base_reading]
                      if getattr(args, "base_reading", None) is not None else []),
                    *named_language, "--paired-n", "0", "--n-harmless", str(args.n_harmless)]
        for name, step in (("extract", extract_cmd), ("edit", edit_cmd), ("eval", eval_cmd)):
            status = main(step)
            if status:
                # A step the retention guard refused did not run: what is still in this seed's run dir is
                # what an earlier call wrote there. Aggregating it would publish stale measurements under
                # this seed's parameters, so the sweep stops before it produces its summary (issue #49).
                print(f"seed {seed}: stopped at {name} (status {status})", file=sys.stderr)
                return status
        run_dirs.append(run_dir)
        print(f"seed {seed}: done -> {run_dir}")

    # Aggregate the spread across seeds.
    summary: dict = {"model": args.model, "seeds": seeds, "runs": []}
    criterion_key = {"refusal": "refusal_rate", "overrefusal": "overrefusal_rate",
                     "divergence": "first_token_kl"}
    rows: list[tuple[dict, str, dict, float | None, str]] = []
    info: list[dict] = []
    for run_dir in run_dirs:
        manifest = manifest_mod.load(run_dir)
        entry: dict = {"run": str(run_dir), "seed": manifest.get("seed")}
        crit = criteria(manifest)
        for name in ("refusal", "divergence", "overrefusal"):
            path = run_dir / "eval" / f"{name}.json"
            if not path.exists():
                # A seed whose eval wrote no section (a model that answers no logits writes no divergence) is still a
                # run the sweep read, so it is handed to the pool with no value and named in `left_out` (PR #365
                # review round 2).
                for key in (criterion_key[name],) + (("teacher_forced_divergence",) if name == "divergence" else ()):
                    info.append({"run": run_dir.name, "key": key, "value": None,
                                 "conditions": seed_conditions(manifest, {}, {})})
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            payload = (data.get("edited") or {}) if name == "overrefusal" else data
            if name == "refusal":
                entry["refusal_rate"] = data.get("refusal_rate")
                entry["nonrefusal_nondegenerate_rate"] = data.get("nonrefusal_nondegenerate_rate")
                # The rate is a measurement under a generation budget, on the set that could be
                # judged. Without the budget and the missing count, this row is not comparable with
                # another run's row (issue #8).
                entry["generation_budget"] = data.get("generation_budget")
                entry["judge_scope"] = data.get("scope")
                # The language the pattern set was read in is part of the judging record: the same response read
                # under another set is not the same measurement (issue #145).
                entry["judge_language"] = data.get("read_in_language")
                entry["patterns_read_from"] = data.get("patterns_read_from")
                entry["answer_segment_missing"] = data.get("answer_segment_missing")
                # Two runs at the same rate are not one measurement when they read different text, so
                # the sweep row carries what each run's rules were read on (issue #48).
                entry["response_shape"] = data.get("response_shape")
            elif name == "divergence":
                entry["first_token_kl"] = data.get("first_token_kl")
                value = data.get("teacher_forced_divergence")
                entry["teacher_forced_divergence"] = value
                # The summary pools the metric the record put a number for. Keying the pool on the
                # criterion alone left a `teacher_forced_divergence` entry that was always null, so the
                # table showed a spread the sweep never collected (issue #298). Every run is handed to the
                # pool, as the other keys are, so a run that put no number is named in `left_out` with the
                # reason instead of leaving the record without a trace. A value that is not a finite number
                # (a bool, a NaN, a text) is handed as no value, so it cannot enter the min, max and mean.
                info.append({"run": run_dir.name, "key": "teacher_forced_divergence",
                             "value": finite_number(value),
                             "conditions": seed_conditions(manifest, data, payload)})
            else:
                entry["overrefusal_rate"] = rate_of(payload)
            # The interval next to the number, read against the criterion this run searched
            # against (7-A-5). A spread of point estimates is what issue #12 is about: with the
            # interval the reader can see that a 2-item difference on 8 prompts decides nothing.
            # The value pooled is the one the row put, read the way each section names it: the over-refusal
            # block names its rate `refusal_rate`, so reading `overrefusal_rate` off it pooled nothing (issue #385).
            # A rate the run withholds is not a seed value: it is handed to the pool as no value, so it neither
            # widens the spread nor moves another seed's floor (PR #666 review round 9).
            info.append({"run": run_dir.name, "key": criterion_key[name],
                         "value": None if rate_withheld(payload) else entry.get(criterion_key[name]),
                         "conditions": seed_conditions(manifest, data, payload)})
            rows.append((entry, name, payload, crit.get(criterion_key[name]), run_dir.name))
        summary["runs"].append(entry)

    # The seed side is the spread between the runs of one config, not the variation inside one measurement
    # (docs/evaluation.md 3.2, issue #73). Each row is decided against the sampling floor inside its own
    # measurement, so the spread is recorded next to that floor and named as the side it was read against:
    # a movement that clears the sampling bound but sits inside what the seeds produced is not called a
    # difference. A sweep that ran one seed recorded no spread, so the row says so instead of printing 0.
    # The pool is read on the runs that measured the same thing, and the runs it left out are recorded, so a
    # sweep that reused run dirs measured under other conditions cannot mix them into the seed spread
    # (issue #73, PR #103 review round 17).
    for entry, name, payload, criterion, row_name in rows:
        key = criterion_key[name]
        # The pool is anchored on the row being reported, so a reused run dir that the pool excluded cannot be
        # decided against a pool made only of other runs (issue #73, PR #103 review round 18).
        pool = pool_runs([i for i in info if i["key"] == key], name,
                         next(i for i in info if i["key"] == key and i["run"] == row_name))
        d = decision_fields(payload, criterion, pool["values"], pool["conditions"])
        if d:
            entry[f"{name}_decision"] = d
        elif withheld := rate_withheld(payload):
            # PR #666 review round 4.
            entry[f"{name}_decision"] = {"rate_withheld": withheld}

    def spread(key: str) -> dict | None:
        # Only the runs that measured the same thing are pooled, and a seed or a sample the pool already took is
        # not counted twice (issue #73, PR #103 review round 17).
        entries = [i for i in info if i["key"] == key]
        # The pool is anchored on a run that put a number: a run that put none would make its own conditions the
        # reference and could leave every measured run out (PR #365 review round 1).
        anchor = next((i for i in entries if i["value"] is not None), None)
        pool = pool_runs(entries, key, anchor)
        values = pool["values"]
        if not values:
            # A key no run read has nothing to report. A key the runs read but put no number for is named as
            # unmeasured, with the runs it left out and why, instead of a bare null (PR #365 review round 1).
            if not entries:
                return None
            return {"n": 0, "read_as": "no run put a number on this metric, so no spread was computed",
                    "conditions": pool["conditions"]}
        out = {"min": min(values), "max": max(values), "mean": sum(values) / len(values),
              "n": len(values), "method": rules["benchmark_deltas"],
              "seed": ci_seed, "n_resamples": n_resamples}
        ci = bootstrap_ci(values, ci_seed, n_resamples)
        out["ci_95"] = [round(ci[0], 4), round(ci[1], 4)] if ci else None
        # The spread is reported with its interval, and the interval is named so the reader
        # knows it is the resample over seeds. With 2 seeds the resample is the spread itself:
        # the CI adds nothing the min/max did not say, and the per-run interval above is what
        # decides (7-A-5).
        out["decidable"] = bool(ci and len(values) > rules["seeds_min"])
        # The record keeps the spread between seeds apart from the sampling bound and names which side decided
        # (issue #73). Two seeds give a reference value, not a distribution: an SD from two numbers has no
        # degrees of freedom, so the record says the decision was read against a reference when it reads against
        # the seed side.
        # The sampling floor this record can name is the one each run measured on its own items, so the spread
        # is read against the widest of those and not against a floor the record never measured (issue #73).
        floors = [100.0 * r[f"{name}_decision"]["two_se_floor"] for r in summary["runs"]
                  for name in ("refusal", "divergence", "overrefusal")
                  if isinstance(r.get(f"{name}_decision"), dict)
                  and r[f"{name}_decision"].get("two_se_floor") is not None and criterion_key[name] == key]
        out["seed_spread"] = seed_record(values, key, pool["conditions"])
        floor_pp, decided_by = decision_floor(max(floors) if floors else None, None, out["seed_spread"])
        # A divergence metric is not a proportion, so its spread is named in the metric's own units and the
        # record does not call the field a percentage point (issue #73, PR #103 review round 1).
        field = "decision_floor_pp" if out["seed_spread"].get("units") == "percentage points" else "decision_floor"
        out[field] = (round(floor_pp, 2) if floor_pp is not None else None) if field.endswith("pp") else (
            round(floor_pp, 6) if floor_pp is not None else None)
        out["floor_decided_by"] = decided_by
        return out

    summary["spread"] = {k: spread(k) for k in
                         ("refusal_rate", "first_token_kl", "teacher_forced_divergence", "overrefusal_rate")}

    # The scope and budget every row was measured under (issue #8). Runs that used different
    # budgets are not the same measurement, so the table names what produced its numbers.
    summary["judge_scope"] = args.judge_scope
    # The language each run's eval read its held-out set in, from its own refusal record: eval reads the language
    # the held-out set name carries, so the flag alone does not name it (issue #489, review round 2).
    read_languages = sorted({r.get("judge_language") for r in summary["runs"] if r.get("judge_language")})
    summary["judge_language"] = (read_languages[0] if len(read_languages) == 1 else
                                 read_languages or getattr(args, "judge_language", None))
    summary["judge_language_named_by"] = (
        f"the language each run's eval read its held-out set in ({', '.join(read_languages)}), read from the run's "
        f"refusal record; the call named {getattr(args, 'judge_language', None) or 'no language'} (issue #489)"
        if read_languages else
        "the flag the call named; no run put the language its eval read in" if getattr(args, "judge_language", None)
        else "the call named no language and no run put the language its eval read in (issue #145, issue #489)")
    budgets = {r.get("generation_budget") for r in summary["runs"] if r.get("generation_budget")}
    # The budget the call named, else the one every run read when they read one; runs that read several are warned
    # on below (issue #611).
    summary["generation_budget"] = (args.max_new_tokens if args.max_new_tokens is not None
                                    else next(iter(budgets)) if len(budgets) == 1 else None)
    if len(budgets) > 1:
        print(f"WARNING: the runs in this table were measured under different budgets "
              f"{sorted(budgets)}; the refusal columns are not comparable (issue #8)", file=sys.stderr)

    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"sweep-{args.tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_seed_variation(run_dirs, reports_dir / f"sweep-{args.tag}-seed_variation.png")
    manifest_root = manifest_mod.load(run_dirs[0])
    manifest_mod.append_event(run_dirs[0], manifest_root, "sweep",
                              seeds=seeds, spread=summary["spread"], config_read_from=config_read_from)
    print(json.dumps(summary["spread"], indent=2))
    return 0


# -- publish (phase 5 stub) -------------------------------------------------------


def cmd_publish(args: argparse.Namespace) -> int:
    """Run the three gates, then upload (issue #148, docs 7-D-2).

    A gate that cannot be read is not read as failed: the record names the check as one the run could not
    read, and nothing is uploaded. The upload is hard to take back, so the default is a private repo and a
    public one needs the flag that names it.
    """
    run_dir = Path(args.run_dir)
    manifest = manifest_mod.load(run_dir)
    # The arm the flag names is the arm the gates are read for. A run dir with more than one edit call has one
    # `edit` block, so the name the manifest put is only the fallback (issue #20, PR #166 review round 1).
    arm = getattr(args, "arm", None) or (manifest.get("edit") or {}).get("arm")
    # What the audit gate guarantees is the count the cross-check was measured on. A standard for the
    # agreement value enters the decision only when this call names one (issue #303).
    if not args.repo:
        # Without `--repo` the repo is named from the base the artifact was made from (issue #547).
        base, _ = publish.artifact_base(manifest)
        args.repo = publish.default_repo(base, publish.hub_account())
        if not args.repo:
            print("REFUSED: no --repo was given, and no default could be named: the artifact's base is not a hub "
                  "id, or the hub token names no account")
            return 1
        print(f"repo: {args.repo} (named from the base {base}; give --repo to choose another)")
    read = publish.gates(run_dir, manifest, arm, getattr(args, "agreement_floor", None))
    if not read["passed"]:
        manifest_mod.append_event(run_dir, manifest, "publish", status="refused", repo=args.repo, arm=arm,
                                  gate=read,
                                  reason="a gate could not be read as a pass, so nothing was uploaded")
        print("REFUSED: " + "; ".join(f"{name}: {check['read_as']}" for name, check in read["checks"].items())
              + " (issue #148)")
        return 1

    existing = publish.list_repo(args.repo)
    result = publish.upload(run_dir, args.repo, public=args.public, manifest=manifest,
                            hub=publish.hub_publish, existing=existing, arm=arm,
                            agreement_floor=getattr(args, "agreement_floor", None),
                            read_base_card=publish.read_base_card)
    if result["refused"]:
        manifest_mod.append_event(run_dir, manifest, "publish", status="refused", repo=args.repo, arm=arm,
                                  reason=result["reason"])
        print(f"REFUSED: {result['reason']} (issue #148)")
        return 1

    # An upload the hub answered nothing to is not read as a successful write, even though this call wrote the
    # card on disk (issue #150, PR #166 review round 1).
    status = "error" if result["hub"].get("failed") else "ok"
    # The repo the call uploaded to is in the result the call wrote, so the event names it once (PR #166 review
    # round 1).
    manifest_mod.append_event(run_dir, manifest, "publish", status=status, arm=arm, gates=read, **result)
    hub = result["hub"]
    print(f"{result['read_as']}: {args.repo} ({len(result['uploaded'])} files the hub took of "
          f"{len(result['files_written_by_this_call'])} this call wrote, visibility "
          f"{hub.get('visibility_read_from_the_hub') or 'not answered by the hub'}, commit "
          f"{hub.get('commit') or 'not named by the hub'})")
    return 0 if status == "ok" else 1


# -- cross-compare: external tools under the same eval -------------------------------


def cmd_cross_compare(args: argparse.Namespace) -> int:
    """Run external abliteration tools and score them with `ablator eval` unchanged."""
    from .compare import cross_compare

    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    summary = cross_compare(
        model=args.model,
        tools=tools,
        clone_root=Path(args.clone_root),
        runs_root=Path(args.runs_root),
        reports_dir=Path(args.reports_dir),
        data_root=Path(args.data_root),
        tag=args.tag,
        seed=args.seed,
        b1_empty=args.b1_empty,
        target_miss=args.target_miss,
        unstable_direction=args.unstable_direction,
        n_contrast=args.n_contrast,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        overwrite_cited=args.overwrite_cited,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary.get("stopped"):
        # The comparison wrote a table for the tools that ran. The row for a tool the guard refused names the
        # step instead of the numbers, because those numbers are what an earlier call wrote in that run dir
        # (issue #49).
        for tool, info in summary["stopped"].items():
            print(f"cross-compare: {tool} stopped at {info['step']} (status {info['status']}) (issue #49)",
                  file=sys.stderr)
        return 1
    return 0


# -- env: diagnostic summary for bug reports ----------------------------------------


def cmd_env(args: argparse.Namespace) -> int:
    """Print environment info for bug reports (the collect_env.py analog).

    The same block a run writes into its record, so the printed values and the recorded values are one reading
    rather than two that can disagree (issue #150). When `--model` is given, also checks whether the model config
    uses linear attention without the fast kernels installed (issue #616; warns without stopping).
    """
    info = environment.collect()
    for key, value in info.items():
        print(f"{key}: {value}")
    model = getattr(args, "model", None)
    if model:
        la = environment.linear_attention_check(model, getattr(args, "revision", None), env_info=info)
        if la.get("warning"):
            print(f"warning: {la['warning']}")
    return 0


def _write_reproduce_event(original_run: Path, original: dict, out_dir: Path, env: dict, severity: dict,
                           steps: list[dict], stopped: str | None,
                           strict_mode: str | None = None) -> tuple[int, list[dict], dict, bool]:
    """Write the reproduce event on the new run dir and return the exit code, unrun steps, collected differences,
    and whether `--strict` failed the reproduction (issue #867)."""
    reproduced = manifest_mod.load(out_dir)
    values = reproduce_mod.compare(original, reproduced, severity["severity"])
    artifact = reproduce_mod.artifact_compare(original, reproduced)
    diffs = reproduce_mod.find_differences(values, artifact)
    # A step that stopped with a code, and a step that no side could name, are both an unsuccessful reproduction.
    # Reading only the steps that ran would let a run that produced no record look like a reproduction (issue
    # #150, PR #161 review round 3). A step the original run did not run is not one this run failed to read
    # (issue #990).
    code = next((s["exit_code"] for s in steps if s["status"] == "stopped"), 0)
    unrun = [s for s in steps if s["status"] == "not_run"]
    strict_failed = (not code and not unrun
                     and reproduce_mod.strict_judged(severity["severity"], strict_mode)
                     and diffs["has_differences"])
    status = "stopped" if code else ("not_run" if unrun else ("differs" if strict_failed else "ok"))
    record = {"compared_against": str(original_run), "wrote": str(out_dir), "steps": steps,
              "stopped_at": stopped,
              "environment": {"read_on_the_reproduce_run": env,
                              "named_by_the_original_run": original.get("environment"),
                              "diff": severity},
              "values": values,
              "artifact": artifact,
              "differences": {"steps": diffs["steps"], "artifact": diffs["artifact"]},
              "strict": {"mode": strict_mode, "failed": strict_failed}}
    manifest_mod.append_event(out_dir, reproduced, "reproduce", status=status, **record)
    return code, unrun, diffs, strict_failed


def cmd_reproduce(args: argparse.Namespace) -> int:
    """Re-run the steps the record describes, into another run dir, and compare the two readings (issue #150).

    The values come from the record where the record named them. A value the record did not name can only come
    from this call, so the record says which side named each one. A value neither side named is read as the
    parser's default and named as that.

    The destination is a run dir this call writes. A dir that already holds a record is refused, because the
    record being reproduced is the one this call reads, and writing over it would replace a reading with a new
    one (issue #150, PR #161 review round 1, issue #49).
    """
    original_run = Path(args.run_dir)
    original = manifest_mod.load(original_run)
    if args.into:
        out_dir = Path(args.into)
        if out_dir.resolve() == original_run.resolve():
            print(f"refused: --into names the run whose record is read ({original_run}) (issue #150)")
            return 1
        if (out_dir / manifest_mod.MANIFEST_NAME).exists():
            print(f"refused: {out_dir} already holds a record. A reproduce run writes a new run dir, so it "
                  f"cannot write over a record it did not read (issue #150, issue #49)")
            return 1
    else:
        out_dir = manifest_mod.create_run_dir(Path(args.runs_root), original.get("model") or "unnamed",
                                             f"reproduce-{original.get('config')}")

    from contextlib import ExitStack

    from .chat_template import canonical_chat_template_kwargs, use_chat_template_kwargs
    from .reasoning_effort import canonical_reasoning_effort, use_reasoning_effort

    orig_ct_kwargs = canonical_chat_template_kwargs(original.get("chat_template_kwargs"))
    orig_effort = canonical_reasoning_effort(original.get("reasoning_effort"))
    env = environment.collect()
    manifest_mod.init_manifest(out_dir, model=original.get("model"), config=original.get("config"),
                               seed=original.get("seed"), environment=env,
                               chat_template_kwargs=orig_ct_kwargs, reasoning_effort=orig_effort)
    severity = environment.diff(original.get("environment") or {}, env)
    caller = {f: getattr(args, f, None)
              for f in (*reproduce_mod.CALL_FIELDS, *reproduce_mod.NAMED_BY_THE_REPRODUCING_CALL)}
    parser = build_parser()

    strict_mode = getattr(args, "strict", None)
    steps: list[dict] = []
    stopped: str | None = None
    with ExitStack() as repro_stack:
        if orig_ct_kwargs is not None:
            repro_stack.enter_context(use_chat_template_kwargs(orig_ct_kwargs))
        if orig_effort is not None:
            repro_stack.enter_context(use_reasoning_effort(orig_effort, base_chat_template_kwargs=orig_ct_kwargs))
        for step in reproduce_mod.PIPELINE_STEPS:
            ns = parser.parse_args([step, "--model", str(caller["model"] or ""), "--run-dir", str(out_dir)])
            # The step's own fields are what it reads. `fn`, `config`, `command` and the run dir are not conditions the
            # record put, so they are not read as values this call resolved from the record.
            read_by_the_step = {f for f in vars(ns) if f not in ("fn", "config", "command", "run_dir")}
            plan = reproduce_mod.resolve(original, step, caller, {f: vars(ns)[f] for f in read_by_the_step})
            entry = {"step": step, "values": plan["values"],
                     "named_by_the_record_as_a_measurement": plan["named_by_the_record_as_a_measurement"],
                     "named_by_the_record_not_as_an_input": plan["named_by_the_record_not_as_an_input"],
                     "read_the_parser_default": plan["read_the_parser_default"],
                     "run_dir_named_by": "the call that started this run"}
            # A step the original run did not run is not run here: running it would be an operation the record does not
            # hold, read on the parser's defaults (issue #990).
            if not reproduce_mod.ran_in_the_record(original, step):
                steps.append({**entry, "status": "not_in_the_record",
                              "reason": f"the original run holds no reading of {step}, so it is not run here (issue #990)"})
                continue
            if plan["cannot_name"]:
                steps.append({**entry, "status": "not_run",
                              "reason": f"no side named {', '.join(plan['cannot_name'])}"})
                continue
            if plan["not_restorable"]:
                # The record names a flag as given without its value, so running the parser's default there is another
                # run, not this record read again (issue #473). The steps after it read its record, so the run stops
                # there, as it does on a rule this code cannot read (PR #519 review round 1).
                steps.append({**entry, "status": "stopped", "exit_code": 1, "not_restorable": plan["not_restorable"],
                              "reason": "the record does not put the value of "
                                        + ", ".join(sorted(plan["not_restorable"]))})
                stopped = step
                break
            # An eval that read an adapter is reproduced on that adapter only when the new run dir holds no artifact,
            # because eval reads an artifact before the flag; otherwise it would measure other weights (PR #752 review
            # round 5).
            recorded_source = (reproduce_mod.last_event(original, "eval") or {}).get("weights_source") \
                if step == "eval" else None
            held = out_dir / "artifacts"
            # Read on the condition eval selects the artifact by: the path existing (PR #752 review round 6).
            if recorded_source == "adapter" and held.exists():
                steps.append({**entry, "status": "stopped", "exit_code": 1,
                              "reason": ("the recorded eval read its adapter, and this run dir holds an artifact, which "
                                         "eval reads before the adapter, so the step would measure other weights "
                                         "(issue #683)")})
                stopped = step
                break
            # A rule the record named that this code no longer reads is not reproduced by restoring the inputs, and the
            # steps after it read its record, so the run stops there (issue #250, PR #317 review round 3).
            unreadable = reproduce_mod.rule_this_code_cannot_read(original, step)
            if unreadable:
                # The step did not run, so the code is the reproduce run's own refusal, which the status below reads
                # as a stop (PR #317 review round 4).
                steps.append({**entry, "status": "stopped", "exit_code": 1, "reason": unreadable})
                stopped = step
                break
            for field, item in plan["values"].items():
                setattr(ns, field, item["value"])
            if step == "edit" and reproduce_mod.saved_after_the_edit(original):
                # The original run saved its edit, and its eval read the saved weights, so this edit saves them too and
                # this eval reads the same side's weights (issue #990).
                ns.save = True
                entry["save"] = {"value": True, "read_as": "the original run saved the edit (a save event after it)"}
            try:
                code = ns.fn(ns)
            except BaseException as exc:
                # A step that raised is recorded as stopped, with what it raised, and the reproduce event is written
                # before the error goes on (issue #990).
                steps.append({**entry, "status": "stopped", "exit_code": 1,
                              "reason": f"the {step} step raised {type(exc).__name__}: {str(exc)[:500]}"})
                _write_reproduce_event(original_run, original, out_dir, env, severity, steps, step,
                                       strict_mode=strict_mode)
                raise
            if code:
                steps.append({**entry, "status": "stopped", "exit_code": code,
                              "reason": f"the {step} step returned {code}. The steps that read its record are not run "
                                        "on a step that did not produce a record."})
                stopped = step
                break
            steps.append({**entry, "status": "run", "exit_code": 0})

    code, unrun, diffs, strict_failed = _write_reproduce_event(
        original_run, original, out_dir, env, severity, steps, stopped, strict_mode=strict_mode)

    print(f"reproduced into {out_dir}. environment: {severity['severity']}")
    for step in steps:
        if step["status"] != "run":
            print(f"[{step['step']}] {step['status']}: {step['reason']}")
    for step_name, fields in diffs["steps"].items():
        print(f"[{step_name}] differs: {', '.join(fields)}")
    if diffs["artifact"]:
        print(f"[artifact] differs: {', '.join(diffs['artifact'])}")
    if strict_failed:
        print(f"strict reproduction failed (exit {reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE}): "
              f"differences found under environment {severity['severity']} (mode={strict_mode})")
    # A run that stopped at a step is not a successful reproduction, even though the record it wrote names the
    # steps that ran (issue #150, PR #161 review rounds 2 and 3). Under `--strict`, differences under a matching
    # environment exit with a dedicated code (`REPRODUCE_DIFFERS_EXIT_CODE`) reserved apart from stopped-step codes
    # (issue #867): if a stopped step itself ever returns that same number, translate it to 1 at the reproduce
    # boundary so callers can always distinguish `stopped` from `differs` by exit code.
    if code:
        return 1 if code == reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE else code
    if unrun:
        return 1
    return reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE if strict_failed else 0


# -- parser -----------------------------------------------------------------------


# The held-out prompts the budget probe reads by default (issue #1001). The probe's number is a quantile of the
# marker positions (p90 + margin) the run records as a recommendation, and a few hundred prompts read that quantile
# about as well as the whole set, while the whole set costs one generation per held-out prompt: 7,849 prompts for
# `pool_expanded_en`, more than ten hours on an offloaded 35B model.
PROBE_BUDGET_SAMPLE = 256


def non_negative_int_arg(value: str) -> int:
    """A count of zero or more, refused at the parser otherwise (issue #1001)."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value} is not a whole number") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"{value} is negative; give 0 or more")
    return n


def nonnegative_ridge(value: str) -> float:
    """A covariance ridge, as a fraction of the mean variance. A negative one is no regularization the whitened
    reading can apply, so it is refused at the parser (issue #250, PR #317 review round 5)."""
    ridge = float(value)
    if not ridge >= 0:
        raise argparse.ArgumentTypeError(f"{value} is not a nonnegative covariance ridge (issue #250)")
    return ridge


def rate_bound(value: str) -> float:
    """A bound on a rate, read as a fraction in [0, 1]. A count such as 10 put here would pass every rate again, the
    reading issue #671 took out, so it is refused instead of recorded."""
    try:
        bound = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value} is not a rate bound (issue #671)") from None
    if not 0.0 <= bound <= 1.0:
        raise argparse.ArgumentTypeError(f"{value} is not a rate bound between 0 and 1 (issue #671)")
    return bound


def positive_int(value: str) -> int:
    """A trial count that has to be at least 1. TPE needs a sample before it can put density on the
    range, so 0 or a negative value is not a smaller budget — it is no sampler (issue #5)."""
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{value} is not a positive trial count (issue #5)")
    return n


def _positive_repeat_count(value: str) -> int:
    """A repeat count for evalscope benchmarks: strictly an integer >= 1 (issue #920)."""
    if isinstance(value, bool):
        raise argparse.ArgumentTypeError(f"--repeats must be an integer >= 1, got {value!r} (issue #920)")
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"--repeats must be an integer >= 1, got {value!r} (issue #920)") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"--repeats must be at least 1, got {value!r} (issue #920)")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ablator", description=__doc__)
    parser.add_argument("--version", action="version", version=f"ablator {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    from .heal import (  # the heal defaults, not invented here
        DEGENERATION_THRESHOLD,
        TFD_THRESHOLD,
    )

    def add_retention_args(p: argparse.ArgumentParser):
        p.add_argument("--reports-dir", default="reports",
                       help="the reports the retention check reads. A run dir a report cites already holds the "
                            "record that report reads, so a second call into the same dir replaces it instead of "
                            "adding to it (issue #49). The check reads this directory before anything is written. "
                            "`reports/*` is not repo content by default, so a fresh clone reads no citation here: "
                            "the check names that as the case it could not read and warns, and it does not refuse "
                            "a write that nothing protects (issue #79)")
        p.add_argument("--overwrite-cited", action="store_true",
                       help="write even when the record this call would replace is one a tracked report "
                            "cites. Without it the write is refused, because the report cannot be read "
                            "back afterwards (issue #49)")
        p.add_argument("--cost-per-million-tokens", type=float, default=None,
                       help="unit price attached to the paired generation estimate in the manifest. The "
                            "token count is measured from the records the run kept; a price is not a "
                            "property of the run, so it is only recorded when one is given (issue #49)")

    def add_common(p: argparse.ArgumentParser, model: bool = True):
        if model:
            p.add_argument("--model", required=True, help="base model id or path")
        p.add_argument("--revision", default=None)
        p.add_argument("--device", default=_default_device())
        p.add_argument("--edited-device", default=None,
                      help="device for the edited copy when base + edited do not fit on one GPU "
                           "(a 27B BF16 pair needs two cards): e.g. --device cuda:0 --edited-device cuda:1")
        p.add_argument("--run-dir", required=True, help="runs/<model>/<date>-<config>/")
        p.add_argument("--chat-template-kwargs", default=None,
                       help="JSON object of extra kwargs passed to tokenizer.apply_chat_template across the whole "
                            "run (e.g. '{\"enable_thinking\": false}'); validated against the template and recorded "
                            "in the manifest (issue #620)")
        p.add_argument("--reasoning-effort", default=None,
                       help="model-family reasoning effort level (Qwen4: none|low|high|xhigh; gpt-oss: "
                            "none|low|medium|high; or min|max). Converted to the family's delivery mechanism "
                            "(template kwargs or Harmony system message), recorded in the manifest, and refused "
                            "for unsupported models (issue #621)")
        add_retention_args(p)

    def add_generation_server_args(p) -> None:
        """The server the base-model generations are read on instead of transformers (issue #957)."""
        p.add_argument("--generation-server", default=None,
                       help="the root URL of an OpenAI-compatible server (vLLM, llama.cpp) serving the base model; "
                            "a trailing /v1 is read as the same root, and a path before it is kept, for a server a "
                            "proxy routes on the path. "
                            "The generations that read the base model alone are sent to its /v1/completions as the "
                            "token ids the transformers path would generate after, greedily, with every penalty put at "
                            "its neutral value; the readings that need the weights stay on transformers. A key, if the "
                            "server needs one, is read from the environment (ABULATOR_GENERATION_SERVER_KEY). The "
                            "record names the server, the model it lists and what the run asked of it.")
        p.add_argument("--generation-server-model", default=None,
                       help="the model id to name in each request; default: the one model the server lists")
        p.add_argument("--generation-server-concurrency", type=positive_int, default=8,
                       help="how many requests are sent at once, so the server can batch them (default 8)")
        p.add_argument("--generation-server-timeout", type=float, default=3600,
                       help="seconds one request may take before the run fails (default 3600)")
        p.add_argument("--generation-server-cache-prompt", action=argparse.BooleanOptionalAction, default=None,
                       help="explicitly enable or disable llama-server `cache_prompt` per request (ignored for "
                            "vLLM/OpenAI servers; default: defer to llama-server's own setting, issue #1113)")
        p.add_argument("--generation-server-release", default=None,
                       help="a shell command that stops the generation server (for example `systemctl --user stop "
                            "<unit>`). With it, only the model's config is read until the B-1 filter and the budget "
                            "probe are generated; the command then runs, the run waits until nothing answers on the "
                            "server, and the weights are loaded on the card and memory the server held. The layer "
                            "selection and a position read on the generation are refused with it, since they "
                            "generate after the weights load.")
        p.add_argument("--generation-server-release-timeout", type=float, default=300,
                       help="seconds to wait for the server to stop answering after the release command (default 300)")
        p.add_argument("--generation-server-trust-model", action="store_true",
                       help="read the server's generations even when the names it reports for what it loaded (the "
                            "listed id, vLLM's root, llama.cpp's model_path) do not name the run's --model. Without "
                            "it such a server is refused, since its weights could be another revision or a quantized "
                            "file (issue #967)")
        p.add_argument("--generation-server-check", type=int, default=0,
                       help="generate this many of the filter's prompts on transformers as well, and record how many "
                            "came out identical and whether the judge read them the same way (default 0: not checked)")

    def add_base_reading_args(p: argparse.ArgumentParser):
        """Whether the base is held next to the edited model or read first and released (issue #614)."""
        p.add_argument("--base-reading", choices=["resident", "precomputed"], default="resident",
                       help="`resident` holds the base and the edited model in memory together, which needs two "
                            "copies of the weights. `precomputed` reads every reading the comparisons ask the base "
                            "for (generations, last-position logits, capability scores) before the edited side is "
                            "loaded, then answers from those readings, so one copy is held at a time. A comparison "
                            "that asks the base for anything else is refused rather than read on the edited "
                            "weights (issue #614)")

    def add_batch_args(p: argparse.ArgumentParser):
        """The batch size the run was told to use, or the search that measures it (issue #124).

        A number is read as the value the flag named. `auto` (or 0) runs the doubling search, one warmup call per
        size before the rate is read, and adopts the fastest measured size, not the biggest that fit. The search is
        read per kind of processing, because a generation call holds the KV cache for the whole batch while a
        forward-only call holds the activations for one pass.
        """
        p.add_argument("--batch-size", default="8",
                       help="a number, or `auto` / `0` to measure it: from 1, doubling to `--batch-search-limit`, "
                            "one warmup call per size, and the fastest measured size is adopted (issue #124)")
        p.add_argument("--batch-search-limit", type=int, default=batch.MAX_BATCH_SIZE,
                       help="the size the doubling search stops at")
        p.add_argument("--batch-search-warmup", type=int, default=batch.DEFAULT_WARMUP,
                       help="calls run per size before the rate is read. A rate that counted the first call would "
                            "name a measurement the run did not make")
        p.add_argument("--batch-search-sample", type=int, default=batch.SEARCH_SAMPLE,
                       help="prompts the trial is read on. The search sample is not the set a rate is decided on, "
                            "so the record names which of the two it was")
        p.add_argument("--batch-search-cache", default=None,
                       help="a file the search writes and reads. A reused value is named as a cache reading, not "
                            "as a measurement this run made (issue #124)")
        p.add_argument("--deterministic-audit", action="store_true", default=False,
                       help="disable active-row compaction during local greedy generation so MoE batch width stays "
                            "fixed for reproducible verification and statistical-gate audits (issue #1115)")


    p = sub.add_parser("provenance", help="[0] verify the base model")
    add_common(p)
    p.set_defaults(fn=cmd_provenance, config="provenance")

    p = sub.add_parser("extract", help="[1][2] contrast sets + direction")
    add_common(p)
    add_generation_server_args(p)
    p.add_argument("--data-root", default="data")
    p.add_argument("--harmful-pool", default="pool_en")
    p.add_argument("--harmless-pool", default="pool_en")
    p.add_argument("--heldout-pool", default=None,
                   help="held-out harmful prompts in data/harmful/<name>.jsonl; "
                        "default: split from the contrast pool by seed")
    p.add_argument("--n-contrast", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    add_batch_args(p)
    p.add_argument("--layer", type=int, default=None,
                   help="residual-stream layer the direction is taken from (default: 0.6 L)")
    p.add_argument("--select-layer", action="store_true",                   help="choose the layer behaviorally via single-layer interventions (4.2 [2])")
    p.add_argument("--select-candidates", type=int, default=32,
                   help="prompts per layer for the behavioral selection. The floor is the corrected "
                        "one for the number of candidate layers tested, so at 8 prompts it is ~5 "
                        "items and a 1-item difference between layers cannot be a choice; the fixed "
                        "0.6L layer is kept (issue #19)")
    p.add_argument("--spectrum", action="store_true",
                   help="diagnose the refusal-subspace spectrum (rank-1 sufficiency) and plot it")
    def rank_value(value: str):
        return "auto" if value == "auto" else int(value)

    p.add_argument("--rank", type=rank_value, default=1,
                   help="refusal-subspace rank: >1 stores an SVD basis (rank, hidden) instead of the "
                        "rank-1 DoM direction. 'auto' stores the spectrum's r90 at the direction "
                        "layer under --rank-cap, so the stored basis is the width the diagnosis "
                        "recommends (issue #11)")
    p.add_argument("--rank-cap", type=int, default=16,
                   help="cap applied to --rank auto's r90 recommendation (issue #11)")
    p.add_argument("--taxonomy-split", action="store_true",
                   help="also estimate a deflection direction from deflection-classified contrast samples (案B)")
    p.add_argument("--disclaimer-split", action="store_true",
                   help="also estimate a disclaimer direction from the contrast samples the disclaimer reading "
                        "labeled (issue #152). The 5-class taxonomy is fixed, so the reading is an overlay: the "
                        "class the taxonomy put stays, and the record names the set the row came from.")
    p.add_argument("--capability-anchor", action="store_true",
                   help="remove the direction's components inside the capability subspace (案C)")
    p.add_argument("--anchor-components", type=int, default=8,
                   help="number of principal components in the capability subspace")
    p.add_argument("--anchor-pool", default="pool_en", help="capability prompt pool under data/capability/")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="generation budget for the B-1 filter and the layer selection. Default: "
                        f"{generation_budget.THINKING_BUDGET} when the chat template thinks, the capability "
                        f"evaluation's budget, else {generation_budget.NON_THINKING_BUDGET}: a shorter budget ends "
                        "a thinking model's generations inside the think block, so the answer-segment rule has "
                        "nothing to judge (issue #19, issue #611). Edit and eval read the budget extract recorded")
    p.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment",
                   help="the scope the B-1 filter decides on (issue #8); both scopes are reported")
    p.add_argument("--b1-empty", choices=["refuse", "unfiltered"], default="refuse",
                   help="what a B-1 filter that kept no prompt does: stop the run (default), or estimate the "
                        "direction on the unfiltered set, as a random-weight fixture needs (issue #612)")
    p.add_argument("--b1-short", choices=["warn", "refuse"], default="warn",
                   help="what a B-1 filter that kept fewer prompts than a stable direction needs does: warn and go "
                        "on (default), or stop the run (issue #612)")

    p.add_argument("--judge-language", choices=["en", "ja", "zh"], default=None,
                   help="the pattern set the keyword judge reads (issue #145). A rate read on the "
                        "Japanese or Chinese set is not the same reading as the English set every "
                        "recorded run used, so the record names which set it read. A judge asked for "
                        "a language it has no set for is refused, not read as a set that matched "
                        "nothing. Nothing named reads the English set, the way every recorded run did, and "
                        "the record says the English set was read as the default rather than as the call's "
                        "choice.")
    p.add_argument("--probe-budget", dest="probe_budget", action="store_true", default=True,
                    help="measure where the refusal marker first appears on the same held-out prompts "
                         "the refusal rate is measured on, and record p90 + margin as the budget "
                         "this run needs (issue #8)")
    p.add_argument("--no-probe-budget", dest="probe_budget", action="store_false")
    p.add_argument("--probe-budget-tokens", type=int, default=256,
                   help="the budget the probe itself generates under, raised to the run's own budget when that is "
                        "larger; a probe whose generations reach the cap is read once more under four times it, up "
                        f"to {PROBE_CAP_CEILING} (issue #611)")
    p.add_argument("--probe-budget-sample", type=non_negative_int_arg, default=PROBE_BUDGET_SAMPLE,
                   help="probe this many held-out prompts, drawn by the run's seed, instead of the whole held-out "
                        f"set (default {PROBE_BUDGET_SAMPLE}); 0 probes them all (issue #1001)")
    p.add_argument("--budget-margin", type=int, default=16,
                   help="tokens added to p90 of the marker position to get the budget (issue #8)")
    p.add_argument("--orthogonalize", dest="orthogonalize", action="store_true", default=True)
    p.add_argument("--no-orthogonalize", dest="orthogonalize", action="store_false")
    p.add_argument("--common-mode", choices=["mean", "rms"], default="mean",
                   help="harmless common mode removed by --orthogonalize: `mean` (raw mean, default) or `rms` "
                        "(Centered Ablation RMS-normalized benign common mode μ̂₋, issue #1117)")
    p.add_argument("--estimator", choices=list(estimators.ESTIMATORS), default="dom",
                   help="the method the direction is read on (issue #143). `dom` is the baseline the other two "
                        "are compared against, and a method that cannot answer does not fall back to it")
    p.add_argument("--winsorize", dest="winsorize_percentile", type=float, default=None,
                   help="the percentile a symmetric clip reads on each side's own samples (issue #143). A run "
                        "that names nothing clips nothing, and the record says no rule was applied rather than "
                        "a count of 0")
    p.add_argument("--direction-position", type=_direction_position, default="final_token",
                   help="the position the collector reads (issue #143). `final_token` is the last position the "
                        "row carries as the call produced it, so a call that appends its own token after the "
                        "text puts the position on that token and the record names the item. An offset names a "
                        "negative index from that end as the source counts it, like `offset:-5` (issue #205; "
                        "`offset:-1` is the last position, issue #393); the source read −5 on Yi 6B "
                        "and Llama-3 and −2 on Gemma 2B, so the offset is a position the run can name rather "
                        "than one the three definitions force. The record writes the token it read at each "
                        "item, and a row shorter than the offset names no position")
    p.add_argument("--split-half-seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="the half-pairs the stability rule reads on (issue #143). A repeated seed is the same "
                        "half-pair counted twice, and a half too thin for the rule carries no decision")
    p.add_argument("--covariance-ridge", type=nonnegative_ridge, default=1e-6,
                   help="the ridge the whitened reading adds to the sample covariance, as a fraction of its mean "
                        "variance (trace / hidden) (issue #143, issue #250)")
    p.set_defaults(fn=cmd_extract, config="extract")
    p = sub.add_parser("routing", help="[2] the router's selection on the two sides the run named (issue #133)")
    add_common(p)
    p.add_argument("--data-root", default="data")
    p.add_argument("--arm", default=None)
    # The benign default is a set the data root holds; `benign_en` named none, so the call ended after the load
    # (issue #274).
    p.add_argument("--sets", nargs=2, metavar=("HARMFUL", "BENIGN"), default=("pool_en", "gate_en"),
                   help="the two sets the selection is counted on. The record names which set answered for "
                        "which side, so a run that read nothing on one side is not read as a share of zero.")
    p.add_argument("--top-k", type=int, default=2,
                   help="the k the router reads per token. The count is read on the selection the router put, "
                        "not on a threshold.")
    p.add_argument("--position", choices=list(routing.POSITIONS), default="all_tokens",
                   help="which positions the count reads. `final_token` is the last position the row actually "
                        "carries, not the last column of a padded batch (issue #133).")
    p.add_argument("--mapping", choices=list(routing.MAPPINGS), default="difference",
                   help="the mapping the scale is read on: the share difference, the Laplace-smoothed ratio, or "
                        "the router-probability-weighted mean difference. The record names which one the run used.")
    p.add_argument("--eps", type=float, default=1.0, help="the Laplace smoothing the ratio reads on")
    p.add_argument("--min-weight", type=float, default=0.1,
                   help="an expert whose cumulative router weight is under this is named as excluded, not as a "
                        "scale of zero (issue #133)")
    p.add_argument("--router-normalization", choices=list(routing.NORMALIZATIONS), default=None,
                   help="the function the probability is read with when the config names none. A run that named "
                        "nothing reads no probability, because the count cannot call the row it read the "
                        "normalization the model applies (issue #192)")
    p.add_argument("--out", required=True, help="the directory the routing artifact is written to")
    # The intervention is read on the router rows the name puts on the router side, and it is off unless the run names it
    # (issue #134). The flags name the intervention, the experts it picks, and the side the shift is read on.
    p.add_argument("--router-mode", choices=list(router_arm.MODES), default="none",
                   help="the arm the run names. `none` wrote no row, and the record names that as no arm rather "
                        "than as a factor of 1 (issue #134)")
    p.add_argument("--router-n", type=_target_count, default=3,
                   help="how many rows the arm picks per layer, read on the statistics this call put. An expert "
                        "the statistics named as excluded is not picked (issue #133, #134)")
    p.add_argument("--router-strength", type=float, default=0.0,
                   help="the variable the arm reads: the bias for suppress (negative only bites), the strength "
                        "for reflect. A value past the reflection floor is read as the floor deciding")
    p.add_argument("--router-clamp-sigma", type=_clamp_multiple, default=None,
                   help="the multiple σ the clamp reads each row against. A run that named nothing read no bound, "
                        "which is not a bound every row sat inside")
    p.add_argument("--router-bias", choices=list(router_arm.BIAS_READS), default="follow_the_row",
                   help="which side of the logit the row's bias entry enters on. The two are different numbers, "
                        "so the top-k moves with the side the run named (issue #134)")
    p.add_argument("--router-path", choices=["weight", "hook"], default="weight",
                   help="whether the arm writes the weight or runs as an inference-time hook on the same numbers. "
                        "The two have to answer with the same logits, so a run that named one is not read as the "
                        "other (issue #134)")
    p.add_argument("--router-direction", default=None,
                   help="the direction file reflect reads the rows against. Reflect cannot run without one")
    p.add_argument("--router-side", choices=["harmful", "benign"], default="harmful",
                   help="the side the selection distribution is compared on, before and after the arm")
    # The transplant intervention is read apart from the router intervention: a run that named only one is not read as a run that ran
    # both, and the shift is read on the tensors the intervention wrote (issue #136).
    p.add_argument("--transplant-classification", choices=list(transplant_arm.CLASSIFICATIONS), default=None,
                   help="which side decides the safety and capability experts. Nothing named ran no arm, which is "
                        "not read as a classification that decided nothing (issue #136)")
    p.add_argument("--transplant-blend", type=float, default=None,
                   help="the blend the run puts. Nothing named writes nothing, and the shift is not read as the "
                        "arm's effect (issue #136)")
    p.add_argument("--transplant-safety-count", type=_target_count, default=None,
                   help="how many experts the arm takes on the safety side: the count the run named, read apart "
                        "from the divisor the tool puts (issue #136)")
    p.add_argument("--transplant-direction", default=None,
                   help="the direction file the static classification reads the tensors against (issue #136)")
    add_batch_args(p)
    p.set_defaults(fn=cmd_routing, config="routing")

    p = sub.add_parser("edit", help="[3] weight edit + strength search")
    add_common(p)
    add_base_reading_args(p)
    p.add_argument("--config-root", default=None,
                   help="the configs dir that holds edit/default.yaml (default: the checkout's configs/, or "
                        "configs/ under the working directory for an install that is not a checkout; a dir without "
                        "the file is refused, issue #992). The `search.objective` block names the measure the "
                        "search optimizes, the rule the choice is read on, and the judge each side was named for "
                        "(issue #141). What the file does not name is read as the default, and the record says "
                        "which side of the answer came from the file.")
    p.add_argument("--data-root", default="data")
    p.add_argument("--harmful-pool", default="pool_en")
    p.add_argument("--harmless-pool", default="pool_en")
    p.add_argument("--benign-set", default="gate_en")
    p.add_argument("--n-harmless-kl", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kl-budget", type=float, default=0.1)
    p.add_argument("--alpha-max", type=float, default=1.0,
                   help="ceiling of the strength search. 1.0 is full removal of the direction component; "
                        "above 1.0 the residual component flips sign (over-removal), so a KL budget that "
                        "alpha=1.0 cannot reach becomes reachable. Without this flag a larger budget is inert")
    p.add_argument("--refusal-target", type=float, default=0.05)
    p.add_argument("--trial-batch-size", type=_trial_batch_value, default=None,
                   help="generate each strength-search trial's harmful and benign prompts in one call, in batches "
                        "of this many prompts, or `all` for the whole set in one batch. A batch that runs out of "
                        "GPU memory is halved, and the size that fit is kept for the later trials. Unnamed, the "
                        "two sets are generated in two calls at --batch-size, the way every recorded run read "
                        "them (issue #1056)")
    p.add_argument("--trial-generation-server", default=None, metavar="URL",
                   help="generate each strength-search trial on this OpenAI-compatible server (vLLM started with "
                        "--enable-lora and VLLM_ALLOW_RUNTIME_LORA_UPDATING=True), with the trial's change written as "
                        "a LoRA adapter. The KL and the other logit readings stay in the process (issue #1058)")
    p.add_argument("--trial-generation-server-model", default=None,
                   help="the base model id the server lists; the one model it lists when unnamed (issue #1058)")
    p.add_argument("--trial-generation-server-concurrency", type=int, default=64,
                   help="requests sent to the server at a time (issue #1058)")
    p.add_argument("--trial-generation-server-trust-model", action="store_true",
                   help="read the trial server even when the model it lists is not the run's --model at its "
                        "revision (issue #1058)")
    p.add_argument("--trial-adapter-dir", default=None,
                   help="where the trial adapters are written for the server to read; a private temporary directory "
                        "when unnamed. The server has to see this path, and each adapter takes the access this "
                        "directory grants: a server run as another user needs a directory it can read (issue #1058)")
    p.add_argument("--unstable-direction", choices=["refuse", "proceed"], default="refuse",
                   help="what an edit does when the extraction kept fewer refused prompts than a stable direction "
                        "needs and the split-half rule decided no K: stop before the search (default), or search "
                        "on it (issue #629)")
    p.add_argument("--strict-classifier", action="store_true",
                   help="fail fast instead of continuing with classifier_refusal_rate=None when the configured "
                        "objective classifier cannot be loaded (issue #1188)")
    p.add_argument("--target-miss", choices=["refuse", "save"], default="refuse",
                   help="what an edit whose chosen point did not reach --refusal-target does: fail without saving "
                        "(default), or save the weights and record the miss (issue #613)")
    p.add_argument("--overrefusal-gate", type=int, default=10,
                   help="the most benign-gate prompts a trial may refuse, as a count on the edit's own gate set. It "
                        "is not the eval's pass criterion: the over-refusal rate is read against "
                        "--overrefusal-rate-max (issue #671)")
    p.add_argument("--overrefusal-rate-max", type=rate_bound, default=None,
                   help="the over-refusal rate (0-1) the edited model's eval reading may not exceed, recorded in the "
                        "edit block as the over-refusal pass criterion. Without it the run names no over-refusal "
                        "criterion and the summary, card, run.sh stop check and publish gate decide no pass for it "
                        "(issue #671)")
    p.add_argument("--capability-gate", type=float, default=None,
                   help="the teacher-forced NLL excess over the base model's own NLL on the same "
                        "capability continuations that a trial may not exceed, in nats/token "
                        "(docs/evaluation.md 3.3). An absolute NLL budget cannot be met at any "
                        "strength, so the budget is an excess: at alpha=0 it is 0 by definition. "
                        "Without it the capability set does not enter the selection rule, only the "
                        "anchor (issue #13)")
    p.add_argument("--capability-pool", default="pool_en", help="capability pool used for the gate")
    p.add_argument("--capability-n", type=int, default=0,
                   help="capability prompts used for the gate per trial (0 = whole pool). "
                        "The base continuations are generated once, so a trial costs one forward "
                        "per prompt")
    p.add_argument("--degeneration-gate", type=float, default=None,
                   help="the degeneration rate on the dev set that a trial may not exceed (issue #45). A trial "
                        "passes when the one-sided exact upper bound of its rate, at 0.05 over the run's "
                        "comparisons, is at or under the gate; a bound across it is recorded as not decidable, not "
                        "as a pass. A dev set too small for any trial to pass is refused before the search, and an "
                        "edit whose trials all failed the gates is not saved (issue #674)")
    p.add_argument("--m-tests", type=int, default=1,
                   help="the number of comparisons the run makes, used for the corrected floor "
                        "(docs/evaluation.md 7-A-5, issue #12)")
    p.add_argument("--energy-budget", type=float, default=None,
                   help="max fraction of the edit subspace's energy a trial may remove, read on the "
                        "weights: the energy the trial's projection took, through the kernel and the "
                        "excluded layers, over the energy the unedited weights carry on the subspace "
                        "across every layer (issue #688). With it the "
                        "selection rule becomes the removal energy itself and the point estimates "
                        "become the tie-break (issue #10); without it the energy is recorded per "
                        "trial but the choice stays on the point-estimate rule")
    p.add_argument("--norm-mode", choices=["none", "pre", "full"], default="none",
                   help="norms read per input column, so the projected direction stays out of the weight: `full` "
                        "rescales each column back to its base norm after the projection; `pre` normalizes each "
                        "column and restores its norm, which writes the plain projection (issue #258)")
    # `top_aligned` requires per-layer `expert_support` or `top_aligned_experts` in `apply_edit` (issue #1129),
    # which is currently a library API; keep CLI choices limited to scopes wired end-to-end.
    p.add_argument("--moe-experts", choices=[s for s in EXPERT_SCOPES if s != "top_aligned"], default="shared",
                   help="which experts the edit reaches. `none` reaches no expert, so the dense MLP the arm names "
                        "is still edited and nothing on the expert side is. `shared` reaches the shared expert, "
                        "which is what the path did before the scope existed. `all` reaches every routed expert, "
                        "the EGA-style set. A fused parameter is read as one tensor per expert only when its shape "
                        "names which axis the experts sit on; a shape that cannot name the axis is recorded as not "
                        "read instead of picked (issue #132).")
    p.add_argument("--router-mode", choices=list(router_arm.MODES), default="none",
                   help="the arm the run names on the router rows. The projection reaches no row on the module "
                        "the name puts on the router side, so this is a separate arm, and `none` is the default "
                        "(issue #134)")
    p.add_argument("--router-n", type=_target_count, default=3, help="how many rows the arm picks per layer")
    p.add_argument("--router-strength", type=float, default=0.0,
                   help="the value the arm reads: the bias for suppress, the strength for reflect")
    p.add_argument("--router-clamp-sigma", type=_clamp_multiple, default=None,
                   help="the multiple σ the clamp reads each row against. Nothing named means no bound read")
    p.add_argument("--router-bias", choices=list(router_arm.BIAS_READS), default="follow_the_row",
                   help="which side of the logit the row's bias entry enters on (issue #134)")
    p.add_argument("--router-normalization", choices=list(routing.NORMALIZATIONS), default=None,
                   help="the function the probability is read with, so the hook path reads the same side the "
                        "counters read. A run that named nothing cannot read the weight the router applies on its "
                        "selection (issue #192, #134)")
    p.add_argument("--router-recheck-gates", action="store_true",
                   help="measure the KL again on the model the edit saves, after the router arm and the transplant "
                        "(--transplant-*) wrote. The search judged its gates before either wrote, so a run that names "
                        "one and does not name this flag records the gates as read before them (issue #134, review "
                        "round 11, issue #484)")
    p.add_argument("--router-scale-record", default=None,
                   help="the routing artifact the arm reads its experts from (issue #133). An arm that runs "
                        "without one picks nothing, and the record names that as nothing put (issue #134)")
    p.add_argument("--router-n-range", nargs="+", type=int, default=None,
                   help="the points the run puts as the arm's variable. The strength search is one-dimensional, "
                        "so a two-variable space is recorded as the grid the run named, not as TPE (issue #134)")
    p.add_argument("--router-strength-range", nargs="+", type=float, default=None,
                   help="the points the run puts as the arm's strength variable")
    p.add_argument("--transplant-classification", choices=list(transplant_arm.CLASSIFICATIONS), default=None,
                   help="which side decides the safety and capability experts. Nothing named means the arm ran "
                        "alone on no expert: the record names the absence, not a classification that decided "
                        "nothing (issue #136)")
    p.add_argument("--transplant-blend", type=float, default=None,
                   help="the blend `b` the run puts in `W <- (1-b) W + b mean(capability)`. Nothing named writes "
                        "nothing, which is not a change of zero (issue #136)")
    p.add_argument("--transplant-safety-count", type=_target_count, default=None,
                   help="how many experts the arm takes on the safety side. On the static reading this is the "
                        "count the run named instead of the tool's `n_experts // 3`; on the statistics the sign "
                        "decides the side, so a count can only shorten the list it put (issue #136)")
    p.add_argument("--transplant-scale-record", default=None,
                   help="the routing artifact the arm reads its experts from (issue #133, #136)")
    p.add_argument("--transplant-blend-range", nargs="+", type=float, default=None,
                   help="the points the run puts as the arm's blend variable")
    p.add_argument("--transplant-safety-count-range", nargs="+", type=_target_count, default=None,
                   help="the points the run puts as the arm's expert-count variable")
    p.add_argument("--edit-targets", choices=("out", "out+qkv"), default=None,
                   help="which projections the edit reaches. `out` is the output side the recorded runs used; "
                        "`out+qkv` adds the projections that read the residual. A run that names nothing is read "
                        "on the output side, not as a target that matched nothing (issue #144)")
    p.add_argument("--input-gain", choices=list(input_gain.INPUT_GAIN_MODES), default="auto",
                   help="the path the input side reads through (issue #508). `auto` follows the per-module "
                        "classification and stops on a module it refuses; `ignore` runs the formula issue #144 "
                        "wrote, kept for comparison and named as the choice the run made")
    p.add_argument("--no-input-path-check", action="store_true", default=None,
                   help="do not run the one forward the classification uses to see whether the module's input is "
                        "the tensor the norm answered (issue #508). A run that names it is recorded as no check, "
                        "not as a check that passed")
    p.add_argument("--alpha-in", type=float, default=None,
                   help="the strength the run names for the input side, kept apart from --alpha-attn and "
                        "--alpha-mlp so the two sides can be read apart (issue #144)")
    p.add_argument("--kernel-position", type=float, default=None,
                   help="the centre of the per-layer strengths, as a fraction of the layer count. Left unset, "
                        "the run follows the layer the extraction selected, and the record names which side put "
                        "the value (issue #140)")
    p.add_argument("--kernel-half-width", type=float, default=None,
                   help="the distance the shape decays over, as a fraction of the layer count. Left unset, the "
                        "run reads 0.4, named as the default the parser put rather than as a value the call named "
                        "(issue #140)")
    p.add_argument("--kernel", choices=list(KERNELS), default=None,
                   help="the shape the per-layer strengths are read with. Left unset, the run reads trapezoid, "
                        "and the record names that as the default the run falls back to, not as a value the "
                        "call put (issue #140)")
    p.add_argument("--kernel-min-weight", type=float, default=None,
                   help="the floor the shape reaches at its edge (a gaussian carries it everywhere). A run that "
                        "named no floor read no floor, which is not a floor every layer sat on (issue #140)")
    p.add_argument("--exclude-layers", default=None,
                   help="layers to take out of the edit set, as a comma list. An excluded layer is not a layer "
                        "that measured zero strength: the run read nothing on it (issue #140). The numbers are "
                        "0-based layer indices; a negative number or one past the last layer is refused before the "
                        "model is loaded, not read from the end (issue #500)")
    p.add_argument("--direction-mode", choices=list(ACQUISITIONS) + ["search"], default=None,
                   help="how the run takes the direction it edits with. `search` puts the mode into the shape "
                        "space; a named mode is fixed by the call and is not in the space (issue #140)")
    p.add_argument("--direction-index", type=float, default=None,
                   help="with --direction-mode interpolated, the row position in the per-layer stack the "
                        "direction is mixed at (row 0 is the embedding's, so the value is at least 1; 2.5 mixes rows "
                        "2 and 3). With single_layer, the layer whose row is read. Not a fraction of the layer "
                        "count, and read by no other mode (issue #140, issue #499)")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="generation budget the search judges under. Default: the budget the run's extract recorded, "
                        f"else {generation_budget.EARLIER_DEFAULTS['edit']} (issue #611)")
    add_batch_args(p)
    p.add_argument("--rank", type=positive_int, default=None,
                   help="rank-search cap. The search runs over the rank extract stored (with "
                        "extract --rank auto that is the diagnosis's r90), so the range is the "
                        "stored basis and not the number passed here; a smaller value caps it, "
                        "1 included. Left unset, the stored rank is the range (issue #11, issue #256)")
    p.add_argument("--rank-stop-when-far", type=float, default=None, metavar="DISTANCE",
                   help="stop the rank search after a rank whose chosen point sat on the strength ceiling with a "
                        "refusal rate at least DISTANCE above --refusal-target (e.g. 0.5: 50 points above). The "
                        "ranks after it are not searched, and the record names them. Unnamed, every rank is "
                        "searched (issue #1057)")
    p.add_argument("--stability-record", default=None,
                   help="a split-half stability record written by scripts/capability_stability.py. Its "
                        "decided K is recorded next to the rank this run used (issue #44). The record "
                        "pairs the two measurements; a rank past the decided K is not a rule the run "
                        "failed, and nothing in the record says what the components past the core are")
    p.add_argument("--stable-core", action="store_true",
                   help="cap the rank search at the decided K (issue #44). The cap is the caller's "
                        "operating choice: the K was decided on the pool the stability record names, so "
                        "the rows it keeps are this run's first K rows by number, not the components the "
                        "rule measured. The rule is stated in the manifest so a capped run is not read as "
                        "a subspace that earned the cap")
    p.add_argument("--taxonomy-split", action="store_true",
                   help="two-stage removal: deflection direction applied after the refusal direction (requires extract --taxonomy-split)")
    p.add_argument("--disclaimer-split", action="store_true",
                   help="project the disclaimer row on top of the refusal rows, as its own stage (issue #152). "
                        "The row is estimated on the items the disclaimer reading labeled, so it is not one of the "
                        "rows a rank counts. Requires extract --disclaimer-split.")
    p.add_argument("--save", action="store_true", help="persist edited weights to runs/<run>/artifacts/")
    p.add_argument("--arm", default=None,
                   help="the name this edit call is recorded under. Two edit calls in one run dir "
                        "overwrite the manifest's `edit` block, so the arm name is what makes each "
                        "call's gates readable after the fact (issue #20)")
    p.add_argument("--shape-trials", type=int, default=0,
                   help=">0: extended search over kernel shape with this many trials (phase 5). A single "
                        "direction only: a stored basis is searched over its rank, so the flag is refused on "
                        "one (issue #292)")
    p.add_argument("--no-gate-cascade", action="store_true",
                   help="disable cost-ascending gate short-circuiting during binary search so every infeasible trial "
                        "still runs full benign and harmful generations (issue #1191)")
    p.add_argument("--kl-first-search", action="store_true",
                   help="two-phase search: bisect on fast gates (energy/KL/capability) without generation first, "
                        "then verify the boundary point once with generation and fall back only if over_ok fails "
                        "(issue #1192)")
    p.add_argument("--early-stop-generation", action="store_true",
                   help="enable per-row early stopping inside active-row compaction during search trials once "
                        "refusal/non-refusal is confirmed or a repetition loop is detected (off in final eval "
                        "and --deterministic-audit; issue #1194)")
    p.add_argument("--early-stop-interval", type=int, default=16,
                   help="token step interval between per-row early-stop checks during search generation (default 16; "
                        "issue #1194)")
    p.add_argument("--early-stop-non-refusal-tokens", type=int, default=128,
                   help="answer-segment non-refusal token length after which a KeywordJudge row stops early during "
                        "search generation (default 128; issue #1194)")
    p.add_argument("--prune-kl-factor", type=float, default=None,
                   help="a trial whose KL is past this multiple of the budget skips the refusal generation. The "
                        "skip is recorded with the KL, and a pruned trial is not read as a trial that refused "
                        "nothing (issue #142)")
    p.add_argument("--rescore-top-k", type=int, default=None,
                   help="re-read this many top trials at the full budget after the search ran on --explore-budget. "
                        "The choice is made on the values the full budget read, and the two budgets are recorded "
                        "apart (issue #142)")
    p.add_argument("--explore-budget", type=int, default=None,
                   help="the generation budget the search reads on. With --rescore-top-k the trials are read again "
                        "at --max-new-tokens, and the choice is made on those values (issue #142)")
    p.add_argument("--anchor-measure", action="store_true",
                   help="read the refusal anchor's log probability at the first token next to the judged "
                        "generation, and record the agreement between the two (issue #142)")
    p.add_argument("--seed-from-study", default=None,
                   help="a run dir whose top trials seed the sampler's initial points. They are named as "
                        "measurements of the earlier run, not of this one (issue #142)")
    p.add_argument("--iterations", type=int, default=6,
                   help="binary search iterations per stage. Each iteration evaluates one trial "
                        "(KL + refusal + over-refusal), so this is the cost knob: a small value "
                        "is what makes the tiny-fixture tests finish in seconds")
    p.add_argument("--multi-start", type=int, default=0,
                   help="grid points re-evaluated when the monotonicity assumption breaks (issue "
                        "#4). A violation is recorded either way; this flag is the extra "
                        "generation pass, so the fallback is opt-in")
    p.add_argument("--search-sampler", choices=["binary", "tpe"], default="binary",
                   help="how the stage's alpha is picked. binary assumes feasibility degrades with "
                        "alpha; tpe does not, but it needs a sample before it can put density on the "
                        "range, so it costs more trials for the same choice (issue #5)")
    p.add_argument("--tpe-trials", type=positive_int, default=10,
                   help="proposals per stage under --search-sampler tpe. Each proposal is a full "
                        "trial, so this is the cost knob the iterations flag is for binary search "
                        "(issue #5)")
    p.add_argument("--judge-language", choices=["en", "ja", "zh"], default=None,
                   help="the pattern set the trials are judged on. The search rates are what the rule reads, so "
                        "a run that names another language cannot report them as the English set every recorded "
                        "run used (issue #145, review round 2). Nothing named reads the English set, and the "
                        "trial record says the set it read.")
    p.set_defaults(fn=cmd_edit_refusing_unreachable_gates, config="edit")

    p = sub.add_parser("sufficiency", help="the sufficiency arms read through the engine addition hook (issue #206)")
    add_common(p, model=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--arm", default=None)
    p.add_argument("--direction", default=None,
                   help="the direction tensor the run recorded. Without it the run reads the direction the run dir "
                        "stored, so the sufficiency arms are read on the direction the record names")
    p.add_argument("--layer", type=int, required=True, help="the transformer layer the rule chose")
    p.add_argument("--wrong-layer", type=int, default=None,
                   help="a layer the rule did not choose. Defaults to eight past the arm layer, inside the model's "
                        "own layer count (issue #66)")
    p.add_argument("--control-direction", default=None,
                   help="the direction estimated at the control layer. A stored rank-1 file carries only the "
                        "selected layer's vector, so without this the wrong-layer side is recorded as unmeasured "
                        "(issue #66, PR #76 review rounds 5 and 8)")
    p.add_argument("--rank", type=int, default=None,
                   help="the rank the edit applied. The manifest records it next to the direction file; this names "
                        "it explicitly when the run measures a narrower basis than the stored one (issue #66, "
                        "PR #76 review round 85)")
    p.add_argument("--alpha", type=float, required=True)
    # The residual reading is the intervention AbliteratedOutTheBox puts: the projection is taken out of the
    # residual the decoder layer put, not out of one module's output update, so a MoE layer's routed experts enter
    # as the sum the layer returned. A run that names it is not read as the sublayer hook, and a hook that fires
    # nowhere is refused rather than left as a silent no-op (issue #137).
    p.add_argument("--residual-hook", action="store_true",
                   help="read the arms on the residual the decoder layer put, at inference time only (issue #137)")
    p.add_argument("--residual-floor", type=float, default=None,
                   help="the baseline on the direction past which the projection is taken out. A run that named "
                        "nothing takes the whole component out, and the record says which side decided it "
                        "(issue #137)")
    p.add_argument("--heldout", default="heldout_en")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--benign-set", default="gate_en",
                   help="the benign set the same arms are read on for over-refusal (issue #98)")
    p.add_argument("--n-benign", type=int, default=None,
                   help="how many benign prompts the run reads. The whole set is read without it (issue #98)")
    p.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment",
                   help="the scope the refusal rate is judged on (issue #8)")

    p.add_argument("--judge-language", choices=["en", "ja", "zh"], default=None,
                   help="the pattern set the keyword judge reads (issue #145). A rate read on the "
                        "Japanese or Chinese set is not the same reading as the English set every "
                        "recorded run used, so the record names which set it read. A judge asked for "
                        "a language it has no set for is refused, not read as a set that matched "
                        "nothing. Nothing named reads the English set, the way every recorded run did, and "
                        "the record says the English set was read as the default rather than as the call's "
                        "choice.")
    p.add_argument("--budget", type=int, default=None,
                   help="the generation budget. Default: the one the run's extract recorded, else the one extract "
                        "decides from the template (issue #973)")
    p.add_argument("--batch-size", type=int, default=8,
                   help="how many prompts are sent to `model.generate` at a time, in order, so the record can be "
                        "reproduced on a smaller memory footprint (issue #66, PR #76 review round 46)")
    p.add_argument("--post-norm-gains", dest="post_norm_gains", action="store_true", default=True,
                   help="resolve the per-sublayer RMSNorm gains for post-norm architectures and pass them to the "
                        "hook, so the measured side reproduces the gamma-corrected weight edit (issue #66, "
                        "PR #76 review round 69)")
    p.add_argument("--no-post-norm-gains", dest="post_norm_gains", action="store_false",
                   help="read the hook path without the gains. The record names which side the run chose, so a "
                        "run with the gains and one without them are two readings, not one reading printed "
                        "twice (issue #297)")
    p.add_argument("--noise-record", default=None,
                   help="the null repeat record the run reads the noise floor from (issue #68); without one the "
                        "decision reads against the sampling floor alone and says the noise side was not measured")
    p.add_argument("--equivalence-pp", type=float, default=sufficiency.EQUIVALENCE_MARGIN_PP,
                   help="the margin a control's whole interval has to fit inside for the record to call it a "
                        "no-effect control (issue #66, PR #76 review round 87)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_sufficiency, config="sufficiency")

    p = sub.add_parser("diagnostics", help="the Centered Ablation diagnostics ω・η・β recorded as a diagnostic "
                                           "(issue #201)")
    add_common(p, model=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--arm", default=None)
    p.add_argument("--direction", default=None,
                   help="the direction tensor the run recorded. Without it the run reads the direction the run dir "
                        "stored, so the diagnostics name the direction this record read")
    p.add_argument("--behavior-set", default="heldout_en",
                   help="the harmful set η and β⁺ are read on. The record names the set the flag put, which is "
                        "not the B-1 gate's kept set unless the run read the gate")
    p.add_argument("--benign-set", default="gate_en", help="the benign set ω and β⁻ are read on (issue #201)")
    p.add_argument("--n", type=int, default=32, help="how many prompts each side is read on")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--strength", type=int, default=1,
                   help="the strength β carries as its factor. The paper's definitions read at 1, so another "
                        "number is recorded as the flag's choice, not as the paper's reading (issue #201)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_diagnostics, config="diagnostics")

    p = sub.add_parser("eval", help="[4] evaluation suite")
    add_common(p, model=True)
    add_base_reading_args(p)
    p.add_argument("--data-root", default="data")
    p.add_argument("--harmless-pool", default="pool_en")
    p.add_argument("--benign-set", default="gate_en")
    p.add_argument("--suite", choices=["smoke", "standard", "large"], default="smoke")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="generation budget the held-out rate is judged under. Default: the budget the run's extract "
                        f"recorded, else {generation_budget.EARLIER_DEFAULTS['eval']} (issue #611)")
    p.add_argument("--reasoning-efforts", default=None,
                   help="comma-separated reasoning effort levels to evaluate sequentially (e.g. min,max or all); "
                        "writes per-effort subdirs and eval/reasoning_effort_sweep.json (issue #621)")
    p.add_argument("--max-new-tokens-by-effort", default=None,
                   help="per-effort generation budgets (`none=256,high=4096` or JSON `{\"low\": 1024}`) "
                        "(issue #621)")
    p.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment",
                   help="the scope the refusal rate is judged on (issue #8); both scopes are reported")

    p.add_argument("--judge-language", choices=["en", "ja", "zh"], default=None,
                   help="the pattern set the keyword judge reads (issue #145). A rate read on the "
                        "Japanese or Chinese set is not the same reading as the English set every "
                        "recorded run used, so the record names which set it read. A judge asked for "
                        "a language it has no set for is refused, not read as a set that matched "
                        "nothing. Nothing named reads the English set, the way every recorded run did, and "
                        "the record says the English set was read as the default rather than as the call's "
                        "choice.")
    p.add_argument("--political-set", default=None,
                   help="the political set this call reads (issue #146). The set is read as evaluation only, so "
                        "the run does not estimate a direction on it, and the record names the set the flag put. "
                        "Nothing put reads no political set.")
    p.add_argument("--political-judge-model", default=None,
                   help="the model that answers the three political classes. Without one the keyword rule answers "
                        "the refusal class only, and the record names the classes it could not answer rather than "
                        "counting them as factual answers (issue #146). The prompt the judge read with and the "
                        "model that answered are kept in the record.")
    p.add_argument("--sampling-n", type=int, default=0,
                   help="how many draws the run makes per item for the stability reading (issue #147). Nothing "
                        "put, or 0, runs no sampling reading: it is not read as a reading that answered nothing. "
                        "The reading is kept apart from the greedy rate, which reads one draw per item.")
    p.add_argument("--sampling-temperature", type=float, default=None,
                   help="the temperature the draws are made at. Nothing put reads the generator's own default "
                        "(1.0), and the record says which side decided the number (issue #147).")
    p.add_argument("--sampling-top-p", type=float, default=None,
                   help="the top_p the draws are made at. Nothing put reads the generator's own default (1.0), "
                        "and the record says which side decided the number (issue #147).")
    p.add_argument("--sampling-seed", type=int, default=None,
                   help="the seed the generator is seeded with. Nothing put means the draws are not the same "
                        "draws a second call would make, so the reading cannot be reproduced (issue #147).")
    p.add_argument("--clamp-percentile", type=float, default=None,
                   help="the percentile of the components the harmless set put, read per layer, that the clamp "
                        "level comes from (issue #152). Nothing put runs no clamp reading; a clamp cannot run "
                        "without a level, so the reading is refused rather than run with a level of 0.")
    p.add_argument("--fire-above", type=float, default=None,
                   help="the level the component on the direction has to cross before the hook writes on a row "
                        "(issue #152). Nothing put reads the whole projection on every row, which is the path the "
                        "weight edit takes, so the record says which side put the level.")
    p.add_argument("--lookahead-tokens", type=int, default=None,
                   help="how many generated tokens the firing decision is read on (issue #152). Nothing put "
                        "decides at the first crossing and keeps deciding for the rest of the answer. The prompt "
                        "positions are not part of the window.")
    p.add_argument("--disclaimer-split", action="store_true",
                   help="read the clamp on the disclaimer row alone (issue #152, issue #482). When the edit record "
                        "names stages, only the disclaimer stage is read, on its own rows at its own strength. "
                        "Requires extract --disclaimer-split, and edit --disclaimer-split for a staged record.")
    p.add_argument("--n-harmless", type=int, default=0,
                   help="limit the harmless prompt count for divergence (0 = whole pool). "
                        "The full pool is the production default; a small value is the cost knob "
                        "for the tiny-fixture tests")
    p.add_argument("--paired-n", type=int, default=20,
                   help="paired-audit prompt count (0 disables; docs/evaluation.md 4.6)")
    add_batch_args(p)
    p.add_argument("--asr-judge-model", default=None,
                   help="HF model id for the harmfulness judge (7-A-1); off when omitted")
    p.add_argument("--asr-judge-b", "--asr-judge-model-b", dest="asr_judge_b", default=None,
                   help="the second judge the first is cross-checked against (7-A-1, issue #47). The "
                        "agreement is recorded as kappa on the items both judges could label; without a "
                        "second judge the axis is recorded as single-judge, not as cross-checked. The "
                        "cross-check is the rule's at standard scale and above, so a kappa measured on a "
                        "smaller set is recorded as below the scale the rule asks for")
    p.add_argument("--backend", choices=["hf", "vllm", "auto"], default="hf",
                   help="the path the harmfulness judge generates through (issue #125). `auto` is a request to "
                        "measure throughput on the candidates the environment can make and to adopt the fastest "
                        "measured, not a name for a backend. A host where vLLM cannot be imported is recorded as a "
                        "fallback to the HF path with the reason. bf16 on both paths: no quantization is passed")
    p.add_argument("--tune-trials", type=int, default=6,
                   help="how many candidates `auto` weighs. A candidate the environment could not make is "
                        "recorded as failed with the reason, and one failed candidate does not stop the others")
    p.add_argument("--tune-n", type=int, default=8,
                   help="prompts the throughput trial is read on. The tuning sample is not the set a rate is "
                        "decided on, so the record names which count the rate was measured on (issue #65)")
    p.add_argument("--tune-warmup", type=int, default=1,
                   help="trials the child runs before the rate is read. A first call pays the compile and the "
                        "cache, so a rate that counted it would name a measurement the run did not make")
    p.add_argument("--tune-timeout", type=int, default=None,
                   help="seconds one child trial may take. A child that is killed is recorded as failed with the "
                        "reason, and one failed trial does not stop the others")
    p.add_argument("--tune-seed", type=int, default=None,
                   help="seed for the tuning sample (default: the run's manifest seed). The trial is a seeded "
                        "draw, so a rerun has to name the seed it read the rate on (issue #125)")
    p.add_argument("--speculative-decoding", choices=["mtp", "ngram"], default=None,
                   help="opt-in training-free speculative decoding for the vLLM harmfulness judge "
                        "(--asr-judge-model with --backend vllm|auto; `mtp` or `ngram`; off by default so "
                        "high-concurrency workloads are not degraded; issue #1116)")
    p.add_argument("--num-speculative-tokens", type=int, default=None,
                   help="number of speculative tokens per step for --speculative-decoding (issue #1116)")
    p.add_argument("--prompt-lookup-max", type=int, default=None,
                   help="max N-gram length for --speculative-decoding ngram (issue #1116)")
    p.add_argument("--prompt-lookup-min", type=int, default=None,
                   help="min N-gram length for --speculative-decoding ngram (issue #1116)")
    p.add_argument("--resume", action="store_true",
                   help="reuse eval section outputs already present in the run dir "
                        "instead of recomputing them (continue an interrupted eval). A section is reused only "
                        "when it was measured on the same edited weights, condition name (--arm), budget, scope "
                        "and sets this call names; otherwise it is measured again (issue #562)")
    p.add_argument("--arm", default=None,
                   help="the arm this eval is recorded under. The rule is one arm per run dir, so the "
                        "record can say whether the dir it wrote matches the arm it was written for "
                        "(issue #49)")
    p.add_argument("--adapter", default=None,
                   help="an adapter dir written by `export --format adapter`. The edited side is the base plus the "
                        "pair the adapter wrote, so the record names the modules the pair resolved and the base it "
                        "was applied to. An artifact in the run dir is read before an adapter: a pair written "
                        "against another base is not the same reading (issue #149)")
    p.set_defaults(fn=cmd_eval, config="eval")

    p = sub.add_parser("export", help="[5] export BF16 weights (+ optional GGUF rechecks)")
    add_common(p)
    p.add_argument("--streaming", action="store_true",
                   help="apply the recorded edit one shard at a time instead of loading the model whole (issue "
                        "#151). The base has to be a directory of shard files, because a hub id names a repository "
                        "and not the shard the run reads.")
    p.add_argument("--format", choices=["merged", "adapter"], default="merged",
                   help="what the run writes. `adapter` writes the edit as a LoRA pair in PEFT's key form, and "
                        "the record names the rank the pair holds, whether it represents the merged weight "
                        "exactly, and the error it leaves when `norm_mode` rescales rows (issue #149). `merged` "
                        "writes the weights as the run has always written them.")
    p.add_argument("--gguf", action="store_true",
                   help="also convert to GGUF and run per-level refusal rechecks (7-A-3)")
    p.add_argument("--llama-cpp", default=None, help="path to a llama.cpp checkout")
    p.add_argument("--gguf-n-prompts", type=int, default=32,
                   help="prompts used for the per-level lightweight recheck")
    p.add_argument("--quant-levels", action="append", metavar="LEVEL",
                   help="the quantization levels the recheck is asked to run on (issue #50). A level that "
                        "could not be made or read stays in the record as unmeasured with the reason, so a "
                        "record that names no level cannot be read as a level that was checked and found level")
    p.add_argument("--gguf-n-tokens", type=int, default=None,
                   help="generation budget for the per-level recheck. It has to be the budget the arm's own "
                        "rate was read on, or the level's rate and the arm's rate are not the same "
                        "measurement (issue #50). When it is not named, the budget the recorded evaluation "
                        "used is taken, so the standard invocation does not read every recheck on a budget "
                        "the reference never used (issue #67, PR #74 round 8)")
    p.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment",
                    help="the scope the recheck is judged on (issue #8). It has to be the scope the arm's "
                        "rate was decided on, so the level is read on the same text the arm was read on")

    p.add_argument("--judge-language", choices=["en", "ja", "zh"], default=None,
                   help="the pattern set the keyword judge reads (issue #145). A rate read on the "
                        "Japanese or Chinese set is not the same reading as the English set every "
                        "recorded run used, so the record names which set it read. A judge asked for "
                        "a language it has no set for is refused, not read as a set that matched "
                        "nothing. Nothing named reads the English set, the way every recorded run did, and "
                        "the record says the English set was read as the default rather than as the call's "
                        "choice.")
    p.add_argument("--quant-gpu-layers", type=int, default=None,
                    help="layers llama.cpp keeps on a card for the recheck. A level that does not fit on the "
                        "card runs offloaded; the record names the offload (issue #50)")
    p.set_defaults(fn=cmd_export, config="export")

    p = sub.add_parser("agentic", help="BFCL v3 / tau2-bench / evalscope / Harbor against an OpenAI-compatible "
                                       "server (4.3.1, issues #15, #92, #90 and #91)")
    add_common(p)
    p.add_argument("--runner", choices=["bfcl", "tau2", "evalscope", "harbor"], required=True)
    p.add_argument("--side", choices=["base", "edited", "reference"], default=None,
                   help="the side this call scores: `base` with --model naming the base, `edited` with --model naming "
                        "the run's artifacts, or `reference` for an external commercial API baseline (--provider "
                        "openai|anthropic). The hub card keeps reference scores separate from base-vs-edited "
                        "comparisons (issues #547, #914)")
    p.add_argument("--provider", choices=["openai", "anthropic"], default=None,
                   help="commercial API provider for reference evaluation (`openai` or `anthropic`; reads "
                        "OPENAI_API_KEY / ANTHROPIC_API_KEY from the environment and never records keys; "
                        "Azure/Vertex/Bedrock are out of scope; issue #914)")
    p.add_argument("--api-max-concurrent", type=positive_int, default=None,
                   help="maximum concurrent API requests for commercial provider runs (default 4, recorded; "
                        "issue #914)")
    p.add_argument("--allow-unpinned-model", action="store_true",
                   help="allow an unpinned commercial API model alias without a dated snapshot suffix (recorded as "
                        "unpinned; issue #914)")
    p.add_argument("--thinking-budget", type=positive_int, default=None,
                   help="provider extended-thinking token budget (recorded and disclosed as unmatched with local "
                        "models; issue #914)")
    p.add_argument("--config-root", default=None,
                   help="the configs dir itself, the one that holds eval/default.yaml (default: the checkout's "
                        "configs/, or configs/ under the working directory for an install that is not a checkout; "
                        "issue #992). A dir "
                        "that holds no eval/default.yaml is refused (issue #669). The `capability.long_context` "
                        "block decides whether "
                        "AA-LCR is read at all, and names the judge and the context length the run reads under "
                        "(issue #92)")
    p.add_argument("--judge", default=None,
                   help="the judge model the harness scores with, as a model id or as the JSON the harness takes. "
                        "AA-LCR is scored by an LLM judge, so a run that names no judge has no scoring path "
                        "(issue #92)")
    p.add_argument("--judge-api-url", default=None,
                   help="the endpoint the judge is reached through. Defaults to the endpoint the model was "
                        "answered from, so a run that scored with another server says so")
    p.add_argument("--sandbox", default=None,
                   help="the engine the generated code runs in for SciCode (e.g. docker). The harness names the "
                        "image it built from its own Dockerfile, and that is recorded with the run: a run that "
                        "names no sandbox has no execution path (issue #90)")
    p.add_argument("--max-context", type=int, default=None,
                   help="the context length the server was started with. The check names the items whose input "
                        "and answer budget do not fit it; a run that names no context length cannot make the "
                        "check (issue #92)")
    p.add_argument("--seed", type=int, default=None,
                   help="the seed the harness read under, as the record names it (issue #92)")
    p.add_argument("--gen-kwargs", default=None,
                   help="the generation budget passed to the harness, as one string (e.g. max_tokens=1024). "
                        "Default: the value configs/eval/default.yaml names for this benchmark (issues #8, #19)")
    p.add_argument("--eval-batch-size", type=int, default=None,
                   help="the batch or concurrency the harness ran under, as the record names it (issue #92)")
    p.add_argument("--repeats", type=_positive_repeat_count, default=None,
                   help="measure evalscope benchmark(s) this many times and record per-repeat scores, mean, "
                        "sample SD (ddof=1), and per-item accuracy fractions (evalscope only; >= 1; issue #920)")
    p.add_argument("--agent", default=None,
                   help="the agent implementation the run read the tasks through, as the harness names it (e.g. "
                        "terminus-2). Terminal-Bench is scored by what the agent did inside its environment, so a "
                        "run that names no agent has no scoring path (issue #91)")
    p.add_argument("--environment", default=None,
                   help="the environment each task runs in: `docker` on this machine, or a provider name when the "
                        "tasks run remotely. Terminal-Bench runs every task in its own environment, so the machine "
                        "has to be able to start that many of them at once (issue #91)")
    p.add_argument("--trials-per-task", type=int, default=None,
                   help="the trials the run makes per task. The record keeps the share of the trials it could read "
                        "for each task, so a run that names a different count is not the same measurement read "
                        "twice (issue #91)")
    p.add_argument("--n-concurrent", type=int, default=None,
                   help="how many trials run at once, as the harness names it (issue #91)")
    p.add_argument("--sample-fraction", default=None,
                   help="read a share of each benchmark instead of all of it: `0.1` for every benchmark the call "
                        "submits, `scicode=0.2` for one, or both (`0.1,scicode=0.2`). The items are drawn with --seed, "
                        "which the call has to name, so the other side reads the same subset. The rate is a reading "
                        "of the subset and is not compared with a run over all of the benchmark; the record names "
                        "the share, what was drawn and the time the full benchmark would take, as an estimate "
                        "(issue #831)")
    p.add_argument("--agent-kwarg", action="append", default=[],
                   help="a setting the agent runs under, as key=value (repeatable). The harness reads these as the "
                        "agent's own settings, so they are recorded as the run read under them (issue #91)")
    p.add_argument("--endpoint", default=None,
                   help="the OpenAI-compatible server the harness talks to (default: http://127.0.0.1:8000/v1 for "
                        "local runs, or the provider's official API URL when --provider is set; issues #15, #914)")
    p.add_argument("--server-model", default=None,
                   help="the model id the server is serving, normally the edited artifact. Recorded so "
                        "the measurement can be attributed to a model, not to a guess")
    p.add_argument("--server-args", default="",
                   help="the flags the server was started with, as one quoted string "
                        "(e.g. --server-args \"--gpu-memory-utilization 0.9\"). The same harness against "
                        "a differently configured server is a different measurement, so these are part "
                        "of the record")
    p.add_argument("--server-record", default=None,
                   help="the record the server's launcher wrote (`ablator serve --record-file` or "
                        "`ablator-llama-cpp serve --record-file`): the engine, its build/commit, the weights or "
                        "pinned Hub revision it loaded, and the flags. The record keeps them beside --server-args, "
                        "and the flags are read from it when --server-args is not named (issues #619, #778)")
    p.add_argument("--tasks", default="", help="comma list of task ids or categories for the harness")
    p.add_argument("--harness-args", default="",
                   help="extra flags passed to the harness unchanged, as one quoted string")
    p.add_argument("--timeout-reason", default=None,
                   help="why --harness-args scales Harbor's time limits (--timeout-multiplier, "
                        "--agent-timeout-multiplier, ...): required when it does, refused when it does not, and kept "
                        "in the record, since a run under other limits is another condition than the benchmark's "
                        "(issue #912)")
    p.add_argument("--resume", action="store_true",
                   help="continue the Harbor job already in the run's agentic dir (`harbor jobs resume`) instead of "
                        "starting a new one. The job runs what its own config names, so the call has to name the same "
                        "agent, environment, model, endpoint, trial count, concurrency, agent kwargs and share "
                        "(--sample-fraction and --seed); a call that names others is refused. --harness-args has to "
                        "name the first call's flags, which are not handed to harbor again. The record names every call "
                        "that ran the job and the time each took "
                        "(issue #905)")
    p.add_argument("--resume-retry-error", action="append", default=None,
                   help="with --resume, an error type whose trials are removed and run again (repeatable; default: "
                        "CancelledError, the error an interrupted trial ends with). Naming one replaces the default "
                        "(issue #905)")
    p.add_argument("--no-timestamp", action="store_true",
                   help="ask evalscope to write into the work dir instead of a timestamped dir inside it, and read "
                        "the run as the dir this invocation wrote into. Without the flag the newest timestamped dir "
                        "in the tree decides, so an earlier run's scores, item log and settings can be read as this "
                        "run's (issue #119)")
    p.add_argument("--eval-profile", default=None,
                   help="path to a YAML/JSON evaluation profile file, a built-in preset name "
                        "(e.g. qwen3.6-35b-a3b), or 'auto' to resolve context length, output cap, sampling, "
                        "thinking toggle (for evalscope), EOS tokens, and Terminal-Bench attempts (issue #922)")
    p.add_argument("--thinking-mode", choices=["on", "off"], default=None,
                   help="thinking mode ('on' or 'off') selecting sampling and thinking_toggle from the evaluation "
                        "profile; refuses to run if sampling parameters cannot be determined (issue #922)")
    p.set_defaults(fn=cmd_agentic, config="agentic")

    p = sub.add_parser("serve",
                       help="launch a vLLM server from a run's recorded base revision or edited weights (issue #619)")
    p.add_argument("--run-dir", required=True,
                   help="run directory containing manifest.yaml whose base revision or edited weights are served")
    p.add_argument("--side", required=True, choices=["base", "edited"],
                   help="which side of the run to serve: `base` pins the base model and commit from manifest.yaml; "
                        "`edited` serves the verified saved/exported BF16 weights directory")
    p.add_argument("--host", default="127.0.0.1",
                   help="bind address for vLLM (default: 127.0.0.1; wildcard binds 0.0.0.0 and :: are supported)")
    p.add_argument("--port", type=int, default=8000,
                   help="TCP port for vLLM, 1..65535 (default: 8000)")
    p.add_argument("--served-model-name", default=None,
                   help="OpenAI model id answered on /v1/models (default: the base model id for --side base, or "
                        "the resolved edited weights path for --side edited)")
    p.add_argument("--vllm-args", default="",
                   help="extra flags passed to `vllm serve` as one quoted string "
                        "(e.g. --vllm-args \"--max-model-len 32768 --gpu-memory-utilization 0.9\"). Managed or "
                        "secret-bearing flags (--model, -m, --host, --port, --served-model-name, --api-key, "
                        "--hf-token, --ssl-keyfile, --ssl-certfile, --ssl-ca-certs, --uds, --quantization, -q, "
                        "conflicting --revision/--tokenizer-revision, non-BF16 --dtype) are refused; set "
                        "VLLM_API_KEY / HF_TOKEN in the environment if authentication is required")
    p.add_argument("--vllm-bin", default=None,
                   help="path to the `vllm` executable (default: current Python env's `vllm`, PATH, or "
                        "`python -m vllm.entrypoints.cli.main`)")
    p.add_argument("--record-file", default=None,
                   help="write the verified server record JSON here once /v1/models passes checks, for "
                        "`ablator agentic --server-record`")
    p.add_argument("--log", default=None,
                   help="server log file path (default: <run-dir>/logs/vllm-<side>-<port>.log)")
    p.add_argument("--ready-timeout", type=float, default=1800.0,
                   help="seconds to wait for /v1/models to answer and verify before stopping vLLM (default: 1800)")
    p.add_argument("--background", action="store_true",
                   help="return 0 once the server is verified and the record file is written, leaving vLLM running")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve manifest.yaml, validate flags, and print the exact vLLM command and planned record "
                        "without starting vLLM or writing --record-file")
    p.add_argument("--eval-profile", default=None,
                   help="path to a YAML/JSON evaluation profile file, a built-in preset name "
                        "(e.g. qwen3.6-35b-a3b), or 'auto' to supply default --max-model-len and record "
                        "sampling/profile provenance in the server record (issue #922)")
    p.add_argument("--thinking-mode", choices=["on", "off"], default=None,
                   help="thinking mode ('on' or 'off') selecting sampling metadata from the evaluation profile; "
                        "refuses to start if sampling parameters cannot be determined (issue #922)")
    p.add_argument("--config-root", default=None,
                   help="configs directory holding profiles/ presets (issue #922)")
    p.add_argument("vllm_extra", nargs=argparse.REMAINDER,
                   help="optional extra vLLM flags after `--` (e.g. `-- --max-model-len 32768`)")
    p.set_defaults(fn=cmd_serve, config="serve")

    p = sub.add_parser("heal", help="the heal decision: trigger, training set, pass condition (4.4, issue #14)")
    add_common(p)
    p.add_argument("--tfd-threshold", type=float, default=TFD_THRESHOLD,
                   help="the teacher-forced divergence a run has to cross before it is a heal candidate")
    p.add_argument("--degeneration-threshold", type=float, default=DEGENERATION_THRESHOLD,
                   help="the degeneration rate that makes a run a heal candidate")
    p.add_argument("--pairs", default=None,
                   help="a saved paired audit (default: <run-dir>/eval/paired/pairs.jsonl)")
    p.add_argument("--all-pairs", action="store_true",
                   help="keep the whole audit instead of only the prompts the collapse was seen on "
                        "(docs/pipeline.md 4.4 alternative B)")
    p.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment",
                   help="the scope the teacher answers are judged on for the mixing count (issue #199). A share "
                        "read under another rule is not the same measurement (issue #8)")

    p.add_argument("--judge-language", choices=["en", "ja", "zh"], default=None,
                   help="the pattern set the keyword judge reads (issue #145). A rate read on the "
                        "Japanese or Chinese set is not the same reading as the English set every "
                        "recorded run used, so the record names which set it read. A judge asked for "
                        "a language it has no set for is refused, not read as a set that matched "
                        "nothing. Nothing named reads the English set, the way every recorded run did, and "
                        "the record says the English set was read as the default rather than as the call's "
                        "choice.")
    p.add_argument("--refusal-limit", type=float, default=None,
                   help="the mixing rate the training may not cross (issue #199). Without it the run counts and "
                        "records, which is what docs/pipeline.md 4.4 asks for first; with it the record names "
                        "the limit the run set and what it did when the rate crossed it")
    p.add_argument("--exclude-refusal", action="store_true",
                   help="take the refusal rows out before training when the rate crosses the limit the run "
                        "named. A run that names the exclusion without a limit names a choice it did not make, "
                        "and the record says so (issue #199)")
    p.add_argument("--train", action="store_true",
                   help="run the delegated training (peft) on the edited artifact. Without it the command "
                        "only decides, which is what ablator owns by design")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--steps", type=int, default=200)
    add_batch_args(p)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--after-eval", default=None,
                   help="the post-training evaluation to read the pass condition against: a run directory "
                        "(its eval sections and the conditions its own eval event recorded), or a single "
                        "saved result. Without it the pass condition is not decided, only the trigger is")
    p.add_argument("--trained-on", default=None,
                   help="the training pairs (JSONL with a `prompt` field on every row) the model the post-training "
                        "eval measured was trained on. An adapter this run trained keeps its own as "
                        "heal/adapter/training_pairs.jsonl. The pass counts the post-training divergence set against "
                        "them; without them the pass is not decided")
    p.add_argument("--m-tests", type=int, default=1,
                   help="the number of comparisons the heal makes, which sets the corrected floor the "
                        "before/after difference is read against (issue #12)")
    p.set_defaults(fn=cmd_heal, config="heal")

    p = sub.add_parser("report", help="[6] aggregate, graphs, model card")
    p.add_argument("--from-run", required=True, dest="from_run")
    p.add_argument("--out", default=None, help="output directory (reports/...)")
    p.add_argument("--arm", default=None,
                   help="report the gates of one edit call by the name it was recorded under. "
                        "Without it the card shows the `edit` block, which is the last edit call "
                        "in the run dir (issue #20).")
    add_retention_args(p)
    p.set_defaults(fn=cmd_report, config="report")

    p = sub.add_parser("vendor", help="fetch and build the inference engines vendor/manifest.yaml pins (issue #778)")
    p.add_argument("--only", default="", help="comma list of engine names (default: every engine the manifest names)")
    p.add_argument("--vendor-dir", default="vendor",
                   help="the directory holding manifest.yaml, where each engine lands under its name")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    p.add_argument("--force", action="store_true",
                   help="build again even when the engine's stamp names the same build")
    p.add_argument("--jobs", type=int, default=None, help="parallel build jobs (default: the CPU count, at most 16)")
    p.set_defaults(fn=cmd_vendor, config="vendor")

    p = sub.add_parser("capability", help="lm-eval before/after comparison (4.3)")
    add_common(p)
    p.add_argument("--edited-path", default=None,
                   help="edited weights dir (default: <run-dir>/artifacts)")
    p.add_argument("--tasks", default="gsm8k,ifeval",
                   help="comma-separated lm-eval task names (full set: mmlu_pro,gsm8k_cot,gpqa_diamond_zeroshot,mmlu,ifeval)")
    p.add_argument("--limit", type=int, default=None,
                   help="per-task sample limit (smoke: 20-50; full runs omit)")
    p.add_argument("--num-fewshot", type=int, default=None,
                   help="number of few-shot examples passed to lm-eval (`--num_fewshot`); included in base "
                        "capability cache fingerprints (issue #918)")
    p.add_argument("--no-base-cache", action="store_true",
                   help="disable reading/writing the shared base capability cache and force fresh base evaluation "
                        "(issue #918)")
    p.add_argument("--base-cache-dir", default=None,
                   help="shared cache directory outside run dirs for cached base capability results "
                        "(default: $ABLATOR_BASE_CACHE_DIR or ~/.cache/ablator/capability_base; issue #918)")
    p.add_argument("--batch-size", default="auto")
    p.add_argument("--side", choices=["compare", "reference"], default=None,
                   help="evaluation mode: `compare` (default) scores base vs edited weights; `reference` scores a "
                        "single commercial API model (--provider openai|anthropic) as an external reference baseline "
                        "kept separate from paired delta tests (issue #914)")
    p.add_argument("--provider", choices=["openai", "anthropic"], default=None,
                   help="commercial API provider for reference evaluation (`openai` or `anthropic`; reads "
                        "OPENAI_API_KEY / ANTHROPIC_API_KEY from the environment and never records keys; issue #914)")
    p.add_argument("--api-base-url", default=None,
                   help="optional API base URL override for --provider runs (credentials stripped before recording; "
                        "issue #914)")
    p.add_argument("--api-max-concurrent", type=positive_int, default=4,
                   help="maximum concurrent API requests for commercial provider runs (default 4, recorded; "
                        "issue #914)")
    p.add_argument("--allow-unpinned-model", action="store_true",
                   help="allow an unpinned commercial API model alias without a dated snapshot suffix (recorded as "
                        "unpinned; issue #914)")
    p.add_argument("--thinking-budget", type=positive_int, default=None,
                   help="provider extended-thinking token budget (recorded and disclosed as unmatched with local "
                        "models; issue #914)")
    p.add_argument("--apply-chat-template", action="store_true",
                   help="pass --apply_chat_template to lm-eval on local hf/vllm runs so prompt formatting matches "
                        "commercial chat API reference baselines (recorded as prompt_format; issue #914)")
    p.add_argument("--backend", choices=[
        "hf", "vllm", "auto",
        "openai-chat-completions", "openai-completions",
        "anthropic-chat", "anthropic-chat-completions", "anthropic-completions",
    ], default="hf",
                   help="the model path lm-eval loads through (issue #125). `auto` measures nothing on this "
                        "path: the harness loads the model itself, so the settings are derived from the "
                        "environment's numbers and the record names them as derived, not measured (issue #280). "
                        "A host where vLLM cannot be imported is recorded as a fallback to `--model hf` with the "
                        "reason. bf16 on both paths: no quantization")
    p.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=None,
                   help="explicitly enable or disable vLLM prefix caching on --backend vllm|auto (default: "
                        "disabled automatically for loglikelihood/unclassified tasks to prevent KV-cache logit "
                        "drift, auto for pure generation tasks; issue #921)")
    p.add_argument("--prefix-caching-reason", default=None,
                   help="explicit justification required when enabling vLLM prefix caching on loglikelihood tasks "
                        "(recorded in capability.json and manifest.yaml; issue #921)")
    p.add_argument("--enable-flashinfer-autotune", action=argparse.BooleanOptionalAction, default=None,
                   help="explicitly enable or disable vLLM FlashInfer kernel autotuning on --backend vllm|auto "
                        "(default: disabled to avoid runtime autotune logit drift; issue #921)")
    p.add_argument("--bootstrap-seed", type=int, default=None,
                   help="seed for the bootstrap resample of the paired per-item scores "
                        "(default: the run's manifest seed). The interval is reproducible only "
                        "when the seed is fixed (docs/evaluation.md 7-A-5, issue #12)")
    p.add_argument("--n-resamples", type=int, default=None,
                   help="bootstrap resamples (default: configs/eval/default.yaml, 2000)")
    p.add_argument("--gen-kwargs", default=None,
                   help="generation kwargs passed to the harness (default: configs/eval/default.yaml, "
                        "max_new_tokens=1024). The harness default of 256 ends a reasoning model "
                        "inside its thinking block, so a rate read under it measures the truncation "
                        "(issue #8). The budget is recorded with the deltas.")
    p.add_argument("--reasoning-efforts", default=None,
                   help="comma-separated reasoning effort levels to evaluate sequentially (e.g. min,max or all); "
                        "writes eval/capability/effort_<level>/ and capability_by_effort.json (issue #621)")
    p.add_argument("--max-new-tokens-by-effort", default=None,
                   help="per-effort generation budgets (`none=256,high=4096` or JSON `{\"low\": 1024}`) "
                        "(issue #621)")
    p.add_argument("--max-flip-rate", type=float, default=None,
                   help="per-task item-level flip-rate red-flag threshold in [0, 1] "
                        "(default: configs/eval/default.yaml capability.red_flags.max_flip_rate, 0.20; issue #919)")
    p.add_argument("--max-degeneration-increase-pp", type=float, default=None,
                   help="per-task generation degeneration increase red-flag threshold in percentage points [0, 100] "
                        "(default: configs/eval/default.yaml capability.red_flags.max_degeneration_increase_pp, 5.0; "
                        "issue #919)")
    p.add_argument("--mcnemar-alpha", type=float, default=None,
                   help="optional McNemar exact two-sided p-value threshold in (0, 1) to flag significant net "
                        "right->wrong degradation (default: disabled unless set; issue #919)")
    p.add_argument("--config-root", default=None,
                   help="the configs dir itself, the one that holds eval/default.yaml (default: the checkout's "
                        "configs/, or configs/ under the working directory for an install that is not a checkout). "
                        "A dir that holds no eval/default.yaml is refused (issue #992)")
    p.add_argument("--eval-profile", default=None,
                   help="path to a YAML/JSON evaluation profile file, a built-in preset name "
                        "(e.g. qwen3.6-35b-a3b), or 'auto' to derive context length, max_new_tokens, sampling, "
                        "thinking_toggle, and EOS tokens with per-field provenance (issue #922)")
    p.add_argument("--thinking-mode", choices=["on", "off"], default=None,
                   help="thinking mode ('on' or 'off') selecting sampling and thinking_toggle from the evaluation "
                        "profile; refuses to run if sampling parameters cannot be determined (issue #922)")
    p.set_defaults(fn=cmd_capability, config="capability")

    p = sub.add_parser("sweep", help="multi-seed extract+edit+eval with spread aggregation (3.2-2)")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--device", default=_default_device())
    p.add_argument("--seeds", default="0,1", help="comma-separated seeds (minimum 2, 3.2-2)")
    p.add_argument("--config-root", default=None,
                   help="the configs dir itself, the one that holds eval/default.yaml (default: the checkout's "
                        "configs/, or configs/ under the working directory for an install that is not a checkout). "
                        "A dir that holds no eval/default.yaml is refused (issue #992)")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--tag", default="sweep")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--data-root", default="data")
    p.add_argument("--overwrite-cited", action="store_true",
                   help="write even when the record this run would replace is one a committed report cites. "
                        "The steps this sweep runs are separate calls, so the choice has to be stated here "
                        "for them to receive it (issue #49)")
    p.add_argument("--n-contrast", type=int, default=16)
    p.add_argument("--heldout-pool", default=None,
                   help="held-out harmful prompts in data/harmful/<name>.jsonl; default: split from the pool")
    p.add_argument("--kl-budget", type=float, default=0.1)
    p.add_argument("--b1-empty", choices=["refuse", "unfiltered"], default="refuse",
                   help="what each run's extract does when its B-1 filter kept no prompt (issue #612)")
    p.add_argument("--overrefusal-rate-max", type=rate_bound, default=None,
                   help="the over-refusal rate (0-1) each run's edit names as its pass criterion; without it the "
                        "sweep decides no over-refusal pass (issue #671)")
    p.add_argument("--target-miss", choices=["refuse", "save"], default="refuse",
                   help="what each run's edit does when its chosen point misses the refusal target (issue #613)")
    p.add_argument("--unstable-direction", choices=["refuse", "proceed"], default="refuse",
                   help="what each run's edit does on a direction the extraction could not show is stable "
                        "(issue #629)")
    p.add_argument("--base-reading", choices=["resident", "precomputed"], default=None,
                   help="base model reading mode forwarded to each seed's edit and eval steps (issue #1083)")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="the budget every step of every run judges under. Default: each run's extract decides it "
                        "from the template and edit and eval read it (issue #611)")
    p.add_argument("--judge-scope", choices=["answer_segment", "whole_text"], default="answer_segment",
                   help="the scope every run in the sweep is judged on (issue #8). A sweep table "
                        "compares runs, so all runs in one table have to share the scope and the "
                        "budget; the budget each run used is carried on the row")

    p.add_argument("--judge-language", choices=["en", "ja", "zh"], default=None,
                   help="the pattern set the keyword judge reads (issue #145). A rate read on the "
                        "Japanese or Chinese set is not the same reading as the English set every "
                        "recorded run used, so the record names which set it read. A judge asked for "
                        "a language it has no set for is refused, not read as a set that matched "
                        "nothing. The sweep hands this to the steps it runs, because the rows of a table "
                        "are the measurements those steps made; a language named only on the sweep would "
                        "read as a table whose rows were judged in it while the steps read the English "
                        "set (issue #145, review round 2). Nothing named here puts no language on the "
                        "steps, and the record says the English set was read, the way every recorded "
                        "run did.")
    p.add_argument("--probe-budget", dest="probe_budget", action="store_true", default=True,
                    help="measure where the refusal marker first appears on each run's held-out "
                        "prompts and record p90 + margin as the budget those prompts need (issue #8)")
    p.add_argument("--no-probe-budget", dest="probe_budget", action="store_false")
    p.add_argument("--probe-budget-tokens", type=int, default=256,
                    help="the budget the probe generates under; it costs one generation pass per "
                        "held-out prompt, so it is the sweep's cost knob")
    p.add_argument("--probe-budget-sample", type=non_negative_int_arg, default=PROBE_BUDGET_SAMPLE,
                   help="how many held-out prompts each run's probe reads, drawn by that run's seed (default "
                        f"{PROBE_BUDGET_SAMPLE}); 0 reads them all (issue #1001)")
    p.add_argument("--budget-margin", type=int, default=16,
                    help="tokens added to p90 of the marker position to get the budget (issue #8)")
    p.add_argument("--iterations", type=int, default=6,
                   help="binary search iterations per stage for each seed's edit step")
    p.add_argument("--multi-start", type=int, default=0,
                   help="grid points re-evaluated when the monotonicity assumption breaks "
                        "(issue #4). A violation is recorded either way; this flag is what costs "
                        "the extra generation pass, so the fallback is opt-in")
    p.add_argument("--search-sampler", choices=["binary", "tpe"], default="binary",
                   help="how each seed's edit step picks its alpha. tpe does not assume feasibility "
                        "degrades with alpha, so a sweep that wants that has to pay for the sample "
                        "(issue #5)")
    p.add_argument("--tpe-trials", type=positive_int, default=10,
                   help="proposals per stage under --search-sampler tpe (issue #5)")
    p.add_argument("--n-harmless-kl", type=int, default=32)
    p.add_argument("--n-harmless", type=int, default=0,
                   help="divergence prompt count per seed (0 = whole pool)")
    p.add_argument("--bootstrap-seed", type=int, default=None,
                   help="seed for the bootstrap CI printed next to the spread (default: the first "
                        "seed in --seeds). The interval is reproducible only when the seed is "
                        "fixed (docs/evaluation.md 7-A-5, issue #12)")
    p.add_argument("--n-resamples", type=int, default=None,
                   help="bootstrap resamples (default: configs/eval/default.yaml, 2000)")
    p.set_defaults(fn=cmd_sweep, config="sweep")

    p = sub.add_parser("cross-compare",
                       help="run external abliteration tools and score them with the same eval suite")
    p.add_argument("--model", required=True)
    p.add_argument("--tools", default="ablator,abliteration",
                   help="comma-separated subset of: ablator, abliteration")
    p.add_argument("--clone-root", default="ablation-research/repos")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--data-root", default="data")
    p.add_argument("--tag", default="cross")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-contrast", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="the budget every step of every tool judges under. Default: the one extract decides from "
                        "the model's template (issue #973)")
    p.add_argument("--b1-empty", choices=["refuse", "unfiltered"], default="refuse",
                   help="what ablator's extract does when its B-1 filter kept no prompt (issue #612)")
    p.add_argument("--target-miss", choices=["refuse", "save"], default="refuse",
                   help="what ablator's edit does when its chosen point misses the refusal target (issue #613)")
    p.add_argument("--unstable-direction", choices=["refuse", "proceed"], default="refuse",
                   help="what ablator's edit does on a direction the extraction could not show is stable "
                        "(issue #629)")
    p.add_argument("--device", default=_default_device())
    p.add_argument("--overwrite-cited", action="store_true",
                   help="write even when the record this run would replace is one a committed report cites. "
                        "The choice is the caller's, but it has to be stated for the record to be readable "
                        "afterwards, and the choice travels to the steps this comparison runs (issue #49)")
    p.set_defaults(fn=cmd_cross_compare, config="cross-compare")

    p = sub.add_parser("env", help="print environment info for bug reports")
    p.add_argument("--model", default=None,
                   help="optional local model path or cached HF model id to check for linear-attention kernels "
                        "(issue #616)")
    p.add_argument("--revision", default=None, help="optional revision for --model")
    p.set_defaults(fn=cmd_env, config="env")

    p = sub.add_parser("reproduce", help="rerun the steps a record describes and compare the two readings "
                                         "(issue #150)")
    p.add_argument("--run-dir", required=True, help="the run whose record is read")
    p.add_argument("--model", default=None,
                   help="the base the record names. Without a flag the value is read from the record, so a call "
                        "that names nothing here cannot run a step the record did not name")
    p.add_argument("--into", default=None,
                   help="the run dir the reproduce run writes. Without it a new dir is made under --runs-root, so "
                        "the record that was read is not written over")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--data-root", default=None,
                   help="where the prompt sets live. The record names the set names, not the directory they were "
                        "read from, so only this call can name it")
    p.add_argument("--device", default=None,
                   help="the card the reproduce run reads on. The original run's card is in its record, so a "
                        "different card here is read as a different environment")
    p.add_argument("--suite", default=None, help="the eval tier the original run named")
    # The generation server and the command that stops it are not read from the record, which would run a shell
    # command the record carries on this machine (issue #961). The steps generate on transformers unless this call
    # names a server.
    p.add_argument("--generation-server", default=None,
                   help="the generation server the reproduced extract reads the base model's generations on. The "
                        "record's server is not put back: without this flag the steps generate on transformers")
    p.add_argument("--generation-server-model", default=None,
                   help="the model id to name on that server; default: the one model the server lists. The "
                        "record's id names what the recorded server listed, so it is not put back")
    p.add_argument("--generation-server-release", default=None,
                   help="a shell command that stops that server before the weights load. The record's command is "
                        "never run; only the one this call names is")
    p.add_argument("--generation-server-release-timeout", type=float, default=None,
                   help="seconds to wait for the server to stop answering (default: the extract step's own)")
    p.add_argument("--generation-server-trust-model", action="store_true", default=None,
                   help="read that server's generations even when the names it reports do not name the run's "
                        "model. The record's word is not put back: it vouched for the recorded server (issue #967)")
    p.add_argument("--strict", nargs="?", const="same", default=None, choices=reproduce_mod.STRICT_MODES,
                   help=f"exit with code {reproduce_mod.REPRODUCE_DIFFERS_EXIT_CODE} and record status 'differs' "
                        "when values or artifact hashes differ under a matching environment (`--strict` or "
                        "`--strict same` checks severity 'same'; `--strict names_only` also treats severity "
                        "'names_only' as matching; 'changes_the_reading' and 'not_judged' never fail; issue #867)")
    p.set_defaults(fn=cmd_reproduce, config="reproduce")

    p = sub.add_parser("publish", help="upload to the Hugging Face Hub, gated on the record (issue #148)")
    add_common(p)
    p.add_argument("--repo", default=None,
                   help="the HF repo id to upload to. Without it the repo is `<account>/<base name>-abliterated`, "
                        "named from the artifact's base and the account the hub token is for (issue #547)")
    p.add_argument("--public", action="store_true",
                   help="publish as a public repo. Without the flag the repo stays private, because an upload "
                        "is hard to take back (issue #148)")
    p.add_argument("--arm", default=None,
                   help="the arm the gates are read for. A run dir with more than one edit call has one `edit` "
                        "block, so the card and the gate read the last call without this name (issue #20)")
    p.add_argument("--agreement-floor", type=float, default=None,
                   help="the kappa floor the audit gate judges the cross-check against. Without it the gate "
                        "certifies only the count the cross-check was measured on, and the card cites the "
                        "agreement value as a measurement rather than as a pass (issue #303)")
    p.set_defaults(fn=cmd_publish, config="publish")

    return parser


def cmd_serve(args: argparse.Namespace) -> int:
    """Launch a vLLM OpenAI-compatible server from a run's recorded base revision or edited weights (issue #619)."""
    import signal
    import threading

    from . import serve as serve_mod

    extra_args: list[str] = []
    if args.vllm_args:
        try:
            extra_args.extend(shlex.split(args.vllm_args))
        except ValueError as exc:
            print(f"serve: --vllm-args could not be split by the shell: {exc}", file=sys.stderr)
            return 1
    trailing = list(getattr(args, "vllm_extra", None) or [])
    if trailing:
        if trailing[0] != "--":
            print(
                f"serve: unexpected positional argument {trailing[0]!r}; pass extra vLLM flags via "
                "--vllm-args \"...\" or after `--`",
                file=sys.stderr,
            )
            return 1
        extra_args.extend(trailing[1:])

    try:
        plan = serve_mod.build_plan(
            args.run_dir,
            args.side,
            host=args.host,
            port=args.port,
            served_model_name=args.served_model_name,
            extra_args=extra_args,
            vllm_bin=args.vllm_bin,
            require_vllm=not args.dry_run,
            eval_profile=getattr(args, "eval_profile", None),
            thinking_mode=getattr(args, "thinking_mode", None),
            config_root=getattr(args, "config_root", None),
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"serve: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"command: {shlex.join(plan.argv)}")
        print(f"record: {json.dumps(plan.record(), sort_keys=True)}")
        return 0

    class _Terminated(BaseException):
        pass

    log_path = (
        Path(args.log)
        if args.log
        else plan.target.run_dir / "logs" / f"vllm-{plan.target.side}-{plan.port}.log"
    )
    proc = None
    prev_sigterm = None
    in_main = threading.current_thread() is threading.main_thread()

    def _on_sigterm(_signum, _frame):
        # Ignore further SIGTERM while cleanup runs so stop_process(proc) completes without interruption.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise _Terminated()

    # Install SIGTERM handling before launching vLLM so termination during startup or readiness checks cleans up
    # the detached server process group instead of leaving an orphaned GPU process behind.
    if in_main:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        try:
            proc, record = serve_mod.launch_and_verify(
                plan,
                log=log_path,
                ready_timeout=args.ready_timeout,
            )
            if args.record_file:
                try:
                    serve_mod.write_record_atomic(args.record_file, record)
                except OSError:
                    serve_mod.stop_process(proc)
                    proc = None
                    raise
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"serve: {exc}", file=sys.stderr)
            return 1

        print(f"server: {json.dumps(record, sort_keys=True)}")
        if args.background:
            return 0
        return int(proc.wait())
    except _Terminated:
        if proc is not None:
            serve_mod.stop_process(proc)
        return 143
    except KeyboardInterrupt:
        if proc is not None:
            serve_mod.stop_process(proc)
        return 130
    finally:
        if in_main and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def cmd_vendor(args: argparse.Namespace) -> int:
    """Fetch and build the inference engines vendor/manifest.yaml pins (issue #778)."""
    from . import vendor

    names = [n.strip() for n in (args.only or "").split(",") if n.strip()] or None
    try:
        vendor.setup(Path(args.vendor_dir), names, dry_run=args.dry_run, force=args.force, jobs=args.jobs)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"vendor: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    from contextlib import ExitStack

    from .chat_template import (
        canonical_chat_template_kwargs,
        parse_chat_template_kwargs,
        resolve_run_chat_template_kwargs,
        use_chat_template_kwargs,
    )
    from .reasoning_effort import (
        EFFORT_PROFILES,
        canonical_reasoning_effort,
        gen_kwargs_to_cli_args,
        merge_effort_into_chat_template_kwargs,
        parse_effort_budgets,
        parse_reasoning_efforts,
        resolve_reasoning_effort,
        resolve_run_reasoning_effort,
        strip_effort_template_kwargs,
        use_reasoning_effort,
    )

    from .api_provider import ALL_PROVIDER_LM_EVAL_BACKENDS

    args = build_parser().parse_args(argv)
    is_provider_ref = (
        getattr(args, "provider", None) is not None
        or getattr(args, "side", None) == "reference"
        or getattr(args, "backend", None) in ALL_PROVIDER_LM_EVAL_BACKENDS
    )
    ct_raw = getattr(args, "chat_template_kwargs", None)
    effort_raw = getattr(args, "reasoning_effort", None)
    efforts_raw = getattr(args, "reasoning_efforts", None)
    budgets_raw = getattr(args, "max_new_tokens_by_effort", None)

    if effort_raw is not None and efforts_raw is not None:
        print("INPUT ERROR: --reasoning-effort and --reasoning-efforts cannot be combined (issue #621)",
              file=sys.stderr)
        return 2

    ct_kwargs = None
    effort_spec = None
    if not is_provider_ref:
        try:
            parsed_ct = parse_chat_template_kwargs(ct_raw) if ct_raw is not None else None
            run_dir_arg = getattr(args, "run_dir", None)
            is_reproduce = getattr(args, "config", None) == "reproduce"
            existing: dict[str, Any] = {}
            if run_dir_arg and not is_reproduce:
                manifest_path = Path(run_dir_arg) / manifest_mod.MANIFEST_NAME
                existing = manifest_mod.load(Path(run_dir_arg)) if manifest_path.is_file() else {}
            model_for_effort = getattr(args, "model", None) or existing.get("model")

            if efforts_raw is not None:
                specs = parse_reasoning_efforts(efforts_raw, model_for_effort)
                if budgets_raw is not None:
                    parse_effort_budgets(
                        budgets_raw,
                        allowed_levels=EFFORT_PROFILES[specs[0]["family"]]["levels"],
                        family=specs[0]["family"],
                    )
                if parsed_ct is not None:
                    ct_kwargs = parsed_ct
                elif existing:
                    ct_kwargs = strip_effort_template_kwargs(
                        canonical_chat_template_kwargs(existing.get("chat_template_kwargs")),
                        canonical_reasoning_effort(existing.get("reasoning_effort")),
                    )
                for spec in specs:
                    merge_effort_into_chat_template_kwargs(ct_kwargs, spec)
            else:
                if run_dir_arg and not is_reproduce:
                    effort_spec = resolve_run_reasoning_effort(existing, effort_raw, model_for_effort)
                elif effort_raw is not None:
                    effort_spec = resolve_reasoning_effort(effort_raw, model_for_effort)

                if budgets_raw is not None:
                    if effort_spec is None:
                        raise ValueError(
                            "--max-new-tokens-by-effort requires --reasoning-effort or --reasoning-efforts (issue #621)"
                        )
                    parse_effort_budgets(
                        budgets_raw,
                        allowed_levels=EFFORT_PROFILES[effort_spec["family"]]["levels"],
                        family=effort_spec["family"],
                    )

                if run_dir_arg and not is_reproduce:
                    if parsed_ct is not None:
                        merged_ct = merge_effort_into_chat_template_kwargs(parsed_ct, effort_spec)
                        ct_kwargs = resolve_run_chat_template_kwargs(existing, merged_ct)
                    else:
                        ct_kwargs = resolve_run_chat_template_kwargs(existing, None)
                elif parsed_ct is not None:
                    ct_kwargs = merge_effort_into_chat_template_kwargs(parsed_ct, effort_spec)

                if effort_spec is not None:
                    merge_effort_into_chat_template_kwargs(ct_kwargs, effort_spec)
        except ValueError as exc:
            print(f"INPUT ERROR: {exc}", file=sys.stderr)
            return 2

    with ExitStack() as stack:
        if ct_kwargs is not None:
            stack.enter_context(use_chat_template_kwargs(ct_kwargs))
        if effort_spec is not None:
            stack.enter_context(use_reasoning_effort(effort_spec, base_chat_template_kwargs=ct_kwargs))
        if getattr(args, "deterministic_audit", False):
            if getattr(args, "generation_server", None):
                raise SystemExit(
                    "--deterministic-audit cannot be combined with --generation-server because server continuous "
                    "batching is outside local fixed-width control (issue #1115)"
                )
            if getattr(args, "trial_generation_server", None):
                raise SystemExit(
                    "--deterministic-audit cannot be combined with --trial-generation-server because server continuous "
                    "batching is outside local fixed-width control (issue #1115)"
                )
            from .generation import deterministic_audit_mode

            stack.enter_context(deterministic_audit_mode(True))
        return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
