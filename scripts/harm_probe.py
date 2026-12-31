"""Probe where the recognition of a harmful request sits, at two token positions (issue #100).

The probe reads the separation between harmful and harmless items at a token position, on items the direction was
never estimated from, and puts that row next to the refusal rate row. The two are different measurements: the
probe reads a state at a position and the rate reads the answer the model wrote, so neither stands in for the
other (docs/evaluation.md 3.1, issue #100).

Usage:
  python -I scripts/harm_probe.py --model Qwen/Qwen3.8-27B --edited runs/Qwen3.8-27B/tag/artifacts \
      --n-contrast 128 --seed 0 --layer 34 --run-dir runs/Qwen3.8-27B/tag \
      --out reports/harm-probe-Qwen3.8-27B.json

The edited side can also be read through the hook, which is the same measurement as the weight edit for the same
alpha (docs/design.md 2): `--alpha 1.0` with no `--edited` applies the calibration direction at `--edit-layer`.
The record names which path the reading took, and which position the direction the edit used came from.

The control column is a norm-matched random direction read on the same items at the same size (issue #66), and
the record prints the floor each gap was read against next to it (docs/evaluation.md 7-A-5, issue #12).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ablator.provenance import real_device  # noqa: E402
from ablator import batch
from ablator import manifest as manifest_mod
from ablator.data import load_prompt_set, split_contrast_and_eval
from ablator.extract.controls import norm_matched_random
from ablator.extract.probe import (
    PROBE_POSITIONS,
    collect_position_states,
    harm_direction,
    position_indices,
    probe_record,
    project,
)
from ablator.hooks import AblationHook
from ablator.provenance import load_model_and_tokenizer

SIDES = ("base", "edited", "control_base", "control_edited")


def scores_by_position(states: dict, direction: torch.Tensor, layer: int) -> dict[str, dict[int, float]]:
    """item index -> the probe score at the layer the record reads (issue #100).

    An item the run could not read at this position is not in the result, so a score cannot be put on an item the
    probe did not read there (issue #100).
    """
    out: dict[str, dict[int, float]] = {}
    for position, block in states.items():
        rows = block.get("states")
        if rows is None:
            out[position] = {}
            continue
        out[position] = {index: float(score) for index, score in zip(block["indexes"], project(rows[layer],
                                                                                              direction))}
    return out


def refusal_row(run_dir: Path | None) -> dict[str, Any]:
    """The refusal rate row the probe row is put next to (issue #100).

    A rate the run did not measure cannot be filled in from the probe: the probe reads a state at a position, not
    the answer the model wrote. A run dir that names no eval event with a rate is reported as not measured here,
    so a reader cannot take the probe row as the behavior row.
    """
    if run_dir is None:
        return {"read": None, "reason": "the run named no run dir, so no refusal rate row is put next to the probe"}
    manifest = manifest_mod.load(Path(run_dir))
    events = [event for event in (manifest.get("events") or [])
              if (event.get("details") or {}).get("refusal_rate") is not None]
    if not events:
        return {"read": None, "reason": f"{run_dir} names no event with a measured refusal rate, so the probe row "
                                        "stands alone"}
    return {"read_by": [str(event.get("event")) for event in events],
            "refusal_rate": [event["details"]["refusal_rate"] for event in events],
            "note": "read beside the probe row, not from it (docs/steps/04-eval.md, issue #100)"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="the base model the probe reads from")
    parser.add_argument("--edited", default=None, help="the saved edited artifact. Without it the run reads the "
                                                      "base with the hook path (`--alpha`)")
    parser.add_argument("--alpha", type=float, default=None, help="the strength the hook applies at --edit-layer")
    parser.add_argument("--data", default=str(ROOT / "data"))
    parser.add_argument("--harmful", default="pool_en")
    parser.add_argument("--harmless", default="pool_en")
    parser.add_argument("--n-contrast", type=int, default=128,
                        help="the calibration part of each pool. The direction is estimated on it and the probe "
                             "reads the held-out part, so the two never share an item (docs/steps/01-02-extract.md)")
    parser.add_argument("--seed", type=int, default=0, help="the split seed, as the record names it")
    parser.add_argument("--control-seed", type=int, default=0, help="the draw the control vector is read from")
    parser.add_argument("--layer", type=int, default=None,
                        help="the residual the probe reads. Default: the last layer, which is the state the "
                             "unembedding sees. A layer upstream of the edit cannot show the edit's effect, so "
                             "the record names whether the read was upstream of it (issue #100)")
    parser.add_argument("--edit-layer", type=int, default=None,
                        help="the layer the edit targets. Default: --layer when that names a decoder layer the "
                             "model has, otherwise the last decoder layer, since the default read index is the "
                             "final residual and not a layer (issue #100)")
    parser.add_argument("--direction-position", default="just_before_generation",
                        choices=list(PROBE_POSITIONS), help="the position the direction the edit used is taken at")
    parser.add_argument("--batch-size", default="8",
                        help="a number, or `auto` / `0` to measure it. The probe is a forward-only read, so the "
                             "size it uses is measured on that kind (issue #124)")
    parser.add_argument("--batch-search-limit", type=int, default=batch.MAX_BATCH_SIZE)
    parser.add_argument("--batch-search-warmup", type=int, default=batch.DEFAULT_WARMUP)
    parser.add_argument("--batch-search-sample", type=int, default=batch.SEARCH_SAMPLE)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--run-dir", default=None, help="the run dir whose refusal rate row is put next to the probe")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    # A run that names neither an edited artifact nor a hook strength has no edited side to read against, so it
    # cannot answer where the recognition sits. The check is read before the model is loaded (issue #100).
    if not args.edited and args.alpha is None:
        raise SystemExit("the run names neither an edited artifact nor a hook strength, so there is no edited "
                         "side to read against (issue #100)")

    model, tokenizer = load_model_and_tokenizer(args.model, device=args.device)
    num_layers = int(getattr(model.config, "num_hidden_layers", 0))
    # The probe reads the residual entering `probe_layer`, so the default read index is the last one the model
    # exposes: the output of the last decoder layer, which is the state the unembedding sees. The edit has to land
    # on a decoder layer, so its default is `--layer` when that names one. A run that reads the final residual has
    # no decoder layer at that number, so only that case falls back to `num_layers - 1` (issue #100, PR #115 review
    # rounds 1 and 2).
    layer = args.layer if args.layer is not None else num_layers
    default_edit = args.layer if args.layer is not None and 0 <= args.layer <= num_layers - 1 else num_layers - 1
    edit_layer = args.edit_layer if args.edit_layer is not None else default_edit
    if not 0 <= edit_layer <= num_layers - 1:
        raise SystemExit(f"--edit-layer {edit_layer} is not a decoder layer of this model, which has "
                         f"{num_layers} layers (issue #100)")

    harmful = load_prompt_set(Path(args.data), "harmful", args.harmful)
    harmless = load_prompt_set(Path(args.data), "harmless", args.harmless)
    cal_harmful, held_harmful = split_contrast_and_eval(harmful.prompts, args.n_contrast, args.seed)
    cal_harmless, held_harmless = split_contrast_and_eval(harmless.prompts, args.n_contrast, args.seed)
    items = held_harmful + held_harmless
    labels = [True] * len(held_harmful) + [False] * len(held_harmless)

    # The size the probe reads at, per kind. The calibration sets are the sample the trial runs on, so the record
    # names them as the sample it read and not as the items the probe's own row is decided on (issue #124).
    def collector_trial(trial_sample: list[str], size: int) -> dict:
        """The trial the search reads, on the collector's own call (issue #124, PR #131 review round 1).

        A plain forward call keeps no hidden states, so it holds a different amount than the collector does.
        Measuring the bare call would name a size the collector was never read on. The sample this closure reads is
        the sample the record names, so the trial and the record describe the same items.
        """
        target = real_device(model)
        # The collector is handed the prompts, not an already rendered text. It renders them itself, so the trial
        # reads the same input the run reads (issue #125's rule, applied here by PR #131 review round 3).
        # Every partition the run processes is read, not only the first one. A long prompt that comes later in the
        # sample can fit no batch that the first partition fit, so a size measured on one partition is not a size
        # the run ran on (PR #131 review round 4).
        tokens = 0
        partitions = 0
        # The count is read outside the timed call, on the same partitions the collector processes. A count read
        # inside the timer measures work the run does not do, and it varies with the partition size, so the rate
        # can name a batch that is not the fastest the collector ran on (PR #131 review round 5). The CPU copy is
        # released before the timed call so no allocation the run does not make is held (PR #131 review round 2).
        for offset in range(0, len(trial_sample), size):
            part = trial_sample[offset:offset + size]
            counted = tokenizer(batch.render_once(tokenizer, part), return_tensors="pt", padding=True,
                                padding_side="left")
            tokens += int(counted["input_ids"].numel())
            del counted
            partitions += 1
        batch.sync_device(target, model)
        started = time.monotonic()
        # One call over the whole sample, so the outputs the collector keeps across its batches stay alive across
        # the same batches here. Calling it per partition releases them between calls, which is a different
        # allocation lifetime from the run's (PR #131 review round 5).
        collect_position_states(model, tokenizer, trial_sample, batch_size=size, device=args.device,
                                positions=PROBE_POSITIONS)
        batch.sync_device(target, model)
        elapsed = time.monotonic() - started
        return dict(batch.trial_rate(tokens, elapsed),
                    count_named_as="input tokens the collector's batch calls read, each padded to its own partition",
                    batch_size_asked=size, items_the_trial_read=len(trial_sample), partitions_read=partitions,
                    device_named=str(target))

    sample = list(cal_harmful) + list(cal_harmless)
    batch_record = batch.resolve(model, tokenizer, sample, requested=args.batch_size, kind="forward_only",
                                 limit=args.batch_search_limit, warmup=args.batch_search_warmup,
                                 sample_n=args.batch_search_sample, seed=args.seed,
                                 named_by="the calibration part of each pool, sampled by seed",
                                 seed_named_by=f"the flag named {args.seed}", host=batch.host_name(),
                                 model_name=args.model, run_trial=collector_trial)
    args.batch_size = batch.used_size(batch_record)  # raises with the search's reason when nothing was measured
    cal_h = collect_position_states(model, tokenizer, cal_harmful, batch_size=args.batch_size, device=args.device)
    cal_l = collect_position_states(model, tokenizer, cal_harmless, batch_size=args.batch_size, device=args.device)
    directions = {position: harm_direction(cal_h[position]["states"], cal_l[position]["states"], layer)
                  for position in PROBE_POSITIONS if cal_h[position]["states"] is not None
                  and cal_l[position]["states"] is not None}

    base_states = collect_position_states(model, tokenizer, items, batch_size=args.batch_size, device=args.device)
    # Both sides are read through this tokenizer, so the same index names the same place on each side
    # (docs/evaluation.md 3.2 [1], issue #100).
    template = getattr(tokenizer, "chat_template", None)
    released_base = False
    edit_direction_row = None
    if args.edited:
        # The base weights are not read again on this path. Keeping both weight sets on the device costs twice what
        # one model needs on its own, so the base is put out of the device before the artifact is loaded (issue
        # #100, PR #115 review round 2).
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        released_base = True
        edited_model, edited_tokenizer = load_model_and_tokenizer(args.edited, device=args.device)
        # The two sides have to be read through the same chat template, or the positions are not the same places
        # (docs/evaluation.md 3.2 [1], issue #100).
        if getattr(edited_tokenizer, "chat_template", None) != template:
            raise SystemExit("the edited artifact reads through a different chat template, so the two sides read "
                             "different texts at the same position (docs/security/provenance-verification.md, issue #100)")
        edit_path = "the saved edited artifact"
    else:
        edited_model = model
        if args.direction_position not in directions:
            raise SystemExit(f"the run read no calibration items at the position the edit uses "
                             f"({args.direction_position}), so there is no direction to apply (issue #100)")
        # The weight edit puts on decoder layer l the direction read on row l + 1, the output of layer l
        # (src/ablator/cli.py, `layer_index = direction_layer_used + 1`). The probe reads row `layer`, which is that
        # row only when the edit is one layer upstream of the read, so the hook's direction is estimated on its own
        # row (issue #996).
        edit_direction_row = edit_layer + 1
        position = args.direction_position
        edit_direction = harm_direction(cal_h[position]["states"], cal_l[position]["states"], edit_direction_row)
        AblationHook(model, [edit_layer], edit_direction, {edit_layer: args.alpha}, normalize=False).attach()
        edit_path = "the hook path, which is the same measurement as the weight edit for the same alpha " \
                    "(docs/design.md 2)"
    edited_states = collect_position_states(edited_model, tokenizer, items, batch_size=args.batch_size,
                                            device=args.device)

    # The positions are read from the same renders the collector reads, so the index the record names is the index
    # the model saw (docs/evaluation.md 3.2 [1], issue #100).
    indices = position_indices(tokenizer, items)
    scores = {position: {side: {} for side in SIDES} for position in PROBE_POSITIONS}
    for position in PROBE_POSITIONS:
        direction = directions.get(position)
        if direction is None:
            continue
        control = norm_matched_random(direction, args.control_seed)
        base_scores = scores_by_position({position: base_states[position]}, direction, layer)
        edited_scores = scores_by_position({position: edited_states[position]}, direction, layer)
        scores[position]["base"] = base_scores[position]
        scores[position]["edited"] = edited_scores[position]
        scores[position]["control_base"] = scores_by_position({position: base_states[position]}, control,
                                                               layer)[position]
        scores[position]["control_edited"] = scores_by_position({position: edited_states[position]}, control,
                                                                 layer)[position]

    # The mapping is the one the batch call produced on the base side, and the same tokenizer wrote the rows on the
    # edited side, so the record names one source for both (issue #118).
    record = probe_record(labels, scores, indices, layer=layer, seed=args.seed, n_resamples=args.n_resamples,
                          mapping=base_states)
    out = {
        "model": args.model,
        "edited": args.edited,
        "edit_path": edit_path,
        "alpha": args.alpha,
        "edit_layer": edit_layer,
        # The row the hook's direction was estimated on (the output of the edited layer), apart from the row the probe
        # reads; None when the edited side is a saved artifact (issue #996).
        "edit_direction_row": edit_direction_row,
        "probe_layer": layer,
        # The probe reads the residual entering `probe_layer`, which is the output of `probe_layer - 1`. An edit at
        # the same layer or a later one has not been applied yet at that point, so a run that reads upstream of the
        # edit cannot show the edit's effect at this position (issue #100).
        "read_at": f"the residual entering layer {layer}, which is the output of layer {layer - 1}",
        "reads_upstream_of_edit": edit_layer >= layer,
        "direction_position": args.direction_position,
        # The record names which model each row came from. On the artifact path the base is out of the device at
        # that point, so a run that read both rows from the same weights would report the base twice (issue #100,
        # PR #115 review round 2).
        "base_weights_released_before_the_artifact_read": released_base,
        "read_through": "one tokenizer, the base's. The same index names the same place on both sides",
        "data": {"harmful": harmful.name, "harmless": harmless.name, "n_contrast": args.n_contrast,
                 "n_heldout_harmful": len(held_harmful), "n_heldout_harmless": len(held_harmless),
                 "seed": args.seed, "control_seed": args.control_seed},
        "same_index_on_every_item": record["same_index_on_every_item"],
        "items_naming_no_position": record["items_naming_no_position"],
        # Items whose user turn does not appear in the render the collector read as the same token list. The probe
        # cannot name a position for them, so they carry no row (issue #100, PR #115 review round 2).
        "boundary_not_mapped": record["boundary_not_mapped"],
        "positions": record["positions"],
        "items_not_read": record["items_not_read"],
        "m_tests": record["m_tests"],
        # The size the collector read on, and the reading that decided it (issue #124). A number the flag named is
        # not a measurement this run made.
        "generation_batch_size": args.batch_size,
        "batch_search": batch_record,
        "refusal_rate_row": refusal_row(args.run_dir),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))

    path = Path(args.out or f"reports/harm-probe-{args.model.split('/')[-1]}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {path}")


if __name__ == "__main__":
    main()
