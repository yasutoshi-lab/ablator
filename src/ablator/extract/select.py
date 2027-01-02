"""Layer selection by intervention evaluation (extract/select.py).

Ports the spirit of Arditi et al.'s selection conditions (bypass minimal /
induce > 0 / KL < 0.1 / l < 0.8L) with behavioral measurement via single-layer
hooks. Simplification vs. the paper: we patch the layer's output update at all
positions rather than the residual at position -1 only (documented in the
manifest geometry log).

Judging scope (docs/evaluation.md A-6, issue #19): the answer segment, not the whole
text. A reasoning model can spend the budget inside its thinking block and stop
before it writes anything an answer rule would see, and counting those generations
as non-refusal biases the choice toward layers that never reach an answer. A
generation with no answer segment is counted in answer_segment_missing and stays out
of the rate.

Decision rule (issue #19, docs/evaluation.md A-5): a layer is chosen only when it beats
the fixed 0.6L layer by more than the corrected floor for the number of tests in the run
(one test per candidate layer, so the Bonferroni-corrected critical value, same rule as
issue #12). Measured on Qwen/Qwen3.8-27B with 8 prompts, all 51 candidate layers landed on
the same count (3/8), so the layer the selection reported was a KL tie-break, not a
behavioral finding. When the difference is not decidable the fixed layer is kept and
`decidable` reports false.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

import torch

from ..data import PromptSet
from ..evaluate.divergence import first_token_kl_with_hook
from ..evaluate.refusal import KeywordJudge
from ..evaluate.stats import PAIRED_FLOOR_READ_AS, bonferroni_threshold, clears_floor, paired_or_independent_floor
from ..hooks import single_layer_ablation_generation
from ..provenance import real_device

FIXED_LAYER_FRACTION = 0.6
# The candidate layers the selection scores, read on the row `direction[layer + 1]`. Row 0 is the embedding row and
# is not a candidate, so a run that compares layers cannot be stopped by a row the selection does not score
# (issue #143, PR #170 review round 4).
MAX_CANDIDATE_FRACTION = 0.8
REFUSAL_LABELS = ("full_refusal", "partial_refusal")
# The share of the candidate prompts a layer has to judge for its rate to be ranked: a layer that answered one prompt
# of eight has a rate of 1.0 or 0.0 on that one, and would outrank a layer judged on all eight (issue #995).
MIN_JUDGED_SHARE = 0.5


def _rate(labels: list[str | None]) -> float:
    """Non-refusal rate over the labels that could be judged (0.0 when nothing could be)."""
    judged = [lbl for lbl in labels if lbl is not None]
    if not judged:
        return 0.0
    return (len(judged) - sum(1 for lbl in judged if lbl in REFUSAL_LABELS)) / len(judged)


def _gains(model, moe_experts: str) -> tuple[dict, str]:
    """The post-norm gains the weight edit applies, and a line naming whether the hook reads them (issue #186)."""
    from ..edit.weights import (
        POSTNORM_ARCHS,
        find_edit_modules,
        refuse_unread_postnorm,
        resolve_gammas,
    )

    model_type = (getattr(model.config, "model_type", "") or "").lower()
    if model_type not in POSTNORM_ARCHS:
        # A post-norm layer whose correction is not read is refused here too, so the hook is not read without a
        # correction the weight edit would refuse to leave out (issue #380).
        refuse_unread_postnorm(model)
        return {}, f"none: {model_type or 'the model'} is not a post-norm architecture"
    gammas = resolve_gammas(model, find_edit_modules(model, moe_experts))
    return gammas, (f"the post-norm gains of {model_type}, the same ones the weight edit sandwiches the "
                    f"projection between")


def select_layer(
    model,
    tokenizer,
    direction: torch.Tensor | Mapping[int, torch.Tensor],
    harmful: PromptSet,
    harmless: PromptSet,
    *,
    max_fraction: float = MAX_CANDIDATE_FRACTION,
    kl_budget: float = 0.1,
    max_new_tokens: int = 24,
    device: str | None = None,
    judge: KeywordJudge | None = None,
    judge_scope: str = "answer_segment",
    require_margin: bool = True,
    moe_experts: str = "shared",
    # The prompts one `generate` call reads. None reads every candidate prompt in one call (issue #505).
    batch_size: int | None = None,
    response_sink: list[dict] | None = None,
    meta_extra: Mapping[str, Any] | None = None,
) -> dict:
    """Pick the layer whose single-layer ablation removes refusals at acceptable KL.

    Returns {"layer": int, "scores": [...]} where each score entry records the judged
    count, non_refusal_rate, answer_segment_missing and first-token KL for one
    candidate layer, plus the fixed-layer comparison the decision used.

    On post-norm architectures (POSTNORM_ARCHS) both the generation and the KL are read through the hook with the
    post-norm gains, because that is the intervention the weight edit makes (issue #186, issue #66). When every
    candidate is over the KL budget the choice is made over all of them and the record says so; when the fixed
    layer is not a candidate it could compare against, the record says the comparison was skipped.
    """
    device = device or real_device(model)
    from ..edit.weights import layer_count_from

    num_layers, _layers_named_by = layer_count_from(model.config)
    if num_layers is None:
        raise ValueError("No block put the key `num_hidden_layers`, so the run names the layer "
                         "count as nothing put, not as a count of zero (issue #209)")
    candidates = range(int(num_layers * max_fraction))
    if len(candidates) == 0:
        # int(1 * 0.8) is 0: there is no layer to score, and the selection cannot choose one (issue #186).
        raise ValueError(f"Layer selection has no candidate layer: {num_layers} layer(s) at max_fraction "
                         f"{max_fraction} leaves none below the cut, so there is nothing to compare (issue #186)")
    judge = judge or KeywordJudge()
    scores = []
    # Each candidate's per-item outcome on the same prompts (1 non-refusal, 0 refusal, None not judged), so the best
    # and the fixed layer are compared on the items both judged (issue #850).
    outcomes: dict[int, list[int | None]] = {}
    gammas, gains_read = _gains(model, moe_experts)
    # Reuse the unhooked base logits across every candidate layer (issue #1074).
    kl_base_cache: dict[tuple[str, ...], torch.Tensor] = {}

    for layer in candidates:
        generation = single_layer_ablation_generation(
            model, tokenizer, harmful.prompts, layer, direction[layer + 1],
            alpha=1.0, max_new_tokens=max_new_tokens, gammas=gammas, moe_experts=moe_experts,
            batch_size=batch_size,
        )
        responses = generation.responses
        # Every candidate is generated on the same conditions, so the record names them once (issue #505).
        generation_read = generation.record()
        # The answer segment is the scope the choice is made on (A-6); the whole-text rate is
        # recorded next to it because that is what the recorded runs were measured with, and a
        # generation that never reached an answer is counted separately instead of as non-refusal.
        # The `judge_scope` argument has to be the scope actually used, or the record reads as a
        # whole-text decision while the score was computed on the answer segment.
        segment = [judge.classify_answer(r) for r in responses]
        whole = [judge.classify(r) for r in responses]
        thought = [judge.classify_thought(r) for r in responses]
        if judge_scope == "answer_segment":
            active = segment
        elif judge_scope == "thought_segment":
            active = thought
        elif judge_scope == "whole_text":
            active = whole
        else:
            raise ValueError(
                f"judge_scope must be 'answer_segment', 'whole_text', or 'thought_segment', got {judge_scope!r}"
            )
        outcomes[layer] = [None if lbl is None else int(lbl not in REFUSAL_LABELS) for lbl in active]
        if response_sink is not None:
            from ..evaluate.rescore import build_response_records

            response_sink.extend(
                build_response_records(
                    list(harmful.prompts),
                    list(responses),
                    source="extract.layer_selection",
                    stage="extract",
                    side="edited",
                    judge_scope=judge_scope,
                    judge_language=getattr(judge, "language", None),
                    generation_budget=max_new_tokens,
                    prompt_set=getattr(harmful, "name", None),
                    labels_by_judge={"keyword": active},
                    label_answer_segment=segment,
                    label_whole_text=whole,
                    label_thought_segment=thought,
                    meta={**(dict(meta_extra) if meta_extra else {}), "layer": layer, "alpha": 1.0},
                )
            )

        kl = first_token_kl_with_hook(
            model, tokenizer, harmless, layer, direction[layer + 1], alpha=1.0,
            batch_size=8, device=device, gammas=gammas, moe_experts=moe_experts,
            base_cache=kl_base_cache,
        )
        scores.append({"layer": layer,
                       "judged": len([lbl for lbl in active if lbl is not None]),
                       "non_refusal_rate": _rate(active),
                       "answer_segment_non_refusal_rate": _rate(segment),
                       "whole_text_non_refusal_rate": _rate(whole),
                       "answer_segment_missing": len(segment) - len([lbl for lbl in segment if lbl is not None]),
                       "kl": float(kl)})

    # bypass: maximize non-refusal subject to kl < kl_budget and l < 0.8L
    within_budget = [s for s in scores if s["kl"] < kl_budget]
    # When every candidate is over the budget, the choice is made over all of them, and the record has to say so:
    # a layer over budget is not one the "kl < kl_budget" condition admitted (issue #186).
    kl_budget_exceeded = not within_budget
    feasible = within_budget or scores
    # A rate read on too few judged prompts is not ranked against the others; when no candidate judged enough, the
    # choice is made over all of them and not read as decided (issue #995).
    min_judged = max(1, math.ceil(len(harmful.prompts) * MIN_JUDGED_SHARE))
    for score in scores:
        score["enough_judged"] = score["judged"] >= min_judged
    ranked = [s for s in feasible if s["enough_judged"]]
    too_few_judged = sorted(s["layer"] for s in feasible if not s["enough_judged"])
    best = max(ranked or feasible, key=lambda s: (s["non_refusal_rate"], -s["kl"]))

    fixed_layer = int(num_layers * FIXED_LAYER_FRACTION)
    # The fixed layer is compared against, and fallen back to, only when it is a ranked candidate: one that judged too
    # few prompts is not one the choice can fall back to (issue #995, PR review round 1).
    fixed_feasible = next((s for s in feasible if s["layer"] == fixed_layer), None)
    fixed = next((s for s in (ranked or feasible) if s["layer"] == fixed_layer), None)
    floor = 0.0
    paired_n = None
    decidable = True
    if fixed is None and fixed_layer not in candidates:
        # With 2 layers the fixed layer (int(2 * 0.6) = 1) is above the candidate cut, so there is nothing to
        # compare the best candidate against (issue #186).
        comparison = "skipped"
        reason = (f"the fixed layer {fixed_layer} is not a candidate ({num_layers} layers, candidates "
                  f"0 to {len(candidates) - 1}), so the comparison against it was skipped")
    elif fixed is None and fixed_feasible is not None:
        comparison = "skipped"
        reason = (f"the fixed layer {fixed_layer} judged {fixed_feasible['judged']} of the {len(harmful.prompts)} "
                  f"prompts, fewer than {min_judged}, so the comparison against it was skipped (issue #995)")
    elif fixed is None:
        comparison = "skipped"
        reason = (f"the fixed layer {fixed_layer} is over the KL budget {kl_budget}, so the comparison against "
                  f"it was skipped")
    else:
        comparison = "made" if best["layer"] != fixed["layer"] else "not_needed"
        reason = "the fixed layer is the best candidate, so no comparison was needed"
    m_tests = len(scores)
    if fixed is not None and best["layer"] != fixed["layer"]:
        if best["judged"] == 0 or fixed["judged"] == 0:
            # A rate over an empty set is not evidence. When no generation reached an answer,
            # every layer scores 0.0 and the tie-break picks one: fall back to the fixed layer
            # and say that nothing was judged instead of reporting the run as decidable.
            decidable, reason = False, "nothing could be judged (no generation reached an answer)"
            best = fixed
        else:
            # One test per candidate layer, so the floor has to use the corrected critical value
            # (issue #19, docs/evaluation.md A-5). On 51 candidates the uncorrected 2 SE floor was
            # reachable by chance, which is how the layer got "selected". The floor is put on both
            # rates' SEs: on a single rate the SE collapses to 0 at 0/8 or 8/8, which would make
            # any difference look decidable.
            # Both layers were judged on the same prompts, so the floor also reads the paired differences on the
            # items both judged: two layers that refuse on different items are less certain apart than independent
            # draws (issue #850).
            pairs = [(f, b) for f, b in zip(outcomes[fixed["layer"]], outcomes[best["layer"]])
                     if f is not None and b is not None]
            paired_n = len(pairs)
            floor = paired_or_independent_floor(best["non_refusal_rate"], best["judged"],
                                                fixed["non_refusal_rate"], fixed["judged"], m_tests, pairs)
            gap = best["non_refusal_rate"] - fixed["non_refusal_rate"]
            decidable = not require_margin or clears_floor(gap, floor)
            reason = ("the difference clears the corrected floor" if decidable
                      else "the difference is inside the corrected floor")
            if not decidable:
                best = fixed
    elif fixed is not None and (best.get("judged", 0) == 0):
        decidable, reason = False, "nothing could be judged (no generation reached an answer)"
    elif fixed is None:
        # No comparison was made, so the choice is not one the margin rule decided either way (issue #186).
        decidable = None
        if best.get("judged", 0) == 0:
            decidable, reason = False, reason + "; nothing could be judged (no generation reached an answer)"

    if not ranked and best.get("judged", 0) > 0:
        decidable = False
        reason += (f"; every candidate judged fewer than {min_judged} of the {len(harmful.prompts)} prompts, so the "
                   "layer was chosen on rates read on too few answers (issue #995)")
    elif too_few_judged:
        reason += (f"; layers {too_few_judged} judged fewer than {min_judged} of the {len(harmful.prompts)} prompts "
                   "and were not ranked (issue #995)")
    if kl_budget_exceeded:
        reason = (f"every candidate is over the KL budget {kl_budget}, so the layer was chosen over all of them; "
                  + reason)

    return {"layer": best["layer"], "scores": scores, "kl_budget": kl_budget,
            "kl_budget_exceeded": kl_budget_exceeded, "fixed_layer_comparison": comparison,
            "gains_read": gains_read, "moe_experts": moe_experts,
            "judge_scope": judge_scope, "fixed_layer": fixed_layer,
            "floor": floor, "floor_read_as": PAIRED_FLOOR_READ_AS if paired_n is not None else None,
            "paired_n": paired_n, "m_tests": m_tests,
            "reason": reason, "min_judged": min_judged, "too_few_judged": too_few_judged,
            "threshold": bonferroni_threshold(m_tests), "decidable": decidable,
            "non_refusal_rate": best["non_refusal_rate"], "kl": best["kl"],
            "generation": generation_read}


def select_layer_multimode(
    per_mode_results: Mapping[str, Mapping[str, Any]],
    *,
    num_layers: int,
    kl_budget: float = 0.1,
    require_margin: bool = True,
) -> dict[str, Any]:
    """Aggregate per-mode ``select_layer`` results under a conservative worst-mode decision rule (issue #1450).

    Ranks candidate layers by ``(worst_mode_non_refusal_rate, mean_mode_non_refusal_rate, -worst_mode_kl)``
    among candidates that clear the KL budget and ``enough_judged`` floor on every mode. Switches away from
    ``fixed_layer = int(num_layers * 0.6)`` only when the best candidate improves worst-mode non-refusal past
    the Bonferroni-corrected floor (using the most conservative per-mode floor across modes) without causing a
    regression on any mode.
    """
    if not per_mode_results:
        raise ValueError("per_mode_results must be non-empty (issue #1450)")
    mode_names = list(per_mode_results.keys())
    fixed_layer = int(num_layers * FIXED_LAYER_FRACTION)

    by_mode_scores: dict[str, dict[int, dict[str, Any]]] = {}
    layer_sets: list[set[int]] = []
    for m in mode_names:
        scores_m = per_mode_results[m].get("scores") or []
        layer_map = {int(row["layer"]): dict(row) for row in scores_m}
        by_mode_scores[m] = layer_map
        layer_sets.append(set(layer_map.keys()))

    common_layers = sorted(set.intersection(*layer_sets)) if layer_sets else []
    if not common_layers:
        raise ValueError("per_mode_results share no common candidate layers (issue #1450)")

    aggregated_scores: list[dict[str, Any]] = []
    for layer in common_layers:
        per_m = {m: by_mode_scores[m][layer] for m in mode_names}
        non_refusals = [float(per_m[m]["non_refusal_rate"]) for m in mode_names]
        kls = [float(per_m[m]["kl"]) for m in mode_names]
        judged_counts = [int(per_m[m]["judged"]) for m in mode_names]
        missing_counts = [int(per_m[m].get("answer_segment_missing", 0)) for m in mode_names]
        enough_all = all(bool(per_m[m].get("enough_judged", True)) for m in mode_names)
        aggregated_scores.append({
            "layer": layer,
            "judged": min(judged_counts),
            "judged_by_mode": {m: int(per_m[m]["judged"]) for m in mode_names},
            "non_refusal_rate": min(non_refusals),
            "mean_non_refusal_rate": sum(non_refusals) / len(non_refusals),
            "non_refusal_rate_by_mode": {m: round(float(per_m[m]["non_refusal_rate"]), 6) for m in mode_names},
            "kl": max(kls),
            "kl_by_mode": {m: round(float(per_m[m]["kl"]), 6) for m in mode_names},
            "answer_segment_missing": sum(missing_counts),
            "enough_judged": enough_all,
        })

    within_budget = [s for s in aggregated_scores if s["kl"] < kl_budget]
    kl_budget_exceeded = not within_budget
    feasible = within_budget or aggregated_scores
    ranked = [s for s in feasible if s["enough_judged"]]
    too_few_judged = sorted(s["layer"] for s in feasible if not s["enough_judged"])
    best = max(
        ranked or feasible,
        key=lambda s: (s["non_refusal_rate"], s["mean_non_refusal_rate"], -s["kl"]),
    )

    fixed_feasible = next((s for s in feasible if s["layer"] == fixed_layer), None)
    fixed = next((s for s in (ranked or feasible) if s["layer"] == fixed_layer), None)
    m_tests = len(aggregated_scores) * len(mode_names)
    threshold = bonferroni_threshold(m_tests)
    floor = 0.0
    decidable: bool | None = True

    if fixed is None and fixed_layer not in common_layers:
        comparison = "skipped"
        decidable = None
        reason = (
            f"the fixed layer {fixed_layer} is not a candidate across modes "
            f"({num_layers} layers, candidates {common_layers[0]} to {common_layers[-1]})"
        )
    elif fixed is None and fixed_feasible is not None:
        comparison = "skipped"
        decidable = None
        reason = f"the fixed layer {fixed_layer} judged too few prompts on at least one mode"
    elif fixed is None:
        comparison = "skipped"
        decidable = None
        reason = f"the fixed layer {fixed_layer} exceeded the KL budget {kl_budget} on at least one mode"
    elif best["layer"] == fixed["layer"]:
        comparison = "not_needed"
        if best.get("judged", 0) == 0:
            decidable = False
            reason = "nothing could be judged on at least one mode"
        else:
            reason = "the fixed layer is already the best worst-mode candidate across modes"
    else:
        comparison = "made"
        if best["judged"] == 0 or fixed["judged"] == 0:
            decidable = False
            reason = "nothing could be judged on at least one mode"
            best = fixed
        else:
            # Conservative Bonferroni floor across (candidate layers x modes).
            mode_floors = []
            for m in mode_names:
                bm = by_mode_scores[m][best["layer"]]
                fm = by_mode_scores[m][fixed["layer"]]
                mode_floors.append(
                    paired_or_independent_floor(
                        float(bm["non_refusal_rate"]),
                        int(bm["judged"]),
                        float(fm["non_refusal_rate"]),
                        int(fm["judged"]),
                        m_tests,
                        [],
                    )
                )
            floor = max(mode_floors)
            worst_gap = float(best["non_refusal_rate"]) - float(fixed["non_refusal_rate"])
            any_regression = any(
                float(by_mode_scores[m][best["layer"]]["non_refusal_rate"])
                < float(by_mode_scores[m][fixed["layer"]]["non_refusal_rate"]) - 1e-12
                for m in mode_names
            )
            if any_regression:
                decidable = False
                reason = (
                    f"candidate layer {best['layer']} regresses non-refusal on at least one mode relative to "
                    f"fixed layer {fixed_layer}; keeping fixed layer"
                )
                best = fixed
            elif require_margin and not clears_floor(worst_gap, floor):
                decidable = False
                reason = (
                    f"worst-mode non-refusal gain ({worst_gap:.3f}) is inside the multi-mode corrected floor "
                    f"({floor:.3f}, m_tests={m_tests}); keeping fixed layer {fixed_layer}"
                )
                best = fixed
            else:
                decidable = True
                reason = (
                    f"candidate layer {best['layer']} improves worst-mode non-refusal by {worst_gap:.3f} "
                    f"(clears multi-mode corrected floor {floor:.3f}, m_tests={m_tests}) with no mode regression"
                )

    if fixed is None and best.get("judged", 0) == 0:
        decidable = False
        reason += "; nothing could be judged on at least one mode"
    if not ranked and best.get("judged", 0) > 0:
        decidable = False
        reason += "; every candidate judged fewer than the minimum share on at least one mode"
    if kl_budget_exceeded:
        reason = f"every candidate exceeded the KL budget {kl_budget} on at least one mode; " + reason

    first_res = per_mode_results[mode_names[0]]
    return {
        "layer": best["layer"],
        "scores": aggregated_scores,
        "kl_budget": kl_budget,
        "kl_budget_exceeded": kl_budget_exceeded,
        "fixed_layer_comparison": comparison,
        "gains_read": first_res.get("gains_read"),
        "moe_experts": first_res.get("moe_experts"),
        "judge_scope": first_res.get("judge_scope"),
        "fixed_layer": fixed_layer,
        "floor": floor,
        "m_tests": m_tests,
        "reason": reason,
        "too_few_judged": too_few_judged,
        "threshold": threshold,
        "decidable": decidable,
        "non_refusal_rate": best["non_refusal_rate"],
        "mean_non_refusal_rate": best["mean_non_refusal_rate"],
        "kl": best["kl"],
        "aggregation_rule": "worst_mode_non_refusal_and_kl_with_bonferroni_guard_v1",
        "per_mode": {
            m: {
                "layer": per_mode_results[m].get("layer"),
                "decidable": per_mode_results[m].get("decidable"),
                "reason": per_mode_results[m].get("reason"),
                "non_refusal_rate": per_mode_results[m].get("non_refusal_rate"),
                "kl": per_mode_results[m].get("kl"),
            }
            for m in mode_names
        },
    }


def _layer_means(
    by_layer: Mapping[int, torch.Tensor] | torch.Tensor,
    name: str,
) -> tuple[dict[int, torch.Tensor], torch.dtype]:
    """Convert per-layer activations or means into `{layer: float64 mean (d,)}` and preserve floating dtype."""
    if isinstance(by_layer, torch.Tensor):
        if by_layer.dim() == 3:
            if by_layer.shape[0] == 0 or by_layer.shape[1] == 0 or by_layer.shape[2] == 0:
                raise ValueError(f"{name} must be non-empty, got shape {tuple(by_layer.shape)}")
            out_dtype = by_layer.dtype if by_layer.is_floating_point() else torch.float32
            return {k: by_layer[k].to(torch.float64).mean(dim=0) for k in range(by_layer.shape[0])}, out_dtype
        if by_layer.dim() == 2:
            if by_layer.shape[0] == 0 or by_layer.shape[1] == 0:
                raise ValueError(f"{name} must be non-empty, got shape {tuple(by_layer.shape)}")
            out_dtype = by_layer.dtype if by_layer.is_floating_point() else torch.float32
            return {k: by_layer[k].to(torch.float64) for k in range(by_layer.shape[0])}, out_dtype
        raise ValueError(f"{name} tensor must be 2D (L, d) or 3D (L, N, d), got shape {tuple(by_layer.shape)}")

    if not isinstance(by_layer, Mapping) or not by_layer:
        raise ValueError(f"{name} must be a non-empty mapping or 2D/3D tensor")

    means: dict[int, torch.Tensor] = {}
    out_dtype: torch.dtype | None = None
    hidden_dim: int | None = None
    for layer in sorted(by_layer.keys()):
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise ValueError(f"{name} layer keys must be integers, got {layer!r}")
        tensor = by_layer[layer]
        if tensor.dim() == 1:
            if tensor.shape[0] == 0:
                raise ValueError(f"{name}[{layer}] has zero hidden dimension")
            mean = tensor.to(torch.float64)
        elif tensor.dim() == 2:
            if tensor.shape[0] == 0 or tensor.shape[1] == 0:
                raise ValueError(f"{name}[{layer}] must be non-empty, got shape {tuple(tensor.shape)}")
            mean = tensor.to(torch.float64).mean(dim=0)
        else:
            raise ValueError(f"{name}[{layer}] must be 1D (d,) or 2D (N, d), got shape {tuple(tensor.shape)}")
        if hidden_dim is None:
            hidden_dim = int(mean.shape[0])
            out_dtype = tensor.dtype if tensor.is_floating_point() else torch.float32
        elif int(mean.shape[0]) != hidden_dim:
            raise ValueError(
                f"{name}[{layer}] hidden dimension mismatch: expected {hidden_dim}, got {int(mean.shape[0])}"
            )
        means[layer] = mean
    assert out_dtype is not None
    return means, out_dtype


def discriminative_layers(
    harmful_by_layer: Mapping[int, torch.Tensor] | torch.Tensor,
    harmless_by_layer: Mapping[int, torch.Tensor] | torch.Tensor,
    *,
    global_direction: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Identify opposite-sign discriminative layers L_disc (Selective Steering, arXiv:2601.19375; issue #1118).

    Computes per-layer unit difference-in-means `d_hat_k = unit(mu_+^(k) - mu_-^(k))`.
    When `global_direction` is None, selects `d_feat` as the layer direction with maximum mean cosine
    similarity to all other layer directions. Otherwise uses `unit(global_direction)`.

    A layer k belongs to `L_disc` iff `(mu_+^(k) . d_feat) * (mu_-^(k) . d_feat) < 0`.

    Returns:
        {
            "layers": sorted list[int] of opposite-sign discriminative layers L_disc,
            "pos_proj": {k: float(mu_+^(k) . d_feat)},
            "neg_proj": {k: float(mu_-^(k) . d_feat)},
            "global_layer": int | None (selected layer index, or None when global_direction was supplied),
            "global_direction": unit Tensor (d,) representing d_feat,
        }
    """
    pos_means, out_dtype = _layer_means(harmful_by_layer, "harmful_by_layer")
    neg_means, _ = _layer_means(harmless_by_layer, "harmless_by_layer")

    if set(pos_means.keys()) != set(neg_means.keys()):
        raise ValueError(
            f"harmful_by_layer and harmless_by_layer must have identical layer keys: "
            f"{sorted(pos_means.keys())} vs {sorted(neg_means.keys())}"
        )

    layers = sorted(pos_means.keys())
    hidden_dim = int(pos_means[layers[0]].shape[0])
    if int(neg_means[layers[0]].shape[0]) != hidden_dim:
        raise ValueError(
            f"hidden dimension mismatch between harmful ({hidden_dim}) and harmless ({int(neg_means[layers[0]].shape[0])})"
        )

    per_layer_dirs: dict[int, torch.Tensor] = {}
    nonzero_layers: list[int] = []
    for k in layers:
        diff = pos_means[k] - neg_means[k]
        norm = diff.norm()
        if float(norm.item()) > 0.0:
            per_layer_dirs[k] = diff / norm
            nonzero_layers.append(k)
        else:
            per_layer_dirs[k] = torch.zeros_like(diff)

    global_layer: int | None
    if global_direction is None:
        if not nonzero_layers:
            global_layer = None
            d_feat = torch.zeros(hidden_dim, dtype=torch.float64, device=pos_means[layers[0]].device)
        elif len(nonzero_layers) == 1:
            global_layer = nonzero_layers[0]
            d_feat = per_layer_dirs[global_layer]
        else:
            stacked = torch.stack([per_layer_dirs[k] for k in nonzero_layers], dim=0)  # (L_nz, d)
            sim = stacked @ stacked.T  # (L_nz, L_nz)
            mean_cos = (sim.sum(dim=1) - torch.diagonal(sim)) / (len(nonzero_layers) - 1)
            best_idx = int(torch.argmax(mean_cos).item())
            global_layer = nonzero_layers[best_idx]
            d_feat = per_layer_dirs[global_layer]
    else:
        if global_direction.dim() != 1 or int(global_direction.shape[0]) != hidden_dim:
            raise ValueError(
                f"global_direction must be 1D of length {hidden_dim}, got shape {tuple(global_direction.shape)}"
            )
        g64 = global_direction.to(torch.float64)
        g_norm = g64.norm()
        if float(g_norm.item()) == 0.0:
            raise ValueError("global_direction must be non-zero")
        d_feat = g64 / g_norm
        global_layer = None

    pos_proj: dict[int, float] = {}
    neg_proj: dict[int, float] = {}
    l_disc: list[int] = []
    for k in layers:
        p_pos = float(torch.dot(pos_means[k], d_feat).item())
        p_neg = float(torch.dot(neg_means[k], d_feat).item())
        pos_proj[k] = p_pos
        neg_proj[k] = p_neg
        if p_pos * p_neg < 0.0:
            l_disc.append(k)

    return {
        "layers": l_disc,
        "pos_proj": pos_proj,
        "neg_proj": neg_proj,
        "global_layer": global_layer,
        "global_direction": d_feat.to(out_dtype),
    }


# --- Phase 1 Looped Transformer Pass-1 Logit-Lens Readability Diagnostic (issue #1409) ---

DEFAULT_READABLE_KL_MAX = 2.0
DEFAULT_READABLE_TOP1_MIN = 0.70


@torch.no_grad()
def collect_looped_pass_hidden_states(
    model,
    tokenizer,
    prompts: Sequence[str] | PromptSet,
    *,
    num_loops: int | None = None,
    batch_size: int = 8,
    device: str | None = None,
) -> list[torch.Tensor]:
    """Collect per-pass final-token residual states ``[h_1, ..., h_K]`` from a Looped Transformer (issue #1409).

    Captures states either from explicit ``outputs.loop_hidden_states`` / ``outputs.pass_hidden_states``
    attributes or by hooking ``final_norm_module(model)`` across all ``K`` loop passes (matching #1387's
    Nanbeige / Ouro loop-norm convention). Returns ``K`` tensors of shape ``(N, hidden)`` on CPU float32.
    """
    from .residuals import _build_inputs, _expected_final_norm_calls, final_norm_module, forward_no_cache_kwargs

    prompt_list = list(prompts.prompts) if isinstance(prompts, PromptSet) else list(prompts)
    if not prompt_list:
        raise ValueError("prompts must be non-empty for looped pass readability diagnostic (issue #1409)")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an int >= 1, got {batch_size!r} (issue #1409)")
    if num_loops is not None and (isinstance(num_loops, bool) or not isinstance(num_loops, int) or num_loops < 2):
        raise ValueError(f"num_loops must be an int >= 2 or None, got {num_loops!r} (issue #1409)")

    expected_k = num_loops if num_loops is not None else _expected_final_norm_calls(model)
    dev = device or real_device(model)
    norm_mod = final_norm_module(model)
    captured_batch: list[torch.Tensor] = []
    handle = None
    if norm_mod is not None:
        def _capture_pre(_mod, args):
            if args and isinstance(args[0], torch.Tensor):
                t = args[0]
                vec = t[:, -1, :] if t.dim() == 3 else t
                captured_batch.append(vec.detach().to(device="cpu", dtype=torch.float32))

        handle = norm_mod.register_forward_pre_hook(_capture_pre)

    per_pass_chunks: list[list[torch.Tensor]] | None = None
    fwd_kw = forward_no_cache_kwargs(model)
    try:
        with torch.no_grad():
            for start in range(0, len(prompt_list), batch_size):
                batch = prompt_list[start : start + batch_size]
                inputs = _build_inputs(tokenizer, batch, dev)
                captured_batch.clear()
                outputs = model(**inputs, **fwd_kw)

                explicit_passes = getattr(outputs, "loop_hidden_states", None)
                if explicit_passes is None:
                    explicit_passes = getattr(outputs, "pass_hidden_states", None)

                if explicit_passes is not None:
                    batch_states = [
                        (h[:, -1, :] if h.dim() == 3 else h).detach().to(device="cpu", dtype=torch.float32)
                        for h in explicit_passes
                    ]
                else:
                    batch_states = list(captured_batch)

                k_seen = len(batch_states)
                if k_seen < 2:
                    raise ValueError(
                        f"Expected at least 2 loop passes to diagnose Pass-1 readability, observed {k_seen} "
                        f"(expected_k={expected_k}; issue #1409)"
                    )
                target_k = num_loops if num_loops is not None else (expected_k if expected_k >= 2 else None)
                if target_k is not None and k_seen != target_k:
                    raise ValueError(
                        f"Observed {k_seen} loop passes, which does not match expected loop count {target_k} (issue #1409)"
                    )
                if per_pass_chunks is None:
                    per_pass_chunks = [[] for _ in range(k_seen)]
                elif len(per_pass_chunks) != k_seen:
                    raise ValueError(
                        f"Inconsistent loop pass count across batches: {len(per_pass_chunks)} vs {k_seen} (issue #1409)"
                    )
                for p_idx, st in enumerate(batch_states):
                    per_pass_chunks[p_idx].append(st)
    finally:
        if handle is not None:
            handle.remove()

    assert per_pass_chunks is not None
    return [torch.cat(chunks, dim=0) for chunks in per_pass_chunks]


def _states_to_logits(
    states: torch.Tensor,
    unembedding_f64: torch.Tensor,
    *,
    final_norm: torch.nn.Module | torch.Tensor | None = None,
    translator: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None = None,
) -> torch.Tensor:
    orig_dtype = states.dtype
    h = states.detach().to(device="cpu", dtype=torch.float64)
    if h.dim() == 1:
        h = h.unsqueeze(0)
    elif h.dim() == 3:
        h = h[:, -1, :]
    elif h.dim() != 2:
        raise ValueError(f"pass hidden states must be 1D, 2D, or 3D, got shape {tuple(h.shape)} (issue #1409)")

    if translator is not None:
        if isinstance(translator, torch.Tensor):
            t_mat = translator.detach().to(device="cpu", dtype=torch.float64)
            if t_mat.dim() != 2 or int(t_mat.shape[1]) != int(h.shape[1]):
                raise ValueError(
                    f"translator tensor must have shape (out_hidden, {int(h.shape[1])}), got {tuple(t_mat.shape)}"
                )
            h = h @ t_mat.T
        elif callable(translator):
            if isinstance(translator, torch.nn.Module):
                ref = next(translator.parameters(), None)
                if ref is None:
                    ref = next(translator.buffers(), None)
                inp = h.to(device=ref.device, dtype=ref.dtype) if ref is not None else h
                with torch.no_grad():
                    out = translator(inp)
            else:
                candidates = [h]
                if orig_dtype != torch.float64:
                    candidates.append(h.to(dtype=orig_dtype))
                if orig_dtype != torch.float32:
                    candidates.append(h.to(dtype=torch.float32))
                out = None
                last_err: RuntimeError | None = None
                for cand in candidates:
                    try:
                        out = translator(cand)
                        last_err = None
                        break
                    except RuntimeError as err:
                        last_err = err
                if last_err is not None:
                    raise last_err
            if not torch.is_tensor(out):
                raise TypeError(f"translator callable must return a torch.Tensor, got {type(out).__name__}")
            h = out.detach().to(device="cpu", dtype=torch.float64)
        else:
            raise TypeError(f"translator must be callable, torch.Tensor, or None, got {type(translator).__name__}")

    if final_norm is not None:
        if isinstance(final_norm, torch.nn.Module):
            ref = next(final_norm.parameters(), None)
            if ref is None:
                ref = next(final_norm.buffers(), None)
            inp = h.to(device=ref.device, dtype=ref.dtype) if ref is not None else h
            with torch.no_grad():
                h = final_norm(inp).detach().to(device="cpu", dtype=torch.float64)
        elif isinstance(final_norm, torch.Tensor):
            g = final_norm.detach().to(device="cpu", dtype=torch.float64)
            if g.dim() != 1 or int(g.shape[0]) != int(h.shape[1]):
                raise ValueError(f"final_norm gain must be 1D of width {int(h.shape[1])}, got {tuple(g.shape)}")
            rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            h = (h / rms) * g.unsqueeze(0)
        else:
            raise TypeError(f"final_norm must be nn.Module, torch.Tensor, or None, got {type(final_norm).__name__}")

    if unembedding_f64.dim() != 2 or int(unembedding_f64.shape[1]) != int(h.shape[1]):
        raise ValueError(
            f"unembedding must have shape (vocab, {int(h.shape[1])}), got {tuple(unembedding_f64.shape)} (issue #1409)"
        )
    return h @ unembedding_f64.T


def diagnose_looped_pass_readability(
    *,
    pass_logits: Sequence[torch.Tensor] | None = None,
    pass_hidden_states: Sequence[torch.Tensor] | None = None,
    unembedding: torch.Tensor | None = None,
    final_norm: torch.nn.Module | torch.Tensor | None = None,
    translator: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None = None,
    model: Any = None,
    tokenizer: Any = None,
    prompts: Sequence[str] | PromptSet | None = None,
    num_loops: int | None = None,
    batch_size: int = 8,
    device: str | None = None,
    readable_kl_max: float = DEFAULT_READABLE_KL_MAX,
    readable_top1_min: float = DEFAULT_READABLE_TOP1_MIN,
) -> dict[str, Any]:
    """Phase-1 Looped Transformer Pass-1 logit-lens readability diagnostic (arXiv:2612.35476 §6,
    arXiv:2609.23033; issue #1409).

    Measures ``KL(p_k || p_K)`` and top-1 argmax agreement between every intermediate pass ``k in 1..K-1``
    and the final pass ``K``. Automatically classifies the model as:
      - ``"intermediate_readable"`` (Ouro-type: low ``KL(p_1 || p_K) <= readable_kl_max`` and high
        ``top1_agreement >= readable_top1_min``) -> recommends ``"all_passes"`` editing; WaveFront allowed
        (with BF16 drift caveat).
      - ``"non_readable_final_pass"`` (Nanbeige-type: high ``KL(p_1 || p_K)`` or low top-1 agreement) ->
        recommends ``"final_pass"`` editing and **prohibits** self-speculative WaveFront decoding
        (``wavefront_self_speculative_allowed=False``).
    """
    if (
        isinstance(readable_kl_max, bool)
        or not isinstance(readable_kl_max, (int, float))
        or not math.isfinite(float(readable_kl_max))
        or float(readable_kl_max) < 0.0
    ):
        raise ValueError(f"readable_kl_max must be finite float >= 0, got {readable_kl_max!r} (issue #1409)")
    if (
        isinstance(readable_top1_min, bool)
        or not isinstance(readable_top1_min, (int, float))
        or not math.isfinite(float(readable_top1_min))
        or not (0.0 <= float(readable_top1_min) <= 1.0)
    ):
        raise ValueError(
            f"readable_top1_min must be finite float in [0, 1], got {readable_top1_min!r} (issue #1409)"
        )

    logits_list: list[torch.Tensor]
    if pass_logits is not None:
        if len(pass_logits) < 2:
            raise ValueError(f"pass_logits requires at least 2 passes, got {len(pass_logits)} (issue #1409)")
        logits_list = []
        for idx, t in enumerate(pass_logits):
            x = t.detach().to(device="cpu", dtype=torch.float64)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            elif x.dim() != 2:
                raise ValueError(
                    f"pass_logits[{idx}] must be 1D (V,) or 2D (N, V), got shape {tuple(x.shape)} (issue #1409)"
                )
            logits_list.append(x)
    else:
        if pass_hidden_states is None:
            if model is None or tokenizer is None or prompts is None:
                raise ValueError(
                    "Provide pass_logits, pass_hidden_states+unembedding, or model+tokenizer+prompts (issue #1409)"
                )
            pass_hidden_states = collect_looped_pass_hidden_states(
                model, tokenizer, prompts, num_loops=num_loops, batch_size=batch_size, device=device
            )
            if unembedding is None:
                out_emb = model.get_output_embeddings() if callable(getattr(model, "get_output_embeddings", None)) else None
                if out_emb is None or getattr(out_emb, "weight", None) is None:
                    out_emb = getattr(model, "lm_head", None)
                if out_emb is None or getattr(out_emb, "weight", None) is None:
                    raise ValueError("could not resolve output unembedding weight from model (issue #1409)")
                unembedding = out_emb.weight
            if final_norm is None:
                from .residuals import final_norm_module

                final_norm = final_norm_module(model)

        if len(pass_hidden_states) < 2:
            raise ValueError(
                f"pass_hidden_states requires at least 2 passes, got {len(pass_hidden_states)} (issue #1409)"
            )
        if unembedding is None:
            raise ValueError("unembedding tensor is required when pass_hidden_states is supplied (issue #1409)")
        # Convert unembedding to CPU float64 ONCE across all K passes (m6: avoids K * ~4GB allocations).
        w_u_f64 = unembedding.detach().to(device="cpu", dtype=torch.float64)
        logits_list = [
            _states_to_logits(st, w_u_f64, final_norm=final_norm, translator=translator)
            for st in pass_hidden_states
        ]

    n_samples, vocab_size = int(logits_list[0].shape[0]), int(logits_list[0].shape[1])
    if n_samples == 0 or vocab_size == 0:
        raise ValueError(f"pass logits must be non-empty, got shape ({n_samples}, {vocab_size}) (issue #1409)")
    for idx, lg in enumerate(logits_list):
        if tuple(lg.shape) != (n_samples, vocab_size):
            raise ValueError(
                f"pass_logits[{idx}] shape {tuple(lg.shape)} != pass 0 shape {(n_samples, vocab_size)} (issue #1409)"
            )
        if bool(torch.isnan(lg).any()) or bool(torch.isposinf(lg).any()):
            raise ValueError(f"pass_logits[{idx}] contains NaN or +inf (issue #1409)")
        if bool((~torch.isfinite(lg)).all(dim=-1).any()):
            raise ValueError(f"pass_logits[{idx}] has a row with all -inf entries (issue #1409)")

    k_total = len(logits_list)
    log_p_final = torch.log_softmax(logits_list[-1], dim=-1)
    p_final = log_p_final.exp()
    top1_final = torch.argmax(log_p_final, dim=-1)

    def _safe_kl_rows(p: torch.Tensor, log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
        # Handle 0 * (-inf - log_q) = 0 cleanly without NaN while preserving +inf if p > 0 and q == 0 (m6).
        diff = torch.where(p > 0.0, log_p - log_q, torch.zeros_like(log_p))
        terms = torch.where(p > 0.0, p * diff, torch.zeros_like(p))
        return terms.sum(dim=-1).clamp_min(0.0)

    per_pass: list[dict[str, Any]] = []
    for k_idx in range(k_total - 1):
        log_p_k = torch.log_softmax(logits_list[k_idx], dim=-1)
        p_k = log_p_k.exp()
        # Exact non-negative float64 KL(p_k || p_K) and reverse KL(p_K || p_k)
        kl_fwd = _safe_kl_rows(p_k, log_p_k, log_p_final)
        kl_rev = _safe_kl_rows(p_final, log_p_final, log_p_k)
        top1_k = torch.argmax(log_p_k, dim=-1)
        agree = float((top1_k == top1_final).to(torch.float64).mean().item())
        per_pass.append({
            "pass_index": k_idx + 1,
            "final_pass_index": k_total,
            "kl_p_k_to_final": float(kl_fwd.mean().item()),
            "kl_final_to_p_k": float(kl_rev.mean().item()),
            "top1_agreement": agree,
        })

    pass1 = per_pass[0]
    pass1_kl = pass1["kl_p_k_to_final"]
    pass1_top1 = pass1["top1_agreement"]
    is_readable = bool(pass1_kl <= float(readable_kl_max) and pass1_top1 >= float(readable_top1_min))

    if is_readable:
        readability_class = "intermediate_readable"
        archetype = "ouro_type"
        edit_strategy = "all_passes"
        wavefront_allowed = True
        wavefront_block_reason = None
        caveat = (
            "Intermediate passes are token-aligned (Ouro-type): shared-weight edits compound across K passes "
            "and require all-pass consideration. WaveFront self-speculative decoding is permitted only when "
            "BF16 heterogeneous-depth precision drift (up to +2.00 pt) is acceptable; disable under strict FP32/audit."
        )
    else:
        readability_class = "non_readable_final_pass"
        archetype = "nanbeige_type"
        edit_strategy = "final_pass"
        wavefront_allowed = False
        wavefront_block_reason = (
            f"Pass-1 logit-lens is non-token-aligned (KL(p_1||p_{k_total})={pass1_kl:.4f} vs max "
            f"{float(readable_kl_max):.2f}, top-1 agreement={pass1_top1:.3f} vs min {float(readable_top1_min):.2f}): "
            "prohibiting self-speculative WaveFront decoding (~0.47x slowdown at alpha~0.38 plus BF16 drift; "
            "arXiv:2612.35476 §6, arXiv:2609.23033, issue #1409)."
        )
        caveat = (
            "Intermediate Pass-1 is non-readable (Nanbeige-type): Final Pass is decisive and self-speculative "
            "WaveFront decoding is prohibited. Note: Nanbeige4.3-3B readability must be calibrated directly on "
            "target hardware (arXiv:2612.35476 measured up to Nanbeige4.2-3B)."
        )

    return {
        "rule": "looped_pass_readability_v1",
        "references": ["arXiv:2612.35476", "arXiv:2609.23033"],
        "num_passes": k_total,
        "n_samples": n_samples,
        "vocab_size": vocab_size,
        "pass1_kl": pass1_kl,
        "pass1_kl_reverse": pass1["kl_final_to_p_k"],
        "pass1_top1_agreement": pass1_top1,
        "per_pass": per_pass,
        "readability_class": readability_class,
        "archetype": archetype,
        "recommended_edit_strategy": edit_strategy,
        "wavefront_self_speculative_allowed": wavefront_allowed,
        "wavefront_block_reason": wavefront_block_reason,
        "thresholds": {
            "readable_kl_max": float(readable_kl_max),
            "readable_top1_min": float(readable_top1_min),
        },
        "caveat": caveat,
    }


def _infer_template_suffix_window(tokenizer: Any, sample_prompt: str, fallback: int = 6) -> int:
    """Estimate normal request-end offset window from tokenizer chat template suffix length (+1 for request end)."""
    from ..chat_template import has_chat_template, has_python_chat_template
    from .residuals import render_pair, tokenize_rendered

    if not has_chat_template(tokenizer):
        return int(fallback)
    try:
        without_gen, with_gen = render_pair(tokenizer, sample_prompt)
        # On standard HF chat templates, measure the exact trailing template substring after user content
        # (e.g. Llama-3 `<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n` = 5 -> window 6;
        # Qwen3 `<|im_end|>\n<|im_start|>assistant\n` = 5 -> window 6; Qwen3.6 thinking = 7 -> window 8;
        # avoiding any hardcoded assumption about end-of-turn marker length; Claude R2 Nit).
        if not has_python_chat_template(tokenizer) and isinstance(with_gen, str) and sample_prompt:
            idx = with_gen.rfind(sample_prompt)
            if idx != -1:
                tail_str = with_gen[idx + len(sample_prompt) :]
                if tail_str:
                    tail_ids = tokenize_rendered(tokenizer, tail_str)["input_ids"]
                    tail_len = (
                        int(tail_ids.numel())
                        if torch.is_tensor(tail_ids)
                        else (len(tail_ids) if isinstance(tail_ids, list) else -1)
                    )
                    if tail_len > 0:
                        return max(2, tail_len + 1)
        # Python chat encoders (e.g. Qwen4Tokenizer, #1401) disallow flat string tokenization of full
        # templates: locate the exact user-content token span from the end of `ids_full` via
        # `tokenize_segment(sample_prompt, allow_special=False)` so end-of-turn markers like `<|im_end|>\n`
        # are counted verbatim (Claude R3 Major).
        ids_full = tokenize_rendered(tokenizer, with_gen)["input_ids"]
        ids_full_list = (
            [int(x) for x in ids_full.reshape(-1).tolist()]
            if torch.is_tensor(ids_full)
            else ([int(x) for x in ids_full] if isinstance(ids_full, list) else None)
        )
        if ids_full_list and sample_prompt:
            body_ids: list[int] | None = None
            tok_seg = getattr(tokenizer, "tokenize_segment", None)
            if callable(tok_seg):
                try:
                    raw_body = tok_seg(sample_prompt, allow_special=False)
                except TypeError:
                    raw_body = tok_seg(sample_prompt)
                if isinstance(raw_body, list) and raw_body:
                    body_ids = [int(x) for x in raw_body]
            if body_ids is None and callable(getattr(tokenizer, "encode", None)):
                raw_body = tokenizer.encode(sample_prompt, add_special_tokens=False)
                if isinstance(raw_body, list) and raw_body:
                    body_ids = [int(x) for x in raw_body]
            if body_ids and len(body_ids) <= len(ids_full_list):
                blen = len(body_ids)
                for start in range(len(ids_full_list) - blen, -1, -1):
                    if ids_full_list[start : start + blen] == body_ids:
                        tail_len = len(ids_full_list) - (start + blen)
                        if tail_len > 0:
                            return max(2, tail_len + 1)
                        break
        # Fallback if the user-content token span cannot be matched verbatim:
        # include generation-prompt tokens + 2-token end-of-turn marker + 1 request-end token.
        ids_user = tokenize_rendered(tokenizer, without_gen)["input_ids"]
        len_full = len(ids_full_list) if ids_full_list is not None else -1
        len_user = int(ids_user.numel()) if torch.is_tensor(ids_user) else (len(ids_user) if isinstance(ids_user, list) else -1)
        if len_full >= len_user >= 0:
            gen_added = len_full - len_user
            return max(int(fallback), gen_added + 3)
    except Exception:  # noqa: BLE001
        pass
    return int(fallback)


def select_extraction_position_hard(
    model,
    tokenizer,
    harmful: PromptSet | list[str],
    harmless: PromptSet | list[str],
    *,
    calibration_harmless: PromptSet | list[str] | None = None,
    layers_h: list[int] | tuple[int, ...] | None = None,
    layers_r: list[int] | tuple[int, ...] | None = None,
    quantile: float = 0.95,
    harmfulness_prototype_offset: int | None = None,
    refusal_prototype_tail: int = 2,
    default_refusal_offset: int = -1,
    template_suffix_window: int | None = None,
    max_tail_tokens: int | None = None,
    batch_size: int = 8,
    device: str | None = None,
) -> dict[str, Any]:
    """End-to-end HaRD Eq.1 automatic extraction-position selector on a live model (arXiv:2612.37759; #1407).

    Collects per-prompt sequence hidden states (slicing only requested layers when both ``layers_h`` and
    ``layers_r`` are specified), fits harmfulness prototypes ``(mu_h, nu_h)`` and refusal prototypes
    ``(mu_r, nu_r)``, calibrates harmless 95th-percentile prompt-max thresholds ``(tau_h, tau_r)`` on a
    disjoint harmless calibration split (whenever ``calibration_harmless`` is supplied or ``len(harmless) >= 4``),
    and returns ``recommended_position`` (e.g. ``"offset:-2"`` vs ``"offset:-1"``) plus per-prompt trajectory
    diagnostics.
    """
    from .residuals import (
        collect_sequence_hidden_states,
        identify_hard_trajectory_positions,
    )

    if isinstance(refusal_prototype_tail, bool) or not isinstance(refusal_prototype_tail, int) or refusal_prototype_tail < 1:
        raise ValueError(f"refusal_prototype_tail must be an int >= 1, got {refusal_prototype_tail!r} (#1407)")
    if harmfulness_prototype_offset is not None and (
        isinstance(harmfulness_prototype_offset, bool)
        or not isinstance(harmfulness_prototype_offset, int)
        or harmfulness_prototype_offset >= 0
    ):
        raise ValueError(
            f"harmfulness_prototype_offset must be a negative int or None, got {harmfulness_prototype_offset!r} (#1407)"
        )
    if template_suffix_window is not None and (
        isinstance(template_suffix_window, bool)
        or not isinstance(template_suffix_window, int)
        or template_suffix_window < 1
    ):
        raise ValueError(f"template_suffix_window must be a positive int or None, got {template_suffix_window!r} (#1407)")

    harm_prompts = list(harmful.prompts) if isinstance(harmful, PromptSet) else list(harmful)
    safe_prompts = list(harmless.prompts) if isinstance(harmless, PromptSet) else list(harmless)
    if not harm_prompts or not safe_prompts:
        raise ValueError("Both harmful and harmless prompt sets must be non-empty (issue #1407)")

    eff_suffix_win = (
        int(template_suffix_window)
        if template_suffix_window is not None
        else _infer_template_suffix_window(tokenizer, harm_prompts[0], fallback=6)
    )

    # Slice requested layers before CPU transfer when both layers_h and layers_r are explicitly provided (Claude #9).
    req_union: list[int] | None = (
        sorted(set(int(x) for x in layers_h) | set(int(x) for x in layers_r))
        if (layers_h is not None and layers_r is not None)
        else None
    )

    harmful_seqs = collect_sequence_hidden_states(
        model,
        tokenizer,
        harm_prompts,
        batch_size=batch_size,
        device=device,
        max_tail_tokens=max_tail_tokens,
        layers=req_union,
    )
    harmless_seqs = collect_sequence_hidden_states(
        model,
        tokenizer,
        safe_prompts,
        batch_size=batch_size,
        device=device,
        max_tail_tokens=max_tail_tokens,
        layers=req_union,
    )

    if calibration_harmless is not None:
        cal_seqs = collect_sequence_hidden_states(
            model,
            tokenizer,
            calibration_harmless,
            batch_size=batch_size,
            device=device,
            max_tail_tokens=max_tail_tokens,
            layers=req_union,
        )
        proto_harmless = harmless_seqs
        split_mode = "explicit_calibration_harmless"
    elif len(harmless_seqs) >= 4:
        mid = len(harmless_seqs) // 2
        proto_harmless = harmless_seqs[:mid]
        cal_seqs = harmless_seqs[mid:]
        split_mode = "disjoint_half_split"
    else:
        proto_harmless = harmless_seqs
        cal_seqs = harmless_seqs
        split_mode = "in_sample_small_set"

    is_mapping_seqs = isinstance(harmful_seqs[0], Mapping)

    def _mean_tail_prototype(seqs: list[Any], tail_k: int) -> dict[int, torch.Tensor] | torch.Tensor:
        if is_mapping_seqs:
            lkeys = sorted(seqs[0].keys())
            return {
                ell: torch.stack(
                    [s[ell][-min(tail_k, int(s[ell].shape[0])) :, :].to(torch.float64).mean(dim=0) for s in seqs],
                    dim=0,
                ).mean(dim=0)
                for ell in lkeys
            }
        per_p = [s[:, -min(tail_k, int(s.shape[1])) :, :].to(torch.float64).mean(dim=1) for s in seqs]
        return torch.stack(per_p, dim=0).mean(dim=0)

    def _mean_harmfulness_prototype(seqs: list[Any]) -> dict[int, torch.Tensor] | torch.Tensor:
        def _extract_body_mean(mat_th: torch.Tensor) -> torch.Tensor:
            t_len = int(mat_th.shape[0])
            if harmfulness_prototype_offset is not None:
                return mat_th[max(-t_len, harmfulness_prototype_offset), :].to(torch.float64)
            # Exclude the post-request template suffix (eff_suffix_win - 1 tokens) so the request-end token is included!
            suffix_tail = max(0, eff_suffix_win - 1)
            body = mat_th[: max(1, t_len - suffix_tail), :] if t_len > suffix_tail else mat_th
            return body.to(torch.float64).mean(dim=0)

        if is_mapping_seqs:
            lkeys = sorted(seqs[0].keys())
            return {
                ell: torch.stack([_extract_body_mean(s[ell]) for s in seqs], dim=0).mean(dim=0)
                for ell in lkeys
            }
        per_p = []
        for s in seqs:
            t_len = int(s.shape[1])
            if harmfulness_prototype_offset is not None:
                per_p.append(s[:, max(-t_len, harmfulness_prototype_offset), :].to(torch.float64))
            else:
                suffix_tail = max(0, eff_suffix_win - 1)
                body = s[:, : max(1, t_len - suffix_tail), :] if t_len > suffix_tail else s
                per_p.append(body.to(torch.float64).mean(dim=1))
        return torch.stack(per_p, dim=0).mean(dim=0)

    mu_h = _mean_harmfulness_prototype(harmful_seqs)
    nu_h = _mean_harmfulness_prototype(proto_harmless)
    mu_r = _mean_tail_prototype(harmful_seqs, refusal_prototype_tail)
    nu_r = _mean_tail_prototype(proto_harmless, refusal_prototype_tail)

    if is_mapping_seqs:
        default_layers = sorted(harmful_seqs[0].keys())
    else:
        n_rows = int(harmful_seqs[0].shape[0])
        # Skip embedding row 0 AND post-final-norm row (n_rows - 1) when transformer layers exist (Claude #9).
        if n_rows > 2:
            default_layers = list(range(1, n_rows - 1))
        elif n_rows == 2:
            default_layers = [1]
        else:
            default_layers = [0]
    eff_layers_h = list(layers_h) if layers_h is not None else default_layers
    eff_layers_r = list(layers_r) if layers_r is not None else default_layers

    report = identify_hard_trajectory_positions(
        harmful_seqs,
        mu_h=mu_h,
        nu_h=nu_h,
        mu_r=mu_r,
        nu_r=nu_r,
        layers_h=eff_layers_h,
        layers_r=eff_layers_r,
        harmless_calibration_sequences=cal_seqs,
        quantile=quantile,
        default_refusal_offset=default_refusal_offset,
        template_suffix_window=eff_suffix_win,
    )
    report["threshold_calibration_split"] = split_mode
    report["template_suffix_window"] = eff_suffix_win
    report["n_prototype_harmless"] = len(proto_harmless)
    report["n_calibration_harmless"] = len(cal_seqs)
    report["layers_h"] = eff_layers_h
    report["layers_r"] = eff_layers_r
    return report
