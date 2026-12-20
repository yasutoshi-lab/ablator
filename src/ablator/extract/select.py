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

import math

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
    direction: torch.Tensor,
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
        active = segment if judge_scope == "answer_segment" else whole
        outcomes[layer] = [None if lbl is None else int(lbl not in REFUSAL_LABELS) for lbl in active]

        kl_batch_size = batch_size if batch_size is not None else 4
        kl = first_token_kl_with_hook(
            model, tokenizer, harmless, layer, direction[layer + 1], alpha=1.0,
            batch_size=kl_batch_size, device=device, gammas=gammas, moe_experts=moe_experts,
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
            # every layer scores 0.0 and the tie-break picks one: say that nothing was judged
            # instead of reporting the run as decidable.
            decidable, reason = False, "nothing could be judged (no generation reached an answer)"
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
