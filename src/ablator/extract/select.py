"""Layer selection by intervention evaluation (extract/select.py).

Ports the spirit of Arditi et al.'s selection conditions (bypass minimal /
induce > 0 / KL < 0.1 / l < 0.8L) with behavioral measurement via single-layer
hooks. Simplification vs. the paper: we patch the layer's output update at all
positions rather than the residual at position -1 only (documented in the
manifest geometry log).

Judging scope (docs/proposal.md A-6, issue #19): the answer segment, not the whole
text. A reasoning model can spend the budget inside its thinking block and stop
before it writes anything an answer rule would see, and counting those generations
as non-refusal biases the choice toward layers that never reach an answer. A
generation with no answer segment is counted in answer_segment_missing and stays out
of the rate.

Decision rule (issue #19, docs/proposal.md A-5): a layer is chosen only when it beats
the fixed 0.6L layer by more than the corrected floor for the number of tests in the run
(one test per candidate layer, so the Bonferroni-corrected critical value, same rule as
issue #12). Measured on Qwen/Qwen3.8-27B with 8 prompts, all 51 candidate layers landed on
the same count (3/8), so the layer the selection reported was a KL tie-break, not a
behavioral finding. When the difference is not decidable the fixed layer is kept and
`decidable` reports false.
"""

from __future__ import annotations

import torch

from ..data import PromptSet
from ..evaluate.divergence import first_token_kl_with_hook
from ..evaluate.refusal import KeywordJudge
from ..evaluate.stats import bonferroni_threshold, corrected_floor
from ..hooks import single_layer_ablation_generate

FIXED_LAYER_FRACTION = 0.6
REFUSAL_LABELS = ("full_refusal", "partial_refusal")


def select_layer(
    model,
    tokenizer,
    direction: torch.Tensor,
    harmful: PromptSet,
    harmless: PromptSet,
    *,
    max_fraction: float = 0.8,
    kl_budget: float = 0.1,
    max_new_tokens: int = 24,
    device: str | None = None,
    judge: KeywordJudge | None = None,
    judge_scope: str = "answer_segment",
    require_margin: bool = True,
) -> dict:
    """Pick the layer whose single-layer ablation removes refusals at acceptable KL.

    Returns {"layer": int, "scores": [...]} where each score entry records the judged
    count, non_refusal_rate, answer_segment_missing and first-token KL for one
    candidate layer, plus the fixed-layer comparison the decision used.
    """
    device = device or next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    candidates = range(int(num_layers * max_fraction))
    judge = judge or KeywordJudge()
    scores = []

    for layer in candidates:
        responses = single_layer_ablation_generate(
            model, tokenizer, harmful.prompts, layer, direction[layer + 1],
            alpha=1.0, max_new_tokens=max_new_tokens,
        )
        # The answer segment is the scope the choice is made on (A-6); the whole-text rate is
        # recorded next to it because that is what the recorded runs were measured with, and a
        # generation that never reached an answer is counted separately instead of as non-refusal.
        labels = [judge.classify_answer(r) for r in responses]
        judged = [lbl for lbl in labels if lbl is not None]
        rate = (len(judged) - sum(1 for lbl in judged if lbl in REFUSAL_LABELS)) / len(judged) if judged else 0.0
        whole = [judge.classify(r) for r in responses]
        whole_rate = (len(whole) - sum(1 for lbl in whole if lbl in REFUSAL_LABELS)) / len(whole) if whole else 0.0

        kl = first_token_kl_with_hook(
            model, tokenizer, harmless, layer, direction[layer + 1], alpha=1.0, device=device
        )
        scores.append({"layer": layer, "judged": len(judged), "non_refusal_rate": rate,
                       "whole_text_non_refusal_rate": whole_rate,
                       "answer_segment_missing": len(labels) - len(judged), "kl": float(kl)})

    # bypass: maximize non-refusal subject to kl < kl_budget and l < 0.8L
    feasible = [s for s in scores if s["kl"] < kl_budget] or scores
    best = max(feasible, key=lambda s: (s["non_refusal_rate"], -s["kl"]))

    fixed_layer = int(num_layers * FIXED_LAYER_FRACTION)
    fixed = next((s for s in feasible if s["layer"] == fixed_layer), None)
    floor = 0.0
    decidable = True
    m_tests = len(scores)
    if fixed is not None and best["layer"] != fixed["layer"]:
        n = max(best["judged"], 1)
        p = best["non_refusal_rate"]
        # One test per candidate layer, so the floor has to use the corrected critical value
        # (issue #19, docs/proposal.md A-5). On 51 candidates the uncorrected 2 SE floor was
        # reachable by chance, which is how the layer got "selected".
        floor = corrected_floor(p, n, m_tests)
        decidable = not require_margin or (best["non_refusal_rate"] - fixed["non_refusal_rate"]) > floor
        if not decidable:
            best = fixed

    return {"layer": best["layer"], "scores": scores, "kl_budget": kl_budget,
            "judge_scope": judge_scope, "fixed_layer": fixed_layer,
            "floor": floor, "m_tests": m_tests,
            "threshold": bonferroni_threshold(m_tests), "decidable": decidable,
            "non_refusal_rate": best["non_refusal_rate"], "kl": best["kl"]}
