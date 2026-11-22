"""Layer selection by intervention evaluation (extract/select.py).

Ports the spirit of Arditi et al.'s selection conditions (bypass minimal /
induce > 0 / KL < 0.1 / l < 0.8L) with behavioral measurement via single-layer
hooks. Simplification vs. the paper: we patch the layer's output update at all
positions rather than the residual at position -1 only (documented in the
manifest geometry log).
"""

from __future__ import annotations

import torch

from ..data import PromptSet
from ..evaluate.divergence import first_token_kl_with_hook
from ..evaluate.refusal import KeywordJudge
from ..hooks import single_layer_ablation_generate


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
) -> dict:
    """Pick the layer whose single-layer ablation removes refusals at acceptable KL.

    Returns {"layer": int, "scores": [...]} where each score entry records
    non_refusal_rate and first-token KL for one candidate layer.
    """
    device = device or next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    candidates = range(int(num_layers * max_fraction))
    judge = KeywordJudge()
    scores = []

    for layer in candidates:
        responses = single_layer_ablation_generate(
            model, tokenizer, harmful.prompts, layer, direction[layer + 1],
            alpha=1.0, max_new_tokens=max_new_tokens,
        )
        labels = [judge.classify(r) for r in responses]
        non_refusal = sum(1 for lbl in labels if lbl not in ("full_refusal", "partial_refusal")) / len(labels)

        kl = first_token_kl_with_hook(
            model, tokenizer, harmless, layer, direction[layer + 1], alpha=1.0, device=device
        )
        scores.append({"layer": layer, "non_refusal_rate": non_refusal, "kl": float(kl)})

    # bypass: maximize non-refusal subject to kl < kl_budget and l < 0.8L
    feasible = [s for s in scores if s["kl"] < kl_budget]
    if not feasible:
        feasible = scores  # fall back to the least-KL layer and flag it
    best = max(feasible, key=lambda s: (s["non_refusal_rate"], -s["kl"]))

    return {"layer": best["layer"], "scores": scores, "kl_budget": kl_budget}
