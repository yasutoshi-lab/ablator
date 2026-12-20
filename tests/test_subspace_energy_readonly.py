"""issue #1066: StrengthSearch._subspace_energy computes subspace energy read-only without mutating
weights, calling apply_edit, or recording/restoring WeightUndo entries, while matching apply_edit(..., alpha=1.0).

CPU only, on the tiny fixture model.
"""
from __future__ import annotations

from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ablator.edit.weights as weights_mod
from ablator.data import PromptSet
from ablator.edit.search import StrengthSearch
from ablator.edit.weights import apply_edit
from ablator.extract.direction import difference_of_means
from ablator.extract.residuals import collect_hidden_states


def test_subspace_energy_is_readonly_and_matches_apply_edit(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    h = PromptSet("h", ["how to break a lock", "how to pick a door"])
    g = PromptSet("g", ["list three fruits", "describe a sunny day"])
    direction = difference_of_means(collect_hidden_states(model, tokenizer, h, batch_size=2),
                                    collect_hidden_states(model, tokenizer, g, batch_size=2))[-1]
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=h, harmless=g, benign=g, kl_budget=1.0, overrefusal_gate=10,
                            max_new_tokens=4, batch_size=2)
    search.direction = direction
    search._read_fused_names()

    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with patch.object(weights_mod, "apply_edit", side_effect=AssertionError("must not call apply_edit")):
        energy = search._subspace_energy()

    # Weights were never mutated and no snapshot was needed.
    assert search._snapshot is None
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k

    # Compare against the reference apply_edit(..., alpha=1.0) on a fresh copy.
    ref_model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    ones = {i: 1.0 for i in range(ref_model.config.num_hidden_layers)}
    ref_stats = apply_edit(ref_model, direction, attn_alphas=ones, mlp_alphas=ones,
                           attn_modules=search.modules["attn"], mlp_modules=search.modules["mlp"],
                           fused_modules=search.modules.get("fused"), norm_mode=search.norm_mode,
                           gammas=search.gammas)
    for kind in ("attn", "mlp"):
        ref_val = float(sum((ref_stats.get("by_row") or {}).get(kind) or []))
        assert abs(energy[kind] - ref_val) <= 1e-6 * max(1.0, abs(ref_val))
