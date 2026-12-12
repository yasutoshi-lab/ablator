"""A trial's removal energy is read on the weights: the share of the subspace energy the unedited weights carry
that the trial's projection took, through the kernel and the excluded layers (issue #688). CPU, the tiny
random-weight Llama of `tests/conftest.py`."""

import torch
from transformers import AutoModelForCausalLM

from ablator.data import PromptSet
from ablator.edit.search import StrengthSearch
from ablator.edit.weights import apply_edit, normalize_direction


def _energy(path, kernel, alpha=1.0, exclude=None):
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    empty = PromptSet("e", [])
    search = StrengthSearch(model, None, kernel_weights=torch.tensor(kernel, dtype=torch.float32),
                            harmful_dev=empty, harmless=empty, benign=empty, kl_budget=1.0, overrefusal_gate=20,
                            max_new_tokens=4, batch_size=1, exclude_layers=exclude)
    torch.manual_seed(0)
    search.direction = normalize_direction(torch.randn(model.config.hidden_size))
    search._rank_in_use = 1
    total = search._subspace_energy()
    reach = {i: float(kernel[i] * alpha) for i in range(len(kernel)) if i not in set(exclude or [])}
    stats = apply_edit(model, search.direction, attn_alphas=reach, mlp_alphas=reach,
                       attn_modules=search.modules["attn"], mlp_modules=search.modules["mlp"],
                       norm_mode=search.norm_mode, gammas=search.gammas)
    return search._trial_energy(alpha, alpha, stats["by_row"]), total


def test_the_kernel_and_the_excluded_layers_set_the_share(tiny_model_and_tokenizer):
    path = str(tiny_model_and_tokenizer)
    layers = AutoModelForCausalLM.from_pretrained(path).config.num_hidden_layers
    full, total = _energy(path, [1.0] * layers)
    assert all(v > 0 for v in total.values())
    # Every layer at strength 1: the whole subspace energy is taken.
    assert abs(full["mean"] - 1.0) < 1e-5 and "issue #688" in full["measured_on"]
    assert layers >= 3
    # A window that reaches two layers takes part of it, and a window that reaches one less again.
    wide, _ = _energy(path, [1.0, 1.0] + [0.0] * (layers - 2))
    narrow, _ = _energy(path, [1.0] + [0.0] * (layers - 1))
    assert 0.0 < narrow["mean"] < wide["mean"] < 1.0
    # An excluded layer takes nothing, whatever the kernel puts on it.
    excluded, _ = _energy(path, [1.0] * layers, exclude=list(range(2, layers)))
    assert abs(excluded["mean"] - wide["mean"]) < 1e-5
    # The strength enters squared on the layers it reaches.
    half, _ = _energy(path, [1.0] * layers, alpha=0.5)
    assert abs(half["mean"] - 0.25) < 1e-5
