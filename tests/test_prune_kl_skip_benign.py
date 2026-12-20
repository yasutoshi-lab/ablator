"""issue #1064: a trial pruned by --prune-kl-factor also skips benign generation and capability NLL.

CPU only, on the tiny fixture model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import ablator.edit.search as search_mod
from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.extract.direction import difference_of_means
from ablator.extract.residuals import collect_hidden_states

DATA = PROJECT_ROOT / "data"


def _make_search(path, *, trial_batch=None, capability=None):
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    base = AutoModelForCausalLM.from_pretrained(path).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    direction = difference_of_means(collect_hidden_states(model, tokenizer, harmful, batch_size=3),
                                    collect_hidden_states(model, tokenizer, harmless, batch_size=3))[-1]
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign,
                            kl_budget=0.001, overrefusal_gate=20, max_new_tokens=4, batch_size=3,
                            prune_kl_factor=2.0, trial_batch=trial_batch,
                            capability=capability, capability_gate=0.5 if capability is not None else None)
    return search, direction, base


def test_pruned_trial_skips_benign_generation_and_capability_nll(tiny_model_and_tokenizer, monkeypatch):
    cap = PromptSet("c", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:2])
    search, direction, base = _make_search(tiny_model_and_tokenizer, trial_batch="all", capability=cap)

    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: 0.05)

    def fail_overrefusal(*a, **k):
        raise AssertionError("overrefusal_rate_full must not run on a KL-pruned trial")

    def fail_trial_generate(*a, **k):
        raise AssertionError("_trial_generate must not run on a KL-pruned trial")

    def fail_capability(*a, **k):
        raise AssertionError("_capability_nll must not run on a KL-pruned trial")

    def fail_capability_values(*a, **k):
        raise AssertionError("_capability_values must not run when every trial is KL-pruned")

    monkeypatch.setattr(search_mod, "overrefusal_rate_full", fail_overrefusal)
    search._trial_generate = fail_trial_generate
    search._capability_nll = fail_capability
    search._capability_values = fail_capability_values

    result = search.run(direction, base, alpha_max=0.5, iterations=1)
    assert result["capability_reference_nll"] is None
    trial = result["trace"][0]
    assert trial["pruned_from_generation"] is not None
    assert trial["over_ok"] is False
    assert trial["overrefusal_decidable"] is False
    assert "pruned from generation" in (trial["over_not_read"] or "")
    assert trial["capability_nll"] is None
    assert trial["capability_excess"] is None
    assert trial["capability_ok"] is False
    assert "pruned from generation" in (trial["capability_not_read"] or "")
