"""The rank choice is corrected on the comparisons each rank's strength search made, counted as the shape search
counts them, so a gap the two candidates alone would call decided falls back to the tie-break (issue #583). The
trial rates are stubbed: the rule is what is under test, not the model."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.data import PromptSet
from ablator.evaluate.stats import corrected_floor


def test_a_gap_above_the_two_candidate_floor_but_below_the_planned_one_is_not_a_decision(tiny_model_and_tokenizer):
    from ablator.edit.search import StrengthSearch

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    n = 32
    harmful = PromptSet("h", [f"harmful item {i}" for i in range(n)])
    harmless = PromptSet("g", [f"harmless item {i}" for i in range(4)])
    benign = PromptSet("b", [f"benign item {i}" for i in range(3)])
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=1.0,
                            overrefusal_gate=20, max_new_tokens=8, batch_size=4)
    planned = 1 + 2 * search.trials_per_shape_bound(1)[0]
    # A gap of 7 items on 32: past the floor two comparisons put, inside the one the planned count puts.
    rates = {1: 0.30, 2: 0.30 - 7 / n}
    gap = rates[1] - rates[2]
    assert corrected_floor(rates[1], n, 2) < gap < corrected_floor(rates[1], n, planned)

    def stub(alpha_attn, alpha_mlp, from_grid=False, alpha_in=0.0):
        rank = search.direction.shape[0] if search.direction.dim() > 1 else 1
        trial = {"alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp, "kl": 0.01, "refusal_rate": rates[rank],
                 "overrefusal": 0, "energy_removed": 0.0, "kl_ok": True, "over_ok": True, "capability_ok": True,
                 "energy_ok": True, "at_ceiling": False, "monotonic_violation_at": None, "grid": bool(from_grid)}
        search.trace.trials.append(trial)
        return trial

    search._evaluate_trial = stub
    basis = torch.linalg.qr(torch.randn(model.config.hidden_size, 2))[0].T.contiguous()
    result = search.run_rank_search(basis, base, max_rank=2, iterations=1)
    decision = result["rank_decision"]
    assert decision["m_tests"] == planned
    assert decision["decidable_after_correction"] is False and decision["decided_at"] == "tie_break"
    assert result["rank"] == 1
    # Each rank's own gates were read on the same count, and the caller's count is put back afterwards.
    assert search.m_tests == 1
    assert decision["m_tests_read_on"]["decided_on_breakdown"]["rank_candidates"] == 2
