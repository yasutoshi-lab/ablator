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
    # The gate record names the count the rank gates were read on, not the caller's.
    assert result["m_tests"] == planned


def test_the_capability_counterfactual_is_decided_on_the_count_the_choice_was():
    """The choice without the capability gate is decided on the same corrected count as the run's own choice, so a
    gap only the two-candidate floor clears is not read as a change the gate made (issue #583, review round 1)."""
    from types import SimpleNamespace

    from ablator.edit.search import StrengthSearch

    s = object.__new__(StrengthSearch)
    s.capability_gate, s.degeneration_gate, s.energy_budget = 0.5, None, None
    s.kl_budget, s.refusal_target, s.overrefusal_gate, s.max_new_tokens = None, None, None, 48
    s.capability = SimpleNamespace(prompts=[0])
    s._base_capability_nll = 0.1
    s._capability_scores = [(0.1, 4), (0.2, 6)]
    s._scored_stop = {}
    s.m_tests = 1
    n = 32
    s.harmful_dev = SimpleNamespace(prompts=[0] * n)
    planned = 40
    tie = lambda t: (t["rank"], t["chosen"]["kl"])

    def trial(alpha, rate):
        return {"alpha_attn": alpha, "alpha_mlp": 0.0, "kl": 0.01, "refusal_rate": rate, "judged_n": n,
                "kl_ok": True, "over_ok": True, "energy_ok": True, "degeneration_ok": True, "capability_ok": True,
                "capability_excess": -0.1}

    # Every trial passes the gate, and the 7-item gap clears the floor two comparisons put but not the planned one,
    # so the run's choice fell back to rank 1 and the counterfactual lands on it too.
    rank1 = {"rank": 1, "chosen": trial(0.5, 0.30), "trials": [trial(0.5, 0.30)]}
    rank2 = {"rank": 2, "chosen": trial(0.4, 0.30 - 7 / n), "trials": [trial(0.4, 0.30 - 7 / n)]}
    rec = s._gate_record([rank1, rank2], rank1, tie, m_tests=planned, selection_m_tests=planned)
    assert rec["m_tests"] == planned
    assert rec["capability_gate_excluded_candidates"] == 0
    assert rec["capability_choice_without_gate"]["rank"] == 1
    assert rec["capability_gate_binding"] is False
