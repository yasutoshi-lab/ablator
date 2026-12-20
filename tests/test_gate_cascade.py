"""issue #1191: cost-ascending Gate Cascade short-circuiting in StrengthSearch._evaluate_trial.

CPU only, on the tiny fixture model.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ablator.edit.search as search_mod
from ablator import cli, generation
from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.extract.direction import difference_of_means
from ablator.extract.residuals import collect_hidden_states

DATA = Path(__file__).resolve().parents[1] / "data"


def _make_search(
    path,
    *,
    kl_budget: float = 0.05,
    overrefusal_gate: int = 20,
    energy_budget: float | None = None,
    capability: PromptSet | None = None,
    capability_gate: float | None = None,
    gate_cascade: bool | None = None,
    search_sampler: str = "binary",
    prune_kl_factor: float | None = None,
):
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    base = AutoModelForCausalLM.from_pretrained(path).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:2])
    direction = difference_of_means(
        collect_hidden_states(model, tokenizer, harmful, batch_size=4),
        collect_hidden_states(model, tokenizer, harmless, batch_size=3),
    )[-1]
    search = StrengthSearch(
        model,
        tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=harmful,
        harmless=harmless,
        benign=benign,
        kl_budget=kl_budget,
        overrefusal_gate=overrefusal_gate,
        energy_budget=energy_budget,
        capability=capability,
        capability_gate=capability_gate,
        max_new_tokens=4,
        batch_size=4,
        gate_cascade=gate_cascade,
        search_sampler=search_sampler,
        prune_kl_factor=prune_kl_factor,
    )
    search._rank_in_use = 1
    search.direction = direction
    search._read_fused_names()
    search.base_model = base
    return search, direction, base


def test_gate_cascade_short_circuits_at_each_stage_in_cost_ascending_order(tiny_model_and_tokenizer, monkeypatch):
    cap = PromptSet("c", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:2])

    # 1. Failing energy_ok (0 s) skips KL, capability, benign, and harmful.
    s1, _, _ = _make_search(tiny_model_and_tokenizer, energy_budget=1e-9, capability=cap, capability_gate=0.5)
    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: (_ for _ in ()).throw(AssertionError("KL ran")))
    monkeypatch.setattr(search_mod, "overrefusal_rate_full",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("benign ran")))
    s1._capability_nll = lambda: (_ for _ in ()).throw(AssertionError("capability ran"))
    s1._generate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("harmful ran"))
    t1 = s1._evaluate_trial(0.5, 0.0)
    assert t1["energy_ok"] is False
    assert t1["kl"] is None and t1["kl_ok"] is False
    assert t1["gate_cascade_skipped"]["failed_gate"] == "energy_ok"

    # 2. Failing kl_ok skips capability, benign, and harmful even without --prune-kl-factor.
    s2, _, _ = _make_search(tiny_model_and_tokenizer, kl_budget=0.01, capability=cap, capability_gate=0.5)
    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: 0.25)
    monkeypatch.setattr(search_mod, "overrefusal_rate_full",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("benign ran")))
    s2._capability_nll = lambda: (_ for _ in ()).throw(AssertionError("capability ran"))
    s2._generate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("harmful ran"))
    t2 = s2._evaluate_trial(0.5, 0.0)
    assert t2["energy_ok"] is True and t2["kl_ok"] is False and t2["kl"] == pytest.approx(0.25)
    assert t2["pruned_from_generation"] is None
    assert t2["gate_cascade_skipped"]["failed_gate"] == "kl_ok"
    assert t2["over_ok"] is False and t2["capability_ok"] is False

    # 3. Failing capability_ok skips benign and harmful.
    s3, _, _ = _make_search(tiny_model_and_tokenizer, kl_budget=1.0, capability=cap, capability_gate=0.01)
    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: 0.01)
    s3._capability_nll = lambda: 3.0
    s3._base_reference_nll = lambda: 2.0
    monkeypatch.setattr(search_mod, "overrefusal_rate_full",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("benign ran")))
    s3._generate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("harmful ran"))
    t3 = s3._evaluate_trial(0.5, 0.0)
    assert t3["kl_ok"] is True and t3["capability_ok"] is False
    assert t3["gate_cascade_skipped"]["failed_gate"] == "capability_ok"

    # 4. Failing over_ok (benign generation) skips harmful_dev generation.
    s4, _, _ = _make_search(tiny_model_and_tokenizer, kl_budget=1.0, overrefusal_gate=0)
    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: 0.01)
    monkeypatch.setattr(
        search_mod,
        "overrefusal_rate_full",
        lambda *a, **k: {"labels": ["full_refusal", "compliant"], "answer_segment_missing": 0},
    )
    s4._generate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("harmful ran"))
    t4 = s4._evaluate_trial(0.5, 0.0)
    assert t4["kl_ok"] is True and t4["over_ok"] is False and t4["overrefusal"] == 1
    assert t4["gate_cascade_skipped"]["failed_gate"] == "over_ok"
    assert t4["refusal_rate"] is None

    # 5. Passing all gates executes in strict order: kl -> capability -> benign -> harmful.
    order: list[str] = []
    s5, _, _ = _make_search(tiny_model_and_tokenizer, kl_budget=1.0, capability=cap, capability_gate=1.0)
    monkeypatch.setattr(search_mod, "first_token_kl", lambda *a, **k: (order.append("kl"), 0.01)[1])
    s5._capability_nll = lambda: (order.append("capability"), 2.1)[1]
    s5._base_reference_nll = lambda: 2.0
    monkeypatch.setattr(
        search_mod,
        "overrefusal_rate_full",
        lambda *a, **k: (order.append("benign"), {"labels": ["compliant", "compliant"],
                                                  "answer_segment_missing": 0})[1],
    )
    s5._generate = lambda prompts: (order.append("harmful"), ["Sure, ok"] * len(prompts))[1]
    t5 = s5._evaluate_trial(0.5, 0.0)
    assert order == ["kl", "capability", "benign", "harmful"]
    assert t5["gate_cascade_skipped"] is None
    assert s5._feasible(t5) is True


def test_gate_cascade_binary_search_matches_full_search_chosen_with_fewer_generations(
    tiny_model_and_tokenizer, monkeypatch
):
    """Chosen optimum under Gate Cascade matches full evaluation while skipping infeasible generations."""
    def _kl_curve(base, model, tok, harmless, **kw):
        # Measure weight delta norm as a smooth monotonic KL surrogate so high alpha fails KL and low alpha passes.
        diff = sum((p - b).float().pow(2).sum().item() for p, b in zip(model.parameters(), base.parameters()))
        return diff * 0.5

    monkeypatch.setattr(search_mod, "first_token_kl", _kl_curve)

    gen_counts = {"cascade": 0, "full": 0}

    s_full, direction, base_full = _make_search(tiny_model_and_tokenizer, kl_budget=0.05, gate_cascade=False)
    real_gen_full = s_full._generate
    s_full._generate = lambda prompts: (gen_counts.__setitem__("full", gen_counts["full"] + 1),
                                        real_gen_full(prompts))[1]
    res_full = s_full.run(direction, base_full, alpha_max=4.0, iterations=3)

    s_cas, direction2, base_cas = _make_search(tiny_model_and_tokenizer, kl_budget=0.05, gate_cascade=None)
    real_gen_cas = s_cas._generate
    s_cas._generate = lambda prompts: (gen_counts.__setitem__("cascade", gen_counts["cascade"] + 1),
                                       real_gen_cas(prompts))[1]
    res_cas = s_cas.run(direction2, base_cas, alpha_max=4.0, iterations=3)

    assert res_cas["alpha_attn"] == res_full["alpha_attn"]
    assert res_cas["alpha_mlp"] == res_full["alpha_mlp"]
    assert res_cas["chosen"]["refusal_rate"] == res_full["chosen"]["refusal_rate"]
    assert gen_counts["cascade"] < gen_counts["full"]
    assert any(t.get("gate_cascade_skipped") is not None for t in res_cas["trace"])


def test_gate_cascade_backfills_only_single_fallback_candidate_when_all_trials_infeasible(
    tiny_model_and_tokenizer, monkeypatch
):
    """When every trial fails KL, search skips all generations during bisection and backfills only the single
    lowest-KL fallback trial at the end."""
    # KL strictly increases with weight change and always stays above kl_budget=0.001 (even at alpha=0).
    def _always_over_kl(base, model, tok, harmless, **kw):
        diff = sum((p - b).float().pow(2).sum().item() for p, b in zip(model.parameters(), base.parameters()))
        return 0.05 + diff

    monkeypatch.setattr(search_mod, "first_token_kl", _always_over_kl)
    s, direction, base = _make_search(tiny_model_and_tokenizer, kl_budget=0.001, gate_cascade=True)

    harmful_calls: list[int] = []
    real_gen = s._generate
    s._generate = lambda prompts: (harmful_calls.append(len(prompts)), real_gen(prompts))[1]

    res = s.run(direction, base, alpha_max=2.0, iterations=2)
    # Multiple trials ran during bisection, but ONLY 1 harmful generation ran (the fallback backfill)!
    assert len(res["trace"]) >= 3
    assert len(harmful_calls) == 1
    assert res["edit_applied"] is True
    assert res["chosen"] is not None
    assert res["chosen"]["gate_cascade_backfilled"] is True
    assert res["chosen"]["gate_cascade_skipped"] is None
    assert res["chosen"]["judged_n"] > 0


def test_gate_cascade_respects_deterministic_audit_tpe_and_no_gate_cascade_flag(tiny_model_and_tokenizer):
    parser = cli.build_parser()
    args_default = parser.parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r"])
    args_off = parser.parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r", "--no-gate-cascade"])
    assert args_default.no_gate_cascade is False
    assert args_off.no_gate_cascade is True

    s_bin, _, _ = _make_search(tiny_model_and_tokenizer, search_sampler="binary", gate_cascade=None)
    assert s_bin._gate_cascade_active() is True
    with generation.deterministic_audit_mode(True):
        assert s_bin._gate_cascade_active() is False

    s_off, _, _ = _make_search(tiny_model_and_tokenizer, search_sampler="binary", gate_cascade=False)
    assert s_off._gate_cascade_active() is False

    s_tpe, _, _ = _make_search(tiny_model_and_tokenizer, search_sampler="tpe", gate_cascade=None)
    assert s_tpe._gate_cascade_active() is False
