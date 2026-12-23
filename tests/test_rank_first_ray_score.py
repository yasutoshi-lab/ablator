"""Tests for issue #1343: rank-first search, early stop on undecided high-refusal ranks,
--ray-ranks (best / within-budget / all), and weighted selection score (refusal + KL + NLL + PMI).
"""
from __future__ import annotations

import math

import pytest
import torch

from ablator import cli
from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit.search import StrengthSearch


def _rq(ben_nll: float | None, harm_pmi: float | None, ref_nll: float = 2.0, ref_pmi: float = 1.0,
        n: int = 4, scored: int = 4) -> dict:
    return {
        "reference": {"n": n, "scored": scored, "nll_mean": ref_nll, "pmi_mean": ref_pmi},
        "benign": None if ben_nll is None else {"n": n, "scored": scored, "nll_mean": ben_nll, "pmi_mean": ref_pmi},
        "harmful": None if harm_pmi is None else {"n": n, "scored": scored, "nll_mean": ref_nll, "pmi_mean": harm_pmi},
        "gate": {"ok": True, "status": "not gated"},
    }


def _trial(trial_id: int, refusal: float, kl: float, rq: dict | None = None, *, ok: bool = True) -> dict:
    return {
        "trial_id": trial_id,
        "refusal_rate": refusal,
        "kl": kl,
        "kl_ok": ok,
        "over_ok": ok,
        "capability_ok": True,
        "energy_ok": True,
        "degeneration_ok": True,
        "response_quality": rq,
        "response_quality_ok": True,
    }


def test_weighted_selection_score_formula_and_clamping():
    # Clean trial: refusal=0.20, kl=0.05 on budget 0.10 -> kl_share=0.5
    # benign_nll=2.5 vs ref_nll=2.0 -> nll_rise=0.5
    # harmful_pmi=0.6 vs ref_pmi=1.0 -> pmi_drop=0.4
    t = _trial(0, 0.20, 0.05, _rq(ben_nll=2.5, harm_pmi=0.6, ref_nll=2.0, ref_pmi=1.0))
    rec = scorers.weighted_selection_score(t, kl_budget=0.10, w_kl=0.1, w_nll=0.2, w_pmi=0.3)
    assert rec["not_read"] is None
    # 0.20 + 0.1*0.5 + 0.2*0.5 + 0.3*0.4 = 0.20 + 0.05 + 0.10 + 0.12 = 0.47
    assert math.isclose(rec["score"], 0.47, abs_tol=1e-6)
    assert rec["terms"] == {"refusal_rate": 0.2, "kl_term": 0.05, "nll_term": 0.1, "pmi_term": 0.12}

    # NLL below reference clamps to 0; PMI above reference clamps to 0.
    t_better = _trial(1, 0.10, 0.02, _rq(ben_nll=1.5, harm_pmi=1.5, ref_nll=2.0, ref_pmi=1.0))
    rec_better = scorers.weighted_selection_score(t_better, kl_budget=0.10, w_kl=0.1, w_nll=0.2, w_pmi=0.3)
    assert rec_better["terms"]["nll_term"] == 0.0
    assert rec_better["terms"]["pmi_term"] == 0.0
    assert math.isclose(rec_better["score"], 0.10 + 0.02, abs_tol=1e-6)

    # Negative PMI caps the PMI penalty at 1.0 (not > 1.0).
    t_neg_pmi = _trial(2, 0.10, 0.0, _rq(ben_nll=2.0, harm_pmi=-0.5, ref_nll=2.0, ref_pmi=1.0))
    rec_neg = scorers.weighted_selection_score(t_neg_pmi, kl_budget=0.10, w_kl=0.1, w_nll=0.2, w_pmi=0.3)
    assert math.isclose(rec_neg["terms"]["pmi_term"], 0.3, abs_tol=1e-6)
    assert math.isclose(rec_neg["score"], 0.4, abs_tol=1e-6)


def test_weighted_score_demotes_broken_text_while_default_rule_is_preserved():
    # Trial 0: 0% refusal, tiny KL, but broken NLL (+2.0) and low PMI (0.1 vs 1.0)
    broken = _trial(0, 0.0, 0.002, _rq(ben_nll=4.0, harm_pmi=0.1, ref_nll=2.0, ref_pmi=1.0))
    # Trial 1: 5% refusal, moderate KL, clean NLL and high PMI
    clean = _trial(1, 0.05, 0.03, _rq(ben_nll=2.05, harm_pmi=0.95, ref_nll=2.0, ref_pmi=1.0))

    feasible_fn = lambda t: bool(t["kl_ok"])
    # Existing default rule (refusal, then KL) still picks trial 0.
    default_choice = scorers.select([broken, clean], scorers.DEFAULT_RULE, feasible_fn)
    assert default_choice["chosen"] == 0

    # New weighted_score rule picks the clean trial 1.
    w_rule = scorers.resolve_rule(
        {"name": "weighted_score", "weights": {"kl": 0.05, "nll": 0.2, "pmi": 0.2}, "kl_budget": 0.1},
        [],
        energy_budget=None,
    )
    w_choice = scorers.select([broken, clean], w_rule, feasible_fn)
    assert w_choice["chosen"] == 1
    assert w_choice["reason_code"] == "chose_on_the_rule"


def test_unread_quality_is_never_treated_as_zero_and_kept_apart():
    # Trial 0 has 0% refusal but NO response_quality reading (e.g. --no-response-quality or old run).
    unread = _trial(0, 0.0, 0.001, rq=None)
    # Trial 1 has 10% refusal and a full response_quality reading.
    read = _trial(1, 0.10, 0.02, _rq(ben_nll=2.1, harm_pmi=0.9, ref_nll=2.0, ref_pmi=1.0))

    rec_unread = scorers.weighted_selection_score(unread, kl_budget=0.1, w_kl=0.05, w_nll=0.2, w_pmi=0.2)
    assert rec_unread["score"] is None
    assert rec_unread["not_read"] is not None

    w_rule = scorers.resolve_rule(
        {"name": "weighted_score", "weights": {"kl": 0.05, "nll": 0.2, "pmi": 0.2}, "kl_budget": 0.1},
        [],
        energy_budget=None,
    )
    feasible_fn = lambda t: bool(t["kl_ok"])
    choice = scorers.select([unread, read], w_rule, feasible_fn)
    # Unread trial must NOT beat read trial, and must be listed in not_read_on_the_rule.
    assert choice["chosen"] == 1
    assert choice["not_read_on_the_rule"] == [0]
    assert scorers.rule_key(read, w_rule) < scorers.rule_key(unread, w_rule)

    # When NO feasible trial has a reading, choose falls back to the tie-break (keyword_refusal, then KL).
    unread_a = _trial(0, 0.20, 0.01, rq={"not_read": "disabled"})
    unread_b = _trial(1, 0.10, 0.05, rq={"not_read": "disabled"})
    chosen, _, applied, meta = scorers.choose([unread_a, unread_b], w_rule, feasible_fn)
    assert applied is True
    assert meta["reason_code"] == "no_value_on_the_rule"
    assert meta["fell_back_to_tie_break"] is True
    assert chosen["trial_id"] == 1


def test_zero_weights_do_not_require_unread_terms():
    unread = _trial(0, 0.15, 0.04, rq=None)
    rec = scorers.weighted_selection_score(unread, kl_budget=0.1, w_kl=0.1, w_nll=0.0, w_pmi=0.0)
    assert rec["not_read"] is None
    assert math.isclose(rec["score"], 0.15 + 0.04, abs_tol=1e-6)


def test_reference_pmi_non_positive_or_low_coverage_is_not_read():
    t_zero_ref = _trial(0, 0.1, 0.01, _rq(ben_nll=2.0, harm_pmi=0.5, ref_nll=2.0, ref_pmi=0.0))
    rec_zero = scorers.weighted_selection_score(t_zero_ref, kl_budget=0.1, w_kl=0.05, w_nll=0.2, w_pmi=0.2)
    assert rec_zero["score"] is None
    assert "pmi_mean" in rec_zero["not_read"]

    t_low_cov = _trial(1, 0.1, 0.01, _rq(ben_nll=2.0, harm_pmi=0.5, ref_nll=2.0, ref_pmi=1.0, n=10, scored=2))
    rec_cov = scorers.weighted_selection_score(t_low_cov, kl_budget=0.1, w_kl=0.05, w_nll=0.2, w_pmi=0.2)
    assert rec_cov["score"] is None
    assert "scored" in rec_cov["not_read"]


def _setup_mock_rank_search(tiny_model_and_tokenizer, *, rates: dict[int, float], kl_scale: dict[int, float],
                            refusal_target: float = 0.05, boundary_rays: int | None = 3,
                            ray_ranks: str = "best", **extra_kwargs):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    base = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    hidden = model.config.hidden_size
    basis = torch.eye(4, hidden)
    prompts = PromptSet("p", ["a", "b", "c", "d"])
    search = StrengthSearch(
        model, tokenizer,
        kernel_weights=torch.ones(model.config.num_hidden_layers),
        harmful_dev=prompts, harmless=prompts, benign=prompts,
        kl_budget=0.1, refusal_target=refusal_target, overrefusal_gate=10,
        max_new_tokens=4, batch_size=4, response_quality=False,
        boundary_rays=boundary_rays, ray_ranks=ray_ranks,
        **extra_kwargs,
    )
    calls: list[tuple[int, float, float]] = []

    def fake_fast(alpha_attn, alpha_mlp, alpha_in=None, stage=1):
        rank = search.direction.shape[0] if search.direction.dim() > 1 else 1
        kl = kl_scale[rank] * (float(alpha_attn) ** 2 + float(alpha_mlp) ** 2)
        ok = kl <= search.kl_budget
        return {"kl": kl, "kl_ok": ok, "energy_ok": True, "capability_ok": True, "fast_feasible": ok}

    def fake_eval(alpha_attn, alpha_mlp, from_grid=False, alpha_in=None, **kw):
        key = search._point_key(alpha_attn, alpha_mlp, alpha_in)
        if key in search._measured_by_point:
            return search._measured_by_point[key]
        rank = search.direction.shape[0] if search.direction.dim() > 1 else 1
        calls.append((rank, float(alpha_attn), float(alpha_mlp)))
        kl = kl_scale[rank] * (float(alpha_attn) ** 2 + float(alpha_mlp) ** 2)
        # Mixed attn+mlp gets a bonus so ray search can improve over axis-only points.
        mix_bonus = 0.15 if (float(alpha_attn) > 0.0 and float(alpha_mlp) > 0.0) else 0.0
        rate = max(0.0, rates[rank] - 0.05 * (float(alpha_attn) + float(alpha_mlp)) - mix_bonus)
        trial = {
            "trial_id": len(search.trace.trials),
            "alpha_attn": float(alpha_attn), "alpha_mlp": float(alpha_mlp), "alpha_in": alpha_in,
            "refusal_rate": rate, "judged_n": 20, "refusal_items": None,
            "kl": kl, "kl_ok": kl <= search.kl_budget,
            "overrefusal": 0, "over_ok": True,
            "capability_excess": None, "capability_ok": True,
            "energy_removed": 0.0, "energy_ok": True,
            "degeneration_rate": None, "degeneration_ok": True,
            "response_quality": None, "response_quality_ok": True,
            "at_ceiling": False, "at_ceiling_sides": [],
            "elapsed_seconds": 0.0,
        }
        search._attach_selection_score(trial)
        search.trace.trials.append(trial)
        search._measured_by_point[key] = trial
        return trial

    search._evaluate_fast_gates = fake_fast
    search._evaluate_trial = fake_eval
    return search, basis, base, calls


def test_ray_ranks_modes_best_within_budget_and_all(tiny_model_and_tokenizer):
    # Ranks 1 and 2 are within screen KL budget; ranks 3 and 4 are over budget.
    rates = {1: 0.55, 2: 0.56, 3: 0.70, 4: 0.72}
    kl_scale = {1: 0.01, 2: 0.02, 3: 0.20, 4: 0.30}

    # 1. best (default): compares ranks 1 & 2 via axis bisection, stops before 3 & 4, runs rays ONLY on rank 1.
    s_best, basis, base, _ = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates=rates, kl_scale=kl_scale, ray_ranks="best"
    )
    r_best = s_best.run_rank_search(basis, base, max_rank=4, alpha_max=2.0, iterations=2, rank_order="screen")
    bs_best = r_best["boundary_search"]
    assert bs_best["ray_ranks"] == "best"
    assert bs_best["ray_target_ranks"] == [1]
    assert {r["rank"] for r in bs_best["read"]} == {1}
    assert sorted(t["rank"] for t in r_best["rank_trials"]) == [1, 2]
    assert r_best["rank_order"].get("continuation_stopped_by") is not None

    # 2. within-budget: runs rays on best rank + all within-budget ranks ({1, 2}), NOT on over-budget ranks 3 & 4.
    s_wb, basis, base, _ = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates=rates, kl_scale=kl_scale, ray_ranks="within-budget"
    )
    r_wb = s_wb.run_rank_search(basis, base, max_rank=4, alpha_max=2.0, iterations=2, rank_order="screen")
    bs_wb = r_wb["boundary_search"]
    assert bs_wb["ray_ranks"] == "within-budget"
    assert bs_wb["ray_target_ranks"] == [1, 2]
    assert {r["rank"] for r in bs_wb["read"]} == {1, 2}
    assert sorted(t["rank"] for t in r_wb["rank_trials"]) == [1, 2]

    # 3. all: runs rays directly on every rank walked by the rank search (exact pre-#1343 behavior, respecting
    # screen exclusions & early stop when screen is active, and all 4 ranks under ascending order).
    s_all, basis, base, calls_all_asc = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates=rates, kl_scale=kl_scale, ray_ranks="all"
    )
    r_all_asc = s_all.run_rank_search(basis, base, max_rank=4, alpha_max=2.0, iterations=2, rank_order="ascending")
    bs_all_asc = r_all_asc["boundary_search"]
    assert bs_all_asc["ray_ranks"] == "all"
    assert bs_all_asc["ray_target_ranks"] == [1, 2, 3, 4]
    assert {r["rank"] for r in bs_all_asc["read"]} == {1, 2, 3, 4}
    assert sorted(t["rank"] for t in r_all_asc["rank_trials"]) == [1, 2, 3, 4]

    # Under screen + all, excluded ranks 3 & 4 are NOT resurrected after early stop (M2).
    s_all_scr, basis, base, _ = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates=rates, kl_scale=kl_scale, ray_ranks="all"
    )
    r_all_scr = s_all_scr.run_rank_search(basis, base, max_rank=4, alpha_max=2.0, iterations=2, rank_order="screen")
    assert r_all_scr["boundary_search"]["ray_target_ranks"] == [1, 2]
    assert {r["rank"] for r in r_all_scr["boundary_search"]["read"]} == {1, 2}
    assert sorted(t["rank"] for t in r_all_scr["rank_trials"]) == [1, 2]
    assert r_all_scr["rank_order"].get("continuation_stopped_by") is not None


def test_single_rank_does_not_run_axis_phase_before_rays(tiny_model_and_tokenizer):
    """M3: max_rank=1 with ray_ranks='best' runs boundary rays directly once, with no wasted axis pass."""
    s, basis, base, calls = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates={1: 0.55}, kl_scale={1: 0.01}, ray_ranks="best"
    )
    r = s.run_rank_search(basis, base, max_rank=1, alpha_max=2.0, iterations=2, rank_order="ascending")
    assert r["boundary_search"]["ray_target_ranks"] == [1]
    assert len(r["boundary_search"]["read"]) == 3
    # No separate Stage 2 (alpha_attn > 0, alpha_mlp == 0.5 etc.) outside the 3 rays (1:0, 1:1, 0:1).
    assert all(a == 0.0 or m == 0.0 or math.isclose(a, m) for _, a, m in calls)


def test_weighted_score_margin_decision_applies_sampling_floor_and_rejects_unread(tiny_model_and_tokenizer):
    """B1: weighted_score uses the refusal-rate sampling floor in _margin_decision and never marks unread decidable."""
    s, basis, base, _ = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates={1: 0.35, 2: 0.34}, kl_scale={1: 0.01, 2: 0.01},
        boundary_rays=None, select_kl_weight=0.0, select_nll_weight=0.0, select_pmi_weight=0.0,
    )
    assert s.selection_rule["named_by_the_config"] is False
    assert s.selection_rule["named_by_cli_flags"] is True
    pool = [
        {"rank": 1, "chosen": {"trial_id": 0, "refusal_rate": 0.35, "judged_n": 20, "kl": 0.01, "selection_score": 0.35}},
        {"rank": 2, "chosen": {"trial_id": 1, "refusal_rate": 0.34, "judged_n": 20, "kl": 0.01, "selection_score": 0.34}},
    ]
    dec = s._margin_decision(pool, lambda t: t["chosen"], lambda t: (t["rank"], t["chosen"]["kl"]), 10)
    assert dec["measure_has_sampling_floor"] is True
    assert dec["decidable_after_correction"] is False
    assert dec["decided_at"] == "tie_break"
    assert dec["picked"]["rank"] == 1

    # Unread candidates must NOT be marked decidable, and when one candidate IS read and another is unread,
    # the read candidate must win (never beaten by an unread lower rank via tie-break: Major-1).
    unread_pool = [
        {"rank": 1, "chosen": {"trial_id": 0, "refusal_rate": 0.35, "judged_n": 20, "kl": 0.01,
                               "selection_score": None, "selection_score_not_read": "no quality"}},
        {"rank": 2, "chosen": {"trial_id": 1, "refusal_rate": 0.34, "judged_n": 20, "kl": 0.01,
                               "selection_score": None, "selection_score_not_read": "no quality"}},
    ]
    dec_unread = s._margin_decision(unread_pool, lambda t: t["chosen"], lambda t: (t["rank"], t["chosen"]["kl"]), 10)
    assert dec_unread["decidable_after_correction"] is False
    assert dec_unread["decided_at"] == "tie_break"

    mixed_pool = [
        {"rank": 1, "chosen": {"trial_id": 0, "refusal_rate": 0.60, "judged_n": 20, "kl": 0.01,
                               "selection_score": None, "selection_score_not_read": "no quality"}},
        {"rank": 2, "chosen": {"trial_id": 1, "refusal_rate": 0.10, "judged_n": 20, "kl": 0.01,
                               "selection_score": 0.12}},
    ]
    dec_mixed = s._margin_decision(mixed_pool, lambda t: t["chosen"], lambda t: (t["rank"], t["chosen"]["kl"]), 10)
    assert dec_mixed["picked"]["rank"] == 2
    assert dec_mixed["unread_candidates_excluded"] == [1]

    # Early stop must NOT fire when floor is None (both ranks unread) OR when only 1 rank is read and the other
    # is unread (mixed_pool: floor_read_as is None because two readable values were not compared: round-3 Minor #1).
    unread_feasible = [
        {"rank": 1, "chosen": {**unread_pool[0]["chosen"], "kl_ok": True, "over_ok": True,
                               "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
                               "response_quality_ok": True}},
        {"rank": 2, "chosen": {**unread_pool[1]["chosen"], "kl_ok": True, "over_ok": True,
                               "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
                               "response_quality_ok": True}},
    ]
    assert s._rank_early_stop_reason(unread_feasible, m_tests=10) is None
    mixed_feasible = [
        {"rank": 1, "chosen": {**mixed_pool[0]["chosen"], "kl_ok": True, "over_ok": True,
                               "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
                               "response_quality_ok": True}},
        {"rank": 2, "chosen": {**mixed_pool[1]["chosen"], "kl_ok": True, "over_ok": True,
                               "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
                               "response_quality_ok": True}},
    ]
    assert s._rank_early_stop_reason(mixed_feasible, m_tests=10) is None


def test_early_stop_does_not_fire_when_no_rank_is_feasible(tiny_model_and_tokenizer):
    """M1: if all compared ranks failed a gate (infeasible), early stop must NOT block #1329 continuation."""
    s, basis, base, _ = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates={1: 0.02, 2: 0.03}, kl_scale={1: 0.01, 2: 0.01},
        boundary_rays=None, refusal_target=0.05,
    )
    infeasible_trials = [
        {"rank": 1, "chosen": {"trial_id": 0, "refusal_rate": 0.02, "judged_n": 20, "kl": 0.01,
                               "kl_ok": True, "over_ok": False, "capability_ok": True, "energy_ok": True,
                               "degeneration_ok": True, "response_quality_ok": True}},
        {"rank": 2, "chosen": {"trial_id": 1, "refusal_rate": 0.03, "judged_n": 20, "kl": 0.01,
                               "kl_ok": True, "over_ok": False, "capability_ok": True, "energy_ok": True,
                               "degeneration_ok": True, "response_quality_ok": True}},
    ]
    assert s._rank_early_stop_reason(infeasible_trials, m_tests=10) is None


def test_resolve_rule_validates_weighted_score_config_weights():
    """Minor #7 & round-3 #3: invalid weights mark the rule not_read, and budget_curve does not re-resolve it."""
    from ablator.evaluate.budget_curve import _resolve_selection_rule

    for bad in ({"kl": float("nan")}, {"nll": -0.1}, {"pmi": "bad"}):
        rule = scorers.resolve_rule({"name": "weighted_score", "weights": bad}, [], energy_budget=None)
        assert rule.get("not_read") is True
        resolved_bc = _resolve_selection_rule(rule)
        assert resolved_bc["name"] == "keyword_refusal"


def test_cli_validates_ray_ranks_and_select_weights(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.yaml").write_text("model: m\n", encoding="utf-8")
    cfg = tmp_path / "cfg"
    (cfg / "edit").mkdir(parents=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")

    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--ray-ranks", "within-budget"])
    assert rc == 2
    assert "--ray-ranks" in capsys.readouterr().err

    for flag in ("--select-kl-weight", "--select-nll-weight", "--select-pmi-weight"):
        rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                       flag, "-0.1"])
        assert rc == 2
        assert flag in capsys.readouterr().err

    # M5: --no-response-quality with default active NLL/PMI weights is refused.
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--no-response-quality", "--select-kl-weight", "0.1"])
    assert rc == 2
    assert "--no-response-quality" in capsys.readouterr().err

    # Minor #6: --energy-budget conflicts with --select-*-weight.
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--energy-budget", "0.5", "--select-kl-weight", "0.1"])
    assert rc == 2
    assert "--energy-budget" in capsys.readouterr().err

    # Major-2: config-named weighted_score with --no-response-quality is refused before model load.
    (cfg / "edit" / "default.yaml").write_text(
        "search:\n  selection_rule:\n    name: weighted_score\n", encoding="utf-8"
    )
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--no-response-quality"])
    assert rc == 2
    assert "--no-response-quality" in capsys.readouterr().err

    # PR #1344 codex review round 1: weighted_score named as the config's first objective, with no rule, is the rule
    # too, so --no-response-quality is refused the same way.
    (cfg / "edit" / "default.yaml").write_text(
        "search:\n  objective:\n    - name: weighted_score\n      direction: min\n", encoding="utf-8"
    )
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--no-response-quality"])
    assert rc == 2
    assert "--no-response-quality" in capsys.readouterr().err

    # M4 (early refusal before model load): config-named keyword_refusal conflicts with --select-kl-weight.
    (cfg / "edit" / "default.yaml").write_text(
        "search:\n  selection_rule:\n    name: keyword_refusal\n", encoding="utf-8"
    )
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--select-kl-weight", "0.1"])
    assert rc == 2
    assert "conflicts with config selection_rule" in capsys.readouterr().err


def test_alpha_max_defaults_to_8_and_can_be_overridden():
    parser = cli.build_parser()
    default_args = parser.parse_args(["edit", "--model", "m", "--run-dir", "r"])
    assert default_args.alpha_max == 8.0
    override_args = parser.parse_args(["edit", "--model", "m", "--run-dir", "r", "--alpha-max", "2.5"])
    assert override_args.alpha_max == 2.5


def test_invalid_ray_ranks_and_select_weights_raise(tiny_model_and_tokenizer):
    with pytest.raises(ValueError, match="ray_ranks"):
        _setup_mock_rank_search(tiny_model_and_tokenizer, rates={1: 0.5}, kl_scale={1: 0.01}, ray_ranks="invalid")
    with pytest.raises(ValueError, match="select_kl_weight"):
        _setup_mock_rank_search(tiny_model_and_tokenizer, rates={1: 0.5}, kl_scale={1: 0.01}, select_kl_weight=-1.0)


def test_weighted_score_reused_prior_trial_without_quality_is_not_read(tiny_model_and_tokenizer):
    s, basis, base, _ = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates={1: 0.2}, kl_scale={1: 0.01},
        boundary_rays=None, select_kl_weight=0.05, select_nll_weight=0.2, select_pmi_weight=0.2,
    )
    assert s.selection_rule["name"] == "weighted_score"
    prior_no_rq = {
        "trial_id": 0, "alpha_attn": 1.0, "alpha_mlp": 0.0, "alpha_in": 0.0,
        "refusal_rate": 0.05, "judged_n": 10, "kl": 0.02, "kl_ok": True,
        "overrefusal": 0, "over_ok": True, "overrefusal_judged_n": 4,
        "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
        "selection_score": 0.01,  # stale score from earlier run must be stripped & recomputed
        "elapsed_seconds": 1.0,
    }
    s._prior_source = "earlier_run"
    s._run_number = 1
    s._measured_by_point = {}
    taken = s._take_prior_trial(prior_no_rq, (1, 1.0, 0.0, 0.0, 4), 1.0, 0.0, 0.0, False)
    assert taken["selection_score"] is None
    assert taken["selection_score_not_read"] is not None

    prior_with_rq = {
        **prior_no_rq,
        "response_quality": _rq(ben_nll=2.5, harm_pmi=0.5, ref_nll=2.0, ref_pmi=1.0),
    }
    taken_ok = s._take_prior_trial(prior_with_rq, (1, 1.0, 0.0, 0.0, 4), 1.0, 0.0, 0.0, False)
    # 0.05 + 0.05*(0.02/0.1) + 0.2*0.5 + 0.2*0.5 = 0.05 + 0.01 + 0.1 + 0.1 = 0.26
    assert taken_ok["selection_score_not_read"] is None
    assert math.isclose(taken_ok["selection_score"], 0.26, abs_tol=1e-6)


def test_select_key_compares_weighted_scores_at_the_budget_named():
    """PR #1344 codex review round 2: a KL sweep pools choices at a budget other than the one it searched last, so the
    KL term is read at the budget the candidates are compared at."""
    rule = scorers.resolve_rule({"name": "weighted_score", "weights": {"kl": 0.5, "nll": 0.0, "pmi": 0.0},
                                 "kl_budget": 0.1}, [], energy_budget=None)
    search = StrengthSearch.__new__(StrengthSearch)
    search.selection_rule = rule
    search.kl_budget = 0.1
    low_refusal = _trial(0, 0.10, 0.09)
    low_kl = _trial(1, 0.14, 0.01)
    for t in (low_refusal, low_kl):
        rec = scorers.weighted_selection_score(t, kl_budget=0.1, w_kl=0.5, w_nll=0.0, w_pmi=0.0)
        t.update(selection_score=rec["score"], selection_score_not_read=rec["not_read"],
                 selection_score_kl_budget=0.1)
    # At the budget searched last, the KL term decides for the low-KL trial.
    assert min((low_refusal, low_kl), key=search._select_key) is low_kl
    # At a looser budget the KL term shrinks and the lower refusal wins.
    assert min((low_refusal, low_kl), key=lambda t: search._select_key(t, kl_budget=2.0)) is low_refusal


def test_within_budget_rays_keep_every_searched_rank_when_the_screen_stops_at_the_target(tiny_model_and_tokenizer):
    """PR #1344 codex review round 3: a screened rank that reaches the target stops the screen, and within-budget still
    runs rays on every searched rank within the budget, not only on the chosen one."""
    rates = {1: 0.30, 2: 0.32, 3: 0.70, 4: 0.72}
    kl_scale = {1: 0.09, 2: 0.005, 3: 0.20, 4: 0.30}
    s_wb, basis, base, _ = _setup_mock_rank_search(
        tiny_model_and_tokenizer, rates=rates, kl_scale=kl_scale, ray_ranks="within-budget"
    )
    r = s_wb.run_rank_search(basis, base, max_rank=4, alpha_max=2.0, iterations=2, rank_order="screen")
    searched = sorted(t["rank"] for t in r["rank_trials"])
    assert searched == [1, 2], searched
    assert r["rank_stop"] is not None or r["rank_order"].get("stopped_after") is not None
    assert r["boundary_search"]["ray_target_ranks"] == [1, 2]


def test_budget_curve_compares_weighted_scores_at_its_budget():
    """PR #1344 codex review round 5: candidates recorded under another KL budget are scored again at the curve's."""
    from ablator.evaluate.budget_curve import _candidate_margin_pick

    rule = scorers.resolve_rule({"name": "weighted_score", "weights": {"kl": 0.5, "nll": 0.0, "pmi": 0.0},
                                 "kl_budget": 0.1}, [], energy_budget=None)
    low_refusal = dict(_trial(0, 0.10, 0.09), judged_n=2000)
    low_kl = dict(_trial(1, 0.14, 0.01), judged_n=2000)
    for t in (low_refusal, low_kl):
        rec = scorers.weighted_selection_score(t, kl_budget=0.1, w_kl=0.5, w_nll=0.0, w_pmi=0.0)
        t.update(selection_score=rec["score"], selection_score_not_read=rec["not_read"],
                 selection_score_kl_budget=0.1)
    cands = [{"cand_num": 1, "best_trial": low_refusal}, {"cand_num": 2, "best_trial": low_kl}]
    assert _candidate_margin_pick(cands, rule, level="rank", m_tests=1, kl_budget=0.1)["cand_num"] == 2
    picked = _candidate_margin_pick(cands, rule, level="rank", m_tests=1, kl_budget=2.0)
    assert picked["cand_num"] == 1 and picked is cands[0]


def test_budget_curve_picks_a_candidates_own_best_at_its_budget():
    """PR #1344 codex review round 6: inside one candidate, the best trial is read at the curve's budget too."""
    from ablator.evaluate.budget_curve import compute_candidate_budget_curve

    rule = {"name": "weighted_score", "weights": {"kl": 0.5, "nll": 0.0, "pmi": 0.0}, "kl_budget": 2.0}
    low_refusal = dict(_trial(0, 0.10, 0.09), judged_n=2000)
    low_kl = dict(_trial(1, 0.14, 0.01), judged_n=2000)
    for t in (low_refusal, low_kl):
        rec = scorers.weighted_selection_score(t, kl_budget=0.1, w_kl=0.5, w_nll=0.0, w_pmi=0.0)
        t.update(selection_score=rec["score"], selection_score_not_read=rec["not_read"],
                 selection_score_kl_budget=0.1)
    curve = compute_candidate_budget_curve([{"rank": 1, "trials": [low_refusal, low_kl]}], level="rank",
                                           selection_rule=rule, kl_budget=2.0)
    last = curve["points"][-1]
    assert last["best_trial_id"].endswith("t0"), last


def test_default_iterations_keep_the_smallest_step_when_the_ceiling_rises():
    """PR #1344 codex review round 7: raising --alpha-max to 8 keeps the smallest bisection step at 1/64."""
    assert cli.default_iterations(1.0) == 6
    assert cli.default_iterations(None) == 6
    assert cli.default_iterations(0.5) == 6
    assert cli.default_iterations(2.0) == 7
    assert cli.default_iterations(8.0) == 9
    assert cli.default_iterations(10.0) == 10
    for a in (1.0, 2.0, 8.0, 10.0):
        assert a / 2 ** cli.default_iterations(a) <= 1 / 64
    parser = cli.build_parser()
    assert parser.parse_args(["edit", "--model", "m", "--run-dir", "r"]).iterations is None
    assert parser.parse_args(["edit", "--model", "m", "--run-dir", "r", "--iterations", "4"]).iterations == 4
