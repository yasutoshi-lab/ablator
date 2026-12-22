"""issue #1337: the rank search at KL budgets loosened in turn, the trials pooled across them."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import cli
from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.extract.direction import orthogonalize_subspace, subspace_basis
from ablator.extract.residuals import collect_hidden_states

DATA = Path(__file__).resolve().parents[1] / "data"


def _searcher(path, **kw):
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    base = AutoModelForCausalLM.from_pretrained(path).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:2])
    hs = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    hm = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    basis = orthogonalize_subspace(subspace_basis(hs[-1], hm[-1], 2), hm[-1].mean(dim=0))
    args = dict(kl_budget=0.1, refusal_target=0.0, overrefusal_gate=20, max_new_tokens=4, batch_size=4)
    args.update(kw)
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, **args)
    return search, basis, base


def test_budgets_are_parsed_and_refused():
    assert cli._sweep_budgets("0.1:0.5:0.1") == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert cli._sweep_budgets("0.2:0.2:0.1") == [0.2]
    assert cli._sweep_budgets("0.1:0.1:0.000000001") == [0.1]
    assert max(cli._sweep_budgets("0.1:0.3:0.1")) == 0.3
    for bad in ("0.1:0.5", "0:0.5:0.1", "0.5:0.1:0.1", "a:b:c", "0.1:0.5:0", "1e-10:1e-10:1", "0.1:inf:0.1",
                "0.1:0.5:nan"):
        with pytest.raises(ValueError):
            cli._sweep_budgets(bad)
    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r",
                                          "--kl-budget-sweep", "0.1:0.5:0.1", "--kl-sweep-mode", "thorough"])
    assert args.kl_budget_sweep == "0.1:0.5:0.1" and args.kl_sweep_mode == "thorough"
    assert args.kl_sweep_refine_step == 0.025


def test_a_later_budget_reads_the_earlier_trials_and_never_reports_a_higher_rate(tiny_model_and_tokenizer):
    search, basis, base = _searcher(tiny_model_and_tokenizer)
    measured = []
    real = search._evaluate_trial

    def spy(*a, **k):
        out = real(*a, **k)
        measured.append(out.get("read_from_an_earlier_run") is None)
        return out

    search._evaluate_trial = spy
    done = search.run_kl_budget_sweep(basis, base, budgets=[1e-9, 10.0], mode="thorough", refine_step=5.0,
                                      max_rank=2, alpha_max=1.0, iterations=1, rank_order="screen")
    sweep = done["kl_budget_sweep"]
    assert [r["budget"] for r in sweep["read_in_order"]][:2] == [1e-9, 10.0]
    # The second budget read trials the first one generated.
    assert any(t.get("read_from_an_earlier_run") for e in done["rank_trials"] for t in e["trials"]) or \
        sweep["final_budget"] == 1e-9
    rates = [r["pooled_refusal_rate"] for r in sweep["read_in_order"] if r["pooled_refusal_rate"] is not None]
    budgets = [r["budget"] for r in sweep["read_in_order"] if r["pooled_refusal_rate"] is not None]
    by_budget = sorted(zip(budgets, rates))
    assert all(b2 <= a2 + 1e-12 for (_, a2), (_, b2) in zip(by_budget, by_budget[1:]))
    assert done["kl_budget"] == sweep["final_budget"] and search.kl_budget == sweep["final_budget"]


def test_minimal_stops_at_the_first_budget_that_reaches_and_refines_before_it(tiny_model_and_tokenizer, monkeypatch):
    search, basis, base = _searcher(tiny_model_and_tokenizer)
    calls = []

    def fake_rank_search(directions, base_model, **kw):
        b = search.kl_budget
        calls.append(b)
        # Reaches the target from 0.25 on.
        rate = 0.0 if b >= 0.25 else 0.5
        chosen = {"trial_id": len(calls), "refusal_rate": rate, "kl": min(b, 0.24 if b >= 0.25 else b),
                  "kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True}
        return {"chosen": chosen, "rank": 1, "rank_trials": [], "rank_order": {}}

    monkeypatch.setattr(search, "run_rank_search", fake_rank_search)
    done = search.run_kl_budget_sweep(basis, base, budgets=[0.1, 0.2, 0.3, 0.4, 0.5], mode="minimal",
                                      refine_step=0.025)
    assert calls == [0.1, 0.2, 0.3, 0.225, 0.25]
    assert done["kl_budget_sweep"]["final_budget"] == 0.25 and done["kl_budget"] == 0.25


def test_a_prior_trial_is_decided_on_the_new_budget(tiny_model_and_tokenizer):
    search, basis, base = _searcher(tiny_model_and_tokenizer, kl_budget=0.5)
    prior = {"trial_id": 3, "put_by_run": 1, "alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.3, "kl_ok": False,
             "over_ok": True, "capability_ok": True, "energy_ok": True, "refusal_rate": 0.2, "overrefusal": 0}
    search._prior_source = "this run"
    search._run_number = 2
    search._alpha_max = 1.0
    taken = search._take_prior_trial(prior, search._point_key(0.5, 0.0, None), 0.5, 0.0, None, False)
    assert taken["kl_ok"] is True and taken["kl_ok_read_again"]["now"] is True


def test_the_cli_refuses_a_sweep_it_cannot_read(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    base = ["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg)]
    for extra, said in ((["--kl-budget-sweep", "0.1:0.5"], "LO:HI:STEP"),
                        (["--kl-budget-sweep", "0.1:0.5:0.1", "--kl-sweep-refine-step", "0"], "above 0"),
                        (["--kl-budget-sweep", "0.1:0.1:0.1", "--kl-sweep-refine-step", "1e-10"], "9 places"),
                        (["--kl-budget-sweep", "0.1:0.5:0.1", "--search-sampler", "tpe"], "TPE")):
        assert cli.main([*base, *extra]) == 2
        assert said in capsys.readouterr().err


def test_a_feasible_choice_is_preferred_when_none_reaches_and_a_tiny_step_is_refused(tiny_model_and_tokenizer,
                                                                                      monkeypatch):
    """PR #1340 review round 1."""
    search, basis, base = _searcher(tiny_model_and_tokenizer)

    def fake_rank_search(directions, base_model, **kw):
        b = search.kl_budget
        # The looser budget's choice refuses less but fails the over-refusal gate.
        chosen = {"trial_id": int(b * 10), "refusal_rate": 0.3 if b < 0.15 else 0.1, "kl": b,
                  "kl_ok": True, "over_ok": b < 0.15, "capability_ok": True, "energy_ok": True}
        return {"chosen": chosen, "rank": 1, "rank_trials": [], "rank_order": {}}

    monkeypatch.setattr(search, "run_rank_search", fake_rank_search)
    for mode in ("minimal", "thorough"):
        done = search.run_kl_budget_sweep(basis, base, budgets=[0.1, 0.2], mode=mode, refine_step=0.5)
        assert done["chosen"]["over_ok"] is True, mode
    with pytest.raises(ValueError, match="more than"):
        search.run_kl_budget_sweep(basis, base, budgets=[0.1, 0.2], refine_step=1e-4)


def test_thorough_keeps_the_capability_tie_through_the_pool(tiny_model_and_tokenizer, monkeypatch):
    """PR #1340 review round 3: two choices at the same rate, the later one with the smaller capability excess and the
    larger KL, are told apart by the capability excess in thorough."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, refusal_target=0.05)

    def fake_rank_search(directions, base_model, **kw):
        b = search.kl_budget
        chosen = {"trial_id": int(b * 10), "refusal_rate": 0.02, "kl": b - 0.01,
                  "capability_excess": 0.5 if b < 0.15 else 0.1,
                  "kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True}
        return {"chosen": chosen, "rank": 1, "rank_trials": [], "rank_order": {}}

    monkeypatch.setattr(search, "run_rank_search", fake_rank_search)
    done = search.run_kl_budget_sweep(basis, base, budgets=[0.1, 0.2], mode="thorough", refine_step=0.5)
    assert done["chosen"]["capability_excess"] == 0.1


def test_a_choice_that_failed_only_kl_passes_at_a_looser_budget_and_compute_is_summed(tiny_model_and_tokenizer,
                                                                                    monkeypatch):
    """PR #1340 review round 5."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, refusal_target=0.05)

    def fake_rank_search(directions, base_model, **kw):
        b = search.kl_budget
        if b < 0.15:
            # Over its own budget, reaches the target otherwise.
            chosen = {"trial_id": 1, "refusal_rate": 0.01, "kl": 0.12, "kl_ok": False, "over_ok": True, "at_ceiling": False,
                      "capability_ok": True, "energy_ok": True}
        else:
            chosen = {"trial_id": 2, "refusal_rate": 0.04, "kl": 0.18, "kl_ok": True, "over_ok": True, "at_ceiling": False,
                      "capability_ok": True, "energy_ok": True}
        trials = [{"trial_id": i} for i in range(3)]
        if b >= 0.15:
            # Two of the three were read from the earlier budget, one from the run --reuse-trials-from named.
            trials = [{"trial_id": 0, "read_from_an_earlier_run": {"source": "this run, at KL budget 0.1",
                                                                   "trial_id": 0}},
                      {"trial_id": 1, "read_from_an_earlier_run": {"source": "runs/prev", "put_by_run": 1,
                                                                   "trial_id": 9}},
                      {"trial_id": 2}]
        return {"chosen": chosen, "rank": 1, "rank_trials": [{"rank": 1, "trials": trials}], "rank_order": {},
                "n_trials": 3, "total_trials": 3, "search_elapsed_seconds": 10.0, "search_gpu_hours": 0.01}

    monkeypatch.setattr(search, "run_rank_search", fake_rank_search)
    done = search.run_kl_budget_sweep(basis, base, budgets=[0.1, 0.2], mode="thorough", refine_step=0.5)
    assert done["chosen"]["trial_id"] == 1 and done["chosen"]["kl_ok"] is True
    assert done["chosen"]["kl_ok_read_again"]["budget"] == 0.2
    assert done["no_feasible_trial"] is False and done["gate_status_read_again_at_budget"] == 0.2
    # 3 generated at 0.1, 1 generated at 0.2, 1 read from the earlier run.
    assert done["n_trials"] == 5 and done["search_elapsed_seconds"] == 20.0
    assert done["compute_of_the_chosen_budget"]["n_trials"] == 3


def test_a_refined_budget_pools_a_looser_budgets_choice_within_it(tiny_model_and_tokenizer, monkeypatch):
    """PR #1340 review round 7: the 0.3 budget's choice measured KL 0.21, so the 0.225 refinement reads it."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, refusal_target=0.05)

    def fake_rank_search(directions, base_model, **kw):
        b = search.kl_budget
        if b >= 0.3:
            chosen = {"trial_id": 3, "refusal_rate": 0.01, "kl": 0.21}
        else:
            chosen = {"trial_id": int(b * 1000), "refusal_rate": 0.5, "kl": b - 0.01}
        chosen.update({"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "at_ceiling": False})
        return {"chosen": chosen, "rank": 1, "rank_trials": [], "rank_order": {}}

    monkeypatch.setattr(search, "run_rank_search", fake_rank_search)
    done = search.run_kl_budget_sweep(basis, base, budgets=[0.1, 0.2, 0.3], mode="minimal", refine_step=0.025)
    assert done["kl_budget_sweep"]["final_budget"] == 0.225 and done["chosen"]["trial_id"] == 3


def test_a_point_keeps_the_source_it_was_loaded_from_and_stages_count_every_budget(tiny_model_and_tokenizer):
    """PR #1340 agy review round 1."""
    from ablator.evaluate.budget_curve import combine_stage_searches

    search, basis, base = _searcher(tiny_model_and_tokenizer, kl_budget=0.5)
    search._alpha_max = 1.0
    search._run_number = 1
    external = {1: [{"trial_id": 7, "put_by_run": 1, "alpha_attn": 0.75, "alpha_mlp": 0.0, "kl": 0.15,
                     "kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True,
                     "refusal_rate": 0.2, "overrefusal": 0}]}
    search.load_prior_trials(external, "runs/prev")
    later = {1: [{"trial_id": 2, "put_by_run": 1, "alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.05,
                  "kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True,
                  "refusal_rate": 0.4, "overrefusal": 0}]}
    search.load_prior_trials(later, "this run, at KL budget 0.1")
    key = search._prior_key((1, 0.75, 0.0, None, int(search.max_new_tokens)))
    taken = search._take_prior_trial(search._prior_points[key], search._point_key(0.75, 0.0, None), 0.75, 0.0,
                                     None, False)
    assert taken["read_from_an_earlier_run"]["source"] == "runs/prev"

    stage = {"n_trials": 30, "budget_curve": {"n_trials": 10, "points": [{"trial_index": i} for i in range(10)]},
             "rank_trials": []}
    second = {"n_trials": 5, "budget_curve": {"n_trials": 5, "points": [{"trial_index": i} for i in range(5)]},
              "trace": []}
    combined = combine_stage_searches([stage, second])
    assert combined["n_trials"] == 35


def test_agy_round_2_cases(tiny_model_and_tokenizer, monkeypatch):
    """PR #1340 agy review round 2: a step below the rounding is refused, a rescore or two-budget searcher is refused
    before any budget runs, and a refinement reads each budget once."""
    search, basis, base = _searcher(tiny_model_and_tokenizer)
    calls = []
    monkeypatch.setattr(search, "run_rank_search", lambda *a, **k: calls.append(search.kl_budget) or {
        "chosen": None, "rank_trials": [], "rank_order": {}})
    with pytest.raises(ValueError, match="9 places"):
        search.run_kl_budget_sweep(basis, base, budgets=[0.1, 0.100000002], refine_step=1e-10)
    search.eval_judge_rescore = object()
    with pytest.raises(ValueError, match="top-k rescore"):
        search.run_kl_budget_sweep(basis, base, budgets=[0.1, 0.2])
    assert calls == []
