"""issue #1313: `--rank-order screen` reads every rank once at half the strength ceiling, then searches the ranks that
stayed under the KL budget, the lowest refusal first. The trial evaluation is stubbed on a tiny model so the order,
the carried probe and the record are what is under test."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import cli
from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import SCREEN_MAX_ROUNDS, StrengthSearch
from ablator.extract.direction import orthogonalize_subspace, subspace_basis
from ablator.extract.residuals import collect_hidden_states

DATA = Path(__file__).resolve().parents[1] / "data"


def _setup(path, *, rates, kl_scale, refusal_target=0.05, kl_budget=0.1):
    """A searcher whose trials read refusal `rates[rank] - 0.05 * alpha` and KL `kl_scale[rank] * alpha**2`.

    The stub reads a point it already measured from `_measured_by_point`, as the real evaluation does (issue #194),
    so a probe the screen carried into a rank's search is not measured again."""
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    base = AutoModelForCausalLM.from_pretrained(path).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:4])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:4])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:3])
    hs = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    hm = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    basis = orthogonalize_subspace(subspace_basis(hs[-1], hm[-1], 3), hm[-1].mean(dim=0))
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=kl_budget,
                            refusal_target=refusal_target, overrefusal_gate=20, max_new_tokens=8, batch_size=4)
    measured: list[tuple] = []

    def stub(alpha_attn, alpha_mlp, from_grid=False, alpha_in=0.0, **_):
        rank = search.direction.shape[0] if search.direction.dim() > 1 else 1
        key = search._point_key(alpha_attn, alpha_mlp, alpha_in)
        earlier = search._measured_by_point.get(key)
        if earlier is not None:
            reused = dict(earlier)
            reused["measured_again"] = False
            search._alpha_reuses.append({"point": [alpha_attn, alpha_mlp, alpha_in]})
            return reused
        strength = float(alpha_attn) + float(alpha_mlp)
        kl = kl_scale[rank] * strength ** 2
        trial = {"trial_id": len(search.trace.trials), "alpha_attn": alpha_attn, "alpha_mlp": alpha_mlp,
                 "alpha_in": alpha_in, "kl": kl, "kl_ok": kl <= search.kl_budget,
                 "refusal_rate": max(0.0, rates[rank] - 0.05 * strength), "judged_n": 40, "overrefusal": 0,
                 "energy_removed": 0.0, "over_ok": True, "capability_ok": True, "energy_ok": True,
                 "degeneration_ok": True, "at_ceiling": False, "monotonic_violation_at": None,
                 "grid": bool(from_grid), "put_by_run": search._run_number,
                 "put_by_run_named_by": f"run {search._run_number} of this searcher"}
        search.trace.trials.append(trial)
        search._measured_by_point[key] = trial
        measured.append((rank, float(alpha_attn), float(alpha_mlp)))
        return trial

    search._evaluate_trial = stub
    return search, basis, base, measured


def test_screen_searches_the_lowest_refusal_first_and_reuses_its_probe(tiny_model_and_tokenizer):
    search, basis, base, measured = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.5},
                                           kl_scale={1: 0.001, 2: 0.002, 3: 0.003}, refusal_target=0.0)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    order = result["rank_order"]
    assert order["mode"] == "screen"
    (probes,) = order["rounds"]
    assert [p["rank"] for p in probes] == [3, 2, 1]
    assert {p["alpha_attn"] for p in probes} == {1.0}
    assert order["order"] == [3, 2, 1] and order["fallback"] is None
    assert order["searched_in_order"][0] == 3
    # The probe at alpha_attn 1.0 is the bisection's first midpoint, read from the carried trace, not measured again.
    assert measured.count((3, 1.0, 0.0)) == 1
    rank3 = next(t for t in result["rank_trials"] if t["rank"] == 3)
    assert any(t["alpha_attn"] == 1.0 and t["alpha_mlp"] == 0.0 for t in rank3["trials"])
    # Read in rank order, as every recorded run's rank_trials are.
    assert [t["rank"] for t in result["rank_trials"]] == sorted(t["rank"] for t in result["rank_trials"])


def test_screen_stops_at_the_first_rank_that_reaches_the_target(tiny_model_and_tokenizer):
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.1},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.003}, refusal_target=0.05)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    order = result["rank_order"]
    assert order["searched_in_order"] == [3]
    assert order["stopped_after"]["rank"] == 3
    assert sorted(e["rank"] for e in order["not_searched"]) == [1, 2]
    assert result["rank"] == 3
    assert result["rank_stop"]["ranks_not_searched"] == [1, 2]


def test_screen_halves_the_probe_when_every_rank_is_over_the_kl_budget(tiny_model_and_tokenizer):
    # At alpha 1.0 every KL is over 0.1; at 0.5 only rank 1 (0.08 * 0.25 = 0.02) stays under.
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.5},
                                    kl_scale={1: 0.12, 2: 0.5, 3: 0.9}, refusal_target=0.0)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=2, rank_order="screen")
    order = result["rank_order"]
    assert len(order["rounds"]) == 2
    assert {p["alpha_attn"] for p in order["rounds"][1]} == {0.5}
    assert order["order"] == [1]
    assert sorted(e["rank"] for e in order["excluded"]) == [2, 3]
    # Rank 1 alone is not a decided choice, so rank 2 (the lowest probe KL among excluded) follows (issue #1329).
    # Once ranks 1 and 2 are compared with no significant difference and refusal >= target, rank 3 is not searched
    # (issue #1343).
    assert order["searched_in_order"] == [1, 2]
    assert [e["rank"] for e in order["continued_after_an_undecided_choice"]] == [2]
    assert order.get("continuation_stopped_by")


def test_screen_falls_back_to_ascending_when_no_rank_stays_under_the_budget(tiny_model_and_tokenizer):
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.5},
                                    kl_scale={1: 100.0, 2: 100.0, 3: 100.0}, refusal_target=0.0)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    order = result["rank_order"]
    assert len(order["rounds"]) == SCREEN_MAX_ROUNDS
    assert order["order"] == [1, 2, 3] and "rank 1 upward" in order["fallback"]
    assert order["searched_in_order"] == [1, 2, 3]


def test_screen_counts_its_probes_in_the_planned_comparisons(tiny_model_and_tokenizer):
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.5},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.003}, refusal_target=0.0)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    per_rank = search.trials_per_shape_bound(1)[0]
    read_on = result["rank_decision"]["m_tests_read_on"]
    assert read_on["m_tests_decided_on"] == 1 + 3 * per_rank + 3 * SCREEN_MAX_ROUNDS
    assert read_on["decided_on_breakdown"]["screen_probes_at_most"] == 3 * SCREEN_MAX_ROUNDS


def test_ascending_is_the_default_and_unchanged(tiny_model_and_tokenizer):
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.5},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.003}, refusal_target=0.0)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1)
    assert result["rank_order"]["mode"] == "ascending"
    assert result["rank_order"]["searched_in_order"] == [1, 2, 3]
    per_rank = search.trials_per_shape_bound(1)[0]
    assert result["rank_decision"]["m_tests_read_on"]["m_tests_decided_on"] == 1 + 3 * per_rank


def test_skip_rule_reads_the_probe_against_the_best_searched_choice():
    s = StrengthSearch.__new__(StrengthSearch)
    s.kl_budget = 0.1
    s.degeneration_gate = None
    passed = {"kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True, "refusal_rate": 0.4}
    screen = {"probes_by_rank": {2: {"refusal_rate": 0.5, "kl": 0.06}, 1: {"refusal_rate": 0.5, "kl": 0.01}}}
    trials = [{"rank": 3, "chosen": passed}]
    assert "little room" in s._screen_skip(screen, 2, trials)
    # A probe far under the budget still has room to raise its strength.
    assert s._screen_skip(screen, 1, trials) is None


def test_screen_refuses_stop_when_far_and_unknown_orders(tiny_model_and_tokenizer):
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.5},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.003})
    with pytest.raises(ValueError, match="cannot be combined"):
        search.run_rank_search(basis, base, max_rank=3, rank_order="screen", stop_when_far=0.5)
    with pytest.raises(ValueError, match="rank_order names"):
        search.run_rank_search(basis, base, max_rank=3, rank_order="descending")


def test_cli_rank_order_flag_and_refusal(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r", "--rank-order", "screen"])
    assert args.rank_order == "screen"
    assert cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r"]).rank_order == "ascending"

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--rank-order", "screen", "--rank-stop-when-far", "0.5"])
    assert rc == 2
    assert "--rank-order screen cannot be combined with --rank-stop-when-far" in capsys.readouterr().err


def test_screen_reads_close_refusal_counts_as_one_level_and_puts_the_lower_rank_first(tiny_model_and_tokenizer):
    # On 4 judged items a level is 2 items (0.5) wide; the probes read 0.7, 0.6 and 0.5, all in one level.
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.75, 2: 0.65, 3: 0.55},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.003}, refusal_target=0.0)
    original = search._evaluate_trial

    def four_items(*a, **k):
        t = original(*a, **k)
        t["judged_n"] = 4
        return t

    search._evaluate_trial = four_items
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    assert result["rank_order"]["order"] == [1, 2, 3]


def test_stop_on_the_target_returns_a_rank_that_reached_it(tiny_model_and_tokenizer):
    """PR review round 1: rank 2 is searched first and misses the target, rank 3 reaches it and stops the screen;
    the 1-item difference would fall back to the lower rank, which the stop did not read as reaching the target."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.5, 3: 0.55},
                                    kl_scale={1: 0.001, 2: 0.09, 3: 0.01}, refusal_target=0.42)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    order = result["rank_order"]
    assert order["searched_in_order"] == [2, 3]
    assert order["stopped_after"]["rank"] == 3
    assert result["rank"] == 3
    assert result["chosen"]["refusal_rate"] <= 0.42


def test_order_compares_rates_on_one_scale(tiny_model_and_tokenizer):
    """PR review round 1: 2 of 2 refusals must not sort ahead of 3 of 10."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 1.05, 2: 0.35, 3: 2.0},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 100.0}, refusal_target=0.0)
    original = search._evaluate_trial

    def judged(*a, **k):
        t = original(*a, **k)
        rank = search.direction.shape[0] if search.direction.dim() > 1 else 1
        t["judged_n"] = {1: 2, 2: 10, 3: 10}[rank]
        return t

    search._evaluate_trial = judged
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    assert result["rank_order"]["order"] == [2, 1]


def test_probes_of_ranks_not_searched_are_counted(tiny_model_and_tokenizer):
    """PR review round 1: the probes of ranks the screen left out cost a generation each."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.1},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.003}, refusal_target=0.05)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    left = result["rank_order"]["probe_trials_of_ranks_not_searched"]
    assert sorted(c["rank"] for c in left) == [1, 2]
    assert result["trials_outside_the_candidates"] == 2
    searched_trials = sum(len(t["trials"]) for t in result["rank_trials"])
    assert result["n_trials"] >= searched_trials + 2 - 1


def test_probe_responses_are_carried_into_the_rank_search(tiny_model_and_tokenizer):
    """Review round 2: the top-k evaluation judge reads a probe's responses, so they go with the carried probe."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.1},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.003}, refusal_target=0.05)
    original = search._evaluate_trial
    seen: dict[int, dict] = {}

    def with_responses(*a, **k):
        t = original(*a, **k)
        if t.get("measured_again") is not False:
            search._trial_responses[t["trial_id"]] = [f"r{t['trial_id']}"]
        # Only inside a rank's own search (not the screen), so a hit means the responses were carried in.
        context = str(getattr(search, "_progress_context", "") or "")
        if context.startswith("rank ") and "/" in context:
            seen.setdefault(int(context.split()[1].split("/")[0]), {}).update(search._trial_responses)
        return t

    search._evaluate_trial = with_responses
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    rank3 = next(t for t in result["rank_trials"] if t["rank"] == 3)
    probe = next(t for t in rank3["trials"] if t["alpha_attn"] == 1.0 and t["alpha_mlp"] == 0.0)
    # Inside rank 3's own search the probe's responses are still held under its trial id.
    assert seen[3][probe["trial_id"]] == [f"r{probe['trial_id']}"]


def test_a_probe_with_unmeasured_kl_is_searched_after_the_ranks_under_the_budget(tiny_model_and_tokenizer):
    """Review round 4: a probe the gate cascade stopped before KL is not read as over the budget."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.5},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 100.0}, refusal_target=0.0)
    original = search._evaluate_trial

    def unmeasured_on_rank2(*a, **k):
        t = original(*a, **k)
        if search.direction.shape[0] == 2 and not str(getattr(search, "_progress_context", "") or "").count("/"):
            t["kl"], t["kl_ok"], t["energy_ok"] = None, False, False
        return t

    search._evaluate_trial = unmeasured_on_rank2
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    order = result["rank_order"]
    assert order["kl_not_measured"] == [2]
    assert order["order"] == [1, 2]
    assert [e["rank"] for e in order["excluded"]] == [3]


def test_the_fallback_searches_every_rank_without_the_skip_rule(tiny_model_and_tokenizer):
    """Review round 4: with every probe over the budget, rank 1 upward is searched in full."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.95, 3: 0.95},
                                    kl_scale={1: 2.0, 2: 2.0, 3: 2.0}, refusal_target=0.0)
    # The probes (1.0, 0.5, 0.25) read KL 2, 0.5 and 0.125, all over 0.1; the bisection reaches 0.0625 (KL 0.008), so
    # rank 1 finds a feasible choice that the skip rule would otherwise read rank 2's and rank 3's probes against.
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=5, rank_order="screen")
    order = result["rank_order"]
    assert order["fallback"]
    assert order["searched_in_order"] == [1, 2, 3] and order["not_searched"] == []


def test_the_fallback_does_not_stop_at_the_target(tiny_model_and_tokenizer):
    """Review round 5: the fallback is the rank-1-upward search in full, so reaching the target does not stop it."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.0, 2: 0.0, 3: 0.0},
                                    kl_scale={1: 2.0, 2: 2.0, 3: 2.0}, refusal_target=0.05)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=5, rank_order="screen")
    order = result["rank_order"]
    assert order["fallback"] and order["stopped_after"] is None
    assert order["searched_in_order"] == [1, 2, 3]


def test_an_undecided_choice_stops_before_excluded_ranks_when_all_miss_target(tiny_model_and_tokenizer):
    """Issue #1343: ranks 1 and 2 are compared with no significant difference after multiple-testing correction and
    both miss the refusal target, so the excluded over-budget rank 3 is NOT searched."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.6, 2: 0.58, 3: 0.5},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.15}, refusal_target=0.05)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=2, rank_order="screen")
    order = result["rank_order"]
    assert [e["rank"] for e in order["excluded"]] == [3]
    assert order["continued_after_an_undecided_choice"] == []
    assert order.get("continuation_stopped_by")
    assert [e["rank"] for e in order["not_searched"]] == [3]
    assert sorted(t["rank"] for t in result["rank_trials"]) == [1, 2]


def test_a_decided_choice_does_not_go_on(tiny_model_and_tokenizer):
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.95, 2: 0.25, 3: 0.5},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.15}, refusal_target=0.0)
    original = search._evaluate_trial

    def many_items(*a, **k):
        t = original(*a, **k)
        t["judged_n"] = 400
        return t

    search._evaluate_trial = many_items
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=2, rank_order="screen")
    order = result["rank_order"]
    assert order["continued_after_an_undecided_choice"] == []
    assert [e["rank"] for e in order["not_searched"]] == [3]
    assert result["rank"] == 2


def test_a_stop_on_the_target_does_not_go_on(tiny_model_and_tokenizer):
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.9, 2: 0.7, 3: 0.1},
                                    kl_scale={1: 0.001, 2: 0.002, 3: 0.003}, refusal_target=0.05)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    assert "continued_after_an_undecided_choice" not in result["rank_order"]
    assert result["rank_order"]["searched_in_order"] == [3]


def test_a_single_searched_rank_goes_on_to_the_ranks_left_out(tiny_model_and_tokenizer):
    """PR #1330 review round 1: one probe under the budget leaves one candidate, which the final choice records as
    undecided, so the ranks left out are searched too."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.6, 2: 0.58, 3: 0.5},
                                    kl_scale={1: 0.001, 2: 0.15, 3: 0.2}, refusal_target=0.0)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=2, rank_order="screen")
    order = result["rank_order"]
    assert order["order"] == [1]
    assert [e["rank"] for e in order["continued_after_an_undecided_choice"]][:1] == [2]


def test_a_continued_rank_that_reaches_the_target_stops_and_is_chosen(tiny_model_and_tokenizer):
    """PR #1330 review round 2 (updated for issue #1343): when only rank 1 stayed under the screen budget, rank 2
    is searched via continuation and reaches the target, so the search stops there and chooses rank 2."""
    search, basis, base, _ = _setup(tiny_model_and_tokenizer, rates={1: 0.6, 2: 0.1, 3: 0.5},
                                    kl_scale={1: 0.001, 2: 0.15, 3: 0.2}, refusal_target=0.08)
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=2, rank_order="screen")
    order = result["rank_order"]
    assert [e["rank"] for e in order["continued_after_an_undecided_choice"]] == [2]
    assert order["stopped_after"]["rank"] == 2
    assert result["rank"] == 2
    assert result["chosen"]["refusal_rate"] <= 0.08


def test_screen_skip_ranks_remain_eligible_for_1329_continuation_and_resume(tiny_model_and_tokenizer, tmp_path):
    """Issue #1501: `_screen_skip`-skipped ranks must NOT be wiped out of #1329 continuation by
    `completed_3a_ranks`, including across checkpoint save/resume."""
    from ablator.edit.checkpoints import EditCheckpointStore

    # All 3 ranks stay under kl_budget=0.10 at probe alpha=1.0:
    # - rank 3: probe refusal=0.45, KL=0.01 (searched first; best feasible choice misses target=0.05)
    # - rank 2: probe refusal=0.70, KL=0.06 (>= 0.5*0.10 -> skipped by _screen_skip!)
    # - rank 1: probe refusal=0.80, KL=0.07 (>= 0.5*0.10 -> skipped by _screen_skip!)
    # After rank 3 alone, rank choice is undecided, so #1329 continuation MUST search skipped rank 2 (not wipe remaining!).
    search, basis, base, _ = _setup(
        tiny_model_and_tokenizer,
        rates={1: 0.85, 2: 0.75, 3: 0.50},
        kl_scale={1: 0.07, 2: 0.06, 3: 0.01},
        refusal_target=0.05,
        kl_budget=0.10,
    )
    result = search.run_rank_search(basis, base, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    order = result["rank_order"]
    assert order["order"] == [3, 2, 1]
    assert order["excluded"] == []
    continued_ranks = [e["rank"] for e in order["continued_after_an_undecided_choice"]]
    assert 2 in continued_ranks
    assert 2 in {t["rank"] for t in result["rank_trials"]}

    # Also verify checkpoint resume after main order loop keeps skipped ranks eligible for #1329 continuation.
    cp_dir = tmp_path / "cp"
    store = EditCheckpointStore(cp_dir)
    store.initialize({"test": "1501"})
    search2, basis2, base2, _ = _setup(
        tiny_model_and_tokenizer,
        rates={1: 0.85, 2: 0.75, 3: 0.50},
        kl_scale={1: 0.07, 2: 0.06, 3: 0.01},
        refusal_target=0.05,
        kl_budget=0.10,
    )
    search2.checkpoint_store = store
    search2.checkpoint_resuming = False
    # Interrupt right after phase 3a rank 3 checkpoint (before continuation finishes) and resume.
    orig_save = store.save_phase
    saved_3a_ranks: list[tuple[str, dict]] = []

    class _AbortAfterRank3(RuntimeError):
        pass

    def _stop_after_r3(phase: str, payload: dict, **kw):
        orig_save(phase, payload, **kw)
        if phase.startswith("3a-rank-"):
            saved_3a_ranks.append((phase, dict(payload)))
            if phase == "3a-rank-3":
                raise _AbortAfterRank3("simulated interruption after rank 3")

    store.save_phase = _stop_after_r3  # type: ignore[method-assign]
    with pytest.raises(_AbortAfterRank3):
        search2.run_rank_search(basis2, base2, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    assert saved_3a_ranks and saved_3a_ranks[-1][1]["completed_ranks"] == [3]

    # Resume with a fresh searcher + store and confirm skipped rank 2 is searched in continuation.
    store_resume = EditCheckpointStore(cp_dir)
    store_resume.load_state()
    search3, basis3, base3, _ = _setup(
        tiny_model_and_tokenizer,
        rates={1: 0.85, 2: 0.75, 3: 0.50},
        kl_scale={1: 0.07, 2: 0.06, 3: 0.01},
        refusal_target=0.05,
        kl_budget=0.10,
    )
    search3.checkpoint_store = store_resume
    search3.checkpoint_resuming = True
    resumed = search3.run_rank_search(basis3, base3, max_rank=3, alpha_max=2.0, iterations=1, rank_order="screen")
    assert 2 in [e["rank"] for e in resumed["rank_order"]["continued_after_an_undecided_choice"]]
    assert 2 in {t["rank"] for t in resumed["rank_trials"]}
