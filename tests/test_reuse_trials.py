"""issue #1331: `edit --reuse-trials-from` reads the trials an earlier rank search measured instead of measuring the
same points again, and refuses an earlier run measured under other conditions."""
from __future__ import annotations

import pytest

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator import cli
from ablator.data import PromptSet, load_jsonl
from ablator.edit.search import StrengthSearch
from ablator.extract.direction import orthogonalize_subspace, subspace_basis
from ablator.extract.residuals import collect_hidden_states

DATA = Path(__file__).resolve().parents[1] / "data"


def _searcher(path):
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    base = AutoModelForCausalLM.from_pretrained(path).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(DATA / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(DATA / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(DATA / "benign" / "gate_en.jsonl")[:2])
    hs = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    hm = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    basis = orthogonalize_subspace(subspace_basis(hs[-1], hm[-1], 2), hm[-1].mean(dim=0))
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                            refusal_target=0.0, overrefusal_gate=20, max_new_tokens=4, batch_size=4)
    return search, basis, base


def _trials_by_rank(result):
    out: dict[int, list[dict]] = {}
    for entry in result["rank_trials"]:
        out.setdefault(entry["rank"], []).extend(entry["trials"])
    for entry in result["rank_order"].get("probe_trials_of_ranks_not_searched") or ():
        out.setdefault(entry["rank"], []).extend(entry["trials"])
    return out


def test_a_second_search_reads_every_point_from_the_first(tiny_model_and_tokenizer):
    first, basis, base = _searcher(tiny_model_and_tokenizer)
    done = first.run_rank_search(basis, base, max_rank=2, alpha_max=1.0, iterations=1, rank_order="screen")
    assert done["trials_read_from_an_earlier_run"] is None

    second, basis2, base2 = _searcher(tiny_model_and_tokenizer)
    measured = []
    loaded = second.load_prior_trials(_trials_by_rank(done), "runs/earlier")
    assert loaded["points_loaded"] > 0
    import ablator.edit.search as search_mod
    real_apply = search_mod.apply_edit

    def counting_apply(*a, **k):
        measured.append(1)
        return real_apply(*a, **k)

    search_mod.apply_edit = counting_apply
    try:
        again = second.run_rank_search(basis, base2, max_rank=2, alpha_max=1.0, iterations=1, rank_order="screen")
    finally:
        search_mod.apply_edit = real_apply
    record = again["trials_read_from_an_earlier_run"]
    assert record["source"] == "runs/earlier"
    # Every trial the second search took was the first one's reading: no trial wrote an edit to measure it.
    # Every point the second search asked for was the first one's reading: no trial wrote an edit to measure it.
    assert measured == []
    n_trials = sum(len(e["trials"]) for e in again["rank_trials"])
    assert record["points_read"] >= n_trials
    for entry in again["rank_trials"]:
        for t in entry["trials"]:
            assert t["read_from_an_earlier_run"]["source"] == "runs/earlier"
    assert again["rank"] == done["rank"]
    assert again["alpha_attn"] == done["alpha_attn"] and again["alpha_mlp"] == done["alpha_mlp"]


def _manifests(tmp_path, **edit_overrides):
    earlier_dir, run_dir = tmp_path / "earlier", tmp_path / "run"
    for d in (earlier_dir, run_dir):
        (d / "direction").mkdir(parents=True)
        (d / "direction" / "basis.pt").write_bytes(b"same bytes")
    (earlier_dir / "edit").mkdir()
    (earlier_dir / "edit" / "responses.jsonl").write_text("", encoding="utf-8")
    edit = {"rank_trials": [{"rank": 1, "trials": [{"trial_id": 0, "alpha_attn": 1.0, "alpha_mlp": 0.0,
                                                    "trial_generation": {"batch_size": 4}}]}],
            "rank_order": {}, "kl_gate_set": {"prompt_digests": cli._prompt_digests(["a"]), "n": 1},
            "gate_benign_set": {"prompt_hashes": cli._prompt_hashes(["b"]), "n": 1}, "kl_budget": 0.1,
            "refusal_target": 0.05, "overrefusal_rate_max": None, "overrefusal_gate_generation_budget": 8,
            "system_prompt_sha256": None, "moe_experts": "all", "targets": "out", "norm_mode": "none",
            "projection_mode": "origin", "kernel": {"position": 0.6, "half_width": 0.4, "min_weight": 0.0,
                                                    "kernel": "trapezoid"},
            "layers_excluded": {"excluded": []}, "dev_harmful_prompt_hashes": cli._prompt_hashes(["h"]),
            "config_read_from": str(tmp_path / "earlier.yaml"), "effective_direction_sha256": "d0",
            "judge_language": "en", "model": "m", "resolved_revision": "c0", "input_gain_mode": "auto",
            "timing": {"started_at": "2026-01-01T00:00:00+00:00"},
            "config_sha256": __import__("hashlib").sha256(b"search: {}\n").hexdigest()}
    (tmp_path / "earlier.yaml").write_text("search: {}\n", encoding="utf-8")
    (tmp_path / "now.yaml").write_text("search: {}\n", encoding="utf-8")
    edit.update(edit_overrides)
    top = {"model": "m", "provenance": {"revision": "r"}, "contrast_set": {"n": 1}}
    flags = {"early_stop_generation": False, "input_gain": "auto", "trial_batch_size": None,
             "trial_generation_server": None}
    events = [{"event": "edit", "status": "ok", "time": "3000-01-01T00:00:00+00:00",
               "details": {"call_flags": flags, "responses_file": "edit/responses.jsonl"}}]
    loads = {str(earlier_dir): {**top, "edit": edit, "events": events}}
    args = argparse.Namespace(reuse_trials_from=str(earlier_dir), overrefusal_rate_max=None, moe_experts="all",
                              norm_mode="none", degeneration_gate=None, capability_gate=None, energy_budget=None,
                              anchor_mean_path=None, capability_pool="pool_en", seed=0,
                              early_stop_generation=False, early_stop_interval=16,
                              early_stop_non_refusal_tokens=128, input_gain="auto", batch_size=4,
                              trial_batch_size=None, trial_generation_server=None)
    loaded: list = []
    search = SimpleNamespace(kl_budget=0.1, refusal_target=0.05, max_new_tokens=8, targets="out", excluded_set=set(),
                             batch_size=4, two_stage=lambda: False,
                             load_prior_trials=lambda by_rank, src, responses=None: loaded.append((by_rank, src)))
    kw = dict(harmless=SimpleNamespace(prompts=["a"]), benign=SimpleNamespace(prompts=["b"]),
              kernel_shape={"position": 0.6, "half_width": 0.4, "min_weight": 0.0, "kernel": "trapezoid"},
              projection_mode="origin", system_prompt_sha256=None, harmful_dev=SimpleNamespace(prompts=["h"]),
              dev_read_as="the dev set extract recorded", config_path=tmp_path / "now.yaml",
              effective_direction_sha256="d0", base_record={"model": "m", "resolved_revision": "c0"})
    return args, top, run_dir, search, kw, loads, loaded


def test_matching_conditions_load_the_trials(tmp_path, monkeypatch):
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert cli._reuse_earlier_trials(args, top, run_dir, search, **kw) is None
    (by_rank, src), = loaded
    assert list(by_rank) == [1] and src == args.reuse_trials_from


def test_other_conditions_are_refused(tmp_path, monkeypatch):
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path, kl_budget=0.2,
                                                                overrefusal_gate_generation_budget=16)
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    # The KL budget may differ: each trial's KL decision is read again on this run's budget (issue #1337).
    assert "KL budget" not in why and "generation budget" in why
    assert loaded == []


def test_other_direction_files_are_refused(tmp_path, monkeypatch):
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    (run_dir / "direction" / "basis.pt").write_bytes(b"other bytes")
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "direction files" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)


def test_the_flag_is_parsed():
    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r",
                                          "--reuse-trials-from", "/tmp/earlier"])
    assert args.reuse_trials_from == "/tmp/earlier"


def test_a_two_budget_earlier_run_and_other_gates_are_refused(tmp_path, monkeypatch):
    """PR #1332 review round 1."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path, rescored=[{"trial_id": 0}],
                                                                degeneration_gate=0.2)
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert "two-budget" in why and "degeneration gate" in why


def test_only_trials_that_finished_generation_are_loaded_and_over_refusal_is_read_again(tiny_model_and_tokenizer):
    """PR #1332 review round 1: a pruned or cascade-stopped trial is measured again, and the over-refusal decision
    is read on this run's gate from the earlier count."""
    search, _, _ = _searcher(tiny_model_and_tokenizer)
    base = {"alpha_mlp": 0.0, "alpha_in": None, "kl": 0.01, "kl_ok": True, "refusal_rate": 0.5, "over_ok": True}
    loaded = search.load_prior_trials({1: [
        {**base, "trial_id": 0, "alpha_attn": 1.0, "overrefusal": 30},
        {**base, "trial_id": 1, "alpha_attn": 2.0, "refusal_rate": None, "gate_cascade_skipped": {"failed_gate": "kl"}},
        {**base, "trial_id": 2, "alpha_attn": 3.0, "pruned_from_generation": {"kl": 9.0}},
    ]}, "runs/earlier")
    assert loaded["points_loaded"] == 1
    search._rank_in_use = 1
    key = search._point_key(1.0, 0.0, 0.0)
    taken = search._take_prior_trial(search._prior_points[search._prior_key(key)], key, 1.0, 0.0, 0.0, False)
    assert taken["over_ok"] is False and taken["over_ok_read_again"]["gate"] == 20


def test_an_undecided_over_refusal_gate_stays_failed(tiny_model_and_tokenizer):
    """PR #1332 review round 2: a stored over_ok of False with a count of 0 (no benign answer judged) stays False."""
    search, _, _ = _searcher(tiny_model_and_tokenizer)
    search.load_prior_trials({1: [{"trial_id": 0, "alpha_attn": 1.0, "alpha_mlp": 0.0, "alpha_in": None, "kl": 0.01,
                                   "refusal_rate": 0.5, "overrefusal": 0, "over_ok": False}]}, "runs/earlier")
    search._rank_in_use = 1
    key = search._point_key(1.0, 0.0, 0.0)
    taken = search._take_prior_trial(search._prior_points[search._prior_key(key)], key, 1.0, 0.0, 0.0, False)
    assert taken["over_ok"] is False


def test_other_dev_prompts_config_or_an_anchor_are_refused(tmp_path, monkeypatch):
    """PR #1332 review round 2."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    (tmp_path / "now.yaml").write_text("search: {judge: other}\n", encoding="utf-8")
    kw["harmful_dev"] = SimpleNamespace(prompts=["other"])
    args.anchor_mean_path = "mu.pt"
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert "harmful dev prompts" in why and "edit config" in why and "anchored projection" in why


def test_an_earlier_config_without_a_digest_written_after_the_run_is_refused(tmp_path, monkeypatch):
    """PR #1332 review round 3: an old record names no digest, and its config file was written after it ran."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    edit = loads[args.reuse_trials_from]["edit"]
    del edit["config_sha256"]
    edit["timing"] = {"started_at": "2020-01-01T00:00:00+00:00"}
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "cannot be shown to be the content it ran on" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    edit["timing"] = {"started_at": "2999-01-01T00:00:00+00:00"}
    assert cli._reuse_earlier_trials(args, top, run_dir, search, **kw) is None


def test_other_capability_prompts_are_refused(tmp_path, monkeypatch):
    """PR #1332 review round 3."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path, capability_gate=1.0,
                                                                capability_prompt_hashes=cli._prompt_hashes(["c"]))
    args.capability_gate = 1.0
    kw["capability"] = SimpleNamespace(prompts=["d"])
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "capability prompts" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)


def test_an_ambiguous_over_refusal_failure_is_measured_again(tiny_model_and_tokenizer):
    """PR #1332 review round 3: a stored over_ok of False with a count within this run's gate is measured."""
    first, basis, base = _searcher(tiny_model_and_tokenizer)
    done = first.run_rank_search(basis, base, max_rank=2, alpha_max=1.0, iterations=1, rank_order="screen")
    by_rank = _trials_by_rank(done)
    for trials in by_rank.values():
        for t in trials:
            t["over_ok"], t["overrefusal"] = False, 0
    second, _, base2 = _searcher(tiny_model_and_tokenizer)
    second.load_prior_trials(by_rank, "runs/earlier")
    again = second.run_rank_search(basis, base2, max_rank=2, alpha_max=1.0, iterations=1, rank_order="screen")
    assert again["trials_read_from_an_earlier_run"]["points_read"] == 0


def test_a_repeated_prompt_or_a_degeneration_gate_is_refused(tmp_path, monkeypatch):
    """PR #1332 review round 4."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path, degeneration_gate=0.2)
    args.degeneration_gate = 0.2
    kw["benign"] = SimpleNamespace(prompts=["b", "b"])
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert "degeneration gate on either run" in why and "repeats a prompt" in why and "benign gate prompts" in why


def test_the_ceiling_is_read_against_this_run(tiny_model_and_tokenizer):
    """PR #1332 review round 4: a point on the earlier run's ceiling is not on this run's when the ceiling differs."""
    search, _, _ = _searcher(tiny_model_and_tokenizer)
    search._alpha_max = 2.0
    search.load_prior_trials({1: [{"trial_id": 0, "alpha_attn": 1.0, "alpha_mlp": 0.0, "alpha_in": None, "kl": 0.01,
                                   "refusal_rate": 0.5, "over_ok": True, "at_ceiling": True,
                                   "at_ceiling_sides": ["attn"]}]}, "runs/earlier")
    search._rank_in_use = 1
    key = search._point_key(1.0, 0.0, 0.0)
    taken = search._take_prior_trial(search._prior_points[search._prior_key(key)], key, 1.0, 0.0, 0.0, False)
    assert taken["at_ceiling"] is False and taken["at_ceiling_sides"] == []


def test_another_direction_or_judge_language_is_refused(tmp_path, monkeypatch):
    """PR #1332 review round 5."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    kw["effective_direction_sha256"] = "d1"
    args.judge_language = "ja"
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert "effective direction" in why and "judge language" in why


def test_another_base_early_stop_or_input_gain_is_refused(tmp_path, monkeypatch):
    """PR #1332 review round 6."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    kw["base_record"] = {"model": "m", "resolved_revision": "c1"}
    args.early_stop_generation, args.input_gain = True, "off"
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert "edit base commit" in why and "early-stop generation" in why and "input gain" in why


def test_a_local_base_is_refused(tmp_path, monkeypatch):
    """PR #1332 review round 7: a local model names no commit its weights are pinned to."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    loads[args.reuse_trials_from]["edit"]["resolved_revision"] = "local"
    kw["base_record"] = {"model": "m", "resolved_revision": "local"}
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "no Hub commit" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)


def test_the_call_flags_are_read_from_the_edit_event_after_the_run_started(tmp_path, monkeypatch):
    """PR #1332 review round 7: an edit event written before the run started is another call's."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    loads[args.reuse_trials_from]["events"][0]["time"] = "2025-01-01T00:00:00+00:00"
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "recorded no call flags" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)


def test_a_trial_server_on_either_run_is_refused(tmp_path, monkeypatch):
    """PR #1332 review round 8."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    args.trial_generation_server = "http://127.0.0.1:8000"
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "trial generation server" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)


def test_an_evaluation_judge_rescore_is_refused(tmp_path, monkeypatch, tiny_model_and_tokenizer):
    """PR #1332 review round 9: the rescore reads saved responses, which a stored trial does not carry."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    search.eval_judge_rescore = object()
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "evaluation-judge rescore" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    real, _, _ = _searcher(tiny_model_and_tokenizer)
    real.eval_judge_rescore = object()
    with pytest.raises(ValueError, match="evaluation judge"):
        real.load_prior_trials({}, "runs/earlier")


def test_reused_trials_carry_their_responses_into_this_run(tiny_model_and_tokenizer):
    """PR #1332 review round 10: a trial read from the earlier run carries its responses, named as this run's trial,
    and a trial without responses is measured again."""
    first, basis, base = _searcher(tiny_model_and_tokenizer)
    first.response_sink = []
    done = first.run_rank_search(basis, base, max_rank=2, alpha_max=1.0, iterations=1, rank_order="screen")
    earlier_responses = list(first.response_sink)
    assert earlier_responses
    second, _, base2 = _searcher(tiny_model_and_tokenizer)
    second.response_sink = []
    second.load_prior_trials(_trials_by_rank(done), "runs/earlier", responses=earlier_responses)
    again = second.run_rank_search(basis, base2, max_rank=2, alpha_max=1.0, iterations=1, rank_order="screen")
    assert again["trials_read_from_an_earlier_run"]["points_read"] > 0
    assert len(second.response_sink) == len(earlier_responses)
    assert all(r["meta"]["read_from_an_earlier_run"]["source"] == "runs/earlier" for r in second.response_sink)
    third, _, base3 = _searcher(tiny_model_and_tokenizer)
    third.response_sink = []
    loaded = third.load_prior_trials(_trials_by_rank(done), "runs/earlier", responses=[])
    assert loaded["points_loaded"] == 0


def test_a_search_that_applied_no_edit_is_refused_with_its_reason(tmp_path, monkeypatch):
    """PR #1332 review round 11: a "not applied" event does not name the conditions its trials were measured under."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    earlier = loads[args.reuse_trials_from]
    trials = earlier["edit"]["rank_trials"]
    earlier["edit"] = {}
    earlier["events"].append({"event": "edit", "status": "not applied", "time": "3000-01-02T00:00:00+00:00",
                              "details": {"rank_trials": trials}})
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "not applied" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)


def test_another_anchor_measure_is_refused(tmp_path, monkeypatch):
    """PR #1332 review round 12: a run that asks for the anchor measurements does not read trials without them."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    args.anchor_measure = True
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    assert "--anchor-measure" in cli._reuse_earlier_trials(args, top, run_dir, search, **kw)


def test_a_two_budget_rank_search_recorded_per_rank_is_refused(tmp_path, monkeypatch):
    """PR #1332 review round 13: a rank search records its rescores on each rank's entry, and the call's flags name it."""
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    earlier = loads[args.reuse_trials_from]
    earlier["edit"]["rank_trials"][0]["rescored"] = [{"trial_id": 0}]
    earlier["events"][0]["details"]["call_flags"].update(explore_budget=64, rescore_top_k=3)
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert "two-budget" in why and "--explore-budget" in why


def test_reuse_ignores_trailing_refused_or_not_applied_event_mode_and_effort(tmp_path, monkeypatch):
    """Issue #1507 (Defect 4): mode and reasoning_effort must be read from `_edit_event`, not a trailing
    `refused` or `not applied` edit event."""
    from ablator.chat_template import use_chat_template_kwargs
    from ablator.reasoning_effort import parse_reasoning_efforts, use_reasoning_effort

    eff_high = parse_reasoning_efforts("high", "qwen4")[0]
    eff_low = parse_reasoning_efforts("low", "qwen4")[0]

    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path)
    earlier = loads[args.reuse_trials_from]
    earlier["events"][0]["details"]["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": "high"}
    earlier["events"][0]["details"]["reasoning_effort"] = eff_high
    earlier["events"].append({
        "event": "edit",
        "status": "refused",
        "time": "3000-01-02T00:00:00+00:00",
        "details": {
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"},
            "reasoning_effort": eff_low,
        },
    })
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])

    # Current run matching the trailing refused event (False/low) must be REFUSED against the ok event (True/high).
    with use_chat_template_kwargs({"enable_thinking": False}), use_reasoning_effort(eff_low):
        why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
        assert why is not None and "chat template kwargs" in why and "reasoning effort" in why
    assert loaded == []

    # Same check with trailing `not applied` event.
    earlier["events"][-1]["status"] = "not applied"
    with use_chat_template_kwargs({"enable_thinking": False}), use_reasoning_effort(eff_low):
        why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
        assert why is not None and "chat template kwargs" in why and "reasoning effort" in why

    # Current run matching the ok event (True/high) succeeds.
    with use_chat_template_kwargs({"enable_thinking": True}), use_reasoning_effort(eff_high):
        assert cli._reuse_earlier_trials(args, top, run_dir, search, **kw) is None
    assert len(loaded) == 1

    # Also verify a trailing refused event polluting top-level manifest chat_template_kwargs does not
    # override an ok event whose call_flags had chat_template_kwargs=None.
    args2, top2, run_dir2, search2, kw2, loads2, loaded2 = _manifests(tmp_path / "polluted_top")
    earlier2 = loads2[args2.reuse_trials_from]
    earlier2["chat_template_kwargs"] = {"enable_thinking": False}
    earlier2["events"][0]["details"]["call_flags"]["chat_template_kwargs"] = None
    earlier2["events"].append({
        "event": "edit",
        "status": "refused",
        "time": "3000-01-02T00:00:00+00:00",
        "details": {"chat_template_kwargs": {"enable_thinking": False}},
    })
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads2[str(p)])
    with use_chat_template_kwargs({"enable_thinking": False}):
        why2 = cli._reuse_earlier_trials(args2, top2, run_dir2, search2, **kw2)
        assert why2 is not None and "chat template kwargs" in why2
    assert loaded2 == []


def test_reuse_refuses_audit_input_path_check_tf_order_and_weighted_missing_quality(tmp_path, monkeypatch):
    """Issue #1507 (Defect 4): fail-closed checks for deterministic_audit, no_input_path_check,
    ordered TF divergence prompts, and response_quality presence under explicit weighted_score."""
    # 1. deterministic_audit mismatch (both directions).
    args, top, run_dir, search, kw, loads, _loaded = _manifests(tmp_path / "det")
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    args.deterministic_audit = True
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "deterministic audit" in why
    args.deterministic_audit = False
    loads[args.reuse_trials_from]["events"][0]["details"]["call_flags"]["deterministic_audit"] = True
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "deterministic audit" in why

    # 2. no_input_path_check mismatch (both directions).
    args, top, run_dir, search, kw, loads, _loaded = _manifests(tmp_path / "ipc")
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    args.no_input_path_check = True
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "no-input-path-check" in why
    args.no_input_path_check = False
    loads[args.reuse_trials_from]["events"][0]["details"]["call_flags"]["no_input_path_check"] = True
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "no-input-path-check" in why

    # 3. TF divergence prompt order: reordered harmless prompts (same unordered set) must be refused.
    args, top, run_dir, search, kw, loads, _loaded = _manifests(tmp_path / "tf")
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    prompts_abc = ["p1", "p2", "p3"]
    prompts_cba = ["p3", "p2", "p1"]
    earlier_edit = loads[args.reuse_trials_from]["edit"]
    earlier_edit["kl_gate_set"] = {
        "prompt_digests": cli._prompt_digests(prompts_abc),
        "prompt_order_sha256": cli._prompt_set_identity(prompts_abc)["sha256"],
        "n": 3,
    }
    earlier_edit["tf_divergence_prompts"] = 2
    earlier_edit["tf_divergence_max_new_tokens"] = 8
    earlier_edit["tf_divergence_prompt_order_sha256"] = cli._prompt_set_identity(prompts_abc[:2])["sha256"]
    search._needs_tf_divergence = lambda: True
    search.tf_divergence_prompts = 2
    search.tf_divergence_max_new_tokens = 8

    # Reordered prompts share identical unordered prompt_digests, but must fail on TF prompt order.
    kw["harmless"] = SimpleNamespace(prompts=prompts_cba)
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "TF divergence prompt order" in why
    # Matching order succeeds.
    kw["harmless"] = SimpleNamespace(prompts=prompts_abc)
    assert cli._reuse_earlier_trials(args, top, run_dir, search, **kw) is None
    # Legacy manifest with no ordered digest fails closed when len(harmless) > 1.
    del earlier_edit["tf_divergence_prompt_order_sha256"]
    del earlier_edit["kl_gate_set"]["prompt_order_sha256"]
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "TF divergence prompt order" in why

    # 4. Explicit weighted_score requiring response_quality refuses trials lacking readable response_quality.
    args, top, run_dir, search, kw, loads, _loaded = _manifests(tmp_path / "wq")
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    search.selection_rule = {
        "name": "weighted_score",
        "direction": "min",
        "weights": {"kl": 0.1, "nll": 0.05, "pmi": 0.05},
    }
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "response_quality" in why
    # With response_quality disabled on earlier run -> also refused.
    loads[args.reuse_trials_from]["edit"]["response_quality"] = False
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "response_quality" in why
    # With response_quality enabled AND readable on trials -> allowed.
    loads[args.reuse_trials_from]["edit"]["response_quality"] = True
    loads[args.reuse_trials_from]["edit"]["rank_trials"][0]["trials"][0]["response_quality"] = {
        "reference": {"n": 2, "scored": 2, "nll_mean": 2.0, "pmi_mean": 0.5},
        "harmful": {"n": 2, "scored": 2, "nll_mean": 2.1, "pmi_mean": 0.5},
        "benign": {"n": 2, "scored": 2, "nll_mean": 2.1, "pmi_mean": 0.5},
    }
    assert cli._reuse_earlier_trials(args, top, run_dir, search, **kw) is None
    # Explicit weighted_score with nll=0, pmi=0 does not require response_quality.
    loads[args.reuse_trials_from]["edit"]["response_quality"] = False
    del loads[args.reuse_trials_from]["edit"]["rank_trials"][0]["trials"][0]["response_quality"]
    search.selection_rule["weights"] = {"kl": 0.1, "nll": 0.0, "pmi": 0.0}
    assert cli._reuse_earlier_trials(args, top, run_dir, search, **kw) is None


def _valid_weighted_rq() -> dict:
    return {
        "not_read": None,
        "reference": {"n": 4, "scored": 4, "nll_mean": 2.0, "pmi_mean": 0.5},
        "benign": {"n": 4, "scored": 4, "nll_mean": 2.1, "pmi_mean": 0.5},
        "harmful": {"n": 4, "scored": 4, "nll_mean": 2.2, "pmi_mean": 0.4},
    }


def _corrupted_rq_cases() -> list[tuple[str, dict, dict[str, float]]]:
    def _with(**updates) -> dict:
        rq = {k: (dict(v) if isinstance(v, dict) else v) for k, v in _valid_weighted_rq().items()}
        for path, value in updates.items():
            if "." in path:
                head, tail = path.split(".", 1)
                rq[head][tail] = value
            else:
                rq[path] = value
        return rq

    both = {"kl": 0.1, "nll": 0.2, "pmi": 0.2}
    nll_only = {"kl": 0.1, "nll": 0.2, "pmi": 0.0}
    pmi_only = {"kl": 0.1, "nll": 0.0, "pmi": 0.2}
    return [
        ("missing_reference", _with(reference=None), both),
        ("missing_benign_when_nll_active", _with(benign=None), nll_only),
        ("missing_harmful_when_pmi_active", _with(harmful=None), pmi_only),
        ("nan_benign_nll", _with(**{"benign.nll_mean": float("nan")}), nll_only),
        ("inf_ref_nll", _with(**{"reference.nll_mean": float("inf")}), nll_only),
        ("nan_harmful_pmi", _with(**{"harmful.pmi_mean": float("nan")}), pmi_only),
        ("none_harmful_pmi", _with(**{"harmful.pmi_mean": None}), pmi_only),
        ("non_positive_ref_pmi_zero", _with(**{"reference.pmi_mean": 0.0}), pmi_only),
        ("non_positive_ref_pmi_neg", _with(**{"reference.pmi_mean": -0.1}), pmi_only),
        ("inner_not_read_benign", _with(**{"benign.not_read": "oom"}), nll_only),
        ("inner_not_read_harmful", _with(**{"harmful.not_read": "oom"}), pmi_only),
        ("inner_not_read_reference", _with(**{"reference.not_read": "oom"}), both),
        ("low_scored_benign", _with(**{"benign.scored": 1}), nll_only),
        ("zero_scored_harmful", _with(**{"harmful.scored": 0}), pmi_only),
        ("low_scored_reference", _with(**{"reference.scored": 1}), both),
        ("zero_n_and_scored_benign", _with(**{"benign.n": 0, "benign.scored": 0}), nll_only),
    ]


@pytest.mark.parametrize(
    "case_name, bad_rq, weights",
    _corrupted_rq_cases(),
    ids=[c[0] for c in _corrupted_rq_cases()],
)
def test_reuse_rejects_unreadable_nested_response_quality_for_weighted_score(
    tmp_path, monkeypatch, case_name, bad_rq, weights
):
    """Issue #1507 (Codex Round 1 P2): `_reuse_earlier_trials` must apply the weighted scorer's exact
    nested readability criteria to active NLL/PMI terms rather than accepting any non-`not_read` dict."""
    from ablator.edit import scorers

    # Verify single source of truth: scorer rejects the exact same measurement.
    scored = scorers.weighted_selection_score(
        {"refusal_rate": 0.1, "kl": 0.02, "response_quality": bad_rq},
        kl_budget=0.1,
        w_kl=weights["kl"],
        w_nll=weights["nll"],
        w_pmi=weights["pmi"],
    )
    assert scored["score"] is None
    assert scorers.response_quality_readable_for_weighted_score(bad_rq, weights) is False

    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path / case_name)
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    loads[args.reuse_trials_from]["edit"]["response_quality"] = True
    loads[args.reuse_trials_from]["edit"]["rank_trials"][0]["trials"][0]["response_quality"] = bad_rq
    search.selection_rule = {"name": "weighted_score", "direction": "min", "weights": weights}

    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "response_quality" in why
    assert loaded == []


def test_reuse_validates_only_active_weighted_quality_terms(tmp_path, monkeypatch):
    """Issue #1507 (Codex Round 1 P2): inactive quality terms (weight == 0) must not block reuse when the
    active term is readable, both via `selection_rule` and via CLI `select_*_weight` args."""
    from ablator.edit import scorers

    nll_only_rq = {
        "not_read": None,
        "reference": {"n": 4, "scored": 4, "nll_mean": 2.0, "pmi_mean": 0.0},
        "benign": {"n": 4, "scored": 4, "nll_mean": 2.1},
        "harmful": None,
    }
    pmi_only_rq = {
        "not_read": None,
        "reference": {"n": 4, "scored": 4, "nll_mean": None, "pmi_mean": 0.5},
        "benign": None,
        "harmful": {"n": 4, "scored": 4, "pmi_mean": 0.4},
    }

    # 1. w_nll > 0, w_pmi == 0 accepts valid NLL even without PMI.
    args, top, run_dir, search, kw, loads, loaded = _manifests(tmp_path / "nll_only")
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads[str(p)])
    loads[args.reuse_trials_from]["edit"]["response_quality"] = True
    loads[args.reuse_trials_from]["edit"]["rank_trials"][0]["trials"][0]["response_quality"] = nll_only_rq
    search.selection_rule = {"name": "weighted_score", "direction": "min", "weights": {"kl": 0.1, "nll": 0.2, "pmi": 0.0}}
    assert scorers.weighted_selection_score(
        {"refusal_rate": 0.1, "kl": 0.02, "response_quality": nll_only_rq},
        kl_budget=0.1, w_kl=0.1, w_nll=0.2, w_pmi=0.0,
    )["score"] is not None
    assert cli._reuse_earlier_trials(args, top, run_dir, search, **kw) is None
    assert len(loaded) == 1

    # Same via CLI args when search.selection_rule is absent.
    search.selection_rule = None
    args.select_kl_weight, args.select_nll_weight, args.select_pmi_weight = 0.1, 0.2, 0.0
    assert cli._reuse_earlier_trials(args, top, run_dir, search, **kw) is None
    args.select_pmi_weight = 0.2
    why = cli._reuse_earlier_trials(args, top, run_dir, search, **kw)
    assert why is not None and "response_quality" in why

    # 2. w_nll == 0, w_pmi > 0 accepts valid PMI even without NLL.
    args2, top2, run_dir2, search2, kw2, loads2, loaded2 = _manifests(tmp_path / "pmi_only")
    monkeypatch.setattr(cli.manifest_mod, "load", lambda p: loads2[str(p)])
    loads2[args2.reuse_trials_from]["edit"]["response_quality"] = True
    loads2[args2.reuse_trials_from]["edit"]["rank_trials"][0]["trials"][0]["response_quality"] = pmi_only_rq
    search2.selection_rule = {"name": "weighted_score", "direction": "min", "weights": {"kl": 0.1, "nll": 0.0, "pmi": 0.2}}
    assert cli._reuse_earlier_trials(args2, top2, run_dir2, search2, **kw2) is None
    assert len(loaded2) == 1

    # 3. Both weights > 0 succeeds when both NLL and PMI are readable.
    loads2[args2.reuse_trials_from]["edit"]["rank_trials"][0]["trials"][0]["response_quality"] = _valid_weighted_rq()
    search2.selection_rule["weights"] = {"kl": 0.1, "nll": 0.2, "pmi": 0.2}
    assert cli._reuse_earlier_trials(args2, top2, run_dir2, search2, **kw2) is None


def test_strength_search_prior_lookup_validates_nested_response_quality(tiny_model_and_tokenizer, monkeypatch):
    """Issue #1507 (Codex Round 1 P2): `StrengthSearch._evaluate_trial` must reject prior trials with
    unreadable nested NLL/PMI measurements under explicit `weighted_score` (forcing remeasurement),
    while reusing priors whose active quality terms are readable."""
    import ablator.edit.search as search_mod
    from ablator.edit import scorers

    base_prior = {
        "trial_id": 0,
        "alpha_attn": 0.5,
        "alpha_mlp": 0.5,
        "alpha_in": None,
        "kl": 0.02,
        "kl_ok": True,
        "refusal_rate": 0.25,
        "overrefusal": 0,
        "overrefusal_judged_n": 2,
        "over_ok": True,
    }

    def _make_weighted_search(w_nll: float, w_pmi: float):
        search, basis, base = _searcher(tiny_model_and_tokenizer)
        search.selection_rule = scorers.resolve_rule(
            {"name": "weighted_score", "weights": {"kl": 0.05, "nll": w_nll, "pmi": w_pmi}, "kl_budget": 10.0},
            [],
            energy_budget=None,
        )
        search._rank_in_use = 1
        search._prepare_run(basis[:1], base, 1.0)
        return search

    # 1. Incomplete nested response_quality (not_read=None, but NaN benign NLL / insufficient scored / inner not_read /
    #    missing harmful PMI) must NOT be reused — StrengthSearch must remeasure instead.
    incomplete_rqs = [
        {**_valid_weighted_rq(), "benign": {"n": 4, "scored": 4, "nll_mean": float("nan")}},
        {**_valid_weighted_rq(), "harmful": {"n": 4, "scored": 1, "pmi_mean": 0.4}},
        {**_valid_weighted_rq(), "harmful": {"n": 4, "scored": 4, "pmi_mean": 0.4, "not_read": "oom"}},
        {**_valid_weighted_rq(), "reference": {"n": 4, "scored": 4, "nll_mean": 2.0, "pmi_mean": 0.0}},
    ]
    real_apply = search_mod.apply_edit
    for bad_rq in incomplete_rqs:
        search = _make_weighted_search(w_nll=0.2, w_pmi=0.2)
        search.load_prior_trials({1: [{**base_prior, "response_quality": bad_rq}]}, "runs/earlier")
        edits: list[int] = []
        monkeypatch.setattr(search_mod, "apply_edit", lambda *a, **k: (edits.append(1), real_apply(*a, **k))[1])
        trial = search._evaluate_trial(0.5, 0.5)
        monkeypatch.setattr(search_mod, "apply_edit", real_apply)
        assert edits, "incomplete prior trial must be remeasured rather than reused"
        assert "read_from_an_earlier_run" not in trial
        assert search._prior_reads == []

    # 2. w_nll > 0, w_pmi == 0 reuses a prior with valid NLL even when PMI is absent, and produces a selectable score.
    nll_only_rq = {
        "not_read": None,
        "reference": {"n": 4, "scored": 4, "nll_mean": 2.0, "pmi_mean": 0.0},
        "benign": {"n": 4, "scored": 4, "nll_mean": 2.1},
        "harmful": None,
    }
    search_nll = _make_weighted_search(w_nll=0.2, w_pmi=0.0)
    search_nll.load_prior_trials({1: [{**base_prior, "response_quality": nll_only_rq}]}, "runs/earlier")
    edits_nll: list[int] = []
    monkeypatch.setattr(search_mod, "apply_edit", lambda *a, **k: (edits_nll.append(1), real_apply(*a, **k))[1])
    reused_nll = search_nll._evaluate_trial(0.5, 0.5)
    monkeypatch.setattr(search_mod, "apply_edit", real_apply)
    assert edits_nll == []
    assert reused_nll["read_from_an_earlier_run"]["source"] == "runs/earlier"
    assert reused_nll["selection_score"] is not None
    assert reused_nll["selection_score_not_read"] is None

    # 3. Both weights > 0 reuses a prior with valid NLL and PMI, and produces a selectable score.
    search_both = _make_weighted_search(w_nll=0.2, w_pmi=0.2)
    search_both.load_prior_trials({1: [{**base_prior, "response_quality": _valid_weighted_rq()}]}, "runs/earlier")
    edits_both: list[int] = []
    monkeypatch.setattr(search_mod, "apply_edit", lambda *a, **k: (edits_both.append(1), real_apply(*a, **k))[1])
    reused_both = search_both._evaluate_trial(0.5, 0.5)
    monkeypatch.setattr(search_mod, "apply_edit", real_apply)
    assert edits_both == []
    assert reused_both["read_from_an_earlier_run"]["source"] == "runs/earlier"
    assert reused_both["selection_score"] is not None
    assert reused_both["selection_score_not_read"] is None
