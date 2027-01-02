"""issue #1312: when the top of a stage's range fails, the bisection reads its smallest step next and stops the stage
at 0 if that fails too. CPU only, on a one-layer model with the evaluation replaced by a threshold."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import cli  # noqa: E402
from ablator.data import PromptSet  # noqa: E402
from ablator.edit.search import SearchTrace, StrengthSearch  # noqa: E402


class _MiniLayer(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)


class _MiniModel(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=1, hidden_size=hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MiniLayer(hidden)])


_PASSED = {"trial_id": -1, "alpha_attn": 1.0, "alpha_mlp": 0.0, "kl_ok": True, "over_ok": True,
           "capability_ok": True, "energy_ok": True, "degeneration_ok": True, "refusal_rate": 0.5}


def _search(*, passed_before: bool = True, **kwargs) -> StrengthSearch:
    """A searcher whose trace already holds a trial that passed the gates (an earlier stage's), unless told not to:
    the floor stops a stage only then (PR #1318 review round 3)."""
    ps = PromptSet(name="p", prompts=["hello"])
    s = StrengthSearch(_MiniModel(), tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
                       kernel_weights=torch.tensor([1.0]), harmful_dev=ps, benign=ps, harmless=ps, **kwargs)
    s.trace = SearchTrace()
    if passed_before:
        s.trace.trials.append(dict(_PASSED))
    s._phase2_stages = []
    s._run_number = 1
    return s


def _threshold_eval(threshold: float, calls: list[float]):
    """Feasible below `threshold`, failing at and above it: the monotone curve the bisection assumes."""
    def _eval(alpha: float) -> dict:
        calls.append(float(alpha))
        ok = alpha < threshold
        return {"alpha_attn": alpha, "alpha_mlp": 0.0, "kl_ok": ok, "over_ok": True, "capability_ok": True,
                "energy_ok": True, "degeneration_ok": True, "refusal_rate": 0.5, "first_token_kl": 0.01}
    return _eval


def test_floor_that_fails_stops_the_stage_after_two_trials():
    s = _search(bisect_floor_first=True)
    calls: list[float] = []
    got = s._binary_search_max(_threshold_eval(0.0, calls), alpha_max=8.0, iterations=6, stage=2)
    assert got == 0.0
    # The top, then the smallest step 8 / 2**6, and nothing else.
    assert calls == [8.0, 0.125]
    record = s._floor_first_record(1)
    assert record["enabled"] is True
    (stage,) = record["stages"]
    assert stage["stage"] == 2 and stage["floor"] == 0.125
    assert stage["stopped_at_floor"] is True and stage["midpoints_not_read"] == 6
    assert (0.125, False, False) in s._bisection_points[2]


def test_floor_first_returns_what_the_plain_bisection_returns():
    for threshold in (0.1, 0.13, 0.3, 2.5, 5.2, 7.9):
        plain_calls: list[float] = []
        floor_calls: list[float] = []
        plain = _search()._binary_search_max(_threshold_eval(threshold, plain_calls), 8.0, 6, stage=1)
        s = _search(bisect_floor_first=True)
        floored = s._binary_search_max(_threshold_eval(threshold, floor_calls), 8.0, 6, stage=1)
        assert floored == plain, threshold
        # One trial more at most: the floor, which the run reads again from its trace when the bisection reaches it.
        assert len(floor_calls) <= len(plain_calls) + 1
        assert floor_calls[1] == 0.125


def test_option_off_reads_no_floor_and_records_nothing():
    s = _search()
    calls: list[float] = []
    assert s._binary_search_max(_threshold_eval(0.0, calls), 8.0, 6, stage=1) == 0.0
    assert calls == [8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125]
    assert s._floor_first_record() is None


def test_top_that_passes_reads_no_floor():
    s = _search(bisect_floor_first=True)
    calls: list[float] = []
    assert s._binary_search_max(_threshold_eval(100.0, calls), 8.0, 6, stage=1) == 8.0
    assert calls == [8.0]
    assert s._floor_first_record()["stages"] == []


def test_kl_first_fallback_reads_the_floor_of_its_own_range():
    s = _search(bisect_floor_first=True, kl_first_search=True)
    full_calls: list[float] = []

    def _fast(alpha: float) -> dict:
        return {"alpha": alpha, "kl": 0.01, "kl_ok": True, "energy_ok": True, "capability_ok": True,
                "fast_feasible": True}

    got = s._kl_first_binary_search_max(_threshold_eval(0.0, full_calls), _fast, alpha_max=8.0, iterations=6,
                                        stage=1)
    assert got == 0.0
    # The boundary verification at the top the fast gates passed, then the fallback's floor 8 / 2**6.
    assert full_calls == [8.0, 0.125]
    assert s._phase2_stages[-1]["fallback_trials"] == 1
    assert s._floor_first_record()["stages"][0]["path"] == "kl_first_fallback"


def test_bound_counts_the_floor_once_per_stage():
    plain, _ = _search().trials_per_shape_bound(6)
    floored, breakdown = _search(bisect_floor_first=True).trials_per_shape_bound(6)
    assert floored == plain + breakdown["stages"]
    assert breakdown["floor_probe_per_stage"] == 1
    tpe, tpe_breakdown = _search(bisect_floor_first=True, search_sampler="tpe", tpe_trials=4).trials_per_shape_bound(6)
    assert tpe_breakdown["floor_probe_per_stage"] == 0


def test_run_record_keeps_only_its_own_run():
    s = _search(bisect_floor_first=True)
    s._binary_search_max(_threshold_eval(0.0, []), 8.0, 6, stage=1)
    s._run_number = 2
    s._binary_search_max(_threshold_eval(0.0, []), 8.0, 6, stage=1)
    assert [st["run"] for st in s._floor_first_record(2)["stages"]] == [2]
    assert [st["run"] for st in s._floor_first_record()["stages"]] == [1, 2]


def test_cli_flag_and_tpe_refusal(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r", "--bisect-floor-first"])
    assert args.bisect_floor_first is True

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--search-sampler", "tpe", "--bisect-floor-first"])
    assert rc == 2
    assert "--bisect-floor-first only applies to --search-sampler binary" in capsys.readouterr().err


def test_floor_the_bisection_never_reached_is_kept_out_of_the_choice():
    """PR #1318 review round 1: an extra feasible floor could win the selection and change the applied edit."""
    s = _search(bisect_floor_first=True)
    trials: list[dict] = []

    def _eval(alpha: float) -> dict:
        t = _threshold_eval(5.2, [])(alpha)
        t["trial_id"] = len(trials)
        trials.append(t)
        return t

    assert s._binary_search_max(_eval, 8.0, 6, stage=1) == 5.125
    floor_trial = next(t for t in trials if t["alpha_attn"] == 0.125)
    assert floor_trial["floor_probe_only"] is True
    assert s._floor_first_record()["stages"][0]["kept_out_of_the_choice"] is True
    assert not any(t.get("floor_probe_only") for t in trials if t is not floor_trial)


def test_floor_the_bisection_came_down_to_stays_in_the_choice():
    s = _search(bisect_floor_first=True)
    trials: list[dict] = []

    def _eval(alpha: float) -> dict:
        t = _threshold_eval(0.13, [])(alpha)
        trials.append(t)
        return t

    assert s._binary_search_max(_eval, 8.0, 6, stage=1) == 0.125
    assert not any(t.get("floor_probe_only") for t in trials)


def test_floor_read_from_the_trace_is_not_kept_out():
    """PR #1318 review round 2: a floor measured earlier by another path is a point the plain search took too."""
    s = _search(bisect_floor_first=True)

    def _eval(alpha: float) -> dict:
        t = _threshold_eval(5.2, [])(alpha)
        if alpha == 0.125:
            t["measured_again"] = False
        return t

    s._binary_search_max(_eval, 8.0, 6, stage=1)
    assert "kept_out_of_the_choice" not in s._floor_first_record()["stages"][0]


def test_grid_visit_returns_the_floor_to_the_choice():
    """PR #1318 review round 2: a later path that reaches the floor puts it back in the choice."""
    s = _search(bisect_floor_first=True)
    s._rank_in_use = 1
    earlier = {"trial_id": 7, "floor_probe_only": True, "floor_probe_only_named_by": "x",
               "put_by_run": 1, "put_by_run_named_by": "run 1 of this searcher"}
    s._measured_by_point = {s._point_key(0.125, 0.0, None): earlier}
    s._alpha_reuses = []
    s._floor_first_stages = [{"run": 1, "trial_id": 7, "kept_out_of_the_choice": True}]
    s._log_trial_progress = lambda *a, **k: None
    reused = s._evaluate_trial(0.125, 0.0, from_grid=True)
    assert "floor_probe_only" not in earlier and "floor_probe_only" not in reused
    assert s._floor_first_stages[0]["kept_out_of_the_choice"] is False
    assert s._floor_first_stages[0]["returned_to_the_choice_by"] == "the grid"


def test_floor_does_not_stop_a_stage_when_nothing_has_passed_yet():
    """PR #1318 review round 3: with no feasible trial the choice falls back to the failed trials, so the stage is
    bisected as usual and the floor is read again at the end of the all-fail path."""
    s = _search(passed_before=False, bisect_floor_first=True)
    calls: list[float] = []
    assert s._binary_search_max(_threshold_eval(0.0, calls), 8.0, 6, stage=1) == 0.0
    assert calls == [8.0, 0.125, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125]
    (stage,) = s._floor_first_record()["stages"]
    assert stage["stopped_at_floor"] is False and "not_stopped_because" in stage


def test_two_stage_run_reads_no_floor():
    """PR #1318 review round 3: a floor failed on the short budget does not answer the full-budget midpoints."""
    s = _search(bisect_floor_first=True, rescore_top_k=2, explore_budget=4)
    calls: list[float] = []
    s._binary_search_max(_threshold_eval(0.0, calls), 8.0, 6, stage=1)
    assert calls == [8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125]


def test_cli_refuses_floor_first_with_two_stage(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    rc = cli.main(["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg),
                   "--bisect-floor-first", "--rescore-top-k", "2", "--explore-budget", "4"])
    assert rc == 2
    assert "--bisect-floor-first cannot be combined with --rescore-top-k" in capsys.readouterr().err


def test_deserialize_carry_and_phase3_restore_preserve_trial_identity_for_floor_probe(tmp_path):
    """Issue #1507 (Defect 6): deserialize_carry and Phase 3a/3b/3c checkpoint restores preserve object identity
    between trace.trials and _measured_by_point so clearing floor_probe_only propagates to trace.trials."""
    import json

    from ablator.edit import checkpoints as cp_mod

    s = _search(bisect_floor_first=True)
    s._rank_in_use = 1
    s.max_new_tokens = 8
    pt_key = s._point_key(0.125, 0.0, None)
    floor_trial = {
        "trial_id": 7,
        "alpha_attn": 0.125,
        "alpha_mlp": 0.0,
        "alpha_in": None,
        "kl": 0.01,
        "kl_ok": True,
        "over_ok": True,
        "capability_ok": True,
        "energy_ok": True,
        "degeneration_ok": True,
        "refusal_rate": 0.0,
        "floor_probe_only": True,
        "floor_probe_only_named_by": "floor probe",
        "at_ceiling": False,
        "put_by_run": 1,
        "put_by_run_named_by": "run 1 of this searcher",
    }
    base_passed = {**_PASSED, "kl": 0.02, "at_ceiling": False}
    trace = SearchTrace()
    trace.trials = [base_passed, floor_trial]
    carry_raw = {1: {"trace": trace, "points": {pt_key: floor_trial}, "responses": {7: ["ok"]}}}

    # 1. JSON roundtrip via serialize_carry / deserialize_carry must re-link identical dict objects.
    roundtripped = json.loads(json.dumps(cp_mod.serialize_carry(carry_raw)))
    restored_carry = cp_mod.deserialize_carry(roundtripped)
    held = restored_carry[1]
    restored_trace_trial = next(t for t in held["trace"].trials if t["trial_id"] == 7)
    assert held["points"][pt_key] is restored_trace_trial

    # Visiting the floor probe after carry restore must clear floor_probe_only on trace.trials itself!
    s.trace = held["trace"]
    s._measured_by_point = dict(held["points"])
    s._alpha_reuses = []
    s._floor_first_stages = [{"run": 1, "trial_id": 7, "kept_out_of_the_choice": True}]
    s._log_trial_progress = lambda *a, **k: None
    s._evaluate_trial(0.125, 0.0, from_grid=True)
    assert "floor_probe_only" not in restored_trace_trial
    assert s._floor_first_stages[0]["kept_out_of_the_choice"] is False

    # 2. Direct relink_measured_points + Phase 3a/3b/3c restore path preserves identity across JSON roundtrip.
    p3_payload = json.loads(json.dumps({
        "trace": cp_mod.serialize_trace(trace),
        "measured_by_point": cp_mod.serialize_measured_points({pt_key: floor_trial}),
    }))
    t_res = cp_mod.deserialize_trace(p3_payload["trace"])
    pts_res = cp_mod.relink_measured_points(t_res, cp_mod.deserialize_measured_points(p3_payload["measured_by_point"]))
    assert pts_res[pt_key] is next(t for t in t_res.trials if t["trial_id"] == 7)
    pts_res[pt_key].pop("floor_probe_only", None)
    assert "floor_probe_only" not in next(t for t in t_res.trials if t["trial_id"] == 7)

    # 3. End-to-end Phase 3a restore inside StrengthSearch._run_impl preserves identity when resuming into Phase 3c / selection.
    store = cp_mod.EditCheckpointStore(tmp_path / "p3-identity")
    store.initialize({"unit": True})
    store.save_phase(
        "3a",
        {
            "best_attn": 0.125,
            "best_mlp": 0.0,
            "best": floor_trial,
            "stages_searched": {"attn": 0.125},
            "mlp_side_searched": None,
            "trace": cp_mod.serialize_trace(trace),
            "measured_by_point": cp_mod.serialize_measured_points({pt_key: floor_trial}),
            "trial_responses": {},
            "records": {"run_number": 1},
        },
    )
    s2 = _search(bisect_floor_first=True, checkpoint_store=store, checkpoint_resuming=True)
    s2.max_new_tokens = 8
    s2.run(torch.ones(8), s2.model, alpha_max=1.0, iterations=1)
    t7 = next(t for t in s2.trace.trials if t.get("trial_id") == 7)
    assert s2._measured_by_point[pt_key] is t7

