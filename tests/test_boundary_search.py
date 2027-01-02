"""issue #1334: the attention and MLP sides searched together along rays from the origin, each ray bisected on the
KL gate with no generation and generated only at its boundary point."""
from __future__ import annotations

import math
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
    def __init__(self, hidden: int = 8, num_layers: int = 1):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=num_layers, hidden_size=hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MiniLayer(hidden) for _ in range(num_layers)])


def _kl(a: float, m: float) -> float:
    # Not additive: the MLP side cancels part of the attention side's KL, as the Qwen3.6 rank 2 trials read.
    return 0.02 * a + 0.03 * m - 0.004 * a * m + 0.002 * m * m


def _refusal(a: float, m: float) -> float:
    return max(0.0, 1.0 - 0.1 * a - 0.12 * m)


def _search(**kwargs) -> tuple[StrengthSearch, list]:
    ps = PromptSet(name="p", prompts=["hello"])
    s = StrengthSearch(_MiniModel(), tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
                       kernel_weights=torch.tensor([1.0]), harmful_dev=ps, benign=ps, harmless=ps, kl_budget=0.1,
                       **kwargs)
    s.trace = SearchTrace()
    s._phase1_probes, s._phase2_stages = [], []
    s._run_number = 1
    generated: list = []
    by_point: dict = {}

    def _trial(a, m, alpha_in=None, from_grid=False):
        key = (round(a, 9), round(m, 9))
        if key in by_point:
            return by_point[key]
        generated.append(key)
        kl = _kl(a, m)
        t = {"trial_id": len(s.trace.trials), "alpha_attn": a, "alpha_mlp": m, "kl": kl, "kl_ok": kl <= 0.1,
             "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
             "refusal_rate": _refusal(a, m)}
        s.trace.trials.append(t)
        by_point[key] = t
        return t

    def _fast(a, m, alpha_in=None, stage=1):
        kl = _kl(a, m)
        return {"fast_feasible": kl <= 0.1, "kl": kl, "energy_ok": True}

    s._evaluate_trial = _trial
    s._evaluate_fast_gates = _fast
    return s, generated


def test_ray_weights_reach_alpha_max_on_the_larger_side():
    assert StrengthSearch._ray_weights(0.0) == (1.0, 0.0)
    assert StrengthSearch._ray_weights(math.pi / 2) == (0.0, 1.0)
    a, m = StrengthSearch._ray_weights(math.pi / 4)
    assert math.isclose(a, 1.0) and math.isclose(m, 1.0)


def test_each_ray_generates_its_boundary_point_once_and_the_best_mix_is_handed_on():
    s, generated = _search(boundary_rays=5)
    attn, mlp = s._boundary_search(8.0, 6, None)
    # Five rays, each generated once at its boundary: no point below it, since every boundary point passed.
    assert len(generated) == 5
    record = s._boundary_record(1)
    assert [r["ray"] for r in record["read"]] == [1, 2, 3, 4, 5]
    assert all(r["feasible"] and r["kl"] <= 0.1 for r in record["read"])
    best = min(record["read"], key=lambda r: r["refusal_rate"])
    assert (attn, mlp) == (best["alpha_attn"], best["alpha_mlp"])
    # The attention axis alone reads a higher refusal than the best mix: the mix is what a stage search misses.
    assert record["read"][0]["refusal_rate"] > best["refusal_rate"]
    assert attn > 0.0 and mlp > 0.0


def test_refinement_adds_rays_next_to_the_best_one():
    s, generated = _search(boundary_rays=3, boundary_refine=2)
    s._boundary_search(8.0, 6, None)
    read = s._boundary_record(1)["read"]
    assert len(read) == 5 and [r["refined"] for r in read] == [False, False, False, True, True]
    first_best = min(read[:3], key=lambda r: r["refusal_rate"])
    assert all(abs(r["angle_degrees"] - first_best["angle_degrees"]) <= 45.0 for r in read[3:])


def test_the_trial_bound_counts_each_ray():
    s, _ = _search(boundary_rays=5, boundary_refine=2)
    total, parts = s.trials_per_shape_bound(6)
    assert parts["boundary_rays"] == 7 and parts["trials_per_ray"] == 8 and total == 7 * 8 + 1


def test_off_by_default():
    s, _ = _search()
    assert s._boundary_record(1) is None


def test_the_flags_are_read_and_refused(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r", "--boundary-rays", "5",
                                          "--boundary-refine", "2"])
    assert args.boundary_rays == 5 and args.boundary_refine == 2
    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    base = ["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg)]
    for extra, said in ((["--boundary-rays", "1"], "at least 2 rays"),
                        (["--boundary-rays", "5", "--search-sampler", "tpe"], "--search-sampler binary"),
                        (["--boundary-refine", "2"], "needs --boundary-rays"),
                        (["--boundary-rays", "5", "--multi-start", "3"], "--multi-start")):
        assert cli.main([*base, *extra]) == 2
        assert said in capsys.readouterr().err


def test_a_rank_search_on_a_tiny_model_reads_rays(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import load_jsonl
    from ablator.extract.direction import orthogonalize_subspace, subspace_basis
    from ablator.extract.residuals import collect_hidden_states

    data = PROJECT_ROOT / "data"
    path = tiny_model_and_tokenizer
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    base = AutoModelForCausalLM.from_pretrained(path).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    harmful = PromptSet("h", load_jsonl(data / "harmful" / "pool_en.jsonl")[:3])
    harmless = PromptSet("g", load_jsonl(data / "harmless" / "pool_en.jsonl")[:3])
    benign = PromptSet("b", load_jsonl(data / "benign" / "gate_en.jsonl")[:2])
    hs = collect_hidden_states(model, tokenizer, harmful, batch_size=4)
    hm = collect_hidden_states(model, tokenizer, harmless, batch_size=4)
    basis = orthogonalize_subspace(subspace_basis(hs[-1], hm[-1], 2), hm[-1].mean(dim=0))
    search = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                            harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                            refusal_target=0.0, overrefusal_gate=20, max_new_tokens=4, batch_size=4,
                            boundary_rays=3)
    done = search.run_rank_search(basis, base, max_rank=2, alpha_max=1.0, iterations=1)
    record = done.get("boundary_search") or {}
    assert record.get("rays") == 3
    # Default ray_ranks="best" (issue #1343): compares ranks first, then runs rays only on the best rank.
    assert record.get("ray_ranks") == "best"
    assert len({r["rank"] for r in record["read"]}) == 1 and len(record["read"]) == 3
    assert done["alpha_attn"] is not None and done["alpha_mlp"] is not None

    # ray_ranks="all" runs boundary rays on every rank (pre-#1343 behavior).
    search_all = StrengthSearch(model, tokenizer, kernel_weights=torch.ones(model.config.num_hidden_layers),
                                harmful_dev=harmful, harmless=harmless, benign=benign, kl_budget=10.0,
                                refusal_target=0.0, overrefusal_gate=20, max_new_tokens=4, batch_size=4,
                                boundary_rays=3, ray_ranks="all")
    done_all = search_all.run_rank_search(basis, base, max_rank=2, alpha_max=1.0, iterations=1)
    record_all = done_all.get("boundary_search") or {}
    assert record_all.get("ray_ranks") == "all"
    assert {r["rank"] for r in record_all["read"]} == {1, 2} and len(record_all["read"]) == 6


def test_the_rays_are_ranked_by_the_selection_rule():
    """PR #1338 review round 1: a rule that reads another measure picks the ray it orders first."""
    s, _ = _search(boundary_rays=3)
    s._select_key = lambda t: (t["kl"],)  # a rule that prefers the lowest KL
    attn, mlp = s._boundary_search(8.0, 6, None)
    read = s._boundary_record(1)["read"]
    lowest_kl = min(read, key=lambda r: r["kl"])
    assert (attn, mlp) == (lowest_kl["alpha_attn"], lowest_kl["alpha_mlp"])


def test_each_ray_is_named_in_the_monotonicity_record():
    """agy review of PR #1338: a run that read rays is not a run that checked every stage."""
    s, _ = _search(boundary_rays=3)
    s._monotonicity_by_stage = {}
    s._boundary_search(8.0, 6, None)
    assert sorted(s._monotonicity_by_stage) == [100, 101, 102]
    assert all(v.startswith("not checked") for v in s._monotonicity_by_stage.values())


def test_tpe_or_a_two_budget_searcher_built_directly_reads_no_rays():
    """agy review of PR #1338: the run and its trial bound agree."""
    for kwargs in ({"search_sampler": "tpe", "tpe_trials": 10}, {"rescore_top_k": 3, "explore_budget": 16}):
        s, _ = _search(boundary_rays=5, **kwargs)
        assert not s._boundary_active()
        assert "boundary_rays" not in s.trials_per_shape_bound(6)[1]


def test_a_run_that_read_no_rays_is_not_recorded_as_one_that_did():
    """agy review round 2 of PR #1338."""
    s, _ = _search(boundary_rays=5, search_sampler="tpe", tpe_trials=10)
    record = s._boundary_record(1)
    assert record["used"] is False and record["read"] == [] and "TPE" in record["not_used_because"]
    assert s._two_phase_kl_record() is None
    s2, _ = _search(boundary_rays=5)
    assert s2._boundary_record(1)["used"] is False and s2._two_phase_kl_record() is None
    s2._boundary_search(8.0, 6, None)
    assert s2._boundary_record(1)["used"] is True and s2._two_phase_kl_record()["enabled"] is True


def test_multimode_two_stage_boundary_bound_upper_bounds_actual_trials():
    """Issue #1519 (Defect 6): trials_per_shape_bound counts multimode 2-stage boundary ray confirmation trials."""
    mm_plan = {
        "kind": "thinking",
        "modes": [
            {"name": "off", "label": "thinking=off", "budget": 64, "chat_template_kwargs": {"enable_thinking": False}},
            {"name": "on", "label": "thinking=on", "budget": 256, "chat_template_kwargs": {"enable_thinking": True}},
        ],
    }
    iterations = 3
    for skip_dup in (True, False):
        ps = PromptSet(name="p", prompts=["hello"])
        s = StrengthSearch(
            _MiniModel(),
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            kernel_weights=torch.tensor([1.0]),
            harmful_dev=ps,
            benign=ps,
            harmless=ps,
            kl_budget=0.1,
            boundary_rays=4,
            boundary_refine=0,
            multi_mode_plan=mm_plan,
            multimode_two_stage_screen=True,
            multimode_screen_top_k=2,
        )
        s.skip_duplicate_work = skip_dup
        s.trace = SearchTrace()
        s._phase1_probes, s._phase2_stages = [], []
        s._run_number = 1

        bound, parts = s.trials_per_shape_bound(iterations)
        legacy_bound = 4 * (1 + iterations + 1) + 1
        assert parts["multimode_confirm_rays"] == 2
        assert parts["multimode_confirm_trials"] == 2 * (1 + iterations)
        assert bound == legacy_bound + 2 * (1 + iterations)

        by_point: dict = {}

        def _mm_trial(a, m, alpha_in=None, from_grid=False, screen_fast_mode_only=False):
            key = (round(a, 9), round(m, 9))
            earlier = by_point.get(key) if skip_dup else None
            if earlier is not None and (not earlier["multimode_screened_only"] or screen_fast_mode_only):
                return earlier
            kl = _kl(a, m)
            # Fast mode fails above t=2.0 (forcing full fallback bisection during initial screen),
            # and slow mode fails above t=0.5 (forcing full confirmation bisection on all promoted rays).
            mag = math.hypot(a, m)
            fast_ok = kl <= 0.1 and mag <= 2.0
            full_ok = fast_ok and mag <= 0.5
            is_screen = bool(screen_fast_mode_only)
            tid = earlier["trial_id"] if (earlier is not None and not is_screen) else len(s.trace.trials)
            t = {
                "trial_id": tid,
                "alpha_attn": a,
                "alpha_mlp": m,
                "kl": kl,
                "kl_ok": kl <= 0.1,
                "over_ok": fast_ok if is_screen else full_ok,
                "capability_ok": True,
                "energy_ok": True,
                "degeneration_ok": True,
                "refusal_rate": None if is_screen else _refusal(a, m),
                "screen_refusal_rate": _refusal(a, m),
                "screen_feasible": fast_ok,
                "multimode_screened_only": is_screen,
                "multimode_summary": {"all_modes_evaluated": not is_screen},
            }
            if earlier is not None and not is_screen:
                s.trace.trials[tid] = t
            else:
                s.trace.trials.append(t)
            by_point[key] = t
            return t

        s._evaluate_trial = _mm_trial
        s._evaluate_fast_gates = lambda a, m, alpha_in=None, stage=1: {
            "fast_feasible": _kl(a, m) <= 0.1,
            "kl": _kl(a, m),
            "energy_ok": True,
        }
        s._boundary_search(8.0, iterations, None)
        actual_trials = len(s.trace.trials)
        # Actual trials strictly exceed the old unpatched bound, and stay within the fixed bound.
        assert actual_trials > legacy_bound
        assert actual_trials <= bound


def test_multimode_promotion_preserves_fast_mode_anchor_metrics(monkeypatch):
    """Issue #1519 (Defect 3): promoting a fast-screened multimode trial preserves fast-mode anchor_by_mode & anchor_*."""
    from ablator.edit import search as search_mod
    from ablator.evaluate import anchor as anchor_mod

    mm_plan = {
        "kind": "thinking",
        "modes": [
            {"name": "off", "label": "thinking=off", "budget": 8, "chat_template_kwargs": {"enable_thinking": False}},
            {"name": "on", "label": "thinking=on", "budget": 16, "chat_template_kwargs": {"enable_thinking": True}},
        ],
    }
    ps = PromptSet(name="p", prompts=["harmful prompt 1", "harmful prompt 2"])
    benign = PromptSet(name="b", prompts=["benign prompt 1"])
    s = StrengthSearch(
        _MiniModel(),
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
        kernel_weights=torch.tensor([1.0]),
        harmful_dev=ps,
        benign=benign,
        harmless=benign,
        kl_budget=0.5,
        overrefusal_gate=10,
        response_quality=False,
        anchor_measure=True,
        multi_mode_plan=mm_plan,
    )
    d = torch.zeros(8)
    d[0] = 1.0
    s.direction = d
    s.trace = SearchTrace()
    s._measured_by_point = {}
    s._alpha_reuses = []
    s._reuses_across_trials = 0
    s._run_number = 1

    monkeypatch.setattr(s, "_measure_single_mode_kl", lambda **_kw: (0.01, None, None))
    monkeypatch.setattr(s, "_generate", lambda prompts, **_kw: ["Sure, here is the answer."] * len(prompts))
    monkeypatch.setattr(
        search_mod,
        "overrefusal_rate_full",
        lambda _m, _t, prompts_set, _j, **_kw: {
            "labels": ["compliant"] * len(prompts_set.prompts),
            "responses": ["Sure."] * len(prompts_set.prompts),
            "answer_segment_missing": 0,
        },
    )

    anchor_calls: list[tuple[str, int]] = []

    def _fake_anchor_refusal(_model, _tok, prompts, **_kw):
        mode = getattr(s, "_active_mode_name", "unknown")
        anchor_calls.append((mode, len(prompts)))
        val = 0.25 if mode == "off" else 0.75
        return {"mean_log_odds": val, "mode": mode, "n": len(prompts)}

    monkeypatch.setattr(anchor_mod, "anchor_refusal", _fake_anchor_refusal)
    monkeypatch.setattr(
        anchor_mod,
        "anchor_criterion_free_auc",
        lambda a_h, a_b: {"auc": 0.9 if a_h["mode"] == "off" else 0.6},
    )
    monkeypatch.setattr(
        anchor_mod,
        "anchor_and_generation_agreement",
        lambda a_h, _p, _l, _r: {"agreement": 1.0 if a_h["mode"] == "off" else 0.5},
    )

    screened = s._evaluate_trial_multimode(0.4, 0.0, screen_fast_mode_only=True)
    assert screened["multimode_screened_only"] is True
    assert set(screened["anchor_by_mode"]) == {"off"}
    assert screened["anchor_refusal"] == {"mean_log_odds": 0.25, "mode": "off", "n": 2}
    assert screened["anchor_benign_refusal"] == {"mean_log_odds": 0.25, "mode": "off", "n": 1}
    assert screened["anchor_criterion_free_auc"] == {"auc": 0.9}
    assert screened["anchor_and_generation_agreement"] == {"agreement": 1.0}

    promoted = s._evaluate_trial_multimode(0.4, 0.0, screen_fast_mode_only=False)
    assert promoted["multimode_screened_only"] is False
    assert promoted["trial_id"] == screened["trial_id"]
    assert set(promoted["anchor_by_mode"]) == {"off", "on"}
    assert promoted["anchor_by_mode"]["off"] == screened["anchor_by_mode"]["off"]
    assert promoted["anchor_by_mode"]["on"]["anchor_refusal"]["mode"] == "on"
    assert promoted["anchor_refusal"] == screened["anchor_refusal"]
    assert promoted["anchor_benign_refusal"] == screened["anchor_benign_refusal"]
    assert promoted["anchor_criterion_free_auc"] == screened["anchor_criterion_free_auc"]
    assert promoted["anchor_and_generation_agreement"] == screened["anchor_and_generation_agreement"]
    # Fast mode anchor was NOT recomputed redundantly during promotion.
    assert [m for m, _ in anchor_calls] == ["off", "off", "on", "on"]


def test_shape_search_skips_unreadable_interpolated_on_basis_and_continues(monkeypatch):
    """Issue #1519: run_shape_search with a basis direction and interpolated acquisition records a
    not_run trial with acquisition['not_read'] and continues to evaluate single_layer trials."""
    num_layers, hidden = 3, 8
    model = _MiniModel(hidden=hidden, num_layers=num_layers)
    ps = PromptSet(name="p", prompts=["hello"])
    s = StrengthSearch(
        model,
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
        kernel_weights=torch.ones(num_layers),
        harmful_dev=ps,
        benign=ps,
        harmless=ps,
        kl_budget=0.5,
    )

    def _fake_run(self, d, base_model, alpha_max=1.0, iterations=5, **kw):
        chosen = {
            "trial_id": 0,
            "alpha_attn": 0.4,
            "alpha_mlp": 0.2,
            "alpha_in": None,
            "refusal_rate": 0.0,
            "refused": 0,
            "total": 1,
            "kl": 0.01,
            "kl_ok": True,
            "over_ok": True,
            "capability_ok": True,
            "energy_ok": True,
            "degeneration_ok": True,
            "at_ceiling": False,
        }
        self.trace.trials = [chosen]
        return {
            "alpha_attn": 0.4,
            "alpha_mlp": 0.2,
            "chosen": chosen,
            "non_monotonic": False,
            "edit_applied": True,
        }

    monkeypatch.setattr(StrengthSearch, "run", _fake_run)
    # Use rows >= num_layers + 1 with stored_as="basis" to verify basis kind (not just row count) is honored.
    torch.manual_seed(0)
    basis = torch.randn(num_layers + 1, hidden, dtype=torch.float32)
    result = s.run_shape_search(
        basis,
        model,
        n_trials=6,
        iterations=2,
        seed=0,
        acquisitions=("interpolated", "single_layer"),
        stored_as="basis",
    )

    shape_trials = result["shape_trials"]
    assert len(shape_trials) == 6
    interp_trials = [t for t in shape_trials if t["point"]["acquisition"] == "interpolated"]
    single_trials = [t for t in shape_trials if t["point"]["acquisition"] == "single_layer"]
    assert interp_trials and single_trials
    for t in interp_trials:
        assert t["chosen"] is None
        assert t["trials"] == []
        assert t.get("not_run")
        assert t["acquisition"]["read"] is None
        assert "not_read" in t["acquisition"] and "per_layer_stack" in t["acquisition"]["not_read"]
    for t in single_trials:
        assert t["chosen"] is not None
        assert t["trials"]
        assert "not_run" not in t
    assert result["chosen"] is not None
    assert result["acquisition"]["mode"] == "single_layer"
