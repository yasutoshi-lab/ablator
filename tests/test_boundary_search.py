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
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=1, hidden_size=hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MiniLayer(hidden)])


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
