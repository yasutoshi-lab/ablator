"""issue #1333: a stage's bisection stops at the first feasible trial whose KL reached a fraction of the budget, and
that strength is the stage's answer. CPU only, on a one-layer model with the evaluation replaced by a KL curve."""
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


def _search(**kwargs) -> StrengthSearch:
    ps = PromptSet(name="p", prompts=["hello"])
    s = StrengthSearch(_MiniModel(), tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
                       kernel_weights=torch.tensor([1.0]), harmful_dev=ps, benign=ps, harmless=ps, kl_budget=0.1,
                       **kwargs)
    s.trace = SearchTrace()
    s.trace.trials.append({"trial_id": -1, "alpha_attn": 1.0, "alpha_mlp": 0.0, "kl_ok": True, "over_ok": True,
                           "capability_ok": True, "energy_ok": True, "degeneration_ok": True, "refusal_rate": 0.5})
    s._phase2_stages = []
    s._run_number = 1
    return s


def _kl_eval(calls: list[float], slope: float = 0.02):
    """KL grows linearly with alpha; a trial passes while its KL is within the budget 0.1."""
    def _eval(alpha: float) -> dict:
        calls.append(float(alpha))
        kl = slope * alpha
        return {"trial_id": len(calls) - 1, "alpha_attn": alpha, "alpha_mlp": 0.0, "kl": kl, "kl_ok": kl <= 0.1,
                "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
                "refusal_rate": 0.5}
    return _eval


def test_the_stage_stops_at_the_first_trial_that_spent_the_budget():
    # KL = 0.02 * alpha: the budget 0.1 is at alpha 5, and 90% of it at alpha 4.5.
    plain_calls: list[float] = []
    plain = _search()._binary_search_max(_kl_eval(plain_calls), alpha_max=8.0, iterations=6, stage=1)
    s = _search(stop_at_kl_fraction=0.9)
    calls: list[float] = []
    got = s._binary_search_max(_kl_eval(calls), alpha_max=8.0, iterations=6, stage=1)
    # 8 fails, 4 passes (KL 0.08 < 0.09), 6 fails, 5 passes with KL 0.1 >= 0.09: the stage stops there.
    assert calls == [8.0, 4.0, 6.0, 5.0]
    assert got == 5.0 and plain >= got and len(plain_calls) == 7
    (stage,) = s._kl_spent_record(1)["stages"]
    assert stage["stage"] == 1 and stage["alpha"] == 5.0 and stage["midpoints_not_read"] == 3
    assert abs(stage["kl_fraction_of_budget"] - 1.0) < 1e-9


def test_a_floor_that_spent_the_budget_is_the_stages_answer_and_stays_in_the_choice():
    # KL = 0.76 * alpha: the floor 0.125 reads KL 0.095, 95% of the budget.
    s = _search(stop_at_kl_fraction=0.9, bisect_floor_first=True)
    calls: list[float] = []
    got = s._binary_search_max(_kl_eval(calls, slope=0.76), alpha_max=8.0, iterations=6, stage=2)
    assert calls == [8.0, 0.125] and got == 0.125
    (stage,) = s._kl_spent_record(1)["stages"]
    assert stage["path"] == "binary floor" and stage["midpoints_not_read"] == 6


def test_off_by_default_and_no_record():
    s = _search()
    calls: list[float] = []
    s._binary_search_max(_kl_eval(calls), alpha_max=8.0, iterations=6, stage=1)
    assert len(calls) == 7 and s._kl_spent_record(1) is None


def test_the_kl_first_fallback_stops_too():
    s = _search(stop_at_kl_fraction=0.9)
    calls: list[float] = []

    def _fast(alpha):
        return {"fast_feasible": True, "kl": 0.0, "energy_ok": True}

    def _eval(alpha):
        calls.append(float(alpha))
        kl = 0.02 * alpha
        # The verification at the top fails on over-refusal, so the fallback bisects on [0, 8].
        return {"trial_id": len(calls) - 1, "alpha_attn": alpha, "alpha_mlp": 0.0, "kl": kl, "kl_ok": kl <= 0.1,
                "over_ok": alpha < 7.9, "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
                "refusal_rate": 0.5}
    got = s._kl_first_binary_search_max(_eval, _fast, alpha_max=8.0, iterations=6, stage=1)
    assert calls == [8.0, 4.0, 6.0, 5.0] and got == 5.0
    assert s._kl_spent_record(1)["stages"][0]["path"] == "kl_first_fallback"


def test_the_flag_is_read_and_refused_out_of_range_or_with_tpe(tmp_path, capsys):
    from ablator import manifest as manifest_mod

    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "/tmp/r", "--stop-at-kl-fraction", "0.9"])
    assert args.stop_at_kl_fraction == 0.9
    run = tmp_path / "run"
    manifest_mod.write(run, manifest_mod.init_manifest(run, model="m", config="edit"))
    cfg = tmp_path / "configs"
    (cfg / "edit").mkdir(parents=True, exist_ok=True)
    (cfg / "edit" / "default.yaml").write_text("search: {}\n", encoding="utf-8")
    base = ["edit", "--model", "m", "--run-dir", str(run), "--config-root", str(cfg)]
    assert cli.main([*base, "--stop-at-kl-fraction", "1.5"]) == 2
    assert "has to be in (0, 1]" in capsys.readouterr().err
    assert cli.main([*base, "--stop-at-kl-fraction", "0.9", "--search-sampler", "tpe"]) == 2
    assert "only applies to --search-sampler binary" in capsys.readouterr().err


def test_a_two_stage_search_built_directly_bisects_as_usual():
    """PR #1336 review round 1: a short-budget pass does not answer a stage the full budget reads again."""
    s = _search(stop_at_kl_fraction=0.9, rescore_top_k=3, explore_budget=4)
    assert s.two_stage()
    calls: list[float] = []
    s._binary_search_max(_kl_eval(calls), alpha_max=8.0, iterations=6, stage=1)
    assert len(calls) == 7 and s._kl_spent_record(1)["stages"] == []
