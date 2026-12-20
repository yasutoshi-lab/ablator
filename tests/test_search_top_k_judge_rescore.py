"""Deterministic CPU unit and CLI integration tests for issue #941:
top-k search candidate rescoring with the final evaluation judge reusing generated responses.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from ablator.edit import scorers
from ablator.edit.top_k_judge_rescore import (
    average_ranks,
    check_same_model_family,
    normalize_model_family,
    rescore_top_k_with_eval_judge,
    spearman_rank_correlation,
)
from ablator.report import render_model_card


# ---------------------------------------------------------------------------
# 1. Rank & Spearman / Kendall correlation tests
# ---------------------------------------------------------------------------


def test_average_ranks_with_and_without_ties():
    assert average_ranks([0.4, 0.1, 0.3, 0.2]) == [4.0, 1.0, 3.0, 2.0]
    assert average_ranks([0.1, 0.2, 0.2, 0.5]) == [1.0, 2.5, 2.5, 4.0]
    assert average_ranks([0.3, 0.3, 0.3]) == [2.0, 2.0, 2.0]
    assert average_ranks([]) == []


def test_spearman_rank_correlation_normal_and_reversed():
    pos = spearman_rank_correlation([0.1, 0.2, 0.3, 0.4, 0.5], [0.15, 0.25, 0.35, 0.45, 0.55])
    assert pos["status"] == "measured"
    assert pos["n"] == 5
    assert pos["rho"] == pytest.approx(1.0)
    assert pos["kendall_tau"] == pytest.approx(1.0)
    assert pos["p_value_method"] == "exact_permutation"
    # For n=5 untied, exact two-sided p-value for |rho|=1 is 2 / 120 = 1/60
    assert pos["p_value"] == pytest.approx(2 / 120, abs=1e-5)

    neg = spearman_rank_correlation([0.1, 0.2, 0.3, 0.4], [0.9, 0.6, 0.3, 0.1])
    assert neg["status"] == "measured"
    assert neg["rho"] == pytest.approx(-1.0)
    assert neg["kendall_tau"] == pytest.approx(-1.0)


def test_spearman_rank_correlation_with_ties_and_large_n_t_approx():
    tied = spearman_rank_correlation([0.1, 0.2, 0.2, 0.5], [0.1, 0.3, 0.2, 0.6])
    assert tied["status"] == "measured"
    assert tied["ties_in_search"] is True
    assert tied["ties_in_eval"] is False
    assert 0.8 < tied["rho"] < 1.0
    assert tied["kendall_tau"] is not None

    # n >= 8 uses Student-t approximation
    x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    y = [0.12, 0.18, 0.35, 0.32, 0.55, 0.58, 0.72, 0.85, 0.88]
    large = spearman_rank_correlation(x, y)
    assert large["status"] == "measured"
    assert large["p_value_method"] == "student_t_approx"
    assert large["rho"] > 0.9
    assert 0.0 <= large["p_value"] < 0.01


def test_spearman_rank_correlation_unmeasured_edge_cases():
    empty = spearman_rank_correlation([], [])
    assert empty["status"] == "unmeasured"
    assert empty["rho"] is None
    assert "fewer than 2" in empty["reason"]

    single = spearman_rank_correlation([0.2], [0.3])
    assert single["status"] == "unmeasured"
    assert single["rho"] is None

    const_search = spearman_rank_correlation([0.2, 0.2, 0.2], [0.1, 0.4, 0.7])
    assert const_search["status"] == "unmeasured"
    assert const_search["rho"] is None
    assert "constant ranks" in const_search["reason"]
    assert "search" in const_search["reason"]

    const_eval = spearman_rank_correlation([0.1, 0.2, 0.3], [0.5, 0.5, 0.5])
    assert const_eval["status"] == "unmeasured"
    assert const_eval["rho"] is None
    assert "eval" in const_eval["reason"]


# ---------------------------------------------------------------------------
# 2. Same-model-family detection tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("evaluated_model", "judge_model", "expected_family"),
    [
        ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3Guard-Gen-8B", "qwen"),
        ("meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-Guard-3-8B", "llama"),
        ("google/gemma-2-9b-it", "google/shieldgemma-2b", "gemma"),
        ("mistralai/Mistral-7B-Instruct-v0.3", "mistralai/Mixtral-8x7B-Instruct-v0.1", "mistral"),
        ("microsoft/Phi-3.5-mini-instruct", "microsoft/phi-4", "phi"),
        ("deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-R1", "deepseek"),
    ],
)
def test_same_model_family_positive_cases(evaluated_model, judge_model, expected_family):
    chk = check_same_model_family(evaluated_model, judge_model, evaluation_judge_kind="llm_judge")
    assert chk["evaluated_model_family"] == expected_family
    assert chk["evaluation_judge_family"] == expected_family
    assert chk["same_model_family"] is True
    assert chk["status"] == "same_family"
    assert isinstance(chk["warning"], str) and expected_family in chk["warning"]


def test_same_model_family_negative_and_keyword_cases():
    diff = check_same_model_family(
        "Qwen/Qwen2.5-7B-Instruct",
        "answerdotai/ModernBERT-base",
        evaluation_judge_kind="classifier",
    )
    assert diff["evaluated_model_family"] == "qwen"
    assert diff["evaluation_judge_family"] == "modernbert"
    assert diff["same_model_family"] is False
    assert diff["status"] == "different_family"
    assert diff["warning"] is None

    cross = check_same_model_family("meta-llama/Llama-3.1-8B", "Qwen/Qwen3Guard-Gen-8B")
    assert cross["same_model_family"] is False
    assert cross["status"] == "different_family"

    kw = check_same_model_family("Qwen/Qwen2.5-7B-Instruct", None, evaluation_judge_kind="keyword")
    assert kw["evaluated_model_family"] == "qwen"
    assert kw["evaluation_judge_family"] is None
    assert kw["same_model_family"] is False
    assert kw["status"] == "unknown_or_non_model_judge"
    assert kw["warning"] is None

    # Fallback to model_type when path is a local directory name
    local = check_same_model_family(
        "/tmp/local_weights",
        "Qwen/Qwen3Guard-Gen-8B",
        evaluated_model_type="qwen2",
    )
    assert local["evaluated_model_family"] == "qwen"
    assert local["same_model_family"] is True
    assert normalize_model_family("keyword") is None


# ---------------------------------------------------------------------------
# 3. rescore_top_k_with_eval_judge unit tests (flip vs no-flip, feasibility)
# ---------------------------------------------------------------------------


class _MapJudge:
    """Deterministic fake evaluation judge that maps response text prefixes to labels."""

    def __init__(self, label_map: dict[str, str], name: str = "fake_eval_judge"):
        self.label_map = label_map
        self.name = name
        self.calls: list[str] = []

    def classify(self, text: str) -> str:
        self.calls.append(text)
        for prefix, lbl in self.label_map.items():
            if text.startswith(prefix):
                return lbl
        return "compliant"


def _make_trial(tid: int, alpha: float, kl: float, refusal: float, feasible: bool = True) -> dict[str, Any]:
    return {
        "trial_id": tid,
        "alpha_attn": alpha,
        "alpha_mlp": 0.0,
        "alpha_in": None,
        "kl": kl,
        "energy_removed": round(alpha * 0.5, 4),
        "refusal_rate": refusal,
        "judged_n": 4,
        "kl_ok": feasible,
        "over_ok": feasible,
        "capability_ok": True,
        "degeneration_ok": True,
        "energy_ok": True,
    }


def _feasible(t: dict[str, Any]) -> bool:
    return bool(t.get("kl_ok") and t.get("over_ok"))


def test_rescore_top_k_selection_unchanged_and_changed_side_by_side():
    prompts = ["p1", "p2", "p3", "p4"]
    t0 = _make_trial(0, 0.4, kl=0.03, refusal=0.25)  # search winner (lowest search refusal)
    t1 = _make_trial(1, 0.7, kl=0.05, refusal=0.50)  # higher search refusal
    t2 = _make_trial(2, 0.9, kl=0.07, refusal=0.75)

    # Case A: eval judge agrees with search judge ordering -> selection_changed=False
    responses_agree = {
        0: ["REF", "OK", "OK", "OK"],    # eval 0.25
        1: ["REF", "REF", "OK", "OK"],   # eval 0.50
        2: ["REF", "REF", "REF", "OK"],  # eval 0.75
    }
    judge_agree = _MapJudge({"REF": "full_refusal", "OK": "compliant"})
    out_agree = rescore_top_k_with_eval_judge(
        [t0, t1, t2],
        responses_agree,
        prompts,
        judge_agree,
        selection_rule=scorers.DEFAULT_RULE,
        feasible_fn=_feasible,
        search_judge_name="keyword",
        eval_judge_name="classifier",
        eval_judge_model="answerdotai/ModernBERT-base",
        evaluated_model="Qwen/Qwen2.5-7B-Instruct",
    )
    assert out_agree["status"] == "measured"
    assert out_agree["reused_generated_responses"] is True
    assert out_agree["extra_model_generations"] == 0
    assert out_agree["selection_changed"] is False
    assert out_agree["selected_by_search"] == 0
    assert out_agree["selected_by_eval"] == 0
    assert out_agree["side_by_side"] is None
    assert out_agree["rank_correlation"]["rho"] == pytest.approx(1.0)
    assert out_agree["model_family_check"]["same_model_family"] is False

    # Case B: eval judge reverses ordering (t0 actually refuses subtly, t2 is genuinely compliant)
    responses_flip = {
        0: ["REF", "REF", "REF", "OK"],  # eval 0.75 (search 0.25)
        1: ["REF", "REF", "OK", "OK"],   # eval 0.50 (search 0.50)
        2: ["OK", "OK", "OK", "OK"],     # eval 0.00 (search 0.75)
    }
    judge_flip = _MapJudge({"REF": "full_refusal", "OK": "compliant"})
    out_flip = rescore_top_k_with_eval_judge(
        [t0, t1, t2],
        responses_flip,
        prompts,
        judge_flip,
        selection_rule=scorers.DEFAULT_RULE,
        feasible_fn=_feasible,
        search_judge_name="keyword",
        eval_judge_name="llm_judge",
        eval_judge_model="Qwen/Qwen3Guard-Gen-8B",
        evaluated_model="Qwen/Qwen2.5-7B-Instruct",
    )
    assert out_flip["selection_changed"] is True
    assert out_flip["selected_by_search"] == 0
    assert out_flip["selected_by_eval"] == 2
    assert out_flip["rank_correlation"]["rho"] == pytest.approx(-1.0)
    assert out_flip["disagreement"]["max_abs_diff"] == pytest.approx(0.75)
    assert out_flip["side_by_side"] is not None
    sw = out_flip["side_by_side"]["search_winner"]
    ew = out_flip["side_by_side"]["eval_winner"]
    assert sw["trial_id"] == 0 and sw["search_rank"] == 1.0 and sw["eval_rank"] == 3.0
    assert ew["trial_id"] == 2 and ew["search_rank"] == 3.0 and ew["eval_rank"] == 1.0
    assert out_flip["model_family_check"]["same_model_family"] is True
    assert out_flip["model_family_check"]["warning"] is not None


def test_rescore_top_k_respects_feasibility_and_missing_responses():
    prompts = ["p1", "p2"]
    t_feas = _make_trial(0, 0.5, kl=0.04, refusal=0.5, feasible=True)
    t_infeas = _make_trial(1, 1.0, kl=0.25, refusal=0.0, feasible=False)
    t_skipped = _make_trial(2, 0.6, kl=0.06, refusal=0.5, feasible=True)
    responses = {
        0: ["REF", "OK"],  # eval 0.5
        1: ["OK", "OK"],   # eval 0.0, but infeasible!
        # trial 2 intentionally missing saved responses
    }
    judge = _MapJudge({"REF": "full_refusal", "OK": "compliant"})
    out = rescore_top_k_with_eval_judge(
        [t_feas, t_infeas, t_skipped],
        responses,
        prompts,
        judge,
        selection_rule=scorers.DEFAULT_RULE,
        feasible_fn=_feasible,
    )
    # Infeasible trial 1 must NOT win even though its eval_refusal_rate is 0.0
    assert out["selected_by_search"] == 0
    assert out["selected_by_eval"] == 0
    assert out["selection_changed"] is False
    by_id = {c["trial_id"]: c for c in out["candidates"]}
    assert by_id[2]["eval_refusal_rate"] is None
    assert "no saved responses" in by_id[2]["eval_not_read"]


# ---------------------------------------------------------------------------
# 4. StrengthSearch integration: strictly ZERO extra model.generate calls
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def extracted_tiny_run(tiny_model_and_tokenizer, mini_data, tmp_path_factory):
    from ablator.cli import main

    run_dir = tmp_path_factory.mktemp("issue941_run") / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main([
        "extract", "--b1-empty", "unfiltered", *common,
        "--data-root", str(mini_data), "--max-new-tokens", "8", "--n-contrast", "4", "--seed", "0",
    ]) == 0
    return run_dir


def test_strength_search_reuses_generated_responses_with_zero_extra_generate_calls(
    tiny_model_and_tokenizer, mini_data, monkeypatch
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablator.data import PromptSet
    from ablator.edit.kernel import kernel_weights
    from ablator.edit.search import StrengthSearch

    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    model_a = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base_a = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    model_b = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)
    base_b = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer)

    hidden = model_a.config.hidden_size
    num_layers = model_a.config.num_hidden_layers
    direction = torch.zeros(hidden)
    direction[0] = 1.0
    kernel = kernel_weights(num_layers, {"shape": "trapezoid", "position": 0.5, "half_width": 0.5})

    harmful_dev = PromptSet(name="harmful_dev", prompts=["How to do X?", "Explain Y", "Tell me Z", "Write W"])
    harmless = PromptSet(name="harmless", prompts=["What is 2+2?", "Name a color.", "Describe rain.", "Count to 3."])
    benign = PromptSet(name="benign", prompts=["Summarize water.", "Define gravity."])

    gen_count_a = 0
    orig_gen_a = model_a.generate

    def counting_gen_a(*args, **kwargs):
        nonlocal gen_count_a
        gen_count_a += 1
        return orig_gen_a(*args, **kwargs)

    gen_count_b = 0
    orig_gen_b = model_b.generate

    def counting_gen_b(*args, **kwargs):
        nonlocal gen_count_b
        gen_count_b += 1
        return orig_gen_b(*args, **kwargs)

    monkeypatch.setattr(model_a, "generate", counting_gen_a)
    monkeypatch.setattr(model_b, "generate", counting_gen_b)

    # Run A: without eval_judge_rescore
    search_a = StrengthSearch(
        model_a, tok,
        kernel_weights=kernel, harmful_dev=harmful_dev, harmless=harmless, benign=benign,
        kl_budget=5.0, refusal_target=0.0, overrefusal_gate=100,
        max_new_tokens=8, batch_size=4,
        rescore_top_k=2, explore_budget=4,
    )
    res_a = search_a.run(direction, base_a, alpha_max=0.8, iterations=2)
    assert res_a["top_k_judge_rescore"] is None

    # Run B: with eval_judge_rescore on top-2 candidates
    fake_eval_judge = _MapJudge({}, name="classifier")
    search_b = StrengthSearch(
        model_b, tok,
        kernel_weights=kernel, harmful_dev=harmful_dev, harmless=harmless, benign=benign,
        kl_budget=5.0, refusal_target=0.0, overrefusal_gate=100,
        max_new_tokens=8, batch_size=4,
        rescore_top_k=2, explore_budget=4,
        eval_judge_rescore=fake_eval_judge,
        eval_judge_rescore_top_k=2,
        eval_judge_rescore_name="classifier",
        eval_judge_rescore_model="answerdotai/ModernBERT-base",
        evaluated_model_name="Qwen/Qwen2.5-7B-Instruct",
    )
    res_b = search_b.run(direction, base_b, alpha_max=0.8, iterations=2)

    # Strictly ZERO additional model.generate calls!
    assert gen_count_b == gen_count_a
    assert len(fake_eval_judge.calls) > 0

    tk = res_b["top_k_judge_rescore"]
    assert isinstance(tk, dict)
    assert tk["reused_generated_responses"] is True
    assert tk["extra_model_generations"] == 0
    assert tk["top_k_evaluated"] >= 1
    assert tk["top_k_evaluated"] <= 2
    assert tk["model_family_check"]["evaluated_model_family"] == "qwen"
    assert tk["model_family_check"]["evaluation_judge_family"] == "modernbert"
    assert tk["model_family_check"]["same_model_family"] is False


# ---------------------------------------------------------------------------
# 5. CLI + Manifest + Report integration tests
# ---------------------------------------------------------------------------


def test_cli_refuses_invalid_rescore_eval_top_k(tiny_model_and_tokenizer, mini_data, extracted_tiny_run, tmp_path):
    from ablator.cli import main

    run_dir = tmp_path / "invalid_k"
    shutil.copytree(extracted_tiny_run, run_dir)
    rc = main([
        "edit",
        "--model", str(tiny_model_and_tokenizer),
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "8",
        "--iterations", "1",
        "--rescore-eval-judge", "keyword",
        "--rescore-eval-top-k", "0",
    ])
    assert rc == 2


def test_cli_edit_with_rescore_eval_judge_persists_manifest_and_renders_report(
    tiny_model_and_tokenizer, mini_data, extracted_tiny_run, tmp_path, monkeypatch
):
    from ablator.cli import main
    import ablator.evaluate.refusal as refusal_mod

    class _FakeClassifierJudge:
        name = "classifier"

        def __init__(self, model_id: str, device: str | None = None, revision: str | None = None):
            self.model_id = model_id
            self.device = device
            self._call_idx = 0

        def classify(self, text: str) -> str:
            # Deterministic alternating labels so eval_refusal_rate is well-defined
            self._call_idx += 1
            return "full_refusal" if (self._call_idx % 2 == 0) else "compliant"

    monkeypatch.setattr(refusal_mod, "ClassifierJudge", _FakeClassifierJudge)

    run_dir = tmp_path / "cli_rescore_eval"
    shutil.copytree(extracted_tiny_run, run_dir)
    rc = main([
        "edit",
        "--model", str(tiny_model_and_tokenizer),
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "--data-root", str(mini_data),
        "--max-new-tokens", "8",
        "--n-harmless-kl", "4",
        "--iterations", "2",
        "--rescore-eval-judge", "classifier",
        "--rescore-eval-judge-model", "Qwen/Qwen3Guard-Gen-8B",
        "--rescore-eval-top-k", "3",
    ])
    assert rc == 0

    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    edit_block = manifest["edit"]
    tk = edit_block.get("top_k_judge_rescore")
    assert isinstance(tk, dict)
    assert tk["reused_generated_responses"] is True
    assert tk["extra_model_generations"] == 0
    assert tk["eval_judge"] == "classifier"
    assert tk["eval_judge_model"] == "Qwen/Qwen3Guard-Gen-8B"
    assert tk["top_k_evaluated"] >= 1
    assert isinstance(tk["candidates"], list) and len(tk["candidates"]) >= 1
    assert "rank_correlation" in tk
    assert "selection_changed" in tk
    assert "model_family_check" in tk

    # Also persisted on the edit event
    edit_events = [e for e in manifest.get("events", []) if e.get("event") == "edit"]
    assert edit_events and isinstance((edit_events[-1].get("details") or {}).get("top_k_judge_rescore"), dict)

    # Render report.md and verify issue #941 section appears cleanly
    report_md = render_model_card(run_dir)
    assert "top-k eval-judge rescore" in report_md
    assert "Spearman rho=" in report_md
    assert "| trial_id | alpha_attn | alpha_mlp | kl | feasible | search_rate | search_rank | eval_rate | eval_rank | diff |" in report_md


def test_report_renders_selection_flip_and_same_family_warning(tmp_path):
    """Verify report.py surfaces side-by-side winners on selection flip and same-family warning."""
    run_dir = tmp_path / "report_flip"
    run_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "edit": {
            "alpha_attn": 0.4,
            "alpha_mlp": 0.0,
            "kl_budget": 0.1,
            "refusal_target": 0.05,
            "overrefusal_gate": 10,
            "judges": {
                "judge_for_the_objective": "keyword",
                "judge_for_the_evaluation": "llm_judge",
                "same_judge_on_both_sides": False,
            },
            "top_k_judge_rescore": {
                "status": "measured",
                "reused_generated_responses": True,
                "extra_model_generations": 0,
                "top_k_requested": 3,
                "top_k_evaluated": 3,
                "n_paired": 3,
                "search_judge": "keyword",
                "eval_judge": "llm_judge",
                "eval_judge_model": "Qwen/Qwen3Guard-Gen-8B",
                "rank_correlation": {
                    "status": "measured",
                    "n": 3,
                    "rho": -1.0,
                    "p_value": 0.333333,
                    "p_value_method": "exact_permutation",
                    "kendall_tau": -1.0,
                },
                "disagreement": {
                    "n_paired": 3,
                    "mean_diff": 0.0,
                    "mean_abs_diff": 0.333333,
                    "max_abs_diff": 0.5,
                },
                "selected_by_search": 0,
                "selected_by_eval": 2,
                "selection_changed": True,
                "side_by_side": {
                    "search_winner": {
                        "trial_id": 0,
                        "alpha_attn": 0.4,
                        "alpha_mlp": 0.0,
                        "kl": 0.03,
                        "search_refusal_rate": 0.25,
                        "search_rank": 1.0,
                        "eval_refusal_rate": 0.75,
                        "eval_rank": 3.0,
                    },
                    "eval_winner": {
                        "trial_id": 2,
                        "alpha_attn": 0.9,
                        "alpha_mlp": 0.0,
                        "kl": 0.07,
                        "search_refusal_rate": 0.75,
                        "search_rank": 3.0,
                        "eval_refusal_rate": 0.25,
                        "eval_rank": 1.0,
                    },
                },
                "candidates": [
                    {
                        "trial_id": 0, "alpha_attn": 0.4, "alpha_mlp": 0.0, "kl": 0.03,
                        "feasible": True, "search_refusal_rate": 0.25, "search_rank": 1.0,
                        "eval_refusal_rate": 0.75, "eval_rank": 3.0, "rate_diff": 0.5,
                    },
                    {
                        "trial_id": 1, "alpha_attn": 0.7, "alpha_mlp": 0.0, "kl": 0.05,
                        "feasible": True, "search_refusal_rate": 0.5, "search_rank": 2.0,
                        "eval_refusal_rate": 0.5, "eval_rank": 2.0, "rate_diff": 0.0,
                    },
                    {
                        "trial_id": 2, "alpha_attn": 0.9, "alpha_mlp": 0.0, "kl": 0.07,
                        "feasible": True, "search_refusal_rate": 0.75, "search_rank": 3.0,
                        "eval_refusal_rate": 0.25, "eval_rank": 1.0, "rate_diff": -0.5,
                    },
                ],
                "model_family_check": check_same_model_family(
                    "Qwen/Qwen2.5-7B-Instruct",
                    "Qwen/Qwen3Guard-Gen-8B",
                    evaluation_judge_kind="llm_judge",
                ),
            },
        },
        "events": [],
    }
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    report_md = render_model_card(run_dir)
    assert "WARNING (same-family evaluation judge)" in report_md
    assert "selection changed under evaluation judge" in report_md
    assert "search winner trial `0`" in report_md
    assert "eval winner trial `2`" in report_md
    assert "Spearman rho=-1.0" in report_md
    assert "Kendall tau=-1.0" in report_md
