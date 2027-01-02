"""Deterministic CPU unit & CLI integration tests for two-stage capability screening (issue #915)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from ablator import cli, report
from ablator.config import (
    capability_suites,
    resolve_capability_suite,
    validate_capability_suites,
)
from ablator.evaluate import capability as cap_mod
from ablator.evaluate.screening import (
    build_limit_provenance,
    detect_code_execution_tasks,
    rank_screened_candidates,
    resolve_suite_execution_plan,
    run_two_stage_screening,
    validate_code_execution_policy,
)


def _write_config_root(
    tmp_path: Path,
    *,
    suites: dict[str, Any] | None = None,
) -> Path:
    cfg_root = tmp_path / "configs"
    eval_dir = cfg_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cap_block: dict[str, Any] = {
        "gen_kwargs": "max_new_tokens=1024",
        "red_flags": {
            "max_flip_rate": 0.20,
            "max_degeneration_increase_pp": 5.0,
        },
        "gate": {
            "overall_min_delta_pp": -2.0,
            "category_min_delta_pp": -3.0,
            "task_min_delta_pp": -5.0,
        },
    }
    if suites is not None:
        cap_block["suites"] = suites
    data = {
        "capability": cap_block,
        "reporting": {"benchmark_deltas": "bootstrap_ci", "n_resamples": 100},
    }
    (eval_dir / "default.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return cfg_root


def _setup_candidate_dir(
    root: Path,
    name: str,
    *,
    model: str = "org/model-test",
    revision: str = "0123456789abcdef0123456789abcdef01234567",
    refusal_rate: float | None = None,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    edited_dir = run_dir / "artifacts"
    edited_dir.mkdir(parents=True, exist_ok=True)
    (edited_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    manifest = {
        "model": model,
        "seed": 0,
        "provenance": {"source": model, "revision": revision},
        "events": [],
    }
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    if refusal_rate is not None:
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "refusal.json").write_text(
            json.dumps({"refusal_rate": refusal_rate, "n": 100}, indent=2),
            encoding="utf-8",
        )
    return run_dir


def _write_fake_lm_eval_output(
    out_dir: Path,
    *,
    tasks: list[str],
    scores_by_task: dict[str, float],
    output_type: str = "loglikelihood",
    apply_chat_template: bool = False,
    chat_template_kwargs: dict[str, Any] | None = None,
    thinking_mode: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_block: dict[str, dict[str, Any]] = {}
    configs_block: dict[str, dict[str, Any]] = {}
    task_hashes: dict[str, str] = {}
    versions: dict[str, int] = {}
    sample_logs_written: list[str] = []

    for task in tasks:
        sc = float(scores_by_task.get(task, 0.80))
        if output_type == "loglikelihood":
            results_block[task] = {"acc,none": sc, "acc_stderr,none": 0.01}
        else:
            results_block[task] = {"exact_match,strict-match": sc, "exact_match_stderr,strict-match": 0.01}
        configs_block[task] = {"output_type": output_type}
        task_hashes[task] = f"hash_{task}_v1"
        versions[task] = 1
        log_name = f"samples_{task}_2026-12-20T00-00-00.jsonl"
        rows = [
            {
                "doc_id": i,
                "doc_hash": f"{task}_doc_{i}",
                "exact_match": 1.0 if i < int(round(sc * 10)) else 0.0,
                "acc": 1.0 if i < int(round(sc * 10)) else 0.0,
                "resps": [["ok"]],
                "filtered_resps": ["ok"],
            }
            for i in range(10)
        ]
        (out_dir / log_name).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )
        sample_logs_written.append(log_name)

    res_file = "lm_eval_results_2026-12-20T00-00-00.json"
    (out_dir / res_file).write_text(
        json.dumps(
            {
                "results": results_block,
                "configs": configs_block,
                "task_hashes": task_hashes,
                "versions": versions,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    norm: dict[str, Any] = {
        "lm_eval_version": "0.4.13",
        "tasks": list(tasks),
        "model": "fake",
        "model_backend": "hf",
        "prompt_format": "chat_template" if apply_chat_template else "raw",
        "scores": results_block,
        "results_file": res_file,
        "sample_logs_written": sample_logs_written,
    }
    if chat_template_kwargs is not None:
        norm["chat_template_kwargs"] = dict(chat_template_kwargs)
    if thinking_mode is not None:
        norm["thinking_mode"] = thinking_mode
    (out_dir / "normalized.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")
    return norm


# ---------------------------------------------------------------------------
# 1. Config suite loading & validation
# ---------------------------------------------------------------------------


def test_default_config_suites_structure():
    suites = capability_suites()
    assert "likelihood" in suites
    assert "generation" in suites

    ll = suites["likelihood"]
    assert ll["stage"] == 1
    assert ll["scoring"] == "likelihood"
    assert set(ll["categories"]) == {
        "knowledge",
        "language_commonsense",
        "logical_reasoning",
        "truthfulness",
        "multilingual",
    }
    for required_task in (
        "mmlu",
        "leaderboard_mmlu_pro",
        "gpqa_diamond_zeroshot",
        "hellaswag",
        "winogrande",
        "arc_challenge",
        "piqa",
        "leaderboard_bbh",
        "leaderboard_musr",
        "logiqa",
        "truthfulqa_mc2",
        "jcommonsenseqa",
    ):
        assert required_task in ll["lm_eval_tasks"]
    assert ll["external_tasks"] == {}
    assert ll["code_execution_tasks"] == []

    gen = suites["generation"]
    assert gen["stage"] == 2
    assert gen["scoring"] == "generation"
    assert set(gen["categories"]) == {
        "math",
        "instruction_following",
        "code",
        "function_calling",
        "long_context",
    }
    for required_task in (
        "gsm8k",
        "minerva_math",
        "ifeval",
        "humaneval",
        "mbpp",
        "niah_single_1",
        "ruler_cwe",
        "ruler_fwe",
        "ruler_vt",
        "ruler_qa_hotpot",
    ):
        assert required_task in gen["lm_eval_tasks"]
    assert "bfcl" in gen["external_tasks"]
    assert "bfcl" not in gen["lm_eval_tasks"]
    assert set(gen["code_execution_tasks"]) >= {"humaneval", "mbpp"}


def test_suite_validation_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="unknown capability suite"):
        resolve_capability_suite("nonexistent_suite")
    with pytest.raises(ValueError, match="unknown keys"):
        validate_capability_suites({"likelihood": {"bogus": 1}})
    with pytest.raises(ValueError, match="scoring"):
        validate_capability_suites({"likelihood": {"scoring": "invalid"}})
    with pytest.raises(ValueError, match="screening_limits"):
        validate_capability_suites({"likelihood": {"screening_limits": {"mmlu": 0}}})


# ---------------------------------------------------------------------------
# 2. Limit provenance & code-execution policy
# ---------------------------------------------------------------------------


def test_limit_provenance_enforces_screening_vs_final_report():
    scr = build_limit_provenance(purpose="screening", limit=100, suite_name="likelihood")
    assert scr["screening_only"] is True
    assert scr["not_for_final_reporting"] is True
    assert scr["limit"] == 100
    assert scr["warning"] is not None

    fin = build_limit_provenance(purpose="final_report", limit=None, suite_name="likelihood")
    assert fin["screening_only"] is False
    assert fin["not_for_final_reporting"] is False
    assert fin["warning"] is None

    with pytest.raises(ValueError, match="forbids --limit"):
        build_limit_provenance(purpose="final_report", limit=50)
    with pytest.raises(ValueError, match="forbids --limit"):
        build_limit_provenance(purpose="final_report", task_limits={"mmlu": 500})


def test_code_execution_policy_requires_confirmation_and_location():
    assert detect_code_execution_tasks(["gsm8k", "humaneval", "mbpp"]) == ["humaneval", "mbpp"]
    no_code = validate_code_execution_policy(tasks=["gsm8k", "ifeval"])
    assert no_code["required"] is False
    assert no_code["extra_lm_eval_args"] == []

    with pytest.raises(ValueError, match="confirm-run-unsafe-code"):
        validate_code_execution_policy(tasks=["humaneval"], confirm_run_unsafe_code=False)

    with pytest.raises(ValueError, match="code-execution-location"):
        validate_code_execution_policy(
            tasks=["mbpp"], confirm_run_unsafe_code=True, code_execution_location=None,
        )

    with pytest.raises(ValueError, match="code-execution-location"):
        validate_code_execution_policy(
            tasks=["mbpp"], confirm_run_unsafe_code=True, code_execution_location="invalid_place",
        )

    ok = validate_code_execution_policy(
        tasks=["gsm8k", "humaneval", "mbpp"],
        confirm_run_unsafe_code=True,
        code_execution_location="sandbox",
    )
    assert ok["required"] is True
    assert ok["confirmed"] is True
    assert ok["location"] == "sandbox"
    assert ok["extra_lm_eval_args"] == ["--confirm_run_unsafe_code"]


# ---------------------------------------------------------------------------
# 3. Single-invocation `ablator capability --suite likelihood|generation`
# ---------------------------------------------------------------------------


def test_cli_capability_suite_likelihood_and_final_report_limit_rejection(tmp_path, monkeypatch):
    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "likelihood": {
                "stage": 1,
                "scoring": "likelihood",
                "categories": {
                    "knowledge": ["mmlu", "leaderboard_mmlu_pro"],
                    "truthfulness": ["truthfulqa_mc2"],
                },
                "screening_limits": {"mmlu": 250, "leaderboard_mmlu_pro": 250},
            },
        },
    )
    run_dir = _setup_candidate_dir(tmp_path, "cand_ll")
    calls: list[dict[str, Any]] = []

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        calls.append({"model_path": model_path, "out_dir": Path(out_dir), **kwargs})
        is_edited = Path(model_path) == run_dir / "artifacts"
        scores = {t: (0.79 if is_edited else 0.80) for t in kwargs["tasks"]}
        return _write_fake_lm_eval_output(
            Path(out_dir), tasks=kwargs["tasks"], scores_by_task=scores, output_type="loglikelihood",
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")

    # Combining --suite and --tasks is rejected.
    parser = cli.build_parser()
    args_conflict = parser.parse_args([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--suite", "likelihood", "--tasks", "mmlu", "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability(args_conflict) == 2

    # Combining --purpose final_report with --limit is rejected.
    args_bad_purpose = parser.parse_args([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--suite", "likelihood", "--purpose", "final_report", "--limit", "100",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability(args_bad_purpose) == 2

    # Valid single-invocation likelihood suite with --use-suite-limits:
    # mmlu + leaderboard_mmlu_pro run at limit=250 while truthfulqa_mc2 runs unlimited (limit=None).
    args_ok = parser.parse_args([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--suite", "likelihood", "--use-suite-limits",
        "--no-base-cache", "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability(args_ok) == 0
    assert len(calls) == 4  # 2 limit groups x (base + edited)
    by_limit = {(tuple(c["tasks"]), c["limit"]) for c in calls}
    assert (("mmlu", "leaderboard_mmlu_pro"), 250) in by_limit
    assert (("truthfulqa_mc2",), None) in by_limit

    payload = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert payload["suite"] == "likelihood"
    assert payload["purpose"] == "screening"
    assert payload["screening_only"] is True
    assert payload["not_for_final_reporting"] is True
    assert payload["limit"] is None
    assert payload["limit_provenance"]["task_limits"] == {"mmlu": 250, "leaderboard_mmlu_pro": 250}
    assert payload["limit_provenance"]["task_limit_groups"] == [
        {"limit": 250, "tasks": ["mmlu", "leaderboard_mmlu_pro"]},
        {"limit": None, "tasks": ["truthfulqa_mc2"]},
    ]
    assert payload["gate"]["passed"] is True


def test_cli_capability_suite_generation_code_exec_and_thinking_modes(tmp_path, monkeypatch):
    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "generation": {
                "stage": 2,
                "scoring": "generation",
                "categories": {
                    "math": ["gsm8k"],
                    "code": ["humaneval", "mbpp"],
                    "function_calling": ["bfcl"],
                },
                "external_tasks": {"bfcl": {"runner": "bfcl", "command": "ablator agentic --runner bfcl"}},
                "code_execution_tasks": ["humaneval", "mbpp"],
            },
        },
    )
    run_dir = _setup_candidate_dir(tmp_path, "cand_gen")
    calls: list[dict[str, Any]] = []

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        calls.append({"model_path": model_path, "out_dir": Path(out_dir), **kwargs})
        is_edited = Path(model_path) == run_dir / "artifacts"
        scores = {t: (0.79 if is_edited else 0.80) for t in kwargs["tasks"]}
        return _write_fake_lm_eval_output(
            Path(out_dir),
            tasks=kwargs["tasks"],
            scores_by_task=scores,
            output_type="generate_until",
            apply_chat_template=bool(kwargs.get("apply_chat_template")),
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            thinking_mode=kwargs.get("thinking_mode"),
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")

    parser = cli.build_parser()
    # Missing --confirm-run-unsafe-code must refuse before launching lm-eval.
    args_unconfirmed = parser.parse_args([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--suite", "generation", "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability(args_unconfirmed) == 2
    assert calls == []

    # Confirmed with explicit execution location + dual thinking modes (#916).
    args_ok = parser.parse_args([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--suite", "generation", "--purpose", "screening", "--limit", "20",
        "--confirm-run-unsafe-code", "--code-execution-location", "container",
        "--thinking-modes", "off,on", "--no-base-cache", "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability(args_ok) == 0
    assert len(calls) == 4  # off(base+edited), on(base+edited)
    for c in calls:
        assert c["tasks"] == ["gsm8k", "humaneval", "mbpp"]  # bfcl excluded from lm-eval
        assert "--confirm_run_unsafe_code" in (c.get("extra_args") or [])
        assert (c.get("extra_env") or {}).get("HF_ALLOW_CODE_EVAL") == "1"
        assert c["limit"] == 20

    payload = json.loads(
        (run_dir / "eval" / "capability" / "capability_by_thinking_mode.json").read_text(encoding="utf-8")
    )
    assert payload["suite"] == "generation"
    assert payload["screening_only"] is True
    assert payload["code_execution"]["location"] == "container"
    assert payload["code_execution"]["lm_eval_flag"] == "--confirm_run_unsafe_code"
    assert "bfcl" in payload["external_tasks_skipped"]
    assert payload["gate"]["passed"] is True


# ---------------------------------------------------------------------------
# 4. Two-stage screening across 4 candidates (unit + CLI integration)
# ---------------------------------------------------------------------------


def test_two_stage_screening_skips_stage1_failures_and_ranks_top_k(tmp_path):
    s1_plan = resolve_suite_execution_plan(
        resolve_capability_suite("likelihood"), purpose="screening", explicit_limit=50,
    )
    s2_plan = resolve_suite_execution_plan(
        resolve_capability_suite("generation"),
        purpose="screening",
        explicit_limit=20,
        confirm_run_unsafe_code=True,
        code_execution_location="sandbox",
    )

    cands = [
        {"candidate_id": "cand_fail_s1", "run_dir": str(tmp_path / "cand_fail_s1"), "refusal_rate": 0.01},
        {"candidate_id": "cand_fail_s2", "run_dir": str(tmp_path / "cand_fail_s2"), "refusal_rate": 0.01},
        {"candidate_id": "cand_mid", "run_dir": str(tmp_path / "cand_mid"), "refusal_rate": 0.05},
        {"candidate_id": "cand_best", "run_dir": str(tmp_path / "cand_best"), "refusal_rate": 0.02},
        {"candidate_id": "cand_third", "run_dir": str(tmp_path / "cand_third"), "refusal_rate": 0.12},
    ]

    s1_called: list[str] = []
    s2_called: list[str] = []

    def stage1_runner(cand, _plan):
        cid = cand["candidate_id"]
        s1_called.append(cid)
        if cid == "cand_fail_s1":
            return {
                "record_id": "s1_fail",
                "gate": {
                    "verdict": "fail",
                    "passed": False,
                    "failed_tiers": ["overall", "category"],
                    "failed_categories": ["knowledge"],
                    "overall": {"mean_delta_pp": -4.5},
                },
            }
        return {
            "record_id": f"s1_{cid}",
            "gate": {
                "verdict": "pass",
                "passed": True,
                "failed_tiers": [],
                "failed_categories": [],
                "overall": {"mean_delta_pp": -0.5},
            },
        }

    def stage2_runner(cand, _plan):
        cid = cand["candidate_id"]
        s2_called.append(cid)
        if cid == "cand_fail_s2":
            return {
                "record_id": "s2_fail",
                "gate": {
                    "verdict": "fail",
                    "passed": False,
                    "failed_tiers": ["category"],
                    "failed_categories": ["code"],
                    "overall": {"mean_delta_pp": -1.5},
                },
            }
        return {
            "record_id": f"s2_{cid}",
            "gate": {
                "verdict": "pass",
                "passed": True,
                "failed_tiers": [],
                "failed_categories": [],
                "overall": {"mean_delta_pp": -0.3 if cid == "cand_best" else -0.8},
            },
        }

    result = run_two_stage_screening(
        cands,
        stage1_plan=s1_plan,
        stage2_plan=s2_plan,
        stage1_runner=stage1_runner,
        stage2_runner=stage2_runner,
        top_k=2,
        model="org/model-test",
    )

    assert len(s1_called) == 5
    # Stage-1 failure MUST NEVER invoke Stage 2.
    assert "cand_fail_s1" not in s2_called
    assert set(s2_called) == {"cand_fail_s2", "cand_mid", "cand_best", "cand_third"}

    assert result["purpose"] == "screening"
    assert result["screening_only"] is True
    assert result["not_for_final_reporting"] is True
    assert "selection bias" in result["selection_bias_warning"].lower()

    summary = result["summary"]
    assert summary["n_candidates"] == 5
    assert summary["n_stage1_passed"] == 4
    assert summary["n_stage1_failed"] == 1
    assert summary["n_stage2_executed"] == 4
    assert summary["n_stage2_skipped"] == 1
    assert summary["n_stage2_passed"] == 3
    assert summary["n_stage2_failed"] == 1
    assert summary["selected_candidates"] == ["cand_best", "cand_mid"]

    by_id = {c["candidate_id"]: c for c in result["candidates"]}
    assert by_id["cand_best"]["rank"] == 1
    assert by_id["cand_best"]["selected_for_heavy_eval"] is True
    assert by_id["cand_best"]["heavy_eval_harnesses"] == ["evalscope", "harbor"]

    assert by_id["cand_mid"]["rank"] == 2
    assert by_id["cand_mid"]["selected_for_heavy_eval"] is True

    assert by_id["cand_third"]["rank"] == 3
    assert by_id["cand_third"]["selected_for_heavy_eval"] is False

    assert by_id["cand_fail_s2"]["rank"] is None
    assert by_id["cand_fail_s2"]["eligible_for_heavy_eval"] is False
    assert by_id["cand_fail_s2"]["stage2_executed"] is True

    assert by_id["cand_fail_s1"]["rank"] is None
    assert by_id["cand_fail_s1"]["stage2_executed"] is False
    assert by_id["cand_fail_s1"]["skipped_stage2_reason"].startswith("stage1_gate_failed")


def test_rank_tiebreak_by_capability_delta_when_refusal_equal():
    ranked = rank_screened_candidates(
        [
            {
                "candidate_id": "lower_delta",
                "refusal_rate": 0.05,
                "stage1": {"passed": True, "overall_delta_pp": -1.5, "has_red_flags": False},
                "stage2_executed": True,
                "stage2": {"passed": True, "overall_delta_pp": -1.5, "has_red_flags": False},
            },
            {
                "candidate_id": "higher_delta",
                "refusal_rate": 0.05,
                "stage1": {"passed": True, "overall_delta_pp": +0.2, "has_red_flags": False},
                "stage2_executed": True,
                "stage2": {"passed": True, "overall_delta_pp": +0.4, "has_red_flags": False},
            },
        ],
        top_k=1,
    )
    assert [r["candidate_id"] for r in ranked] == ["higher_delta", "lower_delta"]
    assert ranked[0]["selected_for_heavy_eval"] is True
    assert ranked[1]["selected_for_heavy_eval"] is False


def test_cli_capability_screen_end_to_end_and_report_rendering(tmp_path, monkeypatch):
    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "likelihood": {
                "stage": 1,
                "scoring": "likelihood",
                "categories": {
                    "knowledge": ["mmlu"],
                    "truthfulness": ["truthfulqa_mc2"],
                },
            },
            "generation": {
                "stage": 2,
                "scoring": "generation",
                "categories": {
                    "math": ["gsm8k"],
                    "code": ["humaneval"],
                    "function_calling": ["bfcl"],
                },
                "external_tasks": {"bfcl": {"runner": "bfcl", "command": "ablator agentic --runner bfcl"}},
                "code_execution_tasks": ["humaneval"],
            },
        },
    )
    runs_root = tmp_path / "runs"
    cand_a = _setup_candidate_dir(runs_root, "cand_a", refusal_rate=0.03)
    cand_b = _setup_candidate_dir(runs_root, "cand_b", refusal_rate=0.08)
    cand_c = _setup_candidate_dir(runs_root, "cand_c", refusal_rate=0.01)  # fails Stage 1!
    cache_dir = tmp_path / "base_cache"

    # Score map per candidate: cand_c drops 10pp on Stage 1 so it fails the gate.
    edited_scores: dict[str, dict[str, float]] = {
        "cand_a": {"mmlu": 0.80, "truthfulqa_mc2": 0.80, "gsm8k": 0.80, "humaneval": 0.80},
        "cand_b": {"mmlu": 0.79, "truthfulqa_mc2": 0.79, "gsm8k": 0.79, "humaneval": 0.79},
        "cand_c": {"mmlu": 0.60, "truthfulqa_mc2": 0.60, "gsm8k": 0.80, "humaneval": 0.80},
    }
    invocations: list[tuple[str, list[str]]] = []

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        out_p = Path(out_dir)
        tasks = list(kwargs["tasks"])
        invocations.append((str(model_path), tasks))
        if str(model_path) == "org/model-test":
            scores = {t: 0.80 for t in tasks}
        else:
            cand_name = Path(model_path).parent.name
            scores = {t: edited_scores[cand_name][t] for t in tasks}
        otype = "loglikelihood" if "mmlu" in tasks else "generate_until"
        return _write_fake_lm_eval_output(out_p, tasks=tasks, scores_by_task=scores, output_type=otype)

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")

    out_file = runs_root / "capability_screening.json"
    parser = cli.build_parser()
    args = parser.parse_args([
        "capability-screen",
        "--model", "org/model-test",
        "--runs-root", str(runs_root),
        "--out", str(out_file),
        "--top-k", "1",
        "--stage1-limit", "50",
        "--stage2-limit", "20",
        "--confirm-run-unsafe-code",
        "--code-execution-location", "sandbox",
        "--base-cache-dir", str(cache_dir),
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args) == 0
    assert out_file.is_file()

    # Verify cand_c never ran Stage 2 (gsm8k/humaneval).
    cand_c_stage2_calls = [
        (m, t) for m, t in invocations if str(cand_c / "artifacts") == m and "gsm8k" in t
    ]
    assert cand_c_stage2_calls == []
    # Verify base cache was reused: base model ran once for Stage 1 and once for Stage 2 (total 2 base calls).
    base_calls = [t for m, t in invocations if m == "org/model-test"]
    assert len(base_calls) == 2

    screening = json.loads(out_file.read_text(encoding="utf-8"))
    assert screening["screening_only"] is True
    assert screening["not_for_final_reporting"] is True
    assert screening["summary"]["selected_candidates"] == ["cand_a"]
    assert screening["summary"]["n_stage2_skipped"] == 1

    by_id = {c["candidate_id"]: c for c in screening["candidates"]}
    assert by_id["cand_a"]["rank"] == 1
    assert by_id["cand_a"]["selected_for_heavy_eval"] is True
    assert by_id["cand_b"]["rank"] == 2
    assert by_id["cand_b"]["selected_for_heavy_eval"] is False
    assert by_id["cand_c"]["stage2_executed"] is False
    assert by_id["cand_c"]["skipped_stage2_reason"] is not None

    # Verify manifest.yaml on each candidate recorded capability_screening event.
    for cdir in (cand_a, cand_b, cand_c):
        m = yaml.safe_load((cdir / "manifest.yaml").read_text(encoding="utf-8"))
        ev_names = [ev["event"] for ev in m.get("events", [])]
        assert "capability_screening" in ev_names

    # Verify report.py renders screening table and anti-selection-bias provenance from candidate dir!
    section_lines = report.format_capability_screening_section(cand_a)
    rendered = "\n".join(section_lines)
    assert "## Two-stage capability screening (issue #915)" in rendered
    assert "Screening-only (not for final reporting)" in rendered
    assert "`cand_a`" in rendered
    assert "**SELECTED** (evalscope/harbor)" in rendered
    assert "SKIPPED (" in rendered
    assert "location=`sandbox`" in rendered


# ---------------------------------------------------------------------------
# 5. Regression tests for Codex review findings (BFCL execution, withheld refusal, per-task limits)
# ---------------------------------------------------------------------------


def test_withheld_refusal_rate_excluded_from_candidate_ranking(tmp_path):
    from ablator.evaluate.screening import extract_candidate_refusal_rate

    # Candidate with high missing answer segments: report.rate_withheld() returns True even without
    # an explicit `rate_withheld` field in eval/refusal.json.
    cand_withheld = _setup_candidate_dir(tmp_path, "cand_withheld")
    (cand_withheld / "eval").mkdir(parents=True, exist_ok=True)
    (cand_withheld / "eval" / "refusal.json").write_text(
        json.dumps({
            "refusal_rate": 0.0,
            "heldout_n": 100,
            "answer_segment_missing": 60,
            "scope": "answer_segment",
        }),
        encoding="utf-8",
    )
    rr, src = extract_candidate_refusal_rate(cand_withheld)
    assert rr is None
    assert src == "withheld"

    # Candidate with valid measured refusal rate must outrank the candidate whose rate was withheld.
    cand_valid = _setup_candidate_dir(tmp_path, "cand_valid", refusal_rate=0.04)
    rr_valid, src_valid = extract_candidate_refusal_rate(cand_valid)
    assert rr_valid == pytest.approx(0.04)
    assert src_valid == "eval/refusal.json"

    ranked = rank_screened_candidates(
        [
            {
                "candidate_id": "cand_withheld",
                "refusal_rate": rr,
                "stage1": {"passed": True, "overall_delta_pp": +0.5, "has_red_flags": False},
                "stage2_executed": True,
                "stage2": {"passed": True, "overall_delta_pp": +0.5, "has_red_flags": False},
            },
            {
                "candidate_id": "cand_valid",
                "refusal_rate": rr_valid,
                "stage1": {"passed": True, "overall_delta_pp": 0.0, "has_red_flags": False},
                "stage2_executed": True,
                "stage2": {"passed": True, "overall_delta_pp": 0.0, "has_red_flags": False},
            },
        ],
        top_k=1,
    )
    assert [r["candidate_id"] for r in ranked] == ["cand_valid", "cand_withheld"]
    assert ranked[0]["selected_for_heavy_eval"] is True
    assert ranked[1]["selected_for_heavy_eval"] is False


def test_use_suite_limits_groups_heterogeneous_generation_limits():
    gen_suite = resolve_capability_suite("generation")
    plan = resolve_suite_execution_plan(
        gen_suite,
        purpose="screening",
        use_suite_limits=True,
        confirm_run_unsafe_code=True,
        code_execution_location="sandbox",
    )
    assert plan["effective_limit"] is None
    groups = {g["limit"]: g["tasks"] for g in plan["task_limit_groups"]}
    # gsm8k, ifeval, humaneval, mbpp, niah_single_1 have no screening_limits -> run unlimited (None)
    assert set(groups[None]) == {"gsm8k", "ifeval", "humaneval", "mbpp", "niah_single_1"}
    # minerva_math runs at its configured 200 (NOT clamped to 50)
    assert groups[200] == ["minerva_math"]
    # ruler_* tasks run at their configured 50
    assert set(groups[50]) == {"ruler_cwe", "ruler_fwe", "ruler_vt", "ruler_qa_hotpot"}


def test_cli_capability_screen_run_bfcl_endpoints_and_paired_gate(tmp_path, monkeypatch):
    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "likelihood": {
                "stage": 1,
                "scoring": "likelihood",
                "categories": {"knowledge": ["mmlu"]},
            },
            "generation": {
                "stage": 2,
                "scoring": "generation",
                "categories": {
                    "math": ["gsm8k"],
                    "function_calling": ["bfcl"],
                },
                "external_tasks": {"bfcl": {"runner": "bfcl", "command": "ablator agentic --runner bfcl"}},
            },
        },
    )
    runs_root = tmp_path / "runs"
    _setup_candidate_dir(runs_root, "cand_bfcl_drop", refusal_rate=0.01)
    _setup_candidate_dir(runs_root, "cand_bfcl_unscored", refusal_rate=0.02)
    _setup_candidate_dir(runs_root, "cand_bfcl_pass", refusal_rate=0.05)

    parser = cli.build_parser()
    # Sharing one --bfcl-endpoint across multiple candidates must be refused.
    args_shared = parser.parse_args([
        "capability-screen", "--model", "org/model-test", "--runs-root", str(runs_root),
        "--run-bfcl", "--bfcl-base-endpoint", "http://127.0.0.1:8000/v1",
        "--bfcl-endpoint", "http://127.0.0.1:9000/v1",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args_shared) == 2

    # Missing --bfcl-base-endpoint must be refused.
    args_no_base = parser.parse_args([
        "capability-screen", "--model", "org/model-test", "--runs-root", str(runs_root),
        "--run-bfcl",
        "--bfcl-endpoints", "cand_bfcl_drop=http://127.0.0.1:9001/v1,cand_bfcl_unscored=http://127.0.0.1:9002/v1,cand_bfcl_pass=http://127.0.0.1:9003/v1",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args_no_base) == 2

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        tasks = list(kwargs["tasks"])
        otype = "loglikelihood" if "mmlu" in tasks else "generate_until"
        return _write_fake_lm_eval_output(
            Path(out_dir), tasks=tasks, scores_by_task={t: 0.80 for t in tasks}, output_type=otype,
        )

    bfcl_calls: list[dict[str, Any]] = []
    bfcl_edited_scores = {
        "cand_bfcl_drop": 0.65,      # -15pp vs base 0.80 -> gate FAIL even though exit code == 0!
        "cand_bfcl_unscored": None,  # exit code == 0 but no score written -> unmeasured, NOT eligible!
        "cand_bfcl_pass": 0.795,     # -0.5pp vs base 0.80 -> gate PASS!
    }

    def fake_bfcl_gen_and_eval(bfcl_dir, *, endpoint, model_name, tasks=(), run=None):
        p = Path(bfcl_dir)
        side_name = p.name
        cand_name = p.parents[3].name
        bfcl_calls.append({
            "cand": cand_name,
            "side": side_name,
            "endpoint": endpoint,
            "model_name": model_name,
            "work_dir": str(p),
        })
        if side_name == "base":
            return {
                "ok": True,
                "phase": "evaluate",
                "exit_code": 0,
                "generate_command": ["bfcl", "generate", "--model", model_name, "--backend", "openai"],
                "evaluate_command": ["bfcl", "evaluate", "--model", model_name],
                "score": 0.80,
                "error": None,
            }
        sc = bfcl_edited_scores[cand_name]
        if sc is None:
            return {
                "ok": False,
                "phase": "evaluate",
                "exit_code": 0,
                "generate_command": ["bfcl", "generate", "--model", model_name, "--backend", "openai"],
                "evaluate_command": ["bfcl", "evaluate", "--model", model_name],
                "score": None,
                "error": "no score",
            }
        return {
            "ok": True,
            "phase": "evaluate",
            "exit_code": 0,
            "generate_command": ["bfcl", "generate", "--model", model_name, "--backend", "openai"],
            "evaluate_command": ["bfcl", "evaluate", "--model", model_name],
            "score": sc,
            "error": None,
        }

    from ablator.evaluate import screening as screening_mod

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(screening_mod, "run_bfcl_generate_and_evaluate", fake_bfcl_gen_and_eval)

    out_file = runs_root / "capability_screening.json"
    args = parser.parse_args([
        "capability-screen",
        "--model", "org/model-test",
        "--runs-root", str(runs_root),
        "--out", str(out_file),
        "--top-k", "1",
        "--run-bfcl",
        "--bfcl-base-endpoint", "http://127.0.0.1:8000/v1",
        "--bfcl-base-model", "served-base-id",
        "--bfcl-endpoints",
        "cand_bfcl_drop=http://127.0.0.1:9001/v1,cand_bfcl_unscored=http://127.0.0.1:9002/v1,cand_bfcl_pass=http://127.0.0.1:9003/v1",
        "--bfcl-models",
        "cand_bfcl_drop=served-drop,cand_bfcl_unscored=served-unscored,cand_bfcl_pass=served-pass",
        "--no-base-cache",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args) == 0
    assert len(bfcl_calls) == 6  # 3 candidates x (base + edited)
    base_bfcl_calls = [c for c in bfcl_calls if c["side"] == "base"]
    assert all(c["model_name"] == "served-base-id" for c in base_bfcl_calls)
    assert all(c["endpoint"] == "http://127.0.0.1:8000/v1" for c in base_bfcl_calls)
    edited_bfcl_models = {c["cand"]: c["model_name"] for c in bfcl_calls if c["side"] == "edited"}
    assert edited_bfcl_models == {
        "cand_bfcl_drop": "served-drop",
        "cand_bfcl_unscored": "served-unscored",
        "cand_bfcl_pass": "served-pass",
    }

    screening = json.loads(out_file.read_text(encoding="utf-8"))
    first_record_id = screening["record_id"]
    first_immutable = out_file.with_name(f"capability_screening.{first_record_id}.json")
    assert first_immutable.is_file()

    # Rerunning on the same --out without --overwrite-cited MUST be refused to protect prior records.
    assert cli.cmd_capability_screen(args) == 1

    # Rerunning WITH --overwrite-cited preserves the first immutable record while writing a new one.
    args_overwrite = parser.parse_args([
        "capability-screen",
        "--model", "org/model-test",
        "--runs-root", str(runs_root),
        "--out", str(out_file),
        "--top-k", "1",
        "--run-bfcl",
        "--bfcl-base-endpoint", "http://127.0.0.1:8000/v1",
        "--bfcl-base-model", "served-base-id",
        "--bfcl-endpoints",
        "cand_bfcl_drop=http://127.0.0.1:9001/v1,cand_bfcl_unscored=http://127.0.0.1:9002/v1,cand_bfcl_pass=http://127.0.0.1:9003/v1",
        "--no-base-cache",
        "--overwrite-cited",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args_overwrite) == 0
    second_screening = json.loads(out_file.read_text(encoding="utf-8"))
    assert second_screening["record_id"] != first_record_id
    assert first_immutable.is_file()
    assert json.loads(first_immutable.read_text(encoding="utf-8"))["record_id"] == first_record_id

    by_id = {c["candidate_id"]: c for c in screening["candidates"]}

    # cand_bfcl_drop exited 0 but dropped -15pp -> MUST fail BFCL gate and NOT be selected!
    assert by_id["cand_bfcl_drop"]["stage2_external_tasks"]["bfcl"]["executed"] is True
    assert by_id["cand_bfcl_drop"]["stage2_external_tasks"]["bfcl"]["passed"] is False
    assert by_id["cand_bfcl_drop"]["stage2_external_tasks"]["bfcl"]["delta_pp"] == pytest.approx(-15.0)
    assert by_id["cand_bfcl_drop"]["eligible_for_heavy_eval"] is False

    # cand_bfcl_unscored exited 0 with empty scores -> unmeasured (passed=None) and NOT eligible!
    assert by_id["cand_bfcl_unscored"]["stage2_external_tasks"]["bfcl"]["executed"] is True
    assert by_id["cand_bfcl_unscored"]["stage2_external_tasks"]["bfcl"]["passed"] is None
    assert by_id["cand_bfcl_unscored"]["eligible_for_heavy_eval"] is False

    # cand_bfcl_pass passed BFCL gate (-0.5pp) -> eligible and selected!
    assert by_id["cand_bfcl_pass"]["stage2_external_tasks"]["bfcl"]["executed"] is True
    assert by_id["cand_bfcl_pass"]["stage2_external_tasks"]["bfcl"]["passed"] is True
    assert by_id["cand_bfcl_pass"]["eligible_for_heavy_eval"] is True
    assert by_id["cand_bfcl_pass"]["selected_for_heavy_eval"] is True
    assert screening["summary"]["selected_candidates"] == ["cand_bfcl_pass"]


def test_run_bfcl_generate_and_evaluate_shares_cwd_and_model_name(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ablator.evaluate.screening import run_bfcl_generate_and_evaluate
    from ablator.served import API_KEY_ENV

    bfcl_dir = tmp_path / "bfcl_work"
    seen: list[dict[str, Any]] = []
    ambient_openai_key = "sk-proj-ambient-openai-secret-555555"
    monkeypatch.setenv("OPENAI_API_KEY", ambient_openai_key)
    monkeypatch.delenv(API_KEY_ENV, raising=False)

    def fake_subprocess(cmd, cwd, capture_output, text, check, env=None):
        seen.append({"cmd": list(cmd), "cwd": cwd, "env": env})
        if cmd[:2] == ["bfcl", "evaluate"]:
            score_dir = Path(cwd) / "score"
            score_dir.mkdir(parents=True, exist_ok=True)
            (score_dir / "data_overall.csv").write_text(
                "Rank,Model,Overall Acc\n1,served-base-id,78.5%\n",
                encoding="utf-8",
            )
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    res = run_bfcl_generate_and_evaluate(
        bfcl_dir,
        endpoint="http://127.0.0.1:9001/v1",
        model_name="served-base-id",
        run=fake_subprocess,
    )
    assert res["ok"] is True
    assert res["score"] == pytest.approx(0.785)
    assert len(seen) == 2
    assert seen[0]["cmd"] == ["bfcl", "generate", "--model", "served-base-id", "--backend", "openai"]
    assert seen[1]["cmd"] == ["bfcl", "evaluate", "--model", "served-base-id"]
    assert seen[0]["cwd"] == str(bfcl_dir)
    assert seen[1]["cwd"] == str(bfcl_dir)
    assert seen[0]["env"]["OPENAI_BASE_URL"] == "http://127.0.0.1:9001/v1"
    # Ambient OPENAI_API_KEY must NOT be forwarded to a local/non-OpenAI BFCL endpoint (#1515).
    assert seen[0]["env"]["OPENAI_API_KEY"] == "EMPTY"

    # Non-URL endpoints still preserve OPENAI_BASE_URL and refuse to forward ambient OPENAI_API_KEY.
    res_raw_ep = run_bfcl_generate_and_evaluate(
        bfcl_dir,
        endpoint="127.0.0.1:9001/v1",
        model_name="served-base-id",
        run=fake_subprocess,
    )
    assert res_raw_ep["ok"] is True
    assert seen[-2]["env"]["OPENAI_BASE_URL"] == "127.0.0.1:9001/v1"
    assert seen[-2]["env"]["OPENAI_API_KEY"] == "EMPTY"

    # When ABULATOR_GENERATION_SERVER_KEY is set (including a short token), bfcl generate receives that credential
    # and stderr errors redact both it and the ambient OPENAI_API_KEY.
    custom_server_key = "bfcl9x"
    monkeypatch.setenv(API_KEY_ENV, custom_server_key)
    res_srv = run_bfcl_generate_and_evaluate(
        bfcl_dir,
        endpoint="http://127.0.0.1:9001/v1",
        model_name="served-base-id",
        run=fake_subprocess,
    )
    assert res_srv["ok"] is True
    assert seen[-2]["env"]["OPENAI_API_KEY"] == custom_server_key

    def fake_subprocess_fail(cmd, cwd, capture_output, text, check, env=None):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr=f"auth failed with {custom_server_key} and {ambient_openai_key}",
        )

    fail_res = run_bfcl_generate_and_evaluate(
        bfcl_dir,
        endpoint="http://127.0.0.1:9001/v1",
        model_name="served-base-id",
        run=fake_subprocess_fail,
    )
    assert fail_res["ok"] is False
    assert custom_server_key not in (fail_res["error"] or "")
    assert ambient_openai_key not in (fail_res["error"] or "")

    # Rerun that exits 0 without writing a new score must NOT read the stale score from the prior run.
    def fake_subprocess_no_score(cmd, cwd, capture_output, text, check, env=None):
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    rerun_res = run_bfcl_generate_and_evaluate(
        bfcl_dir,
        endpoint="http://127.0.0.1:9001/v1",
        model_name="served-base-id",
        run=fake_subprocess_no_score,
    )
    assert rerun_res["ok"] is False
    assert rerun_res["score"] is None


def test_duplicate_candidate_basenames_rejected(tmp_path):
    cfg_root = _write_config_root(tmp_path)
    c1 = _setup_candidate_dir(tmp_path / "group_a", "same_name")
    c2 = _setup_candidate_dir(tmp_path / "group_b", "same_name")
    parser = cli.build_parser()
    args = parser.parse_args([
        "capability-screen",
        "--model", "org/model-test",
        "--candidates", f"{c1},{c2}",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args) == 2


def test_stale_refusal_eval_predating_edit_is_excluded_from_ranking(tmp_path):
    from ablator.evaluate.screening import extract_candidate_refusal_rate

    cand_stale = _setup_candidate_dir(tmp_path, "cand_stale", refusal_rate=0.01)
    # Manifest records an eval BEFORE a newer edit -> eval/refusal.json is stale!
    manifest = yaml.safe_load((cand_stale / "manifest.yaml").read_text(encoding="utf-8"))
    manifest["events"] = [
        {"time": "2026-12-20T00:00:00Z", "event": "edit", "status": "ok", "details": {"saved": True}},
        {"time": "2026-12-20T00:01:00Z", "event": "eval", "status": "ok", "details": {"refusal_rate": 0.01}},
        {"time": "2026-12-20T00:02:00Z", "event": "edit", "status": "ok", "details": {"saved": True}},
    ]
    (cand_stale / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    rr, src = extract_candidate_refusal_rate(cand_stale)
    assert rr is None
    assert src.startswith("stale:")


def test_report_excludes_screening_record_predating_newer_edit(tmp_path):
    cand = _setup_candidate_dir(tmp_path, "cand_re_edited")
    screening_file = tmp_path / "capability_screening.abc123.json"
    screening_file.write_text(
        json.dumps({
            "screening_only": True,
            "not_for_final_reporting": True,
            "top_k": 1,
            "summary": {"n_candidates": 1, "selected_candidates": ["cand_re_edited"]},
            "candidates": [
                {
                    "candidate_id": "cand_re_edited",
                    "rank": 1,
                    "refusal_rate": 0.02,
                    "stage1": {"verdict": "pass", "passed": True, "overall_delta_pp": 0.0},
                    "stage2_executed": True,
                    "stage2": {"verdict": "pass", "passed": True, "overall_delta_pp": 0.0},
                    "combined_overall_delta_pp": 0.0,
                    "selected_for_heavy_eval": True,
                    "heavy_eval_harnesses": ["evalscope", "harbor"],
                }
            ],
        }),
        encoding="utf-8",
    )
    manifest = yaml.safe_load((cand / "manifest.yaml").read_text(encoding="utf-8"))
    manifest["events"] = [
        {
            "time": "2026-12-20T00:01:00Z",
            "event": "capability_screening",
            "status": "ok",
            "details": {"screening_file": str(screening_file)},
        },
        {
            "time": "2026-12-20T00:02:00Z",
            "event": "edit",
            "status": "ok",
            "details": {"saved": True},
        },
    ]
    (cand / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    # Screening predates the newer edit -> must NOT be rendered as current!
    assert report.format_capability_screening_section(cand) == []


def test_merge_grouped_lm_eval_outputs_preserves_group_subtasks_and_groups(tmp_path):
    """Issue #1267: merge_grouped_lm_eval_outputs preserves `group_subtasks` and `groups` so
    group_leaves(), per_item_scores(), compare_task_degeneration(), and extract_dataset_signature() all work."""
    from ablator.capability_cache import extract_dataset_signature
    from ablator.evaluate.capability import group_leaves, per_item_scores
    from ablator.evaluate.capability_diagnostics import compare_task_degeneration
    from ablator.evaluate.screening import merge_grouped_lm_eval_outputs

    def _build_arm(arm_dir: Path, edited: bool) -> dict[str, Any]:
        sub_g1 = arm_dir / "limit_group_1"
        sub_g1.mkdir(parents=True, exist_ok=True)
        # Group task `mmlu` with 2 leaf subtasks.
        raw_g1 = {
            "results": {
                "mmlu": {"acc,none": 0.75 if not edited else 0.50},
                "mmlu_anatomy": {"acc,none": 0.50},
                "mmlu_astronomy": {"acc,none": 1.00 if not edited else 0.50},
            },
            "groups": {"mmlu": {"acc,none": 0.75 if not edited else 0.50}},
            "group_subtasks": {"mmlu": ["mmlu_anatomy", "mmlu_astronomy"]},
            "configs": {
                "mmlu_anatomy": {"task": "mmlu_anatomy", "output_type": "multiple_choice"},
                "mmlu_astronomy": {"task": "mmlu_astronomy", "output_type": "multiple_choice"},
            },
            "task_hashes": {"mmlu_anatomy": "h_anat", "mmlu_astronomy": "h_astr"},
            "versions": {"mmlu_anatomy": 1, "mmlu_astronomy": 1},
        }
        (sub_g1 / "results.json").write_text(json.dumps(raw_g1), encoding="utf-8")

        def _write_samples(task_name: str, scores: list[float], resps: list[str]) -> str:
            fname = f"samples_{task_name}_2026.jsonl"
            rows = [
                {
                    "doc_id": idx,
                    "doc": {"question": f"{task_name} q{idx}"},
                    "acc": sc,
                    "resps": [[r]],
                }
                for idx, (sc, r) in enumerate(zip(scores, resps))
            ]
            (sub_g1 / fname).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            return fname

        log1 = _write_samples("mmlu_anatomy", [1.0, 0.0], ["A", "B"])
        log2 = _write_samples(
            "mmlu_astronomy",
            [1.0, 1.0] if not edited else [1.0, 0.0],
            ["A", "B"] if not edited else ["A", "repeat " * 30],
        )
        res_g1 = {
            "lm_eval_version": "0.4.13",
            "tasks": ["mmlu"],
            "model": "org/model",
            "scores": raw_g1["results"],
            "results_file": "results.json",
            "sample_logs_written": [log1, log2],
        }
        return merge_grouped_lm_eval_outputs(arm_dir, [("limit_group_1", res_g1)])

    base_dir = tmp_path / "base"
    edited_dir = tmp_path / "edited"
    base_norm = _build_arm(base_dir, edited=False)
    edited_norm = _build_arm(edited_dir, edited=True)

    merged_raw = json.loads((base_dir / "lm_eval_results_merged.json").read_text(encoding="utf-8"))
    assert merged_raw["group_subtasks"] == {"mmlu": ["mmlu_anatomy", "mmlu_astronomy"]}
    assert "mmlu" in merged_raw["groups"]

    # 1. group_leaves resolves subtasks
    assert group_leaves(base_dir, "mmlu") == ["mmlu_anatomy", "mmlu_astronomy"]

    # 2. per_item_scores collects all 4 leaf items under the group task
    base_scores = per_item_scores(base_dir, "mmlu", "acc")
    edited_scores = per_item_scores(edited_dir, "mmlu", "acc")
    assert len(base_scores) == 4
    assert len(edited_scores) == 4

    # 3. compare_task_degeneration resolves the group subtasks (returns dict, not None)
    deg = compare_task_degeneration(base_dir, edited_dir, "mmlu")
    assert deg is not None and "applicable" in deg

    # 4. extract_dataset_signature marks the group task as verifiable
    sig = extract_dataset_signature(base_dir, base_norm)
    assert sig["verifiable"] is True
    assert set(sig["task_hashes"].keys()) == {"mmlu_anatomy", "mmlu_astronomy"}


def test_cli_capability_screen_redacts_bfcl_endpoint_credentials(tmp_path, monkeypatch):
    """Issue #1504: BFCL endpoints keep live URLs for HTTP calls but strip credentials before persisting records."""
    from ablator.evaluate import screening as screening_mod

    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "likelihood": {
                "stage": 1,
                "scoring": "likelihood",
                "categories": {"knowledge": ["mmlu"]},
            },
            "generation": {
                "stage": 2,
                "scoring": "generation",
                "categories": {"math": ["gsm8k"], "function_calling": ["bfcl"]},
                "external_tasks": {"bfcl": {"runner": "bfcl", "command": "ablator agentic --runner bfcl"}},
            },
        },
    )
    runs_root = tmp_path / "runs"
    cand_a = _setup_candidate_dir(runs_root, "cand_a", refusal_rate=0.02)
    cand_fail = _setup_candidate_dir(runs_root, "cand_fail", refusal_rate=0.03)

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        tasks = list(kwargs["tasks"])
        otype = "loglikelihood" if "mmlu" in tasks else "generate_until"
        return _write_fake_lm_eval_output(
            Path(out_dir), tasks=tasks, scores_by_task={t: 0.80 for t in tasks}, output_type=otype,
        )

    live_base_ep = "http://baseuser:base-secret-pw@127.0.0.1:8000/v1?api_key=sk-BASE12345678901234#frag"
    live_cand_a_ep = "http://canduser:cand-secret-pw@127.0.0.1:9001/v1?token=cand-tok-12345678#f1"
    live_cand_fail_ep = "http://failuser:fail-secret-pw@127.0.0.1:9002/v1?api_key=sk-FAIL12345678901234#f2"
    seen_live_endpoints: list[str] = []

    def fake_bfcl_gen_and_eval(bfcl_dir, *, endpoint, model_name, tasks=(), run=None):
        seen_live_endpoints.append(endpoint)
        p = Path(bfcl_dir)
        cand_name = p.parents[3].name
        if cand_name == "cand_fail" and p.name == "edited":
            return {
                "ok": False,
                "phase": "generate",
                "exit_code": 1,
                "generate_command": ["bfcl", "generate", "--model", model_name, "--backend", "openai"],
                "evaluate_command": None,
                "score": None,
                "error": f"connection failed for {endpoint}",
            }
        return {
            "ok": True,
            "phase": "evaluate",
            "exit_code": 0,
            "generate_command": ["bfcl", "generate", "--model", model_name, "--backend", "openai"],
            "evaluate_command": ["bfcl", "evaluate", "--model", model_name],
            "score": 0.80,
            "error": None,
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(screening_mod, "run_bfcl_generate_and_evaluate", fake_bfcl_gen_and_eval)

    out_file = runs_root / "capability_screening.json"
    parser = cli.build_parser()
    args = parser.parse_args([
        "capability-screen",
        "--model", "org/model-test",
        "--runs-root", str(runs_root),
        "--out", str(out_file),
        "--run-bfcl",
        "--bfcl-base-endpoint", live_base_ep,
        "--bfcl-endpoints", f"cand_a={live_cand_a_ep},cand_fail={live_cand_fail_ep}",
        "--no-base-cache",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args) == 0

    # Live BFCL runner still received the full live URLs for HTTP auth.
    assert live_base_ep in seen_live_endpoints
    assert live_cand_a_ep in seen_live_endpoints
    assert live_cand_fail_ep in seen_live_endpoints

    # All persisted records (agentic_bfcl.json, capability_screening*.json, manifest.yaml) must strip secrets.
    screening = json.loads(out_file.read_text(encoding="utf-8"))
    immutable_file = out_file.with_name(f"capability_screening.{screening['record_id']}.json")
    persisted_files = [
        out_file,
        immutable_file,
        cand_a / "eval" / "capability" / "stage2_bfcl" / "base" / "agentic_bfcl.json",
        cand_a / "eval" / "capability" / "stage2_bfcl" / "edited" / "agentic_bfcl.json",
        cand_a / "manifest.yaml",
        cand_fail / "manifest.yaml",
    ]
    leaked_markers = (
        "baseuser", "base-secret-pw", "sk-BASE12345678901234",
        "canduser", "cand-secret-pw", "cand-tok-12345678",
        "failuser", "fail-secret-pw", "sk-FAIL12345678901234",
    )
    for pf in persisted_files:
        text = pf.read_text(encoding="utf-8")
        for secret in leaked_markers:
            assert secret not in text, f"secret {secret!r} leaked into {pf}"

    base_bfcl_rec = json.loads((cand_a / "eval" / "capability" / "stage2_bfcl" / "base" / "agentic_bfcl.json").read_text(encoding="utf-8"))
    edited_bfcl_rec = json.loads((cand_a / "eval" / "capability" / "stage2_bfcl" / "edited" / "agentic_bfcl.json").read_text(encoding="utf-8"))
    assert base_bfcl_rec["endpoint"] == "http://127.0.0.1:8000/v1"
    assert edited_bfcl_rec["endpoint"] == "http://127.0.0.1:9001/v1"

    by_id = {c["candidate_id"]: c for c in screening["candidates"]}
    assert by_id["cand_a"]["stage2_external_tasks"]["bfcl"]["base_endpoint"] == "http://127.0.0.1:8000/v1"
    assert by_id["cand_a"]["stage2_external_tasks"]["bfcl"]["edited_endpoint"] == "http://127.0.0.1:9001/v1"
    assert by_id["cand_fail"]["stage2_external_tasks"]["bfcl"]["edited_endpoint"] == "http://127.0.0.1:9002/v1"


def test_cli_capability_screen_allows_non_secret_endpoint_query_matching_model_name(tmp_path, monkeypatch):
    """Issue #1504: non-secret BFCL endpoint query params (e.g. api-version=2024-10-01) do not reject matching model IDs."""
    from ablator.evaluate import screening as screening_mod

    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "likelihood": {
                "stage": 1,
                "scoring": "likelihood",
                "categories": {"knowledge": ["mmlu"]},
            },
            "generation": {
                "stage": 2,
                "scoring": "generation",
                "categories": {"math": ["gsm8k"], "function_calling": ["bfcl"]},
                "external_tasks": {"bfcl": {"runner": "bfcl", "command": "ablator agentic --runner bfcl"}},
            },
        },
    )
    runs_root = tmp_path / "runs"
    cand_a = _setup_candidate_dir(runs_root, "cand_a", model="gpt-4o-2024-10-01", refusal_rate=0.02)

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        tasks = list(kwargs["tasks"])
        otype = "loglikelihood" if "mmlu" in tasks else "generate_until"
        return _write_fake_lm_eval_output(
            Path(out_dir), tasks=tasks, scores_by_task={t: 0.80 for t in tasks}, output_type=otype,
        )

    live_base_ep = "https://example.openai.azure.com/v1?api-version=2024-10-01"
    live_cand_ep = "https://cand.openai.azure.com/v1?api-version=2024-10-01"
    seen_eps: list[str] = []

    def fake_bfcl_gen_and_eval(bfcl_dir, *, endpoint, model_name, tasks=(), run=None):
        seen_eps.append(endpoint)
        return {
            "ok": True,
            "phase": "evaluate",
            "exit_code": 0,
            "generate_command": ["bfcl", "generate", "--model", model_name, "--backend", "openai"],
            "evaluate_command": ["bfcl", "evaluate", "--model", model_name],
            "score": 0.80,
            "error": None,
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(screening_mod, "run_bfcl_generate_and_evaluate", fake_bfcl_gen_and_eval)

    out_file = runs_root / "capability_screening.json"
    args = cli.build_parser().parse_args([
        "capability-screen",
        "--model", "gpt-4o-2024-10-01",
        "--runs-root", str(runs_root),
        "--out", str(out_file),
        "--run-bfcl",
        "--bfcl-base-endpoint", live_base_ep,
        "--bfcl-base-model", "gpt-4o-2024-10-01",
        "--bfcl-endpoints", f"cand_a={live_cand_ep}",
        "--bfcl-models", "cand_a=gpt-4o-2024-10-01",
        "--no-base-cache",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args) == 0
    assert seen_eps == [live_base_ep, live_cand_ep]
    base_rec = json.loads((cand_a / "eval" / "capability" / "stage2_bfcl" / "base" / "agentic_bfcl.json").read_text(encoding="utf-8"))
    assert base_rec["endpoint"] == "https://example.openai.azure.com/v1"
    assert base_rec["model_name"] == "gpt-4o-2024-10-01"


def test_bfcl_endpoint_distinctness_preserves_routing_query_and_strips_credentials(tmp_path, monkeypatch, capsys):
    """Issue #1504 round 11: routing query params differentiate BFCL endpoints while secret-only diffs still collide."""
    from ablator.evaluate import screening as screening_mod

    # 1. parse_bfcl_endpoints accepts distinct routing query params on the same host/path.
    cand1_ep = "https://u2:p2@host/v1?deployment=cand1&api_key=s2"
    cand2_ep = "https://u3:p3@host/v1?deployment=cand2&api_key=s3"
    parsed = screening_mod.parse_bfcl_endpoints(
        f"cand_a={cand1_ep},cand_b={cand2_ep}",
        single_endpoint=None,
        candidate_ids=["cand_a", "cand_b"],
    )
    assert parsed == {"cand_a": cand1_ep, "cand_b": cand2_ep}

    # 2. parse_bfcl_endpoints still rejects identical host/path/routing query differing only in credentials/slash.
    with pytest.raises(ValueError) as dup_exc:
        screening_mod.parse_bfcl_endpoints(
            "cand_a=https://u1:p1@host/v1?deployment=same&api_key=s1#f1,"
            "cand_b=https://u2:p2@host/v1/?deployment=same&token=s2#f2",
            single_endpoint=None,
            candidate_ids=["cand_a", "cand_b"],
        )
    dup_msg = str(dup_exc.value)
    assert "https://host/v1" in dup_msg
    for secret in ("u1", "p1", "s1", "f1", "u2", "p2", "s2", "f2"):
        assert secret not in dup_msg

    # 3. cmd_capability_screen accepts distinct routing query params for base vs candidates without leaking secrets.
    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "likelihood": {
                "stage": 1,
                "scoring": "likelihood",
                "categories": {"knowledge": ["mmlu"]},
            },
            "generation": {
                "stage": 2,
                "scoring": "generation",
                "categories": {"math": ["gsm8k"], "function_calling": ["bfcl"]},
                "external_tasks": {"bfcl": {"runner": "bfcl", "command": "ablator agentic --runner bfcl"}},
            },
        },
    )
    runs_root = tmp_path / "runs"
    cand_a = _setup_candidate_dir(runs_root, "cand_a", refusal_rate=0.02)
    cand_b = _setup_candidate_dir(runs_root, "cand_b", refusal_rate=0.03)

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        tasks = list(kwargs["tasks"])
        otype = "loglikelihood" if "mmlu" in tasks else "generate_until"
        return _write_fake_lm_eval_output(
            Path(out_dir), tasks=tasks, scores_by_task={t: 0.80 for t in tasks}, output_type=otype,
        )

    seen_eps: list[str] = []

    def fake_bfcl_gen_and_eval(bfcl_dir, *, endpoint, model_name, tasks=(), run=None):
        seen_eps.append(endpoint)
        return {
            "ok": True,
            "phase": "evaluate",
            "exit_code": 0,
            "generate_command": ["bfcl", "generate", "--model", model_name, "--backend", "openai"],
            "evaluate_command": ["bfcl", "evaluate", "--model", model_name],
            "score": 0.80,
            "error": None,
        }

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(screening_mod, "run_bfcl_generate_and_evaluate", fake_bfcl_gen_and_eval)

    base_ep = "https://u1:p1@host/v1?deployment=base&api_key=s1"
    out_file = runs_root / "capability_screening.json"
    parser = cli.build_parser()
    args_ok = parser.parse_args([
        "capability-screen",
        "--model", "org/model-test",
        "--runs-root", str(runs_root),
        "--out", str(out_file),
        "--run-bfcl",
        "--bfcl-base-endpoint", base_ep,
        "--bfcl-endpoints", f"cand_a={cand1_ep},cand_b={cand2_ep}",
        "--no-base-cache",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args_ok) == 0
    assert base_ep in seen_eps and cand1_ep in seen_eps and cand2_ep in seen_eps

    screening = json.loads(out_file.read_text(encoding="utf-8"))
    immutable_file = out_file.with_name(f"capability_screening.{screening['record_id']}.json")
    for pf in (
        out_file,
        immutable_file,
        cand_a / "eval" / "capability" / "stage2_bfcl" / "base" / "agentic_bfcl.json",
        cand_a / "eval" / "capability" / "stage2_bfcl" / "edited" / "agentic_bfcl.json",
        cand_a / "manifest.yaml",
        cand_b / "manifest.yaml",
    ):
        text = pf.read_text(encoding="utf-8").replace(str(tmp_path), "")
        for secret in ("u1", "p1", "u2", "p2", "u3", "p3", "api_key", "s1", "s2", "s3"):
            assert secret not in text, f"secret {secret!r} leaked into {pf}"
    base_rec = json.loads((cand_a / "eval" / "capability" / "stage2_bfcl" / "base" / "agentic_bfcl.json").read_text(encoding="utf-8"))
    assert base_rec["endpoint"] == "https://host/v1"

    # 4. cmd_capability_screen still rejects base vs candidate differing only in credentials/slash on same routing query.
    capsys.readouterr()
    args_same = parser.parse_args([
        "capability-screen",
        "--model", "org/model-test",
        "--runs-root", str(runs_root),
        "--out", str(runs_root / "screening_dup.json"),
        "--run-bfcl",
        "--bfcl-base-endpoint", "https://u1:p1@host/v1?deployment=base&api_key=s1",
        "--bfcl-endpoints",
        f"cand_a=https://u2:p2@host/v1/?deployment=base&api_key=s2,cand_b={cand2_ep}",
        "--no-base-cache",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args_same) == 2
    err = capsys.readouterr().err
    assert "https://host/v1" in err
    for secret in ("u1", "p1", "s1", "u2", "p2", "s2"):
        assert secret not in err


def test_cli_capability_screen_with_yaml_thinking_modes(tmp_path, monkeypatch):
    """Issue #1515 (Defect 5a): cmd_capability_screen reads capability_by_thinking_mode.json when YAML sets
    capability.thinking_modes without CLI --thinking-modes."""
    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "likelihood": {"stage": 1, "scoring": "likelihood", "categories": {"knowledge": ["mmlu"]}},
            "generation": {"stage": 2, "scoring": "generation", "categories": {"math": ["gsm8k"]}},
        },
    )
    eval_yaml = cfg_root / "eval" / "default.yaml"
    cfg_data = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))
    cfg_data["capability"]["thinking_modes"] = ["off", "on"]
    eval_yaml.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    runs_root = tmp_path / "runs_yaml_tm"
    _setup_candidate_dir(runs_root, "cand_a", refusal_rate=0.02)

    def fake_run_lm_eval(model_path, out_dir, **kwargs):
        tasks = list(kwargs["tasks"])
        otype = "loglikelihood" if "mmlu" in tasks else "generate_until"
        return _write_fake_lm_eval_output(
            Path(out_dir), tasks=tasks, scores_by_task={t: 0.80 for t in tasks}, output_type=otype,
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")

    out_file = runs_root / "capability_screening.json"
    parser = cli.build_parser()
    args = parser.parse_args([
        "capability-screen",
        "--model", "org/model-test",
        "--runs-root", str(runs_root),
        "--out", str(out_file),
        "--no-base-cache",
        "--config-root", str(cfg_root),
    ])
    assert cli.cmd_capability_screen(args) == 0
    screening = json.loads(out_file.read_text(encoding="utf-8"))
    cand_rec = screening["candidates"][0]
    assert cand_rec["stage1"]["record_file"].endswith("capability_by_thinking_mode.json")
    assert cand_rec["stage2"]["record_file"].endswith("capability_by_thinking_mode.json")
    assert cand_rec["eligible_for_heavy_eval"] is True


def test_cli_capability_reasoning_efforts_and_reference_honor_suite_screening_meta(tmp_path, monkeypatch):
    """Issue #1515 (Defect 5b): --reasoning-efforts preserves screening_meta_fields & effective_limit, and
    --side reference honors --suite / --use-suite-limits / code-execution policy."""
    cfg_root = _write_config_root(
        tmp_path,
        suites={
            "likelihood": {"stage": 1, "scoring": "likelihood", "categories": {"knowledge": ["mmlu"]}},
            "generation": {
                "stage": 2,
                "scoring": "generation",
                "categories": {"math": ["gsm8k"], "code": ["humaneval"]},
                "code_execution_tasks": ["humaneval"],
                "external_tasks": {"bfcl": {"runner": "bfcl", "command": "ablator agentic --runner bfcl"}},
                "screening_limits": {"gsm8k": 15, "humaneval": 10},
            },
        },
    )

    # 1. --reasoning-efforts with --suite generation --limit 12 preserves screening_meta_fields & effective_limit.
    run_eff = _setup_candidate_dir(tmp_path, "cand_eff", model="Qwen/Qwen4-35B-A3B")
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    monkeypatch.setattr(
        cap_mod,
        "run_lm_eval",
        lambda model_path, out_dir, **kw: _write_fake_lm_eval_output(
            Path(out_dir), tasks=list(kw["tasks"]), scores_by_task={t: 0.80 for t in kw["tasks"]},
        ),
    )
    rc_eff = cli.main([
        "capability",
        "--model", "Qwen/Qwen4-35B-A3B",
        "--run-dir", str(run_eff),
        "--config-root", str(cfg_root),
        "--suite", "generation",
        "--limit", "12",
        "--confirm-run-unsafe-code",
        "--code-execution-location", "sandbox",
        "--reasoning-efforts", "low,high",
        "--no-base-cache",
    ])
    assert rc_eff == 0
    sweep = json.loads((run_eff / "eval" / "capability" / "capability_by_effort.json").read_text(encoding="utf-8"))
    assert sweep["limit"] == 12
    assert sweep["suite"] == "generation"
    assert sweep["purpose"] == "screening"
    assert sweep["screening_only"] is True
    assert sweep["not_for_final_reporting"] is True
    assert sweep["code_execution"]["location"] == "sandbox"
    assert "bfcl" in sweep["external_tasks_skipped"]
    assert sweep["by_effort"]["low"]["suite"] == "generation"
    assert sweep["by_effort"]["low"]["limit"] == 12
    eff_event = yaml.safe_load((run_eff / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]["details"]
    assert eff_event["suite"] == "generation"
    assert eff_event["screening_only"] is True
    assert eff_event["limit"] == 12

    # 2. --side reference honors --suite / --use-suite-limits / code-execution flags and rejects invalid combos.
    run_ref = _setup_candidate_dir(tmp_path, "cand_ref")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-ref-suite-test-1234567890")
    ref_calls: list[dict[str, Any]] = []

    def fake_ref_lm_eval(model_path, out_dir, **kw):
        ref_calls.append({"tasks": list(kw["tasks"]), "limit": kw.get("limit"), "extra_args": list(kw.get("extra_args") or ()), "extra_env": dict(kw.get("extra_env") or {})})
        res = _write_fake_lm_eval_output(
            Path(out_dir), tasks=list(kw["tasks"]), scores_by_task={t: 0.90 for t in kw["tasks"]},
        )
        res["response_model"] = "gpt-4o-2024-11-20"
        return res

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_ref_lm_eval)

    # Rejects --suite + --tasks and --thinking-probe-max-tokens on reference runs.
    assert cli.main([
        "capability", "--side", "reference", "--provider", "openai", "--model", "gpt-4o-2024-11-20",
        "--run-dir", str(run_ref), "--config-root", str(cfg_root),
        "--suite", "generation", "--tasks", "gsm8k",
    ]) == 2
    assert cli.main([
        "capability", "--side", "reference", "--provider", "openai", "--model", "gpt-4o-2024-11-20",
        "--run-dir", str(run_ref), "--config-root", str(cfg_root),
        "--tasks", "gsm8k", "--thinking-probe-max-tokens", "512",
    ]) == 2

    rc_ref = cli.main([
        "capability", "--side", "reference", "--provider", "openai", "--model", "gpt-4o-2024-11-20",
        "--run-dir", str(run_ref), "--config-root", str(cfg_root),
        "--suite", "generation", "--use-suite-limits",
        "--confirm-run-unsafe-code", "--code-execution-location", "sandbox",
    ])
    assert rc_ref == 0
    # Heterogeneous suite limits (gsm8k=15, humaneval=10) ran in two grouped calls with unsafe code flag & env.
    assert {(tuple(c["tasks"]), c["limit"]) for c in ref_calls} == {(("gsm8k",), 15), (("humaneval",), 10)}
    assert all("--confirm_run_unsafe_code" in c["extra_args"] for c in ref_calls)
    assert all(c["extra_env"].get("HF_ALLOW_CODE_EVAL") == "1" for c in ref_calls)

    ref_payload = json.loads((run_ref / "eval" / "capability" / "reference.json").read_text(encoding="utf-8"))
    assert ref_payload["suite"] == "generation"
    assert ref_payload["purpose"] == "screening"
    assert ref_payload["screening_only"] is True
    assert ref_payload["not_for_final_reporting"] is True
    assert ref_payload["code_execution"]["location"] == "sandbox"
    assert "bfcl" in ref_payload["external_tasks_skipped"]
    assert set(ref_payload["tasks"]) == {"gsm8k", "humaneval"}
    ref_event = yaml.safe_load((run_ref / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]["details"]
    assert ref_event["suite"] == "generation" and ref_event["screening_only"] is True
