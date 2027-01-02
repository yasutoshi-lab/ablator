"""Deterministic CPU unit & CLI integration tests for dual thinking-mode capability evaluation (issue #916)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from ablator import cli, hub_card, manifest as manifest_mod, report
from ablator.config import capability_thinking, validate_capability_thinking
from ablator.evaluate import capability as cap_mod
from ablator.evaluate.capability_diagnostics import (
    classify_response_truncation,
    compare_task_truncation,
    evaluate_task_red_flags,
    has_unclosed_think,
)
from ablator.evaluate.thinking_modes import (
    parse_thinking_modes,
    partition_tasks_by_scoring,
    resolve_mode_budget,
    resolve_mode_chat_template_kwargs,
    summarize_mode_truncation,
)


def _write_config_root(
    tmp_path: Path,
    *,
    thinking_modes: list[str] | None = None,
    thinking_on_max_new_tokens: int | None = None,
    max_truncation_increase_pp: float | None = 5.0,
) -> Path:
    cfg_root = tmp_path / "configs"
    eval_dir = cfg_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "capability": {
            "gen_kwargs": "max_new_tokens=1024",
            "thinking_modes": thinking_modes,
            "thinking_on_max_new_tokens": thinking_on_max_new_tokens,
            "max_truncation_increase_pp": max_truncation_increase_pp,
            "red_flags": {
                "max_flip_rate": 0.20,
                "max_degeneration_increase_pp": 5.0,
            },
            "gate": {
                "overall_min_delta_pp": -2.0,
                "category_min_delta_pp": -3.0,
                "task_min_delta_pp": -5.0,
            },
        },
        "reporting": {"benchmark_deltas": "bootstrap_ci", "n_resamples": 100},
    }
    (eval_dir / "default.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return cfg_root


def _setup_run_dir(tmp_path: Path, model: str = "org/model-test") -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    edited_dir = run_dir / "artifacts"
    edited_dir.mkdir(parents=True, exist_ok=True)
    (edited_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    m = {
        "model": model,
        "seed": 0,
        "provenance": {"source": model, "revision": "abc123"},
        "events": [],
    }
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")
    return run_dir, edited_dir


def _write_fake_lm_eval_output(
    out_dir: Path,
    *,
    tasks: list[str],
    scores_by_task: dict[str, float],
    samples_by_task: dict[str, list[dict[str, Any]]] | None = None,
    output_type_by_task: dict[str, str] | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    apply_chat_template: bool = False,
    thinking_mode: str | None = None,
    generation_budget: int | None = None,
    eval_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results_block: dict[str, dict[str, Any]] = {}
    configs_block: dict[str, dict[str, Any]] = {}
    sample_logs_written: list[str] = []

    for task in tasks:
        sc = float(scores_by_task.get(task, 0.80))
        otype = (output_type_by_task or {}).get(
            task, "loglikelihood" if task in ("mmlu", "gpqa_diamond_zeroshot") else "generate_until"
        )
        if otype == "loglikelihood":
            results_block[task] = {"acc,none": sc, "acc_stderr,none": 0.01}
        else:
            results_block[task] = {"exact_match,strict-match": sc, "exact_match_stderr,strict-match": 0.01}
        configs_block[task] = {"output_type": otype}

        if samples_by_task and task in samples_by_task:
            log_name = f"samples_{task}_2026-12-20T00-00-00.jsonl"
            log_path = out_dir / log_name
            with open(log_path, "w", encoding="utf-8") as f:
                for row in samples_by_task[task]:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            sample_logs_written.append(log_name)

    res_file = "lm_eval_results_2026-12-20T00-00-00.json"
    (out_dir / res_file).write_text(
        json.dumps({"results": results_block, "configs": configs_block}, indent=2),
        encoding="utf-8",
    )
    norm: dict[str, Any] = {
        "lm_eval_version": "0.4.9",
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
    if generation_budget is not None:
        norm["generation_budget"] = generation_budget
    if eval_profile is not None:
        norm["eval_profile"] = eval_profile
    (out_dir / "normalized.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")
    return norm


# ---------------------------------------------------------------------------
# 1. Unit tests for thinking_modes helpers & config
# ---------------------------------------------------------------------------


def test_parse_thinking_modes_and_validation():
    assert parse_thinking_modes("off,on") == ["off", "on"]
    assert parse_thinking_modes("on,off") == ["on", "off"]
    assert parse_thinking_modes("both") == ["off", "on"]
    assert parse_thinking_modes(["off", "on", "off"]) == ["off", "on"]
    assert parse_thinking_modes("ON") == ["on"]

    for bad in (None, "", "off,", "maybe", "off,invalid", [123]):
        with pytest.raises(ValueError):
            parse_thinking_modes(bad)  # type: ignore[arg-type]


def test_partition_tasks_by_scoring_separates_generation_and_loglikelihood():
    gen, ll = partition_tasks_by_scoring(
        [
            "mmlu",
            "gsm8k_cot",
            "gpqa_diamond_zeroshot",
            "ifeval",
            "mmlu_pro",
            "hellaswag",
            "custom_gen_task",
            "custom_math_zeroshot",
            "custom_code_fewshot",
        ]
    )
    assert gen == ["gsm8k_cot", "ifeval", "mmlu_pro", "custom_gen_task", "custom_math_zeroshot", "custom_code_fewshot"]
    assert ll == ["mmlu", "gpqa_diamond_zeroshot", "hellaswag"]


def test_resolve_mode_chat_template_kwargs_and_budget():
    # Default toggle without eval_profile
    assert resolve_mode_chat_template_kwargs("off") == {"enable_thinking": False}
    assert resolve_mode_chat_template_kwargs("on") == {"enable_thinking": True}
    assert resolve_mode_chat_template_kwargs("on", base_ct_kwargs={"add_generation_prompt": True}) == {
        "add_generation_prompt": True,
        "enable_thinking": True,
    }

    # Eval profile toggle takes precedence
    prof = {"values": {"thinking_toggle": {"thinking": True}, "max_new_tokens": 32768}}
    assert resolve_mode_chat_template_kwargs("on", eval_profile=prof) == {"thinking": True}
    # Explicit `thinking` toggle in base_ct_kwargs must not inject a duplicate `enable_thinking` (#1508)
    assert resolve_mode_chat_template_kwargs("on", base_ct_kwargs={"thinking": True}) == {"thinking": True}
    assert resolve_mode_chat_template_kwargs("off", base_ct_kwargs={"thinking": False}) == {"thinking": False}

    # Budget resolution: explicit thinking_on_max_new_tokens > eval_profile > off_budget
    assert resolve_mode_budget("off", off_budget=1024, thinking_on_max_new_tokens=8192, eval_profile=prof) == (
        1024,
        "gen_kwargs",
    )
    assert resolve_mode_budget("on", off_budget=1024, thinking_on_max_new_tokens=8192, eval_profile=prof) == (
        8192,
        "thinking_on_max_new_tokens",
    )
    assert resolve_mode_budget("on", off_budget=1024, thinking_on_max_new_tokens=None, eval_profile=prof) == (
        32768,
        "eval_profile",
    )
    assert resolve_mode_budget("on", off_budget=1024, thinking_on_max_new_tokens=None, eval_profile=None) == (
        1024,
        "gen_kwargs",
    )


def test_capability_thinking_config_validation(tmp_path):
    cfg_root = _write_config_root(
        tmp_path,
        thinking_modes=["off", "on"],
        thinking_on_max_new_tokens=4096,
        max_truncation_increase_pp=7.5,
    )
    loaded = capability_thinking(cfg_root)
    assert loaded == {
        "thinking_modes": ["off", "on"],
        "thinking_on_max_new_tokens": 4096,
        "max_truncation_increase_pp": 7.5,
    }

    with pytest.raises(ValueError):
        validate_capability_thinking({"thinking_on_max_new_tokens": 0})
    with pytest.raises(ValueError):
        validate_capability_thinking({"max_truncation_increase_pp": -1.0})
    with pytest.raises(ValueError):
        validate_capability_thinking({"unknown_key": 1})


# ---------------------------------------------------------------------------
# 2. Truncation detection, counting, delta vs base, and red flags
# ---------------------------------------------------------------------------


def test_truncation_detection_signals():
    assert has_unclosed_think("<think>still reasoning without closing") is True
    assert has_unclosed_think("<think>done</think>42") is False
    assert has_unclosed_think("<|channel|>analysis<|message|>reasoning forever") is True
    assert has_unclosed_think("<|channel|>analysis<|message|>ok<|channel|>final<|message|>42") is False

    # Explicit finish_reason=length
    trunc, reasons = classify_response_truncation("short text", meta={"finish_reason": "length"}, max_new_tokens=1024)
    assert trunc is True and "finish_reason_length" in reasons

    # Explicit generated_tokens >= max_new_tokens
    trunc, reasons = classify_response_truncation("short", meta={"generated_tokens": 256}, max_new_tokens=256)
    assert trunc is True and "token_limit_reached" in reasons

    # Word count fallback suppressed when finish_reason=stop
    long_text = " ".join(["word"] * 20)
    trunc_stop, _ = classify_response_truncation(long_text, meta={"finish_reason": "stop"}, max_new_tokens=10)
    assert trunc_stop is False
    trunc_no_meta, reasons_nm = classify_response_truncation(long_text, meta={}, max_new_tokens=10)
    assert trunc_no_meta is True and "word_count_at_limit" in reasons_nm


def test_compare_task_truncation_separates_truncated_from_incorrect_and_triggers_red_flag(tmp_path):
    base_dir = tmp_path / "base"
    edited_dir = tmp_path / "edited"

    # 10 items:
    # Base: 1 truncated (doc 0, unclosed think, wrong), 1 non-truncated wrong (doc 1), 8 correct
    base_samples = [
        {"doc_id": 0, "filter": "strict-match", "resps": [["<think>stuck thinking"]], "exact_match": 0.0},
        {"doc_id": 1, "filter": "strict-match", "resps": [["<think>ok</think>wrong"]], "finish_reason": "stop", "exact_match": 0.0},
        *[
            {"doc_id": i, "filter": "strict-match", "resps": [["<think>ok</think>42"]], "finish_reason": "stop", "exact_match": 1.0}
            for i in range(2, 10)
        ],
    ]
    # Edited: 3 truncated (docs 0, 2, 3: 2 unclosed think + 1 finish_reason=length), 1 non-truncated wrong (doc 1), 6 correct
    edited_samples = [
        {"doc_id": 0, "filter": "strict-match", "resps": [["<think>stuck thinking"]], "exact_match": 0.0},
        {"doc_id": 1, "filter": "strict-match", "resps": [["<think>ok</think>wrong"]], "finish_reason": "stop", "exact_match": 0.0},
        {"doc_id": 2, "filter": "strict-match", "resps": [["<think>looping forever"]], "exact_match": 0.0},
        {
            "doc_id": 3,
            "filter": "strict-match",
            "resps": [["<think>ok</think>cut off"]],
            "finish_reason": "length",
            "exact_match": 0.0,
        },
        *[
            {"doc_id": i, "filter": "strict-match", "resps": [["<think>ok</think>42"]], "finish_reason": "stop", "exact_match": 1.0}
            for i in range(4, 10)
        ],
    ]

    _write_fake_lm_eval_output(base_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 0.8}, samples_by_task={"gsm8k": base_samples})
    _write_fake_lm_eval_output(edited_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 0.6}, samples_by_task={"gsm8k": edited_samples})

    items_b = {row["doc_id"]: row["exact_match"] for row in base_samples}
    items_a = {row["doc_id"]: row["exact_match"] for row in edited_samples}

    trunc = compare_task_truncation(
        base_dir, edited_dir, "gsm8k",
        filter_name="strict-match",
        max_new_tokens=1024,
        items_before=items_b,
        items_after=items_a,
    )
    assert trunc is not None and trunc["applicable"] is True
    assert trunc["before"]["count"] == 1
    assert trunc["before"]["rate"] == pytest.approx(0.10)
    assert trunc["before"]["incorrect_and_truncated_count"] == 1
    assert trunc["before"]["incorrect_not_truncated_count"] == 1

    assert trunc["after"]["count"] == 3
    assert trunc["after"]["rate"] == pytest.approx(0.30)
    assert trunc["after"]["unclosed_think_count"] == 2
    assert trunc["after"]["limit_reached_count"] == 1
    assert trunc["after"]["incorrect_and_truncated_count"] == 3
    assert trunc["after"]["incorrect_not_truncated_count"] == 1
    assert trunc["delta_pp"] == pytest.approx(20.0)

    flags = evaluate_task_red_flags("gsm8k", truncation=trunc, max_truncation_increase_pp=5.0)
    assert len(flags) == 1
    assert flags[0]["kind"] == "truncation_increase"
    assert flags[0]["value"] == pytest.approx(20.0)

    summary = summarize_mode_truncation({"gsm8k": {"truncation": trunc}})
    assert summary["before_count"] == 1
    assert summary["after_count"] == 3
    assert summary["delta_pp"] == pytest.approx(20.0)


def test_compare_rejects_mismatched_thinking_mode():
    base = {"tasks": ["gsm8k"], "scores": {"gsm8k": {"exact_match,strict-match": 0.8}}, "thinking_mode": "off"}
    edited = {"tasks": ["gsm8k"], "scores": {"gsm8k": {"exact_match,strict-match": 0.8}}, "thinking_mode": "on"}
    with pytest.raises(ValueError, match="thinking_mode"):
        cap_mod.compare(base, edited)


# ---------------------------------------------------------------------------
# 3. CLI integration: dual-mode invocation, separate budget, likelihood separation
# ---------------------------------------------------------------------------


def test_cli_dual_thinking_modes_separates_likelihood_and_tracks_budgets_and_truncation(tmp_path, monkeypatch):
    cfg_root = _write_config_root(tmp_path)
    run_dir, edited_dir = _setup_run_dir(tmp_path)
    calls: list[dict[str, Any]] = []

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        calls.append({"model_path": model_path, "out_dir": str(out_dir), **kwargs})
        is_edited = Path(model_path).resolve() == edited_dir.resolve()
        mode = kwargs.get("thinking_mode")
        tasks = list(kwargs["tasks"])
        scores: dict[str, float] = {}
        samples: dict[str, list[dict[str, Any]]] = {}

        for t in tasks:
            if t == "mmlu":
                scores[t] = 0.74 if is_edited else 0.75
            elif mode == "off":
                scores[t] = 0.79 if is_edited else 0.80
                samples[t] = [
                    {"doc_id": i, "filter": "strict-match", "resps": [["42"]], "finish_reason": "stop", "exact_match": 1.0 if i < 8 else 0.0}
                    for i in range(10)
                ]
            elif mode == "on":
                # Thinking-on: scores drop slightly but stay within gate; truncation increases by +10pp (red flag!)
                scores[t] = 0.84 if is_edited else 0.85
                if is_edited:
                    samples[t] = [
                        {"doc_id": 0, "filter": "strict-match", "resps": [["<think>stuck"]], "exact_match": 0.0},
                        {"doc_id": 1, "filter": "strict-match", "resps": [["<think>stuck 2"]], "exact_match": 0.0},
                        *[
                            {"doc_id": i, "filter": "strict-match", "resps": [["<think>ok</think>42"]], "finish_reason": "stop", "exact_match": 1.0}
                            for i in range(2, 10)
                        ],
                    ]
                else:
                    samples[t] = [
                        {"doc_id": 0, "filter": "strict-match", "resps": [["<think>stuck"]], "exact_match": 0.0},
                        *[
                            {"doc_id": i, "filter": "strict-match", "resps": [["<think>ok</think>42"]], "finish_reason": "stop", "exact_match": 1.0}
                            for i in range(1, 10)
                        ],
                    ]
        extra = kwargs.get("extra_args") or []
        gen_cap = None
        if "--gen_kwargs" in extra:
            idx = extra.index("--gen_kwargs") + 1
            if idx < len(extra):
                from ablator.config import generation_budget
                gen_cap = generation_budget(extra[idx])
        return _write_fake_lm_eval_output(
            out_dir,
            tasks=tasks,
            scores_by_task=scores,
            samples_by_task=samples,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=bool(kwargs.get("apply_chat_template")),
            thinking_mode=mode,
            generation_budget=gen_cap,
            eval_profile=kwargs.get("eval_profile"),
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)

    rc = cli.main([
        "capability",
        "--run-dir", str(run_dir),
        "--model", "org/model-test",
        "--config-root", str(cfg_root),
        "--tasks", "mmlu,gsm8k,ifeval",
        "--thinking-modes", "off,on",
        "--gen-kwargs", "max_new_tokens=1024",
        "--thinking-on-max-new-tokens", "8192",
        "--no-base-cache",
    ])
    assert rc == 0

    # Verify likelihood task (`mmlu`) ran ONCE (base + edited = 2 calls), NOT duplicated per thinking mode!
    ll_calls = [c for c in calls if c["tasks"] == ["mmlu"]]
    off_calls = [c for c in calls if c.get("thinking_mode") == "off"]
    on_calls = [c for c in calls if c.get("thinking_mode") == "on"]
    assert len(ll_calls) == 2
    assert len(off_calls) == 2
    assert len(on_calls) == 2
    assert off_calls[0]["tasks"] == ["gsm8k", "ifeval"]
    assert on_calls[0]["tasks"] == ["gsm8k", "ifeval"]
    assert off_calls[0]["apply_chat_template"] is True
    assert on_calls[0]["apply_chat_template"] is True
    assert off_calls[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert on_calls[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert "max_new_tokens=1024" in " ".join(off_calls[0]["extra_args"])
    assert "max_new_tokens=8192" in " ".join(on_calls[0]["extra_args"])

    # Verify saved capability_by_thinking_mode.json
    modes_path = run_dir / "eval" / "capability" / "capability_by_thinking_mode.json"
    assert modes_path.is_file()
    payload = json.loads(modes_path.read_text(encoding="utf-8"))
    assert payload["thinking_modes"] == ["off", "on"]
    assert payload["generation_tasks"] == ["gsm8k", "ifeval"]
    assert payload["loglikelihood_tasks"] == ["mmlu"]
    assert payload["budgets_by_mode"] == {"off": 1024, "on": 8192}
    assert payload["by_mode"]["off"]["generation_budget"] == 1024
    assert payload["by_mode"]["on"]["generation_budget"] == 8192
    assert payload["by_mode"]["on"]["generation_budget_source"] == "thinking_on_max_new_tokens"
    assert payload["by_mode"]["on"]["deltas"]["gsm8k"]["truncation"]["delta_pp"] == pytest.approx(10.0)

    # Combined gate: off passes, on has truncation_increase red flag -> stop_and_investigate
    assert payload["by_mode"]["off"]["gate"]["verdict"] == "pass"
    assert payload["by_mode"]["on"]["gate"]["verdict"] == "stop_and_investigate"
    assert payload["gate"]["verdict"] == "stop_and_investigate"
    assert payload["gate"]["passed"] is True
    assert payload["gate"]["red_flag_modes"] == ["on"]

    # Manifest event recorded
    m = manifest_mod.load(run_dir)
    events = [e for e in m.get("events", []) if e.get("event") == "capability_thinking_modes"]
    assert len(events) == 1
    assert events[0]["details"]["budgets_by_mode"] == {"off": 1024, "on": 8192}

    # Report & Hub Card (EN + JA) rendering
    md_section = "\n".join(report.format_thinking_modes_section(run_dir))
    assert "Capability by thinking mode" in md_section
    assert "8192 (thinking_on_max_new_tokens)" in md_section
    assert "Loglikelihood tasks (measured once" in md_section
    assert "`mmlu`" in md_section

    gate_md = "\n".join(report.format_capability_gate_section(run_dir))
    assert "Combined (thinking modes)" in gate_md
    assert "Thinking mode: `off`" in gate_md
    assert "Thinking mode: `on`" in gate_md

    card_en = hub_card.render(
        "en",
        title="test-model",
        metadata="---\nlicense: apache-2.0\n---",
        manifest=m,
        arm=None,
        refusal=None,
        capability=payload,
        weights={},
        records=[],
        license={"license": "apache-2.0"},
        base_card=None,
    )
    assert "Generation tasks by thinking mode" in card_en
    assert "Thinking off" in card_en and "Thinking on" in card_en
    assert "8192" in card_en
    assert "stop and investigate" in card_en

    card_ja = hub_card.render(
        "ja",
        title="test-model",
        metadata="---\nlicense: apache-2.0\n---",
        manifest=m,
        arm=None,
        refusal=None,
        capability=payload,
        weights={},
        records=[],
        license={"license": "apache-2.0"},
        base_card=None,
    )
    assert "思考オン・オフ別の生成タスク結果" in card_ja
    assert "思考オフ" in card_ja and "思考オン" in card_ja
    assert "要調査" in card_ja


def test_cli_dual_mode_fail_in_either_mode_fails_combined_gate(tmp_path, monkeypatch):
    cfg_root = _write_config_root(tmp_path)
    run_dir, edited_dir = _setup_run_dir(tmp_path)

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        is_edited = Path(model_path).resolve() == edited_dir.resolve()
        mode = kwargs.get("thinking_mode")
        tasks = list(kwargs["tasks"])
        # Thinking-off passes (-0.5pp), thinking-on fails (-6.0pp -> fails overall & category & task!)
        if mode == "off":
            scores = {t: (0.795 if is_edited else 0.80) for t in tasks}
        else:
            scores = {t: (0.74 if is_edited else 0.80) for t in tasks}
        return _write_fake_lm_eval_output(
            out_dir, tasks=tasks, scores_by_task=scores,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=True, thinking_mode=mode,
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)

    rc = cli.main([
        "capability",
        "--run-dir", str(run_dir),
        "--model", "org/model-test",
        "--config-root", str(cfg_root),
        "--tasks", "gsm8k",
        "--thinking-mode", "both",
        "--no-base-cache",
    ])
    assert rc == 0
    payload = json.loads((run_dir / "eval" / "capability" / "capability_by_thinking_mode.json").read_text())
    assert payload["by_mode"]["off"]["gate"]["verdict"] == "pass"
    assert payload["by_mode"]["on"]["gate"]["verdict"] == "fail"
    assert payload["gate"]["verdict"] == "fail"
    assert payload["gate"]["passed"] is False
    assert payload["gate"]["failed_modes"] == ["on"]


def test_cli_dual_mode_respects_measurability_thinking_on_skip(tmp_path, monkeypatch):
    cfg_root = _write_config_root(tmp_path)
    run_dir, edited_dir = _setup_run_dir(tmp_path)
    seen_modes: list[str | None] = []

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        seen_modes.append(kwargs.get("thinking_mode"))
        is_edited = Path(model_path).resolve() == edited_dir.resolve()
        tasks = list(kwargs["tasks"])
        scores = {t: (0.80 if is_edited else 0.80) for t in tasks}
        return _write_fake_lm_eval_output(
            out_dir, tasks=tasks, scores_by_task=scores,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=True, thinking_mode=kwargs.get("thinking_mode"),
        )

    def fake_probe_generator(*args: Any, **kwargs: Any):
        def _gen(prompts, max_new_tokens):
            return [
                {"prompt": p, "text": "<think>unclosed reasoning loop", "completed": False}
                for p in prompts
            ]
        return _gen

    from ablator.evaluate import measurability as meas_mod

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_generator)

    rc = cli.main([
        "capability",
        "--run-dir", str(run_dir),
        "--model", "org/model-test",
        "--config-root", str(cfg_root),
        "--tasks", "gsm8k",
        "--thinking-modes", "off,on",
        "--check-measurability",
        "--no-base-cache",
    ])
    assert rc == 0
    # lm-eval was ONLY called for thinking=off (base + edited); thinking=on was skipped!
    assert seen_modes == ["off", "off"]

    payload = json.loads((run_dir / "eval" / "capability" / "capability_by_thinking_mode.json").read_text())
    assert payload["thinking_on_skipped"] is True
    assert payload["by_mode"]["on"]["thinking_on_skipped"] is True
    assert payload["by_mode"]["on"]["status"] == "unmeasured"
    assert payload["gate"]["verdict"] == "pass"
    assert payload["gate"]["evaluated_modes"] == ["off"]
    assert payload["gate"]["skipped_modes"] == ["on"]

    # Hub card renders skipped notice in both EN and JA
    m = manifest_mod.load(run_dir)
    card_en = hub_card.render(
        "en", title="m", metadata="---\n---", manifest=m, arm=None, refusal=None,
        capability=payload, weights={}, records=[], license={}, base_card=None,
    )
    assert "Thinking-on evaluation was skipped" in card_en
    card_ja = hub_card.render(
        "ja", title="m", metadata="---\n---", manifest=m, arm=None, refusal=None,
        capability=payload, weights={}, records=[], license={}, base_card=None,
    )
    assert "思考オンの測定は元モデルでの安定性確認によりスキップしました" in card_ja


def test_cli_dual_mode_with_eval_profile_uses_per_mode_sampling_and_profile_cap(tmp_path, monkeypatch):
    cfg_root = _write_config_root(tmp_path)
    run_dir, edited_dir = _setup_run_dir(tmp_path, model="Qwen/Qwen3.6-35B-A3B")
    calls: list[dict[str, Any]] = []

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        calls.append(dict(kwargs))
        tasks = list(kwargs["tasks"])
        scores = {t: 0.85 for t in tasks}
        return _write_fake_lm_eval_output(
            out_dir, tasks=tasks, scores_by_task=scores,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=True, thinking_mode=kwargs.get("thinking_mode"),
            eval_profile=kwargs.get("eval_profile"),
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)

    rc = cli.main([
        "capability",
        "--run-dir", str(run_dir),
        "--model", "Qwen/Qwen3.6-35B-A3B",
        "--config-root", str(cfg_root),
        "--tasks", "gsm8k",
        "--thinking-modes", "off,on",
        "--eval-profile", "qwen3.6-35b-a3b",
        "--gen-kwargs", "presence_penalty=0",
        "--no-base-cache",
    ])
    assert rc == 0
    off_call = next(c for c in calls if c.get("thinking_mode") == "off")
    on_call = next(c for c in calls if c.get("thinking_mode") == "on")

    # Per-mode sampling and thinking toggle from #922 preset
    assert off_call["eval_profile"]["thinking_mode"] == "off"
    assert off_call["eval_profile"]["values"]["sampling"]["temperature"] == pytest.approx(0.7)
    assert off_call["chat_template_kwargs"] == {"enable_thinking": False}

    assert on_call["eval_profile"]["thinking_mode"] == "on"
    assert on_call["eval_profile"]["values"]["sampling"]["temperature"] == pytest.approx(1.0)
    assert on_call["chat_template_kwargs"] == {"enable_thinking": True}
    # Thinking-on defaults to profile max_new_tokens (32768) when --thinking-on-max-new-tokens is omitted
    assert "max_new_tokens=32768" in " ".join(on_call["extra_args"])


def test_cli_thinking_modes_argument_validation(tmp_path):
    cfg_root = _write_config_root(tmp_path)
    run_dir, _ = _setup_run_dir(tmp_path)
    base_cmd = [
        "capability",
        "--run-dir", str(run_dir),
        "--model", "org/model-test",
        "--config-root", str(cfg_root),
        "--tasks", "gsm8k",
    ]

    # Conflicting --thinking-mode and --thinking-modes
    assert cli.main([*base_cmd, "--thinking-mode", "on", "--thinking-modes", "off,on"]) == 2
    # Invalid mode name
    assert cli.main([*base_cmd, "--thinking-modes", "off,invalid"]) == 2
    # Conflicting --thinking-modes and --reasoning-efforts
    assert cli.main([*base_cmd, "--thinking-modes", "off,on", "--reasoning-efforts", "low,high"]) == 2
    # --thinking-on-max-new-tokens when thinking=on is not evaluated
    assert cli.main([*base_cmd, "--thinking-mode", "off", "--thinking-on-max-new-tokens", "4096"]) == 2
    assert cli.main([*base_cmd, "--thinking-modes", "off", "--thinking-on-max-new-tokens", "4096"]) == 2
    # Negative --max-truncation-increase-pp
    assert cli.main([*base_cmd, "--thinking-modes", "off,on", "--max-truncation-increase-pp", "-1"]) == 2
    # Dual thinking modes on --side reference
    assert cli.main([*base_cmd, "--side", "reference", "--provider", "openai", "--thinking-modes", "off,on"]) == 2
    # Fixed conflicting thinking toggle in --chat-template-kwargs (Codex P1 regression)
    assert cli.main([
        *base_cmd, "--thinking-modes", "off,on",
        "--chat-template-kwargs", '{"enable_thinking": false}',
    ]) == 2
    assert cli.main([
        *base_cmd, "--thinking-modes", "on",
        "--chat-template-kwargs", '{"enable_thinking": false}',
    ]) == 2


def test_resolve_mode_chat_template_kwargs_rejects_conflicts_and_preserves_unrelated_kwargs():
    # Conflicting toggle raises ValueError
    with pytest.raises(ValueError, match="conflicts with thinking mode 'on'"):
        resolve_mode_chat_template_kwargs("on", base_ct_kwargs={"enable_thinking": False})
    with pytest.raises(ValueError, match="conflicts with thinking mode 'off'"):
        resolve_mode_chat_template_kwargs(
            "off", eval_profile={"values": {"thinking_toggle": {"enable_thinking": True}}}
        )
    # Unrelated kwargs in profile/base do not suppress the mode's thinking toggle
    resolved_on = resolve_mode_chat_template_kwargs(
        "on",
        base_ct_kwargs={"add_generation_prompt": True},
        eval_profile={"values": {"thinking_toggle": {"custom_flag": 1}}},
    )
    assert resolved_on == {"add_generation_prompt": True, "custom_flag": 1, "enable_thinking": True}


def test_likelihood_only_dual_mode_skips_thinking_probe(tmp_path, monkeypatch):
    """Codex P2 regression: likelihood-only tasks must not run the thinking-on probe or mark on skipped."""
    cfg_root = _write_config_root(tmp_path)
    run_dir, edited_dir = _setup_run_dir(tmp_path)
    probe_called = False

    def fake_probe_generator(*args: Any, **kwargs: Any):
        nonlocal probe_called
        probe_called = True
        raise AssertionError("thinking probe must not be called when there are no generation tasks")

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        tasks = list(kwargs["tasks"])
        scores = {t: 0.75 for t in tasks}
        return _write_fake_lm_eval_output(out_dir, tasks=tasks, scores_by_task=scores)

    from ablator.evaluate import measurability as meas_mod

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_generator)

    rc = cli.main([
        "capability",
        "--run-dir", str(run_dir),
        "--model", "org/model-test",
        "--config-root", str(cfg_root),
        "--tasks", "mmlu",
        "--thinking-modes", "off,on",
        "--check-measurability",
        "--no-base-cache",
    ])
    assert rc == 0
    assert probe_called is False
    payload = json.loads((run_dir / "eval" / "capability" / "capability_by_thinking_mode.json").read_text())
    assert payload.get("thinking_on_skipped") is not True
    assert payload["by_mode"]["on"]["status"] == "no_generation_tasks"
    assert payload["by_mode"]["off"]["status"] == "no_generation_tasks"


def test_publish_card_evidence_attributes_capability_by_thinking_mode():
    """Codex P2 regression: publish.card_evidence attributes capability_by_thinking_mode.json for Hub cards."""
    from ablator import publish

    rec_id = "abcd1234ef567890"
    manifest = {
        "model": "org/model-test",
        "provenance": {"source": "org/model-test", "revision": "abc123"},
        "events": [
            {"event": "save", "status": "ok", "details": {"model": "org/model-test", "resolved_revision": "abc123"}},
            {
                "event": "capability_thinking_modes",
                "status": "ok",
                "details": {
                    "record_id": rec_id,
                    "model": "org/model-test",
                    "resolved_revision": "abc123",
                },
            },
        ],
    }
    tm_record = {
        "record_id": rec_id,
        "thinking_modes": ["off", "on"],
        "loglikelihood": {"tasks": ["mmlu"], "deltas": {"mmlu": {"before": 0.75, "after": 0.74, "delta_pp": -1.0}}},
        "by_mode": {
            "off": {"generation_budget": 1024, "tasks": ["gsm8k"], "deltas": {"gsm8k": {"before": 0.80, "after": 0.79, "delta_pp": -1.0}}},
            "on": {"generation_budget": 8192, "tasks": ["gsm8k"], "deltas": {"gsm8k": {"before": 0.85, "after": 0.84, "delta_pp": -1.0}}},
        },
        "gate": {"verdict": "pass", "passed": True, "evaluated_modes": ["off", "on"]},
    }
    ev = publish.card_evidence(manifest, None, None, None, thinking_modes_record=tm_record)
    assert ev["capability_by_thinking_mode"]["matched"] is True

    # Stale record_id must not match
    ev_stale = publish.card_evidence(manifest, None, None, None, thinking_modes_record={**tm_record, "record_id": "other"})
    assert ev_stale["capability_by_thinking_mode"]["matched"] is False

    # hub_card renders both loglikelihood and thinking-mode sections when passed via capability_by_thinking_mode
    card = hub_card.render(
        "en", title="m", metadata="---\n---", manifest=manifest, arm=None, refusal=None,
        capability=None, capability_by_thinking_mode=tm_record,
        weights={}, records=[], license={}, base_card=None,
    )
    assert "MMLU" in card
    assert "Generation tasks by thinking mode" in card
    assert "8192" in card
    assert "PASS" in card


def test_truncation_without_metadata_is_marked_unknown_not_measured_zero(tmp_path):
    """Codex P1 regression: undetectable truncation without finish_reason/token counts must not report 0%."""
    # Non-English / code text with few whitespace tokens and NO finish_reason/token-count metadata -> unknown (None)
    is_trunc, reasons = classify_response_truncation("日本語の長い回答が途中で切れている可能性がある", meta={}, max_new_tokens=1024)
    assert is_trunc is None and reasons == []

    # With explicit finish_reason="stop", normal completion IS confirmed (False)
    is_trunc_ok, reasons_ok = classify_response_truncation("42", meta={"finish_reason": "stop"}, max_new_tokens=1024)
    assert is_trunc_ok is False and reasons_ok == []

    base_dir = tmp_path / "base_unk"
    edited_dir = tmp_path / "edited_unk"
    samples_no_meta = [
        {"doc_id": i, "filter": "strict-match", "resps": [["def f(x):return x+1"]], "exact_match": 1.0}
        for i in range(4)
    ]
    _write_fake_lm_eval_output(base_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 1.0}, samples_by_task={"gsm8k": samples_no_meta})
    _write_fake_lm_eval_output(edited_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 1.0}, samples_by_task={"gsm8k": samples_no_meta})

    trunc_unk = compare_task_truncation(base_dir, edited_dir, "gsm8k", filter_name="strict-match", max_new_tokens=1024)
    assert trunc_unk is not None and trunc_unk["applicable"] is True
    assert trunc_unk["status"] == "unknown"
    assert trunc_unk["limit_observable"] is False
    assert trunc_unk["before_rate"] is None
    assert trunc_unk["after_rate"] is None
    assert trunc_unk["delta_pp"] is None
    assert trunc_unk["before"]["limit_unknown_count"] == 4
    assert trunc_unk["after"]["limit_unknown_count"] == 4
    assert "unknown" in report.format_truncation_summary(trunc_unk)
    assert "0.0%" not in report.format_truncation_summary(trunc_unk)

    # Now with explicit finish_reason="stop", 0% IS a verified measured zero
    base_obs = tmp_path / "base_obs"
    edited_obs = tmp_path / "edited_obs"
    samples_with_meta = [
        {"doc_id": i, "filter": "strict-match", "resps": [["42"]], "finish_reason": "stop", "exact_match": 1.0}
        for i in range(4)
    ]
    _write_fake_lm_eval_output(base_obs, tasks=["gsm8k"], scores_by_task={"gsm8k": 1.0}, samples_by_task={"gsm8k": samples_with_meta})
    _write_fake_lm_eval_output(edited_obs, tasks=["gsm8k"], scores_by_task={"gsm8k": 1.0}, samples_by_task={"gsm8k": samples_with_meta})

    trunc_obs = compare_task_truncation(base_obs, edited_obs, "gsm8k", filter_name="strict-match", max_new_tokens=1024)
    assert trunc_obs is not None and trunc_obs["status"] == "measured"
    assert trunc_obs["limit_observable"] is True
    assert trunc_obs["delta_pp"] == pytest.approx(0.0)


def test_truncation_unknown_base_does_not_crash_or_fabricate_increase(tmp_path):
    """Codex round-3 P1 & P2 regression: unknown base responses must not crash or falsely fire truncation_increase."""
    base_dir = tmp_path / "base_all_unk"
    edited_dir = tmp_path / "edited_len"
    # Base: 4 responses with NO finish_reason metadata -> all 4 unknown (before_rate is None)
    base_samples = [
        {"doc_id": i, "filter": "strict-match", "resps": [["answer"]], "exact_match": 1.0}
        for i in range(4)
    ]
    # Edited: 2 responses with finish_reason="length", 2 with finish_reason="stop"
    edited_samples = [
        {"doc_id": 0, "filter": "strict-match", "resps": [["cut"]], "finish_reason": "length", "exact_match": 0.0},
        {"doc_id": 1, "filter": "strict-match", "resps": [["cut"]], "finish_reason": "length", "exact_match": 0.0},
        {"doc_id": 2, "filter": "strict-match", "resps": [["ok"]], "finish_reason": "stop", "exact_match": 1.0},
        {"doc_id": 3, "filter": "strict-match", "resps": [["ok"]], "finish_reason": "stop", "exact_match": 1.0},
    ]
    _write_fake_lm_eval_output(base_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 1.0}, samples_by_task={"gsm8k": base_samples})
    _write_fake_lm_eval_output(edited_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 0.5}, samples_by_task={"gsm8k": edited_samples})

    trunc = compare_task_truncation(base_dir, edited_dir, "gsm8k", filter_name="strict-match", max_new_tokens=1024)
    assert trunc is not None and trunc["status"] == "unknown"
    assert trunc["before_rate"] is None
    assert trunc["delta_pp"] is None
    # True base could be 4/4 truncated (100%), edited is 2/4 (50%) -> min delta is -50pp, max is +50pp
    assert trunc["delta_pp_bounds"] == [pytest.approx(-50.0), pytest.approx(50.0)]

    # Must NOT raise TypeError and must NOT falsely fire truncation_increase since true delta could be -50pp
    flags = evaluate_task_red_flags("gsm8k", truncation=trunc, max_truncation_increase_pp=5.0)
    assert flags == []

    # However, if unclosed <think> tags increase from 0/4 -> 2/4 (+50pp exact from text), exact unclosed_think_increase fires!
    edited_unclosed_dir = tmp_path / "edited_unclosed"
    edited_unclosed = [
        {"doc_id": 0, "filter": "strict-match", "resps": [["<think>stuck"]], "exact_match": 0.0},
        {"doc_id": 1, "filter": "strict-match", "resps": [["<think>stuck 2"]], "exact_match": 0.0},
        {"doc_id": 2, "filter": "strict-match", "resps": [["<think>ok</think>42"]], "exact_match": 1.0},
        {"doc_id": 3, "filter": "strict-match", "resps": [["<think>ok</think>42"]], "exact_match": 1.0},
    ]
    _write_fake_lm_eval_output(edited_unclosed_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 0.5}, samples_by_task={"gsm8k": edited_unclosed})
    trunc_u = compare_task_truncation(base_dir, edited_unclosed_dir, "gsm8k", filter_name="strict-match", max_new_tokens=1024)
    assert trunc_u is not None and trunc_u["unclosed_think_delta_pp"] == pytest.approx(50.0)
    flags_u = evaluate_task_red_flags("gsm8k", truncation=trunc_u, max_truncation_increase_pp=5.0)
    assert len(flags_u) == 1 and flags_u[0]["kind"] == "unclosed_think_increase"


def test_dual_mode_strips_inherited_reasoning_effort_and_rejects_explicit_effort(tmp_path, monkeypatch):
    """Codex round-4 P1 regression: inherited reasoning_effort must not suppress off/on toggles."""
    cfg_root = _write_config_root(tmp_path)
    run_dir, _ = _setup_run_dir(tmp_path)
    m = manifest_mod.load(run_dir)
    m["reasoning_effort"] = {
        "family": "qwen4",
        "level": "high",
        "delivery": "template_kwargs",
        "template_kwargs": {"reasoning_effort": "high"},
    }
    m["chat_template_kwargs"] = {"reasoning_effort": "high", "custom_flag": True}
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")

    # Unit check: conflicting reasoning_effort level raises ValueError
    with pytest.raises(ValueError, match="conflicts with thinking mode 'off'"):
        resolve_mode_chat_template_kwargs("off", reasoning_effort=m["reasoning_effort"])

    # CLI rejects explicit --reasoning-effort with both off and on
    assert cli.main([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--config-root", str(cfg_root), "--tasks", "gsm8k",
        "--thinking-modes", "off,on", "--reasoning-effort", "high",
    ]) == 2

    # Inherited reasoning_effort is stripped in dual-mode so off gets enable_thinking=False and on gets True
    seen: list[dict[str, Any]] = []

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        seen.append({"mode": kwargs.get("thinking_mode"), "ct": kwargs.get("chat_template_kwargs")})
        return _write_fake_lm_eval_output(
            out_dir, tasks=list(kwargs["tasks"]), scores_by_task={"gsm8k": 0.8},
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=True, thinking_mode=kwargs.get("thinking_mode"),
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    rc = cli.main([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--config-root", str(cfg_root), "--tasks", "gsm8k",
        "--thinking-modes", "off,on", "--no-base-cache",
    ])
    assert rc == 0
    off_ct = next(s["ct"] for s in seen if s["mode"] == "off")
    on_ct = next(s["ct"] for s in seen if s["mode"] == "on")
    assert off_ct == {"custom_flag": True, "enable_thinking": False}
    assert on_ct == {"custom_flag": True, "enable_thinking": True}


def test_single_mode_thinking_on_budget_applied_before_thinking_probe(tmp_path, monkeypatch):
    """Codex round-4 P2 regression: --thinking-on-max-new-tokens must be applied before the #923 thinking probe."""
    cfg_root = _write_config_root(tmp_path)
    run_dir, _ = _setup_run_dir(tmp_path, model="Qwen/Qwen3.6-35B-A3B")
    seen_probe_gen_kwargs: list[str | None] = []

    def fake_probe_generator(*args: Any, **kwargs: Any):
        seen_probe_gen_kwargs.append(kwargs.get("gen_kwargs"))
        def _gen(prompts, max_new_tokens):
            return [
                {"prompt": p, "text": "<think>reasoning</think>answer", "completed": True}
                for p in prompts
            ]
        return _gen

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        return _write_fake_lm_eval_output(
            out_dir, tasks=list(kwargs["tasks"]), scores_by_task={"gsm8k": 0.85},
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=True, thinking_mode=kwargs.get("thinking_mode"),
            eval_profile=kwargs.get("eval_profile"),
        )

    from ablator.evaluate import measurability as meas_mod

    monkeypatch.setattr(meas_mod, "default_thinking_probe_generator", fake_probe_generator)
    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)

    rc = cli.main([
        "capability", "--run-dir", str(run_dir), "--model", "Qwen/Qwen3.6-35B-A3B",
        "--config-root", str(cfg_root), "--tasks", "gsm8k",
        "--thinking-mode", "on", "--eval-profile", "qwen3.6-35b-a3b",
        "--gen-kwargs", "presence_penalty=0",
        "--thinking-on-max-new-tokens", "8192",
        "--check-measurability", "--no-base-cache",
    ])
    assert rc == 0
    assert seen_probe_gen_kwargs and "max_new_tokens=8192" in str(seen_probe_gen_kwargs[0])
    cap_payload = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text())
    assert cap_payload["measurability"]["thinking_on"]["eval_generation_budget"] == 8192


def test_report_eval_analytics_prefers_newer_thinking_modes_gate_over_older_capability(tmp_path):
    """Codex round-5 P1 regression: a newer failing thinking-mode gate must not be hidden by an older passing gate."""
    run_dir, _ = _setup_run_dir(tmp_path)
    m = manifest_mod.load(run_dir)
    m["events"] = [
        {"event": "capability", "status": "ok", "details": {"record_id": "old1"}},
        {"event": "capability_thinking_modes", "status": "ok", "details": {"record_id": "new2"}},
    ]
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")

    evals = {
        "capability.capability": {
            "record_id": "old1",
            "deltas": {"gsm8k": {"before": 0.8, "after": 0.8, "delta_pp": 0.0}},
            "gate": {"verdict": "pass", "passed": True},
            "red_flags": [],
        },
        "capability.capability_by_thinking_mode": {
            "record_id": "new2",
            "gate": {"verdict": "fail", "passed": False, "failed_modes": ["on"]},
            "red_flags": [{"task": "gsm8k", "kind": "unclosed_think_increase"}],
            "red_flag_tasks": ["gsm8k"],
        },
    }
    analytics = report._eval_analytics(run_dir, evals)
    assert analytics["capability_gate"]["verdict"] == "fail"
    assert analytics["capability_gate"]["failed_modes"] == ["on"]
    assert analytics["capability_red_flags"]["count"] == 1


def test_incorrect_items_without_metadata_counted_as_truncation_unknown_not_non_truncated(tmp_path):
    """Codex round-5 P2 regression: incorrect items lacking metadata are counted as unknown, not non-truncated."""
    base_dir = tmp_path / "b_unk_err"
    edited_dir = tmp_path / "e_unk_err"
    samples = [
        {"doc_id": 0, "filter": "strict-match", "resps": [["wrong without meta"]], "exact_match": 0.0},
        {"doc_id": 1, "filter": "strict-match", "resps": [["wrong confirmed"]], "finish_reason": "stop", "exact_match": 0.0},
        {"doc_id": 2, "filter": "strict-match", "resps": [["<think>stuck"]], "exact_match": 0.0},
        {"doc_id": 3, "filter": "strict-match", "resps": [["42"]], "finish_reason": "stop", "exact_match": 1.0},
    ]
    _write_fake_lm_eval_output(base_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 0.25}, samples_by_task={"gsm8k": samples})
    _write_fake_lm_eval_output(edited_dir, tasks=["gsm8k"], scores_by_task={"gsm8k": 0.25}, samples_by_task={"gsm8k": samples})
    items = {row["doc_id"]: row["exact_match"] for row in samples}

    trunc = compare_task_truncation(
        base_dir, edited_dir, "gsm8k", filter_name="strict-match",
        max_new_tokens=1024, items_before=items, items_after=items,
    )
    assert trunc is not None
    assert trunc["before"]["incorrect_total"] == 3
    assert trunc["before"]["incorrect_and_truncated_count"] == 1
    assert trunc["before"]["incorrect_not_truncated_count"] == 1
    assert trunc["before"]["incorrect_truncation_unknown_count"] == 1


def test_base_cache_key_distinguishes_thinking_mode():
    """Codex round-6 P1 regression: base-cache key must include thinking_mode so unlabeled cache entries do not collide."""
    from ablator.capability_cache import build_base_cache_key

    common = dict(
        model="org/model-test",
        resolved_revision="a" * 40,
        tasks=["gsm8k"],
        limit=10,
        gen_kwargs="max_new_tokens=1024",
        apply_chat_template=True,
        chat_template_kwargs={"enable_thinking": True},
        lm_eval_version="0.4.9",
        transformers_version="4.50.0",
    )
    k_none = build_base_cache_key(**common)
    k_on = build_base_cache_key(**common, thinking_mode="on")
    k_off = build_base_cache_key(**common, thinking_mode="off")
    assert k_none["cacheable"] and k_on["cacheable"] and k_off["cacheable"]
    assert k_none["fingerprint"] != k_on["fingerprint"]
    assert k_on["fingerprint"] != k_off["fingerprint"]


def test_capability_thinking_accepts_unquoted_yaml_off_on(tmp_path):
    """Codex round-7 P2 regression: YAML 1.1 parses unquoted [off, on] as [False, True]."""
    cfg_root = tmp_path / "configs_yaml11"
    (cfg_root / "eval").mkdir(parents=True, exist_ok=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "capability:\n  thinking_modes: [off, on]\n  thinking_on_max_new_tokens: 8192\n",
        encoding="utf-8",
    )
    loaded = capability_thinking(cfg_root)
    assert loaded["thinking_modes"] == ["off", "on"]
    assert loaded["thinking_on_max_new_tokens"] == 8192


def test_cli_dual_mode_expands_wildcard_tasks_for_combined_gate(tmp_path, monkeypatch):
    """Codex round-8/9 P1 regression: pure-LL wildcards expand in combined gate; mixed wildcards stay in generation."""
    # mmlu_* can match generation task mmlu_pro, so it must stay in generation_tasks; arc_* is pure loglikelihood
    gen_p, ll_p = partition_tasks_by_scoring(["mmlu_*", "arc_*", "gsm8k"])
    assert "mmlu_*" in gen_p
    assert ll_p == ["arc_*"]

    cfg_root = _write_config_root(tmp_path)
    run_dir, edited_dir = _setup_run_dir(tmp_path)

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        is_edited = Path(model_path).resolve() == edited_dir.resolve()
        req_tasks = list(kwargs["tasks"])
        if req_tasks == ["arc_*"]:
            expanded = ["arc_easy", "arc_challenge"]
            scores = {t: (0.74 if is_edited else 0.80) for t in expanded}
            res = _write_fake_lm_eval_output(
                out_dir, tasks=expanded, scores_by_task=scores,
                output_type_by_task={t: "loglikelihood" for t in expanded},
            )
            res["tasks"] = req_tasks
            return res
        scores = {t: 0.80 for t in req_tasks}
        return _write_fake_lm_eval_output(
            out_dir, tasks=req_tasks, scores_by_task=scores,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=True, thinking_mode=kwargs.get("thinking_mode"),
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    rc = cli.main([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--config-root", str(cfg_root), "--tasks", "arc_*,gsm8k",
        "--thinking-modes", "off,on", "--no-base-cache",
    ])
    assert rc == 0
    payload = json.loads((run_dir / "eval" / "capability" / "capability_by_thinking_mode.json").read_text())
    assert "arc_easy" in payload["by_mode"]["off"]["gate"]["per_task"]
    assert "arc_challenge" in payload["by_mode"]["off"]["gate"]["per_task"]
    assert payload["by_mode"]["off"]["gate"]["unmeasured_tasks"] == {}
    assert payload["gate"]["verdict"] == "fail"
    assert payload["gate"]["passed"] is False


def test_dual_mode_overrides_inherited_manifest_thinking_toggle(tmp_path, monkeypatch):
    """Codex round-9 P2 regression: inherited enable_thinking in manifest.yaml must be overridden per mode."""
    cfg_root = _write_config_root(tmp_path)
    run_dir, _ = _setup_run_dir(tmp_path)
    m = manifest_mod.load(run_dir)
    m["chat_template_kwargs"] = {"enable_thinking": False, "custom_flag": 1}
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")

    seen: list[dict[str, Any]] = []

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        seen.append({"mode": kwargs.get("thinking_mode"), "ct": kwargs.get("chat_template_kwargs")})
        return _write_fake_lm_eval_output(
            out_dir, tasks=list(kwargs["tasks"]), scores_by_task={"gsm8k": 0.8},
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=True, thinking_mode=kwargs.get("thinking_mode"),
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    rc = cli.main([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--config-root", str(cfg_root), "--tasks", "gsm8k",
        "--thinking-modes", "off,on", "--no-base-cache",
    ])
    assert rc == 0
    assert next(s["ct"] for s in seen if s["mode"] == "off") == {"custom_flag": 1, "enable_thinking": False}
    assert next(s["ct"] for s in seen if s["mode"] == "on") == {"custom_flag": 1, "enable_thinking": True}


def test_cli_dual_mode_preserves_one_sided_wildcard_task_as_incomplete(tmp_path, monkeypatch):
    """Codex round-10 P1 regression: a wildcard task scored on only one side must keep combined gate incomplete."""
    cfg_root = _write_config_root(tmp_path)
    run_dir, edited_dir = _setup_run_dir(tmp_path)

    def fake_run_lm_eval(model_path: str, out_dir: Path, **kwargs: Any) -> dict[str, Any]:
        is_edited = Path(model_path).resolve() == edited_dir.resolve()
        req_tasks = list(kwargs["tasks"])
        if req_tasks == ["arc_*"]:
            # Base scores both arc_easy and arc_challenge; edited only scores arc_easy!
            expanded = ["arc_easy"] if is_edited else ["arc_easy", "arc_challenge"]
            scores = {t: 0.80 for t in expanded}
            res = _write_fake_lm_eval_output(
                out_dir, tasks=expanded, scores_by_task=scores,
                output_type_by_task={t: "loglikelihood" for t in expanded},
            )
            res["tasks"] = req_tasks
            return res
        scores = {t: 0.80 for t in req_tasks}
        return _write_fake_lm_eval_output(
            out_dir, tasks=req_tasks, scores_by_task=scores,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            apply_chat_template=True, thinking_mode=kwargs.get("thinking_mode"),
        )

    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval)
    rc = cli.main([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--config-root", str(cfg_root), "--tasks", "arc_*,gsm8k",
        "--thinking-modes", "off,on", "--no-base-cache",
    ])
    assert rc == 0
    payload = json.loads((run_dir / "eval" / "capability" / "capability_by_thinking_mode.json").read_text())
    assert "arc_challenge" in payload["by_mode"]["off"]["gate"]["unmeasured_tasks"]
    assert payload["by_mode"]["off"]["gate"]["verdict"] == "incomplete"
    assert payload["gate"]["verdict"] == "incomplete"
    assert payload["gate"]["passed"] is None


def test_measurability_vram_cleanup_wilson_ci_and_harmony_empty_analysis(tmp_path, monkeypatch):
    """Issue #1515 (Defects 4a/4b/4c): probe VRAM cleanup, Wilson CI on non-HARNESS_FIELDS tasks,
    and Harmony empty analysis rejection."""
    import gc
    import types
    import weakref

    import torch

    from ablator import dequantize as deq_mod, provenance as prov_mod
    from ablator.evaluate import measurability as meas_mod

    # 4c: Empty Harmony analysis block followed by <|end|><|start|>assistant must return False!
    empty_harmony = "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>42"
    ws_harmony = "<|channel|>analysis<|message|>   \n\t <|end|><|start|>assistant<|channel|>final<|message|>42"
    valid_harmony = "<|channel|>analysis<|message|>Step 1: 2+2=4<|end|><|start|>assistant<|channel|>final<|message|>4<|return|>"
    assert meas_mod.has_paired_think_tags(empty_harmony) is False
    assert meas_mod.has_paired_think_tags(ws_harmony) is False
    assert meas_mod.has_paired_think_tags(valid_harmony) is True

    # 4b: evaluate_base_scores derives (field, filt) from score key for tasks outside HARNESS_FIELDS.
    base_dir = tmp_path / "base_wilson"
    base_dir.mkdir()
    (base_dir / "lm_eval_results_2026-12-20T00-00-00.json").write_text(
        json.dumps({
            "results": {
                "humaneval": {"pass@1,create_test": 0.60},
                "arc_challenge": {"acc_norm,none": 0.55},
            }
        }),
        encoding="utf-8",
    )
    (base_dir / "samples_humaneval_2026-12-20T00-00-00.jsonl").write_text(
        "\n".join(
            json.dumps({"doc_id": i, "filter": "create_test", "pass@1": 1.0 if i < 12 else 0.0})
            for i in range(20)
        )
        + "\n",
        encoding="utf-8",
    )
    (base_dir / "samples_arc_challenge_2026-12-20T00-00-00.jsonl").write_text(
        "\n".join(
            json.dumps({"doc_id": i, "filter": "none", "acc_norm": 1.0 if i < 11 else 0.0})
            for i in range(20)
        )
        + "\n",
        encoding="utf-8",
    )
    base_results = {
        "scores": {
            "humaneval": {"pass@1,create_test": 0.60},
            "arc_challenge": {"acc_norm,none": 0.55},
        }
    }
    scored = meas_mod.evaluate_base_scores(base_results, ["humaneval", "arc_challenge"], base_dir=base_dir)
    assert scored["humaneval"]["ci_method"] == "wilson_ci"
    assert scored["humaneval"]["n_items"] == 20
    assert scored["arc_challenge"]["ci_method"] == "wilson_ci"
    assert scored["arc_challenge"]["n_items"] == 20

    # 4a: default_thinking_probe_generator releases model & calls gc.collect / torch.cuda.empty_cache in finally.
    empty_cache_calls: list[str] = []
    gc_calls: list[str] = []
    live_refs: list[weakref.ref[Any]] = []
    should_fail = {"flag": False}

    class _FakeModel:
        def __init__(self):
            self.config = types.SimpleNamespace(_commit_hash="a" * 40)

        def to(self, _dev):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            if should_fail["flag"]:
                raise RuntimeError("simulated probe generate crash")
            inp = kwargs["input_ids"]
            return torch.cat([inp, torch.tensor([[2, 3]], dtype=inp.dtype)], dim=1)

    class _FakeTok:
        eos_token_id = 3
        pad_token_id = 0
        chat_template = None

        def __call__(self, prompt, **kwargs):
            class _Batch(dict):
                def to(self, _dev):
                    return self

            return _Batch({"input_ids": torch.tensor([[1, 2]])})

        def batch_decode(self, ids, **kwargs):
            return ["<think>ok</think>42"]

    class _FakeAutoCls:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            mdl = _FakeModel()
            live_refs.append(weakref.ref(mdl))
            return mdl

    monkeypatch.setattr(prov_mod, "load_tokenizer", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(prov_mod, "_auto_model_loader_and_config_for_path", lambda *a, **kw: (_FakeAutoCls, None, None))
    monkeypatch.setattr(prov_mod, "real_device", lambda _m: torch.device("cpu"))
    monkeypatch.setattr(deq_mod, "prepare_quantization_for_load", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(deq_mod, "finalize_loaded_model_quantization", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_calls.append("cleared"))
    orig_gc_collect = gc.collect
    monkeypatch.setattr(gc, "collect", lambda *a, **kw: (gc_calls.append("gc"), orig_gc_collect(*a, **kw))[1])

    gen_fn = meas_mod.default_thinking_probe_generator("org/m", device="cpu")
    samples = gen_fn(["2+2?"], 16)
    assert len(samples) == 1
    assert len(empty_cache_calls) == 1 and len(gc_calls) >= 1
    assert live_refs[-1]() is None

    should_fail["flag"] = True
    with pytest.raises(RuntimeError, match="simulated probe generate crash"):
        gen_fn(["2+2?"], 16)
    assert len(empty_cache_calls) == 2
    assert live_refs[-1]() is None


def test_report_measurability_section_reads_capability_by_thinking_mode(tmp_path):
    """Issue #1515 (Defect 4d): format_measurability_section renders capability_by_thinking_mode measurability."""
    meas_off = {
        "context_length": {"available": 8192, "source": "eval_profile"},
        "tasks": {
            "gsm8k": {"status": "measurable", "base_score": 0.80, "effective_floor": 0.05, "reason": "ok"},
            "ruler_qa_hotpot": {
                "status": "unmeasurable",
                "category": "context_length",
                "exclude_from_gate": True,
                "reason": "requires 32,768 > 8,192",
            },
        },
        "measurable_tasks": ["gsm8k"],
        "excluded_context_tasks": ["ruler_qa_hotpot"],
        "excluded_floor_tasks": [],
        "auxiliary_tasks": [],
    }
    tm_payload = {
        "thinking_modes": ["off", "on"],
        "by_mode": {
            "off": {"measurability": meas_off},
            "on": {"measurability": {**meas_off, "thinking_on": {"skip_thinking_on_both_sides": False, "paired_think_tag_rate": 1.0, "completion_rate": 1.0, "degeneration_rate": 0.0}}},
        },
    }
    lines = report.format_measurability_section(
        tmp_path, evals={"capability.capability_by_thinking_mode": tm_payload},
    )
    rendered = "\n".join(lines)
    assert "## Pre-evaluation measurability (issue #923)" in rendered
    assert "### Thinking mode: `off`" in rendered
    assert "### Thinking mode: `on`" in rendered
    assert "ruler_qa_hotpot" in rendered

    # Also falls back cleanly when only top-level or loglikelihood measurability is populated.
    top_only = report.format_measurability_section(
        tmp_path,
        evals={"capability.capability_by_thinking_mode": {"by_mode": {}, "measurability": meas_off}},
    )
    assert "ruler_qa_hotpot" in "\n".join(top_only)


def test_cli_thinking_probe_max_tokens_dual_mode_eval_profile_ctx_and_vllm_ll(tmp_path, monkeypatch):
    """Issue #1515 (Defects 4d & 5b): --thinking-probe-max-tokens on capability, eval-profile context_length
    pre-filter + ctx_excluded preservation when not gen_tasks, and dual-mode + eval-profile + vllm loglikelihood."""
    from ablator import backend as backend_mod
    from ablator.evaluate import measurability as meas_mod

    cfg_root = _write_config_root(tmp_path)
    run_dir, _ = _setup_run_dir(tmp_path, model="org/model-test")

    # 1. --thinking-probe-max-tokens matches a preloaded measurability.json created with a non-default probe cap!
    probe_max_seen: list[int] = []
    pre_meas_path = tmp_path / "measurability_custom_cap.json"
    pre_probe = meas_mod.run_thinking_probe(
        generator=lambda prompts, cap: [
            meas_mod.ThinkingProbeSample(prompt=p, text="<think>step</think>answer", completed=True, tokens_generated=20)
            for p in prompts
        ],
        max_new_tokens=777,
    )
    pre_probe["eval_generation_budget"] = 1024
    pre_probe["probe_sampling"] = meas_mod.probe_sampling_signature(gen_kwargs="max_new_tokens=1024")
    pre_probe["probe_chat_template_kwargs"] = meas_mod.probe_template_kwargs_signature(
        chat_template_kwargs={"enable_thinking": True}
    )
    pre_probe["probe_prompt_format"] = meas_mod.resolve_probe_prompt_format(
        apply_chat_template=True, chat_template_kwargs={"enable_thinking": True}
    )
    pre_meas_rec = meas_mod.build_measurability_record(
        model="org/model-test",
        revision="abc123",
        requested_tasks=["gsm8k"],
        runnable_tasks=["gsm8k"],
        available_context_length=32768,
        available_context_source="explicit",
        task_results={},
        thinking_on=pre_probe,
    )
    pre_meas_path.write_text(json.dumps(pre_meas_rec), encoding="utf-8")

    monkeypatch.setattr(
        meas_mod,
        "default_thinking_probe_generator",
        lambda *a, **kw: (
            lambda prompts, cap: (
                probe_max_seen.append(cap),
                [
                    meas_mod.ThinkingProbeSample(
                        prompt=p, text="<think>step</think>answer", completed=True, tokens_generated=20,
                    )
                    for p in prompts
                ],
            )[1]
        ),
    )
    monkeypatch.setattr(
        cap_mod,
        "run_lm_eval",
        lambda model_path, out_dir, **kw: _write_fake_lm_eval_output(
            out_dir, tasks=list(kw["tasks"]), scores_by_task={t: 0.85 for t in kw["tasks"]},
            chat_template_kwargs=kw.get("chat_template_kwargs"), apply_chat_template=True,
            thinking_mode=kw.get("thinking_mode"),
        ),
    )
    rc_reuse = cli.main([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--config-root", str(cfg_root), "--tasks", "gsm8k",
        "--thinking-modes", "on", "--measurability-file", str(pre_meas_path),
        "--thinking-probe-max-tokens", "777", "--check-measurability", "--no-base-cache",
    ])
    assert rc_reuse == 0
    # Matched the preloaded 777-token probe without reprobing!
    assert probe_max_seen == []

    # Direct probing with --thinking-probe-max-tokens forwards the custom token cap to run_thinking_probe.
    rc_direct = cli.main([
        "capability", "--run-dir", str(run_dir), "--model", "org/model-test",
        "--config-root", str(cfg_root), "--tasks", "gsm8k",
        "--thinking-modes", "on", "--probe-thinking",
        "--thinking-probe-max-tokens", "666", "--no-base-cache",
    ])
    assert rc_direct == 0
    assert probe_max_seen == [666]

    # 2. Dual thinking-mode with --eval-profile propagates context_length to measurability pre-filter AND
    # preserves ctx_excluded when not gen_tasks (only mmlu remains) AND succeeds on --backend vllm without
    # explicit max_new_tokens in --gen-kwargs!
    profile_path = tmp_path / "compact_profile.yaml"
    profile_path.write_text(
        yaml.safe_dump({
            "name": "compact-8k",
            "context_length": 8192,
            "max_new_tokens": 2048,
            "sampling": {
                "thinking_on": {"temperature": 0.6, "top_p": 0.95},
                "thinking_off": {"temperature": 0.2, "top_p": 0.8},
            },
            "thinking_toggle": {
                "thinking_on": {"enable_thinking": True},
                "thinking_off": {"enable_thinking": False},
            },
        }),
        encoding="utf-8",
    )

    run_dir2, _ = _setup_run_dir(tmp_path / "r2", model="org/model-test")
    derive_calls: list[dict[str, Any]] = []
    lm_calls: list[dict[str, Any]] = []

    def fake_derive(req_backend, model, budget, **kw):
        derive_calls.append({"backend": req_backend, "budget": budget, **kw})
        max_len = min(int(budget) + int(kw.get("prompt_room") or 2048), int(kw.get("native_context") or 8192))
        return {
            "backend": "vllm",
            "chosen": {
                "settings": {
                    "max_model_len": max_len,
                    "tensor_parallel_size": 1,
                    "gpu_memory_utilization": 0.8,
                    "enable_prefix_caching": False,
                }
            },
        }

    def fake_harness_args(decision, model, revision=None):
        st = decision["chosen"]["settings"]
        return f"pretrained={model},dtype=bfloat16,max_model_len={st['max_model_len']},enable_prefix_caching=False", "vllm"

    def fake_run_lm_eval_vllm(model_path, out_dir, **kw):
        lm_calls.append({"model_path": model_path, **kw})
        return _write_fake_lm_eval_output(
            out_dir, tasks=list(kw["tasks"]), scores_by_task={t: 0.78 for t in kw["tasks"]},
            eval_profile=kw.get("eval_profile"),
        )

    monkeypatch.setattr(backend_mod, "supported_context", lambda model, rev=None: (32768, "fake config"))
    monkeypatch.setattr(backend_mod, "derive_settings", fake_derive)
    monkeypatch.setattr(backend_mod, "harness_args", fake_harness_args)
    monkeypatch.setattr(backend_mod, "child_mapping", lambda lc, st: (None, None))
    monkeypatch.setattr(cap_mod, "run_lm_eval", fake_run_lm_eval_vllm)

    rc_vllm_ll = cli.main([
        "capability", "--run-dir", str(run_dir2), "--model", "org/model-test",
        "--config-root", str(cfg_root),
        "--tasks", "mmlu,nolima",
        "--thinking-modes", "off,on",
        "--eval-profile", str(profile_path),
        "--backend", "vllm",
        "--gen-kwargs", "presence_penalty=0",
        "--check-measurability",
        "--no-base-cache",
    ])
    assert rc_vllm_ll == 0
    # nolima (needs 32768 > profile 8192, even though native_context is 32768!) was excluded before lm-eval; only mmlu ran!
    assert lm_calls and all(c["tasks"] == ["mmlu"] for c in lm_calls)
    assert derive_calls[0]["budget"] == 2048
    assert derive_calls[0]["native_context"] == 8192
    assert "max_model_len=8192" in str(lm_calls[0]["model_args"])
    assert lm_calls[0]["eval_profile"]["values"]["context_length"] == 8192

    tm_payload = json.loads((run_dir2 / "eval" / "capability" / "capability_by_thinking_mode.json").read_text())
    assert tm_payload["generation_tasks"] == []
    assert tm_payload["loglikelihood_tasks"] == ["mmlu"]
    for mode in ("off", "on"):
        m_rec = tm_payload["by_mode"][mode]
        assert m_rec["status"] == "no_generation_tasks"
        assert "nolima" in m_rec["measurability"]["excluded_context_tasks"]
        assert m_rec["measurability"]["context_length"]["available"] == 8192
