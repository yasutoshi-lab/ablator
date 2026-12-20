"""Repeated evalscope benchmark runs: mean, sample SD, per-item accuracy fractions,
paired bootstrap CI, card/report rendering, and strict repeat-count parity (issue #920).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ablator import api_provider, cli, hub_card, publish, report
from ablator.evaluate import capability
from ablator.evaluate.noise import CONDITION_FIELDS, conditions_mismatch, task_repeat
from ablator.manifest import append_event, init_manifest, load as load_manifest, write_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_REV = "f" * 40


def _config_root(tmp_path: Path, blocks: dict) -> Path:
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "eval" / "default.yaml").write_text(
        yaml.safe_dump({"capability": blocks}), encoding="utf-8"
    )
    return root


def _write_evalscope_repeat_output(
    work_dir: Path,
    *,
    benchmark: str,
    model_id: str,
    metric_name: str,
    score: float,
    item_rows: list[dict],
    snapshot: dict | None = None,
    stamp: str | None = "20261220_120000",
    subset: str = "default",
    report_num: int | None = None,
    extra_metrics: list[dict] | None = None,
    response_model: str | None = None,
) -> Path:
    """Write a realistic evalscope run tree (`reports/`, `reviews/`, `configs/task_config.yaml`)."""
    run_dir = (work_dir / stamp) if stamp else work_dir
    (run_dir / "reports" / model_id).mkdir(parents=True, exist_ok=True)
    (run_dir / "reviews" / model_id).mkdir(parents=True, exist_ok=True)
    (run_dir / "configs").mkdir(parents=True, exist_ok=True)

    metrics = [{"name": metric_name, "score": score, "num": report_num if report_num is not None else len(item_rows)}]
    if extra_metrics:
        metrics.extend(extra_metrics)
    rep_payload: dict = {
        "schema_version": 2,
        "name": benchmark,
        "primary_metric_identity": {"name": metric_name},
        "metrics": metrics,
    }
    if response_model is not None:
        rep_payload["response_model"] = response_model
    (run_dir / "reports" / model_id / f"{benchmark}.json").write_text(
        json.dumps(rep_payload), encoding="utf-8"
    )
    (run_dir / "reviews" / model_id / f"{benchmark}_{subset}.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in item_rows), encoding="utf-8"
    )
    snap = snapshot if snapshot is not None else {
        "model_id": model_id,
        "eval_type": "openai_api",
        "seed": 0,
        "generation_config": {"max_tokens": 1024, "temperature": 0.6},
        "dataset_args": {},
    }
    (run_dir / "configs" / "task_config.yaml").write_text(
        yaml.safe_dump(snap), encoding="utf-8"
    )
    return run_dir


def _review_row(
    sample_id: int | str,
    *,
    metric_name: str = "acc",
    val: float | None = 1.0,
    status: str = "success",
    prediction: str = "A",
    judge_models: list[str] | None = None,
    input_tokens: int | None = None,
    index: int = 0,
) -> dict:
    score_block: dict = {
        "status": status,
        "value": {metric_name: val} if val is not None else {},
        "prediction": prediction,
    }
    if judge_models is not None:
        score_block["judge_summary"] = {"judge_models": judge_models}
    meta: dict = {}
    if input_tokens is not None:
        meta["input_tokens"] = input_tokens
    return {
        "index": index,
        "sample_score": {
            "sample_id": sample_id,
            "score": score_block,
            "sample_metadata": meta,
        },
    }


def _scicode_row(problem_id: str, step_results: dict[str, tuple[str, bool]], main_pass: bool) -> dict:
    value: dict[str, float] = {capability.MAIN_PROBLEM_KEY: 1.0 if main_pass else 0.0}
    metadata: dict[str, dict] = {}
    for step, (status, passed) in step_results.items():
        value[step] = 1.0 if passed else 0.0
        if status == "executed":
            metadata[step] = {"execution_result": {"status": "success"}, "executed_code": f"code_{step}"}
        elif status == "test_failed":
            metadata[step] = {"execution_result": {"status": "failed"}, "executed_code": f"code_{step}"}
        else:
            metadata[step] = {"explanation": "error occurred during code execution"}
    return {
        "index": 0,
        "sample_score": {
            "sample_id": problem_id,
            "sample_metadata": {"problem_id": problem_id},
            "score": {
                "status": "executed",
                "value": value,
                "metadata": metadata,
                "prediction": "def f(): pass",
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. CLI --repeats validation, runner refusals, and --harness-args conflicts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", ["0", "-1", "-5", "1.5", "abc", "true", "False"])
def test_cli_repeats_rejects_invalid_values_with_exit_2(bad_value):
    parser = cli.build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(
            ["agentic", "--model", "m", "--run-dir", "r", "--runner", "evalscope", "--repeats", bad_value]
        )
    assert exc.value.code == 2


@pytest.mark.parametrize("bad_value", [True, False, 0, -2, 1.5])
def test_cmd_agentic_and_run_agentic_reject_bool_or_nonpositive_repeats(tmp_path, bad_value):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    with pytest.raises(ValueError, match="integer >= 1"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", tmp_path / "out",
            model_name="m", tasks=["gpqa_diamond"], repeats=bad_value,
        )
    args = cli.build_parser().parse_args(
        ["agentic", "--model", "m", "--run-dir", str(run_dir), "--runner", "evalscope", "--tasks", "gpqa_diamond"]
    )
    args.repeats = bad_value
    assert cli.cmd_agentic(args) == 2


@pytest.mark.parametrize("runner", ["harbor", "bfcl", "tau2"])
def test_repeats_refused_on_non_evalscope_runners(tmp_path, monkeypatch, runner):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="only by evalscope"):
        capability.run_agentic(
            runner, "http://127.0.0.1:8000/v1", tmp_path / "out",
            model_name="m", repeats=3, run=fake_run,
        )

    argv = ["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", runner, "--repeats", "3"]
    if runner == "harbor":
        root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
        argv += ["--config-root", str(root), "--agent", "terminus-2", "--environment", "docker"]
    code = cli.main(argv)
    assert code == 1 and calls == []
    event = load_manifest(run_dir)["events"][-1]
    assert event["status"] == "error"
    assert "evalscope" in event["details"]["error"]
    assert event["details"]["repeats"] == 3


@pytest.mark.parametrize("extra_args_str", ["--repeats 3", "--repeats=5"])
def test_harness_args_repeats_refused_on_evalscope(tmp_path, monkeypatch, extra_args_str):
    root = _config_root(tmp_path, {"expert_reasoning": {"enabled": True}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # Both without CLI --repeats and alongside CLI --repeats, passing --repeats in --harness-args is refused.
    for extra_cli in ([], ["--repeats", "3"]):
        code = cli.main(
            ["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
             "--tasks", "gpqa_diamond", "--config-root", str(root),
             f"--harness-args={extra_args_str}", *extra_cli]
        )
        assert code == 1 and calls == []
        err = load_manifest(run_dir)["events"][-1]["details"]["error"]
        assert "--repeats" in err and "ablator agentic" in err


@pytest.mark.parametrize("bad_flag", ["--work-dir /tmp/other", "--no-timestamp"])
def test_harness_args_layout_flags_refused_with_repeats(tmp_path, monkeypatch, bad_flag):
    calls: list[list[str]] = []
    with pytest.raises(RuntimeError, match="conflicts with --repeats"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", tmp_path / "out",
            model_name="m", tasks=["gpqa_diamond"], repeats=3,
            extra_args=bad_flag.split(),
            run=lambda cmd, **kw: (calls.append(cmd), subprocess.CompletedProcess(cmd, 0, "", ""))[1],
        )
    assert calls == []


# ---------------------------------------------------------------------------
# 2. run_agentic repeated orchestration, statistics, and per-item fractions
# ---------------------------------------------------------------------------


def test_run_agentic_evalscope_repeats_records_mean_std_and_per_item_fractions(tmp_path, monkeypatch):
    """Realistic 3-repeat GPQA Diamond run with one unusable draw (not counted as wrong)
    and one all-unusable item (excluded from per_item_scores)."""
    out_dir = tmp_path / "gpqa_run"
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    # 4 items across 3 repeats:
    # item 0: [1, 1, 0] -> 2/3
    # item 1: [0, 1, 1] -> 2/3
    # item 2: [parse_error, 1, 0] -> 1/2 (unusable draw MUST NOT count as wrong!)
    # item 3: [parse_error, parse_error, parse_error] -> None (0 usable repeats)
    repeat_specs = [
        (0.50, [
            _review_row(0, val=1.0, index=0),
            _review_row(1, val=0.0, index=1),
            _review_row(2, val=None, status="parse_error", index=2),
            _review_row(3, val=None, status="parse_error", index=3),
        ]),
        (1.00, [
            _review_row(0, val=1.0, index=0),
            _review_row(1, val=1.0, index=1),
            _review_row(2, val=1.0, index=2),
            _review_row(3, val=None, status="parse_error", index=3),
        ]),
        (1 / 3, [
            _review_row(0, val=0.0, index=0),
            _review_row(1, val=1.0, index=1),
            _review_row(2, val=0.0, index=2),
            _review_row(3, val=None, status="parse_error", index=3),
        ]),
    ]
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        idx = len(calls)
        calls.append(list(cmd))
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        score, rows = repeat_specs[idx]
        _write_evalscope_repeat_output(
            work_dir,
            benchmark="gpqa_diamond",
            model_id="test-model",
            metric_name="acc",
            score=score,
            item_rows=rows,
            stamp=f"20261220_12000{idx}",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    result = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_dir,
        tasks=["gpqa_diamond"], model_name="test-model", seed=7,
        gen_kwargs='{"max_tokens": 2048, "temperature": 0.6}',
        repeats=3, run=fake_run,
    )

    assert len(calls) == 3
    work_dirs = [Path(c[c.index("--work-dir") + 1]) for c in calls]
    assert [w.name for w in work_dirs] == ["repeat_01", "repeat_02", "repeat_03"]
    # Same dataset seed preserved across repeats
    assert all(c[c.index("--seed") + 1] == "7" for c in calls)

    expected_scores = [0.50, 1.00, 1 / 3]
    expected_mean = sum(expected_scores) / 3
    expected_std = statistics.stdev(expected_scores)

    assert result["repeats"] == 3
    assert result["completed_repeats"] == 3
    assert len(result["repeat_dirs"]) == 3
    assert len(result["repeat_elapsed_seconds"]) == 3

    rep_score_block = result["scores"]["gpqa_diamond"]
    assert rep_score_block["repeats"] == 3
    assert rep_score_block["completed_repeats"] == 3
    assert rep_score_block["repeat_scores"] == pytest.approx(expected_scores)
    assert rep_score_block["mean"] == pytest.approx(expected_mean)
    assert rep_score_block["std"] == pytest.approx(expected_std)
    assert rep_score_block["std_ddof"] == 1
    assert capability.report_score(rep_score_block) == pytest.approx(expected_mean)
    # Repeat 1 dropped item 2 (parse_error) while repeats 2 & 3 scored all 3 usable items:
    # per_repeat_items_read preserves each repeat's exact usable set rather than collapsing to the union!
    assert "items_read" not in rep_score_block
    assert rep_score_block["per_repeat_items_read"] == [
        ["default::0", "default::1"],
        ["default::0", "default::1", "default::2"],
        ["default::0", "default::1", "default::2"],
    ]

    summary = result["repeat_summary"]["gpqa_diamond"]
    assert summary["mean"] == pytest.approx(expected_mean)
    assert summary["std"] == pytest.approx(expected_std)
    assert summary["repeat_scores"] == pytest.approx(expected_scores)
    assert summary["metric"] == "acc"

    items_block = result["items"]["gpqa_diamond"]
    assert items_block["named"] == 4
    assert items_block["usable"] == 3
    assert items_block["repeats"] == 3
    per_item = items_block["per_item"]
    assert per_item["default::0"] == {
        "correct_count": 2, "usable_repeats": 3, "unusable_repeats": 0, "total_repeats": 3, "accuracy": pytest.approx(2 / 3),
    }
    assert per_item["default::1"] == {
        "correct_count": 2, "usable_repeats": 3, "unusable_repeats": 0, "total_repeats": 3, "accuracy": pytest.approx(2 / 3),
    }
    # Item 2 had 1 parse_error and 1 correct out of 2 usable -> 0.5, NOT 1/3!
    assert per_item["default::2"] == {
        "correct_count": 1, "usable_repeats": 2, "unusable_repeats": 1, "total_repeats": 3, "accuracy": pytest.approx(0.5),
    }
    assert per_item["default::3"] == {
        "correct_count": 0, "usable_repeats": 0, "unusable_repeats": 3, "total_repeats": 3, "accuracy": None,
    }
    assert items_block["unusable"]["default::2:repeat_01"] == "parse_error"
    assert items_block["unusable"]["default::3:repeat_01"] == "parse_error"
    assert items_block["unusable"]["default::3:repeat_02"] == "parse_error"
    assert items_block["unusable"]["default::3:repeat_03"] == "parse_error"

    # Disk readers return identical aggregated results from either out_dir or container dir
    disk_per_item = capability.per_item_scores(out_dir, "gpqa_diamond")
    assert disk_per_item == {
        "default::0": pytest.approx(2 / 3),
        "default::1": pytest.approx(2 / 3),
        "default::2": pytest.approx(0.5),
    }
    assert "default::3" not in disk_per_item
    disk_report = capability.evalscope_report(out_dir, "gpqa_diamond")
    assert disk_report["mean"] == pytest.approx(expected_mean)
    assert disk_report["std"] == pytest.approx(expected_std)
    assert capability.run_identity(out_dir, "gpqa_diamond")["repeats"] == 3


def test_run_agentic_evalscope_repeats_one_sets_std_none_with_clear_reason(tmp_path, monkeypatch):
    out_dir = tmp_path / "rep1"
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )

    def fake_run(cmd, **kwargs):
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        _write_evalscope_repeat_output(
            work_dir, benchmark="ifbench", model_id="m", metric_name="prompt_level_strict",
            score=0.75, item_rows=[
                _review_row(0, metric_name="prompt_level_strict", val=1.0, index=0),
                _review_row(1, metric_name="prompt_level_strict", val=0.0, index=1),
            ],
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    result = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_dir,
        tasks=["ifbench"], model_name="m", repeats=1, run=fake_run,
    )
    rep = result["scores"]["ifbench"]
    assert rep["repeats"] == 1 and rep["completed_repeats"] == 1
    assert rep["repeat_scores"] == [0.75]
    assert rep["mean"] == 0.75
    assert rep["std"] is None
    assert "1 repeat" in rep["std_read_as"]
    assert capability.per_item_scores(out_dir, "ifbench") == {"default::0": 1.0, "default::1": 0.0}


def test_repeats_with_sample_fraction_preserves_seed_and_scales_time_estimate(tmp_path, monkeypatch):
    out_dir = tmp_path / "sampled"
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    calls: list[list[str]] = []
    # started=100, rep1(100..110), rep2(110..120), rep3(120..130), end=130 -> total=30s
    ticks = iter([100.0, 100.0, 110.0, 110.0, 120.0, 120.0, 130.0, 130.0])
    monkeypatch.setattr("time.monotonic", lambda: next(ticks, 130.0))

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        snap = {
            "model_id": "m", "eval_type": "openai_api", "seed": 42, "limit": 0.2,
            "generation_config": {"max_tokens": 1024, "temperature": 0.6},
            "dataset_args": {"gpqa_diamond": {"shuffle": True}},
        }
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=0.5, item_rows=[_review_row(0, val=1.0), _review_row(1, val=0.0)],
            snapshot=snap,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    result = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_dir,
        tasks=["gpqa_diamond"], model_name="m", seed=42,
        sample_fractions={"gpqa_diamond": 0.2}, repeats=3, run=fake_run,
    )
    assert len(calls) == 3
    for c in calls:
        assert c[c.index("--seed") + 1] == "42"
        assert c[c.index("--limit") + 1] == "0.2"
        assert json.loads(c[c.index("--dataset-args") + 1])["gpqa_diamond"]["shuffle"] is True

    assert result["elapsed_seconds"] == 30.0
    assert result["repeat_elapsed_seconds"] == [10.0, 10.0, 10.0]
    assert result["sample"]["full_seconds_estimate"] == 150.0
    assert "3 repeats" in result["sample"]["full_seconds_estimate_read_as"]
    assert capability.run_sample(out_dir, "gpqa_diamond") == {
        "limit": 0.2, "shuffle": {"gpqa_diamond": True}, "seed": 42,
    }


def test_repeats_with_no_timestamp_and_subsequent_single_run_cleanup(tmp_path, monkeypatch):
    out_dir = tmp_path / "no_ts"
    # Pre-existing older timestamped run should be ignored and listed in runs_in_the_dir_not_read
    _write_evalscope_repeat_output(
        out_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
        score=0.1, item_rows=[_review_row(0, val=0.0)], stamp="20261101_000000",
    )
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    scores_iter = iter([0.6, 0.8])

    def fake_repeat(cmd, **kwargs):
        assert "--no-timestamp" in cmd
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        s = next(scores_iter)
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=s, item_rows=[_review_row(0, val=1.0 if s > 0.7 else 0.0)],
            stamp=None,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res_rep = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_dir,
        tasks=["gpqa_diamond"], model_name="m", no_timestamp=True, repeats=2, run=fake_repeat,
    )
    assert res_rep["layout_flag_applied"] is True
    assert res_rep["run_dir"] == str(out_dir)
    assert res_rep["runs_in_the_dir_not_read"] == ["20261101_000000"]
    assert (out_dir / capability.EVALSCOPE_REPEATS_FILE).is_file()
    assert capability.per_item_scores(out_dir, "gpqa_diamond", no_timestamp=True) == {"default::0": 0.5}

    # Now a subsequent single run with --no-timestamp clears the stale evalscope_repeats.json
    def fake_single(cmd, **kwargs):
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=0.9, item_rows=[_review_row(0, val=1.0)], stamp=None,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res_single = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_dir,
        tasks=["gpqa_diamond"], model_name="m", no_timestamp=True, repeats=None, run=fake_single,
    )
    assert res_single["repeats"] is None
    assert not (out_dir / capability.EVALSCOPE_REPEATS_FILE).exists()
    assert capability.per_item_scores(out_dir, "gpqa_diamond", no_timestamp=True) == {"default::0": True}


def test_repeats_failure_on_middle_repeat_or_partial_reports_leaves_no_record(tmp_path, monkeypatch):
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    # 1) Non-zero exit on repeat 2/3
    out1 = tmp_path / "fail_exit"
    attempt = 0

    def fail_second(cmd, **kwargs):
        nonlocal attempt
        attempt += 1
        if attempt == 2:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="oom")
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=0.5, item_rows=[_review_row(0, val=1.0)],
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="repeat 2/3 failed"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out1,
            tasks=["gpqa_diamond"], model_name="m", repeats=3, run=fail_second,
        )
    assert not (out1 / "agentic_evalscope.json").exists()
    assert not list(out1.rglob(capability.EVALSCOPE_REPEATS_FILE))

    # 2) Mock eval_type on repeat 2/2
    out2 = tmp_path / "fail_mock"
    attempt2 = 0

    def mock_second(cmd, **kwargs):
        nonlocal attempt2
        attempt2 += 1
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=0.5, item_rows=[_review_row(0, val=1.0)],
            snapshot={"model_id": "m", "eval_type": "mock" if attempt2 == 2 else "openai_api"},
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="repeat 2/2 answered through"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out2,
            tasks=["gpqa_diamond"], model_name="m", repeats=2, run=mock_second,
        )
    assert not (out2 / "agentic_evalscope.json").exists()

    # 3) Partial report (repeat 1 writes report, repeat 2 writes none) -> refused & cleans up repeat meta
    out3 = tmp_path / "fail_partial"
    attempt3 = 0

    def partial_second(cmd, **kwargs):
        nonlocal attempt3
        attempt3 += 1
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        if attempt3 == 1:
            _write_evalscope_repeat_output(
                work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
                score=0.5, item_rows=[_review_row(0, val=1.0)],
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="produced 1 report\\(s\\) for repeats=2"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out3,
            tasks=["gpqa_diamond"], model_name="m", repeats=2, run=partial_second,
        )
    assert not (out3 / "agentic_evalscope.json").exists()
    assert not list(out3.rglob(capability.EVALSCOPE_REPEATS_FILE))


def test_repeats_with_scicode_aggregates_problem_and_subproblem_fractions_and_guards_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    out_dir = tmp_path / "scicode_rep"
    rep_rows = [
        [_scicode_row("p1", {"s1": ("executed", True), "s2": ("executed", True)}, True)],
        [_scicode_row("p1", {"s1": ("executed", True), "s2": ("test_failed", False)}, False)],
    ]
    idx = 0

    def fake_scicode(cmd, **kwargs):
        nonlocal idx
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        _write_evalscope_repeat_output(
            work_dir, benchmark="scicode", model_id="m", metric_name="main_problem_pass_rate",
            score=1.0 if idx == 0 else 0.0, item_rows=rep_rows[idx],
        )
        idx += 1
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_dir,
        tasks=["scicode"], model_name="m", sandbox={"enabled": True, "engine": "docker"},
        repeats=2, run=fake_scicode,
    )
    assert res["scores"]["scicode"]["mean"] == pytest.approx(0.5)
    assert res["scores"]["scicode"]["std"] == pytest.approx(statistics.stdev([1.0, 0.0]))
    assert capability.per_item_scores(out_dir, "scicode") == {"p1": pytest.approx(0.5)}
    assert capability.subproblem_scores(out_dir, "scicode") == {
        "p1:s1": pytest.approx(1.0),
        "p1:s2": pytest.approx(0.5),
    }

    # Sandbox failing to execute ANY subproblem on repeat 2 is refused (issue #668 + #920)
    out_bad = tmp_path / "scicode_bad"
    bad_idx = 0

    def bad_sandbox(cmd, **kwargs):
        nonlocal bad_idx
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        rows = (
            [_scicode_row("p1", {"s1": ("executed", True)}, True)]
            if bad_idx == 0
            else [_scicode_row("p1", {"s1": ("not_executed", False)}, False)]
        )
        _write_evalscope_repeat_output(
            work_dir, benchmark="scicode", model_id="m", metric_name="main_problem_pass_rate",
            score=1.0 if bad_idx == 0 else 0.0, item_rows=rows,
        )
        bad_idx += 1
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="sandbox ran none.*repeat 2/2"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out_bad,
            tasks=["scicode"], model_name="m", sandbox={"enabled": True, "engine": "docker"},
            repeats=2, run=bad_sandbox,
        )


def test_cli_agentic_evalscope_repeats_writes_manifest_and_side_record(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"expert_reasoning": {"enabled": True}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="org/base", config="agentic")
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    rep_scores = [0.60, 0.70, 0.65]
    call_idx = 0

    def fake_run(cmd, **kwargs):
        nonlocal call_idx
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        s = rep_scores[call_idx]
        call_idx += 1
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="org/base", metric_name="acc",
            score=s, item_rows=[_review_row(0, val=1.0), _review_row(1, val=0.0)],
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = cli.main([
        "agentic", "--model", "org/base", "--run-dir", str(run_dir),
        "--runner", "evalscope", "--side", "base", "--tasks", "gpqa_diamond",
        "--config-root", str(root), "--repeats", "3", "--seed", "0",
    ])
    assert code == 0
    event = load_manifest(run_dir)["events"][-1]
    assert event["status"] == "ok"
    assert event["details"]["repeats"] == 3
    assert event["details"]["completed_repeats"] == 3
    assert event["details"]["repeat_summary"]["gpqa_diamond"]["mean"] == pytest.approx(0.65)
    assert event["details"]["repeat_summary"]["gpqa_diamond"]["std"] == pytest.approx(statistics.stdev(rep_scores))

    rec = json.loads((run_dir / "agentic" / "base" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert rec["repeats"] == 3 and rec["completed_repeats"] == 3
    assert rec["scores"]["gpqa_diamond"]["repeat_scores"] == pytest.approx(rep_scores)


# ---------------------------------------------------------------------------
# 3. Paired comparison (compare(), paired_compare.py, noise.py) + parity
# ---------------------------------------------------------------------------


def _build_repeated_side(
    side_dir: Path,
    *,
    benchmark: str,
    metric_name: str,
    per_repeat_item_correct: list[list[bool | None]],
    model_id: str,
    monkeypatch,
) -> dict:
    """Run capability.run_agentic with a fake subprocess for a list of per-repeat item outcomes."""
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    repeats = len(per_repeat_item_correct)
    idx = 0

    def fake_run(cmd, **kwargs):
        nonlocal idx
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        outcomes = per_repeat_item_correct[idx]
        idx += 1
        rows = []
        usable_vals = []
        for item_i, outcome in enumerate(outcomes):
            if outcome is None:
                rows.append(_review_row(item_i, metric_name=metric_name, val=None, status="parse_error", index=item_i))
            else:
                v = 1.0 if outcome else 0.0
                usable_vals.append(v)
                rows.append(_review_row(item_i, metric_name=metric_name, val=v, status="success", index=item_i))
        score = sum(usable_vals) / len(usable_vals)
        _write_evalscope_repeat_output(
            work_dir, benchmark=benchmark, model_id=model_id, metric_name=metric_name,
            score=score, item_rows=rows, report_num=len(usable_vals),
            stamp=f"20261220_12000{idx}",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", side_dir,
        tasks=[benchmark], model_name=model_id, repeats=repeats, run=fake_run,
    )


def test_compare_pairs_per_item_accuracy_fractions_and_computes_bootstrap_ci(tmp_path, monkeypatch):
    # 10 items, 4 repeats: edited consistently improves accuracy fractions across items
    base_outcomes = [
        [True, False, False, False, False, False, False, True, False, False],
        [True, False, True,  False, False, False, False, False, False, False],
        [False, False, False, True, False, False, False, True, False, False],
        [True, False, False, False, False, False, False, False, False, False],
    ]
    edited_outcomes = [
        [True, True,  True,  True,  True,  False, True,  True,  True,  False],
        [True, True,  True,  True,  True,  True,  True,  True,  False, False],
        [True, False, True,  True,  True,  True,  True,  True,  True,  False],
        [True, True,  True,  True,  False, True,  True,  True,  True,  False],
    ]
    base_dir = tmp_path / "base"
    edited_dir = tmp_path / "edited"
    base_rec = _build_repeated_side(
        base_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=base_outcomes, model_id="base", monkeypatch=monkeypatch,
    )
    edited_rec = _build_repeated_side(
        edited_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=edited_outcomes, model_id="edited", monkeypatch=monkeypatch,
    )

    comp = capability.compare(
        base_rec, edited_rec, base_dir=base_dir, edited_dir=edited_dir, seed=0, n_resamples=500,
    )
    delta = comp["deltas"]["gpqa_diamond"]
    assert delta["repeats"] == 4
    assert delta["method"] == "bootstrap_ci"
    assert delta["n_pairs"] == 10
    assert delta["before_std"] == pytest.approx(base_rec["scores"]["gpqa_diamond"]["std"])
    assert delta["after_std"] == pytest.approx(edited_rec["scores"]["gpqa_diamond"]["std"])
    assert delta["before_repeat_scores"] == pytest.approx(base_rec["scores"]["gpqa_diamond"]["repeat_scores"])
    assert delta["after_repeat_scores"] == pytest.approx(edited_rec["scores"]["gpqa_diamond"]["repeat_scores"])
    assert delta["paired_delta_pp"] == pytest.approx(delta["delta_pp"])
    assert delta["ci_95_pp"] is not None
    assert delta["ci_95_pp"][0] > 0.0 and delta["ci_95_pp"][1] > delta["ci_95_pp"][0]
    assert delta["decidable"] is True


def test_compare_refuses_mismatched_repeat_counts(tmp_path, monkeypatch):
    # Case 1: repeats=3 vs repeats=5 (with on-disk dirs)
    b3_dir = tmp_path / "b3"
    e5_dir = tmp_path / "e5"
    b3 = _build_repeated_side(
        b3_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, False], [False, True], [True, True]],
        model_id="base", monkeypatch=monkeypatch,
    )
    e5 = _build_repeated_side(
        e5_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, True]] * 5,
        model_id="edited", monkeypatch=monkeypatch,
    )
    comp = capability.compare(b3, e5, base_dir=b3_dir, edited_dir=e5_dir, seed=0, n_resamples=100)
    d = comp["deltas"]["gpqa_diamond"]
    assert d["delta_pp"] is None
    assert "repeat counts" in d["delta_not_read"]
    assert d["ci_95_pp"] is None
    assert d["method"] is None
    assert d["decidable"] is None
    assert d["repeats"] == {"before": 3, "after": 5}
    assert "gpqa_diamond" in comp["not_decided_tasks"]

    # Case 2: repeats=3 vs unrepeated (repeats=None)
    single_dir = tmp_path / "single"
    _write_evalscope_repeat_output(
        single_dir, benchmark="gpqa_diamond", model_id="edited", metric_name="acc",
        score=0.5, item_rows=[_review_row(0, val=1.0), _review_row(1, val=0.0)],
    )
    single_rec = {"tasks": ["gpqa_diamond"], "repeats": None,
                  "scores": {"gpqa_diamond": capability.evalscope_report(single_dir, "gpqa_diamond")}}
    comp2 = capability.compare(b3, single_rec, base_dir=b3_dir, edited_dir=single_dir, seed=0, n_resamples=100)
    d2 = comp2["deltas"]["gpqa_diamond"]
    assert d2["delta_pp"] is None and d2["ci_95_pp"] is None and d2["method"] is None
    assert d2["repeats"] == {"before": 3, "after": 1}

    # Case 3: repeats=3 vs repeats=1 without dirs
    r1 = _build_repeated_side(
        tmp_path / "r1", benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, False]], model_id="edited", monkeypatch=monkeypatch,
    )
    comp3 = capability.compare(b3, r1, seed=0, n_resamples=100)
    d3 = comp3["deltas"]["gpqa_diamond"]
    assert d3["delta_pp"] is None and d3["ci_95_pp"] is None and d3["repeats"] == {"before": 3, "after": 1}

    # Case 4: Corrupt evalscope_repeats.json on disk is cleanly refused without crashing compare()
    corrupt_dir = tmp_path / "corrupt"
    c_run = corrupt_dir / "20261220_120000"
    c_run.mkdir(parents=True)
    (c_run / capability.EVALSCOPE_REPEATS_FILE).write_text("{not json", encoding="utf-8")
    comp4 = capability.compare(b3, b3, base_dir=b3_dir, edited_dir=corrupt_dir, seed=0, n_resamples=100)
    d4 = comp4["deltas"]["gpqa_diamond"]
    assert d4["delta_pp"] is None and d4["ci_95_pp"] is None


def test_paired_compare_script_and_noise_support_repeats_and_reject_mismatch(tmp_path, monkeypatch):
    b_dir = tmp_path / "pc_base"
    e_same_dir = tmp_path / "pc_edited_same"
    e_diff_dir = tmp_path / "pc_edited_diff"
    _build_repeated_side(
        b_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[
            [True, False, False, False],
            [False, False, True, False],
            [True, False, False, False],
        ],
        model_id="base", monkeypatch=monkeypatch,
    )
    _build_repeated_side(
        e_same_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[
            [True, True, True, False],
            [True, True, True, True],
            [True, True, False, True],
        ],
        model_id="edited", monkeypatch=monkeypatch,
    )
    _build_repeated_side(
        e_diff_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, True, True, True]] * 2,
        model_id="edited", monkeypatch=monkeypatch,
    )

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    pc = importlib.import_module("paired_compare")
    out_json = tmp_path / "paired.json"
    monkeypatch.setattr(
        sys, "argv",
        ["paired_compare.py", "--base-dir", str(b_dir),
         "--arm", f"same={e_same_dir}", "--arm", f"diff={e_diff_dir}",
         "--tasks", "gpqa_diamond", "--n-resamples", "200", "--out", str(out_json)],
    )
    pc.main()
    rows = {r["arm"]: r["gpqa_diamond"] for r in json.loads(out_json.read_text(encoding="utf-8"))["rows"]}
    assert "error" not in rows["same"]
    assert rows["same"]["repeats"] == 3
    assert rows["same"]["ci_95_pp"] is not None
    assert "mcnemar_exact_p" not in rows["same"]
    assert "accuracy fraction across repeats" in rows["same"]["exact_test"]
    assert "error" in rows["diff"] and "repeat count" in rows["diff"]["error"]

    # noise.py tracks repeats as a condition and disables binary binomial floor for repeats > 1
    assert "repeats" in CONDITION_FIELDS
    assert conditions_mismatch({"conditions": {"repeats": 3}}, {"repeats": 5})
    assert conditions_mismatch({"conditions": {"repeats": 3}}, {"repeats": 3}) == []
    nr = task_repeat(
        "gpqa_diamond",
        {"default::0": 2 / 3, "default::1": 1 / 3},
        {"default::0": 1.0, "default::1": 1 / 3},
        conditions={"repeats": 3},
    )
    assert nr["sampling_floor_pp"] is None and "sampling_floor_not_applicable" in nr


# ---------------------------------------------------------------------------
# 4. Publish, Hub Card (EN & JA), Report, and Commercial API Reference Parity
# ---------------------------------------------------------------------------


def _setup_publish_run(
    run_dir: Path,
    *,
    base_repeats: int | None,
    edited_repeats: int | None,
    base_scores: list[float],
    edited_scores: list[float],
    task: str = "gpqa_diamond",
    metric_name: str = "acc",
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (artifacts / "model.safetensors").write_bytes(b"weights")
    manifest = init_manifest(run_dir, model="org/base", config="edit", seed=0)
    manifest["provenance"] = {"source": "org/base", "revision": BASE_REV}
    manifest["edit"] = {"arm": "ours", "rank": 4, "alpha_attn": 0.5, "alpha_mlp": 0.5}
    append_event(run_dir, manifest, "edit", status="ok", arm="ours", rank=4, alpha_attn=0.5, alpha_mlp=0.5)
    append_event(run_dir, manifest, "save", status="ok", model="org/base", resolved_revision=BASE_REV,
                 hashes={"model.safetensors": "a" * 64})

    def _side_report(scores_list: list[float], rep: int | None) -> dict:
        mean_val = sum(scores_list) / len(scores_list)
        if rep is not None:
            sd_val = statistics.stdev(scores_list) if len(scores_list) >= 2 else None
            return {
                "name": task,
                "primary_metric_identity": {"name": metric_name},
                "repeats": rep,
                "completed_repeats": rep,
                "repeat_scores": scores_list,
                "mean": mean_val,
                "std": sd_val,
                "std_ddof": 1,
                "metrics": [{
                    "name": metric_name, "score": mean_val, "mean": mean_val, "std": sd_val,
                    "std_ddof": 1, "repeat_scores": scores_list, "repeats": rep,
                    "completed_repeats": rep, "num": 198,
                }],
            }
        return {
            "name": task,
            "primary_metric_identity": {"name": metric_name},
            "metrics": [{"name": metric_name, "score": mean_val, "num": 198}],
        }

    for side, model, scores_list, rep in (
        ("base", "org/base", base_scores, base_repeats),
        ("edited", str(artifacts), edited_scores, edited_repeats),
    ):
        rec_id = f"{side}-rec"
        rec_path = run_dir / "agentic" / side / "agentic_evalscope.json"
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        rec_payload = {
            "record_id": rec_id,
            "side": side,
            "runner": "evalscope",
            "harness": "evalscope",
            "harness_version": "1.15.1",
            "repeats": rep,
            **({"completed_repeats": rep} if rep is not None else {}),
            "scores": {task: _side_report(scores_list, rep)},
        }
        write_json(rec_path, rec_payload)
        srv_args = ["--max-model-len", "32768"] + (["--revision", BASE_REV] if side == "base" else [])
        append_event(
            run_dir, manifest, "agentic", status="ok",
            record_id=rec_id,
            runner="evalscope", harness="evalscope", harness_version="1.15.1",
            side=side, model=model,
            model_path=str(artifacts.resolve()) if side == "edited" else None,
            server={"model_id": model, "args": srv_args},
            tasks=[task], seed=0, gen_kwargs='{"max_tokens": 1024, "temperature": 0.6}',
            harness_args=[],
            repeats=rep,
            **({"completed_repeats": rep} if rep is not None else {}),
        )
    return load_manifest(run_dir)


def test_hub_card_en_ja_and_report_show_repeats_and_std_when_matched(tmp_path):
    run_dir = tmp_path / "matched_run"
    base_scores = [0.60, 0.62, 0.64, 0.61, 0.63]
    edited_scores = [0.66, 0.68, 0.70, 0.69, 0.67]
    manifest = _setup_publish_run(
        run_dir, base_repeats=5, edited_repeats=5,
        base_scores=base_scores, edited_scores=edited_scores,
    )
    ja_path, en_path, base_read, _ = publish.write_cards(
        run_dir, manifest, "org/derived", "ours",
        {"license": "apache-2.0", "written_on_card": True},
        {"model.safetensors": "a" * 64}, [], None,
    )
    assert base_read["evidence"]["agentic"]["read_as"] == {"evalscope": "shown"}
    ja = ja_path.read_text(encoding="utf-8")
    en = en_path.read_text(encoding="utf-8")

    b_sd = statistics.stdev(base_scores) * 100
    e_sd = statistics.stdev(edited_scores) * 100
    assert f"| GPQA Diamond (CoT, evalscope)（5回平均） | 62.0% ± {b_sd:.1f}% | 68.0% ± {e_sd:.1f}% | +6.0 |" in ja
    assert "5 回繰り返して測った平均±標本標準偏差（ddof=1）" in ja
    assert f"| GPQA Diamond (CoT, evalscope) (5 repeats) | 62.0% ± {b_sd:.1f}% | 68.0% ± {e_sd:.1f}% | +6.0 |" in en
    assert "mean ± sample SD (ddof=1) across 5 repeats" in en

    # report.py renders Agentic evaluation section with repeats and mean ± std
    rep_md = report.render_model_card(run_dir)
    assert "## Agentic evaluation" in rep_md
    assert f"| `gpqa_diamond` (5 repeats) | 62.00% ± {b_sd:.2f}% | 68.00% ± {e_sd:.2f}% | +6.00pp |" in rep_md


@pytest.mark.parametrize(("b_rep", "e_rep", "b_scores", "e_scores"), [
    (3, 5, [0.60, 0.62, 0.64], [0.66, 0.68, 0.70, 0.69, 0.67]),
    (5, None, [0.60, 0.62, 0.64, 0.61, 0.63], [0.68]),
    (None, 5, [0.62], [0.66, 0.68, 0.70, 0.69, 0.67]),
    (1, 5, [0.62], [0.66, 0.68, 0.70, 0.69, 0.67]),
])
def test_hub_card_and_report_never_place_mismatched_repeat_counts_side_by_side(
    tmp_path, b_rep, e_rep, b_scores, e_scores,
):
    run_dir = tmp_path / f"mismatch_{b_rep}_{e_rep}"
    manifest = _setup_publish_run(
        run_dir, base_repeats=b_rep, edited_repeats=e_rep,
        base_scores=b_scores, edited_scores=e_scores,
    )
    ev = publish.agentic_evidence(run_dir, manifest, "org/base", BASE_REV)
    assert ev["rows"] == []
    assert "repeat count" in ev["read_as"]["evalscope"]

    ja_path, en_path, _, _ = publish.write_cards(
        run_dir, manifest, "org/derived", "ours",
        {"license": "apache-2.0", "written_on_card": True},
        {"model.safetensors": "a" * 64}, [], None,
    )
    assert "GPQA Diamond (CoT, evalscope)" not in ja_path.read_text(encoding="utf-8")
    assert "GPQA Diamond (CoT, evalscope)" not in en_path.read_text(encoding="utf-8")

    rep_md = report.render_model_card(run_dir)
    assert "| `gpqa_diamond`" not in rep_md
    assert "Excluded agentic comparisons" in rep_md
    assert "repeat count" in rep_md


def test_report_and_hub_card_capability_delta_handling_for_repeats(tmp_path):
    run_dir = tmp_path / "cap_rep"
    manifest = init_manifest(run_dir, model="org/base", config="edit", seed=0)
    cap_path = run_dir / "eval" / "capability" / "capability.json"
    cap_path.parent.mkdir(parents=True, exist_ok=True)
    cap_payload = {
        "tasks": ["gpqa_diamond", "ifbench"],
        "m_tests": 1,
        "deltas": {
            "gpqa_diamond": {
                "before": 0.62, "after": 0.68, "delta_pp": 6.0,
                "repeats": 5, "before_std": 0.02, "after_std": 0.015,
                "method": "bootstrap_ci", "ci_95_pp": [2.0, 10.0], "ci_corrected_pp": [2.0, 10.0],
                "n_pairs": 198, "decidable": True,
            },
            "ifbench": {
                "before": 0.50, "after": 0.55, "delta_pp": None,
                "delta_not_read": "the sides measured ifbench with different repeat counts (3 before, 5 after)",
                "repeats": {"before": 3, "after": 5},
                "method": None, "ci_95_pp": None, "ci_read_as": "different repeat counts",
                "decidable": None, "decided_on": "not decided: different repeat counts",
            },
        },
    }
    write_json(cap_path, cap_payload)
    append_event(run_dir, manifest, "capability", status="ok")

    rep_md = report.render_model_card(run_dir)
    assert "0.6200 ± 0.0200 -> 0.6800 ± 0.0150 (repeats=5" in rep_md
    assert "**capability.capability ifbench**: not compared (repeats=3 vs 5" in rep_md

    en_card = hub_card.render(
        "en", title="m", metadata="---\n---", manifest=manifest, arm=None,
        refusal=None, capability=cap_payload, weights={}, records=[], license={}, base_card=None,
    )
    assert "| GPQA Diamond (CoT, evalscope) (5 repeats) | 62.0% ± 2.0% | 68.0% ± 1.5% | +6.0 |" in en_card
    assert "| IFBench" not in en_card


def test_reference_condition_parity_and_provider_evalscope_repeats(tmp_path, monkeypatch):
    base_det = {
        "runner": "evalscope", "harness": "evalscope", "harness_version": "1.15.1",
        "tasks": ["gpqa_diamond"], "seed": 0,
        "gen_kwargs": '{"max_tokens": 1024, "temperature": 0.6}',
        "repeats": 3, "completed_repeats": 3,
    }
    ref_det = {
        **base_det,
        "sampling": {"sent_per_request": {"max_tokens": 1024, "temperature": 0.6}, "notes": []},
    }
    assert api_provider.reference_condition_parity(ref_det, base_det, kind="agentic")["matched"] is True

    # Different repeat counts -> excluded
    for ref_rep, loc_rep in ((3, 5), (3, None), (None, 3), (1, 3)):
        r = {**ref_det, "repeats": ref_rep}
        l = {**base_det, "repeats": loc_rep}
        if ref_rep is None:
            r.pop("completed_repeats", None)
        else:
            r["completed_repeats"] = ref_rep
        if loc_rep is None:
            l.pop("completed_repeats", None)
        else:
            l["completed_repeats"] = loc_rep
        verdict = api_provider.reference_condition_parity(r, l, kind="agentic")
        assert verdict["matched"] is False
        assert "repeats differs" in verdict["read_as"]

    # End-to-end commercial provider CLI run with --repeats 3 + reference card/report display
    run_dir = tmp_path / "ref_run"
    manifest = _setup_publish_run(
        run_dir, base_repeats=3, edited_repeats=3,
        base_scores=[0.60, 0.62, 0.64], edited_scores=[0.66, 0.68, 0.70],
    )
    root = _config_root(tmp_path, {"expert_reasoning": {"enabled": True}})
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-value-1234567890")
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    ref_scores = [0.80, 0.84, 0.82]
    idx = 0

    def fake_ref_run(cmd, **kwargs):
        nonlocal idx
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        s = ref_scores[idx]
        idx += 1
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="gpt-4o-2024-11-20", metric_name="acc",
            score=s, item_rows=[_review_row(0, val=1.0), _review_row(1, val=0.0)],
            response_model="gpt-4o-2024-11-20",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_ref_run)
    code = cli.main([
        "agentic", "--model", "gpt-4o-2024-11-20", "--run-dir", str(run_dir),
        "--runner", "evalscope", "--provider", "openai", "--side", "reference",
        "--tasks", "gpqa_diamond", "--config-root", str(root),
        "--gen-kwargs", '{"max_tokens": 1024, "temperature": 0.6}',
        "--seed", "0", "--repeats", "3",
    ])
    assert code == 0
    manifest_after = load_manifest(run_dir)
    ref_ev = publish.reference_evidence(run_dir, manifest_after, None)
    assert len(ref_ev["rows"]) == 1, ref_ev
    assert ref_ev["rows"][0]["repeats"] == 3
    assert ref_ev["rows"][0]["std"] == pytest.approx(statistics.stdev(ref_scores))
    assert ref_ev["rows"][0]["score"] == pytest.approx(0.82)

    ja_path, en_path, _, _ = publish.write_cards(
        run_dir, manifest_after, "org/derived", "ours",
        {"license": "apache-2.0", "written_on_card": True},
        {"model.safetensors": "a" * 64}, [], None,
    )
    ref_sd = statistics.stdev(ref_scores) * 100
    assert f"GPQA Diamond (CoT, evalscope) (3 repeats) | `openai/gpt-4o-2024-11-20` | 82.0% ± {ref_sd:.1f}%" in en_path.read_text(encoding="utf-8")
    assert f"GPQA Diamond (CoT, evalscope)（3回平均） | `openai/gpt-4o-2024-11-20` | 82.0% ± {ref_sd:.1f}%" in ja_path.read_text(encoding="utf-8")
    rep_md = report.render_model_card(run_dir)
    assert f"| `gpqa_diamond` (3 repeats) | `openai/gpt-4o-2024-11-20` | 82.00% ± {ref_sd:.2f}% |" in rep_md


def test_failed_or_interrupted_repeat_run_does_not_displace_previous_successful_run(tmp_path, monkeypatch):
    """Codex review round 1 regression: a failed or interrupted repeated run must stage outside the
    timestamped run layout and clean up on failure so it never displaces existing evidence."""
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )

    # 1) Default (timestamped) layout: preceding successful run stays latest after failure & interrupt.
    out_ts = tmp_path / "out_ts"
    first = _build_repeated_side(
        out_ts, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, False], [True, True]],
        model_id="m", monkeypatch=monkeypatch,
    )
    first_run_dir = Path(first["run_dir"])
    assert first_run_dir.is_dir() and ".evalscope-repeats-" not in str(first_run_dir)
    assert all(Path(p).is_dir() and ".evalscope-repeats-" not in p for p in first["repeat_dirs"])
    assert Path(first["items"]["gpqa_diamond"]["rows_named_by"]).is_file()
    assert ".evalscope-repeats-" not in first["items"]["gpqa_diamond"]["rows_named_by"]

    # Second run fails on repeat 2/3
    seen = 0

    def fail_mid(cmd, **kwargs):
        nonlocal seen
        seen += 1
        if seen == 2:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=0.0, item_rows=[_review_row(0, val=0.0), _review_row(1, val=0.0)],
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="repeat 2/3 failed"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out_ts,
            tasks=["gpqa_diamond"], model_name="m", repeats=3, run=fail_mid,
        )
    # Third run interrupted by KeyboardInterrupt on repeat 2/3
    seen_int = 0

    def interrupt_mid(cmd, **kwargs):
        nonlocal seen_int
        seen_int += 1
        if seen_int == 2:
            raise KeyboardInterrupt
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=0.0, item_rows=[_review_row(0, val=0.0), _review_row(1, val=0.0)],
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(KeyboardInterrupt):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out_ts,
            tasks=["gpqa_diamond"], model_name="m", repeats=3, run=interrupt_mid,
        )

    # No leftover staging dirs and no new timestamped dir displaced the preceding successful run
    assert not list(out_ts.glob(".evalscope-repeats-*"))
    assert capability.resolve_run_dir(out_ts, False)["run_dir"] == first_run_dir
    assert capability.evalscope_report(out_ts, "gpqa_diamond")["mean"] == pytest.approx(0.75)
    assert capability.per_item_scores(out_ts, "gpqa_diamond") == {"default::0": 1.0, "default::1": 0.5}
    saved = json.loads((out_ts / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert saved["run_dir"] == str(first_run_dir)

    # 2) --no-timestamp layout: preceding successful repeated run stays intact after mid-run failure.
    out_nots = tmp_path / "out_nots"
    s_iter = iter([0.5, 1.0])

    def ok_nots(cmd, **kwargs):
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        s = next(s_iter)
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=s, item_rows=[_review_row(0, val=1.0), _review_row(1, val=1.0 if s == 1.0 else 0.0)],
            stamp=None,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    first_nots = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_nots,
        tasks=["gpqa_diamond"], model_name="m", no_timestamp=True, repeats=2, run=ok_nots,
    )
    assert first_nots["run_dir"] == str(out_nots)
    assert all(Path(p).is_dir() and ".evalscope-repeats-" not in p for p in first_nots["repeat_dirs"])

    seen_nots = 0

    def fail_nots(cmd, **kwargs):
        nonlocal seen_nots
        seen_nots += 1
        if seen_nots == 2:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="failed")
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=0.0, item_rows=[_review_row(0, val=0.0), _review_row(1, val=0.0)],
            stamp=None,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="repeat 2/3 failed"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out_nots,
            tasks=["gpqa_diamond"], model_name="m", no_timestamp=True, repeats=3, run=fail_nots,
        )

    assert not list(out_nots.glob(".evalscope-repeats-*"))
    assert capability.evalscope_report(out_nots, "gpqa_diamond", no_timestamp=True)["mean"] == pytest.approx(0.75)
    assert capability.per_item_scores(out_nots, "gpqa_diamond", no_timestamp=True) == {
        "default::0": 1.0, "default::1": 0.5,
    }


def test_no_timestamp_promotion_rolls_back_atomically_if_record_write_fails(tmp_path, monkeypatch):
    """Codex review round 2 [P1] regression: if writing agentic_evalscope.json fails after replacing
    evalscope_repeats.json under --no-timestamp, rollback must restore the previous manifest and keep
    the previous repeat directories completely intact."""
    from ablator import manifest as manifest_mod

    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    out_dir = tmp_path / "rollback_nots"
    first_scores = iter([0.5, 1.0])

    def run_first(cmd, **kwargs):
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        s = next(first_scores)
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=s, item_rows=[_review_row(0, val=1.0), _review_row(1, val=1.0 if s == 1.0 else 0.0)],
            stamp=None,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    first = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_dir,
        tasks=["gpqa_diamond"], model_name="m", no_timestamp=True, repeats=2, run=run_first,
    )
    prev_meta_bytes = (out_dir / capability.EVALSCOPE_REPEATS_FILE).read_bytes()
    prev_batch_dirs = {p.name for p in out_dir.glob("repeats_*")}
    assert len(prev_batch_dirs) == 1

    # Inject a disk-write error specifically when writing agentic_evalscope.json during the second run
    real_write_json = manifest_mod.write_json

    def failing_write_json(path, data, **kwargs):
        if Path(path).name == "agentic_evalscope.json":
            raise OSError("simulated disk full")
        return real_write_json(path, data, **kwargs)

    monkeypatch.setattr(manifest_mod, "write_json", failing_write_json)
    second_scores = iter([0.0, 0.0, 0.0])

    def run_second(cmd, **kwargs):
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        s = next(second_scores)
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=s, item_rows=[_review_row(0, val=0.0), _review_row(1, val=0.0)],
            stamp=None,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(OSError, match="simulated disk full"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out_dir,
            tasks=["gpqa_diamond"], model_name="m", no_timestamp=True, repeats=3, run=run_second,
        )

    # Previous manifest, repeat dirs, scores, and agentic_evalscope.json are 100% restored and intact!
    assert (out_dir / capability.EVALSCOPE_REPEATS_FILE).read_bytes() == prev_meta_bytes
    assert {p.name for p in out_dir.glob("repeats_*")} == prev_batch_dirs
    assert not list(out_dir.glob(".evalscope-repeats-*"))
    assert capability.evalscope_report(out_dir, "gpqa_diamond", no_timestamp=True)["mean"] == pytest.approx(0.75)
    assert capability.per_item_scores(out_dir, "gpqa_diamond", no_timestamp=True) == {
        "default::0": 1.0, "default::1": 0.5,
    }
    saved = json.loads((out_dir / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert saved["repeat_dirs"] == first["repeat_dirs"]

    # When a subsequent run DOES succeed, old batch dir is cleaned up and only the new batch dir remains.
    monkeypatch.setattr(manifest_mod, "write_json", real_write_json)
    third_scores = iter([0.2, 0.4, 0.6])

    def run_third(cmd, **kwargs):
        work_dir = Path(cmd[cmd.index("--work-dir") + 1])
        s = next(third_scores)
        _write_evalscope_repeat_output(
            work_dir, benchmark="gpqa_diamond", model_id="m", metric_name="acc",
            score=s, item_rows=[_review_row(0, val=1.0 if s > 0.3 else 0.0)],
            stamp=None,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    third = capability.run_agentic(
        "evalscope", "http://127.0.0.1:8000/v1", out_dir,
        tasks=["gpqa_diamond"], model_name="m", no_timestamp=True, repeats=3, run=run_third,
    )
    assert third["scores"]["gpqa_diamond"]["mean"] == pytest.approx(0.4)
    new_batch_dirs = {p.name for p in out_dir.glob("repeats_*")}
    assert len(new_batch_dirs) == 1 and new_batch_dirs != prev_batch_dirs


def test_repeated_run_with_zero_reports_is_rejected_and_does_not_displace_prior_run(tmp_path, monkeypatch):
    """Codex review round 2 [P2] regression: when every repeat exits 0 but writes no report for a
    requested benchmark, the incomplete measurement must be refused instead of promoted."""
    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )
    out_dir = tmp_path / "zero_reports"
    prior = _build_repeated_side(
        out_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, False], [True, True]],
        model_id="m", monkeypatch=monkeypatch,
    )
    prior_run_dir = Path(prior["run_dir"])

    # Every repeat exits 0 without writing any report JSON
    def silent_noop(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="produced 0 report\\(s\\) for repeats=3"):
        capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out_dir,
            tasks=["gpqa_diamond"], model_name="m", repeats=3, run=silent_noop,
        )

    assert not list(out_dir.glob(".evalscope-repeats-*"))
    assert capability.resolve_run_dir(out_dir, False)["run_dir"] == prior_run_dir
    assert capability.evalscope_report(out_dir, "gpqa_diamond")["mean"] == pytest.approx(0.75)
    # Querying a benchmark not listed in evalscope_repeats.json still returns {}
    assert capability.evalscope_report(out_dir, "ifbench") == {}


@pytest.mark.parametrize("bad_side", ["base", "edited"])
def test_inconsistent_or_incomplete_repeat_count_excludes_cleanly_without_crashing_publish(tmp_path, bad_side):
    """Codex review round 3 [P1] regression: inconsistent/incomplete repeat counts on either side
    (including base) must exclude cleanly without raising UnboundLocalError or blocking publication."""
    run_dir = tmp_path / f"inconsistent_{bad_side}"
    manifest = _setup_publish_run(
        run_dir, base_repeats=3, edited_repeats=3,
        base_scores=[0.60, 0.62, 0.64], edited_scores=[0.66, 0.68, 0.70],
    )
    rec_path = run_dir / "agentic" / bad_side / "agentic_evalscope.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["completed_repeats"] = 2  # incomplete compared to repeats=3
    rec_path.write_text(json.dumps(rec), encoding="utf-8")

    ev = publish.agentic_evidence(run_dir, manifest, "org/base", BASE_REV)
    assert ev["rows"] == []
    assert "repeat count" in ev["read_as"]["evalscope"]
    assert f"{bad_side}=None" in ev["read_as"]["evalscope"]

    ja_path, en_path, _, _ = publish.write_cards(
        run_dir, manifest, "org/derived", "ours",
        {"license": "apache-2.0", "written_on_card": True},
        {"model.safetensors": "a" * 64}, [], None,
    )
    assert "GPQA Diamond (CoT, evalscope)" not in ja_path.read_text(encoding="utf-8")
    assert "GPQA Diamond (CoT, evalscope)" not in en_path.read_text(encoding="utf-8")


def test_per_repeat_item_populations_rejected_when_union_matches_but_repeats_differ(tmp_path, monkeypatch):
    """Post-rebase Codex [P2] regression: two repeated runs sharing the same union of items across repeats
    but differing in per-repeat usable item sets must NOT pass same_items_read."""
    # Base: repeat 1 drops item 2, repeat 2 has all 3 -> union = {0,1,2}
    base_dir = tmp_path / "base_nonuniform"
    _build_repeated_side(
        base_dir, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, False, None], [True, True, False]],
        model_id="org/base", monkeypatch=monkeypatch,
    )
    # Edited A: repeat 1 drops item 0, repeat 2 has all 3 -> SAME union {0,1,2}, DIFFERENT per-repeat population!
    edited_diff = tmp_path / "edited_diff_pop"
    _build_repeated_side(
        edited_diff, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[None, True, False], [True, True, True]],
        model_id="org/edited", monkeypatch=monkeypatch,
    )
    # Edited B: both repeats have all 3 -> SAME union {0,1,2}, DIFFERENT per-repeat population!
    edited_full = tmp_path / "edited_full_pop"
    _build_repeated_side(
        edited_full, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, True, False], [True, True, True]],
        model_id="org/edited", monkeypatch=monkeypatch,
    )
    # Edited C: exact matching per-repeat populations
    edited_same = tmp_path / "edited_same_pop"
    _build_repeated_side(
        edited_same, benchmark="gpqa_diamond", metric_name="acc",
        per_repeat_item_correct=[[True, True, None], [True, True, True]],
        model_id="org/edited", monkeypatch=monkeypatch,
    )

    rep_b = capability.evalscope_report(base_dir, "gpqa_diamond")
    rep_diff = capability.evalscope_report(edited_diff, "gpqa_diamond")
    rep_full = capability.evalscope_report(edited_full, "gpqa_diamond")
    rep_same = capability.evalscope_report(edited_same, "gpqa_diamond")

    assert "items_read" not in rep_b
    assert rep_b["per_repeat_items_read"] == [["default::0", "default::1"], ["default::0", "default::1", "default::2"]]
    assert rep_full["items_read"] == ["default::0", "default::1", "default::2"]
    assert publish.same_items_read(rep_b, rep_diff) is False
    assert publish.same_items_read(rep_b, rep_full) is False
    assert publish.same_items_read(rep_b, rep_same) is True
    assert publish.same_items_read(rep_full, rep_full) is True

    # Also check repeated evalscope runs mark single-trial binary flips as not applicable (issue #919 + #920)
    comp = capability.compare(
        {"tasks": ["gpqa_diamond"], "scores": {"gpqa_diamond": rep_full}},
        {"tasks": ["gpqa_diamond"], "scores": {"gpqa_diamond": rep_full}},
        base_dir=edited_full,
        edited_dir=edited_full,
        n_resamples=100,
    )
    assert comp["deltas"]["gpqa_diamond"]["flips"]["applicable"] is False


def test_noise_and_null_repeat_normalize_single_repeat_with_omitted_repeats():
    """Post-rebase Codex [P2] regression: repeats=1 and omitted repeats represent the same single measurement
    in noise.conditions_mismatch and scripts/null_repeat.identity_mismatch, while repeats>1 disagrees."""
    import importlib.util

    from ablator.evaluate import noise

    base_cond = {"model": "org/base", "seed": 42, "generation_budget": 1024}
    assert noise.conditions_mismatch({"conditions": {**base_cond, "repeats": 1}}, dict(base_cond)) == []
    assert noise.conditions_mismatch({"conditions": dict(base_cond)}, {**base_cond, "repeats": 1}) == []
    m_rec = noise.conditions_mismatch({"conditions": {**base_cond, "repeats": 3}}, dict(base_cond))
    assert m_rec and "repeats (3 against 1)" in m_rec[0]
    m_run = noise.conditions_mismatch({"conditions": dict(base_cond)}, {**base_cond, "repeats": 3})
    assert m_run and "repeats (1 against 3)" in m_run[0]

    nr_path = Path(__file__).resolve().parents[1] / "scripts" / "null_repeat.py"
    spec = importlib.util.spec_from_file_location("null_repeat_test_mod", nr_path)
    assert spec is not None and spec.loader is not None
    nr_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nr_mod)
    assert nr_mod.identity_mismatch({**base_cond, "repeats": 1}, dict(base_cond)) == []
    assert nr_mod.identity_mismatch(dict(base_cond), {**base_cond, "repeats": 1}) == []
    m_nr = nr_mod.identity_mismatch({**base_cond, "repeats": 3}, dict(base_cond))
    assert m_nr and "repeats (3 against 1)" in m_nr[0]

    # Single-repeat report (--repeats 1, has per_repeat_items_read) vs ordinary single run (only metrics.num)
    single_rep = {
        "repeats": 1,
        "items_read": ["default::0", "default::1", "default::2"],
        "per_repeat_items_read": [["default::0", "default::1", "default::2"]],
        "metrics": [{"name": "acc", "score": 0.67, "num": 3}],
    }
    ordinary_same_num = {"metrics": [{"name": "acc", "score": 0.67, "num": 3}]}
    ordinary_diff_num = {"metrics": [{"name": "acc", "score": 0.50, "num": 2}]}
    assert publish.same_items_read(single_rep, ordinary_same_num) is True
    assert publish.same_items_read(ordinary_same_num, single_rep) is True
    assert publish.same_items_read(single_rep, ordinary_diff_num) is False


def test_repeated_evalscope_preserves_partial_credit_item_scores(tmp_path, monkeypatch):
    """Codex [P1] regression: partial-credit item scores (e.g. 0.5, 0.25) must be averaged numerically
    across usable repeats rather than coerced to binary 1.0."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        capability, "command_version",
        lambda runner: {"version": "1.15.1", "command": "/usr/bin/evalscope", "read_from": "test"},
    )

    def _run_partial(out_dir: Path, per_repeat_vals: list[list[float]], model_id: str) -> dict:
        idx = 0

        def fake_run(cmd, **kwargs):
            nonlocal idx
            work_dir = Path(cmd[cmd.index("--work-dir") + 1])
            vals = per_repeat_vals[idx]
            idx += 1
            rows = [_review_row(i, metric_name="acc", val=v, status="success", index=i) for i, v in enumerate(vals)]
            _write_evalscope_repeat_output(
                work_dir, benchmark="gpqa_diamond", metric_name="acc",
                score=sum(vals) / len(vals), item_rows=rows, model_id=model_id,
            )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(capability.subprocess, "run", fake_run)
        return capability.run_agentic(
            "evalscope", "http://127.0.0.1:8000/v1", out_dir,
            tasks=["gpqa_diamond"], model_name=model_id, repeats=len(per_repeat_vals),
        )

    base_dir = tmp_path / "partial_base"
    edited_dir = tmp_path / "partial_edited"
    res_b = _run_partial(base_dir, [[0.5, 0.25], [0.5, 0.75]], "org/base")
    res_e = _run_partial(edited_dir, [[0.75, 0.5], [0.75, 1.0]], "org/edited")

    items_b = capability.per_item_scores(base_dir, "gpqa_diamond")
    items_e = capability.per_item_scores(edited_dir, "gpqa_diamond")
    assert items_b["default::0"] == pytest.approx(0.5)
    assert items_b["default::1"] == pytest.approx(0.5)
    assert items_e["default::0"] == pytest.approx(0.75)
    assert items_e["default::1"] == pytest.approx(0.75)

    comp = capability.compare(
        {"tasks": ["gpqa_diamond"], "scores": res_b["scores"]},
        {"tasks": ["gpqa_diamond"], "scores": res_e["scores"]},
        base_dir=base_dir, edited_dir=edited_dir, n_resamples=100,
    )
    delta = comp["deltas"]["gpqa_diamond"]
    assert delta["delta_pp"] == pytest.approx(25.0)
    assert delta["paired_delta_pp"] == pytest.approx(25.0)







