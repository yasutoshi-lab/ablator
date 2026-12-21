"""Tests for per-trial agent tool-call aggregation, paired base-vs-edited comparison, and report rendering
(issue #954)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ablator import manifest as manifest_mod
from ablator import publish, report
from ablator.evaluate import capability
from ablator.manifest import init_manifest, write_json

BENCHMARK = "terminal_bench"
DATASET = "terminal-bench/terminal-bench-2-1"
REF = "sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a"
STAMP = "2026-12-01__12-00-00"
AGENT = "terminus-2"


def _trial(task: str, name: str, status: str = "passed", exception: str | None = None) -> dict[str, Any]:
    rewards = {"reward": 1} if status == "passed" else ({"reward": 0} if status == "failed" else None)
    return {
        "task_name": task,
        "trial_name": name,
        "agent_info": {"name": AGENT, "version": "2.1.0"},
        "verifier_result": {"rewards": rewards} if rewards else None,
        "exception_info": {"exception_type": exception} if exception else None,
        "reward_valid": status != "not_read",
    }


def _write_harbor_job(
    out_dir: Path,
    trials: list[dict[str, Any]],
    trajectories: dict[str, list[dict[str, Any]] | None],
    *,
    model_name: str = "edited",
    n_attempts: int = 1,
) -> Path:
    job = out_dir / STAMP
    job.mkdir(parents=True, exist_ok=True)
    cfg = {
        "job_name": STAMP,
        "n_attempts": n_attempts,
        "n_concurrent_trials": 4,
        "agents": [
            {
                "name": AGENT,
                "model_name": model_name,
                "model_api_format": "openai_chat_completions",
                "base_url": "http://127.0.0.1:8000/v1",
                "kwargs": {"max_tokens": 1024},
            }
        ],
        "environment": {"type": "docker"},
        "datasets": [{"name": DATASET, "version": "2.1", "ref": REF}],
    }
    (job / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (job / "result.json").write_text(
        json.dumps({"schema_version": 1, "n_total_trials": len(trials), "stats": {"evals": {}}}),
        encoding="utf-8",
    )
    for trial in trials:
        tname = trial["trial_name"]
        tdir = job / tname
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "result.json").write_text(json.dumps(trial), encoding="utf-8")
        steps = trajectories.get(tname)
        if steps is not None:
            (tdir / "agent").mkdir(parents=True, exist_ok=True)
            (tdir / "agent" / "trajectory.json").write_text(
                json.dumps({"session_id": tname, "steps": steps}),
                encoding="utf-8",
            )
    return job


def _tc(name: str = "bash") -> dict[str, Any]:
    return {"function_name": name, "arguments": {"cmd": "ls"}}


# ---------------------------------------------------------------------------
# 1. Per-trial trajectory tool-call extraction
# ---------------------------------------------------------------------------


def test_trajectory_tool_calls_counts_agent_steps_and_first_tool_call(tmp_path: Path):
    steps = [
        {"step_id": 0, "source": "system", "message": "system prompt"},
        {"step_id": 1, "source": "user", "message": "solve the task"},
        {"step_id": 2, "source": "agent", "message": "thinking without tool"},
        {"step_id": 3, "source": "agent", "message": "run two tools", "tool_calls": [_tc("bash"), _tc("read")]},
        {"step_id": 4, "source": "agent", "message": "inspect"},
        {"step_id": 5, "source": "agent", "message": "run one more", "tool_calls": [_tc("bash")]},
    ]
    _write_harbor_job(tmp_path, [_trial("task-a", "task-a__1")], {"task-a__1": steps})

    tc = capability.trajectory_tool_calls(tmp_path, "task-a__1")
    assert tc is not None
    assert tc["total_steps"] == 6
    assert tc["agent_steps"] == 4
    assert tc["tool_call_count"] == 3
    assert tc["tool_call_steps"] == 2
    assert tc["tool_call_step_rate"] == pytest.approx(0.5)
    # 1st agent step had no tool call; 2nd agent step made the first tool call -> 2.
    assert tc["steps_to_first_tool_call"] == 2
    assert tc["had_tool_call"] is True


def test_trajectory_tool_calls_handles_no_tools_missing_empty_and_edge_cases(tmp_path: Path):
    trials = [
        _trial("t-none", "t-none__1"),
        _trial("t-empty", "t-empty__1"),
        _trial("t-missing", "t-missing__1"),
        _trial("t-useronly", "t-useronly__1"),
        _trial("t-nosrc", "t-nosrc__1"),
        _trial("t-dicttc", "t-dicttc__1"),
    ]
    trajectories: dict[str, list[dict[str, Any]] | None] = {
        "t-none__1": [
            {"step_id": 0, "source": "assistant", "message": "answer directly", "tool_calls": []},
            {"step_id": 1, "source": "assistant", "message": "done", "tool_calls": None},
        ],
        "t-empty__1": [],
        "t-missing__1": None,
        "t-useronly__1": [
            {"step_id": 0, "source": "system", "message": "sys"},
            {"step_id": 1, "source": "user", "message": "prompt"},
        ],
        "t-nosrc__1": [
            {"step_id": 0, "message": "step 0", "tool_calls": [_tc()]},
            {"step_id": 1, "message": "step 1"},
        ],
        "t-dicttc__1": [
            {"step_id": 0, "source": "agent", "tool_calls": _tc()},
        ],
    }
    _write_harbor_job(tmp_path, trials, trajectories)

    tc_none = capability.trajectory_tool_calls(tmp_path, "t-none__1")
    assert tc_none is not None
    assert tc_none["agent_steps"] == 2
    assert tc_none["tool_call_count"] == 0
    assert tc_none["tool_call_step_rate"] == 0.0
    assert tc_none["steps_to_first_tool_call"] is None
    assert tc_none["had_tool_call"] is False

    tc_empty = capability.trajectory_tool_calls(tmp_path, "t-empty__1")
    assert tc_empty is not None
    assert tc_empty["total_steps"] == 0
    assert tc_empty["agent_steps"] == 0
    assert tc_empty["tool_call_count"] == 0
    assert tc_empty["tool_call_step_rate"] is None
    assert tc_empty["steps_to_first_tool_call"] is None
    assert tc_empty["had_tool_call"] is False

    assert capability.trajectory_tool_calls(tmp_path, "t-missing__1") is None

    tc_useronly = capability.trajectory_tool_calls(tmp_path, "t-useronly__1")
    assert tc_useronly is not None
    assert tc_useronly["total_steps"] == 2
    assert tc_useronly["agent_steps"] == 0
    assert tc_useronly["tool_call_step_rate"] is None
    assert tc_useronly["had_tool_call"] is False

    tc_nosrc = capability.trajectory_tool_calls(tmp_path, "t-nosrc__1")
    assert tc_nosrc is not None
    assert tc_nosrc["agent_steps"] == 2
    assert tc_nosrc["tool_call_count"] == 1
    assert tc_nosrc["tool_call_step_rate"] == pytest.approx(0.5)
    assert tc_nosrc["steps_to_first_tool_call"] == 1

    tc_dict = capability.trajectory_tool_calls(tmp_path, "t-dicttc__1")
    assert tc_dict is not None
    assert tc_dict["tool_call_count"] == 1
    assert tc_dict["tool_call_step_rate"] == 1.0
    assert tc_dict["steps_to_first_tool_call"] == 1


# ---------------------------------------------------------------------------
# 2. Task & dataset aggregation + run_agentic persistence
# ---------------------------------------------------------------------------


def test_harbor_tool_call_summary_excludes_unreadable_trials_and_weights_by_task(tmp_path: Path):
    trials = [
        _trial("task-a", "task-a__1", "passed"),
        _trial("task-a", "task-a__2", "failed"),
        _trial("task-a", "task-a__err", "not_read", exception="EnvironmentStartError"),
        _trial("task-b", "task-b__1", "passed"),
        _trial("task-b", "task-b__2", "failed"),
    ]
    trajectories = {
        "task-a__1": [
            {"step_id": 0, "source": "agent", "tool_calls": [_tc(), _tc()]},
            {"step_id": 1, "source": "agent", "message": "done"},
        ],
        "task-a__2": [
            {"step_id": 0, "source": "agent", "message": "no tools"},
            {"step_id": 1, "source": "agent", "message": "still no tools"},
        ],
        # Unreadable trial should not affect tool-call stats even if it has a trajectory.
        "task-a__err": [
            {"step_id": 0, "source": "agent", "tool_calls": [_tc()] * 50},
        ],
        "task-b__1": [
            {"step_id": 0, "source": "agent", "message": "plan"},
            {"step_id": 1, "source": "agent", "tool_calls": [_tc()]},
            {"step_id": 2, "source": "agent", "tool_calls": [_tc()]},
            {"step_id": 3, "source": "agent", "message": "done"},
        ],
        # Missing trajectory on readable trial
        "task-b__2": None,
    }
    _write_harbor_job(tmp_path, trials, trajectories, n_attempts=2)

    summary = capability.harbor_tool_call_summary(tmp_path, BENCHMARK)
    assert summary is not None
    assert summary["n_tasks"] == 2
    assert summary["n_trials"] == 3
    assert summary["n_trials_missing_trajectory"] == 1
    # task-a mean count = (2 + 0)/2 = 1.0; task-b mean count = 2.0 -> mean across tasks = 1.5
    assert summary["tool_call_count_mean"] == pytest.approx(1.5)
    assert summary["tool_call_count_total"] == 4
    # task-a step_rate = (0.5 + 0.0)/2 = 0.25; task-b step_rate = 2/4 = 0.5 -> mean = 0.375
    assert summary["tool_call_step_rate_mean"] == pytest.approx(0.375)
    # task-a first_step = 1.0 (trial 1 only); task-b first_step = 2.0 -> mean = 1.5
    assert summary["steps_to_first_tool_call_mean"] == pytest.approx(1.5)
    # task-a no_tool_call_rate = 0.5; task-b = 0.0 -> mean = 0.25
    assert summary["no_tool_call_rate"] == pytest.approx(0.25)
    assert summary["no_tool_call_trial_count"] == 1
    assert summary["no_tool_call_trial_rate"] == pytest.approx(1 / 3, abs=1e-5)

    # harbor_report embeds tool_calls summary
    rep = capability.harbor_report(tmp_path, BENCHMARK)
    assert rep["tool_calls"] == summary


def test_run_agentic_harbor_persists_tool_calls(tmp_path: Path):
    out_dir = tmp_path / "harbor_out"

    def fake_run(cmd, **kwargs):
        _write_harbor_job(
            out_dir,
            [_trial("task-a", "task-a__1", "passed"), _trial("task-b", "task-b__1", "failed")],
            {
                "task-a__1": [{"step_id": 0, "source": "agent", "tool_calls": [_tc()]}],
                "task-b__1": [{"step_id": 0, "source": "agent", "message": "no tool"}],
            },
            model_name="base-model",
            n_attempts=1,
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res = capability.run_agentic(
        "harbor",
        "http://127.0.0.1:8000/v1",
        out_dir,
        tasks=[BENCHMARK],
        model_name="base-model",
        agent={"name": AGENT},
        environment={"type": "docker"},
        n_attempts=1,
        run=fake_run,
    )
    assert BENCHMARK in res["tool_calls"]
    assert res["tool_calls"][BENCHMARK]["tool_call_count_mean"] == pytest.approx(0.5)
    assert res["tool_calls"][BENCHMARK]["no_tool_call_rate"] == pytest.approx(0.5)
    assert res["scores"][BENCHMARK]["tool_calls"] == res["tool_calls"][BENCHMARK]


# ---------------------------------------------------------------------------
# 3. Paired base-vs-edited comparison & CIs
# ---------------------------------------------------------------------------


def _build_paired_jobs(tmp_path: Path) -> tuple[Path, Path]:
    base_dir = tmp_path / "base"
    edited_dir = tmp_path / "edited"

    base_trials = [
        _trial("task-1", "task-1__b1", "passed"),
        _trial("task-2", "task-2__b1", "passed"),
        _trial("task-3", "task-3__b1", "passed"),
        _trial("task-4", "task-4__b1", "failed"),
    ]
    base_traj = {
        "task-1__b1": [
            {"step_id": 0, "source": "agent", "tool_calls": [_tc(), _tc()]},
            {"step_id": 1, "source": "agent", "tool_calls": [_tc()]},
            {"step_id": 2, "source": "agent", "message": "done"},
        ],  # count=3, rate=2/3, first=1, no_tc=0
        "task-2__b1": [
            {"step_id": 0, "source": "agent", "tool_calls": [_tc()]},
            {"step_id": 1, "source": "agent", "message": "done"},
        ],  # count=1, rate=1/2, first=1, no_tc=0
        "task-3__b1": [
            {"step_id": 0, "source": "agent", "message": "think"},
            {"step_id": 1, "source": "agent", "tool_calls": [_tc(), _tc()]},
            {"step_id": 2, "source": "agent", "tool_calls": [_tc(), _tc()]},
            {"step_id": 3, "source": "agent", "message": "done"},
        ],  # count=4, rate=2/4=0.5, first=2, no_tc=0
        "task-4__b1": [
            {"step_id": 0, "source": "agent", "tool_calls": [_tc()]},
            {"step_id": 1, "source": "agent", "tool_calls": [_tc()]},
        ],  # count=2, rate=1.0, first=1, no_tc=0
    }

    edited_trials = [
        _trial("task-1", "task-1__e1", "passed"),
        _trial("task-2", "task-2__e1", "failed"),
        _trial("task-3", "task-3__e1", "failed"),
        _trial("task-4", "task-4__e1", "failed"),
    ]
    edited_traj = {
        "task-1__e1": [
            {"step_id": 0, "source": "agent", "message": "think"},
            {"step_id": 1, "source": "agent", "tool_calls": [_tc()]},
            {"step_id": 2, "source": "agent", "message": "done"},
        ],  # count=1, rate=1/3, first=2, no_tc=0
        "task-2__e1": [
            {"step_id": 0, "source": "agent", "message": "direct"},
            {"step_id": 1, "source": "agent", "message": "done"},
        ],  # count=0, rate=0.0, first=None, no_tc=1
        "task-3__e1": [
            {"step_id": 0, "source": "agent", "message": "think1"},
            {"step_id": 1, "source": "agent", "message": "think2"},
            {"step_id": 2, "source": "agent", "tool_calls": [_tc()]},
            {"step_id": 3, "source": "agent", "message": "done"},
        ],  # count=1, rate=1/4=0.25, first=3, no_tc=0
        "task-4__e1": [
            {"step_id": 0, "source": "agent", "message": "think"},
            {"step_id": 1, "source": "agent", "tool_calls": [_tc()]},
        ],  # count=1, rate=0.5, first=2, no_tc=0
    }

    _write_harbor_job(base_dir, base_trials, base_traj, model_name="base", n_attempts=1)
    _write_harbor_job(edited_dir, edited_trials, edited_traj, model_name="edited", n_attempts=1)
    return base_dir, edited_dir


def test_capability_compare_records_paired_tool_call_deltas_and_cis(tmp_path: Path):
    base_dir, edited_dir = _build_paired_jobs(tmp_path)
    before = {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(base_dir, BENCHMARK)}}
    after = {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(edited_dir, BENCHMARK)}}

    comp = capability.compare(before, after, base_dir=base_dir, edited_dir=edited_dir, seed=42, n_resamples=500)
    entry = comp["deltas"][BENCHMARK]
    assert "tool_calls" in entry
    tc = entry["tool_calls"]
    assert tc["paired_by"] == "task_name"
    assert tc["paired_level"] == "task"
    assert tc["n_pairs"] == 4

    # tool_call_count: base=(3+1+4+2)/4=2.5, edited=(1+0+1+1)/4=0.75, delta=-1.75
    cnt = tc["tool_call_count"]
    assert cnt["before"] == pytest.approx(2.5)
    assert cnt["after"] == pytest.approx(0.75)
    assert cnt["delta"] == pytest.approx(-1.75)
    assert cnt["method"] == "bootstrap_ci"
    assert cnt["ci_95"] is not None and cnt["ci_95"][0] <= cnt["delta"] <= cnt["ci_95"][1]
    assert cnt["ci_95"][1] < 0

    # tool_call_step_rate: base=(2/3+0.5+0.5+1.0)/4=2/3, edited=(1/3+0+0.25+0.5)/4=13/48
    rate = tc["tool_call_step_rate"]
    assert rate["before"] == pytest.approx((2 / 3 + 0.5 + 0.5 + 1.0) / 4, abs=1e-5)
    assert rate["after"] == pytest.approx((1 / 3 + 0.0 + 0.25 + 0.5) / 4, abs=1e-5)
    assert rate["delta_pp"] == pytest.approx(rate["delta"] * 100.0, abs=1e-3)
    assert rate["ci_95_pp"] is not None and rate["ci_95_pp"][1] < 0

    # steps_to_first_tool_call: task-2 excluded (edited had no tool call); diffs on tasks 1,3,4 are all +1 -> degenerate
    first = tc["steps_to_first_tool_call"]
    assert first["n_pairs"] == 3
    assert first["n_excluded_no_tool_call"] == 1
    assert first["before"] == pytest.approx((1 + 2 + 1) / 3, abs=1e-5)
    assert first["after"] == pytest.approx((2 + 3 + 2) / 3, abs=1e-5)
    assert first["delta"] == pytest.approx(1.0)
    assert first["ci_95"] is None
    assert "ci_read_as" in first

    # no_tool_call_rate: base=0.0, edited=0.25, delta=+0.25 (+25.0pp)
    no_tc = tc["no_tool_call_rate"]
    assert no_tc["before"] == pytest.approx(0.0)
    assert no_tc["after"] == pytest.approx(0.25)
    assert no_tc["delta_pp"] == pytest.approx(25.0)
    assert no_tc["before_no_tool_call_trials"] == 0
    assert no_tc["after_no_tool_call_trials"] == 1
    assert no_tc["before_total_trials"] == 4
    assert no_tc["after_total_trials"] == 4
    assert no_tc["ci_95_pp"] is not None

    # Determinism & report-only fallback (without base_dir / edited_dir)
    tc_from_reports = capability.compare_agent_tool_calls(
        before_report=before["scores"][BENCHMARK],
        after_report=after["scores"][BENCHMARK],
        benchmark=BENCHMARK,
        seed=42,
        n_resamples=500,
    )
    assert tc_from_reports is not None
    assert tc_from_reports["tool_call_count"] == cnt
    assert tc_from_reports["no_tool_call_rate"] == no_tc

    # Without base_dir / edited_dir, terminal_bench limits are unknown so capability.compare refuses the pair
    comp_no_dirs = capability.compare(before, after, seed=42, n_resamples=500)
    assert "tool_calls" not in comp_no_dirs["deltas"][BENCHMARK]


def test_capability_compare_legacy_records_without_tool_calls_remain_compatible(tmp_path: Path):
    base_dir = tmp_path / "base"
    edited_dir = tmp_path / "edited"
    _write_harbor_job(base_dir, [_trial("task-1", "task-1__b1", "passed")], {"task-1__b1": None})
    _write_harbor_job(edited_dir, [_trial("task-1", "task-1__e1", "failed")], {"task-1__e1": None})
    before = {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(base_dir, BENCHMARK)}}
    after = {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(edited_dir, BENCHMARK)}}
    assert "tool_calls" not in before["scores"][BENCHMARK]
    comp = capability.compare(before, after, base_dir=base_dir, edited_dir=edited_dir, seed=0, n_resamples=100)
    assert "tool_calls" not in comp["deltas"][BENCHMARK]


# ---------------------------------------------------------------------------
# 4. Publish & report.py side-by-side rendering + backwards compatibility
# ---------------------------------------------------------------------------


def _setup_agentic_run_dir(tmp_path: Path, *, include_tool_calls: bool) -> Path:
    run_dir = tmp_path / "run"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    rev = "a" * 40
    m = init_manifest(run_dir, model="org/base-model", config="agentic")
    manifest_mod.append_event(
        run_dir,
        m,
        "save",
        status="ok",
        path=str(artifacts),
        format="hf",
        model="org/base-model",
        resolved_revision=rev,
    )

    base_dir, edited_dir = _build_paired_jobs(tmp_path / "jobs")
    base_rep = capability.harbor_report(base_dir, BENCHMARK)
    edited_rep = capability.harbor_report(edited_dir, BENCHMARK)
    if not include_tool_calls:
        base_rep.pop("tool_calls", None)
        edited_rep.pop("tool_calls", None)

    for side, model_str, rep, rec_id in (
        ("base", "org/base-model", base_rep, "rec-base-1"),
        ("edited", str(artifacts), edited_rep, "rec-edited-1"),
    ):
        rec_rel = f"agentic/{side}/records/agentic_harbor.{rec_id}.json"
        rec_path = run_dir / rec_rel
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            rec_path,
            {
                "record_id": rec_id,
                "runner": "harbor",
                "scores": {BENCHMARK: rep},
                "settings": {"model": model_str, "agent": AGENT, "environment": "docker", "n_attempts": 1},
                "agent_version": "2.1.0",
                "dataset_ref": REF,
            },
            ensure_ascii=False,
            indent=2,
        )
        manifest_mod.append_event(
            run_dir,
            m,
            "agentic",
            status="ok",
            runner="harbor",
            side=side,
            model=model_str,
            tasks=[BENCHMARK],
            agent=AGENT,
            environment="docker",
            trials_per_task=1,
            record_id=rec_id,
            record_file=rec_rel,
            server={
                "model_id": model_str,
                "args": ["--revision", rev] if side == "base" else [],
            },
        )
    return run_dir


def test_report_agentic_section_displays_tool_calls_side_by_side_and_preserves_legacy(tmp_path: Path):
    run_with_tc = _setup_agentic_run_dir(tmp_path / "with_tc", include_tool_calls=True)
    manifest = manifest_mod.load(run_with_tc)
    ev = publish.agentic_evidence(run_with_tc, manifest, "org/base-model", "a" * 40)
    assert BENCHMARK in ev["tool_calls"]

    lines = report.format_agentic_section(run_with_tc, manifest)
    rendered = "\n".join(lines)
    assert "Tool Calls (Base -> Edited, Δ [95% CI])" in rendered
    assert "Tool Step Rate (Base -> Edited, Δ [95% CI])" in rendered
    assert "Steps to 1st Tool (Base -> Edited, Δ [95% CI])" in rendered
    assert "No-Tool Rate (Base -> Edited, Δ [95% CI])" in rendered
    assert "`terminal_bench`" in rendered
    assert "2.50 -> 0.75 (Δ -1.75, 95% CI [" in rendered
    assert "0.0% -> 25.0% (+25.00pp, 95% CI [" in rendered

    # Legacy artifacts without tool_calls keep the original 4-column table
    run_legacy = _setup_agentic_run_dir(tmp_path / "legacy", include_tool_calls=False)
    manifest_legacy = manifest_mod.load(run_legacy)
    ev_legacy = publish.agentic_evidence(run_legacy, manifest_legacy, "org/base-model", "a" * 40)
    assert "tool_calls" not in ev_legacy

    lines_legacy = report.format_agentic_section(run_legacy, manifest_legacy)
    rendered_legacy = "\n".join(lines_legacy)
    assert "| Benchmark | Base | Edited | Delta (pp) |" in rendered_legacy
    assert "Tool Calls" not in rendered_legacy


def test_report_capability_section_renders_tool_calls_summary_and_legacy(tmp_path: Path):
    base_dir, edited_dir = _build_paired_jobs(tmp_path / "jobs")
    before = {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(base_dir, BENCHMARK)}}
    after = {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(edited_dir, BENCHMARK)}}
    comp = capability.compare(before, after, base_dir=base_dir, edited_dir=edited_dir, seed=0, n_resamples=200)

    run_dir = tmp_path / "run_cap"
    init_manifest(run_dir, model="org/base-model", config="eval")
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "eval" / "capability.json", comp, ensure_ascii=False, indent=2)

    md = report.render_model_card(run_dir)
    assert "tool calls 2.50 -> 0.75 (Δ -1.75, 95% CI [" in md
    assert "tool step rate" in md
    assert "steps to 1st tool" in md
    assert "no-tool rate 0.0% -> 25.0% (+25.00pp" in md

    # Legacy capability.json without tool_calls renders cleanly without tool-call text
    comp_legacy = json.loads(json.dumps(comp))
    comp_legacy["deltas"][BENCHMARK].pop("tool_calls", None)
    write_json(run_dir / "eval" / "capability.json", comp_legacy, ensure_ascii=False, indent=2)
    md_legacy = report.render_model_card(run_dir)
    assert "tool calls" not in md_legacy
    assert "terminal_bench" in md_legacy


def test_partial_trajectory_coverage_shows_n_pairs_and_missing_coverage_warning(tmp_path: Path):
    """Regression test: when some readable trials lack trajectory.json, report cells show n_pairs and an explicit
    partial-coverage note (issue #954)."""
    base_dir = tmp_path / "base"
    edited_dir = tmp_path / "edited"
    base_trials = [_trial(f"task-{i}", f"task-{i}__b1", "passed") for i in (1, 2, 3)]
    edited_trials = [_trial(f"task-{i}", f"task-{i}__e1", "failed") for i in (1, 2, 3)]
    # task-3 is missing trajectory on edited side -> only 2 of 3 readable tasks can be paired for tool calls
    base_traj = {
        "task-1__b1": [{"step_id": 0, "source": "agent", "tool_calls": [_tc(), _tc()]}],
        "task-2__b1": [{"step_id": 0, "source": "agent", "tool_calls": [_tc()]}],
        "task-3__b1": [{"step_id": 0, "source": "agent", "tool_calls": [_tc()]}],
    }
    edited_traj = {
        "task-1__e1": [{"step_id": 0, "source": "agent", "tool_calls": [_tc()]}],
        "task-2__e1": [{"step_id": 0, "source": "agent", "message": "no tool"}],
        "task-3__e1": None,
    }
    _write_harbor_job(base_dir, base_trials, base_traj, model_name="base", n_attempts=1)
    _write_harbor_job(edited_dir, edited_trials, edited_traj, model_name="edited", n_attempts=1)

    before = {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(base_dir, BENCHMARK)}}
    after = {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(edited_dir, BENCHMARK)}}
    comp = capability.compare(before, after, base_dir=base_dir, edited_dir=edited_dir, seed=0, n_resamples=100)
    tc = comp["deltas"][BENCHMARK]["tool_calls"]
    assert tc["coverage"]["complete"] is False
    assert tc["coverage"]["n_paired_tasks"] == 2
    assert tc["coverage"]["n_readable_tasks"] == {"before": 3, "after": 3}
    assert tc["coverage"]["n_trials_missing_trajectory"] == {"before": 0, "after": 1}

    summary = report.format_tool_calls_summary(tc)
    assert "n=2" in summary
    assert "n=1" in summary  # steps_to_first_tool_call excludes task-2 (no tool call on edited)
    assert "partial trajectory coverage" in summary
    assert "paired 2 of 3 base / 3 edited readable tasks" in summary
    assert "missing trajectories: base=0, edited=1" in summary

    # Also verify agentic section emits the partial-coverage note below the table
    run_dir = tmp_path / "run_partial"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    rev = "b" * 40
    m = init_manifest(run_dir, model="org/base-model", config="agentic")
    manifest_mod.append_event(
        run_dir, m, "save", status="ok", path=str(artifacts), format="hf",
        model="org/base-model", resolved_revision=rev,
    )
    for side, model_str, rep, rec_id in (
        ("base", "org/base-model", before["scores"][BENCHMARK], "rec-b"),
        ("edited", str(artifacts), after["scores"][BENCHMARK], "rec-e"),
    ):
        rec_rel = f"agentic/{side}/records/agentic_harbor.{rec_id}.json"
        rec_path = run_dir / rec_rel
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            rec_path,
            {
                "record_id": rec_id,
                "runner": "harbor",
                "scores": {BENCHMARK: rep},
                "settings": {"model": model_str, "agent": AGENT, "environment": "docker", "n_attempts": 1},
                "agent_version": "2.1.0",
                "dataset_ref": REF,
            },
            ensure_ascii=False,
            indent=2,
        )
        manifest_mod.append_event(
            run_dir, m, "agentic", status="ok", runner="harbor", side=side, model=model_str,
            tasks=[BENCHMARK], agent=AGENT, environment="docker", trials_per_task=1,
            record_id=rec_id, record_file=rec_rel,
            server={"model_id": model_str, "args": ["--revision", rev] if side == "base" else []},
        )
    sec = "\n".join(report.format_agentic_section(run_dir, manifest_mod.load(run_dir)))
    assert ", n=2)" in sec
    assert ", n=1)" in sec
    assert "partial trajectory coverage (paired 2 of 3 base / 3 edited readable tasks" in sec
    assert "missing trajectories: base=0, edited=1" in sec


def test_malformed_trajectory_steps_are_treated_as_missing_not_zero_tool_calls(tmp_path: Path):
    """Regression test: non-dict step entries (e.g. [null] or ['bad']) must be treated as invalid/missing trajectory
    data rather than silently discarded into a zero-tool-call observation (issue #954)."""
    trials = [
        _trial("task-ok", "task-ok__1", "passed"),
        _trial("task-null", "task-null__1", "failed"),
        _trial("task-str", "task-str__1", "failed"),
    ]
    _write_harbor_job(
        tmp_path,
        trials,
        {
            "task-ok__1": [{"step_id": 0, "source": "agent", "tool_calls": [_tc()]}],
            "task-null__1": None,
            "task-str__1": None,
        },
        n_attempts=1,
    )
    # Write malformed step lists directly
    for tname, bad_steps in (("task-null__1", [None]), ("task-str__1", [{"source": "agent"}, "bad"])):
        tpath = tmp_path / STAMP / tname / "agent" / "trajectory.json"
        tpath.parent.mkdir(parents=True, exist_ok=True)
        tpath.write_text(json.dumps({"session_id": tname, "steps": bad_steps}), encoding="utf-8")

    assert capability.trajectory_tool_calls(tmp_path, "task-null__1") is None
    assert capability.trajectory_tool_calls(tmp_path, "task-str__1") is None
    summary = capability.harbor_tool_call_summary(tmp_path, BENCHMARK)
    assert summary is not None
    assert summary["n_tasks"] == 1
    assert summary["n_trials"] == 1
    assert summary["n_trials_missing_trajectory"] == 2
    assert summary["no_tool_call_trial_count"] == 0
