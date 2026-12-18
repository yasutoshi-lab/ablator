"""A Harbor run whose time limits are scaled names the multipliers as a condition and says why (issue #912).

The multipliers come from the job's own config, so two runs under other limits are not compared as one condition;
a run that scales a limit has to name its reason, which the record and its event keep. CPU only; `subprocess.run`
is patched."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from ablator.cli import main
from ablator.evaluate import capability
from ablator.evaluate.noise import CONDITION_FIELDS
from ablator.manifest import init_manifest
from tests.test_terminal_bench import AGENT, DATASET, REF, STAMP, _config_root, _job, _trial

REASON = "sub-pc generates about 76 tok/s; one 32768-token answer took 432 s of the 900 s limit"


def _config(**timeouts):
    return {"job_name": STAMP, "n_samples": 1, "n_concurrent_trials": 1,
            "agents": [{"name": AGENT, "model_name": "m", "model_api_format": "openai"}],
            "environment": {"type": "docker"}, "datasets": [{"name": DATASET, "version": "2.1", "ref": REF}],
            "timeout_multiplier": 1.0, "agent_timeout_multiplier": None, **timeouts}


def test_the_settings_name_the_multipliers_the_job_ran_under(tmp_path):
    _job(tmp_path / "a", [_trial("t", "t__1")], config=_config(agent_timeout_multiplier=3.0))
    _job(tmp_path / "b", [_trial("t", "t__1")], config=_config())
    _job(tmp_path / "c", [_trial("t", "t__1")], config=_config(agent_timeout_multiplier=1.0))
    _job(tmp_path / "d", [_trial("t", "t__1")], config=_config(timeout_multiplier=2.0, verifier_timeout_multiplier=1.0))
    scaled = capability.harbor_settings(tmp_path / "a")["timeouts"]
    plain = capability.harbor_settings(tmp_path / "b")["timeouts"]
    assert scaled == {"agent": 3.0, "verifier": 1.0, "agent_setup": 1.0, "environment_build": 1.0}
    assert plain == {"agent": 1.0, "verifier": 1.0, "agent_setup": 1.0, "environment_build": 1.0}
    # naming the benchmark's own limit is the same condition as naming nothing (review round 1)
    assert capability.harbor_settings(tmp_path / "c")["timeouts"] == plain
    # a phase's own multiplier wins over the global one
    assert capability.harbor_settings(tmp_path / "d")["timeouts"] == {
        "agent": 2.0, "verifier": 1.0, "agent_setup": 2.0, "environment_build": 2.0}
    assert capability.timeouts_scaled(scaled) and not capability.timeouts_scaled(plain)
    assert "timeouts" in CONDITION_FIELDS


def test_a_repeat_under_other_limits_is_not_the_same_identity(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("null_repeat", Path(__file__).parents[1] / "scripts" / "null_repeat.py")
    null_repeat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(null_repeat)
    mismatch = null_repeat.identity_mismatch({"timeouts": {"agent_timeout_multiplier": 3.0}},
                                             {"timeouts": {"timeout_multiplier": 1.0}})
    assert len(mismatch) == 1 and mismatch[0].startswith("timeouts")


def _call(tmp_path, monkeypatch, harness_args, reason=None):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    handed = []

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["harbor", "run"]:
            handed.append(list(cmd))
            multiplier = float(cmd[cmd.index("--agent-timeout-multiplier") + 1]) \
                if "--agent-timeout-multiplier" in cmd else None
            if "--config" in cmd:
                # the config file stands in for one that scales the agent's limit
                multiplier = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text())["agent_timeout_multiplier"]
            _job(Path(cmd[cmd.index("--jobs-dir") + 1]), [_trial("task-a", "task-a__1")],
                 config=_config(agent_timeout_multiplier=multiplier))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    argv = ["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
            "--config-root", str(root), "--agent", AGENT, "--environment", "docker", "--trials-per-task", "1",
            f"--harness-args={harness_args}"]
    if reason is not None:
        argv += ["--timeout-reason", reason]
    code = main(argv)
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]
    return code, event, run_dir, handed


def test_a_scaled_limit_with_its_reason_is_run_and_the_reason_is_kept(tmp_path, monkeypatch):
    code, event, run_dir, handed = _call(tmp_path, monkeypatch, "--agent-timeout-multiplier 3", REASON)
    assert code == 0 and event["status"] == "ok", event
    assert handed and handed[0][handed[0].index("--agent-timeout-multiplier") + 1] == "3"
    assert event["details"]["timeout_reason"] == REASON
    record = json.loads((run_dir / "agentic" / "agentic_harbor.json").read_text(encoding="utf-8"))
    assert record["timeout_reason"] == REASON
    assert record["settings"]["timeouts"]["agent"] == 3.0


def test_a_scaled_limit_without_a_reason_is_refused_before_harbor_runs(tmp_path, monkeypatch):
    for args in ("--agent-timeout-multiplier 3", "--timeout-multiplier=2"):
        code, event, run_dir, handed = _call(tmp_path / args.split()[0].strip("-=2"), monkeypatch, args, None)
        assert code == 1 and event["status"] == "error" and "--timeout-reason" in event["details"]["error"]
        assert not handed and not (run_dir / "agentic" / "agentic_harbor.json").exists()
    code, event, _, handed = _call(tmp_path / "blank", monkeypatch, "--agent-timeout-multiplier 3", "  ")
    assert code == 1 and not handed


def test_a_reason_with_no_limit_flag_is_left_to_the_jobs_own_config(tmp_path, monkeypatch):
    """Review round 3: with no time-limit flag the limits are not known from the arguments, so the job decides."""
    code, event, _, handed = _call(tmp_path, monkeypatch, "", REASON)
    assert code == 1 and handed and "its own time limits" in event["details"]["error"]


def test_a_reason_for_flags_that_change_nothing_is_refused_before_harbor_runs(tmp_path, monkeypatch):
    """Review round 3: a known conflict is caught before the benchmark runs."""
    code, event, _, handed = _call(tmp_path, monkeypatch, "--agent-timeout-multiplier 1", REASON)
    assert code == 1 and not handed and "benchmark's own limits" in event["details"]["error"]


def test_a_global_multiplier_overridden_to_1_in_every_phase_needs_no_reason(tmp_path, monkeypatch):
    """Review round 5: the flags are resolved together, as Harbor resolves them."""
    every = " ".join(f"{flag} 1" for flag in ("--agent-timeout-multiplier", "--verifier-timeout-multiplier",
                                               "--agent-setup-timeout-multiplier",
                                               "--environment-build-timeout-multiplier"))
    code, event, _, handed = _call(tmp_path, monkeypatch, f"--timeout-multiplier 3 {every}", None)
    assert code == 0 and handed, event



def test_the_jobs_own_limits_decide_after_it_ran(tmp_path, monkeypatch):
    """Review round 1: the record describes the job, so the limits the job's config names decide, not only the flags
    the call named; a job that ran scaled with no reason is not marked as this run's."""
    def scaled_anyway(cmd, **kwargs):
        if cmd[:2] == ["harbor", "run"]:
            _job(Path(cmd[cmd.index("--jobs-dir") + 1]), [_trial("task-a", "task-a__1")],
                 config=_config(agent_timeout_multiplier=3.0))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    monkeypatch.setattr(subprocess, "run", scaled_anyway)
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker", "--trials-per-task", "1"])
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]
    assert code == 1 and "no --timeout-reason" in event["details"]["error"]


def test_a_flag_that_names_the_benchmarks_own_limit_needs_no_reason(tmp_path, monkeypatch):
    """Review round 2: `--agent-timeout-multiplier 1` changes nothing, so it runs without a reason."""
    code, event, _, handed = _call(tmp_path, monkeypatch, "--agent-timeout-multiplier=1.0", None)
    assert code == 0 and handed, event
    limits, unreadable = capability.timeouts_from_flags(["--agent-timeout-multiplier", "1", "--timeout-multiplier=3"])
    assert limits == {"agent": 1.0, "verifier": 3.0, "agent_setup": 3.0, "environment_build": 3.0} and not unreadable
    assert capability.timeouts_from_flags(["--agent-timeout-multiplier", "x"])[1] == ["--agent-timeout-multiplier"]
    # the last value of a flag holds, as the parser reads it
    assert capability.timeouts_from_flags(["--agent-timeout-multiplier", "3", "--agent-timeout-multiplier=1"])[0][
        "agent"] == 1.0


def test_a_refused_job_leaves_the_record_an_earlier_call_wrote(tmp_path, monkeypatch):
    """Review round 2: the job's limits are checked before the record is written."""
    code, _, run_dir, _ = _call(tmp_path, monkeypatch, "--agent-timeout-multiplier 3", REASON)
    assert code == 0
    written = run_dir / "agentic" / "agentic_harbor.json"
    before = written.read_text(encoding="utf-8")

    def scaled_anyway(cmd, **kwargs):
        if cmd[:2] == ["harbor", "run"]:
            _job(Path(cmd[cmd.index("--jobs-dir") + 1]), [_trial("task-a", "task-a__1")],
                 config=_config(agent_timeout_multiplier=3.0))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", scaled_anyway)
    root = tmp_path / "configs"
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker", "--trials-per-task", "1"])
    assert code == 1 and written.read_text(encoding="utf-8") == before


def test_a_resumed_job_with_scaled_limits_and_no_reason_is_refused_before_it_runs(tmp_path, monkeypatch):
    """Review round 4: a resumed job's limits are already in its config, so the conflict is caught before the
    remaining trials run."""
    from tests.test_harbor_resume import Harbor
    from tests.test_harbor_resume import _call as resume_call

    resume_call(tmp_path, monkeypatch, Harbor(stop=True))
    config = next((tmp_path / "run" / "agentic" / "harbor").glob(f"{STAMP}/config.json"))
    config.write_text(json.dumps({**json.loads(config.read_text()), "agent_timeout_multiplier": 3.0}),
                      encoding="utf-8")
    harbor = Harbor()
    code, event = resume_call(tmp_path, monkeypatch, harbor, extra=("--resume",))[:2]
    assert code == 1 and "no --timeout-reason" in event["details"]["error"]
    assert not [cmd for cmd in harbor.calls if cmd[:3] == ["harbor", "jobs", "resume"]]


def _side(out_dir, multiplier):
    _job(out_dir, [_trial("task-a", "task-a__aaaaaaa", "passed"), _trial("task-b", "task-b__bbbbbbb", "failed")],
         config=_config(agent_timeout_multiplier=multiplier))


@pytest.mark.parametrize(("base_multiplier", "edited_multiplier", "paired"), [
    (3.0, 3.0, True), (None, 1.0, True), (None, 3.0, False)])
def test_the_two_sides_are_paired_only_under_the_same_limits(tmp_path, monkeypatch, base_multiplier,
                                                            edited_multiplier, paired):
    """Review round 6: paired_compare and compare read the two sides as one measurement only under one set of
    limits, resolved the way Harbor resolves them."""
    import importlib
    import sys

    base, edited = tmp_path / "base", tmp_path / "edited"
    _side(base, base_multiplier)
    _side(edited, edited_multiplier)
    pc = importlib.import_module("paired_compare")
    monkeypatch.setattr(sys, "argv", ["paired_compare.py", "--base-dir", str(base), "--arm", f"ours={edited}",
                                      "--tasks", "terminal_bench", "--out", str(tmp_path / "out.json")])
    pc.main()
    cell = {row["arm"]: row["terminal_bench"] for row in json.loads((tmp_path / "out.json").read_text())["rows"]
            if "terminal_bench" in row}["ours"]
    assert ("error" not in cell) is paired and "_timeouts" not in cell
    report = {"tasks": ["terminal_bench"], "scores": {"terminal_bench": capability.harbor_report(base, "terminal_bench")}}
    entry = capability.compare(report, {"tasks": ["terminal_bench"],
                                        "scores": {"terminal_bench": capability.harbor_report(edited,
                                                                                              "terminal_bench")}},
                               base_dir=base, edited_dir=edited, seed=0, n_resamples=50)["deltas"]["terminal_bench"]
    assert (entry["delta_pp"] is not None) is paired



def test_limits_that_are_not_known_match_nothing(tmp_path):
    """Review round 7: a side whose limits are not known is not paired, not even with another unknown; a readable
    config that names no multiplier ran under each task's own limits."""
    assert not capability.same_limits("terminal_bench", None, None)
    assert capability.same_limits("scicode", None, None)
    assert capability.harbor_timeouts({}) is None
    assert capability.harbor_timeouts({"job_name": "j"}) == {
        "agent": 1.0, "verifier": 1.0, "agent_setup": 1.0, "environment_build": 1.0}
    import importlib.util

    spec = importlib.util.spec_from_file_location("null_repeat", Path(__file__).parents[1] / "scripts" / "null_repeat.py")
    null_repeat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(null_repeat)
    assert null_repeat.identity_mismatch({"agent": AGENT}, {"agent": AGENT}) == [
        "timeouts is named by neither of the two Harbor records"]
    assert null_repeat.identity_mismatch({"seed": 0}, {"seed": 0}) == []


def test_a_row_under_other_limits_names_no_method_and_the_reason_it_read_no_interval(tmp_path):
    """Issue #986: a row whose sides ran under different time limits reads no interval, so it names no method and
    says why, as a row whose sides read different items does."""
    from ablator.evaluate import capability

    base, edited = tmp_path / "base", tmp_path / "edited"
    _side(base, None)
    _side(edited, 3.0)
    rb = capability.harbor_report(base, "terminal_bench")
    ra = capability.harbor_report(edited, "terminal_bench")
    entry = capability.compare({"tasks": ["terminal_bench"], "scores": {"terminal_bench": rb}},
                               {"tasks": ["terminal_bench"], "scores": {"terminal_bench": ra}},
                               base_dir=base, edited_dir=edited, seed=0, n_resamples=50)["deltas"]["terminal_bench"]
    assert entry["delta_pp"] is None and "issue #912" in entry["delta_not_read"]
    assert entry["method"] is None and entry["ci_95_pp"] is None
    assert "different time limits" in entry["ci_read_as"] and entry["decidable"] is None


def test_a_row_whose_limits_are_not_known_is_not_read_as_other_limits(tmp_path):
    """Issue #986 (review round 1): with no run dir the limits are not known, which is not limits that differ."""
    from ablator.evaluate import capability

    base = tmp_path / "base"
    _side(base, None)
    report = capability.harbor_report(base, "terminal_bench")
    entry = capability.compare({"tasks": ["terminal_bench"], "scores": {"terminal_bench": report}},
                               {"tasks": ["terminal_bench"], "scores": {"terminal_bench": report}},
                               seed=0, n_resamples=50)["deltas"]["terminal_bench"]
    assert entry["method"] is None
    assert "are not known" in entry["ci_read_as"] and "different time limits" not in entry["ci_read_as"]
