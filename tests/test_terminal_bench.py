"""Terminal-Bench 2.1 read through the official harness (issue #91).

The number is what the tests answered about the work the agent did inside each task's own environment, so the
record names the harness, its version, the agent implementation and the environment. A task is read several times,
so the value kept for an item is the share of the trials this run could read, and a trial whose reward the harness
does not read as valid is named instead of counted as a wrong answer.

`subprocess.run` is patched: what is under test is what the command records and how a failure is reported, not
whether Harbor or Docker is available on this machine.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ablator.cli import main
from ablator.config import agent_environment
from ablator.evaluate import capability
from ablator.evaluate.noise import null_repeat_record, task_repeat
from ablator.manifest import init_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
BENCHMARK = "terminal_bench"
DATASET = "terminal-bench/terminal-bench-2-1"
# The revision the leaderboard config pins the dataset to (issue #91).
REF = "sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a"
STAMP = "2026-12-01__12-00-00"
AGENT = "terminus-2"


def _yaml_load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _config_root(tmp_path: Path, capability_block: dict) -> Path:
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "eval" / "default.yaml").write_text(yaml.safe_dump({"capability": capability_block}), encoding="utf-8")
    return root


def _trial(task: str, name: str, status: str = "passed", exception: str | None = None,
          agent_version: str = "2.1.0") -> dict:
    """A trial as the harness wrote it in its job result, with the field the harness's own rule decides."""
    rewards = {"reward": 1} if status == "passed" else ({"reward": 0} if status == "failed" else
                                                        ({"reward": 0.5} if status == "reward_not_binary" else None))
    return {"task_name": task, "trial_name": name, "agent_info": {"name": AGENT, "version": agent_version},
            "verifier_result": {"rewards": rewards} if rewards else None,
            "exception_info": {"exception_type": exception} if exception else None,
            # `reward_valid` is the field the harness computes from its error policy; the record writes it, so the
            # reader takes the harness's own decision instead of making its own (issue #91).
            "reward_valid": status != "not_read"}


def _ran(cmd: list[str], tasks: tuple[str, ...] = ("task-a",)) -> None:
    """The job a `harbor run` call writes: each task, or each task the call named with `--include-task-name`, read
    the trials `-k` named (one when it named none). A job with no trial measured nothing and is refused (#841)."""
    named = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--include-task-name"] or list(tasks)
    k = int(cmd[cmd.index("-k") + 1]) if "-k" in cmd else 1
    _job(Path(cmd[cmd.index("--jobs-dir") + 1]),
         [_trial(task, f"{task}__{i:07d}") for task in named for i in range(k)])


def _job(out_dir: Path, trials: list[dict], stats: dict | None = None, config: dict | None = None,
         legacy: bool = False) -> Path:
    """A job dir as Harbor writes it: its config, its result, and each trial's own result and trajectory.

    harbor leaves the trials out of the job's result and writes each one to `<job>/<trial>/result.json` (issue
    #751). `legacy` writes them into the job's result instead, the shape the reader also takes."""
    job = out_dir / STAMP
    job.mkdir(parents=True, exist_ok=True)
    cfg = config or {"job_name": STAMP, "n_attempts": 5, "n_concurrent_trials": 8,
                     "agents": [{"name": AGENT, "model_name": "edited", "model_api_format": "openai",
                                 "base_url": "http://127.0.0.1:8000/v1", "kwargs": {"max_tokens": 1024}}],
                     "environment": {"type": "docker"},
                     "datasets": [{"name": DATASET, "version": "2.1", "ref": REF}]}
    (job / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    job_result = {"schema_version": 1, "n_total_trials": len(trials),
                  "stats": stats if stats is not None else {"evals": {}}}
    if legacy:
        job_result["trial_results"] = trials
    (job / "result.json").write_text(json.dumps(job_result), encoding="utf-8")
    for trial in trials:
        if not legacy:
            (job / trial["trial_name"]).mkdir(parents=True, exist_ok=True)
            (job / trial["trial_name"] / "result.json").write_text(json.dumps(trial), encoding="utf-8")
        steps = [{"step_id": 0, "timestamp": "2026-12-01T12:00:00", "source": "agent", "message": "the work"},
                 {"step_id": 1, "timestamp": "2026-12-01T12:01:00", "source": "agent", "message": "the answer"}]
        (job / trial["trial_name"] / "agent").mkdir(parents=True, exist_ok=True)
        (job / trial["trial_name"] / "agent" / "trajectory.json").write_text(
            json.dumps({"session_id": trial["trial_name"], "steps": steps}), encoding="utf-8")
    return job


def test_the_default_config_keeps_terminal_bench_off():
    rules = agent_environment(PROJECT_ROOT / "configs")
    assert rules["enabled"] is False
    # The official harness, the dataset and the version the run reads are part of the record (issue #91).
    assert rules["harness"] == "harbor" and rules["benchmark"] == BENCHMARK
    assert rules["dataset"] == DATASET and rules["version"] == "2.1"
    assert rules["tasks_named"] == 90
    # Both are required when the toggle is on: together they are what answered.
    assert rules["agent"] is None and rules["environment"] is None
    # The leaderboard rule is at least five trials per task, so the record is read on five (issue #91).
    assert rules["trials_per_task"] == 5


def test_a_run_that_turns_terminal_bench_on_but_names_neither_agent_nor_environment_has_no_scoring_path(tmp_path,
                                                                                                       monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": BENCHMARK}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    block = agent_environment(root)
    assert block.get("error")
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--tasks", BENCHMARK, "--config-root", str(root)])
    assert code == 1 and not calls
    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    # A run that names only the agent still has no environment the tests could have answered in (issue #91).
    assert event["status"] == "error" and "agent" in event["details"]["error"]
    assert "environment" in event["details"]["error"]


def test_the_command_names_the_dataset_the_agent_the_environment_and_the_trials_per_task(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": BENCHMARK}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        _ran(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker",
                 "--trials-per-task", "5", "--n-concurrent", "8", "--agent-kwarg", "reasoning_effort=high"])
    assert code == 0
    assert calls[0] == ["harbor", "run", "-d", DATASET, "--jobs-dir", str(run_dir / "agentic" / "harbor"),
                        "--agent", AGENT, "--env", "docker", "--base-url", "http://127.0.0.1:8000/v1",
                        "--model", "edited", "--skip-model-parsing-and-provider-mapping",
                        "--api-format", "openai_chat_completions",
                        "-k", "5", "--n-concurrent", "8", "--agent-kwarg", "reasoning_effort=high"]

    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    details = event["details"]
    assert details["agent"] == {"name": AGENT} and details["environment"] == {"type": "docker"}
    assert details["trials_per_task"] == 5 and details["n_concurrent"] == 8
    assert details["agent_kwargs"] == {"reasoning_effort": "high"}


def test_the_record_names_the_harness_its_version_and_the_agent_and_environment_the_run_read_through(tmp_path,
                                                                                                     monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": BENCHMARK}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def fake_run(cmd, **kwargs):
        # The harness writes its own job dir, and the record is read from what it wrote rather than from the flags
        # ablator passed (issue #91).
        out = Path(cmd[cmd.index("--jobs-dir") + 1])
        # the five trials per task the run asks for by default, each one read (issue #841)
        _job(out, [_trial("task-a", f"task-a__abc123{i}", "passed") for i in range(5)])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker"])
    assert code == 0
    record = json.loads((run_dir / "agentic" / "agentic_harbor.json").read_text(encoding="utf-8"))
    assert record["harness"] == "harbor" and record["harness_version"] == capability.harness_version("harbor")
    settings = record["settings"]
    assert settings["agent"] == AGENT and settings["environment"] == "docker"
    assert settings["n_attempts"] == 5 and settings["generation_batch_size"] == 8
    assert settings["dataset"] == DATASET
    # The version the trials name for the agent is recorded; a run that names none records none (issue #91).
    assert settings["agent_version"] == "2.1.0" and settings["dataset_ref"] == REF
    assert settings["seed"] is None and settings["generation_budget"] == 1024
    facts = record["benchmarks"][BENCHMARK]
    assert facts["version"] == "2.1" and facts["tasks_named"] == 90 and facts["license"] == "apache-2.0"
    assert facts["changed_from_2_0_named"] == 26 and facts["trials_per_task_named"] == 5


def test_a_trial_the_harness_does_not_read_as_valid_is_not_a_wrong_answer(tmp_path):
    out = tmp_path / "run"
    trials = [_trial("task-a", "task-a__aaaaaaa", "passed"), _trial("task-a", "task-a__bbbbbbb", "failed"),
              _trial("task-a", "task-a__ccccccc", "not_read", exception="EnvironmentStartError")]
    _job(out, trials)
    entries = capability.trial_results(out, BENCHMARK)
    statuses = {trial["status"] for trial in entries["task-a"]["trials"]}
    assert statuses == {"passed", "failed", "not_read"}
    # The task is still read on the two trials the harness could read, and the trial that never started is named.
    assert entries["task-a"]["usable"] is True and entries["task-a"]["correct"] == 0.5
    # A task can still be read on the trials that started, and the trial that never started is named apart from it
    # (issue #91).
    assert capability.unusable_names(entries) == {"task-a:task-a__ccccccc": "not_read"}

    # A task whose only trial the harness could not read has nothing to be read on, so it is not called wrong.
    only = tmp_path / "only"
    _job(only, [_trial("task-b", "task-b__ddddddd", "not_read", exception="AgentTimeoutError")])
    entries = capability.trial_results(only, BENCHMARK)
    assert entries["task-b"]["usable"] is False and entries["task-b"]["correct"] is None
    assert capability.per_item_scores(only, BENCHMARK, *capability.HARNESS_FIELDS[BENCHMARK]) == {}
    assert capability.unusable_names(entries) == {"task-b:task-b__ddddddd": "not_read"}


def test_a_reward_that_is_not_a_single_zero_or_one_is_not_read_as_a_pass(tmp_path):
    out = tmp_path / "run"
    _job(out, [_trial("task-a", "task-a__aaaaaaa", "reward_not_binary")])
    entries = capability.trial_results(out, BENCHMARK)
    # The harness stops producing its own metric as soon as a trial names more than one reward or a value outside
    # 0 and 1, so the record names the trial instead of reading it as an answer (issue #91).
    assert entries["task-a"]["trials"][0]["status"] == "reward_not_binary"
    assert entries["task-a"]["usable"] is False and entries["task-a"]["correct"] is None


def test_the_paired_sample_is_read_on_the_task_and_the_value_is_the_share_of_read_trials(tmp_path):
    base = tmp_path / "base"
    edited = tmp_path / "edited"
    key = "terminus-2__edited__terminal-bench/terminal-bench-2-1"
    stats_base = {"evals": {key: {
        "n_trials": 4, "n_errors": 1, "metrics": [], "pass_at_k": {2: 1.0},
        "reward_stats": {"reward": {1: ["task-a__aaaaaaa", "task-b__ddddddd"], 0: ["task-a__bbbbbbb",
                                                                                   "task-b__ccccccc"]}},
        "exception_stats": {"EnvironmentStartError": ["task-a__eeeeeee"]}}}}
    stats_edited = {"evals": {key: {
        "n_trials": 5, "n_errors": 0, "metrics": [], "pass_at_k": {2: 0.416667},
        "reward_stats": {"reward": {1: ["task-b__hhhhhhh"]}}, "exception_stats": {}}}}
    _job(base, [_trial("task-a", "task-a__aaaaaaa", "passed"), _trial("task-a", "task-a__bbbbbbb", "failed"),
                 _trial("task-a", "task-a__eeeeeee", "not_read", exception="EnvironmentStartError"),
                 _trial("task-b", "task-b__ccccccc", "failed"), _trial("task-b", "task-b__ddddddd", "passed")],
         stats_base)
    _job(edited, [_trial("task-a", "task-a__fffffff", "failed"), _trial("task-a", "task-a__ggggggg", "failed"),
                  _trial("task-b", "task-b__hhhhhhh", "failed"), _trial("task-b", "task-b__iiiiiii", "passed")],
         stats_edited)

    out = capability.compare({"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(base, BENCHMARK)}},
                             {"tasks": [BENCHMARK], "scores": {BENCHMARK: capability.harbor_report(edited, BENCHMARK)}},
                             base_dir=base, edited_dir=edited, seed=0, n_resamples=200)
    entry = out["deltas"][BENCHMARK]
    # The trial names carry a random suffix the run drew, so the item the pair is read on is the task
    # (issue #91).
    assert entry["paired_by"] == "task_name" and entry["paired_level"] == "task"
    assert entry["n_pairs"] == 2
    assert entry["before"] == 0.5 and entry["after"] == 0.25
    assert entry["paired_delta_pp"] == -25.0
    # The trial the environment could not start is named, not counted as a wrong answer.
    assert entry["trial_unusable"]["before"] == {"task-a:task-a__eeeeeee": "not_read"}
    # The number the record prints and the interval it reports are the same quantity: one task one weight (issue
    # #91, issue #12).
    assert entry["metrics"]["before"]["mean_reward"]["num"] == 2
    assert entry["metrics"]["after"]["mean_reward"]["num"] == 2
    assert entry["metrics"]["before"]["pass_at_2"]["score"] == 1.0
    assert entry["metrics"]["after"]["pass_at_2"]["score"] == 0.5


def test_the_primary_reading_and_the_pass_at_k_reading_are_read_on_their_own_counts(tmp_path):
    out = tmp_path / "run"
    key = "terminus-2__edited__terminal-bench/terminal-bench-2-1"
    stats = {"evals": {key: {"n_trials": 7, "n_errors": 0, "metrics": [], "pass_at_k": {2: 0.85},
                             "reward_stats": {"reward": {1: ["task-a__aaaaaaa", "task-a__bbbbbbb",
                                                             "task-b__ggggggg"],
                                                       0: ["task-a__ccccccc", "task-a__ddddddd", "task-a__eeeeeee",
                                                         "task-b__fffffff"]}}, "exception_stats": {}}}}
    _job(out, [_trial("task-a", "task-a__aaaaaaa", "passed"), _trial("task-a", "task-a__bbbbbbb", "passed"),
               _trial("task-a", "task-a__ccccccc", "failed"), _trial("task-a", "task-a__ddddddd", "failed"),
               _trial("task-a", "task-a__eeeeeee", "failed"),
               _trial("task-b", "task-b__fffffff", "failed"), _trial("task-b", "task-b__ggggggg", "passed")], stats)
    metrics = capability.harbor_metrics(out, BENCHMARK)
    # The number the record prints is the one the paired sample is read on: one task one weight. A task holding
    # more readable trials does not get more weight, so the trial-weighted mean is kept as another reading on its
    # own count, and the two can disagree here (0.45 against 0.428571) (issue #91, issue #12).
    assert metrics["mean_reward"]["num"] == 2 and metrics["mean_reward"]["score"] == 0.45
    assert metrics["trial_weighted_mean"]["num"] == 7 and metrics["trial_weighted_mean"]["score"] == 0.428571
    # A task with one readable trial is not read as a zero in the k=2 reading; it is not in that count at all. The
    # k values are read through the largest number of readable trials any task holds, so one thin task does not
    # suppress a reading the other tasks support (issue #91, issue #12).
    assert metrics["pass_at_2"]["num"] == 2 and metrics["pass_at_2"]["score"] == 0.85
    assert metrics["pass_at_4"]["num"] == 1 and metrics["pass_at_4"]["score"] == 1.0
    # The harness's own block is kept as it wrote it. Its k is a number in its own model, and the record reads it
    # back as the JSON key the harness wrote, so the two shapes are not the same and are kept apart (issue #91).
    assert capability.harbor_stats(out, BENCHMARK)[key]["pass_at_k"] == {"2": 0.85}
    assert capability.harbor_stats(out, BENCHMARK)[key]["n_trials"] == 7

    thin = tmp_path / "thin"
    _job(thin, [_trial("task-a", "task-a__hhhhhhh", "passed"),
                _trial("task-b", "task-b__iiiiiii", "failed"), _trial("task-b", "task-b__jjjjjjj", "passed")])
    thin_metrics = capability.harbor_metrics(thin, BENCHMARK)
    # The reading still names the count it was read on, so a rate over the tasks that hold k trials is not called
    # a rate over the whole set (issue #91, issue #12).
    assert thin_metrics["pass_at_2"]["num"] == 1 and thin_metrics["pass_at_2"]["score"] == 1.0
    assert thin_metrics["mean_reward"]["num"] == 2
    assert capability.harbor_stats(out, BENCHMARK)[key]["pass_at_k"]["2"] == 0.85


def test_the_exact_test_is_not_run_on_a_paired_trial_share(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")

    base = tmp_path / "base"
    edited = tmp_path / "edited"
    _job(base, [_trial("task-a", "task-a__aaaaaaa", "passed"), _trial("task-a", "task-a__bbbbbbb", "failed")])
    _job(edited, [_trial("task-a", "task-a__ccccccc", "failed"), _trial("task-a", "task-a__ddddddd", "passed")])
    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", str(base), "--arm", f"ours={edited}",
                "--tasks", BENCHMARK, "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cells = {row["arm"]: row[BENCHMARK] for row in out["rows"] if BENCHMARK in row}
    # A paired share has no discordant pairs, so the exact test is named as not applicable and the interval is
    # what the record prints (issue #91, issue #12).
    assert "not applicable" in cells["ours"]["exact_test"]
    assert "mcnemar_exact_p" not in cells["ours"]
    assert cells["ours"]["n"] == 1 and cells["ours"]["paired_level"] == "task"
    assert cells["ours"]["delta_pp"] == 0.0
    assert out["n_tests"] == 0


def test_the_repeat_reads_the_agent_side_unless_the_two_runs_recorded_the_same_work(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _job(first, [_trial("task-a", "task-a__aaaaaaa", "passed")])
    # The second run recorded the same work, so only the tests answered differently: that is the harness's own
    # noise, not a new generation (issue #68, PR #80 review round 5; issue #91).
    _job(second, [_trial("task-a", "task-a__bbbbbbb", "failed")])
    pair = capability.item_pairing(BENCHMARK, first, second)
    assert pair["measured"] == "agent" and pair["generations_matched"] is True
    assert pair["paired_by"] == "task_name"

    moved = tmp_path / "moved"
    _job(moved, [_trial("task-a", "task-a__ccccccc", "failed")])
    # The trajectory the second run recorded holds different work, so the agent ran again and the difference is
    # read on the generation side (issue #91).
    moved_job = moved / STAMP / "task-a__ccccccc" / "agent" / "trajectory.json"
    moved_job.write_text(json.dumps({"session_id": "s2", "steps": [{"step_id": 0, "timestamp": "t",
                                                                   "source": "agent", "message": "other work"}]}),
                         encoding="utf-8")
    pair = capability.item_pairing(BENCHMARK, first, moved)
    assert pair["measured"] == "generation" and pair["generations_matched"] is False


def test_the_trajectory_hash_ignores_the_fields_that_move_between_runs(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _job(first, [_trial("task-a", "task-a__aaaaaaa", "passed")])
    _job(second, [_trial("task-a", "task-a__bbbbbbb", "passed")])
    # The session id and the per-step timestamps differ, so a whole-file hash would call the same work different
    # (issue #91).
    assert capability.trajectory_sha(first, "task-a__aaaaaaa") == capability.trajectory_sha(second, "task-a__bbbbbbb")
    # A trial that names no trajectory cannot be shown to have reused the same generations.
    missing = tmp_path / "missing"
    _job(missing, [_trial("task-a", "task-a__ccccccc", "passed")])
    (missing / STAMP / "task-a__ccccccc" / "agent" / "trajectory.json").unlink()
    assert capability.trajectory_sha(missing, "task-a__ccccccc") is None


def test_the_sampling_bound_is_not_read_as_the_binomial_bound_on_a_trial_share(tmp_path):
    row = task_repeat(BENCHMARK, {"task-a": 0.4, "task-b": 1.0}, {"task-a": 0.6, "task-b": 1.0},
                      {"agent": AGENT, "environment": "docker", "n_attempts": 5})
    # The difference the two runs produced is still the floor the decision reads against, but the bound next to it
    # is the bound on two proportions, and a mean over trials is not one draw (issue #91, issue #12).
    assert row["status"] == "measured" and row["n"] == 2
    assert row["movement_pp"] == 10.0 and row["noise_floor_pp"] == 10.0
    assert row["sampling_floor_pp"] is None
    assert "trial by trial" in row["sampling_floor_not_applicable"]
    assert row["pairing"]["paired_by"] == "task_name"

    # Applicability is decided by the path that produced the value, not by what the two reads showed. Two reads
    # that happened to land on 0 and 1 are still shares over trials here (issue #91).
    agreed = task_repeat(BENCHMARK, {"task-a": 0.0}, {"task-a": 1.0}, {"agent": AGENT})
    assert agreed["sampling_floor_pp"] is None and "trial by trial" in agreed["sampling_floor_not_applicable"]

    # A benchmark the path read as a single answer still gets the binomial bound (issue #12).
    binary = task_repeat("scicode", {"0:1.1": True}, {"0:1.1": False}, {"sandbox": {"engine": "docker"}})
    assert binary["sampling_floor_pp"] is not None and "sampling_floor_not_applicable" not in binary


def test_the_agent_and_the_environment_are_part_of_the_identity_a_noise_record_is_checked_against(tmp_path):
    out = tmp_path / "run"
    _job(out, [_trial("task-a", "task-a__aaaaaaa", "passed")])
    identity = capability.run_identity(out, BENCHMARK)
    assert identity["agent"] == AGENT and identity["environment"] == "docker"
    assert identity["n_attempts"] == 5 and identity["dataset"] == DATASET
    assert identity["agent_version"] == "2.1.0" and identity["dataset_ref"] == REF
    assert identity["generation_budget"] == 1024

    record = {"rows": [{"scope": BENCHMARK, "status": "measured", "n": 1, "noise_floor_pp": 0.0,
                        "conditions": dict(identity, tasks=[BENCHMARK]),
                        "pairing": {"paired_by": "task_name", "items": 1, "names": ["task-a"],
                                    "measured": "agent", "generations_matched": True}}]}
    path = tmp_path / "repeat.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    run = dict(identity, tasks=[BENCHMARK], names=["task-a"])
    row = null_repeat_record(path, BENCHMARK, run, match_sample=True)
    assert row["status"] == "measured" and row["pairing"]["measured"] == "agent"

    # The same task read by another agent is not one measurement read twice (issue #91).
    other = json.loads(json.dumps(record))
    other["rows"][0]["conditions"]["agent"] = "oracle"
    path.write_text(json.dumps(other), encoding="utf-8")
    refused = null_repeat_record(path, BENCHMARK, run, match_sample=True)
    assert refused["status"] == "unmeasured" and "agent" in refused["reason"]

    # Neither is a repeat when the trials per task differ, since the value kept per item is the share over them.
    other = json.loads(json.dumps(record))
    other["rows"][0]["conditions"]["n_attempts"] = 3
    path.write_text(json.dumps(other), encoding="utf-8")
    refused = null_repeat_record(path, BENCHMARK, run, match_sample=True)
    assert refused["status"] == "unmeasured" and "n_attempts" in refused["reason"]

    # Another build of the agent, or another revision of the dataset, is not this run's noise either: the tests ran
    # on a different implementation and on a different set of tasks (issue #91).
    for field, other_value in (("agent_version", "2.0.9"), ("dataset_ref", "sha256:0000")):
        other = json.loads(json.dumps(record))
        other["rows"][0]["conditions"][field] = other_value
        path.write_text(json.dumps(other), encoding="utf-8")
        refused = null_repeat_record(path, BENCHMARK, run, match_sample=True)
        assert refused["status"] == "unmeasured" and field in refused["reason"]


def test_a_job_dir_that_names_no_result_is_not_read_as_a_scored_run(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": BENCHMARK}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def fake_run(cmd, **kwargs):
        Path(cmd[cmd.index("--jobs-dir") + 1]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker"])
    # Nothing landed, so the run measured nothing: it stops as an error and writes no record (issue #841).
    assert code == 1
    assert not (run_dir / "agentic" / "agentic_harbor.json").exists()
    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["status"] == "error" and "ran no trial" in event["details"]["error"]
    assert capability.run_identity(run_dir / "agentic", BENCHMARK) == {}


def test_the_default_is_the_set_of_benchmarks_the_runner_reads(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "harness": "harbor",
                                                          "benchmark": BENCHMARK, "agent": AGENT,
                                                          "environment": "docker", "trials_per_task": 5},
                                   "long_context": {"enabled": True, "harness": "evalscope", "benchmark": "aa_lcr",
                                                    "judge_model": "judge-a"}})

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["harbor", "run"]:
            _ran(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    harbor_dir = tmp_path / "harbor-run"
    init_manifest(harbor_dir, model="fixture", config="agentic")
    assert main(["agentic", "--model", "fixture", "--run-dir", str(harbor_dir), "--runner", "harbor",
                 "--config-root", str(root)]) == 0
    # A toggle for a benchmark another harness reads is not handed to this run: Harbor reads one dataset per job,
    # and evalscope has no path for the benchmark Harbor reads (issue #91).
    assert calls[0][calls[0].index("-d") + 1] == DATASET
    event = _yaml_load(harbor_dir / "manifest.yaml")["events"][-1]
    assert event["details"]["tasks"] == [BENCHMARK]

    evalscope_dir = tmp_path / "evalscope-run"
    init_manifest(evalscope_dir, model="fixture", config="agentic")
    assert main(["agentic", "--model", "fixture", "--run-dir", str(evalscope_dir), "--runner", "evalscope",
                 "--config-root", str(root)]) == 0
    assert calls[1][calls[1].index("--datasets") + 1] == "aa_lcr"
    event = _yaml_load(evalscope_dir / "manifest.yaml")["events"][-1]
    assert event["details"]["tasks"] == ["aa_lcr"]


def test_a_benchmark_name_harbor_does_not_read_is_refused_before_the_job_is_launched(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": BENCHMARK}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--tasks", "some_other_dataset", "--agent", AGENT, "--environment", "docker",
                 "--config-root", str(root)])
    # The run would have launched the fixed dataset and recorded a name the job never read, so the record cannot
    # attribute the number it prints to that name (issue #91).
    assert code == 1 and not calls
    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["status"] == "error" and "some_other_dataset" in event["details"]["error"]
    assert DATASET in event["details"]["error"]


def test_the_exact_test_is_not_run_even_when_every_share_lands_on_zero_or_one(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")

    base = tmp_path / "base"
    edited = tmp_path / "edited"
    # Both sides landed on a single answer for the task, so the values look binary. The path read the task trial by
    # trial, so the paired value is still a share and the exact test does not apply (issue #91, issue #12).
    _job(base, [_trial("task-a", "task-a__aaaaaaa", "passed"), _trial("task-a", "task-a__bbbbbbb", "passed")])
    _job(edited, [_trial("task-a", "task-a__ccccccc", "failed"), _trial("task-a", "task-a__ddddddd", "failed")])
    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", str(base), "--arm", f"ours={edited}",
                "--tasks", BENCHMARK, "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cells = {row["arm"]: row[BENCHMARK] for row in out["rows"] if BENCHMARK in row}
    assert "not applicable" in cells["ours"]["exact_test"] and "mcnemar_exact_p" not in cells["ours"]
    assert cells["ours"]["delta_pp"] == -100.0
    assert out["n_tests"] == 0


def test_a_model_string_that_names_no_provider_is_passed_unchanged(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": BENCHMARK}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["harbor", "run"]:
            _ran(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "qwen3.5-4b", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker"])
    assert code == 0
    # The server's model id names no provider, so the string is handed to the harness unchanged instead of being
    # mapped to a provider the run never used (issue #91).
    assert "--skip-model-parsing-and-provider-mapping" in calls[0]
    # The unchanged name reaches the agent's client only with an API format (issue #755).
    assert calls[0][calls[0].index("--api-format") + 1] == "openai_chat_completions"
    assert calls[0][calls[0].index("--model") + 1] == "qwen3.5-4b"


@pytest.mark.parametrize("name", ["Qwen/Qwen3.6-35B-A3B", "openai/gpt-oss-20b"])
def test_a_model_string_with_a_slash_is_passed_unchanged_too(tmp_path, monkeypatch, name):
    """Issue #840: vLLM answers to the Hub id it loaded, and an id can start with a provider's name, so the name the
    server answers to is handed over unchanged with the API format whatever it holds."""
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": BENCHMARK}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["harbor", "run"]:
            _ran(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", name, "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker"])
    assert code == 0
    assert "--skip-model-parsing-and-provider-mapping" in calls[0]
    assert calls[0][calls[0].index("--api-format") + 1] == "openai_chat_completions"
    assert calls[0][calls[0].index("--model") + 1] == name
    record = json.loads((run_dir / "agentic" / "agentic_harbor.json").read_text(encoding="utf-8"))
    assert record["model_handed"] == {"model": name, "api_format": "openai_chat_completions",
                                      "provider_mapping": "skipped"}


@pytest.mark.parametrize("key", ["n_samples", "n_attempts"])
def test_the_trial_count_is_read_under_either_name_harbor_wrote(tmp_path, key):
    """harbor 0.28 writes `n_samples`; earlier versions wrote `n_attempts` (issue #749)."""
    config = {"job_name": STAMP, key: 5, "n_concurrent_trials": 8,
              "agents": [{"name": AGENT, "model_name": "edited"}], "environment": {"type": "docker"},
              "datasets": [{"name": DATASET, "version": "2.1", "ref": REF}]}
    job = _job(tmp_path / "out", [], config=config)
    assert capability.harbor_settings(job.parent)["n_attempts"] == 5



@pytest.mark.parametrize("legacy", [False, True])
def test_the_trials_are_read_from_each_trial_dir_or_from_the_job_result(tmp_path, legacy):
    """harbor writes each trial to its own dir and none into the job's result (issue #751)."""
    trials = [_trial("t1", "t1__a", "passed"), _trial("t1", "t1__b", "failed"), _trial("t2", "t2__a", "not_read")]
    _job(tmp_path / "out", trials, legacy=legacy)
    entries = capability.trial_results(tmp_path / "out", BENCHMARK)
    assert sorted(entries) == ["t1", "t2"]
    assert [t["status"] for t in entries["t1"]["trials"]] == ["passed", "failed"]
    assert entries["t2"]["usable"] is False


def test_a_job_whose_trials_cannot_all_be_found_records_nothing(tmp_path, monkeypatch):
    """The harness counts 2 trials and only 1 is on disk, so the run stops (issue #751)."""
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def fake_run(cmd, **kwargs):
        job = _job(Path(cmd[cmd.index("--jobs-dir") + 1]), [_trial("t1", "t1__a", "passed")])
        result = json.loads((job / "result.json").read_text(encoding="utf-8"))
        result["n_total_trials"] = 2
        (job / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="harbor names 2 trials"):
        capability.run_agentic("harbor", "http://127.0.0.1:8000/v1", tmp_path / "out", model_name="edited",
                               agent={"name": AGENT}, environment={"type": "docker"})



def test_a_comparison_read_on_a_job_missing_a_trial_stops(tmp_path):
    """The check is made where the trials are read, so a later comparison cannot pair a share of the job (issue
    #751 review round 1)."""
    job = _job(tmp_path / "out", [_trial("t1", "t1__a", "passed"), _trial("t2", "t2__a", "failed")])
    (job / "t2__a" / "result.json").unlink()
    with pytest.raises(RuntimeError, match="harbor names 2 trials"):
        capability.item_entries(tmp_path / "out", BENCHMARK)



@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_trial_files_without_a_readable_job_result_are_not_read(tmp_path, damage):
    """An interrupted job names no count, so its trial files cannot be shown complete (issue #751 review round 2)."""
    job = _job(tmp_path / "out", [_trial("t1", "t1__a", "passed")])
    if damage == "missing":
        (job / "result.json").unlink()
    else:
        (job / "result.json").write_text('{"n_total_tri', encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot be shown complete"):
        capability.trial_results(tmp_path / "out", BENCHMARK)
