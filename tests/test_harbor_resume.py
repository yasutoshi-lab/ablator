"""A Harbor job stopped part way is continued with `harbor jobs resume`, and the result reads as one call through
would read it (issue #905). CPU only: the CI runner has no card, so the job dirs are fixtures and `subprocess.run` is
patched."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from ablator.cli import main
from ablator.evaluate import capability
from ablator.manifest import init_manifest
from tests.test_terminal_bench import AGENT, DATASET, REF, STAMP, _config_root, _trial

TASKS = ("task-a", "task-b", "task-c")
ENDPOINT = "http://127.0.0.1:8000/v1"


def _config(cmd: list[str]) -> dict:
    """The job config `harbor run` writes for the flags it was handed (the fields harbor 0.28 names)."""
    def value(flag):
        # the last one, as harbor's parser reads a flag named twice
        at = [i for i, arg in enumerate(cmd) if arg == flag]
        return cmd[at[-1] + 1] if at else None

    kwargs = dict(cmd[i + 1].split("=", 1) for i, arg in enumerate(cmd) if arg == "--agent-kwarg")
    named = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--include-task-name"]
    return {"job_name": STAMP, "n_samples": int(value("-k") or 1),
            "n_concurrent_trials": int(value("--n-concurrent") or 4),
            "agents": [{"name": value("--agent"), "model_name": value("--model"), "base_url": value("--base-url"),
                        "model_api_format": value("--api-format"), "skip_model_parsing": True,
                        "kwargs": {key: capability.harbor_kwarg_value(v) for key, v in kwargs.items()}}],
            "environment": {"type": value("--env")},
            "datasets": [{"name": DATASET, "ref": REF, "task_names": named or None}]}


def _write(job: Path, config: dict | None, trials: list[dict], total: int) -> None:
    job.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (job / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (job / "result.json").write_text(json.dumps({"schema_version": 1, "n_total_trials": total,
                                                 "stats": {"evals": {}}}), encoding="utf-8")
    for trial in trials:
        (job / trial["trial_name"]).mkdir(parents=True, exist_ok=True)
        (job / trial["trial_name"] / "result.json").write_text(json.dumps(trial), encoding="utf-8")


def _all_trials(tasks=TASKS) -> list[dict]:
    return [_trial(task, f"{task}__{i}", status="passed" if task != "task-b" else "failed")
            for task in tasks for i in range(2)]


class Harbor:
    """`harbor run` that writes the whole job, or stops after the first trials (the rest cut short with
    `CancelledError`), and `harbor jobs resume` that removes the trials of the error types it was handed and runs the
    rest, as harbor 0.28 does."""

    def __init__(self, stop: bool = False, killed: bool = False):
        self.stop, self.killed, self.calls = stop, killed, []

    def __call__(self, cmd, **kwargs):
        self.calls.append(list(cmd))
        if cmd[:2] == ["harbor", "run"]:
            job = Path(cmd[cmd.index("--jobs-dir") + 1]) / STAMP
            trials = _all_trials(_config(cmd)["datasets"][0]["task_names"] or TASKS)
            if self.stop or self.killed:
                done = trials[:3] + [{**trials[3], "reward_valid": False,
                                      "exception_info": {"exception_type": "CancelledError"}}]
                _write(job, _config(cmd), done, len(done))
                if self.killed:
                    raise SystemExit("killed")
                return subprocess.CompletedProcess(cmd, 130, stdout="", stderr="Cancelled")
            _write(job, _config(cmd), trials, len(trials))
        elif cmd[:3] == ["harbor", "jobs", "resume"]:
            job = Path(cmd[cmd.index("-p") + 1])
            drop = {cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-f"}
            for child in job.iterdir():
                record = capability._read_json(child / "result.json") if child.is_dir() else {}
                if (record.get("exception_info") or {}).get("exception_type") in drop:
                    shutil.rmtree(child)
            named = capability._read_json(job / "config.json")["datasets"][0]["task_names"] or TASKS
            _write(job, None, _all_trials(named), len(_all_trials(named)))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


@pytest.fixture(autouse=True)
def _harbor_version(monkeypatch):
    """The harbor the test names, so a resume reads a version the runner's PATH does not decide (issue #987)."""
    monkeypatch.setattr(capability, "command_version", lambda command: {
        "version": "0.28.0", "command": f"/usr/bin/{command}", "read_from": "the test"})


def _call(tmp_path, monkeypatch, harbor, name="run", extra=()):
    root = tmp_path / "configs"
    if not root.exists():
        _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / name
    if not run_dir.exists():
        init_manifest(run_dir, model="fixture", config="agentic")
    monkeypatch.setattr(subprocess, "run", harbor)
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker",
                 "--trials-per-task", "2", "--n-concurrent", "2", "--agent-kwarg", "max_tokens=1024", *extra])
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]
    return code, event, run_dir


def _record(run_dir: Path) -> dict:
    return json.loads((run_dir / "agentic" / "agentic_harbor.json").read_text(encoding="utf-8"))


def test_a_resumed_job_reads_as_one_call_through(tmp_path, monkeypatch):
    code, _, straight = _call(tmp_path, monkeypatch, Harbor(), name="straight")
    assert code == 0

    code, event, run_dir = _call(tmp_path, monkeypatch, Harbor(stop=True))
    assert code == 1 and event["status"] == "error" and "exit 130" in event["details"]["error"]
    harbor = Harbor()
    code, event, run_dir = _call(tmp_path, monkeypatch, harbor, extra=["--resume"])
    assert code == 0 and event["status"] == "ok"
    # the job already there is continued, the cut-short trials run again, and nothing is started anew
    job = run_dir / "agentic" / "harbor" / STAMP
    assert harbor.calls == [["harbor", "jobs", "resume", "-p", str(job), "-f", "CancelledError"]]

    one, resumed = _record(straight), _record(run_dir)
    for key in ("scores", "items", "checks", "metrics_named", "settings", "job_name", "benchmarks"):
        # the two runs sit in dirs of their own, so a path is read relative to each
        assert (json.dumps(resumed[key]).replace(str(run_dir), "<run>")
                == json.dumps(one[key]).replace(str(straight), "<run>")), key
    assert set(one) == set(resumed)
    assert one["resumed"] is False and one["sessions"]["resumed"] == 0
    assert resumed["resumed"] is True

    sessions = resumed["sessions"]
    assert sessions["job_name"] == STAMP and sessions["resumed"] == 1
    assert [entry["kind"] for entry in sessions["sessions"]] == ["run", "resume"]
    assert sessions["sessions"][0]["exit"] == 130 and sessions["sessions"][1]["exit"] == 0
    assert sessions["sessions"][1]["retried_error_types"] == ["CancelledError"]
    assert sessions["sessions"][1]["retried_trials"] == ["task-b__1"]
    assert all(entry["started_at"] and entry["finished_at"] for entry in sessions["sessions"])
    first, second = (entry["elapsed_seconds"] for entry in sessions["sessions"])
    assert sessions["elapsed_seconds_before_resume"] == first
    assert sessions["elapsed_seconds_after_resume"] == second
    assert sessions["elapsed_seconds_total"] == round(first + second, 1) == resumed["elapsed_seconds"]
    assert sessions["elapsed_known_for_every_call"] is True
    # the event names the resume and the error types it ran again
    details = event["details"]
    assert details["resume"] is True and details["resume_retry_errors"] == ["CancelledError"]
    assert details["sessions"]["resumed"] == 1


@pytest.mark.parametrize("extra, named", [
    (["--trials-per-task", "3"], "trials per task"),
    (["--n-concurrent", "4"], "trials at once"),
    (["--agent", "other-agent"], "agent"),
    (["--environment", "daytona"], "environment"),
    (["--server-model", "another"], "model"),
    (["--endpoint", "http://127.0.0.1:9000/v1"], "endpoint"),
    (["--agent-kwarg", "temperature=0.7"], "agent kwargs"),
    (["--sample-fraction", "0.5", "--seed", "0"], "tasks drawn"),
])
def test_a_call_that_names_other_conditions_is_refused(tmp_path, monkeypatch, extra, named):
    _call(tmp_path, monkeypatch, Harbor(stop=True))
    listing = Harbor()

    def harbor(cmd, **kwargs):
        if cmd[:2] == ["harbor", "download"]:
            out = Path(cmd[cmd.index("-o") + 1]) / "terminal-bench-2-1"
            for task in TASKS:
                (out / task).mkdir(parents=True, exist_ok=True)
                (out / task / "task.toml").write_text("", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return listing(cmd, **kwargs)

    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume", *extra])
    assert code == 1 and event["status"] == "error"
    assert "ran under other conditions" in event["details"]["error"] and f"{named}:" in event["details"]["error"]
    assert not any(cmd[:3] == ["harbor", "jobs", "resume"] for cmd in listing.calls)


def test_a_resumed_share_draws_the_same_tasks(tmp_path, monkeypatch):
    def with_listing(inner):
        def harbor(cmd, **kwargs):
            if cmd[:2] == ["harbor", "download"]:
                out = Path(cmd[cmd.index("-o") + 1]) / "terminal-bench-2-1"
                for task in TASKS:
                    (out / task).mkdir(parents=True, exist_ok=True)
                    (out / task / "task.toml").write_text("", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return inner(cmd, **kwargs)
        return harbor

    share = ["--sample-fraction", "0.67", "--seed", "0"]
    code, _, _ = _call(tmp_path, monkeypatch, with_listing(Harbor(stop=True)), extra=share)
    assert code == 1
    code, event, run_dir = _call(tmp_path, monkeypatch, with_listing(Harbor()), extra=["--resume", *share])
    assert code == 0, event
    assert _record(run_dir)["sample"]["full_seconds_estimate"] is not None


def test_a_dir_with_no_job_is_refused(tmp_path, monkeypatch):
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume"])
    assert code == 1 and "no Harbor job to resume" in event["details"]["error"]
    assert harbor.calls == []


def test_harness_args_are_held_to_the_first_calls_and_not_handed_on(tmp_path, monkeypatch):
    """Review round 6: the job runs under the flags its first call named, so the record names them again."""
    _call(tmp_path, monkeypatch, Harbor(stop=True), extra=["--harness-args=--debug"])
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume"])
    assert code == 1 and "started with --harness-args ['--debug']" in event["details"]["error"]
    assert harbor.calls == []
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume", "--harness-args=--debug"])
    assert code == 0 and event["details"]["harness_args"] == ["--debug"]
    # `harbor jobs resume` takes none of `harbor run`'s flags
    assert len(harbor.calls) == 1 and harbor.calls[0][-2:] == ["-f", "CancelledError"]
    assert "--debug" not in harbor.calls[0]


def test_the_error_types_named_replace_the_default(tmp_path, monkeypatch):
    _call(tmp_path, monkeypatch, Harbor(stop=True))
    harbor = Harbor()
    code, event, run_dir = _call(tmp_path, monkeypatch, harbor,
                                 extra=["--resume", "--resume-retry-error", "CancelledError",
                                        "--resume-retry-error", "AgentTimeoutError"])
    assert code == 0
    assert harbor.calls[0][-4:] == ["-f", "CancelledError", "-f", "AgentTimeoutError"]
    assert event["details"]["resume_retry_errors"] == ["CancelledError", "AgentTimeoutError"]
    assert _record(run_dir)["sessions"]["sessions"][1]["retried_error_types"] == ["CancelledError",
                                                                                  "AgentTimeoutError"]


def test_retry_errors_without_resume_are_refused(tmp_path, monkeypatch):
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume-retry-error", "CancelledError"])
    assert code == 1 and "does not resume" in event["details"]["error"]
    assert harbor.calls == []


def test_a_call_killed_before_it_wrote_its_end_is_named(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        _call(tmp_path, monkeypatch, Harbor(killed=True))
    # the end was written on the way out; take it back to read as a call that could not write it
    agentic = tmp_path / "run" / "agentic" / "harbor"
    sessions = capability._read_sessions(agentic)
    assert sessions[0]["exit"] == "interrupted" and sessions[0]["job_name"] == STAMP
    sessions[0].update(finished_at=None, elapsed_seconds=None, exit=None, job_name=None)
    capability._write_sessions(agentic, sessions)

    code, _, run_dir = _call(tmp_path, monkeypatch, Harbor(), extra=["--resume"])
    assert code == 0
    record = _record(run_dir)
    read = record["sessions"]
    # the call is taken as the job's, and the totals that would hold its time are not given
    assert [entry["kind"] for entry in read["sessions"]] == ["run", "resume"]
    assert read["elapsed_seconds_total"] is None and read["elapsed_seconds_before_resume"] is None
    assert read["elapsed_seconds_after_resume"] is not None
    assert read["elapsed_known_for_every_call"] is False and read["elapsed_not_recorded_for"]
    # the job's time is not given as this call's; this call's is named apart (review round 1)
    assert record["elapsed_seconds"] is None and record["elapsed_seconds_this_call"] is not None


def test_only_harbor_resumes(tmp_path):
    with pytest.raises(RuntimeError, match="no job to resume"):
        capability.run_agentic("evalscope", ENDPOINT, tmp_path, resume=True, model_name="m")


def test_a_kwarg_is_compared_as_harbor_reads_it():
    assert capability.harbor_kwarg_value("1024") == 1024
    assert capability.harbor_kwarg_value("True") is True
    assert capability.harbor_kwarg_value("terse") == "terse"


CHILD = """
import signal, sys, time
from pathlib import Path
out = Path(sys.argv[1])
def closed(*_):
    time.sleep(0.3)  # the trials take a moment to be written as cut short
    out.write_text("closed on SIGTERM", encoding="utf-8")
    sys.exit(3)
signal.signal(signal.SIGTERM, closed if sys.argv[2] == "closes" else signal.SIG_IGN)
out.write_text("started", encoding="utf-8")
time.sleep(30)
"""


def _interrupt_after(seconds: float, started: Path):
    """Raise KeyboardInterrupt in this thread once the child has started, as a Ctrl-C would."""
    import os
    import signal
    import threading

    def fire():
        import time
        deadline = time.monotonic() + 10
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(seconds)
        os.kill(os.getpid(), signal.SIGINT)

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    threading.Thread(target=fire, daemon=True).start()
    return previous


def test_an_interrupted_harbor_is_handed_one_sigterm_and_waited_for(tmp_path):
    import signal
    import sys

    out = tmp_path / "child"
    previous = _interrupt_after(0.2, out)
    try:
        with pytest.raises(KeyboardInterrupt):
            capability.run_letting_harbor_stop([sys.executable, "-c", CHILD, str(out), "closes"], grace=20)
    finally:
        signal.signal(signal.SIGINT, previous)
    # the child, in a session of its own, was not hit by the Ctrl-C; it closed on the SIGTERM and was waited for
    assert out.read_text(encoding="utf-8") == "closed on SIGTERM"


def test_a_harbor_that_does_not_stop_is_killed_after_the_grace(tmp_path):
    import signal
    import sys
    import time

    out = tmp_path / "child"
    previous = _interrupt_after(0.2, out)
    started = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            capability.run_letting_harbor_stop([sys.executable, "-c", CHILD, str(out), "ignores"], grace=1)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert time.monotonic() - started < 15 and out.read_text(encoding="utf-8") == "started"


def test_a_harbor_run_to_its_end_returns_its_output(tmp_path):
    import sys

    done = capability.run_letting_harbor_stop([sys.executable, "-c", "print('ok'); import sys; sys.exit(2)"])
    assert done.returncode == 2 and done.stdout.strip() == "ok"


def test_a_trial_left_with_no_result_is_named_as_unfinished(tmp_path, monkeypatch):
    _call(tmp_path, monkeypatch, Harbor(stop=True))
    job = tmp_path / "run" / "agentic" / "harbor" / STAMP
    (job / "task-c__0").mkdir()
    (job / "task-c__0" / "config.json").write_text("{}", encoding="utf-8")

    def resume(cmd, **kwargs):
        if cmd[:3] == ["harbor", "jobs", "resume"]:
            shutil.rmtree(job / "task-c__0")
        return Harbor()(cmd, **kwargs)

    code, _, run_dir = _call(tmp_path, monkeypatch, resume, extra=["--resume"])
    assert code == 0
    assert _record(run_dir)["sessions"]["sessions"][1]["unfinished_trials"] == ["task-c__0"]


def test_a_call_that_names_another_server_is_refused(tmp_path, monkeypatch):
    """Review round 1: the job's config does not name the server's flags, so they are compared with the earlier call's."""
    _call(tmp_path, monkeypatch, Harbor(stop=True), extra=["--server-args=--max-model-len 32768"])
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume", "--server-args=--max-model-len 8192"])
    assert code == 1 and "answers of two servers" in event["details"]["error"]
    assert harbor.calls == []
    code, _, _ = _call(tmp_path, monkeypatch, Harbor(), extra=["--resume", "--server-args=--max-model-len 32768"])
    assert code == 0


@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP"])
def test_a_call_stopped_by_a_signal_hands_harbor_the_same_stop(tmp_path, signame):
    """Review round 1: a SIGTERM or SIGHUP to this call no longer reaches harbor in its own session, so it is handed on."""
    import os
    import signal
    import sys
    import threading
    import time

    out = tmp_path / "child"

    def fire():
        deadline = time.monotonic() + 10
        while not out.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.2)
        os.kill(os.getpid(), getattr(signal, signame))

    before = signal.getsignal(getattr(signal, signame))
    threading.Thread(target=fire, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        capability.run_letting_harbor_stop([sys.executable, "-c", CHILD, str(out), "closes"], grace=20)
    assert out.read_text(encoding="utf-8") == "closed on SIGTERM"
    # the handler is put back once harbor has ended
    assert signal.getsignal(getattr(signal, signame)) is before


def test_a_job_whose_earlier_server_is_not_known_is_not_resumed(tmp_path, monkeypatch):
    """Review round 2: a call that recorded no server cannot be shown to have used this one."""
    _call(tmp_path, monkeypatch, Harbor(stop=True))
    agentic = tmp_path / "run" / "agentic" / "harbor"
    sessions = capability._read_sessions(agentic)
    for entry in sessions:
        entry.pop("server", None)
    capability._write_sessions(agentic, sessions)
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume"])
    assert code == 1 and "is not known for every call" in event["details"]["error"]
    assert harbor.calls == []


def test_a_job_with_no_recorded_call_is_not_resumed(tmp_path, monkeypatch):
    _call(tmp_path, monkeypatch, Harbor(stop=True))
    (tmp_path / "run" / "agentic" / "harbor" / capability.HARBOR_SESSIONS).unlink()
    code, event, _ = _call(tmp_path, monkeypatch, Harbor(), extra=["--resume"])
    assert code == 1 and "no call of this job was recorded" in event["details"]["error"]


def test_from_another_thread_harbor_stays_in_the_callers_group(tmp_path, monkeypatch):
    """Review round 2: no handler can be set off the main thread, so harbor is not put out of reach of a signal."""
    import sys
    import threading

    seen = {}
    real = subprocess.Popen

    def popen(cmd, **kwargs):
        seen["isolated"] = kwargs.get("start_new_session")
        return real(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    thread = threading.Thread(target=lambda: capability.run_letting_harbor_stop([sys.executable, "-c", "pass"]))
    thread.start()
    thread.join(30)
    assert seen["isolated"] is False
    capability.run_letting_harbor_stop([sys.executable, "-c", "pass"])
    assert seen["isolated"] is True


def test_a_call_that_names_other_weights_under_the_same_alias_is_refused(tmp_path, monkeypatch):
    """Review round 3: `--server-model` can stay the same while `--model` names other weights."""
    _call(tmp_path, monkeypatch, Harbor(stop=True), extra=["--server-model", "served"])
    run_dir = tmp_path / "run"
    harbor = Harbor()
    monkeypatch.setattr(subprocess, "run", harbor)
    code = main(["agentic", "--model", "other-weights", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(tmp_path / "configs"), "--agent", AGENT, "--environment", "docker",
                 "--trials-per-task", "2", "--n-concurrent", "2", "--agent-kwarg", "max_tokens=1024",
                 "--server-model", "served", "--resume"])
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]
    assert code == 1 and "answers of two servers" in event["details"]["error"]
    assert harbor.calls == []


def test_a_share_that_draws_the_same_tasks_under_another_fraction_is_refused(tmp_path, monkeypatch):
    """Review round 4: 0.67 and 0.7 of three tasks both draw two, and the seed draws the same two."""
    def with_listing(inner):
        def harbor(cmd, **kwargs):
            if cmd[:2] == ["harbor", "download"]:
                out = Path(cmd[cmd.index("-o") + 1]) / "terminal-bench-2-1"
                for task in TASKS:
                    (out / task).mkdir(parents=True, exist_ok=True)
                    (out / task / "task.toml").write_text("", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return inner(cmd, **kwargs)
        return harbor

    _call(tmp_path, monkeypatch, with_listing(Harbor(stop=True)), extra=["--sample-fraction", "0.67", "--seed", "0"])
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, with_listing(harbor),
                           extra=["--resume", "--sample-fraction", "0.7", "--seed", "0"])
    assert code == 1 and "started with the share" in event["details"]["error"]
    assert not any(cmd[:3] == ["harbor", "jobs", "resume"] for cmd in harbor.calls)


def test_a_restarted_server_is_the_same_server():
    """Review round 5: a restart changes the process and the instance id, not what answers."""
    engine = {"engine": "llama.cpp", "commit": "abc", "gguf": "/m.gguf", "ram_budget_gib": 40}
    before = {"model_id": "m", "args": ["--ctx", "8192"], "engine_read_from": "/a.json",
              "engine": {**engine, "process": {"pid": 1, "start_ticks": 10}, "instance_id": "i1"}}
    after = {"model_id": "m", "args": ["--ctx", "8192"], "engine_read_from": "/b.json",
             "engine": {**engine, "process": {"pid": 2, "start_ticks": 20}, "instance_id": "i2"}}
    assert capability.server_identity(before) == capability.server_identity(after)
    other = {**after, "engine": {**after["engine"], "commit": "def"}}
    assert capability.server_identity(before) != capability.server_identity(other)


RESUME_CHILD = """#!{python}
import sys, time
from pathlib import Path
out = Path(sys.argv[3])
out.write_text("started", encoding="utf-8")
try:
    time.sleep(30)
except KeyboardInterrupt:
    time.sleep(0.3)
    out.write_text("closed on SIGINT", encoding="utf-8")
    sys.exit(130)
"""


def test_an_interrupted_resume_is_handed_sigint(tmp_path):
    """Review round 7: `harbor jobs resume` sets no SIGTERM handler and ends at once on it, while SIGINT is read as the
    KeyboardInterrupt its trials close on."""
    import signal
    import sys

    script = tmp_path / "harbor"
    script.write_text(RESUME_CHILD.format(python=sys.executable), encoding="utf-8")
    script.chmod(0o755)
    out = tmp_path / "child"
    previous = _interrupt_after(0.2, out)
    try:
        with pytest.raises(KeyboardInterrupt):
            capability.run_letting_harbor_stop([str(script), "jobs", "resume", str(out)], grace=20)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert out.read_text(encoding="utf-8") == "closed on SIGINT"


def test_a_job_started_with_harness_args_resumes_on_the_same_call(tmp_path, monkeypatch):
    """Review rounds 7 and 8: harness args change fields of the job's config (counts, agent kwargs, task filters) the
    call's own flags do not name, so the same call is held to the first call's conditions and flags instead."""
    extra = ["--harness-args=--n-concurrent 8 --agent-kwarg temperature=0.2 -i task-a"]
    _call(tmp_path, monkeypatch, Harbor(stop=True), extra=extra)
    config = json.loads((tmp_path / "run" / "agentic" / "harbor" / STAMP / "config.json").read_text(encoding="utf-8"))
    assert config["n_concurrent_trials"] == 8
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume", *extra])
    assert harbor.calls and harbor.calls[0][:3] == ["harbor", "jobs", "resume"], event
    # another count is still refused, through the first call's own conditions
    _call(tmp_path, monkeypatch, Harbor(stop=True), name="other", extra=extra)
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, name="other",
                           extra=["--resume", "--trials-per-task", "3", *extra])
    assert code == 1 and "trials_per_task" in event["details"]["error"] and harbor.calls == []


def test_with_harness_args_a_share_still_reads_the_tasks_the_job_holds(tmp_path, monkeypatch):
    """Review round 9: a listing that changed since the job began draws other tasks, and the job holds the old ones."""
    listing = list(TASKS)

    def with_listing(inner):
        def harbor(cmd, **kwargs):
            if cmd[:2] == ["harbor", "download"]:
                out = Path(cmd[cmd.index("-o") + 1]) / "terminal-bench-2-1"
                for task in listing:
                    (out / task).mkdir(parents=True, exist_ok=True)
                    (out / task / "task.toml").write_text("", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            return inner(cmd, **kwargs)
        return harbor

    extra = ["--sample-fraction", "0.67", "--seed", "0", "--harness-args=--n-concurrent 8"]
    _call(tmp_path, monkeypatch, with_listing(Harbor(stop=True)), extra=extra)
    listing[:] = ["task-x", "task-y", "task-z"]
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, with_listing(harbor), extra=["--resume", *extra])
    assert code == 1 and "tasks drawn:" in event["details"]["error"]
    assert not any(cmd[:3] == ["harbor", "jobs", "resume"] for cmd in harbor.calls)


def test_harbor_reads_its_own_job_beside_another_harness_dir(tmp_path):
    """Issue #972: a timestamped dir another harness wrote is not read as the Harbor job."""
    (tmp_path / "2026-12-15__09-00-00").mkdir()
    (tmp_path / "2026-12-15__09-00-00" / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "20261215_101500" / "configs").mkdir(parents=True)
    assert capability.harbor_job_dir(tmp_path).name == "2026-12-15__09-00-00"
    assert capability.harbor_jobs(tmp_path) == [tmp_path / "2026-12-15__09-00-00"]


def test_a_job_started_in_the_side_dir_is_still_resumed_there(tmp_path, monkeypatch):
    """Issue #972: a job written before each runner had a dir of its own is resumed where it is."""
    init_manifest(tmp_path / "run", model="fixture", config="agentic")
    legacy = tmp_path / "run" / "agentic" / STAMP
    legacy.mkdir(parents=True)
    (legacy / "config.json").write_text("{}", encoding="utf-8")
    seen = {}

    def fake(runner, endpoint, out_dir, **kwargs):
        seen["out"] = Path(out_dir)
        raise RuntimeError("stop here")

    monkeypatch.setattr(capability, "run_agentic", fake)
    _call(tmp_path, monkeypatch, lambda *a, **k: None)
    assert seen["out"] == tmp_path / "run" / "agentic"


def test_a_job_resumed_in_the_side_dir_is_read_beside_another_harness_dir(tmp_path, monkeypatch):
    """Issue #972 (review round 2): a side dir a job was started in can hold an evalscope dir written after it; the
    resumed job is the one read."""
    code, _, run_dir = _call(tmp_path, monkeypatch, Harbor(stop=True))
    assert code == 1
    side = run_dir / "agentic"
    for path in list((side / "harbor").iterdir()):
        shutil.move(str(path), str(side / path.name))
    (side / "harbor").rmdir()
    (side / "20991231_000000" / "configs").mkdir(parents=True)
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume"])
    assert code == 0, event
    assert harbor.calls == [["harbor", "jobs", "resume", "-p", str(side / STAMP), "-f", "CancelledError"]]
    assert event["details"]["run_dir_read_from"] == str(side / STAMP)
    assert "20991231_000000" in event["details"]["runs_in_the_dir_not_read"]


def test_a_resume_under_another_harbor_is_refused(tmp_path, monkeypatch):
    """Issue #987: the harbor each call ran under is recorded, and a resume under another version is refused before
    harbor runs; the same version resumes, and the record names the versions that ran the job."""
    installed = {"version": "0.28.0"}
    monkeypatch.setattr(capability, "command_version", lambda command: {
        "version": installed["version"], "command": f"/usr/bin/{command}", "read_from": "the test"})
    _call(tmp_path, monkeypatch, Harbor(stop=True))
    installed["version"] = "0.29.0"  # harbor upgraded before the resume
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume"])
    assert code == 1 and "issue #987" in event["details"]["error"] and "'0.28.0'" in event["details"]["error"]
    assert harbor.calls == []
    installed["version"] = "0.28.0"
    code, _, run_dir = _call(tmp_path, monkeypatch, Harbor(), extra=["--resume"])
    assert code == 0
    sessions = capability.harbor_sessions(run_dir / "agentic" / "harbor", STAMP)
    assert [v["version"] for v in sessions["harness_versions"]] == ["0.28.0"]


def test_a_job_whose_earlier_harbor_is_not_known_is_not_resumed(tmp_path, monkeypatch):
    """Issue #987: a call recorded before the version was can not be shown to have run under this harbor."""
    _call(tmp_path, monkeypatch, Harbor(stop=True))
    agentic = tmp_path / "run" / "agentic" / "harbor"
    sessions = capability._read_sessions(agentic)
    for entry in sessions:
        entry.pop("harness_version", None)
    capability._write_sessions(agentic, sessions)
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume"])
    assert code == 1 and "harbor that ran the job" in event["details"]["error"]
    assert harbor.calls == []


def test_a_resume_whose_harbor_version_was_not_read_is_refused(tmp_path, monkeypatch):
    """Issue #987 (review round 1): two versions that were not read are not shown to be one."""
    _call(tmp_path, monkeypatch, Harbor(stop=True))
    monkeypatch.setattr(capability, "command_version", lambda command: {
        "version": "unknown", "command": f"/usr/bin/{command}", "read_from": "`harbor --version` named no version"})
    harbor = Harbor()
    code, event, _ = _call(tmp_path, monkeypatch, harbor, extra=["--resume"])
    assert code == 1 and "was not read" in event["details"]["error"]
    assert harbor.calls == []


class KeyedHarbor(Harbor):
    """Harbor that keeps the environment each launch was handed."""

    def __init__(self):
        super().__init__()
        self.envs = []

    def __call__(self, cmd, **kwargs):
        self.envs.append(kwargs.get("env"))
        return super().__call__(cmd, **kwargs)


def test_harbor_is_handed_a_placeholder_key_when_the_environment_holds_none(tmp_path, monkeypatch):
    """Issue #904: harbor's client sends no request without an API key, so every trial failed before the model was
    called; a call without one hands harbor a placeholder, and the record names which key was read, never its value."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    harbor = KeyedHarbor()
    code, _, run_dir = _call(tmp_path, monkeypatch, harbor)
    assert code == 0 and harbor.envs[0]["OPENAI_API_KEY"] == capability.HARBOR_PLACEHOLDER_API_KEY
    assert "placeholder" in _record(run_dir)["api_key_read_as"]


def test_a_key_the_environment_holds_is_passed_on_and_not_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-the-test-key")
    harbor = KeyedHarbor()
    code, _, run_dir = _call(tmp_path, monkeypatch, harbor)
    assert code == 0 and harbor.envs[0] is None
    record = (run_dir / "agentic" / "agentic_harbor.json").read_text(encoding="utf-8")
    assert "sk-the-test-key" not in record and "not recorded" in _record(run_dir)["api_key_read_as"]


def test_the_stopping_launch_hands_harbor_the_environment(monkeypatch):
    """The launch that lets harbor stop on an interruption passes the environment to the process."""
    seen = {}

    class Proc:
        returncode = 0

        def communicate(self, timeout=None):
            return "", ""

    def popen(cmd, **kwargs):
        seen.update(kwargs)
        return Proc()

    monkeypatch.setattr(subprocess, "Popen", popen)
    capability.run_letting_harbor_stop(["harbor", "run"], env={"OPENAI_API_KEY": "EMPTY"})
    assert seen["env"] == {"OPENAI_API_KEY": "EMPTY"}
