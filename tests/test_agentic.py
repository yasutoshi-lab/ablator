"""The Agentic harness wiring (docs/evaluation.md 4.3.1, issue #15).

The harness runs as an external process, so the record has to carry the runner, the endpoint, the tasks
and the server it talked to — including when the harness is not installed. A missing harness is an error,
not a silent skip, and the event still says what was asked for, so a run cannot read as an evaluation
that happened.

`subprocess.run` is patched: what is under test is what the command records and how a failure is
reported, not whether BFCL or tau2-bench is installed here.
"""

from __future__ import annotations

import stat
import subprocess
from pathlib import Path

import pytest
import yaml

from ablator.cli import main
from ablator.manifest import init_manifest


def _yaml_load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_agentic_records_the_runner_and_the_server_identity(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), kwargs.get("env")))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir),
                 "--runner", "bfcl", "--endpoint", "http://127.0.0.1:8000/v1",
                 "--server-model", "edited-artifact",
                 "--server-args", "--gpu-memory-utilization 0.9",
                 "--tasks", "no_function,logic", "--harness-args", "--max-tokens 2048"])
    assert code == 0

    # The harness was called with the served model name as `--model`, the endpoint via OPENAI_BASE_URL,
    # placeholder OPENAI_API_KEY, the tasks, and the extra flags passed unchanged (issue #1515).
    assert calls[0][0] == ["bfcl", "generate", "--model", "edited-artifact", "--backend", "openai",
                           "--test-category", "no_function,logic", "--max-tokens", "2048"]
    assert calls[0][1] is not None
    assert calls[0][1]["OPENAI_BASE_URL"] == "http://127.0.0.1:8000/v1"
    assert calls[0][1]["OPENAI_API_KEY"] == "EMPTY"

    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["event"] == "agentic" and event["status"] == "ok"
    details = event["details"]
    # The server is not started by ablator, but its identity is part of the measurement: the same
    # harness against a differently configured server is a different number.
    assert details["server"] == {"model_id": "edited-artifact",
                                 "args": ["--gpu-memory-utilization", "0.9"]}
    assert details["tasks"] == ["no_function", "logic"]
    assert details["runner"] == "bfcl"
    assert details["endpoint"] == "http://127.0.0.1:8000/v1"


def test_a_missing_harness_is_recorded_as_an_error_not_a_skip(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def missing(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(subprocess, "run", missing)

    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir),
                 "--runner", "tau2", "--endpoint", "http://127.0.0.1:8000/v1"])
    assert code == 1

    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["event"] == "agentic" and event["status"] == "error"
    assert "not installed" in event["details"]["error"]
    # What was asked for is still recorded: the run shows an evaluation that was attempted and failed,
    # not one that was performed.
    assert event["details"]["runner"] == "tau2" and event["details"]["tasks"] == []
    assert event["details"]["server"]["model_id"] == "fixture"


def test_a_failing_harness_is_not_reported_as_a_result(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def failing(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="task set not found")

    monkeypatch.setattr(subprocess, "run", failing)

    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "tau2"])
    assert code == 1
    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["status"] == "error"
    assert "task set not found" in event["details"]["error"]


def test_the_command_line_cannot_ask_for_an_unknown_runner():
    from ablator.cli import build_parser

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["agentic", "--model", "m", "--run-dir", "r", "--runner", "swe_bench"])


def test_a_side_writes_its_own_record_and_ties_it_to_the_event(monkeypatch, tmp_path):
    """Issue #547: each side keeps its record, and the record names the event that wrote it."""
    import json

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""))
    for side in ("base", "edited"):
        assert main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                     "--side", side, "--tasks", "other_benchmark"]) == 0
        event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
        record = json.loads((run_dir / "agentic" / side / "agentic_evalscope.json").read_text(encoding="utf-8"))
        assert event["details"]["side"] == side and event["details"]["model"] == "fixture"
        assert record["record_id"] == event["details"]["record_id"] and record["side"] == side
    assert not (run_dir / "agentic" / "agentic_evalscope.json").exists()


def test_a_side_is_refused_for_a_runner_that_records_no_scores(tmp_path):
    """PR #556 review round 26: BFCL and tau2 write no scores into the record, so no side of theirs is compared."""
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    for runner in ("bfcl", "tau2"):
        assert main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", runner,
                     "--side", "base"]) == 1
    assert not (run_dir / "agentic").exists()


def test_the_launchers_record_names_the_engine_beside_the_flags(monkeypatch, tmp_path):
    import json

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    rec = tmp_path / "server.json"
    rec.write_text(json.dumps({
        "engine": "llama.cpp", "commit": "b" * 40, "gpu_archs": "86", "gguf": "/g/m.gguf",
        "source": {"repo": "org/m", "revision": "a" * 40, "outtype": "bf16"},
        "process": {"pid": 4242, "start_ticks": 777},
        "server_args": "-c 8 -ngl 42 --alias fixture --host 0.0.0.0 --port 8000", "host_memory_gib": 25.0, "ram_budget_gib": 48.0}))
    base = ["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "bfcl", "--tasks", "logic"]
    import ablator.cli as cli_mod

    # the server at the endpoint is the one the record names: llama-server reports its file and alias on /props
    live = {"model_path": "/g/m.gguf", "model_alias": "fixture"}
    monkeypatch.setattr(cli_mod, "live_server_props", lambda endpoint: live)
    # and it is the process the launcher started, still running: pid 4242, started at tick 777 on this machine
    started = {4242: 777}
    monkeypatch.setattr(cli_mod, "process_started_at", lambda pid: started.get(pid))
    assert main([*base, "--server-record", str(rec)]) == 0
    server = _yaml_load(run_dir / "manifest.yaml")["events"][-1]["details"]["server"]
    assert server["args"] == ["-c", "8", "-ngl", "42", "--alias", "fixture", "--host", "0.0.0.0", "--port", "8000"]
    assert server["engine"]["engine"] == "llama.cpp" and server["engine"]["source"]["revision"] == "a" * 40
    assert server["engine_read_from"] == str(rec)
    # the same flags named again are one description of the server; other flags are refused
    assert main([*base, "--server-record", str(rec), "--server-args",
                 "-c 8 -ngl 42 --alias fixture --host 0.0.0.0 --port 8000"]) == 0
    # a record of a server on another port than the endpoint the harness reads is refused
    assert main([*base, "--server-record", str(rec), "--endpoint", "http://127.0.0.1:8001/v1"]) == 1
    # a wildcard bind answers on this machine only: another machine's endpoint on the same port is refused, and
    # this machine's own address is read
    monkeypatch.setattr(cli_mod, "is_local_address", lambda name: name in {"gpu-host", "192.0.2.5"})
    assert main([*base, "--server-record", str(rec), "--endpoint", "http://192.0.2.7:8000/v1"]) == 1
    assert main([*base, "--server-record", str(rec), "--endpoint", "http://192.0.2.5:8000/v1"]) == 0
    # an IPv4 wildcard does not answer on the IPv6 loopback, where another server can listen on the same port
    assert main([*base, "--server-record", str(rec), "--endpoint", "http://[::1]:8000/v1"]) == 1
    # and a name is not read as an address: `localhost` can resolve to ::1 first
    assert main([*base, "--server-record", str(rec), "--endpoint", "http://localhost:8000/v1"]) == 1
    # a named loopback is that listener only
    data = json.loads(rec.read_text())
    rec.write_text(json.dumps({**data, "server_args": data["server_args"].replace("0.0.0.0", "127.0.0.1")}))
    assert main([*base, "--server-record", str(rec), "--endpoint", "http://[::1]:8000/v1"]) == 1
    assert main([*base, "--server-record", str(rec), "--endpoint", "http://localhost:8000/v1"]) == 1
    assert main([*base, "--server-record", str(rec)]) == 0
    rec.write_text(json.dumps(data))
    assert main([*base, "--server-record", str(rec), "--server-args", "-c 16"]) == 1
    # the recorded process gone, or another process under its pid, is not the recorded server
    started[4242] = 900
    assert main([*base, "--server-record", str(rec)]) == 1
    started[4242] = 777
    # a record whose start the launcher could not read names no process that can be checked
    data = json.loads(rec.read_text())
    rec.write_text(json.dumps({**data, "process": {"pid": 4242, "start_ticks": None}}))
    started[4242] = None
    assert main([*base, "--server-record", str(rec)]) == 1
    rec.write_text(json.dumps(data))
    started[4242] = 777
    # a server that took the port after the recorded one, or nothing answering, is not the recorded server
    live.update(model_path="/g/other.gguf")
    assert main([*base, "--server-record", str(rec)]) == 1
    # the refused call is recorded, so it supersedes the earlier result of the same call
    last = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert last["event"] == "agentic" and last["status"] != "ok" and "--server-record" in str(last)
    monkeypatch.setattr(cli_mod, "live_server_props", lambda endpoint: None)
    assert main([*base, "--server-record", str(rec)]) == 1
    rec.write_text("{}")
    assert main([*base, "--server-record", str(rec)]) == 1


def test_a_record_whose_flags_the_shell_cannot_split_is_refused(tmp_path):
    import json

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    rec = tmp_path / "server.json"
    rec.write_text(json.dumps({"engine": "llama.cpp", "server_args": "-c '8"}))
    assert main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "bfcl",
                 "--server-record", str(rec)]) == 1


def test_a_local_address_is_one_this_machine_can_bind():
    from ablator.cli import is_local_address

    assert is_local_address("127.0.0.1")
    # TEST-NET-1 (RFC 5737) is assigned to no machine, so no interface here holds it
    assert not is_local_address("192.0.2.123")


def test_flags_the_shell_cannot_split_are_recorded_as_a_refused_call(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    base = ["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "bfcl", "--tasks", "logic"]
    assert main(base) == 0
    rec = tmp_path / "server.json"
    rec.write_text('{"engine": "llama.cpp", "server_args": "-c 8"}')
    for extra in (["--server-args", "-c '8"], ["--server-record", str(rec), "--server-args", "-c '8"]):
        assert main([*base, *extra]) == 1
        last = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
        assert last["event"] == "agentic" and last["status"] != "ok"


def test_a_strata_servers_record_is_read_as_the_server_at_the_endpoint(monkeypatch, tmp_path):
    import json

    import ablator.cli as cli_mod

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    rec = tmp_path / "server.json"
    rec.write_text(json.dumps({
        "engine": "strata", "commit": "c" * 40, "patches": "d" * 64, "gpu_archs": "86", "gguf": "/g/m.gguf",
        "source": {"repo": "org/m", "revision": "a" * 40, "outtype": "bf16"}, "tokenizer": "e" * 64,
        "process": {"pid": 4243, "start_ticks": 778}, "instance_id": "i1",
        "server_args": "--alias fixture --host 127.0.0.1 --port 8000 --ctx 8192 --parallel 1", "ram_budget_gib": 48.0}))
    base = ["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "bfcl", "--tasks", "logic"]
    # Strata's server lists the model it answers to on /v1/models, and it is the process the launcher started
    models = ["fixture"]
    monkeypatch.setattr(cli_mod, "live_server_models", lambda endpoint: models)
    instance = ["i1"]
    monkeypatch.setattr(cli_mod, "live_server_instance", lambda endpoint: instance[0])
    started = {4243: 778}
    monkeypatch.setattr(cli_mod, "process_started_at", lambda pid: started.get(pid))
    # /props is llama-server's: a Strata record never asks for it
    monkeypatch.setattr(cli_mod, "live_server_props", lambda endpoint: pytest.fail("/props read for Strata"))
    assert main([*base, "--server-record", str(rec)]) == 0
    server = _yaml_load(run_dir / "manifest.yaml")["events"][-1]["details"]["server"]
    assert server["engine"]["engine"] == "strata" and server["engine"]["patches"] == "d" * 64
    assert server["engine"]["tokenizer"] == "e" * 64 and server["engine"]["instance_id"] == "i1"
    # another server that took the port while the recorded process lives on names another instance
    instance[0] = "i2"
    assert main([*base, "--server-record", str(rec)]) == 1
    instance[0] = None
    assert main([*base, "--server-record", str(rec)]) == 1
    instance[0] = "i1"
    # another model at the endpoint, nothing answering, or the recorded process gone is not the recorded server
    models[:] = ["other"]
    assert main([*base, "--server-record", str(rec)]) == 1
    monkeypatch.setattr(cli_mod, "live_server_models", lambda endpoint: None)
    assert main([*base, "--server-record", str(rec)]) == 1
    monkeypatch.setattr(cli_mod, "live_server_models", lambda endpoint: ["fixture"])
    started[4243] = 900
    assert main([*base, "--server-record", str(rec)]) == 1


def test_cmd_agentic_local_server_redacts_json_judge_secrets_and_enforces_guard(monkeypatch, tmp_path, capsys):
    """Issue #1504: local-server cmd_agentic redacts JSON --judge secrets and always runs assert_no_secrets_in_record."""
    import json

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  long_context:\n    enabled: true\n    judge_model: default-judge\n    max_context: 8192\n",
        encoding="utf-8",
    )

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        work = Path(cmd[cmd.index("--work-dir") + 1])
        model_id = cmd[cmd.index("--model") + 1]
        rep_dir = work / "reports" / model_id
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "aa_lcr.json").write_text(
            json.dumps({"score": 0.75, "metrics": [{"name": "acc", "score": 0.75}]}),
            encoding="utf-8",
        )
        (work / "configs").mkdir(parents=True, exist_ok=True)
        (work / "configs" / "task_config.yaml").write_text(
            f"api_url: {cmd[cmd.index('--api-url') + 1]}\neval_type: openai_api\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    judge_json = json.dumps({
        "models": [
            {
                "model_id": "judge-m",
                "api_url": "https://juser:jpass12345678@127.0.0.1:9000/v1?api_key=sk-JQUERY123456789012#frag",
                "api_key": "sk-proj-judgesecret1234567890",
                "token": "plain-judge-token-12345678",
                "headers": {
                    "Authorization": "Bearer bearer-secret-1234567890",
                    "X-Api-Key": "x-api-key-secret-12345678",
                },
                "max_tokens": 256,
            }
        ]
    })

    rc = main([
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--side", "base",
        "--tasks", "aa_lcr",
        "--endpoint", "http://127.0.0.1:8000/v1",
        "--judge", judge_json,
    ])
    assert rc == 0
    out_text = capsys.readouterr().out

    # Subprocess still received live judge config for local-server evaluation.
    live_judge_arg = json.loads(seen_cmds[-1][seen_cmds[-1].index("--judge") + 1])
    assert live_judge_arg["models"][0]["api_key"] == "sk-proj-judgesecret1234567890"

    # All persisted records and stdout must mask every judge secret while retaining model_id/sanitized api_url.
    manifest_text = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    latest_path = run_dir / "agentic" / "base" / "agentic_evalscope.json"
    latest_text = latest_path.read_text(encoding="utf-8")
    record_files = list((run_dir / "agentic" / "base" / "records").glob("agentic_evalscope.*.json"))
    assert len(record_files) == 1
    record_text = record_files[0].read_text(encoding="utf-8")

    secrets = (
        "juser", "jpass12345678", "sk-JQUERY123456789012",
        "sk-proj-judgesecret1234567890", "plain-judge-token-12345678",
        "bearer-secret-1234567890", "x-api-key-secret-12345678",
    )
    for blob in (manifest_text, latest_text, record_text, out_text):
        for secret in secrets:
            assert secret not in blob

    latest_data = json.loads(latest_text)
    j0 = latest_data["judge"]["models"][0]
    assert j0["model_id"] == "judge-m"
    assert j0["api_url"] == "https://127.0.0.1:9000/v1"
    assert j0["api_key"] == "[REDACTED]"
    assert j0["token"] == "[REDACTED]"
    assert j0["headers"]["Authorization"] == "[REDACTED]"
    assert j0["headers"]["X-Api-Key"] == "[REDACTED]"
    assert j0["max_tokens"] == 256

    # Malformed JSON --judge containing a secret must not echo the secret into manifest.yaml.
    rc_bad_json = main([
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--tasks", "aa_lcr",
        "--judge", '{"api_key": "malformed-secret-12345678", broken',
    ])
    assert rc_bad_json == 1
    assert "malformed-secret-12345678" not in (run_dir / "manifest.yaml").read_text(encoding="utf-8")

    # Even with provider_spec is None, assert_no_secrets_in_record must fail closed if a secret enters the record.
    leaked_token = "sk-ant-leakedlocal1234567890"
    with pytest.raises(RuntimeError, match="REFUSED to write record"):
        main([
            "agentic",
            "--model", "fixture",
            "--run-dir", str(run_dir),
            "--config-root", str(cfg_root),
            "--runner", "evalscope",
            "--tasks", "aa_lcr",
            "--harness-args", f"--extra-token {leaked_token}",
        ])
    assert leaked_token not in (run_dir / "manifest.yaml").read_text(encoding="utf-8")


def test_cmd_agentic_credential_endpoint_live_harness_sanitized_records_and_clean_failure(
    monkeypatch, tmp_path, capsys,
):
    """Issue #1504: credential-bearing --endpoint reaches the live harness, strips credentials in all records,
    and records harness failures cleanly without re-raising in the exception handler."""
    import json

    from ablator.evaluate import capability as cap_mod

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  long_context:\n    enabled: true\n    judge_model: default-judge\n    max_context: 8192\n"
        "  agent_environment:\n    enabled: true\n    agent: terminus-2\n    environment: docker\n    trials_per_task: 1\n",
        encoding="utf-8",
    )

    live_ep = "http://user:pass@127.0.0.1:8000/v1?api_key=sk-ep-secret"
    safe_ep = "http://127.0.0.1:8000/v1"
    seen_cmds: list[list[str]] = []
    mode = {"evalscope": "ok"}

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[0] == "evalscope":
            if mode["evalscope"] == "fail":
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr=f"connection error talking to {live_ep} (token sk-ep-secret)"
                )
            work = Path(cmd[cmd.index("--work-dir") + 1])
            model_id = cmd[cmd.index("--model") + 1]
            rep_dir = work / "reports" / model_id
            rep_dir.mkdir(parents=True, exist_ok=True)
            (rep_dir / "aa_lcr.json").write_text(
                json.dumps({"score": 0.80, "metrics": [{"name": "acc", "score": 0.80}]}),
                encoding="utf-8",
            )
            (work / "configs").mkdir(parents=True, exist_ok=True)
            ev_type = "mock" if mode["evalscope"] == "wrong_backend" else "openai_api"
            (work / "configs" / "task_config.yaml").write_text(
                f"api_url: {cmd[cmd.index('--api-url') + 1]}\neval_type: {ev_type}\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "harbor":
            jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
            job = jobs / "2026-12-20__10-00-00"
            job.mkdir(parents=True, exist_ok=True)
            model_id = cmd[cmd.index("--model") + 1]
            (job / "config.json").write_text(
                json.dumps({"job_name": job.name, "agents": [{"name": "terminus-2", "model_name": model_id, "base_url": live_ep}]}),
                encoding="utf-8",
            )
            (job / "result.json").write_text(
                json.dumps({"n_total_trials": 1, "stats": {"evals": {"tb": {"n_trials": 1, "metrics": [{"mean": 0.5}]}}}}),
                encoding="utf-8",
            )
            trial_dir = job / "task_0__trial1"
            trial_dir.mkdir(parents=True, exist_ok=True)
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "trial_name": "task_0__trial1",
                    "task_name": "task_0",
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "exception_info": None,
                }),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(cap_mod, "run_letting_harbor_stop", fake_run)
    monkeypatch.setattr(cap_mod, "command_version", lambda name: {"version": "1.0.0", "command": name, "read_from": "test"})

    # 1. evalscope success: live endpoint reaches harness, sanitized endpoint persisted everywhere.
    rc_es = main([
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--side", "base",
        "--tasks", "aa_lcr",
        "--endpoint", live_ep,
    ])
    assert rc_es == 0
    es_out = capsys.readouterr().out
    assert seen_cmds[-1][seen_cmds[-1].index("--api-url") + 1] == live_ep
    live_judge = json.loads(seen_cmds[-1][seen_cmds[-1].index("--judge") + 1])
    assert live_judge["models"][0]["api_url"] == live_ep

    es_latest = run_dir / "agentic" / "base" / "agentic_evalscope.json"
    es_records = list((run_dir / "agentic" / "base" / "records").glob("agentic_evalscope.*.json"))
    assert len(es_records) == 1
    assert json.loads(es_latest.read_text(encoding="utf-8"))["model_endpoint"] == safe_ep
    assert json.loads(es_latest.read_text(encoding="utf-8"))["judge"]["models"][0]["api_url"] == safe_ep
    es_ev = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert es_ev["status"] == "ok" and es_ev["details"]["endpoint"] == safe_ep
    for blob in (
        (run_dir / "manifest.yaml").read_text(encoding="utf-8"),
        es_latest.read_text(encoding="utf-8"),
        es_records[0].read_text(encoding="utf-8"),
        es_out,
    ):
        assert "user:pass" not in blob and "sk-ep-secret" not in blob

    # 2. harbor success: live --base-url reaches harbor; harbor_sessions.json, record, and manifest strip credentials.
    rc_hb = main([
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--side", "base",
        "--tasks", "terminal_bench",
        "--endpoint", live_ep,
    ])
    assert rc_hb == 0
    hb_out = capsys.readouterr().out
    assert seen_cmds[-1][seen_cmds[-1].index("--base-url") + 1] == live_ep
    hb_latest = run_dir / "agentic" / "base" / "agentic_harbor.json"
    hb_sessions = run_dir / "agentic" / "base" / "harbor" / "harbor_sessions.json"
    assert json.loads(hb_latest.read_text(encoding="utf-8"))["model_endpoint"] == safe_ep
    for blob in (
        (run_dir / "manifest.yaml").read_text(encoding="utf-8"),
        hb_latest.read_text(encoding="utf-8"),
        hb_sessions.read_text(encoding="utf-8"),
        hb_out,
    ):
        assert "user:pass" not in blob and "sk-ep-secret" not in blob

    # 3. Harness failures (non-zero exit echoing credentials AND wrong-backend error) record cleanly without re-raising.
    for fail_mode in ("fail", "wrong_backend"):
        mode["evalscope"] = fail_mode
        rc_fail = main([
            "agentic",
            "--model", "fixture",
            "--run-dir", str(run_dir),
            "--config-root", str(cfg_root),
            "--runner", "evalscope",
            "--side", "base",
            "--tasks", "aa_lcr",
            "--endpoint", live_ep,
        ])
        assert rc_fail == 1
        captured = capsys.readouterr()
        err_ev = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
        assert err_ev["status"] == "error"
        assert err_ev["details"]["endpoint"] == safe_ep
        for blob in ((run_dir / "manifest.yaml").read_text(encoding="utf-8"), captured.err, captured.out):
            assert "user:pass" not in blob and "sk-ep-secret" not in blob


def test_cmd_agentic_non_secret_query_param_matching_model_name_succeeds(monkeypatch, tmp_path):
    """Issue #1504: non-secret URL query params like api-version=2024-10-01 must not trigger false-positive secret checks."""
    import json

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="gpt-4o-2024-10-01", config="agentic")
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  instruction_following:\n    enabled: true\n",
        encoding="utf-8",
    )

    live_ep = "https://example.openai.azure.com/v1?api-version=2024-10-01"
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        work = Path(cmd[cmd.index("--work-dir") + 1])
        model_id = cmd[cmd.index("--model") + 1]
        rep_dir = work / "reports" / model_id
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "ifbench.json").write_text(
            json.dumps({"score": 0.9, "metrics": [{"name": "prompt_level_strict", "score": 0.9}]}),
            encoding="utf-8",
        )
        (work / "configs").mkdir(parents=True, exist_ok=True)
        (work / "configs" / "task_config.yaml").write_text(
            f"api_url: {cmd[cmd.index('--api-url') + 1]}\neval_type: openai_api\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    rc = main([
        "agentic",
        "--model", "gpt-4o-2024-10-01",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--side", "base",
        "--tasks", "ifbench",
        "--endpoint", live_ep,
    ])
    assert rc == 0
    assert seen_cmds[-1][seen_cmds[-1].index("--api-url") + 1] == live_ep
    ev = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert ev["status"] == "ok"
    assert ev["details"]["model"] == "gpt-4o-2024-10-01"
    assert ev["details"]["endpoint"] == "https://example.openai.azure.com/v1"
    latest = json.loads((run_dir / "agentic" / "base" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert latest["model_id"] == "gpt-4o-2024-10-01"
    assert latest["model_endpoint"] == "https://example.openai.azure.com/v1"


def test_harbor_resume_preserves_non_secret_query_and_scrubs_retained_harness_configs(
    monkeypatch, tmp_path, capsys,
):
    """Issue #1504 round 2: Harbor resume compares non-secret query params (e.g. api-version) while ignoring
    credentials, and retained Harbor/EvalScope config files are scrubbed on disk across success and error paths."""
    import json

    from ablator.evaluate import capability as cap_mod

    # 1. Harbor resume detects non-secret query param mismatch while ignoring credentials and query order.
    base_cfg = {
        "n_samples": 1,
        "n_concurrent_trials": 4,
        "datasets": [{"name": cap_mod.TERMINAL_BENCH["dataset"]}],
        "environment": {"type": "docker"},
        "agents": [{
            "name": "terminus-2",
            "model_name": "fixture",
            "base_url": "https://u:p@example.openai.azure.com/v1?region=eastus&api-version=2024-10-01&api_key=sk-1",
            "model_api_format": cap_mod.HARBOR_API_FORMAT,
            "kwargs": {},
        }],
    }
    common_kw = {
        "model_name": "fixture",
        "agent": {"name": "terminus-2"},
        "environment": {"type": "docker"},
        "n_attempts": 1,
        "n_concurrent": 4,
        "agent_kwargs": {},
        "drawn": None,
    }
    assert cap_mod.harbor_resume_mismatches(
        base_cfg,
        model_endpoint="https://example.openai.azure.com/v1?api-version=2024-10-01&region=eastus",
        **common_kw,
    ) == []
    mismatches = cap_mod.harbor_resume_mismatches(
        base_cfg,
        model_endpoint="https://example.openai.azure.com/v1?api-version=2025-01-01&region=eastus",
        **common_kw,
    )
    assert len(mismatches) == 1 and "endpoint:" in mismatches[0]
    assert "2024-10-01" in mismatches[0] and "2025-01-01" in mismatches[0]
    assert "sk-1" not in mismatches[0] and "u:p" not in mismatches[0]

    cond_a = cap_mod.harbor_call_conditions(
        "https://u:p@example.openai.azure.com/v1?api-version=2024-10-01&api%5Fkey=secret%2Dvalue",
        "fixture", {"name": "terminus-2"}, {"type": "docker"}, 1, 4, {},
    )
    cond_b = cap_mod.harbor_call_conditions(
        "https://example.openai.azure.com/v1?api-version=2024-10-01",
        "fixture", {"name": "terminus-2"}, {"type": "docker"}, 1, 4, {},
    )
    cond_c = cap_mod.harbor_call_conditions(
        "https://example.openai.azure.com/v1?api-version=2025-01-01",
        "fixture", {"name": "terminus-2"}, {"type": "docker"}, 1, 4, {},
    )
    assert cond_a == cond_b and cond_a["endpoint"] == "https://example.openai.azure.com/v1?api-version=2024-10-01"
    assert cond_a != cond_c

    # 2. Retained Harbor config.json and EvalScope configs/task_config.yaml are scrubbed on BOTH success and error.
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  long_context:\n    enabled: true\n    judge_model: default-judge\n    max_context: 8192\n"
        "  agent_environment:\n    enabled: true\n    agent: terminus-2\n    environment: docker\n    trials_per_task: 1\n",
        encoding="utf-8",
    )

    live_ep = (
        "https://alice:epsecret123@example.openai.azure.com/v1"
        "?api-version=2024-10-01&api%5Fkey=secret%2Dvalue"
    )
    judge_json = json.dumps({
        "models": [{
            "model_id": "judge-m",
            "api_url": "https://juser:jpass12345@127.0.0.1:9000/v1?api%5Fkey=judge%2Dsecret",
            "api_key": "judge-raw-key-12345678",
        }]
    })
    mode = {"harbor_rc": 0, "evalscope_rc": 0}
    hb_stamp = {"name": "2026-12-20__10-00-00"}

    def fake_run(cmd, **kwargs):
        if cmd[0] == "harbor":
            jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
            job = jobs / hb_stamp["name"]
            job.mkdir(parents=True, exist_ok=True)
            model_id = cmd[cmd.index("--model") + 1]
            base_url = cmd[cmd.index("--base-url") + 1]
            (job / "config.json").write_text(
                json.dumps({
                    "job_name": job.name,
                    "n_samples": 1,
                    "n_concurrent_trials": 4,
                    "datasets": [{"name": cap_mod.TERMINAL_BENCH["dataset"]}],
                    "environment": {"type": "docker"},
                    "agents": [{
                        "name": "terminus-2",
                        "model_name": model_id,
                        "base_url": base_url,
                        "model_api_format": cap_mod.HARBOR_API_FORMAT,
                        "kwargs": {},
                    }],
                }),
                encoding="utf-8",
            )
            trial_dir = job / "task_0__trial1"
            trial_dir.mkdir(parents=True, exist_ok=True)
            (trial_dir / "config.json").write_text(
                json.dumps({"agent": {"name": "terminus-2", "base_url": base_url, "username": "alice"}}),
                encoding="utf-8",
            )
            if mode["harbor_rc"] != 0:
                return subprocess.CompletedProcess(
                    cmd, mode["harbor_rc"], stdout="", stderr=f"harbor failed calling {base_url} (user alice)"
                )
            (job / "result.json").write_text(
                json.dumps({"n_total_trials": 1, "stats": {"evals": {"tb": {"n_trials": 1, "metrics": [{"mean": 0.5}]}}}}),
                encoding="utf-8",
            )
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "trial_name": "task_0__trial1",
                    "task_name": "task_0",
                    "config": {"agent": {"base_url": base_url}},
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "exception_info": None,
                }),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "evalscope":
            work = Path(cmd[cmd.index("--work-dir") + 1])
            run_sub = work / "20261220_100000" if mode["evalscope_rc"] == 0 else work
            model_id = cmd[cmd.index("--model") + 1]
            api_url = cmd[cmd.index("--api-url") + 1]
            raw_judge = json.loads(cmd[cmd.index("--judge") + 1])
            (run_sub / "configs").mkdir(parents=True, exist_ok=True)
            cfg_payload = {
                "api_url": api_url,
                "eval_type": "openai_api",
                "judge": raw_judge,
                "judge_model_args": {
                    "api_url": raw_judge["models"][0]["api_url"],
                    "api_key": raw_judge["models"][0]["api_key"],
                    "username": "juser",
                },
            }
            (run_sub / "configs" / "task_config.yaml").write_text(
                yaml.safe_dump(cfg_payload),
                encoding="utf-8",
            )
            (run_sub / "configs" / "task_config.json").write_text(
                json.dumps(cfg_payload),
                encoding="utf-8",
            )
            if mode["evalscope_rc"] != 0:
                return subprocess.CompletedProcess(
                    cmd, mode["evalscope_rc"], stdout="", stderr=f"evalscope failed calling {api_url}"
                )
            rep_dir = run_sub / "reports" / model_id
            rep_dir.mkdir(parents=True, exist_ok=True)
            (rep_dir / "aa_lcr.json").write_text(
                json.dumps({"score": 0.80, "metrics": [{"name": "acc", "score": 0.80}]}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(cap_mod, "run_letting_harbor_stop", fake_run)
    monkeypatch.setattr(cap_mod, "command_version", lambda name: {"version": "1.0.0", "command": name, "read_from": "test"})

    leaked_tokens = (
        "alice:epsecret123",
        "alice",
        "epsecret123",
        "secret%2Dvalue",
        "secret-value",
        "juser:jpass12345",
        "juser",
        "jpass12345",
        "judge%2Dsecret",
        "judge-secret",
        "judge-raw-key-12345678",
    )

    # 2a. Harbor success: config.json, trial config.json, trial result.json scrubbed while preserving api-version!
    rc_hb_ok = main([
        "agentic", "--model", "fixture", "--run-dir", str(run_dir), "--config-root", str(cfg_root),
        "--runner", "harbor", "--side", "base", "--tasks", "terminal_bench", "--endpoint", live_ep,
    ])
    assert rc_hb_ok == 0
    hb_job_dir = run_dir / "agentic" / "base" / "harbor" / "2026-12-20__10-00-00"
    hb_cfg_text = (hb_job_dir / "config.json").read_text(encoding="utf-8")
    hb_trial_cfg_text = (hb_job_dir / "task_0__trial1" / "config.json").read_text(encoding="utf-8")
    hb_trial_res_text = (hb_job_dir / "task_0__trial1" / "result.json").read_text(encoding="utf-8")
    for blob in (hb_cfg_text, hb_trial_cfg_text, hb_trial_res_text):
        for tok in leaked_tokens:
            assert tok not in blob
    hb_cfg_loaded = json.loads(hb_cfg_text)
    assert hb_cfg_loaded["agents"][0]["base_url"] == "https://example.openai.azure.com/v1?api-version=2024-10-01"
    # Scrubbed config.json keeps harbor_resume_mismatches passing for same api-version and rejecting different one.
    assert cap_mod.harbor_resume_mismatches(hb_cfg_loaded, model_endpoint=live_ep, **common_kw) == []
    assert cap_mod.harbor_resume_mismatches(
        hb_cfg_loaded,
        model_endpoint="https://example.openai.azure.com/v1?api-version=2025-01-01",
        **common_kw,
    )

    # 2b. Harbor error: config.json written before non-zero exit is STILL scrubbed, and error text redacts encoded secret!
    mode["harbor_rc"] = 2
    hb_stamp["name"] = "2026-12-20__10-05-00"
    rc_hb_err = main([
        "agentic", "--model", "fixture", "--run-dir", str(run_dir), "--config-root", str(cfg_root),
        "--runner", "harbor", "--side", "base", "--tasks", "terminal_bench", "--endpoint", live_ep,
    ])
    assert rc_hb_err == 1
    hb_err_out = capsys.readouterr()
    hb_err_cfg_text = (run_dir / "agentic" / "base" / "harbor" / "2026-12-20__10-05-00" / "config.json").read_text(encoding="utf-8")
    manifest_text = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    for blob in (hb_err_cfg_text, manifest_text, hb_err_out.err, hb_err_out.out):
        for tok in leaked_tokens:
            assert tok not in blob
    assert json.loads(hb_err_cfg_text)["agents"][0]["base_url"] == "https://example.openai.azure.com/v1?api-version=2024-10-01"

    # 2c. EvalScope success (timestamped) AND error (direct): configs/task_config.{yaml,json} scrub secrets on disk.
    for rc_mode, expected_rc in ((0, 0), (1, 1)):
        mode["evalscope_rc"] = rc_mode
        rc_es = main([
            "agentic", "--model", "fixture", "--run-dir", str(run_dir), "--config-root", str(cfg_root),
            "--runner", "evalscope", "--side", "base", "--tasks", "aa_lcr",
            "--endpoint", live_ep, "--judge", judge_json,
        ])
        assert rc_es == expected_rc
        es_io = capsys.readouterr()
        es_base = run_dir / "agentic" / "base" / "evalscope"
        es_run_sub = es_base / "20261220_100000" if rc_mode == 0 else es_base
        task_cfg_text = (es_run_sub / "configs" / "task_config.yaml").read_text(encoding="utf-8")
        task_cfg_json_text = (es_run_sub / "configs" / "task_config.json").read_text(encoding="utf-8")
        manifest_text = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
        for blob in (task_cfg_text, task_cfg_json_text, manifest_text, es_io.err, es_io.out):
            for tok in leaked_tokens:
                assert tok not in blob
        for loaded in (yaml.safe_load(task_cfg_text), json.loads(task_cfg_json_text)):
            assert loaded["api_url"] == "https://example.openai.azure.com/v1?api-version=2024-10-01"
            assert loaded["eval_type"] == "openai_api"
            assert loaded["judge"]["models"][0]["api_key"] == "[REDACTED]"
            assert loaded["judge_model_args"]["api_key"] == "[REDACTED]"


def test_harbor_resume_restores_live_endpoint_credentials_and_rescrubs_on_exit(
    monkeypatch, tmp_path,
):
    """Issue #1504 round 3: Harbor --resume temporarily restores live endpoint credentials into
    retained job/trial configs for `harbor jobs resume` and always re-scrubs them on exit or error."""
    import json

    from ablator.evaluate import capability as cap_mod

    out_dir = tmp_path / "harbor_out"
    live_ep = (
        "https://alice:epsecret123@example.openai.azure.com/v1"
        "?api-version=2024-10-01&api%5Fkey=secret%2Dvalue"
    )
    sanitized_ep = "https://example.openai.azure.com/v1?api-version=2024-10-01"
    unrelated_ep = "https://unrelated.example.com/v1"
    leaked_tokens = (
        "alice:epsecret123",
        "epsecret123",
        "secret%2Dvalue",
        "secret-value",
    )
    stamp = "2026-12-21__11-00-00"
    server = {"model_id": "fixture", "args": [], "model": "fixture", "revision": None, "model_path": None}
    common_kw = {
        "tasks": ["terminal_bench"],
        "model_name": "fixture",
        "agent": {"name": "terminus-2"},
        "environment": {"type": "docker"},
        "n_attempts": 1,
        "n_concurrent": 4,
        "agent_kwargs": {},
        "server": server,
    }

    monkeypatch.setattr(
        cap_mod,
        "command_version",
        lambda name: {"version": "0.28.0", "command": name, "read_from": "test"},
    )

    resume_state: dict[str, object] = {"mode": "ok", "observed": {}}

    def fake_harbor(cmd, **kwargs):
        if cmd[:2] == ["harbor", "run"]:
            jobs_dir = Path(cmd[cmd.index("--jobs-dir") + 1])
            base_url = cmd[cmd.index("--base-url") + 1]
            assert base_url == live_ep
            job_dir = jobs_dir / stamp
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / "config.json").write_text(
                json.dumps({
                    "job_name": stamp,
                    "n_samples": 1,
                    "n_concurrent_trials": 4,
                    "datasets": [{"name": cap_mod.TERMINAL_BENCH["dataset"]}],
                    "environment": {"type": "docker"},
                    "agents": [{
                        "name": "terminus-2",
                        "model_name": "fixture",
                        "base_url": base_url,
                        "model_api_format": cap_mod.HARBOR_API_FORMAT,
                        "kwargs": {},
                    }],
                }),
                encoding="utf-8",
            )
            t0 = job_dir / "task_0__trial1"
            t0.mkdir(parents=True, exist_ok=True)
            (t0 / "config.json").write_text(
                json.dumps({
                    "agent": {
                        "name": "terminus-2",
                        "base_url": base_url,
                        "kwargs": {
                            "base_url": base_url,
                            "nested": {"base_url": unrelated_ep},
                        },
                    },
                }),
                encoding="utf-8",
            )
            (t0 / "result.json").write_text(
                json.dumps({
                    "trial_name": "task_0__trial1",
                    "task_name": "task_0",
                    "config": {"agent": {"base_url": base_url}},
                    "verifier_result": None,
                    "exception_info": {"exception_type": "CancelledError"},
                    "reward_valid": False,
                }),
                encoding="utf-8",
            )
            t1 = job_dir / "task_1__trial1"
            t1.mkdir(parents=True, exist_ok=True)
            (t1 / "config.json").write_text(
                json.dumps({"agent": {"name": "terminus-2", "base_url": unrelated_ep}}),
                encoding="utf-8",
            )
            (job_dir / "result.json").write_text(
                json.dumps({"n_total_trials": 1, "stats": {"evals": {}}}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        assert cmd[:4] == ["harbor", "jobs", "resume", "-p"]
        job_dir = Path(cmd[4])
        if resume_state["mode"] == "missing":
            raise FileNotFoundError("harbor")

        job_cfg_live = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
        t0_cfg_live = json.loads((job_dir / "task_0__trial1" / "config.json").read_text(encoding="utf-8"))
        t1_cfg_live = json.loads((job_dir / "task_1__trial1" / "config.json").read_text(encoding="utf-8"))
        sessions_during = (out_dir / "harbor_sessions.json").read_text(encoding="utf-8")
        resume_state["observed"] = {
            "job_base_url": job_cfg_live["agents"][0]["base_url"],
            "job_cfg_mode": (job_dir / "config.json").stat().st_mode & 0o077,
            "t0_base_url": t0_cfg_live["agent"]["base_url"],
            "t0_kwarg_base_url": t0_cfg_live["agent"]["kwargs"]["base_url"],
            "t0_nested_unrelated": t0_cfg_live["agent"]["kwargs"]["nested"]["base_url"],
            "t1_unrelated": t1_cfg_live["agent"]["base_url"],
            "sessions_during": sessions_during,
        }
        if resume_state["mode"] == "fail":
            return subprocess.CompletedProcess(
                cmd, 2, stdout="", stderr=f"resume failed calling {job_cfg_live['agents'][0]['base_url']}",
            )
        # Simulate Harbor completing the retried trial using the live URL from config.json.
        (job_dir / "task_0__trial1" / "result.json").write_text(
            json.dumps({
                "trial_name": "task_0__trial1",
                "task_name": "task_0",
                "config": {"agent": {"base_url": job_cfg_live["agents"][0]["base_url"]}},
                "verifier_result": {"rewards": {"reward": 1}},
                "exception_info": None,
                "reward_valid": True,
            }),
            encoding="utf-8",
        )
        (job_dir / "result.json").write_text(
            json.dumps({
                "n_total_trials": 1,
                "stats": {"evals": {"tb": {"n_trials": 1, "metrics": [{"mean": 1.0}]}}},
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _assert_disk_clean(job_dir: Path, result_obj: dict | None = None) -> None:
        blobs = [
            (job_dir / "config.json").read_text(encoding="utf-8"),
            (job_dir / "task_0__trial1" / "config.json").read_text(encoding="utf-8"),
            (job_dir / "task_0__trial1" / "result.json").read_text(encoding="utf-8"),
            (out_dir / "harbor_sessions.json").read_text(encoding="utf-8"),
            (out_dir / "agentic_harbor.json").read_text(encoding="utf-8"),
        ]
        if result_obj is not None:
            blobs.append(json.dumps(result_obj))
        for blob in blobs:
            assert "api%5Fkey" not in blob
            for tok in leaked_tokens:
                assert tok not in blob
        job_cfg = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
        t0_cfg = json.loads((job_dir / "task_0__trial1" / "config.json").read_text(encoding="utf-8"))
        assert job_cfg["agents"][0]["base_url"] == sanitized_ep
        assert t0_cfg["agent"]["base_url"] == sanitized_ep
        assert t0_cfg["agent"]["kwargs"]["base_url"] == sanitized_ep
        assert t0_cfg["agent"]["kwargs"]["nested"]["base_url"] == unrelated_ep

    # Step 1: initial run scrubs retained job/trial configs while preserving non-secret api-version.
    res1 = cap_mod.run_agentic("harbor", live_ep, out_dir, resume=False, run=fake_harbor, **common_kw)
    job_dir = out_dir / stamp
    _assert_disk_clean(job_dir, res1)

    # Plant external symlinks inside the job dir to verify symlink containment on restore.
    ext_dir = tmp_path / "outside_trial"
    ext_dir.mkdir()
    ext_cfg = ext_dir / "config.json"
    ext_cfg.write_text(json.dumps({"agent": {"base_url": sanitized_ep}}), encoding="utf-8")
    (job_dir / "symlink_trial").symlink_to(ext_dir)
    sym_trial = job_dir / "task_sym__trial1"
    sym_trial.mkdir()
    (sym_trial / "config.json").symlink_to(ext_cfg)

    # Step 2: --resume restores live credentials for Harbor, ignores unrelated URLs & symlinks, and re-scrubs on exit.
    res2 = cap_mod.run_agentic("harbor", live_ep, out_dir, resume=True, run=fake_harbor, **common_kw)
    obs = resume_state["observed"]
    assert res2["resumed"] is True
    assert obs["job_base_url"] == live_ep
    assert obs["job_cfg_mode"] == 0
    assert obs["t0_base_url"] == live_ep
    assert obs["t0_kwarg_base_url"] == live_ep
    assert obs["t0_nested_unrelated"] == unrelated_ep
    assert obs["t1_unrelated"] == unrelated_ep
    for tok in leaked_tokens:
        assert tok not in obs["sessions_during"]
    assert json.loads(ext_cfg.read_text(encoding="utf-8"))["agent"]["base_url"] == sanitized_ep
    _assert_disk_clean(job_dir, res2)
    assert stat.S_IMODE((job_dir / "config.json").stat().st_mode) == 0o600

    # Step 3a: --resume non-zero exit still re-scrubs all configs and redacts stderr.
    resume_state["mode"] = "fail"
    with pytest.raises(RuntimeError) as exc_fail:
        cap_mod.run_agentic("harbor", live_ep, out_dir, resume=True, run=fake_harbor, **common_kw)
    for tok in leaked_tokens:
        assert tok not in str(exc_fail.value)
    assert resume_state["observed"]["job_base_url"] == live_ep
    _assert_disk_clean(job_dir)

    # Step 3b: --resume raising FileNotFoundError still re-scrubs restored configs on disk.
    resume_state["mode"] = "missing"
    with pytest.raises(RuntimeError, match="not installed"):
        cap_mod.run_agentic("harbor", live_ep, out_dir, resume=True, run=fake_harbor, **common_kw)
    _assert_disk_clean(job_dir)

    # Step 3c: mid-restore OSError drops the unlaunched session and still re-scrubs the already-restored job config.
    sessions_before = json.loads((out_dir / "harbor_sessions.json").read_text(encoding="utf-8"))
    real_atomic_write = cap_mod._atomic_write_text
    restore_writes = {"count": 0}

    def fail_second_restore_write(path: Path, content: str, *, mode: int | None = None) -> None:
        if mode is not None:
            restore_writes["count"] += 1
            if restore_writes["count"] == 2:
                raise OSError("simulated disk error mid-restore")
        real_atomic_write(path, content, mode=mode)

    monkeypatch.setattr(cap_mod, "_atomic_write_text", fail_second_restore_write)
    resume_state["mode"] = "ok"
    with pytest.raises(OSError, match="mid-restore"):
        cap_mod.run_agentic("harbor", live_ep, out_dir, resume=True, run=fake_harbor, **common_kw)
    monkeypatch.setattr(cap_mod, "_atomic_write_text", real_atomic_write)
    assert json.loads((out_dir / "harbor_sessions.json").read_text(encoding="utf-8")) == sessions_before
    _assert_disk_clean(job_dir)

    # Step 3d: short credentials (<8 chars) & no-query scrubbed configs restore cleanly without touching mismatched URLs.
    short_ep = "https://u:p@example.openai.azure.com/v1?api-version=2024-10-01&api_key=sk1"
    short_root = tmp_path / "short_harbor"
    short_job = short_root / stamp
    short_job.mkdir(parents=True)
    (short_job / "config.json").write_text(
        json.dumps({
            "agents": [{
                "name": "terminus-2",
                "base_url": "https://example.openai.azure.com/v1",
                "kwargs": {
                    "base_url": sanitized_ep,
                    "other": {"base_url": "https://example.openai.azure.com/v1?api-version=2025-01-01"},
                },
            }],
        }),
        encoding="utf-8",
    )
    restored = cap_mod._restore_harbor_resume_endpoint_credentials(
        short_root, short_job, model_endpoint=short_ep,
    )
    assert restored == [short_job / "config.json"]
    reloaded = json.loads((short_job / "config.json").read_text(encoding="utf-8"))
    assert reloaded["agents"][0]["base_url"] == short_ep
    assert reloaded["agents"][0]["kwargs"]["base_url"] == short_ep
    assert reloaded["agents"][0]["kwargs"]["other"]["base_url"] == (
        "https://example.openai.azure.com/v1?api-version=2025-01-01"
    )
    cap_mod._scrub_retained_harness_configs(short_root, runner="harbor")
    scrubbed_short = json.loads((short_job / "config.json").read_text(encoding="utf-8"))
    assert scrubbed_short["agents"][0]["base_url"] == sanitized_ep
    assert scrubbed_short["agents"][0]["kwargs"]["base_url"] == sanitized_ep


@pytest.mark.parametrize("file_mode", [0o600, 0o640, 0o400])
def test_scrub_retained_config_preserves_file_permissions(tmp_path: Path, file_mode: int):
    """Issue #1504 round 4: scrubbing retained JSON/YAML configs preserves restrictive file permissions."""
    import json
    import os

    from ablator.evaluate import capability as cap_mod

    json_cfg = tmp_path / "config.json"
    yaml_cfg = tmp_path / "task_config.yaml"
    payload = {
        "api_url": "https://alice:secretpw123@example.test/v1?api_key=sk-test-12345678",
        "pwd": "raw-config-pwd-1234",
        "pass_rate": 0.9,
    }
    json_cfg.write_text(json.dumps(payload), encoding="utf-8")
    yaml_cfg.write_text(yaml.safe_dump(payload), encoding="utf-8")
    os.chmod(json_cfg, file_mode)
    os.chmod(yaml_cfg, file_mode)

    old_umask = os.umask(0o022)
    try:
        assert cap_mod._scrub_retained_config_file(json_cfg) == "scrubbed"
        assert cap_mod._scrub_retained_config_file(yaml_cfg) == "scrubbed"
    finally:
        os.umask(old_umask)

    for cfg, loader in ((json_cfg, json.loads), (yaml_cfg, yaml.safe_load)):
        assert stat.S_IMODE(cfg.stat().st_mode) == file_mode
        raw = cfg.read_text(encoding="utf-8")
        assert "secretpw123" not in raw
        assert "sk-test-12345678" not in raw
        assert "raw-config-pwd-1234" not in raw
        loaded = loader(raw)
        assert loaded["api_url"] == "https://example.test/v1"
        assert loaded["pwd"] == "[REDACTED]"
        assert loaded["pass_rate"] == 0.9


def test_harbor_resume_restores_credential_agent_kwargs_rescrubs_and_rejects_non_secret_drift(
    monkeypatch, tmp_path, capsys,
):
    """Issue #1504 round 5: Harbor --resume preserves credential-bearing --agent-kwarg values via
    temporary restoration + finally re-scrubbing while still rejecting non-secret kwarg drift."""
    import json

    from ablator.evaluate import capability as cap_mod

    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  agent_environment:\n    enabled: true\n    agent: terminus-2\n    environment: docker\n    trials_per_task: 1\n",
        encoding="utf-8",
    )

    stamp = "2026-12-22__12-00-00"
    api_key_secret = "agent-live-key-987654"
    plain_key_secret = "plain-agent-key-55555"
    username_secret = "alice"
    hdr_token_secret = "hdr-bearer-secret-4321"
    proxy_pw_secret = "prx77"
    proxy_q_secret = "qk88"
    live_proxy = f"https://puser:{proxy_pw_secret}@proxy.example.test/v1?api-version=2024-10-01&api_key={proxy_q_secret}"
    safe_proxy = "https://proxy.example.test/v1?api-version=2024-10-01"
    live_headers_str = json.dumps({"Authorization": f"Bearer {hdr_token_secret}", "X-Org": "acme"})
    leaked_tokens = (
        api_key_secret,
        plain_key_secret,
        username_secret,
        hdr_token_secret,
        proxy_pw_secret,
        proxy_q_secret,
        "puser:",
    )

    monkeypatch.setattr(
        cap_mod,
        "command_version",
        lambda name: {"version": "0.28.0", "command": name, "read_from": "test"},
    )

    state: dict[str, object] = {"resume_mode": "ok", "observed": {}}

    def fake_harbor(cmd, **kwargs):
        if cmd[:2] == ["harbor", "run"]:
            jobs_dir = Path(cmd[cmd.index("--jobs-dir") + 1])
            parsed_kw: dict[str, object] = {}
            for i, arg in enumerate(cmd):
                if arg == "--agent-kwarg":
                    k, _, v = cmd[i + 1].partition("=")
                    parsed_kw[k] = cap_mod.harbor_kwarg_value(v)
            assert parsed_kw["api_key"] == api_key_secret
            assert parsed_kw["key"] == plain_key_secret
            assert parsed_kw["username"] == username_secret
            assert parsed_kw["cache_key"] == "cache-v1"
            assert parsed_kw["headers"] == {"Authorization": f"Bearer {hdr_token_secret}", "X-Org": "acme"}
            assert parsed_kw["proxy_url"] == live_proxy
            assert parsed_kw["temperature"] == 0.0

            job_dir = jobs_dir / stamp
            job_dir.mkdir(parents=True, exist_ok=True)
            (job_dir / "config.json").write_text(
                json.dumps({
                    "job_name": stamp,
                    "n_samples": 1,
                    "n_concurrent_trials": 4,
                    "datasets": [{"name": cap_mod.TERMINAL_BENCH["dataset"]}],
                    "environment": {"type": "docker"},
                    "agents": [{
                        "name": "terminus-2",
                        "model_name": "fixture",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "model_api_format": cap_mod.HARBOR_API_FORMAT,
                        "kwargs": parsed_kw,
                    }],
                }),
                encoding="utf-8",
            )
            t0 = job_dir / "task_0__trial1"
            t0.mkdir(parents=True, exist_ok=True)
            (t0 / "config.json").write_text(
                json.dumps({
                    "agent": {
                        "name": "terminus-2",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "kwargs": parsed_kw,
                    },
                }),
                encoding="utf-8",
            )
            (t0 / "result.json").write_text(
                json.dumps({
                    "trial_name": "task_0__trial1",
                    "task_name": "task_0",
                    "verifier_result": None,
                    "exception_info": {"exception_type": "CancelledError"},
                    "reward_valid": False,
                }),
                encoding="utf-8",
            )
            (job_dir / "result.json").write_text(
                json.dumps({"n_total_trials": 1, "stats": {"evals": {}}}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        assert cmd[:4] == ["harbor", "jobs", "resume", "-p"]
        job_dir = Path(cmd[4])
        if state["resume_mode"] == "missing":
            raise FileNotFoundError("harbor")
        job_cfg = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
        t0_cfg = json.loads((job_dir / "task_0__trial1" / "config.json").read_text(encoding="utf-8"))
        sessions_during = (job_dir.parent / "harbor_sessions.json").read_text(encoding="utf-8")
        state["observed"] = {
            "job_kwargs": job_cfg["agents"][0]["kwargs"],
            "trial_kwargs": t0_cfg["agent"]["kwargs"],
            "job_mode": stat.S_IMODE((job_dir / "config.json").stat().st_mode),
            "sessions_during": sessions_during,
        }
        if state["resume_mode"] == "fail":
            return subprocess.CompletedProcess(
                cmd,
                2,
                stdout="",
                stderr=(
                    f"resume error: rejected {username_secret}, {api_key_secret}, {plain_key_secret}, "
                    f"{hdr_token_secret} and {proxy_pw_secret}"
                ),
            )
        (job_dir / "task_0__trial1" / "result.json").write_text(
            json.dumps({
                "trial_name": "task_0__trial1",
                "task_name": "task_0",
                "verifier_result": {"rewards": {"reward": 1}},
                "exception_info": None,
                "reward_valid": True,
            }),
            encoding="utf-8",
        )
        (job_dir / "result.json").write_text(
            json.dumps({
                "n_total_trials": 1,
                "stats": {"evals": {"tb": {"n_trials": 1, "metrics": [{"mean": 1.0}]}}},
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cap_mod, "run_letting_harbor_stop", fake_harbor)

    base_argv = [
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--side", "base",
        "--tasks", "terminal_bench",
        "--endpoint", "http://127.0.0.1:8000/v1",
        "--n-concurrent", "4",
        "--agent-kwarg", f"api_key={api_key_secret}",
        "--agent-kwarg", f"key={plain_key_secret}",
        "--agent-kwarg", f"username={username_secret}",
        "--agent-kwarg", "cache_key=cache-v1",
        "--agent-kwarg", f"headers={live_headers_str}",
        "--agent-kwarg", f"proxy_url={live_proxy}",
        "--agent-kwarg", "temperature=0.0",
    ]
    harbor_dir = run_dir / "agentic" / "base" / "harbor"
    job_dir = harbor_dir / stamp

    def _assert_scrubbed_on_disk() -> None:
        blobs = [
            (job_dir / "config.json").read_text(encoding="utf-8"),
            (job_dir / "task_0__trial1" / "config.json").read_text(encoding="utf-8"),
            (harbor_dir / "harbor_sessions.json").read_text(encoding="utf-8"),
            (run_dir / "manifest.yaml").read_text(encoding="utf-8"),
            (run_dir / "agentic" / "base" / "agentic_harbor.json").read_text(encoding="utf-8"),
        ]
        for blob in blobs:
            for tok in leaked_tokens:
                assert tok not in blob
        job_kw = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))["agents"][0]["kwargs"]
        t0_kw = json.loads((job_dir / "task_0__trial1" / "config.json").read_text(encoding="utf-8"))["agent"]["kwargs"]
        for kw in (job_kw, t0_kw):
            assert kw["api_key"] == "[REDACTED]"
            assert kw["key"] == "[REDACTED]"
            assert kw["username"] == "[REDACTED]"
            assert kw["cache_key"] == "cache-v1"
            assert kw["headers"] == {"Authorization": "[REDACTED]", "X-Org": "[REDACTED]"}
            assert kw["proxy_url"] == safe_proxy
            assert kw["temperature"] == 0.0

    # 1. Initial run: Harbor receives live kwargs, retained configs / sessions / manifest / record are scrubbed.
    assert main(base_argv) == 0
    capsys.readouterr()
    _assert_scrubbed_on_disk()

    # harbor_resume_mismatches accepts redacted job config against live call kwargs, and rejects non-secret drift.
    scrubbed_job_cfg = json.loads((job_dir / "config.json").read_text(encoding="utf-8"))
    live_kw_map = {
        "api_key": api_key_secret,
        "key": plain_key_secret,
        "username": username_secret,
        "cache_key": "cache-v1",
        "headers": live_headers_str,
        "proxy_url": live_proxy,
        "temperature": "0.0",
    }
    assert cap_mod.harbor_resume_mismatches(
        scrubbed_job_cfg,
        model_endpoint="http://127.0.0.1:8000/v1",
        model_name="fixture",
        agent={"name": "terminus-2"},
        environment={"type": "docker"},
        n_attempts=1,
        n_concurrent=4,
        agent_kwargs=live_kw_map,
        drawn=None,
    ) == []

    # 2. Normal --resume: succeeds, Harbor sees live kwargs during execution, and configs are re-scrubbed on exit.
    assert main([*base_argv, "--resume"]) == 0
    capsys.readouterr()
    obs = state["observed"]
    for kw in (obs["job_kwargs"], obs["trial_kwargs"]):
        assert kw["api_key"] == api_key_secret
        assert kw["key"] == plain_key_secret
        assert kw["username"] == username_secret
        assert kw["cache_key"] == "cache-v1"
        assert kw["headers"] == {"Authorization": f"Bearer {hdr_token_secret}", "X-Org": "acme"}
        assert kw["proxy_url"] == live_proxy
        assert kw["temperature"] == 0.0
    assert obs["job_mode"] == 0o600
    for tok in leaked_tokens:
        assert tok not in obs["sessions_during"]
    _assert_scrubbed_on_disk()

    # 3. Error exit on --resume (both non-zero rc and FileNotFoundError) still re-scrubs configs & redacts stderr.
    for fail_mode in ("fail", "missing"):
        state["resume_mode"] = fail_mode
        assert main([*base_argv, "--resume"]) == 1
        io = capsys.readouterr()
        for tok in leaked_tokens:
            assert tok not in io.err and tok not in io.out
        _assert_scrubbed_on_disk()

    # 4. Changing a non-secret kwarg (temperature=0.5) on --resume is still rejected without leaking secrets.
    state["resume_mode"] = "ok"
    drifted_argv = [*base_argv[:-1], "temperature=0.5", "--resume"]
    assert main(drifted_argv) == 1
    drift_io = capsys.readouterr()
    assert "agent kwargs:" in drift_io.err
    for tok in leaked_tokens:
        assert tok not in drift_io.err and tok not in drift_io.out
    _assert_scrubbed_on_disk()


def test_agentic_failure_redacts_short_credentials_without_mangling_prose(monkeypatch, tmp_path, capsys):
    """Issue #1504 round 5: short (<8 char) endpoint password/query credentials echoed separately from URLs in
    stderr are redacted in error output and persisted failure events without mangling unrelated prose."""
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  instruction_following:\n    enabled: true\n",
        encoding="utf-8",
    )

    live_ep = "http://u:pw123@127.0.0.1:8000/v1?token=tk99&api_key=x9"
    stderr_msg = (
        "upstream auth failed: invalid password pw123, bad token tk99, api_key=x9; "
        "unrelated prose model pw12345 token tk9900 matrix x9 scale at http://127.0.0.1:8000/v1"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=stderr_msg),
    )

    rc = main([
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--side", "base",
        "--tasks", "ifbench",
        "--endpoint", live_ep,
    ])
    assert rc == 1
    captured = capsys.readouterr()
    manifest_raw = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    err_event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert err_event["status"] == "error"
    err_text = err_event["details"]["error"]

    for blob in (err_text, captured.err, manifest_raw):
        assert "u:pw123" not in blob
        assert "pw123," not in blob and "password pw123" not in blob
        assert "token tk99," not in blob
        assert "api_key=x9" not in blob
    assert "model pw12345" in err_text
    assert "token tk9900" in err_text
    assert "matrix x9 scale" in err_text
    assert "http://127.0.0.1:8000/v1" in err_text

    # Issue #1504 round 7: URL fragment credentials echoed in harness errors are stripped in raised errors & failure events.
    from ablator.evaluate import capability as cap_mod

    frag_ep = "https://host/v1#frag-secret-99"
    frag_stderr = f"connection failed for {frag_ep} (echoed frag-secret-99)"
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=frag_stderr),
    )
    with pytest.raises(RuntimeError) as frag_exc:
        cap_mod.run_agentic(
            "evalscope",
            frag_ep,
            tmp_path / "frag_out",
            tasks=["ifbench"],
            model_name="fixture",
            server={"model_id": "fixture", "args": [], "model": "fixture", "revision": None, "model_path": None},
            run=lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=frag_stderr),
        )
    assert "frag-secret-99" not in str(frag_exc.value)
    assert "https://host/v1" in str(frag_exc.value)

    rc_frag = main([
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--side", "base",
        "--tasks", "ifbench",
        "--endpoint", frag_ep,
    ])
    assert rc_frag == 1
    frag_io = capsys.readouterr()
    frag_manifest = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    frag_event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert frag_event["status"] == "error"
    for blob in (frag_event["details"]["error"], frag_io.err, frag_manifest):
        assert "frag-secret-99" not in blob
    assert "https://host/v1" in frag_event["details"]["error"]

    # Issue #1504 round 8: URL usernames (encoded and generic short) echoed separately in stderr are redacted.
    for ep_url, user_stderr, forbidden, kept in (
        (
            "https://tenant%2Fuser99:eppw77@127.0.0.1:8000/v1",
            "upstream auth failed for tenant/user99 (raw tenant%2Fuser99)",
            ("tenant/user99", "tenant%2Fuser99", "eppw77"),
            ("upstream auth failed",),
        ),
        (
            "http://user:eppw88@127.0.0.1:8000/v1",
            "upstream auth failed: username=user; user prompt kept",
            ("username=user", "eppw88"),
            ("username=[REDACTED]", "user prompt kept"),
        ),
    ):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda cmd, _msg=user_stderr, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr=_msg),
        )
        rc_user = main([
            "agentic",
            "--model", "fixture",
            "--run-dir", str(run_dir),
            "--config-root", str(cfg_root),
            "--runner", "evalscope",
            "--side", "base",
            "--tasks", "ifbench",
            "--endpoint", ep_url,
        ])
        assert rc_user == 1
        user_io = capsys.readouterr()
        user_manifest = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
        user_err = _yaml_load(run_dir / "manifest.yaml")["events"][-1]["details"]["error"]
        for blob in (user_err, user_io.err, user_manifest):
            for secret in forbidden:
                assert secret not in blob
        for phrase in kept:
            assert phrase in user_err

    # Issue #1504 round 9: standalone judge username/password fields are masked in manifest and redacted in stderr.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="judge auth failed for alice (password=pw)"
        ),
    )
    rc_judge_user = main([
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "evalscope",
        "--side", "base",
        "--tasks", "ifbench",
        "--endpoint", "http://127.0.0.1:8000/v1",
        "--judge", '{"username": "alice", "password": "pw", "model": "judge-v1"}',
    ])
    assert rc_judge_user == 1
    judge_user_io = capsys.readouterr()
    judge_user_manifest = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    judge_user_event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert judge_user_event["details"]["judge"] == {
        "username": "[REDACTED]",
        "password": "[REDACTED]",
        "model": "judge-v1",
    }
    for blob in (judge_user_event["details"]["error"], judge_user_io.err, judge_user_manifest):
        assert "alice" not in blob
        assert "password=pw" not in blob


@pytest.mark.parametrize(
    ("runner", "rel_path", "payload"),
    [
        (
            "harbor",
            "2026-12-23__09-00-00/config.json",
            b'{"agents": [{"kwargs": {"api_key": "custom-secret"}}',
        ),
        (
            "evalscope",
            "20261223_090000/configs/task_config.yaml",
            b"api_key: custom-secret\n  broken: [\n",
        ),
        (
            "evalscope",
            "20261223_090000/configs/task_config.yaml",
            b"api_key:custom-secret\n",
        ),
        (
            "evalscope",
            "20261223_090000/configs/task_config.json",
            b'\xff\xfe{"api_key": "custom-secret"}',
        ),
    ],
)
def test_scrub_retained_harness_configs_removes_malformed_or_non_utf8_files(
    tmp_path: Path, runner: str, rel_path: str, payload: bytes,
):
    """Issue #1504 round 6: malformed, non-structured, or non-UTF-8 retained harness configs are
    unlinked immediately rather than retained with unscrubbed credentials."""
    from ablator.evaluate import capability as cap_mod

    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)

    removed = cap_mod._scrub_retained_harness_configs(tmp_path, runner=runner)
    assert removed == [target]
    assert not target.exists()


def test_scrub_retained_config_file_fails_closed_on_unreadable_file(tmp_path: Path):
    """Issue #1504 round 6: an unreadable retained config file is removed rather than silently kept."""
    import os

    from ablator.evaluate import capability as cap_mod

    if os.geteuid() == 0:
        pytest.skip("chmod 000 remains readable under root")

    target = tmp_path / "config.json"
    target.write_text('{"api_key": "custom-secret"}', encoding="utf-8")
    os.chmod(target, 0o000)
    try:
        removed = cap_mod._scrub_retained_harness_configs(tmp_path, runner="harbor")
        assert removed == [target]
        assert not target.exists()
    finally:
        if target.exists():
            os.chmod(target, 0o600)


def test_run_agentic_fails_closed_on_malformed_retained_configs(monkeypatch, tmp_path: Path):
    """Issue #1504 round 6: run_agentic removes malformed retained Harbor/EvalScope configs on both
    zero and non-zero exits, fails closed on exit 0, and propagates original errors on non-zero exits."""
    import json

    from ablator.evaluate import capability as cap_mod

    monkeypatch.setattr(
        cap_mod,
        "command_version",
        lambda name: {"version": "1.0.0", "command": name, "read_from": "test"},
    )

    secret = "custom-secret"
    server = {"model_id": "fixture", "args": [], "model": "fixture", "revision": None, "model_path": None}

    def _assert_no_secret_on_disk(root: Path) -> None:
        for p in root.rglob("*"):
            if p.is_file():
                assert secret.encode("utf-8") not in p.read_bytes()

    # 1. Harbor truncated config.json containing custom-secret: exit 0 fails closed; non-zero propagates original error.
    for rc in (0, 2):
        hb_out = tmp_path / f"harbor_rc_{rc}"
        stamp = "2026-12-23__10-00-00"

        def fake_harbor(cmd, *, _rc=rc, _stamp=stamp, **kwargs):
            jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
            job = jobs / _stamp
            job.mkdir(parents=True, exist_ok=True)
            (job / "config.json").write_text(
                '{"agents": [{"kwargs": {"api_key": "custom-secret"}}',
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(
                cmd, _rc, stdout="", stderr=("harbor crashed" if _rc != 0 else ""),
            )

        with pytest.raises(RuntimeError) as exc_info:
            cap_mod.run_agentic(
                "harbor",
                "http://127.0.0.1:8000/v1",
                hb_out,
                tasks=["terminal_bench"],
                model_name="fixture",
                agent={"name": "terminus-2"},
                environment={"type": "docker"},
                n_attempts=1,
                n_concurrent=1,
                server=server,
                run=fake_harbor,
            )
        err = str(exc_info.value)
        assert secret not in err
        assert not (hb_out / stamp / "config.json").exists()
        assert not (hb_out / "agentic_harbor.json").exists()
        _assert_no_secret_on_disk(hb_out)
        if rc == 0:
            assert "malformed/unreadable retained config/artifact" in err
            assert f"{stamp}/config.json" in err
        else:
            assert "harbor failed (exit 2)" in err
            assert "harbor crashed" in err

    # 2. EvalScope single-run (broken YAML and invalid UTF-8 bytes) and --repeats: removes file and fails closed.
    for case_name, raw_bytes, rc, repeats in (
        ("broken_yaml_ok", b"api_key: custom-secret\n  broken: [\n", 0, None),
        ("invalid_utf8_ok", b'\xff\xfeapi_key: "custom-secret"\n', 0, None),
        ("broken_yaml_err", b"api_key: custom-secret\n  broken: [\n", 1, None),
        ("repeats_broken_yaml_ok", b"api_key: custom-secret\n  broken: [\n", 0, 2),
    ):
        es_out = tmp_path / f"evalscope_{case_name}"
        call_num = {"n": 0}

        def fake_evalscope(cmd, *, _raw=raw_bytes, _rc=rc, _repeats=repeats, _calls=call_num, **kwargs):
            _calls["n"] += 1
            work = Path(cmd[cmd.index("--work-dir") + 1])
            run_sub = work / "20261223_100000"
            (run_sub / "configs").mkdir(parents=True, exist_ok=True)
            cfg_path = run_sub / "configs" / "task_config.yaml"
            if _repeats is None or _calls["n"] == _repeats:
                cfg_path.write_bytes(_raw)
            else:
                cfg_path.write_text("eval_type: openai_api\n", encoding="utf-8")
            rep_dir = run_sub / "reports" / "fixture"
            rep_dir.mkdir(parents=True, exist_ok=True)
            (rep_dir / "ifbench.json").write_text(
                json.dumps({"score": 0.9, "metrics": [{"name": "acc", "score": 0.9}]}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(
                cmd, _rc, stdout="", stderr=("evalscope crashed" if _rc != 0 else ""),
            )

        with pytest.raises(RuntimeError) as exc_info:
            cap_mod.run_agentic(
                "evalscope",
                "http://127.0.0.1:8000/v1",
                es_out,
                tasks=["ifbench"],
                model_name="fixture",
                server=server,
                repeats=repeats,
                run=fake_evalscope,
            )
        err = str(exc_info.value)
        assert secret not in err
        assert not list(es_out.rglob("task_config.yaml"))
        assert not (es_out / "agentic_evalscope.json").exists()
        _assert_no_secret_on_disk(es_out)
        if rc == 0:
            assert "malformed/unreadable retained config/artifact" in err
            assert "20261223_100000/configs/task_config.yaml" in err
        else:
            assert "evalscope failed (exit 1)" in err
            assert "evalscope crashed" in err


def test_harbor_result_scrubbing_preserves_pass_rewards_and_scrubs_embedded_credentials(
    monkeypatch, tmp_path: Path,
):
    """Issue #1504 round 10: scrubbing Harbor result.json preserves numeric verifier rewards named
    `pass` (and job stats/reward_stats) so trial classification and scoring stay intact, while
    still scrubbing embedded config subtrees, headers, URLs, and credential strings."""
    import json

    from ablator.evaluate import capability as cap_mod

    monkeypatch.setattr(
        cap_mod,
        "command_version",
        lambda name: {"version": "1.0.0", "command": name, "read_from": "test"},
    )

    live_ep = (
        "https://alice:epsecret123@example.openai.azure.com/v1"
        "?api-version=2024-10-01&api_key=secret%2Dvalue"
    )
    sanitized_ep = "https://example.openai.azure.com/v1?api-version=2024-10-01"
    agent_kwargs = {"api_key": "kw-secret", "pass": "pw-secret"}
    stamp = "2026-12-24__10-00-00"
    out_dir = tmp_path / "harbor_pass_rewards"
    server = {"model_id": "fixture", "args": [], "model": "fixture", "revision": None, "model_path": None}

    def fake_harbor(cmd, **kwargs):
        jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
        job = jobs / stamp
        job.mkdir(parents=True, exist_ok=True)
        model_id = cmd[cmd.index("--model") + 1]
        base_url = cmd[cmd.index("--base-url") + 1]
        (job / "config.json").write_text(
            json.dumps({
                "job_name": stamp,
                "n_samples": 1,
                "n_concurrent_trials": 2,
                "datasets": [{"name": cap_mod.TERMINAL_BENCH["dataset"]}],
                "environment": {"type": "docker"},
                "agents": [{
                    "name": "terminus-2",
                    "model_name": model_id,
                    "base_url": base_url,
                    "model_api_format": cap_mod.HARBOR_API_FORMAT,
                    "kwargs": dict(agent_kwargs),
                }],
            }),
            encoding="utf-8",
        )
        (job / "result.json").write_text(
            json.dumps({
                "n_total_trials": 2,
                "stats": {
                    "evals": {
                        "tb": {
                            "n_trials": 2,
                            "metrics": [{"pass": 0.5}],
                            "reward_stats": {
                                "pass": {
                                    "1.0": ["task_0__trial1"],
                                    "0.0": ["task_1__trial1"],
                                }
                            },
                            "exception_stats": {
                                f"Warning contacting {base_url}": ["task_1__trial1"],
                            },
                        }
                    }
                },
            }),
            encoding="utf-8",
        )
        t0 = job / "task_0__trial1"
        t0.mkdir(parents=True, exist_ok=True)
        (t0 / "result.json").write_text(
            json.dumps({
                "trial_name": "task_0__trial1",
                "task_name": "task_0",
                "reward_valid": True,
                "config": {
                    "agent": {
                        "name": "terminus-2",
                        "base_url": base_url,
                        "kwargs": {
                            "api_key": "kw-secret",
                            "pass": "pw-secret",
                            "headers": {"X-Custom": "hdr-secret"},
                        },
                    }
                },
                "headers": {"X-Top-Header": "top-hdr-secret"},
                "agent_info": {
                    "name": "terminus-2",
                    "version": "2.1.0",
                    "endpoint": base_url,
                },
                "verifier_result": {"rewards": {"pass": 1}},
                "exception_info": {
                    "exception_type": None,
                    "exception_message": f"retry warning for {base_url} (user alice, kw-secret, pw-secret)",
                },
            }),
            encoding="utf-8",
        )
        t1 = job / "task_1__trial1"
        t1.mkdir(parents=True, exist_ok=True)
        (t1 / "result.json").write_text(
            json.dumps({
                "trial_name": "task_1__trial1",
                "task_name": "task_1",
                "reward_valid": True,
                "config": {
                    "agent": {
                        "name": "terminus-2",
                        "base_url": base_url,
                        "kwargs": {"api_key": "kw-secret", "pass": "pw-secret"},
                    }
                },
                "agent_info": {"name": "terminus-2", "version": "2.1.0"},
                "verifier_result": {"rewards": {"pass": 0}},
                "exception_info": {
                    "exception_type": None,
                    "exception_message": json.dumps({
                        "note": base_url,
                        "verifier_result": {"rewards": {"pass": 0}},
                    }),
                },
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res = cap_mod.run_agentic(
        "harbor",
        live_ep,
        out_dir,
        tasks=["terminal_bench"],
        model_name="fixture",
        agent={"name": "terminus-2"},
        environment={"type": "docker"},
        n_attempts=1,
        n_concurrent=2,
        agent_kwargs=agent_kwargs,
        server=server,
        run=fake_harbor,
    )

    job_dir = out_dir / stamp
    job_res = json.loads((job_dir / "result.json").read_text(encoding="utf-8"))
    t0_res = json.loads((job_dir / "task_0__trial1" / "result.json").read_text(encoding="utf-8"))
    t1_res = json.loads((job_dir / "task_1__trial1" / "result.json").read_text(encoding="utf-8"))

    # 1. Verifier rewards named `pass` and job stats stay numeric/intact so classification & scoring work.
    assert t0_res["verifier_result"]["rewards"]["pass"] == 1
    assert type(t0_res["verifier_result"]["rewards"]["pass"]) is int
    assert t1_res["verifier_result"]["rewards"]["pass"] == 0
    assert type(t1_res["verifier_result"]["rewards"]["pass"]) is int
    assert job_res["stats"]["evals"]["tb"]["metrics"] == [{"pass": 0.5}]
    assert job_res["stats"]["evals"]["tb"]["reward_stats"]["pass"] == {
        "1.0": ["task_0__trial1"],
        "0.0": ["task_1__trial1"],
    }

    trials_by_task = cap_mod.trial_results(out_dir, "terminal_bench")
    assert trials_by_task["task_0"]["trials"][0]["status"] == "passed"
    assert trials_by_task["task_0"]["usable"] is True
    assert trials_by_task["task_0"]["correct"] == 1.0
    assert trials_by_task["task_1"]["trials"][0]["status"] == "failed"
    assert trials_by_task["task_1"]["usable"] is True
    assert trials_by_task["task_1"]["correct"] == 0.0
    assert res["checks"]["terminal_bench"]["readable"] == 2
    assert res["checks"]["terminal_bench"]["not_read"] == {}
    tb_metrics = {m["name"]: m for m in res["scores"]["terminal_bench"]["metrics"]}
    assert tb_metrics["mean_reward"]["score"] == 0.5
    assert tb_metrics["mean_reward"]["num"] == 2

    # 2. Embedded config subtrees, headers, URLs, exception_info, and dict keys are still scrubbed.
    assert t0_res["config"]["agent"]["base_url"] == sanitized_ep
    assert t0_res["config"]["agent"]["kwargs"]["api_key"] == "[REDACTED]"
    assert t0_res["config"]["agent"]["kwargs"]["pass"] == "[REDACTED]"
    assert t0_res["config"]["agent"]["kwargs"]["headers"] == {"X-Custom": "[REDACTED]"}
    assert t0_res["headers"] == {"X-Top-Header": "[REDACTED]"}
    assert t0_res["agent_info"]["endpoint"] == sanitized_ep
    assert json.loads(t1_res["exception_info"]["exception_message"]) == {
        "note": sanitized_ep,
        "verifier_result": {"rewards": {"pass": 0}},
    }

    leaked_tokens = (
        "alice:epsecret123",
        "alice",
        "epsecret123",
        "secret%2Dvalue",
        "secret-value",
        "kw-secret",
        "pw-secret",
        "hdr-secret",
        "top-hdr-secret",
    )
    for retained in sorted(out_dir.rglob("*.json")):
        blob = retained.read_text(encoding="utf-8")
        for tok in leaked_tokens:
            assert tok not in blob, f"secret {tok!r} leaked into {retained}"

    # 3. EvalScope configs/result.json (same filename under configs/) still uses full config masking.
    es_root = tmp_path / "evalscope_cfg_result"
    es_cfg = es_root / "configs" / "result.json"
    es_cfg.parent.mkdir(parents=True, exist_ok=True)
    es_cfg.write_text(json.dumps({"pass": "es-pw-secret", "api_key": "es-key-secret"}), encoding="utf-8")
    assert cap_mod._scrub_retained_harness_configs(es_root, runner="evalscope") == []
    assert json.loads(es_cfg.read_text(encoding="utf-8")) == {
        "pass": "[REDACTED]",
        "api_key": "[REDACTED]",
    }


def test_cmd_agentic_malformed_json_agent_kwarg_redacted_across_all_artifacts(
    monkeypatch, tmp_path: Path, capsys,
):
    """Issue #1504 round 12: malformed JSON inside a non-secret --agent-kwarg fails closed across
    manifest.yaml, agentic records, harbor_sessions.json, retained config/result files, and stderr,
    while preserving benign non-JSON error lines and numeric verifier rewards in result.json."""
    import json

    from ablator.evaluate import capability as cap_mod

    monkeypatch.setattr(
        cap_mod,
        "command_version",
        lambda name: {"version": "1.0.0", "command": name, "read_from": "test"},
    )

    run_dir = tmp_path / "run_malformed_kwarg"
    init_manifest(run_dir, model="fixture", config="agentic")
    cfg_root = tmp_path / "configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  agent_environment:\n"
        "    enabled: true\n"
        "    agent: terminus-2\n"
        "    environment: docker\n"
        "    trials_per_task: 1\n",
        encoding="utf-8",
    )

    malformed_val = '{"api_key":"customcredential",'
    internal_malformed = '{"api_key":"internal-only-secret",'
    benign_errno = "[Errno 2] No such file or directory: '/tmp/missing'"
    stamp_ok = "2026-12-25__10-00-00"
    stamp_err = "2026-12-25__10-05-00"
    state = {"mode": "ok", "seen_live_kwarg": None}

    def fake_harbor(cmd, **kwargs):
        jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
        model_id = cmd[cmd.index("--model") + 1]
        base_url = cmd[cmd.index("--base-url") + 1]
        parsed_kw: dict[str, str] = {}
        for idx, arg in enumerate(cmd):
            if arg == "--agent-kwarg" and idx + 1 < len(cmd):
                k, _, v = cmd[idx + 1].partition("=")
                parsed_kw[k] = v
        state["seen_live_kwarg"] = parsed_kw.get("config")

        stamp = stamp_ok if state["mode"] == "ok" else stamp_err
        job = jobs / stamp
        job.mkdir(parents=True, exist_ok=True)
        (job / "config.json").write_text(
            json.dumps({
                "job_name": stamp,
                "n_samples": 1,
                "n_concurrent_trials": 2,
                "datasets": [{"name": cap_mod.TERMINAL_BENCH["dataset"]}],
                "environment": {"type": "docker"},
                "agents": [{
                    "name": "terminus-2",
                    "model_name": model_id,
                    "base_url": base_url,
                    "model_api_format": cap_mod.HARBOR_API_FORMAT,
                    "kwargs": {"config": parsed_kw.get("config"), "temperature": 0.0},
                }],
            }),
            encoding="utf-8",
        )
        if state["mode"] == "err":
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr=f"harbor rejected malformed config={malformed_val} (bad secret customcredential)",
            )
        (job / "result.json").write_text(
            json.dumps({
                "n_total_trials": 1,
                "stats": {
                    "evals": {
                        "tb": {
                            "n_trials": 1,
                            "metrics": [{"pass": 1.0}],
                            "reward_stats": {"pass": {"1.0": ["task_0__trial1"]}},
                        }
                    }
                },
            }),
            encoding="utf-8",
        )
        t0 = job / "task_0__trial1"
        t0.mkdir(parents=True, exist_ok=True)
        (t0 / "config.json").write_text(
            json.dumps({
                "agent": {
                    "name": "terminus-2",
                    "base_url": base_url,
                    "kwargs": {"config": parsed_kw.get("config"), "temperature": 0.0},
                }
            }),
            encoding="utf-8",
        )
        (t0 / "result.json").write_text(
            json.dumps({
                "trial_name": "task_0__trial1",
                "task_name": "task_0",
                "reward_valid": True,
                "config": {
                    "agent": {
                        "name": "terminus-2",
                        "base_url": base_url,
                        "kwargs": {"config": parsed_kw.get("config"), "temperature": 0.0},
                    }
                },
                "verifier_result": {"rewards": {"pass": 1}},
                "exception_info": {
                    "exception_type": None,
                    "exception_message": benign_errno,
                    "raw_payload": internal_malformed,
                },
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cap_mod, "run_letting_harbor_stop", fake_harbor)

    base_argv = [
        "agentic",
        "--model", "fixture",
        "--run-dir", str(run_dir),
        "--config-root", str(cfg_root),
        "--runner", "harbor",
        "--side", "base",
        "--tasks", "terminal_bench",
        "--endpoint", "http://127.0.0.1:8000/v1",
        "--n-concurrent", "2",
        "--agent-kwarg", f"config={malformed_val}",
        "--agent-kwarg", "temperature=0.0",
    ]

    # 1. Success run: live kwarg reaches Harbor, while all persisted artifacts fail closed to [REDACTED].
    assert main(base_argv) == 0
    capsys.readouterr()
    assert state["seen_live_kwarg"] == malformed_val

    manifest_raw = (run_dir / "manifest.yaml").read_text(encoding="utf-8")
    manifest_data = _yaml_load(run_dir / "manifest.yaml")
    ok_event = manifest_data["events"][-1]
    assert ok_event["status"] == "ok"
    assert ok_event["details"]["agent_kwargs"] == {"config": "[REDACTED]", "temperature": "0.0"}

    side_dir = run_dir / "agentic" / "base"
    latest_rec = json.loads((side_dir / "agentic_harbor.json").read_text(encoding="utf-8"))
    assert latest_rec["agent_kwargs"] == {"config": "[REDACTED]", "temperature": "0.0"}
    record_files = list((side_dir / "records").glob("agentic_harbor.*.json"))
    assert len(record_files) == 1
    assert json.loads(record_files[0].read_text(encoding="utf-8"))["agent_kwargs"] == {
        "config": "[REDACTED]",
        "temperature": "0.0",
    }

    hb_dir = side_dir / "harbor"
    sessions = json.loads((hb_dir / "harbor_sessions.json").read_text(encoding="utf-8"))
    assert sessions[-1]["conditions"]["agent_kwargs"] == {"config": "[REDACTED]", "temperature": "0.0"}

    job_cfg = json.loads((hb_dir / stamp_ok / "config.json").read_text(encoding="utf-8"))
    trial_cfg = json.loads((hb_dir / stamp_ok / "task_0__trial1" / "config.json").read_text(encoding="utf-8"))
    trial_res = json.loads((hb_dir / stamp_ok / "task_0__trial1" / "result.json").read_text(encoding="utf-8"))
    assert job_cfg["agents"][0]["kwargs"] == {"config": "[REDACTED]", "temperature": 0.0}
    assert trial_cfg["agent"]["kwargs"] == {"config": "[REDACTED]", "temperature": 0.0}
    assert trial_res["config"]["agent"]["kwargs"] == {"config": "[REDACTED]", "temperature": 0.0}
    assert trial_res["verifier_result"]["rewards"]["pass"] == 1
    assert trial_res["exception_info"]["exception_message"] == benign_errno
    assert trial_res["exception_info"]["raw_payload"] == "[REDACTED]"

    for artifact in [run_dir / "manifest.yaml", *sorted(side_dir.rglob("*.json"))]:
        blob = artifact.read_text(encoding="utf-8")
        assert "customcredential" not in blob, f"secret leaked into {artifact}"
        assert "internal-only-secret" not in blob, f"internal secret leaked into {artifact}"

    # 2. Failure run: echoed secret in stderr is also redacted across stderr, manifest, sessions, and config.json.
    state["mode"] = "err"
    assert main(base_argv) == 1
    err_io = capsys.readouterr()
    assert "customcredential" not in err_io.err and "customcredential" not in err_io.out
    err_event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert err_event["status"] == "error"
    assert err_event["details"]["agent_kwargs"] == {"config": "[REDACTED]", "temperature": "0.0"}
    assert "customcredential" not in err_event["details"]["error"]
    err_job_cfg = json.loads((hb_dir / stamp_err / "config.json").read_text(encoding="utf-8"))
    assert err_job_cfg["agents"][0]["kwargs"] == {"config": "[REDACTED]", "temperature": 0.0}
    for artifact in [run_dir / "manifest.yaml", *sorted(side_dir.rglob("*.json"))]:
        assert "customcredential" not in artifact.read_text(encoding="utf-8")


def test_run_agentic_scrubbing_isolated_to_current_job(monkeypatch, tmp_path: Path):
    """Issue #1504 round 13: harness config/result scrubbing is restricted to artifacts belonging to
    the current job/invocation so unrelated earlier Harbor jobs and EvalScope runs under out_dir
    are never modified, deleted, or allowed to fail the current run."""
    import json

    from ablator.evaluate import capability as cap_mod

    monkeypatch.setattr(
        cap_mod,
        "command_version",
        lambda name: {"version": "1.0.0", "command": name, "read_from": "test"},
    )

    server = {"model_id": "fixture", "args": [], "model": "fixture", "revision": None, "model_path": None}

    # 1. Harbor: initial run + --resume (including FileNotFoundError) leave earlier unrelated job & untouched top-level intact.
    hb_out = tmp_path / "harbor_isolated"
    old_hb = hb_out / "2025-01-01__00-00-00"
    (old_hb / "task_old__trial1").mkdir(parents=True)
    ep_secret = "epsecret123"
    kw_secret = "kw-secret-val"
    live_ep = f"https://alice:{ep_secret}@example.openai.azure.com/v1?api-version=2024-10-01"
    sanitized_ep = "https://example.openai.azure.com/v1?api-version=2024-10-01"

    old_cfg_raw = "{broken"
    old_res_raw = json.dumps({"note": f"historical value {ep_secret} and {kw_secret}", "n_total_trials": 1})
    old_trial_res_raw = json.dumps({"trial_name": "task_old__trial1", "output": f"seen {ep_secret}"})
    top_cfg_raw = "{top-broken"
    (old_hb / "config.json").write_text(old_cfg_raw, encoding="utf-8")
    (old_hb / "result.json").write_text(old_res_raw, encoding="utf-8")
    (old_hb / "task_old__trial1" / "result.json").write_text(old_trial_res_raw, encoding="utf-8")
    (hb_out / "config.json").write_text(top_cfg_raw, encoding="utf-8")

    cur_stamp = "2026-12-26__10-00-00"
    hb_state: dict[str, object] = {"resume_mode": "ok", "resume_seen_base_url": None, "resume_seen_kw": None}

    def fake_harbor(cmd, **kwargs):
        if cmd[:3] == ["harbor", "jobs", "resume"]:
            job = Path(cmd[cmd.index("-p") + 1])
            if hb_state["resume_mode"] == "missing":
                raise FileNotFoundError("harbor")
            cfg_live = json.loads((job / "config.json").read_text(encoding="utf-8"))
            hb_state["resume_seen_base_url"] = cfg_live["agents"][0]["base_url"]
            hb_state["resume_seen_kw"] = cfg_live["agents"][0]["kwargs"]["api_key"]
            (job / "result.json").write_text(
                json.dumps({
                    "n_total_trials": 1,
                    "note": f"resumed against {cfg_live['agents'][0]['base_url']}",
                    "stats": {"evals": {"tb": {"n_trials": 1, "metrics": [{"pass": 1.0}]}}},
                }),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
        job = jobs / cur_stamp
        t0 = job / "task_0__trial1"
        t0.mkdir(parents=True, exist_ok=True)
        model_id = cmd[cmd.index("--model") + 1]
        base_url = cmd[cmd.index("--base-url") + 1]
        (job / "config.json").write_text(
            json.dumps({
                "job_name": cur_stamp,
                "n_samples": 1,
                "n_concurrent_trials": 1,
                "datasets": [{"name": cap_mod.TERMINAL_BENCH["dataset"]}],
                "environment": {"type": "docker"},
                "agents": [{
                    "name": "terminus-2",
                    "model_name": model_id,
                    "base_url": base_url,
                    "model_api_format": cap_mod.HARBOR_API_FORMAT,
                    "kwargs": {"api_key": kw_secret},
                }],
            }),
            encoding="utf-8",
        )
        (job / "result.json").write_text(
            json.dumps({
                "n_total_trials": 1,
                "note": f"called {base_url} with {kw_secret}",
                "stats": {"evals": {"tb": {"n_trials": 1, "metrics": [{"pass": 1.0}]}}},
            }),
            encoding="utf-8",
        )
        (t0 / "config.json").write_text(
            json.dumps({"agent": {"name": "terminus-2", "base_url": base_url, "kwargs": {"api_key": kw_secret}}}),
            encoding="utf-8",
        )
        (t0 / "result.json").write_text(
            json.dumps({
                "trial_name": "task_0__trial1",
                "task_name": "task_0",
                "reward_valid": True,
                "verifier_result": {"rewards": {"pass": 1}},
                "config": {"agent": {"base_url": base_url, "kwargs": {"api_key": kw_secret}}},
            }),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    hb_common = dict(
        tasks=["terminal_bench"],
        model_name="fixture",
        agent={"name": "terminus-2"},
        environment={"type": "docker"},
        n_attempts=1,
        n_concurrent=1,
        agent_kwargs={"api_key": kw_secret},
        server=server,
    )

    def _assert_hb_isolated(cur_job: Path) -> None:
        assert (old_hb / "config.json").read_text(encoding="utf-8") == old_cfg_raw
        assert (old_hb / "result.json").read_text(encoding="utf-8") == old_res_raw
        assert (old_hb / "task_old__trial1" / "result.json").read_text(encoding="utf-8") == old_trial_res_raw
        assert (hb_out / "config.json").read_text(encoding="utf-8") == top_cfg_raw
        for artifact in sorted(cur_job.rglob("*.json")):
            blob = artifact.read_text(encoding="utf-8")
            assert ep_secret not in blob, f"ep_secret leaked in {artifact}"
            assert kw_secret not in blob, f"kw_secret leaked in {artifact}"
        assert json.loads((cur_job / "config.json").read_text(encoding="utf-8"))["agents"][0]["base_url"] == sanitized_ep

    res_init = cap_mod.run_agentic("harbor", live_ep, hb_out, resume=False, run=fake_harbor, **hb_common)
    cur_hb = hb_out / cur_stamp
    assert res_init["job_name"] == cur_stamp
    _assert_hb_isolated(cur_hb)

    res_resume = cap_mod.run_agentic("harbor", live_ep, hb_out, resume=True, run=fake_harbor, **hb_common)
    assert res_resume["resumed"] is True
    assert hb_state["resume_seen_base_url"] == live_ep
    assert hb_state["resume_seen_kw"] == kw_secret
    _assert_hb_isolated(cur_hb)

    hb_state["resume_mode"] = "missing"
    with pytest.raises(RuntimeError, match="not installed"):
        cap_mod.run_agentic("harbor", live_ep, hb_out, resume=True, run=fake_harbor, **hb_common)
    _assert_hb_isolated(cur_hb)

    # 2. EvalScope: stamped run & --no-timestamp same-length overwrite scrub current run while leaving earlier runs intact.
    es_out = tmp_path / "evalscope_isolated"
    old_es = es_out / "20250101_000000"
    (old_es / "configs").mkdir(parents=True)
    es_secret = "es-secret-val1"
    old_es_yaml_raw = f"api_key: {es_secret}\n  broken: [\n"
    old_es_json_raw = json.dumps({"note": f"historical {es_secret}"})
    (old_es / "configs" / "task_config.yaml").write_text(old_es_yaml_raw, encoding="utf-8")
    (old_es / "configs" / "extra.json").write_text(old_es_json_raw, encoding="utf-8")

    # Pre-existing top-level config of identical byte length as the --no-timestamp overwrite below.
    (es_out / "configs").mkdir(parents=True)
    (es_out / "configs" / "task_config.yaml").write_text(
        "eval_type: openai_api\napi_key: es-secret-val0\n",
        encoding="utf-8",
    )

    def fake_evalscope(cmd, **kwargs):
        work = Path(cmd[cmd.index("--work-dir") + 1])
        run_sub = work if "--no-timestamp" in cmd else (work / "20261226_100000")
        (run_sub / "configs").mkdir(parents=True, exist_ok=True)
        (run_sub / "configs" / "task_config.yaml").write_text(
            f"eval_type: openai_api\napi_key: {es_secret}\n",
            encoding="utf-8",
        )
        rep_dir = run_sub / "reports" / "fixture"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / "ifbench.json").write_text(
            json.dumps({"score": 0.9, "metrics": [{"name": "acc", "score": 0.9}]}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    es_ep = f"https://user:{es_secret}@example.com/v1"
    res_es_stamped = cap_mod.run_agentic(
        "evalscope", es_ep, es_out, tasks=["ifbench"], model_name="fixture", server=server,
        no_timestamp=False, run=fake_evalscope,
    )
    assert res_es_stamped["run_dir"] == str(es_out / "20261226_100000")
    assert es_secret not in (es_out / "20261226_100000" / "configs" / "task_config.yaml").read_text(encoding="utf-8")
    assert (old_es / "configs" / "task_config.yaml").read_text(encoding="utf-8") == old_es_yaml_raw
    assert (old_es / "configs" / "extra.json").read_text(encoding="utf-8") == old_es_json_raw
    # Pre-existing untouched top-level task_config.yaml was not modified by the stamped run.
    assert (es_out / "configs" / "task_config.yaml").read_text(encoding="utf-8") == (
        "eval_type: openai_api\napi_key: es-secret-val0\n"
    )

    # Same-tick, same-byte-length in-place overwrite under --no-timestamp MUST still be detected and scrubbed.
    res_es_nots = cap_mod.run_agentic(
        "evalscope", es_ep, es_out, tasks=["ifbench"], model_name="fixture", server=server,
        no_timestamp=True, run=fake_evalscope,
    )
    assert res_es_nots["run_dir"] == str(es_out)
    top_es_cfg = (es_out / "configs" / "task_config.yaml").read_text(encoding="utf-8")
    assert es_secret not in top_es_cfg
    assert "[REDACTED]" in top_es_cfg
    assert (old_es / "configs" / "task_config.yaml").read_text(encoding="utf-8") == old_es_yaml_raw
    assert (old_es / "configs" / "extra.json").read_text(encoding="utf-8") == old_es_json_raw


def test_provider_live_credential_urls_allowed_while_forbidding_env_keys_and_harness_arg_secrets(
    monkeypatch,
    tmp_path: Path,
):
    """Issue #1504 round 14: --provider runs allow credential-bearing endpoint/judge/agent-kwarg URLs
    in live harness commands while keeping persisted records & retained configs secret-free and still
    refusing provider env API keys anywhere and unauthorized secrets in --harness-args before launch."""
    import json

    from ablator.evaluate import capability as cap_mod

    monkeypatch.setattr(
        cap_mod,
        "command_version",
        lambda name: {"version": "1.0.0", "command": name, "read_from": "test"},
    )

    env_key = "sk-proj-providerenvsecret1234"
    provider_env = {"OPENAI_API_KEY": env_key}
    live_ep = "https://epuser:eppass123@proxy.example.com/v1?api_key=epqsec123&tenant=acme"
    safe_ep = "https://proxy.example.com/v1"
    live_judge_url = "https://juser:jpass123@judge.example.com/v1?api_key=jqsec123&mode=strict"
    safe_judge_url = "https://judge.example.com/v1"
    judge_api_key = "judge-custom-key-9999"
    live_judge = {"models": [{"model_id": "judge-m", "api_url": live_judge_url, "api_key": judge_api_key}]}
    kw_proxy_url = "https://kuser:kpass123@kw-proxy.example.com/v1?token=kqsec123&org=acme"
    kw_api_key = "kw-custom-key-8888"
    all_secrets = (
        env_key,
        "epuser",
        "eppass123",
        "epqsec123",
        "juser",
        "jpass123",
        "jqsec123",
        judge_api_key,
        "kuser",
        "kpass123",
        "kqsec123",
        kw_api_key,
    )

    seen_cmds: list[list[str]] = []

    def fake_harness(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if cmd[0] == "evalscope":
            work = Path(cmd[cmd.index("--work-dir") + 1])
            model_id = cmd[cmd.index("--model") + 1]
            api_url = cmd[cmd.index("--api-url") + 1]
            judge_raw = json.loads(cmd[cmd.index("--judge") + 1])
            run_sub = work / "20261227_100000"
            (run_sub / "configs").mkdir(parents=True, exist_ok=True)
            (run_sub / "configs" / "task_config.yaml").write_text(
                yaml.safe_dump({"eval_type": "openai_api", "api_url": api_url, "judge": judge_raw}, sort_keys=False),
                encoding="utf-8",
            )
            rep_dir = run_sub / "reports" / model_id
            rep_dir.mkdir(parents=True, exist_ok=True)
            (rep_dir / "aa_lcr.json").write_text(
                json.dumps({"score": 0.75, "metrics": [{"name": "acc", "score": 0.75}]}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "harbor":
            jobs = Path(cmd[cmd.index("--jobs-dir") + 1])
            job = jobs / "2026-12-27__10-00-00"
            t0 = job / "task_0__trial1"
            t0.mkdir(parents=True, exist_ok=True)
            model_id = cmd[cmd.index("--model") + 1]
            base_url = cmd[cmd.index("--base-url") + 1]
            parsed_kw = {}
            for i, tok in enumerate(cmd):
                if tok == "--agent-kwarg" and i + 1 < len(cmd):
                    k, v = cmd[i + 1].split("=", 1)
                    parsed_kw[k] = cap_mod.harbor_kwarg_value(v)
            (job / "config.json").write_text(
                json.dumps({
                    "job_name": job.name,
                    "n_samples": 1,
                    "n_concurrent_trials": 1,
                    "datasets": [{"name": cap_mod.TERMINAL_BENCH["dataset"]}],
                    "environment": {"type": "docker"},
                    "agents": [{
                        "name": "terminus-2",
                        "model_name": model_id,
                        "base_url": base_url,
                        "model_api_format": "openai_chat_completions",
                        "kwargs": parsed_kw,
                    }],
                }),
                encoding="utf-8",
            )
            (job / "result.json").write_text(
                json.dumps({
                    "n_total_trials": 1,
                    "note": f"called {base_url}",
                    "stats": {"evals": {"tb": {"n_trials": 1, "metrics": [{"pass": 1.0}]}}},
                }),
                encoding="utf-8",
            )
            (t0 / "config.json").write_text(
                json.dumps({"agent": {"name": "terminus-2", "base_url": base_url, "kwargs": parsed_kw}}),
                encoding="utf-8",
            )
            (t0 / "result.json").write_text(
                json.dumps({
                    "trial_name": "task_0__trial1",
                    "task_name": "task_0",
                    "reward_valid": True,
                    "verifier_result": {"rewards": {"pass": 1}},
                    "config": {"agent": {"base_url": base_url, "kwargs": parsed_kw}},
                }),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _assert_zero_secrets(blob: str, label: str) -> None:
        for secret in all_secrets:
            assert secret not in blob, f"{secret!r} leaked into {label}"

    # 1a. EvalScope single run & --repeats 2 with authenticated endpoint + authenticated judge.
    for repeats_val in (None, 2):
        es_out = tmp_path / f"es_rep_{repeats_val or 1}"
        before = len(seen_cmds)
        res = cap_mod.run_agentic(
            "evalscope",
            live_ep,
            es_out,
            tasks=["aa_lcr"],
            model_name="gpt-4o-2024-11-20",
            judge=live_judge,
            provider="openai",
            provider_env=provider_env,
            repeats=repeats_val,
            run=fake_harness,
        )
        new_cmds = seen_cmds[before:]
        assert len(new_cmds) == (repeats_val or 1)
        for launched_cmd in new_cmds:
            assert launched_cmd[launched_cmd.index("--api-url") + 1] == live_ep
            assert json.loads(launched_cmd[launched_cmd.index("--judge") + 1]) == live_judge
        assert res["model_endpoint"] == safe_ep
        assert res["judge"] == {"models": [{"model_id": "judge-m", "api_url": safe_judge_url, "api_key": "[REDACTED]"}]}
        _assert_zero_secrets(json.dumps(res), f"evalscope result repeats={repeats_val}")
        for cfg_file in sorted(es_out.rglob("*.yaml")) + sorted(es_out.rglob("*.json")):
            blob = cfg_file.read_text(encoding="utf-8")
            _assert_zero_secrets(blob, str(cfg_file))
            if cfg_file.name == "task_config.yaml":
                loaded_cfg = yaml.safe_load(blob)
                assert loaded_cfg["api_url"] == "https://proxy.example.com/v1?tenant=acme"
                assert loaded_cfg["judge"]["models"][0]["api_url"] == "https://judge.example.com/v1?mode=strict"
                assert loaded_cfg["judge"]["models"][0]["api_key"] == "[REDACTED]"

    # 1b. Harbor with authenticated endpoint + credential-bearing --agent-kwarg.
    hb_out = tmp_path / "hb_provider"
    hb_res = cap_mod.run_agentic(
        "harbor",
        live_ep,
        hb_out,
        tasks=["terminal_bench"],
        model_name="gpt-4o-2024-11-20",
        agent={"name": "terminus-2"},
        environment={"type": "docker"},
        n_attempts=1,
        n_concurrent=1,
        agent_kwargs={"proxy_url": kw_proxy_url, "api_key": kw_api_key, "temperature": "0.0"},
        provider="openai",
        provider_env=provider_env,
        api_format="openai_chat_completions",
        run=fake_harness,
    )
    hb_cmd = seen_cmds[-1]
    assert hb_cmd[hb_cmd.index("--base-url") + 1] == live_ep
    kw_pairs = [hb_cmd[i + 1] for i, tok in enumerate(hb_cmd) if tok == "--agent-kwarg"]
    assert f"proxy_url={kw_proxy_url}" in kw_pairs
    assert f"api_key={kw_api_key}" in kw_pairs
    assert hb_res["model_endpoint"] == safe_ep
    assert hb_res["agent_kwargs"] == {
        "proxy_url": "https://kw-proxy.example.com/v1?org=acme",
        "api_key": "[REDACTED]",
        "temperature": "0.0",
    }
    _assert_zero_secrets(json.dumps(hb_res), "harbor result")
    for artifact in sorted(hb_out.rglob("*.json")):
        _assert_zero_secrets(artifact.read_text(encoding="utf-8"), str(artifact))
    hb_job_cfg = json.loads((hb_out / "2026-12-27__10-00-00" / "config.json").read_text(encoding="utf-8"))
    assert hb_job_cfg["agents"][0]["base_url"] == "https://proxy.example.com/v1?tenant=acme"
    assert hb_job_cfg["agents"][0]["kwargs"]["proxy_url"] == "https://kw-proxy.example.com/v1?org=acme"
    assert hb_job_cfg["agents"][0]["kwargs"]["api_key"] == "[REDACTED]"

    # 1c. CLI cmd_agentic passes live provider endpoint + judge URL through while persisting zero credentials.
    cli_run = tmp_path / "cli_provider_run"
    init_manifest(cli_run, model="Qwen/Qwen3-8B", config="agentic")
    cfg_root = tmp_path / "cli_configs"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "capability:\n"
        "  long_context:\n    enabled: true\n    judge_model: judge-m\n    max_context: 8192\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", env_key)
    monkeypatch.setattr(cap_mod.subprocess, "run", fake_harness)
    cli_before = len(seen_cmds)
    rc_cli = main([
        "agentic",
        "--runner", "evalscope",
        "--provider", "openai",
        "--model", "gpt-4o-2024-11-20",
        "--run-dir", str(cli_run),
        "--config-root", str(cfg_root),
        "--tasks", "aa_lcr",
        "--endpoint", live_ep,
        "--judge-api-url", live_judge_url,
    ])
    assert rc_cli == 0
    assert len(seen_cmds) == cli_before + 1
    cli_cmd = seen_cmds[-1]
    assert cli_cmd[cli_cmd.index("--api-url") + 1] == live_ep
    assert json.loads(cli_cmd[cli_cmd.index("--judge") + 1])["models"][0]["api_url"] == live_judge_url
    for artifact in [
        cli_run / "manifest.yaml",
        *sorted((cli_run / "agentic").rglob("*.json")),
        *sorted((cli_run / "agentic").rglob("*.yaml")),
    ]:
        _assert_zero_secrets(artifact.read_text(encoding="utf-8"), str(artifact))

    # 2. OPENAI_API_KEY in model_endpoint, judge, agent_kwargs, or extra_args MUST be rejected before launch.
    reject_calls = 0

    def must_not_run(cmd, **kwargs):
        nonlocal reject_calls
        reject_calls += 1
        raise AssertionError(f"harness must not launch on secret leak: {cmd}")

    env_key_cases = [
        ("evalscope", f"https://u:{env_key}@proxy.example.com/v1", live_judge, None, None),
        ("evalscope", f"https://proxy.example.com/v1?api_key={env_key.replace('-', '%2D')}", live_judge, None, None),
        (
            "evalscope",
            live_ep,
            {"models": [{"model_id": "judge-m", "api_url": safe_judge_url, "api_key": env_key}]},
            None,
            None,
        ),
        ("evalscope", live_ep, live_judge, None, ["--extra-note", env_key]),
        ("harbor", live_ep, None, {"api_key": env_key}, None),
    ]
    for idx, (runner_name, ep, jdg, akw, xtra) in enumerate(env_key_cases):
        bad_dir = tmp_path / f"reject_env_{idx}"
        kwargs_call: dict[str, object] = dict(
            tasks=["terminal_bench"] if runner_name == "harbor" else ["aa_lcr"],
            model_name="gpt-4o-2024-11-20",
            provider="openai",
            provider_env=provider_env,
            extra_args=xtra,
            run=must_not_run,
        )
        if runner_name == "harbor":
            kwargs_call.update(
                agent={"name": "terminus-2"},
                environment={"type": "docker"},
                agent_kwargs=akw,
                api_format="openai_chat_completions",
            )
        else:
            kwargs_call["judge"] = jdg
        with pytest.raises(RuntimeError, match="API key leaked"):
            cap_mod.run_agentic(runner_name, ep, bad_dir, **kwargs_call)
        if runner_name == "harbor":
            assert not (bad_dir / "harbor_sessions.json").exists()
    assert reject_calls == 0

    # 3. Unauthorized credential URL, sk-... token, or leaked secret in extra_args MUST be rejected before launch.
    extra_arg_cases = [
        (["--other-url", "https://u:pw@other.example.com/v1"], "URL credentials detected"),
        (["--other-token", "sk-ant-unauthorized1234567890"], "secret token pattern detected"),
        (["--leaked-judge-key", judge_api_key], "API key leaked"),
        (["--agent-kwarg", "api_key=sk-unauthorized1234567890"], "secret token pattern detected"),
    ]
    for idx, (bad_extra, match_err) in enumerate(extra_arg_cases):
        with pytest.raises(RuntimeError, match=match_err):
            cap_mod.run_agentic(
                "evalscope",
                live_ep,
                tmp_path / f"reject_extra_{idx}",
                tasks=["aa_lcr"],
                model_name="gpt-4o-2024-11-20",
                judge=live_judge,
                extra_args=bad_extra,
                provider="openai",
                provider_env=provider_env,
                run=must_not_run,
            )
    assert reject_calls == 0


def test_provider_lm_eval_live_base_url_credentials_guarded_and_sanitized(monkeypatch, tmp_path: Path):
    """Issue #1504 round 14: lm-eval provider guard allows credential-bearing base_url in owned model_args
    while rejecting env API keys / unauthorized secrets and sanitizing persisted normalized & raw outputs."""
    import json

    from ablator.evaluate import capability as cap_mod

    env_key = "sk-proj-lmevalenvsecret1234"
    env = {"OPENAI_API_KEY": env_key}
    live_base_url = "https://lmuser:lmpass123@proxy.example.com/v1/chat/completions?api_key=lmqsec123&tenant=acme"
    safe_base_url = "https://proxy.example.com/v1/chat/completions"
    json_ma = json.dumps({"model": "gpt-4o-2024-11-20", "base_url": live_base_url}, sort_keys=True)
    kv_ma = f"model=gpt-4o-2024-11-20,base_url={live_base_url}"

    # 1. Unit checks for _assert_no_provider_secrets_in_live_lm_eval on CLI cmd and worker_spec.
    for ma in (json_ma, kv_ma):
        cmd = ["python", "-m", "lm_eval", "--model", "openai-chat-completions", "--model_args", ma, "--tasks", "gsm8k"]
        cap_mod._assert_no_provider_secrets_in_live_lm_eval(
            cmd, environ=env, owned_model_args_flag_idx=5,
        )
        worker_spec = {
            "model_args": ma,
            "effective_model_args": ma,
            "lm_eval_base_argv": ["--model", "openai-chat-completions", "--model_args", ma],
        }
        cap_mod._assert_no_provider_secrets_in_live_lm_eval(
            worker_spec, environ=env, owned_model_args_flag_idx=2,
        )

    # Env key in base_url, unauthorized credential URL in extra_args, or non-base_url secret in model_args all fail.
    bad_env_ma = json.dumps({"model": "gpt-4o-2024-11-20", "base_url": f"https://u:{env_key}@proxy.example.com/v1"})
    with pytest.raises(RuntimeError, match="API key leaked"):
        cap_mod._assert_no_provider_secrets_in_live_lm_eval(
            ["python", "-m", "lm_eval", "--model", "openai-chat-completions", "--model_args", bad_env_ma],
            environ=env,
            owned_model_args_flag_idx=5,
        )
    with pytest.raises(RuntimeError, match="URL credentials detected"):
        cap_mod._assert_no_provider_secrets_in_live_lm_eval(
            [
                "python", "-m", "lm_eval", "--model", "openai-chat-completions", "--model_args", json_ma,
                "--extra_url", "https://u:pw@other.example.com/v1",
            ],
            environ=env,
            owned_model_args_flag_idx=5,
        )
    bad_other_key_ma = json.dumps({
        "model": "gpt-4o-2024-11-20",
        "base_url": live_base_url,
        "api_key": "sk-unauthorized1234567890",
    })
    with pytest.raises(RuntimeError, match="secret token pattern detected"):
        cap_mod._assert_no_provider_secrets_in_live_lm_eval(
            ["python", "-m", "lm_eval", "--model", "openai-chat-completions", "--model_args", bad_other_key_ma],
            environ=env,
            owned_model_args_flag_idx=5,
        )

    # 2. run_lm_eval forwards live base_url to subprocess, sanitizes normalized.json + raw results, and redacts failures.
    monkeypatch.setattr(cap_mod, "_lm_eval_version", lambda: "0.4.13")
    seen_lm_cmds: list[list[str]] = []
    mode = {"rc": 0, "write_valid": True, "write_malformed": False}
    seen_worker_specs: list[Path] = []
    leaked_secrets = (env_key, "lmuser", "lmpass123", "lmqsec123")

    def fake_lm_eval(cmd, **kwargs):
        seen_lm_cmds.append(list(cmd))
        if "ablator.evaluate.lm_eval_worker" in cmd:
            spec_p = Path(cmd[cmd.index("--spec") + 1])
            seen_worker_specs.append(spec_p)
            spec_data = json.loads(spec_p.read_text(encoding="utf-8"))
            ma_seen = spec_data["effective_model_args"]
            for idx, item in enumerate(spec_data["tasks"]):
                tdir = Path(item["task_dir"])
                tdir.mkdir(parents=True, exist_ok=True)
                if idx == 0:
                    (tdir / "lm_eval_results_2026-12-27T00-00-01.json").write_text(
                        json.dumps({
                            "results": {item["task"]: {"exact_match,strict-match": 0.9}},
                            "config": {"model": "openai-chat-completions", "model_args": ma_seen},
                            "configs": {item["task"]: {"metadata": {"base_url": live_base_url}}},
                            "response_model": "gpt-4o-2024-11-20",
                        }),
                        encoding="utf-8",
                    )
                else:
                    (tdir / "lm_eval_results_2026-12-27T00-00-02.json").write_text(
                        f'{{"config": {{"model_args": "{live_base_url}',
                        encoding="utf-8",
                    )
            return subprocess.CompletedProcess(
                cmd, mode["rc"], stdout="", stderr=f"worker failed calling {live_base_url} with key {env_key}",
            )

        ma_seen = cmd[cmd.index("--model_args") + 1]
        out_path = Path(cmd[cmd.index("--output_path") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if mode["write_valid"]:
            valid_file = out_path.parent / "lm_eval_results_2026-12-27T00-00-00.json"
            valid_file.write_text(
                json.dumps({
                    "results": {"gsm8k_cot": {"exact_match,strict-match": 0.9}},
                    "config": {"model": "openai-chat-completions", "model_args": ma_seen},
                    "configs": {"gsm8k_cot": {"metadata": {"base_url": live_base_url}}},
                    "response_model": "gpt-4o-2024-11-20",
                }),
                encoding="utf-8",
            )
            valid_file.chmod(0o640)
        if mode["write_malformed"]:
            (out_path.parent / "lm_eval_results_2026-12-27T00-00-01.json").write_text(
                f'{{"config": {{"model_args": "{live_base_url}',
                encoding="utf-8",
            )
        stderr_txt = f"failed calling {live_base_url} with key {env_key}" if mode["rc"] != 0 else ""
        return subprocess.CompletedProcess(cmd, mode["rc"], stdout="", stderr=stderr_txt)

    monkeypatch.setattr(cap_mod.subprocess, "run", fake_lm_eval)
    out_dir = tmp_path / "lm_eval_provider"
    norm = cap_mod.run_lm_eval(
        "gpt-4o-2024-11-20",
        out_dir,
        tasks=["gsm8k_cot"],
        model_args=json_ma,
        model_backend="openai-chat-completions",
        extra_env=env,
        apply_chat_template=True,
        provider="openai",
    )
    assert json.loads(seen_lm_cmds[-1][seen_lm_cmds[-1].index("--model_args") + 1])["base_url"] == live_base_url
    assert json.loads(norm["model_args"])["base_url"] == safe_base_url
    for artifact in sorted(out_dir.rglob("*.json")):
        blob = artifact.read_text(encoding="utf-8")
        for secret in leaked_secrets:
            assert secret not in blob, f"{secret!r} leaked into {artifact}"

    # 3. Round 15: failing lm_eval (exit 1) that wrote valid + truncated credential-bearing results JSONs
    #    must still scrub valid newly written files, unlink malformed newly written files, and leave
    #    unrelated pre-existing files untouched (across task_checkpoints=False, task_checkpoints=True direct,
    #    and task_checkpoints=True multi-task worker paths).
    preexisting_sentinel = json.dumps({
        "results": {"historical": {"acc": 0.5}},
        "sentinel": "untouched-preexisting-record",
        "config": {"model_args": json_ma},
    })
    for task_checkpoints, resume_flag, run_tasks in (
        (False, False, ["gsm8k_cot"]),
        (True, True, ["gsm8k_cot"]),
        (True, True, ["gsm8k_cot", "ifeval"]),
    ):
        fail_dir = tmp_path / f"lm_eval_fail_ckpt_{int(task_checkpoints)}_{len(run_tasks)}"
        fail_dir.mkdir(parents=True, exist_ok=True)
        preexisting = fail_dir / "lm_eval_results_2026-12-01T00-00-00.json"
        preexisting.write_text(preexisting_sentinel, encoding="utf-8")

        mode.update({"rc": 1, "write_valid": True, "write_malformed": True})
        with pytest.raises(RuntimeError) as exc_info:
            cap_mod.run_lm_eval(
                "gpt-4o-2024-11-20",
                fail_dir,
                tasks=run_tasks,
                model_args=json_ma,
                model_backend="openai-chat-completions",
                extra_env=env,
                apply_chat_template=True,
                provider="openai",
                task_checkpoints=task_checkpoints,
                resume=resume_flag,
            )
        err_msg = str(exc_info.value)
        for secret in leaked_secrets:
            assert secret not in err_msg

        # Pre-existing unrelated file must be completely untouched.
        assert preexisting.read_text(encoding="utf-8") == preexisting_sentinel

        # Newly written valid file must remain, keep permissions (where set), and contain zero credentials;
        # newly written truncated/malformed file must be unlinked.
        new_files = [
            p for p in sorted(fail_dir.rglob("*results*.json"))
            if p != preexisting and not p.is_symlink()
        ]
        assert len(new_files) == 1
        scrubbed_raw = json.loads(new_files[0].read_text(encoding="utf-8"))
        assert json.loads(scrubbed_raw["config"]["model_args"])["base_url"] == safe_base_url
        assert scrubbed_raw["configs"]["gsm8k_cot"]["metadata"]["base_url"] == safe_base_url
        if len(run_tasks) == 1:
            assert (new_files[0].stat().st_mode & 0o777) == 0o640
        scrubbed_blob = new_files[0].read_text(encoding="utf-8")
        for secret in leaked_secrets:
            assert secret not in scrubbed_blob, f"{secret!r} survived failure in {new_files[0]}"
        assert not list(fail_dir.rglob("*00-00-02.json"))
        if len(run_tasks) == 1:
            assert not list(fail_dir.rglob("*00-00-01.json"))

    assert seen_worker_specs and all(not p.exists() for p in seen_worker_specs)

    # 3b. Symlink pointing outside root_dir is never read, modified, or unlinked by the scrubber.
    outside_target = tmp_path / "outside_results.json"
    outside_target.write_text(preexisting_sentinel, encoding="utf-8")
    sym_dir = tmp_path / "lm_eval_symlink_guard"
    sym_dir.mkdir()
    escape_link = sym_dir / "escape_results.json"
    escape_link.symlink_to(outside_target)
    valid_paths, removed_paths = cap_mod._scrub_newly_written_lm_eval_results(
        sym_dir, {}, env=env, extra_secrets=leaked_secrets,
    )
    assert valid_paths == [] and removed_paths == []
    assert outside_target.read_text(encoding="utf-8") == preexisting_sentinel
    assert escape_link.is_symlink()

    # 4. Exit 0 with a newly written truncated/malformed results JSON fails closed and unlinks the malformed file.
    mode.update({"rc": 0, "write_valid": True, "write_malformed": True})
    zero_malformed_dir = tmp_path / "lm_eval_rc0_malformed"
    with pytest.raises(RuntimeError, match="malformed/unreadable"):
        cap_mod.run_lm_eval(
            "gpt-4o-2024-11-20",
            zero_malformed_dir,
            tasks=["gsm8k_cot"],
            model_args=json_ma,
            model_backend="openai-chat-completions",
            extra_env=env,
            apply_chat_template=True,
            provider="openai",
        )
    assert not list(zero_malformed_dir.rglob("*00-00-01.json"))
    for artifact in sorted(zero_malformed_dir.rglob("*.json")):
        blob = artifact.read_text(encoding="utf-8")
        for secret in leaked_secrets:
            assert secret not in blob


def test_run_agentic_bfcl_tau2_model_env_and_secret_sanitization(tmp_path, monkeypatch):
    """Issue #1515: bfcl/tau2 pass model_name, refuse to forward ambient OPENAI_API_KEY to non-OpenAI
    or plain-HTTP endpoints, support ABULATOR_GENERATION_SERVER_KEY / explicit opt-in, and redact all secrets."""
    from ablator.evaluate import capability as cap_mod
    from ablator.served import API_KEY_ENV

    seen: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run(cmd, **kwargs):
        seen.append((list(cmd), kwargs.get("env")))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv(API_KEY_ENV, raising=False)

    # Strict official endpoint matcher fails closed on non-HTTPS, custom hosts, non-443 ports, userinfo, malformed URLs.
    assert cap_mod._is_official_openai_endpoint(None) is True
    assert cap_mod._is_official_openai_endpoint("") is True
    assert cap_mod._is_official_openai_endpoint("https://api.openai.com/v1") is True
    assert cap_mod._is_official_openai_endpoint("https://api.openai.com:443/v1") is True
    for non_official in (
        "http://127.0.0.1:8000",
        "http://api.openai.com/v1",
        "https://api.openai.com:8443/v1",
        "https://api.openai.com:badport/v1",
        "https://user:pass@api.openai.com/v1",
        "https://api.openai.com.evil.example/v1",
        "https://[invalid/v1",
    ):
        assert cap_mod._is_official_openai_endpoint(non_official) is False

    # 1. bfcl with bare host URL & unset OPENAI_API_KEY -> normalizes /v1, sets EMPTY, passes model_name.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    res_bfcl = cap_mod.run_agentic(
        "bfcl",
        "http://127.0.0.1:8000",
        tmp_path / "bfcl_out",
        tasks=["simple"],
        model_name="Qwen/Qwen3-8B",
        run=fake_run,
    )
    assert seen[-1][0] == ["bfcl", "generate", "--model", "Qwen/Qwen3-8B", "--backend", "openai", "--test-category", "simple"]
    assert seen[-1][1]["OPENAI_BASE_URL"] == "http://127.0.0.1:8000/v1"
    assert seen[-1][1]["OPENAI_API_KEY"] == "EMPTY"
    assert res_bfcl["model_id"] == "Qwen/Qwen3-8B"

    # 2. Ambient OPENAI_API_KEY MUST NOT be forwarded to custom/loopback/plain-HTTP endpoints.
    secret_env_key = "sk-proj-tau2-env-secret-999999"
    monkeypatch.setenv("OPENAI_API_KEY", secret_env_key)
    cred_endpoint = "https://alice:ep-pass-888@127.0.0.1:8001/?api_key=sk-proj-url-secret-777777"
    for idx, endpoint in enumerate((
        "http://127.0.0.1:8000",
        cred_endpoint,
        "http://api.openai.com/v1",
        "https://api.openai.com.evil.example/v1",
    )):
        res_custom = cap_mod.run_agentic(
            "tau2",
            endpoint,
            tmp_path / f"tau2_non_official_{idx}",
            tasks=["retail"],
            model_name=None if endpoint == cred_endpoint else "Qwen/Qwen3-8B",
            run=fake_run,
        )
        assert seen[-1][1]["OPENAI_API_KEY"] == "EMPTY"
        assert "withheld" in res_custom["api_key_read_as"]
        assert API_KEY_ENV in res_custom["api_key_read_as"]
        if endpoint == cred_endpoint:
            assert seen[-1][0] == ["tau2", "run", "--agent-llm", "https://127.0.0.1:8001/", "--task-set", "retail"]
            assert seen[-1][1]["OPENAI_BASE_URL"] == "https://alice:ep-pass-888@127.0.0.1:8001/v1?api_key=sk-proj-url-secret-777777"
            assert res_custom["model_endpoint"] == "https://127.0.0.1:8001/"
            persisted = (tmp_path / f"tau2_non_official_{idx}" / "agentic_tau2.json").read_text(encoding="utf-8")
            for secret in (secret_env_key, "ep-pass-888", "sk-proj-url-secret-777777", "alice"):
                assert secret not in persisted

    # 3. Ambient OPENAI_BASE_URL pointing to a custom server also refuses to forward OPENAI_API_KEY when
    # model_endpoint is not a URL; explicit forward_openai_api_key=True opts into forwarding.
    env_amb, desc_amb = cap_mod._openai_harness_environment(
        "Qwen/Qwen3-8B",
        environ={"OPENAI_BASE_URL": "http://127.0.0.1:8000/v1", "OPENAI_API_KEY": secret_env_key},
    )
    assert env_amb["OPENAI_API_KEY"] == "EMPTY"
    assert "withheld" in desc_amb
    env_opt_in, desc_opt_in = cap_mod._openai_harness_environment(
        "http://127.0.0.1:8000",
        environ={"OPENAI_API_KEY": secret_env_key},
        forward_openai_api_key=True,
    )
    assert env_opt_in["OPENAI_API_KEY"] == secret_env_key
    assert "forward_openai_api_key" in desc_opt_in
    assert secret_env_key not in desc_opt_in

    # 4. Official https://api.openai.com/v1 preserves OPENAI_API_KEY without persisting it.
    res_official = cap_mod.run_agentic(
        "bfcl",
        "https://api.openai.com/v1",
        tmp_path / "bfcl_official",
        tasks=["simple"],
        model_name="gpt-4o-2024-11-20",
        run=fake_run,
    )
    assert seen[-1][1]["OPENAI_BASE_URL"] == "https://api.openai.com/v1"
    assert seen[-1][1]["OPENAI_API_KEY"] == secret_env_key
    assert res_official["api_key_read_as"] == "the OPENAI_API_KEY the environment holds (its value is not recorded)"
    assert secret_env_key not in (tmp_path / "bfcl_official" / "agentic_bfcl.json").read_text(encoding="utf-8")

    # 5. ABULATOR_GENERATION_SERVER_KEY supplies endpoint-specific credentials (preferred over OPENAI_API_KEY)
    # and neither key is persisted or leaked in error output (covering short custom tokens too).
    from ablator.api_provider import assert_no_secrets_in_record, sanitize_secret_text

    long_srv_key = "custom-srv-secret-key-4242"
    assert long_srv_key not in sanitize_secret_text(f"err {long_srv_key}", environ={API_KEY_ENV: long_srv_key})
    with pytest.raises(RuntimeError, match="API key leaked"):
        assert_no_secrets_in_record({"err": long_srv_key}, environ={API_KEY_ENV: long_srv_key})

    for custom_key, out_suffix in ((long_srv_key, "long"), ("srv9x", "short")):
        monkeypatch.setenv(API_KEY_ENV, custom_key)
        res_srv = cap_mod.run_agentic(
            "bfcl",
            "http://127.0.0.1:8000",
            tmp_path / f"bfcl_srv_{out_suffix}",
            tasks=["simple"],
            model_name="Qwen/Qwen3-8B",
            run=fake_run,
        )
        assert seen[-1][1]["OPENAI_API_KEY"] == custom_key
        assert API_KEY_ENV in res_srv["api_key_read_as"]
        persisted_srv = (tmp_path / f"bfcl_srv_{out_suffix}" / "agentic_bfcl.json").read_text(encoding="utf-8")
        assert custom_key not in persisted_srv
        assert secret_env_key not in persisted_srv

        def fail_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                cmd,
                2,
                stdout="",
                stderr=f"auth error with {secret_env_key} and token {custom_key} on {cred_endpoint}",
            )

        with pytest.raises(RuntimeError) as exc_info:
            cap_mod.run_agentic("bfcl", cred_endpoint, tmp_path / f"bfcl_fail_{out_suffix}", model_name="m", run=fail_run)
        err_msg = str(exc_info.value)
        for secret in (secret_env_key, custom_key, "ep-pass-888", "sk-proj-url-secret-777777", "alice"):
            assert secret not in err_msg


def test_capability_compare_mismatched_report_metrics_keeps_score_key_guards(tmp_path):
    """Issue #1515 (Defect 2): primary_stderr unpacking must not clobber score keys key_b/key_a."""
    import json

    from ablator.evaluate import capability as cap_mod

    base_dir = tmp_path / "base"
    edited_dir = tmp_path / "edited"
    for side_dir, metric_name, reward in (
        (base_dir, "mean_reward", 0.5),
        (edited_dir, "pass_at_k", 0.7),
    ):
        job_dir = side_dir / "2026-12-01__00-00-00"
        trial_dir = job_dir / "task_a__1"
        trial_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "config.json").write_text(json.dumps({"agents": [{"name": "a"}]}), encoding="utf-8")
        (job_dir / "result.json").write_text(
            json.dumps({"stats": {"evals": {"terminal-bench": {"metrics": [{metric_name: reward}]}}}}),
            encoding="utf-8",
        )
        (trial_dir / "result.json").write_text(
            json.dumps({
                "task_name": "task_a",
                "verifier_result": {"rewards": {"reward": reward}},
                "agent_result": {"n_input_tokens": 100, "n_output_tokens": 50},
            }),
            encoding="utf-8",
        )
        (trial_dir / "trajectory.json").write_text(
            json.dumps({"steps": [{"tool_calls": [{"function_name": "bash"}]}]}),
            encoding="utf-8",
        )

    before = {
        "tasks": ["terminal_bench"],
        "scores": {"terminal_bench": {"metrics": [{"name": "mean_reward", "score": 0.5}]}},
    }
    after = {
        "tasks": ["terminal_bench"],
        "scores": {"terminal_bench": {"metrics": [{"name": "pass_at_k", "score": 0.7}]}},
    }
    cmp_res = cap_mod.compare(before, after, base_dir=base_dir, edited_dir=edited_dir, method="bootstrap_ci")
    row = cmp_res["deltas"]["terminal_bench"]
    assert row["score_key"] == {"before": "report metric mean_reward", "after": "report metric pass_at_k"}
    assert row["method"] is None
    assert row["ci_95_pp"] is None
    assert "different keys" in row["ci_read_as"]
    assert "tool_calls" not in row
    assert "flips" not in row
    assert "degeneration" not in row
    assert "truncation" not in row
