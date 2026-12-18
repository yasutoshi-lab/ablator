"""The run dir evalscope's numbers are read from (issue #119).

`--no-timestamp` writes into the work dir itself, so the run the invocation produced is the work dir. A
timestamped dir sitting beside it is an earlier run's output. What is under test is that the reader takes the dir
the invocation wrote into, names what decided that choice, and names the runs it left unread instead of reading
them as this run's.

`subprocess.run` is patched: what is tested is what the command records, not whether evalscope is installed here.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ablator.cli import main
from ablator.evaluate import capability
from ablator.manifest import init_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

BENCHMARK = "aa_lcr"
OLDER = "20261129_163404"
SNAPSHOT = {"model_id": "edited", "eval_type": "openai_api", "seed": 0,
            "generation_config": {"max_tokens": 1024, "temperature": 0},
            "judge": {"models": [{"model_id": "judge-a"}]}}
REPORT_OLDER = {"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": 0.0}]}
REPORT_CURRENT = {"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": 1.0}]}


def _row(item_id: str, status: str, acc: float | None) -> dict:
    score = {"status": status, "value": {"acc": acc}, "prediction": "answer",
            "judge_summary": {"judge_models": ["judge-a"]}}
    return {"index": 0, "target": "official answer",
            "sample_score": {"score": score, "sample_metadata": {"input_tokens": 94494},
                             "sample_id": item_id}}


def _exec_row(item_id: str, steps: dict[str, bool]) -> dict:
    """One problem as the sandbox scored it, keeping the step number the dataset put on each subproblem (issue #90)."""
    value = {name: (1.0 if correct else 0.0) for name, correct in steps.items()}
    # The step is read as executed because the sandbox record names its result, not because a status string is
    # put on the entry (issue #90).
    metadata = {name: {"execution_result": {"status": "success"}, "executed_code": f"code-{name}"}
                for name in steps}
    return {"index": 0, "target": "official answer",
            "sample_score": {"score": {"status": "executed", "value": value, "metadata": metadata,
                                       "prediction": "code"},
                             "sample_metadata": {"problem_id": item_id, "input_tokens": 900},
                             "sample_id": item_id}}


def _write_run(run_dir: Path, rows: list[dict], report: dict, snapshot: dict | None = None,
               benchmark: str = BENCHMARK) -> Path:
    """The files one run wrote, in the layout evalscope puts them in, under the dir that run is read as."""
    model = "edited"
    (run_dir / "reviews" / model).mkdir(parents=True, exist_ok=True)
    (run_dir / "reviews" / model / f"{benchmark}_default.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (run_dir / "reports" / model).mkdir(parents=True, exist_ok=True)
    (run_dir / "reports" / model / f"{BENCHMARK}.json").write_text(json.dumps(report), encoding="utf-8")
    if snapshot is not None:
        (run_dir / "configs").mkdir(parents=True, exist_ok=True)
        (run_dir / "configs" / "task_config.yaml").write_text(yaml.safe_dump(snapshot), encoding="utf-8")
    return run_dir


def test_the_dir_the_invocation_wrote_is_the_run_when_the_flag_names_no_stamp(tmp_path):
    out = tmp_path / "run"
    older = _write_run(out / OLDER, [_row("0", "success", 0.0)], REPORT_OLDER, SNAPSHOT)
    current = _write_run(out, [_row("0", "success", 1.0)], REPORT_CURRENT, SNAPSHOT)

    resolution = capability.resolve_run_dir(out, True)
    assert resolution["run_dir"] == current
    # The earlier run is named as another run, not read as this one's (issue #119).
    assert resolution["other_runs"] == [OLDER]
    # Read through the dir the invocation wrote into, the report is the current run's (issue #119).
    assert capability.evalscope_report(current, BENCHMARK, True)["metrics"][0]["score"] == 1.0

    # Without the flag the choice is the tree's, and the record says so. An unstamped layout cannot be placed in
    # time, so the work dir is named as a run the reading did not take (issue #68, PR #80 review round 19;
    # issue #119).
    without = capability.resolve_run_dir(out, False)
    assert without["run_dir"] == older and "the newest timestamped dir in the tree" in without["chosen_from"]
    assert without["other_runs"] == [out.name]


def test_a_path_that_is_not_a_dir_is_read_as_the_path_the_caller_named(tmp_path):
    file = tmp_path / "results.json"
    file.write_text("{}", encoding="utf-8")
    resolution = capability.resolve_run_dir(file, True)
    assert resolution["run_dir"] == file and resolution["other_runs"] == []
    assert "not a dir" in resolution["chosen_from"]


def test_the_run_records_the_dir_it_wrote_and_the_runs_it_left_unread(tmp_path, monkeypatch):
    out = tmp_path / "run" / "agentic"
    out.mkdir(parents=True)
    _write_run(out / OLDER, [_row("0", "success", 0.0)], REPORT_OLDER, SNAPSHOT)

    seen: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen.append(list(cmd))
        # The harness writes into the work dir it was pointed at, because the invocation named `--no-timestamp`
        # (issue #119).
        _write_run(Path(cmd[cmd.index("--work-dir") + 1]), [_row("0", "success", 1.0)], REPORT_CURRENT, SNAPSHOT)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", out, model_name="m", tasks=[BENCHMARK],
                                    judge=SNAPSHOT["judge"], no_timestamp=True)
    assert "--no-timestamp" in seen[0]
    assert result["layout_flag_applied"] is True
    assert result["run_dir"] == str(out)
    # The numbers are the run the invocation wrote. The stamped dir beside it is named as another run (issue #119).
    assert result["scores"][BENCHMARK]["metrics"][0]["score"] == 1.0
    assert result["items"][BENCHMARK]["named"] == 1
    # The log the record names is the current run's, not the stamped run's (issue #119).
    assert Path(result["items"][BENCHMARK]["rows_named_by"]) == out / "reviews" / "edited" / f"{BENCHMARK}_default.jsonl"
    assert result["runs_in_the_dir_not_read"] == [OLDER]

    # The settings are read from the snapshot the same run wrote, so the identity and the score come from one dir
    # (issue #92, issue #119).
    settings = capability.evalscope_settings(capability.evalscope_snapshot(out, BENCHMARK))
    assert settings["generation_budget"] == 1024 and settings["judge"] == "judge-a"


def test_a_run_that_named_no_flag_is_recorded_as_the_tree_deciding(tmp_path, monkeypatch):
    out = tmp_path / "run" / "agentic"
    out.mkdir(parents=True)
    older = _write_run(out / OLDER, [_row("0", "success", 0.0)], REPORT_OLDER, SNAPSHOT)

    def fake_run(cmd, **kwargs):
        _write_run(Path(cmd[cmd.index("--work-dir") + 1]), [_row("0", "success", 1.0)], REPORT_CURRENT, SNAPSHOT)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", out, model_name="m", tasks=[BENCHMARK],
                                    judge=SNAPSHOT["judge"])
    assert result["layout_flag_applied"] is False and result["no_timestamp"] is False
    assert result["run_dir"] == str(older)
    assert "the newest timestamped dir in the tree" in result["run_dir_resolved_from"]
    # The numbers the record prints came from the older run, not from the files this call wrote into the work dir.
    assert result["scores"][BENCHMARK]["metrics"][0]["score"] == 0.0


def test_the_flag_is_recorded_as_not_shaping_a_layout_it_does_not_shape(tmp_path, monkeypatch):
    out = tmp_path / "run" / "agentic"
    job = out / "20261201_120000"
    job.mkdir(parents=True)
    (job / "config.json").write_text(json.dumps({"job_name": "20261201_120000", "agents": [{"name": "terminus-2"}],
                                                  "datasets": [{"name": "terminal-bench/terminal-bench-2-1"}]}),
                                     encoding="utf-8")
    # one trial, as a job that ran writes it: a job with none measured nothing and is refused (issue #841)
    (job / "result.json").write_text(json.dumps({"n_total_trials": 1}), encoding="utf-8")
    (job / "task-a__1").mkdir()
    (job / "task-a__1" / "result.json").write_text(json.dumps({
        "task_name": "task-a", "trial_name": "task-a__1", "verifier_result": {"rewards": {"reward": 1}},
        "reward_valid": True}), encoding="utf-8")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = capability.run_agentic("harbor", "http://127.0.0.1:8000/v1", out,
                                    tasks=[capability.TERMINAL_BENCH["benchmark"]],
                                    agent={"name": "terminus-2"}, environment={"type": "docker"},
                                    no_timestamp=True)
    # Harbor names its job dir by the job name, so a flag that shapes evalscope's layout decided nothing here
    # (issue #119).
    assert result["no_timestamp"] is True and result["layout_flag_applied"] is False
    assert "cannot shape this runner's layout" in result["reason"]
    assert result["run_dir"] == str(job)


def test_the_agentic_event_names_the_dir_the_run_wrote(tmp_path, monkeypatch):
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True)
    (root / "eval" / "default.yaml").write_text(yaml.safe_dump({"capability": {"long_context": {
        "enabled": True, "benchmark": BENCHMARK, "judge_model": "judge-a", "max_context": 128000}}}),
        encoding="utf-8")
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    out = run_dir / "agentic" / "evalscope"
    out.mkdir(parents=True)
    # A stamped dir is sitting in the work dir before the first call, so the no-flag run is the tree's
    # choice, not the dir the invocation wrote into (issue #119).
    _write_run(out / OLDER, [_row("0", "success", 0.0)], REPORT_OLDER, SNAPSHOT)

    def fake_run(cmd, **kwargs):
        _write_run(Path(cmd[cmd.index("--work-dir") + 1]), [_row("0", "success", 1.0)], REPORT_CURRENT, SNAPSHOT)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    base = ["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
            "--tasks", BENCHMARK, "--config-root", str(root)]
    assert main(base) == 0
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    # A run that named no flag is recorded as the tree deciding, not as the invocation writing into the work dir
    # (issue #119).
    assert event["details"]["no_timestamp"] is False and event["details"]["layout_flag_applied"] is False
    assert "the newest timestamped dir in the tree" in event["details"]["run_dir_resolved_from"]

    assert main(base + ["--no-timestamp"]) == 0
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["details"]["no_timestamp"] is True and event["details"]["layout_flag_applied"] is True
    assert event["details"]["run_dir_read_from"] == str(out)
    assert event["details"]["run_dir_resolved_from"].startswith("the `--no-timestamp` flag")
    assert event["details"]["runs_in_the_dir_not_read"] == [OLDER]


def test_the_step_pair_and_the_budget_are_read_on_the_dir_the_flag_names(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")
    work = tmp_path / "arms"
    # The earlier run read under a different budget and executed a different number of steps, so a reading that
    # takes the stamped dir shows up as a different number rather than as the same number from another path
    # (issue #119).
    older_budget = dict(SNAPSHOT, generation_config={"max_tokens": 512, "temperature": 0})

    def arm(name: str, older_steps: dict[str, bool], current_steps: dict[str, bool]) -> str:
        d = work / name
        _write_run(d / OLDER, [_exec_row("p1", older_steps)],
                   {"schema_version": 2, "metrics": [{"name": "main_problem_pass_rate", "num": 1, "score": 1.0}]},
                   older_budget, "scicode")
        _write_run(d, [_exec_row("p1", current_steps)],
                   {"schema_version": 2, "metrics": [{"name": "main_problem_pass_rate", "num": 1, "score": 0.0}]},
                   SNAPSHOT, "scicode")
        return str(d)

    base = arm("base", {"step1": True}, {"step1": True, "step2": False})
    ours = arm("ours", {"step1": True}, {"step1": False, "step2": False})

    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={ours}", "--tasks", "scicode",
                "--no-timestamp", "--out", str(tmp_path / "flagged.json")]
    pc.main()
    sys.argv = saved
    flagged = {row["arm"]: row for row in json.loads((tmp_path / "flagged.json").read_text(encoding="utf-8"))["rows"]}
    # The step pair is read on the steps each arm executed in the dir the invocation wrote into: two steps, and the
    # movement the current run shows (issue #119).
    pairs = flagged["ours"]["scicode"]["subproblem_pairs"]
    assert pairs["n_pairs"] == 2 and pairs["base_acc"] == 0.5 and pairs["arm_acc"] == 0.0
    assert flagged["base"]["generation_budget"] == 1024 and flagged["ours"]["generation_budget"] == 1024

    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={ours}", "--tasks", "scicode",
                "--out", str(tmp_path / "plain.json")]
    pc.main()
    sys.argv = saved
    plain = {row["arm"]: row for row in json.loads((tmp_path / "plain.json").read_text(encoding="utf-8"))["rows"]}
    # The same tree without the flag gives the earlier run's numbers: one executed step, no movement, and the budget
    # that earlier run read under (issue #119).
    assert plain["ours"]["scicode"]["subproblem_pairs"]["n_pairs"] == 1
    assert plain["ours"]["scicode"]["subproblem_pairs"]["paired_delta_pp"] == 0.0
    assert plain["base"]["generation_budget"] == 512


def test_an_lm_eval_arm_is_still_read_through_its_model_subdir(tmp_path):
    arm = tmp_path / "arm"
    arm.mkdir()
    other = arm / OLDER
    other.mkdir()
    # The earlier run named its files with its stamp; the run being read named none, so the two are told apart by
    # the dir the invocation wrote into and not by what the tree holds (issue #68, PR #80 review round 19).
    (other / f"lm_eval_results_{OLDER}.json").write_text(json.dumps({"model": "edited"}), encoding="utf-8")
    (other / f"samples_gsm8k_{OLDER}.jsonl").write_text("", encoding="utf-8")
    nested = arm / "edited"
    nested.mkdir(parents=True)
    (nested / "results.json").write_text(json.dumps({"model": "edited"}), encoding="utf-8")
    (nested / "samples_gsm8k.jsonl").write_text("", encoding="utf-8")

    # An lm-eval arm writes under a model subdir inside its run dir, so the flag names the run and not the depth
    # under it. Excluding the nesting would lose a run that wrote nothing stamped (issue #119, PR #120 review
    # round 1). The stamped dir beside it is another run, so it stays unread.
    assert capability.harness_run(arm, True) == nested / "results.json"
    assert capability.sample_log(arm, "gsm8k", True) == nested / "samples_gsm8k.jsonl"
    assert capability.harness_run(arm, False) == other / f"lm_eval_results_{OLDER}.json"
    assert capability.sample_log(arm, "gsm8k", False) == other / f"samples_gsm8k_{OLDER}.jsonl"
    # Without the flag the tree holds both logs, so both stay in the search. With the flag the earlier run is out
    # of it, and the run that wrote nothing stamped is still found through its model subdir
    # (issue #119, PR #120 review round 1).
    assert capability.sample_logs(arm, "gsm8k", False) == [other / f"samples_gsm8k_{OLDER}.jsonl",
                                                           nested / "samples_gsm8k.jsonl"]
    assert capability.sample_logs(arm, "gsm8k", True) == [nested / "samples_gsm8k.jsonl"]


def test_the_flag_names_the_arms_it_resolves(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")
    work = tmp_path / "arms"

    def arm(name: str, score: float, stamped: bool, unstamped: bool) -> str:
        d = work / name
        if stamped:
            _write_run(d / OLDER, [_row("0", "success", score)],
                       {"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": score}]}, SNAPSHOT)
        if unstamped:
            _write_run(d, [_row("0", "success", 1.0 - score)],
                       {"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": 1.0 - score}]}, SNAPSHOT)
        return str(d)

    # The base arm was written under the default layout and the ours arm with the flag, so one flag cannot name
    # both runs. The caller names the arm the flag resolves, and the other arm is resolved from its own tree
    # (issue #119, PR #120 review round 1).
    base = arm("base", 0.0, True, False)
    ours = arm("ours", 0.0, True, True)

    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={ours}", "--tasks", BENCHMARK,
                "--no-timestamp", "ours", "--out", str(tmp_path / "named.json")]
    pc.main()
    sys.argv = saved
    rows = {row["arm"]: row for row in json.loads((tmp_path / "named.json").read_text(encoding="utf-8"))["rows"]}
    assert rows["base"]["no_timestamp"] is False and rows["ours"]["no_timestamp"] is True
    assert rows["base"]["run_dir"] == str(work / "base" / OLDER)
    assert rows["ours"]["run_dir"] == str(work / "ours")
    # The pair is read on the base run the tree named and the ours run the flag named.
    assert rows["ours"][BENCHMARK]["base_acc"] == 0.0 and rows["ours"][BENCHMARK]["arm_acc"] == 1.0

    # A bare flag names every arm, so the same tree resolves both through the work dirs.
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={ours}", "--tasks", BENCHMARK,
                "--no-timestamp", "--out", str(tmp_path / "all.json")]
    pc.main()
    sys.argv = saved
    all_rows = {row["arm"]: row for row in json.loads((tmp_path / "all.json").read_text(encoding="utf-8"))["rows"]}
    assert all_rows["base"]["no_timestamp"] is True and all_rows["base"]["run_dir"] == str(work / "base")


def test_the_noise_record_names_each_side_of_the_repeat_as_its_own_run(tmp_path):
    import importlib

    nr = importlib.import_module("null_repeat")
    work = tmp_path / "reads"

    def side(name: str, older_budget: int, older_items: list[str], current_items: list[str]) -> str:
        d = work / name
        snapshot = dict(SNAPSHOT, generation_config={"max_tokens": older_budget, "temperature": 0})
        _write_run(d / OLDER, [_row(i, "success", 1.0) for i in older_items], REPORT_CURRENT, snapshot)
        _write_run(d, [_row(i, "success", 1.0) for i in current_items], REPORT_CURRENT, SNAPSHOT)
        return str(d)

    # The first side read under one budget in the stamped dir and another in the dir it wrote into, so the two
    # readings of the same arm can disagree about whether they are one measurement read twice (issue #119).
    first = side("first", 512, ["s0", "s1"], ["c0", "c1"])
    second = side("second", 1024, ["s0", "s1"], ["c0", "c1"])

    saved = sys.argv
    argv = ["null_repeat.py", "--tasks", BENCHMARK, "--per-item-first", first, "--per-item-second", second]
    sys.argv = argv + ["--no-timestamp", "--out", str(tmp_path / "flagged.json")]
    nr.main()
    flagged = json.loads((tmp_path / "flagged.json").read_text(encoding="utf-8"))["rows"][0]
    conditions = flagged["conditions"]
    assert flagged["n"] == 2
    assert conditions["read_from"] == {"first": str(work / "first"), "second": str(work / "second")}
    assert conditions["resolved_from"]["first"].startswith("the `--no-timestamp` flag")
    assert conditions["runs_not_read"] == {"first": [OLDER], "second": [OLDER]}

    sys.argv = argv + ["--out", str(tmp_path / "plain.json")]
    nr.main()
    sys.argv = saved
    plain = json.loads((tmp_path / "plain.json").read_text(encoding="utf-8"))["rows"][0]
    # Without the flag both sides are the stamped runs, so the repeat is read on the older items and the two sides
    # name different budgets: the record cannot call them one measurement (issue #119).
    assert plain["status"] == "unmeasured" and "512 against 1024" in plain["reason"]
    assert plain["conditions"]["read_from"] == {"first": str(work / "first" / OLDER),
                                                "second": str(work / "second" / OLDER)}


def test_the_repeat_resolves_each_side_from_the_layout_that_side_named(tmp_path):
    import importlib

    nr = importlib.import_module("null_repeat")
    work = tmp_path / "sides"

    def side(name: str, stamped_items: list[str], current_items: list[str]) -> str:
        d = work / name
        _write_run(d / OLDER, [_row(i, "success", 1.0) for i in stamped_items], REPORT_CURRENT, SNAPSHOT)
        _write_run(d, [_row(i, "success", 1.0) for i in current_items], REPORT_CURRENT, SNAPSHOT)
        return str(d)

    # Only the second side was written with the flag, so naming both sides would move the first side off its own
    # run. The flag names the side it resolves, and the other side is resolved from its own tree
    # (issue #119, PR #120 review round 1).
    first = side("first", ["s0", "s1"], ["c0", "c1"])
    second = side("second", ["s0", "s1"], ["s0", "s1"])

    saved = sys.argv
    sys.argv = ["null_repeat.py", "--tasks", BENCHMARK, "--per-item-first", first, "--per-item-second", second,
                "--no-timestamp", "second", "--out", str(tmp_path / "named.json")]
    nr.main()
    sys.argv = saved
    row = json.loads((tmp_path / "named.json").read_text(encoding="utf-8"))["rows"][0]
    assert row["n"] == 2
    assert row["conditions"]["no_timestamp"] == {"first": False, "second": True}
    assert row["conditions"]["read_from"] == {"first": str(work / "first" / OLDER), "second": str(work / "second")}
    assert "the newest timestamped dir in the tree" in row["conditions"]["resolved_from"]["first"]
    assert row["conditions"]["resolved_from"]["second"].startswith("the `--no-timestamp` flag")


def test_the_step_pair_keeps_each_side_on_the_layout_that_side_named(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")
    work = tmp_path / "arms"

    def arm(name: str, stamped_steps: dict[str, bool], current_steps: dict[str, bool]) -> str:
        d = work / name
        report = {"schema_version": 2, "metrics": [{"name": "main_problem_pass_rate", "num": 1, "score": 0.0}]}
        _write_run(d / OLDER, [_exec_row("p1", stamped_steps)], report, SNAPSHOT, "scicode")
        _write_run(d, [_exec_row("p1", current_steps)], report, SNAPSHOT, "scicode")
        return str(d)

    # The flag names only the base arm, so the step reading has to keep the base on the dir its own run wrote into
    # and the other arm on the stamped run it wrote into. Applying the flag to both would move the base onto its
    # stamped run, and the pair would be read on one step instead of two (issue #119, PR #120 review round 2).
    base = arm("base", {"step1": True}, {"step1": True, "step2": False})
    ours = arm("ours", {"step1": True, "step2": True}, {"step1": False})

    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={ours}", "--tasks", "scicode",
                "--no-timestamp", "base", "--out", str(tmp_path / "mixed.json")]
    pc.main()
    sys.argv = saved
    rows = {row["arm"]: row for row in json.loads((tmp_path / "mixed.json").read_text(encoding="utf-8"))["rows"]}
    assert rows["base"]["no_timestamp"] is True and rows["ours"]["no_timestamp"] is False
    pairs = rows["ours"]["scicode"]["subproblem_pairs"]
    assert pairs["n_pairs"] == 2 and pairs["base_acc"] == 0.5 and pairs["arm_acc"] == 1.0


def test_an_unknown_layout_name_is_refused_before_any_dir_is_read(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")
    nr = importlib.import_module("null_repeat")
    saved = sys.argv

    # A mistyped name selects nothing, so every dir would be resolved from the tree and the record would say the
    # tree decided it. That is not what the caller asked for, so the name is refused before a dir is read
    # (issue #119, PR #120 review round 2).
    sys.argv = ["paired_compare.py", "--base-dir", str(tmp_path), "--arm", f"ours={tmp_path}",
                "--tasks", BENCHMARK, "--no-timestamp", "frist", "--out", str(tmp_path / "x.json")]
    with pytest.raises(SystemExit):
        pc.main()

    sys.argv = ["null_repeat.py", "--tasks", BENCHMARK, "--per-item-first", str(tmp_path),
                "--per-item-second", str(tmp_path), "--no-timestamp", "frist", "--out", str(tmp_path / "y.json")]
    with pytest.raises(SystemExit):
        nr.main()

    # A name that matches an arm the run was given is accepted (issue #119).
    sys.argv = ["paired_compare.py", "--base-dir", str(tmp_path), "--arm", f"ours={tmp_path}",
                "--tasks", BENCHMARK, "--no-timestamp", "ours", "--out", str(tmp_path / "z.json")]
    pc.main()
    sys.argv = saved


def test_the_paired_table_names_the_dir_each_arm_was_read_from(tmp_path, monkeypatch):
    import importlib

    pc = importlib.import_module("paired_compare")
    work = tmp_path / "arms"

    def arm(name: str, score: float, stamp: str | None) -> str:
        d = work / name
        target = d / stamp if stamp else d
        _write_run(target, [_row("0", "success", score)],
                   {"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": score}]}, SNAPSHOT)
        return str(d)

    # Each arm's work dir holds an earlier run beside the files this call is reading (issue #119).
    base = arm("base", 0.0, OLDER)
    ours = arm("ours", 1.0, OLDER)
    _write_run(Path(base), [_row("0", "success", 1.0)],
               {"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": 1.0}]}, SNAPSHOT)
    _write_run(Path(ours), [_row("0", "success", 0.0)],
               {"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": 0.0}]}, SNAPSHOT)

    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={ours}", "--tasks", BENCHMARK,
                "--no-timestamp", "--out", str(tmp_path / "flagged.json")]
    pc.main()
    sys.argv = saved

    flagged = json.loads((tmp_path / "flagged.json").read_text(encoding="utf-8"))
    rows = {row["arm"]: row for row in flagged["rows"]}
    # The reading took the dir each run wrote into, and named the stamped dir as another run's (issue #119).
    assert rows["base"]["run_dir"] == str(work / "base") and rows["ours"]["run_dir"] == str(work / "ours")
    assert rows["base"]["runs_in_the_dir_not_read"] == [OLDER]
    assert rows["base"][BENCHMARK]["n"] == 1
    # The base row is not paired against itself, so it names its own acc, and the pair is read on the ours row
    # (issue #90, issue #12).
    assert rows["base"][BENCHMARK]["acc"] == 1.0
    assert rows["ours"][BENCHMARK]["base_acc"] == 1.0 and rows["ours"][BENCHMARK]["arm_acc"] == 0.0
    assert "the `--no-timestamp` flag" in rows["base"]["run_dir_resolved_from"]

    # Without the flag the same tree gives the older run's numbers, so the two readings are not the same run.
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={ours}", "--tasks", BENCHMARK,
                "--out", str(tmp_path / "plain.json")]
    pc.main()
    sys.argv = saved
    plain = json.loads((tmp_path / "plain.json").read_text(encoding="utf-8"))
    plain_rows = {row["arm"]: row for row in plain["rows"]}
    assert plain_rows["base"]["run_dir"] == str(work / "base" / OLDER)
    assert "the newest timestamped dir in the tree" in plain_rows["base"]["run_dir_resolved_from"]
    # The base row names its own acc; the pair is read on the arm row (issue #90).
    assert plain_rows["base"][BENCHMARK]["acc"] == 0.0
    assert plain_rows["ours"][BENCHMARK]["base_acc"] == 0.0 and plain_rows["ours"][BENCHMARK]["arm_acc"] == 1.0
