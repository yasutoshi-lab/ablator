"""SciCode read through the official harness (issue #90).

SciCode is scored by running the code the model wrote for each subproblem against that subproblem's tests, so the
record has to name where the code ran: the harness, its version, and the sandbox. The two metrics the harness
names have different denominators, and the paired comparison is read on the subproblems both arms executed. A
subproblem whose code the sandbox could not run is not read as a wrong answer, since nothing answered on it.

`subprocess.run` is patched: what is under test is what the command records and how a failure is reported, not
whether evalscope or a sandbox is installed here.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ablator.cli import build_parser, main
from ablator.config import code_generation
from ablator.evaluate import capability
from ablator.evaluate.noise import null_repeat_record
from ablator.manifest import init_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
BENCHMARK = "scicode"


def _yaml_load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _config_root(tmp_path: Path, capability: dict) -> Path:
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "eval" / "default.yaml").write_text(yaml.safe_dump({"capability": capability}), encoding="utf-8")
    return root


def _run_record(out_dir: Path, rows: list[dict], stamp: str = "20261201_120000",
                snapshot: dict | None = None, report: dict | None = None) -> Path:
    """A run dir as evalscope wrote it: the per-item rows, the config snapshot and the report, all under the one
    timestamped run dir the harness put them in (issue #90)."""
    run = out_dir / stamp
    model = "edited"
    (run / "reviews" / model).mkdir(parents=True, exist_ok=True)
    (run / "reviews" / model / f"{BENCHMARK}_default.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if snapshot is not None:
        (run / "configs").mkdir(parents=True, exist_ok=True)
        (run / "configs" / "task_config.yaml").write_text(yaml.safe_dump(snapshot), encoding="utf-8")
    if report is not None:
        (run / "reports" / model).mkdir(parents=True, exist_ok=True)
        (run / "reports" / model / f"{BENCHMARK}.json").write_text(json.dumps(report), encoding="utf-8")
    return run


def _ran(step, code="def f():\n    return 1"):
    """A subproblem the sandbox ran, with the tests answering on the code."""
    return {"executed_code": code, "execution_result": {"status": "success"}}


def _failed(step, code="def f():\n    return 2"):
    return {"executed_code": code, "execution_result": {"status": "error", "output": "test failed"}}


def _could_not_run(code="def f():\n    return 3"):
    """The code never reached the tests, so nothing answered on it (issue #90)."""
    return {"executed_code": code, "explanation": "An error occurred during code execution: sandbox closed"}


def _row(item_id, values, metadata, generation="the answer", index=0, problem_id=77):
    score = {"status": "success", "value": dict(values), "metadata": metadata, "prediction": generation}
    return {"index": index, "target": "",
            "sample_score": {"score": score, "sample_id": item_id,
                             "sample_metadata": {"problem_id": problem_id}}}


def test_the_default_config_keeps_scicode_off():
    rules = code_generation(PROJECT_ROOT / "configs")
    assert rules["enabled"] is False
    assert rules["harness"] == "evalscope" and rules["benchmark"] == BENCHMARK
    # The metric the harness names as primary is the problem-level one, and the other is kept with its own
    # denominator (issue #90).
    assert rules["primary_metric"] == "main_problem_pass_rate"
    assert rules["sandbox"] is None and rules["provide_background"] is False


def test_a_run_that_turns_scicode_on_but_names_no_sandbox_has_no_execution_path(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"code_generation": {"enabled": True, "benchmark": BENCHMARK}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert code_generation(root).get("error")
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--tasks", BENCHMARK, "--config-root", str(root)])
    assert code == 1 and not calls
    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["status"] == "error" and "sandbox" in event["details"]["error"]


def test_the_command_names_the_sandbox_and_the_prompt_the_run_read_under(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"code_generation": {"enabled": True, "benchmark": BENCHMARK,
                            "sandbox": "docker", "provide_background": True,
                            "gen_kwargs": "max_tokens=1024"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--config-root", str(root), "--seed", "0"])
    assert code == 0
    assert calls[0] == ["evalscope", "eval", "--api-url", "http://127.0.0.1:8000/v1",
                        "--work-dir", str(run_dir / "agentic" / "evalscope"), "--eval-type", "openai_api", "--model", "fixture", "--model-id", "fixture",
                        "--datasets", BENCHMARK,
                        "--sandbox", json.dumps({"enabled": True, "engine": "docker"}, sort_keys=True),
                        "--dataset-args", json.dumps({BENCHMARK: {"extra_params": {"provide_background": True}}}, sort_keys=True),
                        "--seed", "0", "--generation-config", "max_tokens=1024"]

    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    details = event["details"]
    assert details["harness"] == "evalscope" and details["sandbox"] == {"enabled": True, "engine": "docker"}
    assert details["dataset_args"] == {BENCHMARK: {"extra_params": {"provide_background": True}}}

    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert record["benchmarks"][BENCHMARK]["evaluation_version"] == "v1.2"
    assert record["benchmarks"][BENCHMARK]["problems_named"] == 65
    assert record["benchmarks"][BENCHMARK]["subproblems_named"] == 291
    assert record["benchmarks"][BENCHMARK]["primary_metric"] == "main_problem_pass_rate"
    assert record["benchmarks"][BENCHMARK]["second_metric"] == "subproblem_pass_rate"
    assert record["sandbox"] == {"enabled": True, "engine": "docker"}
    # Nothing landed, so the record names no items and does not call anything wrong.
    assert record["items"][BENCHMARK]["named"] == 0 and record["checks"][BENCHMARK]["executed"] == 0
    assert record["items"][BENCHMARK]["unusable"] == {}


def test_a_run_that_submits_two_benchmarks_records_both(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"code_generation": {"enabled": True, "sandbox": "docker"},
                                   "long_context": {"enabled": True, "judge_model": "judge-a"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--tasks", "aa_lcr,scicode", "--config-root", str(root)])
    assert code == 0
    # Both names are handed to the harness, and both are recorded: reading only the first would lose the other
    # benchmark's items and the path that scored it (issue #90, issue #92).
    assert calls[0] == ["evalscope", "eval", "--api-url", "http://127.0.0.1:8000/v1",
                        "--work-dir", str(run_dir / "agentic" / "evalscope"), "--eval-type", "openai_api", "--model", "fixture", "--model-id", "fixture",
                        "--datasets", "aa_lcr", "scicode",
                        "--judge", json.dumps({"models": [{"model_id": "judge-a",
                                                           "api_url": "http://127.0.0.1:8000/v1"}]},
                                              ensure_ascii=False, sort_keys=True),
                        "--sandbox", json.dumps({"enabled": True, "engine": "docker"}, sort_keys=True),
                        # The capability default's cap, handed under the key evalscope reads (issue #574).
                        "--generation-config", "max_tokens=1024"]

    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert sorted(record["items"]) == ["aa_lcr", "scicode"]
    assert record["checks"]["aa_lcr"]["status"] == "cannot check; the run wrote no per-item rows"
    assert record["checks"]["scicode"]["named"] == 0


def test_a_benchmark_the_record_has_no_provenance_for_is_named_only_as_what_the_run_asked_for(tmp_path,
                                                                                              monkeypatch):
    root = _config_root(tmp_path, {"code_generation": {"enabled": True, "sandbox": "docker"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--tasks", "some_other_dataset", "--config-root", str(root)])
    assert code == 0
    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    # AA-LCR's license and count are not written under another dataset's name (issue #90, issue #92).
    assert record["benchmarks"]["some_other_dataset"] == {"name": "some_other_dataset",
                                                          "provenance_named": None}


def test_a_subproblem_the_sandbox_could_not_run_is_not_read_as_a_wrong_answer(tmp_path):
    out = tmp_path / "run"
    values = {"main_problem": 0.0, "1.1": 1.0, "1.2": 0.0, "1.3": 0.0}
    metadata = {"1.1": _ran("1.1"), "1.2": _failed("1.2"), "1.3": _could_not_run("1.3")}
    _run_record(out, [_row(0, values, metadata)])
    entries = capability.execution_items(out, BENCHMARK)
    assert entries["0"]["subproblems"]["1.1"]["status"] == "executed"
    assert entries["0"]["subproblems"]["1.2"]["status"] == "test_failed"
    assert entries["0"]["subproblems"]["1.3"]["status"] == "not_executed"
    # The problem as a whole cannot be read: one of its steps never ran, so the harness's own 0 for it is not
    # read as the model answering wrong.
    assert entries["0"]["usable"] is False and entries["0"]["correct"] is None
    # The problem level has nothing to read this run, and the step level keeps the two steps the sandbox ran.
    assert capability.per_item_scores(out, BENCHMARK, *capability.HARNESS_FIELDS[BENCHMARK]) == {}
    assert capability.subproblem_scores(out, BENCHMARK) == {"0:1.1": True, "0:1.2": False}
    assert capability.unusable_names(entries) == {"0:1.3": "not_executed"}


def test_the_paired_delta_is_read_on_the_subproblems_both_arms_executed(tmp_path):
    base = tmp_path / "base"
    edited = tmp_path / "edited"
    base_report = {"schema_version": 2, "metrics": [{"name": "main_problem_pass_rate", "num": 2, "score": 0.5},
                                                     {"name": "subproblem_pass_rate", "num": 4, "score": 0.75}]}
    edited_report = {"schema_version": 2, "metrics": [{"name": "main_problem_pass_rate", "num": 2, "score": 0.0},
                                                       {"name": "subproblem_pass_rate", "num": 3, "score": 0.333333}]}
    _run_record(base, [_row(0, {"main_problem": 1.0, "1.1": 1.0, "1.2": 1.0},
                            {"1.1": _ran("1.1"), "1.2": _ran("1.2")})],
                # each side's config snapshot, as evalscope writes it: a side with none is not read as all of it
                # (issue #838)
                snapshot={"seed": 0})
    _run_record(edited, [_row(0, {"main_problem": 0.0, "1.1": 0.0, "1.2": 0.0, "1.3": 0.0},
                              {"1.1": {"executed_code": "def f():\n    return 2",
                                       "execution_result": {"status": "error"}},
                               "1.2": _ran("1.2"),
                               "1.3": _could_not_run("1.2")})], snapshot={"seed": 0})
    out = capability.compare({"tasks": [BENCHMARK], "scores": {BENCHMARK: base_report}},
                             {"tasks": [BENCHMARK], "scores": {BENCHMARK: edited_report}},
                             base_dir=base, edited_dir=edited, seed=0, n_resamples=200)
    entry = out["deltas"][BENCHMARK]
    # The interval is read on the level the metric the record prints is read on. The step level is kept as its own
    # reading, on the steps both arms executed, so a step-level interval is not put under a problem-level delta
    # (issue #90, issue #12).
    assert entry["paired_level"] == "problem" and entry["paired_by"] == "sample_id"
    assert "n_pairs" not in entry
    assert entry["subproblem_pairs"]["n_pairs"] == 2
    assert entry["subproblem_pairs"]["paired_delta_pp"] == -100.0
    assert entry["execution_unusable"]["after"] == {"0:1.3": "not_executed"}
    assert entry["metrics"]["before"]["subproblem_pass_rate"]["num"] == 4
    assert entry["metrics"]["after"]["subproblem_pass_rate"]["num"] == 3
    # The two metrics are not the same denominator, so the record says which one printed which number.
    assert entry["before"] == 0.5 and entry["after"] == 0.0


def test_the_sandbox_is_part_of_the_identity_a_noise_record_is_checked_against(tmp_path):
    out = tmp_path / "run"
    _run_record(out, [], snapshot={"model_id": "edited", "eval_type": "openai_api", "seed": 0,
                                   "eval_batch_size": 4,
                                   "generation_config": {"max_tokens": 1024, "temperature": 0},
                                   "sandbox": {"enabled": True, "engine": "docker",
                                               "image": "scicode-benchmark:latest"}})
    identity = capability.run_identity(out)
    assert identity["sandbox"] == {"engine": "docker", "image": "scicode-benchmark:latest"}
    assert identity["generation_budget"] == 1024

    record = {"rows": [{"scope": BENCHMARK, "status": "measured", "n": 1, "noise_floor_pp": 0.0,
                        "conditions": {"model": "edited", "model_backend": "openai_api", "tasks": [BENCHMARK],
                                       "seed": 0, "generation_budget": 1024, "generation_batch_size": 4,
                                       "greedy": True, "decoding": {"temperature": 0},
                                       "sandbox": {"engine": "docker", "image": "scicode-benchmark:latest"}},
                        "pairing": {"paired_by": "sample_id", "items": 1, "names": ["0"],
                                    "measured": "execution", "generations_matched": True}}]}
    path = tmp_path / "repeat.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    # The run hands the lookup the conditions it read the items under: the identity comes from the snapshot, and
    # the task set is what the run names on its own (issue #68, PR #80 review round 4).
    run = dict(identity, tasks=[BENCHMARK], names=["0"])
    row = null_repeat_record(path, BENCHMARK, run, match_sample=True)
    assert row["status"] == "measured" and row["pairing"]["measured"] == "execution"

    # A repeat measured in another image is not this run's noise, since the tests ran in a different place.
    other = json.loads(json.dumps(record))
    other["rows"][0]["conditions"]["sandbox"] = {"engine": "docker", "image": "python:3.11"}
    path.write_text(json.dumps(other), encoding="utf-8")
    refused = null_repeat_record(path, BENCHMARK, run, match_sample=True)
    assert refused["status"] == "unmeasured" and "sandbox" in refused["reason"]


def test_the_repeat_reads_the_execution_side_only_when_the_code_path_was_the_same(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _run_record(first, [_row(0, {"main_problem": 1.0, "1.1": 1.0}, {"1.1": _ran("1.1", "def f():\n    return 1")})])
    _run_record(second, [_row(0, {"main_problem": 0.0, "1.1": 0.0},
                              {"1.1": _failed("1.1", "def f():\n    return 1")})])
    pair = capability.item_pairing(BENCHMARK, first, second)
    # The same code answered differently, so the record reads the difference as the execution side's noise.
    assert pair["measured"] == "execution" and pair["generations_matched"] is True

    moved = tmp_path / "moved"
    _run_record(moved, [_row(0, {"main_problem": 0.0, "1.1": 0.0},
                             {"1.1": _failed("1.1", "def f():\n    return 9")})])
    pair = capability.item_pairing(BENCHMARK, first, moved)
    assert pair["measured"] == "generation" and pair["generations_matched"] is False
    assert capability.HARNESS_ITEM_KEY[BENCHMARK] == "sample_id"


def test_a_step_that_names_no_code_does_not_match_another_unknown_path(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    # Neither row names the code that ran, so the two unknowns cannot be called the same code path and the repeat
    # is not the execution side's noise (issue #90, issue #68 PR #80 review round 5).
    _run_record(first, [_row(0, {"main_problem": 1.0, "1.1": 1.0},
                             {"1.1": {"execution_result": {"status": "success"}}})])
    _run_record(second, [_row(0, {"main_problem": 0.0, "1.1": 0.0},
                              {"1.1": {"execution_result": {"status": "error"}}})])
    pair = capability.item_pairing(BENCHMARK, first, second)
    assert pair["measured"] == "generation" and pair["generations_matched"] is False


def test_the_step_pairs_are_reported_when_only_one_side_has_a_readable_problem(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")

    def arm(name, values, metadata):
        d = tmp_path / name
        _run_record(d, [_row(0, values, metadata)],
                    snapshot={"model_id": "edited", "eval_type": "openai_api", "seed": 0,
                              "generation_config": {"max_tokens": 1024, "temperature": 0}})
        return str(d)

    # The base's step 1.2 never reached its tests, so its problem cannot be read as solved or unsolved. The arm
    # read both steps, and the two sides still share the step that ran on both (issue #90, issue #12).
    base = arm("base", {"main_problem": 0.0, "1.1": 1.0, "1.2": 0.0},
               {"1.1": _ran("1.1"), "1.2": _could_not_run("1.2")})
    edited = arm("edited", {"main_problem": 1.0, "1.1": 1.0, "1.2": 1.0},
                 {"1.1": _ran("1.1"), "1.2": _ran("1.2")})
    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={edited}",
                "--tasks", BENCHMARK, "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cells = {row["arm"]: row[BENCHMARK] for row in out["rows"] if BENCHMARK in row}
    assert "error" in cells["base"] and cells["base"]["execution_unusable"] == {"0:1.2": "not_executed"}
    # The problem level has no pair for the arm, so the error names the base as unreadable rather than as having
    # written no log, and the step level is still read (issue #90).
    assert "no readable item" in cells["ours"]["error"]
    assert cells["ours"]["subproblem_pairs"]["n_pairs"] == 1


def test_the_base_row_is_not_paired_against_itself(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")

    def arm(name, rows):
        d = tmp_path / name
        _run_record(d, rows, snapshot={"model_id": "edited", "eval_type": "openai_api", "seed": 0,
                                       "generation_config": {"max_tokens": 1024, "temperature": 0}})
        return str(d)

    # The base's step 1.2 never ran, so its problem cannot be read as solved or unsolved, while the step that did
    # run is shared with the arm. The arm is read against the base; the base is not read against itself
    # (issue #90, issue #12).
    base = arm("base", [_row(0, {"main_problem": 0.0, "1.1": 0.0, "1.2": 0.0},
                             {"1.1": _failed("1.1"), "1.2": _could_not_run("1.2")})])
    edited = arm("edited", [_row(0, {"main_problem": 1.0, "1.1": 1.0, "1.2": 1.0},
                                 {"1.1": _ran("1.1"), "1.2": _ran("1.2")})])
    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={edited}",
                "--tasks", BENCHMARK, "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cells = {row["arm"]: row[BENCHMARK] for row in out["rows"] if BENCHMARK in row}
    assert "subproblem_pairs" not in cells["base"]
    assert cells["base"]["execution_unusable"] == {"0:1.2": "not_executed"}
    # The arm has a readable problem, but the base has none to pair against, so the row keeps that reason.
    assert "the base was not readable for task scicode" in cells["ours"]["error"]
    assert cells["ours"]["subproblem_pairs"]["n_pairs"] == 1


def test_a_missing_base_log_is_kept_apart_from_an_unreadable_one(tmp_path):
    import importlib

    pc = importlib.import_module("paired_compare")

    base = tmp_path / "base"
    (base / "20261201_120000" / "reviews" / "edited").mkdir(parents=True)
    edited = tmp_path / "edited"
    _run_record(edited, [_row(0, {"main_problem": 1.0, "1.1": 1.0}, {"1.1": _ran("1.1")})],
                snapshot={"model_id": "edited", "eval_type": "openai_api", "seed": 0,
                          "generation_config": {"max_tokens": 1024, "temperature": 0}})

    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", str(base), "--arm", f"ours={edited}",
                "--tasks", BENCHMARK, "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cells = {row["arm"]: row[BENCHMARK] for row in out["rows"] if BENCHMARK in row}
    # The base wrote no per-item file, which is a missing input, not data that could not be read
    # (issue #90, issue #68 PR #80 review round 16).
    assert "wrote no per-item log for task scicode" in cells["base"]["error"]
    assert "wrote no per-item log for task scicode" in cells["ours"]["error"]
    assert cells["ours"]["subproblem_pairs"]["n_pairs"] == 0


def test_the_run_prints_what_each_submitted_benchmark_read(tmp_path, monkeypatch, capsys):
    root = _config_root(tmp_path, {"code_generation": {"enabled": True, "sandbox": "docker"},
                                   "long_context": {"enabled": True, "judge_model": "judge-a",
                                                    "max_context": 131072}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--tasks", "aa_lcr,scicode", "--config-root", str(root)])
    assert code == 0
    printed = capsys.readouterr().out
    # The print reads the record per benchmark, so an execution count and a context check are not lost when the
    # run submitted two benchmarks (issue #90, issue #92).
    assert "subproblems (scicode): 0 named, 0 executed, 0 could not be run" in printed
    assert "context (aa_lcr): cannot check; the run wrote no per-item rows" in printed
    assert "sandbox (scicode): docker, image named by the harness scicode-benchmark:latest" in printed


def test_the_command_line_cannot_ask_for_an_unknown_runner():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["agentic", "--model", "m", "--run-dir", "r", "--runner", "swe_bench"])
    assert parser.parse_args(["agentic", "--model", "m", "--run-dir", "r", "--runner", "evalscope"]).sandbox is None


def test_data_readme_records_the_scicode_provenance():
    readme = (PROJECT_ROOT / "data" / "README.md").read_text(encoding="utf-8")
    section = readme.split("### SciCode")[1].split("\n### ")[0]
    for phrase in ("SciCode1/SciCode", "apache-2.0", "65", "291", "evalscope", "v1.2",
                   "scicode-benchmark:latest", "2026-12-01"):
        assert phrase in section
    # The two metrics have different denominators, so the record keeps them apart.
    assert "main_problem_pass_rate" in section and "subproblem_pass_rate" in section


@pytest.mark.parametrize("ran_one", [False, True])
def test_a_run_whose_sandbox_ran_no_subproblem_records_nothing(tmp_path, monkeypatch, ran_one):
    """The run ws2-arc made when the sandbox image could not be built: every subproblem named, none run (issue #668).
    One run step is enough for the run to stand, with the others named as not run."""
    values = {"main_problem": 0.0, "1.1": 0.0, "1.2": 0.0}
    metadata = {"1.1": _ran("1.1") if ran_one else _could_not_run(), "1.2": _could_not_run()}

    def fake_run(cmd, **kwargs):
        _run_record(Path(cmd[cmd.index("--work-dir") + 1]), [_row(0, values, metadata)])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    call = lambda: capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", tmp_path / "out",
                                          model_name="m", tasks=[BENCHMARK],
                                          sandbox={"enabled": True, "engine": "docker"})
    if ran_one:
        assert call()["checks"][BENCHMARK]["executed"] == 1
    else:
        with pytest.raises(RuntimeError, match="ran none of the 2 subproblems"):
            call()
