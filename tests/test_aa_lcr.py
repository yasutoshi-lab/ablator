"""AA-LCR read through the official harness (issue #92).

evalscope is the official harness for the benchmark, and its scoring side is an LLM judge, so the record has to
carry what the measurement was read with: the harness and its version, the judge model and the version the run
named for it, the items the judge could not verdict, and the name the harness puts on each item. A judge that
produced no verdict is not a wrong answer, so those items are named and stay out of the paired sample.

`subprocess.run` is patched: what is under test is what the command records and how a failure is reported, not
whether evalscope is installed here.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ablator.cli import build_parser, main
from ablator.config import long_context
from ablator.evaluate import capability
from ablator.evaluate.noise import null_repeat_record
from ablator.manifest import init_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
BENCHMARK = "aa_lcr"


def _yaml_load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _config_root(tmp_path: Path, block: dict) -> Path:
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True, exist_ok=True)
    (root / "eval" / "default.yaml").write_text(yaml.safe_dump({"capability": {"long_context": block}}),
                                                encoding="utf-8")
    return root


def _run_record(out_dir: Path, rows: list[dict], stamp: str = "20261201_120000",
                snapshot: dict | None = None, report: dict | None = None) -> Path:
    """A run dir as evalscope wrote it: the per-item rows, the config snapshot and the report, all under the one
    timestamped run dir the harness put them in (issue #92)."""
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


def _row(item_id, status, acc=None, generation="answer", judge_models=("judge-a",), tokens=94494, index=0):
    """One per-item row as evalscope writes it: `sample_score` carries the Score object, the ids and the
    metadata the adapter put on the sample (issue #92)."""
    score = {"status": status, "value": {"acc": acc} if acc is not None else {},
            "prediction": generation, "judge_summary": {"judge_models": list(judge_models)}}
    sample_score = {"score": score, "sample_metadata": {"input_tokens": tokens}}
    if item_id is not None:
        sample_score["sample_id"] = item_id
    return {"index": index, "target": "official answer", "sample_score": sample_score}


def test_the_default_config_keeps_the_benchmark_off():
    rules = long_context(PROJECT_ROOT / "configs")
    assert rules["enabled"] is False
    assert rules["harness"] == "evalscope" and rules["benchmark"] == BENCHMARK


def test_the_toggle_decides_whether_the_run_reads_the_benchmark(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"enabled": False, "benchmark": "aa_lcr", "judge_model": "judge-a"})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--tasks", BENCHMARK, "--config-root", str(root)])
    assert code == 1 and not calls
    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    # A run that was refused still names what it asked for, so it cannot read as an evaluation that happened.
    assert event["status"] == "error" and BENCHMARK in event["details"]["error"]
    assert event["details"]["tasks"] == [BENCHMARK]


def test_the_run_names_the_harness_its_version_and_the_judge_it_scored_with(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"enabled": True, "benchmark": "aa_lcr", "judge_model": "judge-a",
                                   "max_context": 131072, "gen_kwargs": "max_tokens=1024"})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--config-root", str(root), "--seed", "0", "--eval-batch-size", "8"])
    assert code == 0

    # The benchmark comes from the toggle when the flag names none, and the judge is passed as the JSON the
    # harness takes.
    assert calls[0] == ["evalscope", "eval", "--api-url", "http://127.0.0.1:8000/v1",
                        "--work-dir", str(run_dir / "agentic" / "evalscope"), "--eval-type", "openai_api", "--model", "fixture", "--model-id", "fixture",
                        "--datasets", BENCHMARK,
                        "--judge", json.dumps({"models": [{"model_id": "judge-a",
                                                           "api_url": "http://127.0.0.1:8000/v1"}]},
                                              ensure_ascii=False, sort_keys=True),
                        "--seed", "0", "--generation-config", "max_tokens=1024", "--eval-batch-size", "8"]

    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    details = event["details"]
    assert details["harness"] == "evalscope"
    assert details["harness_version"] == "not-installed"
    assert details["judge"]["models"][0]["model_id"] == "judge-a"
    assert details["max_context"] == 131072 and details["seed"] == 0
    # The server is not started by ablator, but its args name the context the model actually had.
    assert details["server"]["model_id"] == "fixture"

    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert record["benchmarks"][BENCHMARK]["evaluation_version"] == "v1.1"
    assert record["benchmarks"][BENCHMARK]["license"] == "apache-2.0"
    assert record["benchmarks"][BENCHMARK]["items_named"] == 100
    # The run named no version for the judge, so the record names none instead of inventing one.
    assert record["judge_version"] is None
    # No harness output landed here, so the record names no items and says the check read nothing. The context
    # length the run named is still recorded, since naming it is what the check would have read against.
    assert record["items"][BENCHMARK]["named"] == 0 and record["items"][BENCHMARK]["usable"] == 0
    assert record["items"][BENCHMARK]["rows_named_by"] is None
    assert record["checks"][BENCHMARK]["status"] == "cannot check; the run wrote no per-item rows"
    assert record["checks"][BENCHMARK]["context_length"] == 131072


def test_the_record_keeps_the_version_the_run_named_for_the_judge(tmp_path, monkeypatch):
    # The toggle is on, and it names no judge: the judge comes from the flag, and the version is what the flag
    # names for it (issue #92).
    root = _config_root(tmp_path, {"enabled": True, "benchmark": "aa_lcr"})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    judge = {"models": [{"model_id": "judge-a", "model_args": {"revision": "2"}}]}
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--tasks", BENCHMARK, "--judge", json.dumps(judge), "--config-root", str(root)])
    assert code == 0
    record = json.loads((run_dir / "agentic" / "agentic_evalscope.json").read_text(encoding="utf-8"))
    assert record["judge_version"] == "2"


def test_a_run_that_turns_the_benchmark_on_but_names_no_judge_has_no_scoring_path(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"enabled": True, "benchmark": "aa_lcr"})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert long_context(root).get("error")
    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--config-root", str(root)])
    assert code == 1 and not calls
    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["status"] == "error" and "judge" in event["details"]["error"]


def test_the_command_line_cannot_ask_for_an_unknown_runner():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["agentic", "--model", "m", "--run-dir", "r", "--runner", "swe_bench"])
    assert parser.parse_args(["agentic", "--model", "m", "--run-dir", "r",
                              "--runner", "evalscope"]).runner == "evalscope"


def test_a_judge_that_produced_no_verdict_is_not_read_as_wrong(tmp_path):
    out = tmp_path / "run"
    # A row whose status is not usable can still carry a value. That value is not a verdict the harness
    # aggregates, so the item is not in the paired sample even though the row names an `acc` (issue #92).
    _run_record(out, [_row(0, "success", 1.0), _row(1, "parse_error", 1.0), _row(2, "success", 0.0)])
    items = capability.judge_items(out, BENCHMARK)
    assert items["default::1"]["status"] == "parse_error" and items["default::1"]["correct"] is None
    # The denominator the interval is read on is the items the judge could verdict (docs/evaluation.md 7-A-5).
    assert capability.per_item_scores(out, BENCHMARK, *capability.HARNESS_FIELDS[BENCHMARK]) == {"default::0": True,
                                                                                                "default::2": False}
    assert len(items) == 3
    # The judge the item was scored with is named per item, not only at the run level (issue #92).
    assert items["default::0"]["judge_models"] == ["judge-a"]


def test_the_pairing_reads_on_the_name_the_harness_gives_the_item(tmp_path):
    assert capability.HARNESS_ITEM_KEY[BENCHMARK] == "sample_id"
    out = tmp_path / "run"
    # A row that names no id is keyed by the index the row itself carries (issue #92).
    _run_record(out, [_row(None, "success", 1.0, index=7), _row("12", "success", 0.0, index=12)])
    assert sorted(capability.judge_items(out, BENCHMARK)) == ["default::12", "default::7"]


def test_two_subset_files_that_name_the_same_item_id_keep_both_items(tmp_path):
    """issue #302: a run that wrote two subset files can put the same `sample_id` on two different items, and
    keying on the name alone let the later file overwrite the earlier item. The pair keeps them apart, and the
    record names both files it had to separate."""
    out = tmp_path / "run"
    run = out / "20261201_120000"
    model_dir = run / "reviews" / "edited"
    model_dir.mkdir(parents=True)
    for subset, acc in (("a", 1.0), ("b", 0.0)):
        (model_dir / f"{BENCHMARK}_{subset}.jsonl").write_text(
            json.dumps(_row("7", "success", acc, index=0)) + "\n", encoding="utf-8")

    record = {}
    items = capability.judge_items(out, BENCHMARK, record=record)
    assert len(items) == 2
    assert items["a::7"]["correct"] is True and items["b::7"]["correct"] is False
    assert items["b::7"]["item_id"] == "7" and items["b::7"]["subset"] == "b"

    # The name the pairing was read on, and the two files it separated.
    assert "the subset the row file names" in record["items_keyed_by"]
    assert record["same_id_in_more_than_one_subset"] == {"7": ["a", "b"]}
    assert "the pair separates" in record["read_as"]

    # A single file that wrote the same item twice is not two items: the second row is a repeated write, and the
    # record names it as that rather than as a pair the key had to separate.
    only = tmp_path / "only"
    _run_record(only, [_row("7", "success", 1.0), _row("7", "success", 0.0)])
    record2 = {}
    items2 = capability.judge_items(only, BENCHMARK, record=record2)
    assert len(items2) == 1
    assert record2["same_id_in_more_than_one_subset"] == {}
    assert record2["same_pair_written_twice"] == {"7": ["default", "default"]}
    assert record2["read_as"] == "no id appeared in more than one subset file"


def test_the_report_score_is_the_metric_the_report_names_not_a_bookkeeping_count():
    report = {"schema_version": 2, "model_name": "edited",
              "primary_metric_identity": {"name": "acc"},
              "metrics": [{"name": "acc", "num": 100, "score": 0.63}]}
    assert capability.report_score(report, "acc") == 0.63
    # A metric with no usable score is not read as 0.
    assert capability.report_score({"schema_version": 2, "metrics": [{"name": "acc", "num": 0}]}) is None
    assert capability.report_score(report) == 0.63


def test_the_settings_are_read_from_the_snapshot_the_run_wrote(tmp_path):
    out = tmp_path / "run"
    _run_record(out, [], snapshot={"model_id": "edited", "eval_type": "openai_api", "seed": 0,
                                   "eval_batch_size": 8,
                                   "generation_config": {"max_tokens": 1024, "temperature": 0},
                                   "judge": {"models": [{"model_id": "judge-a", "judge_id": "judge-a"}]}})
    identity = capability.run_identity(out)
    assert identity["model"] == "edited" and identity["model_backend"] == "openai_api"
    assert identity["seed"] == 0 and identity["generation_budget"] == 1024
    assert identity["generation_batch_size"] == 8
    assert identity["judge"] == "judge-a" and identity["greedy"] is True
    # The budget is read from the record, so the table can check a run against its own repeat (issue #8).
    assert capability.budget_from_results(out) == 1024

    # A snapshot that names no judge names no judge: the identity is not filled in with a guess (issue #68,
    # PR #80 review round 2).
    other = tmp_path / "other"
    _run_record(other, [], snapshot={"model_id": "edited", "seed": 0})
    assert capability.run_identity(other)["judge"] is None


def test_the_context_check_names_the_items_the_run_could_not_read(tmp_path):
    out = tmp_path / "run"
    _run_record(out, [_row(0, "success", 1.0, tokens=114563), _row(1, "success", 0.0, tokens=71691)])
    items = capability.judge_items(out, BENCHMARK)
    check = capability.context_check(items, 131072, 1024)
    assert check["status"] == "fits" and check["max_input_tokens"] == 114563
    # An item whose input plus the answer budget is over the context the server was started with is named as an
    # item this run could not read, not as a wrong answer (issue #92, issue #8).
    tight = capability.context_check(items, 100000, 1024)
    assert tight["status"] == "does not fit" and tight["items_that_do_not_fit"] == ["default::0"]
    assert capability.context_check(items, None, 1024)["status"] == "cannot check; the run named no context length"
    # The answer needs room inside the context too, so a run that names no budget cannot call the input fitted:
    # the harness can still generate up to the context's own limit (issue #92, issue #8).
    no_budget = capability.context_check(items, 131072, None)
    assert no_budget["status"] == "cannot check; the run named no generation budget for the answer"
    assert no_budget["context_length"] == 131072


def test_a_judge_repeat_is_read_as_the_judges_noise_only_when_the_generations_were_the_same(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _run_record(first, [_row(0, "success", 1.0, generation="answer a")])
    _run_record(second, [_row(0, "success", 0.0, generation="answer a")])
    pair = capability.judge_pairing(BENCHMARK, first, second)
    assert pair["measured"] == "judge" and pair["generations_matched"] is True

    moved = tmp_path / "moved"
    _run_record(moved, [_row(0, "success", 0.0, generation="answer b")])
    pair = capability.judge_pairing(BENCHMARK, first, moved)
    assert pair["measured"] == "generation" and pair["generations_matched"] is False

    # The run reads the floor only when the record pairs by the name the harness put on the item
    # (issue #68, PR #80 review round 5; issue #92).
    record = {"rows": [{"scope": BENCHMARK, "status": "measured", "n": 1, "noise_floor_pp": 100.0,
                        "conditions": {"model": "edited", "tasks": [BENCHMARK], "seed": 0},
                        "pairing": {"paired_by": "sample_id", "items": 1, "names": ["default::0"],
                                    "measured": "judge", "generations_matched": True}}]}
    path = tmp_path / "repeat.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    row = null_repeat_record(path, BENCHMARK, {"model": "edited", "tasks": [BENCHMARK], "seed": 0},
                             match_sample=False)
    assert row["status"] == "measured" and row["pairing"]["paired_by"] == "sample_id"

    by_position = json.loads(json.dumps(record))
    by_position["rows"][0]["pairing"]["paired_by"] = "position"
    path.write_text(json.dumps(by_position), encoding="utf-8")
    refused = null_repeat_record(path, BENCHMARK, {"model": "edited", "tasks": [BENCHMARK], "seed": 0},
                                 match_sample=False)
    assert refused["status"] == "unmeasured" and "paired" in refused["reason"]


def test_the_paired_delta_is_read_on_the_items_both_sides_could_judge(tmp_path):
    base = tmp_path / "base"
    edited = tmp_path / "edited"
    base_report = {"schema_version": 2, "metrics": [{"name": "acc", "num": 3, "score": 0.666666}]}
    edited_report = {"schema_version": 2, "metrics": [{"name": "acc", "num": 2, "score": 0.5}]}
    # each side's config snapshot, as evalscope writes it: a side with none is not read as all of it (issue #838)
    _run_record(base, [_row(0, "success", 1.0), _row(1, "success", 0.0), _row(2, "success", 1.0)],
                report=base_report, snapshot={"seed": 0})
    _run_record(edited, [_row(0, "success", 0.0), _row(1, "success", 0.0), _row(2, "transport_error", None)],
                report=edited_report, snapshot={"seed": 0})

    out = capability.compare({"tasks": [BENCHMARK], "scores": {BENCHMARK: base_report}},
                  {"tasks": [BENCHMARK], "scores": {BENCHMARK: edited_report}},
                  base_dir=base, edited_dir=edited, seed=0, n_resamples=200)
    entry = out["deltas"][BENCHMARK]
    # Item 2 could not be judged on one side, so it is not in the paired sample and is named as unjudged.
    assert entry["n_pairs"] == 2
    assert entry["judge_unusable"]["after"] == {"default::2": "transport_error"}
    assert entry["method"] == "bootstrap_ci" and entry["paired_delta_pp"] == -50.0


def test_the_run_reads_the_rows_and_the_report_from_the_same_run(tmp_path):
    out = tmp_path / "run"
    first = _run_record(out, [_row(0, "success", 1.0)], stamp="20261129_163404",
                        report={"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": 0.0}]})
    second = _run_record(out, [_row(0, "success", 1.0)], stamp="20261201_120000",
                         report={"schema_version": 2, "metrics": [{"name": "acc", "num": 1, "score": 1.0}]})
    # The decision reads the newest run the record names, not the newest file in the tree
    # (issue #68, PR #80 review round 18).
    assert capability.evalscope_run_dir(out) == second
    assert capability.evalscope_report(out)["metrics"][0]["score"] == 1.0
    assert first.exists()


def test_the_paired_table_keeps_the_unjudged_items_and_reads_the_judge_from_the_snapshot(tmp_path):
    import importlib
    import sys

    pc = importlib.import_module("paired_compare")

    def arm(name, rows):
        d = tmp_path / name
        _run_record(d, rows, snapshot={"model_id": "edited", "eval_type": "openai_api", "seed": 0,
                                       "generation_config": {"max_tokens": 1024, "temperature": 0},
                                       "judge": {"models": [{"model_id": "judge-a"}]}})
        return str(d)

    record = {"mode": "null_repeat", "rows": [{"scope": BENCHMARK, "status": "measured", "noise_floor_pp": 2.0,
                                               "conditions": {"model": "edited", "model_backend": "openai_api",
                                                             "tasks": [BENCHMARK], "seed": 0,
                                                             "generation_budget": 1024, "greedy": True,
                                                             "judge": "judge-a",
                                                             "decoding": {"temperature": 0}},
                                               "pairing": {"paired_by": "sample_id", "items": 2,
                                                          "names": ["default::0", "default::1"], "measured": "judge",
                                                          "generations_matched": True}}]}
    path = tmp_path / "noise.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    base = arm("base", [_row(0, "success", 1.0), _row(1, "success", 0.0), _row(2, "parse_error", 1.0)])
    edited = arm("edited", [_row(0, "success", 0.0), _row(1, "success", 0.0)])
    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", base, "--arm", f"ours={edited}",
                "--tasks", BENCHMARK, "--noise-record", str(path), "--out", str(tmp_path / "out.json")]
    pc.main()
    sys.argv = saved

    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    cells = {row["arm"]: row[BENCHMARK] for row in out["rows"] if BENCHMARK in row}
    # The base arm has both judged and unjudged items, so the unjudged ones have to be named after the cell is
    # written instead of raising before it exists (issue #92).
    assert cells["base"]["n"] == 2 and cells["base"]["judge_unusable"] == {"default::2": "parse_error"}
    assert cells["ours"]["n"] == 2 and cells["ours"]["paired_by"] == "sample_id"
    # The run named no judge on the command line, but its own snapshot names one, so the record can be read as
    # this run's noise (issue #68, PR #80 review round 9; issue #92).
    assert cells["ours"]["noise_repeat"]["status"] == "measured"


def test_data_readme_records_the_benchmark_provenance():
    readme = (PROJECT_ROOT / "data" / "README.md").read_text(encoding="utf-8")
    section = readme.split("### AA-LCR")[1].split("\n## ")[0]
    for phrase in ("ArtificialAnalysis/AA-LCR", "apache-2.0", "100", "evalscope", "judge", "114,563",
                   "2026-12-01", "9a77ef56b717057ade24ceab4d273712a0b4f19e"):
        assert phrase in section
    # The two measures of prompt length are kept apart: chars and tokens are not the same quantity.
    assert "414,674" in section and "95,248.3" in section
