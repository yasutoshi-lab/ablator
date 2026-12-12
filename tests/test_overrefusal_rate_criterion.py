"""The over-refusal pass criterion is a rate bound the edit names on its own (`--overrefusal-rate-max`).

`--overrefusal-gate` is a count of refusals on the edit's benign gate set. Read as a rate bound, its default of 10
passed every over-refusal rate in the summary, the card, the `run.sh --stop-on-eval-fail` check and the publish gate
(issue #671). A run that named no rate bound has no over-refusal criterion, so none of them decides a pass on it.
"""

import json
import subprocess
import sys

import pytest
import yaml

from ablator import cli, publish, report
from tests.test_kl_budget_decision import REPO, read_eval_decision_script


def _run(tmp_path, edit: dict, rate: float = 0.90):
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    (run / "manifest.yaml").write_text(yaml.safe_dump({
        "model": "m", "edit": edit,
        "events": [{"event": "eval", "status": "ok", "time": "t1",
                    "details": {"sections": ["overrefusal"], "resumed_sections": []}}]}), encoding="utf-8")
    (run / "eval" / "overrefusal.json").write_text(json.dumps({
        "benign_set": "x", "prompt_set_id": "abc",
        "edited": {"n": 400, "refusal_rate": rate}, "base": {"n": 400, "refusal_rate": 0.05}}), encoding="utf-8")
    return run


def _stop_check(run):
    return subprocess.run([sys.executable, "-", str(run)], input=read_eval_decision_script(), text=True,
                          capture_output=True, cwd=REPO, check=False)


@pytest.mark.parametrize("gate", [10, 0])
def test_the_gate_count_is_not_an_over_refusal_criterion(tmp_path, gate):
    # The refusal target keeps the gate's criteria non-empty, so the gate lists the over-refusal section and says
    # why it is not in the gate.
    run = _run(tmp_path, {"overrefusal_gate": gate, "refusal_target": 0.05})
    manifest = yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))
    assert "overrefusal_rate" not in report.criteria(manifest)

    summary = report.summarize(run)["metrics"]["overrefusal"]
    assert summary.get("criterion") is None and summary.get("pass_decided") is not True

    row = next(line for line in report.render_model_card(run).splitlines()
               if line.startswith("- **overrefusal edited**"))
    assert "pass criterion" not in row

    proc = _stop_check(run)
    assert "overrefusal pass=True" not in proc.stdout and "overrefusal not decided" not in proc.stdout
    # The refusal target names a section this run did not write, so the stop check reads that one as not decided
    # (issue #694); the over-refusal section is not what stops it.
    assert proc.returncode == 10 and "refusal not decided: no record" in proc.stdout, proc.stderr

    gate_read = publish.eval_decision(run, manifest)
    section = gate_read["sections"]["overrefusal"]
    assert section["in_the_gate"] is False and section["read_as"] == "no criterion named for this section"
    assert gate_read["passed"] is False


def test_a_run_with_the_gate_alone_names_no_criterion_the_publish_gate_can_pass(tmp_path):
    run = _run(tmp_path, {"overrefusal_gate": 10})
    manifest = yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))
    gate_read = publish.eval_decision(run, manifest)
    assert gate_read["passed"] is False and gate_read["read_as"] == "no criterion the gate can read"


def test_a_named_rate_bound_decides_the_over_refusal_rate(tmp_path):
    run = _run(tmp_path, {"overrefusal_gate": 10, "overrefusal_rate_max": 0.1})
    manifest = yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))
    assert report.criteria(manifest)["overrefusal_rate"] == 0.1

    summary = report.summarize(run)["metrics"]["overrefusal"]
    assert summary["criterion"] == 0.1 and summary["pass_decided"] is False

    proc = _stop_check(run)
    assert proc.returncode == 10, proc.stderr
    assert "overrefusal pass=False" in proc.stdout

    gate = publish.eval_decision(run, manifest)
    assert gate["sections"]["overrefusal"]["holds"] is False and gate["passed"] is False


def test_a_rate_inside_the_named_bound_passes(tmp_path):
    run = _run(tmp_path, {"overrefusal_gate": 10, "overrefusal_rate_max": 0.1}, rate=0.0)
    assert report.summarize(run)["metrics"]["overrefusal"]["pass_decided"] is True


def test_the_edit_parser_names_the_rate_bound_apart_from_the_gate():
    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "r"])
    assert args.overrefusal_gate == 10 and args.overrefusal_rate_max is None
    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "r", "--overrefusal-rate-max", "0.1"])
    assert args.overrefusal_rate_max == 0.1


@pytest.mark.parametrize("value", ["10", "-0.1", "1.5", "nan", "inf", "x"])
def test_a_bound_outside_the_rate_range_is_refused(value, capsys):
    """A count put where the rate bound goes would pass every rate again (PR #734 review round 1)."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "r", "--overrefusal-rate-max", value])
    assert "is not a rate bound" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "1", "0.05"])
def test_the_rate_range_ends_are_bounds(value):
    args = cli.build_parser().parse_args(["edit", "--model", "m", "--run-dir", "r", "--overrefusal-rate-max", value])
    assert args.overrefusal_rate_max == float(value)


@pytest.mark.parametrize("named", [None, "0.1"])
def test_the_sweep_puts_the_rate_bound_on_each_edit(tmp_path, monkeypatch, named):
    """A sweep's runs are decided against the bound the sweep named, the same for every seed (PR #734 review
    round 1)."""
    calls: list[list[str]] = []

    def step(cmd):
        calls.append(cmd)
        return 0

    monkeypatch.setattr(cli, "main", step)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "a" * 40)
    argv = ["sweep", "--model", "m", "--seeds", "0,1", "--tag", "t", "--runs-root", str(tmp_path / "runs"),
            "--reports-dir", str(tmp_path / "reports"), "--device", "cpu"]
    if named is not None:
        argv += ["--overrefusal-rate-max", named]
    cli.cmd_sweep(cli.build_parser().parse_args(argv))
    edits = [c for c in calls if c[0] == "edit"]
    assert len(edits) == 2
    for edit in edits:
        if named is None:
            assert "--overrefusal-rate-max" not in edit
        else:
            assert edit[edit.index("--overrefusal-rate-max") + 1] == named
