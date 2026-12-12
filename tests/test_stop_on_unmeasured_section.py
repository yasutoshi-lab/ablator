"""`run.sh --stop-on-eval-fail` reads a section the run's criteria name as not passed when the eval did not write it
or wrote it as unmeasured (issue #694). Run on the CPU: the decision script is run on a run dir the test writes."""

from __future__ import annotations

import json
import subprocess
import sys

from ablator import manifest as manifest_mod
from tests.test_kl_budget_decision import REPO, read_eval_decision_script


def _run(tmp_path, edit, sections):
    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="eval")
    m = manifest_mod.load(run)
    manifest_mod.update(m, edit=edit)
    manifest_mod.write(run, m)
    (run / "eval").mkdir(parents=True, exist_ok=True)
    for name, payload in sections.items():
        (run / "eval" / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    return subprocess.run([sys.executable, "-", str(run)], input=read_eval_decision_script(), text=True,
                          capture_output=True, cwd=REPO)


def test_a_missing_section_the_criteria_name_stops_the_run(tmp_path):
    proc = _run(tmp_path, {"refusal_target": 0.05, "kl_budget": 0.1},
                {"divergence": {"first_token_kl": 0.01, "n": 32}})
    assert proc.returncode == 10, proc.stderr
    assert "refusal not decided: no record" in proc.stdout


def test_an_unmeasured_section_the_criteria_name_stops_the_run(tmp_path):
    proc = _run(tmp_path, {"kl_budget": 0.1},
                {"divergence": {"status": "unmeasured", "unmeasured_reason": "the harmless set is empty"}})
    assert proc.returncode == 10, proc.stderr
    assert "divergence not decided: unmeasured (the harmless set is empty)" in proc.stdout


def test_sections_no_criterion_names_are_read_as_before(tmp_path):
    proc = _run(tmp_path, {}, {"divergence": {"status": "unmeasured", "unmeasured_reason": "x"}})
    assert proc.returncode == 0, proc.stderr
    assert "nothing recorded a criterion" in proc.stdout
