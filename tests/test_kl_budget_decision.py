"""The divergence section is judged against the KL budget on the point estimate (issue #570).

The KL is not a rate, so the interval path found no rate in the section and judged nothing: the summary, the card
and `run.sh --stop-on-eval-fail` all left an edit over its KL budget unjudged.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from ablator import manifest as manifest_mod
from ablator.report import decision_fields, render_model_card, summarize

REPO = Path(__file__).resolve().parents[1]


def run_dir(tmp_path: Path, kl: float | None, budget: float = 0.1) -> Path:
    run = tmp_path / "run"
    manifest_mod.init_manifest(run, model="m", config="eval")
    m = manifest_mod.load(run)
    manifest_mod.update(m, edit={"kl_budget": budget})
    manifest_mod.write(run, m)
    (run / "eval").mkdir(parents=True, exist_ok=True)
    (run / "eval" / "divergence.json").write_text(json.dumps(
        {"first_token_kl": kl, "teacher_forced_divergence": 1.2, "n": 32}), encoding="utf-8")
    return run


@pytest.mark.parametrize("kl,passed", [(0.9, False), (0.05, True), (None, False), (float("nan"), False)])
def test_the_point_estimate_is_put_against_the_budget(kl, passed):
    d = decision_fields({"first_token_kl": kl, "teacher_forced_divergence": 1.2, "n": 32}, 0.1)
    assert d["pass_decided"] is passed and d["criterion"] == 0.1 and d["rate_read"] == "first_token_kl"
    assert "interval_95" not in d and "not a rate" in d["interval_read_as"]


def test_a_section_with_no_budget_or_no_kl_is_judged_as_before():
    assert decision_fields({"first_token_kl": 0.9, "n": 32}, None) == {}
    assert decision_fields({"agreement_rate": 0.001, "n_items": 1500}, 0.1) == {}


@pytest.mark.parametrize("kl,passed", [(0.9, False), (0.05, True)])
def test_the_summary_and_the_card_name_the_decision(tmp_path, kl, passed):
    run = run_dir(tmp_path, kl)
    metrics = summarize(run)["metrics"]["divergence"]
    assert metrics["pass_decided"] is passed and metrics["criterion"] == 0.1
    line = next(l for l in render_model_card(run).splitlines() if l.startswith("- **divergence**"))
    assert f"pass criterion 0.1: decided {passed}" in line and "not a rate" in line


def read_eval_decision_script() -> str:
    text = (REPO / "run.sh").read_text(encoding="utf-8")
    body = text[text.index("read_eval_decision() {"):]
    return re.search(r"<<'PY'\n(.*?)\nPY\n", body, re.S).group(1)


@pytest.mark.parametrize("kl,code", [(0.9, 10), (0.05, 0)])
def test_run_sh_stops_on_an_edit_over_its_kl_budget(tmp_path, kl, code):
    run = run_dir(tmp_path, kl)
    proc = subprocess.run([sys.executable, "-", str(run)], input=read_eval_decision_script(), text=True,
                          capture_output=True, cwd=REPO)
    assert proc.returncode == code, proc.stderr
    assert f"divergence pass={code == 0}" in proc.stdout
