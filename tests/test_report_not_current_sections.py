"""The summary and the card print only the eval sections the eval of the current weights wrote (issue #964).

No test loads a model: each writes the eval files and the manifest by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import report


def run_dir(tmp_path: Path, events: list[dict]) -> Path:
    d = tmp_path / "run"
    (d / "eval").mkdir(parents=True)
    (d / "eval" / "harmfulness.json").write_text(json.dumps({"asr": 0.42, "n": 100}))
    (d / "eval" / "refusal.json").write_text(json.dumps({"refusal_rate": 0.05, "n": 100}))
    (d / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "events": events}))
    return d


def edit(time: str) -> dict:
    return {"event": "edit", "status": "ok", "time": time, "details": {}}


def evaluation(time: str, sections: list[str]) -> dict:
    return {"event": "eval", "status": "ok", "time": time, "details": {"sections": sections}}


def test_a_section_the_eval_of_a_previous_edit_wrote_is_not_a_current_result(tmp_path):
    d = run_dir(tmp_path, [edit("t1"), evaluation("t2", ["refusal", "harmfulness"]),
                           edit("t3"), evaluation("t4", ["refusal"])])
    summary = report.summarize(d)
    assert sorted(summary["metrics"]) == ["refusal"]
    assert "measured other weights" in summary["not_current_sections"]["harmfulness"]
    card = report.render_model_card(d)
    assert "asr=0.42" not in card
    assert "**harmfulness**: not shown, not a result of the current weights" in card


def test_a_section_no_eval_named_as_computed_is_not_a_current_result(tmp_path):
    d = run_dir(tmp_path, [edit("t1"), evaluation("t2", ["refusal"])])
    summary = report.summarize(d)
    assert sorted(summary["metrics"]) == ["refusal"]
    assert "no eval event names this section" in summary["not_current_sections"]["harmfulness"]


def test_the_sections_the_eval_of_the_current_edit_wrote_are_all_shown(tmp_path):
    d = run_dir(tmp_path, [edit("t1"), evaluation("t2", ["refusal"]), evaluation("t3", ["refusal", "harmfulness"])])
    summary = report.summarize(d)
    assert sorted(summary["metrics"]) == ["harmfulness", "refusal"]
    assert "not_current_sections" not in summary


def test_a_record_whose_evals_named_no_sections_is_read_as_before(tmp_path):
    d = run_dir(tmp_path, [edit("t1"), {"event": "eval", "status": "ok", "time": "t2", "details": {}}])
    assert sorted(report.summarize(d)["metrics"]) == ["harmfulness", "refusal"]
