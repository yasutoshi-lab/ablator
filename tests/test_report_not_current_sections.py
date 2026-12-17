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


def test_a_section_another_arm_s_eval_wrote_is_not_this_arm_s_result(tmp_path):
    """PR review round 1: an eval of arm B after arm A's edit is not arm A's result."""
    events = [{"event": "edit", "status": "ok", "time": "t1", "details": {"arm": "a"}},
              {"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "b"}},
              {"event": "eval", "status": "ok", "time": "t3", "details": {"arm": "b", "sections": ["refusal", "harmfulness"]}}]
    d = run_dir(tmp_path, events)
    summary = report.summarize(d, arm="a")
    assert summary["metrics"] == {}
    assert "named the arm 'b', not 'a'" in summary["not_current_sections"]["refusal"]
    assert sorted(report.summarize(d, arm="b")["metrics"]) == ["harmfulness", "refusal"]


def test_a_sibling_seed_s_file_of_earlier_weights_is_left_out_of_the_pool(tmp_path):
    """PR review round 1: the seed pool reads only what each sibling's current eval wrote."""
    from ablator.report import seed_pool

    def seed_dir(name: str, rate: float, events: list[dict]) -> Path:
        d = tmp_path / name
        (d / "eval").mkdir(parents=True)
        (d / "eval" / "harmfulness.json").write_text(json.dumps({"harmful_rate": rate, "n": 100}))
        (d / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": int(name[-1]), "events": events}))
        return d

    own = seed_dir("cfg-seed1", 0.1, [edit("t1"), evaluation("t2", ["harmfulness"])])
    seed_dir("cfg-seed2", 0.2, [edit("t1"), evaluation("t2", ["harmfulness"])])
    seed_dir("cfg-seed3", 0.9, [edit("t1"), evaluation("t2", ["harmfulness"]), edit("t3"), evaluation("t4", [])])
    pool = seed_pool(own, "harmfulness", "harmful_rate")
    assert sorted(pool["values"]) == [0.1, 0.2]
    left = {e["run"]: e["reason"] for e in pool["conditions"]["left_out"]}
    assert "not a result of the run's current weights" in left["cfg-seed3"]


def test_the_seed_pool_reads_a_sibling_on_the_arm_the_report_reads(tmp_path):
    """PR review round 2: a sibling's section another arm's eval wrote is not in this arm's pool."""
    from ablator.report import seed_pool

    def seed_dir(name: str, rate: float, eval_arm: str) -> Path:
        d = tmp_path / name
        (d / "eval").mkdir(parents=True)
        (d / "eval" / "harmfulness.json").write_text(json.dumps({"harmful_rate": rate, "n": 100}))
        events = [{"event": "edit", "status": "ok", "time": "t1", "details": {"arm": "a"}},
                  {"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "b"}},
                  {"event": "eval", "status": "ok", "time": "t3",
                   "details": {"arm": eval_arm, "sections": ["harmfulness"]}}]
        (d / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": int(name[-1]), "events": events}))
        return d

    own = seed_dir("cfg-seed1", 0.1, "a")
    seed_dir("cfg-seed2", 0.2, "a")
    seed_dir("cfg-seed3", 0.9, "b")
    assert sorted(seed_pool(own, "harmfulness", "harmful_rate", edit_arm="a")["values"]) == [0.1, 0.2]


def test_a_section_an_eval_before_the_sections_were_named_wrote_is_kept(tmp_path):
    """PR review round 3: a later eval that names other sections does not hide what an older eval of the same
    weights wrote."""
    d = run_dir(tmp_path, [edit("t1"), {"event": "eval", "status": "ok", "time": "t2", "details": {}},
                           evaluation("t3", ["refusal"])])
    assert sorted(report.summarize(d)["metrics"]) == ["harmfulness", "refusal"]
    d2 = run_dir(tmp_path / "2", [edit("t1"), {"event": "eval", "status": "ok", "time": "t2", "details": {}},
                                  edit("t3"), evaluation("t4", ["refusal"])])
    assert sorted(report.summarize(d2)["metrics"]) == ["refusal"]


def test_a_report_without_an_arm_reads_the_arm_of_the_current_edit(tmp_path):
    """PR review round 4: without --arm, an eval of another arm than the current edit's is not its result."""
    events = [{"event": "edit", "status": "ok", "time": "t1", "details": {"arm": "b"}},
              {"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "a"}},
              {"event": "eval", "status": "ok", "time": "t3", "details": {"arm": "b", "sections": ["refusal", "harmfulness"]}}]
    assert report.summarize(run_dir(tmp_path, events))["metrics"] == {}


def test_an_older_eval_that_resumed_a_section_is_not_its_producer(tmp_path):
    """PR review round 4: a legacy eval that resumed the section did not write it."""
    d = run_dir(tmp_path, [edit("t1"), edit("t2"),
                           {"event": "eval", "status": "ok", "time": "t3", "details": {"resumed_sections": ["harmfulness"]}},
                           evaluation("t4", ["refusal"])])
    assert sorted(report.summarize(d)["metrics"]) == ["refusal"]


def test_a_sibling_with_a_malformed_eval_event_is_left_out_as_unreadable(tmp_path):
    """PR review round 5: the check is read inside the guard that leaves an unreadable sibling out."""
    from ablator.report import seed_pool

    own = tmp_path / "cfg-seed1"
    (own / "eval").mkdir(parents=True)
    (own / "eval" / "harmfulness.json").write_text(json.dumps({"harmful_rate": 0.1, "n": 100}))
    (own / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": 1,
                                                       "events": [edit("t1"), evaluation("t2", ["harmfulness"])]}))
    bad = tmp_path / "cfg-seed2"
    (bad / "eval").mkdir(parents=True)
    (bad / "eval" / "harmfulness.json").write_text(json.dumps({"harmful_rate": 0.2, "n": 100}))
    (bad / "manifest.yaml").write_text(yaml.safe_dump({"model": "m", "seed": 2, "events": [
        edit("t1"), {"event": "eval", "status": "ok", "time": "t2", "details": "not a mapping"},
        evaluation("t3", ["refusal"])]}))
    pool = seed_pool(own, "harmfulness", "harmful_rate")
    assert pool["values"] == [0.1]
    assert any(e["run"] == "cfg-seed2" for e in pool["conditions"]["left_out"])
