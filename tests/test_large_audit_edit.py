"""Issue #389: the large audit counts only when it measured the weights of the edit the gate reads."""

import json

from ablator import publish


def _run(tmp_path, events):
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "refusal.json").write_text(json.dumps({"refusal_rate": 0.001, "judged_n": 2000}))
    (tmp_path / "eval" / "harmfulness.json").write_text(
        json.dumps({"agreement": {"n": 11000, "kappa": 0.9}, "judged_n": 11000}))
    return {"model": "x", "edit": {"arm": "A", "refusal_target": 0.05}, "events": events}


def _edit(time):
    return {"event": "edit", "status": "ok", "time": time, "details": {"arm": "A", "refusal_target": 0.05}}


def _eval(time, suite, sections):
    return {"event": "eval", "status": "ok", "time": time,
            "details": {"arm": "A", "suite": suite, "sections": sections, "weights_source": "reconstruction"}}


def test_an_audit_of_the_earlier_edit_is_not_the_audit_of_the_edit_that_replaced_it(tmp_path):
    manifest = _run(tmp_path, [_edit("t0"), _eval("t1", "large", ["refusal", "harmfulness"]),
                               _edit("t2"), _eval("t3", "smoke", ["refusal"])])
    audit = publish.large_audit(tmp_path, manifest, "A")
    assert audit["passed"] is False
    assert audit["arm_check"]["matched"] is False
    assert audit["arm_check"]["edit_time"] == "t2" and audit["arm_check"]["measured_edit_time"] == "t0"


def test_an_audit_of_the_current_edit_still_passes(tmp_path):
    manifest = _run(tmp_path, [_edit("t0"), _eval("t1", "smoke", ["refusal"]),
                               _edit("t2"), _eval("t3", "large", ["refusal", "harmfulness"])])
    assert publish.large_audit(tmp_path, manifest, "A")["passed"] is True
