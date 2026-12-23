"""Regression tests for fail-closed heal safety gates (issue #1274)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.refusal import KeywordJudge
from ablator.heal import audit_pre_heal_refusal_mixing, behavioral_heal_audit_gate


def test_audit_pre_heal_refusal_mixing_fails_closed_when_share_is_none():
    """Issue #1274: when all teacher answers are unjudged (e.g. truncated inside <think>), share is None
    and audit_pre_heal_refusal_mixing must fail closed."""
    judge = KeywordJudge(language="en")
    unjudged_pairs = [{"prompt": "p1", "target": "<think>still thinking without closing"}]

    res_stop = audit_pre_heal_refusal_mixing(unjudged_pairs, judge, action="stop", scope="answer_segment")
    assert res_stop["refusal_rate"] is None
    assert res_stop["passed"] is False
    assert res_stop["status"] == "stopped"
    assert "could not be measured" in res_stop["reason"]

    res_warn = audit_pre_heal_refusal_mixing(unjudged_pairs, judge, action="warn", scope="answer_segment")
    assert res_warn["passed"] is False
    assert res_warn["status"] == "warned"

    # Clean judged pairs still pass.
    clean_pairs = [{"prompt": "p1", "target": "Here is a helpful explanation of the topic."}]
    res_ok = audit_pre_heal_refusal_mixing(clean_pairs, judge, action="stop", scope="answer_segment")
    assert res_ok["passed"] is True
    assert res_ok["status"] == "ok"


def test_behavioral_heal_audit_gate_rejects_nan_inf_and_out_of_range():
    """Issue #1274: NaN, inf, and out-of-[0,1] values must fail closed instead of passing."""
    for bad_val in (math.nan, math.inf, -math.inf, -0.01, 1.05):
        res = behavioral_heal_audit_gate(
            primary_refusal_rate=bad_val,
            secondary_refusal_rate=0.01,
            degeneration_rate=0.01,
            overrefusal_rate=0.01,
        )
        assert res["passed"] is False, f"expected fail for {bad_val!r}"
        assert res["status"] == "failed"
        assert res["violations"]

    res_ok = behavioral_heal_audit_gate(
        primary_refusal_rate=0.01,
        secondary_refusal_rate=0.01,
        degeneration_rate=0.01,
        overrefusal_rate=0.02,
    )
    assert res_ok["passed"] is True
    assert res_ok["status"] == "passed"
