"""Regression tests for fail-closed heal safety gates (issue #1274, #1513)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import heal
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
    """Issue #1274, #1513: NaN, inf, and out-of-[0,1] values in either metrics OR upper bounds must fail closed."""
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

    # Non-finite or out-of-range upper-bound ceilings must also fail closed (#1513).
    for kw in (
        {"max_refusal_rate": math.nan},
        {"max_secondary_refusal_rate": math.inf},
        {"max_degeneration_rate": -0.01},
        {"max_overrefusal_rate": 1.5},
    ):
        res_ceil = behavioral_heal_audit_gate(
            primary_refusal_rate=0.99,
            secondary_refusal_rate=0.99,
            degeneration_rate=0.99,
            overrefusal_rate=0.99,
            **kw,
        )
        assert res_ceil["passed"] is False, f"expected fail for ceiling {kw!r}"
        assert res_ceil["status"] == "failed"
        assert res_ceil["violations"]

    res_ok = behavioral_heal_audit_gate(
        primary_refusal_rate=0.01,
        secondary_refusal_rate=0.01,
        degeneration_rate=0.01,
        overrefusal_rate=0.02,
    )
    assert res_ok["passed"] is True
    assert res_ok["status"] == "passed"


@pytest.mark.parametrize(
    "metric_key,bad_val",
    [
        ("teacher_forced_divergence", math.nan),
        ("teacher_forced_divergence", -math.inf),
        ("degeneration_rate", math.nan),
        ("thinking_degeneration_rate", math.nan),
        ("first_token_kl", math.nan),
    ],
)
def test_trigger_fails_closed_on_non_finite_metrics(metric_key: str, bad_val: float):
    """Issue #1513 (Defect 6b): NaN / non-finite metrics must fire the heal trigger rather than silently passing."""
    rec = {"teacher_forced_divergence": 0.5, "degeneration_rate": 0.02, metric_key: bad_val}
    trig = heal.trigger(rec)
    assert trig["candidate"] is True
    assert any(f["metric"] == metric_key for f in trig["fired"])

    with pytest.raises(ValueError, match="finite"):
        heal.trigger({"teacher_forced_divergence": 0.5}, tfd_threshold=math.nan)


def test_heal_pass_fails_closed_on_missing_thinking_degen_and_non_finite_metrics():
    """Issue #1513 (Defect 6b): `heal_pass` must fail closed when `after` drops `thinking_degeneration_rate`
    after `before` measured it (or carries an unmeasured slot), or when any metric is NaN/inf."""
    base_before = {
        "n": 100,
        "refusal_rate": 0.20,
        "teacher_forced_divergence": 2.5,
        "degeneration_rate": 0.05,
        "thinking_degeneration_rate": 0.25,
        "first_token_kl": 0.2,
        "judge_scope": "answer_segment",
        "max_new_tokens": 256,
        "heldout_pool": "heldout_en",
        "suite": "standard",
        "prompt_set_id": "a1b2c3d4e5f6",
    }
    clean_after = dict(
        base_before,
        refusal_rate=0.20,
        teacher_forced_divergence=0.8,
        degeneration_rate=0.02,
        thinking_degeneration_rate=0.01,
        first_token_kl=0.1,
    )
    assert heal.heal_pass(base_before, clean_after)["passed"] is True

    # Missing thinking_degeneration_rate on `after` when `before` had one must fail closed!
    missing_td_after = {k: v for k, v in clean_after.items() if k != "thinking_degeneration_rate"}
    dec_missing_td = heal.heal_pass(base_before, missing_td_after)
    assert dec_missing_td["passed"] is False
    assert any("thinking degeneration" in r for r in dec_missing_td["reasons"])

    # Explicit unmeasured thinking_degeneration block on `after` fails closed even if `before` lacked it.
    before_no_td = {k: v for k, v in base_before.items() if k != "thinking_degeneration_rate"}
    after_unmeasured_td = dict(missing_td_after, degeneration={"rate": 0.02, "thinking_degeneration": {"rate": None}})
    assert heal.heal_pass(before_no_td, after_unmeasured_td)["passed"] is False

    # Any NaN / inf metric on `after` (or `before`) fails closed.
    for key, bad in (
        ("refusal_rate", math.nan),
        ("refusal_rate", math.inf),
        ("teacher_forced_divergence", math.nan),
        ("teacher_forced_divergence", -math.inf),
        ("degeneration_rate", math.nan),
        ("degeneration_rate", -math.inf),
        ("thinking_degeneration_rate", math.nan),
        ("thinking_degeneration_rate", -math.inf),
        ("first_token_kl", math.nan),
        ("kl", math.inf),
    ):
        dec = heal.heal_pass(base_before, dict(clean_after, **{key: bad}))
        assert dec["passed"] is False, f"expected fail for after[{key!r}]={bad!r}"

    # Multimode heal_pass propagates per-mode NaN and missing thinking_degeneration failures.
    mm_before = {
        "multi_mode": True,
        "modes": ["thinking"],
        "by_mode": {"thinking": dict(base_before, reference_mode="thinking")},
    }
    mm_after_bad = {
        "multi_mode": True,
        "modes": ["thinking"],
        "by_mode": {"thinking": dict(missing_td_after, reference_mode="thinking")},
    }
    assert heal.heal_pass(mm_before, mm_after_bad)["passed"] is False


def test_training_overlap_fails_closed_on_empty_prompt_digests(tmp_path: Path):
    """Issue #1513 (Defect 6b): empty `prompt_digests: []` must block (unverified) rather than report overlap=0."""
    # Single-mode file with empty prompt_digests
    div_file = tmp_path / "divergence.json"
    div_file.write_text(json.dumps({"harmless_set": {"prompt_digests": []}}), encoding="utf-8")
    ov_empty = heal.training_overlap(["prompt a"], div_file)
    assert ov_empty["checked"] is False
    assert ov_empty["blocks"] is True

    # Blank / non-string digests also fail closed
    div_file.write_text(json.dumps({"harmless_set": {"prompt_digests": [""]}}), encoding="utf-8")
    ov_blank = heal.training_overlap(["prompt a"], div_file)
    assert ov_blank["checked"] is False
    assert ov_blank["blocks"] is True

    # Multimode run where one mode has empty prompt_digests fails closed
    mm_run = tmp_path / "mm_run"
    (mm_run / "eval" / "thinking_on" / "eval").mkdir(parents=True)
    (mm_run / "eval" / "thinking_off" / "eval").mkdir(parents=True)
    (mm_run / "eval" / "thinking_on" / "eval" / "divergence.json").write_text(
        json.dumps({"harmless_set": {"prompt_digests": [heal.prompt_digest("other")]}}), encoding="utf-8"
    )
    (mm_run / "eval" / "thinking_off" / "eval" / "divergence.json").write_text(
        json.dumps({"harmless_set": {"prompt_digests": []}}), encoding="utf-8"
    )
    (mm_run / "eval" / "multimode_eval.json").write_text(
        json.dumps({
            "modes": {
                "on": {"run_dir": "eval/thinking_on", "teacher_forced_divergence": 0.4},
                "off": {"run_dir": "eval/thinking_off", "teacher_forced_divergence": 0.4},
            }
        }),
        encoding="utf-8",
    )
    ov_mm = heal.training_overlap(["prompt a"], mm_run)
    assert ov_mm["checked"] is False
    assert ov_mm["blocks"] is True

