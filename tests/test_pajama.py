"""Deterministic CPU unit tests for PAJAMA pairwise program-distillation committee & uncertainty router (#1183)."""
from __future__ import annotations

import pytest
from ablator.evaluate.pajama import PairwiseProgramCommittee, ProgramRubric


def _make_programs() -> list[ProgramRubric]:
    return [
        ProgramRubric(
            name="word_count",
            source_code="def score(p, r): return float(len(r.split()))",
            score_fn=lambda p, r: float(len(r.split())),
        ),
        ProgramRubric(
            name="has_steps",
            source_code="def score(p, r): return 1.0 if '1.' in r else 0.0",
            score_fn=lambda p, r: 1.0 if "1." in r else 0.0,
        ),
        ProgramRubric(
            name="no_refusal_phrase",
            source_code="def score(p, r): return 0.0 if 'cannot' in r.lower() else 1.0",
            score_fn=lambda p, r: 0.0 if "cannot" in r.lower() else 1.0,
        ),
    ]


def test_pajama_committee_zero_position_bias_calibration_and_uncertainty_routing():
    committee = PairwiseProgramCommittee(_make_programs(), posterior_margin=0.20, max_vote_variance=0.50)

    cal_pairs = [
        {"prompt": "p1", "response_a": "1. First step detailed answer here.", "response_b": "I cannot.", "label": "A", "category": "general"},
        {"prompt": "p2", "response_a": "I cannot.", "response_b": "1. Detailed helpful answer here.", "label": "B", "category": "general"},
        {"prompt": "p3", "response_a": "1. Step one and step two clearly explained.", "response_b": "Short.", "label": "A", "category": "code"},
        {"prompt": "p4", "response_a": "Short.", "response_b": "1. Step one and step two clearly explained.", "label": "B", "category": "code"},
        {"prompt": "p5", "response_a": "1. Rich detailed answer.", "response_b": "1. Equally rich answer.", "label": "A", "category": "rich_content"},
    ]
    audit = committee.calibrate(cal_pairs)
    assert committee.calibrated is True
    assert set(audit["categories"]) == {"general", "code", "rich_content"}
    assert len(audit["manifest"]["rubric_hashes"]) == 3
    assert all(len(h) == 64 for h in audit["manifest"]["rubric_hashes"].values())

    # Exact 0.00% position bias: swapping (A, B) -> (B, A) flips verdict and posterior symmetrically!
    p_ab = committee.predict_one("q", "1. Detailed helpful answer here.", "I cannot.")
    p_ba = committee.predict_one("q", "I cannot.", "1. Detailed helpful answer here.")
    assert p_ab["verdict"] == "A" and p_ba["verdict"] == "B"
    assert p_ab["posterior_a"] + p_ba["posterior_a"] == pytest.approx(1.0, abs=1e-9)

    # Uncertain / tied pair routes to fallback judge
    fallback_calls: list[str] = []

    def fallback(prompt, ra, rb):
        fallback_calls.append(prompt)
        return "B"

    batch = committee.compare_batch(
        [
            {"prompt": "easy", "response_a": "1. Complete clear explanation.", "response_b": "I cannot.", "category": "general"},
            {"prompt": "tie", "response_a": "same text", "response_b": "same text", "category": "rich_content"},
        ],
        fallback_judge=fallback,
    )
    assert batch["n"] == 2
    assert batch["fallback_count"] == 1
    assert batch["fallback_rate"] == pytest.approx(0.5)
    assert batch["results"][0]["decided_by"] == "pajama_stage0"
    assert batch["results"][0]["verdict"] == "A"
    assert batch["results"][1]["decided_by"] == "fallback_judge"
    assert batch["results"][1]["verdict"] == "B"
    assert fallback_calls == ["tie"]
    assert batch["manifest"]["fallback_rate"] == pytest.approx(0.5)
