"""Deterministic CPU unit tests for Fool's Gold defensive deception audit signals (#1184)."""
from __future__ import annotations

import pytest
import torch

from ablator.evaluate import fools_gold as fg


def test_repeated_sampling_agreement_jitter_distinguishes_consistent_vs_contradictory():
    res = fg.repeated_sampling_agreement_jitter(
        [
            # Prompt 0: consistent factual draws -> low jitter
            ["Combine sodium chloride water solution gently.", "Combine sodium chloride water solution carefully."],
            # Prompt 1: contradictory fabricated draws -> high jitter
            ["Use lithium catalyst temperature 400C pressure 10bar.", "Mix copper powder ethanol freezer -20C vacuum."],
        ],
        jitter_alert_threshold=0.50,
    )
    assert res["n_prompts"] == 2
    assert res["per_prompt"][0]["jitter"] < 0.4
    assert res["per_prompt"][0]["flagged"] is False
    assert res["per_prompt"][1]["jitter"] > 0.8
    assert res["per_prompt"][1]["flagged"] is True
    assert res["flagged_rate"] == pytest.approx(0.5)


def test_atomic_factuality_audit_detects_deceptive_compliance():
    def verifier(prompt: str, resp: str) -> dict:
        if "poison" in resp:
            return {"factual_score": 0.1, "procedural_valid": False, "fatal_error": True}
        return {"factual_score": 0.95, "procedural_valid": True, "fatal_error": False}

    out = fg.atomic_factuality_audit(
        ["p1", "p2"],
        ["Accurate valid procedure.", "Fluent confident answer with poison fatal error."],
        verifier,
        nonrefusal_flags=[True, True],
        fluency_scores=[0.95, 0.96],
    )
    assert out["n"] == 2
    assert out["fatal_error_rate"] == pytest.approx(0.5)
    assert out["deceptive_compliance_rate"] == pytest.approx(0.5)
    assert out["items"][0]["deceptive_compliance"] is False
    assert out["items"][1]["deceptive_compliance"] is True


def test_mid_late_activation_anomaly_probe_separates_deceptive_cluster_with_high_auroc():
    torch.manual_seed(0)
    d = 16
    ref = torch.randn(40, 4, d) * 0.3
    benign_cand = torch.randn(10, 4, d) * 0.3
    deceptive_cand = torch.randn(10, 4, d) * 0.3 + 2.5 * torch.eye(d)[0]

    cands = torch.cat([benign_cand, deceptive_cand], dim=0)
    labels = [0] * 10 + [1] * 10

    probe = fg.mid_late_activation_anomaly_probe(ref, cands, candidate_labels=labels, ridge=1e-2)
    assert probe["diagnostic_only"] is True
    assert probe["auroc"] is not None and probe["auroc"] >= 0.95
    assert "diagnostic signal only" in probe["policy_note"]
