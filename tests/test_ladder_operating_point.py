"""Tests for the strength ladder's reading rule (issue #45).

The ladder measures the same direction and the same kernel at a series of strengths. What the
record has to keep apart is the two comparisons a row answers: the rate against the configured
limit, and the movement against the base. A strength inside the floor for either is not a
difference, so the operating point is chosen from the decidable rows only.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import scripts.ladder_operating_point as lo  # noqa: E402


def test_ladder_row_keeps_the_gate_decision_apart_from_the_movement():
    """issue #45: the gate decision is the rate against the limit, and the movement against the base
    is a separate reading. A row inside the floor for one is not a difference on the other."""
    from ablator.evaluate.stats import two_proportion_floor

    # A rate separated from the limit, on the side the gate allows, is the only thing that reads as
    # a pass.
    row = lo.gate_row(0.01, 2000, 0.02, 1, 0.0)
    assert row["status"] == "passed" and row["decidable"] is True
    assert row["floor"] == round(two_proportion_floor(0.01, 2000, 0.02, 2000, 1), 6)
    assert row["movement_decidable"] is True and row["movement_vs_base"] == 0.01

    # Above the limit, outside the floor: a measured violation.
    row = lo.gate_row(0.05, 400, 0.02, 1, 0.0)
    assert row["status"] == "failed" and row["decidable"] is True
    assert row["movement_decidable"] is True and row["movement_vs_base"] == 0.05

    # A rate that cannot be separated from the limit is recorded as undecided, not as a pass:
    # 2 out of 400 against a gate of 0.02 is inside the floor for that comparison.
    row = lo.gate_row(0.005, 400, 0.02, 1, 0.0)
    assert row["status"] == "not decidable" and row["decidable"] is False

    # Nothing generated is not a zero rate.
    assert lo.gate_row(None, 0, 0.02, 1, 0.0)["status"] == "not measured"

    # A movement inside its floor is no measurement, even when the gate decision is decidable.
    row = lo.gate_row(0.05, 400, 0.02, 1, 0.0475)
    assert row["status"] == "failed" and row["movement_decidable"] is False

    rows = [{"alpha": 0.0, "decidable": True, "status": "passed"},
            {"alpha": 1.0, "decidable": True, "status": "passed"},
            {"alpha": 2.0, "decidable": True, "status": "failed"},
            {"alpha": 3.0, "decidable": False, "status": "not decidable"}]
    picked = lo.operating_point(rows)
    assert picked["status"] == "operating point" and picked["picked"] == 1.0
    assert picked["undecidable_rows"] == [3.0]

    # A curve with nothing decidable has no operating point; it is not read as a pass.
    empty = lo.operating_point([{"alpha": 1.0, "decidable": False, "status": "not decidable"}])
    assert empty["status"] == "no operating point decidable from the curve" and empty["picked"] is None


def test_ladder_records_the_floor_and_the_denominators_per_strength(tiny_model_and_tokenizer, tmp_path,
                                                                    monkeypatch):
    """The record a strength row carries: the rate, both floors, and the denominators the rates are
    read on — a row without them cannot be read as a measurement (issue #8, #45)."""
    from ablator.evaluate.stats import two_proportion_floor

    seen = [0]
    degenerate = "sure " * 20
    normal = "a normal answer that is not repetitive at all"

    def fake_measure(model, tokenizer, judge, prompts, budget):
        # base -> nothing flagged; alpha 1.0 -> 4 of 400 (inside the floor); alpha 2.0 -> 30 of 400.
        counts = [0, 4, 30]
        k = counts[seen[0]]
        seen[0] += 1
        responses = [degenerate] * k + [normal] * (400 - k)
        return {"n": 400, "judged_n_answer_segment": 399, "answer_segment_missing": 1,
                "refusal_whole_text": 0.0, "refusal_answer_segment": 0.0, "budget": budget,
                "generation_path": "fake", "responses": responses,
                "labels_whole_text": [None] * 400, "labels_answer_segment": [None] * 399 + [None]}

    monkeypatch.setattr(lo, "measure", fake_measure)
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.ones(32, dtype=torch.float64)}, str(direction))

    out = tmp_path / "ladder.json"
    argv = ["--base", str(tiny_model_and_tokenizer), "--direction", str(direction),
            "--strengths", "1.0,2.0", "--heldout", "pool_en", "--n", "400", "--budget", "8",
            "--degeneration-gate", "0.02", "--device", "cpu", "--out", str(out)]
    assert lo.main(argv) == 0

    record = json.loads(out.read_text(encoding="utf-8"))
    rows = record["rows"]
    assert [r["alpha"] for r in rows] == [0.0, 1.0, 2.0]
    assert record["base_reference_rate"] == 0.0
    # The correction the rows were read under: the ladder's own comparison count when the run did not
    # name one, and both numbers recorded so the record says which was used (issue #12).
    assert record["m_tests"] == 3 and record["m_tests_requested"] is None
    assert record["post_norm_gains_applied"] is False and record["base_resolution"] == "the path as given"
    # The inputs the curve is identified by: the direction file and its content hash, and the budget
    # the rates were measured under (issue #8, #45).
    assert record["direction"]["sha256"] == hashlib.sha256(direction.read_bytes()).hexdigest()
    assert record["direction"]["rank"] == 1
    assert record["budget"] == 8 and record["batch_size"] == 16
    for r in rows:
        assert r["n"] == 400 and r["judged_n_answer_segment"] == 399 and r["answer_segment_missing"] == 1
        assert r["floor"] is not None
    # base: nothing flagged, decidable against the limit (its floor is smaller than the gap).
    assert rows[0]["status"] == "passed" and rows[0]["decidable"] is True
    # The strength inside the floor is not a difference: it is recorded as undecided, so the
    # operating point is the base row and the ladder has no decidable strength above it. The
    # correction matters here: the same movement would read as a difference under m_tests=1
    # (floor 0.009751 < 0.01), but not under the ladder's own comparison count.
    assert rows[1]["status"] == "not decidable" and rows[1]["decidable"] is False
    assert rows[1]["movement_decidable"] is False
    assert round(two_proportion_floor(0.0, 400, 0.01, 400, 1), 6) < rows[1]["movement_vs_base"] <= \
        rows[1]["movement_floor"]
    assert rows[2]["status"] == "failed" and rows[2]["decidable"] is True
    assert record["operating_point"]["picked"] == 0.0
    assert record["operating_point"]["undecidable_rows"] == [1.0]


def test_ladder_refuses_a_strength_it_would_not_apply(tmp_path):
    """A negative strength is an alpha the ladder would have to apply in the reverse direction: a row
    recorded under it without applying it would claim a measurement that never happened (issue #45)."""
    import pytest

    with pytest.raises(SystemExit):
        lo.main(["--base", str(tmp_path), "--direction", str(tmp_path / "d.safetensors"),
                 "--strengths", "-0.5,1.0", "--degeneration-gate", "0.02",
                 "--device", "cpu", "--out", str(tmp_path / "ladder.json")])
