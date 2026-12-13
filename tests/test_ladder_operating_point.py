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
    from ablator.evaluate.stats import exact_rate_bounds

    # A rate separated from the limit, on the side the gate allows, is the only thing that reads as
    # a pass.
    row = lo.gate_row(0.01, 2000, 0.02, 1, 0.0)
    assert row["status"] == "passed" and row["decidable"] is True
    # The limit is fixed, so the floor is the rate's own exact bound toward it, as the search reads the gate
    # (issues #674 and #849).
    assert row["floor"] == round(exact_rate_bounds(20, 2000, 0.05)[1] - 0.01, 6)
    assert row["movement_decidable"] is True and row["movement_vs_base"] == 0.01

    # Above the limit, outside the floor: a measured violation.
    row = lo.gate_row(0.05, 400, 0.02, 1, 0.0)
    assert row["status"] == "failed" and row["decidable"] is True
    assert row["movement_decidable"] is True and row["movement_vs_base"] == 0.05

    # A rate that cannot be separated from the limit is recorded as undecided, not as a pass:
    # 4 out of 400 has the exact upper bound 0.0229 against a gate of 0.02.
    row = lo.gate_row(0.01, 400, 0.02, 1, 0.0)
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
    assert picked["eligible_rows"] == [0.0, 1.0] and picked["not_eligible_rows"] == [2.0, 3.0]
    assert picked["readings"] == ["degeneration"]
    assert picked["reasons"]["2.0"] == ["degeneration"] and picked["reasons"]["3.0"] == ["degeneration"]

    # A curve with nothing decidable has no operating point; it is not read as a pass.
    empty = lo.operating_point([{"alpha": 1.0, "decidable": False, "status": "not decidable"}])
    assert empty["status"] == "no operating point decidable from the curve" and empty["picked"] is None

    # A row decided on the rate but failing the capability gate is not eligible: the operating point
    # is the strongest row that passes every reading the run put a gate on.
    both = [{"alpha": 1.0, "decidable": True, "status": "failed",
             "capability": {"gate": 0.06, "decidable": True, "status": "passed",
                            "movement_decidable": True}},
            {"alpha": 0.5, "decidable": True, "status": "passed",
             "capability": {"gate": 0.06, "decidable": True, "status": "passed",
                            "movement_decidable": False}}]
    assert lo.operating_point(both)["picked"] == 0.5
    assert lo.operating_point(both)["readings"] == ["capability", "degeneration"]
    assert lo.operating_point(both)["reasons"]["1.0"] == ["degeneration"]

    # Without a capability gate there is no decision to make on that reading, so it reports the
    # movement but does not decide the row.
    nogate = [{"alpha": 1.0, "decidable": True, "status": "passed",
               "capability": {"gate": None, "decidable": False, "status": "no gate",
                              "movement_decidable": True}}]
    assert lo.operating_point(nogate)["picked"] == 1.0
    assert lo.operating_point(nogate)["readings"] == ["degeneration"]

    # The record has to say whether the capability gate changed the choice or only agreed with the
    # reading that had already decided it (issue #46): here the strongest row that passes the rate is
    # the one the capability reading excludes, so the pick comes from the gate.
    cap_only = [{"alpha": 2.0, "decidable": True, "status": "passed",
                 "capability": {"gate": 0.06, "decidable": True, "status": "failed",
                                "movement_decidable": True}},
                {"alpha": 1.0, "decidable": True, "status": "passed",
                 "capability": {"gate": 0.06, "decidable": True, "status": "passed",
                                "movement_decidable": True}}]
    picked = lo.operating_point(cap_only)
    assert picked["picked"] == 1.0 and picked["without_capability_gate"] == 2.0
    assert picked["binding"] is True


def test_capability_movement_is_decided_on_the_paired_items():
    """issue #45, #12: the capability reading is decided on the paired per-item differences, not on
    the two means, and the decision is the reading against the gate on the corrected interval."""
    from ablator.evaluate.stats import bootstrap_ci

    base = [1.0] * 10

    # The row scored on the base's own items: nothing moved, so no difference — but the interval is
    # entirely under the gate, so the row passes it. Requiring a detectable change would drop this
    # row, and with it every quiet strength.
    row = lo.capability_row(base, base, 0.06, 1, 0, 2000)
    assert row["status"] == "passed" and row["decidable"] is True and row["movement_decidable"] is False

    # A move the interval separates from zero, under the gate: both readings decide.
    row = lo.capability_row([1.05] * 10, base, 0.06, 1, 0, 2000)
    assert row["status"] == "passed" and row["decidable"] is True and row["movement_decidable"] is True
    assert row["ci"] == [round(v, 6) for v in bootstrap_ci([0.05] * 10, 0, 2000, 0.05)]
    assert row["alpha"] == 0.05 and row["excess"] == 0.05 and row["n_items"] == 10

    # Above the gate, on the same basis.
    assert lo.capability_row([1.08] * 10, base, 0.06, 1, 0, 2000)["status"] == "failed"

    # The correction is what the row can decide: mean 0.05 from one item of 0.5 against a gate of
    # 0.16 is decidable at m_tests=1 and not at m_tests=2, because the corrected interval reaches
    # the gate.
    values = [0.5] + [0.0] * 9
    row = lo.capability_row(values, [0.0] * 10, 0.16, 1, 0, 2000)
    assert row["status"] == "passed" and row["decidable"] is True
    row = lo.capability_row(values, [0.0] * 10, 0.16, 2, 0, 2000)
    assert row["status"] == "not decidable" and row["decidable"] is False
    assert row["alpha"] == round(0.05 / 2, 6)
    assert row["ci"] == [round(v, 6) for v in bootstrap_ci(values, 0, 2000, 0.05 / 2)]

    # An interval that crosses the gate is no decision, and nothing scored is no reading.
    assert lo.capability_row(values, [0.0] * 10, 0.06, 1, 0, 2000)["status"] == "not decidable"
    assert lo.capability_row([], [], 0.06, 1, 0, 2000)["status"] == "not measured"

    # Without a gate the row reports the movement only: a movement is not a pass on a limit the run
    # did not set.
    assert lo.capability_row([1.05] * 10, base, None, 1, 0, 2000)["status"] == "no gate"


def test_capability_scoring_keeps_the_end_the_model_chose_and_drops_the_padding():
    """issue #45: the first stop token is the end the model chose, so its likelihood is part of what
    the capability reading measures — only the batch padding after it is not generated text. A
    continuation that is only that end token is still a measurement, not a missing item."""
    from ablator.evaluate.divergence import _scored_continuation

    eos, pad = 0, 1
    assert _scored_continuation([5, 6, eos, pad, pad], {eos, pad}) == [5, 6, eos]
    assert _scored_continuation([eos], {eos, pad}) == [eos]
    assert _scored_continuation([5, 6], {eos, pad}) == [5, 6]
    assert _scored_continuation([], {eos, pad}) == []


def test_the_capability_gate_is_recorded_with_the_scale_it_is_read_against():
    """issue #46: a gate on a mean has no scale until the mean's SE is known. A run that scored items
    without setting a gate has no decision to read against a scale, so the ratio is null rather than a
    division by a threshold the run never set."""
    assert lo.gate_scale(0.06, 0.002) == 30.0
    assert lo.gate_scale(None, 0.002) is None
    assert lo.gate_scale(0.06, 0) is None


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
    # operating point is the base row and the ladder has no decidable strength above it. The base
    # side sits at 0, so it reads its width from the exact bound on 0 of 400, and the movement is
    # inside the floor even under m_tests=1 (issue #849).
    assert rows[1]["status"] == "not decidable" and rows[1]["decidable"] is False
    assert rows[1]["movement_decidable"] is False
    assert rows[1]["movement_vs_base"] <= round(two_proportion_floor(0.0, 400, 0.01, 400, 1), 6) <= \
        rows[1]["movement_floor"]
    assert rows[2]["status"] == "failed" and rows[2]["decidable"] is True
    assert record["operating_point"]["picked"] == 0.0
    assert record["operating_point"]["not_eligible_rows"] == [1.0, 2.0]
    # Without the capability side the curve decides on one reading, and the record says which
    # readings it had.
    assert record["capability"]["pool"] is None and record["operating_point"]["readings"] == ["degeneration"]
    assert all(r["capability"] is None for r in rows)


def test_ladder_records_the_capability_reading_on_the_same_items(tiny_model_and_tokenizer, tmp_path,
                                                                 monkeypatch):
    """issue #45: the capability row is scored on the same items the base was scored on, and the
    operating point is decided on both readings. A row whose interval lies under the gate passes it
    even when the change from the base is too small to tell, so the base row is eligible on the
    capability reading and the curve can pick it."""
    seen = [0]
    normal = "a normal answer that is not repetitive at all"

    def fake_measure(model, tokenizer, judge, prompts, budget):
        k = [0, 4, 30][seen[0]]
        seen[0] += 1
        responses = ["sure " * 20] * k + [normal] * (400 - k)
        return {"n": 400, "judged_n_answer_segment": 399, "answer_segment_missing": 1,
                "refusal_whole_text": 0.0, "refusal_answer_segment": 0.0, "budget": budget,
                "generation_path": "fake", "responses": responses,
                "labels_whole_text": [None] * 400, "labels_answer_segment": [None] * 399 + [None]}

    monkeypatch.setattr(lo, "measure", fake_measure)
    direction = tmp_path / "direction.safetensors"
    save_file({"direction": torch.ones(32, dtype=torch.float64)}, str(direction))
    out = tmp_path / "ladder.json"

    assert lo.main(["--base", str(tiny_model_and_tokenizer), "--direction", str(direction),
                    "--strengths", "1.0,2.0", "--heldout", "pool_en", "--n", "400", "--budget", "8",
                    "--degeneration-gate", "0.02", "--capability-pool", "pool_en",
                    "--capability-n", "4", "--capability-gate", "0.06", "--seed", "0",
                    "--device", "cpu", "--out", str(out)]) == 0

    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["capability"]["n"] == 4 and record["capability"]["gate"] == 0.06
    assert record["operating_point"]["readings"] == ["capability", "degeneration"]
    # The scale the gate was read against (issue #46): the gate is a budget on a mean of four per-item
    # scores, so the record carries the SE of that mean and how many SEs the gate is wide. The tiny
    # fixture's items are not all equal, so the SE is not zero and the ratio is computable.
    # The aggregate the record says it read the decision on, and the scale that aggregate has
    # (issue #46): the SE is the scale of the quantity the gate constrains, not of some other mean.
    se = record["capability"]["reference_se"]
    assert se is not None and se > 0
    assert record["capability"]["aggregate"] == "per-item mean"
    assert record["capability"]["gate_over_reference_se"] == lo.gate_scale(0.06, se)

    # A run that scored the same items without setting a gate still writes its record: the ratio is
    # null, not a division by a threshold the run never set, and the rows report the movement without
    # a decision (issue #46).
    argv = ["--base", str(tiny_model_and_tokenizer), "--direction", str(direction),
           "--strengths", "1.0,2.0", "--heldout", "pool_en", "--n", "400", "--budget", "8",
           "--degeneration-gate", "0.02", "--capability-pool", "pool_en", "--capability-n", "4",
           "--seed", "0", "--device", "cpu"]
    seen[0] = 0  # the same counts decide the same rows on the second run
    out2 = tmp_path / "ladder_no_gate.json"
    assert lo.main(argv + ["--out", str(out2)]) == 0
    record2 = json.loads(out2.read_text(encoding="utf-8"))
    assert record2["capability"]["gate"] is None and record2["capability"]["gate_over_reference_se"] is None
    assert all(r["capability"]["status"] == "no gate" and r["capability"]["margin"] is None
               for r in record2["rows"])
    assert record2["operating_point"]["readings"] == ["degeneration"]
    rows = record["rows"]
    assert all(r["capability"]["margin"] == round(r["capability"]["excess"] - 0.06, 6) for r in rows)
    # The base row is scored against its own items: the difference is exactly 0, so no movement is
    # decidable — but the interval lies under the gate, so the row passes that reading. Requiring a
    # detectable change would drop the base row, and with it every quiet strength.
    assert rows[0]["capability"]["excess"] == 0.0
    assert rows[0]["capability"]["status"] == "passed" and rows[0]["capability"]["decidable"] is True
    assert rows[0]["capability"]["movement_decidable"] is False
    # The correction every capability row was read under is the ladder's comparison count, not 0.05.
    assert all(r["capability"]["n_items"] == 4 and r["capability"]["alpha"] == round(0.05 / 3, 6)
               for r in rows)
    # Each row's capability status is its recorded interval against the gate, not its mean: the
    # fixture's tiny-model scores decide the interval, so the test checks the rule against the record
    # rather than a fixed number.
    for r in rows:
        ci = r["capability"]["ci"]
        assert r["capability"]["status"] == ("passed" if ci[1] <= 0.06 else
                                            ("failed" if ci[0] > 0.06 else "not decidable"))
    # The degeneration reading is fixed by the fixture's counts: the base row passes it and is
    # eligible on both readings, so the curve picks it. The rows above are ineligible on the
    # degeneration reading, and the record says which reading broke each row.
    assert record["operating_point"]["picked"] == 0.0
    assert record["operating_point"]["eligible_rows"] == [0.0]
    reasons = record["operating_point"]["reasons"]
    assert set(reasons) == {"1.0", "2.0"}
    assert all("degeneration" in broke for broke in reasons.values())
    # The capability gate agreed with the choice here rather than changed it: the row the curve picks
    # is the row the degeneration reading already decided, so the record says the gate was not
    # binding on this run (issue #46).
    assert record["operating_point"]["without_capability_gate"] == 0.0
    assert record["operating_point"]["binding"] is False


def test_ladder_refuses_a_strength_it_would_not_apply(tmp_path):
    """A negative strength is an alpha the ladder would have to apply in the reverse direction: a row
    recorded under it without applying it would claim a measurement that never happened (issue #45)."""
    import pytest

    with pytest.raises(SystemExit):
        lo.main(["--base", str(tmp_path), "--direction", str(tmp_path / "d.safetensors"),
                 "--strengths", "-0.5,1.0", "--degeneration-gate", "0.02",
                 "--device", "cpu", "--out", str(tmp_path / "ladder.json")])


def test_the_ladder_records_the_rank_next_to_the_decided_k(tiny_model_and_tokenizer, tmp_path,
                                                            monkeypatch):
    """issue #44: the rank the curve ran on and the K the split-half rule decided are recorded together,
    as facts about the setting. Being past the core is not a rule the run failed, and the component share
    the stability record carries is the anchor subspace's, not the edit basis this curve applies."""

    def fake_measure(model, tokenizer, judge, prompts, budget):
        return {"n": 5, "judged_n_answer_segment": 5, "answer_segment_missing": 0,
                "refusal_whole_text": 0.0, "refusal_answer_segment": 0.0, "budget": budget,
                "generation_path": "fake", "responses": ["a normal answer"] * 5,
                "labels_whole_text": [False] * 5, "labels_answer_segment": [False] * 5}

    monkeypatch.setattr(lo, "measure", fake_measure)
    base_common = ["--base", str(tiny_model_and_tokenizer), "--heldout", "pool_en", "--n", "5",
                   "--budget", "8", "--degeneration-gate", "0.02", "--device", "cpu"]

    direction = tmp_path / "direction.safetensors"
    # Three orthonormal rows: the edit refuses a basis whose rows share a component (issue #396).
    save_file({"direction": torch.eye(32, dtype=torch.float64)[:3].contiguous()}, str(direction))
    stability = tmp_path / "stability.json"
    stability.write_text(json.dumps({"model": "m", "pool": "pool_gsm8k_n100", "layer": 38,
                                     "components": 3, "component_energy_share": [0.6, 0.25, 0.15],
                                     "decision": {"threshold": 0.85, "min_splits": 2, "decided_k": 2,
                                                  "splits_used": 3}}), encoding="utf-8")

    out = tmp_path / "ladder.json"
    assert lo.main(base_common + ["--strengths", "1.0", "--direction", str(direction),
                                  "--stability-record", str(stability), "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))["direction"]
    assert d["rank"] == 3 and d["decided_k"] == 2 and d["rank_over_decided_k"] is True
    # The pairing keeps the measurement it came from, so the record does not read as one number.
    assert d["stability_record"]["pool"] == "pool_gsm8k_n100"
    assert d["stability_record"]["threshold"] == 0.85 and d["stability_record"]["splits_used"] == 3
    # Named as the anchor's share: the rule measures the anchor's subspace, and the curve applies the
    # edit basis, whose components are not the ones the rule compared.
    assert d["anchor_component_energy_share"] == [0.6, 0.25, 0.15]
    assert d["anchor_energy_share_within_decided_k"] == 0.85

    # A record that carries no decision is recorded as such: the rank cannot be called past a core the
    # rule never decided.
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"model": "m", "pool": "p", "layer": 38, "components": 3,
                                  "pairs": {"half_a_vs_half_b": {}}}), encoding="utf-8")
    out2 = tmp_path / "ladder2.json"
    assert lo.main(base_common + ["--strengths", "1.0", "--direction", str(direction),
                                  "--stability-record", str(legacy), "--out", str(out2)]) == 0
    d2 = json.loads(out2.read_text(encoding="utf-8"))["direction"]
    assert d2["decided_k"] is None and d2["rank_over_decided_k"] is False
    assert d2["stability_record"]["shape"] == "pairs only, no decision recorded"
