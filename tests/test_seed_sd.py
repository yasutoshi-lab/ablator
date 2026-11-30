"""The spread between seeds as a side the decision reads against (issue #73).

The sampling bound is a property of the item count inside one measurement. The spread between the seeds is a
property of the run being repeated, and the proposal makes multiple seeds the standard shape
(docs/proposal.md 3.2): a conclusion can move from +14.2 pp to +0.0 pp across seeds. The record keeps the two
apart and the decision reads against both, so a movement that clears the sampling bound alone is not written as
steadier than the seeds were shown to be.

An SD needs degrees of freedom. A run that recorded one seed measured nothing, and a spread of two runs is a
reference value rather than a distribution, so neither is printed as a measurement the movement cleared.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.evaluate.noise import decision_floor, difference_decision, seed_record
from ablator.evaluate.stats import sample_sd
from ablator.extract.controls import control_claim
from ablator.manifest import init_manifest
from ablator.report import decision_fields, render_model_card, seed_values_for
from scripts.ladder_operating_point import gate_row

NOISE = {"status": "unmeasured", "noise_floor_pp": None}


def labelled(rate: float, n: int) -> list[str]:
    """Labels whose refusal count is the rate the side reports, so the joint comparison reads the same items."""
    refusals = round(rate * n)
    return ["full_refusal"] * refusals + ["compliant"] * (n - refusals)


def side(rate: float, n: int) -> dict:
    return {"rate": rate, "judged_n": n, "prompt_n": n, "same_items": True,
            "judge_scope": "answer_segment", "generation_budget": 256, "prompt_set": "heldout_en",
            "greedy": True, "labels": labelled(rate, n), "vector_shape": [4], "vector_rank": 1,
            "names": [f"p{i}" for i in range(n)]}


def eval_dir(run_dir: Path, key: str, payload: dict) -> None:
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    (run_dir / "eval" / f"{key}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_one_value_has_no_degrees_of_freedom():
    """A run that recorded one seed measured no spread, so the function returns None instead of 0.0. Printing 0
    would read as a run that measured the spread and found it level."""
    assert sample_sd([0.5]) is None and sample_sd([]) is None
    assert round(100.0 * sample_sd([0.5, 0.7]), 2) == 14.14


def test_the_seed_spread_is_recorded_as_a_side_of_the_decision():
    seed = seed_record([0.5, 0.6, 0.5, 0.7], "refusal_rate", {"set": "heldout_en", "seed_count": 4})
    assert seed["status"] == "measured" and seed["n"] == 4
    assert seed["seed_sd_pp"] == 9.57 and not seed["reference_only"]
    assert seed["conditions"]["seed_count"] == 4
    assert "the spread between the 4 seeds" in seed["reason"]


def test_two_seeds_are_a_reference_value_not_a_distribution():
    seed = seed_record([0.5, 0.7], "refusal_rate")
    assert seed["status"] == "measured" and seed["seed_sd_pp"] == 14.14
    assert seed["reference_only"]
    assert "no degrees of freedom" in seed["reason"] and "reference value" in seed["reason"]


def test_a_single_seed_run_records_no_spread():
    seed = seed_record([0.5], "refusal_rate")
    assert seed["status"] == "unmeasured" and seed["n"] == 1
    assert seed["seed_sd_pp"] is None
    assert "does not print 0" in seed["reason"]

    # A metric the run never measured keeps the same shape as the unmeasured sides the record already uses
    # (issue #50).
    none = seed_record([], "refusal_rate")
    assert none["status"] == "unmeasured" and "not measured" in none["reason"]


def test_the_floor_names_the_side_that_decided():
    narrow = seed_record([0.05], "refusal_rate")
    floor, by = decision_floor(3.02, NOISE, narrow)
    assert floor == 3.02 and "sampling floor only" in by and "seed spread was not measured" in by

    wide = seed_record([0.5, 0.7], "refusal_rate")
    # The decision reads the unrounded side; the rounded field is what the record reports (issue #68).
    floor, by = decision_floor(3.02, NOISE, wide)
    assert round(floor, 2) == 14.14 and "measured seed spread is wider than the sampling floor" in by

    # The sampling side names both sides it read against when it is the wider one.
    floor, by = decision_floor(16.0, NOISE, wide)
    assert floor == 16.0 and "the sampling floor is wider than the measured seed spread" in by


def test_a_movement_has_to_clear_the_seed_side_too():
    seed = seed_record([0.02, 0.20], "refusal_rate")
    assert seed["seed_sd_pp"] == 12.73

    # The sampling side decided, the seed side did not, so the record cannot call the movement a difference.
    inside = difference_decision(9.0, True, NOISE, seed)
    assert inside["difference"] is False
    assert "read against the sampling side and the measured seed spread" in inside["reason"]
    assert "but not the measured seed spread" in inside["reason"]
    assert "steadier than the seeds were shown to be" in inside["reason"]

    # A movement equal to the spread is the spread, not a difference the run measured (issue #68).
    equal = difference_decision(12.727922, True, NOISE, seed)
    assert equal["difference"] is False

    cleared = difference_decision(16.0, True, NOISE, seed)
    assert cleared["difference"] is True
    assert "the sampling side and the measured seed spread" in cleared["reason"]

    # A reference value is named as one, so clearing it is not read as steadiness.
    reference = difference_decision(16.0, True, NOISE, seed_record([0.02, 0.20], "refusal_rate"))
    assert "(a reference value read on two runs)" in reference["reason"]

    # A movement the sampling side did not decide stays undecided whatever the seed side says.
    undecided = difference_decision(20.0, False, NOISE, seed)
    assert undecided["difference"] is False and "the sampling side did not decide" in undecided["reason"]

    # Without a seed side the record reads against the sampling side alone, as it did before issue #73.
    alone = difference_decision(9.0, True, NOISE)
    assert alone["difference"] is True and "seed" not in alone["reason"]


def test_a_ladder_row_is_read_against_the_wider_side():
    seed_values = [0.02, 0.20]
    row = gate_row(0.13, 200, 0.10, 1, 0.06, seed_values=seed_values)
    assert row["seed_spread"]["seed_sd_pp"] == 12.73
    # The gate movement clears the sampling floor but not the seed side, so the row is not decidable.
    assert row["decidable"] is False and row["status"] == "not decidable"
    assert "measured seed spread is wider than the sampling floor" in row["floor_decided_by"]
    assert row["movement_decidable"] is False and "seed spread" in row["movement_floor_decided_by"]

    # A row that clears both sides reads as a difference, and the floor still names the side that decided it.
    wider = gate_row(0.25, 200, 0.10, 1, 0.06, seed_values=seed_values)
    assert wider["decidable"] is True and wider["status"] == "failed"
    assert wider["movement_decidable"] is True
    assert "measured seed spread is wider than the sampling floor" in wider["floor_decided_by"]
    assert "measured seed spread is wider than the sampling floor" in wider["movement_floor_decided_by"]

    # A row read on one seed names the seed side as unmeasured instead of printing 0.
    single = gate_row(0.13, 200, 0.10, 1, 0.06, seed_values=[0.13])
    assert single["seed_spread"]["status"] == "unmeasured"
    assert single["floor_decided_by"] == "sampling floor only; the seed spread was not measured"


def test_decision_fields_records_the_seed_side_next_to_the_sampling_floor():
    d = decision_fields({"heldout_n": 40, "refusal_rate": 0.05}, 0.05,
                        seed_values=[0.05, 0.15, 0.02, 0.25])
    assert d["seed_spread"]["status"] == "measured" and d["seed_spread"]["seed_sd_pp"] == 10.44
    assert d["decision_floor_pp"] == 10.44
    assert "measured seed spread is wider than the sampling floor" in d["floor_decided_by"]

    # A run with no sibling seed runs keeps the side in the record with the reason.
    solo = decision_fields({"heldout_n": 40, "refusal_rate": 0.05}, 0.05, seed_values=[])
    assert solo["seed_spread"]["status"] == "unmeasured"
    assert "sampling floor only" in solo["floor_decided_by"]
    # The sampling side alone decides when the seed side measured nothing.
    assert solo["decision_floor_pp"] == 6.89


def test_seed_values_for_reads_the_runs_that_measured_the_same_thing(tmp_path):
    """A sweep writes one run dir per seed, so the spread is read on the dirs that share the parent and name a
    seed. The run itself is one of the seeds the spread is measured on."""
    runs = tmp_path / "runs"
    own = runs / "a-seed7"
    eval_dir(own, "refusal", {"heldout_n": 40, "refusal_rate": 0.05})
    for name, value in (("a-seed8", 0.10), ("a-seed12", 0.14)):
        eval_dir(runs / name, "refusal", {"heldout_n": 40, "refusal_rate": value})
    # The dirs are read in name order, so the record names the values it pooled.
    assert seed_values_for(own, "refusal", "refusal_rate") == [0.14, 0.05, 0.10]

    # A sibling that measured nothing is not a value of this measurement.
    eval_dir(runs / "a-seed13", "refusal", {"heldout_n": 40})
    (runs / "a-seed14" / "eval").mkdir(parents=True)
    assert seed_values_for(own, "refusal", "refusal_rate") == [0.14, 0.05, 0.10]

    # A run that stands alone measured no spread, and the record keeps the side named as unmeasured.
    solo = tmp_path / "solo" / "plain"
    eval_dir(solo, "refusal", {"heldout_n": 40, "refusal_rate": 0.05})
    assert seed_values_for(solo, "refusal", "refusal_rate") == []


def test_the_card_prints_the_seed_side_with_the_floor_it_was_read_against(tmp_path):
    runs = tmp_path / "runs"
    run_dir = runs / "a-seed7"
    init_manifest(run_dir, model="tiny", config="refusal")
    eval_dir(run_dir, "refusal", {"heldout_n": 200, "refusal_rate": 0.05})
    for name, value in (("a-seed8", 0.5), ("a-seed9", 0.7)):
        eval_dir(runs / name, "refusal", {"heldout_n": 200, "refusal_rate": value})

    # The seed side is wider than the sampling bound here, so the card prints it next to the bound and names
    # which of the two decided the floor.
    card = render_model_card(run_dir)
    assert "seed spread: measured on 3 seed run(s), 33.29 pp" in card
    assert ("decision floor 33.29 pp, decided by the measured seed spread is wider than the sampling floor"
            in card)

    # A run that recorded a single seed prints the side as unmeasured instead of dropping it or reading it as 0.
    solo = tmp_path / "solo" / "b-seed1"
    init_manifest(solo, model="tiny", config="refusal")
    eval_dir(solo, "refusal", {"heldout_n": 40, "refusal_rate": 0.05})
    card = render_model_card(solo)
    assert "seed spread: unmeasured on 1 seed run(s)" in card
    assert "sampling floor only; the seed spread was not measured" in card


def test_the_control_comparison_requires_the_seed_side_too():
    """The claim reads the arm against the base, and the seed side is part of that reading (issue #73)."""
    run = {"seed_spread": seed_record([0.02, 0.20], "refusal_rate")}
    sides = {"base": side(0.02, 1000), "arm": side(0.11, 1000), "random": side(0.03, 1000),
             "wrong_layer": side(0.02, 1000)}
    out = control_claim(sides, m_tests=5, run=run)
    arm = out["against_base"]["arm"]
    assert arm["seed_sd_pp"] == 12.73
    # The movement is above the corrected sampling floor but inside the seed spread, so it is not decidable.
    assert arm["decidable"] is False and "but not the measured seed spread" in arm["reason"]

    # A movement outside the seed spread is called a difference, and the reason names both sides.
    sides = {"base": side(0.02, 1000), "arm": side(0.16, 1000), "random": side(0.03, 1000),
             "wrong_layer": side(0.02, 1000)}
    out = control_claim(sides, m_tests=5, run=run)
    arm = out["against_base"]["arm"]
    assert arm["decidable"] is True and "and the measured seed spread" in arm["reason"]

    # A comparison that names no seed measurement keeps the side unmeasured rather than reading it as 0.
    out = control_claim(sides, m_tests=5, run={"seed_spread": seed_record([0.16], "refusal_rate")})
    arm = out["against_base"]["arm"]
    assert arm["decidable"] is True and "the run recorded one seed" in arm["reason"]
    assert arm["seed_sd_pp"] is None

def test_the_sweep_records_the_seed_side_next_to_the_sampling_floor(tmp_path, monkeypatch):
    """The sweep is the shape the proposal makes standard (3.2), so the run-to-run spread has to be readable
    from its record and not only from the table the card prints (issue #73)."""
    from ablator import cli

    monkeypatch.setattr(cli, "main", lambda cmd: 0)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    reports = tmp_path / "reports"
    runs = tmp_path / "runs" / "m"
    for name, rate in (("sweep-seed0", 0.05), ("sweep-seed1", 0.15), ("sweep-seed2", 0.02),
                       ("sweep-seed3", 0.25)):
        run_dir = runs / name
        init_manifest(run_dir, model="m", config="refusal")
        eval_dir(run_dir, "refusal", {"heldout_n": 200, "refusal_rate": rate,
                                      "generation_budget": 256, "scope": "answer_segment"})
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1,2,3",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(reports), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 0
    summary = json.loads((reports / "sweep-sweep.json").read_text(encoding="utf-8"))
    spread = summary["spread"]["refusal_rate"]
    assert spread["seed_spread"]["status"] == "measured" and spread["seed_spread"]["seed_sd_pp"] == 10.44
    assert spread["seed_spread"]["n"] == 4
    # The widest sampling floor inside a single measurement is 6.12 pp here, so the seed side decides.
    assert spread["floor_decided_by"] == "the measured seed spread is wider than the sampling floor"
    assert spread["decision_floor_pp"] == 10.44
    row = next(r for r in summary["runs"] if r.get("refusal_decision", {}).get("seed_spread"))
    assert row["refusal_decision"]["floor_decided_by"] == (
        "the measured seed spread is wider than the sampling floor")

    # A sweep that ran one seed recorded no spread, and the record says so instead of printing 0.
    solo_runs = tmp_path / "runs" / "solo"
    run_dir = solo_runs / "m" / "sweep-seed0"
    init_manifest(run_dir, model="m", config="refusal")
    eval_dir(run_dir, "refusal", {"heldout_n": 200, "refusal_rate": 0.05,
                                  "generation_budget": 256, "scope": "answer_segment"})
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0",
                                          "--runs-root", str(tmp_path / "runs" / "solo"),
                                          "--reports-dir", str(reports), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 0
    solo = json.loads((reports / "sweep-sweep.json").read_text(encoding="utf-8"))["spread"]["refusal_rate"]
    assert solo["seed_spread"]["status"] == "unmeasured" and solo["seed_spread"]["n"] == 1
    assert "sampling floor only" in solo["floor_decided_by"]
