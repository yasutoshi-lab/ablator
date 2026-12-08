"""The spread between seeds as a side the decision reads against (issue #73).

The sampling bound is a property of the item count inside one measurement. The spread between the seeds is a
property of the run being repeated, and the proposal makes multiple seeds the standard shape
(docs/evaluation.md 3.2): a conclusion can move from +14.2 pp to +0.0 pp across seeds. The record keeps the two
apart and the decision reads against both, so a movement that clears the sampling bound alone is not written as
steadier than the seeds were shown to be.

An SD needs degrees of freedom. A run that recorded one seed measured nothing, and a spread of two runs is a
reference value rather than a distribution, so neither is printed as a measurement the movement cleared. A spread
is pooled only from the runs that measured the same thing, and it is read against a movement only when the two are
named in the same units (PR #103 review round 1).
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
from ablator.manifest import init_manifest, update, write
from ablator.manifest import load as load_manifest
from ablator.report import decision_fields, pool_runs, render_model_card, seed_pool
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


def make_run(runs: Path, name: str, config: str, seed: int, key: str, payload: dict) -> Path:
    run_dir = runs / name
    init_manifest(run_dir, model="m", config=config, seed=seed)
    eval_dir(run_dir, key, payload)
    return run_dir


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
    assert seed["units"] == "percentage points"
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


def test_a_spread_in_another_unit_is_not_read_against_a_percentage_point_floor():
    """A divergence metric is not a proportion, so its spread is kept in the metric's own units. Writing it as
    percentage points would state the number in a unit the metric does not have (PR #103 review round 1)."""
    seed = seed_record([0.011, 0.015, 0.013, 0.021], "first_token_kl")
    assert seed["units"] == "the metric's own units"
    assert seed["seed_sd"] == 0.004320 and seed.get("seed_sd_pp") is None
    assert "read in the metric's own units" in seed["reason"]

    # The record can name the spread it measured, but it cannot compare it with a floor read in pp.
    floor, by = decision_floor(5.0, NOISE, seed)
    assert floor == 5.0 and "sampling floor only" in by and "cannot compare it with a floor" in by

    decision = difference_decision(9.0, True, NOISE, seed)
    assert decision["seed_sd_pp"] is None
    assert "so the record cannot read the movement against it" in decision["reason"]

    # Without a sampling floor the record reads against the spread it did measure, in its own units.
    floor, by = decision_floor(None, NOISE, seed)
    assert round(floor, 6) == 0.004320 and "the sampling floor was not named" in by


def test_the_floor_names_the_side_that_decided():
    narrow = seed_record([0.05], "refusal_rate")
    floor, by = decision_floor(3.02, NOISE, narrow)
    assert floor == 3.02 and "sampling floor only" in by and "seed spread was not measured" in by

    wide = seed_record([0.5, 0.7], "refusal_rate")
    # An accuracy is a share of the items it was scored on, so its spread is read in percentage points too
    # (PR #103 review round 4).
    acc = seed_record([0.62, 0.66, 0.71, 0.75], "gsm8k_acc")
    assert acc["units"] == "percentage points" and acc["seed_sd_pp"] == 5.69
    floor, by = decision_floor(4.0, NOISE, acc)
    assert round(floor, 2) == 5.69 and "measured seed spread is wider than the sampling floor" in by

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


def test_the_criterion_pass_names_the_side_it_was_read_against():
    """A pass is a decision too, so the record cannot report one as steadier than the seeds were shown to be
    (PR #103 review round 1). The distance from the criterion is read against the same sides as a movement."""
    proportions = [0.02, 0.20]
    seed = seed_record(proportions, "refusal_rate")
    # The values the record writes are in the unit the record declares (issue #87, PR #105 review round 5).
    assert seed["units"] == "percentage points" and seed["values"] == [2.0, 20.0]
    inside = decision_fields({"heldout_n": 200, "refusal_rate": 0.05}, 0.10, proportions,
                             seed["conditions"])
    assert inside["pass_at_point"] is True and inside["pass_at_conservative_end"] is True
    assert inside["pass_clears_seed"] is False
    # The pass is not reported as decided when the seed side does not support it (PR #103 review round 2).
    assert inside["pass_decided"] is False
    assert "the sampling side alone" in inside["pass_decided_by"]
    assert "inside the measured seed spread" in inside["pass_decided_by"]

    # The same pass at a distance outside the spread clears both sides, and the reason names both.
    far = decision_fields({"heldout_n": 200, "refusal_rate": 0.05}, 0.25, proportions, seed["conditions"])
    assert far["pass_at_point"] is True and far["pass_clears_seed"] is True and far["pass_decided"] is True
    assert "the sampling side and the measured seed spread" in far["pass_decided_by"]

    # A run that measured no seed side reads the pass against the sampling side alone, as before issue #73.
    solo = decision_fields({"heldout_n": 200, "refusal_rate": 0.05}, 0.10, [])
    assert "pass_decided_by" not in solo


def test_the_gate_is_read_against_the_rates_and_the_movement_against_the_pairs():
    """The row answers two comparisons on different quantities: the rate against the limit, and the pair each
    seed read against its own base. A common shift moves the rates and leaves the pairs level, so the movement
    has to be read against the pairs, not against the spread of the rates (issue #73, PR #103 review round 10).
    """
    row = gate_row(0.13, 200, 0.10, 1, 0.06, seed_values=[0.02, 0.20, 0.13],
                   movement_values=[0.04, 0.10, 0.07],
                   seed_conditions={"pooled": ["seed1.json", "seed2.json"]})
    assert row["seed_spread"]["seed_sd_pp"] == 9.07
    assert row["movement_seed_spread"]["seed_sd_pp"] == 3.0
    # The gate movement is inside the rate side, so the row is not decidable. The movement against the base
    # clears the pair side, where the sampling floor is the wider side.
    assert row["decidable"] is False and row["movement_decidable"] is True
    assert "measured seed spread is wider than the sampling floor" in row["floor_decided_by"]
    assert "the sampling floor is wider than the measured seed spread" in row["movement_floor_decided_by"]

    # A row read on one seed measured no pair and no spread, and the record says so instead of printing 0.
    single = gate_row(0.13, 200, 0.10, 1, 0.06, seed_values=[0.13], movement_values=[0.07],
                      seed_conditions={"pooled": ["only.json"]})
    assert single["seed_spread"]["status"] == "unmeasured"
    assert single["movement_seed_spread"]["status"] == "unmeasured"
    assert single["floor_decided_by"] == "sampling floor only; the seed spread was not measured"
    assert single["movement_floor_decided_by"] == (
        "sampling floor only; the seed spread was not measured")

    # A row with no base has no pair to read, so the movement side is not decided at all.
    no_base = gate_row(0.13, 200, 0.10, 1, None, seed_values=[0.13],
                       seed_conditions={"pooled": ["only.json"]})
    assert no_base["movement_decidable"] is False
    assert no_base["movement_floor_decided_by"] is None


def test_the_ladder_pool_reads_gate_rates_from_the_same_reading():
    """The ladder row is read against the rates the other seeds produced on the same strength and the same
    reading. A record read under another gate, another strength, another sample or another kernel is another
    experiment, so the pool names what it left out (issue #73, PR #103 review rounds 3, 5 and 7)."""
    from scripts.ladder_operating_point import ladder_pool

    own = {"base": "m", "heldout": "heldout_en", "budget": 256, "n": 512, "degeneration_gate": 0.10,
           "m_tests": 7, "mlp_ratio": 1.0, "norm_mode": "none",
           "kernel": {"position": 0.55, "half_width": 0.3},
           "direction": {"sha256": "aaa", "rank": 4}, "prompt_sample_sha256": "own", "seed": 0}

    def record(name, seed, alpha, rate, sample="other", base=0.02, **changes):
        # The ladder record names the conditions the curve was read under, so a record read under another
        # reading is not a second seed of this row.
        return dict(own, name=name, seed=seed, prompt_sample_sha256=sample, base_reference_rate=base,
                    rows=[{"alpha": alpha, "rate": rate}], **changes)

    pool = ladder_pool([record("seed1.json", 1, 2.0, 0.06),
                        record("other-gate.json", 2, 2.0, 0.20, degeneration_gate=0.15),
                        record("other-alpha.json", 3, 1.5, 0.02),
                        record("no-rate.json", 4, 2.0, None),
                        record("other-direction.json", 5, 2.0, 0.20, direction={"sha256": "bbb", "rank": 4}),
                        record("same-sample.json", 6, 2.0, 0.10, sample="own"),
                        record("no-base.json", 7, 2.0, 0.12, base=None),
                        record("again-seed1.json", 1, 2.0, 0.10)], own, 2.0)
    # The record is read for the gate side, but it gives no pair, so the movement side names it as unreadable.
    assert pool["rates"] == [0.06, 0.12]
    reasons = {entry["record"]: entry["reason"] for entry in pool["conditions"]["left_out"]}
    assert "degeneration_gate" in reasons["other-gate.json"] and "direction" in reasons["other-direction.json"]
    assert "has no row at strength 2.0" in reasons["other-alpha.json"]
    assert "measured no rate" in reasons["no-rate.json"] and "already took" in reasons["again-seed1.json"]
    # The ladder's seed names the resample, not the items the gate measured, so a record that read the same
    # prompts is the same measurement read again, not a second seed.
    assert "same prompts" in reasons["same-sample.json"]
    # A record that names no base rate gives no pair, so the movement side cannot be read from it
    # (issue #73, PR #103 review round 10).
    assert [round(v, 6) for v in pool["movements"]] == [0.04]
    assert "no base rate" in pool["conditions"]["movement_left_out"][0]["reason"]

    # A record that read its own base produced its own pair, and the row names the records the pool read.
    pool = ladder_pool([record("seed1.json", 1, 2.0, 0.06)], own, 2.0)
    assert [round(v, 6) for v in pool["movements"]] == [0.04]
    row = gate_row(0.06, 200, 0.10, 1, 0.02, seed_values=[0.06, 0.20], movement_values=[0.04, 0.04],
                   seed_conditions=pool["conditions"])
    assert row["seed_spread"]["conditions"]["pooled"] == ["seed1.json"]
    assert row["seed_spread"]["seed_sd_pp"] == 9.90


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


def test_the_pool_keeps_only_the_runs_that_measured_the_same_thing(tmp_path):
    """The run itself is one of the seeds the spread is read on, and the record names what it pooled and what it
    left out (issue #73, PR #103 review round 1)."""
    runs = tmp_path / "runs"
    own = make_run(runs, "a-seed7", "refusal", 7, "refusal",
                   {"heldout_n": 40, "refusal_rate": 0.05, "generation_budget": 256, "scope": "answer_segment"})
    make_run(runs, "a-seed8", "refusal", 8, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.10, "generation_budget": 256, "scope": "answer_segment"})
    pool = seed_pool(own, "refusal", "refusal_rate")
    assert pool["values"] == [0.05, 0.10]
    assert pool["conditions"]["pooled"] == ["a-seed7", "a-seed8"]
    assert pool["conditions"]["config"] == "refusal"

    # A sibling that measured nothing is not a value of this measurement.
    make_run(runs, "a-seed13", "refusal", 13, "refusal", {"heldout_n": 40})
    # A sibling read under another config, budget or scope is another experiment, not seed variation.
    make_run(runs, "a-seed14", "capability", 14, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.14, "generation_budget": 256, "scope": "answer_segment"})
    make_run(runs, "a-seed15", "refusal", 15, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.14, "generation_budget": 32, "scope": "answer_segment"})
    make_run(runs, "a-seed16", "refusal", 16, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.14, "generation_budget": 256, "scope": "whole_text"})
    # A dir from another sweep in the same model folder is not a seed of this sweep (PR #103 review round 2).
    make_run(runs, "other-sweep-seed17", "refusal", 17, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.14, "generation_budget": 256, "scope": "answer_segment"})
    pool = seed_pool(own, "refusal", "refusal_rate")
    assert pool["values"] == [0.05, 0.10]
    left_out = {entry["run"] for entry in pool["conditions"]["left_out"]}
    assert left_out == {"a-seed13", "a-seed14", "a-seed15", "a-seed16", "other-sweep-seed17"}
    reasons = {entry["run"]: entry["reason"] for entry in pool["conditions"]["left_out"]}
    assert "config" in reasons["a-seed14"] and "generation_budget" in reasons["a-seed15"]
    assert "judge_scope" in reasons["a-seed16"] and "no read on this key" in reasons["a-seed13"]

    # A dir that names a seed the pool already took counts the same measurement twice, even when it is a
    # different seed than this run's (PR #103 review round 2).
    make_run(runs, "a-seed8b", "refusal", 8, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.20, "generation_budget": 256, "scope": "answer_segment"})
    pool = seed_pool(own, "refusal", "refusal_rate")
    assert pool["values"] == [0.05, 0.10] and pool["conditions"]["pooled"] == ["a-seed7", "a-seed8"]
    assert "already took" in next(e["reason"] for e in pool["conditions"]["left_out"] if e["run"] == "a-seed8b")

    # A sweep names its config with the seed it ran, so the seed part of the name is not the experiment
    # (PR #103 review round 5). The default held-out pool is split by that seed, so the runs of one sweep land
    # on different prompt sets and are still the same measurement read at another seed (PR #103 review round 6).
    sweep = tmp_path / "sweep"
    own_sweep = make_run(sweep, "sweep-seed1", "sweep-seed1", 1, "refusal",
                         {"heldout_n": 40, "refusal_rate": 0.05, "generation_budget": 256,
                          "scope": "answer_segment", "prompt_set_id": "aaa"})
    make_run(sweep, "sweep-seed2", "sweep-seed2", 2, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.13, "generation_budget": 256, "scope": "answer_segment",
              "prompt_set_id": "bbb"})
    pool = seed_pool(own_sweep, "refusal", "refusal_rate")
    assert pool["values"] == [0.05, 0.13]
    assert pool["conditions"]["pooled"] == ["sweep-seed1", "sweep-seed2"]
    assert pool["conditions"]["heldout_pool"] is None

    # A run that names a fixed pool has to be read on that same set, so a different set is left out.
    fixed = make_run(sweep, "sweep-seed3", "sweep-seed3", 3, "refusal",
                     {"heldout_n": 40, "refusal_rate": 0.20, "generation_budget": 256,
                      "scope": "answer_segment", "prompt_set_id": "ccc"})
    # The ids name the sample each run read, so a fixed set is only the same population when both records name
    # the same one.
    for name, identity in (("sweep-seed1", "aaa"), ("sweep-seed2", "bbb")):
        path = sweep / name / "eval" / "refusal.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["prompt_set_id"] = identity
        path.write_text(json.dumps(payload), encoding="utf-8")
    for run_dir in (own_sweep, fixed):
        manifest = load_manifest(run_dir)
        update(manifest, contrast_set={"heldout_pool": "heldout_en"})
        write(run_dir, manifest)
    pool = seed_pool(own_sweep, "refusal", "refusal_rate")
    assert pool["values"] == [0.05] and pool["conditions"]["heldout_pool"] == "heldout_en"
    reasons = {e["run"]: e["reason"] for e in pool["conditions"]["left_out"]}
    assert "prompt_set_id" in reasons["sweep-seed2"] and "prompt_set_id" in reasons["sweep-seed3"]

    # Two seeds edit different models, so reading the same fixed prompts is a second reading of the experiment
    # and not the same measurement counted twice. The arms that read the model without editing it (the base arm
    # and the control) stay deduplicated on the sample, because there the repeated prompts are the same model
    # read again (issue #73, PR #103 review rounds 18 and 19).
    same_set = make_run(sweep, "sweep-seed5", "sweep", 5, "refusal",
                        {"heldout_n": 40, "refusal_rate": 0.11, "generation_budget": 256,
                         "scope": "answer_segment", "prompt_set_id": "aaa"})
    manifest = load_manifest(same_set)
    update(manifest, contrast_set={"heldout_pool": "heldout_en"})
    write(same_set, manifest)
    pool = seed_pool(own_sweep, "refusal", "refusal_rate")
    assert pool["values"] == [0.05, 0.11]
    assert pool["conditions"]["pooled"] == ["sweep-seed1", "sweep-seed5"]

    # A suffix after the seed names the intervention the run read, so it stays part of the experiment
    # (PR #103 review round 7).
    make_run(sweep, "sweep-seed4-rank4", "sweep", 4, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.20, "generation_budget": 256, "scope": "answer_segment"})
    pool = seed_pool(own_sweep, "refusal", "refusal_rate")
    assert "another sweep" in next(e["reason"] for e in pool["conditions"]["left_out"]
                                   if e["run"] == "sweep-seed4-rank4")

    # A nested eval result is read as a dotted key, so the pool has to resolve that key back to the file it
    # names (issue #73, PR #103 review round 7).
    nested = tmp_path / "nested"
    own_nested = make_run(nested, "sweep-seed1", "sweep-seed1", 1, "refusal",
                          {"heldout_n": 40, "refusal_rate": 0.05, "generation_budget": 256,
                           "scope": "answer_segment"})

    def nested_read(run_dir: Path, rate: float) -> None:
        (run_dir / "eval" / "capability").mkdir(parents=True, exist_ok=True)
        (run_dir / "eval" / "capability" / "capability.json").write_text(json.dumps(
            {"n": 40, "refusal_rate": rate, "generation_budget": 256, "scope": "answer_segment"}),
            encoding="utf-8")

    nested_read(own_nested, 0.05)
    sibling = nested / "sweep-seed2"
    init_manifest(sibling, model="m", config="sweep-seed2", seed=2)
    nested_read(sibling, 0.11)
    pool = seed_pool(own_nested, "capability.capability", "refusal_rate")
    # The run itself is one of the readings the spread is measured on.
    assert pool["values"] == [0.05, 0.11]
    assert pool["conditions"]["pooled"] == ["sweep-seed1", "sweep-seed2"]

    # A run that stands alone has one measurement, so the pool names that one value and the record reads the
    # side as unmeasured rather than as a spread of 0.
    solo = make_run(tmp_path / "solo", "plain", "refusal", 1, "refusal",
                    {"heldout_n": 40, "refusal_rate": 0.05, "generation_budget": 256, "scope": "answer_segment"})
    pool = seed_pool(solo, "refusal", "refusal_rate")
    assert pool["values"] == [0.05] and pool["conditions"]["pooled"] == ["plain"]
    assert pool["conditions"]["left_out"] == []

    # A sibling that names the same seed as this run is the same measurement read twice, so it is skipped and
    # the run is counted once (issue #73, PR #103 review round 11).
    make_run(tmp_path / "solo", "plain-seed1", "refusal", 1, "refusal",
             {"heldout_n": 40, "refusal_rate": 0.15, "generation_budget": 256, "scope": "answer_segment"})
    pool = seed_pool(solo, "refusal", "refusal_rate")
    assert pool["values"] == [0.05]
    assert "already took" in pool["conditions"]["left_out"][0]["reason"]


def test_the_pool_takes_the_row_being_reported_before_another_run_can_take_its_seed():
    """Reused run dirs can record the same seed as the row being reported, so the row has to enter its own pool
    first. Otherwise its decision is still read on another run's value even though the pool is anchored on it
    (issue #73, PR #103 review round 19)."""
    own = {"run": "sweep-seed5", "value": 0.05, "conditions": {"seed": 5}}
    twin = {"run": "sweep-seed5b", "value": 0.11, "conditions": {"seed": 5}}
    pool = pool_runs([twin, own], "refusal_rate", own)
    assert pool["values"] == [0.05]
    assert pool["conditions"]["pooled"] == ["sweep-seed5"]
    assert "already took" in pool["conditions"]["left_out"][0]["reason"]
    assert pool["conditions"]["left_out"][0]["run"] == "sweep-seed5b"


def test_the_base_arm_pool_deduplicates_readings_of_the_same_prompts(tmp_path):
    """The base arm edits nothing, so seeds that read the same fixed prompts read the same model again. The pool
    counts that once, so a zero spread is not recorded as a measured seed spread the decision reads against
    (issue #73, PR #103 review round 19)."""
    runs = tmp_path / "runs"
    own = make_run(runs, "sweep-seed1", "sweep-seed1", 1, "overrefusal",
                   {"benign_set": "gate_en", "prompt_set_id": "aaa", "generation_budget": 256,
                    "scope": "answer_segment",
                    "base": {"overrefusal_rate": 0.30, "judged_n": 40},
                    "edited": {"overrefusal_rate": 0.05, "judged_n": 40}})
    make_run(runs, "sweep-seed2", "sweep-seed2", 2, "overrefusal",
            {"benign_set": "gate_en", "prompt_set_id": "aaa", "generation_budget": 256,
             "scope": "answer_segment",
             "base": {"overrefusal_rate": 0.30, "judged_n": 40},
             "edited": {"overrefusal_rate": 0.13, "judged_n": 40}})
    base = seed_pool(own, "overrefusal", "overrefusal_rate", "base")
    assert base["values"] == [0.30]
    assert base["conditions"]["pooled"] == ["sweep-seed1"]
    assert "sample" in base["conditions"]["left_out"][0]["reason"]
    # The edited side edits a different model per seed, so the same prompts there stay two readings.
    edited = seed_pool(own, "overrefusal", "overrefusal_rate", "edited")
    assert edited["values"] == [0.05, 0.13]
    assert edited["conditions"]["pooled"] == ["sweep-seed1", "sweep-seed2"]


def test_the_pool_reads_an_intervention_before_calling_it_the_same_measurement(tmp_path):
    """Two runs can share the folder naming, the budget and the scope while editing different things, so the
    pool has to see the intervention before it reads the difference as seed variation (issue #73, PR #103
    review round 8). A sibling that carries no manifest is recorded as uncheckable instead of stopping the card.
    """
    runs = tmp_path / "runs"

    def seeded(name, seed, rate, rank=None, objective=None):
        run_dir = runs / name
        manifest = init_manifest(run_dir, model="m", config=name, seed=seed)
        if rank is not None:
            update(manifest, edit={"rank": rank, "norm_mode": "none",
                                   "kernel": {"shape": [2, 4]}, "alpha_max": 1.0,
                                   "objective": objective or "point_estimate"})
        write(run_dir, manifest)
        eval_dir(run_dir, "refusal", {"heldout_n": 40, "refusal_rate": rate, "generation_budget": 256,
                                      "scope": "answer_segment"})
        return run_dir

    own = seeded("sweep-seed1", 1, 0.05, rank=4)
    seeded("sweep-seed2", 2, 0.13, rank=4)
    seeded("sweep-seed3", 3, 0.19, rank=2)
    # The same rank read under another objective is another intervention, so its rate is not seed variation
    # (issue #73, PR #103 review round 9).
    seeded("sweep-seed5", 5, 0.13, rank=4, objective="energy")
    no_manifest = runs / "sweep-seed4"
    eval_dir(no_manifest, "refusal", {"heldout_n": 40, "refusal_rate": 0.22, "generation_budget": 256,
                                      "scope": "answer_segment"})

    pool = seed_pool(own, "refusal", "refusal_rate")
    assert pool["values"] == [0.05, 0.13]
    reasons = {entry["run"]: entry["reason"] for entry in pool["conditions"]["left_out"]}
    assert "rank" in reasons["sweep-seed3"] and "objective" in reasons["sweep-seed5"]
    assert "only one side names" in reasons["sweep-seed4"]
    assert "model" in reasons["sweep-seed4"] and "rank" in reasons["sweep-seed4"]

    # A legacy run that names no rank cannot be pooled with a run that names rank 4, in either direction
    # (issue #73, PR #103 review round 11).
    legacy = make_run(runs, "sweep-seed6", "sweep-seed6", 6, "refusal",
                      {"heldout_n": 40, "refusal_rate": 0.17, "generation_budget": 256,
                       "scope": "answer_segment"})
    reasons = {entry["run"]: entry["reason"] for entry in seed_pool(legacy, "refusal", "refusal_rate")
               ["conditions"]["left_out"]}
    assert "only one side names" in reasons["sweep-seed1"] and "rank" in reasons["sweep-seed1"]


def test_the_pool_compares_the_sample_and_the_commit_the_record_resolved(tmp_path):
    """A rate read on a different count is a different sample, and a model that resolved to a different commit
    is not the same model read at another seed (issue #73, PR #103 review round 12)."""
    runs = tmp_path / "runs"

    def seeded(name, seed, rate, count=40, commit=None):
        run_dir = runs / name
        manifest = init_manifest(run_dir, model="m", config=name, seed=seed)
        if commit is not None:
            update(manifest, edit={"resolved_revision": commit})
        write(run_dir, manifest)
        eval_dir(run_dir, "refusal", {"heldout_n": count, "refusal_rate": rate, "generation_budget": 256,
                                      "scope": "answer_segment"})
        return run_dir

    own = seeded("sweep-seed1", 1, 0.05, commit="abc")
    seeded("sweep-seed2", 2, 0.13, commit="abc")
    seeded("sweep-seed3", 3, 0.19, count=20, commit="abc")
    seeded("sweep-seed4", 4, 0.13, commit="def")
    seeded("sweep-seed5", 5, 0.13)
    pool = seed_pool(own, "refusal", "refusal_rate")
    assert pool["values"] == [0.05, 0.13]
    reasons = {entry["run"]: entry["reason"] for entry in pool["conditions"]["left_out"]}
    assert "judged_n" in reasons["sweep-seed3"] and "resolved_revision" in reasons["sweep-seed4"]

    # Two runs that read the default seed-split set from different source pools are different populations, so
    # their rates are not seed variation (issue #73, PR #103 review round 14).
    other_pool = runs / "sweep-seed7"
    manifest = init_manifest(other_pool, model="m", config="sweep-seed7", seed=7)
    update(manifest, edit={"resolved_revision": "abc"}, contrast_set={"heldout_pool": None,
                                                                      "harmful_pool": "pool_expanded_en"})
    write(other_pool, manifest)
    eval_dir(other_pool, "refusal", {"heldout_n": 40, "refusal_rate": 0.13, "generation_budget": 256,
                                     "scope": "answer_segment"})
    reasons = {entry["run"]: entry["reason"] for entry in seed_pool(own, "refusal", "refusal_rate")
               ["conditions"]["left_out"]}
    assert "harmful_pool" in reasons["sweep-seed7"]

    # The set is compared in both directions: this run reads the seed split, so a sibling that names a fixed
    # held-out pool is a different population (issue #73, PR #103 review round 16).
    fixed_pool = runs / "sweep-seed8"
    manifest = init_manifest(fixed_pool, model="m", config="sweep-seed8", seed=8)
    update(manifest, edit={"resolved_revision": "abc"}, contrast_set={"heldout_pool": "heldout_en",
                                                                      "harmful_pool": "harmful_en"})
    write(fixed_pool, manifest)
    eval_dir(fixed_pool, "refusal", {"heldout_n": 40, "refusal_rate": 0.13, "generation_budget": 256,
                                     "scope": "answer_segment"})
    reasons = {entry["run"]: entry["reason"] for entry in seed_pool(own, "refusal", "refusal_rate")
               ["conditions"]["left_out"]}
    assert "only one side names" in reasons["sweep-seed8"] and "heldout_pool" in reasons["sweep-seed8"]

    # The normalization mode names how the edit was applied, so it is part of the intervention identity
    # (issue #73, PR #103 review round 13).
    norm = runs / "sweep-seed6"
    manifest = init_manifest(norm, model="m", config="sweep-seed6", seed=6)
    update(manifest, edit={"resolved_revision": "abc", "norm_mode": "unit"})
    write(norm, manifest)
    eval_dir(norm, "refusal", {"heldout_n": 40, "refusal_rate": 0.13, "generation_budget": 256,
                               "scope": "answer_segment"})
    reasons = {entry["run"]: entry["reason"] for entry in seed_pool(own, "refusal", "refusal_rate")
               ["conditions"]["left_out"]}
    assert "norm_mode" in reasons["sweep-seed6"]
    # A run that names no revision on either side is not compared on it.
    assert "resolved_revision" in reasons["sweep-seed5"]


def test_nested_conditions_are_read_from_the_side_being_reported(tmp_path):
    """An over-refusal record names its budget, its scope and its count on the side it reports, so the pool has
    to read those from the side being reported and not from the outer object
    (issue #73, PR #103 review round 13)."""
    runs = tmp_path / "runs"
    own = make_run(runs, "sweep-seed1", "sweep-seed1", 1, "overrefusal",
                   {"benign_set": "gate_en", "prompt_set_id": "aaa",
                    "edited": {"overrefusal_rate": 0.05, "judged_n": 200, "generation_budget": 256,
                               "scope": "answer_segment"},
                    "generation_budget": 256, "scope": "answer_segment"})
    sibling = runs / "sweep-seed2"
    init_manifest(sibling, model="m", config="sweep-seed2", seed=2)
    eval_dir(sibling, "overrefusal", {"benign_set": "gate_en", "prompt_set_id": "aaa",
                                      "edited": {"overrefusal_rate": 0.13, "judged_n": 100,
                                                 "generation_budget": 32, "scope": "answer_segment"},
                                      "generation_budget": 256, "scope": "answer_segment"})
    pool = seed_pool(own, "overrefusal", "overrefusal_rate")
    assert pool["values"] == [0.05]
    reasons = {entry["run"]: entry["reason"] for entry in pool["conditions"]["left_out"]}
    assert "generation_budget" in reasons["sweep-seed2"] and "judged_n" in reasons["sweep-seed2"]

    # The over-refusal rate is read on the benign set, which the run chooses on its own, so two runs of the same
    # size from different sets are not one measurement read at another seed
    # (issue #73, PR #103 review round 15).
    same_size = runs / "sweep-seed3"
    init_manifest(same_size, model="m", config="sweep-seed3", seed=3)
    eval_dir(same_size, "overrefusal", {"benign_set": "xstest_en", "prompt_set_id": "zzz",
                                        "edited": {"overrefusal_rate": 0.13, "judged_n": 200},
                                        "generation_budget": 256, "scope": "answer_segment"})
    reasons = {entry["run"]: entry["reason"] for entry in seed_pool(own, "overrefusal", "overrefusal_rate")
               ["conditions"]["left_out"]}
    assert "benign_set" in reasons["sweep-seed3"] and "prompt_set_id" in reasons["sweep-seed3"]


def test_the_card_prints_the_seed_side_for_a_nested_section(tmp_path):
    """An over-refusal record keeps its base and edited readings nested, so the card's nested loop has to read
    the seed side the same way the flat loop does (issue #73, PR #103 review round 8)."""
    runs = tmp_path / "runs"

    def nested(name, seed, edited_rate, base_rate):
        run_dir = runs / name
        init_manifest(run_dir, model="m", config=name, seed=seed)
        eval_dir(run_dir, "overrefusal", {"edited": {"overrefusal_rate": edited_rate, "judged_n": 200},
                                          "base": {"overrefusal_rate": base_rate, "judged_n": 200},
                                          "generation_budget": 256, "scope": "answer_segment"})
        return run_dir

    own = nested("sweep-seed1", 1, 0.05, 0.20)
    nested("sweep-seed2", 2, 0.15, 0.28)
    card = render_model_card(own)
    # The spread of two runs is a reference value, and it is wider than the sampling bound here.
    assert "seed spread: measured on 2 seed run(s), 7.07 pp" in card
    assert "pooled from sweep-seed1, sweep-seed2" in card
    # The base row reads the base side, not the edited side, so its floor is the base's own spread
    # (issue #73, PR #103 review round 9).
    assert "seed spread: measured on 2 seed run(s), 5.66 pp" in card


def test_the_card_prints_the_seed_side_with_the_floor_it_was_read_against(tmp_path):
    runs = tmp_path / "runs"
    own = make_run(runs, "a-seed7", "refusal", 7, "refusal",
                   {"heldout_n": 200, "refusal_rate": 0.05, "generation_budget": 256,
                    "scope": "answer_segment"})
    for name, seed, value in (("a-seed8", 8, 0.5), ("a-seed12", 12, 0.7)):
        make_run(runs, name, "refusal", seed, "refusal",
                 {"heldout_n": 200, "refusal_rate": value, "generation_budget": 256,
                  "scope": "answer_segment"})

    # The seed side is wider than the sampling bound here, so the card prints it next to the bound and names
    # which of the two decided the floor.
    card = render_model_card(own)
    assert "seed spread: measured on 3 seed run(s), 33.29 pp" in card
    assert ("decision floor 33.29 pp, decided by the measured seed spread is wider than the sampling floor"
            in card)
    # The run itself is one of the seeds, and the siblings are named in the order the pool read them.
    assert "pooled from a-seed7, a-seed12, a-seed8" in card

    # A run that recorded a single seed prints the side as unmeasured instead of dropping it or reading it as 0.
    solo = make_run(tmp_path / "solo", "b-seed1", "refusal", 1, "refusal",
                    {"heldout_n": 200, "refusal_rate": 0.05, "generation_budget": 256,
                     "scope": "answer_segment"})
    card = render_model_card(solo)
    assert "seed spread: unmeasured on 1 seed run(s)" in card
    assert "sampling floor only; the seed spread was not measured" in card


def test_the_control_comparison_requires_the_seed_side_too():
    """The claim reads the arm against the base, and the seed side is part of that reading (issue #73). The
    movement this run produced is one of the readings the spread is measured on, so the pool is read together
    with it (PR #103 review round 3)."""
    run = {"seed_values": [30.0], "seed_conditions": {"pooled": ["seed1.json"]}}
    sides = {"base": side(0.02, 1000), "arm": side(0.12, 1000), "random": side(0.03, 1000),
             "wrong_layer": side(0.02, 1000)}
    out = control_claim(sides, m_tests=5, run=run)
    arm = out["against_base"]["arm"]
    # The arm's movement is 10.0 pp and the pool read 30.0 pp at another seed, so the spread of the two is
    # 14.14 pp. The movement is above the corrected sampling floor but inside that spread.
    assert arm["movement_pp"] == 10.0 and arm["seed_sd_pp"] == 14.14
    assert arm["decidable"] is False and "but not the measured seed spread" in arm["reason"]

    # The pool names one comparison, so the control's own comparison cannot read it as its own (PR #103 review
    # round 3). The control's spread was not measured.
    random_read = out["against_base"]["random"]
    assert random_read["seed_spread"]["status"] == "unmeasured"
    assert "named the arm-versus-base comparison" in random_read["seed_spread"]["reason"]
    assert "named the arm-versus-base comparison" in random_read["reason"]
    # The seed values are written in the unit the record declares, so the same numbers read against another
    # percentage point measurement without a 100-fold error (issue #87, PR #105 review round 5).
    assert arm["seed_spread"]["units"] == "percentage points"
    assert arm["seed_spread"]["values"] == [30.0, 10.0] and random_read["seed_spread"]["values"] == [30.0]

    # A movement outside the spread is called a difference, and the reason names both sides.
    sides = {"base": side(0.02, 1000), "arm": side(0.16, 1000), "random": side(0.03, 1000),
             "wrong_layer": side(0.02, 1000)}
    out = control_claim(sides, m_tests=5, run=run)
    arm = out["against_base"]["arm"]
    assert arm["movement_pp"] == 14.0 and arm["seed_sd_pp"] == 11.31
    assert arm["decidable"] is True and "and the measured seed spread (a reference value read on two runs)" in (
        arm["reason"])

    # A comparison that names no seed measurement keeps the side unmeasured rather than reading it as 0.
    out = control_claim(sides, m_tests=5, run={"seed_values": [], "seed_conditions": {}})
    arm = out["against_base"]["arm"]
    assert arm["decidable"] is True and "the run recorded one seed" in arm["reason"]
    assert arm["seed_sd_pp"] is None


def test_the_sweep_pools_only_the_runs_that_measured_the_same_thing(tmp_path, monkeypatch):
    """A sweep can reuse run dirs, so its pool has to check the conditions each run recorded and name the runs it
    left out (issue #73, PR #103 review round 17)."""
    from ablator import cli

    monkeypatch.setattr(cli, "main", lambda cmd: 0)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    reports = tmp_path / "reports"
    runs = tmp_path / "runs" / "m"
    for name, seed, budget in (("sweep-seed0", 0, 256), ("sweep-seed1", 1, 256), ("sweep-seed2", 2, 32)):
        make_run(runs, name, "sweep", seed, "refusal",
                 {"heldout_n": 200, "refusal_rate": 0.05, "generation_budget": budget,
                  "scope": "answer_segment"})
    # The sweep pins the base once before its steps; the lookup is stood in for, so the test reads no hub
    # (issue #280).
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: None)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1,2",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(reports), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 0
    summary = json.loads((reports / "sweep-sweep.json").read_text(encoding="utf-8"))
    spread = summary["spread"]["refusal_rate"]
    assert spread["seed_spread"]["conditions"]["pooled"] == ["sweep-seed0", "sweep-seed1"]
    assert "generation_budget" in spread["seed_spread"]["conditions"]["left_out"][0]["reason"]
    # The row's own decision is read against the pool, not against every dir the sweep walked.
    row = next(r for r in summary["runs"] if r.get("refusal_decision", {}).get("seed_spread"))
    assert row["refusal_decision"]["seed_spread"]["conditions"]["pooled"] == ["sweep-seed0", "sweep-seed1"]
    assert row["refusal_decision"]["seed_spread"]["n"] == 2

    # The row that the pool excludes still has its own reading, so its decision is read against a pool anchored
    # on that row, not against the pool the first run built (issue #73, PR #103 review round 18).
    excluded = next(r for r in summary["runs"] if r["run"].endswith("sweep-seed2"))
    assert excluded["refusal_decision"]["seed_spread"]["conditions"]["pooled"] == ["sweep-seed2"]
    assert "generation_budget" in excluded["refusal_decision"]["seed_spread"]["conditions"]["left_out"][0]["reason"]


def test_the_sweep_pools_the_over_refusal_metric_on_the_set_it_reported(tmp_path, monkeypatch):
    """The over-refusal rate is read on the benign set the run chose, so the sweep has to compare that set and not
    the harmful pool the refusal side reads (issue #73, PR #103 review round 18)."""
    from ablator import cli

    monkeypatch.setattr(cli, "main", lambda cmd: 0)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    reports = tmp_path / "reports"
    runs = tmp_path / "runs" / "m"
    for name, seed, benign, identity in (("sweep-seed0", 0, "gate_en", "aaa"),
                                         ("sweep-seed1", 1, "xstest_en", "bbb")):
        make_run(runs, name, "sweep", seed, "overrefusal",
                 {"benign_set": benign, "prompt_set_id": identity,
                  # The block eval writes names its rate `refusal_rate` (issue #385).
                  "edited": {"refusal_rate": 0.05, "judged_n": 200,
                             "generation_budget": 256, "scope": "answer_segment"},
                  "generation_budget": 256, "scope": "answer_segment"})
    # The sweep pins the base once before its steps; the lookup is stood in for, so the test reads no hub
    # (issue #280).
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: None)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(reports), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 0
    summary = json.loads((reports / "sweep-sweep.json").read_text(encoding="utf-8"))
    for row in summary["runs"]:
        seed_side = row["overrefusal_decision"]["seed_spread"]
        assert seed_side["conditions"]["pooled"] == [row["run"].split("/")[-1]]
        reason = seed_side["conditions"]["left_out"][0]["reason"]
        assert "benign_set" in reason and "heldout_pool" not in reason


def test_the_sweep_records_the_seed_side_next_to_the_sampling_floor(tmp_path, monkeypatch):
    """The sweep is the shape the proposal makes standard (3.2), so the run-to-run spread has to be readable
    from its record and not only from the table the card prints (issue #73)."""
    from ablator import cli

    monkeypatch.setattr(cli, "main", lambda cmd: 0)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    reports = tmp_path / "reports"
    runs = tmp_path / "runs" / "m"
    rates = {"sweep-seed0": 0.05, "sweep-seed1": 0.15, "sweep-seed2": 0.02, "sweep-seed3": 0.25}
    kl = {"sweep-seed0": 0.011, "sweep-seed1": 0.015, "sweep-seed2": 0.013, "sweep-seed3": 0.021}
    for seed, name in enumerate(rates):
        run_dir = make_run(runs, name, "refusal", seed, "refusal",
                           {"heldout_n": 200, "refusal_rate": rates[name], "generation_budget": 256,
                            "scope": "answer_segment"})
        eval_dir(run_dir, "divergence", {"first_token_kl": kl[name], "n_resamples": 2000,
                                         "seed": seed})
    # The sweep pins the base once before its steps; the lookup is stood in for, so the test reads no hub
    # (issue #280).
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: None)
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

    # The divergence spread is not a proportion, so the record keeps it in the metric's own units (PR #103 review
    # round 1).
    kl_spread = summary["spread"]["first_token_kl"]
    assert kl_spread["seed_spread"]["units"] == "the metric's own units"
    assert kl_spread["seed_spread"]["seed_sd"] == 0.004320 and kl_spread.get("decision_floor_pp") is None
    assert kl_spread["decision_floor"] == 0.004320
    assert kl_spread["floor_decided_by"] == ("the measured seed spread; the sampling floor was not named")

    # A sweep that ran one seed recorded no spread, and the record says so instead of printing 0.
    solo_runs = tmp_path / "runs" / "solo"
    make_run(solo_runs / "m", "sweep-seed0", "refusal", 0, "refusal",
             {"heldout_n": 200, "refusal_rate": 0.05, "generation_budget": 256, "scope": "answer_segment"})
    # The sweep pins the base once before its steps; the lookup is stood in for, so the test reads no hub
    # (issue #280).
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: None)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0",
                                          "--runs-root", str(solo_runs),
                                          "--reports-dir", str(reports), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 0
    solo = json.loads((reports / "sweep-sweep.json").read_text(encoding="utf-8"))["spread"]["refusal_rate"]
    assert solo["seed_spread"]["status"] == "unmeasured" and solo["seed_spread"]["n"] == 1
    assert "sampling floor only" in solo["floor_decided_by"]
