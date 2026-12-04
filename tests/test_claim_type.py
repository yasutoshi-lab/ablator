"""The record names which side of the direction claim the run measured (issue #70).

The arm comparison reads the removal side: the behaviour goes when the direction is taken out of the weights.
That the same direction makes the behaviour appear when it is put back in at the same alpha is a different
measurement, and a run that ran no addition arm cannot claim it. The record keeps the two sides apart, names the
hypothesis each side answers rather than an outcome, and leaves a side it read nothing on as unmeasured, in the
same shape issue #50 uses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.cli import main
from ablator.manifest import init_manifest, load, update, write
from ablator.report import claim_types, load_eval_results, render_model_card


def _event(manifest: dict, event: str, time: str, **details) -> dict:
    """An event with the time the record gave it, so the order can be read back (issue #70, review round 6)."""
    entry = {"time": time, "event": event, "status": "ok"}
    if details:
        entry["details"] = details
    manifest.setdefault("events", []).append(entry)
    return entry


def _eval(manifest: dict, run_dir: Path, arm: str | None = None, time: str = "2026-11-30T01:00:00+00:00",
          sections: tuple[str, ...] = ("refusal",), source: str = "reconstruction",
          writer_position: int | None = None, artifact_arm: str | None = None,
          reproduced: bool | None = True, verified_base: bool = True) -> None:
    """The refusal record, and the event that wrote it.

    `cmd_evaluate` puts the edited model's result at the top level and nests only the base, so the fixture writes
    that shape (issue #70, review round 4). The event names the source the edited side was read from, which is
    the artifact when one existed and the reconstruction otherwise (issue #70, review round 11).
    """
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    record = {"arm": arm, "weights_source": source,
              "events_before": writer_position if writer_position is not None else len(manifest["events"]),
              "artifact_arm": artifact_arm, "reproduced_recorded_edit": reproduced,
              "verified_base": verified_base}
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "refusal_rate": 0.1, "judged_n": 10, "measured_by": record}, ensure_ascii=False), encoding="utf-8")
    _event(manifest, "eval", time, arm=arm, sections=sorted(sections), resumed_sections=[])


def _run(tmp_path: Path, op: str = "removal", arm: str = "ours", behavioural: bool = True) -> Path:
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": arm, "op": op})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm=arm, op=op)
    if behavioural:
        _eval(manifest, run_dir, arm=arm)
    write(run_dir, manifest)
    return run_dir


def test_the_card_names_the_hypothesis_the_side_tests(tmp_path):
    """The card does not print the claim as an observed outcome. A removal arm answers the necessity hypothesis,
    and the card names the hypothesis next to the reading that answers it (issue #70)."""
    run_dir = _run(tmp_path)
    kinds = claim_types(load(run_dir), evals=load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"
    assert kinds["necessity"]["op"] == "removal" and kinds["necessity"]["arm"] == "ours"
    assert kinds["sufficiency"]["status"] == "unmeasured"
    assert "cannot say the direction is sufficient" in kinds["sufficiency"]["reason"]

    card = render_model_card(run_dir)
    assert "Claim type this run measured (issue #70)" in card
    assert "the hypothesis this side tests: the behaviour goes when the direction is taken out" in card
    assert ("the reading it answers: arm `ours` 0.1 on 10 judged against base 0.9 on 10 judged, the edited "
            "result at the top level of the record") in card
    assert "- **sufficiency**: unmeasured" in card


def test_an_operation_alone_is_not_read_as_an_outcome(tmp_path):
    """A run that edited the weights but evaluated nothing cannot say what happened to the behaviour. The
    operation is not the measurement the hypothesis is answered with (issue #70, review round 3)."""
    run_dir = _run(tmp_path, behavioural=False)
    kinds = claim_types(load(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "no behavioural reading" in kinds["necessity"]["reason"]
    assert not any(isinstance(value, float) for value in kinds["necessity"].values())
    assert "issue #50" in render_model_card(run_dir)


def test_a_report_for_an_arm_with_no_record_of_its_own_borrows_nothing(tmp_path):
    """`report --arm` falls back to the top-level block when the arm has no event of its own, and that block is
    another call's record. Naming the claim type from it would attribute a measurement to an arm that never ran
    (issue #70, review round 3)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "new", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="new", op="removal")
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir), "old")
    assert all(kinds[side]["status"] == "unmeasured" for side in ("necessity", "sufficiency"))
    assert "no edit event for arm `old`" in kinds["necessity"]["reason"]


def test_a_multi_arm_run_does_not_answer_a_claim_with_another_arm_s_rate(tmp_path):
    """`eval/refusal.json` holds only the most recently written evaluation. After evaluating arm B, reporting arm
    A cannot read B's top-level rate as A's measurement (issue #70, review round 5)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm="B")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "written by arm `B`" in kinds["necessity"]["reason"]
    assert kinds["necessity"]["arm"] == "A"

    kinds = claim_types(load(run_dir), "B", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "B"


def test_an_evaluation_that_named_no_arm_is_not_attributed_to_an_arm(tmp_path):
    """An `eval` call without `--arm` names no arm, and the record cannot establish which arm produced the rate it
    wrote. With more than one arm in the record, the reading stays unmeasured (issue #49, issue #70, review
    round 6)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "A", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm=None)
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "named no arm while the record held more than one edit when it ran" in kinds["necessity"]["reason"]


def test_the_reading_is_attributed_to_the_event_that_computed_the_section(tmp_path):
    """A later call can resume the refusal section without measuring it, so its event names a different arm. The
    reading belongs to the event that computed the section (issue #70, review round 6)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "A", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _eval(manifest, run_dir, arm="A", time="2026-11-30T00:20:00+00:00")
    _event(manifest, "eval", "2026-11-30T00:30:00+00:00", arm="B", sections=[],
           resumed_sections=["refusal"], weights_source="reconstruction")
    write(run_dir, manifest)

    # The producer is the event that computed the section, and the edit current at that time was A's, so the
    # later call that only resumed the section does not move the reading to arm B (issue #70, review rounds 6
    # and 8).
    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "A"
    assert kinds["sufficiency"]["status"] == "unmeasured"


def test_a_reading_that_predates_the_edit_it_is_attributed_to_stays_unmeasured(tmp_path):
    """A refusal file that survived a later edit on the same arm measured the weights before that edit. Naming the
    arm is not enough: the reading has to belong to the edit the report is reporting (issue #70, review round 6)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:30:00+00:00")
    _event(manifest, "edit", "2026-11-30T01:00:00+00:00", arm="ours", op="removal")
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "predates the edit" in kinds["necessity"]["reason"]


def test_a_record_that_names_the_arm_s_side_reads_that_side(tmp_path):
    """A record that nests the arm's own side is read there, and the card says which shape it read (issue #70,
    review round 4). The base the comparison read is established from the event that produced the rate, since the
    section record itself carries none here (issue #70, PR #95 review round 20)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    update(manifest, provenance={"source": "/models/tiny", "revision": "local"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "ours": {"refusal_rate": 0.1, "judged_n": 10}}), encoding="utf-8")
    _event(manifest, "eval", "2026-11-30T01:00:00+00:00", arm="ours", sections=["refusal"],
           model="/models/tiny", resolved_revision="local")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"
    assert "the arm's nested side" in render_model_card(run_dir)


def test_a_side_without_a_base_reading_stays_unmeasured(tmp_path):
    """The hypothesis is answered by the arm's rate beside the base's. A record that carries the arm's rate alone
    cannot answer it, so the side stays unmeasured (issue #70, review round 4)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    update(manifest, provenance={"source": "/models/tiny", "revision": "local"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({"refusal_rate": 0.1, "judged_n": 10}), encoding="utf-8")
    _event(manifest, "eval", "2026-11-30T01:00:00+00:00", arm="ours", sections=["refusal"],
          model="/models/tiny", resolved_revision="local")
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "no base side beside the arm's rate" in kinds["necessity"]["reason"]


def test_a_record_written_before_the_operation_field_reads_as_a_removal(tmp_path):
    """The engine has no addition path, so a run whose record carries the alphas the edit applied is a removal
    reading. A record with nothing applied still names nothing (issue #70, review round 1)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "alpha_attn": 1.0, "alpha_mlp": 1.0})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", alpha_attn=1.0, alpha_mlp=1.0)
    _eval(manifest, run_dir, arm="ours")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), evals=load_eval_results(run_dir))
    assert kinds["necessity"]["op"] == "removal" and kinds["necessity"]["status"] == "measured"
    assert "the operation was read from the alphas the record shows applied" in render_model_card(run_dir)
    assert kinds["sufficiency"]["status"] == "unmeasured"


def test_the_default_report_reads_an_operation_recorded_only_on_the_event(tmp_path):
    """`report` without an arm name reads the top-level `edit` block, which is the last call's record. An
    operation recorded only on the event is still read back here, and the card says where it came from
    (issue #70, review round 1)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _eval(manifest, run_dir, arm="ours")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), evals=load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"
    assert "the operation was read from the edit event that recorded this arm" in render_model_card(run_dir)


def test_the_report_event_keeps_the_arm_name(tmp_path):
    """The event is the only place an arm's card can be told apart (issue #20), so the claim type it records has
    to name the arm the measurement belongs to (issue #70, review round 2)."""
    run_dir = _run(tmp_path)
    main(["report", "--from-run", str(run_dir), "--out", str(tmp_path / "out")])
    event = [e for e in load(run_dir)["events"] if e["event"] == "report"][-1]
    recorded = event["details"]["claim_types"]
    assert recorded["necessity"]["status"] == "measured"
    assert recorded["necessity"]["arm"] == "ours"
    assert recorded["sufficiency"]["status"] == "unmeasured"


def test_a_single_unnamed_edit_and_evaluation_are_attributable(tmp_path):
    """The CLI allows `edit` and `eval` without `--arm`. With one edit in the record, the rate is attributed to
    that arm, and the card names it as unnamed rather than dropping the measurement (issue #70, review round 7)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": None, "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", op="removal")
    _eval(manifest, run_dir, arm=None)
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), evals=load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"
    assert "measured by the removal arm (`unnamed arm`)" in render_model_card(run_dir)


def test_a_refusal_file_with_no_producer_event_stays_unmeasured(tmp_path):
    """A refusal file is read back through the event that computed the section. When the record has no such
    event, the report cannot say which call produced the rate, and generating the card must not fail
    (issue #70, review round 7)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "refusal_rate": 0.1, "judged_n": 10}), encoding="utf-8")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "no record names the call that computed the refusal section" in kinds["necessity"]["reason"]
    assert "issue #50" in render_model_card(run_dir, None, "ours")


def test_a_nested_side_is_checked_against_the_edit_it_is_attributed_to(tmp_path):
    """The freshness check applies to a nested arm side as well. An arm edited again after its evaluation cannot
    be read as answered by the rate that measured the earlier weights (issue #70, review round 7)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    update(manifest, provenance={"source": "/models/tiny", "revision": "local"})
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "ours": {"refusal_rate": 0.1, "judged_n": 10}}), encoding="utf-8")
    # The evaluation ran before the edit the card reports, so the rate measured other weights even though the
    # event names the same arm (issue #70, review round 11). The event names the base its call read (issue #70, PR
    # #95 review round 20).
    _event(manifest, "eval", "2026-11-30T00:30:00+00:00", arm="ours", sections=["refusal"],
           weights_source="reconstruction", model="/models/tiny", resolved_revision="local")
    _event(manifest, "edit", "2026-11-30T01:00:00+00:00", arm="ours", op="removal")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "predates the edit" in kinds["necessity"]["reason"]


def test_an_eval_label_is_not_the_arm_whose_weights_were_measured(tmp_path):
    """`eval --arm A` records A as a label, but the evaluation reads the weights that were current when it ran.
    When arm B's edit was the last one, the rate cannot be attributed to arm A (issue #70, review round 8)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm="A", time="2026-11-30T00:20:00+00:00")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "read the weights arm `B` had produced" in kinds["necessity"]["reason"]


def test_the_arm_name_is_recovered_from_the_edit_event_for_a_legacy_record(tmp_path):
    """A record written before issue #70 names the arm on the edit event and keeps only the alphas in the block.
    The default report has to read the arm from the event, or a measured run becomes unmeasured
    (issue #70, review round 8)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"alpha_attn": 1.0, "alpha_mlp": 1.0})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", alpha_attn=1.0, alpha_mlp=1.0)
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T01:00:00+00:00")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), evals=load_eval_results(run_dir))
    assert kinds["necessity"]["arm"] == "ours"
    assert kinds["necessity"]["status"] == "measured"
    assert "the alphas the record shows applied" in render_model_card(run_dir)


def test_an_artifact_saved_by_one_arm_is_not_read_as_another_arm_s_measurement(tmp_path):
    """`cmd_eval` loads the artifact as it stands. An artifact that arm A saved is not arm B's measurement, even
    when arm B edited after it and the evaluation named arm B (issue #70, review round 9)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[])
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm="B", time="2026-11-30T00:20:00+00:00", source="artifact")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "B", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "read the weights arm `A` had produced" in kinds["necessity"]["reason"]


def test_a_save_that_named_no_arm_is_read_through_the_edit_that_ran_it(tmp_path):
    """A save recorded before issue #70 names no arm. The edit that ran it is the one just before the save, so
    the artifact is attributed to arm A and not to the arm that edited later (issue #70, review round 9)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "A", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", path="artifacts", sizes={}, empty=[], missing=[])
    _eval(manifest, run_dir, arm="A", time="2026-11-30T00:20:00+00:00")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "A"


def test_a_single_unnamed_edit_and_its_artifact_are_attributable(tmp_path):
    """`edit --save` and `eval` run without `--arm` leave both events unnamed. With one edit in the record there
    is no other arm to choose between, so the behavioural reading stays attributable (issue #70, review
    round 10)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", path="artifacts", sizes={}, empty=[], missing=[])
    _eval(manifest, run_dir, arm=None, time="2026-11-30T00:20:00+00:00", source="artifact")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), evals=load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"
    assert "measured by the removal arm (`unnamed arm`)" in render_model_card(run_dir)


def test_a_repeated_arm_is_read_from_the_same_edit_by_the_report_and_the_attribution(tmp_path):
    """The card reports the arm's own event, so the rate has to come from that same edit. The event read is the
    arm's latest edit, the one the current weights were made by (issue #247): an arm evaluated on its first edit
    and then edited again is not read as a measurement of the edit the card reports (issue #70, review rounds 10
    and 11)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:05:00+00:00")
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="ours", op="removal")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "different edit than the one the report is reading" in kinds["necessity"]["reason"]


def test_an_export_produced_artifact_is_not_read_as_a_later_arm_s_measurement(tmp_path):
    """`export` writes the artifact from the edit block it reads. When arm B is edited after that without saving,
    the evaluation still loads arm A's artifact, so the rate cannot be attributed to arm B (issue #70, review
    round 10). The export event named no reproduction, so the producer check names arm A first."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "export", "2026-11-30T00:05:00+00:00", path="artifacts", sizes={}, empty=[], missing=[])
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm="B", time="2026-11-30T00:20:00+00:00", source="artifact")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "B", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "read the weights arm `A` had produced" in kinds["necessity"]["reason"]


def test_an_eval_that_reconstructed_the_edit_is_not_read_as_an_artifact_measurement(tmp_path):
    """The artifact was deleted before the evaluation ran, so the call measured the edit it reconstructed. The
    record names which source it read, and an earlier save event is not read as the source it did not load
    (issue #70, review round 11)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "A", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[])
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm="B", time="2026-11-30T00:20:00+00:00", source="reconstruction")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "B", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "B"


def test_a_default_report_reads_the_edit_the_evaluation_measured(tmp_path):
    """A report without an arm name reads the block, which is the last call's record. When the same arm is edited
    twice and the evaluation measured the second edit, the default report and a report asked for the arm by name
    both read that same edit: the arm's latest event is the one the current weights came from (issue #70, review
    round 12; issue #247)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="ours", op="removal")
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), evals=load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"
    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"


def test_an_artifact_with_no_producing_event_is_unattributable(tmp_path):
    """An artifact restored or copied into a run carries no event that produced it. The evaluation read that
    artifact, so its rate cannot be attributed to an edit the run recorded (issue #70, review round 12)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "does not trace to a save or export event" in kinds["necessity"]["reason"]


def test_a_single_named_edit_with_an_unlabelled_evaluation_is_reportable(tmp_path):
    """A run with one named edit and an evaluation invoked without `--arm` is attributable to that edit, and the
    report has to generate rather than crash when it is asked for the arm by name (issue #70, review round 13)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _eval(manifest, run_dir, arm=None, time="2026-11-30T00:20:00+00:00")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "ours"
    assert "measured by the removal arm (`ours`)" in render_model_card(run_dir, None, "ours")


def test_the_section_s_own_record_names_the_interrupted_writer(tmp_path):
    """A run interrupted after writing the refusal section never appends the event that would have recorded its
    producer. The section's own record names the call that measured it, so an earlier eval event naming another
    arm is not read as this file's producer (issue #70, PR #95 review round 1)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "A", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    # Arm A's call measured the section and was interrupted before its event was appended. The section's own
    # record is the only place that names it; the later call for arm B only resumed the section.
    # The writer's record names the call that measured it: the event list had one entry when the file was
    # written, so the edit that was current then is arm A's.
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "refusal_rate": 0.1, "judged_n": 10,
        "measured_by": {"arm": "A", "weights_source": "reconstruction", "events_before": 1,
                        "artifact_arm": None, "reproduced_recorded_edit": True,
                        "verified_base": True}}), encoding="utf-8")
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _event(manifest, "eval", "2026-11-30T00:20:00+00:00", arm="B", sections=[],
           resumed_sections=["refusal"])
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "A"


def test_a_named_arm_that_did_not_produce_the_loaded_artifact_is_not_measured(tmp_path):
    """The section record names arm B as its writer, but the evaluation read the artifact arm A produced. The
    record's arm label does not say whose weights were measured, so the rate cannot be attributed to arm B
    (issue #70, PR #95 review round 2)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[])
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm="B", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=4, artifact_arm="A")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "B", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "read the weights arm `A` had produced" in kinds["necessity"]["reason"]


def test_a_legacy_record_with_no_source_is_read_through_the_preceding_artifact(tmp_path):
    """A record written before the source was recorded cannot say which source the call read. The evaluator loads
    an artifact when one exists, so arm B's report cannot be read as a measurement of arm B when the artifact came
    from arm A's save (issue #70, PR #95 review round 3)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[])
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "refusal_rate": 0.1, "judged_n": 10}), encoding="utf-8")
    _event(manifest, "eval", "2026-11-30T00:20:00+00:00", arm="B", sections=["refusal"])
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "B", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "read the weights arm `A` had produced" in kinds["necessity"]["reason"]


def test_a_later_edit_does_not_invalidate_an_unnamed_evaluation(tmp_path):
    """An evaluation that ran after a single edit named no arm, and the record held one edit when it ran. An arm
    edited afterwards cannot make that measurement unreportable (issue #70, PR #95 review round 3)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "refusal_rate": 0.1, "judged_n": 10,
        "measured_by": {"arm": None, "weights_source": "reconstruction", "events_before": 1,
                        "artifact_arm": None, "reproduced_recorded_edit": True,
                        "verified_base": True}}), encoding="utf-8")
    _event(manifest, "eval", "2026-11-30T00:06:00+00:00", arm=None, sections=["refusal"])
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "A"


def test_an_export_that_did_not_reproduce_the_recorded_edit_is_not_that_edit(tmp_path):
    """The export stage applies the whole stored direction in one pass. An artifact it wrote from a rank-limited
    edit is not that edit's weights, so a rate read from it is not that edit's measurement (issue #70, PR #95
    review round 4)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal", "rank": 1, "energy_at_choice_rows": [1]})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal", rank=1,
           energy_at_choice_rows=[1])
    _event(manifest, "export", "2026-11-30T00:05:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[], reproduced_recorded_edit=False, applied_rows=4)
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2, artifact_arm="ours")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "does not establish that the rank and the stages it applied" in kinds["necessity"]["reason"]


def test_an_export_that_reproduced_the_recorded_edit_is_attributable(tmp_path):
    """The export writes the artifact from the rank the record names, so the rate read from that artifact belongs
    to that edit (issue #70, PR #95 review round 4)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _event(manifest, "export", "2026-11-30T00:05:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[], reproduced_recorded_edit=True, applied_rows=4)
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2, artifact_arm="ours")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "ours"


def test_a_legacy_export_event_that_cannot_say_what_it_applied_is_unattributable(tmp_path):
    """A record written before the export stage named what it applied cannot be read as the edit it described:
    the report names the rows the choice took, and the event says nothing about them (issue #70, PR #95 review
    round 4)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal", "energy_at_choice_rows": [1]})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal",
           energy_at_choice_rows=[1])
    _event(manifest, "export", "2026-11-30T00:05:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[])
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2, artifact_arm="ours")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "does not establish that the rank and the stages it applied" in kinds["necessity"]["reason"]


def test_a_one_dimensional_direction_counts_as_one_row(tmp_path):
    """A rank-one weight has one direction row, and its first axis is the hidden size. The export applying that
    direction reproduces the edit, so a later evaluation of its artifact is attributable (issue #70, PR #95
    review round 5)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal", "rank": 1})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal", rank=1)
    _event(manifest, "export", "2026-11-30T00:05:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[], reproduced_recorded_edit=True, applied_rows=1)
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2, artifact_arm="ours")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"


def test_an_established_export_from_another_arm_is_read_as_that_arm(tmp_path):
    """The export event established what it applied, so the reading is attributed through the producer: an
    artifact arm A produced is not arm B's measurement (issue #70, PR #95 review round 6)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "export", "2026-11-30T00:05:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[], reproduced_recorded_edit=True, applied_rows=4)
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm="B", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=4, artifact_arm="A")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "B", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "read the weights arm `A` had produced" in kinds["necessity"]["reason"]


def test_the_export_is_attributed_to_the_edit_it_reconstructed(tmp_path):
    """`export --arm B` after arm A was the most recent edit reconstructs A's block, so the artifact it writes is
    A's. A later evaluation reading that artifact is not B's measurement, and the record cannot say B produced it
    (issue #70, PR #95 review round 7)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "A", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "export", "2026-11-30T00:05:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[], reproduced_recorded_edit=True, applied_rows=4)
    _event(manifest, "edit", "2026-11-30T00:10:00+00:00", arm="B", op="removal")
    _eval(manifest, run_dir, arm="B", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=4, artifact_arm="A")
    write(run_dir, manifest)

    # The section names arm B as its writer, so it cannot be read as arm A's measurement, and the artifact arm B
    # read was arm A's (issue #70, PR #95 review round 7).
    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured" and kinds["necessity"]["arm"] == "A"
    assert "written by arm `B`, not by arm `A`" in kinds["necessity"]["reason"]

    kinds = claim_types(load(run_dir), "B", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "read the weights arm `A` had produced" in kinds["necessity"]["reason"]


def test_a_failed_write_does_not_produce_the_artifact_the_evaluation_read(tmp_path):
    """A save that failed leaves the older, loadable artifact in the directory. The error event is not the
    producer, so the evaluation is attributed to the write that succeeded (issue #70, PR #95 review round 8)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "B", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    # The failed write comes first, so the later successful write is the producer the record can name.
    manifest.setdefault("events", []).append({"time": "2026-11-30T00:05:00+00:00", "event": "save",
                                              "status": "error",
                                              "details": {"arm": "B", "path": "artifacts", "error": "disk full",
                                                          "sizes": {}, "empty": [], "missing": []}})
    _event(manifest, "save", "2026-11-30T00:08:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[])
    _eval(manifest, run_dir, arm="A", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=4, artifact_arm="A")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "A"


def test_a_failed_overwrite_after_a_successful_write_leaves_the_artifact_uncertain(tmp_path):
    """A write that fails halfway can have replaced files in a directory that is still loadable. The earlier
    successful write cannot be read as the producer of what the evaluation then read (issue #70, PR #95 review
    round 9)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "A", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[])
    manifest.setdefault("events", []).append({"time": "2026-11-30T00:08:00+00:00", "event": "save",
                                              "status": "error",
                                              "details": {"arm": "A", "path": "artifacts", "error": "disk full",
                                                          "sizes": {}, "empty": [], "missing": []}})
    _eval(manifest, run_dir, arm="A", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=4, artifact_arm="A")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "cannot be traced to the edit that produced it" in kinds["necessity"]["reason"]


def test_a_reconstruction_after_the_direction_was_rewritten_is_not_that_edit(tmp_path):
    """A reconstruction applies the direction the file carries when the evaluation runs. When `extract` reran
    after the edit the report is reading, the file is not the direction that edit chose, so the rate cannot be
    attributed to it (issue #70, PR #95 review round 10)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _event(manifest, "extract", "2026-11-30T00:05:00+00:00", arm=None, rank_used=4)
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="reconstruction",
          writer_position=2)
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "overwritten by an extract run after the edit" in kinds["necessity"]["reason"]


def test_an_export_after_the_direction_was_rewritten_is_not_the_recorded_edit(tmp_path):
    """An extract that ran after the edit rewrote the direction file, so the export applied a direction the
    recorded edit did not choose. The export event says it did not reproduce the edit, and a later evaluation of
    its artifact is not read as that edit's measurement (issue #70, PR #95 review round 11)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _event(manifest, "extract", "2026-11-30T00:05:00+00:00", rank_used=4)
    _event(manifest, "export", "2026-11-30T00:08:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[], reproduced_recorded_edit=False, applied_rows=4)
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=3, artifact_arm="ours")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "does not establish that the rank and the stages it applied" in kinds["necessity"]["reason"]


def test_an_arm_named_like_a_section_key_is_read_at_the_edited_side(tmp_path):
    """An arm called `base` is not the base side: the top level carries the edited model's rate, and that is what
    the arm's measurement reads (issue #70, PR #95 review round 12)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "base", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="base", op="removal")
    _eval(manifest, run_dir, arm="base", time="2026-11-30T00:20:00+00:00")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "base", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "base"
    card = render_model_card(run_dir, None, "base")
    assert "the reading it answers: arm `base` 0.1 on 10 judged" in card


def test_a_staged_edit_is_not_reproduced_by_an_export_that_applied_one_alpha_set(tmp_path):
    """A taxonomy run applied separate alphas to two stages. The export applies one set to the whole direction, so
    its artifact is not that edit's weights even when the rank matches the stored basis (issue #70, PR #95 review
    round 13)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal", "rank": 4, "energy_at_choice_stage": "stage 1",
                           "taxonomy_stages": [{"role": "refusal", "rows": [0, 3]},
                                               {"role": "deflection", "rows": [3, 4]}]})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal", rank=4,
           energy_at_choice_stage="stage 1")
    _event(manifest, "export", "2026-11-30T00:05:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[], reproduced_recorded_edit=False, applied_rows=4)
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2, artifact_arm="ours")
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "does not establish that the rank and the stages it applied" in kinds["necessity"]["reason"]


def test_a_failed_write_alone_is_not_the_artifact_s_producer(tmp_path):
    """The only save attempt failed, and the record cannot name a producer for the artifact the evaluation read.
    A failed write is not evidence that the directory carries that edit's weights (issue #70, PR #95 review
    round 14)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    manifest.setdefault("events", []).append({"time": "2026-11-30T00:05:00+00:00", "event": "save",
                                              "status": "error",
                                              "details": {"arm": "ours", "path": "artifacts",
                                                          "error": "disk full", "sizes": {}, "empty": [],
                                                          "missing": []}})
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2)
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "does not trace to a save or export event" in kinds["necessity"]["reason"]


def test_a_reconstruction_or_export_from_other_than_the_recorded_edit_is_not_verified():
    """The reproduction check reads the rows each path applies, the stage split, an extract that rewrote the
    direction after the edit, and the base the call read against the base the record it is attributed to was made
    from (issue #70, PR #95 review rounds 13, 15, 16, 18 and 20).

    The two paths apply different things: the reconstruction takes the rank, the stages and the alphas from the
    record, so a choice narrower than the stored basis is still the recorded edit, while the export applies the
    whole stored direction in one pass and cannot be read as reproducing a narrower choice. A record that cannot
    say what the edit applied — an edit that ran without a rank search, whose record defaults the rank to one
    row — is not reproduced by either path.
    """
    from ablator.cli import reproduced_recorded_edit

    edit_cfg = {"arm": "ours", "rank": 4, "energy_at_choice_rows": [0, 1, 2, 3], "rank_trials": [4],
                "model": "Qwen/Qwen3.8-27B", "resolved_revision": "abc123"}
    provenance = {"source": "Qwen/Qwen3.8-27B", "revision": "abc123", "requested_revision": "abc123"}
    events = [{"time": "2026-11-30T00:00:00+00:00", "event": "edit", "details": {"arm": "ours"}}]
    read = {"model": "Qwen/Qwen3.8-27B", "resolved_revision": "abc123"}

    def on(read_base, path="export"):
        return reproduced_recorded_edit(edit_cfg, provenance, 4, read_base, events, path=path)

    assert on(read)
    assert on(read, "reconstruction")
    # A name is not a commit: the same model on another commit is a different base, and a call that named no base
    # cannot be read as the run's own (issue #70, PR #95 review rounds 18, 19 and 20).
    assert not on({"model": "Qwen/Other-7B", "resolved_revision": "abc123"}, "reconstruction")
    assert not on({"model": "Qwen/Qwen3.8-27B", "resolved_revision": "other"}, "reconstruction")
    assert not on({"model": "Qwen/Qwen3.8-27B"}, "reconstruction")
    assert not reproduced_recorded_edit(
        edit_cfg, provenance, 4, read,
        events + [{"time": "2026-11-30T00:05:00+00:00", "event": "extract", "details": {}}],
        path="reconstruction")
    assert not reproduced_recorded_edit({"rank": 1}, provenance, 4, read, events, path="reconstruction")

    # A rank search that chose fewer rows than the stored basis is what the reconstruction applies (issue #70,
    # PR #95 review round 18). The same record is not reproduced by the export's single pass.
    narrower = {"rank": 2, "energy_at_choice_rows": [0, 1], "rank_trials": [1, 2],
                "model": "Qwen/Qwen3.8-27B", "resolved_revision": "abc123"}
    assert reproduced_recorded_edit(narrower, provenance, 4, read, events, path="reconstruction")
    assert not reproduced_recorded_edit(narrower, provenance, 4, read, events)

    # The reconstruction applies each stage's recorded rows with the recorded alphas, so a staged edit is
    # reproduced by it. The stage rows are read from the record, so the choice's energy rows, which belong to
    # one stage only, cannot be read as the whole set the reconstruction touches.
    staged = {"rank": 2, "energy_at_choice_rows": [4], "rank_trials": [1, 2],
              "taxonomy_stages": [{"role": "refusal", "rows": [0, 4]}, {"role": "deflection", "rows": [4, 5]}],
              "model": "Qwen/Qwen3.8-27B", "resolved_revision": "abc123"}
    assert reproduced_recorded_edit(staged, provenance, 5, read, events, path="reconstruction")
    assert not reproduced_recorded_edit(staged, provenance, 5, read, events)


def test_a_run_that_records_no_base_verifies_nothing(tmp_path):
    """A run with no provenance cannot say which model the edit was made from, so a later call cannot be read as
    reading the run's own base: accepting every model would let a rate from unrelated weights stand as a
    measurement of the recorded edit (issue #70, PR #95 review round 18)."""
    from ablator.cli import reproduced_recorded_edit
    from ablator.provenance import same_base_as_recorded

    read = {"model": "Qwen/Qwen3.8-27B", "resolved_revision": "abc123"}
    assert not same_base_as_recorded(read, {}, {})
    assert not reproduced_recorded_edit({"rank": 1}, {}, 1, read, [], path="reconstruction")

    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    # The save names the base its call loaded, so the artifact is traced and the reading turns on the base alone.
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[], model="Qwen/Qwen3.8-27B")
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2, verified_base=False)
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "cannot tie to the edit" in kinds["necessity"]["reason"]


def test_the_base_the_edit_loaded_is_the_base_a_measurement_is_read_against():
    """Provenance can name a different model than the one the edit ran on, so comparing only against the
    provenance block does not establish the edit's base. The edit records the model it loaded, and a
    reconstruction is read against that (issue #70, PR #95 review round 18).

    An edit block written before this records no base of its own, so the run's provenance is the record.
    """
    from ablator.provenance import same_base_as_recorded

    provenance = {"source": "Qwen/A", "revision": "sha1"}
    edit = {"arm": "ours", "model": "Qwen/B", "requested_revision": "main", "resolved_revision": "sha2"}
    assert not same_base_as_recorded({"model": "Qwen/A", "resolved_revision": "sha1"}, edit, provenance)
    assert same_base_as_recorded({"model": "Qwen/B", "resolved_revision": "sha2"}, edit, provenance)
    assert same_base_as_recorded({"model": "Qwen/A", "resolved_revision": "sha1"}, {}, provenance)


def test_the_commit_is_pinned_before_the_load_and_compared_as_a_commit(monkeypatch):
    """Provenance records the commit a revision resolved to, not the name it was asked for, so a branch or a tag
    is compared after resolving (issue #70, PR #95 review rounds 18 and 20). Resolving before the load is what
    makes the record and the weights agree: a lookup made after a long search can name a commit the weights did
    not come from, because the reference can move while the model is being read. A request that already names the
    recorded commit needs no lookup, and a lookup that answers nothing pins no commit.
    """
    from ablator import provenance as provenance_mod
    from ablator.provenance import pinned_commit, same_base_as_recorded

    provenance = {"source": "Qwen/A", "revision": "sha1", "requested_revision": "main"}
    edit = {"arm": "ours", "model": "Qwen/A", "requested_revision": "main", "resolved_revision": "sha1"}

    monkeypatch.setattr(provenance_mod, "resolved_commit", lambda source, revision: "sha9")
    loaded, load_revision = pinned_commit(edit, provenance, "Qwen/A", "main")
    assert loaded["resolved_revision"] == "sha9"
    # The load is asked for the commit the record names, not for the name, so the record cannot name a commit the
    # weights did not come from.
    assert load_revision == "sha9"
    assert not same_base_as_recorded(loaded, edit, provenance)

    monkeypatch.setattr(provenance_mod, "resolved_commit", lambda source, revision: None)
    loaded, load_revision = pinned_commit(edit, provenance, "Qwen/A", "feature")
    assert loaded["resolved_revision"] is None
    assert load_revision == "feature"
    assert not same_base_as_recorded(loaded, edit, provenance)
    assert pinned_commit(edit, provenance, "Qwen/A", "sha1")[1] == "sha1"


def test_an_artifact_is_verified_against_the_record_that_produced_it(tmp_path):
    """A later edit records its own base, but an artifact carries the call that saved it. Evaluating the artifact
    compares the base side against the model that call loaded, so a base recorded by a different call cannot
    verify a rate read from the artifact (issue #70, PR #95 review rounds 19 and 20)."""
    from ablator.provenance import same_base_as_recorded

    provenance = {"source": "Qwen/A", "revision": "sha1"}
    producer = {"arm": "A", "path": "artifacts", "model": "Qwen/A", "requested_revision": "sha1",
                "resolved_revision": "sha1"}
    later = {"arm": "B", "model": "Qwen/B", "resolved_revision": "sha2"}
    read_b = {"model": "Qwen/B", "resolved_revision": "sha2"}
    assert same_base_as_recorded(producer, producer, provenance)
    # The later edit is read against its own record, not against the record that produced the artifact.
    assert same_base_as_recorded(read_b, later, provenance)
    assert not same_base_as_recorded(read_b, producer, provenance)

    # `cmd_eval` reads the producer's record, not the block a later call overwrote, so the section record carries
    # the answer the report reads.
    verified = same_base_as_recorded(read_b, producer, provenance)
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "A", "op": "removal"})
    update(manifest, provenance=provenance)
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="A", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="A", path="artifacts", sizes={}, empty=[],
           missing=[])
    _eval(manifest, run_dir, arm="A", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2, artifact_arm="A", verified_base=verified)
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "A", load_eval_results(run_dir))
    assert verified is False
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "cannot tie to the edit" in kinds["necessity"]["reason"]


def test_an_unresolved_revision_is_not_verified_by_borrowing_the_provenance():
    """A record that names a base but could not resolve its revision established no commit, and the provenance can
    describe an earlier commit of the same moving branch, so the identity stays unverified instead of falling back
    to the provenance (issue #70, PR #95 review round 19).

    A record that names no base of its own is read against the provenance, because the provenance is then the
    only record of the base.
    """
    from ablator.provenance import same_base_as_recorded

    provenance = {"source": "Qwen/A", "revision": "sha1", "requested_revision": "main"}
    edit = {"arm": "ours", "model": "Qwen/A", "requested_revision": "main"}
    # The edit named a revision but established no commit, so the provenance cannot stand in for it.
    assert not same_base_as_recorded({"model": "Qwen/A", "resolved_revision": "sha1"}, edit, provenance)
    assert not same_base_as_recorded({"model": "Qwen/A"}, edit, provenance)
    assert same_base_as_recorded({"model": "Qwen/A", "resolved_revision": "sha1"}, {}, provenance)


def test_a_legacy_record_that_named_no_base_stays_unmeasured(tmp_path):
    """A refusal record written before the section carried its own base names nothing for the call that measured
    it, so the event that produced the rate is the only place the base can be read. A run whose event named no
    base cannot be read as comparing against the record's base, because the provenance cannot stand in for a base
    the evaluation never named (issue #70, PR #95 review round 20).

    The same reading is attributed when the event names the base its call read.
    """
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    update(manifest, provenance={"source": "/models/tiny", "revision": "local"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[])
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment", "base": {"refusal_rate": 0.9, "judged_n": 10},
        "refusal_rate": 0.1, "judged_n": 10}), encoding="utf-8")
    _event(manifest, "eval", "2026-11-30T01:00:00+00:00", arm="ours", sections=["refusal"])
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "cannot tie to the edit" in kinds["necessity"]["reason"]

    _event(manifest, "eval", "2026-11-30T01:10:00+00:00", arm="ours", sections=["refusal"],
           model="/models/tiny", resolved_revision="local")
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured"


def test_a_local_model_with_omitted_revision_is_the_same_base(tmp_path):
    """A local model directory records the sentinel revision, and the loader is given the same directory. A
    reconstruction from it is the run's own base, so its measurement is attributable (issue #70, PR #95 review
    round 17)."""
    from ablator.provenance import same_base_as_recorded

    provenance = {"source": "/models/tiny", "revision": "local"}
    read = {"model": "/models/tiny", "requested_revision": None, "resolved_revision": "local"}
    assert same_base_as_recorded(read, {}, provenance)
    assert not same_base_as_recorded({"model": "/models/other", "resolved_revision": "local"}, {}, provenance)

    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    update(manifest, provenance={"source": "/models/tiny", "revision": "local"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", writer_position=1)
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "measured" and kinds["necessity"]["arm"] == "ours"


def test_an_artifact_compared_against_a_different_base_is_not_the_edit(tmp_path):
    """The artifact carries the edit, but the base side can be loaded from a different model. The comparison then
    differs by more than the edit, so the rate cannot be attributed to the recorded edit (issue #70, PR #95 review
    round 17)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours", "op": "removal"})
    _event(manifest, "edit", "2026-11-30T00:00:00+00:00", arm="ours", op="removal")
    _event(manifest, "save", "2026-11-30T00:05:00+00:00", arm="ours", path="artifacts", sizes={}, empty=[],
           missing=[])
    _eval(manifest, run_dir, arm="ours", time="2026-11-30T00:20:00+00:00", source="artifact",
          writer_position=2, artifact_arm="ours", verified_base=False)
    write(run_dir, manifest)

    kinds = claim_types(load(run_dir), "ours", load_eval_results(run_dir))
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "differ by more than the edit" in kinds["necessity"]["reason"]
