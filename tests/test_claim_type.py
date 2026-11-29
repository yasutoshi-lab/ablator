"""The record names which side of the direction claim the run measured (issue #70).

The arm comparison reads the removal side: the behaviour goes when the direction is taken out of the weights.
That the same direction makes the behaviour appear when it is put back in at the same alpha is a different
measurement, and a run that ran no addition arm cannot claim it. The record keeps the two sides apart and
leaves the side it read nothing on as unmeasured, in the same shape issue #50 uses.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.cli import main
from ablator.manifest import init_manifest, load, update, write
from ablator.report import claim_types, render_model_card


def _run(tmp_path: Path, op: str = "removal", arm: str = "ours") -> Path:
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": arm, "op": op})
    write(run_dir, manifest)
    return run_dir


def test_the_card_names_the_side_the_run_measured(tmp_path):
    """The record says which side this run read. A removal arm supports necessity, and the card cannot read it
    as sufficiency (issue #70)."""
    run_dir = _run(tmp_path)
    kinds = claim_types(load(run_dir))
    assert kinds["necessity"]["status"] == "measured"
    assert kinds["necessity"]["op"] == "removal" and kinds["necessity"]["arm"] == "ours"
    assert kinds["sufficiency"]["status"] == "unmeasured"
    assert "cannot say the direction is sufficient" in kinds["sufficiency"]["reason"]

    card = render_model_card(run_dir)
    assert "Claim type this run measured (issue #70)" in card
    assert "- **necessity**: measured by the removal arm" in card
    assert "- **sufficiency**: unmeasured" in card


def test_the_unmeasured_side_carries_no_number(tmp_path):
    """A side the run measured nothing on has no value, so the card cannot be read as reporting one. The record
    says what the reading misses instead of writing a number (issue #50's shape, issue #70)."""
    card = render_model_card(_run(tmp_path))
    entry = claim_types(load(_run(tmp_path)))["sufficiency"]
    assert not any(isinstance(value, float) for value in entry.values())
    assert "issue #50" in card
    assert "What an arm would have to show" in card


def test_an_addition_arm_flips_which_side_the_run_measured(tmp_path):
    """The sufficiency reading needs its own arm. When the record names one, the necessity side becomes the side
    the run read nothing on, and the card says so (issue #70)."""
    kinds = claim_types(load(_run(tmp_path, op="addition")))
    assert kinds["sufficiency"]["status"] == "measured"
    assert kinds["necessity"]["status"] == "unmeasured"
    assert "cannot say the direction is necessary" in kinds["necessity"]["reason"]
    assert "measured by the addition arm" in render_model_card(_run(tmp_path, op="addition"))


def test_a_run_that_recorded_no_operation_names_neither_side(tmp_path):
    """A run whose record carries no arm operation cannot be read as measuring either side. Naming one as
    measured would be a conclusion the record cannot support (issue #70)."""
    run_dir = tmp_path / "run"
    manifest = init_manifest(run_dir, model="tiny", config="default")
    update(manifest, edit={"arm": "ours"})
    write(run_dir, manifest)
    kinds = claim_types(load(run_dir))
    assert all(kinds[side]["status"] == "unmeasured" for side in ("necessity", "sufficiency"))
    assert "no arm's operation" in kinds["necessity"]["reason"]
    assert kinds["necessity"]["would_show"] == {
        "necessity": "the behaviour goes when the direction is taken out",
        "sufficiency": "the behaviour appears when the same direction is put in at the same alpha"}


def test_the_manifest_records_the_claim_type_with_the_report(tmp_path):
    """The card prints the claim type, and the manifest carries it too. A run whose card is re-rendered later
    has to be read back from the record, not from the text the card wrote once (issue #70)."""
    run_dir = _run(tmp_path)
    out_dir = tmp_path / "out"
    main(["report", "--from-run", str(run_dir), "--out", str(out_dir)])
    events = [e for e in load(run_dir)["events"] if e["event"] == "report"]
    assert events
    recorded = events[-1]["details"]["claim_types"]
    assert recorded["necessity"]["status"] == "measured"
    assert recorded["sufficiency"]["status"] == "unmeasured"
