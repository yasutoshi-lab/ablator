"""run.sh checks every phase's record whatever phase the call starts at (issue #704). The tests read the dry run,
so no model is loaded."""

from __future__ import annotations

from tests.test_run_sh import MODEL, phase_names, run_sh


def test_a_call_that_starts_at_provenance_and_skips_extract_stops_before_edit(tmp_path):
    run_dir = tmp_path / "empty"
    run_dir.mkdir()
    proc = run_sh("--dry-run", MODEL, "--only", "provenance,edit", "--run-dir", str(run_dir))
    assert proc.returncode != 0
    assert "edit needs the record of contrast_set" in proc.stderr


def test_a_call_that_runs_the_phases_between_still_goes_through(tmp_path):
    run_dir = tmp_path / "empty"
    proc = run_sh("--dry-run", MODEL, "--only", "provenance,extract,edit", "--run-dir", str(run_dir))
    assert proc.returncode == 0, proc.stderr
    assert phase_names(proc) == ["provenance", "extract", "edit"]
