"""The record of the disclaimer row the rank search leaves out says whether the run's disclaimer stage projects it
(issue #702)."""

from ablator.cli import disclaimer_left_out_record


def test_a_run_with_the_disclaimer_stage_says_the_stage_projects_the_row():
    record = disclaimer_left_out_record(3, staged=True)
    assert record["projected_by_the_disclaimer_stage"] is True
    assert "named no disclaimer stage" not in record["read_as"]


def test_a_run_without_it_says_it_named_no_stage():
    record = disclaimer_left_out_record(3, staged=False)
    assert record["projected_by_the_disclaimer_stage"] is False
    assert "named no disclaimer stage" in record["read_as"]
