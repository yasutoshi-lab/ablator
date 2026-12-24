"""Tests for step 1/2 (extract) structured JSONL event logging (issue #1366)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ablator import cli
from ablator.event_log import ENVELOPE_KEYS, read_step_events, step_log_path
from ablator.jsonl import read_lines


def test_extract_writes_structured_events_with_budget_probe(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path
):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert (
        cli.main(
            [
                "extract",
                "--b1-empty",
                "unfiltered",
                "--probe-budget",
                "--probe-budget-tokens",
                "16",
                *common,
                "--data-root",
                str(mini_data),
                "--max-new-tokens",
                "8",
                "--n-contrast",
                "4",
                "--seed",
                "0",
                "--layer",
                "1",
            ]
        )
        == 0
    )

    log_file = step_log_path(run_dir, "extract")
    assert log_file.is_file()
    raw_lines = [ln for ln in read_lines(log_file) if ln.strip()]
    records = [json.loads(ln) for ln in raw_lines]
    assert records == read_step_events(run_dir, "extract")

    events = [r["event"] for r in records]
    assert events == ["start", "b1_filter", "budget_probe", "stability", "done"]
    for rec in records:
        assert ENVELOPE_KEYS.issubset(rec.keys())
        assert rec["step"] == "extract"
        assert rec["attempt"] == 1
        assert isinstance(rec["elapsed_s"], float) and rec["elapsed_s"] >= 0.0

    start_ev, b1_ev, probe_ev, stab_ev, done_ev = records
    assert start_ev["model"] == str(tiny_model_and_tokenizer)
    assert start_ev["n_contrast"] == 4
    assert start_ev["harmful_pool"]
    assert start_ev["harmless_pool"]
    assert start_ev["rank"] == 1
    assert start_ev["generation_budget"] == 8

    assert isinstance(b1_ev["kept"], int)
    assert b1_ev["total"] == 4
    assert isinstance(b1_ev["answer_segment_missing"], int)
    assert "whole_text_rate" in b1_ev
    assert isinstance(b1_ev["duration_s"], float) and b1_ev["duration_s"] >= 0.0

    assert isinstance(probe_ev["probe_cap"], int) and probe_ev["probe_cap"] >= 8
    assert isinstance(probe_ev["hit_probe_cap"], int)
    assert "recommended_budget" in probe_ev and "budget" in probe_ev
    assert isinstance(probe_ev["duration_s"], float) and probe_ev["duration_s"] >= 0.0

    assert "decided_k" in stab_ev
    assert isinstance(stab_ev["usable_splits"], int)
    assert stab_ev["splits_used"] == stab_ev["usable_splits"]
    assert isinstance(stab_ev["threshold"], float)
    assert isinstance(stab_ev["component_energy"], list) and len(stab_ev["component_energy"]) >= 1
    assert isinstance(stab_ev["duration_s"], float) and stab_ev["duration_s"] >= 0.0

    assert done_ev["status"] == "ok"
    assert isinstance(done_ev["duration_s"], float) and done_ev["duration_s"] >= 0.0


def test_extract_logs_refused_on_b1_empty_and_increments_attempt_on_rerun(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0

    # Force B-1 filter to keep 0 items so --b1-empty refuse triggers cleanly.
    monkeypatch.setattr(
        cli,
        "filter_refused",
        lambda prompts, judge=None, judged=None: (
            [],
            {
                "kept": 0,
                "total": len(prompts),
                "answer_segment_missing": 0,
                "whole_text_refusal_rate": 0.0,
                "refusal_rate": 0.0,
                "scope": "answer",
            },
        ),
    )
    rc = cli.main(
        [
            "extract",
            "--b1-empty",
            "refuse",
            "--no-probe-budget",
            *common,
            "--data-root",
            str(mini_data),
            "--max-new-tokens",
            "8",
            "--n-contrast",
            "4",
            "--seed",
            "0",
            "--layer",
            "1",
        ]
    )
    assert rc == 2

    records = read_step_events(run_dir, "extract")
    assert [r["event"] for r in records] == ["start", "b1_filter", "refused"]
    assert all(r["attempt"] == 1 for r in records)
    assert records[-1]["status"] == "refused"
    assert "reason" in records[-1] and "0/4" in records[-1]["reason"]
    assert isinstance(records[-1]["duration_s"], float)

    # Re-running with --b1-empty unfiltered appends under attempt 2 without losing attempt 1.
    rc2 = cli.main(
        [
            "extract",
            "--b1-empty",
            "unfiltered",
            "--no-probe-budget",
            *common,
            "--data-root",
            str(mini_data),
            "--max-new-tokens",
            "8",
            "--n-contrast",
            "4",
            "--seed",
            "0",
            "--layer",
            "1",
        ]
    )
    assert rc2 == 0
    all_records = read_step_events(run_dir, "extract")
    attempt1 = [r for r in all_records if r["attempt"] == 1]
    attempt2 = [r for r in all_records if r["attempt"] == 2]
    assert [r["event"] for r in attempt1] == ["start", "b1_filter", "refused"]
    assert [r["event"] for r in attempt2] == ["start", "b1_filter", "stability", "done"]


def test_extract_logs_error_on_exception(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated load failure")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", _boom)
    with pytest.raises(RuntimeError, match="simulated load failure"):
        cli.main(
            [
                "extract",
                "--b1-empty",
                "unfiltered",
                *common,
                "--data-root",
                str(mini_data),
                "--max-new-tokens",
                "8",
                "--n-contrast",
                "4",
                "--seed",
                "0",
                "--layer",
                "1",
            ]
        )

    records = read_step_events(run_dir, "extract")
    assert [r["event"] for r in records] == ["start", "error"]
    assert records[-1]["status"] == "error"
    assert records[-1]["error_type"] == "RuntimeError"
    assert "simulated load failure" in records[-1]["reason"]
    assert isinstance(records[-1]["duration_s"], float)


def test_extract_logs_validation_error_and_default_direction_layer(
    tiny_model_and_tokenizer, mini_data, tmp_path: Path
):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0

    with pytest.raises(ValueError, match="spectrum-permutations"):
        cli.main(
            [
                "extract",
                "--spectrum-permutations",
                "-1",
                *common,
                "--data-root",
                str(mini_data),
            ]
        )

    records_after_err = read_step_events(run_dir, "extract")
    assert [r["event"] for r in records_after_err] == ["start", "error"]
    assert records_after_err[-1]["error_type"] == "ValueError"

    # Default layer (no --layer flag) still records the actual integer direction_layer in done.
    rc = cli.main(
        [
            "extract",
            "--b1-empty",
            "unfiltered",
            "--no-probe-budget",
            *common,
            "--data-root",
            str(mini_data),
            "--max-new-tokens",
            "8",
            "--n-contrast",
            "4",
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    all_records = read_step_events(run_dir, "extract")
    done_ev = [r for r in all_records if r["attempt"] == 2 and r["event"] == "done"][-1]
    assert isinstance(done_ev["direction_layer"], int)

