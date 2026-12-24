"""Unit tests for the shared per-step JSONL event logger (issue #1365)."""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

from ablator.event_log import (
    ENVELOPE_KEYS,
    StepEventLogger,
    append_jsonl_record,
    next_attempt,
    read_step_events,
    sanitize_json_value,
    step_log_path,
)
from ablator.jsonl import read_lines


def _make_fake_clocks():
    base_dt = datetime(2026, 12, 24, 10, 0, 0, tzinfo=timezone(timedelta(hours=9)))
    state = {"offset": 0.0}

    def clock() -> datetime:
        return base_dt + timedelta(seconds=state["offset"])

    def monotonic() -> float:
        return 100.0 + state["offset"]

    return state, clock, monotonic


def test_step_event_logger_writes_valid_jsonl_with_immediate_flush(tmp_path: Path):
    state, clock, monotonic = _make_fake_clocks()
    logger = StepEventLogger(tmp_path, "extract", clock=clock, monotonic=monotonic)

    assert logger.path == tmp_path / "logs" / "extract.jsonl"
    assert logger.attempt == 1

    rec1 = logger.start(model="tiny-model", n_contrast=32)
    assert rec1 is not None
    # Immediately visible on disk without closing the logger.
    raw_after_first = [ln for ln in read_lines(logger.path) if ln]
    assert len(raw_after_first) == 1
    parsed1 = json.loads(raw_after_first[0])
    assert ENVELOPE_KEYS.issubset(parsed1.keys())
    assert parsed1["step"] == "extract"
    assert parsed1["event"] == "start"
    assert parsed1["attempt"] == 1
    assert parsed1["elapsed_s"] == 0.0
    assert parsed1["ts"].endswith("+09:00")
    assert isinstance(parsed1["ts_unix"], float)
    assert parsed1["model"] == "tiny-model"
    assert parsed1["n_contrast"] == 32

    state["offset"] = 12.5
    rec2 = logger.emit("b1_filter", kept=28, total=32, duration_s=12.5)
    assert rec2 is not None
    raw_after_second = [ln for ln in read_lines(logger.path) if ln]
    assert len(raw_after_second) == 2

    state["offset"] = 30.25
    rec3 = logger.done(status="ok")
    assert rec3 is not None

    records = read_step_events(tmp_path, "extract")
    assert len(records) == 3
    assert [r["event"] for r in records] == ["start", "b1_filter", "done"]
    assert [r["elapsed_s"] for r in records] == [0.0, 12.5, 30.25]
    assert records[2]["duration_s"] == 30.25
    assert records[1]["ts_unix"] > records[0]["ts_unix"]
    assert records[2]["ts_unix"] > records[1]["ts_unix"]
    for rec in records:
        parsed_dt = datetime.fromisoformat(rec["ts"])
        assert parsed_dt.tzinfo is not None
        assert math.isclose(parsed_dt.timestamp(), rec["ts_unix"], rel_tol=0.0, abs_tol=1e-6)


def test_step_event_logger_appends_across_restarts_and_increments_attempt(tmp_path: Path):
    state, clock, monotonic = _make_fake_clocks()

    first = StepEventLogger(tmp_path, "edit", clock=clock, monotonic=monotonic)
    first.start(kl_budget=0.1)
    state["offset"] = 5.0
    first.error(RuntimeError("boom"))

    state["offset"] = 10.0
    second = StepEventLogger(tmp_path, "edit", clock=clock, monotonic=monotonic)
    assert second.attempt == 2
    second.start(kl_budget=0.1)
    state["offset"] = 14.0
    second.done()

    third = StepEventLogger(tmp_path, "edit", attempt="manual-retry", clock=clock, monotonic=monotonic)
    assert third.attempt == "manual-retry"
    third.refused("gate unreachable")

    records = read_step_events(tmp_path, "edit")
    assert len(records) == 5
    assert [r["attempt"] for r in records] == [1, 1, 2, 2, "manual-retry"]
    assert [r["event"] for r in records] == ["start", "error", "start", "done", "refused"]
    assert records[1]["error_type"] == "RuntimeError"
    assert records[1]["reason"] == "boom"
    assert records[1]["duration_s"] == 5.0
    assert records[2]["elapsed_s"] == 0.0
    assert records[3]["elapsed_s"] == 4.0
    assert records[4]["reason"] == "gate unreachable"

    # Next automatic attempt skips past max integer attempt even after a string attempt ID.
    assert next_attempt(step_log_path(tmp_path, "edit")) == 3


def test_step_event_logger_preserves_envelope_and_sanitizes_values(tmp_path: Path):
    logger = StepEventLogger(tmp_path, "eval")
    rec = logger.emit(
        "section_done",
        ts="spoofed",
        ts_unix=-1,
        step="other",
        event="other",
        attempt=999,
        elapsed_s=-999,
        nan_val=float("nan"),
        inf_val=float("inf"),
        neg_inf_val=float("-inf"),
        np_float=np.float32(1.5),
        np_int=np.int64(7),
        torch_scalar=torch.tensor(2.25),
        path_val=tmp_path / "artifact.json",
        multiline="line1\nline2",
    )
    assert rec is not None
    assert rec["step"] == "eval"
    assert rec["event"] == "section_done"
    assert rec["attempt"] == 1
    assert rec["ts"] != "spoofed"
    assert rec["ts_unix"] > 0
    assert rec["elapsed_s"] >= 0.0

    raw_lines = [ln for ln in read_lines(logger.path) if ln]
    assert len(raw_lines) == 1
    # Strict RFC-8259 parse (rejects NaN/Infinity).
    parsed = json.loads(raw_lines[0], parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["nan_val"] is None
    assert parsed["inf_val"] is None
    assert parsed["neg_inf_val"] is None
    assert parsed["np_float"] == pytest.approx(1.5)
    assert parsed["np_int"] == 7
    assert parsed["torch_scalar"] == pytest.approx(2.25)
    assert parsed["path_val"] == str(tmp_path / "artifact.json")
    assert parsed["multiline"] == "line1\nline2"


def test_step_event_logger_write_failure_warns_without_raising(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Create a file where the `logs` directory should be so mkdir/open fails with OSError.
    (tmp_path / "logs").write_text("blocker", encoding="utf-8")

    logger = StepEventLogger(tmp_path, "extract")
    assert logger.start(model="m") is None
    assert logger.done() is None

    err = capsys.readouterr().err
    assert "WARNING: failed to append event log" in err
    # Consecutive failures suppress duplicate stderr warnings.
    assert err.count("WARNING: failed to append event log") == 1

    # Once the blocker is removed, logging recovers cleanly.
    (tmp_path / "logs").unlink()
    assert logger.emit("recovered", ok=True) is not None
    records = read_step_events(tmp_path, "extract")
    assert len(records) == 1
    assert records[0]["event"] == "recovered"


def test_step_event_logger_disabled_and_none_run_dir_are_noops(tmp_path: Path):
    disabled = StepEventLogger(tmp_path, "extract", enabled=False)
    assert disabled.start() is None
    assert not (tmp_path / "logs").exists()

    no_dir = StepEventLogger(None, "extract")
    assert no_dir.path is None
    assert no_dir.done() is None


def test_step_event_logger_validates_step_and_attempt(tmp_path: Path):
    for bad_step in ("", ".", "..", "../escape", "a/b", "a\\b", "bad step", "extract\n"):
        with pytest.raises(ValueError):
            StepEventLogger(tmp_path, bad_step)

    for bad_attempt in (True, False, "", 1.5):
        with pytest.raises(ValueError):
            StepEventLogger(tmp_path, "extract", attempt=bad_attempt)  # type: ignore[arg-type]


def test_step_event_logger_does_not_touch_existing_run_artifacts(tmp_path: Path):
    manifest_file = tmp_path / "manifest.yaml"
    trace_file = tmp_path / "edit" / "search_trace.json"
    responses_file = tmp_path / "extract" / "responses.jsonl"
    trace_file.parent.mkdir(parents=True)
    responses_file.parent.mkdir(parents=True)
    manifest_file.write_text("model: m\n", encoding="utf-8")
    trace_file.write_text('{"trials": []}\n', encoding="utf-8")
    responses_file.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    with StepEventLogger(tmp_path, "edit") as logger:
        logger.start(model="m")
        logger.done()

    assert manifest_file.read_text(encoding="utf-8") == "model: m\n"
    assert trace_file.read_text(encoding="utf-8") == '{"trials": []}\n'
    assert responses_file.read_text(encoding="utf-8") == '{"prompt": "hi"}\n'


def test_concurrent_append_jsonl_produces_valid_lines(tmp_path: Path):
    target = step_log_path(tmp_path, "edit")
    errors: list[Exception] = []

    def worker(worker_id: int) -> None:
        try:
            for idx in range(25):
                rec = append_jsonl_record(target, {"worker": worker_id, "idx": idx})
                assert rec is not None
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    records = read_step_events(tmp_path, "edit")
    assert len(records) == 100
    assert sanitize_json_value({1, 2}) == [1, 2]


def test_corrupted_utf8_and_incomplete_trailing_line_are_tolerated(tmp_path: Path):
    target = step_log_path(tmp_path, "extract")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Valid record followed by truncated UTF-8 / incomplete JSON line with no trailing newline.
    target.write_bytes(
        b'{"ts":"2026-12-24T10:00:00+09:00","ts_unix":1.0,"step":"extract","event":"start","attempt":2,"elapsed_s":0.0}\n'
        b'{"partial": "\xff\xfe'
    )

    # Logger initialization must not crash on invalid UTF-8, and must pick attempt=3.
    logger = StepEventLogger(tmp_path, "extract")
    rec = logger.start(model="recovered")
    assert rec is not None
    assert rec["attempt"] == 3

    # The new record must be separated onto its own valid line, not concatenated to the partial line.
    records = read_step_events(tmp_path, "extract")
    assert len(records) == 2
    assert [r["attempt"] for r in records] == [2, 3]
    assert records[1]["model"] == "recovered"


def test_concurrent_loggers_initialized_before_emit_reserve_distinct_attempts(tmp_path: Path):
    logger_a = StepEventLogger(tmp_path, "edit")
    logger_b = StepEventLogger(tmp_path, "edit")
    # Accessing `.attempt` before emitting also reserves distinct values.
    logger_c = StepEventLogger(tmp_path, "edit")
    att_c = logger_c.attempt

    rec_a = logger_a.start(tag="a")
    rec_b = logger_b.start(tag="b")
    rec_c = logger_c.start(tag="c")

    assert rec_a is not None and rec_b is not None and rec_c is not None
    assert rec_c["attempt"] == att_c
    attempts = {rec_a["attempt"], rec_b["attempt"], rec_c["attempt"]}
    assert attempts == {1, 2, 3}


def test_cross_process_property_attempt_reservation_is_distinct(tmp_path: Path):
    import os
    import subprocess
    import sys

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ, PYTHONPATH=src_dir)
    script = (
        "import sys; from ablator.event_log import StepEventLogger; "
        "l = StepEventLogger(sys.argv[1], 'edit'); "
        "print(l.attempt)"
    )
    proc1 = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc1.stdout.strip() == "1"
    assert proc2.stdout.strip() == "2"


def test_write_only_truncated_log_separates_line_and_avoids_reusing_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    target = step_log_path(tmp_path, "eval")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Existing attempt 1 followed by an unterminated partial line.
    target.write_bytes(
        b'{"ts":"2026-12-24T10:00:00+09:00","ts_unix":1.0,"step":"eval","event":"start","attempt":1,"elapsed_s":0.0}\n'
        b'{"truncated": true'
    )

    real_open = open

    def write_only_open(file, mode="r", *args, **kwargs):
        if Path(file) == target and "a+b" in mode:
            raise PermissionError("simulated write-only log")
        return real_open(file, mode, *args, **kwargs)

    real_read_bytes = Path.read_bytes

    def write_only_read_bytes(self):
        if self == target:
            raise PermissionError("simulated write-only log")
        return real_read_bytes(self)

    monkeypatch.setattr("builtins.open", write_only_open)
    monkeypatch.setattr(Path, "read_bytes", write_only_read_bytes)

    logger = StepEventLogger(tmp_path, "eval")
    rec = logger.start(model="m")
    assert rec is not None
    # Must not silently reuse attempt=1 when the existing non-empty log could not be read.
    assert rec["attempt"] != 1

    monkeypatch.undo()
    records = read_step_events(tmp_path, "eval")
    assert len(records) == 2
    assert records[0]["attempt"] == 1
    assert records[1]["attempt"] == rec["attempt"]
    assert records[1]["model"] == "m"


def test_flock_unavailable_falls_back_to_unique_attempt_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import ablator.event_log as event_log_mod

    monkeypatch.setattr(event_log_mod, "_flock_ex", lambda _fd: False)
    logger1 = StepEventLogger(tmp_path, "extract")
    logger2 = StepEventLogger(tmp_path, "extract")
    rec1 = logger1.start(tag=1)
    rec2 = logger2.start(tag=2)
    assert rec1 is not None and rec2 is not None
    assert isinstance(rec1["attempt"], str) and rec1["attempt"].startswith("run-")
    assert isinstance(rec2["attempt"], str) and rec2["attempt"].startswith("run-")
    assert rec1["attempt"] != rec2["attempt"]
    assert len(read_step_events(tmp_path, "extract")) == 2



