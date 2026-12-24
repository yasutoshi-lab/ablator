"""Structured per-step JSONL event logging for run directories (issue #1365).

Each CLI step appends one JSON object per line to `<run-dir>/logs/<step>.jsonl` and flushes immediately, so progress
and metrics can be tailed or queried with `jq` while a long run is still executing. Every record shares a minimal
common envelope (`ts`, `ts_unix`, `step`, `event`, `attempt`, `elapsed_s`) so step logs and hardware metrics can be
joined along the timeline without forcing one schema across all steps.

Logging is best-effort: I/O failures emit a warning to stderr and never abort the underlying run.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .jsonl import lines as split_jsonl_lines
from .jsonl import read_lines

LOGS_DIR_NAME = "logs"
ENVELOPE_KEYS = frozenset(("ts", "ts_unix", "step", "event", "attempt", "elapsed_s"))

_STEP_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")
_PATH_STATE_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _path_key(path: Path) -> str:
    return os.path.abspath(os.fspath(path))


def _lock_for_path(path: Path) -> threading.Lock:
    key = _path_key(path)
    with _PATH_STATE_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def _attempt_counter_path(log_path: Path) -> Path:
    return log_path.parent / f".{log_path.stem}.attempt"


def _unique_attempt_id() -> str:
    return f"run-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def validate_step_name(step: str) -> str:
    """Validate that `step` is a safe filename stem for `<run-dir>/logs/<step>.jsonl`."""
    if not isinstance(step, str) or not step or step in (".", "..") or not _STEP_NAME_RE.fullmatch(step):
        raise ValueError(f"invalid event log step name: {step!r}")
    return step


def step_log_path(run_dir: Path | str, step: str) -> Path:
    """Return `<run-dir>/logs/<step>.jsonl`."""
    return Path(run_dir) / LOGS_DIR_NAME / f"{validate_step_name(step)}.jsonl"


def now_timestamp(clock: Callable[[], datetime] | None = None) -> tuple[str, float]:
    """Return `(ts_iso_with_tz, ts_unix)` sampled from the same instant."""
    dt = clock() if clock is not None else datetime.now().astimezone()
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt.isoformat(), float(dt.timestamp())


def sanitize_json_value(value: Any) -> Any:
    """Convert `value` recursively into RFC-8259 JSON-safe primitives (no NaN/Infinity)."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [sanitize_json_value(v) for v in sorted(value, key=repr)]
    # Handle numpy/torch 0-d scalars and tensors without importing heavy libraries eagerly.
    ndim = getattr(value, "ndim", None)
    item = getattr(value, "item", None)
    if callable(item) and (ndim == 0 or ndim is None):
        try:
            scalar = item()
        except Exception:  # noqa: BLE001 - fall through to tolist/str
            scalar = None
        else:
            if scalar is not value:
                return sanitize_json_value(scalar)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return sanitize_json_value(tolist())
        except Exception:  # noqa: BLE001 - fall through to str
            pass
    return str(value)


def _encode_jsonl_line(record: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    sanitized = {str(k): sanitize_json_value(v) for k, v in record.items()}
    line = json.dumps(sanitized, ensure_ascii=False, allow_nan=False)
    return sanitized, line


def _parse_jsonl_text(text: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw in split_jsonl_lines(text):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def _max_int_attempt(records: list[dict[str, Any]]) -> int:
    max_attempt = 0
    for rec in records:
        att = rec.get("attempt")
        if isinstance(att, int) and not isinstance(att, bool) and att > max_attempt:
            max_attempt = att
    return max_attempt


def _read_disk_max_attempt(target: Path) -> tuple[int, bool]:
    """Return `(max_int_attempt, readable_or_absent)`.

    If `target` exists and is non-empty but unreadable (e.g., write-only mode), returns `(0, False)` so callers
    avoid silently reusing an already-present integer attempt.
    """
    try:
        st = target.stat()
    except FileNotFoundError:
        return 0, True
    except OSError:
        return 0, False
    if st.st_size == 0:
        return 0, True
    try:
        raw_bytes = target.read_bytes()
    except OSError:
        return 0, False
    return _max_int_attempt(_parse_jsonl_text(raw_bytes.decode("utf-8", errors="replace"))), True


def _flock_ex(fd: int) -> bool:
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)
        return True
    except (ImportError, OSError):
        return False


def _flock_un(fd: int, locked: bool) -> None:
    if not locked:
        return
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass


def _reserve_durable_attempt(target: Path) -> int | str:
    """Atomically reserve the next attempt across threads and processes via a locked sidecar counter.

    Falls back to a unique string ID if the existing log is non-empty and unreadable or the counter file cannot be
    read/updated, so distinct runs never silently collide on `attempt=1`.
    """
    counter_path = _attempt_counter_path(target)
    lock = _lock_for_path(counter_path)
    with lock:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(counter_path, "a+b") as fh:
                locked = _flock_ex(fh.fileno())
                if not locked:
                    return _unique_attempt_id()
                try:
                    disk_max, log_readable = _read_disk_max_attempt(target)
                    if not log_readable:
                        return _unique_attempt_id()
                    fh.seek(0)
                    raw_counter = fh.read().decode("ascii", errors="ignore").strip()
                    try:
                        stored = int(raw_counter) if raw_counter else 0
                    except ValueError:
                        stored = 0
                    chosen = max(stored, disk_max) + 1
                    fh.seek(0)
                    fh.truncate(0)
                    fh.write(f"{chosen}\n".encode("ascii"))
                    fh.flush()
                    return chosen
                finally:
                    _flock_un(fh.fileno(), locked)
        except OSError:
            return _unique_attempt_id()


def _bump_durable_counter(target: Path, attempt: int | str) -> None:
    """Keep the sidecar counter at least `attempt` when an explicit integer attempt is written."""
    if not (isinstance(attempt, int) and not isinstance(attempt, bool)):
        return
    counter_path = _attempt_counter_path(target)
    lock = _lock_for_path(counter_path)
    try:
        with lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(counter_path, "a+b") as fh:
                locked = _flock_ex(fh.fileno())
                if not locked:
                    return
                try:
                    fh.seek(0)
                    raw_counter = fh.read().decode("ascii", errors="ignore").strip()
                    try:
                        stored = int(raw_counter) if raw_counter else 0
                    except ValueError:
                        stored = 0
                    if attempt > stored:
                        fh.seek(0)
                        fh.truncate(0)
                        fh.write(f"{attempt}\n".encode("ascii"))
                        fh.flush()
                finally:
                    _flock_un(fh.fileno(), locked)
    except OSError:
        pass


def _open_for_append(target: Path):
    """Open `target` for locked binary append, allowing read-back when permissions permit."""
    try:
        return open(target, "a+b"), True
    except PermissionError:
        return open(target, "ab"), False


def append_jsonl_record(
    path: Path | str,
    record: Mapping[str, Any],
    *,
    on_error: Callable[[Exception], None] | None = None,
) -> dict[str, Any] | None:
    """Append one JSON object as a single line to `path` and flush immediately.

    Returns the sanitized record dict on success, or `None` on failure (never raises for I/O errors).
    """
    target = Path(path)
    try:
        sanitized, line = _encode_jsonl_line(record)
        lock = _lock_for_path(target)
        with lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            fh, readable = _open_for_append(target)
            with fh:
                locked = _flock_ex(fh.fileno())
                try:
                    encoded = (line + "\n").encode("utf-8")
                    if locked:
                        prefix = b""
                        if readable:
                            fh.seek(0, os.SEEK_END)
                            size = fh.tell()
                            if size > 0:
                                fh.seek(size - 1, os.SEEK_SET)
                                if fh.read(1) != b"\n":
                                    prefix = b"\n"
                                fh.seek(0, os.SEEK_END)
                        else:
                            # Write-only file: we cannot inspect the final byte, so separate from any potential
                            # truncated trailing line whenever the file is non-empty.
                            try:
                                if os.fstat(fh.fileno()).st_size > 0:
                                    prefix = b"\n"
                            except OSError:
                                prefix = b"\n"
                        fh.write(prefix + encoded)
                        fh.flush()
                    else:
                        # Without flock, use a single O_APPEND write (with a leading newline when non-empty to
                        # avoid joining onto a truncated trailing line) without mutating shared read/seek state.
                        prefix = b""
                        try:
                            if os.fstat(fh.fileno()).st_size > 0:
                                prefix = b"\n"
                        except OSError:
                            pass
                        os.write(fh.fileno(), prefix + encoded)
                finally:
                    _flock_un(fh.fileno(), locked)
        return sanitized
    except Exception as exc:  # noqa: BLE001 - logging must never abort a run
        if on_error is not None:
            on_error(exc)
        else:
            print(f"WARNING: failed to append event log {target}: {exc}", file=sys.stderr)
        return None


def read_jsonl_records(path: Path | str) -> list[dict[str, Any]]:
    """Read valid JSON object lines from a JSONL file; returns `[]` if missing or unreadable."""
    target = Path(path)
    try:
        raw_lines = read_lines(target, errors="replace")
    except (OSError, UnicodeError):
        return []
    records: list[dict[str, Any]] = []
    for raw in raw_lines:
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def read_step_events(run_dir: Path | str, step: str) -> list[dict[str, Any]]:
    """Read recorded events from `<run-dir>/logs/<step>.jsonl`."""
    return read_jsonl_records(step_log_path(run_dir, step))


def next_attempt(path: Path | str) -> int:
    """Determine the next integer attempt number by scanning existing records and sidecar counter."""
    target = Path(path)
    disk_max = _max_int_attempt(read_jsonl_records(target))
    stored = 0
    try:
        raw = _attempt_counter_path(target).read_text(encoding="ascii", errors="ignore").strip()
        if raw:
            stored = int(raw)
    except (OSError, ValueError):
        stored = 0
    return max(disk_max, stored) + 1


class StepEventLogger:
    """Append-only structured JSONL logger for a single CLI step under `<run-dir>/logs/<step>.jsonl`."""

    def __init__(
        self,
        run_dir: Path | str | None,
        step: str,
        *,
        attempt: int | str | None = None,
        enabled: bool = True,
        clock: Callable[[], datetime] | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.step = validate_step_name(step)
        self.run_dir: Path | None = Path(run_dir) if run_dir is not None else None
        self.enabled: bool = bool(enabled and self.run_dir is not None)
        self.path: Path | None = step_log_path(self.run_dir, self.step) if self.run_dir is not None else None
        self._clock = clock
        self._monotonic = monotonic or time.monotonic
        self._started_monotonic: float = float(self._monotonic())
        if attempt is not None:
            if isinstance(attempt, bool) or not isinstance(attempt, (int, str)) or (
                isinstance(attempt, str) and not attempt
            ):
                raise ValueError(f"attempt must be an int or non-empty str, got {attempt!r}")
            self._attempt: int | str | None = attempt
            self._explicit_attempt = True
        elif not self.enabled or self.path is None:
            self._attempt = 1
            self._explicit_attempt = False
        else:
            self._attempt = None
            self._explicit_attempt = False
        self._attempt_lock = threading.Lock()
        self._warned_write_error = False

    def _ensure_attempt(self, *, raise_on_dir_error: bool = False) -> int | str:
        if self._attempt is not None:
            return self._attempt
        with self._attempt_lock:
            if self._attempt is not None:
                return self._attempt
            if not self.enabled or self.path is None:
                self._attempt = 1
                return self._attempt
            try:
                self._attempt = _reserve_durable_attempt(self.path)
            except OSError:
                if raise_on_dir_error:
                    raise
                self._attempt = _unique_attempt_id()
            return self._attempt

    @property
    def attempt(self) -> int | str:
        return self._ensure_attempt(raise_on_dir_error=False)

    def __enter__(self) -> StepEventLogger:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """No-op close hook for context-manager symmetry (each emit flushes and closes)."""

    def elapsed_s(self) -> float:
        """Seconds elapsed since this step logger was initialized."""
        return max(0.0, round(float(self._monotonic()) - self._started_monotonic, 6))

    def _handle_write_error(self, exc: Exception) -> None:
        if not self._warned_write_error:
            self._warned_write_error = True
            print(f"WARNING: failed to append event log {self.path}: {exc}", file=sys.stderr)

    def _emit(
        self,
        event: str,
        fields: Mapping[str, Any],
        *,
        default_duration_to_elapsed: bool = False,
    ) -> dict[str, Any] | None:
        if not self.enabled or self.path is None:
            return None
        try:
            attempt = self._ensure_attempt(raise_on_dir_error=True)
        except Exception as exc:  # noqa: BLE001 - logging must never abort a run
            self._handle_write_error(exc)
            return None
        ts, ts_unix = now_timestamp(self._clock)
        elapsed = self.elapsed_s()
        record: dict[str, Any] = {
            "ts": ts,
            "ts_unix": ts_unix,
            "step": self.step,
            "event": str(event),
            "attempt": attempt,
            "elapsed_s": elapsed,
        }
        for key, value in fields.items():
            if key not in ENVELOPE_KEYS:
                record[key] = value
        if default_duration_to_elapsed and "duration_s" not in record:
            record["duration_s"] = elapsed
        written = append_jsonl_record(self.path, record, on_error=self._handle_write_error)
        if written is not None:
            self._warned_write_error = False
            if self._explicit_attempt:
                _bump_durable_counter(self.path, attempt)
        return written

    def emit(self, event: str, /, **fields: Any) -> dict[str, Any] | None:
        """Append one event record with the common envelope and flush immediately."""
        return self._emit(event, fields)

    def start(self, **fields: Any) -> dict[str, Any] | None:
        return self._emit("start", fields)

    def done(self, **fields: Any) -> dict[str, Any] | None:
        return self._emit("done", fields, default_duration_to_elapsed=True)

    def refused(self, reason: str | None = None, **fields: Any) -> dict[str, Any] | None:
        if reason is not None:
            fields.setdefault("reason", reason)
        return self._emit("refused", fields, default_duration_to_elapsed=True)

    def error(self, err: BaseException | str | None = None, **fields: Any) -> dict[str, Any] | None:
        if isinstance(err, BaseException):
            fields.setdefault("error_type", type(err).__name__)
            fields.setdefault("reason", str(err))
        elif err is not None:
            fields.setdefault("reason", str(err))
        return self._emit("error", fields, default_duration_to_elapsed=True)
