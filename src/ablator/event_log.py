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
import shutil
import subprocess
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

    def _with_batch_fallback_fields(self, fields: dict[str, Any]) -> dict[str, Any]:
        fb = batch_size_fallback_info(self.step)
        if fb is not None:
            fields.setdefault("batch_size_fallback", fb)
            fields.setdefault("batch_size", fb["final_batch_size"])
        return fields

    def start(self, **fields: Any) -> dict[str, Any] | None:
        if not self.enabled or self.path is None:
            return None
        return self._emit("start", self._with_batch_fallback_fields(dict(fields)))

    def done(self, **fields: Any) -> dict[str, Any] | None:
        if not self.enabled or self.path is None:
            return None
        return self._emit("done", self._with_batch_fallback_fields(dict(fields)), default_duration_to_elapsed=True)

    def refused(self, reason: str | None = None, **fields: Any) -> dict[str, Any] | None:
        if reason is not None:
            fields.setdefault("reason", reason)
        return self._emit("refused", fields, default_duration_to_elapsed=True)

    def error(self, err: BaseException | str | None = None, **fields: Any) -> dict[str, Any] | None:
        if not self.enabled or self.path is None:
            return None
        if isinstance(err, BaseException):
            fields.setdefault("error_type", type(err).__name__)
            fields.setdefault("reason", str(err))
        elif err is not None:
            fields.setdefault("reason", str(err))
        return self._emit("error", self._with_batch_fallback_fields(dict(fields)), default_duration_to_elapsed=True)


# Internal env vars propagated by run.sh during batch-size shrink fallback (issue #1492).
# Kept in event_log.py (stdlib-only) so StepEventLogger and timing.py do not pull in torch.
BATCH_SIZE_FALLBACK_PHASE_ENV = "ABULATOR_BATCH_SIZE_FALLBACK_PHASE"
BATCH_SIZE_FALLBACK_INITIAL_ENV = "ABULATOR_BATCH_SIZE_FALLBACK_INITIAL"
BATCH_SIZE_FALLBACK_CURRENT_ENV = "ABULATOR_BATCH_SIZE_FALLBACK_CURRENT"
BATCH_SIZE_FALLBACK_HISTORY_ENV = "ABULATOR_BATCH_SIZE_FALLBACK_HISTORY"
BATCH_SIZE_FALLBACK_RETRIES_ENV = "ABULATOR_BATCH_SIZE_FALLBACK_RETRIES"


def _parse_pos_int_env(name: str) -> int | None:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val > 0 else None


def batch_size_fallback_info(step: str | None = None) -> dict[str, Any] | None:
    """Structured batch-size shrink fallback state propagated by `run.sh`, or None when inactive (issue #1492)."""
    retries = _parse_pos_int_env(BATCH_SIZE_FALLBACK_RETRIES_ENV)
    if retries is None:
        return None
    phase = (os.environ.get(BATCH_SIZE_FALLBACK_PHASE_ENV) or "").strip() or None
    if step is not None and phase is not None and phase != str(step).strip():
        return None
    initial = _parse_pos_int_env(BATCH_SIZE_FALLBACK_INITIAL_ENV)
    current = _parse_pos_int_env(BATCH_SIZE_FALLBACK_CURRENT_ENV)
    if initial is None or current is None:
        return None
    history_raw = (os.environ.get(BATCH_SIZE_FALLBACK_HISTORY_ENV) or "").strip()
    history: list[int] = []
    if history_raw:
        for tok in history_raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                val = int(tok)
            except ValueError:
                history = []
                break
            if val <= 0:
                history = []
                break
            history.append(val)
    if not history:
        history = [initial, current] if initial != current else [current]
    return {
        "phase": phase,
        "initial_batch_size": initial,
        "final_batch_size": current,
        "history": history,
        "retries": retries,
    }


HARDWARE_LOG_STEP = "hardware"
DEFAULT_HARDWARE_INTERVAL_S = 20.0
HARDWARE_INTERVAL_ENV = "ABLATOR_HARDWARE_LOG_INTERVAL"
HARDWARE_ENABLED_ENV = "ABLATOR_HARDWARE_LOG"
_BYTES_PER_MIB = float(1 << 20)
_CGROUP_V1_UNLIMITED = 1 << 62


def hardware_log_path(run_dir: Path | str) -> Path:
    """Return `<run-dir>/logs/hardware.jsonl`."""
    return step_log_path(run_dir, HARDWARE_LOG_STEP)


def read_hardware_metrics(run_dir: Path | str) -> list[dict[str, Any]]:
    """Read recorded hardware metrics from `<run-dir>/logs/hardware.jsonl`."""
    return read_jsonl_records(hardware_log_path(run_dir))


def hardware_logging_enabled() -> bool:
    """Return whether background hardware metrics logging is enabled by environment."""
    raw = (os.environ.get(HARDWARE_ENABLED_ENV) or "").strip().lower()
    return raw not in ("0", "false", "off", "no")


def resolve_hardware_interval(interval_s: float | None = None) -> float:
    """Resolve sampling interval in seconds from explicit argument or `ABLATOR_HARDWARE_LOG_INTERVAL`."""
    if interval_s is not None:
        val = float(interval_s)
        return val if math.isfinite(val) else DEFAULT_HARDWARE_INTERVAL_S
    raw = (os.environ.get(HARDWARE_INTERVAL_ENV) or "").strip()
    if not raw:
        return DEFAULT_HARDWARE_INTERVAL_S
    try:
        val = float(raw)
    except ValueError:
        print(
            f"WARNING: invalid {HARDWARE_INTERVAL_ENV}={raw!r}; using default {DEFAULT_HARDWARE_INTERVAL_S}s",
            file=sys.stderr,
        )
        return DEFAULT_HARDWARE_INTERVAL_S
    if not math.isfinite(val):
        return DEFAULT_HARDWARE_INTERVAL_S
    return val


def _parse_visible_gpu_tokens(env_val: str | None) -> tuple[bool, list[str] | None]:
    """Parse `CUDA_VISIBLE_DEVICES`.

    Returns `(any_visible, tokens)` where `tokens is None` means all GPUs are visible without filtering.
    """
    if env_val is None:
        return True, None
    stripped = env_val.strip()
    if not stripped or stripped.lower() in ("-1", "none", "nodevfiles"):
        return False, []
    tokens: list[str] = []
    for raw_tok in stripped.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok == "-1":
            break
        tokens.append(tok)
    if not tokens:
        return False, []
    return True, tokens


def _is_numeric_gpu_token(token: str) -> bool:
    try:
        int(token)
        return True
    except ValueError:
        return False


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    if not text or text.lower() in ("n/a", "[n/a]", "[not supported]", "not supported", "none", "null"):
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


_NVIDIA_SMI_TIMEOUT_S = 2.0


def _normalize_gpu_uuid(raw: Any) -> str:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw or "")
    return text.strip().lower().removeprefix("gpu-")


def _cuda_visible_uuids_from_torch() -> list[str] | None:
    """Return normalized GPU UUIDs in CUDA runtime's own visible order WITHOUT initializing CUDA.

    Only queries `torch.cuda.get_device_properties` when PyTorch CUDA has already been initialized by the caller,
    so background hardware sampling never creates a CUDA context on CPU runs or before forked worker startup.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not cuda.is_initialized():
            return None
        count = int(cuda.device_count())
        if count <= 0:
            return None
        uuids: list[str] = []
        for idx in range(count):
            props = cuda.get_device_properties(idx)
            raw_uuid = getattr(props, "uuid", None)
            if not raw_uuid:
                return None
            uuids.append(_normalize_gpu_uuid(raw_uuid))
        return uuids
    except Exception:  # noqa: BLE001
        return None


def _select_visible_gpu_rows(
    all_rows: list[dict[str, Any]],
    visible_tokens: list[str] | None,
    torch_uuids: list[str] | None,
) -> list[dict[str, Any]] | None:
    """Order and filter `(phys_index, pci_bus_id, uuid_norm, entry)` rows to match CUDA's visible devices."""
    if not all_rows:
        return []
    rows_by_uuid = {r["uuid_norm"]: r["entry"] for r in all_rows if r.get("uuid_norm")}

    if torch_uuids is not None:
        matched: list[dict[str, Any]] = []
        for vis_idx, norm_uuid in enumerate(torch_uuids):
            entry = rows_by_uuid.get(norm_uuid)
            if entry is None:
                prefix_matches = [v for k, v in rows_by_uuid.items() if k.startswith(norm_uuid)]
                if len(prefix_matches) == 1:
                    entry = prefix_matches[0]
            if entry is None:
                return None
            matched.append({**entry, "index": vis_idx})
        return matched

    cuda_order = (os.environ.get("CUDA_DEVICE_ORDER") or "").strip().upper()
    pci_order_verified = cuda_order == "PCI_BUS_ID" and all(bool(r.get("pci_bus_id")) for r in all_rows)
    index_order_verified = len(all_rows) <= 1 or pci_order_verified
    if pci_order_verified:
        indexed_rows = sorted(all_rows, key=lambda r: (str(r.get("pci_bus_id") or ""), int(r["phys_index"])))
    else:
        indexed_rows = all_rows
    rows_by_index = {str(pos): r["entry"] for pos, r in enumerate(indexed_rows)}

    if visible_tokens is None:
        if index_order_verified:
            return [{**r["entry"], "index": pos} for pos, r in enumerate(indexed_rows)]
        # Under default FASTEST_FIRST on multi-GPU hosts before CUDA initializes, NVML physical order may differ
        # from CUDA's device indices; report physical metrics without claiming an unverified CUDA index.
        return [
            {**r["entry"], "index": None, "nvml_index": int(r["phys_index"]), "scope": "visible_unordered"}
            for r in all_rows
        ]

    if any(_is_numeric_gpu_token(tok) for tok in visible_tokens) and not index_order_verified:
        # Under default FASTEST_FIRST on multi-GPU hosts when CUDA UUIDs are unavailable, numeric
        # CUDA_VISIBLE_DEVICES tokens cannot be mapped to physical GPUs without guessing. Preserve full
        # NVML/nvidia-smi utilization & power metrics while explicitly marking them `scope="host_unfiltered"`
        # and `index=None` so consumers never confuse host-wide physical rows with visible-device metrics.
        return [
            {**r["entry"], "index": None, "nvml_index": int(r["phys_index"]), "scope": "host_unfiltered"}
            for r in all_rows
        ]

    selected: list[dict[str, Any]] = []
    for vis_idx, tok in enumerate(visible_tokens):
        if _is_numeric_gpu_token(tok):
            entry = rows_by_index.get(str(int(tok)))
        else:
            if not rows_by_uuid:
                return None
            norm_tok = _normalize_gpu_uuid(tok)
            entry = None
            if norm_tok:
                entry = rows_by_uuid.get(norm_tok)
                if entry is None:
                    prefix_matches = [v for k, v in rows_by_uuid.items() if k.startswith(norm_tok)]
                    if len(prefix_matches) == 1:
                        entry = prefix_matches[0]
        if entry is None:
            break
        selected.append({**entry, "index": vis_idx})
    return selected


def _collect_gpus_pynvml(
    visible_tokens: list[str] | None,
    torch_uuids: list[str] | None = None,
) -> list[dict[str, Any]] | None:
    try:
        import pynvml  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None
    try:
        pynvml.nvmlInit()
    except Exception:  # noqa: BLE001
        return None
    try:
        count = int(pynvml.nvmlDeviceGetCount())
        all_rows: list[dict[str, Any]] = []
        for phys_idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(phys_idx)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            try:
                raw_uuid = pynvml.nvmlDeviceGetUUID(handle)
                uuid_norm = _normalize_gpu_uuid(raw_uuid)
            except Exception:  # noqa: BLE001
                uuid_norm = ""
            pci_bus_id = ""
            try:
                raw_bus = pynvml.nvmlDeviceGetPciInfo(handle).busId
                pci_bus_id = (
                    raw_bus.decode("ascii", errors="ignore") if isinstance(raw_bus, bytes) else str(raw_bus or "")
                ).strip().lower()
            except Exception:  # noqa: BLE001
                pci_bus_id = ""
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util_pct: float | None = None
            try:
                util_pct = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:  # noqa: BLE001
                util_pct = None
            power_w: float | None = None
            try:
                power_w = round(float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0, 2)
            except Exception:  # noqa: BLE001
                power_w = None
            all_rows.append(
                {
                    "phys_index": phys_idx,
                    "pci_bus_id": pci_bus_id,
                    "uuid_norm": uuid_norm,
                    "entry": {
                        "index": phys_idx,
                        "name": name,
                        "mem_used_mb": round(float(mem.used) / _BYTES_PER_MIB, 2),
                        "mem_total_mb": round(float(mem.total) / _BYTES_PER_MIB, 2),
                        "util_pct": util_pct,
                        "power_w": power_w,
                    },
                }
            )
        return _select_visible_gpu_rows(all_rows, visible_tokens, torch_uuids)
    except Exception:  # noqa: BLE001
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def _collect_gpus_nvidia_smi(
    visible_tokens: list[str] | None,
    torch_uuids: list[str] | None = None,
) -> list[dict[str, Any]] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,pci.bus_id,uuid,name,memory.used,memory.total,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=_NVIDIA_SMI_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    all_rows: list[dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        idx_str, pci_bus_id, uuid_str, name, used_s, total_s, util_s, power_s = parts[:8]
        try:
            phys_idx = int(idx_str)
        except ValueError:
            continue
        all_rows.append(
            {
                "phys_index": phys_idx,
                "pci_bus_id": pci_bus_id.lower(),
                "uuid_norm": _normalize_gpu_uuid(uuid_str),
                "entry": {
                    "index": phys_idx,
                    "name": name,
                    "mem_used_mb": _parse_optional_float(used_s),
                    "mem_total_mb": _parse_optional_float(total_s),
                    "util_pct": _parse_optional_float(util_s),
                    "power_w": _parse_optional_float(power_s),
                },
            }
        )
    return _select_visible_gpu_rows(all_rows, visible_tokens, torch_uuids)


def _collect_gpus_torch() -> list[dict[str, Any]]:
    torch = sys.modules.get("torch")
    if torch is None:
        return []
    try:
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not cuda.is_initialized():
            return []
        count = int(cuda.device_count())
        out: list[dict[str, Any]] = []
        for idx in range(count):
            free, total = cuda.mem_get_info(idx)
            used = max(int(total) - int(free), 0)
            out.append(
                {
                    "index": idx,
                    "name": str(cuda.get_device_name(idx)),
                    "mem_used_mb": round(used / _BYTES_PER_MIB, 2),
                    "mem_total_mb": round(int(total) / _BYTES_PER_MIB, 2),
                    "util_pct": None,
                    "power_w": None,
                }
            )
        return out
    except Exception:  # noqa: BLE001
        return []


def collect_gpu_metrics() -> list[dict[str, Any]]:
    """Collect metrics for all visible GPUs; returns `[]` on CPU-only environments without raising."""
    any_visible, visible_tokens = _parse_visible_gpu_tokens(os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not any_visible:
        return []
    torch_uuids = _cuda_visible_uuids_from_torch()
    pynvml_res = _collect_gpus_pynvml(visible_tokens, torch_uuids)
    if pynvml_res is not None:
        return pynvml_res
    smi_res = _collect_gpus_nvidia_smi(visible_tokens, torch_uuids)
    if smi_res is not None:
        return smi_res
    return _collect_gpus_torch()


def _read_key_value_int_file(path: str) -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        with open(path, encoding="ascii") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) >= 2:
                    try:
                        values[parts[0]] = int(parts[1])
                    except ValueError:
                        continue
    except OSError:
        pass
    return values


def _unescape_mountinfo_path(raw: str) -> str:
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _resolve_cgroup_mount_and_parts(
    *,
    preferred_root: str,
    default_root: str,
    cgroup_rel: str,
    fs_type: str,
    controller: str | None,
    proc_mountinfo: str,
) -> tuple[str, list[str]] | None:
    """Resolve `(mount_point, relative_parts)` accounting for subtree mount roots in `/proc/self/mountinfo`."""
    rel_parts = [p for p in cgroup_rel.split("/") if p]
    preferred_norm = preferred_root.rstrip("/") or "/"
    default_norm = default_root.rstrip("/") or "/"

    mounts: list[tuple[str, str]] = []
    try:
        with open(proc_mountinfo, encoding="ascii", errors="replace") as fh:
            for line in fh:
                pre, sep, post = line.partition(" - ")
                if not sep:
                    continue
                pre_parts = pre.split()
                post_parts = post.split()
                if len(pre_parts) < 5 or len(post_parts) < 3:
                    continue
                if post_parts[0] != fs_type:
                    continue
                if controller is not None and controller not in post_parts[2].split(","):
                    continue
                mount_root = _unescape_mountinfo_path(pre_parts[3])
                mount_point = _unescape_mountinfo_path(pre_parts[4]).rstrip("/") or "/"
                mounts.append((mount_point, mount_root))
    except OSError:
        mounts = []

    exact_matches = [m for m in mounts if m[0] == preferred_norm]
    if exact_matches:
        candidates = exact_matches
    elif preferred_norm == default_norm and mounts:
        candidates = mounts
    else:
        # Synthetic/custom root not listed in proc_mountinfo (e.g. unit tests using tmp_path): treat root as `/`.
        return preferred_norm, rel_parts

    for mount_point, mount_root in candidates:
        root_parts = [p for p in mount_root.split("/") if p]
        if not root_parts:
            return mount_point, rel_parts
        if ".." in root_parts:
            continue
        if rel_parts[: len(root_parts)] == root_parts:
            return mount_point, rel_parts[len(root_parts) :]
    return None


def _collect_cgroup_v2_ram(
    root: str,
    proc_cgroup: str,
    proc_mountinfo: str = "/proc/self/mountinfo",
) -> dict[str, Any]:
    try:
        with open(proc_cgroup, encoding="ascii") as fh:
            rel = next((ln.strip().split("::", 1)[1] for ln in fh if ln.startswith("0::")), None)
    except OSError:
        return {}
    if rel is None:
        return {}
    resolved = _resolve_cgroup_mount_and_parts(
        preferred_root=root,
        default_root="/sys/fs/cgroup",
        cgroup_rel=rel,
        fs_type="cgroup2",
        controller=None,
        proc_mountinfo=proc_mountinfo,
    )
    if resolved is None:
        return {}
    mount_point, parts = resolved
    leaf = mount_point + ("/" + "/".join(parts) if parts else "")
    info: dict[str, Any] = {}
    try:
        with open(leaf + "/memory.current", encoding="ascii") as fh:
            info["cgroup_cur_mb"] = round(int(fh.read().strip()) / _BYTES_PER_MIB, 2)
    except (OSError, ValueError):
        pass
    smallest_max: int | None = None
    for depth in range(len(parts), -1, -1):
        base = mount_point + ("/" + "/".join(parts[:depth]) if depth else "")
        try:
            with open(base + "/memory.max", encoding="ascii") as fh:
                raw_max = fh.read().strip()
            if raw_max == "max":
                continue
            cap = int(raw_max)
            smallest_max = cap if smallest_max is None else min(smallest_max, cap)
        except (OSError, ValueError):
            continue
    if smallest_max is not None:
        info["cgroup_max_mb"] = round(smallest_max / _BYTES_PER_MIB, 2)
    stat = _read_key_value_int_file(leaf + "/memory.stat")
    if "anon" in stat:
        info["cgroup_anon_mb"] = round(stat["anon"] / _BYTES_PER_MIB, 2)
    if "shmem" in stat:
        info["cgroup_shmem_mb"] = round(stat["shmem"] / _BYTES_PER_MIB, 2)
    events = _read_key_value_int_file(leaf + "/memory.events")
    if "oom_kill" in events:
        info["cgroup_oom_kill"] = int(events["oom_kill"])
    return info


def _collect_cgroup_v1_ram(
    root: str,
    proc_cgroup: str,
    proc_mountinfo: str = "/proc/self/mountinfo",
) -> dict[str, Any]:
    try:
        with open(proc_cgroup, encoding="ascii") as fh:
            rel = None
            for line in fh:
                fields = line.strip().split(":", 2)
                if len(fields) == 3 and "memory" in fields[1].split(","):
                    rel = fields[2]
                    break
    except OSError:
        return {}
    if rel is None:
        return {}
    resolved = _resolve_cgroup_mount_and_parts(
        preferred_root=root,
        default_root="/sys/fs/cgroup/memory",
        cgroup_rel=rel,
        fs_type="cgroup",
        controller="memory",
        proc_mountinfo=proc_mountinfo,
    )
    if resolved is None:
        return {}
    mount_point, parts = resolved
    leaf = mount_point + ("/" + "/".join(parts) if parts else "")
    info: dict[str, Any] = {}
    try:
        with open(leaf + "/memory.usage_in_bytes", encoding="ascii") as fh:
            info["cgroup_cur_mb"] = round(int(fh.read().strip()) / _BYTES_PER_MIB, 2)
    except (OSError, ValueError):
        pass
    smallest_max: int | None = None
    for depth in range(len(parts), -1, -1):
        base = mount_point + ("/" + "/".join(parts[:depth]) if depth else "")
        try:
            with open(base + "/memory.limit_in_bytes", encoding="ascii") as fh:
                cap = int(fh.read().strip())
            if cap >= _CGROUP_V1_UNLIMITED:
                continue
            smallest_max = cap if smallest_max is None else min(smallest_max, cap)
        except (OSError, ValueError):
            continue
    if smallest_max is not None:
        info["cgroup_max_mb"] = round(smallest_max / _BYTES_PER_MIB, 2)
    stat = _read_key_value_int_file(leaf + "/memory.stat")
    if "rss" in stat:
        info["cgroup_anon_mb"] = round(stat["rss"] / _BYTES_PER_MIB, 2)
    if "shmem" in stat:
        info["cgroup_shmem_mb"] = round(stat["shmem"] / _BYTES_PER_MIB, 2)
    oom = _read_key_value_int_file(leaf + "/memory.oom_control")
    if "oom_kill" in oom:
        info["cgroup_oom_kill"] = int(oom["oom_kill"])
    return info


def collect_ram_metrics(
    *,
    meminfo_path: str = "/proc/meminfo",
    cgroup_v2_root: str = "/sys/fs/cgroup",
    cgroup_v1_root: str = "/sys/fs/cgroup/memory",
    proc_cgroup: str = "/proc/self/cgroup",
    proc_mountinfo: str = "/proc/self/mountinfo",
) -> dict[str, Any]:
    """Collect host RAM and (when available) cgroup memory metrics in MiB."""
    mem_kb: dict[str, int] = {}
    try:
        with open(meminfo_path, encoding="ascii") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable", "MemFree", "Buffers", "Cached"):
                    fields = rest.strip().split()
                    if fields:
                        try:
                            mem_kb[key] = int(fields[0])
                        except ValueError:
                            continue
    except OSError:
        pass
    total_kb = mem_kb.get("MemTotal")
    avail_kb = mem_kb.get("MemAvailable")
    if avail_kb is None and "MemFree" in mem_kb:
        avail_kb = mem_kb["MemFree"] + mem_kb.get("Buffers", 0) + mem_kb.get("Cached", 0)
    total_mb = round(total_kb / 1024.0, 2) if total_kb is not None else None
    avail_mb = round(avail_kb / 1024.0, 2) if avail_kb is not None else None
    used_mb = round(max(total_mb - avail_mb, 0.0), 2) if (total_mb is not None and avail_mb is not None) else None
    ram: dict[str, Any] = {
        "used_mb": used_mb,
        "available_mb": avail_mb,
        "total_mb": total_mb,
    }
    cg = _collect_cgroup_v2_ram(cgroup_v2_root, proc_cgroup, proc_mountinfo)
    if not cg:
        cg = _collect_cgroup_v1_ram(cgroup_v1_root, proc_cgroup, proc_mountinfo)
    ram.update(cg)
    return ram


class CpuUtilizationReader:
    """Stateful aggregate CPU utilization reader based on `/proc/stat` deltas (no per-core bloat)."""

    def __init__(self, stat_path: str = "/proc/stat") -> None:
        self._stat_path = stat_path
        self._prev: tuple[int, int] | None = self._read_totals()

    def _read_totals(self) -> tuple[int, int] | None:
        try:
            with open(self._stat_path, encoding="ascii") as fh:
                first = fh.readline().strip()
        except OSError:
            return None
        parts = first.split()
        if len(parts) < 5 or parts[0] != "cpu":
            return None
        try:
            nums = [int(x) for x in parts[1:]]
        except ValueError:
            return None
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        # /proc/stat fields 8 (guest) and 9 (guest_nice) are already included in user (0) and nice (1).
        total = sum(nums[:8])
        return total, idle

    def read(self) -> dict[str, Any]:
        cur = self._read_totals()
        if cur is None:
            return {"cpu_pct": None}
        prev = self._prev
        self._prev = cur
        if prev is None:
            return {"cpu_pct": None}
        d_total = cur[0] - prev[0]
        d_idle = cur[1] - prev[1]
        if d_total <= 0:
            return {"cpu_pct": None}
        busy_pct = 100.0 * (1.0 - max(d_idle, 0) / float(d_total))
        return {"cpu_pct": round(max(0.0, min(100.0, busy_pct)), 2)}


class HardwareMetricsSampler:
    """Daemon-thread hardware sampler writing periodic snapshots to `<run-dir>/logs/hardware.jsonl` (issue #1369)."""

    def __init__(
        self,
        run_dir: Path | str | None,
        step: str,
        *,
        interval_s: float | None = None,
        enabled: bool | None = None,
        clock: Callable[[], datetime] | None = None,
        gpu_collector: Callable[[], list[dict[str, Any]]] | None = None,
        ram_collector: Callable[[], dict[str, Any]] | None = None,
        cpu_collector: Callable[[], dict[str, Any]] | None = None,
        pid: int | None = None,
    ) -> None:
        self.step = validate_step_name(step)
        self.run_dir: Path | None = Path(run_dir) if run_dir is not None else None
        self.path: Path | None = hardware_log_path(self.run_dir) if self.run_dir is not None else None
        self.interval_s: float = resolve_hardware_interval(interval_s)
        env_enabled = hardware_logging_enabled() if enabled is None else bool(enabled)
        self.enabled: bool = bool(env_enabled and self.run_dir is not None and self.interval_s > 0.0)
        self._clock = clock
        self._gpu_collector = gpu_collector or collect_gpu_metrics
        self._ram_collector = ram_collector or collect_ram_metrics
        self._cpu_reader = CpuUtilizationReader() if cpu_collector is None else None
        self._cpu_collector = cpu_collector or self._cpu_reader.read  # type: ignore[union-attr]
        self.pid: int = os.getpid() if pid is None else int(pid)
        self._stop_event: threading.Event | None = None
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._warned_write_error = False

    def _handle_write_error(self, exc: Exception) -> None:
        if not self._warned_write_error:
            self._warned_write_error = True
            print(f"WARNING: failed to append hardware log {self.path}: {exc}", file=sys.stderr)

    def _sample_record(self, *, cancel_event: threading.Event | None = None) -> dict[str, Any] | None:
        if not self.enabled or self.path is None:
            return None
        ts, ts_unix = now_timestamp(self._clock)
        try:
            gpus = list(self._gpu_collector() or [])
        except Exception:  # noqa: BLE001 - sampler must never abort a run
            gpus = []
        try:
            ram = dict(self._ram_collector() or {})
        except Exception:  # noqa: BLE001
            ram = {}
        try:
            cpu = dict(self._cpu_collector() or {})
        except Exception:  # noqa: BLE001
            cpu = {"cpu_pct": None}
        if cancel_event is not None and cancel_event.is_set():
            return None
        record: dict[str, Any] = {
            "ts": ts,
            "ts_unix": ts_unix,
            "step": self.step,
            "pid": self.pid,
            "gpus": gpus,
            "ram": ram,
            "cpu": cpu,
        }
        written = append_jsonl_record(self.path, record, on_error=self._handle_write_error)
        if written is not None:
            self._warned_write_error = False
        return written

    def sample_once(self) -> dict[str, Any] | None:
        """Collect one hardware metrics snapshot and append it immediately to `hardware.jsonl`."""
        return self._sample_record()

    def _run_loop(self, stop_event: threading.Event) -> None:
        while not stop_event.wait(self.interval_s):
            self._sample_record(cancel_event=stop_event)

    def start(self) -> None:
        """Record an initial snapshot and start the background daemon sampling thread."""
        if not self.enabled:
            return
        with self._state_lock:
            existing = self._thread
            existing_stop = self._stop_event
            if existing is not None and existing.is_alive():
                if existing_stop is not None and not existing_stop.is_set():
                    return
            else:
                existing = None
        if existing is not None and existing is not threading.current_thread():
            existing.join(timeout=_NVIDIA_SMI_TIMEOUT_S + 3.0)
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._sample_record(cancel_event=stop_event)
            thread = threading.Thread(
                target=self._run_loop,
                args=(stop_event,),
                name=f"ablator-hw-{self.step}",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self, *, timeout: float | None = None) -> None:
        """Stop the background sampling thread and wait for any in-flight sample to finish."""
        wait_s = (_NVIDIA_SMI_TIMEOUT_S + 3.0) if timeout is None else float(timeout)
        with self._state_lock:
            thread = self._thread
            if self._stop_event is not None:
                self._stop_event.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=wait_s)
        with self._state_lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None

    def __enter__(self) -> HardwareMetricsSampler:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
