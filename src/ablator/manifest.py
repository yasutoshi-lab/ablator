"""Manifest handling: the center of provenance, config, seed, and judge-version recording.

Every CLI command appends to the manifest regardless of success/failure
(see docs/proposal.md section 2 and 7-C-3).
"""

from __future__ import annotations

import datetime
import os
import stat
import uuid
from pathlib import Path
from typing import Any

import yaml

MANIFEST_NAME = "manifest.yaml"
# The two sides of the claim a direction measurement supports (issue #70). Taking the direction out of the
# weights measures necessity: the behaviour goes when the direction is gone. Putting the same direction back in
# at the same alpha measures sufficiency: the behaviour appears when it is there. The record names which side
# this run read, and the side it read nothing on stays `unmeasured` rather than a number.
CLAIM_SIDES = ("necessity", "sufficiency")
# Bump on schema changes (docs/proposal.md 7-C-3).
# v2: the `edit` event is the per-call record — it carries the arm name, the gates that call
# searched against, and its own trace, so a second edit in the same run dir cannot erase the
# first arm's decision (issue #20).
# v3: the run names the environment it read on, so a second run that compares against this record
# can say whether the two read on the same environment (issue #150).
MANIFEST_VERSION = 3


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def create_run_dir(runs_root: Path, model_name: str, config_name: str) -> Path:
    """Create runs/<model>/<date>-<config>/ and return it."""
    date = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_model = model_name.replace("/", "--")
    run_dir = runs_root / safe_model / f"{date}-{config_name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def init_manifest(run_dir: Path, *, model: str, config: str, seed: int | None = None,
                  environment: dict[str, Any] | None = None) -> dict[str, Any]:
    """The record a run dir starts with.

    `environment` is what the run read on. A call that names nothing here records nothing, because a run cannot
    record an environment it did not read (issue #150).
    """
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "created_at": _now(),
        "model": model,
        "config": config,
        "seed": seed,
        "environment": environment,
        "events": [],
    }
    write(run_dir, manifest)
    return manifest


def load(run_dir: Path) -> dict[str, Any]:
    path = run_dir / MANIFEST_NAME
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def write(run_dir: Path, manifest: dict[str, Any]) -> None:
    """Persist the manifest so a failed write leaves the one before it (issue #400).

    The document is rendered to text before any file is opened, so a value YAML cannot represent raises before the
    record on disk is touched. The text goes to a file beside it and replaces the record in one rename, so a
    process killed mid-write leaves the earlier record rather than a truncated one.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False)
    target = run_dir / MANIFEST_NAME
    # One staged file per write, created exclusively, so two writers in the same process do not write into the
    # same file and rename it while the other is still writing (PR #439 review round 3).
    staged = run_dir / f".{MANIFEST_NAME}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    existing_mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    if existing_mode is not None and not os.access(target, os.W_OK):
        # A rename replaces a file whatever its own mode, so a record made read-only to keep it is refused here as
        # opening it for writing refused it (PR #439 review round 4).
        raise PermissionError(f"{target} is not writable, so the record is not replaced")
    try:
        # The staged file holds the whole record. Replacing a record, it is created readable by its owner alone and
        # given the record's mode only before the rename, so a record someone narrowed is not shown to other users
        # while it is written or after a kill. A new record is created as `open(..., "w")` creates one, the
        # process's umask applied by the system without the mask being read or changed (PR #439 review rounds 1-3).
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if existing_mode is not None else 0o666)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if existing_mode is not None:
            os.chmod(staged, existing_mode)
        os.replace(staged, target)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def append_event(run_dir: Path, manifest: dict[str, Any], event: str, *, status: str = "ok", **details: Any) -> None:
    """Append a timestamped event (a CLI step result) to the manifest and persist.

    An event the write could not persist is taken back out of the manifest in memory, so a value YAML cannot
    represent does not stay behind and fail every later append of the same process (issue #400).
    """
    entry: dict[str, Any] = {"time": _now(), "event": event, "status": status}
    if details:
        entry["details"] = details
    events = manifest.setdefault("events", [])
    events.append(entry)
    try:
        write(run_dir, manifest)
    except BaseException:
        # Taken out by identity, wherever it sits: another append can have put an entry after it (PR #439 review
        # round 4).
        for index in range(len(events) - 1, -1, -1):
            if events[index] is entry:
                del events[index]
                break
        raise


def update(manifest: dict[str, Any], **fields: Any) -> None:
    manifest.update(fields)
