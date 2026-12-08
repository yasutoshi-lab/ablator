"""Manifest handling: the center of provenance, config, seed, and judge-version recording.

Every CLI command appends to the manifest regardless of success/failure
(see docs/design.md section 2 and docs/evaluation.md 7-C-3).
"""

from __future__ import annotations

import datetime
import os
import shutil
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
# Bump on schema changes (docs/evaluation.md 7-C-3).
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
    record on disk is touched. The text goes to a file beside the record and replaces it in one rename, so a
    process killed mid-write leaves the earlier record rather than a truncated one.

    A rename puts a new file where the record was, so the record's own access is carried onto it first: its mode,
    its extended attributes (a POSIX ACL among them) and its group. A record whose access the staged file cannot
    take (a group this user is not in, another owner) is written in place as before, from the rendered text, rather
    than replaced by a file other users can read differently. A record that is a link is written where the link
    points, and a read-only record is refused as opening it for writing refused it (PR #439 review rounds 1-5).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False)
    target = run_dir / MANIFEST_NAME
    if target.is_symlink():
        target = target.resolve()
    existing = target.exists()
    if existing and not os.access(target, os.W_OK):
        raise PermissionError(f"{target} is not writable, so the record is not replaced")
    if existing and not os.access(target.parent, os.W_OK | os.X_OK):
        # A dir that lets this user write the record but not put a file beside it is written in place, as it was
        # before the staged write (PR #439 review round 6).
        with open(target, "w", encoding="utf-8") as f:
            f.write(text)
        return
    # One staged file per write, created exclusively, so two writers in the same process do not write into the same
    # file. Replacing a record, it is created readable by its owner alone until it takes the record's access; a new
    # record is created as `open(..., "w")` creates one, with the umask the system applies.
    staged = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if existing else 0o666)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if existing and not _take_access(staged, target):
            staged.unlink(missing_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(text)
            return
        os.replace(staged, target)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def _take_access(staged: Path, target: Path) -> bool:
    """Carry the record's mode, extended attributes and group onto the staged file, with this write's times; False
    when it cannot take them."""
    record = target.stat()
    # A record with another hard link is shared by that link too, and a rename would leave it on the old content,
    # so it is written in place (PR #439 review round 7).
    if record.st_nlink > 1 or os.stat(staged).st_uid != record.st_uid:
        return False
    try:
        shutil.copystat(target, staged)
        # copystat carries the old times too; the new content is this write's, so its times are now (PR #439
        # review round 6).
        os.utime(staged, None)
        if os.stat(staged).st_gid != record.st_gid:
            os.chown(staged, -1, record.st_gid)
    except OSError:
        return False
    # copystat adds the record's extended attributes but leaves any the staged file took from the dir (a default
    # ACL), so the two sets are compared whole: a staged file that would grant more than the record did is not put
    # in its place (PR #439 review round 7).
    return (stat.S_IMODE(os.stat(staged).st_mode) == stat.S_IMODE(record.st_mode)
            and _xattrs(staged) == _xattrs(target) is not None)


def _xattrs(path: Path) -> dict[str, bytes] | None:
    """The file's extended attributes, or None when they cannot be read; an empty dict where the system has none."""
    if not hasattr(os, "listxattr"):
        return {}
    try:
        return {name: os.getxattr(path, name) for name in os.listxattr(path)}
    except OSError:
        return None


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
