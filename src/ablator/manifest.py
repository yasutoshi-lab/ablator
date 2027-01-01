"""Manifest handling: the center of provenance, config, seed, and judge-version recording.

Every CLI command appends to the manifest regardless of success/failure
(see docs/design.md section 2 and docs/evaluation.md 7-C-3).
"""

from __future__ import annotations

import contextlib
import copy
import datetime
import json
import os
import re
import shutil
import stat
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import yaml

# Prefer LibYAML C-backed loader/dumper when available for faster manifest I/O (issue #1086).
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def _yaml_load(stream):
    return yaml.load(stream, Loader=_YAML_LOADER)


def _yaml_dump(data, **kwargs):
    return yaml.dump(data, Dumper=_YAML_DUMPER, **kwargs)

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


_SAFE_RUN_DIR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_RUN_DIR_COMPONENT_LEN = 200


def _sanitize_run_dir_component(value: Any, *, fallback: str) -> str:
    """Sanitize a model or config name into a single safe path component (issue #1500).

    Removes NUL/control characters, path separators (`/`, `\\`), parent traversal sequences (`..`), and
    leading/trailing dots so manifest-supplied names can never traverse outside `runs_root`.
    """
    text = "" if value is None else str(value)
    text = "".join(ch for ch in text if ord(ch) >= 32 and ord(ch) != 127)
    text = text.replace("/", "--").replace("\\", "--")
    text = _SAFE_RUN_DIR_RE.sub("_", text)
    while ".." in text:
        text = text.replace("..", "_")
    text = text.strip(".-_")
    text = text[:_MAX_RUN_DIR_COMPONENT_LEN].rstrip(".-_")
    if not text or text in (".", ".."):
        return fallback
    return text


def create_run_dir(runs_root: Path, model_name: str, config_name: str) -> Path:
    """Create runs/<model>/<date>-<config>/ strictly inside `runs_root` and return it (issue #1500)."""
    runs_root = Path(runs_root)
    date = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_model = _sanitize_run_dir_component(model_name, fallback="unnamed")
    safe_config = _sanitize_run_dir_component(config_name, fallback="run")
    root_resolved = runs_root.resolve()
    model_dir = runs_root / safe_model
    run_dir = model_dir / f"{date}-{safe_config}"
    # Fail closed if an intermediate component is a pre-existing symlink or resolves outside `runs_root`.
    if model_dir.is_symlink() or run_dir.is_symlink():
        raise ValueError(
            f"refused: run directory component under {runs_root} is a symlink ({run_dir}) (issue #1500)"
        )
    model_resolved = model_dir.resolve()
    run_resolved = run_dir.resolve()
    if (
        not model_resolved.is_relative_to(root_resolved)
        or model_resolved == root_resolved
        or model_resolved.parent != root_resolved
    ):
        raise ValueError(
            f"refused: model directory {model_dir} escapes runs_root {runs_root} (issue #1500)"
        )
    if (
        not run_resolved.is_relative_to(root_resolved)
        or run_resolved in (root_resolved, model_resolved)
        or run_resolved.parent != model_resolved
    ):
        raise ValueError(
            f"refused: run directory {run_dir} escapes runs_root {runs_root} (issue #1500)"
        )
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def init_manifest(run_dir: Path, *, model: str, config: str, seed: int | None = None,
                  environment: dict[str, Any] | None = None, if_absent: bool = False,
                  chat_template_kwargs: dict[str, Any] | None = None,
                  reasoning_effort: dict[str, Any] | None = None) -> dict[str, Any]:
    """The record a run dir starts with.

    `environment` is what the run read on. A call that names nothing here records nothing, because a run cannot
    record an environment it did not read (issue #150).

    `if_absent` starts the record only when the dir holds none, decided under the record's lock: of two commands
    that start on one new run dir, the second reads the record the first wrote instead of replacing it (PR #748
    review round 9). Without it the record is replaced, for a caller that starts the record over.
    """
    from .chat_template import active_chat_template_kwargs, canonical_chat_template_kwargs
    from .reasoning_effort import active_reasoning_effort, canonical_reasoning_effort

    effective_ct = (canonical_chat_template_kwargs(chat_template_kwargs)
                    if chat_template_kwargs is not None else active_chat_template_kwargs())
    effective_effort = (canonical_reasoning_effort(reasoning_effort)
                        if reasoning_effort is not None else active_reasoning_effort())
    manifest: dict[str, Any] = RunManifest({
        "manifest_version": MANIFEST_VERSION,
        "created_at": _now(),
        "model": model,
        "config": config,
        "seed": seed,
        "environment": environment,
        "events": [],
    })
    if effective_ct is not None:
        manifest["chat_template_kwargs"] = dict(effective_ct)
    if effective_effort is not None:
        manifest["reasoning_effort"] = dict(effective_effort)
    # A run dir is started with this record, so it replaces what the dir held rather than being folded into it.
    with _IN_PROCESS:
        if not _write(run_dir, manifest, True, only_if_absent=if_absent):
            return load(run_dir)
    return manifest


class RunManifest(dict):
    """A manifest read from a run dir, holding the record as this process last read or wrote it (issue #682).

    A write folds in what another process put on disk since then: its events are kept beside this process's, and a
    section only the other process changed is taken from disk rather than written back as this process read it. The
    reading lives on the manifest itself, so it goes when the caller drops the manifest (PR #748 review round 1).
    YAML writes it as the mapping it is.
    """

    # A manifest made in this process and not read from a record has read nothing, so everything it holds is its own
    # (PR #748 review round 4). `load` and `write` put the record they read or wrote here.
    _read_as: dict[str, Any] = {}  # noqa: RUF012 - read only; replaced per instance, never changed in place


yaml.SafeDumper.add_representer(RunManifest, yaml.representer.SafeRepresenter.represent_dict)
_MISSING = object()
# The file lock serializes processes; threads of one process that share a manifest are serialized here, so an event
# one thread appends while another writes is not taken back by that write (PR #748 review round 5).
_IN_PROCESS = threading.RLock()
_UNLOCKED_NAMED = False
# The entry `append_event` is writing, read by the write it calls under `_IN_PROCESS` (PR #748 review round 6).
_APPENDING: dict[str, Any] | None = None


def _remember(manifest: dict[str, Any]) -> None:
    if isinstance(manifest, RunManifest):
        manifest._read_as = copy.deepcopy(dict(manifest))


def _reading_of(manifest: dict[str, Any]) -> dict[str, Any] | None:
    return manifest._read_as if isinstance(manifest, RunManifest) else None


def load(run_dir: Path) -> dict[str, Any]:
    path = run_dir / MANIFEST_NAME
    while True:
        with open(path, encoding="utf-8") as f:
            # A record written in place (a hard-linked record, or one whose access a rename cannot carry) is truncated
            # and written under the writer's lock, so the read takes the same lock shared and does not read it half
            # written (PR #748 review round 8). A writer that replaced the record by a rename while this read waited
            # left this file behind, so the record now in place is opened again (PR #748 review round 11). A system
            # with no `flock` reads as before.
            try:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                held, now = os.fstat(f.fileno()), os.stat(path)
                if (held.st_dev, held.st_ino) != (now.st_dev, now.st_ino):
                    continue
            except (ImportError, OSError):
                pass
            manifest = _yaml_load(f)
        break
    if isinstance(manifest, dict):
        manifest = RunManifest(manifest)
        _remember(manifest)
    return manifest


@contextlib.contextmanager
def _locked(target: Path):
    """Hold the record's lock while it is read back and replaced (issue #682).

    Two commands on one run dir each read the record when they start and write it when they end; without the lock
    and the read-back, the one that ends last writes the record as it read it, and the other's events are gone.

    The lock is taken on the record file itself, so every path to it shares the lock: a run dir that links the
    record, by a symlink or a hard link, locks the same file (PR #748 review rounds 1 and 2). A write replaces the
    file by a rename, so a writer that waited on the file the rename took away opens the record again and locks the
    one now in place. A record not yet written is locked on the dir it is to be written in, so two first writes are
    serialized without an empty record at the path (PR #748 review rounds 3 and 4); a writer that held the dir lock
    while the record appeared takes the record's lock instead. The file is opened for reading, or for writing when
    this user may only write it; one that cannot be opened is written as before, without the lock.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - not a POSIX system
        # A system with no `flock` has no lock between processes here, so the write says so once rather than reading
        # as serialized (PR #748 review round 6).
        global _UNLOCKED_NAMED
        if not _UNLOCKED_NAMED:
            _UNLOCKED_NAMED = True
            print("WARNING: this system has no fcntl, so manifest writes are not locked between processes; run one "
                  "command at a time on a run dir (issue #682)", file=sys.stderr)
        yield
        return
    while True:
        fd, on_dir = None, False
        for flags in (os.O_RDONLY, os.O_WRONLY):
            try:
                fd = os.open(target, flags)
                break
            except FileNotFoundError:
                try:
                    fd, on_dir = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY), True
                except OSError:
                    pass
                break
            except OSError:
                continue
        if fd is None:
            yield
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if on_dir:
                if not target.exists():
                    break
            else:
                held, now = os.fstat(fd), None
                try:
                    now = os.stat(target)
                except FileNotFoundError:
                    pass
                if now is not None and (held.st_dev, held.st_ino) == (now.st_dev, now.st_ino):
                    break
        except BaseException:
            os.close(fd)
            raise
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    try:
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _events_not_in(mine: list, theirs: list) -> list:
    """The events this process holds that the record on disk does not, read as a multiset so an event this process
    appended twice with the same content is not taken for one already written (issue #682)."""
    left = list(theirs)
    new = []
    for event in mine:
        for index, other in enumerate(left):
            if other == event:
                del left[index]
                break
        else:
            new.append(event)
    return new


def _fold_in_disk(target: Path, manifest: dict[str, Any], appended: dict[str, Any] | None = None) -> dict[str, Any]:
    """The manifest about to be written, with what another process wrote since this one read the record folded in
    (issue #682). The manifest handed in is not changed.

    Events are kept from both: the record's own, then the ones only this process holds. A section is read three
    ways, against the record as this process read it: a section only the other process changed is taken from disk,
    one only this process changed is kept, and one both changed to different values is kept as this process wrote
    it, with a warning that names it. A manifest this process did not read from the record keeps every section it
    holds and takes the sections only the record holds.
    """
    merged = dict(manifest)
    try:
        with open(target, encoding="utf-8") as f:
            disk = _yaml_load(f)
    except (FileNotFoundError, PermissionError):
        # A record this user may write but not read is written as before, without the read-back (PR #748 review
        # round 1).
        return merged
    if not isinstance(disk, dict):
        return merged
    theirs = disk.get("events") or []
    base = _reading_of(manifest)
    if "events" in merged or theirs:
        mine = merged.get("events") or []
        if base is None:
            # A manifest this process did not read from the record is read against the record itself. The event the
            # call is appending is its own whatever the record holds, so it is kept even when another writer put
            # the same content (PR #748 review round 6).
            rest = [e for e in mine if e is not appended]
            merged["events"] = (list(theirs) + _events_not_in(rest, theirs)
                                + [e for e in mine if e is appended][:1])
        else:
            read = base.get("events") or []
            # Each side's changes are read against this process's own reading, so an event another command wrote
            # with the same content in the same second is not taken for this one (PR #748 review round 1).
            added_there = theirs[len(read):] if theirs[:len(read)] == read else _events_not_in(theirs, read)
            if mine[:len(read)] == read:
                # This process only added: the record's list stays as it is, with this process's events after it.
                merged["events"] = list(theirs) + mine[len(read):]
            else:
                # This process changed events it read (removed, reordered or edited them): its list is written, with
                # what the other process added after it (PR #748 review round 3).
                merged["events"] = list(mine) + added_there
    for key in [k for k in dict.fromkeys([*disk, *merged]) if k != "events"]:
        held, written = merged.get(key, _MISSING), disk.get(key, _MISSING)
        if base is None:
            if held is _MISSING:
                merged[key] = written
            continue
        read = base.get(key, _MISSING)
        if held == read and written != read:
            if written is _MISSING:
                merged.pop(key, None)
            else:
                merged[key] = written
        elif held != read and written != read and held != written:
            print(f"WARNING: the manifest section `{key}` was changed by another process on this run dir since this "
                  "one read it; this process's value is written over it (issue #682)", file=sys.stderr)
    return merged


def _take_merged(manifest: dict[str, Any], merged: dict[str, Any]) -> None:
    """Put the written record back into the caller's manifest, keeping its events list the same object."""
    for key in [k for k in manifest if k not in merged]:
        del manifest[key]
    for key, value in merged.items():
        if key == "events" and isinstance(manifest.get("events"), list):
            manifest["events"][:] = value
        else:
            manifest[key] = value


def write(run_dir: Path, manifest: dict[str, Any], *, replace: bool = False) -> None:
    """Persist the manifest so a failed write leaves the one before it (issue #400).

    The document is rendered to text before any file is opened, so a value YAML cannot represent raises before the
    record on disk is touched. The text goes to a file beside the record and replaces it in one rename, so a
    process killed mid-write leaves the earlier record rather than a truncated one.

    A rename puts a new file where the record was, so the record's own access is carried onto it first: its mode,
    its extended attributes (a POSIX ACL among them) and its group. A record whose access the staged file cannot
    take (a group this user is not in, another owner) is written in place as before, from the rendered text, rather
    than replaced by a file other users can read differently. A record that is a link is written where the link
    points, and a read-only record is refused as opening it for writing refused it (PR #439 review rounds 1-5).

    Another command on the same run dir can have written the record since this one read it, so the record is read
    back under the run dir's lock and what the other wrote is folded in (`_fold_in_disk`, issue #682). `replace`
    writes the manifest as handed, for a call that starts the record.
    """
    with _IN_PROCESS:
        _write(run_dir, manifest, replace, appended=_APPENDING)


def _write(run_dir: Path, manifest: dict[str, Any], replace: bool, appended: dict[str, Any] | None = None,
           only_if_absent: bool = False) -> bool:
    """Write the record under its lock; False, writing nothing, when `only_if_absent` finds a record there."""
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / MANIFEST_NAME
    if target.is_symlink():
        target = target.resolve()
    # The lock is taken on the record file, so every path to it shares it (PR #748 review rounds 1 and 2).
    with _locked(target):
        if only_if_absent and target.exists():
            return False
        # What another process wrote since this one read the record is folded in before the text is rendered, so
        # the write does not put the record back as this process read it (issue #682). The caller's manifest takes
        # the folded record only once it is written, so a write that did not land leaves it as handed (issue #400).
        merged = dict(manifest) if replace else _fold_in_disk(target, manifest, appended)
        _write_text(target, _yaml_dump(merged, allow_unicode=True, sort_keys=False))
        _take_merged(manifest, merged)
        _remember(manifest)
    return True


def write_json(target: Path, data: Any, **dump_kwargs: Any) -> None:
    """Write a result JSON rendered whole first, then staged beside it and renamed over it, so a write that stops part
    way (a full disk, a killed process) leaves the earlier file or the new one, never a cut one (issue #991). The
    keyword arguments go to `json.dumps`.

    Unlike the record's writer, there is no in-place fallback: a dir this user cannot put a file in is refused before
    the earlier result is touched (PR review round 1). A link is written through to the file it names, as the
    in-place write did; a file with other hard links loses them, since the rename puts a new file at the path. The
    mode of the file it replaces is kept."""
    text = json.dumps(data, **dump_kwargs)
    write_text_replacing(Path(target), text)


def write_text_replacing(target: Path, text: str) -> None:
    """Stage `text` beside `target` (the file a link names) and rename it over it; refuse rather than write in place
    (issue #991, PR review round 1)."""
    target = Path(os.path.realpath(target))
    staged = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        # A file that replaces one is created readable by its owner alone and given the mode of the file it replaces
        # before anything is written into it, so a private result is never readable under another mode, even for a
        # moment (PR review round 2). A new file is created as `open(..., "w")` creates one, under the umask.
        existing = target.exists()
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if existing else 0o666)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            if existing:
                with contextlib.suppress(OSError):
                    os.fchmod(f.fileno(), stat.S_IMODE(os.stat(target).st_mode))
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(staged, target)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise


def _write_text(target: Path, text: str) -> None:
    """Put the rendered record where the target is: staged and renamed, or in place when it cannot be (issue #400,
    PR #439)."""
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
    from .chat_template import active_chat_template_kwargs
    from .reasoning_effort import active_reasoning_effort

    active_ct = active_chat_template_kwargs()
    if active_ct is not None and event != "reproduce" and status not in ("error", "refused"):
        if "chat_template_kwargs" not in manifest:
            manifest["chat_template_kwargs"] = dict(active_ct)
        if "chat_template_kwargs" not in details:
            details = {**details, "chat_template_kwargs": dict(active_ct)}
    active_effort = active_reasoning_effort()
    if active_effort is not None and event != "reproduce" and status not in ("error", "refused"):
        if "reasoning_effort" not in manifest:
            manifest["reasoning_effort"] = dict(active_effort)
        if "reasoning_effort" not in details:
            details = {**details, "reasoning_effort": dict(active_effort)}
    entry: dict[str, Any] = {"time": _now(), "event": event, "status": status}
    if details:
        entry["details"] = details
    with _IN_PROCESS:
        events = manifest.setdefault("events", [])
        events.append(entry)
        global _APPENDING
        _APPENDING = entry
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
        finally:
            _APPENDING = None


def update(manifest: dict[str, Any], **fields: Any) -> None:
    manifest.update(fields)
