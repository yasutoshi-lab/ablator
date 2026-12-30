"""Verify a saved model directory before it is read (issue #26).

`--save` writes shards, an index and tokenizer files. A write that stops halfway — a full disk is the
case that happened — leaves a shard of 0 bytes and an empty index, and the read side then fails inside
the tokenizer's JSON parse, which names no file. What can be checked without re-resolving the hub is
what the index declares against what is on disk, and the size of every file that was written. So the
sizes are recorded with the save event, and a partial directory is named per file at the moment it is
written rather than at the moment something tries to load it. The check needs only json and pathlib,
so it can also be run against an artifact directory on a machine with no checkout of the rest of the
package.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
from typing import Any
import uuid

# Both checkpoint formats `from_pretrained` accepts are checked, so a local model saved as
# `pytorch_model.bin` is not reported as incomplete by a safetensors-only rule.
WEIGHT_SUFFIXES = (".safetensors", ".bin")
INDEX_NAMES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


def hash_file(path: Path) -> str:
    """SHA256 of one file, read in chunks so a 50 GB shard is not put in memory (issue #150, issue #26, #1077)."""
    with open(path, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def _hash_files_parallel(items: list[tuple[str, Path]]) -> dict[str, str]:
    """Hash multiple `(key, path)` pairs in parallel (SHA256 releases the GIL) while preserving key order (#1077)."""
    if len(items) <= 1:
        return {k: hash_file(p) for k, p in items}
    workers = min(8, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digests = list(pool.map(hash_file, [p for _, p in items]))
    return {k: d for (k, _), d in zip(items, digests)}


ALLOWED_ARTIFACT_SUBDIRS: frozenset[str] = frozenset({"tokenizer-compat", "additional_chat_templates"})


def _is_qwen4_model_type(model_type: str | None) -> bool:
    return (model_type or "").lower() in ("qwen4_moe", "qwen4_moe_text")


def _hf_snapshot_blobs_dir(root: Path) -> Path | None:
    """When `root` is a HuggingFace Hub cache snapshot (`.../models--<org>--<repo>/snapshots/<rev>`), return its
    resolved sibling `blobs/` directory so blob symlinks are allowed while all external symlinks stay rejected."""
    try:
        if root.parent.name == "snapshots":
            blobs = root.parent.parent / "blobs"
            if blobs.is_dir() and not blobs.is_symlink():
                return blobs.resolve()
    except OSError:
        pass
    return None


def _is_safe_artifact_entry(
    root: Path,
    entry: Path,
    *,
    allow_hub_blobs: bool = False,
    allow_file_symlinks: bool = False,
) -> bool:
    """Verify `entry` is a regular file inside `root` (or an allowed file symlink).

    Always rejects symlinked parent directories. When `allow_file_symlinks=True` (default for read-side model
    directory verification), file symlinks resolving to an existing regular file are allowed (e.g. `--local-dir`,
    cross-disk symlink directories, or symlinked cache blobs). When `allow_file_symlinks=False` (strict mode for
    publish/export/custom-code/companion copies), only regular files inside `root` or same-repo HF `blobs/` symlinks
    (when `allow_hub_blobs=True`) are accepted (issue #1401).
    """
    root_resolved = root.resolve()
    rel = entry.relative_to(root)
    cur = root
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            return False
    if entry.is_symlink():
        if allow_file_symlinks:
            try:
                target = entry.resolve(strict=True)
            except OSError:
                return False
            return target.is_file()
        if not allow_hub_blobs:
            return False
        blobs_dir = _hf_snapshot_blobs_dir(root)
        if blobs_dir is None:
            return False
        try:
            target = entry.resolve(strict=True)
        except OSError:
            return False
        return target.is_file() and blobs_dir in target.parents
    if not entry.is_file():
        return False
    try:
        resolved = entry.resolve(strict=True)
    except OSError:
        return False
    return root_resolved in resolved.parents


def _iter_artifact_files(
    root: Path,
    *,
    allow_hub_blobs: bool = False,
    allow_file_symlinks: bool = False,
    allowed_subdirs: frozenset[str] | None = None,
) -> list[tuple[str, Path]]:
    """Recursively list safe artifact files as `(rel_posix_path, abs_path)`, skipping hidden entries, `__pycache__`,
    symlinked directories, and disallowed symlinks.

    Top-level files keep their bare filename (identical to `p.name`), while nested directories such as
    `tokenizer-compat/` use POSIX relative paths (`tokenizer-compat/chat_template.jinja`). When `allowed_subdirs` is
    provided, only top-level files and subdirectories whose top-level name is in `allowed_subdirs` are descended into
    (issues #390, #1401).
    """
    root = Path(root)
    out: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        at_root = base == root
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d.startswith(".") or d == "__pycache__":
                continue
            if at_root and allowed_subdirs is not None and d not in allowed_subdirs:
                continue
            sub = base / d
            if sub.is_symlink():
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            full = base / fname
            if _is_safe_artifact_entry(
                root,
                full,
                allow_hub_blobs=allow_hub_blobs,
                allow_file_symlinks=allow_file_symlinks,
            ):
                rel = full.relative_to(root).as_posix()
                out.append((rel, full))
    out.sort(key=lambda item: item[0])
    return out


def _is_safe_shard_name(name: Any) -> bool:
    """True when `name` is a safe single-segment filename with no path separators or traversal."""
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        return False
    p = Path(name)
    return not p.is_absolute() and len(p.parts) == 1


def verify_artifact(
    path: Path,
    expected: dict[str, int] | None = None,
    expected_hashes: dict[str, str] | None = None,
    *,
    strict_symlinks: bool = False,
) -> dict[str, Any]:
    """Sizes of the files in an artifact directory, plus what the index declares and is not on disk.

    `expected` is the sizes a save event recorded for this artifact. A file shorter than what the save
    wrote is the truncated one; a file the save did not record is not judged against the disk. Without
    `expected` the check can only say what is empty, unreadable or missing.

    `expected_hashes` is the content hash the same save event recorded. A check that was given no hash reads
    no content, so it cannot name one: `hashes` holds only the files this call read, and a recorded hash for a
    file that is not on disk is named as missing rather than as a mismatch (issue #150). Hashing reads every
    weight file again, so it happens only when a recorded hash puts it to use.

    When `strict_symlinks=False` (default for read-side checks such as loading a local model directory), regular
    file symlinks are followed (e.g. `--local-dir`, cross-disk symlink trees, or symlinked Hub `blobs/` caches)
    while symlinked directories are never descended into and index/expected-hash path traversal is always rejected.
    When `strict_symlinks=True` (used by `publish.artifact_check` before uploading to Hub), any symlink outside a
    Hub snapshot's `blobs/` dir is rejected in `unsafe_symlinks` without reading its target (issue #1401).
    """
    path = Path(path)
    # In strict mode (publish), reject a symlinked artifact root BEFORE walking or reading any file (#1401).
    if strict_symlinks and path.is_symlink():
        root_label = path.name or "."
        return {"path": str(path),
                "ok": False,
                "declared_shards": 0,
                "empty": [],
                "missing": [],
                "malformed": [],
                "unsafe_symlinks": [root_label],
                "short": [],
                "sizes": {},
                "content_read": bool(expected_hashes),
                "hashes": {},
                "hash_mismatch": []}
    allow_hub_blobs = _hf_snapshot_blobs_dir(path) is not None
    allow_file_symlinks = not strict_symlinks
    # On read-side verification (`strict_symlinks=False`), restrict subdirectory descent to explicitly allowed
    # artifact subdirs plus any subdir named in `expected`/`expected_hashes` so unrelated 0-byte files inside
    # alternate checkpoint dirs (e.g. `original/params.json`) never break loading a local checkpoint (#1401).
    read_subdirs: frozenset[str] | None = None
    if not strict_symlinks:
        extra_subdirs = {
            Path(k).parts[0]
            for k in (*(expected or ()), *(expected_hashes or ()))
            if "/" in k and not Path(k).is_absolute() and Path(k).parts and Path(k).parts[0] not in (".", "..")
        }
        read_subdirs = ALLOWED_ARTIFACT_SUBDIRS | extra_subdirs
    entries = _iter_artifact_files(
        path,
        allow_hub_blobs=allow_hub_blobs,
        allow_file_symlinks=allow_file_symlinks,
        allowed_subdirs=read_subdirs,
    )
    sizes = {rel: full.stat().st_size for rel, full in entries}
    # Standard Python package markers (`__init__.py`) are legitimately 0 bytes; every other 0-byte file is truncated.
    empty = [n for n, s in sizes.items() if s == 0 and Path(n).name != "__init__.py"]
    missing: list[str] = []
    malformed: list[str] = []
    unsafe_symlinks: list[str] = []

    if strict_symlinks:
        for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
            base = Path(dirpath)
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d.startswith(".") or d == "__pycache__":
                    continue
                sub = base / d
                if sub.is_symlink():
                    unsafe_symlinks.append(sub.relative_to(path).as_posix())
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                full = base / fname
                if full.is_symlink() and not _is_safe_artifact_entry(
                    path, full, allow_hub_blobs=allow_hub_blobs, allow_file_symlinks=False
                ):
                    unsafe_symlinks.append(full.relative_to(path).as_posix())

    declared: set[str] = set()
    index = next((path / n for n in INDEX_NAMES if (path / n).exists() or (path / n).is_symlink()), None)
    if index is not None:
        # Validate the index entry BEFORE opening/reading it so an external symlink cannot be read under strict mode.
        if not _is_safe_artifact_entry(
            path,
            index,
            allow_hub_blobs=allow_hub_blobs,
            allow_file_symlinks=allow_file_symlinks,
        ):
            if strict_symlinks and index.is_symlink():
                if index.name not in unsafe_symlinks:
                    unsafe_symlinks.append(index.name)
            else:
                missing.append(index.name)
        else:
            text = index.read_text(encoding="utf-8")
            try:
                parsed_idx = json.loads(text)
                raw_wmap = parsed_idx.get("weight_map") if isinstance(parsed_idx, dict) else None
                if isinstance(raw_wmap, dict):
                    declared = set(raw_wmap.values())
                elif raw_wmap is not None:
                    malformed.append(index.name)
            except json.JSONDecodeError:
                # A write that stopped mid-index parses to nothing. It cannot be reconciled, so name the
                # file instead of calling the directory complete. A 0-byte index is already in `empty`.
                if text.strip():
                    malformed.append(index.name)
            for n in sorted(declared, key=str):
                # Validate shard filenames BEFORE touching the filesystem to prevent index path traversal (#1401).
                if not _is_safe_shard_name(n):
                    malformed.append(f"{index.name}:{n}")
                    continue
                cand = path / n
                if not _is_safe_artifact_entry(
                    path,
                    cand,
                    allow_hub_blobs=allow_hub_blobs,
                    allow_file_symlinks=allow_file_symlinks,
                ):
                    if strict_symlinks and cand.is_symlink():
                        if n not in unsafe_symlinks:
                            unsafe_symlinks.append(n)
                    else:
                        missing.append(n)

    weights = sorted(n for n in sizes if "/" not in n and n.endswith(WEIGHT_SUFFIXES))
    if weights and "config.json" not in sizes:
        missing.append("config.json")
    short = sorted(n for n, s in sizes.items() if expected and n in expected and s < expected[n])

    # The content is read only when a recorded hash asks for it, so a check that read no content cannot name a
    # hash (issue #150). Reject path escapes (and disallowed symlinks in strict mode) when checking expected hashes.
    safe_expected = {
        name: path / name
        for name in sorted(expected_hashes or {})
        if not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and _is_safe_artifact_entry(
            path,
            path / name,
            allow_hub_blobs=allow_hub_blobs,
            allow_file_symlinks=allow_file_symlinks,
        )
    }
    to_hash = list(safe_expected.items())
    hashes = _hash_files_parallel(to_hash)
    # A name the record put for content, with no file on disk, is a file the check could not read. The index alone
    # does not name it, so the content check names it (issue #150, PR #161 review round 1).
    missing += sorted(n for n in (expected_hashes or {}) if n not in safe_expected and n not in missing)
    mismatch = sorted(n for n, got in hashes.items() if got != (expected_hashes or {})[n])
    unsafe_symlinks_sorted = sorted(set(unsafe_symlinks))

    return {"path": str(path),
            "ok": bool(weights) and "config.json" in sizes and not (
                empty or missing or malformed or short or mismatch or unsafe_symlinks_sorted
            ),
            "declared_shards": len(declared) or len(weights),
            "empty": sorted(empty),
            "missing": sorted(missing),
            "malformed": sorted(malformed),
            "unsafe_symlinks": unsafe_symlinks_sorted,
            "short": short,
            "sizes": sizes,
            "content_read": bool(expected_hashes),
            "hashes": hashes,
            "hash_mismatch": mismatch}


def artifact_hashes(
    path: Path,
    *,
    precomputed: dict[str, str] | None = None,
    strict_symlinks: bool = False,
) -> dict[str, str]:
    """The content hash of every file the directory holds, read at the moment the check is asked for it.

    The weights are not the only files a reader loads: the config, the tokenizer and the chat template change what
    the weights compute, and publish uploads every file in the directory. A record that hashed the weights alone
    let a changed `config.json` or a leftover shard through the gate, so every file is named (issue #288).

    `precomputed` lets a caller that just copied a file byte-for-byte supply the SHA256 computed during the copy
    so unchanged shards are not read a second time from disk (issue #1077).
    """
    path = Path(path)
    entries = _iter_artifact_files(
        path,
        allow_hub_blobs=(_hf_snapshot_blobs_dir(path) is not None),
        allow_file_symlinks=(not strict_symlinks),
    )
    known = precomputed or {}
    missing = [(rel, full) for rel, full in entries if rel not in known]
    computed = _hash_files_parallel(missing)
    return {rel: known[rel] if rel in known else computed[rel] for rel, _ in entries}


def content_digest(hashes: dict[str, str]) -> str:
    """One name for a directory's content: the hash of its files' names and content hashes, as `artifact_hashes`
    reads them and a save records them. A file converted from the directory names it by this, so the file is tied
    to the save that wrote the directory (issue #778)."""
    text = json.dumps(sorted(hashes.items()), separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def expected_artifact(manifest: dict[str, Any]) -> dict[str, Any]:
    """The save or export event a later read compares against.

    Sizes and content hash are one call's record, so the check reads both from the same event. An event that
    named neither is not a record of the artifact (issue #150, issue #26).

    Only a write that succeeded is a record of the artifact: a save that failed names the sizes and hashes of the
    partial directory it left, so comparing against it passes the truncated weights it was written to catch. An
    adapter export writes another artifact. The condition is the one `publish.artifact_check` reads (issue #254).
    """
    for event in reversed(manifest.get("events") or []):
        details = event.get("details") or {}
        if (event.get("event") in ("save", "export") and event.get("status") == "ok"
                and details.get("format") != "adapter" and (details.get("sizes") or details.get("hashes"))):
            return event
    return {}


def edit_after_artifact(manifest: dict[str, Any]) -> dict[str, Any]:
    """The last applied edit that ran after the save or export that wrote the artifact, or {} (issue #386).

    An edit without `--save` replaces the record's `edit` block and leaves `artifacts/` as an earlier call wrote
    it, so a reader that takes the directory as the run's edited model reads weights the record no longer
    describes. The writer is the last save or export that succeeded and wrote merged weights, whether or not it
    recorded sizes and hashes: the order of the writes is what decides which weights are on disk (PR #426 review
    round 1). An edit that applied nothing (`not applied`) changed no weight, so it does not make the artifact
    stale.
    """
    events = manifest.get("events") or []
    at = next((n for n in range(len(events) - 1, -1, -1) if _merged_write(events[n])), None)
    if at is None:
        # An artifact copied or restored into the run has no writer in the record. An edit that found it on disk
        # and did not save named it as left from an earlier call, so that edit is the one it is older than (PR #426
        # review round 2).
        return next((event for event in reversed(events)
                     if event.get("event") == "edit" and event.get("status", "ok") == "ok"
                     and (event.get("details") or {}).get("artifact_left_from_an_earlier_call")), {})
    return next((event for event in reversed(events[at + 1:])
                 if event.get("event") == "edit" and event.get("status", "ok") == "ok"), {})


def _merged_write(event: dict[str, Any]) -> bool:
    """A save or export that succeeded and wrote the merged weights, not an adapter (issue #386)."""
    return (event.get("event") in ("save", "export") and event.get("status") == "ok"
            and (event.get("details") or {}).get("format") != "adapter")


def stale_artifact_reason(manifest: dict[str, Any]) -> str | None:
    """The sentence a reader prints for an artifact an edit ran after, or None (issue #386)."""
    later = edit_after_artifact(manifest)
    if not later:
        return None
    writer = next((event for event in reversed(manifest.get("events") or []) if _merged_write(event)), None)
    if writer is None:
        return (f"artifacts/ was put in the run by no save or export the record holds, and the edit at "
                f"{later.get('time')} (arm {(later.get('details') or {}).get('arm')!r}) found it and did not save, "
                "so the directory is not the edit the record describes")
    return (f"artifacts/ was written by the {writer.get('event')} at {writer.get('time')}, and an edit ran after it "
            f"at {later.get('time')} (arm {(later.get('details') or {}).get('arm')!r}) without saving, so the "
            "directory is not the edit the record describes")


def write_failed(event: dict[str, Any]) -> bool:
    """Whether a save or export event is a write that failed and left files in the state the failure did (issue #857).

    A call that stopped before it wrote (a refusal, a record it could not read) left the directory as it was, so only
    a failed event that measured what it left, sizes or hashes (empty or not), is a failed write (PR #321 review
    round 1). One that
    names it touched no file is none either (PR #777 review round 1). The card's attribution and the readers that
    check the directory read this one rule, so they give one answer on one record.
    """
    details = event.get("details") or {}
    if event.get("status") == "ok" or details.get("artifact_touched") is False:
        return False
    # Measured is what decides, not what the measure found: a write that failed halfway and found no file still ran
    # in the directory (issue #70, PR #95 review round 9).
    return details.get("sizes") is not None or details.get("hashes") is not None


def failed_write_after_record(manifest: dict[str, Any]) -> dict[str, Any]:
    """The failed save or export that came after the last successful one, or {} (issue #254).

    A write that failed after the artifact was recorded left the directory in the state the failure did, so the
    directory on disk is not the one the record names, and a run that finds it is not reading a finished artifact.
    A call that stopped before it wrote (a refusal, a record it could not read) left the directory as it was, so
    only a failed event that measured what it left, sizes or hashes, is a failed write (PR #321 review round 1).
    """
    for event in reversed(manifest.get("events") or []):
        details = event.get("details") or {}
        if event.get("event") not in ("save", "export") or details.get("format") == "adapter":
            continue
        if event.get("status") == "ok":
            return {}
        if write_failed(event):
            return event
    return {}


def expected_sizes(manifest: dict[str, Any]) -> dict[str, int]:
    """The sizes the last save (or export) event recorded, so a later read can tell a truncated file
    from one that was that size when it was written."""
    return dict((expected_artifact(manifest).get("details") or {}).get("sizes") or {})


def expected_hashes(manifest: dict[str, Any]) -> dict[str, str]:
    """The content hash the same event recorded. When the save ran on a host that recorded no hash, the check has
    nothing to compare against and names that instead of a match (issue #150)."""
    return dict((expected_artifact(manifest).get("details") or {}).get("hashes") or {})


def hash_comparison(recorded: dict[str, str], produced: dict[str, str],
                    read_from: dict[str, str] | None = None) -> dict[str, Any]:
    """Whether the content this call wrote is the content the record says was written (issue #150).

    A name the record did not put is not judged. A name the record put but this call did not write is named as
    not read rather than as a difference: the two checkpoint layouts can split the tensors differently, so a file
    that is not there says nothing about the content it would have held. A difference here is a hint about where a
    non-deterministic step sits, not a failed write.
    """
    named = {"named_by": read_from} if read_from else {}
    if not recorded:
        return {**named, "compared": False, "reason": "the record named no content hash to compare against"}
    matched = sorted(n for n in recorded if produced.get(n) == recorded[n])
    different = sorted(n for n in recorded if produced.get(n) is not None and produced[n] != recorded[n])
    return {**named, "compared": bool(matched or different),
            "files_named_by_the_record": sorted(recorded),
            "matched": matched,
            "different": different,
            "not_read": sorted(n for n in recorded if produced.get(n) is None),
            "not_named_by_the_record": sorted(n for n in produced if n not in recorded)}


def comparison(record: dict[str, Any] | None, produced: dict[str, str], wrote: str) -> dict[str, Any]:
    """The event field that names what this call compared its content against, or nothing when it compared
    nothing (issue #150).

    The record the content is read from is named as the event that wrote it, and the content this call wrote is
    named as this call's own event. Two events that both put hashes are not one reading.
    """
    # A call that passed no record compared nothing, so the event names nothing. A call that passed an empty
    # record had nothing to read on the other side, and that is the case the event names.
    if record is None:
        return {}
    return {"hashes_against_the_record": hash_comparison((record.get("details") or {}).get("hashes") or {},
                                                          produced, {"read_from_the_record": record.get("event"),
                                                                   "written_by_this_call": wrote})}


def check_message(
    path: Path,
    expected: dict[str, int] | None = None,
    expected_hashes: dict[str, str] | None = None,
    *,
    strict_symlinks: bool = False,
) -> str | None:
    """The sentence the read side should print for a partial artifact, or None when it is complete."""
    info = verify_artifact(path, expected, expected_hashes, strict_symlinks=strict_symlinks)
    if info["ok"]:
        return None
    parts = []
    for label, names in (("empty", info["empty"]), ("missing", info["missing"]),
                         ("unparseable", info["malformed"]),
                         ("unsafe symlink", info.get("unsafe_symlinks") or []),
                         ("shorter than saved", info["short"]),
                         ("content differs from the hash the save recorded", info["hash_mismatch"])):
        if names:
            parts.append(f"{label}: {', '.join(names)}")
    return f"artifact incomplete ({'; '.join(parts)}) — {info['path']}"


_OFFLOAD_DEFAULT_MAX_SHARD_SIZE = "5GB"
_OFFLOAD_SHARD_BYTES = 5 * (1 << 30)
_FALLBACK_MAX_CPU_WITHOUT_HOST_READ = 8 * (1 << 30)
_PROCESSOR_SIDE_FILES = (
    "processor_config.json",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
)
_SHARD_SIZE_BYTES = {
    "50GB": 50 * (1 << 30),
    "10GB": 10 * (1 << 30),
    "5GB": 5 * (1 << 30),
    "2GB": 2 * (1 << 30),
}
_REVERT_PATCH_LOCK = threading.Lock()


def _supports_save_kwarg(fn: Any, name: str) -> bool:
    """True if `fn` accepts keyword argument `name` (or `**kwargs`)."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _is_offloaded_model(model_obj: Any) -> bool:
    """True when `model_obj` has CPU/disk offload entries in `hf_device_map`, pinned experts, or offloading hooks."""
    device_map = getattr(model_obj, "hf_device_map", None)
    if isinstance(device_map, dict) and any(str(v) in ("cpu", "disk") for v in device_map.values()):
        return True
    if hasattr(model_obj, "modules") and callable(model_obj.modules):
        try:
            for mod in model_obj.modules():
                if hasattr(mod, "_ablator_pinned"):
                    return True
                hook = getattr(mod, "_hf_hook", None)
                if hook is not None and getattr(hook, "offload", False):
                    return True
                for sub in getattr(hook, "hooks", ()) or ():
                    if getattr(sub, "offload", False):
                        return True
        except Exception:  # noqa: BLE001
            return False
    return False


def _storage_identity(tensor: Any) -> tuple[Any, ...]:
    """Stable storage/view identity for deduplicating tied tensors across devices."""
    if tensor.device.type == "meta":
        return ("meta", id(tensor))
    storage_ptr = tensor.untyped_storage().data_ptr()
    return (
        tensor.device.type,
        tensor.device.index,
        storage_ptr,
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def _model_cuda_bytes(model_obj: Any) -> int:
    """Total bytes of unique CUDA parameter/buffer storages held by `model_obj`."""
    try:
        import torch
    except ImportError:
        return 0
    if not isinstance(model_obj, torch.nn.Module):
        return 0
    seen: set[tuple[int | None, int]] = set()
    total = 0
    for tensor in (*model_obj.parameters(), *model_obj.buffers()):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
            continue
        key = (tensor.device.index, tensor.untyped_storage().data_ptr() if tensor.numel() > 0 else id(tensor))
        if key in seen:
            continue
        seen.add(key)
        total += tensor.numel() * tensor.element_size()
    return total


def _model_total_bytes(model_obj: Any) -> int:
    """Total bytes of all unique parameters and buffers on `model_obj` (including CPU and `meta` offloaded ones)."""
    try:
        import torch
    except ImportError:
        return 0
    if not isinstance(model_obj, torch.nn.Module):
        return 0
    seen: set[tuple[Any, ...]] = set()
    total = 0
    for tensor in (*model_obj.parameters(), *model_obj.buffers()):
        if not isinstance(tensor, torch.Tensor):
            continue
        if tensor.device.type == "meta":
            key: tuple[Any, ...] = ("meta", id(tensor))
        elif tensor.numel() > 0:
            key = (tensor.device.type, tensor.device.index, tensor.untyped_storage().data_ptr())
        else:
            key = (tensor.device.type, tensor.device.index, id(tensor))
        if key in seen:
            continue
        seen.add(key)
        total += tensor.numel() * tensor.element_size()
    return total


def _state_dict_cuda_bytes(state_dict: dict[str, Any]) -> int:
    """Total bytes of unique CUDA tensor storages referenced by `state_dict`."""
    try:
        import torch
    except ImportError:
        return 0
    seen: set[tuple[int | None, int]] = set()
    total = 0
    for tensor in state_dict.values():
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
            continue
        key = (tensor.device.index, tensor.untyped_storage().data_ptr() if tensor.numel() > 0 else id(tensor))
        if key in seen:
            continue
        seen.add(key)
        total += tensor.numel() * tensor.element_size()
    return total


def _read_host_bytes_free() -> int | None:
    try:
        from .cuda_oom import _host_bytes_free

        return _host_bytes_free()
    except Exception:  # noqa: BLE001
        return None


def _can_pass_state_dict(model_obj: Any) -> bool:
    """True when `model_obj.save_pretrained` can safely receive a pre-built CPU `state_dict`."""
    try:
        import torch
    except ImportError:
        return False
    if not isinstance(model_obj, torch.nn.Module):
        return False
    if getattr(model_obj, "hf_quantizer", None) is not None:
        return False
    if getattr(model_obj, "_hf_peft_config_loaded", False):
        return False
    if getattr(model_obj, "_tp_size", None) is not None:
        return False
    if getattr(getattr(model_obj, "config", None), "distributed_config", None) is not None:
        return False
    return _supports_save_kwarg(model_obj.save_pretrained, "state_dict")


def _can_stage_state_dict_on_cpu(cuda_bytes: int) -> bool:
    """True when copying `cuda_bytes` of GPU tensors to CPU RAM leaves safe host/cgroup headroom (issue #1375)."""
    if cuda_bytes <= 0:
        return False
    host_free = _read_host_bytes_free()
    if host_free is None:
        return cuda_bytes <= _FALLBACK_MAX_CPU_WITHOUT_HOST_READ
    working_headroom = min(cuda_bytes, _OFFLOAD_SHARD_BYTES)
    return cuda_bytes + working_headroom < int(host_free * 0.85)


def _shard_size_fits_host_ram(shard_label: str, *, total_bytes: int, staged_cpu_bytes: int) -> bool:
    """True when materializing and reverting one shard of `shard_label` fits safely in available host/cgroup RAM."""
    shard_bytes = _SHARD_SIZE_BYTES.get(shard_label)
    if shard_bytes is None:
        return False
    effective_shard = min(total_bytes, shard_bytes) if total_bytes > 0 else shard_bytes
    # A shard may hold loaded tensors plus converted/contiguous copies during revert_weight_conversion.
    needed = int(effective_shard * 1.5) + staged_cpu_bytes
    host_free = _read_host_bytes_free()
    if host_free is None:
        return needed <= _FALLBACK_MAX_CPU_WITHOUT_HOST_READ
    return needed < int(host_free * 0.80)


def _stage_state_dict_cuda_to_cpu(raw: dict[str, Any], *, pop_source: bool = False) -> dict[str, Any]:
    """Copy CUDA tensors in `raw` to CPU while preserving tied-weight storage sharing (issue #1375)."""
    import torch

    cpu_sd: dict[str, Any] = {}
    copied: dict[tuple[Any, ...], Any] = {}
    keys = list(raw.keys())
    for key in keys:
        tensor = raw.pop(key) if pop_source else raw[key]
        if isinstance(tensor, torch.Tensor) and tensor.device.type == "cuda":
            if tensor.numel() > 0:
                ident = _storage_identity(tensor)
                existing = copied.get(ident)
                if existing is None:
                    existing = tensor.detach().to("cpu")
                    copied[ident] = existing
                cpu_sd[key] = existing
            else:
                cpu_sd[key] = tensor.detach().to("cpu")
        else:
            cpu_sd[key] = tensor
    return cpu_sd


def _build_cpu_state_dict(model_obj: Any) -> dict[str, Any]:
    """Copy only CUDA tensors in `model_obj.state_dict()` to CPU, preserving tied-weight aliasing and keeping
    CPU and `meta` tensors untouched."""
    return _stage_state_dict_cuda_to_cpu(model_obj.state_dict(), pop_source=True)


def _model_has_weight_conversions(model_obj: Any) -> bool:
    """True when transformers' `revert_weight_conversion` has non-empty conversion rules for `model_obj`."""
    weight_conversions = getattr(model_obj, "_weight_conversions", None)
    if weight_conversions is not None:
        return bool(weight_conversions)
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import PrefixChange

        conversions = get_model_conversion_mapping(model_obj, add_legacy=False) or []
        return any(not isinstance(c, PrefixChange) for c in conversions)
    except Exception:  # noqa: BLE001
        return True


def _free_gpu_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _prepare_model_for_save(model_obj: Any) -> None:
    """Release inference-only GPU buffers and CUDA allocator cache before `save_pretrained` (issue #1375)."""
    try:
        from .expert_offload import release_runtime_buffers

        release_runtime_buffers(model_obj)
    except Exception:  # noqa: BLE001 - best-effort cleanup
        pass
    _free_gpu_cache()


def _clean_staging(staging: Path) -> None:
    """Remove partial files left by a failed `save_pretrained` attempt before retrying in `staging`."""
    for child in list(staging.iterdir()):
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                pass


@contextmanager
def _cpu_revert_weight_conversion_context():
    """Ensure transformers' `revert_weight_conversion` operates on CPU tensors when the subset being converted fits
    in host/cgroup RAM, so weight splitting/chunking avoids GPU OOM without risking host OOM kills (issue #1375)."""
    try:
        from transformers import modeling_utils
    except ImportError:
        yield
        return

    with _REVERT_PATCH_LOCK:
        orig = getattr(modeling_utils, "revert_weight_conversion", None)
        if not callable(orig):
            yield
            return

        def _cpu_revert(model, state_dict):
            if isinstance(state_dict, dict) and _model_has_weight_conversions(model):
                sd_cuda_bytes = _state_dict_cuda_bytes(state_dict)
                if sd_cuda_bytes > 0 and _can_stage_state_dict_on_cpu(sd_cuda_bytes):
                    state_dict = _stage_state_dict_cuda_to_cpu(state_dict)
            return orig(model, state_dict)

        modeling_utils.revert_weight_conversion = _cpu_revert
        try:
            yield
        finally:
            modeling_utils.revert_weight_conversion = orig


def _resolve_offloaded_param_tensor(submodule: Any, full_param_name: str, param: Any) -> Any:
    """Return the backing CPU/offloaded tensor for a `meta` parameter via accelerate's `_hf_hook.weights_map`, if any."""
    if not getattr(param, "is_meta", False):
        return param
    parts = full_param_name.split(".")
    cur = submodule
    for idx, part in enumerate(parts[:-1]):
        hook = getattr(cur, "_hf_hook", None)
        wmap = getattr(hook, "weights_map", None)
        if wmap is not None:
            rel = ".".join(parts[idx:])
            try:
                if rel in wmap:
                    t = wmap[rel]
                    if not getattr(t, "is_meta", False):
                        return t
            except Exception:  # noqa: BLE001
                pass
        cur = getattr(cur, part, None)
        if cur is None:
            return param
    hook = getattr(cur, "_hf_hook", None)
    wmap = getattr(hook, "weights_map", None)
    if wmap is not None:
        leaf = parts[-1]
        try:
            if leaf in wmap:
                t = wmap[leaf]
                if not getattr(t, "is_meta", False):
                    return t
        except Exception:  # noqa: BLE001
            pass
    return param


def _expand_legacy_tied_patterns(legacy_keys: list[str] | tuple[str, ...] | set[str],
                                 param_names: list[str]) -> set[str]:
    """Expand legacy `_tied_weights_keys` literal names and regex patterns against `param_names` (issue #1387)."""
    matched: set[str] = set()
    for raw in legacy_keys:
        pat = str(raw)
        if not pat:
            continue
        try:
            rx = re.compile(pat)
        except re.error:
            rx = re.compile(re.escape(pat))
        for name in param_names:
            if name == pat or rx.search(name):
                matched.add(name)
    return matched


def _build_legacy_tied_weights_dict(submodule: Any, legacy_keys: list[str] | tuple[str, ...] | set[str],
                                    root_model: Any) -> dict[str, str]:
    """Convert transformers 4.x list/set `_tied_weights_keys` to transformers 5.x `dict[target, source]` (issue #1387).

    When `tie_word_embeddings` is explicitly False (e.g. Nanbeige4.3-3B), returns `{}` so transformers 5.x
    `remove_tied_weights_from_state_dict` does not drop an actually independent `lm_head.weight`. Otherwise:
    - Legacy entries (literal names or regex patterns) are expanded against `named_parameters(remove_duplicate=False)`.
    - Ties are recorded ONLY when a genuine shared source is established:
      1. Shared underlying tensor storage (including CPU-offloaded tensors resolved via `_hf_hook.weights_map`), or
      2. Shared `Parameter` object identity (`id(param)`) when both parameters remain on `meta`.
      Independent or unproven offloaded parameters are never guessed as tied so weights are never silently dropped.
    """
    cfg = getattr(submodule, "config", None) or getattr(root_model, "config", None)
    if getattr(cfg, "tie_word_embeddings", None) is False:
        return {}
    if not hasattr(submodule, "named_parameters"):
        return {}
    try:
        params = list(submodule.named_parameters(remove_duplicate=False))
    except TypeError:
        try:
            params = list(submodule.named_parameters())
        except Exception:  # noqa: BLE001
            return {}
    except Exception:  # noqa: BLE001
        return {}
    param_names = [name for name, _ in params]
    legacy_set = _expand_legacy_tied_patterns(legacy_keys, param_names)
    if not legacy_set:
        return {}

    by_storage: dict[tuple[Any, ...], list[str]] = {}
    meta_by_id: dict[int, list[str]] = {}
    for name, param in params:
        backing = _resolve_offloaded_param_tensor(submodule, name, param)
        if getattr(backing, "is_meta", False):
            meta_by_id.setdefault(id(param), []).append(name)
            continue
        try:
            sid = _storage_identity(backing)
        except Exception:  # noqa: BLE001
            continue
        by_storage.setdefault(sid, []).append(name)

    mapping: dict[str, str] = {}
    for groups in (by_storage.values(), meta_by_id.values()):
        for shared_names in groups:
            if len(shared_names) < 2:
                continue
            sources = [n for n in shared_names if n not in legacy_set]
            if not sources:
                sources = [shared_names[0]]
            src = sources[0]
            for target in shared_names:
                if target != src and target in legacy_set and target not in mapping:
                    mapping[target] = src
    return mapping


@contextmanager
def _compat_tied_weights_keys(model_obj: Any):
    """Temporarily normalize legacy list/tuple/set `_tied_weights_keys` to dicts for transformers 5.x `save_pretrained`
    (issue #1387). Restores original instance attributes in `finally`."""
    if not hasattr(model_obj, "named_modules"):
        yield
        return
    sentinel = object()
    saved: list[tuple[Any, Any]] = []
    try:
        for _name, sub in model_obj.named_modules():
            tied = getattr(sub, "_tied_weights_keys", None)
            if isinstance(tied, (list, tuple, set)):
                had_instance = "_tied_weights_keys" in getattr(sub, "__dict__", {})
                prev = sub.__dict__["_tied_weights_keys"] if had_instance else sentinel
                sub._tied_weights_keys = _build_legacy_tied_weights_dict(sub, tied, model_obj)
                saved.append((sub, prev))
        yield
    finally:
        for sub, prev in reversed(saved):
            if prev is sentinel:
                try:
                    delattr(sub, "_tied_weights_keys")
                except AttributeError:
                    pass
            else:
                sub._tied_weights_keys = prev


def _save_pretrained_safe(model_obj: Any, staging: Path) -> dict[str, Any]:
    """Save `model_obj` into `staging` safely across GPU-only and offloaded MoE models (issue #1375).

    Prevents pre-save CUDA OOM inside transformers 5.x `revert_weight_conversion` (which otherwise allocates
    unsplit/contiguous copies on GPU and, on offloaded models, wraps the OOM in a misleading weight-conversion
    `RuntimeError`), bounds per-shard memory on offloaded saves, and retries with alternative shard sizes or
    `save_original_format=False` if shard boundaries split a multi-tensor weight conversion.
    """
    is_offloaded = _is_offloaded_model(model_obj)
    cuda_bytes = _model_cuda_bytes(model_obj)
    if not is_offloaded and cuda_bytes == 0:
        with _compat_tied_weights_keys(model_obj):
            model_obj.save_pretrained(staging, safe_serialization=True)
        return {}

    from .cuda_oom import (
        caused_by_cuda_oom,
        clear_exception_frames,
        find_cuda_oom,
        is_weight_conversion_save_error,
    )

    _prepare_model_for_save(model_obj)
    # Recompute after `_prepare_model_for_save` because `release_after_failed_forward` may have returned stranded
    # offloaded modules back to `meta` (PR #1376 agy review round 2).
    cuda_bytes = _model_cuda_bytes(model_obj)

    total_bytes = _model_total_bytes(model_obj)
    supports_state_dict = _can_pass_state_dict(model_obj)
    supports_max_shard = _supports_save_kwarg(model_obj.save_pretrained, "max_shard_size")
    supports_orig_fmt = _supports_save_kwarg(model_obj.save_pretrained, "save_original_format")
    can_cpu_sd = supports_state_dict and _can_stage_state_dict_on_cpu(cuda_bytes)

    def _run_attempt(max_shard_size: str | None, *, use_cpu_sd: bool,
                     save_original_format: bool | None) -> None:
        kwargs: dict[str, Any] = {"safe_serialization": True}
        if max_shard_size is not None and supports_max_shard:
            kwargs["max_shard_size"] = max_shard_size
        if save_original_format is not None and supports_orig_fmt:
            kwargs["save_original_format"] = save_original_format
        if use_cpu_sd and supports_state_dict:
            kwargs["state_dict"] = _build_cpu_state_dict(model_obj)
        with _cpu_revert_weight_conversion_context(), _compat_tied_weights_keys(model_obj):
            model_obj.save_pretrained(staging, **kwargs)

    initial_shard = _OFFLOAD_DEFAULT_MAX_SHARD_SIZE if (is_offloaded and supports_max_shard) else None

    last_exc: Exception | None = None
    try:
        _run_attempt(initial_shard, use_cpu_sd=can_cpu_sd, save_original_format=None)
        return {}
    except Exception as exc:
        is_wc = is_weight_conversion_save_error(exc)
        is_oom = caused_by_cuda_oom(exc)
        if not (is_wc or is_oom):
            raise
        # Clear traceback frames before leaving the handler so staged CPU/CUDA tensors from the failed attempt are
        # not pinned across GC and retries (PR #1376 codex and agy review round 2).
        clear_exception_frames(exc)
        last_exc = exc

    assert last_exc is not None
    # Build a dynamic retry queue: prefer keeping `save_original_format=True` (via CPU staging / shard-size
    # adjustment bounded by actual host/cgroup RAM), expanding remedies if a retry hits a different recoverable
    # failure class, and only fall back to `save_original_format=False` after all original-format retries fail
    # (issue #1375, PR #1376 codex review round 3).
    plan: list[tuple[str | None, bool]] = []
    queued: set[tuple[str | None, bool]] = {(initial_shard, can_cpu_sd)}
    allow_non_orig_fallback = False
    saw_any_oom = False

    def _enqueue_candidate(shard: str | None, use_cpu: bool) -> None:
        key = (shard, use_cpu)
        if key not in queued:
            queued.add(key)
            plan.append(key)

    def _expand_plan(*, saw_oom: bool, saw_wc: bool) -> None:
        nonlocal allow_non_orig_fallback, saw_any_oom
        _free_gpu_cache()
        can_cpu_now = supports_state_dict and _can_stage_state_dict_on_cpu(cuda_bytes)
        staged_bytes = cuda_bytes if can_cpu_now else 0
        if saw_oom:
            saw_any_oom = True
            if can_cpu_now:
                _enqueue_candidate(initial_shard, True)
            if supports_max_shard:
                for shard in ("5GB", "2GB"):
                    if _shard_size_fits_host_ram(
                        shard, total_bytes=total_bytes, staged_cpu_bytes=staged_bytes
                    ):
                        _enqueue_candidate(shard, can_cpu_now)
        if saw_wc:
            if supports_max_shard:
                for shard in ("50GB", "10GB", "2GB"):
                    if _shard_size_fits_host_ram(
                        shard, total_bytes=total_bytes, staged_cpu_bytes=staged_bytes
                    ):
                        _enqueue_candidate(shard, can_cpu_now)
            if supports_orig_fmt:
                allow_non_orig_fallback = True

    _expand_plan(saw_oom=is_oom, saw_wc=is_wc)

    idx = 0
    while idx < len(plan):
        shard_size, use_cpu_sd = plan[idx]
        idx += 1
        _clean_staging(staging)
        _free_gpu_cache()
        failed_exc: Exception | None = None
        retry_wc = False
        retry_oom = False
        try:
            _run_attempt(shard_size, use_cpu_sd=use_cpu_sd, save_original_format=None)
        except Exception as exc:
            retry_wc = is_weight_conversion_save_error(exc)
            retry_oom = caused_by_cuda_oom(exc)
            if not (retry_wc or retry_oom):
                raise
            clear_exception_frames(exc)
            failed_exc = exc
        if failed_exc is not None:
            last_exc = failed_exc
            _expand_plan(saw_oom=retry_oom, saw_wc=retry_wc)
            continue
        return {}

    if allow_non_orig_fallback and supports_orig_fmt:
        _clean_staging(staging)
        _free_gpu_cache()
        can_cpu_now = supports_state_dict and _can_stage_state_dict_on_cpu(cuda_bytes)
        fallback_shard = "2GB" if (saw_any_oom and supports_max_shard) else initial_shard
        failed_exc = None
        try:
            _run_attempt(fallback_shard, use_cpu_sd=can_cpu_now, save_original_format=False)
        except Exception as exc:
            if not (is_weight_conversion_save_error(exc) or caused_by_cuda_oom(exc)):
                raise
            clear_exception_frames(exc)
            failed_exc = exc
        if failed_exc is None:
            reason = f"weight conversion revert failed during save_pretrained; fell back to save_original_format=False ({last_exc})"
            print(f"WARNING: {reason} (issue #1375)", file=sys.stderr)
            return {"save_original_format": False, "save_fallback_reason": reason}
        last_exc = failed_exc

    # If transformers wrapped a genuine CUDA OOM in its generic weight-conversion RuntimeError and every retry
    # still ended in OOM, surface the underlying CUDA OOM directly instead of the misleading offloading message
    # (issue #1375, PR #1376 codex review round 2).
    if is_weight_conversion_save_error(last_exc):
        inner_oom = find_cuda_oom(last_exc)
        if inner_oom is not None:
            raise inner_oom from None
    raise last_exc


def _looks_like_hub_repo_id(source: str) -> bool:
    """True when `source` matches the shape of a Hugging Face Hub repo id (`name` or `org/name`), not a local path."""
    if not source or "\\" in source or source.startswith((".", "/", "~")):
        return False
    if Path(source).is_absolute():
        return False
    parts = source.split("/")
    return len(parts) <= 2 and all(bool(p) and p not in (".", "..") for p in parts)


def _is_hub_not_found(exc: BaseException) -> bool:
    """True only when the Hub confirmed that the requested file does not exist in the repository (HTTP 404),
    excluding offline `LocalEntryNotFoundError` and repo/revision-not-found errors."""
    try:
        from huggingface_hub.utils import (
            EntryNotFoundError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
    except ImportError:
        return False
    if isinstance(exc, (LocalEntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError)):
        return False
    if isinstance(exc, EntryNotFoundError):
        return True
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return status == 404
    return False


_ENV_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _hf_offline_enabled() -> bool:
    """Match `huggingface_hub` truthy parsing (`1`, `true`, `yes`, `on`, case-insensitive) (PR #1379 agy round 5)."""
    return (os.environ.get("HF_HUB_OFFLINE") or "").strip().lower() in _ENV_TRUE_VALUES or (
        os.environ.get("TRANSFORMERS_OFFLINE") or ""
    ).strip().lower() in _ENV_TRUE_VALUES


def _validate_processor_files(found: dict[str, Path], source_str: str, *, model_type: str = "") -> None:
    """Verify that resolved multimodal processor files are valid JSON and contain all required processor
    components (e.g. both `image_processor` and `video_processor` for MuseGlimmer), without requiring optional
    vision libraries such as `torchvision` (PR #1379 codex review rounds 5, 7, and 8)."""
    if not found:
        raise RuntimeError(
            f"no multimodal processor files found for {source_str!r} "
            f"(checked: {', '.join(_PROCESSOR_SIDE_FILES)})"
        )
    parsed: dict[str, dict[str, Any]] = {}
    for name, path in found.items():
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"multimodal processor file {name!r} for {source_str!r} is unreadable or invalid JSON: {exc}"
            ) from exc
        if not isinstance(obj, dict):
            raise RuntimeError(
                f"multimodal processor file {name!r} for {source_str!r} must be a JSON object"
            )
        parsed[name] = obj

    p_cfg = parsed.get("processor_config.json") or {}
    has_image = bool(isinstance(p_cfg.get("image_processor"), dict) and p_cfg.get("image_processor")) or any(
        n in parsed for n in ("preprocessor_config.json", "image_processor_config.json")
    )
    has_video = (
        bool(isinstance(p_cfg.get("video_processor"), dict) and p_cfg.get("video_processor"))
        or "video_preprocessor_config.json" in parsed
    )
    has_feature = (
        bool(isinstance(p_cfg.get("feature_extractor"), dict) and p_cfg.get("feature_extractor"))
        or "feature_extractor_config.json" in parsed
    )

    is_muse_glimmer = model_type.lower() == "muse_glimmer" or p_cfg.get("processor_class") == "MuseGlimmerProcessor"
    if is_muse_glimmer:
        missing = [part for part, ok in (("image_processor", has_image), ("video_processor", has_video)) if not ok]
        if missing:
            raise RuntimeError(
                f"multimodal processor files for {source_str!r} are incomplete: missing {', '.join(missing)}"
            )
    elif "processor_config.json" in parsed and not (has_image or has_video or has_feature):
        raise RuntimeError(
            f"multimodal processor files for {source_str!r} are incomplete: "
            "`processor_config.json` embeds no image/video/feature processor config and no companion "
            "`preprocessor_config.json` was found"
        )


def resolve_processor_files(
    source: Path | str,
    revision: str | None = None,
    *,
    allow_hub: bool = False,
    model_type: str = "",
) -> dict[str, Path]:
    """Resolve multimodal processor side files for `source` to local file paths (issue #1378, PR #1379 rounds 2-8).

    - When `source` is an existing directory, returns any present files from `_PROCESSOR_SIDE_FILES` and, when
      `allow_hub=True` (multimodal model), validates processor completeness so local incomplete checkpoints fail fast.
    - When `allow_hub=True` and `source` is a Hub repo id:
      - In offline mode (`HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` truthy), reads whichever candidate files exist in
        the local Hub cache and validates processor completeness so absent optional files succeed while incomplete
        caches fail fast.
      - In online mode, resolves each candidate at `revision`, skipping only confirmed 404 / `EntryNotFoundError`
        misses, raising on offline/auth/transport failures, and validating processor completeness.
    """
    source_str = str(source)
    source_path = Path(source_str)
    found: dict[str, Path] = {}
    if source_path.is_dir():
        for name in _PROCESSOR_SIDE_FILES:
            src_file = source_path / name
            if src_file.is_file():
                found[name] = src_file
        if allow_hub:
            _validate_processor_files(found, source_str, model_type=model_type)
        return found

    if not allow_hub:
        return found

    if not _looks_like_hub_repo_id(source_str):
        raise FileNotFoundError(
            f"multimodal processor source directory not found: {source_str!r} (issue #1378)"
        )

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import LocalEntryNotFoundError

    if _hf_offline_enabled():
        for name in _PROCESSOR_SIDE_FILES:
            try:
                cached = hf_hub_download(source_str, filename=name, revision=revision, local_files_only=True)
            except LocalEntryNotFoundError:
                continue
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"failed to read cached multimodal processor file {name!r} for {source_str!r}: {exc}"
                ) from exc
            if cached and Path(cached).is_file():
                found[name] = Path(cached)
        _validate_processor_files(found, source_str, model_type=model_type)
        return found

    for name in _PROCESSOR_SIDE_FILES:
        try:
            cached = hf_hub_download(source_str, filename=name, revision=revision)
        except Exception as exc:  # noqa: BLE001 - distinguish confirmed 404 from transport/auth/offline failures
            if _is_hub_not_found(exc):
                continue
            raise RuntimeError(
                f"failed to fetch multimodal processor file {name!r} from {source_str!r}: {exc}"
            ) from exc
        if cached and Path(cached).is_file():
            found[name] = Path(cached)
    _validate_processor_files(found, source_str, model_type=model_type)
    return found


def _collect_processor_files(model_obj: Any) -> dict[str, Path]:
    """Return local paths of multimodal processor side files to copy into a saved artifact (issue #1378)."""
    cached = getattr(model_obj, "_ablator_processor_files", None)
    if isinstance(cached, dict) and cached and all(Path(p).is_file() for p in cached.values()):
        return {str(k): Path(v) for k, v in cached.items()}

    source = getattr(model_obj, "_ablator_source", None) or getattr(
        getattr(model_obj, "config", None), "_name_or_path", None
    )
    if not source:
        return {}
    loader_cls = getattr(model_obj, "_ablator_loader_class", None)
    model_type = (getattr(getattr(model_obj, "config", None), "model_type", "") or "").lower()
    is_multimodal = loader_cls == "AutoModelForImageTextToText" or model_type in ("muse_glimmer", "qwen4_moe")
    revision = getattr(getattr(model_obj, "config", None), "_commit_hash", None) or getattr(
        model_obj, "_ablator_revision", None
    )
    return resolve_processor_files(source, revision=revision, allow_hub=is_multimodal, model_type=model_type)


def _copy_processor_files(processor_files: dict[str, Path], staging: Path) -> list[str]:
    """Copy resolved processor side files into `staging` without overwriting files already written by save_pretrained."""
    copied: list[str] = []
    for name, src_file in processor_files.items():
        dst_file = staging / name
        if not dst_file.exists():
            shutil.copy2(src_file, dst_file)
            copied.append(name)
    return copied


_SAFE_PY_SEGMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _extract_auto_map_modules(
    auto_map: Any,
    *,
    strict_types: bool = True,
    strict_strings: bool = True,
) -> list[str]:
    """Extract local relative `.py` filenames referenced by an `auto_map` dict (issue #1387, #1401).

    - When `strict_types=True`, non-dict `auto_map` or unsupported value types (e.g. ints/dicts) raise `ValueError`;
      when `strict_types=False`, non-string values are skipped individually so valid sibling entries are preserved.
    - When `strict_strings=True`, malformed or unsafe module paths (e.g. `../evil.Cls`) raise `ValueError`; when
      `strict_strings=False` (non-Qwen4 side maps), individual malformed entries are skipped while keeping valid ones.
    """
    if auto_map is None:
        return []
    if not isinstance(auto_map, dict):
        if strict_types:
            raise ValueError(f"invalid auto_map: expected mapping, got {type(auto_map).__name__}")
        return []
    if not auto_map:
        return []
    raw_entries: list[str] = []
    for key, val in auto_map.items():
        if val is None:
            continue
        if isinstance(val, str):
            raw_entries.append(val)
        elif isinstance(val, (list, tuple)):
            for item in val:
                if item is None:
                    continue
                if isinstance(item, str):
                    raw_entries.append(item)
                elif strict_types:
                    raise ValueError(f"invalid auto_map[{key!r}] element {item!r}: expected str or None")
        elif strict_types:
            raise ValueError(f"invalid auto_map[{key!r}] value {val!r}: expected str, list/tuple of str, or None")
    seen: set[str] = set()
    files: list[str] = []
    for entry in raw_entries:
        entry = entry.strip()
        if not entry or "--" in entry:
            continue
        if "." not in entry:
            if strict_strings:
                raise ValueError(f"invalid auto_map entry {entry!r}: expected 'module.ClassName'")
            continue
        mod_path, _cls_name = entry.rsplit(".", 1)
        segments = mod_path.split(".")
        if not segments or not all(_SAFE_PY_SEGMENT.match(seg) for seg in segments):
            if strict_strings:
                raise ValueError(f"unsafe auto_map module reference {entry!r}")
            continue
        rel = "/".join(segments) + ".py"
        if rel not in seen:
            seen.add(rel)
            files.append(rel)
    return files


def _local_auto_map_modules(
    config: Any,
    *,
    tokenizer: Any = None,
    processor_files: dict[str, Path] | None = None,
    source: Path | str | None = None,
) -> list[str]:
    """Return relative `.py` filenames referenced by local `auto_map` entries across `config`, `tokenizer_config`,
    and `processor_config` (issues #1387, #1401).

    External Hub references (`org/repo--module.Class`) are skipped because transformers resolves them from the
    external repo directly. Unsafe paths (`..`, leading slashes, non-identifier segments) are rejected.
    """
    model_type = (getattr(config, "model_type", "") or "").lower()
    strict_qwen4 = _is_qwen4_model_type(model_type)
    strict_maps: list[Any] = [getattr(config, "auto_map", None)]
    side_maps: list[Any] = []
    if tokenizer is not None:
        tok_init = getattr(tokenizer, "init_kwargs", None)
        if isinstance(tok_init, dict):
            side_maps.append(tok_init.get("auto_map"))
        side_maps.append(getattr(tokenizer, "auto_map", None))
    if isinstance(processor_files, dict):
        for p_path in processor_files.values():
            try:
                obj = json.loads(Path(p_path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(obj, dict) and "auto_map" in obj and obj["auto_map"] is not None:
                side_maps.append(obj["auto_map"])
    if source is not None:
        src_path = Path(str(source))
        if src_path.is_dir():
            for cfg_name in ("tokenizer_config.json", "processor_config.json", "preprocessor_config.json"):
                cfg_file = src_path / cfg_name
                if cfg_file.is_file():
                    try:
                        obj = json.loads(cfg_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    if isinstance(obj, dict) and "auto_map" in obj and obj["auto_map"] is not None:
                        side_maps.append(obj["auto_map"])
    seen: set[str] = set()
    files: list[str] = []
    for am in strict_maps:
        for rel in _extract_auto_map_modules(am, strict_types=strict_qwen4, strict_strings=True):
            if rel not in seen:
                seen.add(rel)
                files.append(rel)
    for am in side_maps:
        for rel in _extract_auto_map_modules(am, strict_types=strict_qwen4, strict_strings=strict_qwen4):
            if rel not in seen:
                seen.add(rel)
                files.append(rel)
    return files


def _relative_py_imports(py_path: Path, rel_name: str) -> list[str]:
    """Statically parse relative imports (`from .foo import bar`, `from ..pkg import baz`) in a custom-code `.py`
    file, returning candidate module and package (`__init__.py`) relative paths within the repo root (issue #1387)."""
    try:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return []
    # For a package `__init__.py`, relative level=1 resolves inside its own directory; for a normal module
    # `pkg/mod.py`, level=1 also resolves inside `pkg/`. Each extra dot moves one directory up.
    rel_parts = list(Path(rel_name).parent.parts)
    if rel_parts == ["."]:
        rel_parts = []
    found: list[str] = []
    seen: set[str] = set()

    def _add(parts: list[str]) -> None:
        if not parts:
            return
        rel = "/".join(parts)
        if rel not in seen:
            seen.add(rel)
            found.append(rel)

    def _add_module_and_pkg(base_parts: list[str], mod_segments: list[str]) -> None:
        # Include any intermediate `__init__.py` along the package path, plus both `<mod>.py` and `<mod>/__init__.py`.
        for prefix_len in range(1, len(mod_segments)):
            _add([*base_parts, *mod_segments[:prefix_len], "__init__.py"])
        _add([*base_parts, *mod_segments[:-1], f"{mod_segments[-1]}.py"])
        _add([*base_parts, *mod_segments, "__init__.py"])

    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level < 1:
            continue
        up = node.level - 1
        if up > len(rel_parts):
            # Escapes the checkpoint root; ignore safely.
            continue
        base_parts = rel_parts[: len(rel_parts) - up] if up > 0 else list(rel_parts)
        # Ensure parent package `__init__.py` files are also considered when traversing upward.
        for prefix_len in range(1, len(base_parts) + 1):
            _add([*base_parts[:prefix_len], "__init__.py"])

        if node.module:
            mod_segments = node.module.split(".")
            if not mod_segments or not all(_SAFE_PY_SEGMENT.match(seg) for seg in mod_segments):
                continue
            _add_module_and_pkg(base_parts, mod_segments)
            for alias in node.names:
                if alias.name and alias.name != "*" and _SAFE_PY_SEGMENT.match(alias.name):
                    _add_module_and_pkg(base_parts, [*mod_segments, alias.name])
        else:
            for alias in node.names:
                if alias.name and alias.name != "*" and _SAFE_PY_SEGMENT.match(alias.name):
                    _add_module_and_pkg(base_parts, [alias.name])
    return found


def resolve_custom_code_files(
    source: Path | str,
    revision: str | None = None,
    *,
    config: Any = None,
    tokenizer: Any = None,
    processor_files: dict[str, Path] | None = None,
    allow_hub: bool = False,
) -> dict[str, Path]:
    """Resolve local `.py` custom-code files declared in `config`/`tokenizer`/`processor` `auto_map` (and their
    relative imports) so saved artifacts remain self-contained and reloadable with `trust_remote_code=True`
    (issues #1387, #1401)."""
    required = _local_auto_map_modules(
        config,
        tokenizer=tokenizer,
        processor_files=processor_files,
        source=source,
    )
    if not required:
        return {}
    source_str = str(source)
    source_path = Path(source_str)
    is_local_dir = source_path.is_dir()
    if not is_local_dir and not allow_hub:
        return {}
    if not is_local_dir and not _looks_like_hub_repo_id(source_str):
        raise FileNotFoundError(
            f"custom-code source directory not found: {source_str!r} (issue #1387)"
        )

    hf_hub_download = None
    LocalEntryNotFoundError: type[BaseException] = FileNotFoundError
    if not is_local_dir:
        from huggingface_hub import hf_hub_download as _dl
        from huggingface_hub.utils import LocalEntryNotFoundError as _lenf

        hf_hub_download = _dl
        LocalEntryNotFoundError = _lenf

    offline = _hf_offline_enabled()

    def _resolve_one(rel_name: str, *, optional: bool) -> Path | None:
        if is_local_dir:
            rel_parts = Path(rel_name).parts
            if Path(rel_name).is_absolute() or any(p in ("", ".", "..") for p in rel_parts):
                raise ValueError(f"custom-code path escapes source directory: {rel_name!r}")
            # Reject external symlinks while allowing HF cache snapshot links into `../../blobs/` (issue #1401).
            candidate = source_path.joinpath(*rel_parts)
            allow_blobs = _hf_snapshot_blobs_dir(source_path) is not None
            if candidate.exists() or candidate.is_symlink():
                if not _is_safe_artifact_entry(source_path, candidate, allow_hub_blobs=allow_blobs):
                    raise ValueError(
                        f"custom-code file {rel_name!r} is an unsafe symlink escaping {source_str!r} (issue #1401)"
                    )
                return candidate
            if optional:
                return None
            raise FileNotFoundError(
                f"custom-code file {rel_name!r} declared in auto_map was not found under {source_str!r} (issue #1387)"
            )
        assert hf_hub_download is not None
        try:
            cached = hf_hub_download(
                source_str, filename=rel_name, revision=revision, local_files_only=offline
            )
        except LocalEntryNotFoundError as exc:
            if optional:
                return None
            raise RuntimeError(
                f"cached custom-code file {rel_name!r} not found for {source_str!r}: {exc} (issue #1387)"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            if optional and _is_hub_not_found(exc):
                return None
            raise RuntimeError(
                f"failed to fetch custom-code file {rel_name!r} from {source_str!r}: {exc} (issue #1387)"
            ) from exc
        if cached and Path(cached).is_file():
            return Path(cached)
        if optional:
            return None
        raise FileNotFoundError(f"custom-code file {rel_name!r} could not be resolved for {source_str!r}")

    resolved: dict[str, Path] = {}
    queue: list[tuple[str, bool]] = [(rel, False) for rel in required]
    for rel in required:
        parent_parts = list(Path(rel).parent.parts)
        if parent_parts and parent_parts != ["."]:
            for prefix_len in range(1, len(parent_parts) + 1):
                queue.append(("/".join([*parent_parts[:prefix_len], "__init__.py"]), True))
    visited: set[str] = set()
    while queue:
        rel_name, optional = queue.pop(0)
        if rel_name in visited:
            continue
        visited.add(rel_name)
        path = _resolve_one(rel_name, optional=optional)
        if path is None:
            continue
        resolved[rel_name] = path
        for dep in _relative_py_imports(path, rel_name):
            if dep not in visited:
                queue.append((dep, True))
    return resolved


_COMPANION_FILES: tuple[str, ...] = (
    "configuration.json",
    "qwen4_detector.py",
)
_COMPANION_DIRS: tuple[str, ...] = (
    "tokenizer-compat",
)
_TOKENIZER_COMPAT_CANDIDATES: tuple[str, ...] = (
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
)


def _is_companion_rel(rel: str) -> bool:
    if rel in _COMPANION_FILES:
        return True
    parts = Path(rel).parts
    return len(parts) >= 2 and parts[0] in _COMPANION_DIRS and not any(
        p.startswith(".") or p == "__pycache__" or p in ("", "..") for p in parts
    )


def resolve_companion_files(
    source: Path | str,
    revision: str | None = None,
    *,
    allow_hub: bool = False,
    model_type: str = "",
) -> dict[str, Path]:
    """Resolve companion files/directories (e.g. Qwen4's `tokenizer-compat/`, `qwen4_detector.py`,
    `configuration.json`) from a local checkpoint or Hub repo (issue #1401).

    - Rejects symlinks outside a local checkpoint (allows only HF cache `blobs/` symlinks on cached Hub snapshots).
    - For Hub repo IDs with `allow_hub=True`, checks any cached snapshot AND enumerates/downloads missing companion
      files at the pinned `revision` online so partial snapshots never silently drop `tokenizer-compat/`.
    """
    source_str = str(source)
    source_path = Path(source_str)
    is_local_dir = source_path.is_dir()
    resolved: dict[str, Path] = {}
    strict_qwen4 = (model_type or "").lower() in ("qwen4_moe", "qwen4_moe_text")

    def _collect_from_dir(root: Path, *, allow_hub_blobs: bool) -> None:
        for name in _COMPANION_FILES:
            cand = root / name
            if cand.exists() or cand.is_symlink():
                if not _is_safe_artifact_entry(root, cand, allow_hub_blobs=allow_hub_blobs):
                    raise ValueError(f"companion file {name!r} is an unsafe symlink escaping {str(root)!r} (issue #1401)")
                resolved[name] = cand
        for dirname in _COMPANION_DIRS:
            sub = root / dirname
            if sub.is_symlink():
                raise ValueError(
                    f"companion directory {dirname!r} is a symlink escaping {str(root)!r} (issue #1401)"
                )
            if sub.is_dir():
                for dirpath, dirnames, filenames in os.walk(sub, followlinks=False):
                    base = Path(dirpath)
                    kept: list[str] = []
                    for d in sorted(dirnames):
                        if d.startswith(".") or d == "__pycache__":
                            continue
                        child = base / d
                        if child.is_symlink():
                            raise ValueError(
                                f"companion subdirectory {child.relative_to(root).as_posix()!r} is a symlink "
                                f"escaping {str(root)!r} (issue #1401)"
                            )
                        kept.append(d)
                    dirnames[:] = kept
                    for fname in sorted(filenames):
                        if fname.startswith("."):
                            continue
                        full = base / fname
                        if not _is_safe_artifact_entry(root, full, allow_hub_blobs=allow_hub_blobs):
                            raise ValueError(
                                f"companion file {full.relative_to(root).as_posix()!r} is an unsafe symlink "
                                f"escaping {str(root)!r} (issue #1401)"
                            )
                        resolved[full.relative_to(root).as_posix()] = full

    if is_local_dir:
        _collect_from_dir(source_path, allow_hub_blobs=(_hf_snapshot_blobs_dir(source_path) is not None))
        return resolved

    # Hub repo ID: read any already-cached companion files from the local snapshot first.
    try:
        from .provenance import checkpoint_dir

        cached_dir = checkpoint_dir(source_str, revision=revision)
    except Exception:  # noqa: BLE001
        cached_dir = None
    if cached_dir is not None and cached_dir.is_dir():
        _collect_from_dir(cached_dir, allow_hub_blobs=True)

    if not allow_hub or not _looks_like_hub_repo_id(source_str):
        return resolved

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import LocalEntryNotFoundError

    offline = _hf_offline_enabled()
    candidates: list[str] = list(_COMPANION_FILES) + list(_TOKENIZER_COMPAT_CANDIDATES)
    listed_set: set[str] | None = None
    if not offline:
        try:
            repo_files = HfApi().list_repo_files(source_str, revision=revision)
            listed = sorted(f for f in repo_files if isinstance(f, str) and _is_companion_rel(f))
            listed_set = set(listed)
            candidates = listed
        except Exception as exc:  # noqa: BLE001
            if strict_qwen4:
                raise RuntimeError(
                    f"failed to list companion files for {source_str!r} at revision {revision!r}: {exc} (issue #1401)"
                ) from exc

    for rel_name in candidates:
        if rel_name in resolved:
            continue
        is_listed = listed_set is not None and rel_name in listed_set
        try:
            cached = hf_hub_download(source_str, filename=rel_name, revision=revision, local_files_only=offline)
        except LocalEntryNotFoundError as exc:
            if strict_qwen4 and is_listed:
                raise RuntimeError(
                    f"cached companion file {rel_name!r} not found offline for {source_str!r}: {exc} (issue #1401)"
                ) from exc
            continue
        except Exception as exc:  # noqa: BLE001
            # Never silently skip a file that `list_repo_files` confirmed exists at the pinned revision (#1401).
            if _is_hub_not_found(exc) and not (strict_qwen4 and is_listed):
                continue
            if strict_qwen4 or is_listed:
                raise RuntimeError(
                    f"failed to fetch companion file {rel_name!r} from {source_str!r}: {exc} (issue #1401)"
                ) from exc
            continue
        if cached and Path(cached).is_file():
            resolved[rel_name] = Path(cached)
        elif strict_qwen4 and is_listed:
            raise RuntimeError(
                f"companion file {rel_name!r} listed by {source_str!r} resolved to missing local path "
                f"{cached!r} (issue #1401)"
            )
    if offline and strict_qwen4:
        missing_compat = [f for f in _TOKENIZER_COMPAT_CANDIDATES if f not in resolved]
        if missing_compat:
            raise RuntimeError(
                f"offline Hub cache for {source_str!r} (revision={revision!r}) is missing required Qwen4 "
                f"`tokenizer-compat/` companion file(s): {', '.join(missing_compat)}; fetch them online or pass a "
                "complete local snapshot (issue #1401)"
            )
    return resolved


def _collect_custom_code_files(
    model_obj: Any,
    *,
    tokenizer: Any = None,
    processor_files: dict[str, Path] | None = None,
) -> dict[str, Path]:
    """Return local paths of custom-code `.py` files to copy into a saved artifact (issues #1387, #1401)."""
    config = getattr(model_obj, "config", None)
    source = getattr(model_obj, "_ablator_source", None) or getattr(config, "_name_or_path", None)
    required = _local_auto_map_modules(
        config,
        tokenizer=tokenizer,
        processor_files=processor_files,
        source=source,
    )
    if not required:
        return {}
    cached = getattr(model_obj, "_ablator_custom_code_files", None)
    if (
        isinstance(cached, dict)
        and all(req in cached for req in required)
        and all(Path(p).is_file() for p in cached.values())
    ):
        return {str(k): Path(v) for k, v in cached.items()}
    if not source:
        return {}
    revision = getattr(config, "_commit_hash", None) or getattr(model_obj, "_ablator_revision", None)
    return resolve_custom_code_files(
        source,
        revision=revision,
        config=config,
        tokenizer=tokenizer,
        processor_files=processor_files,
        allow_hub=True,
    )


def _collect_companion_files(model_obj: Any) -> dict[str, Path]:
    """Return Qwen4 companion files (`tokenizer-compat/`, `qwen4_detector.py`, `configuration.json`) to preserve in
    saved artifacts. Scoped strictly to `qwen4_moe` / `qwen4_moe_text` so other models incur zero Hub calls or
    unintended file copies (issue #1401)."""
    config = getattr(model_obj, "config", None)
    model_type = (getattr(config, "model_type", "") or "").lower()
    if not _is_qwen4_model_type(model_type):
        return {}
    cached = getattr(model_obj, "_ablator_companion_files", None)
    cached_complete = bool(getattr(model_obj, "_ablator_companion_files_complete", False))
    source = getattr(model_obj, "_ablator_source", None) or getattr(config, "_name_or_path", None)
    if (
        isinstance(cached, dict)
        and cached
        and cached_complete
        and all(Path(p).is_file() for p in cached.values())
    ):
        return {str(k): Path(v) for k, v in cached.items()}
    if not source:
        return {}
    revision = getattr(config, "_commit_hash", None) or getattr(model_obj, "_ablator_revision", None)
    return resolve_companion_files(source, revision=revision, allow_hub=True, model_type=model_type)


def _copy_custom_code_files(custom_files: dict[str, Path], staging: Path) -> list[str]:
    """Copy resolved custom-code / companion files into `staging` without overwriting files already written."""
    copied: list[str] = []
    staging_root = staging.resolve()
    for rel_name, src_file in custom_files.items():
        dst_file = (staging / rel_name).resolve()
        if staging_root not in dst_file.parents:
            raise ValueError(f"custom-code destination escapes staging directory: {rel_name!r}")
        if not dst_file.exists():
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            copied.append(rel_name)
    return copied


def _ensure_tokenizer_auto_map_preserved(
    tokenizer: Any,
    staging: Path,
    *,
    source: Path | str | None = None,
    revision: str | None = None,
) -> None:
    """Ensure `staging/tokenizer_config.json` keeps every `auto_map` entry from the live tokenizer or source
    checkpoint `tokenizer_config.json`, merging into empty/partial maps without clobbering existing keys (#1401)."""
    tok_cfg_path = staging / "tokenizer_config.json"
    if not tok_cfg_path.is_file():
        return
    merged_auto_map: dict[str, Any] = {}
    if source is not None:
        src_dir: Path | None = Path(str(source)) if Path(str(source)).is_dir() else None
        if src_dir is None:
            try:
                from .provenance import checkpoint_dir

                src_dir = checkpoint_dir(str(source), revision=revision)
            except Exception:  # noqa: BLE001
                src_dir = None
        if src_dir is not None and (src_dir / "tokenizer_config.json").is_file():
            try:
                src_tok = json.loads((src_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
                if isinstance(src_tok, dict) and isinstance(src_tok.get("auto_map"), dict):
                    merged_auto_map.update(src_tok["auto_map"])
            except (OSError, json.JSONDecodeError):
                pass
    tok_init = getattr(tokenizer, "init_kwargs", None)
    if isinstance(tok_init, dict) and isinstance(tok_init.get("auto_map"), dict):
        merged_auto_map.update(tok_init["auto_map"])
    live_am = getattr(tokenizer, "auto_map", None)
    if isinstance(live_am, dict):
        merged_auto_map.update(live_am)
    if not merged_auto_map:
        return
    try:
        data = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(data, dict):
        return
    existing = data.get("auto_map")
    if isinstance(existing, dict):
        updated = {**merged_auto_map, **existing}
        if updated != existing:
            data["auto_map"] = updated
            tok_cfg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        data["auto_map"] = merged_auto_map
        tok_cfg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


_PRESERVE_IGNORED_MTP_MODEL_TYPES: frozenset[str] = frozenset({"qwen4_moe", "qwen4_moe_text"})


def _preserve_ignored_checkpoint_tensors(model_obj: Any, staging: Path) -> dict[str, Any]:
    """Preserve `mtp.*` tensors ignored on load by `Qwen4MoeForConditionalGeneration._keys_to_ignore_on_load_unexpected`
    so saved Qwen4 artifacts retain the base model's unedited Multi-Token Prediction heads for transformers/vLLM/SGLang
    without altering unrelated model families or loading multi-GB shards into RAM (issue #1401)."""
    config = getattr(model_obj, "config", None)
    model_type = (getattr(config, "model_type", "") or "").lower()
    if model_type not in _PRESERVE_IGNORED_MTP_MODEL_TYPES:
        return {}
    ignore_patterns = getattr(model_obj, "_keys_to_ignore_on_load_unexpected", None) or ()
    ignores_mtp = any(isinstance(p, str) and "mtp" in p.lower() for p in ignore_patterns)
    if not ignores_mtp:
        return {}
    source = getattr(model_obj, "_ablator_source", None) or getattr(config, "_name_or_path", None)
    if not source:
        return {}
    revision = getattr(config, "_commit_hash", None) or getattr(model_obj, "_ablator_revision", None)
    from .provenance import checkpoint_dir
    from .shard_export import shard_map

    src_dir = checkpoint_dir(str(source), revision=revision)
    if src_dir is None or not src_dir.is_dir():
        return {}
    src_mapping, _, _ = shard_map(src_dir)
    if not src_mapping:
        return {}
    dst_mapping, dst_index, _ = shard_map(staging)
    mtp_keys = {k: shard for k, shard in src_mapping.items() if k.startswith("mtp.") and k not in dst_mapping}
    if not mtp_keys:
        return {}

    from safetensors import safe_open
    from safetensors.torch import save_file

    dequant_meta = getattr(model_obj, "_ablator_dequantization", None)
    nvfp4_mtp_dequantized = False
    mtp_tensors: dict[str, Any] = {}
    if isinstance(dequant_meta, dict) and dequant_meta.get("source_format") == "nvfp4":
        import torch

        from .dequantize import load_dequantized_nvfp4_mtp_tensors

        try:
            mtp_tensors = load_dequantized_nvfp4_mtp_tensors(
                src_dir,
                dst_keys=set(dst_mapping),
                dequant_meta=dequant_meta,
                target_dtype=torch.bfloat16,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"failed to dequantize ignored NVFP4 mtp.* tensors from base checkpoint {str(src_dir)!r}: {exc} "
                "(issue #1444)"
            ) from exc
        if not mtp_tensors:
            return {}
        nvfp4_mtp_dequantized = True
    else:
        by_shard: dict[str, list[str]] = {}
        for k, shard in sorted(mtp_keys.items()):
            by_shard.setdefault(shard, []).append(k)
        try:
            for shard, keys in sorted(by_shard.items()):
                with safe_open(src_dir / shard, framework="pt") as f:
                    for k in keys:
                        mtp_tensors[k] = f.get_tensor(k).contiguous()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"failed to read ignored mtp.* tensors from base checkpoint {str(src_dir)!r}: {exc} (issue #1401)"
            ) from exc

    mtp_bytes = sum(int(t.numel()) * int(t.element_size()) for t in mtp_tensors.values())
    mtp_params = sum(int(t.numel()) for t in mtp_tensors.values())
    if dst_index is not None and (staging / dst_index).is_file():
        idx_path = staging / dst_index
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(idx_data.get("weight_map") or {})
        existing_shards = sorted(set(weight_map.values()))
        new_total = len(existing_shards) + 1
        shard_re = re.compile(r"^(.*-)(\d+)-of-(\d+)(\.safetensors)$")
        renamed_map: dict[str, str] = {}
        matched_all = bool(existing_shards) and all(shard_re.match(s) for s in existing_shards)
        if matched_all:
            first_m = shard_re.match(existing_shards[0])
            assert first_m is not None
            prefix_s, num_s, _, ext_s = first_m.groups()
            width = max(len(num_s), len(str(new_total)))
            for old_name in existing_shards:
                m = shard_re.match(old_name)
                assert m is not None
                new_name = f"{m.group(1)}{int(m.group(2)):0{width}d}-of-{new_total:0{width}d}{m.group(4)}"
                renamed_map[old_name] = new_name
            temp_names: dict[str, Path] = {}
            for old_name in existing_shards:
                if renamed_map[old_name] != old_name:
                    tmp = staging / f".renum.{old_name}"
                    (staging / old_name).rename(tmp)
                    temp_names[old_name] = tmp
            for old_name, tmp in temp_names.items():
                tmp.rename(staging / renamed_map[old_name])
            weight_map = {k: renamed_map.get(v, v) for k, v in weight_map.items()}
            mtp_shard_name = f"{prefix_s}{new_total:0{width}d}-of-{new_total:0{width}d}{ext_s}"
        else:
            mtp_shard_name = "model-mtp.safetensors"
        save_file(mtp_tensors, staging / mtp_shard_name, metadata={"format": "pt"})
        for k in sorted(mtp_tensors):
            weight_map[k] = mtp_shard_name
        idx_data["weight_map"] = weight_map
        meta = dict(idx_data.get("metadata") or {})
        if isinstance(meta.get("total_size"), int):
            meta["total_size"] = int(meta["total_size"]) + int(mtp_bytes)
        if isinstance(meta.get("total_parameters"), int):
            meta["total_parameters"] = int(meta["total_parameters"]) + int(mtp_params)
        idx_data["metadata"] = meta
        idx_path.write_text(json.dumps(idx_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif (staging / "model.safetensors").is_file():
        # Convert single-file `model.safetensors` into a 2-shard layout without loading shard 1 into RAM or
        # rewriting an mmap-backed file in place (preserves original safetensors header/metadata; issue #1401).
        single_path = staging / "model.safetensors"
        shard1_name = "model-00001-of-00002.safetensors"
        shard2_name = "model-00002-of-00002.safetensors"
        shard1_keys: list[str] = []
        shard1_bytes = 0
        shard1_params = 0
        _dtype_bytes = {
            "F64": 8, "I64": 8, "U64": 8, "C64": 8,
            "F32": 4, "I32": 4, "U32": 4,
            "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
            "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1,
        }
        with safe_open(single_path, framework="pt") as reader:
            for k in sorted(reader.keys()):
                sl = reader.get_slice(k)
                numel = 1
                for dim in sl.get_shape():
                    numel *= int(dim)
                eb = _dtype_bytes.get(str(sl.get_dtype()).upper(), 2)
                shard1_keys.append(k)
                shard1_params += numel
                shard1_bytes += numel * eb
        single_path.rename(staging / shard1_name)
        save_file(mtp_tensors, staging / shard2_name, metadata={"format": "pt"})
        weight_map = {k: shard1_name for k in shard1_keys}
        for k in sorted(mtp_tensors):
            weight_map[k] = shard2_name
        idx_data = {
            "metadata": {
                "total_size": int(shard1_bytes + mtp_bytes),
                "total_parameters": int(shard1_params + mtp_params),
            },
            "weight_map": weight_map,
        }
        (staging / "model.safetensors.index.json").write_text(
            json.dumps(idx_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        raise RuntimeError(
            f"staging directory {str(staging)!r} has neither a safetensors index nor model.safetensors; "
            "cannot preserve ignored mtp.* tensors (issue #1401)"
        )
    return {
        "preserved_mtp_tensors": len(mtp_tensors),
        "preserved_mtp_bytes": int(mtp_bytes),
        "preserved_mtp_edited": False,
        "preserved_mtp_note": (
            "dequantized to BF16 without editing from NVFP4 base checkpoint "
            "(ignored on load by Qwen4MoeForConditionalGeneration)"
            if nvfp4_mtp_dequantized
            else "copied unedited from base checkpoint (ignored on load by Qwen4MoeForConditionalGeneration)"
        ),
    }


def save_and_verify(model_obj, tokenizer, out: Path, run_dir: Path | None = None,
                    manifest: dict | None = None, event: str = "save", arm: str | None = None,
                    compare_against: dict[str, str] | None = None, **extra) -> dict[str, Any]:
    """Write the artifact, verify it, and record the sizes with the event.

    The event is what makes a half-written artifact traceable later: the sizes the write produced are
    in it, so a file that is shorter than recorded can be told from a file that was never written. A
    disk that fills mid-write raises from `save_pretrained`, so the partial directory is verified and
    recorded before the exception is passed on.

    The event names the content hash of every file it wrote, the config and the tokenizer with the weights (issue
    #288). A later read can then tell a file that was
    written the same way from a file that was rewritten, which the size alone cannot say (issue #150). The hash is
    read from what is on disk at the moment of the check, so a write that stopped halfway names the content of the
    partial file rather than the content the write meant to put there.

    `compare_against` is the content hash an earlier event put. A call that passes nothing here records no
    comparison, because a write cannot be compared against itself.

    The event names the arm whose edit produced the artifact. An evaluation reads the artifact as it stands, so
    the arm it measured is the arm that saved it, not the arm that edited last (issue #70, review round 9). The
    event names the base that call loaded as `model`, so the writer itself is not called `model` here: a later
    evaluation reads the artifact against the record that produced it, not against the block a later call
    overwrote (issue #70, PR #95 review round 19).
    """
    from .manifest import append_event

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Stage into a clean sibling temporary directory, verify, then atomically swap into `out` so stale files
    # from previous runs (single-file vs sharded weights, extra shards, 0-byte remnants) never survive (#1270).
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp.", dir=str(out.parent)))
    save_meta: dict[str, Any] = {}
    try:
        # Resolve side files before writing multi-GB weights so missing/unreachable Hub files
        # fail fast without wasting time or discarding a freshly written checkpoint (PR #1379, issues #1387, #1401).
        processor_files = _collect_processor_files(model_obj)
        custom_code_files = _collect_custom_code_files(
            model_obj,
            tokenizer=tokenizer,
            processor_files=processor_files,
        )
        companion_files = _collect_companion_files(model_obj)
        save_meta = _save_pretrained_safe(model_obj, staging)
        mtp_meta = _preserve_ignored_checkpoint_tensors(model_obj, staging)
        if mtp_meta:
            save_meta = {**save_meta, **mtp_meta}
        tokenizer.save_pretrained(staging)
        cfg = getattr(model_obj, "config", None)
        _ensure_tokenizer_auto_map_preserved(
            tokenizer,
            staging,
            source=getattr(model_obj, "_ablator_source", None) or getattr(cfg, "_name_or_path", None),
            revision=getattr(cfg, "_commit_hash", None) or getattr(model_obj, "_ablator_revision", None),
        )
        _copy_processor_files(processor_files, staging)
        _copy_custom_code_files(custom_code_files, staging)
        _copy_custom_code_files(companion_files, staging)
        from .dequantize import (
            HF_QUANT_CONFIG_FILENAME,
            _has_residual_quant_suffix,
        )

        # Verify staging AFTER all model, tokenizer, MTP, and side-file writes so quantization metadata
        # (e.g. ModelOpt `hf_quant_config.json`) or quantized tensors can never leak into BF16 artifacts.
        leaked_qcfg = staging / HF_QUANT_CONFIG_FILENAME
        if leaked_qcfg.exists() or leaked_qcfg.is_symlink():
            raise RuntimeError(
                f"saved artifact {staging} contains {HF_QUANT_CONFIG_FILENAME}; "
                "refusing to publish BF16 weights with quantization metadata (issue #1444)"
            )
        dequant_meta = getattr(model_obj, "_ablator_dequantization", None)
        if isinstance(dequant_meta, dict):
            from .provenance import QUANTIZED_TENSOR_SUFFIXES, quantization_named_by
            from .shard_export import quantized_checkpoint, shard_map

            staged_cfg = staging / "config.json"
            if staged_cfg.is_file():
                try:
                    staged_data = json.loads(staged_cfg.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    staged_data = None
                leftover_q = quantization_named_by(staged_data)
                if leftover_q is not None:
                    raise RuntimeError(
                        f"saved auto-dequantized artifact {staged_cfg} still declares {leftover_q}; "
                        "refusing to publish hybrid BF16 weights with quantization metadata (issues #1444, #1445)"
                    )
            staged_map, _, _ = shard_map(staging)
            if staged_map:
                leftover_hdr = quantized_checkpoint(staging, staged_map)
                if leftover_hdr is not None:
                    raise RuntimeError(
                        f"saved auto-dequantized artifact {staging} still holds quantized weights "
                        f"({leftover_hdr}); refusing to publish hybrid weights (issues #1444, #1445)"
                    )
                bad_suffix = next(
                    (k for k in sorted(staged_map) if _has_residual_quant_suffix(k, QUANTIZED_TENSOR_SUFFIXES)), None
                )
                if bad_suffix is not None:
                    raise RuntimeError(
                        f"saved auto-dequantized artifact {staging} still holds residual tensor "
                        f"{bad_suffix!r}; refusing to publish hybrid weights (issues #1444, #1445)"
                    )
            save_meta = {**save_meta, "auto_dequantized": dict(dequant_meta)}
    except Exception as exc:
        info = verify_artifact(staging)
        info["hashes"] = artifact_hashes(staging)
        if manifest is not None:
            append_event(run_dir, manifest, event, status="error", path=str(out), error=str(exc),
                         sizes=info["sizes"], hashes=info["hashes"], empty=info["empty"],
                         missing=info["missing"], arm=arm, **comparison(compare_against, info["hashes"], event), **extra)
        shutil.rmtree(staging, ignore_errors=True)
        raise

    info = verify_artifact(staging)
    info["hashes"] = artifact_hashes(staging)
    backup: Path | None = None
    if out.exists():
        backup = out.parent / f".{out.name}.old.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        out.rename(backup)
    try:
        staging.rename(out)
    except Exception:
        if backup is not None and backup.exists() and not out.exists():
            backup.rename(out)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)

    if manifest is not None:
        # The commit that wrote the weights, which the hub card names; the checkout can move after the run was
        # initialized (PR #556 review round 7).
        from .environment import ablator_commit

        append_event(run_dir, manifest, event, status="ok" if info["ok"] else "error",
                     path=str(out), sizes=info["sizes"], hashes=info["hashes"], empty=info["empty"],
                     missing=info["missing"], arm=arm, ablator_commit=ablator_commit(),
                     **comparison(compare_against, info["hashes"], event), **save_meta, **extra)
    return info
