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

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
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


def verify_artifact(path: Path, expected: dict[str, int] | None = None,
                    expected_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    """Sizes of the files in an artifact directory, plus what the index declares and is not on disk.

    `expected` is the sizes a save event recorded for this artifact. A file shorter than what the save
    wrote is the truncated one; a file the save did not record is not judged against the disk. Without
    `expected` the check can only say what is empty, unreadable or missing.

    `expected_hashes` is the content hash the same save event recorded. A check that was given no hash reads
    no content, so it cannot name one: `hashes` holds only the files this call read, and a recorded hash for a
    file that is not on disk is named as missing rather than as a mismatch (issue #150). Hashing reads every
    weight file again, so it happens only when a recorded hash puts it to use.

    A directory that saves a single shard writes no index, so the index is only reconciled when it is
    there; when it is there but empty, it declares nothing and the 0-byte check names it instead.
    """
    path = Path(path)
    files = [p for p in sorted(path.iterdir()) if p.is_file()]
    sizes = {p.name: p.stat().st_size for p in files}
    empty = [n for n, s in sizes.items() if s == 0]
    missing: list[str] = []
    malformed: list[str] = []

    declared: set[str] = set()
    index = next((path / n for n in INDEX_NAMES if (path / n).exists()), None)
    if index is not None:
        text = index.read_text(encoding="utf-8")
        try:
            declared = set((json.loads(text).get("weight_map") or {}).values())
        except json.JSONDecodeError:
            # A write that stopped mid-index parses to nothing. It cannot be reconciled, so name the
            # file instead of calling the directory complete. A 0-byte index is already in `empty`.
            if text.strip():
                malformed.append(index.name)
        missing += [n for n in sorted(declared) if not (path / n).exists()]

    weights = sorted(n for n in sizes if n.endswith(WEIGHT_SUFFIXES))
    if weights and "config.json" not in sizes:
        missing.append("config.json")
    short = sorted(n for n, s in sizes.items() if expected and n in expected and s < expected[n])

    # The content is read only when a recorded hash asks for it, so a check that read no content cannot name a
    # hash (issue #150).
    to_hash = [(name, path / name) for name in sorted(expected_hashes or {}) if (path / name).is_file()]
    hashes = _hash_files_parallel(to_hash)
    # A name the record put for content, with no file on disk, is a file the check could not read. The index alone
    # does not name it, so the content check names it (issue #150, PR #161 review round 1).
    missing += sorted(n for n in (expected_hashes or {}) if not (path / n).is_file() and n not in missing)
    mismatch = sorted(n for n, got in hashes.items() if got != (expected_hashes or {})[n])

    return {"path": str(path),
            "ok": bool(weights) and "config.json" in sizes and not (empty or missing or malformed or short
                                                                    or mismatch),
            "declared_shards": len(declared) or len(weights),
            "empty": sorted(empty),
            "missing": sorted(missing),
            "malformed": sorted(malformed),
            "short": short,
            "sizes": sizes,
            "content_read": bool(expected_hashes),
            "hashes": hashes,
            "hash_mismatch": mismatch}


def artifact_hashes(path: Path, *, precomputed: dict[str, str] | None = None) -> dict[str, str]:
    """The content hash of every file the directory holds, read at the moment the check is asked for it.

    The weights are not the only files a reader loads: the config, the tokenizer and the chat template change what
    the weights compute, and publish uploads every file in the directory. A record that hashed the weights alone
    let a changed `config.json` or a leftover shard through the gate, so every file is named (issue #288).

    `precomputed` lets a caller that just copied a file byte-for-byte supply the SHA256 computed during the copy
    so unchanged shards are not read a second time from disk (issue #1077).
    """
    path = Path(path)
    files = [p for p in sorted(path.iterdir()) if p.is_file()]
    known = precomputed or {}
    missing = [(p.name, p) for p in files if p.name not in known]
    computed = _hash_files_parallel(missing)
    return {p.name: known[p.name] if p.name in known else computed[p.name] for p in files}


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


def check_message(path: Path, expected: dict[str, int] | None = None,
                  expected_hashes: dict[str, str] | None = None) -> str | None:
    """The sentence the read side should print for a partial artifact, or None when it is complete."""
    info = verify_artifact(path, expected, expected_hashes)
    if info["ok"]:
        return None
    parts = []
    for label, names in (("empty", info["empty"]), ("missing", info["missing"]),
                         ("unparseable", info["malformed"]), ("shorter than saved", info["short"]),
                         ("content differs from the hash the save recorded", info["hash_mismatch"])):
        if names:
            parts.append(f"{label}: {', '.join(names)}")
    return f"artifact incomplete ({'; '.join(parts)}) — {info['path']}"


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
    try:
        model_obj.save_pretrained(staging, safe_serialization=True)
        tokenizer.save_pretrained(staging)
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
                     **comparison(compare_against, info["hashes"], event), **extra)
    return info
