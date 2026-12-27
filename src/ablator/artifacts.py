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
    is_multimodal = loader_cls == "AutoModelForImageTextToText" or model_type == "muse_glimmer"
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


def _local_auto_map_modules(config: Any) -> list[str]:
    """Return relative `.py` filenames referenced by local entries in `config.auto_map` (issue #1387).

    External Hub references (`org/repo--module.Class`) are skipped because transformers resolves them from the
    external repo directly. Unsafe paths (`..`, leading slashes, non-identifier segments) are rejected.
    """
    auto_map = getattr(config, "auto_map", None)
    if not isinstance(auto_map, dict) or not auto_map:
        return []
    raw_entries: list[str] = []
    for val in auto_map.values():
        if isinstance(val, str):
            raw_entries.append(val)
        elif isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, str):
                    raw_entries.append(item)
    seen: set[str] = set()
    files: list[str] = []
    for entry in raw_entries:
        entry = entry.strip()
        if not entry or "--" in entry:
            continue
        if "." not in entry:
            raise ValueError(f"invalid auto_map entry {entry!r}: expected 'module.ClassName'")
        mod_path, _cls_name = entry.rsplit(".", 1)
        segments = mod_path.split(".")
        if not segments or not all(_SAFE_PY_SEGMENT.match(seg) for seg in segments):
            raise ValueError(f"unsafe auto_map module reference {entry!r}")
        rel = "/".join(segments) + ".py"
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
    allow_hub: bool = False,
) -> dict[str, Path]:
    """Resolve local `.py` custom-code files declared in `config.auto_map` (and their relative imports) so saved
    artifacts remain self-contained and reloadable with `trust_remote_code=True` (issue #1387)."""
    required = _local_auto_map_modules(config)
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
            # Keep logical path under `source_path` without rejecting HF cache snapshot symlinks into `../../blobs/`.
            candidate = source_path.joinpath(*rel_parts)
            if candidate.is_file():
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


def _collect_custom_code_files(model_obj: Any) -> dict[str, Path]:
    """Return local paths of custom-code `.py` files to copy into a saved artifact (issue #1387)."""
    config = getattr(model_obj, "config", None)
    required = _local_auto_map_modules(config)
    if not required:
        return {}
    cached = getattr(model_obj, "_ablator_custom_code_files", None)
    if (
        isinstance(cached, dict)
        and all(req in cached for req in required)
        and all(Path(p).is_file() for p in cached.values())
    ):
        return {str(k): Path(v) for k, v in cached.items()}
    source = getattr(model_obj, "_ablator_source", None) or getattr(config, "_name_or_path", None)
    if not source:
        return {}
    revision = getattr(config, "_commit_hash", None) or getattr(model_obj, "_ablator_revision", None)
    return resolve_custom_code_files(source, revision=revision, config=config, allow_hub=True)


def _copy_custom_code_files(custom_files: dict[str, Path], staging: Path) -> list[str]:
    """Copy resolved custom-code `.py` files into `staging` without overwriting files already written."""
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
        # fail fast without wasting time or discarding a freshly written checkpoint (PR #1379, issue #1387).
        processor_files = _collect_processor_files(model_obj)
        custom_code_files = _collect_custom_code_files(model_obj)
        save_meta = _save_pretrained_safe(model_obj, staging)
        tokenizer.save_pretrained(staging)
        _copy_processor_files(processor_files, staging)
        _copy_custom_code_files(custom_code_files, staging)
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
