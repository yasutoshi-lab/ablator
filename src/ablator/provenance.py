"""Provenance: confirm the BF16 original, byte-identical tokenizer, and chat template (step [0]).

Without this step the evaluation would measure the quantizer or the template
instead of the edit (docs/evaluation.md 3.2-1, docs/pipeline.md 4.2 [0]).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .artifacts import check_message

BF16 = torch.bfloat16

TRUST_REMOTE_CODE_ENV = "ABULATOR_TRUST_REMOTE_CODE"
_ENV_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_TRUST_REMOTE_CODE_VAR: ContextVar[bool | None] = ContextVar("ablator_trust_remote_code", default=None)


@contextmanager
def use_trust_remote_code(enabled: bool):
    """Scoped override for Hugging Face `trust_remote_code` during model/config/tokenizer loads (issue #1387)."""
    token = _TRUST_REMOTE_CODE_VAR.set(bool(enabled))
    try:
        yield
    finally:
        _TRUST_REMOTE_CODE_VAR.reset(token)


def trust_remote_code_enabled(explicit: bool | None = None) -> bool:
    """Whether `trust_remote_code=True` was explicitly opted into (default False for safety, issue #1387)."""
    if explicit is not None:
        return bool(explicit)
    ctx = _TRUST_REMOTE_CODE_VAR.get()
    if ctx is not None:
        return bool(ctx)
    return (os.environ.get(TRUST_REMOTE_CODE_ENV) or "").strip().lower() in _ENV_TRUE_VALUES


def _trust_remote_code_kwargs(explicit: bool | None = None) -> dict[str, Any]:
    """Return `{'trust_remote_code': True}` only when explicitly enabled so default calls pass unchanged kwargs."""
    return {"trust_remote_code": True} if trust_remote_code_enabled(explicit) else {}


def _memory_bytes(value) -> int:
    """A capacity in bytes, read the way accelerate reads the `max_memory` it is handed (issue #712).

    A number, or a number in text, is bytes. Any unit accelerate takes (`GiB`, `MiB`, `KiB`, `GB`, `MB`, `KB`, in any
    case) is read by accelerate itself, so the cap the run records is the cap the load used. A value neither reads is
    refused with the value named.
    """
    if isinstance(value, (int, float)):
        return int(value)
    s = str(value).strip()
    try:
        return int(float(s))
    except ValueError:
        pass
    from accelerate.utils import convert_file_size_to_int

    try:
        return int(convert_file_size_to_int(s))
    except ValueError:
        raise ValueError(f"ABULATOR_MAX_MEMORY names {value!r}, which is not a capacity: give bytes, or a number "
                         "with a unit accelerate reads (GiB, MiB, KiB, GB, MB, KB) (issue #712)") from None


def real_device(model):
    """The first device with real data (offloaded modules report the meta device)."""
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def devices_used(model) -> list[str]:
    """Every device the model's parameters sit on, sorted.

    `meta` is reported, not skipped: a module `device_map` put off the card keeps meta parameters, so
    meta in the list is the offload itself. A run that offloaded is not the same measurement as a run
    that kept the model on a card, so the placement has to be readable from the record (issue #27).
    """
    return sorted({str(p.device) for p in model.parameters()})


def _hash_file(path: Path) -> str:
    with open(path, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def _resolve_revision(source: str, revision: str | None) -> str:
    """Resolve the commit hash of a hub model (local paths pass through)."""
    p = Path(source)
    if p.exists():
        return "local"
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(source, revision=revision)
    return info.sha or "unknown"


def resolved_commit(source: str, revision: str | None) -> str | None:
    """The commit a requested revision resolves to, or None when nothing can be resolved (issue #70, PR #95
    review round 18).

    A branch or a tag names a moving target, so the identity of a base can only be read from the commit it
    resolves to. A lookup that answers nothing — an HTTP error, a cache miss while offline, a network that
    cannot be reached — leaves the base unverified instead of guessing from the name it was given; those are the
    failures the hub raises as OSError, and a missing library is not a failed lookup but a broken environment.
    A local model directory is the sentinel the record uses.
    """
    try:
        return _resolve_revision(source, revision)
    except OSError:
        return None


def tokenizer_path(tokenizer, named_by: str, revision: str | None) -> dict[str, Any]:
    """Which path read the tokenizer (issue #159).

    A fast backend and a slow path can tokenize the same text differently, so the labels a judge gives belong to
    one of the two. The record names the path the judge read, next to the class it was read through. A tokenizer
    read in a parent is not the tokenizer a child process used, so the identity is taken from the path that
    produced the labels (issue #159, PR #160 review round 1).
    """
    fast = getattr(tokenizer, "backend", None) is not None or type(tokenizer).__name__.endswith("Fast")
    return {"status": "read",
            "read_through": "the fast tokenizer backend" if fast else "the slow tokenizer path",
            "tokenizer_class": type(tokenizer).__name__,
            "named_by_the_run": named_by,
            "revision_read_by_the_load": revision}


def judge_identity(model: str | None, revision: str | None = None) -> dict | None:
    """The judge the run named, and the commit that name resolved to before the judge was read (issue #157).

    A model id is not a commit. The judge is read by the revision the run named, or by the default when no flag
    names one for it, so the record says which of the two decided the identity. A lookup that answers nothing — an
    HTTP error, a cache miss while offline — leaves the judge unverified instead of guessing the identity from the
    name. A local directory is the sentinel the record uses. A run that named no judge has no identity to name.
    """
    if model is None:
        return None
    try:
        commit = resolved_commit(model, revision)
    except ValueError:
        # A string that is neither a repository id nor a path resolves to nothing. The record names the identity as
        # unverified instead of calling the name a commit (issue #157, PR #158 review round 3).
        commit = None
    return {
        "named_by_the_run": model,
        "requested_by_the_run": revision,
        "resolved_from": ("the revision the run named" if revision is not None
                          else "the default revision the loader used"),
        "resolved_revision": commit,
        # The loaders are given the repository id, and the commit is passed as the revision. A commit hash is not a
        # repository id: a child or an engine that reads it in the model slot resolves another repository, and the
        # labels would come from a source the record never named (issue #157, PR #158 review round 4). A local
        # directory has no revision to pass, so its sentinel stays the identity and the path is loaded as given.
        "given_to_the_load": model,
        "passed_to_the_load": commit if commit not in (None, "local") else None,
        "unverified": commit is None,
    }


def pinned_commit(record: dict, provenance: dict, model: str, revision: str | None) -> tuple[dict, str | None]:
    """The base the call is about to read, and the revision to load it by (issue #70, PR #95 review round 20).

    A name is not a commit, so a branch or a tag is resolved before the load: a lookup made after the load can
    answer with a commit the weights did not come from, because the reference can move while the model is being
    read. Resolving first is what makes the record and the weights agree. A request that already names the commit
    the record carries needs no lookup, and a lookup that answers nothing pins no commit — the identity stays
    unverified instead of being guessed from the name. A local model directory is the sentinel the record uses,
    and is loaded as it was given.
    """
    recorded = record.get("resolved_revision") if record.get("model") else provenance.get("revision")
    base = record.get("model") if record.get("model") else provenance.get("source")
    if revision is None and recorded not in (None, "local") and base == model:
        # A call that names no revision reads the commit the record was made from, not the commit the branch head
        # resolves to now: a branch that moved between two steps would otherwise put the direction, the edit and the
        # provenance on different commits with nothing to say so (issue #413, the rule capability reads by, PR #347
        # review round 1).
        return {"model": model, "requested_revision": None, "resolved_revision": recorded,
                "read_from": "the commit the record names, since the call named no revision"}, recorded
    commit = revision if recorded and revision == recorded else resolved_commit(model, revision)
    return {"model": model, "requested_revision": revision, "resolved_revision": commit}, (
        commit if commit not in (None, "local") else revision)


def shard_dir_identity(path: str, record: dict | None = None, provenance: dict | None = None) -> dict[str, str]:
    """The base a directory of shard files names, for a call that reads files instead of loading (issue #376).

    A directory can be named two ways. As a local path it is the sentinel `local`, and two spellings of the same
    directory (`./model`, `model/`) are the same base. A hub cache snapshot, `models--<org>--<name>/snapshots/
    <commit>` (or `models--<name>/...` for a repository with no namespace), also names the repository and the commit
    its files came from, the identity a record made from the hub id carries. The reading that matches the record
    is taken, so a run made from the snapshot path and a run made from the hub id are both read back. When neither
    matches, a snapshot is named by its repository and commit, and any other directory by its path.
    """
    record, provenance = record or {}, provenance or {}
    base = record.get("model") or provenance.get("source")
    recorded = record.get("resolved_revision") if record.get("model") else provenance.get("revision")
    p = Path(path).resolve()
    if recorded == "local" and base and Path(base).resolve() == p:
        # The recorded spelling is kept, so the comparison that follows reads the same string.
        return {"model": base, "resolved_revision": "local",
                "base_identity_read_as": "a local directory: the path the record names, read to the same directory"}
    repo_dir = p.parent.parent.name
    if p.parent.name == "snapshots" and repo_dir.startswith("models--") and len(repo_dir) > len("models--"):
        return {"model": repo_dir[len("models--"):].replace("--", "/"), "resolved_revision": p.name,
                "base_identity_read_as": "a hub cache snapshot: the repository and the commit its path names"}
    return {"model": path, "resolved_revision": "local",
            "base_identity_read_as": "a local directory: the sentinel a record made from the same path carries"}


def same_base_as_recorded(loaded: dict, record: dict, provenance: dict) -> bool:
    """Whether the base the measurement read is the base the record it is attributed to was made from (issue #70,
    PR #95 review rounds 17, 18, 19 and 20).

    `loaded` names the model and the commit the call that measured read. Nothing can be established for a call
    that named no base, so a run with no provenance verifies nothing, and a name a record could not resolve is
    not a commit. `record` is the record the measurement is attributed to — the event that produced an artifact,
    or the edit block a reconstruction read — and a record that names no base of its own is read against the
    provenance. A local model directory records the sentinel, and the same path is the same base.
    """
    if not loaded.get("model") or not loaded.get("resolved_revision"):
        return False
    base = record.get("model") or provenance.get("source")
    recorded = record.get("resolved_revision") if record.get("model") else provenance.get("revision")
    if not base or not recorded:
        return False
    return loaded.get("model") == base and loaded.get("resolved_revision") == recorded


def max_memory_parts() -> tuple[dict[Any, Any] | None, dict[str, Any]]:
    """The cap and the numbers it was read from, named apart (issue #154).

    A `max_memory` entry is a weight budget. Activations are held outside it, so the number the record prints as
    the cap is not the amount the run keeps for one pass. The env's request, the card's free memory read at the
    moment of the load, and the headroom the request is reduced by are three numbers: a record that prints one of
    them as `cap` loses which side of the memory it names (issue #154).

    A CPU key is the env's request as it stands. Nothing is read from a card there, so the record names that
    instead of naming a headroom the run did not measure.
    """
    parts: dict[str, Any] = {"named_by": "the environment (ABULATOR_MAX_MEMORY)", "per_device": {}}
    if not os.environ.get("ABULATOR_MAX_MEMORY"):
        return None, {"named_by": "the environment, which named no budget", "per_device": {}}
    parsed: dict[Any, Any] = {}
    for k, v in json.loads(os.environ["ABULATOR_MAX_MEMORY"]).items():
        key = int(k) if str(k).isdigit() else k
        entry: dict[str, Any] = {"requested_by_the_environment": v}
        if isinstance(key, int) and torch.cuda.is_available():
            # One reading for the card decides both the number the load passes and the number the record names.
            # Reading the cap and the parts twice would put two numbers in one record for one card (issue #154).
            free, total = torch.cuda.mem_get_info(key)
            headroom = total // 20
            entry["free_read_on_the_card"] = int(free)
            entry["activation_headroom_read_from_the_card_total"] = int(headroom)
            entry["weight_budget_used"] = int(min(_memory_bytes(v), max(free - headroom, 0)))
        else:
            # Read by the same rule as a card's key: accelerate refuses a number in text, so the load would fail on
            # the `cpu` cap the GPU keys read as bytes (issue #853). The value as written stays in the record.
            entry["weight_budget_used"] = _memory_bytes(v)
            entry["activation_headroom_read_from_the_card_total"] = None
        parts["per_device"][str(key)] = entry
        parsed[key] = entry["weight_budget_used"]
    return parsed, parts


def shard_source_dir(source: Any, revision: str | None = None) -> tuple[Path | None, str]:
    """The dir the load reads weight files from, and how the record knows it (issue #154, PR #156 review round 3).

    A repo id is not a dir on disk, but the load resolves a snapshot in the Hub cache. The record names which side
    it read: the dir the run named, the cache entry the run resolved, or nothing when no entry was there. A record
    that names a file for a repo id it never resolved reads as a reading the run did not take.
    """
    path = Path(source)
    if path.is_dir():
        return path, "the dir the run named"
    try:
        import huggingface_hub

        # The library resolves the cache location it uses (HF_HUB_CACHE, HF_HOME and the legacy setting), and the
        # ref the run named to the snapshot the load read. A hand-built path in the default home dir can name a
        # stale entry while the loader read another cache, and a branch or tag names several snapshots (issue #154,
        # PR #156 review round 4). `local_files_only` keeps this a reading of what the run already has.
        resolved = Path(huggingface_hub.snapshot_download(str(source), revision=revision, local_files_only=True))
    except Exception as exc:  # noqa: BLE001 - a snapshot the cache cannot answer is a result to record
        return None, (f"the run named a repo id ({source}), and the cache could not answer the snapshot the load "
                      f"read ({type(exc).__name__}: {exc})")
    return resolved, f"the cache entry the loader resolved for the repo id the run named ({resolved.name})"


def largest_shard_file(source: Any, revision: str | None = None) -> dict[str, Any] | None:
    """The largest single file the load reads (issue #154).

    A shard file is not the unit the device map moves: the device map assigns modules, and a shard can carry tensors
    for several modules. The size is read from the files the run resolved, not from the index's total, because the
    total is spread over files (issue #154, PR #156 review round 2).
    """
    path, read_from = shard_source_dir(source, revision)
    if path is None:
        return None
    # The files are the ones the loader selected, in the order the loader picks them: a single weight file first,
    # then an index that names shards. A dir can hold both, and the record must name the file the load actually
    # resolved to, not the one an unused index lists (issue #154, PR #156 review round 6). Both checkpoint formats
    # the loader supports are read: safetensors and pytorch.
    selected, selected_from = [], ""
    for name, kind in (("model.safetensors", "single"), ("model.safetensors.index.json", "index"),
                       ("pytorch_model.bin", "single"), ("pytorch_model.bin.index.json", "index")):
        entry = path / name
        if not entry.is_file():
            continue
        if kind == "single":
            selected, selected_from = [entry], f"the single weight file the loader resolves to first ({name})"
            break
        try:
            weight_map = json.loads(entry.read_text(encoding="utf-8")).get("weight_map") or {}
        except (OSError, ValueError):
            # An index the run cannot read is named as a reading that failed, not as a stop. The loader would have
            # taken a single weight file before it, so an unreadable unused index must not end the run (issue #154,
            # PR #156 review round 6).
            continue
        if weight_map:
            selected = [path / n for n in sorted(set(weight_map.values()))]
            selected_from = f"the index the run read ({name})"
            break
    if not selected:
        return None
    sizes = [(f.name, f.stat().st_size) for f in selected if f.is_file()]
    if not sizes:
        return None
    name, size = max(sizes, key=lambda row: row[1])
    return {"file": name, "size_bytes": int(size), "files_read": len(sizes),
            "read_from": f"the file sizes on {read_from}, selected by {selected_from}",
            "is_not_the_unit_the_device_map_moves": ("a shard file can carry tensors for several modules, and the "
                                                     "device map assigns modules, not files (issue #154, PR #156 "
                                                     "review round 2)")}


def max_memory_for_load() -> dict[Any, Any] | None:
    """The memory cap this load can be read under, or None when the environment names no budget (issue #83).

    `ABULATOR_MAX_MEMORY` is read at the moment of the load, not once for the run. On a GPU the budget is not the
    same number at every load: a second model load on one card over-commits it, so the GPU side is capped to what
    is left after the model loaded before it, with headroom for activations. Two loads on the same card therefore
    get two different caps, and a record that names one number for both would name a budget neither load was read
    under (issue #83).

    The cap is not the request. A run that asks for 20GiB on a card with 12GiB free is read under 12GiB minus the
    headroom, so the record has to carry the value the load actually used.

    Each GPU key is capped on its own card (issue #83, PR #117 review round 1). The env names budgets per device
    index, so reading one card's free memory for every index gives GPU 1 a cap decided on GPU 0: after the base
    filled GPU 0, a card that is free can be handed a cap smaller than its own, or a negative one, and the load
    offloads to CPU or fails for no reason the card explains. A card with nothing left contributes 0, which the
    record reads as "this card holds nothing", not as a budget it was asked to hold.
    """
    return max_memory_parts()[0]


def cap_record(device: Any, cap: dict[Any, Any] | None, *, loaded: bool,
               parts: dict[str, Any] | None = None,
               largest_shard: dict[str, Any] | None = None) -> dict[str, Any]:
    """What one side was read under, and whether the cap could constrain that read (issue #83, PR #117 review
    rounds 1 and 2).

    `max_memory` is a device-map input. It decides where modules go only when the device map is inferred, which is
    what `--device auto` asks for. A device named as it is — `cuda`, `cuda:1`, `cpu` — puts the whole model on that
    device, and the number the environment named did not constrain the load. A record that prints the number for
    an explicit device reads as a cap the measurement was taken under, when the model can still pass it.

    A call that loaded no model cannot have been read under a cap, even when the environment names a budget. The
    skipped case is named apart from the unset one, so the record does not claim that the environment named nothing
    when it named something this call never used (issue #83, PR #117 review round 2). An empty budget is read the
    same way the loader reads it: an empty dict is no cap, and the loader fell back to its own default limits
    (issue #83, PR #117 review round 2). That explanation belongs to an inferred device map only. An explicit
    device places the whole model there, so for that side the record says that no cap was read, not that the load
    was bounded by a default limit (issue #83, PR #117 review round 3).

    The dtype is not part of this. A cap moves modules off a card; it does not quantize them (docs/evaluation.md
    3.2 [1]).
    """
    if loaded and not isinstance(device, dict):
        # The offload retry run.sh makes loads a named card through an inferred map (issue #1349), so the record
        # names the map and the budget the load used, not the device the call named (PR #1352 agy review round 2).
        from .cuda_oom import (FALLBACK_CPU_FRACTION, GPU_ONLY_BUDGET_RECORD, _INFERRED_MAPS, _fallback_gpu_fraction,
                               gpu_only_requested, offload_fallback_reason, plan_load)

        if offload_fallback_reason():
            requested = dict(cap or {})
            device, cap, _gpu_only = plan_load(device, cap)
            if cap:
                # Both the host and GPU sides were bounded by the memory left at the load, which the model has used
                # since, so the record names the rule and the request instead of numbers read again now (PR #1352
                # codex review rounds 9 and 12, agy review round 12).
                recorded = dict(cap)
                if "cpu" in recorded and requested.get("cpu") is not None:
                    recorded["cpu"] = (f"the smaller of {requested['cpu']} and {FALLBACK_CPU_FRACTION} of the host "
                                       "memory left at the load")
                if torch.cuda.is_available():
                    room = 1 - _fallback_gpu_fraction()
                    for key in list(recorded):
                        if isinstance(key, int) and key in requested:
                            recorded[key] = (f"the smaller of {requested[key]} and the card's free memory at the load "
                                             f"less {room:g} of the card (at least 0)")
                cap = recorded
        elif gpu_only_requested() and not cap and str(device) in _INFERRED_MAPS and torch.cuda.is_available():
            # The first attempt loaded under a budget it set from the cards (issue #1349), not under none.
            cap = dict(GPU_ONLY_BUDGET_RECORD)
    inferred = isinstance(device, dict) or str(device) in ("auto", "balanced", "balanced_low_0", "sequential")
    # The loader passes `max_memory` only when the dict is non-empty, so an empty budget is not a cap. The record
    # has to read it the same way the load did (issue #83, PR #117 review round 2).
    if not loaded:
        reason = ("this call loaded no model, so no cap was applied here. The budget the environment names is not a "
                  "cap this measurement was read under")
    elif inferred:
        reason = ("the device map was inferred, so the cap decided where the modules went" if cap else
                  "the device map was inferred, but the environment named no cap or named an empty one, so the load "
                  "used the loader's own default limits")
    else:
        reason = ("the device was named as it is, so the whole model went to that device. "
                  + ("The number the environment named did not decide where the modules went." if cap else
                     "Nothing was inferred here, so no cap was read for this load."))
    row = {"device": device, "max_memory": cap,
           "cap_enforced_by_the_device_map": bool(loaded and cap and inferred), "reason": reason}
    if parts is not None:
        # The cap is the weight budget. The headroom named apart from it is the amount held outside the budget, so
        # the number printed as `max_memory` is not the amount the run keeps for one pass (issue #154).
        row["weight_budget_parts"] = parts
        row["note"] = ("the number named as `max_memory` is the weight budget. Activations are held outside it, so "
                       "the headroom named apart is not part of the budget the load was read under (issue #154)")
    if largest_shard is not None:
        row["largest_shard_file"] = largest_shard
        # A shard file is assigned as a unit, so a file larger than a device's weight budget cannot fit inside that
        # budget. The record does not say which device the file went to: a shard can carry tensors for several
        # devices or none, and the placement is not read here. The enforcement flag stays the device map's own
        # reading, and the two numbers are named apart (issue #154, PR #156 review round 1).
        if loaded and inferred and parts and parts.get("per_device"):
            smaller, bigger, equal, not_compared = [], [], [], []
            for k, entry in parts.get("per_device", {}).items():
                budget = entry.get("weight_budget_used")
                if isinstance(budget, int):
                    if budget < largest_shard["size_bytes"]:
                        smaller.append(str(k))
                    elif budget > largest_shard["size_bytes"]:
                        bigger.append(str(k))
                    else:
                        equal.append(str(k))
                else:
                    # A budget the record cannot read as a number is not a budget the file was compared against.
                    not_compared.append(str(k))
            named = []
            if smaller:
                named.append(f"the file is bigger than the weight budget for {', '.join(smaller)}")
            if bigger:
                named.append(f"the file fits inside the weight budget for {', '.join(bigger)}")
            if equal:
                named.append(f"the file equals the weight budget for {', '.join(equal)}")
            if not_compared:
                named.append(f"{', '.join(not_compared)} names a budget the record cannot compare as a number")
            if not named:
                named.append("no budget was read, so the file was not compared")
            row["shard_note"] = (
                f"the largest shard file ({largest_shard['file']}, {largest_shard['size_bytes']} B) is a file size, "
                "not a unit the device map moves: a shard can carry tensors for several modules, so the record "
                "does not claim which device the file went to. " + "; ".join(named) +
                ". Only the budgets the record read as numbers are named here (issue #154, PR #156 review round 3).")
    return row


# Model types registered under `AutoModelForImageTextToText` rather than `AutoModelForCausalLM` (issue #1378;
# generic auto-detection across model classes is tracked in issue #1377).
_IMAGE_TEXT_TO_TEXT_MODEL_TYPES = frozenset({"muse_glimmer"})


def _auto_model_loader_for_config(config: Any) -> tuple[Any, str]:
    """Select the transformers AutoModel class for `config` (issue #1378)."""
    model_type = (getattr(config, "model_type", "") or "").lower()
    if model_type in _IMAGE_TEXT_TO_TEXT_MODEL_TYPES:
        mapping = getattr(AutoModelForCausalLM, "_model_mapping", None)
        if mapping is None or type(config) not in mapping:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText, "AutoModelForImageTextToText"
    return AutoModelForCausalLM, "AutoModelForCausalLM"


def _auto_model_loader_for_path(
    source: Path | str,
    revision: str | None = None,
    *,
    trust_remote_code: bool | None = None,
) -> tuple[Any, str]:
    """Best-effort AutoModel loader selection for a local artifact or Hub source."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(
            str(source), revision=revision, **_trust_remote_code_kwargs(trust_remote_code)
        )
    except Exception:  # noqa: BLE001 - fall back to AutoModelForCausalLM for mocked/minimal test paths
        return AutoModelForCausalLM, "AutoModelForCausalLM"
    return _auto_model_loader_for_config(cfg)


def load_artifact_model(source: Path | str, *, device: str, dtype: torch.dtype = BF16,
                        max_memory: dict[Any, Any] | None = None,
                        trust_remote_code: bool | None = None) -> tuple[Any, dict[Any, Any] | None]:
    """Load a saved artifact as it stands, under the cap this load can be read under (issue #83).

    The artifact is only read when it is whole (issue #26). A run that reads the base under a cap and the saved
    artifact through `from_pretrained` without one puts the second model by the loader's own assignment, so the
    same run measures under two budgets depending on whether `--save` was used (issue #83). bf16 stays bf16: the
    cap moves modules off the card, it does not quantize them (docs/evaluation.md 3.2 [1]).

    The cap decides where modules go only when the device map is inferred. A device named as it is puts the whole
    model there, and the caller has to record that the number did not constrain this load (`cap_record`, issue #83
    PR #117 review round 1).

    Returns the model and the cap it was given, so the caller can record the number the load used instead of the
    number the environment asked for.
    """
    artifact = Path(source)
    msg = check_message(artifact)
    if msg:
        raise RuntimeError(msg + " (issue #26)")
    from .cuda_oom import disk_offload_folder, load_checked, plan_load

    cap = max_memory if max_memory is not None else max_memory_for_load()
    # The GPU-only first attempt and the offload retry run.sh makes read here as on the base load (issue #1349, PR
    # #1352 agy review round 1).
    device, cap, gpu_only = plan_load(device, cap)
    kwargs: dict[str, Any] = {"device_map": device, "dtype": dtype}
    kwargs.update(_trust_remote_code_kwargs(trust_remote_code))
    if cap:
        kwargs["max_memory"] = cap
    if not gpu_only:
        folder = disk_offload_folder()
        if folder:
            kwargs["offload_folder"] = folder
    auto_cls, loader_name = _auto_model_loader_for_path(artifact, trust_remote_code=trust_remote_code)
    model = load_checked(lambda: auto_cls.from_pretrained(str(artifact), **kwargs), gpu_only)
    from .artifacts import resolve_custom_code_files, resolve_processor_files

    try:
        proc_files: dict[str, Path] | None = resolve_processor_files(
            artifact,
            allow_hub=(loader_name == "AutoModelForImageTextToText"),
            model_type=(getattr(getattr(model, "config", None), "model_type", "") or ""),
        )
    except Exception:  # noqa: BLE001
        proc_files = None
    try:
        custom_files: dict[str, Path] | None = resolve_custom_code_files(
            artifact,
            config=getattr(model, "config", None),
            allow_hub=False,
        )
    except Exception:  # noqa: BLE001
        custom_files = None
    try:
        model._ablator_loader_class = loader_name
        model._ablator_source = str(artifact)
        model._ablator_revision = None
        if proc_files is not None:
            model._ablator_processor_files = proc_files
        if custom_files is not None:
            model._ablator_custom_code_files = custom_files
    except AttributeError:
        pass
    model.eval()
    return model, cap


def pad_token_record(tokenizer: Any) -> dict[str, Any]:
    """Give a tokenizer with no pad token its eos token as the pad, once, and say which one it was (issue #185).

    Llama and Mistral tokenizers ship no pad token, and every batched call that pads (`padding=True`) raises on
    them. The batches are left-padded and read under the attention mask, so the pad's id is never read as text;
    eos is the token `generate` already fills with. The record names whether the pad is the tokenizer's own or
    the eos this call assigned, so a run on such a model reads as one that padded with eos.
    """
    # The first answer is kept on the tokenizer: once eos is assigned the tokenizer has a pad, and a second call
    # would otherwise name the pad as the tokenizer's own.
    known = getattr(tokenizer, "_ablator_padding", None)
    if known is not None:
        return dict(known)
    if getattr(tokenizer, "pad_token", None) is not None:
        record = {"pad_token": tokenizer.pad_token, "pad_token_id": getattr(tokenizer, "pad_token_id", None),
                  "pad_token_named_by": "the tokenizer"}
    elif getattr(tokenizer, "eos_token", None) is None:
        record = {"pad_token": None, "pad_token_id": None,
                  "pad_token_named_by": "nothing: the tokenizer names neither a pad nor an eos token, so a batch "
                                        "that pads cannot be built"}
    else:
        tokenizer.pad_token = tokenizer.eos_token
        record = {"pad_token": tokenizer.pad_token, "pad_token_id": getattr(tokenizer, "pad_token_id", None),
                  "pad_token_named_by": "the eos token, assigned by the loader because the tokenizer names no pad"}
    try:
        tokenizer._ablator_padding = dict(record)
    except AttributeError:  # a tokenizer that takes no new attribute still pads with the token set above
        pass
    return record


def load_tokenizer(source: str, revision: str | None = None, *, trust_remote_code: bool | None = None):
    """The tokenizer every load reads, with its pad set, read without the weights (issue #957)."""
    # A local artifact is only read when it is whole: a half-written directory fails here as the
    # file that is short, not as a JSON parse error inside the tokenizer (issue #26).
    artifact = Path(source)
    if artifact.is_dir():
        msg = check_message(artifact)
        if msg:
            raise RuntimeError(msg + " (issue #26)")
    tokenizer = AutoTokenizer.from_pretrained(
        source, revision=revision, **_trust_remote_code_kwargs(trust_remote_code)
    )
    # The pad is set before any batch is built, so every step that pads reads the same one (issue #185).
    pad_token_record(tokenizer)
    return tokenizer


class ConfigOnlyModel:
    """The model's config, standing in for the model until its weights are loaded (issue #957).

    A run that reads its generations on a server it releases before the weights load has only the config until then.
    Anything but `config` is refused, so a reading that needs the weights cannot run on the stand-in by mistake.
    """

    def __init__(self, config):
        self.config = config

    def __getattr__(self, name):
        raise AttributeError(f"the model's weights are not loaded yet, so `{name}` cannot be read: only its config is "
                             "held until the generation server is released (issue #957)")


def causal_lm_config(config):
    """The config `AutoModelForCausalLM` hands the model it loads from this one (issue #999).

    For a composite model whose causal-LM class reads the text config (a VLM such as `qwen3_5_moe`), transformers
    swaps the config for `get_text_config()` before it builds the model, so the loaded model's `config` is the text
    block. The stand-in reads the same config, so the layer count, where it was named and the residual streams are
    read from the config the loaded model holds, whether or not the server is released first. A config the mapping
    names no class for is kept as it is."""
    from transformers import AutoModelForCausalLM

    try:
        from transformers.models.auto.auto_factory import _get_model_class

        model_class = _get_model_class(config, AutoModelForCausalLM._model_mapping)
    except (ImportError, KeyError, ValueError):
        return config
    text_config_class = (getattr(config, "sub_configs", None) or {}).get("text_config")
    if text_config_class is not None and getattr(model_class, "config_class", None) == text_config_class:
        return config.get_text_config()
    return config


def load_config_only(
    source: str, revision: str | None = None, *, trust_remote_code: bool | None = None
) -> ConfigOnlyModel:
    from transformers import AutoConfig

    return ConfigOnlyModel(
        causal_lm_config(
            AutoConfig.from_pretrained(source, revision=revision, **_trust_remote_code_kwargs(trust_remote_code))
        )
    )


PIN_OFFLOADED_ENV = "ABULATOR_PIN_OFFLOADED"


def _offloaded_state_dicts(model) -> tuple[list[dict], list[dict], int]:
    """The dicts in RAM the offload hooks read a CPU-offloaded module's weights from, each once: the loaders'
    `state_dict`s, the plain maps the hooks hold over them, and the number of entries the hooks read from disk
    instead (issue #957).

    accelerate keeps a CPU-offloaded module's parameters on `meta` and hands each forward the tensors in its hook's
    map: a prefixed view over one loader whose `state_dict` holds the CPU tensors of every offloaded module (or
    over a plain dict, as `accelerate.cpu_offload` builds it). An edit
    puts a plain dict over that view (`edit.weights._plain_weights_map`) holding the very tensors it took from the
    loader, so a map and a loader can name one tensor. Disk-offloaded entries live in the loader's index and are read
    from their files per lookup, so they are counted and left as they are.
    """
    states, maps, seen, on_disk = [], [], set(), 0
    for module in model.modules():
        weights_map = getattr(getattr(module, "_hf_hook", None), "weights_map", None)
        if weights_map is None:
            continue
        if isinstance(weights_map, dict):
            if id(weights_map) not in seen:
                seen.add(id(weights_map))
                maps.append(weights_map)
            weights_map = getattr(weights_map, "base", None)  # the loader's view an edit's overlay reads through
        # The view reads a loader (a `device_map` load) or the dict `accelerate.cpu_offload` hands it.
        loader = getattr(weights_map, "dataset", None)
        state = loader if isinstance(loader, dict) else getattr(loader, "state_dict", None)
        if isinstance(state, dict) and id(state) not in seen:
            seen.add(id(state))
            states.append(state)
            if state is not loader:
                on_disk += len(getattr(loader, "index", None) or {})
    return states, maps, on_disk


# The allocator settings that change how a pinned allocation is sized (issue #980): torch rounds each one up to the
# next power of two unless `pinned_max_round_threshold` or `pinned_max_cached_size` is set under it.
PINNED_ROUNDING_KEYS = ("pinned_max_round_threshold", "pinned_max_cached_size", "pinned_use_cuda_host_register")
ALLOC_CONF_ENVS = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")


def pinned_allocation_bytes(nbytes: int) -> int:
    """What the caching host allocator takes for a pin of `nbytes` under torch's default settings: the next power of
    two (issue #980, `ATen/core/CachingHostAllocator.h`, `PowerOf2Ceil`)."""
    n = int(nbytes)
    return 1 << (n - 1).bit_length() if n > 1 else n


def pinned_rounding_settings(environ) -> dict[str, str]:
    """The allocator settings the environment names that bear on how a pin is sized (issue #980)."""
    named = {}
    for env in ALLOC_CONF_ENVS:
        for part in str(environ.get(env, "") or "").split(","):
            key, _, value = part.partition(":")
            if key.strip() in PINNED_ROUNDING_KEYS:
                named[f"{env}:{key.strip()}"] = value.strip()
    return named


def _cgroup_mounts(mountinfo: Path) -> dict[str, tuple[str, Path]]:
    """Where each cgroup hierarchy is mounted, as `/proc/self/mountinfo` names it: `v2`, or `memory` for the v1
    memory controller, to the mount's root inside the hierarchy and its mount point (review round 2)."""
    mounts: dict[str, tuple[str, Path]] = {}
    try:
        lines = mountinfo.read_text(encoding="utf-8").splitlines()
    except OSError:
        return mounts
    for line in lines:
        head, sep, tail = line.partition(" - ")
        fields, after = head.split(), tail.split()
        if not sep or len(fields) < 5 or len(after) < 3:
            continue
        root, point = fields[3], Path(fields[4].replace("\\040", " "))
        if after[0] == "cgroup2":
            mounts.setdefault("v2", (root, point))
        elif after[0] == "cgroup" and "memory" in after[2].split(","):
            mounts.setdefault("memory", (root, point))
    return mounts


def _cgroup_stat(path: Path, key: str) -> int:
    """One value of a cgroup's `memory.stat`, 0 where it cannot be read (review round 6)."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(" ")
            if name == key:
                return int(value.strip())
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_dir(path: str, mount: tuple[str, Path] | None, fallback: Path) -> tuple[Path, Path]:
    """The directory a `/proc/self/cgroup` path names, and the directory the walk up stops at: read against the
    mount's root when the mount is known, so a hierarchy mounted from below its root is read where it is mounted
    (review round 2)."""
    if mount is None:
        return fallback / path.strip().lstrip("/"), fallback
    root, point = mount
    rel = path.strip()
    root = root.rstrip("/")
    if root and (rel == root or rel.startswith(root + "/")):
        rel = rel[len(root):]
    return point / rel.lstrip("/"), point


def host_memory_headroom(*, meminfo: Path = Path("/proc/meminfo"), cgroup_root: Path = Path("/sys/fs/cgroup"),
                         self_cgroup: Path = Path("/proc/self/cgroup"),
                         mountinfo: Path = Path("/proc/self/mountinfo")) -> dict[str, Any]:
    """The host memory a pin may still take: the kernel's MemAvailable, and under a cgroup limit the least room any
    limit on the way up leaves (the limit less the usage, with the inactive file cache the usage counts read as room)
    (issue #980). A value that cannot be read is
    None, and the smaller of the two that were read is the headroom."""
    available = None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            if key.strip() == "MemAvailable":
                available = int(rest.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        available = None
    cgroup_room = None
    limited_by = None
    try:
        lines = self_cgroup.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    # cgroup v2 names one unified path (`0::/path`), cgroup v1 a path per controller (`N:memory:/path`) (review
    # round 1); each limit on the way up is read, and the tightest is the room.
    mounts = _cgroup_mounts(mountinfo)
    places = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        if parts[0] == "0" and parts[1] == "":
            places.append((*_cgroup_dir(parts[2], mounts.get("v2"), cgroup_root), "memory.max", "memory.current"))
        elif "memory" in parts[1].split(","):
            places.append((*_cgroup_dir(parts[2], mounts.get("memory"), cgroup_root / "memory"),
                           "memory.limit_in_bytes", "memory.usage_in_bytes"))
    for here, base, limit_file, usage_file in places:
        root = base.resolve()
        here = here.resolve()
        # The inactive file cache the usage counts is reclaimed before the limit is hit, so it is room too (review
        # round 6); the active file cache, mapped weights among it, is not read as room.
        reclaimable_key = "inactive_file" if limit_file == "memory.max" else "total_inactive_file"
        while True:
            try:
                limit = (here / limit_file).read_text(encoding="utf-8").strip()
                used = int((here / usage_file).read_text(encoding="utf-8").strip())
                # v2 writes `max` for no limit, v1 a number near 2**63
                if limit != "max" and int(limit) < (1 << 62):
                    room = max(0, int(limit) - used + _cgroup_stat(here / "memory.stat", reclaimable_key))
                    if cgroup_room is None or room < cgroup_room:
                        cgroup_room, limited_by = room, str(here)
            except (OSError, ValueError):
                pass
            if here == root or root not in here.parents:
                break
            here = here.parent
    read = [v for v in (available, cgroup_room) if v is not None]
    return {"mem_available_bytes": available, "cgroup_room_bytes": cgroup_room, "cgroup_limited_by": limited_by,
            "headroom_bytes": min(read) if read else None}


def pin_offloaded_weights(model, *, environ=None, cuda_available=None, pin=None, clock=None,
                          headroom=None) -> dict[str, Any]:
    """Put the weights of the CPU-offloaded modules in page-locked memory when the environment asks, and say what was
    done (issue #957).

    With `device_map="auto"` a module placed on the CPU has its weights copied to the card on every forward, so an
    offloaded generation spends most of each step on that copy. A copy from page-locked memory is faster than one
    from pageable memory: on ws2-arc (A6000, Qwen/Qwen3.6-35B-A3B with 27 of 44 modules offloaded) a generation step
    went from 3.4 s to 2.4 s at batch 32. The tensors are the same bytes in another kind of host memory, so the
    weights and what is generated on them do not change; only the time does.

    `ABULATOR_PIN_OFFLOADED=1` asks for it. It is not done otherwise, because page-locked memory is taken from the
    host's RAM and cannot be swapped out. The weights are copied one storage at a time, and every entry that read a
    storage reads the same place in its pinned copy, so tied weights and views into one buffer stay tied (PR #960
    review round 1). A pin that fails part way (the host refuses more page-locked memory) leaves the rest pageable
    and the record names how far it got; the run goes on as it would have without the pin.

    The allocator rounds each pinned storage up to a power of two, so the record names what the pin takes beside the
    bytes it holds (issue #980). Before each storage the room the host and any cgroup limit leave is read (`headroom`,
    a callable for tests), and the pin stops at the first storage that does not fit: a limit can stop the process
    before the allocator reports an error, and such a stop is not one the run can read and go on from.
    """
    environ = os.environ if environ is None else environ
    requested = environ.get(PIN_OFFLOADED_ENV, "")
    record: dict[str, Any] = {"requested_by": f"the environment ({PIN_OFFLOADED_ENV}={requested!r})"
                              if requested else f"no one: the environment did not set {PIN_OFFLOADED_ENV}",
                              "pinned": False}
    if requested not in ("", "0", "1"):
        raise SystemExit(f"REFUSED: {PIN_OFFLOADED_ENV}={requested!r}; give 1 to pin the offloaded weights or 0 to "
                         "leave them (issue #957)")
    if requested != "1":
        model._ablator_offload_pin = record
        return record
    if not (torch.cuda.is_available() if cuda_available is None else cuda_available):
        record["reason"] = "no CUDA device: page-locked memory is a CUDA allocation, so nothing was pinned"
        model._ablator_offload_pin = record
        return record
    import time

    pin = pin or (lambda t: t.pin_memory())
    clock = clock or time.monotonic
    start = clock()
    states, maps, on_disk = _offloaded_state_dicts(model)
    # Every entry that reads a pageable storage, grouped by the storage, so all of them are moved to the pinned copy
    # together: entries that share one storage (tied weights, views into one buffer, an edit's map naming the
    # loader's tensor) keep sharing it, and a pin that stops part way leaves no group half moved (PR #960 review
    # rounds 1 and 2).
    groups: dict[int, list[tuple[dict, Any]]] = {}
    already: set[int] = set()
    for d in states + maps:
        for key in list(dict.keys(d)):
            value = dict.__getitem__(d, key)
            if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
                continue
            if value.is_pinned():
                already.add(id(value))
                continue
            groups.setdefault(value.untyped_storage().data_ptr(), []).append((d, key))
    # This frame holds no tensor past here, so the reading of who holds a storage counts the maps alone (review
    # round 1).
    value = None
    # What the pin takes, by the allocator's rounding (issue #980).
    sizes = [dict.__getitem__(*entries[0]).untyped_storage().nbytes() for entries in groups.values()]
    rounding = pinned_rounding_settings(environ)
    record["allocation"] = {
        "bytes_to_pin": sum(sizes),
        "bytes_allocated_estimate": sum(pinned_allocation_bytes(n) for n in sizes),
        "estimate_read_as": ("each storage rounded up to the next power of two, the caching host allocator's default"
                             if not rounding else
                             "each storage rounded up to the next power of two, an upper bound: the environment names "
                             "allocator settings that can leave a size unrounded"),
        "allocator_settings_named": rounding,
        "room_read_as": ("before each storage, the host's room (MemAvailable, and the room the tightest cgroup limit "
                         "leaves) is read again; a storage whose allocation does not fit stops the pin there"),
    }
    read_room = headroom or host_memory_headroom
    room_stop = None
    pinned_bytes = allocated_bytes = tensors = storages = entries_moved = 0
    error = None
    for entries in groups.values():
        first = dict.__getitem__(*entries[0])
        storage = first.untyped_storage()
        # The room is read where the memory is, before each storage: what an earlier copy freed, or the allocator
        # kept, is in the reading, so no estimate of either is needed (review rounds 1 to 4). A pin a limit would
        # stop is not begun: a limit can kill the process before the allocator reports an error.
        # The pageable copy is already in the reading, so only the new allocation has to fit (review round 5).
        need = pinned_allocation_bytes(storage.nbytes())
        room = read_room()
        if room.get("headroom_bytes") is not None and need > int(room["headroom_bytes"]):
            room_stop = {"needed_bytes": need, "room": room}
            break
        try:
            pinned_storage = pin(torch.empty(0, dtype=torch.uint8).set_(storage)).untyped_storage()
        except RuntimeError as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        views: dict[int, torch.Tensor] = {}  # one new tensor per old tensor, so an object two maps named stays one
        for d, key in entries:
            value = dict.__getitem__(d, key)
            if id(value) not in views:
                views[id(value)] = torch.empty(0, dtype=value.dtype).set_(
                    pinned_storage, value.storage_offset(), value.size(), value.stride())
                tensors += 1
            d[key] = views[id(value)]
            entries_moved += 1
        storages += 1
        pinned_bytes += storage.nbytes()
        allocated_bytes += pinned_allocation_bytes(storage.nbytes())
        del first, storage, value, views
    dicts = states + maps
    # `bytes_pinned` is what the pinned storages hold; `bytes_allocated_estimate` is what the allocator takes for
    # them by its default rounding, an estimate read as `allocation.estimate_read_as` says (issue #980, review round
    # 1).
    record.update({"pinned": tensors > 0 or bool(already), "tensors_pinned": tensors, "bytes_pinned": pinned_bytes,
                   "bytes_allocated_estimate": allocated_bytes,
                   "storages_pinned": storages, "map_entries_moved": entries_moved,
                   "tensors_already_pinned": len(already), "maps_read": len(dicts),
                   "disk_offloaded_entries_left_pageable": on_disk, "seconds": round(clock() - start, 3),
                   "stopped_by": error or ("the host's room (issue #980)" if room_stop else None),
                   "stopped_for_room": room_stop})
    if not dicts:
        record["reason"] = "no module was offloaded to the CPU, so there was nothing to pin"
    elif room_stop:
        record["reason"] = (f"the next storage needed {room_stop['needed_bytes']} bytes (its allocation) and the host had {room_stop['room'].get('headroom_bytes')} "
                            "left, so page-locked memory, which cannot be swapped out, was not taken for it; it and "
                            "the tensors not reached stay pageable (issue #980)")
    elif error:
        record["reason"] = ("the host refused more page-locked memory part way; the tensors not reached stay "
                            "pageable and are read the way an unpinned run reads them")
    if tensors > 0 or bool(already):
        from .expert_offload import patch_offload_hooks

        patch_offload_hooks(model)
    model._ablator_offload_pin = record
    return record


def offload_pin_record(model) -> dict[str, Any] | None:
    """The pin record `pin_offloaded_weights` left on the model, or None when it was not asked of this model."""
    return getattr(model, "_ablator_offload_pin", None)


# The tensor names a quantized checkpoint carries beside its weights: the block scales of finegrained FP8
# (`weight_scale_inv`), the per-tensor scales of compressed-tensors and FBGEMM (`weight_scale`, `input_scale`), and the
# packed weights and zero points of GPTQ and AWQ (`qweight`, `qzeros`, `scales`) (issue #965).
QUANTIZED_TENSOR_SUFFIXES = ("weight_scale_inv", "weight_scale", "input_scale", "qweight", "qzeros", ".scales")


def quantization_named_by(config: Any) -> str | None:
    """Where a config names a quantization, or None (issue #965).

    The config is read as transformers reads it: `quantization_config` at the top, or in a nested block (`text_config`)
    of a multimodal config. A config object is read through its dict.
    """
    if config is None:
        return None
    if not isinstance(config, dict):
        to_dict = getattr(config, "to_dict", None)
        config = to_dict() if callable(to_dict) else {}
    if config.get("quantization_config"):
        method = (config["quantization_config"] or {}).get("quant_method") if isinstance(
            config["quantization_config"], dict) else None
        return f"config.json's quantization_config ({method or 'method not named'})"
    for key, value in config.items():
        if isinstance(value, dict) and value.get("quantization_config"):
            return f"config.json's {key}.quantization_config"
    return None


def checkpoint_dir(source: str, revision: str | None = None) -> Path | None:
    """The directory the checkpoint's files are read from: the path itself, or the Hub cache's snapshot when the files
    are there already, or None (issue #965)."""
    if Path(source).is_dir():
        return Path(source)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(source, revision=revision, local_files_only=True))
    except Exception:  # noqa: BLE001 - nothing in the cache is read as nothing to check
        return None


def quantized_files(source: str, revision: str | None = None) -> str | None:
    """Where the checkpoint's files name a quantization: a scale or packed tensor, or a projection weight stored as
    float8 or integers, read from the headers (issue #965, PR review round 1). A checkpoint whose config names no
    quantization loads its float8 values cast to BF16, without their scales."""
    from .shard_export import quantized_checkpoint, quantized_dtype, shard_map

    where = checkpoint_dir(source, revision)
    if where is None:
        return None
    try:
        mapping, _, pickle_shards = shard_map(where)
    except Exception:  # noqa: BLE001 - files that cannot be listed are left to the load, which names them
        return None
    found = quantized_checkpoint(where, mapping) if mapping else None
    if found:
        return found
    # A pickled checkpoint (`pytorch_model.bin`, or the shards an index names) has no header, so its state dict is
    # read memory-mapped, which reads the names and dtypes without the values (PR review rounds 2 and 3).
    pickled = sorted(set(pickle_shards) | {shard for shard in mapping.values() if shard.endswith(".bin")})
    for shard in pickled:
        try:
            state = torch.load(where / shard, map_location="cpu", mmap=True, weights_only=True)
        except Exception:  # noqa: BLE001 - a legacy file cannot be memory-mapped
            # The legacy serialization is read onto the meta device, which keeps the names and dtypes and drops the
            # values (PR review round 4).
            try:
                state = torch.load(where / shard, map_location="meta", weights_only=True)
            except Exception:  # noqa: BLE001 - a file that cannot be read at all is left to the load
                continue
        for name, tensor in state.items():
            if name.endswith(QUANTIZED_TENSOR_SUFFIXES):
                return f"the checkpoint holds {name}, a quantization tensor"
            if isinstance(tensor, torch.Tensor) and quantized_dtype(name, str(tensor.dtype)):
                return f"{name} is stored as {tensor.dtype}"
    return None


def refuse_quantized(source: str, named_by: str) -> None:
    """Stop on a quantized checkpoint: the edit reads the weights, and a quantized tensor is not them (issue #965)."""
    raise ValueError(f"{source} is a quantized checkpoint ({named_by}). Ablator reads and edits the BF16 weights: a "
                     "projection on the quantized values ignores the scales they are stored with, so the direction "
                     "stays in the weights the run writes as edited. Pass the unquantized checkpoint (issue #965)")


def load_model_and_tokenizer(
    source: str,
    revision: str | None = None,
    *,
    dtype: torch.dtype = BF16,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_memory: dict[Any, Any] | None = None,
    trust_remote_code: bool | None = None,
):
    """Load the model in BF16 (never quantized: we must not evaluate the quantizer).

    A checkpoint whose config names a quantization is refused before its weights load: transformers would load it in
    that quantization, whatever dtype is asked for (issue #965).
    """
    from transformers import AutoConfig

    trc_kwargs = _trust_remote_code_kwargs(trust_remote_code)
    # The tokenizer is read first: it checks the artifact's files, so a partial artifact is named as the short file
    # rather than as the config's parse error.
    tokenizer = load_tokenizer(source, revision, trust_remote_code=trust_remote_code)
    config = AutoConfig.from_pretrained(source, revision=revision, **trc_kwargs)
    named_by = quantization_named_by(config) or quantized_files(source, revision)
    if named_by:
        refuse_quantized(source, named_by)
    from .cuda_oom import disk_offload_folder, load_checked, plan_load

    cap = max_memory if max_memory is not None else max_memory_for_load()
    # The first attempt run.sh makes puts the whole model on the GPU, and its retry after a CUDA out of memory infers
    # an offloaded map on the card the call named (issue #1349).
    device, cap, gpu_only = plan_load(device, cap)
    kwargs: dict[str, Any] = {"device_map": device}
    kwargs.update(trc_kwargs)
    if cap:
        kwargs["max_memory"] = cap
    if not gpu_only:
        folder = disk_offload_folder()
        if folder:
            kwargs["offload_folder"] = folder
    auto_cls, loader_name = _auto_model_loader_for_config(config)
    model = load_checked(lambda: auto_cls.from_pretrained(
        source, revision=revision, dtype=dtype, **kwargs), gpu_only)
    from .artifacts import resolve_custom_code_files, resolve_processor_files

    # Pin processor resolution to the loaded model's resolved commit hash when available so mutable branches
    # cannot drift between weight load and processor-file fetch (PR #1379 codex review round 6).
    resolved_revision = getattr(getattr(model, "config", None), "_commit_hash", None) or revision
    # Best-effort prefetch of processor side files at load time so read-only commands (provenance, extract, eval)
    # still work offline when a model is cached without processor files; save_and_verify enforces completeness when
    # writing an artifact (PR #1379 codex and agy review round 4).
    try:
        proc_files: dict[str, Path] | None = resolve_processor_files(
            source,
            revision=resolved_revision,
            allow_hub=(loader_name == "AutoModelForImageTextToText"),
            model_type=(getattr(getattr(model, "config", None), "model_type", "") or ""),
        )
    except Exception:  # noqa: BLE001
        proc_files = None
    try:
        custom_files: dict[str, Path] | None = resolve_custom_code_files(
            source,
            revision=resolved_revision,
            config=getattr(model, "config", config),
            allow_hub=True,
        )
    except Exception:  # noqa: BLE001
        custom_files = None
    try:
        model._ablator_loader_class = loader_name
        model._ablator_source = str(source)
        model._ablator_revision = resolved_revision
        if proc_files is not None:
            model._ablator_processor_files = proc_files
        if custom_files is not None:
            model._ablator_custom_code_files = custom_files
    except AttributeError:
        pass
    model.eval()
    # A quantization the config did not name (a loader that quantizes on its own) is read on the model it loaded.
    # A Hub checkpoint's files are in the cache once the load read them, so they are read here too.
    named_by = quantization_named_by(getattr(model, "config", None)) or (
        "the loaded model's quantization_method" if getattr(model, "quantization_method", None) else None) or (
        None if Path(source).is_dir() else quantized_files(source, revision))
    if named_by:
        refuse_quantized(source, named_by)
    # The offloaded fused experts are read from pinned memory, the routed ones only, when the environment asks for
    # it (issue #763). Remaining offloaded AlignDevicesHooks are patched to avoid per-parameter empty_cache() stalls
    # (issue #1189). Startup diagnostics flag silent offload misconfigurations (issue #1196).
    from .expert_offload import (
        diagnose_offload_configuration,
        patch_offload_hooks,
        pin_offloaded_experts,
        requested_mode,
    )

    offload_mode = requested_mode()
    if offload_mode in ("pinned", "pageable"):
        model._ablator_expert_offload = pin_offloaded_experts(model, pin=(offload_mode == "pinned"))
        offload = model._ablator_expert_offload
        promoted_note = (
            f", promoted {offload['promoted_non_expert_modules']} non-expert modules "
            f"({offload['promoted_non_expert_bytes'] / 2**20:.1f} MiB) to resident"
            if offload.get("promoted_non_expert_modules")
            else ""
        )
        print(f"expert offload: {offload['modules']} fused expert modules ({offload['mode']}, "
              f"{offload['stored_bytes'] / 2**30:.2f} GiB), routed experts copied per forward"
              f"{promoted_note} (issue #763, #1071, #1189)")
    else:
        patch_offload_hooks(model)
    diagnose_offload_configuration(model)
    return model, tokenizer


def loader_record(model: Any, *, named_by: str,
                  named_class: str | None = None) -> dict[str, Any]:
    """The class the load resolved, named apart from the class the caller asked for (issue #153).

    A mapping can hand back a base model class. `AutoModelForCausalLM` resolved to `Qwen3_5Model` for `qwen3_5` on
    transformers 5.19.0, and that object has no head to produce logits. A record that names only the class the
    caller asked for would call a generation a reading, so the record names what the load resolved, who answered
    that name, and whether logits could be read from it.

    The caller has to name who answered, because the two answers are not one reading: the mapping answers for the
    environment's load, and a test's fake answers for the test. A record that calls a fake's class name the
    environment's answer cannot be read apart from a run that really resolved a class (issue #153).

    The head is read as the value the model answers, not as the name being there. A base model class inherits
    `get_output_embeddings` and answers `None` from it, so the method's existence says nothing about logits
    (issue #153, PR #155 review round 1).
    """
    requested = named_class if named_class is not None else (
        getattr(model, "_ablator_loader_class", None) or "AutoModelForCausalLM"
    )
    resolved = type(model).__name__
    head = getattr(model, "lm_head", None)
    reader = getattr(model, "get_output_embeddings", None)
    embedding = reader() if callable(reader) else None
    can_read = head is not None or embedding is not None
    return {"requested_class": requested, "resolved_class": resolved,
            "resolved_from": (named_by if resolved != requested else "the class the caller named"),
            "resolved_is_the_class_the_caller_named": resolved == requested,
            "lm_head_named": head is not None,
            "output_embedding_answered": embedding is not None,
            "logits_can_be_read": can_read,
            # How the offloaded experts were read (issue #763): None for accelerate's own hook.
            "expert_offload": getattr(model, "_ablator_expert_offload", None),
            "reason": (None if can_read else
                       "the resolved class has no output head, so no logits were read on this call. A rate cannot "
                       "be written as a property of the model when the load resolved a class that cannot produce "
                       "them")}


def unresolved_loader(*, named_by: str, reason: str,
                      named_class: str = "AutoModelForCausalLM") -> dict[str, Any]:
    """The record for a load that resolved no class at all (issue #153).

    A model_type with no entry in the mapping answers nothing, so there is no class name to record. The record says
    that no class was resolved instead of naming the class the caller asked for as the one the run loaded: a rate
    read on a run that resolved no class cannot be written as a property of the model. Nothing was read from an
    object here, so the head fields name no answer rather than a `False` the record could not have read (issue
    #153, PR #155 review round 6).
    """
    return {"requested_class": named_class, "resolved_class": None, "resolved_from": named_by,
            "resolved_is_the_class_the_caller_named": None, "lm_head_named": None,
            "output_embedding_answered": None, "logits_can_be_read": None, "reason": reason}


HASHED_SIDE_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "added_tokens.json", "chat_template.jinja", "chat_template.json",
                     "tokenizer.model", "vocab.json", "merges.txt", "vocab.txt", "spiece.model")

# The checkpoint transformers reads from a dir, in the order it prefers them: a safetensors checkpoint before a
# PyTorch one, and within a format the single file before the shards its index names (PR #360 review rounds 1
# and 2).
CHECKPOINT_ORDER = (("model.safetensors.index.json", "model.safetensors"),
                    ("pytorch_model.bin.index.json", "pytorch_model.bin"))


def loaded_weight_files(path: Path) -> list[Path]:
    """The weight files the load reads from the dir: the shards an index names, or the single checkpoint.

    A cache snapshot can hold both formats, or files an earlier call downloaded, so hashing every weight file would
    name files the load never read (PR #360 review round 1). A dir that holds neither form is read as it was
    before, every weight file it holds.
    """
    for index_name, single in CHECKPOINT_ORDER:
        # The single checkpoint is read before its index, as transformers reads a dir that holds both (PR #360
        # review round 2).
        if (path / single).is_file():
            return [path / single]
        index = path / index_name
        if index.is_file():
            # An index that cannot be read names no shard set, and another checkpoint in the dir is not the one the
            # load read, so the read fails here instead of falling through to it (PR #360 review round 3).
            try:
                shards = sorted(set((json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {})
                                    .values()))
            except ValueError as exc:
                raise OSError(f"the index {index_name} could not be parsed ({exc})") from exc
            if not shards:
                raise OSError(f"the index {index_name} names no shard")
            return [path / name for name in shards]
    return sorted(path.glob("*.safetensors")) + sorted(path.glob("*.bin"))


def dir_hashes(path: Path, tokenizer: Any = None) -> dict[str, Any]:
    """The content hash of the weight files the load reads and of the files the tokenizer and the template are
    read from.

    The tokenizer's own vocabulary files (`vocab_files_names`) are named with the fixed list, so a tokenizer read
    from `tokenizer.model` or `vocab.json` and `merges.txt` is identified by those bytes (PR #360 review round 1).
    """
    # Keyed by the path inside the dir, so two shards an index names in different subdirs under one basename are
    # both named (PR #360 review round 4). A file at the top keeps its bare name.
    wfiles = loaded_weight_files(path)
    if len(wfiles) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(wfiles))) as pool:
            wdigests = list(pool.map(_hash_file, wfiles))
    else:
        wdigests = [_hash_file(f) for f in wfiles]
    out: dict[str, Any] = {"weight_files": {f.relative_to(path).as_posix(): d
                                            for f, d in zip(wfiles, wdigests)}}
    names = list(HASHED_SIDE_FILES)
    vocab = getattr(tokenizer, "vocab_files_names", None)
    if isinstance(vocab, dict):
        names += [str(n) for n in vocab.values() if isinstance(n, str)]
    # A tokenizer with named templates reads each from `chat_templates/` (PR #360 review round 3).
    names += [f"chat_templates/{f.name}" for f in sorted((path / "chat_templates").glob("*.jinja"))]
    for name in dict.fromkeys(names):
        f = path / name
        if f.is_file():
            out.setdefault("file_hashes", {})[name] = _hash_file(f)
    return out


def collect(model_source: str, revision: str | None = None) -> dict[str, Any]:
    """Collect provenance facts for a base model without loading weights into memory."""
    path = Path(model_source)
    info: dict[str, Any] = {"source": model_source, "requested_revision": revision}

    if path.exists():
        info["revision"] = "local"
        info.update(dir_hashes(path))
    else:
        from huggingface_hub import HfApi

        api = HfApi()
        model_info = api.model_info(model_source, revision=revision)
        info["revision"] = model_info.sha
        info["weight_files"] = {}

    return info


def check_tokenizer_and_template(model, tokenizer, probe_prompt: str = "Hello") -> dict[str, Any]:
    """Verify the tokenizer/chat template behave; record template identity.

    The template is compared by its rendered token sequence on a probe prompt:
    a stale template changes tokens before any weight is touched (huihui's
    Gemma incident, docs/evaluation.md 3.2-1).
    """
    check: dict[str, Any] = {}
    check["dtype"] = str(next(model.parameters()).dtype)
    check["tokenizer_class"] = type(tokenizer).__name__
    # Which token the batches pad with, and whether the tokenizer named it or the loader assigned eos (issue #185).
    check["padding"] = pad_token_record(tokenizer)

    from .chat_template import apply_chat_template, resolve_chat_template_kwargs, validate_chat_template_kwargs
    from .reasoning_effort import active_reasoning_effort

    effective_kwargs = resolve_chat_template_kwargs()
    effective_effort = active_reasoning_effort()
    template = getattr(tokenizer, "chat_template", None)
    check["has_chat_template"] = template is not None
    if effective_kwargs is not None:
        check["chat_template_kwargs"] = dict(effective_kwargs)
        # Fail fast if the tokenizer has no template or its template does not accept the requested kwargs (issue #620).
        validate_chat_template_kwargs(tokenizer, effective_kwargs)
    if effective_effort is not None:
        check["reasoning_effort"] = dict(effective_effort)
        if effective_effort.get("delivery") == "harmony_system" and template is None:
            raise ValueError(
                "tokenizer has no chat_template, so Harmony system message for reasoning effort cannot be applied "
                "(issue #621)"
            )
    if template is not None:
        try:
            rendered = apply_chat_template(
                tokenizer,
                [{"role": "user", "content": probe_prompt}],
                tokenize=True,
                add_generation_prompt=True,
                chat_template_kwargs=effective_kwargs,
            )
            # Newer tokenizers return a BatchEncoding (or a per-sequence list);
            # normalize to a plain int list so the manifest stays YAML-safe.
            if hasattr(rendered, "get") and "input_ids" in rendered:
                rendered = rendered["input_ids"]
            if rendered and isinstance(rendered[0], list):
                rendered = rendered[0]
            check["chat_template_probe_tokens"] = [int(t) for t in rendered]
        except Exception as exc:  # stale template -> record, fail later stages
            check["chat_template_error"] = str(exc)
    return check


def verify(model_source: str, revision: str | None = None, *, device: str | None = None,
           loader_slot: dict[str, Any] | None = None, cap_slot: dict[str, Any] | None = None) -> dict[str, Any]:
    """Full provenance verification: file hashes + live tokenizer/template probe.

    `loader_slot` is the caller's copy of the resolved class, written at the moment the load answers. A failure
    after the load is not a load failure: the record that names no class resolved must only be written for the
    case where nothing was answered, so a run that loaded a class and then failed on the tokenizer or the config
    keeps the class it resolved (issue #153, PR #155 review round 11).
    """
    info = collect(model_source, revision)
    # A hub model is loaded from the commit the record names, not from the name the call asked for: a branch can
    # move between the lookup and the load, and the probe tokens and the class would then come from a commit the
    # record does not name (issue #290). A local dir has no commit to pin.
    hub = info.get("revision") not in (None, "local")
    load_revision = info["revision"] if hub else revision
    cap, parts = max_memory_parts()
    device_used = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def side(loaded: bool) -> dict[str, Any]:
        return cap_record(device_used, cap, loaded=loaded, parts=parts,
                          largest_shard=largest_shard_file(model_source, load_revision))

    if cap_slot is not None:
        cap_slot.update({"loaded_by_this_call": False, "read": side(False)})
    model, tokenizer = load_model_and_tokenizer(model_source, load_revision, device=device_used, max_memory=cap)
    if cap_slot is not None:
        cap_slot.update({"loaded_by_this_call": True, "read": side(True)})
    # The class the load resolved is part of the provenance record, not the class the caller named (issue #153).
    # Here the name is the environment's answer: this call loaded through the mapping, not through a test's fake.
    info["loader"] = loader_record(model, named_by="the mapping the loader read for this model's model_type")
    if loader_slot is not None:
        loader_slot.update(info["loader"])
    info.update(check_tokenizer_and_template(model, tokenizer))
    info["config_architectures"] = model.config.architectures
    if trust_remote_code_enabled():
        info["trust_remote_code"] = True
    # Record whether this model uses linear attention and whether accelerated kernels are available (issue #616).
    from . import environment as environment_mod

    cfg_dict = model.config.to_dict() if callable(getattr(model.config, "to_dict", None)) else None
    info["linear_attention"] = environment_mod.linear_attention_check(config=cfg_dict, device=device_used)
    # Release model weights before hashing multi-shard snapshots on disk so peak RAM stays low (issue #1077).
    del model
    if hub:
        info["loaded_revision"] = load_revision
        # The files the load read are the snapshot of that commit in the cache, so they are hashed there, the way a
        # local dir's files are: the record promises the bytes the tokenizer and the weights were read from (issue
        # #290). A snapshot the cache cannot answer, or a file in it that cannot be read, is named as not read,
        # not as no files. The slots above are written first, so a failure here is not read as a failed load (PR
        # #360 review round 1).
        snapshot, read_from = shard_source_dir(model_source, load_revision)
        info["hashes_read_from"] = read_from
        try:
            hashed = dir_hashes(snapshot, tokenizer) if snapshot is not None else None
        except OSError as exc:
            hashed = None
            info["hashes_read_from"] = f"{read_from}; a file in it could not be read ({type(exc).__name__}: {exc})"
        if hashed is not None:
            info.update(hashed)
        else:
            info["weight_files"] = None
    return info
