"""Per-task capability checkpointing, fail-closed resume guards, and lossless output merging (issue #1431).

When `ablator capability` runs multiple `lm-eval` benchmarks (in either the loglikelihood stage or the
generation stage), persisting each completed top-level task atomically under `<arm_dir>/tasks/<task_dir>/`
allows an interrupted run to resume with `--resume` from the start of the interrupted task rather than
re-running already completed tasks.

Security & provenance invariants (aligned with #562, #918, #991):
- Every checkpoint carries a canonical SHA-256 condition fingerprint covering model identity, immutable
  40-char commit SHA or full SHA-256 local directory content digest (independent of inode/ctime so copies
  preserve resume while catching any mid-shard modification), pinned commercial API model snapshot, custom
  YAML / `--include_path` task definitions, task name, limit, few-shot count, generation kwargs, batch size,
  backend/loading args (verifying `pretrained` parity), chat template / reasoning effort / thinking mode /
  eval profile, vLLM determinism settings, extra CLI flags, seeds, and harness/engine versions.
- Unpinned / mutable Hub revisions and unpinned commercial API model aliases are never resumed (fail-closed).
- Every persisted file (`normalized.json`, `results_file`, and all `sample_logs_written`) is verified by
  relative path containment, byte size, SHA-256, verifiable dataset signature, and per-leaf sample log count
  before commit or reuse. Corrupted, incomplete, or mismatched task directories are wiped cleanly before
  re-running that task from the start.
- An exclusive non-blocking `fcntl.flock` guards each arm directory against concurrent evaluation races.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
from typing import Any

import yaml

from .. import capability_cache as ccache
from .. import manifest as manifest_mod

TASK_CHECKPOINT_SCHEMA_VERSION = 1
TASK_CHECKPOINT_FILE = "task_checkpoint.json"
TASKS_SUBDIR = "tasks"
_DEFAULT_LM_EVAL_SEEDS: tuple[int, int, int, int] = (0, 1234, 1234, 1234)
_YAML_FUNCTION_RE = re.compile(r"!function\s+([A-Za-z0-9_.-]+)")
_DIGEST_RE = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")
_HELD_ARM_LOCKS: set[Path] = set()
_HELD_ARM_LOCKS_GUARD = threading.Lock()


class _TaskYamlSafeLoader(yaml.SafeLoader):
    """YAML safe loader that tolerates lm-eval `!function` tags when extracting `include:` dependencies."""


def _ignore_function_tag(loader: yaml.SafeLoader, node: yaml.Node) -> str:
    return loader.construct_scalar(node) if isinstance(node, yaml.ScalarNode) else ""


_TaskYamlSafeLoader.add_constructor("!function", _ignore_function_tag)


def safe_task_dir_name(task: str) -> str:
    """Return a deterministic, filesystem-safe, collision-free directory name for `task`."""
    raw = str(task)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    if not slug:
        slug = "task"
    if len(slug) > 48:
        slug = slug[:48].rstrip("._-") or "task"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{slug}__{digest}"


@contextmanager
def lock_capability_arm_dir(out_dir: Path) -> Iterator[None]:
    """Acquire an exclusive non-blocking sibling lock for `out_dir` (re-entrant within the same process).

    The lock file sits beside `out_dir` (never inside it) so `load_base_cache` directory replacement and
    `shutil.rmtree` re-measurement never unlink or bypass the active lock (issue #1431).
    """
    target = Path(out_dir).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_digest = hashlib.sha256(str(target).encode("utf-8")).hexdigest()[:12]
    lock_path = target.parent / f".ablator_cap_lock.{target.name}.{lock_digest}.lock"
    with _HELD_ARM_LOCKS_GUARD:
        if lock_path in _HELD_ARM_LOCKS:
            already_held = True
        else:
            already_held = False
    if already_held:
        yield
        return

    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"another ablator capability evaluation is already active on {target} "
                f"(exclusive lock held on {lock_path}; issue #1431)"
            ) from exc
        with _HELD_ARM_LOCKS_GUARD:
            _HELD_ARM_LOCKS.add(lock_path)
        try:
            fh.seek(0)
            fh.truncate()
            fh.write(f"pid={os.getpid()}\n")
            fh.flush()
        except OSError:
            pass
        try:
            yield
        finally:
            with _HELD_ARM_LOCKS_GUARD:
                _HELD_ARM_LOCKS.discard(lock_path)
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def parse_model_args_mapping(raw: str | Mapping[str, Any] | None) -> dict[str, Any]:
    """Parse `lm-eval` `--model_args` from either a `k=v,...` string, a JSON object string, or a mapping."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return {str(k): raw[k] for k in sorted(raw)}
    text = str(raw).strip()
    if not text:
        return {}
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return {str(k): parsed[k] for k in sorted(parsed)}
    return ccache._split_model_args(text)


def _extract_seeds_from_extra_args(extra_args: Sequence[str] | None) -> list[int | None]:
    """Extract canonical 4-slot lm-eval seeds `[random, numpy, torch, fewshot]` from CLI flags."""
    tokens = [str(t) for t in (extra_args or ())]
    raw_seed: str | None = None
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--seed" and idx + 1 < len(tokens):
            raw_seed = tokens[idx + 1]
            idx += 2
            continue
        if tok.startswith("--seed="):
            raw_seed = tok.split("=", 1)[1]
        idx += 1
    if raw_seed is None:
        return list(_DEFAULT_LM_EVAL_SEEDS)
    parts = [p.strip() for p in raw_seed.split(",")]
    parsed: list[int | None] = []
    for p in parts:
        if p.lower() == "none":
            parsed.append(None)
        else:
            try:
                parsed.append(int(p))
            except ValueError:
                return list(_DEFAULT_LM_EVAL_SEEDS)
    if len(parsed) == 1:
        return parsed * 4
    if len(parsed) == 3:
        return parsed + [_DEFAULT_LM_EVAL_SEEDS[3]]
    if len(parsed) == 4:
        return parsed
    return list(_DEFAULT_LM_EVAL_SEEDS)


def _extract_include_paths(extra_args: Sequence[str] | None) -> list[str]:
    tokens = [str(t) for t in (extra_args or ())]
    out: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--include_path" and idx + 1 < len(tokens):
            out.append(tokens[idx + 1])
            idx += 2
            continue
        if tok.startswith("--include_path="):
            out.append(tok.split("=", 1)[1])
        idx += 1
    return out


def _hash_directory_tree(root_dir: Path) -> str | None:
    """Compute full SHA-256 content digest over all files under `root_dir`, rejecting symlinks/empty dirs."""
    return ccache._local_model_content_digest(root_dir)


def _fingerprint_custom_task_and_includes(
    task_spec: str,
    extra_args: Sequence[str] | None,
) -> tuple[bool, dict[str, Any] | None, str | None]:
    """Fingerprint custom YAML/directory task specs (including `!function` helpers) and `--include_path` trees."""
    include_paths = _extract_include_paths(extra_args)
    include_digests: dict[str, str] = {}
    for inc in include_paths:
        inc_p = Path(inc)
        if not inc_p.is_dir():
            return False, None, f"--include_path {inc!r} does not exist or is not a directory"
        digest = _hash_directory_tree(inc_p)
        if digest is None:
            return False, None, f"--include_path {inc!r} could not be fingerprinted safely (empty or symlinked)"
        include_digests[str(inc_p.resolve())] = digest

    # Determine whether `task_spec` refers to custom YAML file(s) or a local task directory.
    t_path = Path(task_spec)
    is_yaml_spec = task_spec.endswith((".yaml", ".yml"))
    has_glob = any(ch in task_spec for ch in ("*", "?", "["))
    is_local_path = is_yaml_spec or (os.sep in task_spec) or t_path.is_file() or t_path.is_dir()

    yaml_files: list[Path] = []
    if is_yaml_spec:
        matches = sorted(glob.glob(str(t_path.absolute())))
        if not matches:
            return False, None, f"custom YAML task spec {task_spec!r} matched no files"
        for m in matches:
            mp = Path(m)
            if mp.is_symlink() or not mp.is_file():
                return False, None, f"custom YAML task file {m!r} is missing or symlinked"
            yaml_files.append(mp)
    elif is_local_path and not has_glob and t_path.is_dir():
        for m in sorted(glob.glob(str(t_path / "*.yaml"))) + sorted(glob.glob(str(t_path / "*.yml"))):
            mp = Path(m)
            if mp.is_symlink() or not mp.is_file():
                return False, None, f"custom task directory YAML {m!r} is symlinked or invalid"
            yaml_files.append(mp)
        if not yaml_files:
            return False, None, f"custom task directory {task_spec!r} contains no YAML files"
    elif is_local_path and t_path.is_file():
        if t_path.is_symlink():
            return False, None, f"custom task file {task_spec!r} is a symlink"
        yaml_files.append(t_path)

    task_def_hashes: dict[str, str] = {}
    pending_yamls: list[Path] = list(yaml_files)
    visited_yamls: set[Path] = set()
    while pending_yamls:
        yf = pending_yamls.pop(0)
        if yf.is_symlink() or not yf.is_file():
            return False, None, f"custom YAML task or included template {yf} is missing or symlinked"
        resolved_y = yf.resolve()
        if resolved_y in visited_yamls:
            continue
        visited_yamls.add(resolved_y)
        sha, _ = ccache._file_sha256_and_size(resolved_y)
        task_def_hashes[str(resolved_y)] = sha
        try:
            text = resolved_y.read_text(encoding="utf-8")
        except OSError as exc:
            return False, None, f"failed to read custom YAML task {resolved_y}: {exc}"
        for match in _YAML_FUNCTION_RE.finditer(text):
            ref = match.group(1)
            mod_name = ref.rsplit(".", 1)[0] if "." in ref else ref
            py_candidate = resolved_y.parent / f"{mod_name.replace('.', os.sep)}.py"
            if not py_candidate.is_file() or py_candidate.is_symlink():
                return False, None, (
                    f"custom YAML task {resolved_y.name} references !function {ref!r} whose local source "
                    f"{py_candidate} could not be fingerprinted safely"
                )
            py_sha, _ = ccache._file_sha256_and_size(py_candidate.resolve())
            task_def_hashes[str(py_candidate.resolve())] = py_sha
        # Follow lm-eval YAML `include:` inheritance recursively (supports extensionless template filenames).
        try:
            parsed_yaml = yaml.load(text, Loader=_TaskYamlSafeLoader)
        except yaml.YAMLError as exc:
            return False, None, f"failed to parse custom YAML task {resolved_y}: {exc}"
        if isinstance(parsed_yaml, dict) and "include" in parsed_yaml:
            raw_inc = parsed_yaml["include"]
            inc_items = [raw_inc] if isinstance(raw_inc, str) else (list(raw_inc) if isinstance(raw_inc, list) else [])
            for inc_ref in inc_items:
                if not isinstance(inc_ref, str) or not inc_ref.strip():
                    return False, None, f"invalid YAML include entry {inc_ref!r} in {resolved_y}"
                inc_path = Path(inc_ref)
                if not inc_path.is_absolute():
                    inc_path = resolved_y.parent / inc_path
                if inc_path.is_symlink() or not inc_path.is_file():
                    return False, None, (
                        f"custom YAML task {resolved_y.name} includes {inc_ref!r} which is missing or symlinked"
                    )
                pending_yamls.append(inc_path)

    if not include_digests and not task_def_hashes:
        return True, None, None
    return True, {
        **({"include_paths": include_digests} if include_digests else {}),
        **({"task_files": task_def_hashes} if task_def_hashes else {}),
    }, None


def local_dir_checkpoint_fingerprint(model_dir: Path) -> str | None:
    """Compute a full, deterministic SHA-256 content fingerprint for a local model or artifact directory.

    Rejects symlinked subdirectories, broken symlinks, and empty directories (returns None -> fail-closed).
    Uses full cryptographic content hashing over relative paths and file contents (independent of inode,
    ctime, and mtime) so copies/restores remain resumable while catching any modification anywhere in a shard.
    """
    return ccache._local_model_content_digest(Path(model_dir))


def build_task_checkpoint_key(
    *,
    arm: str,
    model_path: str,
    resolved_revision: str | None,
    task: str,
    limit: int | None,
    num_fewshot: int | None = None,
    gen_kwargs: str | Mapping[str, Any] | None = None,
    batch_size: str | int = "auto",
    model_backend: str = "hf",
    model_args: str | Mapping[str, Any] | None = None,
    device: str | None = None,
    apply_chat_template: bool = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    reasoning_effort: Mapping[str, Any] | None = None,
    system_instruction: str | None = None,
    eval_profile: Mapping[str, Any] | None = None,
    thinking_mode: str | None = None,
    trust_remote_code: bool = False,
    extra_args: Sequence[str] | None = None,
    vllm_determinism: Mapping[str, Any] | None = None,
    prefix_caching_reason: str | None = None,
    weights_identity: Mapping[str, Any] | None = None,
    provider: str | None = None,
    api_model_pinned: bool | None = None,
    precomputed_local_digest: str | None = None,
    lm_eval_version: str | None = None,
    transformers_version: str | None = None,
    torch_version: str | None = None,
    vllm_version: str | None = None,
    vendor_commits: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute canonical per-task resume conditions and SHA-256 fingerprint (issue #1431).

    Returns ``{"resumable": True, "fingerprint": <64-hex>, "conditions": {...}, "reason": None}`` when
    every identity and version field is pinned and unambiguous, or ``{"resumable": False, ...}`` otherwise.
    """
    eff_backend = str(model_backend or "hf").strip()
    task_str = str(task or "").strip()
    if not task_str:
        return {"resumable": False, "fingerprint": None, "conditions": None, "reason": "empty task name"}

    def_ok, task_def_sig, def_err = _fingerprint_custom_task_and_includes(task_str, extra_args)
    if not def_ok:
        return {"resumable": False, "fingerprint": None, "conditions": None, "reason": def_err}

    model_fs_path = Path(str(model_path))
    is_local = (provider is None) and (model_fs_path.is_dir() or resolved_revision == "local")
    canonical_model: str
    canonical_revision: str
    local_digest: str | None = None

    if provider is not None:
        canonical_model = str(model_path).strip()
        if api_model_pinned is None:
            from ..api_provider import is_pinned_model_id

            is_pinned = bool(is_pinned_model_id(canonical_model))
        else:
            is_pinned = bool(api_model_pinned)
        if not is_pinned:
            return {
                "resumable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": (
                    f"commercial API model {canonical_model!r} is an unpinned mutable alias "
                    "(refusing to resume across invocations without a pinned dated snapshot)"
                ),
            }
        canonical_revision = f"api:{provider}:{canonical_model}"
    elif is_local:
        if not model_fs_path.is_dir():
            return {
                "resumable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": f"local model directory {model_path!r} does not exist",
            }
        if isinstance(precomputed_local_digest, str) and _DIGEST_RE.fullmatch(precomputed_local_digest):
            local_digest = precomputed_local_digest
        else:
            local_digest = local_dir_checkpoint_fingerprint(model_fs_path)
        if local_digest is None:
            return {
                "resumable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": f"local model directory {model_path!r} could not be fingerprinted safely",
            }
        canonical_model = str(model_fs_path.resolve())
        canonical_revision = f"local:{local_digest}"
    else:
        rev_text = str(resolved_revision or "").strip()
        if not ccache.FULL_COMMIT_RE.fullmatch(rev_text):
            return {
                "resumable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": (
                    f"model revision {resolved_revision!r} is not an immutable 40-character commit SHA "
                    "(refusing to resume against a mutable or unpinned revision)"
                ),
            }
        canonical_model = str(model_path).strip()
        canonical_revision = rev_text

    lm_ver = str(lm_eval_version or "").strip()
    if not lm_ver or lm_ver in ("not-installed", "unknown"):
        return {
            "resumable": False,
            "fingerprint": None,
            "conditions": None,
            "reason": f"lm-eval version is {lm_eval_version!r} (unknown version cannot be fingerprinted)",
        }
    tf_ver = transformers_version if transformers_version is not None else ccache.installed_package_version("transformers")
    if provider is None and not tf_ver:
        return {
            "resumable": False,
            "fingerprint": None,
            "conditions": None,
            "reason": "transformers version is unknown",
        }
    th_ver = torch_version if torch_version is not None else ccache.installed_package_version("torch")
    ds_ver = ccache.installed_package_version("datasets")
    vl_ver = (
        (vllm_version if vllm_version is not None else ccache.installed_package_version("vllm"))
        if eff_backend == "vllm"
        else None
    )
    if eff_backend == "vllm" and not vl_ver:
        return {
            "resumable": False,
            "fingerprint": None,
            "conditions": None,
            "reason": "vllm version is unknown for --backend vllm",
        }

    parsed_ma = parse_model_args_mapping(model_args)
    raw_pretrained = parsed_ma.get("pretrained")
    if provider is None and raw_pretrained is not None:
        pt_str = str(raw_pretrained).strip()
        matches_model = pt_str == str(model_path).strip() or pt_str == canonical_model
        if not matches_model and is_local:
            try:
                matches_model = str(Path(pt_str).resolve()) == canonical_model
            except OSError:
                matches_model = False
        if not matches_model:
            return {
                "resumable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": f"model_args pretrained={pt_str!r} disagrees with model_path={model_path!r}",
            }
    dtype = parsed_ma.get("dtype", "bfloat16")
    loading_args = {k: parsed_ma[k] for k in sorted(parsed_ma) if k != "pretrained"}
    canonical_pretrained = canonical_model if (raw_pretrained is not None or provider is None) else None

    effective_ct = bool(
        apply_chat_template
        or chat_template_kwargs
        or (reasoning_effort is not None)
        or (system_instruction is not None and str(system_instruction).strip())
    )
    eff_fewshot = ccache._extract_num_fewshot(num_fewshot, extra_args)
    other_extra = ccache._filter_non_gen_extra_args(extra_args)
    seeds = _extract_seeds_from_extra_args(extra_args)

    v_commits = dict(vendor_commits) if vendor_commits is not None else ccache._vendor_commits()
    relevant_vendor = {
        k: v_commits[k]
        for k in sorted(v_commits)
        if k in ("transformers", "lm-evaluation-harness") or (eff_backend == "vllm" and k == "vllm")
    }

    canonical_profile: dict[str, Any] | None = None
    if eval_profile is not None:
        from ..eval_profile import canonical_eval_profile

        canonical_profile = canonical_eval_profile(eval_profile)

    det_sig: dict[str, Any] | None = None
    if eff_backend == "vllm":
        pc_block = (vllm_determinism or {}).get("prefix_caching") if isinstance(vllm_determinism, Mapping) else None
        fi_block = (
            (vllm_determinism or {}).get("flashinfer_autotune") if isinstance(vllm_determinism, Mapping) else None
        )
        det_sig = {
            "prefix_caching_effective": pc_block.get("effective") if isinstance(pc_block, Mapping) else None,
            "flashinfer_autotune_effective": fi_block.get("effective") if isinstance(fi_block, Mapping) else None,
            "prefix_caching_reason": prefix_caching_reason,
        }

    conditions: dict[str, Any] = {
        "schema_version": TASK_CHECKPOINT_SCHEMA_VERSION,
        "arm": str(arm or "unknown"),
        "task": task_str,
        **({"task_definition": task_def_sig} if task_def_sig is not None else {}),
        "model": canonical_model,
        **({"pretrained": canonical_pretrained} if canonical_pretrained is not None else {}),
        "revision": canonical_revision,
        "local_weights_digest": local_digest,
        "weights_identity": (
            json.loads(json.dumps(dict(weights_identity), sort_keys=True, default=str))
            if weights_identity is not None
            else None
        ),
        "limit": int(limit) if limit is not None else None,
        "num_fewshot": eff_fewshot,
        "gen_kwargs": ccache._canonical_gen_kwargs(gen_kwargs),
        "batch_size": str(batch_size),
        "extra_args": other_extra,
        "seeds": seeds,
        "apply_chat_template": effective_ct,
        "chat_template_kwargs": (
            json.loads(json.dumps(dict(chat_template_kwargs), sort_keys=True))
            if chat_template_kwargs is not None
            else None
        ),
        "reasoning_effort": (
            json.loads(json.dumps(dict(reasoning_effort), sort_keys=True))
            if reasoning_effort is not None
            else None
        ),
        "system_instruction": str(system_instruction) if system_instruction is not None else None,
        "eval_profile": (
            json.loads(json.dumps(canonical_profile, sort_keys=True))
            if canonical_profile is not None
            else None
        ),
        **({"thinking_mode": str(thinking_mode)} if thinking_mode is not None else {}),
        **({"trust_remote_code": True} if trust_remote_code else {}),
        **({"provider": str(provider)} if provider is not None else {}),
        **({"vllm_determinism": det_sig} if det_sig is not None else {}),
        "backend": eff_backend,
        "dtype": dtype,
        "device_mode": ccache._normalize_device_mode(device, eff_backend),
        "model_loading": json.loads(json.dumps(loading_args, sort_keys=True, default=str)),
        "versions": {
            "lm_eval": lm_ver,
            "transformers": str(tf_ver) if tf_ver else None,
            "torch": str(th_ver) if th_ver else None,
            "datasets": str(ds_ver) if ds_ver else None,
            "vllm": str(vl_ver) if vl_ver else None,
        },
        "vendor_commits": relevant_vendor or None,
    }
    encoded = json.dumps(conditions, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    fp = hashlib.sha256(encoded).hexdigest()
    return {
        "resumable": True,
        "fingerprint": fp,
        "conditions": conditions,
        "reason": None,
    }


def clean_task_dir(task_dir: Path) -> None:
    """Remove a task checkpoint directory cleanly so partial/stale artifacts cannot linger."""
    path = Path(task_dir)
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def _sample_log_task_key(path: Path) -> str:
    stem = path.name.removesuffix(".jsonl")
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0] == "samples":
        stamp_idx = next(
            (i for i, p in enumerate(parts[1:], start=1) if re.match(r"^\d{4}[-_]?\d{2}[-_]?\d{2}", p)),
            len(parts),
        )
        return "_".join(parts[1:stamp_idx]) or stem
    return stem


def _validate_sample_logs_completeness(
    root: Path,
    results_path: Path,
    sample_log_rels: Sequence[str],
) -> tuple[bool, str | None]:
    """Verify sample log coverage and item counts against `n-samples` in the lm-eval results JSON."""
    try:
        raw = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"unreadable results_file {results_path.name}: {exc}"
    if not isinstance(raw, dict):
        return False, "malformed results_file JSON"

    raw_results = raw.get("results")
    raw_groups = raw.get("group_subtasks")
    group_names = set(raw_groups.keys()) if isinstance(raw_groups, dict) else set()
    leaf_tasks = (
        {str(k) for k in raw_results.keys() if str(k) not in group_names}
        if isinstance(raw_results, dict)
        else set()
    )

    doc_ids_by_task: dict[str, set[Any]] = {}
    doc_ids_by_task_filter: dict[str, dict[str, set[Any]]] = {}
    for rel in sample_log_rels:
        log_path = ccache._safe_relpath(root, rel)
        if log_path is None or not log_path.is_file():
            return False, f"declared sample log missing: {rel}"
        tkey = _sample_log_task_key(log_path)
        task_docs = doc_ids_by_task.setdefault(tkey, set())
        filter_map = doc_ids_by_task_filter.setdefault(tkey, {})
        try:
            with open(log_path, encoding="utf-8") as fh:
                for line_idx, line in enumerate(fh):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    obj = json.loads(stripped)
                    if not isinstance(obj, dict):
                        return False, f"malformed JSON object in sample log {rel}"
                    doc_id = obj.get("doc_id", line_idx)
                    if isinstance(doc_id, bool) or not isinstance(doc_id, (int, str)):
                        return False, f"malformed non-scalar doc_id {doc_id!r} in sample log {rel}"
                    raw_filt = obj.get("filter")
                    filt = str(raw_filt) if (isinstance(raw_filt, str) and raw_filt) else "none"
                    task_docs.add(doc_id)
                    filter_map.setdefault(filt, set()).add(doc_id)
        except (OSError, ValueError) as exc:
            return False, f"unreadable sample log {rel}: {exc}"

    if leaf_tasks and not leaf_tasks.issubset(doc_ids_by_task.keys()):
        missing = sorted(leaf_tasks - set(doc_ids_by_task.keys()))
        return False, f"missing sample log(s) for evaluated leaf task(s): {', '.join(missing)}"

    # Multi-filter tasks (e.g. gsm8k with strict-match + flexible-extract) write one JSONL row per
    # (filter, doc_id). Verify every filter declared in `results[leaf]` is present with identical doc coverage,
    # even when `n-samples` metadata is absent or empty.
    raw_ns = raw.get("n-samples") if isinstance(raw.get("n-samples"), dict) else {}
    leaves_to_check = sorted(leaf_tasks | {str(k) for k in raw_ns.keys()})
    for leaf_key in leaves_to_check:
        ns_meta = raw_ns.get(leaf_key) if isinstance(raw_ns, dict) else None
        raw_eff = ns_meta.get("effective") if isinstance(ns_meta, dict) else None
        eff = raw_eff if (isinstance(raw_eff, int) and not isinstance(raw_eff, bool) and raw_eff >= 0) else None
        leaf_docs = doc_ids_by_task.get(leaf_key)
        # When `n-samples` is absent, require at least 1 doc overall and per declared filter (empty logs fail closed).
        expected_docs = eff if eff is not None else max(len(leaf_docs) if leaf_docs is not None else 0, 1)
        if expected_docs > 0 and (leaf_docs is None or len(leaf_docs) < expected_docs):
            return False, (
                f"sample log unique doc_id count mismatch for {leaf_key!r}: "
                f"expected at least {expected_docs} effective doc(s), "
                f"found {0 if leaf_docs is None else len(leaf_docs)}"
            )
        observed_filters = doc_ids_by_task_filter.get(leaf_key) or {}
        if expected_docs > 0:
            assert leaf_docs is not None
            for filt_name, fdocs in observed_filters.items():
                if fdocs != leaf_docs or len(fdocs) < expected_docs:
                    return False, (
                        f"sample log filter {filt_name!r} for {leaf_key!r} has incomplete/mismatched doc coverage "
                        f"(got {len(fdocs)} doc(s), expected all {len(leaf_docs)} doc(s) >= {expected_docs})"
                    )
            if isinstance(raw_results, dict) and isinstance(raw_results.get(leaf_key), dict):
                declared_filters = sorted({
                    k.split(",", 1)[1]
                    for k in raw_results[leaf_key].keys()
                    if isinstance(k, str) and "," in k and k.split(",", 1)[1]
                })
                for decl_filt in declared_filters:
                    fdocs = observed_filters.get(decl_filt)
                    if fdocs is None or fdocs != leaf_docs or len(fdocs) < expected_docs:
                        return False, (
                            f"sample log missing declared filter {decl_filt!r} for {leaf_key!r}: "
                            f"expected all {len(leaf_docs)} doc(s) >= {expected_docs}, "
                            f"found {0 if fdocs is None else len(fdocs)}"
                        )

    return True, None


def save_task_checkpoint(
    task_dir: Path,
    *,
    task: str,
    fingerprint: str,
    conditions: Mapping[str, Any],
    normalized: Mapping[str, Any],
    from_base_cache: bool = False,
) -> dict[str, Any] | None:
    """Atomically commit a verified per-task checkpoint under `task_dir/task_checkpoint.json` (issue #1431).

    Returns the written checkpoint metadata dict, or None when required on-disk outputs, sample logs,
    or verifiable dataset signatures are missing/incomplete (fail-closed).
    """
    if not ccache._SHA256_RE.fullmatch(fingerprint):
        raise ValueError(f"invalid task checkpoint fingerprint {fingerprint!r}")
    # Never commit a checkpoint for a provider run with detected API errors (issue #914, #1431).
    api_fail = normalized.get("api_failures")
    if isinstance(api_fail, Mapping) and api_fail.get("detected"):
        return None

    root = Path(task_dir).resolve()
    norm_path = root / "normalized.json"
    if not norm_path.is_file():
        return None
    results_rel = normalized.get("results_file")
    if not isinstance(results_rel, str) or not results_rel:
        return None
    res_src = ccache._safe_relpath(root, results_rel)
    if res_src is None or not res_src.is_file():
        return None

    raw_logs = normalized.get("sample_logs_written")
    if not isinstance(raw_logs, list):
        return None
    rel_paths: list[str] = ["normalized.json", results_rel]
    validated_logs: list[str] = []
    for item in raw_logs:
        if not isinstance(item, str) or not item:
            return None
        log_src = ccache._safe_relpath(root, item)
        if log_src is None or not log_src.is_file():
            return None
        validated_logs.append(item)
        if item not in rel_paths:
            rel_paths.append(item)

    samples_ok, _ = _validate_sample_logs_completeness(root, res_src, validated_logs)
    if not samples_ok:
        return None

    dataset_sig = ccache.extract_dataset_signature(root, normalized)
    if not dataset_sig.get("verifiable"):
        return None

    file_manifest: dict[str, dict[str, Any]] = {}
    for rel in rel_paths:
        src = ccache._safe_relpath(root, rel)
        assert src is not None
        sha, size = ccache._file_sha256_and_size(src)
        file_manifest[rel] = {"sha256": sha, "size": size}

    entry: dict[str, Any] = {
        "schema_version": TASK_CHECKPOINT_SCHEMA_VERSION,
        "status": "completed",
        "task": str(task),
        "fingerprint": fingerprint,
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "conditions": json.loads(json.dumps(dict(conditions), sort_keys=True)),
        "dataset_signature": dataset_sig,
        "files": file_manifest,
    }
    if from_base_cache:
        entry["from_base_cache"] = True
    manifest_mod.write_json(root / TASK_CHECKPOINT_FILE, entry, ensure_ascii=False, indent=2, sort_keys=True)
    return entry


def inspect_task_checkpoint(
    task_dir: Path,
    *,
    task: str,
    fingerprint: str,
    conditions: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Validate an on-disk per-task checkpoint before reusing it on `--resume` (issue #1431).

    Returns ``(entry, normalized, None)`` on a verified hit, or ``(None, None, reason)`` on miss/mismatch/corruption.
    """
    if not ccache._SHA256_RE.fullmatch(fingerprint):
        return None, None, "invalid fingerprint"
    root = Path(task_dir).resolve()
    ckpt_path = root / TASK_CHECKPOINT_FILE
    if not ckpt_path.is_file():
        return None, None, "no completed task checkpoint"
    try:
        entry = json.loads(ckpt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, None, f"unreadable {TASK_CHECKPOINT_FILE}: {exc}"
    if not isinstance(entry, dict):
        return None, None, f"malformed {TASK_CHECKPOINT_FILE}"
    if entry.get("schema_version") != TASK_CHECKPOINT_SCHEMA_VERSION:
        return None, None, f"schema_version mismatch ({entry.get('schema_version')!r})"
    if entry.get("status") != "completed":
        return None, None, f"task checkpoint status is {entry.get('status')!r}, not 'completed'"
    if entry.get("task") != str(task):
        return None, None, f"task mismatch (recorded {entry.get('task')!r}, requested {task!r})"
    if entry.get("fingerprint") != fingerprint:
        recorded_conds = entry.get("conditions")
        expected_conds = json.loads(json.dumps(dict(conditions), sort_keys=True))
        if isinstance(recorded_conds, dict):
            diff_keys = sorted(
                k for k in set(recorded_conds) | set(expected_conds)
                if recorded_conds.get(k) != expected_conds.get(k)
            )
            detail = f" ({', '.join(diff_keys)})" if diff_keys else ""
            return None, None, f"conditions changed{detail}"
        return None, None, "fingerprint mismatch"
    expected_conds = json.loads(json.dumps(dict(conditions), sort_keys=True))
    if entry.get("conditions") != expected_conds:
        return None, None, "recorded conditions do not match requested conditions"

    files = entry.get("files")
    if not isinstance(files, dict) or "normalized.json" not in files:
        return None, None, "checkpoint missing normalized.json manifest"

    for rel, meta in files.items():
        if not isinstance(meta, dict):
            return None, None, f"malformed file entry for {rel!r}"
        fpath = ccache._safe_relpath(root, rel)
        if fpath is None or not fpath.is_file():
            return None, None, f"checkpoint file missing: {rel}"
        sha, size = ccache._file_sha256_and_size(fpath)
        if size != meta.get("size") or sha != meta.get("sha256"):
            return None, None, f"checkpoint file integrity mismatch: {rel}"

    norm_path = ccache._safe_relpath(root, "normalized.json")
    assert norm_path is not None
    try:
        normalized = json.loads(norm_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, None, f"unreadable normalized.json: {exc}"
    if not isinstance(normalized, dict):
        return None, None, "malformed normalized.json"

    api_fail = normalized.get("api_failures")
    if isinstance(api_fail, Mapping) and api_fail.get("detected"):
        return None, None, "checkpoint contains detected API provider errors"

    res_rel = normalized.get("results_file")
    if not isinstance(res_rel, str) or res_rel not in files:
        return None, None, "normalized.json results_file is not verified in checkpoint manifest"
    raw_logs = normalized.get("sample_logs_written")
    if not isinstance(raw_logs, list):
        return None, None, "normalized.json missing sample_logs_written list"
    for rel in raw_logs:
        if not isinstance(rel, str) or rel not in files:
            return None, None, f"sample log {rel!r} is not verified in checkpoint manifest"

    res_path = ccache._safe_relpath(root, res_rel)
    assert res_path is not None
    samples_ok, samples_err = _validate_sample_logs_completeness(root, res_path, raw_logs)
    if not samples_ok:
        return None, None, samples_err or "sample log completeness check failed"

    recorded_sig = entry.get("dataset_signature")
    if not isinstance(recorded_sig, dict) or recorded_sig.get("verifiable") is not True:
        return None, None, "checkpoint lacks verifiable dataset_signature"
    live_sig = ccache.extract_dataset_signature(root, normalized)
    if live_sig != recorded_sig:
        return None, None, "live dataset_signature does not match checkpoint record"

    return entry, normalized, None


def merge_task_lm_eval_outputs(
    parent_dir: Path,
    entries: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    requested_tasks: Sequence[str] | None = None,
    task_resume: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Losslessly merge per-task or per-limit-group lm-eval outputs into `parent_dir` (issues #915, #1431).

    Rejects overlapping duplicate leaf task evaluations across entries instead of silently overwriting them,
    preserves full harness/provider provenance (`config`, `n-samples`, `n-shot`, `higher_is_better`,
    `model_source`, `chat_template*`, `system_instruction*`, `tokenizer_*`, `total_evaluation_time_seconds`,
    `git_hash`, `date`, `per_task_dates`, `configs`, `task_hashes`, `versions`, `group_subtasks`, `groups`,
    `num_fewshot`, `generation_budget`, `vllm_determinism`, `provider`, `response_model`,
    `response_models_by_task`, `api_failures`), and writes both `lm_eval_results_merged.json` and
    `normalized.json` atomically.
    """
    parent_dir = Path(parent_dir)
    parent_dir.mkdir(parents=True, exist_ok=True)
    merged_tasks: list[str] = []
    merged_scores: dict[str, Any] = {}
    merged_configs: dict[str, Any] = {}
    merged_task_hashes: dict[str, Any] = {}
    merged_versions: dict[str, Any] = {}
    merged_group_subtasks: dict[str, list[str]] = {}
    merged_groups: dict[str, Any] = {}
    merged_n_samples: dict[str, Any] = {}
    merged_n_shot: dict[str, Any] = {}
    merged_higher_is_better: dict[str, Any] = {}
    merged_sample_logs: list[str] = []
    merged_config: dict[str, Any] = {}
    merged_batch_sizes: list[Any] = []
    merged_extra_raw: dict[str, Any] = {}
    per_task_dates: dict[str, Any] = {}
    total_eval_seconds = 0.0
    saw_eval_seconds = False
    merged_response_model: str | None = None
    response_models_by_task: dict[str, str | None] = {}
    entry_labels_order: list[str] = []
    leaf_owners: dict[str, str] = {}
    first_meta: Mapping[str, Any] = {}

    _SCALAR_RAW_KEYS = (
        "git_hash",
        "upper_git_hash",
        "date",
        "model_source",
        "model_name",
        "model_name_sanitized",
        "system_instruction",
        "system_instruction_sha",
        "fewshot_as_multiturn",
        "chat_template",
        "chat_template_sha",
        "transformers_version",
        "lm_eval_version",
        "tokenizer_pad_token",
        "tokenizer_eos_token",
        "tokenizer_bos_token",
        "eot_token_id",
        "max_length",
    )

    for entry_idx, (rel_sub, res) in enumerate(entries):
        if not first_meta and isinstance(res, Mapping):
            first_meta = res
        entry_label = ",".join(str(t) for t in (res.get("tasks") or ())) or rel_sub or f"entry_{entry_idx}"
        entry_labels_order.append(entry_label)
        for t in (res.get("tasks") or ()):
            t_str = str(t)
            if t_str not in merged_tasks:
                merged_tasks.append(t_str)
        if isinstance(res.get("scores"), Mapping):
            for sk, sv in res["scores"].items():
                sk_str = str(sk)
                if sk_str in merged_scores and entry_label != leaf_owners.get(sk_str):
                    raise ValueError(
                        f"overlapping task evaluation detected for {sk_str!r} across entries "
                        f"{leaf_owners.get(sk_str)!r} and {entry_label!r} (issue #1431)"
                    )
                merged_scores[sk_str] = sv
                leaf_owners[sk_str] = entry_label
        for log_rel in (res.get("sample_logs_written") or ()):
            prefixed = f"{rel_sub}/{log_rel}" if rel_sub else str(log_rel)
            if prefixed not in merged_sample_logs:
                merged_sample_logs.append(prefixed)

        rm_meta = res.get("response_model")
        if isinstance(rm_meta, str) and rm_meta.strip():
            response_models_by_task[entry_label] = rm_meta.strip()
            if merged_response_model is None:
                merged_response_model = rm_meta.strip()

        res_file = res.get("results_file")
        if isinstance(res_file, str) and res_file:
            raw_path = (parent_dir / rel_sub / res_file) if rel_sub else (parent_dir / res_file)
            if raw_path.is_file():
                try:
                    raw = json.loads(raw_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raw = None
                if isinstance(raw, dict):
                    if isinstance(raw.get("configs"), dict):
                        for ck, cv in raw["configs"].items():
                            ck_str = str(ck)
                            if ck_str in merged_configs:
                                raise ValueError(
                                    f"overlapping leaf task config detected for {ck_str!r} across task entries "
                                    "(remove overlapping group/subtask selectors; issue #1431)"
                                )
                            merged_configs[ck_str] = cv
                    if isinstance(raw.get("task_hashes"), dict):
                        for tk, tv in raw["task_hashes"].items():
                            tk_str = str(tk)
                            if tk_str in merged_task_hashes:
                                raise ValueError(
                                    f"overlapping leaf task_hash detected for {tk_str!r} across task entries "
                                    "(issue #1431)"
                                )
                            merged_task_hashes[tk_str] = tv
                    if isinstance(raw.get("versions"), dict):
                        merged_versions.update(raw["versions"])
                    if isinstance(raw.get("n-samples"), dict):
                        merged_n_samples.update(raw["n-samples"])
                    if isinstance(raw.get("n-shot"), dict):
                        merged_n_shot.update(raw["n-shot"])
                    if isinstance(raw.get("higher_is_better"), dict):
                        merged_higher_is_better.update(raw["higher_is_better"])
                    if isinstance(raw.get("group_subtasks"), dict):
                        for grp, subs in raw["group_subtasks"].items():
                            if isinstance(subs, list):
                                bucket = merged_group_subtasks.setdefault(str(grp), [])
                                for s in subs:
                                    s_str = str(s)
                                    if s_str not in bucket:
                                        bucket.append(s_str)
                    if isinstance(raw.get("groups"), dict):
                        merged_groups.update(raw["groups"])
                    if isinstance(raw.get("config"), dict):
                        if not merged_config:
                            merged_config = dict(raw["config"])
                            merged_config.pop("batch_sizes", None)
                        raw_bs = raw["config"].get("batch_sizes")
                        if isinstance(raw_bs, list):
                            merged_batch_sizes.extend(raw_bs)
                    for key in _SCALAR_RAW_KEYS:
                        if key not in merged_extra_raw and raw.get(key) is not None:
                            merged_extra_raw[key] = raw[key]
                    if raw.get("date") is not None:
                        per_task_dates[entry_label] = raw["date"]
                    raw_secs = raw.get("total_evaluation_time_seconds")
                    if raw_secs is not None:
                        try:
                            total_eval_seconds += float(raw_secs)
                            saw_eval_seconds = True
                        except (TypeError, ValueError):
                            pass
                    raw_rm = raw.get("response_model")
                    if isinstance(raw_rm, str) and raw_rm.strip():
                        response_models_by_task.setdefault(entry_label, raw_rm.strip())
                        if merged_response_model is None:
                            merged_response_model = raw_rm.strip()

    if requested_tasks is not None:
        ordered_tasks: list[str] = []
        for t in requested_tasks:
            t_str = str(t)
            if t_str not in ordered_tasks:
                ordered_tasks.append(t_str)
        for t in merged_tasks:
            if t not in ordered_tasks:
                ordered_tasks.append(t)
        merged_tasks = ordered_tasks

    merged_results_payload: dict[str, Any] = {
        "results": merged_scores,
        "configs": merged_configs,
        "task_hashes": merged_task_hashes,
        "versions": merged_versions,
        "group_subtasks": merged_group_subtasks,
        "groups": merged_groups,
    }
    if merged_n_samples:
        merged_results_payload["n-samples"] = merged_n_samples
    if merged_n_shot:
        merged_results_payload["n-shot"] = merged_n_shot
    if merged_higher_is_better:
        merged_results_payload["higher_is_better"] = merged_higher_is_better
    if merged_config:
        if merged_batch_sizes:
            merged_config["batch_sizes"] = merged_batch_sizes
        merged_results_payload["config"] = merged_config
    for key, val in merged_extra_raw.items():
        merged_results_payload[key] = val
    if len(per_task_dates) > 1:
        merged_results_payload["per_task_dates"] = per_task_dates
    if saw_eval_seconds:
        merged_results_payload["total_evaluation_time_seconds"] = f"{total_eval_seconds:.6f}"
    if merged_response_model is not None:
        merged_results_payload["response_model"] = merged_response_model
    if response_models_by_task:
        merged_results_payload["response_models_by_task"] = dict(response_models_by_task)

    merged_results_name = "lm_eval_results_merged.json"
    manifest_mod.write_json(
        parent_dir / merged_results_name,
        merged_results_payload,
        ensure_ascii=False,
        indent=2,
    )

    normalized: dict[str, Any] = {
        "lm_eval_version": first_meta.get("lm_eval_version", "unknown"),
        "tasks": merged_tasks,
        "model": first_meta.get("model"),
        "model_backend": first_meta.get("model_backend", "hf"),
        "model_args": first_meta.get("model_args"),
        "prompt_format": first_meta.get("prompt_format"),
        "revision": first_meta.get("revision"),
        "visible_card": first_meta.get("visible_card"),
        "scores": merged_scores,
        "results_file": merged_results_name,
        "sample_logs_written": sorted(merged_sample_logs),
    }
    for opt_key in (
        "chat_template_kwargs",
        "reasoning_effort",
        "system_instruction",
        "eval_profile",
        "thinking_mode",
        "num_fewshot",
        "generation_budget",
        "vllm_determinism",
        "provider",
        "response_model",
    ):
        for _, res in entries:
            if isinstance(res, Mapping) and res.get(opt_key) is not None:
                normalized[opt_key] = res[opt_key]
                break

    if any(v is not None for v in response_models_by_task.values()):
        full_rm_map: dict[str, str | None] = {
            lbl: response_models_by_task.get(lbl) for lbl in entry_labels_order
        }
        normalized["response_models_by_task"] = full_rm_map
        distinct_rm = sorted({str(v) for v in full_rm_map.values() if v})
        has_missing_rm = any(v is None for v in full_rm_map.values())
        if len(distinct_rm) > 1 or has_missing_rm:
            normalized["response_model_mismatch"] = True

    # Aggregate API failures across tasks preserving exact `classify_api_failures` schema (issue #914, #1431).
    api_fail_entries: list[tuple[str, Mapping[str, Any]]] = []
    for idx, (rel_sub, res) in enumerate(entries):
        if isinstance(res, Mapping) and isinstance(res.get("api_failures"), Mapping):
            t_label = ",".join(str(t) for t in (res.get("tasks") or ())) or rel_sub or f"entry_{idx}"
            api_fail_entries.append((t_label, res["api_failures"]))
    if api_fail_entries:
        counts: dict[str, int] = {}
        reasons: list[str] = []
        per_task_af: dict[str, dict[str, Any]] = {}
        for t_label, af in api_fail_entries:
            per_task_af[t_label] = dict(af)
            for cat, cnt in (af.get("counts") or {}).items():
                if isinstance(cnt, int) and not isinstance(cnt, bool):
                    counts[str(cat)] = counts.get(str(cat), 0) + cnt
            r_val = af.get("reason")
            if isinstance(r_val, str) and r_val.strip() and r_val.strip() not in reasons:
                reasons.append(r_val.strip())
        normalized["api_failures"] = {
            "detected": any(bool(af.get("detected")) for _, af in api_fail_entries),
            "categories": sorted({
                str(c)
                for _, af in api_fail_entries
                for c in (af.get("categories") or ())
            }),
            "counts": counts,
            "trial_api_failures": sum(int(af.get("trial_api_failures") or 0) for _, af in api_fail_entries),
            "all_failed": any(bool(af.get("all_failed")) for _, af in api_fail_entries),
            "reason": "; ".join(reasons) if reasons else None,
            **({"per_task": per_task_af} if len(per_task_af) > 1 else {}),
        }

    if task_resume is not None:
        normalized["task_resume"] = json.loads(json.dumps(dict(task_resume)))

    manifest_mod.write_json(parent_dir / "normalized.json", normalized, ensure_ascii=False, indent=2)
    return normalized
