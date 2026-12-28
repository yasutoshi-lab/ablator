"""Content-addressed base-model capability cache keyed by evaluation condition fingerprint (issue #918).

When evaluating multiple edited candidates against the same base model, re-running `lm-eval` on the unchanged base
model doubles evaluation wall-clock time. This module builds a strict SHA-256 condition fingerprint covering every
factor that determines base-model outputs:
- Model identity and pinned immutable revision (40-char commit SHA for Hub models, or SHA-256 content digest for
  local model directories — mutable/unpinned revisions are never cached).
- Exact task list, `--limit`, `--num-fewshot`, canonical `gen_kwargs`, `batch_size`, and extra CLI flags.
- Chat template usage (`apply_chat_template`), `chat_template_kwargs` (including thinking on/off),
  `reasoning_effort`, `system_instruction`, and optional `eval_profile`.
- Resolved backend (`hf` / `vllm`), `dtype`, normalized backend loading settings, and installed versions of
  `lm-eval`, `transformers`, `torch`, and `vllm` (plus vendored checkout commits when present).

Cached entries live outside run directories (default: `~/.cache/ablator/capability_base`, configurable via
`--base-cache-dir` or `ABLATOR_BASE_CACHE_DIR`) and store `normalized.json`, the results JSON, and all per-item
`samples_*.jsonl` logs with per-file size + SHA-256 verification. On a verified hit, files are materialized cleanly
into the current run's `eval/capability/base/` directory so per-item pairing (`per_item_scores`) works identically
and each run directory remains self-contained even if the shared cache is later cleared.
"""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Sequence

from . import artifacts as artifacts_mod
from . import vendor as vendor_mod
from .config import parse_gen_kwargs

CACHE_SCHEMA_VERSION = 1
CACHE_ENTRY_FILE = "cache_entry.json"
CACHE_BASE_SUBDIR = "base"
FULL_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def default_base_cache_dir(explicit: str | Path | None = None, *, environ: Mapping[str, str] | None = None) -> Path:
    """Resolve the shared base capability cache directory outside individual run dirs (issue #918)."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser().resolve()
    env = os.environ if environ is None else environ
    from_env = (env.get("ABLATOR_BASE_CACHE_DIR") or "").strip()
    if from_env:
        return Path(from_env).expanduser().resolve()
    xdg = (env.get("XDG_CACHE_HOME") or "").strip()
    if xdg:
        return (Path(xdg).expanduser() / "ablator" / "capability_base").resolve()
    return (Path.home() / ".cache" / "ablator" / "capability_base").resolve()


def installed_package_version(package: str) -> str | None:
    """Return installed distribution version string, or None when not installed."""
    try:
        ver = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None
    text = str(ver or "").strip()
    return text or None


def _vendor_commits() -> dict[str, str]:
    """Read pinned vendored engine commits from local vendor stamps when present."""
    commits: dict[str, str] = {}
    root = Path(__file__).resolve().parents[2] / "vendor"
    for name in ("transformers", "lm-evaluation-harness", "vllm"):
        stamp = vendor_mod.read_stamp(root / name)
        if isinstance(stamp, dict):
            pin = stamp.get("pin")
            if isinstance(pin, dict) and isinstance(pin.get("commit"), str) and pin["commit"].strip():
                commits[name] = pin["commit"].strip()
    return commits


def _split_model_args(raw: str | None) -> dict[str, Any]:
    if not raw or not str(raw).strip():
        return {}
    text = str(raw).strip()
    if text.startswith("{"):
        try:
            parsed_json = json.loads(text)
        except ValueError:
            parsed_json = None
        if isinstance(parsed_json, dict):
            return {str(k): parsed_json[k] for k in sorted(parsed_json)}
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    escape = False
    for ch in str(raw):
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and quote is not None:
            buf.append(ch)
            escape = True
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch in ("{", "["):
            depth += 1
            buf.append(ch)
            continue
        if ch in ("}", "]") and depth > 0:
            depth -= 1
            buf.append(ch)
            continue
        if ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    parsed: dict[str, str] = {}
    for item in parts:
        if "=" in item:
            k, v = item.split("=", 1)
            parsed[k.strip()] = v.strip()
    return parsed


def _canonical_gen_kwargs(gen_kwargs: str | Mapping[str, Any] | None) -> dict[str, Any] | str | None:
    if gen_kwargs is None:
        return None
    if isinstance(gen_kwargs, Mapping):
        return {str(k): gen_kwargs[k] for k in sorted(gen_kwargs)}
    text = str(gen_kwargs).strip()
    if not text:
        return None
    parsed = parse_gen_kwargs(text)
    if parsed:
        return {str(k): parsed[k] for k in sorted(parsed)}
    return text


def _normalize_device_mode(device: str | None, model_backend: str) -> str:
    if model_backend == "vllm":
        return "vllm"
    dev = str(device or "").strip().lower()
    if not dev or dev == "auto":
        return "auto"
    if dev == "cpu":
        return "cpu"
    if dev == "mps":
        return "mps"
    if dev.startswith("cuda"):
        return "cuda"
    return dev


def _extract_num_fewshot(num_fewshot: int | None, extra_args: Sequence[str] | None) -> int | None:
    if num_fewshot is not None:
        return int(num_fewshot)
    tokens = list(extra_args or ())
    idx = 0
    found: int | None = None
    while idx < len(tokens):
        tok = str(tokens[idx])
        if tok == "--num_fewshot" and idx + 1 < len(tokens):
            try:
                found = int(tokens[idx + 1])
            except ValueError:
                return None
            idx += 2
            continue
        if tok.startswith("--num_fewshot="):
            try:
                found = int(tok.split("=", 1)[1])
            except ValueError:
                return None
        idx += 1
    return found


def _filter_non_gen_extra_args(extra_args: Sequence[str] | None) -> list[str]:
    """Keep any extra lm-eval CLI flags besides `--gen_kwargs` and `--num_fewshot` (already canonicalized)."""
    tokens = [str(t) for t in (extra_args or ())]
    out: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--gen_kwargs":
            idx += 1
            while idx < len(tokens) and not tokens[idx].startswith("--"):
                idx += 1
            continue
        if tok.startswith("--gen_kwargs="):
            idx += 1
            continue
        if tok == "--num_fewshot":
            idx += 2
            continue
        if tok.startswith("--num_fewshot="):
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return out


def _local_model_content_digest(model_dir: Path) -> str | None:
    """Compute recursive SHA-256 content digest across all files under a local base model directory (issue #918)."""
    root = Path(model_dir)
    if not root.is_dir():
        return None
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for dname in dirnames:
            if (Path(dirpath) / dname).is_symlink():
                # Directory symlinks can reference external mutable trees or cycles; skip caching safely.
                return None
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if not fpath.is_file():
                # Broken symlink or special file cannot be reliably fingerprinted.
                return None
            rel = fpath.relative_to(root).as_posix()
            sha, _ = _file_sha256_and_size(fpath)
            hashes[rel] = sha
    if not hashes:
        return None
    return artifacts_mod.content_digest(hashes)


def build_base_cache_key(
    *,
    model: str,
    resolved_revision: str | None,
    tasks: Sequence[str],
    limit: int | None,
    num_fewshot: int | None = None,
    gen_kwargs: str | Mapping[str, Any] | None = None,
    batch_size: str | int = "auto",
    model_backend: str = "hf",
    model_args: str | None = None,
    device: str | None = None,
    apply_chat_template: bool = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    reasoning_effort: Mapping[str, Any] | None = None,
    system_instruction: str | None = None,
    eval_profile: Mapping[str, Any] | None = None,
    thinking_mode: str | None = None,
    trust_remote_code: bool = False,
    extra_args: Sequence[str] | None = None,
    execution_mode: str | None = None,
    precomputed_local_digest: str | None = None,
    lm_eval_version: str | None = None,
    transformers_version: str | None = None,
    torch_version: str | None = None,
    vllm_version: str | None = None,
    vendor_commits: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute the canonical base-model condition payload and SHA-256 fingerprint (issue #918).

    Returns ``{"cacheable": True, "fingerprint": <64-hex>, "conditions": {...}}`` when every required identity and
    version field is pinned and unambiguous, or ``{"cacheable": False, "fingerprint": None, "reason": ...}`` when
    caching would risk reusing results from a mutable checkpoint or unknown harness/engine version.
    """
    eff_backend = str(model_backend or "hf").strip()
    if eff_backend not in ("hf", "vllm"):
        return {
            "cacheable": False,
            "fingerprint": None,
            "conditions": None,
            "reason": f"backend {eff_backend!r} is not a local hf/vllm capability backend",
        }

    if not tasks:
        return {
            "cacheable": False,
            "fingerprint": None,
            "conditions": None,
            "reason": "no tasks specified",
        }

    # Refuse shared base caching for custom local YAML/directory tasks or `--include_path` runs because
    # base cache keys do not fingerprint arbitrary external task YAML/Python definitions (issue #1431).
    for raw_tok in (extra_args or ()):
        tok_s = str(raw_tok)
        if tok_s == "--include_path" or tok_s.startswith("--include_path="):
            return {
                "cacheable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": "--include_path custom task definitions are excluded from shared base cache",
            }
    for raw_task in tasks:
        t_str = str(raw_task)
        t_path = Path(t_str)
        if t_str.endswith((".yaml", ".yml")) or (os.sep in t_str) or t_path.is_file() or t_path.is_dir():
            return {
                "cacheable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": f"custom local task definition {t_str!r} is excluded from shared base cache",
            }

    # Resolve model identity: local directory content digest OR pinned 40-char Hub commit SHA.
    model_path = Path(str(model))
    is_local = model_path.is_dir() or resolved_revision == "local"
    local_digest: str | None = None
    canonical_model: str
    canonical_revision: str
    if is_local:
        if not model_path.is_dir():
            return {
                "cacheable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": f"local base model directory {model!r} does not exist",
            }
        local_digest = (
            precomputed_local_digest
            if isinstance(precomputed_local_digest, str)
            and (_SHA256_RE.fullmatch(precomputed_local_digest.removeprefix("sha256:")))
            else _local_model_content_digest(model_path)
        )
        if local_digest is None:
            return {
                "cacheable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": f"local base model directory {model!r} holds no files to fingerprint",
            }
        canonical_model = str(model_path.resolve())
        canonical_revision = f"local:{local_digest}"
    else:
        rev_text = str(resolved_revision or "").strip()
        if not FULL_COMMIT_RE.fullmatch(rev_text):
            return {
                "cacheable": False,
                "fingerprint": None,
                "conditions": None,
                "reason": (
                    f"base model revision {resolved_revision!r} is not an immutable 40-character commit SHA "
                    "(refusing to cache mutable or unpinned revisions)"
                ),
            }
        canonical_model = str(model).strip()
        canonical_revision = rev_text

    # Software versions must be known so version upgrades invalidate cached base runs.
    lm_ver = str(lm_eval_version or "").strip()
    if not lm_ver or lm_ver in ("not-installed", "unknown"):
        return {
            "cacheable": False,
            "fingerprint": None,
            "conditions": None,
            "reason": f"lm-eval version is {lm_eval_version!r} (unknown version cannot be fingerprinted)",
        }
    tf_ver = transformers_version if transformers_version is not None else installed_package_version("transformers")
    if not tf_ver:
        return {
            "cacheable": False,
            "fingerprint": None,
            "conditions": None,
            "reason": "transformers version is unknown",
        }
    th_ver = torch_version if torch_version is not None else installed_package_version("torch")
    ds_ver = installed_package_version("datasets")
    vl_ver = (
        (vllm_version if vllm_version is not None else installed_package_version("vllm"))
        if eff_backend == "vllm"
        else None
    )
    if eff_backend == "vllm" and not vl_ver:
        return {
            "cacheable": False,
            "fingerprint": None,
            "conditions": None,
            "reason": "vllm version is unknown for --backend vllm",
        }

    parsed_ma = _split_model_args(model_args)
    dtype = parsed_ma.get("dtype", "bfloat16")
    # Exclude raw `pretrained` path from loading_args because `canonical_model` + `canonical_revision` capture it.
    loading_args = {k: parsed_ma[k] for k in sorted(parsed_ma) if k != "pretrained"}

    effective_ct = bool(
        apply_chat_template
        or chat_template_kwargs
        or (reasoning_effort is not None)
        or (system_instruction is not None and str(system_instruction).strip())
    )
    eff_fewshot = _extract_num_fewshot(num_fewshot, extra_args)
    other_extra = _filter_non_gen_extra_args(extra_args)

    v_commits = dict(vendor_commits) if vendor_commits is not None else _vendor_commits()
    relevant_vendor = {
        k: v_commits[k]
        for k in sorted(v_commits)
        if k in ("transformers", "lm-evaluation-harness") or (eff_backend == "vllm" and k == "vllm")
    }

    canonical_profile: dict[str, Any] | None = None
    if eval_profile is not None:
        from .eval_profile import canonical_eval_profile

        canonical_profile = canonical_eval_profile(eval_profile)

    conditions: dict[str, Any] = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "model": canonical_model,
        "revision": canonical_revision,
        "local_weights_digest": local_digest,
        "tasks": [str(t) for t in tasks],
        "limit": int(limit) if limit is not None else None,
        "num_fewshot": eff_fewshot,
        "gen_kwargs": _canonical_gen_kwargs(gen_kwargs),
        "batch_size": str(batch_size),
        "extra_args": other_extra,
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
        **({"execution_mode": str(execution_mode)} if execution_mode is not None else {}),
        "backend": eff_backend,
        "dtype": dtype,
        "device_mode": _normalize_device_mode(device, eff_backend),
        "model_loading": loading_args,
        "versions": {
            "lm_eval": lm_ver,
            "transformers": str(tf_ver),
            "torch": str(th_ver) if th_ver else None,
            "datasets": str(ds_ver) if ds_ver else None,
            "vllm": str(vl_ver) if vl_ver else None,
        },
        "vendor_commits": relevant_vendor or None,
    }
    encoded = json.dumps(conditions, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    fp = hashlib.sha256(encoded).hexdigest()
    return {
        "cacheable": True,
        "fingerprint": fp,
        "conditions": conditions,
        "reason": None,
    }


def _file_sha256_and_size(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _safe_relpath(root: Path, rel: str) -> Path | None:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        return None
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def extract_dataset_signature(
    out_dir: Path,
    results_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract immutable benchmark dataset content identity from lm-eval outputs (issue #918).

    Reads `task_hashes` and `versions` from the run's results JSON plus per-item `doc_hash` / `prompt_hash` /
    `target_hash` (or canonical `doc` SHA-256) from `samples_*.jsonl`. Marks `verifiable=True` only when the
    results JSON and every declared sample log parse cleanly and every evaluated leaf task is covered by a
    dataset hash or per-item document identity so changed benchmark datasets cannot slip past cache reuse.
    """
    root = Path(out_dir).resolve()
    meta = dict(results_meta or {})
    if not meta:
        norm_path = root / "normalized.json"
        if norm_path.is_file():
            try:
                parsed = json.loads(norm_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    meta = parsed
            except (OSError, ValueError):
                meta = {}

    task_hashes: dict[str, str] = {}
    task_versions: dict[str, Any] = {}
    leaf_tasks: set[str] = set()
    parse_error = False
    res_rel = meta.get("results_file")
    if isinstance(res_rel, str) and res_rel:
        res_path = _safe_relpath(root, res_rel)
        if res_path is None or not res_path.is_file():
            parse_error = True
        else:
            try:
                raw = json.loads(res_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = None
                parse_error = True
            if isinstance(raw, dict):
                raw_th = raw.get("task_hashes")
                if isinstance(raw_th, dict):
                    for k, v in sorted(raw_th.items()):
                        if isinstance(v, str) and v.strip():
                            task_hashes[str(k)] = v.strip()
                raw_ver = raw.get("versions")
                if isinstance(raw_ver, dict):
                    for k, v in sorted(raw_ver.items()):
                        task_versions[str(k)] = v
                raw_res = raw.get("results")
                raw_groups = raw.get("group_subtasks")
                group_names = set(raw_groups.keys()) if isinstance(raw_groups, dict) else set()
                if isinstance(raw_res, dict):
                    leaf_tasks = {str(k) for k in raw_res.keys() if str(k) not in group_names}
            else:
                parse_error = True

    sample_digests: dict[str, str] = {}
    raw_logs = meta.get("sample_logs_written")
    if isinstance(raw_logs, list):
        for rel in sorted(str(x) for x in raw_logs if isinstance(x, str) and x):
            log_path = _safe_relpath(root, rel)
            if log_path is None or not log_path.is_file():
                parse_error = True
                continue
            # Derive task key from filename prefix `samples_<task>_<stamp>.jsonl`
            stem = log_path.name.removesuffix(".jsonl")
            parts = stem.split("_")
            task_key = rel
            if len(parts) >= 2 and parts[0] == "samples":
                stamp_idx = next(
                    (i for i, p in enumerate(parts[1:], start=1) if re.match(r"^\d{4}[-_]?\d{2}[-_]?\d{2}", p)),
                    len(parts),
                )
                task_key = "_".join(parts[1:stamp_idx]) or rel
            per_item: list[tuple[str, str]] = []
            try:
                with open(log_path, encoding="utf-8") as fh:
                    for line_idx, line in enumerate(fh):
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            parse_error = True
                            continue
                        doc_id = str(row.get("doc_id", line_idx))
                        item_parts: list[str] = []
                        present_fields: set[str] = set()
                        for field in ("doc_hash", "prompt_hash", "target_hash"):
                            val = row.get(field)
                            if isinstance(val, str) and val.strip():
                                item_parts.append(f"{field}={val.strip()}")
                                present_fields.add(field)
                        if "doc" in row:
                            doc_json = json.dumps(row["doc"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                            item_parts.append("doc=" + hashlib.sha256(doc_json.encode("utf-8")).hexdigest())
                            present_fields.add("doc")
                        has_full_doc_id = (
                            "doc_hash" in present_fields
                            or "doc" in present_fields
                            or ("prompt_hash" in present_fields and "target_hash" in present_fields)
                        )
                        if has_full_doc_id:
                            per_item.append((doc_id, "|".join(item_parts)))
                        else:
                            parse_error = True
            except (OSError, ValueError):
                parse_error = True
                continue
            if per_item:
                per_item.sort()
                payload = json.dumps(per_item, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                sample_digests[task_key] = hashlib.sha256(payload).hexdigest()

    covered = set(task_hashes.keys()) | set(sample_digests.keys())
    all_leaf_covered = bool(leaf_tasks) and leaf_tasks.issubset(covered) if leaf_tasks else bool(covered)
    verifiable = (not parse_error) and bool(covered) and all_leaf_covered
    return {
        "verifiable": verifiable,
        "task_hashes": task_hashes,
        "task_versions": task_versions,
        "sample_doc_digests": sample_digests,
    }


def dataset_signatures_match(
    base_dir: Path,
    base_results: Mapping[str, Any] | None,
    edited_dir: Path,
    edited_results: Mapping[str, Any] | None,
) -> tuple[bool, str | None]:
    """Verify that a cached base run evaluated the exact same benchmark dataset as the current edited run."""
    sig_b = extract_dataset_signature(base_dir, base_results)
    sig_e = extract_dataset_signature(edited_dir, edited_results)
    if not sig_b["verifiable"] or not sig_e["verifiable"]:
        return False, "lm-eval output lacks verifiable dataset hashes (task_hashes or sample doc_hash/doc)"
    if sig_b["task_hashes"] != sig_e["task_hashes"]:
        return False, (
            f"lm-eval task_hashes differ between cached base ({sig_b['task_hashes']}) and current edited run "
            f"({sig_e['task_hashes']})"
        )
    if sig_b["task_versions"] != sig_e["task_versions"]:
        return False, (
            f"lm-eval task versions differ between cached base ({sig_b['task_versions']}) and current edited run "
            f"({sig_e['task_versions']})"
        )
    if sig_b["sample_doc_digests"] != sig_e["sample_doc_digests"]:
        return False, "sample document hashes (doc_hash/doc) differ between cached base and current edited run"
    return True, None


def save_base_cache(
    cache_root: Path,
    *,
    fingerprint: str,
    conditions: Mapping[str, Any],
    base_dir: Path,
    base_results: Mapping[str, Any],
    origin_record_id: str,
    origin_run_dir: Path | str | None = None,
    force_replace: bool = False,
) -> dict[str, Any] | None:
    """Persist a verified base `lm-eval` output directory (`normalized.json`, results JSON, sample logs) into cache.

    Returns the written `cache_entry.json` dict, or None when `base_dir` does not contain a complete on-disk
    `lm-eval` output (`normalized.json` + `results_file` + declared `sample_logs_written`).
    """
    if not _SHA256_RE.fullmatch(fingerprint):
        raise ValueError(f"invalid cache fingerprint {fingerprint!r}")
    src_root = Path(base_dir).resolve()
    norm_path = src_root / "normalized.json"
    if not norm_path.is_file():
        return None
    results_rel = base_results.get("results_file")
    if not isinstance(results_rel, str) or not results_rel:
        return None
    res_src = _safe_relpath(src_root, results_rel)
    if res_src is None or not res_src.is_file():
        return None

    rel_paths: list[str] = ["normalized.json", results_rel]
    raw_logs = base_results.get("sample_logs_written")
    if isinstance(raw_logs, list):
        for item in raw_logs:
            if not isinstance(item, str) or not item:
                return None
            log_src = _safe_relpath(src_root, item)
            if log_src is None or not log_src.is_file():
                return None
            if item not in rel_paths:
                rel_paths.append(item)

    dataset_sig = extract_dataset_signature(src_root, base_results)
    if not dataset_sig["verifiable"]:
        return None

    cache_root = Path(cache_root).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    target_dir = cache_root / fingerprint
    stage_dir = cache_root / f".tmp-{fingerprint[:12]}-{os.urandom(6).hex()}"
    stage_base = stage_dir / CACHE_BASE_SUBDIR
    stage_base.mkdir(parents=True, exist_ok=True)

    try:
        file_manifest: dict[str, dict[str, Any]] = {}
        for rel in rel_paths:
            src_file = _safe_relpath(src_root, rel)
            assert src_file is not None
            dst_file = _safe_relpath(stage_base, rel)
            assert dst_file is not None
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if rel == "normalized.json":
                # Strip run-local resume history before publishing into the shared cache (issue #1431).
                try:
                    norm_obj = json.loads(src_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    norm_obj = None
                if isinstance(norm_obj, dict) and "task_resume" in norm_obj:
                    sanitized = {k: v for k, v in norm_obj.items() if k != "task_resume"}
                    dst_file.write_text(
                        json.dumps(sanitized, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                else:
                    shutil.copy2(src_file, dst_file)
            else:
                shutil.copy2(src_file, dst_file)
            sha, size = _file_sha256_and_size(dst_file)
            file_manifest[rel] = {"sha256": sha, "size": size}

        entry = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "cache_entry_id": os.urandom(8).hex(),
            "origin_record_id": str(origin_record_id),
            "origin_run_dir": str(Path(origin_run_dir).resolve()) if origin_run_dir is not None else None,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "conditions": json.loads(json.dumps(dict(conditions), sort_keys=True)),
            "dataset_signature": dataset_sig,
            "files": file_manifest,
        }
        (stage_dir / CACHE_ENTRY_FILE).write_text(
            json.dumps(entry, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        # Coordinate publication across simultaneous publishers of the same fingerprint.
        lock_path = cache_root / f".lock-{fingerprint[:16]}"
        with open(lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if target_dir.exists():
                    if not force_replace:
                        existing, _, err = inspect_base_cache(
                            cache_root, fingerprint=fingerprint, conditions=conditions,
                        )
                        if existing is not None and err is None:
                            shutil.rmtree(stage_dir, ignore_errors=True)
                            return existing
                    backup = cache_root / f".old-{fingerprint[:12]}-{os.urandom(6).hex()}"
                    try:
                        os.replace(target_dir, backup)
                    except OSError:
                        shutil.rmtree(target_dir, ignore_errors=True)
                        backup = None
                    os.replace(stage_dir, target_dir)
                    if backup is not None and backup.exists():
                        shutil.rmtree(backup, ignore_errors=True)
                else:
                    try:
                        os.replace(stage_dir, target_dir)
                    except OSError:
                        existing, _, err = inspect_base_cache(
                            cache_root, fingerprint=fingerprint, conditions=conditions,
                        )
                        if existing is not None and err is None:
                            shutil.rmtree(stage_dir, ignore_errors=True)
                            return existing
                        raise
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        return entry
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def inspect_base_cache(
    cache_root: Path,
    *,
    fingerprint: str,
    conditions: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Verify a cached base entry's metadata, condition equality, and per-file SHA-256 hashes.

    Returns ``(entry, normalized_results, None)`` on a valid hit, or ``(None, None, reason)`` on miss/corruption.
    """
    if not _SHA256_RE.fullmatch(fingerprint):
        return None, None, "invalid fingerprint"
    entry_dir = Path(cache_root).resolve() / fingerprint
    entry_path = entry_dir / CACHE_ENTRY_FILE
    base_dir = entry_dir / CACHE_BASE_SUBDIR
    if not entry_path.is_file() or not base_dir.is_dir():
        return None, None, "cache miss"

    try:
        entry = json.loads(entry_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, None, f"unreadable cache_entry.json: {exc}"
    if not isinstance(entry, dict):
        return None, None, "malformed cache_entry.json"
    if entry.get("schema_version") != CACHE_SCHEMA_VERSION:
        return None, None, f"schema_version mismatch ({entry.get('schema_version')!r})"
    if entry.get("fingerprint") != fingerprint:
        return None, None, "fingerprint mismatch in cache_entry.json"
    for req_field in ("cache_entry_id", "origin_record_id"):
        val = entry.get(req_field)
        if not isinstance(val, str) or not val.strip():
            return None, None, f"cache_entry.json missing valid {req_field}"
    expected_conds = json.loads(json.dumps(dict(conditions), sort_keys=True))
    if entry.get("conditions") != expected_conds:
        return None, None, "recorded conditions do not match requested conditions"

    files = entry.get("files")
    if not isinstance(files, dict) or "normalized.json" not in files:
        return None, None, "cache entry missing normalized.json manifest"

    for rel, meta in files.items():
        if not isinstance(meta, dict):
            return None, None, f"malformed file entry for {rel!r}"
        path = _safe_relpath(base_dir, rel)
        if path is None or not path.is_file():
            return None, None, f"cached file missing: {rel}"
        sha, size = _file_sha256_and_size(path)
        if size != meta.get("size") or sha != meta.get("sha256"):
            return None, None, f"cached file integrity mismatch: {rel}"

    norm_path = _safe_relpath(base_dir, "normalized.json")
    assert norm_path is not None
    try:
        normalized = json.loads(norm_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, None, f"unreadable cached normalized.json: {exc}"
    if not isinstance(normalized, dict):
        return None, None, "malformed cached normalized.json"

    res_rel = normalized.get("results_file")
    if not isinstance(res_rel, str) or res_rel not in files:
        return None, None, "cached normalized.json results_file is not verified in cache manifest"
    raw_logs = normalized.get("sample_logs_written")
    if isinstance(raw_logs, list):
        for rel in raw_logs:
            if not isinstance(rel, str) or rel not in files:
                return None, None, f"cached sample log {rel!r} is not verified in cache manifest"

    live_sig = extract_dataset_signature(base_dir, normalized)
    if not live_sig["verifiable"]:
        return None, None, "cached entry lacks verifiable dataset identity (task_hashes or sample doc_hash/doc)"
    recorded_sig = entry.get("dataset_signature")
    if not isinstance(recorded_sig, dict) or recorded_sig != live_sig:
        return None, None, "cached dataset_signature does not match cached files"

    return entry, normalized, None


def load_base_cache(
    cache_root: Path,
    *,
    fingerprint: str,
    conditions: Mapping[str, Any],
    dest_dir: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Verify and materialize a cached base `lm-eval` result into `dest_dir` (`eval/capability/base/`).

    Replaces `dest_dir` cleanly from a staging directory so stale files from an earlier run in the same `run_dir`
    cannot linger alongside the cached results and sample logs.
    """
    entry, normalized, err = inspect_base_cache(cache_root, fingerprint=fingerprint, conditions=conditions)
    if entry is None or normalized is None:
        return None, None, err

    src_base = Path(cache_root).resolve() / fingerprint / CACHE_BASE_SUBDIR
    dest = Path(dest_dir).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.parent / f".base-cache-stage-{os.urandom(6).hex()}"
    stage.mkdir(parents=True, exist_ok=True)

    try:
        for rel, meta in entry["files"].items():
            src_file = _safe_relpath(src_base, rel)
            dst_file = _safe_relpath(stage, rel)
            assert src_file is not None and dst_file is not None
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(src_file, dst_file)
                sha, size = _file_sha256_and_size(dst_file)
            except OSError as exc:
                shutil.rmtree(stage, ignore_errors=True)
                return None, None, f"cached file changed during materialization ({rel}): {exc}"
            if size != meta.get("size") or sha != meta.get("sha256"):
                shutil.rmtree(stage, ignore_errors=True)
                return None, None, f"cached file changed during materialization: {rel}"

        if dest.exists():
            backup = dest.parent / f".base-old-{os.urandom(6).hex()}"
            os.replace(dest, backup)
            try:
                os.replace(stage, dest)
            except Exception:
                os.replace(backup, dest)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(stage, dest)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    return entry, normalized, None
