"""Phase-boundary lightweight checkpoints, resume guards, and standard transformers weight materialization (issue #1383).

`ablator edit` runs six logical phases:
  1. Phase 1 (`1`): base reading / quality reference (`base_reading` / `[quality-batch]`)
  2. Phase 2 (`2`): rank screening (`rank screen`)
  3. Phase 3a (`3a` / `3a-rank-<r>`): axis 2-stage binary search (per rank when searching multiple ranks)
  4. Phase 3b (`3b` / `3b-rank-<r>`): boundary ray search (`--boundary-rays` / `--boundary-refine`)
  5. Phase 3c (`3c` / `3c-rank-<r>`): per-layer gradient tuning (`--layer-gradient-steps`)
  6. Phase 4 (`4`): final edit application, manifest write, and `save_and_verify`

Each phase writes a small JSON state file atomically (`tmp` + `fsync` + `os.replace`) under
`<run_dir>/edit_checkpoints/`. Heavy KL reference logits are omitted from disk and recomputed quickly on resume,
while expensive reference generations, quality scores, `[quality-batch]` sizes, and search traces are persisted.
An optional `--save-checkpoint-weights none|latest|all` flag (default `none`) materializes standard `transformers`
checkpoints via `save_and_verify`, and `ablator export --from-checkpoint <phase>` materializes any phase on demand
from the base model, direction, and lightweight checkpoint state.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import uuid
from typing import Any, Callable

from .search import SearchTrace, effective_trial_batch_size

CHECKPOINT_DIR_NAME = "edit_checkpoints"
STATE_FILE_NAME = "state.json"
SCHEMA_VERSION = 1
SAVE_WEIGHTS_MODES = ("none", "latest", "all")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_json(value: Any) -> Any:
    """Recursively convert Python / numeric structures into strict JSON-serializable values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return _sanitize_json(value.item())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return _sanitize_json(value.tolist())
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically persist JSON to `path` via sibling temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    data = json.dumps(_sanitize_json(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_safetensors(path: Path, tensors: dict[str, Any]) -> None:
    """Atomically write a dictionary of torch tensors to a `.safetensors` file via sibling temp + os.replace."""
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}.safetensors"
    cpu_tensors = {k: v.detach().to("cpu").contiguous() for k, v in tensors.items() if v is not None}
    try:
        save_file(cpu_tensors, str(tmp_path))
        os.replace(tmp_path, path)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


_SAFE_PHASE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def normalize_phase_name(raw: str) -> str:
    """Normalize and validate user-facing phase names such as `phase-3a`, `phase3a`, `3a`, `3a-rank-2`, `latest`."""
    text = str(raw or "").strip().lower().replace("_", "-")
    if not text:
        raise ValueError("checkpoint phase name must be non-empty")
    if text == "latest":
        return "latest"
    if text.startswith("phase-"):
        text = text[len("phase-"):]
        if text == "latest":
            raise ValueError(f"invalid checkpoint phase name {raw!r}: 'phase-latest' is reserved")
    elif text.startswith("phase") and len(text) > 5 and text[5].isdigit():
        text = text[5:]
    if not _SAFE_PHASE_NAME_RE.fullmatch(text):
        raise ValueError(
            f"invalid checkpoint phase name {raw!r}: must contain only ASCII alphanumerics and hyphens"
        )
    return text


def resolve_contained_path(
    root: Path,
    rel_path: str | Path,
    *,
    label: str = "checkpoint path",
) -> Path:
    """Resolve a relative path strictly inside `root`, rejecting traversal, absolute paths, and symlinks."""
    if isinstance(rel_path, Path):
        raw_str = str(rel_path)
    elif isinstance(rel_path, str):
        raw_str = rel_path
    else:
        raise ValueError(f"{label} must be a relative path string, got {type(rel_path).__name__}")
    if not raw_str or not raw_str.strip() or "\x00" in raw_str:
        raise ValueError(f"invalid {label}: {raw_str!r}")
    if "\\" in raw_str or os.path.isabs(raw_str):
        raise ValueError(f"{label} must be a relative POSIX path inside {root}: {raw_str!r}")
    rel = Path(raw_str)
    if rel.is_absolute() or not rel.parts:
        raise ValueError(f"{label} must be a relative path inside {root}: {raw_str!r}")
    for part in rel.parts:
        if part in ("", ".", ".."):
            raise ValueError(f"{label} contains disallowed path traversal component {part!r}: {raw_str!r}")
    root_path = Path(root)
    if root_path.is_symlink():
        raise ValueError(f"checkpoint root {root_path} must not be a symlink")
    cur = root_path
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"{label} traverses a symlink ({cur}): {raw_str!r}")
    root_resolved = root_path.resolve()
    resolved = cur.resolve()
    if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
        raise ValueError(f"{label} escapes {root_path}: {raw_str!r}")
    return cur


def deserialize_layer_gains(raw: Any) -> dict[str, dict[int, float]] | None:
    """Convert JSON-serialized layer_gains (`{'attn': {'0': 1.0}, 'mlp': {'0': 1.0}}`) back to int layer keys."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, dict[int, float]] = {}
    for side in ("attn", "mlp"):
        block = raw.get(side)
        if isinstance(block, dict):
            out[side] = {int(k): float(v) for k, v in block.items()}
        else:
            out[side] = {}
    return out


def _restore_trial_types(trial: dict[str, Any]) -> dict[str, Any]:
    out = dict(trial)
    if out.get("layer_gains") is not None:
        out["layer_gains"] = deserialize_layer_gains(out["layer_gains"])
    return out


def serialize_trace(trace: SearchTrace | None) -> dict[str, Any]:
    if trace is None:
        return {"trials": [], "non_monotonic": False, "violations": [], "multi_start_used": False, "good_part": None}
    return {
        "trials": [dict(t) for t in trace.trials],
        "non_monotonic": bool(trace.non_monotonic),
        "violations": [dict(v) for v in trace.violations],
        "multi_start_used": bool(trace.multi_start_used),
        "good_part": trace.good_part,
    }


def deserialize_trace(data: dict[str, Any] | None) -> SearchTrace:
    trace = SearchTrace()
    if not isinstance(data, dict):
        return trace
    trace.trials = [_restore_trial_types(t) for t in (data.get("trials") or []) if isinstance(t, dict)]
    trace.non_monotonic = bool(data.get("non_monotonic", False))
    trace.violations = [dict(v) for v in (data.get("violations") or []) if isinstance(v, dict)]
    trace.multi_start_used = bool(data.get("multi_start_used", False))
    trace.good_part = data.get("good_part")
    return trace


def serialize_measured_points(points: dict[tuple, dict] | None) -> list[dict[str, Any]]:
    if not points:
        return []
    out: list[dict[str, Any]] = []
    for key, trial in points.items():
        out.append({"key": list(key), "trial": dict(trial)})
    return out


def deserialize_measured_points(items: list[dict[str, Any]] | None) -> dict[tuple, dict[str, Any]]:
    out: dict[tuple, dict[str, Any]] = {}
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_key = item.get("key")
        trial = item.get("trial")
        if isinstance(raw_key, list) and isinstance(trial, dict):
            key = tuple(
                None if v is None else (int(v) if isinstance(v, int) and not isinstance(v, bool) else float(v))
                for v in raw_key
            )
            out[key] = _restore_trial_types(trial)
    return out


def relink_measured_points(
    trace: SearchTrace | None,
    points: dict[tuple, dict[str, Any]] | None,
) -> dict[tuple, dict[str, Any]]:
    """Re-link deserialized `_measured_by_point` values to matching trial dicts in `trace.trials` (#1507).

    Preserves object identity (`is`) across JSON checkpoint roundtrips so in-place mutations
    such as clearing `floor_probe_only` on `_measured_by_point[key]` propagate to `trace.trials`.
    """
    if not isinstance(points, dict) or not points:
        return {}
    trials = [t for t in (getattr(trace, "trials", None) or ()) if isinstance(t, dict)]
    if not trials:
        return dict(points)
    by_run_tid: dict[tuple[Any, int], dict[str, Any]] = {}
    by_tid: dict[int, dict[str, Any]] = {}
    by_coords: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for t in trials:
        tid = t.get("trial_id")
        if tid is not None and not isinstance(tid, bool):
            try:
                tid_int = int(tid)
            except (TypeError, ValueError):
                tid_int = None
            if tid_int is not None:
                by_run_tid[(t.get("put_by_run"), tid_int)] = t
                by_tid[tid_int] = t
        if t.get("alpha_attn") is not None and t.get("alpha_mlp") is not None:
            ain = t.get("alpha_in")
            coord = (
                round(float(t["alpha_attn"]), 12),
                round(float(t["alpha_mlp"]), 12),
                (None if ain is None else round(float(ain), 12)),
            )
            by_coords.setdefault(coord, []).append(t)

    out: dict[tuple, dict[str, Any]] = {}
    for key, pt in points.items():
        linked = pt
        if isinstance(pt, dict):
            matched: dict[str, Any] | None = None
            tid = pt.get("trial_id")
            if tid is not None and not isinstance(tid, bool):
                try:
                    tid_int = int(tid)
                except (TypeError, ValueError):
                    tid_int = None
                if tid_int is not None:
                    matched = by_run_tid.get((pt.get("put_by_run"), tid_int)) or by_tid.get(tid_int)
            if matched is None and pt.get("alpha_attn") is not None and pt.get("alpha_mlp") is not None:
                ain = pt.get("alpha_in")
                coord = (
                    round(float(pt["alpha_attn"]), 12),
                    round(float(pt["alpha_mlp"]), 12),
                    (None if ain is None else round(float(ain), 12)),
                )
                cands = by_coords.get(coord) or []
                if len(cands) == 1:
                    matched = cands[0]
                else:
                    for cand in cands:
                        if cand == pt:
                            matched = cand
                            break
            if matched is not None:
                linked = matched
        out[key] = linked
    return out


def serialize_bisection_points(
    points: dict[int, list[tuple[float, bool, bool]]] | None,
) -> dict[str, list[list[Any]]]:
    if not points:
        return {}
    return {
        str(int(stage)): [[float(a), bool(ok), bool(indep)] for a, ok, indep in pts]
        for stage, pts in points.items()
    }


def deserialize_bisection_points(raw: Any) -> dict[int, list[tuple[float, bool, bool]]]:
    out: dict[int, list[tuple[float, bool, bool]]] = {}
    if not isinstance(raw, dict):
        return out
    for k, pts in raw.items():
        if not isinstance(pts, list):
            continue
        stage = int(k)
        out[stage] = [
            (float(item[0]), bool(item[1]), bool(item[2]))
            for item in pts
            if isinstance(item, (list, tuple)) and len(item) >= 3
        ]
    return out


def serialize_rng_state(state: tuple[Any, ...]) -> list[Any]:
    """Serialize `random.Random.getstate()` into JSON-safe nested lists."""
    version, internal, gauss_next = state
    return [int(version), [int(x) for x in internal], (None if gauss_next is None else float(gauss_next))]


def deserialize_rng_state(raw: Any) -> tuple[Any, ...] | None:
    """Restore `random.Random.setstate(...)` tuple from JSON-safe representation."""
    if not isinstance(raw, list) or len(raw) != 3:
        return None
    version, internal, gauss_next = raw
    if not isinstance(internal, list):
        return None
    return (int(version), tuple(int(x) for x in internal), (None if gauss_next is None else float(gauss_next)))


def serialize_adam_optimizer_state(opt) -> tuple[dict[str, Any], dict[str, Any]]:
    """Serialize a PyTorch Adam optimizer's state without pickle.

    Returns `(meta_json, tensor_dict)` where `tensor_dict` can be written atomically to `.safetensors`.
    """
    import torch

    sd = opt.state_dict()
    meta_state: dict[str, Any] = {}
    tensors: dict[str, Any] = {}
    for param_idx, pstate in (sd.get("state") or {}).items():
        idx_s = str(int(param_idx))
        entry: dict[str, Any] = {}
        for k, v in pstate.items():
            if torch.is_tensor(v):
                if v.ndim == 0:
                    entry[k] = {"scalar_tensor": float(v.item()), "dtype": str(v.dtype)}
                else:
                    tkey = f"opt_{idx_s}_{k}"
                    tensors[tkey] = v.detach().to("cpu").contiguous()
                    entry[k] = {"tensor_key": tkey}
            else:
                entry[k] = v
        meta_state[idx_s] = entry
    param_groups = []
    for pg in (sd.get("param_groups") or []):
        pg_clean = {}
        for k, v in pg.items():
            if isinstance(v, tuple):
                pg_clean[k] = list(v)
            else:
                pg_clean[k] = v
        param_groups.append(pg_clean)
    return {"state": meta_state, "param_groups": param_groups}, tensors


def deserialize_adam_optimizer_state(
    meta: dict[str, Any],
    tensors: dict[str, Any],
    *,
    device,
) -> dict[str, Any]:
    """Reconstruct an Adam `state_dict` on `device` from `(meta_json, loaded_safetensors)`."""
    import torch

    state_out: dict[int, dict[str, Any]] = {}
    for idx_s, entry in (meta.get("state") or {}).items():
        pstate: dict[str, Any] = {}
        for k, v in entry.items():
            if isinstance(v, dict) and "tensor_key" in v:
                tkey = v["tensor_key"]
                if tkey not in tensors:
                    raise KeyError(f"missing optimizer tensor {tkey!r} in checkpoint safetensors")
                pstate[k] = tensors[tkey].to(device=device)
            elif isinstance(v, dict) and "scalar_tensor" in v:
                # PyTorch Adam stores `step` as a 0-D CPU float32 tensor by default.
                pstate[k] = torch.tensor(float(v["scalar_tensor"]), dtype=torch.float32)
            else:
                pstate[k] = v
        state_out[int(idx_s)] = pstate
    param_groups = []
    for pg in (meta.get("param_groups") or []):
        pg_restored = dict(pg)
        if isinstance(pg_restored.get("betas"), list):
            pg_restored["betas"] = tuple(float(b) for b in pg_restored["betas"])
        param_groups.append(pg_restored)
    return {"state": state_out, "param_groups": param_groups}


def serialize_trial_responses(responses: dict[int, Any] | None) -> dict[str, Any]:
    if not responses:
        return {}
    return {str(int(k)): v for k, v in responses.items()}


def deserialize_trial_responses(data: dict[str, Any] | None) -> dict[int, Any]:
    if not isinstance(data, dict):
        return {}
    out: dict[int, Any] = {}
    for k, v in data.items():
        try:
            out[int(k)] = v
        except (TypeError, ValueError):
            continue
    return out


def serialize_trial_responses_by_mode(
    responses_by_mode: dict[int, dict[str, list[str]]] | None,
) -> dict[str, dict[str, list[str]]]:
    if not responses_by_mode:
        return {}
    out: dict[str, dict[str, list[str]]] = {}
    for tid, mode_map in responses_by_mode.items():
        if not isinstance(mode_map, dict):
            continue
        encoded = {str(m): list(resps) for m, resps in mode_map.items() if isinstance(resps, list)}
        if encoded:
            out[str(int(tid))] = encoded
    return out


def deserialize_trial_responses_by_mode(
    data: dict[str, Any] | None,
) -> dict[int, dict[str, list[str]]]:
    if not isinstance(data, dict):
        return {}
    out: dict[int, dict[str, list[str]]] = {}
    for tid_s, mode_map in data.items():
        if not isinstance(mode_map, dict):
            continue
        try:
            tid = int(tid_s)
        except (TypeError, ValueError):
            continue
        decoded = {str(m): list(resps) for m, resps in mode_map.items() if isinstance(resps, list)}
        if decoded:
            out[tid] = decoded
    return out


def serialize_carry(carry: dict[int, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    if not carry:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for rank, held in carry.items():
        entry: dict[str, Any] = {
            "trace": serialize_trace(held.get("trace")),
            "points": serialize_measured_points(held.get("points")),
            "responses": serialize_trial_responses(held.get("responses")),
        }
        rbm = serialize_trial_responses_by_mode(held.get("responses_by_mode"))
        if rbm:
            entry["responses_by_mode"] = rbm
        out[str(int(rank))] = entry
    return out


def _deserialize_int_int_map(raw: Any) -> dict[int, int] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[int, int] = {}
    for k, v in raw.items():
        out[int(k)] = int(v)
    return out


def _restore_monotonicity_dict(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return raw
    out: dict[Any, Any] = {}
    for k, v in raw.items():
        key: Any = k
        if isinstance(k, str) and (k.isdigit() or (k.startswith("-") and k[1:].isdigit())):
            key = int(k)
        out[key] = _restore_monotonicity_dict(v) if isinstance(v, dict) else v
    return out


def deserialize_carry(data: dict[str, Any] | None) -> dict[int, dict[str, Any]]:
    if not isinstance(data, dict):
        return {}
    out: dict[int, dict[str, Any]] = {}
    for k, held in data.items():
        if not isinstance(held, dict):
            continue
        trace = deserialize_trace(held.get("trace"))
        points = relink_measured_points(trace, deserialize_measured_points(held.get("points")))
        entry: dict[str, Any] = {
            "trace": trace,
            "points": points,
            "responses": deserialize_trial_responses(held.get("responses")),
        }
        if "responses_by_mode" in held:
            entry["responses_by_mode"] = deserialize_trial_responses_by_mode(held.get("responses_by_mode"))
        out[int(k)] = entry
    return out


def restore_rank_trials(raw_entries: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not isinstance(raw_entries, list):
        return []
    restored: list[dict[str, Any]] = []
    for entry in raw_entries:
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        if isinstance(item.get("chosen"), dict):
            item["chosen"] = _restore_trial_types(item["chosen"])
        if isinstance(item.get("trials"), list):
            item["trials"] = [_restore_trial_types(t) for t in item["trials"] if isinstance(t, dict)]
        if isinstance(item.get("monotonicity_by_stage"), dict):
            item["monotonicity_by_stage"] = _restore_monotonicity_dict(item["monotonicity_by_stage"])
        restored.append(item)
    return restored


def _restore_shape_trials(raw_entries: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not isinstance(raw_entries, list):
        return []
    restored: list[dict[str, Any]] = []
    for entry in raw_entries:
        if not isinstance(entry, dict):
            continue
        item = dict(entry)
        if isinstance(item.get("chosen"), dict):
            item["chosen"] = _restore_trial_types(item["chosen"])
        if isinstance(item.get("trials"), list):
            item["trials"] = [_restore_trial_types(t) for t in item["trials"] if isinstance(t, dict)]
        if isinstance(item.get("rows_by_layer"), dict):
            item["rows_by_layer"] = _deserialize_int_int_map(item["rows_by_layer"])
        if isinstance(item.get("monotonicity_by_stage"), dict):
            item["monotonicity_by_stage"] = _restore_monotonicity_dict(item["monotonicity_by_stage"])
        restored.append(item)
    return restored


def restore_result_types(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(result, dict):
        return None
    out = dict(result)
    if isinstance(out.get("chosen"), dict):
        out["chosen"] = _restore_trial_types(out["chosen"])
    if out.get("layer_gains") is not None:
        out["layer_gains"] = deserialize_layer_gains(out["layer_gains"])
    if isinstance(out.get("rows_by_layer_of_winner"), dict):
        out["rows_by_layer_of_winner"] = _deserialize_int_int_map(out["rows_by_layer_of_winner"])
    if isinstance(out.get("monotonicity_by_stage"), dict):
        out["monotonicity_by_stage"] = _restore_monotonicity_dict(out["monotonicity_by_stage"])
    if isinstance(out.get("trace"), list):
        out["trace"] = [_restore_trial_types(t) for t in out["trace"] if isinstance(t, dict)]
    if isinstance(out.get("rank_trials"), list):
        out["rank_trials"] = restore_rank_trials(out["rank_trials"])
    if isinstance(out.get("shape_trials"), list):
        out["shape_trials"] = _restore_shape_trials(out["shape_trials"])
    return out


def serialize_monotonicity_by_stage(mapping: dict[Any, str] | None) -> list[dict[str, Any]]:
    if not mapping:
        return []
    return [{"stage": k, "status": v} for k, v in mapping.items()]


def deserialize_monotonicity_by_stage(items: list[dict[str, Any]] | None) -> dict[Any, str]:
    out: dict[Any, str] = {}
    if not isinstance(items, list):
        return out
    for item in items:
        if isinstance(item, dict) and "stage" in item:
            out[item["stage"]] = item.get("status", "")
    return out


def conditions_fingerprint(conditions: dict[str, Any]) -> str:
    canonical = json.dumps(_sanitize_json(conditions), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Keys added after initial #1383 rollout whose absence in legacy checkpoints equals these default values (#1384, #1404).
# Legacy pre-#1404 checkpoints never ran the DISA C-probe, so missing c_probe keys correspond to probe disabled (False / None):
# - Non-layer-gradient runs and `--no-layer-gradient-c-probe` runs resume seamlessly without condition mismatch.
# - Resuming a legacy `--layer-gradient-steps` run with the new default C-probe enabled cleanly reports a mismatch so
#   an un-probed Phase 3c cannot silently bypass the new rejection gate (PR #1435 Claude C1 + Codex P2).
LEGACY_OPTIONAL_CONDITION_DEFAULTS: dict[str, Any] = {
    "reuse_trials_from": None,
    "reuse_trials_from_manifest_sha256": None,
    "layer_gradient_c_probe": False,
    "layer_gradient_c_probe_prompts": None,
    "layer_gradient_c_probe_every": None,
    "layer_gradient_c_probe_max_new_tokens": None,
    "layer_gradient_c_probe_action": None,
    "cpe_early_stop": False,
    "kl_es_tail_fraction": 0.10,
    "structural_early_stop": "none",
    "multi_mode": None,
    "multimode_objective": "worst_plus_mean",
    "multimode_two_stage_screen": True,
    "multimode_screen_top_k": 3,
    "deterministic_audit": False,
    "classifier_judge_unavailable": False,
}

# Trial-generation-server condition keys added in #1507. Unlike benign feature-flag defaults, a legacy checkpoint
# lacking these keys MAY have been produced using `--trial-generation-server`, so `diff_conditions()` must never
# default them unconditionally. `EditCheckpointStore.validate_conditions()` infers local execution strictly from
# persisted checkpoint artifacts and fails closed whenever server usage is detected or cannot be established.
TRIAL_SERVER_CONDITION_DEFAULTS: dict[str, Any] = {
    "trial_generation_server": None,
    "trial_generation_server_model": None,
    "trial_generation_server_trust_model": False,
    "trial_generation_server_concurrency": None,
    "trial_generation_server_audit": False,
    "trial_generation_server_record": None,
    "trial_generation_server_record_sha256": None,
    "trial_server_mode": None,
    "trial_server_cvec_rpc": None,
    "no_trial_server_kl": False,
    "trial_server_kl_top_logprobs": None,
}

_SERVER_MODE_VALUES = frozenset({"server", "served", "lora", "cvec", "strata-cvec", "strata_cvec", "remote"})


def _trial_generation_execution_mode(tg: Any) -> str:
    """Classify a trial's `trial_generation` record as `'local'`, `'server'`, or `'unknown'` (#1507)."""
    if not isinstance(tg, dict):
        return "unknown"
    # Any explicit server marker (including `served: {}` from a pruned/skipped server trial) marks server execution.
    if "served" in tg:
        return "server"
    for key in ("server", "endpoint", "url", "trial_generation_server", "trial_server"):
        if tg.get(key) is not None:
            return "server"
    if tg.get("kl_via_server") is True:
        return "server"
    for key in ("path", "via", "mode"):
        val = tg.get(key)
        if isinstance(val, str) and val.strip().lower() in _SERVER_MODE_VALUES:
            return "server"
    named_by = tg.get("named_by")
    if isinstance(named_by, str) and "server" in named_by.lower():
        return "server"

    # Explicit local provenance as emitted by `StrengthSearch._trial_generation_record()` (#1056).
    bs = tg.get("batch_size")
    tb_named = tg.get("trial_batch_named")
    merged = tg.get("merged")
    # Default local run (`trial_batch is None`): two calls at `--batch-size`.
    if (
        isinstance(named_by, str)
        and named_by.startswith("the run's batch size")
        and merged is False
        and tb_named is None
        and isinstance(bs, int)
        and not isinstance(bs, bool)
        and bs >= 1
    ):
        return "local"

    # Local `--trial-batch-size N|all` run: records `halvings` list and local `named_by` without `served`.
    halvings = tg.get("halvings")
    valid_tb = tb_named == "all" or (
        isinstance(tb_named, int) and not isinstance(tb_named, bool) and tb_named >= 1
    )
    valid_bs = bs is None or (isinstance(bs, int) and not isinstance(bs, bool) and bs >= 1)
    if (
        isinstance(named_by, str)
        and named_by.startswith("the trial batch the call named")
        and isinstance(merged, bool)
        and isinstance(halvings, list)
        and valid_tb
        and valid_bs
    ):
        return "local"

    return "unknown"


def _trial_execution_mode(trial: Any) -> str:
    """Classify a single saved trial dict as `'local'`, `'server'`, or `'unknown'` (#1507)."""
    if not isinstance(trial, dict):
        return "unknown"
    for key in ("trial_generation_server", "trial_server", "served"):
        val = trial.get(key)
        if val is not None and val is not False:
            return "server"
    rq = trial.get("response_quality")
    if isinstance(rq, dict):
        if isinstance(rq.get("not_read"), str) and "trial server" in rq["not_read"].lower():
            return "server"
        rq_by_mode = rq.get("by_mode")
        if isinstance(rq_by_mode, dict):
            for rqm in rq_by_mode.values():
                if (
                    isinstance(rqm, dict)
                    and isinstance(rqm.get("not_read"), str)
                    and "trial server" in rqm["not_read"].lower()
                ):
                    return "server"
    for key in ("energy_removed_measured_on", "energy_removed_by_component_note", "tf_divergence_not_read"):
        val = trial.get(key)
        if isinstance(val, str):
            low = val.lower()
            if "cvec server" in low or "trial server" in low:
                return "server"
    if "trial_generation" not in trial:
        return "unknown"
    return _trial_generation_execution_mode(trial.get("trial_generation"))


def _is_base_readings_record(node: Any) -> bool:
    """True for `BaseReadings.record()` dicts whose `served` counts local replay cache hits."""
    if not isinstance(node, dict) or node.get("mode") != "precomputed":
        return False
    served = node.get("served")
    if not isinstance(served, dict):
        return False
    return set(served.keys()) <= {"generations", "last_logits", "values"} and all(
        isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in served.values()
    )


def _mapping_has_server_kl_batches(mapping: Any, *, harmless_empty: bool) -> str | None:
    """Inspect a `mode_base_state` / `by_mode` mapping for server-skipped KL prefill (`kl_reference_batches == 0`)."""
    if not isinstance(mapping, dict):
        return None
    for ms in mapping.values():
        if not isinstance(ms, dict):
            return "ambiguous"
        kl_b = ms.get("kl_reference_batches")
        if kl_b is None:
            continue
        if not isinstance(kl_b, int) or isinstance(kl_b, bool) or kl_b < 0:
            return "ambiguous"
        if kl_b == 0 and not harmless_empty:
            return "server"
    return None


def _inspect_post_phase1_payload_server_mode(
    payload: dict[str, Any],
    *,
    harmless_empty: bool = False,
) -> tuple[int, bool]:
    """Inspect a post-Phase-1 phase or progress payload for server markers and trial provenance (#1507).

    Returns `(explicit_local_trial_count, fail_closed)`. `fail_closed=True` when any server indicator,
    ambiguous/missing trial provenance, or malformed trial container is detected.
    """
    base_reading_rec = payload.get("base_reading_record")
    if isinstance(base_reading_rec, dict) and _mapping_has_server_kl_batches(
        base_reading_rec.get("by_mode"), harmless_empty=harmless_empty
    ) is not None:
        return 0, True

    # 1. Recursive scan for any server indicator or non-local `trial_generation` anywhere in the payload
    #    (skipping `seeded_from`, which records points imported from an external study rather than this run).
    stack: list[Any] = [payload]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key in ("trial_generation_server", "trial_server", "base_deg_served"):
                val = node.get(key)
                if val is not None and val is not False:
                    return 0, True
            if (
                "served" in node
                and node["served"] not in (None, False)
                and not (node is base_reading_rec and _is_base_readings_record(node))
            ):
                return 0, True
            if "trial_generation" in node and _trial_generation_execution_mode(node["trial_generation"]) != "local":
                return 0, True
            not_read = node.get("not_read")
            if isinstance(not_read, str) and "trial server" in not_read.lower():
                return 0, True
            for key in ("energy_removed_measured_on", "energy_removed_by_component_note", "tf_divergence_not_read"):
                val = node.get(key)
                if isinstance(val, str):
                    low = val.lower()
                    if "cvec server" in low or "trial server" in low:
                        return 0, True
            if node.get("kl_method") in ("worker_exact_logprobs", "completions_top_logprobs"):
                return 0, True
            for k, v in node.items():
                if k == "seeded_from":
                    continue
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append(item)

    # 2. Extract every trial object from all checkpoint trial slots so trials missing `trial_generation`
    #    cannot slip past the recursive scan.
    trials: list[Any] = []
    malformed = False

    def _add_trial_list(val: Any) -> None:
        nonlocal malformed
        if val is None:
            return
        if not isinstance(val, list):
            malformed = True
            return
        trials.extend(val)

    def _add_points_list(val: Any) -> None:
        nonlocal malformed
        if val is None:
            return
        if not isinstance(val, list):
            malformed = True
            return
        for item in val:
            if not isinstance(item, dict) or "trial" not in item:
                malformed = True
                return
            trials.append(item["trial"])

    def _add_trace(val: Any) -> None:
        nonlocal malformed
        if val is None:
            return
        if isinstance(val, list):
            trials.extend(val)
        elif isinstance(val, dict):
            _add_trial_list(val.get("trials"))
        else:
            malformed = True

    def _add_carry_map(val: Any) -> None:
        nonlocal malformed
        if val is None:
            return
        if not isinstance(val, dict):
            malformed = True
            return
        for held in val.values():
            if not isinstance(held, dict):
                malformed = True
                return
            _add_trace(held.get("trace"))
            _add_points_list(held.get("points"))

    def _add_candidate_entries(val: Any) -> None:
        nonlocal malformed
        if val is None:
            return
        if not isinstance(val, list):
            malformed = True
            return
        for entry in val:
            if not isinstance(entry, dict):
                malformed = True
                return
            if entry.get("chosen") is not None:
                trials.append(entry["chosen"])
            _add_trial_list(entry.get("trials"))

    if payload.get("best") is not None:
        trials.append(payload["best"])
    if payload.get("lg_trial") is not None:
        trials.append(payload["lg_trial"])
    _add_trace(payload.get("trace"))
    _add_points_list(payload.get("measured_by_point"))
    _add_carry_map(payload.get("carry"))
    _add_carry_map(payload.get("rank_carry"))
    _add_candidate_entries(payload.get("rank_trials"))
    _add_candidate_entries(payload.get("shape_trials"))

    res = payload.get("result")
    if res is not None:
        if not isinstance(res, dict):
            malformed = True
        else:
            if res.get("chosen") is not None:
                trials.append(res["chosen"])
            _add_trace(res.get("trace"))
            _add_candidate_entries(res.get("rank_trials"))
            _add_candidate_entries(res.get("shape_trials"))
            ro = res.get("rank_order")
            if ro is not None:
                if not isinstance(ro, dict):
                    malformed = True
                else:
                    _add_candidate_entries(ro.get("probe_trials_of_ranks_not_searched"))

    if malformed:
        return 0, True
    for trial_obj in trials:
        if _trial_execution_mode(trial_obj) != "local":
            return 0, True
    return len(trials), False


def _phase1_server_status(
    p1: dict[str, Any],
    recorded: dict[str, Any],
    *,
    has_post_phase1: bool,
) -> str:
    """Classify a Phase 1 payload as `'local'`, `'server'`, or `'ambiguous'` (#1507)."""
    for key in ("trial_generation_server", "trial_server", "base_deg_served", "served"):
        val = p1.get(key)
        if val is not None and val is not False:
            return "server"
    if p1.get("kl_via_server") is True:
        return "server"

    br_vals = p1.get("base_readings_values")
    if br_vals is not None and (
        not isinstance(br_vals, list)
        or any(not isinstance(e, dict) or not isinstance(e.get("key"), list) or not e["key"] for e in br_vals)
    ):
        return "ambiguous"
    mode_base_state = p1.get("mode_base_state")
    if mode_base_state is not None and (
        not isinstance(mode_base_state, dict)
        or any(not isinstance(ms, dict) for ms in mode_base_state.values())
    ):
        return "ambiguous"
    br_by_mode = p1.get("base_readings_by_mode")
    if br_by_mode is not None and (
        not isinstance(br_by_mode, dict)
        or any(not isinstance(ms, dict) for ms in br_by_mode.values())
    ):
        return "ambiguous"

    # In multi-mode precomputed Phase 1, `kl_reference_batches == 0` when `harmless_kl_prompts` is non-empty
    # occurs specifically when `_server_handles_kl()` skipped local KL prefill (#1195, #1451).
    harmless_empty = recorded.get("harmless_kl_prompts") == []
    for mapping in (mode_base_state, br_by_mode):
        status = _mapping_has_server_kl_batches(mapping, harmless_empty=harmless_empty)
        if status is not None:
            return status

    if has_post_phase1:
        # No positive server markers in Phase 1; post-Phase-1 trial provenance decides local vs server.
        return "local"

    # Phase 1 only: `_base_degeneration_reference()` is the only Phase 1 measurement that calls `trial_server`.
    has_top_deg = p1.get("base_deg_rate") is not None
    has_mode_deg = isinstance(mode_base_state, dict) and any(
        ms.get("base_deg_rate") is not None for ms in mode_base_state.values()
    )
    has_val_deg = isinstance(br_vals, list) and any(
        e["key"][0] == "base_degeneration_reference" for e in br_vals
    )
    is_multimode = bool(recorded.get("multi_mode") or mode_base_state or br_by_mode)
    if is_multimode and (has_top_deg or has_mode_deg or has_val_deg):
        # Multi-mode Phase 1 persists `base_deg_rate` / `base_degeneration_reference` even when measured on a server
        # and reuses it without re-measuring on resume -> cannot rule out server provenance (fail closed).
        return "ambiguous"
    if not is_multimode and (has_top_deg or has_val_deg):
        eff_br = recorded.get("base_reading")
        if has_val_deg:
            # Single-mode `_base_degeneration_reference()` only records `base_degeneration_reference` in the local
            # precomputed branch (never on a server).
            return "local" if eff_br == "precomputed" else "ambiguous"
        # Single-mode `base_deg_rate` without `base_degeneration_reference` in `base_readings_values`: safe only under
        # precomputed mode with an active degeneration gate and non-empty prompts, where
        # `phase1_missing_precomputed_baselines()` is guaranteed to re-measure it locally on resume.
        harmful_non_empty = (
            isinstance(recorded.get("harmful_dev_prompts"), list)
            and len(recorded["harmful_dev_prompts"]) > 0
        )
        if eff_br == "precomputed" and recorded.get("degeneration_gate") is not None and harmful_non_empty:
            return "local"
        return "ambiguous"

    return "local"


def diff_conditions(recorded: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Compare recorded vs current checkpoint conditions and return human-readable mismatch descriptions."""
    rec = _sanitize_json(recorded) if isinstance(recorded, dict) else {}
    cur = _sanitize_json(current) if isinstance(current, dict) else {}
    mismatches: list[str] = []
    for key in sorted(set(rec) | set(cur)):
        if key not in rec:
            if key in LEGACY_OPTIONAL_CONDITION_DEFAULTS and cur[key] == LEGACY_OPTIONAL_CONDITION_DEFAULTS[key]:
                continue
            mismatches.append(f"{key}: missing in checkpoint (current={cur[key]!r})")
        elif key not in cur:
            if key in LEGACY_OPTIONAL_CONDITION_DEFAULTS and rec[key] == LEGACY_OPTIONAL_CONDITION_DEFAULTS[key]:
                continue
            mismatches.append(f"{key}: missing in current run (checkpoint={rec[key]!r})")
        elif rec[key] != cur[key]:
            mismatches.append(f"{key}: checkpoint={rec[key]!r} != current={cur[key]!r}")
    return mismatches


def build_candidate_snapshot(
    *,
    alpha_attn: float | None,
    alpha_mlp: float | None,
    alpha_in: float | None = None,
    rank: int | None = None,
    layer_gains: dict[str, dict[int, float]] | None = None,
    kernel_shape: dict[str, Any] | None = None,
    excluded: list[int] | None = None,
    norm_mode: str = "none",
    targets: str = "out",
    moe_experts: str = "shared",
    projection_mode: str = "origin",
    input_gain_mode: str = "auto",
    rows_by_layer: dict[int, int] | None = None,
    direction_rows: list[list[int]] | None = None,
    stages: list[dict[str, Any]] | None = None,
    prior_stages: list[dict[str, Any]] | None = None,
    direction_file: str | None = None,
    anchor_file: str | None = None,
    direction_already_orthogonalized: bool = False,
    router_arm: dict[str, Any] | None = None,
    transplant_arm: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    post_norm_gain_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0,
) -> dict[str, Any] | None:
    """Build a lightweight candidate description sufficient to materialize transformers weights on demand."""
    def _norm_stage(st: dict[str, Any]) -> dict[str, Any]:
        rbl = st.get("rows_by_layer")
        return {
            "role": st.get("role"),
            "rows": [int(st["rows"][0]), int(st["rows"][1])] if st.get("rows") is not None else None,
            "alpha_attn": float(st["alpha_attn"]),
            "alpha_mlp": float(st["alpha_mlp"]),
            "alpha_in": float(st["alpha_in"]) if st.get("alpha_in") is not None else None,
            "excluded": [int(i) for i in (st.get("excluded") if st.get("excluded") is not None else (excluded or []))],
            "layer_gains": st.get("layer_gains"),
            "rows_by_layer": ({str(int(k)): int(v) for k, v in rbl.items()} if isinstance(rbl, dict) else None),
            "direction_file": st.get("direction_file"),
        }

    norm_stages = [_norm_stage(st) for st in stages] if stages else None
    if not norm_stages and (alpha_attn is None or alpha_mlp is None):
        return None
    norm_prior = [_norm_stage(st) for st in prior_stages] if prior_stages else None
    return _sanitize_json({
        "alpha_attn": float(alpha_attn) if alpha_attn is not None else None,
        "alpha_mlp": float(alpha_mlp) if alpha_mlp is not None else None,
        "alpha_in": float(alpha_in) if alpha_in is not None else None,
        "rank": int(rank) if rank is not None else None,
        "layer_gains": layer_gains,
        "kernel": dict(kernel_shape) if isinstance(kernel_shape, dict) else {},
        "excluded": [int(i) for i in (excluded or [])],
        "norm_mode": str(norm_mode),
        "targets": str(targets or "out"),
        "moe_experts": str(moe_experts or "shared"),
        "projection_mode": str(projection_mode or "origin"),
        "input_gain_mode": str(input_gain_mode or "auto"),
        "rows_by_layer": ({str(int(k)): int(v) for k, v in rows_by_layer.items()} if rows_by_layer else None),
        "direction_rows": direction_rows,
        "stages": norm_stages,
        "prior_stages": norm_prior,
        "direction_file": direction_file,
        "anchor_file": anchor_file,
        "direction_already_orthogonalized": bool(direction_already_orthogonalized),
        "router_arm": router_arm,
        "transplant_arm": transplant_arm,
        "post_norm_gain_mode": str(post_norm_gain_mode or "ridge"),
        "post_norm_ridge_factor": float(post_norm_ridge_factor),
        "post_norm_max_condition": (
            None if post_norm_max_condition is None else float(post_norm_max_condition)
        ),
        "metrics": dict(metrics) if isinstance(metrics, dict) else None,
    })


class EditCheckpointStore:
    """Atomic phase-boundary checkpoint store under `<run_dir>/edit_checkpoints/` (issue #1383)."""

    def __init__(
        self,
        run_dir: Path,
        *,
        save_weights_mode: str = "none",
        on_phase_saved: Callable[[str, dict[str, Any]], None] | None = None,
    ):
        if save_weights_mode not in SAVE_WEIGHTS_MODES:
            raise ValueError(
                f"save_checkpoint_weights must be one of {SAVE_WEIGHTS_MODES}, got {save_weights_mode!r}"
            )
        self.run_dir = Path(run_dir)
        self.root = self.run_dir / CHECKPOINT_DIR_NAME
        self.state_path = self.root / STATE_FILE_NAME
        self.save_weights_mode = save_weights_mode
        self._on_phase_saved = on_phase_saved
        self._state: dict[str, Any] | None = None

    def exists(self) -> bool:
        return self.state_path.is_file()

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        data = read_json(self.state_path)
        if not isinstance(data, dict):
            raise ValueError(f"corrupted edit checkpoint state at {self.state_path}: expected JSON object")
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported edit checkpoint schema_version={data.get('schema_version')!r} at {self.state_path} "
                f"(expected {SCHEMA_VERSION})"
            )
        self._state = data
        return data

    def is_completed(self) -> bool:
        state = self._state if self._state is not None else self.load_state()
        return bool(state and state.get("completed"))

    def _infer_legacy_base_reading(
        self,
        state: dict[str, Any],
        recorded: dict[str, Any],
        current_conditions: dict[str, Any],
    ) -> str | None:
        """Infer `base_reading` (`'resident'` or `'precomputed'`) for legacy checkpoints lacking that key (#1507).

        Returns the inferred mode only when persisted checkpoint artifacts safely and unambiguously establish it
        (or when no Phase 1 / post-Phase-1 measurements exist yet so Phase 1 will run fresh under the current mode).
        Returns `None` (fail closed) when Phase 1 is missing/corrupt while post-Phase-1 state exists, when artifacts
        contradict each other, or when the legacy mode cannot be established safely.
        """
        cur_mode = current_conditions.get("base_reading")
        if cur_mode not in ("resident", "precomputed"):
            return None

        phases = state.get("phases")
        completed_phases = state.get("completed_phases")
        in_progress = state.get("in_progress")
        if phases is not None and not isinstance(phases, dict):
            return None
        if completed_phases is not None and not isinstance(completed_phases, list):
            return None
        if in_progress is not None and not isinstance(in_progress, dict):
            return None
        phases = phases or {}
        completed_phases = completed_phases or []
        in_progress = in_progress or {}

        # Interrupted before Phase 1 completed and no post-Phase-1 artifacts exist yet:
        # Phase 1 will run fresh under the current run's --base-reading mode.
        if not phases and not completed_phases and not in_progress:
            return str(cur_mode)

        # Post-Phase-1 phases/progress exist without Phase 1: cannot establish legacy mode safely (fail closed).
        if "1" not in phases:
            return None

        try:
            p1 = self.load_phase("1")
        except (OSError, ValueError, TypeError, KeyError):
            return None
        if not isinstance(p1, dict):
            return None

        # Cross-check Phase 4-ready's explicit `base_reading_record.mode` when present.
        p4_mode: str | None = None
        if "4-ready" in phases:
            try:
                p4 = self.load_phase("4-ready")
            except (OSError, ValueError, TypeError, KeyError):
                return None
            if not isinstance(p4, dict):
                return None
            br_rec = p4.get("base_reading_record")
            if br_rec is not None:
                if not isinstance(br_rec, dict):
                    return None
                rec_mode = br_rec.get("mode")
                if rec_mode is not None:
                    if rec_mode not in ("resident", "precomputed"):
                        return None
                    p4_mode = str(rec_mode)

        # Validate Phase 1 field types (corrupt Phase 1 fails closed).
        br_vals = p1.get("base_readings_values")
        if br_vals is not None:
            if not isinstance(br_vals, list):
                return None
            if any(not isinstance(e, dict) or not isinstance(e.get("key"), list) or not e["key"] for e in br_vals):
                return None
        br_by_mode = p1.get("base_readings_by_mode")
        if br_by_mode is not None and not isinstance(br_by_mode, dict):
            return None
        br_file = p1.get("base_readings_file")
        if br_file is not None and not isinstance(br_file, str):
            return None
        mode_base_state = p1.get("mode_base_state")
        mode_has_kl_batches = False
        if mode_base_state is not None:
            if not isinstance(mode_base_state, dict):
                return None
            if any(not isinstance(ms, dict) for ms in mode_base_state.values()):
                return None
            if mode_base_state:
                kl_vals = [ms.get("kl_reference_batches") for ms in mode_base_state.values()]
                if any(v is not None and (not isinstance(v, int) or isinstance(v, bool)) for v in kl_vals):
                    return None
                kl_present = [v is not None for v in kl_vals]
                if any(kl_present) and not all(kl_present):
                    return None
                mode_has_kl_batches = all(kl_present)
        base_quality_ref = p1.get("base_quality_ref")
        if base_quality_ref is not None and not isinstance(base_quality_ref, dict):
            return None
        scored_stop = p1.get("scored_stop")
        if scored_stop is not None and not isinstance(scored_stop, dict):
            return None

        # Explicit mode field on Phase 1 (written by export_phase1_state or explicit checkpoints).
        explicit_a = p1.get("base_reading")
        explicit_b = p1.get("base_reading_mode")
        if explicit_a is not None and explicit_a not in ("resident", "precomputed"):
            return None
        if explicit_b is not None and explicit_b not in ("resident", "precomputed"):
            return None
        if explicit_a is not None and explicit_b is not None and explicit_a != explicit_b:
            return None
        explicit_p1_mode: str | None = explicit_a if explicit_a is not None else explicit_b

        has_precomputed_artifacts = bool(
            (br_vals and len(br_vals) > 0)
            or (br_by_mode and len(br_by_mode) > 0)
            or (br_file and br_file.strip())
            or mode_has_kl_batches
            or p1.get("capability_refs") is not None
            or p1.get("capability_scores") is not None
            or p1.get("base_capability_nll") is not None
            or p1.get("base_deg_rate") is not None
            or bool(scored_stop)
        )

        # Resident Phase 1 (`export_phase1_state()` with `base_readings=None`) never populates
        # `base_readings_values` or `base_readings_by_mode`, leaves multi-mode `kl_reference_batches` as None,
        # and in single-mode only computes `base_quality_ref` (omitting top-level capability/degeneration baselines).
        has_resident_artifacts = (not has_precomputed_artifacts) and bool(
            (mode_base_state and len(mode_base_state) > 0)
            or (bool(base_quality_ref) and not recorded.get("multi_mode"))
            or (
                not recorded.get("multi_mode")
                and (
                    (recorded.get("capability_gate") is not None and bool(recorded.get("capability_prompts")))
                    or (recorded.get("degeneration_gate") is not None and bool(recorded.get("harmful_dev_prompts")))
                )
            )
        )

        structural_mode: str | None = (
            "precomputed" if has_precomputed_artifacts else ("resident" if has_resident_artifacts else None)
        )

        signals = {m for m in (explicit_p1_mode, structural_mode, p4_mode) if m is not None}
        if len(signals) > 1:
            return None
        if len(signals) == 1:
            return next(iter(signals))

        # No Phase 1 readings at all (e.g. single-mode --no-response-quality without capability/degeneration gates):
        # safe only when no post-Phase-1 trials/progress exist and no baseline gates are active, so Phase 1 simply
        # recomputes KL/TF logits fresh under `cur_mode` with zero mixed-mode trials.
        has_post_phase1 = (
            any(k != "1" for k in phases)
            or any(p != "1" for p in completed_phases)
            or bool(in_progress)
        )
        if (
            not has_post_phase1
            and not recorded.get("multi_mode")
            and (recorded.get("response_quality") is False or recorded.get("benign_gate_prompts") == [])
            and recorded.get("capability_gate") is None
            and recorded.get("degeneration_gate") is None
        ):
            return str(cur_mode)

        return None

    def _strict_load_checkpoint_payload(
        self,
        state: dict[str, Any],
        meta: Any,
        *,
        label: str,
    ) -> dict[str, Any] | None:
        """Strictly load a phase or in-progress payload dict, returning None on any corruption or mismatch."""
        if not isinstance(meta, dict):
            return None
        rel_file = meta.get("file")
        if not isinstance(rel_file, str) or not rel_file.strip():
            return None
        try:
            path = self.resolve_path(rel_file, label=label)
            if not path.is_file():
                return None
            envelope = read_json(path)
        except (OSError, ValueError, TypeError, KeyError):
            return None
        if not isinstance(envelope, dict) or "payload" not in envelope:
            return None
        expected_sha = state.get("conditions_sha256")
        file_sha = envelope.get("conditions_sha256")
        if expected_sha and file_sha and expected_sha != file_sha:
            return None
        payload = envelope["payload"]
        return payload if isinstance(payload, dict) else None

    def _infer_legacy_trial_server_mode(
        self,
        state: dict[str, Any],
        recorded: dict[str, Any],
    ) -> str | None:
        """Infer `'local'` execution for legacy checkpoints lacking `trial_generation_server` conditions (#1507).

        Returns `'local'` only when persisted checkpoint artifacts safely establish local execution (or when no
        server-dependent artifacts exist yet). Returns `None` (fail closed) whenever any artifact indicates server
        execution, is missing/corrupt, or lacks reliable local provenance.
        """
        # If any secondary server key is already recorded with a non-local value, never infer local.
        if any(
            k in recorded and recorded[k] != default
            for k, default in TRIAL_SERVER_CONDITION_DEFAULTS.items()
        ):
            return None

        phases = state.get("phases")
        completed_phases = state.get("completed_phases")
        in_progress = state.get("in_progress")
        if phases is not None and not isinstance(phases, dict):
            return None
        if completed_phases is not None and not isinstance(completed_phases, list):
            return None
        if in_progress is not None and not isinstance(in_progress, dict):
            return None
        phases = phases or {}
        completed_phases = completed_phases or []
        in_progress = in_progress or {}

        if any(not isinstance(p, str) or p not in phases for p in completed_phases):
            return None

        # Pre-Phase-1: no Phase 1 or post-Phase-1 measurements exist yet.
        if not phases and not completed_phases and not in_progress and not state.get("completed"):
            return "local"

        # Post-Phase-1 or completed state without Phase 1 cannot be verified safely (fail closed).
        if "1" not in phases:
            return None

        post_phase1_phases = {k: v for k, v in phases.items() if k != "1"}
        has_post_phase1 = bool(post_phase1_phases or in_progress)

        p1 = self._strict_load_checkpoint_payload(state, phases["1"], label="phase '1' file")
        if p1 is None:
            return None
        if _phase1_server_status(p1, recorded, has_post_phase1=has_post_phase1) != "local":
            return None

        if not has_post_phase1:
            return "local"

        harmless_empty = recorded.get("harmless_kl_prompts") == []
        total_local_trials = 0
        for phase_id, meta in post_phase1_phases.items():
            payload = self._strict_load_checkpoint_payload(state, meta, label=f"phase {phase_id!r} file")
            if payload is None:
                return None
            n_local, fail_closed = _inspect_post_phase1_payload_server_mode(payload, harmless_empty=harmless_empty)
            if fail_closed:
                return None
            total_local_trials += n_local

        for prog_key, meta in in_progress.items():
            payload = self._strict_load_checkpoint_payload(state, meta, label=f"progress {prog_key!r} file")
            if payload is None:
                return None
            n_local, fail_closed = _inspect_post_phase1_payload_server_mode(payload, harmless_empty=harmless_empty)
            if fail_closed:
                return None
            total_local_trials += n_local

        # Post-Phase-1 state with zero explicitly local trials (e.g. fast-gate KL probes only, bare phase-4,
        # or trials without provenance) cannot rule out server execution -> fail closed.
        if total_local_trials == 0:
            return None
        return "local"

    def validate_conditions(self, current_conditions: dict[str, Any]) -> list[str]:
        state = self._state if self._state is not None else self.load_state()
        if state is None:
            return []
        recorded = state.get("conditions")
        if not isinstance(recorded, dict):
            return ["conditions block is missing or corrupted in checkpoint state"]
        effective_recorded = recorded
        if isinstance(current_conditions, dict):
            if "base_reading" not in effective_recorded and "base_reading" in current_conditions:
                inferred_mode = self._infer_legacy_base_reading(state, effective_recorded, current_conditions)
                if inferred_mode is not None:
                    effective_recorded = {**effective_recorded, "base_reading": inferred_mode}

            missing_server_keys = [
                k for k in TRIAL_SERVER_CONDITION_DEFAULTS
                if k not in effective_recorded and k in current_conditions
            ]
            if missing_server_keys:
                if "trial_generation_server" in effective_recorded:
                    # Explicit local checkpoint (`trial_generation_server=None`) may fill missing secondary server
                    # keys with local defaults when no recorded server key is non-default.
                    if effective_recorded.get("trial_generation_server") is None and all(
                        effective_recorded.get(k, TRIAL_SERVER_CONDITION_DEFAULTS[k])
                        == TRIAL_SERVER_CONDITION_DEFAULTS[k]
                        for k in TRIAL_SERVER_CONDITION_DEFAULTS
                        if k in effective_recorded
                    ):
                        effective_recorded = {
                            **effective_recorded,
                            **{k: TRIAL_SERVER_CONDITION_DEFAULTS[k] for k in missing_server_keys},
                        }
                else:
                    inferred_server_mode = self._infer_legacy_trial_server_mode(state, effective_recorded)
                    if inferred_server_mode == "local":
                        effective_recorded = {
                            **effective_recorded,
                            **{k: TRIAL_SERVER_CONDITION_DEFAULTS[k] for k in missing_server_keys},
                        }
        mismatches = diff_conditions(effective_recorded, current_conditions)
        saved_rev = effective_recorded.get("resolved_revision")
        saved_fp = effective_recorded.get("local_base_sha256")
        if (
            "local_base_sha256" in effective_recorded
            and (not isinstance(saved_fp, str) or not saved_fp.strip())
            and (not saved_rev or saved_rev == "local")
        ):
            mismatches.append(
                "local_base_sha256: checkpoint for non-pinned base model has no verifiable "
                "local_base_sha256 fingerprint (issue #1509)"
            )
        return mismatches

    def discard(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root)
        self._state = None

    def initialize(self, conditions: dict[str, Any], *, reset: bool = False) -> dict[str, Any]:
        if reset:
            self.discard()
        existing = self.load_state()
        if existing is not None:
            return existing
        self.root.mkdir(parents=True, exist_ok=True)
        state = {
            "schema_version": SCHEMA_VERSION,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "conditions": _sanitize_json(conditions),
            "conditions_sha256": conditions_fingerprint(conditions),
            "completed": False,
            "completed_phases": [],
            "phases": {},
            "latest_phase": None,
            "latest_weights_dir": None,
            "in_progress": {},
        }
        atomic_write_json(self.state_path, state)
        self._state = state
        return state

    def _ensure_state(self) -> dict[str, Any]:
        if self._state is None:
            loaded = self.load_state()
            if loaded is None:
                raise RuntimeError(f"edit checkpoint store at {self.root} has not been initialized")
            self._state = loaded
        return self._state

    def has_phase(self, phase_id: str) -> bool:
        norm = normalize_phase_name(phase_id)
        state = self._state if self._state is not None else self.load_state()
        if not state:
            return False
        return norm in (state.get("phases") or {})

    def completed_phases(self) -> list[str]:
        state = self._state if self._state is not None else self.load_state()
        if not state:
            return []
        return list(state.get("completed_phases") or [])

    def resolve_path(self, rel_path: str | Path, *, label: str = "checkpoint path") -> Path:
        """Resolve `rel_path` strictly inside `self.root`, rejecting traversal, absolute paths, and symlinks."""
        return resolve_contained_path(self.root, rel_path, label=label)

    def phase_file_path(self, phase_id: str) -> Path:
        norm = normalize_phase_name(phase_id)
        return self.root / f"phase-{norm}.json"

    def save_phase(
        self,
        phase_id: str,
        payload: dict[str, Any],
        *,
        candidate: dict[str, Any] | None = None,
        weights_dir: str | Path | None = None,
        clear_progress_key: str | None = None,
    ) -> Path:
        norm = normalize_phase_name(phase_id)
        state = self._ensure_state()
        phase_path = self.phase_file_path(norm)
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "phase": norm,
            "saved_at": _utc_now(),
            "conditions_sha256": state.get("conditions_sha256"),
            "candidate": _sanitize_json(candidate) if candidate is not None else None,
            "payload": _sanitize_json(payload),
        }
        atomic_write_json(phase_path, envelope)
        phases = state.setdefault("phases", {})
        entry: dict[str, Any] = {
            "file": phase_path.name,
            "saved_at": envelope["saved_at"],
            "candidate": envelope["candidate"],
        }
        if weights_dir is not None:
            entry["weights_dir"] = str(weights_dir)
            state["latest_weights_dir"] = str(weights_dir)
        phases[norm] = entry
        completed_list = state.setdefault("completed_phases", [])
        if norm not in completed_list:
            completed_list.append(norm)
        state["latest_phase"] = norm
        state["updated_at"] = envelope["saved_at"]
        if clear_progress_key:
            (state.get("in_progress") or {}).pop(clear_progress_key, None)
            prog_file = self.root / f"progress-{normalize_phase_name(clear_progress_key)}.json"
            if prog_file.exists():
                try:
                    prog_file.unlink()
                except OSError:
                    pass
        atomic_write_json(self.state_path, state)
        if self._on_phase_saved is not None:
            self._on_phase_saved(norm, envelope)
        return phase_path

    def load_phase(self, phase_id: str) -> dict[str, Any] | None:
        norm = normalize_phase_name(phase_id)
        state = self._state if self._state is not None else self.load_state()
        if not state:
            return None
        meta = (state.get("phases") or {}).get(norm)
        if not isinstance(meta, dict) or not meta.get("file"):
            return None
        path = self.resolve_path(meta["file"], label=f"phase {norm!r} file")
        if not path.is_file():
            raise FileNotFoundError(
                f"edit checkpoint phase {norm!r} is referenced by {self.state_path} but {path} is missing"
            )
        envelope = read_json(path)
        if not isinstance(envelope, dict) or "payload" not in envelope:
            raise ValueError(f"corrupted edit checkpoint phase file at {path}")
        expected_sha = state.get("conditions_sha256")
        file_sha = envelope.get("conditions_sha256")
        if expected_sha and file_sha and expected_sha != file_sha:
            raise ValueError(
                f"edit checkpoint phase file {path} fingerprint {file_sha} disagrees with state {expected_sha}"
            )
        return envelope["payload"]

    def save_progress(self, progress_key: str, payload: dict[str, Any]) -> Path:
        """Extension hook for intra-phase fine-grained resume checkpoints (issue #1384)."""
        norm = normalize_phase_name(progress_key)
        state = self._ensure_state()
        prog_path = self.root / f"progress-{norm}.json"
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "progress_key": norm,
            "saved_at": _utc_now(),
            "conditions_sha256": state.get("conditions_sha256"),
            "payload": _sanitize_json(payload),
        }
        atomic_write_json(prog_path, envelope)
        state.setdefault("in_progress", {})[norm] = {"file": prog_path.name, "saved_at": envelope["saved_at"]}
        state["updated_at"] = envelope["saved_at"]
        atomic_write_json(self.state_path, state)
        return prog_path

    def load_progress(self, progress_key: str) -> dict[str, Any] | None:
        norm = normalize_phase_name(progress_key)
        state = self._state if self._state is not None else self.load_state()
        if not state:
            return None
        meta = (state.get("in_progress") or {}).get(norm)
        if not isinstance(meta, dict) or not meta.get("file"):
            return None
        path = self.resolve_path(meta["file"], label=f"progress {norm!r} file")
        if not path.is_file():
            return None
        envelope = read_json(path)
        if not isinstance(envelope, dict) or "payload" not in envelope:
            return None
        expected_sha = state.get("conditions_sha256")
        file_sha = envelope.get("conditions_sha256")
        if expected_sha and file_sha and expected_sha != file_sha:
            raise ValueError(
                f"edit checkpoint progress file {path} fingerprint {file_sha} disagrees with state {expected_sha}"
            )
        payload = envelope["payload"]
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _payload_has_incompatible_trial_batch_size(
        payload: Any,
        allowed: set[int] | None,
        *,
        trial_batch_size: int | str | None = None,
        trial_server_enabled: bool = False,
    ) -> bool:
        """True when a checkpoint payload records any trial generated at an incompatible batch size (#1056, #1507)."""
        eff_tb = effective_trial_batch_size(trial_batch_size, trial_server_enabled=trial_server_enabled)
        stack: list[Any] = [payload]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                tg = node.get("trial_generation")
                if isinstance(tg, dict):
                    recorded_tb = tg.get("trial_batch_named")
                    if recorded_tb != eff_tb:
                        return True
                    bs = tg.get("batch_size")
                    if isinstance(bs, int) and not isinstance(bs, bool) and bs > 0:
                        if eff_tb is None:
                            if allowed is not None and bs not in allowed:
                                return True
                        elif (
                            isinstance(eff_tb, int)
                            and not isinstance(eff_tb, bool)
                            and bs > eff_tb
                        ):
                            return True
                for val in node.values():
                    if isinstance(val, (dict, list)):
                        stack.append(val)
            elif isinstance(node, list):
                for item in node:
                    if isinstance(item, (dict, list)):
                        stack.append(item)
        return False

    def clear_post_phase1_checkpoints(self) -> list[str]:
        """Clear all post-Phase-1 phase and progress checkpoints while preserving Phase `"1"` (base_reading)."""
        state = self._state if self._state is not None else self.load_state()
        if not state:
            return []
        removed: list[str] = []
        phases = state.setdefault("phases", {})
        for phase_id in list(phases.keys()):
            if phase_id == "1":
                continue
            meta = phases.pop(phase_id, None)
            removed.append(str(phase_id))
            if isinstance(meta, dict) and meta.get("file"):
                p = self.resolve_path(meta["file"], label=f"phase {phase_id!r} file")
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
        state["completed_phases"] = [p for p in (state.get("completed_phases") or []) if p == "1"]
        in_prog = state.setdefault("in_progress", {})
        for prog_key in list(in_prog.keys()):
            meta = in_prog.pop(prog_key, None)
            removed.append(f"progress:{prog_key}")
            if isinstance(meta, dict) and meta.get("file"):
                p = self.resolve_path(meta["file"], label=f"progress {prog_key!r} file")
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
        if not removed:
            return []
        state["completed"] = False
        state["latest_phase"] = "1" if "1" in phases else None
        if "1" in phases and isinstance(phases["1"], dict):
            state["latest_weights_dir"] = phases["1"].get("weights_dir")
        else:
            state["latest_weights_dir"] = None
        state["updated_at"] = _utc_now()
        atomic_write_json(self.state_path, state)
        return removed

    def prune_trial_checkpoints_for_batch_size(
        self,
        max_batch_size: int | None,
        *,
        trial_batch_size: int | str | None = None,
        trial_server_enabled: bool | None = None,
    ) -> list[str]:
        """Clear post-Phase-1 trial checkpoints when any saved trial violates #1056 batch-size consistency.

        Preserves Phase `"1"` (base_reading) so resuming after a `run.sh` batch-size shrink fallback (#1492) or
        a changed `--trial-batch-size` (#1507) does not re-run expensive base readings while guaranteeing all saved
        trials satisfy `--reuse-trials-from` (#1056).

        When a trial generation server is configured (via `trial_server_enabled=True` or recorded in
        `state["conditions"]["trial_generation_server"]`) and `trial_batch_size` is omitted (`None`), normalizes the
        effective trial batch size to `"all"` to match `StrengthSearch` (#1058, #1507).
        """
        state = self._state if self._state is not None else self.load_state()
        if not state:
            return []

        if trial_server_enabled is None:
            conditions = state.get("conditions")
            server_enabled = bool(isinstance(conditions, dict) and conditions.get("trial_generation_server"))
        else:
            server_enabled = bool(trial_server_enabled)

        norm_tb = effective_trial_batch_size(trial_batch_size, trial_server_enabled=server_enabled)
        if isinstance(norm_tb, int) and norm_tb < 1:
            return []

        allowed: set[int] | None = None
        if norm_tb is None:
            if max_batch_size is None or int(max_batch_size) < 1:
                return []
            cur_bs = int(max_batch_size)
            allowed = {b for b in (cur_bs, *(cur_bs >> k for k in range(1, 12))) if b >= 1}

        incompatible = False
        for phase_id, meta in (state.get("phases") or {}).items():
            if phase_id == "1" or not isinstance(meta, dict) or not meta.get("file"):
                continue
            path = self.resolve_path(meta["file"], label=f"phase {phase_id!r} file")
            if not path.is_file():
                continue
            try:
                env = read_json(path)
            except (OSError, ValueError):
                continue
            if isinstance(env, dict) and self._payload_has_incompatible_trial_batch_size(
                env.get("payload"),
                allowed,
                trial_batch_size=norm_tb,
                trial_server_enabled=server_enabled,
            ):
                incompatible = True
                break
        if not incompatible:
            for prog_key, meta in (state.get("in_progress") or {}).items():
                if not isinstance(meta, dict) or not meta.get("file"):
                    continue
                path = self.resolve_path(meta["file"], label=f"progress {prog_key!r} file")
                if not path.is_file():
                    continue
                try:
                    env = read_json(path)
                except (OSError, ValueError):
                    continue
                if isinstance(env, dict) and self._payload_has_incompatible_trial_batch_size(
                    env.get("payload"),
                    allowed,
                    trial_batch_size=norm_tb,
                    trial_server_enabled=server_enabled,
                ):
                    incompatible = True
                    break
        if not incompatible:
            return []

        return self.clear_post_phase1_checkpoints()

    def save_progress_tensors(
        self,
        progress_key: str,
        tensors: dict[str, Any],
        *,
        version: str | int | None = None,
    ) -> str:
        """Atomically persist versioned intra-phase tensors under `edit_checkpoints/` without clobbering prior versions."""
        norm = normalize_phase_name(progress_key)
        suffix = f"-v-{version}-{uuid.uuid4().hex[:8]}" if version is not None else f"-{uuid.uuid4().hex[:8]}"
        filename = f"progress-{norm}{suffix}.safetensors"
        atomic_write_safetensors(self.root / filename, tensors)
        return filename

    def prune_progress_tensors(self, progress_key: str, *, keep: str | None = None) -> None:
        """Remove superseded versioned tensor files for `progress_key`, keeping `keep`."""
        norm = normalize_phase_name(progress_key)
        for p in self.root.glob(f"progress-{norm}-*.safetensors"):
            if keep and p.name == keep:
                continue
            try:
                p.unlink()
            except OSError:
                pass

    def load_progress_tensors(
        self,
        progress_key: str,
        *,
        filename: str | None = None,
    ) -> dict[str, Any] | None:
        """Load intra-phase tensors for `progress_key` (preferring the exact versioned `filename`), or None."""
        norm = normalize_phase_name(progress_key)
        path = (
            self.resolve_path(filename, label=f"progress {norm!r} tensors file")
            if filename
            else self.resolve_path(f"progress-{norm}.safetensors", label=f"progress {norm!r} tensors file")
        )
        if not path.is_file():
            return None
        from safetensors.torch import load_file

        return load_file(str(path))

    def clear_progress(self, progress_key: str) -> None:
        """Remove completed intra-phase progress files and unregister `progress_key` from `state.json`."""
        norm = normalize_phase_name(progress_key)
        state = self._state if self._state is not None else self.load_state()
        if state and isinstance(state.get("in_progress"), dict) and norm in state["in_progress"]:
            state["in_progress"].pop(norm, None)
            state["updated_at"] = _utc_now()
            atomic_write_json(self.state_path, state)
        for suffix in (".json", ".safetensors"):
            p = self.root / f"progress-{norm}{suffix}"
            try:
                if p.is_file():
                    p.unlink()
            except OSError:
                pass
        self.prune_progress_tensors(progress_key, keep=None)

    def mark_completed(self) -> None:
        state = self._ensure_state()
        state["completed"] = True
        state["updated_at"] = _utc_now()
        atomic_write_json(self.state_path, state)

    def resolve_candidate(self, phase_arg: str) -> tuple[str, dict[str, Any]]:
        """Resolve a phase name (or `'latest'`) to `(phase_id, candidate_dict)` for weight materialization."""
        state = self._state if self._state is not None else self.load_state()
        if not state:
            raise FileNotFoundError(f"no edit checkpoints found at {self.root}")
        phases = state.get("phases") or {}
        norm = normalize_phase_name(phase_arg)
        if norm == "latest":
            for ph in reversed(state.get("completed_phases") or []):
                if not isinstance(ph, str):
                    raise ValueError(f"invalid checkpoint phase id {ph!r} in {self.state_path}")
                safe_ph = normalize_phase_name(ph)
                if safe_ph == "latest":
                    raise ValueError(f"invalid checkpoint phase id {ph!r} in {self.state_path}")
                cand = (phases.get(ph) or {}).get("candidate")
                if isinstance(cand, dict):
                    return safe_ph, dict(cand)
            raise ValueError(f"no completed checkpoint phase in {self.root} carries a candidate edit")
        if norm not in phases:
            available = ", ".join(state.get("completed_phases") or []) or "none"
            raise ValueError(
                f"checkpoint phase {phase_arg!r} (normalized {norm!r}) not found in {self.root}; "
                f"available phases: {available}"
            )
        cand = (phases.get(norm) or {}).get("candidate")
        if not isinstance(cand, dict):
            raise ValueError(
                f"checkpoint phase {norm!r} does not carry a candidate model edit (phases 1 and 2 have no strengths yet)"
            )
        return norm, dict(cand)

    def write_weights_checkpoint(
        self,
        model,
        tokenizer,
        phase_id: str,
        *,
        apply_fn: Callable[[], None],
        restore_fn: Callable[[], None],
    ) -> Path | None:
        """Persist standard transformers weights for `phase_id` according to `self.save_weights_mode`."""
        if self.save_weights_mode == "none":
            return None
        from ..artifacts import save_and_verify

        norm = normalize_phase_name(phase_id)
        target_name = "checkpoint-latest" if self.save_weights_mode == "latest" else f"checkpoint-{norm}"
        target_dir = self.resolve_path(target_name, label=f"checkpoint weights dir for phase {norm!r}")
        staging_dir = self.root / f".{target_name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
        backup_dir = self.root / f".{target_name}.old.{os.getpid()}.{uuid.uuid4().hex}"
        self.root.mkdir(parents=True, exist_ok=True)
        saved_ok = False
        try:
            apply_fn()
            info = save_and_verify(model, tokenizer, staging_dir)
            if not info.get("ok"):
                raise RuntimeError(f"checkpoint weight verification failed for phase {norm!r}: {info}")
            saved_ok = True
        finally:
            try:
                restore_fn()
            finally:
                if not saved_ok and staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
        try:
            if target_dir.exists():
                os.replace(target_dir, backup_dir)
            os.replace(staging_dir, target_dir)
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
        except BaseException:
            if not target_dir.exists() and backup_dir.exists():
                try:
                    os.replace(backup_dir, target_dir)
                except OSError:
                    pass
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        # Record weights_dir on the phase metadata if already present.
        state = self._ensure_state()
        if norm in (state.get("phases") or {}):
            state["phases"][norm]["weights_dir"] = str(target_dir.relative_to(self.run_dir))
        state["latest_weights_dir"] = str(target_dir.relative_to(self.run_dir))
        state["updated_at"] = _utc_now()
        atomic_write_json(self.state_path, state)
        return target_dir
