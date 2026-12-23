"""Per-model evaluation condition profiles shared across capability, agentic, and server paths (issue #922).

Evaluation metrics move significantly with context length, output token cap, thinking-on/off sampling,
chat-template toggles, EOS tokens, and Terminal-Bench attempt counts. This module defines a strict YAML/JSON
profile schema, loads repository presets from ``configs/profiles/``, reads local model ``config.json`` and
``generation_config.json`` without network access, resolves values in strict precedence order with per-field
provenance, and refuses to silently guess sampling defaults when a thinking mode is requested without
determined sampling parameters.

Precedence order (highest to lowest):
1. ``explicit``: CLI flags named by the caller
2. ``file``: user-provided profile file (``--eval-profile <path>``, YAML or JSON)
3. ``preset``: built-in repository preset under ``configs/profiles/``
4. ``config``: local model ``config.json`` and ``generation_config.json``
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .chat_template import canonical_chat_template_kwargs, parse_chat_template_kwargs
from .config import (
    BUDGET_KEYS,
    HF_BACKENDS,
    VLLM_BACKENDS,
    _gen_kwargs_items,
    config_dir,
    default_config_root,
    generation_budget,
    parse_gen_kwargs,
)
from .environment import _iter_config_blocks

THINKING_MODES: tuple[str, ...] = ("on", "off")
SAMPLING_FIELDS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
)
SAMPLING_MODE_KEYS: tuple[str, ...] = ("thinking_on", "thinking_off")
PROFILE_TOP_KEYS: frozenset[str] = frozenset({
    "name",
    "models",
    "description",
    "notes",
    "context_length",
    "max_new_tokens",
    "sampling",
    "thinking_toggle",
    "eos_tokens",
    "agentic",
})
AGENTIC_KEYS: frozenset[str] = frozenset({"terminal_bench_attempts"})
DEFAULT_TERMINAL_BENCH_ATTEMPTS = 1

# Mapping between ablator-llama-cpp CLI sampling flag names and profile sampling field names.
LLAMA_CPP_SAMPLING_MAP: tuple[tuple[str, str], ...] = (
    ("temp", "temperature"),
    ("top_k", "top_k"),
    ("top_p", "top_p"),
    ("min_p", "min_p"),
    ("presence_penalty", "presence_penalty"),
    ("repeat_penalty", "repetition_penalty"),
)

_SAMPLING_KEY_HINTS: dict[str, str] = {
    "temp": "temperature",
    "repeat_penalty": "repetition_penalty",
    "n_predict": "top-level max_new_tokens",
    "max_new_tokens": "top-level max_new_tokens",
    "max_tokens": "top-level max_new_tokens",
}

_FLOAT_SAMPLING_FIELDS: frozenset[str] = frozenset({
    "temperature",
    "top_p",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
})


class MissingSamplingError(ValueError):
    """Raised when a thinking mode is requested and sampling parameters cannot be determined (issue #922)."""


def normalize_thinking_mode(mode: str | None) -> str | None:
    """Validate and normalize ``--thinking-mode`` (`'on'`, `'off'`, or `None`)."""
    if mode is None:
        return None
    if not isinstance(mode, str):
        raise ValueError(f"--thinking-mode must be 'on' or 'off', got {mode!r} (issue #922)")  # noqa: TRY004
    norm = mode.strip().lower()
    if norm not in THINKING_MODES:
        raise ValueError(f"--thinking-mode must be one of {THINKING_MODES}, got {mode!r} (issue #922)")
    return norm


def mode_key(mode: str) -> str:
    """Convert `'on'` / `'off'` to `'thinking_on'` / `'thinking_off'`."""
    norm = normalize_thinking_mode(mode)
    if norm is None:
        raise ValueError("thinking mode must be 'on' or 'off'")
    return f"thinking_{norm}"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_positive_int(value: Any, *, field: str, origin: str) -> int:
    if not _is_int(value) or value < 1:
        raise ValueError(f"{origin}: {field} must be a positive integer (>= 1), got {value!r} (issue #922)")
    return int(value)


def validate_sampling_field(key: str, value: Any, *, origin: str) -> int | float:
    """Validate a single sampling parameter value and normalize its numeric type."""
    if key not in SAMPLING_FIELDS:
        hint = _SAMPLING_KEY_HINTS.get(key)
        suffix = f" (use {hint!r} instead)" if hint else ""
        raise ValueError(
            f"{origin}: unknown sampling field {key!r}{suffix}; allowed: {', '.join(SAMPLING_FIELDS)} (issue #922)"
        )
    if key == "top_k":
        if not _is_int(value) or value < 0:
            raise ValueError(f"{origin}: sampling.top_k must be a non-negative integer, got {value!r} (issue #922)")
        return int(value)
    if not _is_finite_number(value):
        raise ValueError(f"{origin}: sampling.{key} must be a finite number, got {value!r} (issue #922)")
    num = float(value)
    if key == "temperature" and num < 0.0:
        raise ValueError(f"{origin}: sampling.temperature must be >= 0, got {value!r} (issue #922)")
    if key in ("top_p", "min_p") and not (0.0 <= num <= 1.0):
        raise ValueError(f"{origin}: sampling.{key} must be in [0, 1], got {value!r} (issue #922)")
    if key == "presence_penalty" and not (-2.0 <= num <= 2.0):
        raise ValueError(f"{origin}: sampling.presence_penalty must be in [-2, 2], got {value!r} (issue #922)")
    if key == "repetition_penalty" and num <= 0.0:
        raise ValueError(f"{origin}: sampling.repetition_penalty must be > 0, got {value!r} (issue #922)")
    return num


def validate_sampling_dict(raw: Any, *, origin: str = "profile") -> dict[str, int | float]:
    """Validate a sampling parameter mapping, rejecting unknown keys and out-of-range values."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{origin}: sampling block must be a mapping, got {type(raw).__name__} (issue #922)")  # noqa: TRY004
    unknown = sorted(set(raw.keys()) - set(SAMPLING_FIELDS))
    if unknown:
        hints = [f"{k!r} (use {_SAMPLING_KEY_HINTS[k]!r})" if k in _SAMPLING_KEY_HINTS else repr(k) for k in unknown]
        raise ValueError(
            f"{origin}: unknown sampling field(s): {', '.join(hints)}; "
            f"allowed: {', '.join(SAMPLING_FIELDS)} (issue #922)"
        )
    out: dict[str, int | float] = {}
    for key in SAMPLING_FIELDS:
        if key in raw and raw[key] is not None:
            out[key] = validate_sampling_field(key, raw[key], origin=origin)
    return out


def validate_thinking_toggle_entry(raw: Any, *, origin: str = "profile") -> dict[str, Any]:
    """Validate a single `thinking_toggle` chat-template kwargs mapping (aligned with issue #620)."""
    if not isinstance(raw, Mapping):
        raise ValueError(  # noqa: TRY004
            f"{origin}: thinking_toggle entry must be a mapping, got {type(raw).__name__} (issue #922)"
        )
    if not raw:
        return {}
    try:
        parsed = parse_chat_template_kwargs(dict(raw))
    except ValueError as exc:
        raise ValueError(f"{origin}: invalid thinking_toggle kwargs: {exc}") from None
    return dict(parsed or {})


def validate_eos_tokens(raw: Any, *, origin: str = "profile") -> list[int | str]:
    """Validate an `eos_tokens` sequence of non-negative integer token IDs or non-empty token strings."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(  # noqa: TRY004
            f"{origin}: eos_tokens must be a non-empty list of token IDs or strings, got {type(raw).__name__} "
            "(issue #922)"
        )
    out: list[int | str] = []
    seen: set[tuple[type, int | str]] = set()
    for idx, item in enumerate(raw):
        if _is_int(item) and item >= 0:
            norm: int | str = int(item)
        elif isinstance(item, str) and item != "":
            norm = item
        else:
            raise ValueError(
                f"{origin}: eos_tokens[{idx}] must be a non-negative integer or non-empty string, got {item!r} "
                "(issue #922)"
            )
        marker = (type(norm), norm)
        if marker not in seen:
            seen.add(marker)
            out.append(norm)
    if not out:
        raise ValueError(f"{origin}: eos_tokens must not be empty (issue #922)")
    return out


def validate_profile_dict(raw: Any, *, origin: str = "profile") -> dict[str, Any]:
    """Strictly validate a parsed YAML/JSON evaluation profile mapping."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{origin}: evaluation profile must be a mapping, got {type(raw).__name__} (issue #922)")  # noqa: TRY004
    unknown = sorted(set(raw.keys()) - PROFILE_TOP_KEYS)
    if unknown:
        raise ValueError(
            f"{origin}: unknown evaluation profile field(s): {', '.join(unknown)}; "
            f"allowed: {', '.join(sorted(PROFILE_TOP_KEYS))} (issue #922)"
        )

    out: dict[str, Any] = {}

    if raw.get("name") is not None:
        name = raw["name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{origin}: name must be a non-empty string, got {name!r} (issue #922)")
        out["name"] = name.strip()

    if raw.get("models") is not None:
        models = raw["models"]
        if isinstance(models, (str, bytes)) or not isinstance(models, Sequence):
            raise ValueError(
                f"{origin}: models must be a list of model identifiers, got {type(models).__name__} (issue #922)"
            )
        clean_models: list[str] = []
        for idx, item in enumerate(models):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"{origin}: models[{idx}] must be a non-empty string, got {item!r} (issue #922)"
                )
            clean_models.append(item.strip())
        if not clean_models:
            raise ValueError(f"{origin}: models must not be empty when specified (issue #922)")
        out["models"] = clean_models

    for text_field in ("description", "notes"):
        if raw.get(text_field) is not None:
            val = raw[text_field]
            if not isinstance(val, str):
                raise ValueError(f"{origin}: {text_field} must be a string, got {type(val).__name__} (issue #922)")
            out[text_field] = val

    if raw.get("context_length") is not None:
        out["context_length"] = _validate_positive_int(
            raw["context_length"], field="context_length", origin=origin
        )

    if raw.get("max_new_tokens") is not None:
        out["max_new_tokens"] = _validate_positive_int(
            raw["max_new_tokens"], field="max_new_tokens", origin=origin
        )

    if raw.get("sampling") is not None:
        sampling_raw = raw["sampling"]
        if not isinstance(sampling_raw, Mapping):
            raise ValueError(
                f"{origin}: sampling must be a mapping with thinking_on / thinking_off blocks, "
                f"got {type(sampling_raw).__name__} (issue #922)"
            )
        bad_modes = sorted(set(sampling_raw.keys()) - set(SAMPLING_MODE_KEYS))
        if bad_modes:
            raise ValueError(
                f"{origin}: unknown sampling mode(s): {', '.join(bad_modes)}; "
                f"allowed: {', '.join(SAMPLING_MODE_KEYS)} (issue #922)"
            )
        sampling_out: dict[str, dict[str, int | float]] = {}
        for mkey in SAMPLING_MODE_KEYS:
            if mkey in sampling_raw and sampling_raw[mkey] is not None:
                validated = validate_sampling_dict(sampling_raw[mkey], origin=f"{origin}:sampling.{mkey}")
                if validated:
                    sampling_out[mkey] = validated
        if sampling_out:
            out["sampling"] = sampling_out

    if raw.get("thinking_toggle") is not None:
        toggle_raw = raw["thinking_toggle"]
        if not isinstance(toggle_raw, Mapping):
            raise ValueError(
                f"{origin}: thinking_toggle must be a mapping with thinking_on / thinking_off blocks, "
                f"got {type(toggle_raw).__name__} (issue #922)"
            )
        bad_modes = sorted(set(toggle_raw.keys()) - set(SAMPLING_MODE_KEYS))
        if bad_modes:
            raise ValueError(
                f"{origin}: unknown thinking_toggle mode(s): {', '.join(bad_modes)}; "
                f"allowed: {', '.join(SAMPLING_MODE_KEYS)} (issue #922)"
            )
        toggle_out: dict[str, dict[str, Any]] = {}
        for mkey in SAMPLING_MODE_KEYS:
            if mkey in toggle_raw and toggle_raw[mkey] is not None:
                toggle_out[mkey] = validate_thinking_toggle_entry(
                    toggle_raw[mkey], origin=f"{origin}:thinking_toggle.{mkey}"
                )
        if toggle_out:
            out["thinking_toggle"] = toggle_out

    if raw.get("eos_tokens") is not None:
        out["eos_tokens"] = validate_eos_tokens(raw["eos_tokens"], origin=origin)

    if raw.get("agentic") is not None:
        ag_raw = raw["agentic"]
        if not isinstance(ag_raw, Mapping):
            raise ValueError(f"{origin}: agentic must be a mapping, got {type(ag_raw).__name__} (issue #922)")
        bad_ag = sorted(set(ag_raw.keys()) - AGENTIC_KEYS)
        if bad_ag:
            raise ValueError(
                f"{origin}: unknown agentic field(s): {', '.join(bad_ag)}; "
                f"allowed: {', '.join(sorted(AGENTIC_KEYS))} (issue #922)"
            )
        ag_out: dict[str, Any] = {}
        if ag_raw.get("terminal_bench_attempts") is not None:
            ag_out["terminal_bench_attempts"] = _validate_positive_int(
                ag_raw["terminal_bench_attempts"],
                field="agentic.terminal_bench_attempts",
                origin=origin,
            )
        if ag_out:
            out["agentic"] = ag_out

    return out


def load_profile_file(path: str | Path) -> tuple[dict[str, Any], Path]:
    """Load and strictly validate a YAML or JSON evaluation profile file."""
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        raise ValueError(f"eval profile path is a directory, not a YAML/JSON file: {candidate} (issue #922)")
    if not candidate.is_file():
        raise ValueError(f"eval profile file not found: {candidate} (issue #922)")
    resolved = candidate.resolve()
    suffix = resolved.suffix.lower()
    if suffix not in (".yaml", ".yml", ".json"):
        raise ValueError(
            f"eval profile file {resolved} must have a .yaml, .yml, or .json extension (issue #922)"
        )
    try:
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"could not read eval profile file {resolved}: {exc} (issue #922)") from None
    if not text.strip():
        raise ValueError(f"eval profile file {resolved} is empty (issue #922)")
    try:
        parsed = json.loads(text) if suffix == ".json" else yaml.safe_load(text)
    except (ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"could not parse eval profile file {resolved}: {exc} (issue #922)") from None
    if parsed is None:
        raise ValueError(f"eval profile file {resolved} is empty (issue #922)")
    return validate_profile_dict(parsed, origin=str(resolved)), resolved


def packaged_profiles_dir() -> Path:
    """Built-in evaluation profile presets packaged inside the installed ``ablator`` distribution (issue #922)."""
    return Path(__file__).resolve().parent / "profiles"


def profile_search_dirs(
    config_root: Path | str | None = None,
    *,
    presets_dir: Path | str | None = None,
) -> list[Path]:
    """Directories searched for built-in repository and packaged presets, in priority order."""
    if presets_dir is not None:
        return [Path(presets_dir).expanduser()]
    candidates = [
        config_dir(config_root) / "profiles",
        default_config_root() / "profiles",
        packaged_profiles_dir(),
    ]
    seen: set[Path] = set()
    out: list[Path] = []
    for directory in candidates:
        try:
            key = directory.resolve()
        except OSError:
            key = directory
        if key not in seen:
            seen.add(key)
            out.append(directory)
    return out


def _load_presets_in_dir(directory: Path) -> list[tuple[dict[str, Any], Path]]:
    if not directory.is_dir():
        return []
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in (".yaml", ".yml", ".json")
    )
    return [load_profile_file(path) for path in files]


def list_presets(
    config_root: Path | str | None = None,
    *,
    presets_dir: Path | str | None = None,
) -> list[tuple[dict[str, Any], Path]]:
    """Load and validate all built-in evaluation profile presets from ``configs/profiles/`` and installed data."""
    found: list[tuple[dict[str, Any], Path]] = []
    seen_names: set[str] = set()
    for directory in profile_search_dirs(config_root, presets_dir=presets_dir):
        for profile, resolved in _load_presets_in_dir(directory):
            key = (profile.get("name") or resolved.stem).strip().lower()
            if key in seen_names:
                continue
            seen_names.add(key)
            found.append((profile, resolved))
    return found


def _norm_model_id(model: str | Path | None) -> str | None:
    if model is None:
        return None
    text = str(model).strip().rstrip("/")
    return text.lower() if text else None


def find_preset_by_name(
    name: str,
    *,
    config_root: Path | str | None = None,
    presets_dir: Path | str | None = None,
) -> tuple[dict[str, Any], Path] | None:
    """Find a built-in preset by its ``name`` field or filename stem (case-insensitive)."""
    wanted = name.strip().lower()
    if not wanted:
        return None
    for profile, path in list_presets(config_root, presets_dir=presets_dir):
        pname = (profile.get("name") or "").strip().lower()
        if wanted in (pname, path.stem.lower()):
            return profile, path
    return None


def find_preset_for_model(
    model: str | Path | None,
    *,
    base_model: str | Path | None = None,
    config_root: Path | str | None = None,
    presets_dir: Path | str | None = None,
) -> tuple[dict[str, Any], Path] | None:
    """Find a built-in preset whose ``models`` list matches ``model`` or ``base_model``."""
    candidates: list[str] = []
    for raw in (model, base_model):
        norm = _norm_model_id(raw)
        if norm and norm not in candidates:
            candidates.append(norm)
    if not candidates:
        return None
    dirs = profile_search_dirs(config_root, presets_dir=presets_dir)
    loaded_by_dir = [_load_presets_in_dir(d) for d in dirs]
    for cand in candidates:
        for dir_presets in loaded_by_dir:
            matches: list[tuple[dict[str, Any], Path]] = []
            for profile, path in dir_presets:
                listed = {_norm_model_id(m) for m in (profile.get("models") or [])}
                if cand in listed:
                    matches.append((profile, path))
            if len(matches) > 1:
                names = ", ".join(str(p) for _, p in matches)
                raise ValueError(f"multiple built-in eval presets match model {cand!r}: {names} (issue #922)")
            if len(matches) == 1:
                return matches[0]
    return None


def _hf_hub_cache_dirs(download_dir: str | Path | None = None) -> list[Path]:
    dirs: list[Path] = []
    if download_dir is not None and str(download_dir).strip():
        dirs.append(Path(download_dir).expanduser())
    for env_var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(env_var)
        if val and val.strip():
            dirs.append(Path(val).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home and hf_home.strip():
        dirs.append(Path(hf_home).expanduser() / "hub")
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        if xdg and xdg.strip():
            dirs.append(Path(xdg).expanduser() / "huggingface" / "hub")
        dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _safe_hub_file(snap_dir: Path, repo_root: Path, filename: str) -> Path | None:
    try:
        candidate = (snap_dir / filename).resolve()
        if candidate.is_relative_to(repo_root) and candidate.is_file():
            return candidate
    except OSError:
        return None
    return None


def find_local_model_dir(
    model: str | Path | None,
    revision: str | None = None,
    *,
    download_dir: str | Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate a local model directory or cached HF Hub snapshot without network calls.

    Returns ``(snapshot_or_local_dir, allowed_root)`` where ``allowed_root`` bounds symlink targets for
    Hub cache snapshots (``None`` for direct local directories).
    """
    if model is None:
        return None, None
    text = str(model).strip()
    if not text:
        return None, None
    candidate = Path(text).expanduser()
    if candidate.is_dir():
        return candidate.resolve(), None
    if candidate.is_file() and candidate.name in ("config.json", "generation_config.json"):
        return candidate.parent.resolve(), None

    clean_id = text.strip("/")
    if not clean_id or ".." in clean_id.split("/"):
        return None, None
    cache_name = "models--" + clean_id.replace("/", "--")
    for cache_root in _hf_hub_cache_dirs(download_dir):
        repo_dir = cache_root / cache_name
        if not repo_dir.is_dir():
            continue
        try:
            repo_root = repo_dir.resolve()
            snapshots_dir = repo_dir / "snapshots"
            snaps_root = snapshots_dir.resolve() if snapshots_dir.is_dir() else None
            refs_root = (repo_dir / "refs").resolve() if (repo_dir / "refs").is_dir() else None
        except OSError:
            continue
        if snaps_root is None:
            continue

        rev: str | None = revision.strip() if isinstance(revision, str) and revision.strip() else None
        if rev is None:
            if refs_root is not None:
                ref_main = repo_dir / "refs" / "main"
                try:
                    resolved_ref = ref_main.resolve()
                    if resolved_ref.is_relative_to(refs_root) and resolved_ref.is_file():
                        rev = resolved_ref.read_text(encoding="utf-8").strip() or None
                except (OSError, UnicodeError):
                    rev = None
        elif refs_root is not None:
            try:
                ref_cand = (repo_dir / "refs" / rev).resolve()
                if ref_cand.is_relative_to(refs_root) and ref_cand.is_file():
                    rev = ref_cand.read_text(encoding="utf-8").strip() or rev
            except (OSError, UnicodeError):
                pass

        if not rev:
            continue
        try:
            snap_dir = (snapshots_dir / rev).resolve()
            if snap_dir.is_relative_to(snaps_root) and snap_dir != snaps_root and snap_dir.is_dir():
                return snap_dir, repo_root
        except OSError:
            continue
    return None, None


def _read_json_mapping(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _extract_eos_from_mapping(data: Mapping[str, Any]) -> list[int | str] | None:
    raw = data.get("eos_token_id")
    if raw is None:
        return None
    if _is_int(raw) and raw >= 0:
        return [int(raw)]
    if isinstance(raw, list):
        out: list[int | str] = []
        seen: set[tuple[type, int | str]] = set()
        for item in raw:
            if _is_int(item) and item >= 0:
                norm: int | str = int(item)
            elif isinstance(item, str) and item != "":
                norm = item
            else:
                continue
            marker = (type(norm), norm)
            if marker not in seen:
                seen.add(marker)
                out.append(norm)
        return out or None
    return None


def read_local_model_config(
    model: str | Path | None,
    revision: str | None = None,
    *,
    download_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read Layer 4 evaluation settings from local ``config.json`` and ``generation_config.json`` (no network).

    - ``context_length``: native ``max_position_embeddings`` (or ``n_positions`` fallback) without YaRN extension.
    - ``eos_tokens``: all EOS token IDs from ``generation_config.json`` (falling back to ``config.json``).
    - ``max_new_tokens``: explicit positive integer ``max_new_tokens`` in ``generation_config.json``, if present.
    - ``sampling``: explicit valid sampling parameters in ``generation_config.json`` (skipped when ``do_sample``
      is explicitly ``false`` so Hugging Face boilerplate defaults are not mistaken for sampling recommendations).
    """
    model_dir, repo_root = find_local_model_dir(model, revision, download_dir=download_dir)
    empty: dict[str, Any] = {
        "config_dir": None,
        "context_length": None,
        "context_length_detail": None,
        "eos_tokens": None,
        "eos_tokens_detail": None,
        "max_new_tokens": None,
        "max_new_tokens_detail": None,
        "sampling": {},
        "sampling_details": {},
    }
    if model_dir is None:
        return empty

    cfg_path = (
        _safe_hub_file(model_dir, repo_root, "config.json")
        if repo_root is not None
        else (model_dir / "config.json")
    )
    gen_path = (
        _safe_hub_file(model_dir, repo_root, "generation_config.json")
        if repo_root is not None
        else (model_dir / "generation_config.json")
    )
    cfg = _read_json_mapping(cfg_path) or {}
    gen = _read_json_mapping(gen_path) or {}

    out = dict(empty)
    out["config_dir"] = str(model_dir)

    # 1. context_length from config.json (max_position_embeddings first, then n_positions; no YaRN extension).
    for where, block in _iter_config_blocks(cfg):
        for key in ("max_position_embeddings", "n_positions"):
            val = block.get(key)
            if _is_int(val) and val > 0:
                prefix = "" if where == "root" else f"{where.removeprefix('root.')}."
                out["context_length"] = int(val)
                out["context_length_detail"] = f"config.json:{prefix}{key} (no YaRN extension)"
                break
        if out["context_length"] is not None:
            break

    # 2. eos_tokens from generation_config.json (all EOS ids), falling back to config.json.
    eos = _extract_eos_from_mapping(gen)
    if eos is not None:
        out["eos_tokens"] = eos
        out["eos_tokens_detail"] = "generation_config.json:eos_token_id"
    else:
        for where, block in _iter_config_blocks(cfg):
            eos = _extract_eos_from_mapping(block)
            if eos is not None:
                prefix = "" if where == "root" else f"{where.removeprefix('root.')}."
                out["eos_tokens"] = eos
                out["eos_tokens_detail"] = f"config.json:{prefix}eos_token_id"
                break

    # 3. max_new_tokens from generation_config.json (only if explicitly set as positive integer).
    gen_max_new = gen.get("max_new_tokens")
    if _is_int(gen_max_new) and gen_max_new > 0:
        out["max_new_tokens"] = int(gen_max_new)
        out["max_new_tokens_detail"] = "generation_config.json:max_new_tokens"

    # 4. sampling fields from generation_config.json (skip when do_sample is explicitly false).
    if gen and gen.get("do_sample") is not False:
        sampling: dict[str, int | float] = {}
        details: dict[str, str] = {}
        for key in SAMPLING_FIELDS:
            if key in gen and gen[key] is not None:
                try:
                    sampling[key] = validate_sampling_field(key, gen[key], origin="generation_config.json")
                    details[key] = f"generation_config.json:{key}"
                except ValueError:
                    continue
        out["sampling"] = sampling
        out["sampling_details"] = details

    return out


def _source_entry(source: str, detail: str) -> dict[str, str]:
    return {"source": source, "detail": detail}


def _needs_json_gen_kwargs(mapping: Mapping[str, Any]) -> bool:
    for val in mapping.values():
        if isinstance(val, (list, dict)):
            return True
        if isinstance(val, str) and (any(ch.isspace() for ch in val) or "," in val or "\"" in val or "'" in val):
            return True
    return False


def format_lm_eval_gen_kwargs(mapping: Mapping[str, Any]) -> str:
    """Format a merged lm-eval ``gen_kwargs`` dict deterministically for CLI invocation and recording."""
    if not mapping:
        return ""
    if _needs_json_gen_kwargs(mapping):
        return json.dumps(dict(mapping), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    ordered_keys: list[str] = []
    for k in ("max_new_tokens", "max_gen_toks", "max_tokens", "max_completion_tokens", *SAMPLING_FIELDS):
        if k in mapping and k not in ordered_keys:
            ordered_keys.append(k)
    for k in sorted(mapping.keys(), key=str):
        if k not in ordered_keys:
            ordered_keys.append(k)
    parts: list[str] = []
    for k in ordered_keys:
        v = mapping[k]
        if isinstance(v, bool):
            parts.append(f"{k}={'True' if v else 'False'}")
        else:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def extract_explicit_gen_kwargs(
    raw: str | None,
    *,
    evalscope: bool = False,
    preserve_evalscope_cap_key: bool = True,
) -> tuple[int | None, dict[str, int | float], dict[str, Any]]:
    """Extract explicit ``(max_new_tokens, sampling, other_kwargs)`` from a caller's ``--gen-kwargs`` string.

    Validates cap syntax (via ``generation_budget`` for lm-eval) and sampling ranges so invalid explicit values
    fail fast instead of passing bad parameters to a harness.
    """
    if raw is None or not str(raw).strip():
        return None, {}, {}
    text = str(raw).strip()
    if text.startswith("{"):
        try:
            loaded = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"--gen-kwargs JSON could not be parsed: {exc} (issue #922)") from None
        if not isinstance(loaded, dict):
            raise ValueError(f"--gen-kwargs JSON must be an object, got {type(loaded).__name__} (issue #922)")
        parsed = dict(loaded)
    elif evalscope:
        bare = [item for item in _gen_kwargs_items(text) if "=" not in item]
        if bare:
            raise ValueError(
                f"--gen-kwargs {text!r} holds {bare!r}, which is not `key=value` (issue #922)"
            )
        parsed = parse_gen_kwargs(text)
    else:
        # Validate bare items, null caps, conflicting cap aliases, and non-positive integers.
        generation_budget(text)
        parsed = parse_gen_kwargs(text)

    named_caps = [k for k in BUDGET_KEYS if k in parsed]
    if len(named_caps) > 1 and len({repr(parsed[k]) for k in named_caps}) > 1:
        raise ValueError(
            f"--gen-kwargs {text!r} names conflicting token caps "
            f"({', '.join(f'{k}={parsed[k]!r}' for k in named_caps)}) (issue #922)"
        )
    explicit_cap: int | None = None
    if named_caps:
        cap_val = parsed[named_caps[0]]
        if cap_val is not None:
            explicit_cap = _validate_positive_int(cap_val, field=named_caps[0], origin="--gen-kwargs")
        else:
            raise ValueError(f"--gen-kwargs sets {named_caps[0]}=null (issue #922)")

    explicit_sampling: dict[str, int | float] = {}
    other: dict[str, Any] = {}
    for k, v in parsed.items():
        if k in BUDGET_KEYS:
            # Preserve exact cap key for evalscope #574 guard if caller passed max_new_tokens explicitly.
            if evalscope and preserve_evalscope_cap_key and k == "max_new_tokens" and "max_tokens" not in parsed:
                other[k] = v
            continue
        if k in SAMPLING_FIELDS:
            if v is not None:
                explicit_sampling[k] = validate_sampling_field(k, v, origin="--gen-kwargs")
            continue
        other[k] = v
    return explicit_cap, explicit_sampling, other


def extract_explicit_eos_tokens(other_kwargs: Mapping[str, Any] | None) -> list[int | str] | None:
    """Extract explicit EOS/stop token IDs from parsed ``--gen-kwargs`` extra fields, if present."""
    if not other_kwargs:
        return None
    raw: Any = None
    for key in ("eos_token_id", "stop_token_ids"):
        if key in other_kwargs and other_kwargs[key] is not None:
            raw = other_kwargs[key]
            break
    if raw is None and isinstance(other_kwargs.get("extra_body"), Mapping):
        eb = other_kwargs["extra_body"]
        if eb.get("stop_token_ids") is not None:
            raw = eb["stop_token_ids"]
    if raw is None:
        return None
    if _is_int(raw):
        return validate_eos_tokens([raw], origin="--gen-kwargs")
    return validate_eos_tokens(raw, origin="--gen-kwargs")


def unsupported_non_evalscope_gen_kwargs(explicit_other: Mapping[str, Any] | None) -> list[str]:
    """Return explicit ``--gen-kwargs`` keys that non-evalscope runners cannot forward or verify (issue #922)."""
    if not explicit_other:
        return []
    unsupported: list[str] = []
    for key, val in explicit_other.items():
        if key in ("eos_token_id", "stop_token_ids") and val is not None:
            continue
        if key == "extra_body" and isinstance(val, Mapping):
            extra_bad = [
                f"extra_body.{k}"
                for k, ev in val.items()
                if k != "stop_token_ids" or ev is None
            ]
            unsupported.extend(extra_bad)
            if not val:
                unsupported.append("extra_body")
            continue
        unsupported.append(str(key))
    return sorted(unsupported)


def _merge_stop_strings(existing: Any, extra_stops: list[str]) -> Any:
    if not extra_stops:
        return existing
    if existing is None:
        return list(extra_stops)
    items = [existing] if isinstance(existing, str) else list(existing) if isinstance(existing, list) else []
    out: list[str] = []
    seen: set[str] = set()
    for val in [*items, *extra_stops]:
        s = str(val)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


@dataclass(frozen=True)
class ResolvedEvalProfile:
    """Fully resolved evaluation profile with per-field provenance across all 4 precedence layers."""

    name: str | None
    model: str | None
    thinking_mode: str | None
    profile_file: str | None
    preset_name: str | None
    preset_path: str | None
    config_dir: str | None
    values: dict[str, Any]
    sources: dict[str, Any]
    config_eos_tokens: tuple[int | str, ...] | None = None
    config_context_length: int | None = None

    def has_custom_eos_tokens(self) -> bool:
        """Whether ``values['eos_tokens']`` specifies EOS tokens not confirmed by local model config."""
        eos = self.values.get("eos_tokens")
        if not eos:
            return False
        src = (self.sources.get("eos_tokens") or {}).get("source")
        if src == "config":
            return False
        return not (self.config_eos_tokens is not None and list(eos) == list(self.config_eos_tokens))

    def ensure_eos_enforceable(self, target: str) -> None:
        """Refuse when custom ``eos_tokens`` cannot be enforced by ``target`` (issue #922)."""
        if self.has_custom_eos_tokens():
            raise ValueError(
                f"{target} cannot enforce custom eval_profile eos_tokens={self.values['eos_tokens']!r} "
                "(they are not confirmed to match the checkpoint's generation_config.json / config.json); "
                "remove custom eos_tokens from the profile or run through a backend that enforces them "
                "(issue #922)"
            )

    def to_record(self) -> dict[str, Any]:
        """Plain JSON/YAML-serializable dict recorded in manifests, capability/agentic JSON, and server records."""
        return copy.deepcopy({
            "name": self.name,
            "model": self.model,
            "thinking_mode": self.thinking_mode,
            "profile_file": self.profile_file,
            "preset_name": self.preset_name,
            "preset_path": self.preset_path,
            "config_dir": self.config_dir,
            "values": self.values,
            "sources": self.sources,
        })

    def canonical(self) -> dict[str, Any]:
        """Canonical representation of effective evaluation conditions for equality comparisons."""
        canon = canonical_eval_profile(self.to_record())
        assert canon is not None
        return canon

    def lm_eval_gen_kwargs(
        self,
        explicit_raw: str | None = None,
        *,
        fallback_gen_kwargs: str | None = None,
        backend: str = "hf",
    ) -> str:
        """Build the effective lm-eval ``--gen-kwargs`` string, merging fallback, profile, EOS, and explicit CLI."""
        explicit_cap, explicit_sampling, explicit_other = extract_explicit_gen_kwargs(
            explicit_raw, evalscope=False
        )
        merged: dict[str, Any] = {}
        # 1. Lowest priority: fallback generation config (always parsed field by field, independent of cap).
        if fallback_gen_kwargs:
            fb_cap, fb_sampling, fb_other = extract_explicit_gen_kwargs(fallback_gen_kwargs, evalscope=False)
            merged.update(fb_other)
            if fb_cap is not None:
                merged["max_new_tokens"] = int(fb_cap)
            merged.update(fb_sampling)

        # 2. Profile overrides (cap, active sampling, and EOS tokens).
        if self.values.get("max_new_tokens") is not None:
            merged["max_new_tokens"] = int(self.values["max_new_tokens"])
        if isinstance(self.values.get("sampling"), dict):
            merged.update(self.values["sampling"])

        backend_name = str(backend or "hf").strip().lower()
        eos = self.values.get("eos_tokens")
        if eos:
            int_eos = [tok for tok in eos if _is_int(tok)]
            str_eos = [tok for tok in eos if isinstance(tok, str)]
            if int_eos:
                if backend_name in HF_BACKENDS:
                    merged["eos_token_id"] = list(int_eos)
                elif backend_name in VLLM_BACKENDS:
                    merged["stop_token_ids"] = list(int_eos)
                elif self.has_custom_eos_tokens():
                    raise ValueError(
                        f"lm-eval backend {backend_name!r} cannot enforce custom integer eval_profile "
                        f"eos_tokens={int_eos!r}; use string stop tokens or an hf/vllm backend (issue #922)"
                    )
            if str_eos:
                merged["until"] = _merge_stop_strings(merged.get("until"), str_eos)

        # 3. Highest priority: explicit CLI --gen-kwargs.
        if explicit_cap is not None:
            merged["max_new_tokens"] = int(explicit_cap)
        merged.update(explicit_sampling)
        merged.update(explicit_other)

        # Derive do_sample from temperature when profile or explicit sampling sets temperature (overriding any
        # fallback do_sample such as `do_sample=False`), or when do_sample is absent so lm-eval's
        # normalize_gen_kwargs does not let a task YAML's default `do_sample: false` reset temperature to 0.0.
        has_active_temp = (
            "temperature" in explicit_sampling
            or (isinstance(self.values.get("sampling"), dict) and "temperature" in self.values["sampling"])
        )
        if (
            "temperature" in merged
            and "do_sample" not in explicit_other
            and (has_active_temp or "do_sample" not in merged)
        ):
            merged["do_sample"] = float(merged["temperature"]) > 0.0

        # Hugging Face transformers.generate() does not accept `presence_penalty` and rejects it as an
        # unused model_kwarg. Drop a no-op 0.0 cleanly and fail fast on non-zero values rather than
        # silently ignoring the penalty or crashing mid-run inside lm-eval.
        if backend_name in HF_BACKENDS and "presence_penalty" in merged:
            pp = merged["presence_penalty"]
            if _is_finite_number(pp) and float(pp) == 0.0:
                merged.pop("presence_penalty")
            else:
                raise ValueError(
                    f"lm-eval Hugging Face backend ({backend_name!r}) does not support non-zero "
                    f"presence_penalty={pp!r} (transformers.generate rejects it); use --backend vllm "
                    "or explicitly override presence_penalty=0 in --gen-kwargs (issue #922)"
                )

        return format_lm_eval_gen_kwargs(merged)

    def evalscope_gen_kwargs(
        self,
        explicit_raw: str | None = None,
        *,
        fallback_gen_kwargs: str | None = None,
        server_engine: str | None = None,
    ) -> str | None:
        """Build the effective evalscope ``--generation-config`` JSON string (`max_tokens`, sampling, EOS)."""
        explicit_cap, explicit_sampling, explicit_other = extract_explicit_gen_kwargs(
            explicit_raw, evalscope=True, preserve_evalscope_cap_key=True
        )
        merged: dict[str, Any] = {}
        # If caller explicitly passed max_new_tokens without max_tokens, keep it intact so run_agentic's #574 guard
        # refuses it rather than silently rewriting an explicit flag.
        explicit_wrong_cap = "max_new_tokens" in explicit_other and "max_tokens" not in explicit_other

        # 1. Lowest priority: fallback generation config (always merged field by field).
        if fallback_gen_kwargs:
            fb_cap, fb_sampling, fb_other = extract_explicit_gen_kwargs(
                fallback_gen_kwargs, evalscope=True, preserve_evalscope_cap_key=False
            )
            merged.update(fb_other)
            if fb_cap is not None and not explicit_wrong_cap:
                merged["max_tokens"] = int(fb_cap)
            merged.update(fb_sampling)

        # 2. Profile overrides (cap, active sampling, and EOS tokens).
        if self.values.get("max_new_tokens") is not None and not explicit_wrong_cap:
            merged["max_tokens"] = int(self.values["max_new_tokens"])
        if isinstance(self.values.get("sampling"), dict):
            merged.update(self.values["sampling"])

        eos = self.values.get("eos_tokens")
        if eos:
            int_eos = [tok for tok in eos if _is_int(tok)]
            str_eos = [tok for tok in eos if isinstance(tok, str)]
            engine_name = str(server_engine or "").strip().lower()
            if int_eos:
                if engine_name == "llama.cpp":
                    if self.has_custom_eos_tokens():
                        raise ValueError(
                            f"evalscope against llama.cpp server cannot enforce custom integer eval_profile "
                            f"eos_tokens={int_eos!r}; use string stop tokens or match the model's "
                            "generation_config.json (issue #922)"
                        )
                else:
                    extra_body = (
                        dict(merged["extra_body"]) if isinstance(merged.get("extra_body"), Mapping) else {}
                    )
                    extra_body["stop_token_ids"] = list(int_eos)
                    merged["extra_body"] = extra_body
            if str_eos:
                merged["stop"] = _merge_stop_strings(merged.get("stop"), str_eos)

        # 3. Highest priority: explicit CLI --gen-kwargs.
        if explicit_cap is not None and not explicit_wrong_cap:
            merged["max_tokens"] = int(explicit_cap)
        merged.update(explicit_sampling)
        for key, val in explicit_other.items():
            if (
                key == "extra_body"
                and isinstance(val, Mapping)
                and isinstance(merged.get("extra_body"), Mapping)
            ):
                merged["extra_body"] = {**dict(merged["extra_body"]), **dict(val)}
            else:
                merged[key] = val
        has_active_temp = (
            "temperature" in explicit_sampling
            or (isinstance(self.values.get("sampling"), dict) and "temperature" in self.values["sampling"])
        )
        if (
            has_active_temp
            and "temperature" in merged
            and "do_sample" in merged
            and "do_sample" not in explicit_other
        ):
            merged["do_sample"] = float(merged["temperature"]) > 0.0
        if not merged:
            return None
        return json.dumps(merged, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def llama_cpp_sampling(self, explicit_cli: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Build ``SAMPLING_ARGS`` dict for ``ablator-llama-cpp serve`` without overriding explicit CLI flags."""
        explicit = dict(explicit_cli or {})
        out: dict[str, Any] = {
            "temp": explicit.get("temp"),
            "top_k": explicit.get("top_k"),
            "top_p": explicit.get("top_p"),
            "min_p": explicit.get("min_p"),
            "presence_penalty": explicit.get("presence_penalty"),
            "repeat_penalty": explicit.get("repeat_penalty"),
            "n_predict": explicit.get("n_predict"),
        }
        sampling = self.values.get("sampling") if isinstance(self.values.get("sampling"), dict) else {}
        for cli_key, prof_key in LLAMA_CPP_SAMPLING_MAP:
            if out[cli_key] is None and prof_key in sampling:
                out[cli_key] = sampling[prof_key]
        if out["n_predict"] is None and self.values.get("max_new_tokens") is not None:
            out["n_predict"] = int(self.values["max_new_tokens"])
        return out

    def vllm_override_generation_config(
        self,
        explicit_override: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Build vLLM ``--override-generation-config`` JSON mapping from profile cap + sampling + explicit keys."""
        merged: dict[str, Any] = {}
        if self.values.get("max_new_tokens") is not None:
            merged["max_new_tokens"] = int(self.values["max_new_tokens"])
        if isinstance(self.values.get("sampling"), dict):
            merged.update(self.values["sampling"])
        if explicit_override:
            for k, v in explicit_override.items():
                if v is not None:
                    merged[k] = v
        return merged or None


def _flag_value_from_argv(argv: Sequence[str], flag: str) -> str | None:
    val: str | None = None
    for idx, tok in enumerate(argv):
        if tok == flag and idx + 1 < len(argv):
            val = str(argv[idx + 1])
        elif tok.startswith(flag + "="):
            val = tok.split("=", 1)[1]
    return val


def apply_lm_eval_context_length(
    base_model_args: str | dict[str, Any] | None,
    context_length: int | None,
    model_backend: str = "hf",
) -> str | None:
    """Enforce ``context_length`` on an lm-eval ``--model_args`` value for ``model_backend`` (issue #922).

    - On ``vllm`` backends: sets ``max_model_len=<context_length>`` (without duplicating ``max_length``, which
      ``lm_eval``'s VLLM model forbids), refusing if ``base_model_args`` already names a conflicting length.
    - On ``hf`` and API backends: sets ``max_length=<context_length>``, refusing if ``base_model_args`` already
      names a conflicting length.
    """
    if context_length is None:
        if isinstance(base_model_args, dict):
            return json.dumps(base_model_args, ensure_ascii=False, sort_keys=True)
        return base_model_args
    ctx = _validate_positive_int(context_length, field="context_length", origin="eval_profile")
    from .chat_template import _parse_lm_eval_model_args

    merged = _parse_lm_eval_model_args(base_model_args)
    backend_name = str(model_backend or "hf").strip().lower()
    if backend_name in VLLM_BACKENDS:
        for existing_key in ("max_model_len", "max_length"):
            if existing_key in merged and merged[existing_key] is not None:
                val = merged[existing_key]
                if not _is_int(val) or int(val) != ctx:
                    raise ValueError(
                        f"vLLM model_args sets {existing_key}={val!r}, which differs from eval_profile "
                        f"context_length={ctx!r}; refusing to record an unenforced context_length (issue #922)"
                    )
        merged.pop("max_length", None)
        merged["max_model_len"] = ctx
    else:
        if "max_length" in merged and merged["max_length"] is not None:
            val = merged["max_length"]
            if not _is_int(val) or int(val) != ctx:
                raise ValueError(
                    f"{backend_name} model_args sets max_length={val!r}, which differs from eval_profile "
                    f"context_length={ctx!r}; refusing to record an unenforced context_length (issue #922)"
                )
        merged["max_length"] = ctx

    was_json = isinstance(base_model_args, dict) or (
        isinstance(base_model_args, str) and base_model_args.strip().startswith("{")
    )
    if was_json or any(isinstance(v, (dict, list)) for v in merged.values()):
        return json.dumps(merged, ensure_ascii=False, sort_keys=True)
    return ",".join(f"{k}={v}" for k, v in merged.items())


def _collect_flag_values_from_argv(argv: Sequence[str], flags: tuple[str, ...]) -> list[str]:
    values: list[str] = []
    idx = 0
    while idx < len(argv):
        tok = str(argv[idx])
        matched = False
        for flag in flags:
            if tok == flag:
                if idx + 1 >= len(argv):
                    raise ValueError(f"server_args flag {flag} is missing a value (issue #922)")
                values.append(str(argv[idx + 1]))
                idx += 2
                matched = True
                break
            if tok.startswith(flag + "="):
                values.append(tok.split("=", 1)[1])
                idx += 1
                matched = True
                break
        if not matched:
            idx += 1
    return values


def _parse_unique_pos_int_flag(argv: Sequence[str], flags: tuple[str, ...], *, label: str) -> int | None:
    raw_vals = _collect_flag_values_from_argv(argv, flags)
    if not raw_vals:
        return None
    parsed: list[int] = []
    for raw in raw_vals:
        text = raw.strip()
        try:
            num = int(text)
        except ValueError:
            raise ValueError(
                f"server_args {label} value {raw!r} must be a positive integer (issue #922)"
            ) from None
        if num <= 0:
            raise ValueError(f"server_args {label} value {num} must be positive (issue #922)")
        parsed.append(num)
    if len(set(parsed)) > 1:
        raise ValueError(
            f"server_args specifies conflicting {label} values {parsed!r} (issue #922)"
        )
    return parsed[0]


def parse_server_args_context_length(server_args: Sequence[str]) -> int | None:
    """Extract effective per-stream context length from server CLI flags, if named (issue #922).

    - vLLM / OpenAI-compatible servers: ``--max-model-len <N>``
    - llama.cpp ``llama-server``: ``-c <total>`` / ``--ctx-size <total>`` divided by ``-np <slots>`` /
      ``--parallel <slots>`` (defaulting to 1 slot when omitted)
    """
    vllm_ctx = _parse_unique_pos_int_flag(server_args, ("--max-model-len",), label="--max-model-len")
    llama_total = _parse_unique_pos_int_flag(server_args, ("-c", "--ctx-size"), label="-c/--ctx-size")
    llama_ctx: int | None = None
    if llama_total is not None:
        slots = _parse_unique_pos_int_flag(server_args, ("-np", "--parallel"), label="-np/--parallel") or 1
        if llama_total % slots != 0:
            raise ValueError(
                f"llama.cpp server_args context size ({llama_total}) is not evenly divisible by slots ({slots}) "
                "(issue #922)"
            )
        llama_ctx = llama_total // slots
    if vllm_ctx is not None and llama_ctx is not None and vllm_ctx != llama_ctx:
        raise ValueError(
            f"server_args specifies conflicting context lengths (--max-model-len={vllm_ctx}, -c/-np={llama_ctx}) "
            "(issue #922)"
        )
    return vllm_ctx if vllm_ctx is not None else llama_ctx


def _live_models_context_length(
    entries: list[dict[str, Any]] | None,
    served_model_id: str | None,
) -> int | None:
    if not isinstance(entries, list) or not entries:
        return None
    matched: dict[str, Any] | None = None
    if served_model_id is not None:
        matched = next(
            (e for e in entries if isinstance(e, dict) and str(e.get("id")) == str(served_model_id)),
            None,
        )
    elif len(entries) == 1 and isinstance(entries[0], dict):
        matched = entries[0]
    if matched is None:
        return None
    raw = matched.get("max_model_len")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _live_props_context_length(props: dict[str, Any] | None) -> int | None:
    if not isinstance(props, dict):
        return None
    gen = props.get("default_generation_settings")
    if not isinstance(gen, dict):
        return None
    raw = gen.get("n_ctx")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def verify_server_context_length(
    resolved_profile: ResolvedEvalProfile,
    server: Mapping[str, Any] | None,
    *,
    endpoint: str | None = None,
    served_model_id: str | None = None,
    fetch_models: Callable[[str], list[dict[str, Any]] | None] | None = None,
    fetch_props: Callable[[str], dict[str, Any] | None] | None = None,
) -> tuple[int, str] | None:
    """Verify the server's effective context length matches ``resolved_profile.values['context_length']`` (issue #922).

    Returns ``(context_length, verified_by)`` when verified, ``None`` when the profile names no ``context_length``,
    and raises ``ValueError`` if the server disagrees or its context length cannot be verified.
    """
    profile_ctx = resolved_profile.values.get("context_length")
    if profile_ctx is None:
        return None
    ctx = _validate_positive_int(profile_ctx, field="context_length", origin="eval_profile")

    engine = server.get("engine") if isinstance(server, Mapping) else None
    engine_name = engine.get("engine") if isinstance(engine, Mapping) else None
    srv_args = [str(a) for a in (server.get("args") or [])] if isinstance(server, Mapping) else []

    # 1. If a server record carries its own eval_profile, its context_length must agree.
    if isinstance(engine, Mapping) and engine.get("eval_profile") is not None:
        srv_canon = canonical_eval_profile(engine.get("eval_profile"))
        srv_prof_ctx = (srv_canon or {}).get("values", {}).get("context_length")
        if srv_prof_ctx is not None and int(srv_prof_ctx) != ctx:
            raise ValueError(
                f"--server-record eval_profile context_length={srv_prof_ctx} differs from this call's "
                f"eval_profile context_length={ctx}; start the server with matching context length (issue #922)"
            )

    # 2. Check explicit context flags in server_args (--max-model-len or llama.cpp -c/-np).
    args_ctx = parse_server_args_context_length(srv_args)
    if args_ctx is not None and args_ctx != ctx:
        raise ValueError(
            f"server context length from server_args ({args_ctx}) differs from eval_profile "
            f"context_length={ctx}; refusing to record an unenforced context_length (issue #922)"
        )

    # 3. Check live server reporting (respecting engine-specific endpoints: never probe /props for vLLM/Strata).
    if engine_name == "vllm":
        if args_ctx is not None:
            # read_server_record already verified live /v1/models max_model_len against --max-model-len.
            return ctx, "--server-record (vllm --max-model-len)"
        if endpoint and fetch_models is not None:
            live_ctx = _live_models_context_length(fetch_models(endpoint), served_model_id)
            if live_ctx is not None:
                if live_ctx != ctx:
                    raise ValueError(
                        f"live vLLM server at {endpoint} reports max_model_len={live_ctx}, which differs from "
                        f"eval_profile context_length={ctx}; refusing to record an unenforced context_length "
                        "(issue #922)"
                    )
                return ctx, "live /v1/models max_model_len"
        raise ValueError(
            f"cannot verify vLLM server context length against eval_profile context_length={ctx}: "
            "neither --max-model-len in --server-record nor live /v1/models max_model_len is available "
            "(issue #922)"
        )

    if engine_name == "llama.cpp":
        if endpoint and fetch_props is not None:
            live_props_ctx = _live_props_context_length(fetch_props(endpoint))
            if live_props_ctx is not None:
                if live_props_ctx != ctx:
                    raise ValueError(
                        f"live llama-server at {endpoint} reports /props default_generation_settings.n_ctx="
                        f"{live_props_ctx}, which differs from eval_profile context_length={ctx}; "
                        "refusing to record an unenforced context_length (issue #922)"
                    )
                return ctx, "live /props default_generation_settings.n_ctx"
        if args_ctx is not None:
            return ctx, "--server-record (llama.cpp -c/-np)"
        raise ValueError(
            f"cannot verify llama.cpp server context length against eval_profile context_length={ctx}: "
            "neither -c/--ctx-size in --server-record nor /props default_generation_settings.n_ctx is available "
            "(issue #922)"
        )

    # No --server-record (or another engine such as Strata): check live server first so live truth cannot be
    # contradicted by stale --server-args, then fall back to explicit context flags in --server-args.
    if endpoint:
        if fetch_models is not None:
            live_models_ctx = _live_models_context_length(fetch_models(endpoint), served_model_id)
            if live_models_ctx is not None:
                if live_models_ctx != ctx:
                    raise ValueError(
                        f"live server at {endpoint} reports max_model_len={live_models_ctx}, which differs from "
                        f"eval_profile context_length={ctx}; refusing to record an unenforced context_length "
                        "(issue #922)"
                    )
                return ctx, "live /v1/models max_model_len"
        if engine_name != "strata" and fetch_props is not None:
            live_props_ctx = _live_props_context_length(fetch_props(endpoint))
            if live_props_ctx is not None:
                if live_props_ctx != ctx:
                    raise ValueError(
                        f"live server at {endpoint} reports /props default_generation_settings.n_ctx="
                        f"{live_props_ctx}, which differs from eval_profile context_length={ctx}; "
                        "refusing to record an unenforced context_length (issue #922)"
                    )
                return ctx, "live /props default_generation_settings.n_ctx"

    if args_ctx is not None:
        return ctx, "--server-args"

    raise ValueError(
        f"cannot verify server context length against eval_profile context_length={ctx}: "
        "pass --server-record (from `ablator serve --record-file` or `ablator-llama-cpp serve --record-file`), "
        "include the server's context flag (--max-model-len or -c/--ctx-size) in --server-args, or run against "
        "a live server reporting max_model_len on /v1/models or n_ctx on /props (issue #922)"
    )


def verify_server_enforces_profile(
    resolved_profile: ResolvedEvalProfile,
    server: Mapping[str, Any] | None,
    *,
    runner: str,
) -> bool:
    """Verify a non-evalscope agentic runner's server record enforces profile generation/toggle settings.

    Harbor, BFCL, and tau2 do not forward per-request sampling, ``max_new_tokens``, or ``chat_template_kwargs``
    to the endpoint. Returns True when the recorded server (``vllm`` or ``llama.cpp``) actually enforces all
    active request-level settings in ``resolved_profile``, False when ``resolved_profile`` names none, and
    raises ``ValueError`` when any active setting would go unenforced (issue #922).
    """
    sampling = resolved_profile.values.get("sampling")
    toggle = resolved_profile.values.get("thinking_toggle")
    max_new = resolved_profile.values.get("max_new_tokens")
    has_sampling = isinstance(sampling, Mapping) and bool(sampling)
    has_toggle = isinstance(toggle, Mapping) and bool(toggle)
    has_max_new = max_new is not None
    needed = [
        label
        for label, active in (
            ("sampling", has_sampling),
            ("thinking_toggle", has_toggle),
            ("max_new_tokens", has_max_new),
        )
        if active
    ]
    if not needed:
        return False

    engine = server.get("engine") if isinstance(server, Mapping) else None
    engine_name = engine.get("engine") if isinstance(engine, Mapping) else None
    srv_args = [str(a) for a in (server.get("args") or [])] if isinstance(server, Mapping) else []
    if not isinstance(engine, Mapping) or engine_name not in ("vllm", "llama.cpp"):
        raise ValueError(
            f"Runner {runner!r} does not forward eval_profile {', '.join(needed)} to the server; "
            "launch the server with matching --eval-profile / --thinking-mode (`ablator serve --record-file` or "
            "`ablator-llama-cpp serve --record-file`) and pass --server-record, or use --runner evalscope "
            "(issue #922)"
        )
    srv_profile = engine.get("eval_profile")
    if srv_profile is None:
        raise ValueError(
            f"Runner {runner!r} cannot enforce eval_profile {', '.join(needed)}, and --server-record has no "
            "recorded eval_profile; restart the server with matching --eval-profile / --thinking-mode "
            "(issue #922)"
        )
    srv_canon = canonical_eval_profile(srv_profile)
    req_canon = resolved_profile.canonical()
    assert srv_canon is not None
    mismatches: list[str] = []
    if srv_canon["thinking_mode"] != req_canon["thinking_mode"]:
        mismatches.append(
            f"thinking_mode (server={srv_canon['thinking_mode']!r}, call={req_canon['thinking_mode']!r})"
        )
    for field in ("sampling", "thinking_toggle", "max_new_tokens"):
        if req_canon["values"].get(field) is not None and srv_canon["values"].get(field) != req_canon["values"].get(field):
            mismatches.append(
                f"{field} (server={srv_canon['values'].get(field)!r}, call={req_canon['values'].get(field)!r})"
            )
    if mismatches:
        raise ValueError(
            f"--server-record eval_profile disagrees with this {runner!r} call's eval_profile on "
            f"{'; '.join(mismatches)}; start the server under the matching profile (issue #922)"
        )

    # Verify the server's actual CLI flags enforce every active setting (guards against stale/edited records).
    if engine_name == "llama.cpp":
        if has_max_new:
            raw_n = _flag_value_from_argv(srv_args, "-n") or _flag_value_from_argv(srv_args, "--n-predict")
            try:
                parsed_n = int(raw_n) if raw_n is not None else None
            except ValueError:
                parsed_n = None
            if parsed_n is None or parsed_n != int(max_new):
                raise ValueError(
                    f"llama.cpp server_args does not enforce eval_profile max_new_tokens={max_new!r} "
                    f"(found -n={raw_n!r}) (issue #922)"
                )
        if has_sampling:
            llama_flag_map = {
                "temperature": "--temp",
                "top_k": "--top-k",
                "top_p": "--top-p",
                "min_p": "--min-p",
                "presence_penalty": "--presence-penalty",
                "repetition_penalty": "--repeat-penalty",
            }
            for key, expected in sampling.items():
                flag = llama_flag_map[key]
                raw_val = _flag_value_from_argv(srv_args, flag)
                try:
                    parsed_val = int(raw_val) if key == "top_k" else float(raw_val)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    parsed_val = None
                if parsed_val is None or parsed_val != expected:
                    raise ValueError(
                        f"llama.cpp server_args does not enforce eval_profile sampling.{key}={expected!r} "
                        f"(found {flag}={raw_val!r}) (issue #922)"
                    )
        if has_toggle:
            raw_ct = _flag_value_from_argv(srv_args, "--chat-template-kwargs")
            try:
                parsed_ct = canonical_chat_template_kwargs(raw_ct) if raw_ct is not None else None
            except ValueError:
                parsed_ct = None
            if parsed_ct != canonical_chat_template_kwargs(dict(toggle)):
                raise ValueError(
                    f"llama.cpp server_args does not enforce eval_profile thinking_toggle={dict(toggle)!r} "
                    f"(found --chat-template-kwargs={raw_ct!r}) (issue #922)"
                )
    elif engine_name == "vllm":
        if has_max_new or has_sampling:
            raw_ov = _flag_value_from_argv(srv_args, "--override-generation-config")
            try:
                parsed_ov = json.loads(raw_ov) if raw_ov is not None else None
            except ValueError:
                parsed_ov = None
            if not isinstance(parsed_ov, dict):
                raise ValueError(
                    "vLLM server_args does not enforce eval_profile generation defaults via "
                    "--override-generation-config (issue #922)"
                )
            if has_max_new and (
                isinstance(parsed_ov.get("max_new_tokens"), bool)
                or parsed_ov.get("max_new_tokens") != int(max_new)
            ):
                raise ValueError(
                    f"vLLM --override-generation-config does not enforce max_new_tokens={max_new!r} "
                    f"(found {parsed_ov.get('max_new_tokens')!r}) (issue #922)"
                )
            if has_sampling:
                for key, expected in sampling.items():
                    actual = parsed_ov.get(key)
                    if isinstance(actual, bool) or actual != expected:
                        raise ValueError(
                            f"vLLM --override-generation-config does not enforce sampling.{key}={expected!r} "
                            f"(found {actual!r}) (issue #922)"
                        )
        if has_toggle:
            raw_ct = _flag_value_from_argv(srv_args, "--default-chat-template-kwargs")
            try:
                parsed_ct = canonical_chat_template_kwargs(raw_ct) if raw_ct is not None else None
            except ValueError:
                parsed_ct = None
            if parsed_ct != canonical_chat_template_kwargs(dict(toggle)):
                raise ValueError(
                    f"vLLM server_args does not enforce eval_profile thinking_toggle={dict(toggle)!r} "
                    f"(found --default-chat-template-kwargs={raw_ct!r}) (issue #922)"
                )
    return True


def _resolve_profile_spec(
    profile: str | Path | None,
    *,
    model: str | Path | None,
    base_model: str | Path | None,
    config_root: Path | str | None,
    presets_dir: Path | str | None,
) -> tuple[dict[str, Any] | None, Path | None, dict[str, Any] | None, Path | None]:
    """Return ``(file_data, file_path, preset_data, preset_path)`` for a ``--eval-profile`` spec."""
    file_data: dict[str, Any] | None = None
    file_path: Path | None = None
    preset_data: dict[str, Any] | None = None
    preset_path: Path | None = None

    if profile is not None:
        raw_str = str(profile).strip()
        if not raw_str:
            raise ValueError("--eval-profile must be a non-empty file path, preset name, or 'auto' (issue #922)")
        candidate = Path(raw_str).expanduser()
        if raw_str.lower() == "auto" and not candidate.exists():
            pass
        elif candidate.exists():
            file_data, file_path = load_profile_file(candidate)
        else:
            looks_like_path = (
                os.sep in raw_str
                or (os.altsep and os.altsep in raw_str)
                or candidate.suffix.lower() in (".yaml", ".yml", ".json")
            )
            if not looks_like_path:
                found_preset = find_preset_by_name(raw_str, config_root=config_root, presets_dir=presets_dir)
                if found_preset is not None:
                    preset_data, preset_path = found_preset
            if file_data is None and preset_data is None:
                avail = sorted(
                    (p.get("name") or path.stem)
                    for p, path in list_presets(config_root, presets_dir=presets_dir)
                )
                avail_txt = ", ".join(avail) if avail else "none"
                raise ValueError(
                    f"eval profile {raw_str!r} was not found as a file or built-in preset "
                    f"(available presets: {avail_txt}) (issue #922)"
                )

    if preset_data is None:
        auto_preset = find_preset_for_model(
            model, base_model=base_model, config_root=config_root, presets_dir=presets_dir
        )
        if auto_preset is not None:
            preset_data, preset_path = auto_preset

    return file_data, file_path, preset_data, preset_path


def resolve_eval_profile(
    *,
    model: str | Path | None = None,
    revision: str | None = None,
    base_model: str | Path | None = None,
    profile: str | Path | None = None,
    thinking_mode: str | None = None,
    config_root: Path | str | None = None,
    presets_dir: Path | str | None = None,
    download_dir: str | Path | None = None,
    explicit_context_length: int | None = None,
    explicit_max_new_tokens: int | None = None,
    explicit_sampling: Mapping[str, Any] | None = None,
    explicit_thinking_toggle: Mapping[str, Any] | None = None,
    explicit_eos_tokens: Sequence[int | str] | None = None,
    explicit_terminal_bench_attempts: int | None = None,
    explicit_details: Mapping[str, str] | None = None,
    require_sampling_for_thinking_mode: bool = True,
) -> ResolvedEvalProfile:
    """Resolve an evaluation profile with strict 4-tier precedence and per-field provenance (issue #922).

    Precedence (highest to lowest):
      1. ``explicit`` (CLI flags passed via ``explicit_*`` arguments)
      2. ``file`` (user YAML/JSON file passed via ``profile``)
      3. ``preset`` (built-in preset from ``configs/profiles/``)
      4. ``config`` (local model ``config.json`` and ``generation_config.json``, no network)

    When ``thinking_mode`` is ``'on'`` or ``'off'`` and ``require_sampling_for_thinking_mode`` is True, raises
    ``MissingSamplingError`` if sampling parameters (at minimum ``temperature``) cannot be determined from any
    of the 4 layers instead of silently guessing defaults.
    """
    norm_mode = normalize_thinking_mode(thinking_mode)
    active_mkey = mode_key(norm_mode) if norm_mode is not None else None
    exp_det = dict(explicit_details or {})

    # Validate explicit overrides upfront.
    exp_ctx = (
        _validate_positive_int(explicit_context_length, field="context_length", origin="CLI")
        if explicit_context_length is not None
        else None
    )
    exp_max_new = (
        _validate_positive_int(explicit_max_new_tokens, field="max_new_tokens", origin="CLI")
        if explicit_max_new_tokens is not None
        else None
    )
    exp_sampling = (
        validate_sampling_dict(explicit_sampling, origin="CLI")
        if explicit_sampling is not None
        else {}
    )
    exp_toggle = (
        validate_thinking_toggle_entry(explicit_thinking_toggle, origin="CLI")
        if explicit_thinking_toggle is not None
        else None
    )
    exp_eos = (
        validate_eos_tokens(explicit_eos_tokens, origin="CLI")
        if explicit_eos_tokens is not None
        else None
    )
    exp_tb_attempts = (
        _validate_positive_int(
            explicit_terminal_bench_attempts, field="agentic.terminal_bench_attempts", origin="CLI"
        )
        if explicit_terminal_bench_attempts is not None
        else None
    )

    file_data, file_path, preset_data, preset_path = _resolve_profile_spec(
        profile,
        model=model,
        base_model=base_model,
        config_root=config_root,
        presets_dir=presets_dir,
    )
    model_cfg = read_local_model_config(model, revision, download_dir=download_dir)

    preset_label = (
        (preset_data.get("name") or preset_path.stem)
        if preset_data is not None and preset_path is not None
        else None
    )
    file_detail = f"file:{file_path}" if file_path is not None else ""
    preset_detail = f"preset:{preset_label}" if preset_label is not None else ""

    values: dict[str, Any] = {}
    sources: dict[str, Any] = {}

    # 1. context_length
    if exp_ctx is not None:
        values["context_length"] = exp_ctx
        sources["context_length"] = _source_entry("explicit", exp_det.get("context_length", "CLI flag"))
    elif file_data is not None and file_data.get("context_length") is not None:
        values["context_length"] = int(file_data["context_length"])
        sources["context_length"] = _source_entry("file", file_detail)
    elif preset_data is not None and preset_data.get("context_length") is not None:
        values["context_length"] = int(preset_data["context_length"])
        sources["context_length"] = _source_entry("preset", preset_detail)
    elif model_cfg["context_length"] is not None:
        values["context_length"] = int(model_cfg["context_length"])
        sources["context_length"] = _source_entry("config", str(model_cfg["context_length_detail"]))
    else:
        values["context_length"] = None
        sources["context_length"] = None

    # 2. max_new_tokens
    if exp_max_new is not None:
        values["max_new_tokens"] = exp_max_new
        sources["max_new_tokens"] = _source_entry("explicit", exp_det.get("max_new_tokens", "CLI flag"))
    elif file_data is not None and file_data.get("max_new_tokens") is not None:
        values["max_new_tokens"] = int(file_data["max_new_tokens"])
        sources["max_new_tokens"] = _source_entry("file", file_detail)
    elif preset_data is not None and preset_data.get("max_new_tokens") is not None:
        values["max_new_tokens"] = int(preset_data["max_new_tokens"])
        sources["max_new_tokens"] = _source_entry("preset", preset_detail)
    elif model_cfg["max_new_tokens"] is not None:
        values["max_new_tokens"] = int(model_cfg["max_new_tokens"])
        sources["max_new_tokens"] = _source_entry("config", str(model_cfg["max_new_tokens_detail"]))
    else:
        values["max_new_tokens"] = None
        sources["max_new_tokens"] = None

    # 3. sampling
    def _resolve_sampling_for_mode(mkey: str) -> tuple[dict[str, int | float], dict[str, dict[str, str]]]:
        file_block = ((file_data or {}).get("sampling") or {}).get(mkey) or {}
        preset_block = ((preset_data or {}).get("sampling") or {}).get(mkey) or {}
        cfg_block = model_cfg.get("sampling") or {}
        cfg_details = model_cfg.get("sampling_details") or {}
        resolved_s: dict[str, int | float] = {}
        resolved_src: dict[str, dict[str, str]] = {}
        for key in SAMPLING_FIELDS:
            if key in exp_sampling:
                resolved_s[key] = exp_sampling[key]
                resolved_src[key] = _source_entry("explicit", exp_det.get(f"sampling.{key}", f"CLI {key}"))
            elif key in file_block:
                resolved_s[key] = file_block[key]
                resolved_src[key] = _source_entry("file", f"{file_detail}:sampling.{mkey}.{key}")
            elif key in preset_block:
                resolved_s[key] = preset_block[key]
                resolved_src[key] = _source_entry("preset", f"{preset_detail}:sampling.{mkey}.{key}")
            elif key in cfg_block:
                resolved_s[key] = cfg_block[key]
                resolved_src[key] = _source_entry("config", str(cfg_details.get(key, f"generation_config.json:{key}")))
        return resolved_s, resolved_src

    if active_mkey is not None:
        resolved_sampling, sampling_sources = _resolve_sampling_for_mode(active_mkey)
        if require_sampling_for_thinking_mode and (not resolved_sampling or "temperature" not in resolved_sampling):
            model_label = str(model or base_model or "<unknown model>")
            missing_note = (
                "no sampling parameters found"
                if not resolved_sampling
                else f"missing required 'temperature' (only found: {', '.join(sorted(resolved_sampling))})"
            )
            raise MissingSamplingError(
                f"cannot determine sampling parameters for {model_label!r} under --thinking-mode {norm_mode} "
                f"({active_mkey}): {missing_note} across explicit CLI flags, --eval-profile, built-in presets, "
                "and local generation_config.json. Refusing to silently guess defaults from another model; "
                "pass explicit sampling values or provide --eval-profile <path> (issue #922)"
            )
        values["sampling"] = resolved_sampling or None
        sources["sampling"] = sampling_sources or None
    else:
        # No thinking mode requested: never guess between thinking_on and thinking_off; expose explicit sampling
        # if the caller supplied it, and keep profile sampling_modes metadata for inspection (e.g. vLLM serve).
        if exp_sampling:
            values["sampling"] = dict(exp_sampling)
            sources["sampling"] = {
                key: _source_entry("explicit", exp_det.get(f"sampling.{key}", f"CLI {key}"))
                for key in exp_sampling
            }
        else:
            values["sampling"] = None
            sources["sampling"] = None

        sampling_modes: dict[str, dict[str, int | float]] = {}
        sampling_mode_sources: dict[str, dict[str, dict[str, str]]] = {}
        for mkey in SAMPLING_MODE_KEYS:
            file_block = ((file_data or {}).get("sampling") or {}).get(mkey) or {}
            preset_block = ((preset_data or {}).get("sampling") or {}).get(mkey) or {}
            if not file_block and not preset_block:
                continue
            mode_s: dict[str, int | float] = {}
            mode_src: dict[str, dict[str, str]] = {}
            for key in SAMPLING_FIELDS:
                if key in file_block:
                    mode_s[key] = file_block[key]
                    mode_src[key] = _source_entry("file", f"{file_detail}:sampling.{mkey}.{key}")
                elif key in preset_block:
                    mode_s[key] = preset_block[key]
                    mode_src[key] = _source_entry("preset", f"{preset_detail}:sampling.{mkey}.{key}")
            if mode_s:
                sampling_modes[mkey] = mode_s
                sampling_mode_sources[mkey] = mode_src
        if sampling_modes:
            values["sampling_modes"] = sampling_modes
            sources["sampling_modes"] = sampling_mode_sources

    # 4. thinking_toggle (aligned with #620 chat_template_kwargs)
    if active_mkey is not None:
        file_toggle = ((file_data or {}).get("thinking_toggle") or {}).get(active_mkey)
        preset_toggle = ((preset_data or {}).get("thinking_toggle") or {}).get(active_mkey)
        base_toggle: dict[str, Any] | None = None
        base_toggle_source: dict[str, str] | None = None
        if file_toggle is not None:
            base_toggle = dict(file_toggle)
            base_toggle_source = _source_entry("file", f"{file_detail}:thinking_toggle.{active_mkey}")
        elif preset_toggle is not None:
            base_toggle = dict(preset_toggle)
            base_toggle_source = _source_entry("preset", f"{preset_detail}:thinking_toggle.{active_mkey}")

        if exp_toggle is not None:
            merged_toggle = {**(base_toggle or {}), **exp_toggle}
            values["thinking_toggle"] = merged_toggle
            sources["thinking_toggle"] = _source_entry(
                "explicit", exp_det.get("thinking_toggle", "--chat-template-kwargs")
            )
        elif base_toggle is not None:
            values["thinking_toggle"] = base_toggle
            sources["thinking_toggle"] = base_toggle_source
        else:
            values["thinking_toggle"] = None
            sources["thinking_toggle"] = None
    else:
        if exp_toggle is not None:
            values["thinking_toggle"] = dict(exp_toggle)
            sources["thinking_toggle"] = _source_entry(
                "explicit", exp_det.get("thinking_toggle", "--chat-template-kwargs")
            )
        else:
            values["thinking_toggle"] = None
            sources["thinking_toggle"] = None

    # 5. eos_tokens
    if exp_eos is not None:
        values["eos_tokens"] = list(exp_eos)
        sources["eos_tokens"] = _source_entry("explicit", exp_det.get("eos_tokens", "CLI flag"))
    elif file_data is not None and file_data.get("eos_tokens") is not None:
        values["eos_tokens"] = list(file_data["eos_tokens"])
        sources["eos_tokens"] = _source_entry("file", file_detail)
    elif preset_data is not None and preset_data.get("eos_tokens") is not None:
        values["eos_tokens"] = list(preset_data["eos_tokens"])
        sources["eos_tokens"] = _source_entry("preset", preset_detail)
    elif model_cfg["eos_tokens"] is not None:
        values["eos_tokens"] = list(model_cfg["eos_tokens"])
        sources["eos_tokens"] = _source_entry("config", str(model_cfg["eos_tokens_detail"]))
    else:
        values["eos_tokens"] = None
        sources["eos_tokens"] = None

    # 6. agentic.terminal_bench_attempts
    file_tb = ((file_data or {}).get("agentic") or {}).get("terminal_bench_attempts")
    preset_tb = ((preset_data or {}).get("agentic") or {}).get("terminal_bench_attempts")
    if exp_tb_attempts is not None:
        tb_val = exp_tb_attempts
        tb_src = _source_entry("explicit", exp_det.get("agentic.terminal_bench_attempts", "--trials-per-task"))
    elif file_tb is not None:
        tb_val = int(file_tb)
        tb_src = _source_entry("file", f"{file_detail}:agentic.terminal_bench_attempts")
    elif preset_tb is not None:
        tb_val = int(preset_tb)
        tb_src = _source_entry("preset", f"{preset_detail}:agentic.terminal_bench_attempts")
    else:
        tb_val = DEFAULT_TERMINAL_BENCH_ATTEMPTS
        tb_src = _source_entry("default", "profile default (official Terminal-Bench uses 5)")
    values["agentic"] = {"terminal_bench_attempts": tb_val}
    sources["agentic"] = {"terminal_bench_attempts": tb_src}

    resolved_name = (
        (file_data.get("name") if file_data else None)
        or preset_label
        or (file_path.stem if file_path else None)
    )
    return ResolvedEvalProfile(
        name=resolved_name,
        model=str(model) if model is not None else (str(base_model) if base_model is not None else None),
        thinking_mode=norm_mode,
        profile_file=str(file_path) if file_path is not None else None,
        preset_name=preset_label,
        preset_path=str(preset_path) if preset_path is not None else None,
        config_dir=model_cfg["config_dir"],
        values=values,
        sources=sources,
        config_eos_tokens=tuple(model_cfg["eos_tokens"]) if model_cfg["eos_tokens"] is not None else None,
        config_context_length=(
            int(model_cfg["context_length"]) if model_cfg["context_length"] is not None else None
        ),
    )


def _canonical_sampling_map(raw: Any) -> dict[str, int | float] | None:
    if raw is None:
        return None
    validated = validate_sampling_dict(raw, origin="recorded eval_profile")
    return validated or None


def canonical_eval_profile(value: Any) -> dict[str, Any] | None:
    """Canonicalize a recorded ``eval_profile`` for base-vs-edited and cross-run equality checks (issue #922).

    Compares ``thinking_mode`` and all effective resolved ``values`` (``context_length``, ``max_new_tokens``,
    ``sampling``, ``sampling_modes`` when present, ``thinking_toggle``, ``eos_tokens``, and ``agentic``),
    ignoring host/path metadata (``model``, ``config_dir``, ``profile_file``, ``preset_path``, ``sources``)
    that naturally differ between base and edited arms.
    """
    if value is None:
        return None
    if isinstance(value, ResolvedEvalProfile):
        data = value.to_record()
    elif isinstance(value, Mapping):
        data = dict(value)
    else:
        raise ValueError(f"recorded eval_profile must be a mapping, got {type(value).__name__} (issue #922)")  # noqa: TRY004

    thinking_mode = normalize_thinking_mode(data.get("thinking_mode"))
    raw_values = data.get("values") if isinstance(data.get("values"), Mapping) else data
    if not isinstance(raw_values, Mapping):
        raise ValueError(f"recorded eval_profile.values must be a mapping, got {type(raw_values).__name__}")  # noqa: TRY004

    ctx = raw_values.get("context_length")
    if ctx is not None:
        ctx = _validate_positive_int(ctx, field="context_length", origin="recorded eval_profile")
    max_new = raw_values.get("max_new_tokens")
    if max_new is not None:
        max_new = _validate_positive_int(max_new, field="max_new_tokens", origin="recorded eval_profile")
    sampling = _canonical_sampling_map(raw_values.get("sampling"))

    toggle_raw = raw_values.get("thinking_toggle")
    if toggle_raw is None:
        toggle: dict[str, Any] | None = None
    elif isinstance(toggle_raw, Mapping):
        toggle = {} if not toggle_raw else canonical_chat_template_kwargs(dict(toggle_raw))
    else:
        raise ValueError(
            f"recorded eval_profile.values.thinking_toggle must be a mapping, got {type(toggle_raw).__name__}"
        )

    eos_raw = raw_values.get("eos_tokens")
    eos = validate_eos_tokens(eos_raw, origin="recorded eval_profile") if eos_raw is not None else None

    ag_raw = raw_values.get("agentic")
    tb_attempts: int | None = None
    if isinstance(ag_raw, Mapping) and ag_raw.get("terminal_bench_attempts") is not None:
        tb_attempts = _validate_positive_int(
            ag_raw["terminal_bench_attempts"],
            field="agentic.terminal_bench_attempts",
            origin="recorded eval_profile",
        )
    elif ag_raw is not None and not isinstance(ag_raw, Mapping):
        raise ValueError(
            f"recorded eval_profile.values.agentic must be a mapping, got {type(ag_raw).__name__}"
        )

    canon_values: dict[str, Any] = {
        "context_length": ctx,
        "max_new_tokens": max_new,
        "sampling": sampling,
        "thinking_toggle": toggle,
        "eos_tokens": eos,
        "agentic": {"terminal_bench_attempts": tb_attempts},
    }
    raw_modes = raw_values.get("sampling_modes")
    if raw_modes is not None:
        if not isinstance(raw_modes, Mapping):
            raise ValueError(
                f"recorded eval_profile.values.sampling_modes must be a mapping, got {type(raw_modes).__name__}"
            )
        canon_modes: dict[str, dict[str, int | float]] = {}
        for mkey in SAMPLING_MODE_KEYS:
            if mkey in raw_modes and raw_modes[mkey] is not None:
                c_mode = _canonical_sampling_map(raw_modes[mkey])
                if c_mode:
                    canon_modes[mkey] = c_mode
        if canon_modes:
            canon_values["sampling_modes"] = canon_modes

    return {
        "thinking_mode": thinking_mode,
        "values": canon_values,
    }
