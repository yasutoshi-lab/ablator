"""Lightweight model-type auto-detection and run.sh multi-mode resolution (issue #1454).

Inspects local metadata (run manifest, ``config.json``, ``chat_template.jinja`` / ``chat_template.json`` /
``tokenizer_config.json``, built-in eval profiles, and model identifier fallback) without loading model weights
or making network calls, classifying models into three categories:

1. Multi-level ``reasoning_effort`` models (families in :data:`ablator.reasoning_effort.EFFORT_PROFILES`:
   ``gpt_oss``, ``qwen4``, ``muse_glimmer``):
   - Default mode set: family ``(min, max)`` from :func:`ablator.multimode.default_efforts_for_family`:
     - ``gpt_oss`` -> ``low,high`` (official Harmony levels, avoiding legacy-only ``none``)
     - ``qwen4`` -> ``none,xhigh`` (full officially supported table; ``none`` maps to template value ``off``)
     - ``muse_glimmer`` -> ``low,xhigh``
   - Default budgets: :data:`ablator.generation_budget.EFFORT_DEFAULT_BUDGETS` per level.
2. ``enable_thinking`` / ``thinking`` toggle models (templates declaring ``enable_thinking`` or ``thinking``,
   or known Qwen3 / Qwen3.5 / Qwen3.6 / DeepSeek-V3.1 / DeepSeek-V3.2 families when template metadata is not
   cached yet):
   - Default mode set: ``off,on`` (``enable_thinking=false`` + ``enable_thinking=true``).
   - Default budgets: ``off=4096,on=12288`` (:data:`ablator.generation_budget.EFFORT_DEFAULT_BUDGETS`).
3. Non-reasoning models:
   - Default: ``single`` (preserves existing single-mode ``run.sh`` behavior unchanged).

CLI entrypoint: ``python -m ablator.multimode_detect --model <MODEL> [--run-dir <DIR>] [--revision <REV>]``
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .chat_template import (
    _jinja_undeclared_variables,
    accepted_chat_template_kwargs,
    format_chat_template_kwargs,
    parse_chat_template_kwargs,
)
from .environment import (
    _hf_hub_cache_root,
    _iter_config_blocks,
    load_model_config_local,
)
from .generation_budget import EFFORT_DEFAULT_BUDGETS, default_budget_for_effort
from .multimode import (
    _MODE_CONTROL_KWARG_KEYS,
    _validate_positive_int_opt,
    default_efforts_for_family,
    detect_thinking_toggle_key,
    parse_thinking_mode_budgets,
    recorded_multimode,
    resolve_multimode_plan,
)
from .reasoning_effort import (
    EFFORT_PROFILES,
    _detect_family_from_text,
    canonical_reasoning_effort,
    merge_effort_into_chat_template_kwargs,
    parse_effort_budgets,
    resolve_family,
    resolve_reasoning_effort,
    strip_effort_template_kwargs,
)

DETECTED_TYPE_REASONING_EFFORT = "reasoning_effort"
DETECTED_TYPE_ENABLE_THINKING = "enable_thinking"
DETECTED_TYPE_NON_REASONING = "non_reasoning"

MODE_KIND_REASONING_EFFORTS = "reasoning_efforts"
MODE_KIND_THINKING_MODES = "thinking_modes"
MODE_KIND_SINGLE = "single"

_MAX_LOCAL_METADATA_BYTES = 4 * 1024 * 1024  # 4 MiB safety cap for local JSON/Jinja reads

# Known model_type / architecture prefixes that natively support enable_thinking toggles
# when config.json is available without a local chat_template file.
_THINKING_CONFIG_MODEL_TYPES: frozenset[str] = frozenset({
    "qwen3",
    "qwen3_moe",
    "qwen3_next",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen3_5_text",
    "qwen3_6",
    "qwen3_6_moe",
    "qwen3_6_text",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_omni",
    "qwen3_omni_moe",
})
_THINKING_ARCH_PREFIXES: tuple[str, ...] = (
    "qwen3for",
    "qwen3moe",
    "qwen3next",
    "qwen3_5",
    "qwen35",
    "qwen3_6",
    "qwen36",
    "qwen3vl",
    "qwen3omni",
)

# Model-name basename tokens that explicitly indicate non-toggle checkpoints (base pretrained,
# embeddings, rerankers, coder, or split Instruct/Thinking checkpoints without a toggle).
# Note: an actual local chat_template declaring enable_thinking/thinking always takes precedence in Step 4.
_NON_TOGGLE_BASENAME_RE = re.compile(
    r"(?:^|[-_.])(base|embedding|reranker|zero|coder|instruct|thinking)(?:$|[-_.])",
    re.IGNORECASE,
)

# Model-name patterns for known enable_thinking / thinking toggle families when local chat_template is unavailable.
# Official DeepSeek-R1 templates always emit <think> with no toggle variable, while DeepSeek-V3.1/V3.2 declare
# a boolean `thinking` toggle; any custom checkpoint whose local chat_template declares enable_thinking/thinking
# is still detected authoritatively in Step 4.
_QWEN3_NAME_RE = re.compile(
    r"(?:^|[^a-z0-9])qwen[-_]?3(?:\.[0-9]+|[-_](?:5|6|moe|next|vl|omni|[0-9]+(?:\.[0-9]+)?b)|(?![0-9]))",
    re.IGNORECASE,
)
_DEEPSEEK_R1_NAME_RE = re.compile(
    r"(?:^|[^a-z0-9])deepseek[-_]?r1(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_DEEPSEEK_THINKING_TOGGLE_NAME_RE = re.compile(
    r"(?:^|[^a-z0-9])deepseek[-_]?v3\.[12](?:$|[^a-z0-9])",
    re.IGNORECASE,
)

_ALL_KNOWN_EFFORT_TOKENS: frozenset[str] = frozenset(
    {"min", "max", "all"}
    | {lvl for prof in EFFORT_PROFILES.values() for lvl in prof["levels"]}
    | {alias for prof in EFFORT_PROFILES.values() for alias in (prof.get("aliases") or {})}
)

_JINJA_TAG_RE = re.compile(r"\{[%\{](.*?)[%\}]\}", re.DOTALL)
_QUOTED_STR_RE = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*""" + '"')


def has_mode_control_chat_template_kwargs(raw: str | Mapping[str, Any] | None) -> bool:
    """Return True if ``raw`` parses as a chat-template kwargs mapping containing a mode-control key."""
    if raw is None:
        return False
    try:
        parsed = parse_chat_template_kwargs(dict(raw) if isinstance(raw, Mapping) else raw)
    except ValueError:
        return False
    return bool(parsed and any(k in _MODE_CONTROL_KWARG_KEYS for k in parsed))


def _format_budgets_spec(modes: Sequence[str], budgets: Mapping[str, int]) -> str:
    return ",".join(f"{m}={int(budgets[m])}" for m in modes if m in budgets)


def _default_thinking_budgets(modes: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in modes:
        key = "true" if m == "on" else "off"
        out[m] = int(EFFORT_DEFAULT_BUDGETS[key])
    return out


def _default_effort_budgets(modes: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for lvl in modes:
        b = default_budget_for_effort(lvl)
        if b is not None:
            out[lvl] = int(b)
    return out


def _model_basename(model: str | Path | None) -> str:
    if model is None:
        return ""
    text = str(model).strip().rstrip("/\\")
    if not text:
        return ""
    return text.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _has_non_toggle_basename(model: str | Path | None) -> bool:
    base = _model_basename(model)
    return bool(base and _NON_TOGGLE_BASENAME_RE.search(base))


def _is_deepseek_r1_name(model: str | Path | None) -> bool:
    if model is None or not str(model).strip():
        return False
    base = _model_basename(model)
    full = str(model).strip()
    return bool(_DEEPSEEK_R1_NAME_RE.search(base) or _DEEPSEEK_R1_NAME_RE.search(full))


def _resolve_local_model_dir(
    model: str | Path | None,
    revision: str | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate a local model directory or cached HF Hub snapshot without network calls."""
    if model is None:
        return None, None
    text = str(model).strip()
    if not text:
        return None, None
    candidate = Path(text)
    if candidate.is_file():
        parent = candidate.parent.resolve()
        return parent, parent
    if candidate.is_dir():
        resolved = candidate.resolve()
        return resolved, resolved

    cache_dir = _hf_hub_cache_root() / ("models--" + text.replace("/", "--"))
    if not cache_dir.is_dir():
        return None, None
    repo_root = cache_dir.resolve()
    refs_root = (cache_dir / "refs").resolve()
    snapshots = cache_dir / "snapshots"
    if not snapshots.is_dir():
        return None, None
    snaps_root = snapshots.resolve()

    rev = revision
    if rev is None:
        ref_main = cache_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                rev = ref_main.read_text(encoding="utf-8").strip() or None
            except (OSError, UnicodeError):
                rev = None
    else:
        try:
            ref_cand = (cache_dir / "refs" / rev).resolve()
            if ref_cand.is_relative_to(refs_root) and ref_cand.is_file():
                rev = ref_cand.read_text(encoding="utf-8").strip() or rev
        except (OSError, UnicodeError):
            pass

    if rev:
        try:
            snap_dir = (snapshots / rev).resolve()
            if snap_dir.is_relative_to(snaps_root) and snap_dir != snaps_root and snap_dir.is_dir():
                return snap_dir, repo_root
        except OSError:
            return None, None
    elif revision is None:
        # Fallback when refs/main is absent: use the sole cached snapshot if unambiguous.
        try:
            dirs = [p.resolve() for p in snapshots.iterdir() if p.is_dir()]
        except OSError:
            return None, None
        valid = [d for d in dirs if d.is_relative_to(snaps_root) and d != snaps_root]
        if len(valid) == 1:
            return valid[0], repo_root
    return None, None


def _read_local_file_safe(model_dir: Path, repo_root: Path, filename: str) -> str | None:
    try:
        target = (model_dir / filename).resolve()
        if not target.is_relative_to(repo_root) or not target.is_file():
            return None
        if target.stat().st_size > _MAX_LOCAL_METADATA_BYTES:
            return None
        return target.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def _extract_chat_template_str(raw: Any) -> str | None:
    if isinstance(raw, str):
        return raw if raw.strip() else None
    if isinstance(raw, Mapping):
        default_val = raw.get("default")
        if isinstance(default_val, str) and default_val.strip():
            return default_val
        for val in raw.values():
            if isinstance(val, str) and val.strip():
                return val
        return None
    if isinstance(raw, list):
        fallback: str | None = None
        for entry in raw:
            if not isinstance(entry, Mapping):
                continue
            tmpl = entry.get("template")
            if not isinstance(tmpl, str) or not tmpl.strip():
                continue
            if str(entry.get("name") or "").strip().lower() == "default":
                return tmpl
            if fallback is None:
                fallback = tmpl
        return fallback
    return None


def _load_local_tokenizer_metadata(
    model: str | Path | None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Read chat_template and tokenizer metadata from a local directory or HF cache snapshot."""
    meta: dict[str, Any] = {
        "model_dir": None,
        "chat_template": None,
        "chat_template_source": None,
        "tokenizer_class": None,
        "auto_map_values": [],
    }
    model_dir, repo_root = _resolve_local_model_dir(model, revision)
    if model_dir is None or repo_root is None:
        return meta
    meta["model_dir"] = str(model_dir)

    # 1. Standalone chat_template.jinja (takes precedence in transformers >= 4.44)
    jinja_text = _read_local_file_safe(model_dir, repo_root, "chat_template.jinja")
    if isinstance(jinja_text, str) and jinja_text.strip():
        meta["chat_template"] = jinja_text
        meta["chat_template_source"] = "chat_template.jinja"

    # 2. Standalone chat_template.json
    if meta["chat_template"] is None:
        ct_json_raw = _read_local_file_safe(model_dir, repo_root, "chat_template.json")
        if ct_json_raw:
            try:
                ct_obj = json.loads(ct_json_raw)
            except ValueError:
                ct_obj = None
            if isinstance(ct_obj, Mapping):
                extracted = _extract_chat_template_str(ct_obj.get("chat_template"))
                if extracted is not None:
                    meta["chat_template"] = extracted
                    meta["chat_template_source"] = "chat_template.json"

    # 3. tokenizer_config.json (chat_template fallback + tokenizer_class / auto_map)
    tok_raw = _read_local_file_safe(model_dir, repo_root, "tokenizer_config.json")
    if tok_raw:
        try:
            tok_obj = json.loads(tok_raw)
        except ValueError:
            tok_obj = None
        if isinstance(tok_obj, Mapping):
            tok_cls = tok_obj.get("tokenizer_class")
            if isinstance(tok_cls, str) and tok_cls.strip():
                meta["tokenizer_class"] = tok_cls.strip()
            auto_map = tok_obj.get("auto_map")
            if isinstance(auto_map, Mapping):
                vals: list[str] = []
                for v in auto_map.values():
                    if isinstance(v, str) and v.strip():
                        vals.append(v.strip())
                    elif isinstance(v, list):
                        vals.extend(str(item).strip() for item in v if isinstance(item, str) and item.strip())
                meta["auto_map_values"] = vals
            if meta["chat_template"] is None:
                extracted = _extract_chat_template_str(tok_obj.get("chat_template"))
                if extracted is not None:
                    meta["chat_template"] = extracted
                    meta["chat_template_source"] = "tokenizer_config.json"

    return meta


def _regex_detect_thinking_toggle(tmpl: str) -> str | None:
    """Stdlib-only fallback when jinja2 is unavailable in a bare system Python before .venv setup."""
    cleaned = re.sub(r"\{#.*?#\}", "", tmpl, flags=re.DOTALL)
    assigned_locals: set[str] = set()
    referenced: set[str] = set()
    for m in _JINJA_TAG_RE.finditer(cleaned):
        body = _QUOTED_STR_RE.sub(" ", m.group(1)).strip()
        if not body:
            continue
        # Remove Jinja whitespace-control dashes at tag edges.
        body = body.strip("-+").strip()
        set_match = re.match(r"^set\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=(.*)$", body, re.DOTALL)
        if set_match:
            lhs = set_match.group(1)
            rhs = set_match.group(2)
            for candidate in ("enable_thinking", "thinking"):
                if re.search(rf"(?<![.\w]){candidate}\b", rhs) and candidate not in assigned_locals:
                    referenced.add(candidate)
            assigned_locals.add(lhs)
            continue
        for_match = re.match(r"^for\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+in\s+(.*)$", body, re.DOTALL)
        if for_match:
            lhs = for_match.group(1)
            rhs = for_match.group(2)
            for candidate in ("enable_thinking", "thinking"):
                if re.search(rf"(?<![.\w]){candidate}\b", rhs) and candidate not in assigned_locals:
                    referenced.add(candidate)
            assigned_locals.add(lhs)
            continue
        for candidate in ("enable_thinking", "thinking"):
            if re.search(rf"(?<![.\w]){candidate}\b", body) and candidate not in assigned_locals:
                referenced.add(candidate)
    if "enable_thinking" in referenced:
        return "enable_thinking"
    if "thinking" in referenced:
        return "thinking"
    return None


def _detect_thinking_toggle_in_template(tmpl: str) -> tuple[str | None, bool]:
    """Inspect a Jinja chat template for ``enable_thinking`` / ``thinking`` toggle variables.

    Returns ``(toggle_key, parsed_ok)``. When ``parsed_ok`` is True and ``toggle_key`` is None,
    the template was parsed authoritatively and does not declare a thinking toggle.
    """
    if not isinstance(tmpl, str) or not ("{{" in tmpl or "{%" in tmpl):
        return None, False
    try:
        undeclared = _jinja_undeclared_variables(tmpl)
    except ImportError:
        return _regex_detect_thinking_toggle(tmpl), True
    except ValueError:
        return None, False
    if "enable_thinking" in undeclared:
        return "enable_thinking", True
    if "thinking" in undeclared:
        return "thinking", True
    return None, True


def _strip_yaml_comment(text: str) -> str:
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(text):
        if in_quote:
            if in_quote == '"' and ch == "\\" and not escaped:
                escaped = True
                continue
            if ch == in_quote and not escaped:
                in_quote = None
            escaped = False
        else:
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == "#" and (idx == 0 or text[idx - 1].isspace()):
                return text[:idx].rstrip()
    return text.rstrip()


def _split_yaml_key_val(text: str) -> tuple[str, str] | None:
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(text):
        if in_quote:
            if in_quote == '"' and ch == "\\" and not escaped:
                escaped = True
                continue
            if ch == in_quote and not escaped:
                in_quote = None
            escaped = False
        else:
            if ch in ("'", '"'):
                in_quote = ch
            elif ch == ":" and (idx + 1 == len(text) or text[idx + 1].isspace()):
                return text[:idx].strip(), text[idx + 1 :].strip()
    return None


def _parse_yaml_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return None
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            return json.loads(text)
        except ValueError:
            return text[1:-1]
    if text == "[]":
        return []
    if text == "{}":
        return {}
    if text.startswith(("{", "[")):
        try:
            return json.loads(text)
        except ValueError:
            pass
    low = text.lower()
    if low in ("null", "~", "none"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"-?[0-9]+", text):
        return int(text)
    if re.fullmatch(r"-?[0-9]+\.[0-9]+", text):
        return float(text)
    return text


def _simple_yaml_load(text: str) -> Any:
    """Minimal pure-stdlib YAML subset parser used only when PyYAML is absent (e.g. bare uv Python before setup)."""
    raw_lines = text.splitlines()
    tokens: list[tuple[int, str]] = []
    for raw in raw_lines:
        expanded = raw.replace("\t", "  ")
        stripped = expanded.lstrip(" ")
        if not stripped or stripped.startswith("#") or stripped in ("---", "..."):
            continue
        indent = len(expanded) - len(stripped)
        cleaned = _strip_yaml_comment(stripped)
        if not cleaned:
            continue
        tokens.append((indent, cleaned))
    if not tokens:
        return None

    def _is_seq_line(line: str) -> bool:
        return line == "-" or line.startswith("- ")

    def _parse_block_scalar(idx: int, parent_indent: int) -> tuple[str, int]:
        parts: list[str] = []
        while idx < len(tokens) and tokens[idx][0] > parent_indent:
            parts.append(tokens[idx][1])
            idx += 1
        return " ".join(parts), idx

    def _parse_mapping(idx: int, map_indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        while idx < len(tokens):
            ind, line = tokens[idx]
            if ind < map_indent:
                break
            if ind > map_indent:
                idx += 1
                continue
            if _is_seq_line(line):
                break
            kv = _split_yaml_key_val(line)
            if kv is None:
                idx += 1
                continue
            raw_k, rest = kv
            key = str(_parse_yaml_scalar(raw_k))
            idx += 1
            if rest in (">", ">-", "|", "|-"):
                val, idx = _parse_block_scalar(idx, map_indent)
                mapping[key] = val
            elif rest:
                mapping[key] = _parse_yaml_scalar(rest)
            elif idx < len(tokens):
                nxt_ind, nxt_line = tokens[idx]
                if nxt_ind > map_indent:
                    val, idx = _parse_node(idx)
                    mapping[key] = val
                elif nxt_ind == map_indent and _is_seq_line(nxt_line):
                    val, idx = _parse_sequence(idx, nxt_ind)
                    mapping[key] = val
                else:
                    mapping[key] = None
            else:
                mapping[key] = None
        return mapping, idx

    def _parse_sequence(idx: int, seq_indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        while idx < len(tokens):
            ind, line = tokens[idx]
            if ind < seq_indent or (ind == seq_indent and not _is_seq_line(line)):
                break
            if ind > seq_indent:
                idx += 1
                continue
            rest = line[1:].strip()
            idx += 1
            if not rest:
                if idx < len(tokens) and tokens[idx][0] > seq_indent:
                    val, idx = _parse_node(idx)
                    items.append(val)
                else:
                    items.append(None)
                continue
            kv = _split_yaml_key_val(rest)
            if kv is not None:
                raw_k, val_rest = kv
                item_map: dict[str, Any] = {}
                key = str(_parse_yaml_scalar(raw_k))
                if val_rest in (">", ">-", "|", "|-"):
                    val, idx = _parse_block_scalar(idx, seq_indent)
                    item_map[key] = val
                elif val_rest:
                    item_map[key] = _parse_yaml_scalar(val_rest)
                elif idx < len(tokens) and tokens[idx][0] > seq_indent + 2:
                    val, idx = _parse_node(idx)
                    item_map[key] = val
                else:
                    item_map[key] = None
                if idx < len(tokens) and tokens[idx][0] > seq_indent:
                    sub_indent = tokens[idx][0]
                    if not _is_seq_line(tokens[idx][1]):
                        extra_map, idx = _parse_mapping(idx, sub_indent)
                        item_map.update(extra_map)
                items.append(item_map)
            else:
                items.append(_parse_yaml_scalar(rest))
        return items, idx

    def _parse_node(idx: int) -> tuple[Any, int]:
        ind, line = tokens[idx]
        if _is_seq_line(line):
            return _parse_sequence(idx, ind)
        return _parse_mapping(idx, ind)

    parsed, _ = _parse_node(0)
    return parsed


def _load_yaml_text_safe(text: str) -> Any:
    try:
        import yaml
    except ImportError:
        try:
            return _simple_yaml_load(text)
        except Exception:  # noqa: BLE001
            return None
    try:
        return yaml.safe_load(text)
    except Exception:  # noqa: BLE001
        return None


def _load_manifest_safe(run_dir: str | Path | None) -> dict[str, Any] | None:
    if run_dir is None or not str(run_dir).strip():
        return None
    manifest_path = Path(run_dir) / "manifest.yaml"
    if not manifest_path.is_file():
        return None
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    loaded = _load_yaml_text_safe(raw_text)
    return loaded if isinstance(loaded, dict) else None


def _match_builtin_profile_thinking_toggle(model: str | Path | None) -> tuple[str | None, str | None]:
    """Check built-in eval profiles under ``src/ablator/profiles/`` for a thinking_toggle declaration."""
    if model is None or not str(model).strip():
        return None, None
    profiles_dir = Path(__file__).resolve().parent / "profiles"
    if not profiles_dir.is_dir():
        return None, None

    target_norm = str(model).strip().lower()
    target_base = _model_basename(model).lower()
    for path in sorted(profiles_dir.glob("*.yaml")):
        try:
            data = _load_yaml_text_safe(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError):
            continue
        if not isinstance(data, Mapping):
            continue
        models = data.get("models")
        if not isinstance(models, list):
            continue
        matched = False
        for entry in models:
            if not isinstance(entry, str):
                continue
            e_norm = entry.strip().lower()
            e_base = _model_basename(entry).lower()
            if e_norm == target_norm or (target_base and e_base == target_base):
                matched = True
                break
        if not matched:
            continue
        toggle = data.get("thinking_toggle")
        if isinstance(toggle, Mapping) and toggle.get("thinking_on") and toggle.get("thinking_off"):
            on_map = toggle.get("thinking_on")
            if isinstance(on_map, Mapping):
                if "enable_thinking" in on_map:
                    return "enable_thinking", str(data.get("name") or path.stem)
                if "thinking" in on_map:
                    return "thinking", str(data.get("name") or path.stem)
    return None, None


def _detect_thinking_from_config(
    config: dict[str, Any] | None,
    prov_archs: Sequence[str] = (),
) -> str | None:
    if isinstance(config, dict):
        for _, block in _iter_config_blocks(config):
            mt = block.get("model_type")
            if isinstance(mt, str):
                norm = mt.strip().lower().replace("-", "_")
                if norm in _THINKING_CONFIG_MODEL_TYPES:
                    return f"model_type={mt!r}"
            archs = block.get("architectures")
            if isinstance(archs, list):
                for arch in archs:
                    if isinstance(arch, str):
                        low = arch.strip().lower()
                        if any(low.startswith(prefix) for prefix in _THINKING_ARCH_PREFIXES):
                            return f"architecture={arch!r}"
    for arch in prov_archs:
        if isinstance(arch, str):
            low = arch.strip().lower()
            if any(low.startswith(prefix) for prefix in _THINKING_ARCH_PREFIXES):
                return f"provenance architecture={arch!r}"
    return None


def _detect_thinking_from_model_name(model: str | Path | None) -> str | None:
    if model is None or not str(model).strip():
        return None
    if _has_non_toggle_basename(model) or _is_deepseek_r1_name(model):
        return None
    base = _model_basename(model)
    full = str(model).strip()
    for text in (base, full):
        if not text:
            continue
        if _QWEN3_NAME_RE.search(text):
            return "Qwen3 family"
        if _DEEPSEEK_THINKING_TOGGLE_NAME_RE.search(text):
            return "DeepSeek-V3.1/V3.2 family"
    return None


def _config_declares_model_identity(config: dict[str, Any] | None) -> bool:
    """Return True if ``config`` explicitly names a ``model_type`` or ``architectures``."""
    if not isinstance(config, dict):
        return False
    for _, block in _iter_config_blocks(config):
        mt = block.get("model_type")
        if isinstance(mt, str) and mt.strip():
            return True
        archs = block.get("architectures")
        if isinstance(archs, list) and any(isinstance(a, str) and a.strip() for a in archs):
            return True
    return False


def _detect_effort_family(
    model: str | Path | None,
    *,
    config: dict[str, Any] | None = None,
    prov_archs: Sequence[str] = (),
    prov_tok_class: str | None = None,
    prov_source: str | None = None,
    tok_meta: Mapping[str, Any] | None = None,
    tokenizer: Any | None = None,
) -> tuple[str | None, str]:
    """Detect supported multi-level reasoning_effort family from config, provenance, tokenizer, or model name.

    When ``config`` explicitly declares a non-effort ``model_type``/``architectures`` (e.g. ``llama``),
    do not let an unrelated directory path or model string override the config identity.
    """
    if config is not None:
        cfg_fam = resolve_family(None, config=config)
        if cfg_fam is not None:
            return cfg_fam, "config"

    for arch in prov_archs:
        if isinstance(arch, str):
            f = _detect_family_from_text(arch)
            if f is not None:
                return f, "provenance"
    if prov_tok_class:
        f = _detect_family_from_text(prov_tok_class)
        if f is not None:
            return f, "provenance"
    if isinstance(tok_meta, Mapping):
        tok_cls = tok_meta.get("tokenizer_class")
        if isinstance(tok_cls, str):
            f = _detect_family_from_text(tok_cls)
            if f is not None:
                return f, "tokenizer_config"
        for val in tok_meta.get("auto_map_values") or ():
            if isinstance(val, str):
                f = _detect_family_from_text(val)
                if f is not None:
                    return f, "tokenizer_config"
    if tokenizer is not None:
        f = _detect_family_from_text(type(tokenizer).__name__)
        if f is not None:
            return f, "tokenizer"

    if not _config_declares_model_identity(config):
        if model is not None:
            text = str(model).strip()
            # For local filesystem paths, inspect only the checkpoint basename so parent directory names
            # (e.g. /tmp/qwen4_tests/my_llama) do not misclassify an unrelated model.
            p = Path(text)
            probe_text = _model_basename(text) if (p.exists() or p.is_absolute()) else text
            f = _detect_family_from_text(probe_text)
            if f is not None:
                return f, "model_name"
        if prov_source:
            f = _detect_family_from_text(prov_source)
            if f is not None:
                return f, "provenance"
    return None, ""


def _build_detection_result(
    *,
    detected_type: str,
    mode_kind: str,
    family: str | None = None,
    toggle_key: str | None = None,
    modes: Sequence[str] = (),
    budgets: Mapping[str, int] | None = None,
    source: str = "default",
    reason: str = "",
    budgets_are_custom: bool = False,
) -> dict[str, Any]:
    modes_list = [str(m) for m in modes]
    budgets_dict = {str(k): int(v) for k, v in (budgets or {}).items()}
    budgets_spec = _format_budgets_spec(modes_list, budgets_dict)
    if mode_kind == MODE_KIND_THINKING_MODES:
        cli_flag = "--thinking-modes"
        cli_value = ",".join(modes_list)
    elif mode_kind == MODE_KIND_REASONING_EFFORTS:
        cli_flag = "--reasoning-efforts"
        cli_value = ",".join(modes_list)
    else:
        cli_flag = ""
        cli_value = ""
    return {
        "detected_type": detected_type,
        "mode_kind": mode_kind,
        "family": family,
        "toggle_key": toggle_key,
        "modes": modes_list,
        "budgets": budgets_dict,
        "budgets_spec": budgets_spec,
        "cli_flag": cli_flag,
        "cli_value": cli_value,
        "source": source,
        "budgets_are_custom": bool(budgets_are_custom),
        "reason": reason,
    }


def _manifest_has_prior_extract_or_edit(manifest: Mapping[str, Any]) -> bool:
    """Return True if ``manifest`` already recorded a completed ``contrast_set``/``extract`` or ``edit`` step."""
    for section in ("contrast_set", "edit"):
        block = manifest.get(section)
        if isinstance(block, Mapping) and bool(block):
            return True
    events = manifest.get("events")
    if isinstance(events, list):
        for ev in events:
            if (
                isinstance(ev, Mapping)
                and ev.get("event") in ("extract", "edit")
                and ev.get("status") == "ok"
            ):
                return True
    return False


def _detect_model_intrinsic(
    model: str | Path | None,
    *,
    effective_revision: str | None = None,
    config: dict[str, Any] | None = None,
    chat_template: str | None = None,
    tokenizer: Any | None = None,
    prov_archs: Sequence[str] = (),
    prov_tok_class: str | None = None,
    prov_source: str | None = None,
) -> dict[str, Any]:
    """Detect the intrinsic reasoning model type from local config/template/profile/name (ignoring manifest mode)."""
    local_cfg = config
    if local_cfg is None and model is not None:
        local_cfg, _ = load_model_config_local(model, effective_revision)
    tok_meta = _load_local_tokenizer_metadata(model, effective_revision)

    # Multi-level reasoning_effort families take priority over enable_thinking.
    fam, fam_src = _detect_effort_family(
        model,
        config=local_cfg,
        prov_archs=prov_archs,
        prov_tok_class=prov_tok_class,
        prov_source=prov_source,
        tok_meta=tok_meta,
        tokenizer=tokenizer,
    )
    if fam is not None:
        min_lvl, max_lvl = default_efforts_for_family(fam)
        modes_list = [min_lvl] if min_lvl == max_lvl else [min_lvl, max_lvl]
        budgets = _default_effort_budgets(modes_list)
        return _build_detection_result(
            detected_type=DETECTED_TYPE_REASONING_EFFORT,
            mode_kind=MODE_KIND_REASONING_EFFORTS,
            family=fam,
            modes=modes_list,
            budgets=budgets,
            source=fam_src,
            reason=f"matched reasoning_effort family {fam!r} via {fam_src} (default min+max: {','.join(modes_list)})",
        )

    # Authoritative tokenizer or local chat_template inspection.
    if tokenizer is not None:
        try:
            accepted = accepted_chat_template_kwargs(tokenizer)
        except Exception:  # noqa: BLE001
            accepted = frozenset()
        if "enable_thinking" in accepted or "thinking" in accepted:
            toggle_key = detect_thinking_toggle_key(tokenizer)
            modes_list = ["off", "on"]
            return _build_detection_result(
                detected_type=DETECTED_TYPE_ENABLE_THINKING,
                mode_kind=MODE_KIND_THINKING_MODES,
                toggle_key=toggle_key,
                modes=modes_list,
                budgets=_default_thinking_budgets(modes_list),
                source="tokenizer",
                reason=f"tokenizer chat_template accepts {toggle_key!r} toggle",
            )
        return _build_detection_result(
            detected_type=DETECTED_TYPE_NON_REASONING,
            mode_kind=MODE_KIND_SINGLE,
            source="tokenizer",
            reason="tokenizer chat_template does not declare 'enable_thinking' or 'thinking' toggle",
        )

    tmpl_str = chat_template if chat_template is not None else tok_meta.get("chat_template")
    tmpl_source = (
        "chat_template"
        if chat_template is not None
        else (tok_meta.get("chat_template_source") or "chat_template")
    )
    if isinstance(tmpl_str, str) and tmpl_str.strip():
        toggle_key, parsed_ok = _detect_thinking_toggle_in_template(tmpl_str)
        if toggle_key is not None:
            modes_list = ["off", "on"]
            return _build_detection_result(
                detected_type=DETECTED_TYPE_ENABLE_THINKING,
                mode_kind=MODE_KIND_THINKING_MODES,
                toggle_key=toggle_key,
                modes=modes_list,
                budgets=_default_thinking_budgets(modes_list),
                source=str(tmpl_source),
                reason=f"{tmpl_source} declares {toggle_key!r} toggle",
            )
        if parsed_ok:
            return _build_detection_result(
                detected_type=DETECTED_TYPE_NON_REASONING,
                mode_kind=MODE_KIND_SINGLE,
                source=str(tmpl_source),
                reason=f"{tmpl_source} does not declare 'enable_thinking' or 'thinking' toggle",
            )

    # Built-in eval profile preset check (when no local chat_template was present).
    profile_toggle, profile_name = _match_builtin_profile_thinking_toggle(model)
    if profile_toggle is not None:
        modes_list = ["off", "on"]
        return _build_detection_result(
            detected_type=DETECTED_TYPE_ENABLE_THINKING,
            mode_kind=MODE_KIND_THINKING_MODES,
            toggle_key=profile_toggle,
            modes=modes_list,
            budgets=_default_thinking_budgets(modes_list),
            source="profile",
            reason=f"built-in eval profile {profile_name!r} defines {profile_toggle!r} toggle",
        )

    # Local config.json / provenance architecture fallback (when no local chat_template was present).
    if not _has_non_toggle_basename(model) and not _is_deepseek_r1_name(model):
        cfg_hit = _detect_thinking_from_config(local_cfg, prov_archs)
        if cfg_hit is not None:
            modes_list = ["off", "on"]
            return _build_detection_result(
                detected_type=DETECTED_TYPE_ENABLE_THINKING,
                mode_kind=MODE_KIND_THINKING_MODES,
                toggle_key="enable_thinking",
                modes=modes_list,
                budgets=_default_thinking_budgets(modes_list),
                source="config",
                reason=f"config {cfg_hit} matched enable_thinking model family",
            )

    # Model-name fallback (when neither local chat_template nor config settled it).
    name_hit = _detect_thinking_from_model_name(model) or _detect_thinking_from_model_name(prov_source)
    if name_hit is not None:
        modes_list = ["off", "on"]
        return _build_detection_result(
            detected_type=DETECTED_TYPE_ENABLE_THINKING,
            mode_kind=MODE_KIND_THINKING_MODES,
            toggle_key="enable_thinking",
            modes=modes_list,
            budgets=_default_thinking_budgets(modes_list),
            source="model_name",
            reason=f"model identifier matched {name_hit} (enable_thinking fallback)",
        )

    return _build_detection_result(
        detected_type=DETECTED_TYPE_NON_REASONING,
        mode_kind=MODE_KIND_SINGLE,
        source="default",
        reason="no reasoning_effort family or thinking toggle detected; defaulting to single mode",
    )


def _recorded_edit_single_mode_override_args(manifest: Mapping[str, Any]) -> tuple[str, str]:
    """Recover recorded ``(--reasoning-effort, --chat-template-kwargs)`` for ``edit.multi_mode_override == 'single_mode_override'``.

    When ``edit`` overrode a multi-mode extract into single mode via ``--reasoning-effort`` or fixed
    ``--chat-template-kwargs``, passing bare ``--single-mode`` to downstream ``eval`` would clear that effort/kwargs.
    Instead, recover the exact recorded override so downstream phases evaluate under the same single-mode condition.
    """
    eff_raw: Any = None
    ct_raw: Any = None
    events = manifest.get("events")
    if isinstance(events, list):
        for ev in reversed(events):
            if (
                isinstance(ev, Mapping)
                and ev.get("event") == "edit"
                and ev.get("status") == "ok"
            ):
                details = ev.get("details")
                if isinstance(details, Mapping):
                    if details.get("reasoning_effort") is not None:
                        eff_raw = details.get("reasoning_effort")
                    if details.get("chat_template_kwargs") is not None:
                        ct_raw = details.get("chat_template_kwargs")
                break
    if eff_raw is None and manifest.get("reasoning_effort") is not None:
        eff_raw = manifest.get("reasoning_effort")
    if ct_raw is None and manifest.get("chat_template_kwargs") is not None:
        ct_raw = manifest.get("chat_template_kwargs")

    norm_eff: dict[str, Any] | None = None
    eff_level = ""
    if isinstance(eff_raw, Mapping):
        try:
            norm_eff = canonical_reasoning_effort(dict(eff_raw))
        except ValueError:
            norm_eff = None
        if norm_eff is not None and norm_eff.get("level"):
            eff_level = str(norm_eff["level"])
        elif eff_raw.get("level"):
            eff_level = str(eff_raw["level"]).strip().lower()
    elif isinstance(eff_raw, str) and eff_raw.strip():
        eff_level = eff_raw.strip().lower()

    ct_dict: dict[str, Any] | None = None
    if isinstance(ct_raw, Mapping):
        try:
            ct_dict = parse_chat_template_kwargs(dict(ct_raw))
        except ValueError:
            ct_dict = None
    elif isinstance(ct_raw, str) and ct_raw.strip():
        try:
            ct_dict = parse_chat_template_kwargs(ct_raw)
        except ValueError:
            ct_dict = None

    if norm_eff is not None and ct_dict is not None:
        ct_dict = strip_effort_template_kwargs(ct_dict, norm_eff)
    elif eff_level and ct_dict is not None and ct_dict.get("reasoning_effort") == eff_level:
        ct_dict = {k: v for k, v in ct_dict.items() if k != "reasoning_effort"} or None

    ct_json = format_chat_template_kwargs(ct_dict) if ct_dict else ""
    return eff_level, ct_json or ""


def _merge_manifest_multimode_budgets(
    *,
    kind: str,
    modes_list: Sequence[str],
    plan: Mapping[str, Any],
    manifest: Mapping[str, Any] | None,
    explicit_by_effort: str | None,
    explicit_thinking_on: int | None,
) -> tuple[dict[str, int], bool, str, str]:
    """Merge explicit CLI budget overrides over ``manifest['multi_mode']`` recorded per-mode budgets.

    Returns ``(merged_budgets, pass_budgets_flag, pass_budgets_value, pass_thinking_on_budget)``.
    When an unspecified mode inherits a non-default budget from ``manifest['multi_mode']`` (for example,
    extract ran with ``--extract-args '--max-new-tokens 512'`` alongside ``--thinking-on-max-new-tokens 16384``),
    emits the full merged ``--max-new-tokens-by-effort`` spec so downstream ``edit``/``eval`` preserve every mode's
    budget instead of resetting unspecified modes back to ``EFFORT_DEFAULT_BUDGETS`` (issues #611, #1454).
    """
    defaults = (
        _default_thinking_budgets(modes_list)
        if kind == MODE_KIND_THINKING_MODES
        else _default_effort_budgets(modes_list)
    )
    budgets = {m["name"]: int(m["max_new_tokens"]) for m in plan["modes"]}

    explicit_keys: set[str] = set()
    if kind == MODE_KIND_THINKING_MODES:
        if explicit_by_effort is not None:
            explicit_keys.update(parse_thinking_mode_budgets(explicit_by_effort, allowed_modes=modes_list).keys())
        if explicit_thinking_on is not None:
            explicit_keys.add("on")
    else:
        if explicit_by_effort is not None:
            explicit_keys.update(
                parse_effort_budgets(
                    explicit_by_effort,
                    allowed_levels=modes_list,
                    family=plan.get("family"),
                ).keys()
            )

    rec: dict[str, Any] | None = None
    if isinstance(manifest, Mapping) and manifest.get("multi_mode") is not None:
        try:
            cand = recorded_multimode(manifest)
        except ValueError:
            cand = None
        if cand is not None and cand.get("kind") == kind:
            rec = cand

    inherited_custom = False
    if rec is not None:
        rec_by_name = {
            entry["name"]: int(entry["max_new_tokens"])
            for entry in rec["modes"]
            if isinstance(entry.get("max_new_tokens"), int)
            and not isinstance(entry.get("max_new_tokens"), bool)
            and int(entry["max_new_tokens"]) > 0
        }
        for m_name in modes_list:
            if m_name not in explicit_keys and m_name in rec_by_name:
                budgets[m_name] = rec_by_name[m_name]
                if m_name in defaults and rec_by_name[m_name] != defaults[m_name]:
                    inherited_custom = True

    if inherited_custom:
        full_spec = _format_budgets_spec(modes_list, budgets)
        # Full per-mode spec already includes any explicit thinking_on budget; omit redundant flag.
        return budgets, True, full_spec, ""

    return (
        budgets,
        explicit_by_effort is not None,
        str(explicit_by_effort or ""),
        str(explicit_thinking_on) if explicit_thinking_on is not None else "",
    )


def resolve_phase_budget_spec(
    *,
    kind: str,
    modes: Sequence[str],
    family: str | None = None,
    run_dir: str | Path | None = None,
    top_by_effort: str | None = None,
    top_thinking_on: int | str | None = None,
    phase_max_new_tokens: int | str | None = None,
    phase_by_effort: str | None = None,
    phase_thinking_on: int | str | None = None,
) -> str:
    """Compute a unified ``--max-new-tokens-by-effort`` spec for one multi-mode phase (issues #611, #1451, #1454).

    Enforces the exact #611/#1451 precedence across every active mode:
    1. Explicit per-mode ``--max-new-tokens-by-effort`` (top-level or ``--<phase>-args``)
    2. Explicit ``--thinking-on-max-new-tokens`` for ``on`` (top-level or ``--<phase>-args``)
    3. Phase-level ``--max-new-tokens`` from ``--<phase>-args``
    4. Recorded per-mode budget in ``manifest['multi_mode']``
    5. ``EFFORT_DEFAULT_BUDGETS`` default

    Raises ``ValueError`` on invalid values or conflicting budgets between top-level and phase flags.
    """
    modes_list = [str(m).strip().lower() for m in modes if str(m).strip()]
    if not modes_list or kind not in (MODE_KIND_THINKING_MODES, MODE_KIND_REASONING_EFFORTS):
        return ""

    eff_by_effort_raw = top_by_effort if top_by_effort is not None else phase_by_effort
    eff_thinking_on = _validate_positive_int_opt(
        top_thinking_on if top_thinking_on is not None else phase_thinking_on,
        "--thinking-on-max-new-tokens",
    )
    phase_mnt = _validate_positive_int_opt(phase_max_new_tokens, "--max-new-tokens")

    if kind == MODE_KIND_THINKING_MODES:
        if eff_thinking_on is not None and "on" not in modes_list:
            raise ValueError(
                "--thinking-on-max-new-tokens cannot be used when thinking mode 'on' is not included "
                "(issues #916, #1450, #1454)"
            )
        explicit_map = parse_thinking_mode_budgets(eff_by_effort_raw, allowed_modes=modes_list)
        if eff_thinking_on is not None and "on" in explicit_map and explicit_map["on"] != eff_thinking_on:
            raise ValueError(
                f"--thinking-on-max-new-tokens ({eff_thinking_on}) conflicts with "
                f"--max-new-tokens-by-effort on={explicit_map['on']} (issues #1450, #1454)"
            )
        defaults = _default_thinking_budgets(modes_list)
    else:
        if eff_thinking_on is not None:
            raise ValueError(
                "--thinking-on-max-new-tokens cannot be combined with --reasoning-efforts; "
                "use --max-new-tokens-by-effort instead (issues #621, #1450, #1454)"
            )
        explicit_map = parse_effort_budgets(
            eff_by_effort_raw,
            allowed_levels=modes_list,
            family=family or None,
        )
        defaults = _default_effort_budgets(modes_list)

    rec_by_name: dict[str, int] = {}
    manifest = _load_manifest_safe(run_dir)
    if isinstance(manifest, Mapping) and manifest.get("multi_mode") is not None:
        try:
            rec = recorded_multimode(manifest)
        except ValueError:
            rec = None
        if rec is not None and rec.get("kind") == kind:
            for entry in rec["modes"]:
                b_val = entry.get("max_new_tokens")
                if isinstance(b_val, int) and not isinstance(b_val, bool) and b_val > 0:
                    rec_by_name[entry["name"]] = int(b_val)

    resolved: dict[str, int] = {}
    for m_name in modes_list:
        if m_name in explicit_map:
            resolved[m_name] = int(explicit_map[m_name])
        elif kind == MODE_KIND_THINKING_MODES and m_name == "on" and eff_thinking_on is not None:
            resolved[m_name] = int(eff_thinking_on)
        elif phase_mnt is not None:
            resolved[m_name] = int(phase_mnt)
        elif m_name in rec_by_name:
            resolved[m_name] = int(rec_by_name[m_name])
        elif m_name in defaults:
            resolved[m_name] = int(defaults[m_name])
    return _format_budgets_spec(modes_list, resolved)


def detect_model_multimode(
    model: str | Path | None,
    *,
    run_dir: str | Path | None = None,
    revision: str | None = None,
    config: dict[str, Any] | None = None,
    chat_template: str | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Classify ``model`` into reasoning_effort, enable_thinking, or non_reasoning without loading weights."""
    manifest = _load_manifest_safe(run_dir)
    prov = (
        manifest.get("provenance")
        if isinstance(manifest, Mapping) and isinstance(manifest.get("provenance"), Mapping)
        else {}
    )
    prov_rev_raw = prov.get("loaded_revision") or prov.get("revision")
    prov_revision = (
        str(prov_rev_raw).strip()
        if isinstance(prov_rev_raw, str) and prov_rev_raw.strip() and prov_rev_raw.strip() != "local"
        else None
    )
    prov_archs = [a for a in (prov.get("config_architectures") or []) if isinstance(a, str)]
    prov_tok_class = prov.get("tokenizer_class") if isinstance(prov.get("tokenizer_class"), str) else None
    prov_source = prov.get("source") if isinstance(prov.get("source"), str) else None
    effective_revision = revision or prov_revision

    # Step 1: Inherit recorded manifest.multi_mode or respect recorded single-mode manifest controls.
    if isinstance(manifest, Mapping):
        edit_block = manifest.get("edit") if isinstance(manifest.get("edit"), Mapping) else {}
        edit_mm_override = edit_block.get("multi_mode_override")
        if edit_mm_override in ("single_mode_opt_out", "single_mode_override"):
            intrinsic = _detect_model_intrinsic(
                model,
                effective_revision=effective_revision,
                config=config,
                chat_template=chat_template,
                tokenizer=tokenizer,
                prov_archs=prov_archs,
                prov_tok_class=prov_tok_class,
                prov_source=prov_source,
            )
            res = _build_detection_result(
                detected_type=intrinsic["detected_type"],
                mode_kind=MODE_KIND_SINGLE,
                family=intrinsic.get("family"),
                source="manifest",
                reason=f"manifest.edit recorded {edit_mm_override}; preserving single mode",
            )
            if edit_mm_override == "single_mode_override":
                rec_eff_lvl, rec_ct_json = _recorded_edit_single_mode_override_args(manifest)
                if rec_eff_lvl or rec_ct_json:
                    res["manifest_override_reasoning_effort"] = rec_eff_lvl
                    res["manifest_override_chat_template_kwargs"] = rec_ct_json
                    res["manifest_requires_single_mode_flag"] = False
                else:
                    res["manifest_requires_single_mode_flag"] = manifest.get("multi_mode") is not None
            else:
                res["manifest_requires_single_mode_flag"] = manifest.get("multi_mode") is not None
            return res

        if manifest.get("multi_mode") is not None:
            try:
                rec = recorded_multimode(manifest)
            except ValueError:
                rec = None
            if rec is not None:
                kind = rec["kind"]
                modes_list = list(rec["mode_names"])
                family = rec.get("family")
                defaults = (
                    _default_thinking_budgets(modes_list)
                    if kind == MODE_KIND_THINKING_MODES
                    else _default_effort_budgets(modes_list)
                )
                budgets: dict[str, int] = {}
                custom = False
                toggle_key: str | None = None
                for entry in rec["modes"]:
                    m_name = entry["name"]
                    b_val = entry.get("max_new_tokens")
                    if isinstance(b_val, int) and not isinstance(b_val, bool) and b_val > 0:
                        budgets[m_name] = int(b_val)
                        if m_name in defaults and int(b_val) != defaults[m_name]:
                            custom = True
                    elif m_name in defaults:
                        budgets[m_name] = defaults[m_name]
                    if kind == MODE_KIND_THINKING_MODES and toggle_key is None and entry.get("toggle_key"):
                        toggle_key = str(entry["toggle_key"])
                return _build_detection_result(
                    detected_type=(
                        DETECTED_TYPE_ENABLE_THINKING
                        if kind == MODE_KIND_THINKING_MODES
                        else DETECTED_TYPE_REASONING_EFFORT
                    ),
                    mode_kind=kind,
                    family=family,
                    toggle_key=toggle_key if kind == MODE_KIND_THINKING_MODES else None,
                    modes=modes_list,
                    budgets=budgets,
                    source="manifest",
                    budgets_are_custom=custom,
                    reason=f"inherited recorded manifest.multi_mode ({kind}: {','.join(modes_list)})",
                )

        # If manifest already locked this run to single-mode reasoning_effort, fixed mode kwargs,
        # or already completed extract/edit without multi_mode, preserve single mode on resume.
        manifest_eff = manifest.get("reasoning_effort")
        manifest_ct = manifest.get("chat_template_kwargs")
        has_manifest_single_ct = isinstance(manifest_ct, Mapping) and any(
            k in _MODE_CONTROL_KWARG_KEYS for k in manifest_ct
        )
        has_single_extract_or_edit = _manifest_has_prior_extract_or_edit(manifest)
        if manifest_eff is not None or has_manifest_single_ct or has_single_extract_or_edit:
            intrinsic = _detect_model_intrinsic(
                model,
                effective_revision=effective_revision,
                config=config,
                chat_template=chat_template,
                tokenizer=tokenizer,
                prov_archs=prov_archs,
                prov_tok_class=prov_tok_class,
                prov_source=prov_source,
            )
            eff_fam = (
                str(manifest_eff.get("family"))
                if isinstance(manifest_eff, Mapping) and manifest_eff.get("family")
                else intrinsic.get("family")
            )
            if manifest_eff is not None:
                det_type = DETECTED_TYPE_REASONING_EFFORT
                why = "manifest already recorded single-mode reasoning_effort; preserving single mode"
            elif has_manifest_single_ct:
                det_type = (
                    DETECTED_TYPE_REASONING_EFFORT
                    if isinstance(manifest_ct, Mapping) and "reasoning_effort" in manifest_ct
                    else DETECTED_TYPE_ENABLE_THINKING
                )
                why = "manifest already recorded single-mode chat_template_kwargs; preserving single mode"
            else:
                det_type = intrinsic["detected_type"]
                why = "manifest already recorded single-mode contrast_set/edit without multi_mode; preserving single mode"
            return _build_detection_result(
                detected_type=det_type,
                mode_kind=MODE_KIND_SINGLE,
                family=eff_fam,
                source="manifest",
                reason=why,
            )

    return _detect_model_intrinsic(
        model,
        effective_revision=effective_revision,
        config=config,
        chat_template=chat_template,
        tokenizer=tokenizer,
        prov_archs=prov_archs,
        prov_tok_class=prov_tok_class,
        prov_source=prov_source,
    )


def resolve_run_multimode(
    *,
    model: str | Path | None,
    run_dir: str | Path | None = None,
    revision: str | None = None,
    thinking_modes: str | None = None,
    reasoning_efforts: str | None = None,
    reasoning_effort: str | None = None,
    chat_template_kwargs: str | None = None,
    max_new_tokens_by_effort: str | None = None,
    thinking_on_max_new_tokens: int | str | None = None,
    single_mode: bool = False,
    config: dict[str, Any] | None = None,
    chat_template: str | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Combine lightweight auto-detection with explicit ``run.sh`` overrides and fail-fast conflict validation."""
    auto = detect_model_multimode(
        model,
        run_dir=run_dir,
        revision=revision,
        config=config,
        chat_template=chat_template,
        tokenizer=tokenizer,
    )

    has_tm = thinking_modes is not None
    has_re = reasoning_efforts is not None
    has_single_re = reasoning_effort is not None
    has_ct = chat_template_kwargs is not None
    thinking_on_budget = _validate_positive_int_opt(
        thinking_on_max_new_tokens, "--thinking-on-max-new-tokens"
    )

    # Strict fail-fast mutual-exclusion checks (matching multimode.py & cli.py).
    if has_tm and has_re:
        raise ValueError("--thinking-modes and --reasoning-efforts cannot be combined (issues #621, #916, #1450, #1454)")
    if has_tm and has_single_re:
        raise ValueError("--thinking-modes and --reasoning-effort cannot be combined (issues #621, #1450, #1454)")
    if has_re and has_single_re:
        raise ValueError("--reasoning-effort and --reasoning-efforts cannot be combined (issues #621, #1454)")
    if single_mode and (has_tm or has_re):
        raise ValueError("--single-mode cannot be combined with --thinking-modes or --reasoning-efforts (issues #1451, #1454)")
    if single_mode and thinking_on_budget is not None:
        raise ValueError("--thinking-on-max-new-tokens cannot be combined with --single-mode (issues #1451, #1454)")
    if has_re and thinking_on_budget is not None:
        raise ValueError(
            "--thinking-on-max-new-tokens cannot be combined with --reasoning-efforts; "
            "use --max-new-tokens-by-effort instead (issues #621, #1450, #1454)"
        )
    if has_single_re and thinking_on_budget is not None:
        raise ValueError(
            "--thinking-on-max-new-tokens requires --thinking-modes containing 'on' (issues #916, #1450, #1454)"
        )

    parsed_ct = parse_chat_template_kwargs(chat_template_kwargs) if has_ct else None
    if (has_tm or has_re) and parsed_ct is not None:
        conflicting = sorted(k for k in parsed_ct if k in _MODE_CONTROL_KWARG_KEYS)
        if conflicting:
            flag = "--thinking-modes" if has_tm else "--reasoning-efforts"
            raise ValueError(
                f"--chat-template-kwargs fixes mode-controlling key(s) {', '.join(conflicting)}, "
                f"which conflicts with {flag}; omit {', '.join(conflicting)} from --chat-template-kwargs "
                "(issues #1450, #1454)"
            )

    manifest = _load_manifest_safe(run_dir)
    prov = (
        manifest.get("provenance")
        if isinstance(manifest, Mapping) and isinstance(manifest.get("provenance"), Mapping)
        else {}
    )
    prov_rev_raw = prov.get("loaded_revision") or prov.get("revision")
    prov_revision = (
        str(prov_rev_raw).strip()
        if isinstance(prov_rev_raw, str) and prov_rev_raw.strip() and prov_rev_raw.strip() != "local"
        else None
    )
    effective_revision = revision or prov_revision
    local_cfg = config
    if local_cfg is None and model is not None:
        local_cfg, _ = load_model_config_local(model, effective_revision)

    def _pack(
        base: dict[str, Any],
        *,
        is_auto: bool,
        override_source: str | None,
        pass_single_mode: bool = False,
        pass_budgets_flag: bool = False,
        pass_budgets_value: str = "",
        pass_thinking_on_budget: str = "",
        pass_reasoning_effort: str = "",
        pass_chat_template_kwargs: str = "",
    ) -> dict[str, Any]:
        return {
            **base,
            "is_auto": is_auto,
            "override_source": override_source,
            "pass_single_mode": pass_single_mode,
            "pass_budgets_flag": pass_budgets_flag,
            "pass_budgets_value": pass_budgets_value,
            "pass_thinking_on_budget": pass_thinking_on_budget,
            "pass_reasoning_effort": pass_reasoning_effort,
            "pass_chat_template_kwargs": pass_chat_template_kwargs,
        }

    # Branch 1: Explicit --thinking-modes override.
    if has_tm:
        plan = resolve_multimode_plan(
            model=model,
            thinking_modes=thinking_modes,
            chat_template_kwargs=parsed_ct,
            max_new_tokens_by_effort=max_new_tokens_by_effort,
            thinking_on_max_new_tokens=thinking_on_budget,
            manifest=manifest,
            config=local_cfg,
        )
        assert plan is not None
        modes_list = list(plan["mode_names"])
        budgets, pass_b_flag, pass_b_val, pass_ton_val = _merge_manifest_multimode_budgets(
            kind=MODE_KIND_THINKING_MODES,
            modes_list=modes_list,
            plan=plan,
            manifest=manifest,
            explicit_by_effort=max_new_tokens_by_effort,
            explicit_thinking_on=thinking_on_budget,
        )
        res = _build_detection_result(
            detected_type=auto["detected_type"],
            mode_kind=MODE_KIND_THINKING_MODES,
            family=None,
            toggle_key=auto.get("toggle_key") or "enable_thinking",
            modes=modes_list,
            budgets=budgets,
            source="cli",
            reason=f"explicit --thinking-modes {','.join(modes_list)} (detected_type={auto['detected_type']})",
        )
        return _pack(
            res,
            is_auto=False,
            override_source="cli:--thinking-modes",
            pass_budgets_flag=pass_b_flag,
            pass_budgets_value=pass_b_val,
            pass_thinking_on_budget=pass_ton_val,
        )

    # Branch 2: Explicit --reasoning-efforts override.
    if has_re:
        fam = auto.get("family") or _detect_effort_family(model, config=local_cfg)[0]
        if fam is not None or local_cfg is not None:
            plan = resolve_multimode_plan(
                model=model,
                reasoning_efforts=reasoning_efforts,
                chat_template_kwargs=parsed_ct,
                max_new_tokens_by_effort=max_new_tokens_by_effort,
                manifest=manifest,
                config=local_cfg,
                family=fam,
            )
            assert plan is not None
            modes_list = list(plan["mode_names"])
            budgets, pass_b_flag, pass_b_val, _ = _merge_manifest_multimode_budgets(
                kind=MODE_KIND_REASONING_EFFORTS,
                modes_list=modes_list,
                plan=plan,
                manifest=manifest,
                explicit_by_effort=max_new_tokens_by_effort,
                explicit_thinking_on=None,
            )
            res = _build_detection_result(
                detected_type=auto["detected_type"],
                mode_kind=MODE_KIND_REASONING_EFFORTS,
                family=plan.get("family"),
                modes=modes_list,
                budgets=budgets,
                source="cli",
                reason=(
                    f"explicit --reasoning-efforts {','.join(modes_list)} "
                    f"(family={plan.get('family')}, detected_type={auto['detected_type']})"
                ),
            )
        else:
            pass_b_flag = max_new_tokens_by_effort is not None
            pass_b_val = str(max_new_tokens_by_effort or "")
            # Uncached remote model whose name does not carry a known family token yet:
            # validate effort token syntax and budget syntax pre-flight, and let extract/edit/eval
            # enforce family compatibility once config.json is loaded.
            tokens = [t.strip().lower() for t in str(reasoning_efforts).split(",") if t.strip()]
            if not tokens:
                raise ValueError("--reasoning-efforts requires at least one effort level (issue #621)")
            bad_tokens = [t for t in tokens if t not in _ALL_KNOWN_EFFORT_TOKENS]
            if bad_tokens:
                raise ValueError(
                    f"--reasoning-efforts contains unknown effort token(s): {', '.join(bad_tokens)} "
                    f"(expected one of: {', '.join(sorted(_ALL_KNOWN_EFFORT_TOKENS))})"
                )
            dedup_tokens = list(dict.fromkeys(tokens))
            explicit_budgets = parse_effort_budgets(max_new_tokens_by_effort) if max_new_tokens_by_effort is not None else {}
            budgets = {}
            for tok in dedup_tokens:
                if tok in explicit_budgets:
                    budgets[tok] = int(explicit_budgets[tok])
                else:
                    default_b = default_budget_for_effort(tok)
                    if default_b is not None:
                        budgets[tok] = int(default_b)
            res = _build_detection_result(
                detected_type=auto["detected_type"],
                mode_kind=MODE_KIND_REASONING_EFFORTS,
                family=None,
                modes=dedup_tokens,
                budgets=budgets,
                source="cli",
                reason=f"explicit --reasoning-efforts {','.join(dedup_tokens)} (family pending config load)",
            )
        return _pack(
            res,
            is_auto=False,
            override_source="cli:--reasoning-efforts",
            pass_budgets_flag=pass_b_flag,
            pass_budgets_value=pass_b_val,
        )

    # Branch 3: Explicit single-mode override (--single-mode, --reasoning-effort, or --chat-template-kwargs).
    if single_mode or has_single_re or has_ct:
        if thinking_on_budget is not None:
            raise ValueError(
                "--thinking-on-max-new-tokens requires --thinking-modes containing 'on' (issues #916, #1450, #1454)"
            )
        single_budgets: dict[str, int] = {}
        single_modes: list[str] = []
        fam = auto.get("family") or _detect_effort_family(model, config=local_cfg)[0]
        if has_single_re:
            if fam is not None or local_cfg is not None:
                spec = resolve_reasoning_effort(reasoning_effort, model, config=local_cfg, family=fam)
                assert spec is not None
                if parsed_ct is not None:
                    merge_effort_into_chat_template_kwargs(parsed_ct, spec)
                lvl = spec["level"]
                eff_budgets = (
                    parse_effort_budgets(max_new_tokens_by_effort, allowed_levels=[lvl], family=spec["family"])
                    if max_new_tokens_by_effort is not None
                    else {}
                )
                b_val = eff_budgets.get(lvl) or default_budget_for_effort(lvl)
                if b_val is not None:
                    single_modes = [lvl]
                    single_budgets = {lvl: int(b_val)}
            elif max_new_tokens_by_effort is not None:
                eff_budgets = parse_effort_budgets(max_new_tokens_by_effort)
                lvl_norm = str(reasoning_effort).strip().lower()
                if lvl_norm in eff_budgets:
                    single_modes = [lvl_norm]
                    single_budgets = {lvl_norm: int(eff_budgets[lvl_norm])}
        elif max_new_tokens_by_effort is not None:
            rec_eff = manifest.get("reasoning_effort") if isinstance(manifest, Mapping) and not single_mode else None
            if rec_eff is None:
                raise ValueError(
                    "--max-new-tokens-by-effort requires --thinking-modes, --reasoning-efforts, or "
                    "--reasoning-effort (issues #621, #1450, #1454)"
                )
            parse_effort_budgets(max_new_tokens_by_effort)

        if single_mode:
            override_src = "cli:--single-mode"
        elif has_single_re:
            override_src = "cli:--reasoning-effort"
        else:
            override_src = "cli:--chat-template-kwargs"

        # If resuming a manifest with recorded multi_mode using non-mode --chat-template-kwargs (e.g.
        # {"preserve_thinking": true}):
        # - When manifest.edit recorded single_mode_override (via --reasoning-effort or mode-controlling kwargs),
        #   restore that effort / merge those mode-control keys with the caller's non-mode kwargs so edit/eval
        #   do not silently lose the recorded single-mode override condition (Claude R3 #3).
        # - Otherwise pass --single-mode so edit/eval do not silently inherit manifest.multi_mode (Codex R1 P2).
        manifest_has_mm = isinstance(manifest, Mapping) and manifest.get("multi_mode") is not None
        non_mode_ct_only = (
            has_ct
            and not single_mode
            and not has_single_re
            and not has_mode_control_chat_template_kwargs(parsed_ct)
        )
        restored_eff = ""
        restored_ct = ""
        need_single_mode_flag = bool(single_mode)
        if non_mode_ct_only and isinstance(manifest, Mapping):
            edit_block = manifest.get("edit") if isinstance(manifest.get("edit"), Mapping) else {}
            if edit_block.get("multi_mode_override") == "single_mode_override":
                rec_eff_lvl, rec_ct_json = _recorded_edit_single_mode_override_args(manifest)
                if rec_eff_lvl:
                    restored_eff = rec_eff_lvl
                    if rec_ct_json:
                        rec_ct_map = parse_chat_template_kwargs(rec_ct_json) or {}
                        merged_ct = {**rec_ct_map, **(parsed_ct or {})}
                        restored_ct = format_chat_template_kwargs(merged_ct) or ""
                elif rec_ct_json:
                    rec_ct_map = parse_chat_template_kwargs(rec_ct_json) or {}
                    merged_ct = {**rec_ct_map, **(parsed_ct or {})}
                    restored_ct = format_chat_template_kwargs(merged_ct) or ""
                elif manifest_has_mm:
                    need_single_mode_flag = True
            elif manifest_has_mm:
                need_single_mode_flag = True

        res = _build_detection_result(
            detected_type=auto["detected_type"],
            mode_kind=MODE_KIND_SINGLE,
            family=fam,
            modes=single_modes,
            budgets=single_budgets,
            source="cli",
            reason=f"overridden to single mode by {override_src} (detected_type={auto['detected_type']})",
        )
        # In single-mode, modes list stays empty while budgets_spec displays any single effort budget.
        res["modes"] = []
        return _pack(
            res,
            is_auto=False,
            override_source=override_src,
            pass_single_mode=need_single_mode_flag,
            pass_budgets_flag=(max_new_tokens_by_effort is not None),
            pass_budgets_value=str(max_new_tokens_by_effort or ""),
            pass_reasoning_effort=restored_eff,
            pass_chat_template_kwargs=restored_ct,
        )

    # Branch 4: Auto-detected multi-mode.
    if auto["mode_kind"] in (MODE_KIND_THINKING_MODES, MODE_KIND_REASONING_EFFORTS):
        if max_new_tokens_by_effort is not None or thinking_on_budget is not None:
            plan = resolve_multimode_plan(
                model=model,
                thinking_modes=auto["modes"] if auto["mode_kind"] == MODE_KIND_THINKING_MODES else None,
                reasoning_efforts=auto["modes"] if auto["mode_kind"] == MODE_KIND_REASONING_EFFORTS else None,
                max_new_tokens_by_effort=max_new_tokens_by_effort,
                thinking_on_max_new_tokens=thinking_on_budget,
                manifest=manifest,
                config=local_cfg,
                family=auto.get("family"),
            )
            assert plan is not None
            budgets, pass_b_flag, pass_b_val, pass_ton_val = _merge_manifest_multimode_budgets(
                kind=auto["mode_kind"],
                modes_list=auto["modes"],
                plan=plan,
                manifest=manifest,
                explicit_by_effort=max_new_tokens_by_effort,
                explicit_thinking_on=thinking_on_budget,
            )
            updated = dict(auto)
            updated["budgets"] = budgets
            updated["budgets_spec"] = _format_budgets_spec(auto["modes"], budgets)
            return _pack(
                updated,
                is_auto=True,
                override_source=None,
                pass_budgets_flag=pass_b_flag,
                pass_budgets_value=pass_b_val,
                pass_thinking_on_budget=pass_ton_val,
            )

        # Preserve custom budgets recorded in manifest.multi_mode across resumed steps.
        pass_manifest_budgets = bool(auto.get("budgets_are_custom"))
        return _pack(
            auto,
            is_auto=True,
            override_source=None,
            pass_budgets_flag=pass_manifest_budgets,
            pass_budgets_value=auto["budgets_spec"] if pass_manifest_budgets else "",
        )

    # Branch 5: Auto-detected single-mode (non-reasoning or single-mode manifest).
    manifest_needs_single_flag = bool(auto.get("manifest_requires_single_mode_flag"))
    manifest_override_eff = str(auto.get("manifest_override_reasoning_effort") or "")
    manifest_override_ct = str(auto.get("manifest_override_chat_template_kwargs") or "")
    if thinking_on_budget is not None:
        raise ValueError(
            "--thinking-on-max-new-tokens requires --thinking-modes containing 'on' (issues #916, #1450, #1454)"
        )
    if max_new_tokens_by_effort is not None:
        rec_eff = manifest.get("reasoning_effort") if isinstance(manifest, Mapping) else None
        if rec_eff is None and not manifest_override_eff:
            raise ValueError(
                "--max-new-tokens-by-effort requires --thinking-modes, --reasoning-efforts, or "
                "--reasoning-effort (issues #621, #1450, #1454)"
            )
        parse_effort_budgets(max_new_tokens_by_effort)
        return _pack(
            auto,
            is_auto=True,
            override_source=None,
            pass_single_mode=manifest_needs_single_flag,
            pass_budgets_flag=True,
            pass_budgets_value=str(max_new_tokens_by_effort),
            pass_reasoning_effort=manifest_override_eff,
            pass_chat_template_kwargs=manifest_override_ct,
        )

    return _pack(
        auto,
        is_auto=True,
        override_source=None,
        pass_single_mode=manifest_needs_single_flag,
        pass_reasoning_effort=manifest_override_eff,
        pass_chat_template_kwargs=manifest_override_ct,
    )


def _one_line(value: Any) -> str:
    return str(value).replace("\r", " ").replace("\n", " ")


def format_kv_lines(result: Mapping[str, Any]) -> str:
    """Render ``key=value`` lines (newlines normalized to spaces) for safe non-eval bash parsing."""
    pairs = (
        ("detected_type", result.get("detected_type", "")),
        ("mode_kind", result.get("mode_kind", "")),
        ("family", result.get("family") or ""),
        ("toggle_key", result.get("toggle_key") or ""),
        ("modes", ",".join(result.get("modes") or ())),
        ("budgets_spec", result.get("budgets_spec", "")),
        ("cli_flag", result.get("cli_flag", "")),
        ("cli_value", result.get("cli_value", "")),
        ("source", result.get("source", "")),
        ("reason", result.get("reason", "")),
        ("is_auto", "1" if result.get("is_auto", True) else "0"),
        ("override_source", result.get("override_source") or ""),
        ("pass_single_mode", "1" if result.get("pass_single_mode") else "0"),
        ("pass_budgets_flag", "1" if result.get("pass_budgets_flag") else "0"),
        ("pass_budgets_value", result.get("pass_budgets_value", "")),
        ("pass_thinking_on_budget", result.get("pass_thinking_on_budget", "")),
        ("pass_reasoning_effort", result.get("pass_reasoning_effort", "")),
        ("pass_chat_template_kwargs", result.get("pass_chat_template_kwargs", "")),
    )
    return "\n".join(f"{k}={_one_line(v)}" for k, v in pairs)


def format_shell_exports(result: Mapping[str, Any]) -> str:
    """Render shell-eval-safe ``MULTIMODE_<KEY>=<quoted>`` assignments."""
    pairs = (
        ("DETECTED_TYPE", result.get("detected_type", "")),
        ("MODE_KIND", result.get("mode_kind", "")),
        ("FAMILY", result.get("family") or ""),
        ("TOGGLE_KEY", result.get("toggle_key") or ""),
        ("MODES", ",".join(result.get("modes") or ())),
        ("BUDGETS_SPEC", result.get("budgets_spec", "")),
        ("CLI_FLAG", result.get("cli_flag", "")),
        ("CLI_VALUE", result.get("cli_value", "")),
        ("SOURCE", result.get("source", "")),
        ("REASON", result.get("reason", "")),
    )
    return "\n".join(f"MULTIMODE_{k}={shlex.quote(str(v))}" for k, v in pairs)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ablator.multimode_detect",
        description="Lightweight reasoning model-type auto-detection and multi-mode plan resolution (issue #1454).",
    )
    p.add_argument("--model", required=True, help="Model identifier or local model directory")
    p.add_argument("--run-dir", default=None, help="Optional run directory containing manifest.yaml")
    p.add_argument("--revision", default=None, help="Optional Hugging Face model revision")
    p.add_argument(
        "--format",
        choices=("json", "shell", "kv"),
        default="json",
        help="Output format: json (default), shell (shlex-quoted assignments), or kv (safe key=value lines)",
    )
    p.add_argument("--thinking-modes", default=None, help="Explicit --thinking-modes override")
    p.add_argument("--reasoning-efforts", default=None, help="Explicit --reasoning-efforts override")
    p.add_argument("--reasoning-effort", default=None, help="Explicit single-mode --reasoning-effort override")
    p.add_argument("--chat-template-kwargs", default=None, help="Explicit --chat-template-kwargs JSON")
    p.add_argument("--max-new-tokens-by-effort", default=None, help="Explicit --max-new-tokens-by-effort spec")
    p.add_argument("--thinking-on-max-new-tokens", default=None, help="Explicit --thinking-on-max-new-tokens budget")
    p.add_argument("--single-mode", action="store_true", help="Explicit --single-mode opt-out")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        result = resolve_run_multimode(
            model=args.model,
            run_dir=args.run_dir,
            revision=args.revision,
            thinking_modes=args.thinking_modes,
            reasoning_efforts=args.reasoning_efforts,
            reasoning_effort=args.reasoning_effort,
            chat_template_kwargs=args.chat_template_kwargs,
            max_new_tokens_by_effort=args.max_new_tokens_by_effort,
            thinking_on_max_new_tokens=args.thinking_on_max_new_tokens,
            single_mode=bool(args.single_mode),
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(json.dumps(result, ensure_ascii=False))
    elif args.format == "shell":
        print(format_shell_exports(result))
    else:
        print(format_kv_lines(result))
    return 0


if __name__ == "__main__":  # run.sh: python -m ablator.multimode_detect
    raise SystemExit(main())
