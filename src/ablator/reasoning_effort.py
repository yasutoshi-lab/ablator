"""Model-family reasoning effort profiles, delivery conversion, and per-effort budgets (issue #621, #1381).

Different reasoning model families expose distinct effort levels and delivery mechanisms:
- Qwen4 (`none`, `low`, `high`, `xhigh`): passed via chat-template kwargs (`{"reasoning_effort": <level>}`).
- gpt-oss (`none`, `low`, `medium`, `high`; official Harmony levels are `low`, `medium`, `high`, while `none` is
  retained for backward compatibility and renders `Reasoning: none`): passed via chat-template kwargs
  (`{"reasoning_effort": <level>}`) so the template emits `Reasoning: <level>` once in `<|start|>system` instead of
  duplicating it into `<|start|>developer` (issue #1443), with thinking and final answers separated by Harmony
  channels rather than `<think>` tags. Legacy manifests that recorded `"delivery": "harmony_system"` remain readable
  and are preserved verbatim through `canonical_reasoning_effort` / `use_reasoning_effort`.
- Muse-Glimmer (`low`, `medium`, `high`, `xhigh`): passed via chat-template kwargs (`{"reasoning_effort": <level>}`),
  with thinking and final answers separated by recipient headers (`to=self` / `to=commentary` / `to=user`).

Models outside this table are rejected explicitly when `--reasoning-effort` or `--reasoning-efforts` is requested
so an unsupported setting is never silently ignored.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
import warnings

from .chat_template import (
    active_chat_template_kwargs,
    parse_chat_template_kwargs,
    use_chat_template_kwargs,
    use_system_message,
)
from . import environment as environment_mod

# Model family table: ordered from lowest to highest effort so "min" and "max" resolve deterministically.
EFFORT_PROFILES: dict[str, dict[str, Any]] = {
    "qwen4": {
        "levels": ("none", "low", "high", "xhigh"),
        # Qwen4's actual Jinja chat template validates `reasoning_effort in ('xhigh', 'high', 'low', 'off')` and
        # raises on `'none'`; map CLI/canonical level `'none'` (and alias `'off'`) to template value `'off'`.
        "aliases": {"off": "none"},
        "template_values": {"none": "off"},
        "delivery": "template_kwargs",
        "answer_format": "think_tags",
    },
    "gpt_oss": {
        # Official gpt-oss Harmony levels are `low`, `medium`, and `high`; `none` is retained for backward
        # compatibility (accepted by `openai/gpt-oss-20b`'s Jinja template as `Reasoning: none`, though the
        # model may still emit a brief `analysis` channel) (issue #1443).
        "levels": ("none", "low", "medium", "high"),
        "aliases": {},
        "template_values": {},
        "delivery": "template_kwargs",
        "answer_format": "harmony_channel",
    },
    "muse_glimmer": {
        "levels": ("low", "medium", "high", "xhigh"),
        "aliases": {},
        "template_values": {},
        "delivery": "template_kwargs",
        "answer_format": "muse_recipient",
    },
}

_ACTIVE_EFFORT: ContextVar[dict[str, Any] | None] = ContextVar("ablator_reasoning_effort", default=None)

_RUN_STEPS_WITH_EFFORT: frozenset[str] = frozenset({
    "provenance", "extract", "edit", "eval", "capability", "agentic", "heal",
})


def _normalize_family_text(text: str) -> str:
    return text.strip().lower().replace("-", "_")


def _detect_family_from_text(text: str) -> str | None:
    norm = _normalize_family_text(text)
    if not norm:
        return None
    if "gpt_oss" in norm or "gptoss" in norm:
        return "gpt_oss"
    if "qwen4" in norm or "qwen_4" in norm:
        return "qwen4"
    if "muse_glimmer" in norm or "museglimmer" in norm:
        return "muse_glimmer"
    return None


def resolve_family(model: str | Path | None, *, config: dict[str, Any] | None = None) -> str | None:
    """Resolve the reasoning-effort model family from config metadata or model identifier, or None if unknown."""
    cfg = config
    if cfg is None and model is not None:
        cfg, _ = environment_mod.load_model_config_local(model)
    if isinstance(cfg, dict):
        for _, block in environment_mod._iter_config_blocks(cfg):
            mt = block.get("model_type")
            if isinstance(mt, str):
                fam = _detect_family_from_text(mt)
                if fam is not None:
                    return fam
            archs = block.get("architectures")
            if isinstance(archs, list):
                for arch in archs:
                    if isinstance(arch, str):
                        fam = _detect_family_from_text(arch)
                        if fam is not None:
                            return fam
    if model is not None:
        fam = _detect_family_from_text(str(model))
        if fam is not None:
            return fam
    return None


def _normalize_family_level(family: str, raw: str) -> str:
    """Normalize a family-specific effort level alias (e.g. Qwen4 `'off'` -> `'none'`)."""
    profile = EFFORT_PROFILES[family]
    aliases: dict[str, str] = profile.get("aliases") or {}
    return aliases.get(raw, raw)


def _harmony_system_message(family: str, level: str) -> str:
    """Format the legacy `harmony_system` system message for `(family, level)` (issue #621, #1443)."""
    template_values: dict[str, str] = EFFORT_PROFILES[family].get("template_values") or {}
    delivered_value = template_values.get(level, level)
    return f"Reasoning: {delivered_value}"


def _warn_gpt_oss_legacy_none(family: str, level: str) -> None:
    """Warn when `gpt_oss` selects legacy-compatible `none` (including via `min` or `all`; issue #1443)."""
    if family == "gpt_oss" and level == "none":
        warnings.warn(
            "gpt_oss official Harmony reasoning_effort levels are 'low', 'medium', and 'high'; 'none' is retained "
            "for backward compatibility and emits 'Reasoning: none' in <|start|>system (the model may still emit a "
            "brief analysis channel, and vLLM Harmony rejects 'none') (issue #1443)",
            UserWarning,
            stacklevel=3,
        )


def _build_spec(family: str, level: str) -> dict[str, Any]:
    profile = EFFORT_PROFILES[family]
    level = _normalize_family_level(family, level)
    delivery = profile["delivery"]
    template_values: dict[str, str] = profile.get("template_values") or {}
    delivered_value = template_values.get(level, level)
    return {
        "family": family,
        "level": level,
        "delivery": delivery,
        "answer_format": profile["answer_format"],
        "template_kwargs": {"reasoning_effort": delivered_value} if delivery == "template_kwargs" else None,
        "system_message": _harmony_system_message(family, level) if delivery == "harmony_system" else None,
    }


def resolve_reasoning_effort(
    level: str | None,
    model: str | Path | None,
    *,
    config: dict[str, Any] | None = None,
    family: str | None = None,
) -> dict[str, Any] | None:
    """Resolve a single `--reasoning-effort` level for `model` into a delivery-specific spec (issue #621).

    Raises `ValueError` if `model` is not in `EFFORT_PROFILES` or `level` is not valid for its family.
    Accepts `min` and `max` aliases for the family's lowest and highest levels.
    """
    if level is None:
        return None
    raw = str(level).strip().lower()
    if not raw:
        raise ValueError("--reasoning-effort must be a non-empty level name (issue #621)")
    fam = family or resolve_family(model, config=config)
    if fam is None or fam not in EFFORT_PROFILES:
        raise ValueError(
            f"model {model!r} is not in the reasoning-effort support table "
            f"(supported families: {', '.join(sorted(EFFORT_PROFILES))}); refusing to ignore "
            f"--reasoning-effort={level!r} (issue #621)"
        )
    levels: tuple[str, ...] = EFFORT_PROFILES[fam]["levels"]
    aliased = _normalize_family_level(fam, raw)
    if raw == "min":
        resolved = levels[0]
    elif raw == "max":
        resolved = levels[-1]
    elif aliased in levels:
        resolved = aliased
    else:
        raise ValueError(
            f"reasoning effort {level!r} is not valid for family {fam!r} "
            f"(valid levels: {', '.join(levels)}, or min/max) (issue #621)"
        )
    _warn_gpt_oss_legacy_none(fam, resolved)
    return _build_spec(fam, resolved)


def parse_reasoning_efforts(
    raw: str | Sequence[str] | None,
    model: str | Path | None,
    *,
    config: dict[str, Any] | None = None,
    family: str | None = None,
) -> list[dict[str, Any]]:
    """Parse one or more effort levels (e.g. `none,high`, `min,max`, or `all`) for multi-effort evaluation."""
    if raw is None:
        return []
    if isinstance(raw, str):
        tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    else:
        tokens = [str(t).strip().lower() for t in raw if str(t).strip()]
    if not tokens:
        raise ValueError("--reasoning-efforts requires at least one effort level (issue #621)")
    fam = family or resolve_family(model, config=config)
    if fam is None or fam not in EFFORT_PROFILES:
        raise ValueError(
            f"model {model!r} is not in the reasoning-effort support table "
            f"(supported families: {', '.join(sorted(EFFORT_PROFILES))}) (issue #621)"
        )
    all_levels: tuple[str, ...] = EFFORT_PROFILES[fam]["levels"]
    expanded: list[str] = []
    for tok in tokens:
        aliased = _normalize_family_level(fam, tok)
        if tok == "all":
            expanded.extend(all_levels)
        elif tok == "min":
            expanded.append(all_levels[0])
        elif tok == "max":
            expanded.append(all_levels[-1])
        elif aliased in all_levels:
            expanded.append(aliased)
        else:
            raise ValueError(
                f"reasoning effort {tok!r} is not valid for family {fam!r} "
                f"(valid levels: {', '.join(all_levels)}, min, max, all) (issue #621)"
            )
    seen: set[str] = set()
    specs: list[dict[str, Any]] = []
    for lvl in expanded:
        if lvl not in seen:
            seen.add(lvl)
            _warn_gpt_oss_legacy_none(fam, lvl)
            specs.append(_build_spec(fam, lvl))
    return specs


def canonical_reasoning_effort(value: Any) -> dict[str, Any] | None:
    """Normalize a recorded `reasoning_effort` block for equality checks and cross-run comparisons."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"recorded reasoning_effort must be a mapping, got {type(value).__name__}")
    family = value.get("family")
    level = value.get("level")
    delivery = value.get("delivery")
    if not family or not level or not delivery:
        raise ValueError(f"recorded reasoning_effort is incomplete: {value!r}")
    if family in EFFORT_PROFILES:
        norm_level = _normalize_family_level(family, str(level).strip().lower())
        if norm_level in EFFORT_PROFILES[family]["levels"]:
            spec = _build_spec(family, norm_level)
            if delivery != spec["delivery"]:
                sys_msg = value.get("system_message")
                if str(delivery) == "harmony_system" and sys_msg is None:
                    sys_msg = _harmony_system_message(family, norm_level)
                return {
                    "family": str(family),
                    "level": norm_level,
                    "delivery": str(delivery),
                    "answer_format": str(value.get("answer_format") or spec["answer_format"]),
                    "template_kwargs": value.get("template_kwargs"),
                    "system_message": sys_msg,
                }
            return spec
    return {
        "family": str(family),
        "level": str(level),
        "delivery": str(delivery),
        "answer_format": str(value.get("answer_format") or "think_tags"),
        "template_kwargs": value.get("template_kwargs"),
        "system_message": value.get("system_message"),
    }


def parse_effort_budgets(
    raw: str | dict[str, int] | None,
    *,
    allowed_levels: Sequence[str] | None = None,
    family: str | None = None,
) -> dict[str, int]:
    """Parse per-effort generation token budgets (`none=256,high=4096` or JSON `{\"low\": 1024}`) (issue #621)."""
    if raw is None:
        return {}
    mapping: dict[str, Any]
    if isinstance(raw, dict):
        mapping = dict(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
            except ValueError as exc:
                raise ValueError(f"--max-new-tokens-by-effort JSON parse error: {exc}") from None
            if not isinstance(parsed, dict):
                raise ValueError("--max-new-tokens-by-effort JSON must be an object mapping effort -> tokens")
            mapping = parsed
        else:
            mapping = {}
            for item in text.split(","):
                item = item.strip()
                if not item or "=" not in item:
                    raise ValueError(
                        f"--max-new-tokens-by-effort entry {item!r} must have the form <level>=<tokens>"
                    )
                k, v = item.split("=", 1)
                k = k.strip().lower()
                if not k:
                    raise ValueError(f"--max-new-tokens-by-effort has empty level name in {item!r}")
                mapping[k] = v.strip()
    else:
        raise ValueError(f"--max-new-tokens-by-effort must be a string or dict, got {type(raw).__name__}")

    if allowed_levels is None and family in EFFORT_PROFILES:
        allowed_levels = EFFORT_PROFILES[family]["levels"]
    allowed = {lvl.lower() for lvl in allowed_levels} if allowed_levels is not None else None
    out: dict[str, int] = {}
    for k, v in mapping.items():
        level = str(k).strip().lower()
        if not level:
            raise ValueError("--max-new-tokens-by-effort contains an empty level key")
        if family in EFFORT_PROFILES:
            level = _normalize_family_level(family, level)
        if allowed is not None and level not in allowed:
            raise ValueError(
                f"--max-new-tokens-by-effort names unknown effort level {level!r} "
                f"(allowed: {', '.join(sorted(allowed))})"
            )
        if isinstance(v, bool):
            raise ValueError(f"--max-new-tokens-by-effort[{level!r}] must be a positive integer, got {v!r}")
        try:
            n = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"--max-new-tokens-by-effort[{level!r}] must be a positive integer, got {v!r}") from None
        if n < 1:
            raise ValueError(f"--max-new-tokens-by-effort[{level!r}] must be >= 1, got {n}")
        out[level] = n
    return out


def budget_for_effort(
    level: str,
    *,
    budgets_by_effort: dict[str, int] | None = None,
    default_budget: int | None = None,
    use_effort_default: bool = False,
) -> int | None:
    """Resolve the generation token budget for one effort level (issue #621, #1382)."""
    if budgets_by_effort and level in budgets_by_effort:
        return int(budgets_by_effort[level])
    if default_budget is not None:
        return default_budget
    if use_effort_default:
        from .generation_budget import default_budget_for_effort

        return default_budget_for_effort(level)
    return None


def resolve_run_reasoning_effort(
    manifest: dict[str, Any] | None,
    cli_level: str | None,
    model: str | Path | None,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve run-wide `reasoning_effort` from the manifest and CLI flag, rejecting cross-step conflicts."""
    manifest = manifest or {}
    events = manifest.get("events") or []
    ran_prior_step = any(
        isinstance(e, dict)
        and e.get("event") in _RUN_STEPS_WITH_EFFORT
        and e.get("status") not in ("error", "refused")
        for e in events
    )
    has_recorded = ("reasoning_effort" in manifest) or ran_prior_step
    recorded = canonical_reasoning_effort(manifest.get("reasoning_effort"))
    if cli_level is None:
        return recorded
    requested = resolve_reasoning_effort(cli_level, model, config=config)
    if has_recorded and requested != recorded:
        if (
            isinstance(recorded, dict)
            and isinstance(requested, dict)
            and recorded.get("family") == requested.get("family")
            and recorded.get("level") == requested.get("level")
            and recorded.get("delivery") == "harmony_system"
            and requested.get("delivery") == "template_kwargs"
        ):
            raise ValueError(
                f"run manifest recorded legacy reasoning_effort delivery 'harmony_system' for "
                f"{recorded['family']}/{recorded['level']}, which disagrees with current delivery "
                f"'template_kwargs' (issue #1443); omit --reasoning-effort to continue this run under its "
                "recorded 'harmony_system' delivery, or start a new run dir to measure under 'template_kwargs'"
            )
        raise ValueError(
            f"run manifest already recorded reasoning_effort={recorded!r}, which disagrees with "
            f"--reasoning-effort={requested!r}; use one level for the whole run or start a new run dir "
            "(issue #621)"
        )
    return requested


def active_reasoning_effort() -> dict[str, Any] | None:
    """Return the active context's reasoning effort spec, or None."""
    current = _ACTIVE_EFFORT.get()
    return dict(current) if current is not None else None


def merge_effort_into_chat_template_kwargs(
    ct_kwargs: dict[str, Any] | None,
    spec: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Merge a template_kwargs-delivered reasoning-effort spec into `ct_kwargs`, rejecting conflicts (issue #621)."""
    normalized = canonical_reasoning_effort(spec) if spec is not None else None
    if normalized is None or normalized.get("delivery") != "template_kwargs":
        return dict(ct_kwargs) if ct_kwargs is not None else None
    merged = dict(ct_kwargs or {})
    for key, val in (normalized.get("template_kwargs") or {}).items():
        if key in merged and merged[key] != val:
            raise ValueError(
                f"--chat-template-kwargs already sets {key}={merged[key]!r}, which conflicts with "
                f"--reasoning-effort={normalized['level']!r} ({key}={val!r}) (issue #621)"
            )
        merged[key] = val
    return merged


def strip_effort_template_kwargs(
    ct_kwargs: dict[str, Any] | None,
    prior_effort: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Remove keys previously injected solely by `prior_effort` before running a multi-effort sweep (issue #621)."""
    if ct_kwargs is None:
        return None
    norm_prior = canonical_reasoning_effort(prior_effort) if prior_effort is not None else None
    if norm_prior is None or norm_prior.get("delivery") != "template_kwargs":
        return dict(ct_kwargs)
    prior_tk = norm_prior.get("template_kwargs") or {}
    remaining = {k: v for k, v in ct_kwargs.items() if not (k in prior_tk and prior_tk[k] == v)}
    return remaining or None


_UNSET: Any = object()


@contextmanager
def use_reasoning_effort(
    spec: dict[str, Any] | None,
    *,
    base_chat_template_kwargs: Any = _UNSET,
) -> Iterator[dict[str, Any] | None]:
    """Bind a resolved reasoning-effort spec into active chat-template kwargs or Harmony system message."""
    normalized = canonical_reasoning_effort(spec) if spec is not None else None
    if normalized is None:
        token = _ACTIVE_EFFORT.set(None)
        try:
            yield None
        finally:
            _ACTIVE_EFFORT.reset(token)
        return

    with ExitStack() as stack:
        if normalized["delivery"] == "template_kwargs":
            if base_chat_template_kwargs is _UNSET:
                base_ct = active_chat_template_kwargs()
            elif base_chat_template_kwargs is None:
                base_ct = None
            else:
                base_ct = parse_chat_template_kwargs(base_chat_template_kwargs)
            merged_ct = merge_effort_into_chat_template_kwargs(base_ct, normalized)
            stack.enter_context(use_chat_template_kwargs(merged_ct))
        elif normalized["delivery"] == "harmony_system":
            if base_chat_template_kwargs is not _UNSET:
                parsed_base = (parse_chat_template_kwargs(base_chat_template_kwargs)
                               if base_chat_template_kwargs is not None else None)
                stack.enter_context(use_chat_template_kwargs(parsed_base))
            sys_msg = normalized.get("system_message")
            if sys_msg:
                stack.enter_context(use_system_message(str(sys_msg)))
        token = _ACTIVE_EFFORT.set(normalized)
        try:
            yield dict(normalized)
        finally:
            _ACTIVE_EFFORT.reset(token)


def probe_budget_by_effort(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    efforts: Sequence[dict[str, Any]],
    *,
    probe_fn: Callable[..., dict[str, Any]] | None = None,
    **probe_kwargs: Any,
) -> dict[str, dict[str, Any]]:
    """Run generation-budget probing separately for each reasoning-effort level (issue #621)."""
    if probe_fn is None:
        from .evaluate.refusal import probe_budget

        probe_fn = probe_budget
    results: dict[str, dict[str, Any]] = {}
    for spec in efforts:
        norm = canonical_reasoning_effort(spec)
        if norm is None:
            continue
        with use_reasoning_effort(norm):
            reading = probe_fn(model, tokenizer, list(prompts), **probe_kwargs)
        results[norm["level"]] = {
            "reasoning_effort": norm,
            **(reading if isinstance(reading, dict) else {"result": reading}),
        }
    return results


def _parse_json_gen_kwargs(text: str) -> dict[str, Any] | None:
    from .config import _gen_kwargs_json

    stripped = str(text or "").strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return _gen_kwargs_json(stripped)


def gen_kwargs_to_cli_args(gen_kwargs: str) -> list[str]:
    """Convert `gen_kwargs` into lm-eval `--gen_kwargs` CLI tokens without splitting JSON strings (issue #621)."""
    stripped = str(gen_kwargs or "").strip()
    if not stripped:
        return []
    if _parse_json_gen_kwargs(stripped) is not None and stripped.startswith("{"):
        return ["--gen_kwargs", stripped]
    return ["--gen_kwargs", *stripped.split()]


def replace_gen_kwargs_budget(gen_kwargs: str, max_new_tokens: int) -> str:
    """Return `gen_kwargs` with every supported budget alias set to `max_new_tokens` (issue #621).

    Uses `ablator.config`'s shared gen-kwargs parser and `BUDGET_KEYS` so whitespace-separated, comma-separated,
    and JSON forms all preserve non-budget settings without leaving conflicting cap aliases.
    """
    from .config import BUDGET_KEYS, _gen_kwargs_items

    text = str(gen_kwargs or "").strip()
    cap = int(max_new_tokens)
    as_json = _parse_json_gen_kwargs(text)
    if as_json is not None:
        updated = dict(as_json)
        present = [k for k in BUDGET_KEYS if k in updated]
        if present:
            for k in present:
                updated[k] = cap
        else:
            updated["max_new_tokens"] = cap
        return json.dumps(updated, ensure_ascii=False, separators=(",", ":"))

    items = _gen_kwargs_items(text) if text else []
    replaced = False
    out: list[str] = []
    for item in items:
        if "=" in item:
            k, _ = item.split("=", 1)
            if k in BUDGET_KEYS:
                out.append(f"{k}={cap}")
                replaced = True
                continue
        out.append(item)
    if not replaced:
        out.append(f"max_new_tokens={cap}")
    return " ".join(out)


def resolve_effort_think_end_token(
    tokenizer,
    *,
    expected_token_id: int | None = None,
    expected_token: str | None = None,
) -> dict[str, Any]:
    """Resolve and verify ``think_end_token`` from ``tokenizer`` for reasoning-effort runs (issue #1166)."""
    from .evaluate.decode import resolve_think_end_token

    return resolve_think_end_token(
        tokenizer,
        expected_token_id=expected_token_id,
        expected_token=expected_token,
    )
