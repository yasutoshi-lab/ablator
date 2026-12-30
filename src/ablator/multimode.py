"""Shared multi-mode specification for reasoning models across extract/edit/eval/report (issues #1449, #1450).

Supports two mutually exclusive multi-mode families on a single model weight set:
1. ``thinking_modes`` (e.g. ``off,on`` / ``both``): boolean thinking toggle delivered via chat-template kwargs
   (``enable_thinking`` or ``thinking``).
2. ``reasoning_efforts`` (e.g. ``low,high`` / ``min,max`` / ``all``): model-family multi-level reasoning effort
   profiles defined in :mod:`ablator.reasoning_effort` (Qwen4, gpt-oss, Muse-Glimmer).

Responsibilities:
- Strict mutual-exclusion validation between multi-mode flags and single-mode flags
  (``--reasoning-effort``, fixed thinking/effort keys in ``--chat-template-kwargs``).
- Per-mode generation token budget resolution honoring #1382 ``EFFORT_DEFAULT_BUDGETS`` automatically, with
  explicit overrides via ``--max-new-tokens-by-effort``, ``--thinking-on-max-new-tokens``, and global
  ``--max-new-tokens``.
- Canonical ``manifest["multi_mode"]`` serialization/deserialization so downstream steps (``edit``, ``eval``,
  ``report``, ``publish``) inherit the exact same resolved mode list and per-mode budgets.
- Context manager :func:`use_mode_context` that switches active chat-template kwargs and reasoning-effort context
  in-place on a single loaded model without reloading weights.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from typing import Any

from .chat_template import (
    accepted_chat_template_kwargs,
    canonical_chat_template_kwargs,
    parse_chat_template_kwargs,
    use_chat_template_kwargs,
    validate_chat_template_kwargs,
)
from .evaluate.thinking_modes import (
    VALID_THINKING_MODES,
    parse_thinking_modes,
    strip_thinking_toggle_kwargs,
)
from .generation_budget import EFFORT_DEFAULT_BUDGETS, default_budget_for_effort
from .reasoning_effort import (
    EFFORT_PROFILES,
    canonical_reasoning_effort,
    merge_effort_into_chat_template_kwargs,
    parse_effort_budgets,
    parse_reasoning_efforts,
    strip_effort_template_kwargs,
    use_reasoning_effort,
)

MULTIMODE_SCHEMA_VERSION = 1
MULTIMODE_OBJECTIVES = ("worst_plus_mean", "worst_case", "weighted_mean")

_MODE_CONTROL_KWARG_KEYS: frozenset[str] = frozenset({"enable_thinking", "thinking", "reasoning_effort"})
_EFFORT_COST_RANK: dict[str, int] = {
    "none": 0,
    "minimal": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
    "xhigh": 5,
}
_THINKING_BUDGET_ALIASES: dict[str, str] = {
    "off": "off",
    "false": "off",
    "none": "off",
    "on": "on",
    "true": "on",
}


def default_efforts_for_family(family: str) -> tuple[str, str]:
    """Return the recommended default (min, max) reasoning effort pair for a supported family (issues #1449, #1450).

    Uses official Harmony levels ``('low', 'high')`` for ``gpt_oss`` (avoiding legacy-only ``'none'``) and
    ``(levels[0], levels[-1])`` for families whose full table is officially supported.
    """
    if family not in EFFORT_PROFILES:
        raise ValueError(
            f"unsupported reasoning-effort family {family!r} "
            f"(supported: {', '.join(sorted(EFFORT_PROFILES))})"
        )
    if family == "gpt_oss":
        return ("low", "high")
    levels: tuple[str, ...] = EFFORT_PROFILES[family]["levels"]
    return (levels[0], levels[-1])


def parse_thinking_mode_budgets(
    raw: str | Mapping[str, Any] | None,
    *,
    allowed_modes: Sequence[str] | None = None,
) -> dict[str, int]:
    """Parse ``--max-new-tokens-by-effort`` entries when used with ``--thinking-modes`` (issue #1450).

    Accepts ``off=<N>,on=<N>`` (or JSON ``{"off": 4096, "on": 12288}``), normalizing aliases
    ``false``/``none`` -> ``off`` and ``true`` -> ``on``. Rejects keys outside ``allowed_modes`` when given.
    """
    if raw is None:
        return {}
    mapping: dict[str, Any]
    if isinstance(raw, Mapping):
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
                raise ValueError("--max-new-tokens-by-effort JSON must be an object mapping mode -> tokens")
            mapping = parsed
        else:
            mapping = {}
            for item in text.split(","):
                item = item.strip()
                if not item or "=" not in item:
                    raise ValueError(
                        f"--max-new-tokens-by-effort entry {item!r} must have the form <mode>=<tokens>"
                    )
                k, v = item.split("=", 1)
                k = k.strip().lower()
                if not k:
                    raise ValueError(f"--max-new-tokens-by-effort has empty mode name in {item!r}")
                mapping[k] = v.strip()
    else:
        raise ValueError(f"--max-new-tokens-by-effort must be a string or mapping, got {type(raw).__name__}")

    allowed_set = {m.lower() for m in allowed_modes} if allowed_modes is not None else None
    out: dict[str, int] = {}
    for k, v in mapping.items():
        raw_key = str(k).strip().lower()
        mode_key = _THINKING_BUDGET_ALIASES.get(raw_key)
        if mode_key is None:
            raise ValueError(
                f"--max-new-tokens-by-effort names unknown thinking mode {raw_key!r} "
                f"(allowed with --thinking-modes: off, on; aliases: false, true, none) (issue #1450)"
            )
        if allowed_set is not None and mode_key not in allowed_set:
            raise ValueError(
                f"--max-new-tokens-by-effort sets budget for thinking mode {mode_key!r}, which is not selected "
                f"by --thinking-modes ({', '.join(sorted(allowed_set))}) (issue #1450)"
            )
        if isinstance(v, bool):
            raise ValueError(
                f"--max-new-tokens-by-effort[{raw_key!r}] must be a positive integer, got {v!r}"
            )
        try:
            n = int(v)
        except (TypeError, ValueError):
            raise ValueError(
                f"--max-new-tokens-by-effort[{raw_key!r}] must be a positive integer, got {v!r}"
            ) from None
        if n < 1:
            raise ValueError(f"--max-new-tokens-by-effort[{raw_key!r}] must be >= 1, got {n}")
        if mode_key in out and out[mode_key] != n:
            raise ValueError(
                f"--max-new-tokens-by-effort specifies conflicting budgets for thinking mode {mode_key!r}: "
                f"{out[mode_key]} vs {n} (issue #1450)"
            )
        out[mode_key] = n
    return out


def _validate_positive_int_opt(value: Any, flag_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{flag_name} must be a positive integer, got {value!r}")
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{flag_name} must be a positive integer, got {value!r}") from None
    if n < 1:
        raise ValueError(f"{flag_name} must be >= 1, got {n}")
    return n


def detect_thinking_toggle_key(tokenizer: Any | None) -> str:
    """Detect the boolean thinking-toggle kwarg accepted by ``tokenizer`` (``enable_thinking`` or ``thinking``)."""
    if tokenizer is None:
        return "enable_thinking"
    try:
        accepted = accepted_chat_template_kwargs(tokenizer)
    except Exception:  # noqa: BLE001
        return "enable_thinking"

    if "enable_thinking" in accepted:
        return "enable_thinking"
    if "thinking" in accepted:
        return "thinking"
    return "enable_thinking"


def _strip_all_mode_control_kwargs(ct_kwargs: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(ct_kwargs, Mapping):
        return None
    stripped = {k: v for k, v in ct_kwargs.items() if k not in _MODE_CONTROL_KWARG_KEYS}
    return stripped or None


def resolve_multimode_plan(
    *,
    model: str | Path | None,
    thinking_modes: str | Sequence[str] | None = None,
    reasoning_efforts: str | Sequence[str] | None = None,
    reasoning_effort: str | None = None,
    chat_template_kwargs: str | Mapping[str, Any] | None = None,
    max_new_tokens: int | None = None,
    max_new_tokens_by_effort: str | Mapping[str, Any] | None = None,
    thinking_on_max_new_tokens: int | None = None,
    manifest: Mapping[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    family: str | None = None,
    strict_single_mode_conflict: bool = True,
) -> dict[str, Any] | None:
    """Parse, validate, and build a canonical pre-tokenizer multi-mode plan, or ``None`` for single-mode runs.

    Enforces strict mutual exclusion before any model is loaded:
    - ``--thinking-modes`` and ``--reasoning-efforts`` cannot be combined.
    - Multi-mode flags cannot be combined with single-mode ``--reasoning-effort``.
    - Multi-mode flags cannot be combined with mode-controlling keys (``enable_thinking``, ``thinking``,
      ``reasoning_effort``) in ``--chat-template-kwargs``.
    - ``--max-new-tokens-by-effort`` and ``--thinking-on-max-new-tokens`` must match the active mode kind.
    """
    has_tm = thinking_modes is not None
    has_re = reasoning_efforts is not None
    has_single_re = reasoning_effort is not None
    thinking_on_budget = _validate_positive_int_opt(
        thinking_on_max_new_tokens, "--thinking-on-max-new-tokens"
    )
    global_budget = _validate_positive_int_opt(max_new_tokens, "--max-new-tokens")

    if has_tm and has_re:
        raise ValueError(
            "--thinking-modes and --reasoning-efforts cannot be combined (issues #621, #916, #1450)"
        )
    if has_re and has_single_re:
        raise ValueError("--reasoning-effort and --reasoning-efforts cannot be combined (issue #621)")
    if has_tm and has_single_re and strict_single_mode_conflict:
        raise ValueError(
            "--thinking-modes and --reasoning-effort cannot be combined; use --reasoning-efforts for "
            "multi-effort sweeps or omit --reasoning-effort (issues #621, #1450)"
        )

    if not has_tm and not has_re:
        if thinking_on_budget is not None:
            raise ValueError(
                "--thinking-on-max-new-tokens requires --thinking-modes containing 'on' (issues #916, #1450)"
            )
        if max_new_tokens_by_effort is not None and not has_single_re:
            # Check whether manifest already recorded a single reasoning_effort (matching cli.main behavior).
            rec_eff = manifest.get("reasoning_effort") if isinstance(manifest, Mapping) else None
            if rec_eff is None:
                raise ValueError(
                    "--max-new-tokens-by-effort requires --thinking-modes, --reasoning-efforts, or "
                    "--reasoning-effort (issues #621, #1450)"
                )
        return None

    parsed_ct = parse_chat_template_kwargs(dict(chat_template_kwargs)) if isinstance(chat_template_kwargs, Mapping) else parse_chat_template_kwargs(chat_template_kwargs)
    if parsed_ct is not None:
        conflicting = sorted(k for k in parsed_ct if k in _MODE_CONTROL_KWARG_KEYS)
        if conflicting:
            flag = "--thinking-modes" if has_tm else "--reasoning-efforts"
            raise ValueError(
                f"--chat-template-kwargs fixes mode-controlling key(s) {', '.join(conflicting)}, "
                f"which conflicts with {flag}; omit {', '.join(conflicting)} from --chat-template-kwargs "
                "(issue #1450)"
            )
        base_ct = dict(parsed_ct)
    elif isinstance(manifest, Mapping):
        raw_inherited_ct = canonical_chat_template_kwargs(manifest.get("chat_template_kwargs"))
        inherited_eff = canonical_reasoning_effort(manifest.get("reasoning_effort"))
        raw_inherited_ct = strip_effort_template_kwargs(raw_inherited_ct, inherited_eff)
        raw_inherited_ct = strip_thinking_toggle_kwargs(raw_inherited_ct)
        base_ct = _strip_all_mode_control_kwargs(raw_inherited_ct)
    else:
        base_ct = None

    if has_tm:
        modes_list = parse_thinking_modes(thinking_modes, flag_name="--thinking-modes")
        if thinking_on_budget is not None and "on" not in modes_list:
            raise ValueError(
                "--thinking-on-max-new-tokens cannot be used when thinking mode 'on' is not included in "
                "--thinking-modes (issues #916, #1450)"
            )
        mode_budgets = parse_thinking_mode_budgets(max_new_tokens_by_effort, allowed_modes=modes_list)
        if thinking_on_budget is not None and "on" in mode_budgets and mode_budgets["on"] != thinking_on_budget:
            raise ValueError(
                f"--thinking-on-max-new-tokens ({thinking_on_budget}) conflicts with "
                f"--max-new-tokens-by-effort on={mode_budgets['on']} (issue #1450)"
            )

        resolved_modes: list[dict[str, Any]] = []
        for mode_name in modes_list:
            if mode_name in mode_budgets:
                budget = int(mode_budgets[mode_name])
                budget_named_by = f"--max-new-tokens-by-effort ({mode_name}={budget})"
            elif mode_name == "on" and thinking_on_budget is not None:
                budget = int(thinking_on_budget)
                budget_named_by = f"--thinking-on-max-new-tokens ({budget})"
            elif global_budget is not None:
                budget = int(global_budget)
                budget_named_by = "the flag the call named (--max-new-tokens)"
            else:
                default_key = "true" if mode_name == "on" else "off"
                budget = int(EFFORT_DEFAULT_BUDGETS[default_key])
                budget_named_by = (
                    f"the default for thinking mode {mode_name!r} "
                    f"(EFFORT_DEFAULT_BUDGETS[{default_key!r}]={budget}, issue #1382)"
                )
            ct = dict(base_ct or {})
            ct["enable_thinking"] = mode_name == "on"
            resolved_modes.append({
                "name": mode_name,
                "label": f"thinking={mode_name}",
                "kind": "thinking_modes",
                "chat_template_kwargs": ct,
                "reasoning_effort": None,
                "delivery": "template_kwargs",
                "toggle_key": "enable_thinking",
                "max_new_tokens": budget,
                "budget_named_by": budget_named_by,
            })

        return {
            "schema_version": MULTIMODE_SCHEMA_VERSION,
            "kind": "thinking_modes",
            "family": None,
            "mode_names": list(modes_list),
            "modes": resolved_modes,
            "base_chat_template_kwargs": dict(base_ct) if base_ct else None,
        }

    # reasoning_efforts branch
    if thinking_on_budget is not None:
        raise ValueError(
            "--thinking-on-max-new-tokens cannot be combined with --reasoning-efforts; "
            "use --max-new-tokens-by-effort instead (issues #621, #1450)"
        )
    effort_specs = parse_reasoning_efforts(reasoning_efforts, model, config=config, family=family)
    resolved_family = effort_specs[0]["family"]
    selected_levels = [spec["level"] for spec in effort_specs]
    effort_budgets = parse_effort_budgets(
        max_new_tokens_by_effort,
        allowed_levels=selected_levels,
        family=resolved_family,
    )

    resolved_modes = []
    mode_names: list[str] = []
    for spec in effort_specs:
        level = spec["level"]
        mode_names.append(level)
        if level in effort_budgets:
            budget = int(effort_budgets[level])
            budget_named_by = f"--max-new-tokens-by-effort ({level}={budget})"
        elif global_budget is not None:
            budget = int(global_budget)
            budget_named_by = "the flag the call named (--max-new-tokens)"
        else:
            default_b = default_budget_for_effort(level)
            if default_b is None:
                raise ValueError(
                    f"no default generation budget is defined for reasoning effort level {level!r} (issue #1382)"
                )
            budget = int(default_b)
            budget_named_by = (
                f"the default for reasoning_effort={level!r} "
                f"(EFFORT_DEFAULT_BUDGETS[{level!r}]={budget}, issue #1382)"
            )
        ct_for_mode = merge_effort_into_chat_template_kwargs(base_ct, spec)
        resolved_modes.append({
            "name": level,
            "label": f"effort={level}",
            "kind": "reasoning_efforts",
            "chat_template_kwargs": ct_for_mode,
            "reasoning_effort": dict(spec),
            "delivery": spec["delivery"],
            "max_new_tokens": budget,
            "budget_named_by": budget_named_by,
        })

    return {
        "schema_version": MULTIMODE_SCHEMA_VERSION,
        "kind": "reasoning_efforts",
        "family": resolved_family,
        "mode_names": mode_names,
        "modes": resolved_modes,
        "base_chat_template_kwargs": dict(base_ct) if base_ct else None,
    }


def finalize_multimode_plan(
    plan: Mapping[str, Any],
    *,
    tokenizer: Any,
) -> dict[str, Any]:
    """Validate a pre-load multi-mode plan against the loaded ``tokenizer`` and finalize template kwargs.

    For ``thinking_modes``, detects whether the template accepts ``enable_thinking`` or ``thinking`` and
    strictly validates every mode's ``chat_template_kwargs`` via :func:`validate_chat_template_kwargs`.
    For ``reasoning_efforts``, strictly validates every template-delivered mode's kwargs against the tokenizer.
    """
    kind = str(plan["kind"])
    base_ct = plan.get("base_chat_template_kwargs")
    base_ct_dict = dict(base_ct) if isinstance(base_ct, Mapping) and base_ct else None
    toggle_key = detect_thinking_toggle_key(tokenizer) if kind == "thinking_modes" else None

    finalized_modes: list[dict[str, Any]] = []
    for entry in plan["modes"]:
        mode = dict(entry)
        if kind == "thinking_modes":
            assert toggle_key is not None
            ct = dict(base_ct_dict or {})
            ct[toggle_key] = mode["name"] == "on"
            validated = validate_chat_template_kwargs(tokenizer, ct)
            mode["chat_template_kwargs"] = validated
            mode["toggle_key"] = toggle_key
        else:
            spec = canonical_reasoning_effort(mode.get("reasoning_effort"))
            if spec is not None and spec.get("delivery") == "template_kwargs":
                ct = merge_effort_into_chat_template_kwargs(base_ct_dict, spec)
                validated = validate_chat_template_kwargs(tokenizer, ct)
                mode["chat_template_kwargs"] = validated
            elif base_ct_dict is not None:
                mode["chat_template_kwargs"] = validate_chat_template_kwargs(tokenizer, base_ct_dict)
            else:
                mode["chat_template_kwargs"] = None
            mode["reasoning_effort"] = spec
        finalized_modes.append(mode)

    return {
        "schema_version": int(plan.get("schema_version", MULTIMODE_SCHEMA_VERSION)),
        "kind": kind,
        "family": plan.get("family"),
        "mode_names": [m["name"] for m in finalized_modes],
        "modes": finalized_modes,
        "base_chat_template_kwargs": base_ct_dict,
    }


def canonical_multimode_manifest(value: Any) -> dict[str, Any] | None:
    """Validate and normalize a ``manifest['multi_mode']`` block for downstream inheritance (issues #1450-#1453)."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"manifest multi_mode must be a mapping, got {type(value).__name__}")
    kind = value.get("kind")
    if kind not in ("thinking_modes", "reasoning_efforts"):
        raise ValueError(f"manifest multi_mode.kind must be 'thinking_modes' or 'reasoning_efforts', got {kind!r}")
    raw_modes = value.get("modes")
    if not isinstance(raw_modes, list) or not raw_modes:
        raise ValueError("manifest multi_mode.modes must be a non-empty list")
    modes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_modes:
        if not isinstance(item, Mapping):
            raise ValueError(f"manifest multi_mode.modes entries must be mappings, got {type(item).__name__}")
        name = str(item.get("name") or "").strip().lower()
        if not name:
            raise ValueError("manifest multi_mode.modes entry missing non-empty 'name'")
        if name in seen:
            raise ValueError(f"manifest multi_mode.modes contains duplicate mode name {name!r}")
        seen.add(name)
        if kind == "thinking_modes" and name not in VALID_THINKING_MODES:
            raise ValueError(f"manifest multi_mode thinking mode {name!r} is not in {VALID_THINKING_MODES}")
        eff = canonical_reasoning_effort(item.get("reasoning_effort")) if item.get("reasoning_effort") is not None else None
        ct = canonical_chat_template_kwargs(item.get("chat_template_kwargs"))
        budget = item.get("max_new_tokens")
        if budget is not None:
            budget = _validate_positive_int_opt(budget, f"multi_mode.modes[{name}].max_new_tokens")
        entry_out: dict[str, Any] = {
            "name": name,
            "label": str(item.get("label") or (f"thinking={name}" if kind == "thinking_modes" else f"effort={name}")),
            "kind": kind,
            "chat_template_kwargs": ct,
            "reasoning_effort": eff,
            "delivery": str(item.get("delivery") or (eff["delivery"] if eff else "template_kwargs")),
            "max_new_tokens": budget,
            "budget_named_by": item.get("budget_named_by"),
        }
        if kind == "thinking_modes" and item.get("toggle_key"):
            entry_out["toggle_key"] = str(item["toggle_key"])
        modes.append(entry_out)

    base_ct = canonical_chat_template_kwargs(value.get("base_chat_template_kwargs"))
    return {
        "schema_version": int(value.get("schema_version", MULTIMODE_SCHEMA_VERSION)),
        "kind": kind,
        "family": value.get("family"),
        "mode_names": [m["name"] for m in modes],
        "modes": modes,
        "base_chat_template_kwargs": base_ct,
    }


def recorded_multimode(manifest: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the normalized ``manifest['multi_mode']`` spec if present, else ``None``."""
    if not isinstance(manifest, Mapping):
        return None
    raw = manifest.get("multi_mode")
    return canonical_multimode_manifest(raw) if raw is not None else None


def fast_mode_order(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Order ``plan['modes']`` so the lightest / fastest mode screens first (issue #1451).

    - For ``thinking_modes``: ``off`` always screens before ``on``.
    - For ``reasoning_efforts``: smallest ``max_new_tokens`` first, breaking ties by canonical effort
      cost rank (``none < minimal < low < medium < high < xhigh``), then original index.
    """
    modes = [dict(m) for m in (plan.get("modes") or []) if isinstance(m, Mapping)]
    if len(modes) <= 1:
        return modes
    kind = str(plan.get("kind") or "")
    indexed = list(enumerate(modes))

    def _sort_key(pair: tuple[int, dict[str, Any]]) -> tuple:
        idx, m = pair
        name = str(m.get("name") or "").lower()
        budget = m.get("max_new_tokens")
        budget_key = int(budget) if isinstance(budget, int) and not isinstance(budget, bool) else 10**9
        if kind == "thinking_modes":
            return (0 if name == "off" else 1, budget_key, idx)
        return (budget_key, _EFFORT_COST_RANK.get(name, 99), idx)

    return [m for _, m in sorted(indexed, key=_sort_key)]


def inherit_or_resolve_multimode_plan(
    *,
    model: str | Path | None,
    manifest: Mapping[str, Any] | None = None,
    thinking_modes: str | Sequence[str] | None = None,
    reasoning_efforts: str | Sequence[str] | None = None,
    reasoning_effort: str | None = None,
    chat_template_kwargs: str | Mapping[str, Any] | None = None,
    max_new_tokens: int | None = None,
    max_new_tokens_by_effort: str | Mapping[str, Any] | None = None,
    thinking_on_max_new_tokens: int | None = None,
    single_mode: bool = False,
    config: dict[str, Any] | None = None,
    family: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve an explicit CLI multi-mode plan or inherit ``manifest['multi_mode']`` (issues #1451, #1452).

    Returns ``(plan, source)`` where ``source`` is one of:
    - ``"explicit_cli"``: explicitly requested via ``--thinking-modes`` or ``--reasoning-efforts``
    - ``"inherited_from_manifest"``: automatically inherited from ``manifest['multi_mode']``
    - ``"single_mode_opt_out"``: ``--single-mode`` explicitly opted out of ``manifest['multi_mode']``
    - ``"single_mode_override"``: explicit ``--reasoning-effort`` or fixed mode-controlling
      ``--chat-template-kwargs`` overrode ``manifest['multi_mode']`` into single mode
    - ``None``: plain single-mode run (no ``manifest['multi_mode']`` present)
    """
    has_tm = thinking_modes is not None
    has_re = reasoning_efforts is not None
    if single_mode and (has_tm or has_re):
        raise ValueError(
            "--single-mode cannot be combined with --thinking-modes or --reasoning-efforts (issues #1451, #1454)"
        )
    inherited = recorded_multimode(manifest)
    if single_mode:
        if thinking_on_max_new_tokens is not None:
            raise ValueError(
                "--thinking-on-max-new-tokens cannot be combined with --single-mode (issue #1451)"
            )
        return None, ("single_mode_opt_out" if inherited is not None else None)

    if has_tm or has_re:
        plan = resolve_multimode_plan(
            model=model,
            thinking_modes=thinking_modes,
            reasoning_efforts=reasoning_efforts,
            reasoning_effort=reasoning_effort,
            chat_template_kwargs=chat_template_kwargs,
            max_new_tokens=max_new_tokens,
            max_new_tokens_by_effort=max_new_tokens_by_effort,
            thinking_on_max_new_tokens=thinking_on_max_new_tokens,
            manifest=manifest,
            config=config,
            family=family,
        )
        return plan, "explicit_cli"

    parsed_ct = (
        parse_chat_template_kwargs(dict(chat_template_kwargs))
        if isinstance(chat_template_kwargs, Mapping)
        else parse_chat_template_kwargs(chat_template_kwargs)
    )
    has_fixed_mode_ct = bool(parsed_ct and any(k in _MODE_CONTROL_KWARG_KEYS for k in parsed_ct))
    if reasoning_effort is not None or has_fixed_mode_ct:
        if thinking_on_max_new_tokens is not None:
            raise ValueError(
                "--thinking-on-max-new-tokens requires --thinking-modes containing 'on' (issues #916, #1450)"
            )
        return None, ("single_mode_override" if inherited is not None else None)

    if inherited is not None:
        # Inherit manifest['multi_mode'] and apply any explicit CLI budget / base chat_template_kwargs overrides.
        kind = inherited["kind"]
        mode_names = list(inherited["mode_names"])
        thinking_on_budget = _validate_positive_int_opt(
            thinking_on_max_new_tokens, "--thinking-on-max-new-tokens"
        )
        global_budget = _validate_positive_int_opt(max_new_tokens, "--max-new-tokens")
        base_ct = (
            dict(parsed_ct)
            if parsed_ct is not None
            else (dict(inherited["base_chat_template_kwargs"]) if inherited.get("base_chat_template_kwargs") else None)
        )

        if kind == "thinking_modes":
            if thinking_on_budget is not None and "on" not in mode_names:
                raise ValueError(
                    "--thinking-on-max-new-tokens cannot be used when inherited thinking modes do not include 'on' "
                    "(issues #916, #1451)"
                )
            budget_overrides = parse_thinking_mode_budgets(
                max_new_tokens_by_effort, allowed_modes=mode_names
            )
            if (
                thinking_on_budget is not None
                and "on" in budget_overrides
                and budget_overrides["on"] != thinking_on_budget
            ):
                raise ValueError(
                    f"--thinking-on-max-new-tokens ({thinking_on_budget}) conflicts with "
                    f"--max-new-tokens-by-effort on={budget_overrides['on']} (issue #1451)"
                )
        else:
            if thinking_on_budget is not None:
                raise ValueError(
                    "--thinking-on-max-new-tokens cannot be combined with inherited reasoning_efforts; "
                    "use --max-new-tokens-by-effort instead (issues #621, #1451)"
                )
            budget_overrides = parse_effort_budgets(
                max_new_tokens_by_effort,
                allowed_levels=mode_names,
                family=inherited.get("family"),
            )

        updated_modes: list[dict[str, Any]] = []
        for entry in inherited["modes"]:
            m = dict(entry)
            m_name = m["name"]
            if m_name in budget_overrides:
                m["max_new_tokens"] = int(budget_overrides[m_name])
                m["budget_named_by"] = f"--max-new-tokens-by-effort ({m_name}={m['max_new_tokens']})"
            elif kind == "thinking_modes" and m_name == "on" and thinking_on_budget is not None:
                m["max_new_tokens"] = int(thinking_on_budget)
                m["budget_named_by"] = f"--thinking-on-max-new-tokens ({m['max_new_tokens']})"
            elif global_budget is not None:
                m["max_new_tokens"] = int(global_budget)
                m["budget_named_by"] = "the flag the call named (--max-new-tokens)"
            elif m.get("max_new_tokens") is None:
                default_key = ("true" if m_name == "on" else "off") if kind == "thinking_modes" else m_name
                default_b = (
                    int(EFFORT_DEFAULT_BUDGETS[default_key])
                    if kind == "thinking_modes"
                    else default_budget_for_effort(m_name)
                )
                if default_b is None:
                    raise ValueError(
                        f"no default generation budget is defined for inherited mode {m_name!r} (issue #1451)"
                    )
                m["max_new_tokens"] = int(default_b)
                m["budget_named_by"] = f"the default for mode {m_name!r} (EFFORT_DEFAULT_BUDGETS, issue #1382)"

            if parsed_ct is not None:
                if kind == "thinking_modes":
                    toggle_key = str(m.get("toggle_key") or "enable_thinking")
                    ct = dict(base_ct or {})
                    ct[toggle_key] = m_name == "on"
                    m["chat_template_kwargs"] = ct
                else:
                    spec = canonical_reasoning_effort(m.get("reasoning_effort"))
                    m["chat_template_kwargs"] = (
                        merge_effort_into_chat_template_kwargs(base_ct, spec)
                        if spec is not None
                        else dict(base_ct or {})
                    )
            updated_modes.append(m)

        return {
            "schema_version": int(inherited.get("schema_version", MULTIMODE_SCHEMA_VERSION)),
            "kind": kind,
            "family": inherited.get("family"),
            "mode_names": mode_names,
            "modes": updated_modes,
            "base_chat_template_kwargs": base_ct,
        }, "inherited_from_manifest"

    # Plain single-mode validation for stray multi-mode budget flags.
    resolve_multimode_plan(
        model=model,
        thinking_modes=None,
        reasoning_efforts=None,
        reasoning_effort=reasoning_effort,
        chat_template_kwargs=chat_template_kwargs,
        max_new_tokens=max_new_tokens,
        max_new_tokens_by_effort=max_new_tokens_by_effort,
        thinking_on_max_new_tokens=thinking_on_max_new_tokens,
        manifest=manifest,
        config=config,
        family=family,
    )
    return None, None


@contextmanager
def use_mode_context(mode: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Activate one resolved multi-mode entry's chat-template kwargs / reasoning effort in-place (issue #1450).

    Clears any ambient reasoning-effort context when running a ``thinking_modes`` entry and cleanly restores the
    outer context on exit, so multiple modes can be executed sequentially on one loaded model.
    """
    mode_dict = dict(mode)
    kind = mode_dict.get("kind")
    ct = mode_dict.get("chat_template_kwargs")
    eff = mode_dict.get("reasoning_effort")

    with ExitStack() as stack:
        if kind == "reasoning_efforts" and eff is not None:
            norm_eff = canonical_reasoning_effort(eff)
            # Strip this effort's own template_kwargs before passing as base_chat_template_kwargs so
            # use_reasoning_effort merges cleanly without conflicting with itself.
            base_ct = strip_effort_template_kwargs(
                dict(ct) if isinstance(ct, Mapping) else None,
                norm_eff,
            )
            stack.enter_context(use_reasoning_effort(norm_eff, base_chat_template_kwargs=base_ct))
        else:
            stack.enter_context(use_reasoning_effort(None))
            stack.enter_context(use_chat_template_kwargs(dict(ct) if isinstance(ct, Mapping) else None))
        yield mode_dict
