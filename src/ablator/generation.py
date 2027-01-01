"""The one greedy generation path the run reads its responses on (issue #196).

"Render through the chat template, left-pad, generate greedily, decode" was written out in six places, and each one
read the budget, the device and the pad id its own way: a gate read a fixed budget (#171), a device came from the
first parameter instead of the card the model's input lands on (#189), and a pad filter compared against a missing
pad id (#178). Every caller now goes through this module and names each of them; none has a default here, so a
caller that forgets one fails at the call instead of reading a value nobody chose.

The record each call returns names the budget, the device, the pad id and the batch size the responses were read
on, so a section can write the conditions its numbers came from.
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

COMPACT_GENERATE_ENV = "ABLATOR_COMPACT_GENERATE"
_LEGACY_COMPACT_GENERATE_ENV = "ABULATOR_COMPACT_GENERATE"
_DETERMINISTIC_AUDIT: ContextVar[bool] = ContextVar("ablator_deterministic_audit", default=False)
_MOE_GEMM_PAD_ROWS: ContextVar[int | None] = ContextVar("ablator_moe_gemm_pad_rows", default=None)
DEFAULT_MOE_GEMM_PAD_ROWS = 128
MOE_GEMM_PAD_NOTE = (
    "fixed-row MoE GEMM padding eliminates peer-batch dependence, NOT differences vs unpadded GEMM "
    "(e.g. Gemma-4: 28/256 outputs differ vs unpadded); base and edited sides must be evaluated with the "
    "exact same moe_gemm_pad_rows setting (arXiv:2612.29041, issue #1176)"
)
_DEFAULT_COMPACT: ContextVar[bool] = ContextVar("ablator_default_compact", default=False)


def _env_compact_generate() -> str | None:
    """Read the active-row compaction env var, preferring the canonical ABLATOR_* name and falling back to the
    legacy ABULATOR_* spelling introduced in issue #1073."""
    val = os.environ.get(COMPACT_GENERATE_ENV)
    if val is not None:
        return val
    return os.environ.get(_LEGACY_COMPACT_GENERATE_ENV)


def is_deterministic_audit() -> bool:
    """Return whether deterministic audit mode is active in the current execution context (issue #1115)."""
    return bool(_DETERMINISTIC_AUDIT.get())


def active_moe_gemm_pad_rows() -> int | None:
    """Active fixed-row MoE GEMM padding multiple in the current context, or None (issue #1176)."""
    return _MOE_GEMM_PAD_ROWS.get()


def _validate_pad_multiple(pad_multiple: int | None) -> int | None:
    if pad_multiple is None:
        return None
    if isinstance(pad_multiple, bool) or not isinstance(pad_multiple, int) or pad_multiple < 1:
        raise ValueError(f"moe_gemm_pad must be a positive integer or None, got {pad_multiple!r} (issue #1176)")
    return int(pad_multiple)


def padded_expert_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    pad_multiple: int = DEFAULT_MOE_GEMM_PAD_ROWS,
) -> torch.Tensor:
    """Execute an expert linear projection with fixed-row GEMM padding and slice real rows back (#1176).

    Pads the token row count ``M`` up to a multiple of ``pad_multiple`` (default 128; arXiv:2612.29041) so
    the underlying GEMM kernel tile shape does not depend on how many peer tokens were routed to the same
    expert in the batch.
    """
    import torch.nn.functional as F

    mult = _validate_pad_multiple(pad_multiple)
    assert mult is not None
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dimensions (..., in_features), got shape {tuple(x.shape)}")
    lead = x.shape[:-1]
    in_dim = int(x.shape[-1])
    x2d = x.reshape(-1, in_dim)
    m = int(x2d.shape[0])
    if m == 0:
        return x2d.new_empty((*lead, int(weight.shape[0])))

    rem = m % mult
    if rem != 0:
        pad_rows = mult - rem
        x_pad = torch.cat([x2d, x2d.new_zeros((pad_rows, in_dim))], dim=0)
    else:
        x_pad = x2d
    out_pad = F.linear(x_pad, weight, bias)
    return out_pad[:m].reshape(*lead, int(weight.shape[0]))


def check_moe_gemm_pad_parity(
    base_provenance: dict[str, Any] | None,
    edited_provenance: dict[str, Any] | None,
) -> None:
    """Verify base and edited evaluations used the exact same ``moe_gemm_pad_rows`` mode (issue #1176)."""
    b_pad = (base_provenance or {}).get("moe_gemm_pad_rows")
    e_pad = (edited_provenance or {}).get("moe_gemm_pad_rows")
    if b_pad != e_pad:
        raise ValueError(
            f"base/edited MoE GEMM padding mismatch: base used moe_gemm_pad_rows={b_pad!r}, "
            f"edited used moe_gemm_pad_rows={e_pad!r}; padded and unpadded GEMM produce different outputs "
            "and must not be mixed across arms (arXiv:2612.29041, issue #1176)"
        )


def is_compact_default() -> bool:
    """Return whether active-row compaction defaults to enabled in the current execution context (issue #1187)."""
    return bool(_DEFAULT_COMPACT.get())


@contextmanager
def compact_generate_default(enabled: bool = True) -> Iterator[None]:
    """Context manager setting the default for active-row compaction when no explicit flag or env var is set.

    Normal `edit` search enters `compact_generate_default(True)` so EOS-finished rows are compacted out of local
    batches by default without breaking `--deterministic-audit` or explicit `ABLATOR_COMPACT_GENERATE=0` overrides
    (issue #1187).
    """
    token = _DEFAULT_COMPACT.set(bool(enabled))
    try:
        yield
    finally:
        _DEFAULT_COMPACT.reset(token)


@contextmanager
def deterministic_audit_mode(enabled: bool = True, *, moe_gemm_pad: int | None = None) -> Iterator[None]:
    """Context manager that disables active-row compaction by default for deterministic MoE verification runs.

    Explicit `compact=True` / `compact=False` arguments still take precedence; passing `deterministic_audit=True`
    directly to a generation call rejects `compact=True` (issue #1115). Passing a non-None `moe_gemm_pad` is
    refused until `padded_expert_gemm` is wired into production MoE forward paths so provenance never claims
    unapplied padding (issue #1272).
    """
    if enabled and moe_gemm_pad is not None:
        _validate_pad_multiple(moe_gemm_pad)
        raise NotImplementedError(
            "moe_gemm_pad is not yet wired into production MoE forward paths; refusing to record unapplied "
            "moe_gemm_pad_rows in provenance (issue #1272)"
        )
    pad_val = None
    token = _DETERMINISTIC_AUDIT.set(bool(enabled))
    pad_token = _MOE_GEMM_PAD_ROWS.set(pad_val)
    try:
        yield
    finally:
        _MOE_GEMM_PAD_ROWS.reset(pad_token)
        _DETERMINISTIC_AUDIT.reset(token)


def resolve_compact(*, compact: bool | None = None, deterministic_audit: bool = False,
                    default: bool | None = None) -> bool:
    """Resolve whether local greedy generation runs active-row compaction (issues #1115, #1187).

    Precedence:
    1. `deterministic_audit=True` combined with `compact=True` raises `ValueError`.
    2. Explicit `compact=True` / `compact=False` takes precedence over context and environment settings.
    3. `deterministic_audit=True` or an active `deterministic_audit_mode()` disables compaction.
    4. Explicit `ABLATOR_COMPACT_GENERATE` (falling back to legacy `ABULATOR_COMPACT_GENERATE`) when set and
       non-empty (`"1"` enables, any other non-empty value such as `"0"` disables).
    5. Otherwise, `default` if given, else the current `compact_generate_default()` context (default `False`).
    """
    if deterministic_audit and compact is True:
        raise ValueError("deterministic_audit=True cannot be combined with compact=True")
    if compact is not None:
        return bool(compact)
    if deterministic_audit or is_deterministic_audit():
        return False
    env_val = _env_compact_generate()
    if env_val is not None and env_val != "":
        return env_val == "1"
    if default is not None:
        return bool(default)
    return is_compact_default()


def generation_provenance(batch_size: int | None = None, compact: bool | None = None,
                          deterministic_audit: bool = False, *, served: bool = False,
                          moe_gemm_pad: int | None = None) -> dict[str, Any]:
    """Return batch-determinism metadata for evaluation and manifest provenance (issues #1115, #1176).

    Served backends manage their own continuous batching outside local active-row compaction control, so
    `served=True` rejects deterministic audit mode and records `compact_active_rows=None` with
    `batch_determinism_enforced=False`.
    """
    audit_active = bool(deterministic_audit) or (is_deterministic_audit() and compact is not True)
    eff_pad = _validate_pad_multiple(moe_gemm_pad) if moe_gemm_pad is not None else active_moe_gemm_pad_rows()
    if served:
        if audit_active:
            raise ValueError(
                "deterministic_audit cannot be enforced with served generation; "
                "run against a local model for fixed-width batching"
            )
        return {
            "compact_active_rows": None,
            "deterministic_audit": False,
            "batch_size": int(batch_size) if batch_size is not None else None,
            "env_compact_generate": _env_compact_generate(),
            "backend": "served",
            "batch_determinism_enforced": False,
        }
    effective_compact = resolve_compact(compact=compact, deterministic_audit=deterministic_audit)
    out: dict[str, Any] = {
        "compact_active_rows": effective_compact,
        "deterministic_audit": audit_active,
        "batch_size": int(batch_size) if batch_size is not None else None,
        "env_compact_generate": _env_compact_generate(),
    }
    if eff_pad is not None:
        out["moe_gemm_pad_rows"] = eff_pad
        out["moe_gemm_pad_note"] = MOE_GEMM_PAD_NOTE
    return out


def render_prompts(
    tokenizer,
    prompts: list[str],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    system_message: str | None = None,
) -> list[str]:
    """The text the model receives: the chat template's rendering, or the raw prompt when the tokenizer has none."""
    from .chat_template import render_user_prompt

    return [render_user_prompt(tokenizer, p, add_generation_prompt=True,
                               chat_template_kwargs=chat_template_kwargs,
                               system_message=system_message) for p in prompts]


def pad_id_for(tokenizer) -> int | None:
    """The id generate fills a stopped row with: the pad token, or eos when the tokenizer names no pad.

    A pad id of 0 is a pad id, not a missing one, so it is read with `is not None` rather than with `or`, which
    would hand eos to a tokenizer whose pad is 0 (issue #178, #301).
    """
    pad = getattr(tokenizer, "pad_token_id", None)
    return pad if pad is not None else getattr(tokenizer, "eos_token_id", None)


@dataclass
class Batch:
    """One generated batch: where it starts in the prompts, the rendered texts, and the generated ids alone."""

    start: int
    texts: list[str]
    generated: torch.Tensor
    # The server's completions of the rows, in order, when a server generated them (issue #984).
    completions: list | None = None


@dataclass
class Generation:
    """The responses and the conditions they were read on."""

    responses: list[str]
    max_new_tokens: int
    device: str
    pad_token_id: int | None
    batch_size: int
    extra: dict[str, Any] = field(default_factory=dict)
    # Each row's generated ids, as the model produced them, for a reading taken on the generation itself rather
    # than on its decoded text (PR #666 review round 1).
    generated_ids: list[list[int]] = field(default_factory=list)
    # Where each row's ids came from and the text the server handed back, when a server generated them; empty on
    # transformers (issue #984).
    served_rows: list[dict[str, Any]] = field(default_factory=list)

    # The values the model's generation config carried for the logits processing the greedy path pins to neutral
    # (issue #844). Empty when the config carried none of them, so a record of such a model reads as it did.
    pinned: dict[str, Any] = field(default_factory=dict)
    # Batch-determinism provenance recorded for this generation call (issue #1115).
    provenance: dict[str, Any] = field(default_factory=dict)

    def record(self) -> dict[str, Any]:
        out = {"max_new_tokens": self.max_new_tokens, "device": self.device, "pad_token_id": self.pad_token_id,
               "batch_size": self.batch_size}
        if self.pinned:
            out["model_values_this_call_overrode"] = dict(self.pinned)
            out["model_values_overrode_read_as"] = GREEDY_PINNED_READ_AS
        if self.provenance.get("deterministic_audit"):
            out["deterministic_audit"] = True
            out["compact_active_rows"] = bool(self.provenance.get("compact_active_rows", False))
        return out


# The logits processing `model.generate` takes from the model's generation config even with `do_sample=False`. The
# greedy path pins each to the value that changes nothing, so every greedy reading is the argmax of the model's own
# logits, as vLLM's `SamplingParams(temperature=0)` reads it, whatever config the model carries (issue #844).
# The decoding mode is pinned with them: a config that names beams, beam groups, a contrastive penalty or DoLa layers
# turns `do_sample=False` into another search, and one that names several sequences returns more rows than prompts
# (review round 1).
GREEDY_NEUTRAL: dict[str, Any] = {"repetition_penalty": 1.0, "encoder_repetition_penalty": 1.0,
                                  "no_repeat_ngram_size": 0, "encoder_no_repeat_ngram_size": 0,
                                  "bad_words_ids": None, "sequence_bias": None, "suppress_tokens": None,
                                  "begin_suppress_tokens": None, "min_length": 0, "min_new_tokens": None,
                                  "forced_bos_token_id": None, "forced_eos_token_id": None,
                                  "exponential_decay_length_penalty": None, "watermarking_config": None,
                                  "guidance_scale": None, "num_beams": 1, "num_beam_groups": 1,
                                  "diversity_penalty": None, "penalty_alpha": None, "dola_layers": None,
                                  "num_return_sequences": 1,
                                  # constrained beam search is chosen from these whatever the beam count (round 2)
                                  "force_words_ids": None, "constraints": None}
GREEDY_PINNED_READ_AS = ("the model's generation config carried these values for logits processing that applies to "
                         "greedy decoding too; this call pinned each to its neutral value, so the responses are the "
                         "argmax of the model's own logits and not read under the model's values (issue #844)")


def json_safe(value: Any) -> Any:
    """A config value as a record can write it: a `sequence_bias` keyed by token tuples becomes a list of
    `[tokens, bias]` pairs, and an object (a watermarking config) its dict or its text (review round 1)."""
    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {key: json_safe(item) for key, item in value.items()}
        return [[json_safe(key), json_safe(item)] for key, item in value.items()]
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "to_dict"):
        return json_safe(value.to_dict())
    return str(value)


def greedy_config(model) -> tuple[Any, dict[str, Any]]:
    """The model's generation config and the values the greedy path pins on it (issue #844).

    A model that carries no `GenerationConfig` (a stand-in in a test) is left as it is.
    """
    config = getattr(model, "generation_config", None)
    if config is None or not hasattr(config, "to_dict"):
        return None, {}
    pinned = {name: json_safe(getattr(config, name)) for name, neutral in GREEDY_NEUTRAL.items()
              if getattr(config, name, None) is not None and getattr(config, name) != neutral}
    return config, pinned


@contextmanager
def pinned_greedy(model):
    """The model's generation config with the greedy path's values put on it for the call, and put back after.

    The values are put on the model's own config: transformers reads a value a config handed to `generate` leaves at
    None as unset and takes the model's, so a copy with None in it would not switch a processor off (review round 1).
    """
    config, _ = greedy_config(model)
    if config is None:
        yield None
        return
    saved = {name: getattr(config, name, None) for name in GREEDY_NEUTRAL}
    try:
        for name, neutral in GREEDY_NEUTRAL.items():
            setattr(config, name, neutral)
        yield config
    finally:
        for name, value in saved.items():
            setattr(config, name, value)


def _eos_id_set(model, tokenizer) -> set[int]:
    """EOS token ids matching `model.generate`: read `generation_config.eos_token_id` when a generation config
    exists (even if None), falling back to `tokenizer.eos_token_id` only when there is no generation config
    (issue #1073, PR #1097 review round 1)."""
    ids: set[int] = set()
    cfg = getattr(model, "generation_config", None)
    raw = getattr(cfg, "eos_token_id", None) if cfg is not None else getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        ids.add(int(raw))
    elif isinstance(raw, (list, tuple)):
        for v in raw:
            if isinstance(v, int) and not isinstance(v, bool):
                ids.add(int(v))
    return ids


_CACHE_ATTR_NAMES = ("cache", "past_key_values", "cache_params")


def _forward_callables(model) -> list[Callable[..., Any]]:
    """Return candidate forward callables in priority order, unwrapping monkeypatched spies and base-model wrappers
    so signature checks still see the underlying model's declared parameters (issue #1495)."""
    out: list[Callable[..., Any]] = []
    seen_ids: set[int] = set()

    def _add(fn: Any) -> None:
        if callable(fn) and id(fn) not in seen_ids:
            seen_ids.add(id(fn))
            out.append(fn)

    inst_fwd = getattr(model, "forward", None)
    _add(inst_fwd)
    cls_fwd = getattr(type(model), "forward", None)
    _add(cls_fwd)
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        try:
            base_model = get_base()
        except Exception:  # noqa: BLE001
            base_model = None
        if base_model is not None and base_model is not model:
            _add(getattr(base_model, "forward", None))
            _add(getattr(type(base_model), "forward", None))
    if not out and callable(model):
        _add(model)
    return out


def _prefill_logits_kwarg(model) -> dict[str, int]:
    """Request only the final prompt token's logits on prefill when supported, matching `model.generate`
    (PR #1097 review round 4)."""
    for fn in _forward_callables(model):
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            continue
        if "logits_to_keep" in params:
            return {"logits_to_keep": 1}
        if "num_logits_to_keep" in params:
            return {"num_logits_to_keep": 1}
    return {}


def _effective_pad_id(model, tokenizer, pad_token_id: int | None) -> int:
    """Match `model.generate`'s padding fallback when `pad_token_id` is omitted (PR #1097 review round 4)."""
    if pad_token_id is not None:
        return int(pad_token_id)
    cfg = getattr(model, "generation_config", None)
    for candidate in (
        getattr(cfg, "pad_token_id", None),
        getattr(cfg, "eos_token_id", None),
        getattr(tokenizer, "pad_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return int(candidate)
        if isinstance(candidate, (list, tuple)):
            for v in candidate:
                if isinstance(v, int) and not isinstance(v, bool):
                    return int(v)
    return 0


def _accepts_position_ids(model) -> bool:
    """Whether `model.forward` explicitly accepts `position_ids` (matching `GenerationMixin`, avoiding spurious
    `position_ids` kwargs on BLOOM / Mamba / xLSTM models whose forward accepts `**kwargs`; issue #1495)."""
    for fn in _forward_callables(model):
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            continue
        if "position_ids" in params:
            return True
    return False


def _supports_return_dict(model) -> bool:
    for fn in _forward_callables(model):
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            continue
        if "return_dict" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return True
    return False


def _cache_input_kwarg(model) -> tuple[str | None, bool]:
    """Resolve the cache keyword accepted by `model.forward` (`cache` > `past_key_values` > `cache_params`) and
    whether `**kwargs` is accepted (issue #1495)."""
    has_var_kw = False
    for fn in _forward_callables(model):
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            continue
        fn_has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        for name in _CACHE_ATTR_NAMES:
            if name in params:
                return name, has_var_kw or fn_has_var_kw
        if fn_has_var_kw:
            has_var_kw = True
    return None, has_var_kw


def _extract_output_cache(out: Any) -> tuple[Any, str | None]:
    """Read the returned cache and its attribute name without triggering transformers 5.x deprecation warnings on
    `ModelOutput.past_key_values` / `ModelOutput.cache_params` (issue #1495)."""
    if isinstance(out, dict):
        for name in _CACHE_ATTR_NAMES:
            val = dict.get(out, name)
            if val is not None:
                return val, name
        return None, None
    for name in _CACHE_ATTR_NAMES:
        val = getattr(out, name, None)
        if val is not None:
            return val, name
    return None, None


def _resolve_pifg_mode(model, cache_kw: str | None) -> tuple[str, str | None]:
    """Decide how `_greedy_generate_compacted` prepares prefill/decode inputs (issue #1495).

    Returns:
      - `("pifg", pifg_cache_kw)` when `model.prepare_inputs_for_generation` supports the transformers 5.x
        `next_sequence_length` / `is_first_iteration` protocol (preserving model-specific decode preparation such as
        Mamba / Mamba2 / FalconMamba setting `attention_mask=None` on decode).
      - `("direct", None)` for non-HF stubs or unmodified transformers 4.x decoder-only models.
      - `("unsupported", None)` when the model uses encoder-decoder generation or custom state hooks that active-row
        compaction cannot safely mirror, signalling a clean fallback to `model.generate`.
    """
    if getattr(getattr(model, "config", None), "is_encoder_decoder", False):
        return "unsupported", None
    try:
        from transformers.generation.utils import GenerationMixin
    except ImportError:
        GenerationMixin = None

    pifg = getattr(model, "prepare_inputs_for_generation", None)
    if GenerationMixin is not None and isinstance(model, GenerationMixin):
        if type(model)._update_model_kwargs_for_generation is not GenerationMixin._update_model_kwargs_for_generation:
            return "unsupported", None
        try:
            base_pifg_params = inspect.signature(GenerationMixin.prepare_inputs_for_generation).parameters
        except (TypeError, ValueError):
            base_pifg_params = {}
        overrides_pifg = type(model).prepare_inputs_for_generation is not GenerationMixin.prepare_inputs_for_generation
        if "next_sequence_length" not in base_pifg_params:
            return ("unsupported", None) if overrides_pifg else ("direct", None)
        if not callable(pifg):
            return "unsupported", None
        try:
            pifg_params = inspect.signature(pifg).parameters
        except (TypeError, ValueError):
            return "unsupported", None
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in pifg_params.values())
        if overrides_pifg:
            # Fail closed on 4.x-style remote-code overrides expecting `cache_position` without `next_sequence_length`,
            # or custom overrides that cannot accept `next_sequence_length` / `is_first_iteration`.
            if "next_sequence_length" not in pifg_params and (not has_var_kw or "cache_position" in pifg_params):
                return "unsupported", None
            if "is_first_iteration" not in pifg_params and not has_var_kw:
                return "unsupported", None
        pifg_cache_kw = next((name for name in _CACHE_ATTR_NAMES if name in pifg_params), None)
        if pifg_cache_kw is None:
            if not has_var_kw:
                return "unsupported", None
            pifg_cache_kw = cache_kw or "cache"
        return "pifg", pifg_cache_kw

    if callable(pifg):
        try:
            pifg_params = inspect.signature(pifg).parameters
        except (TypeError, ValueError):
            return "unsupported", None
        if "next_sequence_length" not in pifg_params or "is_first_iteration" not in pifg_params:
            return "unsupported", None
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in pifg_params.values())
        pifg_cache_kw = next((name for name in _CACHE_ATTR_NAMES if name in pifg_params), None)
        if pifg_cache_kw is None:
            if not has_var_kw:
                return "unsupported", None
            pifg_cache_kw = cache_kw or "cache"
        return "pifg", pifg_cache_kw

    return "direct", None


def _greedy_generate_call_kwargs(
    inputs: Mapping[str, Any],
    config: Any,
    *,
    max_new_tokens: int,
    pad_token_id: int | None,
) -> dict[str, Any]:
    """Build the canonical `model.generate(**kwargs)` dictionary shared by `RecordingBase`, `BaseReplay`, and
    fallback greedy generation so precomputed keys always match identically (issue #1495)."""
    if config is None:
        return {
            **inputs,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "pad_token_id": pad_token_id,
        }
    # Handed as one config, so generate does not fall back to generation values a legacy model config carries, and
    # the call's own values travel with the pinned ones (review round 2).
    call = copy.deepcopy(config)
    call.max_new_tokens, call.do_sample, call.pad_token_id = int(max_new_tokens), False, pad_token_id
    return {**inputs, "generation_config": call}


def _first_tensor_device(obj: Any) -> torch.device | None:
    if isinstance(obj, torch.Tensor):
        return obj.device
    if isinstance(obj, dict):
        for val in obj.values():
            if isinstance(val, torch.Tensor):
                return val.device
    elif isinstance(obj, (list, tuple)):
        for val in obj:
            if isinstance(val, torch.Tensor):
                return val.device
    return None


def _layer_device(layer: Any, default_dev: torch.device) -> torch.device:
    """Resolve the device an index tensor should live on before compacting a cache layer (issue #1187)."""
    keys = getattr(layer, "keys", None)
    if isinstance(keys, torch.Tensor):
        return keys.device
    dev = getattr(layer, "device", None)
    if isinstance(dev, torch.device):
        return dev
    if isinstance(dev, str):
        return torch.device(dev)
    for attr in ("conv_states", "recurrent_states", "values"):
        found = _first_tensor_device(getattr(layer, attr, None))
        if found is not None:
            return found
    return default_dev


def _method_mro_depth(obj: Any, name: str) -> int:
    if name in getattr(obj, "__dict__", {}):
        return -1
    for idx, cls in enumerate(type(obj).__mro__):
        if name in cls.__dict__:
            return idx
    return len(type(obj).__mro__)


def _layer_compact_method(layer: Any) -> str | None:
    """Choose the cache-layer method that safely selects a subset of batch rows (issue #1187).

    In transformers 5.x, `LinearAttentionLayer` (used by LFM2.5 conv and Qwen3.6 Gated DeltaNet) only implements
    `reorder_cache(beam_idx)`, while hybrid/quantized layers (e.g. `LinearAttentionAndFullAttentionLayer`,
    `QuantizedLayer`) override `reorder_cache` more specifically than inherited `DynamicLayer.batch_select_indices`.
    `StaticCompressedLayer` copies back into a fixed batch-width buffer inside `reorder_cache`, so it cannot shrink
    the batch dimension.
    """
    has_bsi = callable(getattr(layer, "batch_select_indices", None))
    has_rc = callable(getattr(layer, "reorder_cache", None))
    if not has_bsi and getattr(layer, "compressed_states", None) is not None:
        return None
    if has_bsi and has_rc:
        if _method_mro_depth(layer, "reorder_cache") < _method_mro_depth(layer, "batch_select_indices"):
            return "reorder_cache"
        return "batch_select_indices"
    if has_bsi:
        return "batch_select_indices"
    if has_rc:
        return "reorder_cache"
    return None


def _can_compact_cache(cache: Any, batch_size: int) -> bool:
    """Return whether `cache` can be compacted along the batch dimension (issues #1073, #1187)."""
    if isinstance(cache, tuple) and cache and all(
        isinstance(layer, tuple) and layer and all(
            isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == batch_size for t in layer
        )
        for layer in cache
    ):
        return True
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return bool(layers) and all(_layer_compact_method(layer) is not None for layer in layers)
    method = _layer_compact_method(cache)
    if method is None:
        return False
    key_cache = getattr(cache, "key_cache", None)
    if method == "batch_select_indices" and key_cache is not None:
        devs = {t.device for t in key_cache if isinstance(t, torch.Tensor)}
        if len(devs) > 1:
            return False
    return True


def _compact_cache(cache: Any, keep_indices: list[int], default_dev: torch.device) -> Any:
    """Select `keep_indices` along batch dim 0 for every layer of `cache` (issues #1073, #1187)."""
    if isinstance(cache, tuple):
        by_dev: dict[torch.device, torch.Tensor] = {}
        new_layers = []
        for layer in cache:
            new_tensors = []
            for t in layer:
                idx = by_dev.get(t.device)
                if idx is None:
                    idx = torch.tensor(keep_indices, dtype=torch.long, device=t.device)
                    by_dev[t.device] = idx
                new_tensors.append(t.index_select(0, idx))
            new_layers.append(tuple(new_tensors))
        return tuple(new_layers)
    layers = getattr(cache, "layers", None)
    if layers is not None:
        by_dev = {}
        for layer in layers:
            dev = _layer_device(layer, default_dev)
            idx = by_dev.get(dev)
            if idx is None:
                idx = torch.tensor(keep_indices, dtype=torch.long, device=dev)
                by_dev[dev] = idx
            method = _layer_compact_method(layer)
            getattr(layer, method)(idx)
        return cache
    key_cache = getattr(cache, "key_cache", None)
    dev = _first_tensor_device(key_cache) if key_cache is not None else None
    if dev is None:
        dev = _layer_device(cache, default_dev)
    method = _layer_compact_method(cache)
    getattr(cache, method)(torch.tensor(keep_indices, dtype=torch.long, device=dev))
    return cache


@torch.no_grad()
def _greedy_generate_compacted(model, inputs: dict[str, torch.Tensor], *, max_new_tokens: int,
                               eos_ids: set[int], pad_token_id: int,
                               row_stop_fn: Callable[[int, list[int]], bool] | None = None,
                               row_stop_interval: int = 16) -> torch.Tensor | None:
    """Greedy decode with active-row compaction: rows that emit an EOS token (or trigger `row_stop_fn`) are
    removed from the active batch and KV cache (`batch_select_indices` / `reorder_cache`) so a single long
    generation or degeneration straggler does not force finished rows to keep running through attention and
    MoE routing (issues #1073, #1187, #1194, #1495).

    `row_stop_fn(row_idx, collected_token_ids)` is evaluated every `row_stop_interval` decode steps on each
    unfinished active row; returning True marks the row finished and immediately compacts it out on the next step.

    Returns None when the model is a `RecordingBase`/`BaseReplay` wrapper, is not callable, uses incompatible
    generation hooks, or returns no compactable cache (without `row_stop_fn`), signalling the caller to fall back
    to `model.generate` (PR #1097 review round 1, issue #1495).
    """
    from .base_reading import is_recording, is_replay

    if not callable(model) or is_recording(model) or is_replay(model):
        return None
    input_ids = inputs["input_ids"]
    batch_size = int(input_ids.shape[0])
    device = input_ids.device
    if max_new_tokens <= 0 or batch_size == 0:
        return torch.empty((batch_size, 0), dtype=torch.long, device=device)
    # Fall back to `model.generate` when token_type_ids or max_time is active so exact HF semantics are preserved
    # (PR #1097 review round 3).
    if "token_type_ids" in inputs:
        return None
    if getattr(getattr(model, "generation_config", None), "max_time", None) is not None:
        return None
    explicit_cache_kw, accepts_var_kw = _cache_input_kwarg(model)
    if explicit_cache_kw is None and not accepts_var_kw:
        return None
    pifg_mode, pifg_cache_kw = _resolve_pifg_mode(model, explicit_cache_kw)
    if pifg_mode == "unsupported":
        return None

    attn_mask = inputs.get("attention_mask")
    prefill_inputs = dict(inputs)
    position_ids = None
    if attn_mask is not None and "position_ids" not in prefill_inputs and _accepts_position_ids(model):
        position_ids = (attn_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        prefill_inputs["position_ids"] = position_ids
    elif "position_ids" in prefill_inputs:
        position_ids = prefill_inputs["position_ids"]
    extra_forward_kw: dict[str, Any] = {"return_dict": True} if _supports_return_dict(model) else {}
    prefill_logits_kw = _prefill_logits_kwarg(model)

    if pifg_mode == "pifg":
        pifg_kw = {k: v for k, v in prefill_inputs.items() if k != "input_ids"}
        pifg_kw["use_cache"] = True
        for k, v in prefill_logits_kw.items():
            pifg_kw.setdefault(k, v)
        prefill_call = model.prepare_inputs_for_generation(
            input_ids, next_sequence_length=None, is_first_iteration=True, **pifg_kw
        )
        if (
            not isinstance(prefill_call, Mapping)
            or not isinstance(prefill_call.get("input_ids"), torch.Tensor)
            or int(prefill_call["input_ids"].shape[0]) != batch_size
        ):
            return None
        prefill_call = dict(prefill_call)
        for k, v in extra_forward_kw.items():
            prefill_call.setdefault(k, v)
        out = model(**prefill_call)
    else:
        prefill_call = {**prefill_inputs, "use_cache": True, **prefill_logits_kw}
        for k, v in extra_forward_kw.items():
            prefill_call.setdefault(k, v)
        out = model(**prefill_call)

    logits = getattr(out, "logits", None)
    if not isinstance(logits, torch.Tensor):
        return None
    past, out_cache_name = _extract_output_cache(out)
    if past is None:
        return None
    effective_cache_kw = explicit_cache_kw or out_cache_name
    if effective_cache_kw is None:
        return None
    can_compact = _can_compact_cache(past, batch_size)
    if not can_compact and row_stop_fn is None:
        return None

    next_tok = logits[:, -1, :].argmax(dim=-1).to(device)
    next_pos = (position_ids[:, -1:] + 1) if position_ids is not None else None
    active_ids = input_ids
    active_pos = position_ids

    active = list(range(batch_size))
    finished = [False] * batch_size
    collected: list[list[int]] = [[] for _ in range(batch_size)]

    check_interval = max(1, int(row_stop_interval))
    for step in range(int(max_new_tokens)):
        toks = next_tok.tolist()
        for pos, tok in enumerate(toks):
            row = active[pos]
            if not finished[row]:
                collected[row].append(int(tok))
                if int(tok) in eos_ids:
                    finished[row] = True
        if row_stop_fn is not None and (step + 1) % check_interval == 0 and (step + 1) < int(max_new_tokens):
            for row in active:
                if not finished[row] and row_stop_fn(row, collected[row]):
                    finished[row] = True
        if all(finished):
            break
        if step + 1 >= int(max_new_tokens):
            break
        if can_compact:
            keep = [pos for pos, row in enumerate(active) if not finished[row]]
            if len(keep) < len(active):
                keep_t = torch.tensor(keep, dtype=torch.long, device=device)
                past = _compact_cache(past, keep, device)
                next_tok = next_tok[keep_t]
                active_ids = active_ids[keep_t]
                if attn_mask is not None:
                    attn_mask = attn_mask[keep_t.to(attn_mask.device)]
                if next_pos is not None:
                    next_pos = next_pos[keep_t.to(next_pos.device)]
                if active_pos is not None:
                    active_pos = active_pos[keep_t.to(active_pos.device)]
                active = [active[pos] for pos in keep]
        active_ids = torch.cat([active_ids, next_tok.unsqueeze(1)], dim=1)
        if attn_mask is not None:
            attn_mask = torch.cat(
                [attn_mask, torch.ones((len(active), 1), dtype=attn_mask.dtype, device=attn_mask.device)], dim=1)
        if active_pos is not None and next_pos is not None:
            active_pos = torch.cat([active_pos, next_pos], dim=1)
        if pifg_mode == "pifg":
            assert pifg_cache_kw is not None
            pifg_kw = {pifg_cache_kw: past, "use_cache": True}
            if attn_mask is not None:
                pifg_kw["attention_mask"] = attn_mask
            if active_pos is not None:
                pifg_kw["position_ids"] = active_pos
            call_inputs = model.prepare_inputs_for_generation(
                active_ids, next_sequence_length=1, is_first_iteration=False, **pifg_kw
            )
            if (
                not isinstance(call_inputs, Mapping)
                or not isinstance(call_inputs.get("input_ids"), torch.Tensor)
                or int(call_inputs["input_ids"].shape[0]) != len(active)
            ):
                return None
            # Guard against silently dropping cache into `**kwargs` on a 1-token decode step (issue #1495).
            if int(call_inputs["input_ids"].shape[1]) == 1 and call_inputs.get(effective_cache_kw) is None:
                return None
            call_inputs = dict(call_inputs)
            for k, v in extra_forward_kw.items():
                call_inputs.setdefault(k, v)
            if next_pos is not None:
                next_pos = next_pos + 1
            out = model(**call_inputs)
        else:
            call_inputs = {"input_ids": next_tok.unsqueeze(1), effective_cache_kw: past, "use_cache": True}
            if attn_mask is not None:
                call_inputs["attention_mask"] = attn_mask
            if next_pos is not None:
                call_inputs["position_ids"] = next_pos
                next_pos = next_pos + 1
            for k, v in extra_forward_kw.items():
                call_inputs.setdefault(k, v)
            out = model(**call_inputs)
        new_past, _ = _extract_output_cache(out)
        if new_past is not None:
            past = new_past
        next_tok = out.logits[:, -1, :].argmax(dim=-1).to(device)

    width = max((len(row) for row in collected), default=0)
    result = torch.full((batch_size, width), int(pad_token_id), dtype=torch.long, device=device)
    for row_idx, seq in enumerate(collected):
        if seq:
            result[row_idx, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return result


def _apply_row_stop_to_generated(
    generated: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_ids: set[int],
    pad_token_id: int,
    row_stop_fn: Callable[[int, list[int]], bool],
    row_stop_interval: int = 16,
) -> torch.Tensor:
    """Apply `row_stop_fn` post-hoc to a full canonical greedy generation tensor, mirroring
    `_greedy_generate_compacted` step-for-step in EOS handling, `row_stop_interval` cadence, callback order,
    right-padding, and width trimming (issue #1495)."""
    batch_size = int(generated.shape[0])
    device = generated.device
    max_steps = int(max_new_tokens)
    if max_steps <= 0 or batch_size == 0:
        return torch.empty((batch_size, 0), dtype=generated.dtype, device=device)
    avail_steps = min(max_steps, int(generated.shape[1]))
    rows_cpu = generated[:, :avail_steps].tolist()
    finished = [False] * batch_size
    collected: list[list[int]] = [[] for _ in range(batch_size)]
    check_interval = max(1, int(row_stop_interval))
    for step in range(avail_steps):
        for row in range(batch_size):
            if not finished[row]:
                tok = int(rows_cpu[row][step])
                collected[row].append(tok)
                if tok in eos_ids:
                    finished[row] = True
        if (step + 1) % check_interval == 0 and (step + 1) < avail_steps:
            for row in range(batch_size):
                if not finished[row] and row_stop_fn(row, collected[row]):
                    finished[row] = True
        if all(finished):
            break
    width = max((len(seq) for seq in collected), default=0)
    result = torch.full((batch_size, width), int(pad_token_id), dtype=generated.dtype, device=device)
    for row_idx, seq in enumerate(collected):
        if seq:
            result[row_idx, :len(seq)] = torch.tensor(seq, dtype=generated.dtype, device=device)
    return result


def _row_stop_takes_rendered(fn: Callable[..., bool]) -> bool:
    """Whether `row_stop_fn` accepts a 3rd `rendered_prompt` argument `(row_idx, token_ids, rendered)`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    try:
        sig.bind(0, [1], "prompt")
        return True
    except TypeError:
        return False


@torch.no_grad()
def generate_batches(model, tokenizer, prompts: list[str], *, max_new_tokens: int, batch_size: int, device,
                     pad_token_id: int | None, compact: bool | None = None,
                     deterministic_audit: bool = False,
                     row_stop_fn: Callable[..., bool] | None = None,
                     row_stop_interval: int = 16,
                     system_message: str | None = None) -> Iterator[Batch]:
    """Greedy generation over the prompts in bounded batches, in order, yielding each batch's generated ids.

    The prompt side is tokenized the way every inference path tokenizes a rendered prompt (`tokenize_rendered`), and
    left-padded so each row's generation starts at the same column.
    """
    from .base_reading import is_recording, is_replay
    from .extract.residuals import tokenize_rendered

    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    use_compact = resolve_compact(compact=compact, deterministic_audit=deterministic_audit)
    audit_active = bool(deterministic_audit) or is_deterministic_audit()
    # Per-row early stopping is strictly disabled under deterministic audit mode (issue #1194).
    effective_row_stop_fn = None if audit_active else row_stop_fn
    stop_takes_rendered = (
        _row_stop_takes_rendered(effective_row_stop_fn) if effective_row_stop_fn is not None else False
    )
    served = model if getattr(model, "served_generation", False) else None
    if served is not None and (deterministic_audit or (is_deterministic_audit() and compact is not True)):
        raise ValueError(
            "deterministic_audit cannot be enforced with served generation; "
            "run against a local model for fixed-width batching"
        )
    texts = render_prompts(tokenizer, prompts, system_message=system_message)
    if served is not None:
        if not texts:
            return
        # Submit all prompts to the server in one `complete()` call so the server's continuous batching is not
        # stalled at `batch_size` chunk boundaries by a single long generation (issue #1070). Yield in `batch_size`
        # slices to preserve the `Batch` contract for downstream readers.
        prompt_ids = tokenize_rendered(tokenizer, texts)["input_ids"]
        all_done = served.complete(prompt_ids, int(max_new_tokens), tokenizer)
        fill = pad_token_id if pad_token_id is not None else 0
        for start in range(0, len(texts), int(batch_size)):
            chunk = texts[start:start + int(batch_size)]
            done = all_done[start:start + int(batch_size)]
            width = max((len(c.ids) for c in done), default=0)
            generated = torch.full((len(done), width), int(fill), dtype=torch.long)
            for row, completion in enumerate(done):
                if completion.ids:
                    generated[row, :len(completion.ids)] = torch.tensor(completion.ids, dtype=torch.long)
            yield Batch(start=start, texts=chunk, generated=generated, completions=list(done))
        return
    is_base_recording = is_recording(model)
    is_base_replay = is_replay(model)
    for start in range(0, len(texts), int(batch_size)):
        chunk = texts[start:start + int(batch_size)]
        inputs = tokenize_rendered(tokenizer, chunk, return_tensors="pt", padding=True,
                                   padding_side="left").to(device)
        eos_ids = _eos_id_set(model, tokenizer) if use_compact else set()
        want_compacted_loop = use_compact and ((len(chunk) > 1 and bool(eos_ids)) or effective_row_stop_fn is not None)
        chunk_stop_fn = None
        if want_compacted_loop and effective_row_stop_fn is not None:
            # Memoize per-chunk `(local_idx, prefix)` decisions so that if `_greedy_generate_compacted` abandons
            # the compacted path mid-decode (e.g. `prepare_inputs_for_generation` drops the cache) after invoking
            # `row_stop_fn`, post-hoc fallback stopping reuses recorded decisions instead of invoking a stateful
            # callback twice (issue #1495).
            stop_decisions: dict[tuple[int, tuple[int, ...]], bool] = {}

            def chunk_stop_fn(
                local_idx: int,
                ids: list[int],
                _s=start,
                _c=chunk,
                _fn=effective_row_stop_fn,
                _takes_rendered=stop_takes_rendered,
                _memo=stop_decisions,
            ) -> bool:
                key = (local_idx, tuple(ids))
                cached = _memo.get(key)
                if cached is None:
                    cached = bool(
                        _fn(_s + local_idx, ids, _c[local_idx]) if _takes_rendered else _fn(_s + local_idx, ids)
                    )
                    _memo[key] = cached
                return cached
        # Resident models run `_greedy_generate_compacted` directly (including live `row_stop_fn` compaction).
        # `RecordingBase` runs `_greedy_generate_compacted` WITHOUT `row_stop_fn` (when multi-row with EOS) or
        # falls back to `.generate()` so `BaseReadings.generations` always keeps the full canonical non-stopped
        # base sequence under `_generate_key(gen_kwargs)`. `BaseReplay` replays that canonical sequence via
        # `.generate()`. When `chunk_stop_fn` is active on any `.generate()` / precomputed path, post-hoc stopping
        # mirrors `_greedy_generate_compacted` step-for-step so base continuations and stopper counters stay
        # identical across resident and precomputed reading modes (issue #1495).
        if want_compacted_loop and not is_base_replay and not is_base_recording:
            fill = _effective_pad_id(model, tokenizer, pad_token_id)
            stop_kw = (
                {"row_stop_fn": chunk_stop_fn, "row_stop_interval": int(row_stop_interval)}
                if chunk_stop_fn is not None else {}
            )
            generated = _greedy_generate_compacted(model, inputs, max_new_tokens=int(max_new_tokens),
                                                   eos_ids=eos_ids, pad_token_id=fill, **stop_kw)
            if generated is not None:
                yield Batch(start=start, texts=chunk, generated=generated)
                continue
        generated = None
        if is_base_recording and use_compact and len(chunk) > 1 and bool(eos_ids):
            fill = _effective_pad_id(model.wrapped, tokenizer, pad_token_id)
            generated = _greedy_generate_compacted(model.wrapped, inputs, max_new_tokens=int(max_new_tokens),
                                                   eos_ids=eos_ids, pad_token_id=fill)
            if generated is not None:
                with pinned_greedy(model) as config:
                    gen_kwargs = _greedy_generate_call_kwargs(
                        inputs, config, max_new_tokens=int(max_new_tokens), pad_token_id=pad_token_id,
                    )
                model.record_generation(gen_kwargs, torch.cat([inputs["input_ids"], generated], dim=1))
        if generated is None:
            # the model's own logits processing is pinned for the call (issue #844)
            with pinned_greedy(model) as config:
                gen_kwargs = _greedy_generate_call_kwargs(
                    inputs, config, max_new_tokens=int(max_new_tokens), pad_token_id=pad_token_id,
                )
                out = model.generate(**gen_kwargs)
            generated = out[:, inputs["input_ids"].shape[1]:]
        if chunk_stop_fn is not None:
            fill = _effective_pad_id(model.wrapped if is_base_recording else model, tokenizer, pad_token_id)
            generated = _apply_row_stop_to_generated(
                generated,
                max_new_tokens=int(max_new_tokens),
                eos_ids=eos_ids,
                pad_token_id=fill,
                row_stop_fn=chunk_stop_fn,
                row_stop_interval=int(row_stop_interval),
            )
        yield Batch(start=start, texts=chunk, generated=generated)


def sampling_filters(model, temperature: float, top_p: float) -> dict:
    """The filters the generation actually ran with (issue #147, review round 1).

    A model that carries a generation config puts its own values for the filters this call did not name, so a
    record that names only temperature and top_p cannot describe the distribution the draws came from. The values
    the model put are named as the model's, not as the call's choice.
    """
    config = getattr(model, "generation_config", None) or {}

    def read(name: str):
        if isinstance(config, dict):
            return config.get(name)
        return getattr(config, name, None)

    # The filters `model.generate` applies when the config puts them and this call does not put its own. The
    # three the call names on every draw (do_sample, temperature, top_p) are this call's values, so a config that
    # carries `do_sample=False` is not read as the path the draws came through (issue #147, review round 3).
    carried = {name: read(name) for name in ("top_k", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff",
                                             "repetition_penalty")}
    overrode = {name: read(name) for name in ("do_sample", "temperature", "top_p") if read(name) is not None}
    return {
        "temperature": temperature,
        "top_p": top_p,
        "do_sample": True,
        "filters_from_the_model_config": {k: v for k, v in carried.items() if v is not None},
        "model_values_this_call_overrode": overrode,
        "named_by": {
            "temperature": f"the value this call put ({temperature})",
            "top_p": f"the value this call put ({top_p})",
            "do_sample": ("the path this call put (True). The value the model's generation config carried is "
                          "named below as what this call did not read"),
            "other": ("every other filter named here is the value the generation config the model carries put; "
                      "this call named nothing for it, so the record keeps it as the model's value (issue #147, "
                      "review round 2)"),
        },
        "why": ("the draws are read on the distribution these filters make. A filter the model carries and this "
                "call did not name is not the call's choice, so a record that names only temperature and top_p "
                "cannot describe the distribution that produced the draws (issue #147, review round 1, round 2, "
                "round 3)"),
    }


@torch.no_grad()
def generate_sampled_draws(model, tokenizer, prompts: list[str], *, max_new_tokens: int, batch_size: int, device,
                           pad_token_id: int | None, repeats: int, temperature: float, top_p: float,
                           seed: int | None = None, system_message: str | None = None) -> list[list[str]]:
    """The draws the sampling reading is made on: `repeats` generations per prompt, in the order the prompts were
    put (issue #147).

    Each draw is a separate generation pass, so an item's draws stay with the item. The generator is seeded only
    when the run names a seed: without one the second call makes different draws, and the record says so.
    """
    from .evaluate.decode import decode_generations
    from .extract.residuals import tokenize_rendered

    if int(repeats) < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    if seed is not None:
        torch.manual_seed(int(seed))
    texts = render_prompts(tokenizer, prompts, system_message=system_message)
    draws: list[list[str]] = [[] for _ in prompts]
    for _ in range(int(repeats)):
        for start in range(0, len(texts), int(batch_size)):
            chunk = texts[start:start + int(batch_size)]
            inputs = tokenize_rendered(tokenizer, chunk, return_tensors="pt", padding=True,
                                       padding_side="left").to(device)
            out = model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=True,
                                 temperature=float(temperature), top_p=float(top_p), pad_token_id=pad_token_id)
            generated = out[:, inputs["input_ids"].shape[1]:]
            for offset, text in enumerate(decode_generations(tokenizer, generated, chunk)):
                draws[start + offset].append(text)
    return draws


def generate_responses(model, tokenizer, prompts: list[str], *, max_new_tokens: int, batch_size: int, device,
                       pad_token_id: int | None, compact: bool | None = None,
                       deterministic_audit: bool = False,
                       row_stop_fn: Callable[..., bool] | None = None,
                       row_stop_interval: int = 16,
                       system_message: str | None = None) -> Generation:
    """The decoded greedy responses, with the conditions they were read on.

    The think tags are kept and an open think block the prompt left is put back (issue #251).
    """
    from .evaluate.decode import decode_generations

    is_served = bool(getattr(model, "served_generation", False))
    provenance = generation_provenance(batch_size=int(batch_size), compact=compact,
                                       deterministic_audit=deterministic_audit, served=is_served)
    responses: list[str] = []
    generated_ids: list[list[int]] = []
    served_rows: list[dict[str, Any]] = []
    for batch in generate_batches(model, tokenizer, prompts, max_new_tokens=max_new_tokens,
                                  batch_size=batch_size, device=device, pad_token_id=pad_token_id,
                                  compact=compact, deterministic_audit=deterministic_audit,
                                  row_stop_fn=row_stop_fn, row_stop_interval=row_stop_interval,
                                  system_message=system_message):
        responses.extend(decode_generations(tokenizer, batch.generated, batch.texts))
        generated_ids.extend([int(t) for t in row.tolist()] for row in batch.generated)
        served_rows.extend({"ids_from": c.ids_from, "text": getattr(c, "text", None)}
                           for c in (batch.completions or []))
    return Generation(responses=responses, max_new_tokens=int(max_new_tokens), device=str(device),
                      pad_token_id=pad_token_id, batch_size=int(batch_size), generated_ids=generated_ids,
                      served_rows=served_rows, pinned=greedy_config(model)[1], provenance=provenance)


# ---------------------------------------------------------------------------
# Log-Scored Structural Divergence Early Stopping for Active-Row Compaction
# (issue #1408)
# ---------------------------------------------------------------------------

DEFAULT_MAX_CONSECUTIVE_WHITESPACE = 1000
DEFAULT_EMPTY_THINK_MIN_TAIL_CHARS = 16
_EMPTY_THINK_BLOCK_RE = re.compile(
    r"(?:<(think|thinking|thought)>\s*</\1>|<\|thinking\|>\s*<\|/thinking\|>)",
    re.IGNORECASE,
)
_JSON_FENCE_PREFIX_RE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)


@dataclass
class StructuralEarlyStopConfig:
    """Log-scored structural divergence rules for Active-Row Compaction early stopping (issue #1408).

    Motivated by structured-output run-log analysis (issue #1408; target-domain capture/FP rates should be
    calibrated on historical logs via ``score_early_stop_rules_on_logs``):
      1. ``max_consecutive_whitespace`` (default 1000): stops a row when contiguous whitespace strictly exceeds
         the threshold (``>= max_consecutive_whitespace + 1`` chars).
      2. ``stop_on_empty_think_non_json`` (default False; opt-in for structured-JSON tasks): stops a row when an
         explicitly closed empty think block (e.g. ``<think></think>``) is followed by a non-JSON tail of at
         least ``min_empty_think_tail_chars`` chars. Kept opt-in so non-JSON prose models emitting empty think
         tags (e.g. `/no_think` mode) are never falsely stopped.
      3. Optional ``lexical_diversity_threshold`` (default None, e.g. 0.10): stops a row once at least
         ``lexical_min_tokens`` words have been emitted with MATTR ``< lexical_diversity_threshold``.
    """

    max_consecutive_whitespace: int | None = DEFAULT_MAX_CONSECUTIVE_WHITESPACE
    stop_on_empty_think_non_json: bool = False
    min_empty_think_tail_chars: int = DEFAULT_EMPTY_THINK_MIN_TAIL_CHARS
    lexical_diversity_threshold: float | None = None
    lexical_min_tokens: int = 48

    def validate(self) -> None:
        if self.max_consecutive_whitespace is not None and (
            isinstance(self.max_consecutive_whitespace, bool) or int(self.max_consecutive_whitespace) < 1
        ):
            raise ValueError(
                f"max_consecutive_whitespace must be None or int >= 1, got {self.max_consecutive_whitespace!r} (#1408)"
            )
        if isinstance(self.min_empty_think_tail_chars, bool) or int(self.min_empty_think_tail_chars) < 1:
            raise ValueError(
                f"min_empty_think_tail_chars must be int >= 1, got {self.min_empty_think_tail_chars!r} (#1408)"
            )
        if self.lexical_diversity_threshold is not None and (
            isinstance(self.lexical_diversity_threshold, bool)
            or not isinstance(self.lexical_diversity_threshold, (int, float))
            or not math.isfinite(float(self.lexical_diversity_threshold))
            or not (0.0 < float(self.lexical_diversity_threshold) <= 1.0)
        ):
            raise ValueError(
                "lexical_diversity_threshold must be None or in (0, 1], "
                f"got {self.lexical_diversity_threshold!r} (#1408)"
            )
        if isinstance(self.lexical_min_tokens, bool) or int(self.lexical_min_tokens) < 1:
            raise ValueError(
                f"lexical_min_tokens must be int >= 1, got {self.lexical_min_tokens!r} (#1408)"
            )


def _tail_looks_like_json(tail: str) -> bool:
    stripped = tail.lstrip()
    if not stripped:
        return True
    if stripped[0] in ("{", "["):
        return True
    if stripped.startswith("```"):
        after_fence = _JSON_FENCE_PREFIX_RE.sub("", stripped, count=1)
        if not after_fence or after_fence[0] in ("{", "["):
            return True
    return False


def check_structural_divergence(
    text: str,
    config: StructuralEarlyStopConfig | None = None,
) -> str | None:
    """Return the matched structural divergence rule name for ``text``, or ``None`` (issue #1408)."""
    cfg = StructuralEarlyStopConfig() if config is None else config
    cfg.validate()
    if not text:
        return None
    if cfg.max_consecutive_whitespace is not None:
        ws_limit = int(cfg.max_consecutive_whitespace)
        if re.search(rf"\s{{{ws_limit + 1},}}", text):
            return "excessive_whitespace"
    if cfg.stop_on_empty_think_non_json:
        match = _EMPTY_THINK_BLOCK_RE.search(text)
        if match is not None:
            tail = text[match.end():].lstrip()
            if len(tail) >= int(cfg.min_empty_think_tail_chars) and not _tail_looks_like_json(tail):
                return "empty_think_non_json"
    if cfg.lexical_diversity_threshold is not None:
        from .evaluate.degenerate import DEFAULT_LEXICAL_WINDOW, lexical_diversity

        lex = lexical_diversity(text, min_tokens=int(cfg.lexical_min_tokens), window=DEFAULT_LEXICAL_WINDOW)
        if lex is not None and lex < float(cfg.lexical_diversity_threshold):
            return "low_lexical_diversity"
    return None


def make_structural_divergence_row_stopper(
    tokenizer,
    *,
    config: StructuralEarlyStopConfig | None = None,
    base_stopper: Callable[..., bool] | None = None,
    stats: dict[str, int] | None = None,
) -> Callable[[int, list[int], str], bool]:
    """Build an Active-Row Compaction ``row_stop_fn(row_idx, token_ids, rendered_prompt='') -> bool`` applying
    structural divergence early-stop rules (and optionally chaining ``base_stopper``; issue #1408)."""
    from .evaluate.decode import decode_generations

    cfg = StructuralEarlyStopConfig() if config is None else config
    cfg.validate()
    counters = stats if stats is not None else {}
    for k in ("excessive_whitespace", "empty_think_non_json", "low_lexical_diversity", "base_stopper", "total_stopped"):
        counters.setdefault(k, 0)
    base_takes_rendered = _row_stop_takes_rendered(base_stopper) if base_stopper is not None else False

    def _row_stop(row_idx: int, token_ids: list[int], rendered_prompt: str = "") -> bool:
        if not token_ids:
            return False
        decoded = decode_generations(tokenizer, [token_ids], [rendered_prompt])[0]
        rule = check_structural_divergence(decoded, cfg)
        if rule is not None:
            counters[rule] = counters.get(rule, 0) + 1
            counters["total_stopped"] = counters.get("total_stopped", 0) + 1
            return True
        if base_stopper is not None:
            hit = bool(base_stopper(row_idx, token_ids, rendered_prompt) if base_takes_rendered
                       else base_stopper(row_idx, token_ids))
            if hit:
                counters["base_stopper"] = counters.get("base_stopper", 0) + 1
                counters["total_stopped"] = counters.get("total_stopped", 0) + 1
                return True
        return False

    return _row_stop


def _load_early_stop_log_records(records: Sequence[Mapping[str, Any]] | str | Path) -> list[dict[str, Any]]:
    if isinstance(records, (str, Path)):
        path = Path(records)
        loaded: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"log line {line_no} in {path} is not a JSON object (issue #1408)")
                loaded.append(obj)
        return loaded
    return [dict(r) for r in records]


def _eval_single_early_stop_rule(
    text: str,
    rule: StructuralEarlyStopConfig | Callable[[str], str | bool | None],
    *,
    prefix_step_chars: int | None = None,
) -> tuple[str | None, int]:
    """Evaluate a rule on ``text`` (or streaming prefixes when ``prefix_step_chars`` is set).
    Returns ``(triggered_rule_name_or_None, stop_char_offset)``."""
    def _check(s: str) -> str | None:
        if isinstance(rule, StructuralEarlyStopConfig):
            return check_structural_divergence(s, rule)
        res = rule(s)
        if not res:
            return None
        return res if isinstance(res, str) else "custom_rule"

    if prefix_step_chars is not None and len(text) > 0:
        step = max(1, int(prefix_step_chars))
        pos = step
        while pos < len(text):
            hit = _check(text[:pos])
            if hit is not None:
                return hit, pos
            pos += step
    hit = _check(text)
    return hit, len(text)


def score_early_stop_rules_on_logs(
    records: Sequence[Mapping[str, Any]] | str | Path,
    *,
    config: StructuralEarlyStopConfig | None = None,
    rule_fn: Callable[[str], str | bool | None] | None = None,
    compare_rules: Mapping[str, StructuralEarlyStopConfig | Callable[[str], str | bool | None]] | None = None,
    text_key: str = "response",
    label_key: str = "is_divergent",
    max_false_positive_rate: float = 0.01,
    prefix_step_chars: int | None = None,
) -> dict[str, Any]:
    """Score structural divergence early-stop rules on historical run logs for capture rate and false-positive rate
    (issue #1408).

    Accepts either an in-memory sequence of log dicts or a path to a JSONL log file. Each record's ground-truth
    divergence boolean is read from ``label_key`` when present and non-None, else derived via ``is_degenerate``.
    When ``compare_rules`` is provided, scores every named candidate rule on the exact same log set and selects
    the highest-capture rule satisfying ``false_positive_rate <= max_false_positive_rate``.
    """
    from .evaluate.degenerate import is_degenerate

    if (
        isinstance(max_false_positive_rate, bool)
        or not isinstance(max_false_positive_rate, (int, float))
        or not math.isfinite(float(max_false_positive_rate))
        or not (0.0 <= float(max_false_positive_rate) <= 1.0)
    ):
        raise ValueError(
            f"max_false_positive_rate must be in [0, 1], got {max_false_positive_rate!r} (issue #1408)"
        )
    if prefix_step_chars is not None and (isinstance(prefix_step_chars, bool) or int(prefix_step_chars) < 1):
        raise ValueError(f"prefix_step_chars must be None or int >= 1, got {prefix_step_chars!r} (issue #1408)")

    rows = _load_early_stop_log_records(records)
    texts: list[str] = []
    truths: list[bool] = []
    explicit_labels = 0
    inferred_labels = 0
    for rec in rows:
        txt = rec.get(text_key)
        if txt is None and text_key != "text":
            txt = rec.get("text")
        txt_str = "" if txt is None else str(txt)
        texts.append(txt_str)
        raw_lbl = rec.get(label_key)
        if raw_lbl is None:
            truths.append(bool(is_degenerate(txt_str)))
            inferred_labels += 1
        else:
            truths.append(bool(raw_lbl))
            explicit_labels += 1

    def _score_one(rule_obj: StructuralEarlyStopConfig | Callable[[str], str | bool | None]) -> dict[str, Any]:
        if isinstance(rule_obj, StructuralEarlyStopConfig):
            rule_obj.validate()
        tp = fp = fn = tn = 0
        by_rule: dict[str, int] = {}
        total_chars = 0
        saved_chars = 0
        for txt, is_div in zip(texts, truths):
            total_chars += len(txt)
            hit, stop_offset = _eval_single_early_stop_rule(txt, rule_obj, prefix_step_chars=prefix_step_chars)
            triggered = hit is not None
            if triggered:
                by_rule[hit] = by_rule.get(hit, 0) + 1
                saved_chars += max(0, len(txt) - stop_offset)
            if is_div and triggered:
                tp += 1
            elif is_div and not triggered:
                fn += 1
            elif not is_div and triggered:
                fp += 1
            else:
                tn += 1
        div_total = tp + fn
        norm_total = fp + tn
        capture_rate = (tp / div_total) if div_total > 0 else None
        fp_rate = (fp / norm_total) if norm_total > 0 else None
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
        passes_fp = bool(fp_rate is None or fp_rate <= float(max_false_positive_rate))
        return {
            "total_records": len(texts),
            "divergent_total": div_total,
            "normal_total": norm_total,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "capture_rate": (round(capture_rate, 6) if capture_rate is not None else None),
            "false_positive_rate": (round(fp_rate, 6) if fp_rate is not None else None),
            "precision": (round(precision, 6) if precision is not None else None),
            "max_false_positive_rate": float(max_false_positive_rate),
            "passes_fp_guard": passes_fp,
            "triggered_by_rule": dict(sorted(by_rule.items())),
            "estimated_chars_saved_ratio": (
                round(saved_chars / total_chars, 6) if total_chars > 0 and prefix_step_chars is not None else None
            ),
        }

    primary_rule: StructuralEarlyStopConfig | Callable[[str], str | bool | None] = (
        rule_fn if rule_fn is not None else (config if config is not None else StructuralEarlyStopConfig())
    )
    out = _score_one(primary_rule)
    out["label_source"] = (
        "explicit"
        if inferred_labels == 0
        else ("inferred_is_degenerate" if explicit_labels == 0 else "mixed")
    )
    out["prefix_step_chars"] = (int(prefix_step_chars) if prefix_step_chars is not None else None)

    if compare_rules is not None:
        comparison: dict[str, dict[str, Any]] = {}
        for name, cand_rule in compare_rules.items():
            comparison[str(name)] = _score_one(cand_rule)
        passing = [
            (name, res)
            for name, res in comparison.items()
            if res["passes_fp_guard"] and res["capture_rate"] is not None
        ]
        recommended = (
            max(
                passing,
                key=lambda item: (
                    float(item[1]["capture_rate"]),
                    -float(item[1]["false_positive_rate"] or 0.0),
                ),
            )[0]
            if passing
            else None
        )
        out["comparison"] = comparison
        out["recommended_rule"] = recommended

    return out
