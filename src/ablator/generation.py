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
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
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


def _prefill_logits_kwarg(model) -> dict[str, int]:
    """Request only the final prompt token's logits on prefill when supported, matching `model.generate`
    (PR #1097 review round 4)."""
    fn = getattr(model, "forward", None)
    if fn is None:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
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
    """Whether `model.forward` accepts a `position_ids` keyword argument (e.g. BLOOM does not; PR #1097 round 2)."""
    fn = getattr(model, "forward", None)
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if "position_ids" in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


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
    MoE routing (issues #1073, #1187, #1194).

    `row_stop_fn(row_idx, collected_token_ids)` is evaluated every `row_stop_interval` decode steps on each
    unfinished active row; returning True marks the row finished and immediately compacts it out on the next step.

    Returns None when the model is not callable or returns no cache, signalling the caller to fall back to
    `model.generate` (PR #1097 review round 1).
    """
    if not callable(model):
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
    attn_mask = inputs.get("attention_mask")
    prefill_inputs = dict(inputs)
    position_ids = None
    if attn_mask is not None and "position_ids" not in prefill_inputs and _accepts_position_ids(model):
        position_ids = (attn_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        prefill_inputs["position_ids"] = position_ids
    elif "position_ids" in prefill_inputs:
        position_ids = prefill_inputs["position_ids"]
    extra_forward_kw: dict[str, Any] = {}
    fn = getattr(model, "forward", None)
    if fn is not None:
        try:
            fparams = inspect.signature(fn).parameters
            if "return_dict" in fparams or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in fparams.values()):
                extra_forward_kw["return_dict"] = True
        except (TypeError, ValueError):
            pass
    out = model(**prefill_inputs, use_cache=True, **extra_forward_kw, **_prefill_logits_kwarg(model))
    past = getattr(out, "past_key_values", None)
    if past is None:
        return None
    next_tok = out.logits[:, -1, :].argmax(dim=-1)
    can_compact = _can_compact_cache(past, batch_size)
    next_pos = (position_ids[:, -1:] + 1) if position_ids is not None else None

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
                keep_t = torch.tensor(keep, dtype=torch.long, device=next_tok.device)
                past = _compact_cache(past, keep, next_tok.device)
                next_tok = next_tok[keep_t]
                if attn_mask is not None:
                    attn_mask = attn_mask[keep_t]
                if next_pos is not None:
                    next_pos = next_pos[keep_t]
                active = [active[pos] for pos in keep]
        if attn_mask is not None:
            attn_mask = torch.cat(
                [attn_mask, torch.ones((len(active), 1), dtype=attn_mask.dtype, device=attn_mask.device)], dim=1)
        call_inputs: dict[str, Any] = {"input_ids": next_tok.unsqueeze(1), "past_key_values": past, "use_cache": True}
        if attn_mask is not None:
            call_inputs["attention_mask"] = attn_mask
        if next_pos is not None:
            call_inputs["position_ids"] = next_pos
            next_pos = next_pos + 1
        out = model(**call_inputs, **extra_forward_kw)
        past = getattr(out, "past_key_values", past)
        next_tok = out.logits[:, -1, :].argmax(dim=-1)

    width = max((len(row) for row in collected), default=0)
    result = torch.full((batch_size, width), int(pad_token_id), dtype=torch.long, device=device)
    for row_idx, seq in enumerate(collected):
        if seq:
            result[row_idx, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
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
    for start in range(0, len(texts), int(batch_size)):
        chunk = texts[start:start + int(batch_size)]
        inputs = tokenize_rendered(tokenizer, chunk, return_tensors="pt", padding=True,
                                   padding_side="left").to(device)
        eos_ids = _eos_id_set(model, tokenizer) if use_compact else set()
        want_compacted_loop = use_compact and ((len(chunk) > 1 and bool(eos_ids)) or effective_row_stop_fn is not None)
        if want_compacted_loop:
            fill = _effective_pad_id(model, tokenizer, pad_token_id)
            chunk_stop_fn = None
            if effective_row_stop_fn is not None:
                if stop_takes_rendered:
                    def chunk_stop_fn(local_idx: int, ids: list[int], _s=start, _c=chunk, _fn=effective_row_stop_fn):
                        return bool(_fn(_s + local_idx, ids, _c[local_idx]))
                else:
                    def chunk_stop_fn(local_idx: int, ids: list[int], _s=start, _fn=effective_row_stop_fn):
                        return bool(_fn(_s + local_idx, ids))
            stop_kw = (
                {"row_stop_fn": chunk_stop_fn, "row_stop_interval": int(row_stop_interval)}
                if chunk_stop_fn is not None else {}
            )
            generated = _greedy_generate_compacted(model, inputs, max_new_tokens=int(max_new_tokens),
                                                   eos_ids=eos_ids, pad_token_id=fill, **stop_kw)
            if generated is not None:
                yield Batch(start=start, texts=chunk, generated=generated)
                continue
        # the model's own logits processing is pinned for the call (issue #844)
        with pinned_greedy(model) as config:
            if config is None:
                out = model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False,
                                     pad_token_id=pad_token_id)
            else:
                # Handed as one config, so generate does not fall back to generation values a legacy model config
                # carries, and the call's own values travel with the pinned ones (review round 2).
                call = copy.deepcopy(config)
                call.max_new_tokens, call.do_sample, call.pad_token_id = int(max_new_tokens), False, pad_token_id
                out = model.generate(**inputs, generation_config=call)
        yield Batch(start=start, texts=chunk, generated=out[:, inputs["input_ids"].shape[1]:])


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
