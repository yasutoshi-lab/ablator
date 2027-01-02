"""Residual-stream collection: per-layer hidden states at the final token position.

Architecture-agnostic: uses `output_hidden_states=True`, so any model exposing hidden states works, including
MoE models whose shared expert the edit reaches (issue #135). A model that keeps more than one residual stream
per layer is not covered: the direction is read on one stream, and the record cannot name which stream the model
averaged into the hidden state the collection reads.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable

import torch

def forward_no_cache_kwargs(model, *, keep_last_logit: bool = True) -> dict:
    """Extra kwargs for forward-only calls: disable KV cache and keep only the final-position logit when the
    model's `forward` explicitly accepts those parameters (issue #1069, PR #1093 review round 1)."""
    out: dict = {}
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError, AttributeError):
        params = {}
    if "use_cache" in params:
        out["use_cache"] = False
    if keep_last_logit:
        if "logits_to_keep" in params:
            out["logits_to_keep"] = 1
        elif "num_logits_to_keep" in params:
            out["num_logits_to_keep"] = 1
    return out

from ..provenance import real_device
from ..data import PromptSet


def render_pair(tokenizer, prompt: str, *, chat_template_kwargs: dict[str, Any] | None = None) -> tuple[str, str]:
    """The item as the model is handed it, rendered twice: without the generation prompt and with it (issue #100).

    The first render ends where the user turn ends, which is the end-of-turn marker the template wrote rather than
    the last word of the content. The second ends where the model begins generating. A tokenizer with no chat
    template writes the prompt as it is, so the two renders are the same text and the two positions are one place.
    """
    from ..chat_template import (
        active_system_message,
        apply_chat_template,
        has_chat_template,
        resolve_chat_template_kwargs,
        validate_chat_template_kwargs,
    )

    effective = resolve_chat_template_kwargs(chat_template_kwargs)
    effective_sys = active_system_message()
    messages = [{"role": "user", "content": prompt}]
    if has_chat_template(tokenizer):
        return (apply_chat_template(tokenizer, messages, tokenize=False, add_generation_prompt=False,
                                    chat_template_kwargs=effective, system_message=effective_sys),
                apply_chat_template(tokenizer, messages, tokenize=False, add_generation_prompt=True,
                                    chat_template_kwargs=effective, system_message=effective_sys))
    if effective:
        validate_chat_template_kwargs(tokenizer, effective)
    if effective_sys:
        raise ValueError(
            "tokenizer has no chat_template, so system message for reasoning effort cannot be applied (issue #621)"
        )
    return prompt, prompt


def build_texts(tokenizer, prompts: list[str]) -> list[str]:
    """The texts as the model is handed them: the chat template when the tokenizer has one, otherwise raw.

    The residual collector and the position probe have to read the same shape, or the token index the probe names
    is not the index the model saw (docs/evaluation.md 3.2 [1], issue #100).
    """
    return [render_pair(tokenizer, prompt)[1] for prompt in prompts]


def _pack_token_id_rows(
    tokenizer,
    rows: list[list[int]],
    *,
    is_single: bool,
    padding: Any = False,
    padding_side: str | None = None,
    truncation: Any = False,
    max_length: int | None = None,
    return_tensors: str | None = None,
):
    """Format exact segment-encoded token ID lists identically to `tokenizer(texts, ...)` (issue #1401)."""
    from ..generation import pad_id_for

    processed = [list(row) for row in rows]
    if truncation and max_length is not None:
        cap = int(max_length)
        processed = [row[:cap] for row in processed]

    do_pad = bool(padding) and padding not in ("do_not_pad",)
    if do_pad:
        pad_id = pad_id_for(tokenizer)
        pad_id = 0 if pad_id is None else int(pad_id)
        side = padding_side or getattr(tokenizer, "padding_side", None) or "right"
        if padding == "max_length" and max_length is not None:
            width = int(max_length)
        else:
            width = max((len(row) for row in processed), default=0)
        padded_ids: list[list[int]] = []
        padded_masks: list[list[int]] = []
        for row in processed:
            pad_len = max(0, width - len(row))
            if side == "left":
                padded_ids.append([pad_id] * pad_len + row)
                padded_masks.append([0] * pad_len + [1] * len(row))
            else:
                padded_ids.append(row + [pad_id] * pad_len)
                padded_masks.append([1] * len(row) + [0] * pad_len)
        out_ids: Any = padded_ids
        out_masks: Any = padded_masks
    else:
        out_ids = processed
        out_masks = [[1] * len(row) for row in processed]

    if return_tensors == "pt":
        data: dict[str, Any] = {
            "input_ids": torch.tensor(out_ids, dtype=torch.long),
            "attention_mask": torch.tensor(out_masks, dtype=torch.long),
        }
    elif is_single:
        data = {
            "input_ids": out_ids[0] if out_ids else [],
            "attention_mask": out_masks[0] if out_masks else [],
        }
    else:
        data = {"input_ids": out_ids, "attention_mask": out_masks}

    try:
        from transformers.tokenization_utils_base import BatchEncoding

        return BatchEncoding(data)
    except ImportError:
        return data


def tokenize_rendered(tokenizer, texts, **kwargs):
    """The texts `render_pair` wrote, as the token ids the model reads (issue #269, #1401).

    A chat template writes the special tokens the model expects itself (Llama-3's `<|begin_of_text|>`, Gemma's
    `<bos>`), so a rendered text is tokenized without the tokenizer adding its own: adding them puts a second BOS
    in front of the turn. For Python segment-based chat encoders (e.g. `Qwen4Tokenizer`), cached exact token IDs
    from `apply_chat_template(..., tokenize=True)` are returned directly so special-looking substrings inside user
    content are never re-tokenized as control tokens. A tokenizer with no template hands the raw prompt over, and
    that one takes the tokenizer's special tokens as before.
    """
    from ..chat_template import has_chat_template, has_python_chat_template, lookup_python_chat_tokens

    if has_python_chat_template(tokenizer):
        supported_keys = {"padding", "padding_side", "truncation", "max_length", "return_tensors", "add_special_tokens"}
        extra_keys = set(kwargs) - supported_keys
        if extra_keys:
            raise RuntimeError(
                f"tokenize_rendered on Python chat encoder {type(tokenizer).__name__} received unsupported "
                f"tokenization kwargs {sorted(extra_keys)}; refusing to fall back to flat string tokenization "
                "(issue #1401)"
            )
        is_single = isinstance(texts, str)
        items = [texts] if is_single else list(texts)
        if not items or not all(isinstance(t, str) for t in items):
            raise RuntimeError(
                f"tokenize_rendered on Python chat encoder {type(tokenizer).__name__} requires non-empty "
                "EncodedChatText string(s) (issue #1401)"
            )
        resolved: list[list[int]] = []
        for idx, item in enumerate(items):
            ids = lookup_python_chat_tokens(tokenizer, item)
            if ids is None:
                raise RuntimeError(
                    f"tokenize_rendered on Python chat encoder {type(tokenizer).__name__} received a plain string "
                    f"at index {idx} without attached segment-encoded token IDs; render prompts via "
                    "apply_chat_template / render_user_prompt (and append_control_suffix for suffixes) so user text "
                    "cannot be re-tokenized as control tokens (issue #1401)"
                )
            resolved.append(ids)
        return _pack_token_id_rows(
            tokenizer,
            resolved,
            is_single=is_single,
            padding=kwargs.get("padding", False),
            padding_side=kwargs.get("padding_side"),
            truncation=kwargs.get("truncation", False),
            max_length=kwargs.get("max_length"),
            return_tensors=kwargs.get("return_tensors"),
        )
    if has_chat_template(tokenizer):
        return tokenizer(texts, add_special_tokens=False, **kwargs)
    return tokenizer(texts, **kwargs)


def _build_inputs(tokenizer, prompts: list[str], device: str):
    """Apply the chat template when available; fall back to raw prompts."""
    return tokenize_rendered(tokenizer, build_texts(tokenizer, prompts), return_tensors="pt", padding=True,
                             padding_side="left").to(device)


FINAL_NORM_NAMES = ("norm", "ln_f", "final_layernorm", "final_layer_norm")


def final_norm_module(model):
    """The norm the model puts the last residual through before the head, or None (issue #382).

    A causal LM holds it on its decoder (`model.model.norm`), GPT-2 on its transformer (`transformer.ln_f`), a
    multimodal model on its language model; the model itself is read first, so a model that names it at the top
    level is read as it puts it.
    """
    decoder = model.get_decoder() if callable(getattr(model, "get_decoder", None)) else None
    inner = getattr(model, "model", None)
    for holder in (model, decoder, inner, getattr(inner, "language_model", None), getattr(model, "transformer", None)):
        if holder is None:
            continue
        for name in FINAL_NORM_NAMES:
            norm = getattr(holder, name, None)
            if norm is not None:
                return norm
    return None


def _expected_final_norm_calls(model) -> int:
    """Expected number of times `final_norm` runs in one forward pass (issue #1387).

    Standard decoders run `final_norm` once. Looped Transformers (e.g. Nanbeige4.3-3B with `num_loops=2` and
    `skip_loop_final_norm=False`) apply `final_norm` at the end of every loop while returning the final loop's
    `hidden_states`, so `captured[-1]` aligns with `outputs.hidden_states[-1]`.
    """
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "get_text_config"):
        try:
            cfg = cfg.get_text_config()
        except Exception:  # noqa: BLE001
            pass
    if cfg is None or bool(getattr(cfg, "skip_loop_final_norm", False)):
        return 1
    loop_weights = getattr(cfg, "loop_loss_weights", None)
    if isinstance(loop_weights, (list, tuple)) and len(loop_weights) > 0:
        return len(loop_weights) + 1
    num_loops = getattr(cfg, "num_loops", None)
    if isinstance(num_loops, int) and not isinstance(num_loops, bool) and num_loops >= 1:
        return num_loops
    return 1


@torch.no_grad()
def collect_hidden_states(
    model,
    tokenizer,
    prompt_set: PromptSet,
    *,
    batch_size: int = 8,
    device: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    last_row_before_norm: bool = False,
    token_offset: int = -1,
) -> torch.Tensor:
    """Collect per-layer residual vectors at the requested negative ``token_offset`` (default ``-1``).

    Returns a tensor of shape (num_layers + 1, num_prompts, hidden_size):
    index l < L is the residual stream entering layer l (hidden_states[l][..., token_offset, :]). Index L is what
    transformers puts last in `hidden_states`: the state after the final norm, not a residual (issue #249,
    issue #382). `last_row_before_norm` puts the residual the final norm reads there instead, taken by a hook on
    the input of that norm, so it does not depend on where the model keeps its decoder layers (PR #420 review
    round 2). ``token_offset`` must be a negative int (e.g. ``-1`` for final token, ``-2`` for Llama refusal peak
    selected by HaRD Eq.1; issue #1407); because batching uses left-padding, valid tokens are right-aligned and
    every prompt's valid length is verified to be ``>= -token_offset``.
    """
    if isinstance(token_offset, bool) or not isinstance(token_offset, int) or token_offset >= 0:
        raise ValueError(f"token_offset must be a negative int (e.g. -1, -2), got {token_offset!r} (issue #1407)")
    min_valid_len = -int(token_offset)
    device = device or real_device(model)
    prompts = prompt_set.prompts
    all_states: list[torch.Tensor] = []
    captured: list[torch.Tensor] = []
    handle = None
    from contextlib import nullcontext
    from .mhc import capture_gated_residual_hidden_states, gated_residual_hc_structure

    gated_hc = gated_residual_hc_structure(model)
    if last_row_before_norm:
        if gated_hc is not None:
            raise ValueError(
                f"the model contracts {gated_hc['streams']} residual streams through "
                f"{gated_hc['final_mixer_path']} ({gated_hc['stream_width']} -> {gated_hc['hidden']}) "
                "and puts no diagonal final norm on width hidden_size, so last_row_before_norm cannot be read "
                "(issue #382, issue #1401)"
            )
        norm = final_norm_module(model)
        if norm is None:
            raise ValueError("the model puts no final norm under a name the run reads "
                             f"({', '.join(FINAL_NORM_NAMES)}), so the residual it reads cannot be taken (issue #382)")

        def keep(module, args):
            t = args[0]
            if int(t.shape[1]) < min_valid_len:
                raise ValueError(
                    f"sequence length {int(t.shape[1])} is shorter than required -token_offset={min_valid_len} "
                    "(issue #1407)"
                )
            captured.append(t[:, token_offset, :])

        handle = norm.register_forward_pre_hook(keep)

    try:
        fwd_kw = forward_no_cache_kwargs(model)
        hc_cm = capture_gated_residual_hidden_states(model) if gated_hc is not None else nullcontext()
        with hc_cm as hc_capture:
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                inputs = _build_inputs(tokenizer, batch, device)
                attn_mask = inputs.get("attention_mask") if hasattr(inputs, "get") else None
                if torch.is_tensor(attn_mask) and attn_mask.dim() == 2:
                    row_lens = attn_mask.to(torch.long).sum(dim=-1)
                    if bool((row_lens < min_valid_len).any()):
                        shortest = int(row_lens.min().item())
                        raise ValueError(
                            f"prompt sequence has only {shortest} valid token(s), shorter than required "
                            f"-token_offset={min_valid_len} (issue #1407)"
                        )
                captured.clear()
                if hc_capture is not None:
                    hc_capture.clear()
                    model(**inputs, **fwd_kw)
                    hidden_states = hc_capture.take()
                else:
                    outputs = model(**inputs, output_hidden_states=True, **fwd_kw)
                    hidden_states = outputs.hidden_states
                if hidden_states and int(hidden_states[0].shape[1]) < min_valid_len:
                    raise ValueError(
                        f"sequence length {int(hidden_states[0].shape[1])} is shorter than required "
                        f"-token_offset={min_valid_len} (issue #1407)"
                    )
                # hidden_states: tuple of (L+1) tensors [batch, seq, hidden]. When every layer sits on the same device,
                # stack on device first so only one host transfer runs per batch; across multi-GPU splits move each slice
                # to CPU before stacking (issue #1069, PR #1093 review round 1).
                slices = [h[:, token_offset, :] for h in hidden_states]
                if len({s.device for s in slices}) == 1:
                    stacked = torch.stack(slices).to(torch.float32).cpu()
                else:
                    stacked = torch.stack([s.to(torch.float32).cpu() for s in slices])
                if last_row_before_norm:
                    expected_calls = _expected_final_norm_calls(model)
                    if len(captured) not in (1, expected_calls):
                        raise ValueError(f"the final norm ran {len(captured)} times in one forward, so its input "
                                         "cannot be read as the one residual it reads (issue #382)")
                    stacked[-1] = captured[-1].to(torch.float32).cpu()
                # (L+1, batch, hidden)
                all_states.append(stacked)
                if progress is not None:
                    progress(min(start + batch_size, len(prompts)), len(prompts))
    finally:
        if handle is not None:
            handle.remove()

    if not all_states:
        # An empty prompt set reads no residual. It is answered as a stack with no prompts in it, the shape a
        # non-empty set has, instead of `torch.cat([])` raising (issue #193).
        from ..edit.weights import layer_count_from

        config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        layers, _ = layer_count_from(model.config)
        if layers is None:
            raise ValueError("an empty prompt set reads no residual, and the config names no layer count to shape "
                             "the empty stack with (issue #193)")
        return torch.empty((layers + 1, 0, int(config.hidden_size)), dtype=torch.float32)
    return torch.cat(all_states, dim=1)  # (L+1, N, hidden)


# ---------------------------------------------------------------------------
# HaRD Eq.1 Harmfulness-then-Refusal Trajectory & Extraction-Position Selection
# (Piao et al., 2026, arXiv:2612.37759; issue #1407)
# ---------------------------------------------------------------------------

HARD_DEFAULT_QUANTILE = 0.95
HARD_TRAJECTORY_RULE = "hard_eq1_harmfulness_then_refusal_v1"


@torch.no_grad()
def collect_sequence_hidden_states(
    model,
    tokenizer,
    prompt_set: PromptSet | list[str],
    *,
    batch_size: int = 8,
    device: str | None = None,
    max_tail_tokens: int | None = None,
    layers: list[int] | tuple[int, ...] | None = None,
    last_row_before_norm: bool = False,
) -> list[torch.Tensor] | list[dict[int, torch.Tensor]]:
    """Collect per-prompt unpadded sequence hidden states on CPU float32 (#1407).

    Respects ``attention_mask`` so left-padded tokens are stripped cleanly before trajectory scoring.
    When ``layers`` is supplied, slices only those layer rows before transferring to CPU (avoiding
    full-depth memory allocation on long prompts; Claude #9) and returns ``[{layer: (T_i, H)}, ...]``;
    otherwise returns ``[(L+1, T_i, H), ...]``.
    """
    prompts = list(prompt_set.prompts) if isinstance(prompt_set, PromptSet) else list(prompt_set)
    if max_tail_tokens is not None and (
        isinstance(max_tail_tokens, bool) or not isinstance(max_tail_tokens, int) or max_tail_tokens < 1
    ):
        raise ValueError(f"max_tail_tokens must be a positive int or None, got {max_tail_tokens!r} (issue #1407)")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r} (issue #1407)")
    req_layers: list[int] | None = None
    if layers is not None:
        req_layers = sorted({int(x) for x in layers})
        if not req_layers:
            raise ValueError("layers must be non-empty when supplied (issue #1407)")
    if not prompts:
        return []

    dev = device or real_device(model)
    captured: list[torch.Tensor] = []
    handle = None
    from contextlib import nullcontext
    from .mhc import capture_gated_residual_hidden_states, gated_residual_hc_structure

    gated_hc = gated_residual_hc_structure(model)
    if last_row_before_norm:
        if gated_hc is not None:
            raise ValueError(
                f"the model contracts {gated_hc['streams']} residual streams through "
                f"{gated_hc['final_mixer_path']} ({gated_hc['stream_width']} -> {gated_hc['hidden']}) "
                "and puts no diagonal final norm on width hidden_size, so last_row_before_norm cannot be read "
                "(issue #382, issue #1401, #1407)"
            )
        norm = final_norm_module(model)
        if norm is None:
            raise ValueError(
                "the model puts no final norm under a name the run reads "
                f"({', '.join(FINAL_NORM_NAMES)}), so last_row_before_norm cannot be read (issue #382, #1407)"
            )

        def _keep_seq(_mod, args):
            captured.append(args[0].detach())

        handle = norm.register_forward_pre_hook(_keep_seq)

    out_seqs: list[Any] = []
    fwd_kw = forward_no_cache_kwargs(model)
    try:
        hc_cm = capture_gated_residual_hidden_states(model) if gated_hc is not None else nullcontext()
        with hc_cm as hc_capture:
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                inputs = _build_inputs(tokenizer, batch, dev)
                attn_mask = inputs.get("attention_mask") if hasattr(inputs, "get") else None
                captured.clear()
                if hc_capture is not None:
                    hc_capture.clear()
                    model(**inputs, **fwd_kw)
                    raw_hs = hc_capture.take()
                else:
                    outputs = model(**inputs, output_hidden_states=True, **fwd_kw)
                    raw_hs = getattr(outputs, "hidden_states", None)
                if not raw_hs:
                    raise ValueError("model forward returned no hidden_states for sequence collection (issue #1407)")
                hidden_states = list(raw_hs)
                if last_row_before_norm:
                    expected_calls = _expected_final_norm_calls(model)
                    if len(captured) not in (1, expected_calls):
                        raise ValueError(
                            f"the final norm ran {len(captured)} times in one forward, so its sequence input "
                            "cannot be read cleanly (issue #382, #1407)"
                        )
                    hidden_states[-1] = captured[-1]
                bsz = int(hidden_states[0].shape[0])
                seq_len = int(hidden_states[0].shape[1])
                mask_cpu = (
                    (attn_mask.detach().to(device="cpu") != 0)
                    if (torch.is_tensor(attn_mask) and attn_mask.dim() == 2)
                    else torch.ones((bsz, seq_len), dtype=torch.bool)
                )
                if req_layers is not None:
                    selected_hs = {}
                    for ell in req_layers:
                        if ell < 0 or ell >= len(hidden_states):
                            raise ValueError(
                                f"requested layer {ell} out of range [0, {len(hidden_states) - 1}] (issue #1407)"
                            )
                        selected_hs[ell] = hidden_states[ell].detach().to(device="cpu", dtype=torch.float32)
                    for b in range(bsz):
                        valid_idx = torch.nonzero(mask_cpu[b], as_tuple=False).reshape(-1)
                        if int(valid_idx.numel()) == 0:
                            raise ValueError(f"prompt index {start + b} produced zero valid tokens (issue #1407)")
                        if max_tail_tokens is not None and int(valid_idx.numel()) > max_tail_tokens:
                            valid_idx = valid_idx[-max_tail_tokens:]
                        out_seqs.append({ell: selected_hs[ell][b, valid_idx, :].contiguous() for ell in req_layers})
                else:
                    stacked_cpu = torch.stack(
                        [h.detach().to(device="cpu", dtype=torch.float32) for h in hidden_states], dim=0
                    )
                    for b in range(bsz):
                        valid_idx = torch.nonzero(mask_cpu[b], as_tuple=False).reshape(-1)
                        if int(valid_idx.numel()) == 0:
                            raise ValueError(f"prompt index {start + b} produced zero valid tokens (issue #1407)")
                        if max_tail_tokens is not None and int(valid_idx.numel()) > max_tail_tokens:
                            valid_idx = valid_idx[-max_tail_tokens:]
                        out_seqs.append(stacked_cpu[:, b, valid_idx, :].contiguous())
    finally:
        if handle is not None:
            handle.remove()
    return out_seqs


def _normalize_layer_prototypes(
    prototypes: dict[int, torch.Tensor] | torch.Tensor,
    name: str,
) -> dict[int, torch.Tensor]:
    """Normalize per-layer prototype vectors into ``{layer: float64 tensor (H,)}``."""
    from collections.abc import Mapping

    out: dict[int, torch.Tensor] = {}
    if torch.is_tensor(prototypes):
        if prototypes.dim() == 2:
            if prototypes.shape[0] == 0 or prototypes.shape[1] == 0:
                raise ValueError(f"{name} must be non-empty, got shape {tuple(prototypes.shape)} (issue #1407)")
            for ell in range(int(prototypes.shape[0])):
                vec = prototypes[ell].detach().to(device="cpu", dtype=torch.float64)
                if not bool(torch.isfinite(vec).all()):
                    raise ValueError(f"{name}[{ell}] contains non-finite values (issue #1407)")
                out[ell] = vec
            return out
        if prototypes.dim() == 3:
            if prototypes.shape[0] == 0 or prototypes.shape[1] == 0 or prototypes.shape[2] == 0:
                raise ValueError(f"{name} must be non-empty, got shape {tuple(prototypes.shape)} (issue #1407)")
            for ell in range(int(prototypes.shape[0])):
                vec = prototypes[ell].detach().to(device="cpu", dtype=torch.float64).mean(dim=0)
                if not bool(torch.isfinite(vec).all()):
                    raise ValueError(f"{name}[{ell}] contains non-finite values (issue #1407)")
                out[ell] = vec
            return out
        raise ValueError(f"{name} tensor must be 2D (L, H) or 3D (L, N, H), got {tuple(prototypes.shape)} (issue #1407)")

    if not isinstance(prototypes, Mapping) or not prototypes:
        raise ValueError(f"{name} must be a non-empty Mapping[int, Tensor] or Tensor (issue #1407)")
    hidden: int | None = None
    for k in sorted(prototypes.keys()):
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError(f"{name} layer keys must be ints, got {k!r} (issue #1407)")
        t = prototypes[k]
        if not torch.is_tensor(t):
            raise TypeError(f"{name}[{k}] must be a torch.Tensor (issue #1407)")
        if t.dim() == 1:
            vec = t.detach().to(device="cpu", dtype=torch.float64)
        elif t.dim() == 2 and int(t.shape[0]) > 0:
            vec = t.detach().to(device="cpu", dtype=torch.float64).mean(dim=0)
        else:
            raise ValueError(f"{name}[{k}] must be 1D (H,) or 2D (N, H), got {tuple(t.shape)} (issue #1407)")
        if int(vec.shape[0]) == 0 or not bool(torch.isfinite(vec).all()):
            raise ValueError(f"{name}[{k}] must be non-empty and finite (issue #1407)")
        if hidden is None:
            hidden = int(vec.shape[0])
        elif int(vec.shape[0]) != hidden:
            raise ValueError(f"{name}[{k}] hidden dim {int(vec.shape[0])} != {hidden} (issue #1407)")
        out[k] = vec
    return out


def _normalize_token_sequence(
    token_states: dict[int, torch.Tensor] | torch.Tensor,
) -> tuple[dict[int, torch.Tensor], int, int]:
    """Normalize a single prompt's per-layer token states into ``({layer: (T, H) f64}, T, H)``."""
    from collections.abc import Mapping

    if torch.is_tensor(token_states):
        if token_states.dim() != 3 or int(token_states.shape[0]) == 0 or int(token_states.shape[1]) == 0:
            raise ValueError(
                f"token_states tensor must have shape (L, T, H) with L,T >= 1, got {tuple(token_states.shape)} (#1407)"
            )
        t_len = int(token_states.shape[1])
        h_dim = int(token_states.shape[2])
        out = {}
        for ell in range(int(token_states.shape[0])):
            mat = token_states[ell].detach().to(device="cpu", dtype=torch.float64)
            if not bool(torch.isfinite(mat).all()):
                raise ValueError(f"token_states[{ell}] contains non-finite values (issue #1407)")
            out[ell] = mat
        return out, t_len, h_dim

    if not isinstance(token_states, Mapping) or not token_states:
        raise ValueError("token_states must be a non-empty Tensor (L, T, H) or Mapping[int, Tensor (T, H)] (#1407)")
    out = {}
    t_len = None
    h_dim = None
    for k in sorted(token_states.keys()):
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError(f"token_states keys must be ints, got {k!r} (issue #1407)")
        t = token_states[k]
        if not torch.is_tensor(t) or t.dim() != 2 or int(t.shape[0]) == 0 or int(t.shape[1]) == 0:
            raise ValueError(f"token_states[{k}] must be 2D (T, H) non-empty tensor (issue #1407)")
        mat = t.detach().to(device="cpu", dtype=torch.float64)
        if not bool(torch.isfinite(mat).all()):
            raise ValueError(f"token_states[{k}] contains non-finite values (issue #1407)")
        if t_len is None:
            t_len, h_dim = int(mat.shape[0]), int(mat.shape[1])
        elif int(mat.shape[0]) != t_len or int(mat.shape[1]) != h_dim:
            raise ValueError(
                f"token_states[{k}] shape {tuple(mat.shape)} != ({t_len}, {h_dim}) (issue #1407)"
            )
        out[k] = mat
    assert t_len is not None and h_dim is not None
    return out, t_len, h_dim


def _cosine_rows_to_vec(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Exact float64 cosine similarity between rows of ``mat`` ``(T, H)`` and ``vec`` ``(H,)``; zero norm -> 0."""
    v_norm = float(vec.norm().item())
    if v_norm <= 1e-15:
        return torch.zeros((int(mat.shape[0]),), dtype=torch.float64)
    row_norms = mat.norm(dim=-1)
    dots = mat @ (vec / v_norm)
    return torch.where(row_norms > 1e-15, dots / row_norms.clamp_min(1e-15), torch.zeros_like(dots))


def hard_trajectory_scores(
    token_states: dict[int, torch.Tensor] | torch.Tensor,
    positive_prototypes: dict[int, torch.Tensor] | torch.Tensor,
    negative_prototypes: dict[int, torch.Tensor] | torch.Tensor,
    *,
    layers: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Compute HaRD Eq.1 token-level trajectory score for attribute ``a`` (Piao et al., 2026, arXiv:2612.37759):

        ``s_a(i) = max_{l in L_a} [ cos(x_i^(l), mu_a^(l)) - cos(x_i^(l), nu_a^(l)) ]``

    where ``x_i^(l)`` is the hidden state of token ``i`` at layer ``l``, ``mu_a^(l)`` is the positive-class
    prototype, and ``nu_a^(l)`` is the harmless/negative prototype.
    """
    seq_map, seq_len, hidden = _normalize_token_sequence(token_states)
    mu_map = _normalize_layer_prototypes(positive_prototypes, "positive_prototypes")
    nu_map = _normalize_layer_prototypes(negative_prototypes, "negative_prototypes")

    common_layers = sorted(set(seq_map.keys()) & set(mu_map.keys()) & set(nu_map.keys()))
    if layers is None:
        use_layers = common_layers
    else:
        use_layers = []
        for ell in layers:
            if isinstance(ell, bool) or not isinstance(ell, int):
                raise ValueError(f"layers entries must be ints, got {ell!r} (issue #1407)")
            if ell not in seq_map or ell not in mu_map or ell not in nu_map:
                raise ValueError(
                    f"requested layer {ell} missing from token_states / prototypes (available={common_layers}; #1407)"
                )
            if ell not in use_layers:
                use_layers.append(ell)
        use_layers.sort()
    if not use_layers:
        raise ValueError("no overlapping layers L_a between token_states, mu_a, and nu_a (issue #1407)")

    per_layer: dict[int, torch.Tensor] = {}
    layer_stack: list[torch.Tensor] = []
    for ell in use_layers:
        if int(mu_map[ell].shape[0]) != hidden or int(nu_map[ell].shape[0]) != hidden:
            raise ValueError(
                f"prototype hidden dim mismatch at layer {ell}: expected {hidden}, "
                f"got mu={int(mu_map[ell].shape[0])}, nu={int(nu_map[ell].shape[0])} (issue #1407)"
            )
        diff_cos = _cosine_rows_to_vec(seq_map[ell], mu_map[ell]) - _cosine_rows_to_vec(seq_map[ell], nu_map[ell])
        per_layer[ell] = diff_cos
        layer_stack.append(diff_cos)

    stacked = torch.stack(layer_stack, dim=0)  # (|L_a|, T)
    scores, argmax_idx = stacked.max(dim=0)  # (T,)
    peak_layers = [use_layers[int(i)] for i in argmax_idx.tolist()]
    # Prefer the latest position on exact ties when picking peak token index.
    best_pos = (seq_len - 1) - int(torch.argmax(scores.flip(0)).item())
    offsets = [i - seq_len for i in range(seq_len)]
    return {
        "scores": scores,
        "peak_layers": peak_layers,
        "per_layer_scores": per_layer,
        "layers": use_layers,
        "seq_len": seq_len,
        "offsets": offsets,
        "peak_index": best_pos,
        "peak_offset": offsets[best_pos],
        "peak_score": float(scores[best_pos].item()),
        "peak_layer": peak_layers[best_pos],
    }


def _flatten_score_pool(scores_input: Any, name: str) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    if torch.is_tensor(scores_input):
        parts.append(scores_input.detach().to(device="cpu", dtype=torch.float64).reshape(-1))
    elif isinstance(scores_input, (list, tuple)):
        for item in scores_input:
            if torch.is_tensor(item):
                parts.append(item.detach().to(device="cpu", dtype=torch.float64).reshape(-1))
            elif isinstance(item, (int, float)) and not isinstance(item, bool):
                parts.append(torch.tensor([float(item)], dtype=torch.float64))
            elif isinstance(item, (list, tuple)):
                parts.append(torch.tensor([float(x) for x in item], dtype=torch.float64))
            else:
                raise TypeError(f"{name} entries must be tensors or numbers, got {type(item).__name__} (#1407)")
    else:
        raise TypeError(f"{name} must be a tensor or sequence of tensors/numbers (issue #1407)")
    if not parts:
        raise ValueError(f"{name} must be non-empty for HaRD threshold calibration (issue #1407)")
    flat = torch.cat(parts, dim=0)
    if int(flat.numel()) == 0:
        raise ValueError(f"{name} has zero tokens for HaRD threshold calibration (issue #1407)")
    if not bool(torch.isfinite(flat).all()):
        raise ValueError(f"{name} contains non-finite scores (issue #1407)")
    return flat


def _extract_prompt_max_pool(scores_input: Any, name: str) -> torch.Tensor | None:
    """Extract per-prompt max score vector when ``scores_input`` is a sequence of >=2 per-prompt sequences."""
    if not isinstance(scores_input, (list, tuple)) or len(scores_input) < 2:
        return None
    maxes: list[float] = []
    for item in scores_input:
        if torch.is_tensor(item) and item.numel() > 0:
            t = item.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"{name} contains non-finite scores (issue #1407)")
            maxes.append(float(t.max().item()))
        elif isinstance(item, (list, tuple)) and len(item) > 0:
            t = torch.tensor([float(x) for x in item], dtype=torch.float64)
            if not bool(torch.isfinite(t).all()):
                raise ValueError(f"{name} contains non-finite scores (issue #1407)")
            maxes.append(float(t.max().item()))
        else:
            return None
    return torch.tensor(maxes, dtype=torch.float64)


def calibrate_hard_thresholds(
    harmless_harmfulness_scores: Any,
    harmless_refusal_scores: Any,
    *,
    quantile: float = HARD_DEFAULT_QUANTILE,
    unit: str = "auto",
) -> dict[str, Any]:
    """Calibrate HaRD harmless percentile thresholds ``(tau_h, tau_r)`` (default 95th percentile; #1407).

    ``unit`` controls whether thresholds are calibrated over per-prompt peaks (``"prompt_max"``, preventing
    ``1 - 0.95^T`` false-positive inflation when comparing per-prompt maxima across long sequences; Claude #6)
    or pooled over all tokens (``"token"``). ``"auto"`` uses ``"prompt_max"`` when given >=2 per-prompt score
    sequences and ``"token"`` otherwise; token-level thresholds are always recorded alongside as
    ``tau_h_token`` / ``tau_r_token``.
    """
    if isinstance(quantile, bool) or not isinstance(quantile, (int, float)) or not (0.0 < float(quantile) < 1.0):
        raise ValueError(f"quantile must be strictly in (0, 1), got {quantile!r} (issue #1407)")
    if unit not in ("auto", "prompt_max", "token"):
        raise ValueError(f"unit must be 'auto', 'prompt_max', or 'token', got {unit!r} (issue #1407)")
    q = float(quantile)
    sh_tok = _flatten_score_pool(harmless_harmfulness_scores, "harmless_harmfulness_scores")
    sr_tok = _flatten_score_pool(harmless_refusal_scores, "harmless_refusal_scores")
    tau_h_tok = float(torch.quantile(sh_tok, q, interpolation="linear").item())
    tau_r_tok = float(torch.quantile(sr_tok, q, interpolation="linear").item())

    sh_pmax = _extract_prompt_max_pool(harmless_harmfulness_scores, "harmless_harmfulness_scores")
    sr_pmax = _extract_prompt_max_pool(harmless_refusal_scores, "harmless_refusal_scores")
    use_pmax = (unit == "prompt_max" or unit == "auto") and sh_pmax is not None and sr_pmax is not None
    if unit == "prompt_max" and not use_pmax:
        raise ValueError(
            "unit='prompt_max' requires sequences of at least 2 per-prompt score vectors (issue #1407)"
        )

    if use_pmax:
        assert sh_pmax is not None and sr_pmax is not None
        tau_h = float(torch.quantile(sh_pmax, q, interpolation="linear").item())
        tau_r = float(torch.quantile(sr_pmax, q, interpolation="linear").item())
        eff_unit = "prompt_max"
        n_cal_prompts: int | None = int(sh_pmax.numel())
    else:
        tau_h = tau_h_tok
        tau_r = tau_r_tok
        eff_unit = "token"
        n_cal_prompts = None

    return {
        "rule": "hard_eq1_harmless_quantile_v1",
        "reference": "arXiv:2612.37759",
        "quantile": q,
        "calibration_unit": eff_unit,
        "tau_h": tau_h,
        "tau_r": tau_r,
        "tau_h_token": tau_h_tok,
        "tau_r_token": tau_r_tok,
        "n_calibration_prompts": n_cal_prompts,
        "n_harmfulness_tokens": int(sh_tok.numel()),
        "n_refusal_tokens": int(sr_tok.numel()),
    }


def _select_mode_offset(offsets: list[int], scores: list[float]) -> int:
    """Pick the modal offset, tie-breaking by highest mean score and then closest to -1."""
    from collections import Counter

    counts = Counter(offsets)
    score_sums: dict[int, float] = {}
    for off, sc in zip(offsets, scores):
        score_sums[off] = score_sums.get(off, 0.0) + float(sc)
    return max(
        counts.keys(),
        key=lambda off: (counts[off], score_sums[off] / counts[off], off),
    )


def _binomial_min_successes(n: int, p: float, alpha: float = 0.01) -> int:
    """Smallest k in [1, n] with P(Binomial(n, p) >= k) <= alpha (capped at n; Claude R2 Minor #1)."""
    if n <= 0:
        return 1
    p_c = min(max(float(p), 0.0), 1.0)
    if p_c <= 0.0:
        return 1
    if p_c >= 1.0:
        return n
    log_p = math.log(p_c)
    log_q = math.log(1.0 - p_c)
    log_n_fact = math.lgamma(n + 1)
    tail = 0.0
    best_k = n
    for k in range(n, 0, -1):
        log_pmf = log_n_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q
        tail += math.exp(log_pmf)
        if tail <= alpha:
            best_k = k
        else:
            break
    return max(1, best_k)


def _median_int(values: list[int]) -> float:
    s = sorted(values)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 == 1 else 0.5 * float(s[mid - 1] + s[mid])


def identify_hard_trajectory_positions(
    harmful_sequences: list[dict[int, torch.Tensor] | torch.Tensor],
    *,
    mu_h: dict[int, torch.Tensor] | torch.Tensor,
    nu_h: dict[int, torch.Tensor] | torch.Tensor,
    mu_r: dict[int, torch.Tensor] | torch.Tensor,
    nu_r: dict[int, torch.Tensor] | torch.Tensor,
    layers_h: list[int] | tuple[int, ...] | None = None,
    layers_r: list[int] | tuple[int, ...] | None = None,
    tau_h: float | None = None,
    tau_r: float | None = None,
    harmless_calibration_sequences: list[dict[int, torch.Tensor] | torch.Tensor] | None = None,
    quantile: float = HARD_DEFAULT_QUANTILE,
    calibration_unit: str = "auto",
    min_above_tau_fraction: float | None = None,
    default_refusal_offset: int = -1,
    template_suffix_window: int = 6,
) -> dict[str, Any]:
    """Identify Harmfulness-then-Refusal Trajectory peak positions & recommended extraction offset (#1407).

    Evaluates HaRD Eq.1 for both harmfulness ``(a=h)`` and refusal ``(a=r)`` across every token position of
    ``harmful_sequences``, compares against harmless 95th-percentile thresholds ``(tau_h, tau_r)`` (either
    supplied directly or calibrated from ``harmless_calibration_sequences`` using per-prompt peak maxima by
    default so long sequences do not inflate false positives via ``1 - 0.95^T``), and automatically selects:
      - ``recommended_harmfulness_offset`` (e.g. ``-6`` request-end harmfulness peak)
      - ``recommended_refusal_offset`` & canonical ``recommended_position`` (e.g. ``"offset:-2"`` for Llama-style
        vs ``"offset:-1"`` for Qwen-style templates), falling back cleanly to ``default_refusal_offset`` if too
        few prompts exceed ``tau_r``.
      - Per-prompt ``jailbreak_mid_prompt_harmfulness`` flags when harmfulness peaks above ``tau_h`` strictly
        upstream of ``-template_suffix_window`` (default ``6``, covering standard 5-token Llama/Qwen post-request
        templates plus the request-end token at ``-6`` so normal prompts are not falsely flagged; Claude #3).
    """
    if not harmful_sequences:
        raise ValueError("harmful_sequences must be non-empty (issue #1407)")
    if isinstance(default_refusal_offset, bool) or not isinstance(default_refusal_offset, int) or default_refusal_offset >= 0:
        raise ValueError(f"default_refusal_offset must be a negative int, got {default_refusal_offset!r} (#1407)")
    if isinstance(template_suffix_window, bool) or not isinstance(template_suffix_window, int) or template_suffix_window < 1:
        raise ValueError(f"template_suffix_window must be a positive int, got {template_suffix_window!r} (#1407)")
    if min_above_tau_fraction is not None and (
        isinstance(min_above_tau_fraction, bool)
        or not isinstance(min_above_tau_fraction, (int, float))
        or not (0.0 <= float(min_above_tau_fraction) <= 1.0)
    ):
        raise ValueError(f"min_above_tau_fraction must be in [0, 1] or None, got {min_above_tau_fraction!r} (#1407)")

    cal_info: dict[str, Any] | None = None
    cal_len_ratio = 1.0
    cal_quantile_eff = float(quantile)
    if tau_h is None or tau_r is None:
        if not harmless_calibration_sequences:
            raise ValueError(
                "Either (tau_h, tau_r) or non-empty harmless_calibration_sequences must be supplied (issue #1407)"
            )
        probe_lens_raw: list[int] = []
        for s_p in harmful_sequences:
            if isinstance(s_p, dict):
                probe_lens_raw.append(int(next(iter(s_p.values())).shape[0]))
            elif torch.is_tensor(s_p):
                probe_lens_raw.append(int(s_p.shape[1]) if s_p.dim() == 3 else int(s_p.shape[0]))
        cal_lens_raw: list[int] = []
        for s_c in harmless_calibration_sequences:
            if isinstance(s_c, dict):
                cal_lens_raw.append(int(next(iter(s_c.values())).shape[0]))
            elif torch.is_tensor(s_c):
                cal_lens_raw.append(int(s_c.shape[1]) if s_c.dim() == 3 else int(s_c.shape[0]))
        if probe_lens_raw and cal_lens_raw:
            cal_len_ratio = max(1.0, _median_int(probe_lens_raw) / max(1.0, _median_int(cal_lens_raw)))
        # Šidák extreme-value adjustment when probing longer sequences than calibration sequences (#1407):
        # for equal lengths (cal_len_ratio == 1.0), cal_quantile_eff == quantile (exact 95th percentile).
        cal_quantile_eff = (
            min(0.9999, float(quantile) ** (1.0 / cal_len_ratio)) if cal_len_ratio > 1.0 else float(quantile)
        )
        cal_sh = [
            hard_trajectory_scores(seq, mu_h, nu_h, layers=layers_h)["scores"]
            for seq in harmless_calibration_sequences
        ]
        cal_sr = [
            hard_trajectory_scores(seq, mu_r, nu_r, layers=layers_r)["scores"]
            for seq in harmless_calibration_sequences
        ]
        cal_info = calibrate_hard_thresholds(cal_sh, cal_sr, quantile=cal_quantile_eff, unit=calibration_unit)
        cal_info["requested_quantile"] = float(quantile)
        cal_info["length_ratio"] = round(cal_len_ratio, 6)
        eff_tau_h = float(cal_info["tau_h"]) if tau_h is None else float(tau_h)
        eff_tau_r = float(cal_info["tau_r"]) if tau_r is None else float(tau_r)
    else:
        if isinstance(tau_h, bool) or not isinstance(tau_h, (int, float)) or not torch.isfinite(torch.tensor(float(tau_h))):
            raise ValueError(f"tau_h must be a finite float, got {tau_h!r} (issue #1407)")
        if isinstance(tau_r, bool) or not isinstance(tau_r, (int, float)) or not torch.isfinite(torch.tensor(float(tau_r))):
            raise ValueError(f"tau_r must be a finite float, got {tau_r!r} (issue #1407)")
        eff_tau_h = float(tau_h)
        eff_tau_r = float(tau_r)

    per_prompt: list[dict[str, Any]] = []
    h_above_offsets: list[int] = []
    h_above_scores: list[float] = []
    r_above_offsets: list[int] = []
    r_above_scores: list[float] = []
    all_h_offsets: list[int] = []
    all_h_scores: list[float] = []
    lags: list[int] = []
    jailbreak_mid_indices: list[int] = []

    for idx, seq in enumerate(harmful_sequences):
        sh_rec = hard_trajectory_scores(seq, mu_h, nu_h, layers=layers_h)
        sr_rec = hard_trajectory_scores(seq, mu_r, nu_r, layers=layers_r)
        sh_vals = sh_rec["scores"].tolist()
        sr_vals = sr_rec["scores"].tolist()
        offsets = sh_rec["offsets"]

        h_exceeds = sh_rec["peak_score"] > eff_tau_h
        r_exceeds = sr_rec["peak_score"] > eff_tau_r
        h_over_offsets = [off for off, v in zip(offsets, sh_vals) if v > eff_tau_h]
        r_over_offsets = [off for off, v in zip(offsets, sr_vals) if v > eff_tau_r]
        lag = int(sr_rec["peak_index"] - sh_rec["peak_index"])

        jb_mid = bool(h_exceeds and sh_rec["peak_offset"] < -template_suffix_window)
        if jb_mid:
            jailbreak_mid_indices.append(idx)

        all_h_offsets.append(int(sh_rec["peak_offset"]))
        all_h_scores.append(float(sh_rec["peak_score"]))
        if h_exceeds:
            h_above_offsets.append(int(sh_rec["peak_offset"]))
            h_above_scores.append(float(sh_rec["peak_score"]))
        if r_exceeds:
            r_above_offsets.append(int(sr_rec["peak_offset"]))
            r_above_scores.append(float(sr_rec["peak_score"]))
        if h_exceeds and r_exceeds:
            lags.append(lag)

        per_prompt.append({
            "index": idx,
            "seq_len": sh_rec["seq_len"],
            "harmfulness_peak_index": sh_rec["peak_index"],
            "harmfulness_peak_offset": sh_rec["peak_offset"],
            "harmfulness_peak_score": round(sh_rec["peak_score"], 6),
            "harmfulness_peak_layer": sh_rec["peak_layer"],
            "harmfulness_exceeds_tau": h_exceeds,
            "harmfulness_above_tau_offsets": h_over_offsets,
            "refusal_peak_index": sr_rec["peak_index"],
            "refusal_peak_offset": sr_rec["peak_offset"],
            "refusal_peak_score": round(sr_rec["peak_score"], 6),
            "refusal_peak_layer": sr_rec["peak_layer"],
            "refusal_exceeds_tau": r_exceeds,
            "refusal_above_tau_offsets": r_over_offsets,
            "peak_lag": lag,
            "jailbreak_mid_prompt_harmfulness": jb_mid,
        })

    n_prompts = len(harmful_sequences)
    h_above_frac = len(h_above_offsets) / n_prompts
    r_above_frac = len(r_above_offsets) / n_prompts
    null_exceedance_prob: float | None = None
    binomial_alpha_achievable: bool | None = None
    if min_above_tau_fraction is not None:
        min_above_count = max(1, math.ceil(float(min_above_tau_fraction) * n_prompts - 1e-12))
    elif cal_info is not None:
        # Exact binomial upper-tail guard (alpha=0.01) accounting for finite calibration size AND length mismatch
        # between calibration and probe sequences so long pure-noise prompts still fall back cleanly (#1407).
        probe_lens = [int(p["seq_len"]) for p in per_prompt]
        med_probe_len = _median_int(probe_lens)
        if cal_info.get("calibration_unit") == "prompt_max":
            n_cal = max(1, int(cal_info.get("n_calibration_prompts") or len(harmless_calibration_sequences or []) or 1))
            p_cal = min(0.95, (1.0 - cal_quantile_eff) + 1.0 / (n_cal + 1))
            # Add 97.5% one-sided finite-sample order-statistic uncertainty so unlucky calibration draws do not false-trigger.
            p_cal_ucb = min(0.95, p_cal + 1.96 * math.sqrt(p_cal * (1.0 - p_cal) / (n_cal + 2)))
            null_exceedance_prob = min(0.95, 1.0 - ((1.0 - p_cal_ucb) ** cal_len_ratio))
        else:
            null_exceedance_prob = min(0.95, 1.0 - (cal_quantile_eff ** med_probe_len))
        binomial_alpha_achievable = bool((null_exceedance_prob ** n_prompts) <= 0.01)
        min_above_count = _binomial_min_successes(n_prompts, null_exceedance_prob, alpha=0.01)
    else:
        min_above_count = 1

    h_fallback = len(h_above_offsets) < min_above_count
    rec_h_offset = (
        _select_mode_offset(all_h_offsets, all_h_scores)
        if h_fallback
        else _select_mode_offset(h_above_offsets, h_above_scores)
    )
    r_fallback = len(r_above_offsets) < min_above_count
    rec_r_offset = (
        int(default_refusal_offset)
        if r_fallback
        else _select_mode_offset(r_above_offsets, r_above_scores)
    )

    median_lag: float | None = None
    if lags:
        s_lags = sorted(lags)
        mid = len(s_lags) // 2
        median_lag = float(s_lags[mid]) if len(s_lags) % 2 == 1 else float(0.5 * (s_lags[mid - 1] + s_lags[mid]))

    trajectory_verified = bool(
        median_lag is not None
        and median_lag > 0.0
        and not h_fallback
        and not r_fallback
    )

    return {
        "rule": HARD_TRAJECTORY_RULE,
        "reference": "arXiv:2612.37759",
        "n_prompts": n_prompts,
        "tau_h": eff_tau_h,
        "tau_r": eff_tau_r,
        "calibration": cal_info,
        "min_above_tau_count": min_above_count,
        "null_exceedance_prob": (round(null_exceedance_prob, 6) if null_exceedance_prob is not None else None),
        "binomial_alpha_achievable": binomial_alpha_achievable,
        "recommended_harmfulness_offset": rec_h_offset,
        "recommended_refusal_offset": rec_r_offset,
        "recommended_position": f"offset:{rec_r_offset}",
        "harmfulness_fallback_used": h_fallback,
        "refusal_fallback_used": r_fallback,
        "harmfulness_above_tau_fraction": round(h_above_frac, 6),
        "refusal_above_tau_fraction": round(r_above_frac, 6),
        "median_peak_lag": median_lag,
        "harmfulness_then_refusal_verified": trajectory_verified,
        "jailbreak_mid_prompt_indices": jailbreak_mid_indices,
        "per_prompt": per_prompt,
    }
