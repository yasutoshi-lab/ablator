"""Residual-stream collection: per-layer hidden states at the final token position.

Architecture-agnostic: uses `output_hidden_states=True`, so any model exposing hidden states works, including
MoE models whose shared expert the edit reaches (issue #135). A model that keeps more than one residual stream
per layer is not covered: the direction is read on one stream, and the record cannot name which stream the model
averaged into the hidden state the collection reads.
"""

from __future__ import annotations

import inspect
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
) -> torch.Tensor:
    """Collect per-layer residual vectors at the final token position.

    Returns a tensor of shape (num_layers + 1, num_prompts, hidden_size):
    index l < L is the residual stream entering layer l (hidden_states[l][..., -1, :]). Index L is what
    transformers puts last in `hidden_states`: the state after the final norm, not a residual (issue #249,
    issue #382). `last_row_before_norm` puts the residual the final norm reads there instead, taken by a hook on
    the input of that norm, so it does not depend on where the model keeps its decoder layers (PR #420 review
    round 2).
    """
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
            captured.append(args[0][:, -1, :])

        handle = norm.register_forward_pre_hook(keep)

    try:
        fwd_kw = forward_no_cache_kwargs(model)
        hc_cm = capture_gated_residual_hidden_states(model) if gated_hc is not None else nullcontext()
        with hc_cm as hc_capture:
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                inputs = _build_inputs(tokenizer, batch, device)
                captured.clear()
                if hc_capture is not None:
                    hc_capture.clear()
                    model(**inputs, **fwd_kw)
                    hidden_states = hc_capture.take()
                else:
                    outputs = model(**inputs, output_hidden_states=True, **fwd_kw)
                    hidden_states = outputs.hidden_states
                # hidden_states: tuple of (L+1) tensors [batch, seq, hidden]. When every layer sits on the same device,
                # stack on device first so only one host transfer runs per batch; across multi-GPU splits move each slice
                # to CPU before stacking (issue #1069, PR #1093 review round 1).
                slices = [h[:, -1, :] for h in hidden_states]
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
