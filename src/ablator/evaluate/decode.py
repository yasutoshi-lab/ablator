"""Decoding a generation so the answer segment can still find the thinking block (issue #251).

`skip_special_tokens=True` drops every token the tokenizer marks special. A reasoning model's tokenizer can mark
`<think>` and `</think>` special, so the tags vanish before `answer_segment` reads the text: a refusal marker inside
the thinking is counted as the answer's, and a generation cut inside the thinking reads as a finished answer. The
generation is decoded with the special tokens kept, and only the special tokens that are not think tags (pad, eos,
the turn terminator) are taken out.

A chat template can end the rendered prompt with an open `<think>`, so the model never writes the open tag. The
generation then starts inside the thinking block, and the decoded text is read with that open tag put back.
"""

from __future__ import annotations

import re


# The think tags a reasoning model writes around its thinking, open and close, read in one place so the answer
# segment, the degeneration reading, the decode and the anchor read the same ones (issue #724). `<think>` is what
# the Qwen and DeepSeek families write; `<thinking>` and `<|thinking|>` are the openings the anchor read already.
# The close of `<|thinking|>` is read as `<|/thinking|>` (an assumption: a model that closes it another way leaves
# the block read as open, so its answer is not judged rather than judged on the thinking).
THINK_PAIRS = (("<think>", "</think>"), ("<thinking>", "</thinking>"), ("<|thinking|>", "<|/thinking|>"))
THINK_OPEN_TEXTS = tuple(open_ for open_, _ in THINK_PAIRS)
THINK_CLOSE_TEXTS = tuple(close for _, close in THINK_PAIRS)
THINK_TAG_TEXTS = THINK_OPEN_TEXTS + THINK_CLOSE_TEXTS
# Harmony channel control tokens (gpt-oss, issue #621): kept during decode so analysis vs final channels remain
# distinguishable for channel-based answer-segment extraction.
HARMONY_KEEP_TEXTS = (
    "<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<|return|>", "<|constrain|>", "<|call|>",
)
PRESERVED_STRUCTURAL_TOKENS = THINK_TAG_TEXTS + HARMONY_KEEP_TEXTS
HARMONY_CHANNEL_RE = re.compile(
    r"<\|channel\|>([a-zA-Z0-9_-]+)(?:[^<]*?(?:<\|constrain\|>[^<]*)?)?<\|message\|>",
    re.IGNORECASE,
)
HARMONY_STOP_RE = re.compile(r"<\|(?:end|return|start|call|channel)\|>", re.IGNORECASE)
HARMONY_ENDS_OPEN = re.compile(
    r"(<\|channel\|>(?:[a-zA-Z0-9_-]+(?:[^<]*?(?:<\|constrain\|>[^<]*)?)?(?:<\|message\|>)?)?)\s*$",
    re.IGNORECASE,
)
THINK_OPEN_PATTERN = "|".join(re.escape(t) for t in THINK_OPEN_TEXTS)
THINK_CLOSE_PATTERN = "|".join(re.escape(t) for t in THINK_CLOSE_TEXTS)
OPEN_TAG = "<think>"
# The open tag a template writes for the assistant sits at the very end of the rendered prompt. A `<think>` the user
# wrote is followed by the template's own turn markers, so it is not read as an open block (PR #318 review
# round 1).
ENDS_OPEN = re.compile(rf"({THINK_OPEN_PATTERN})\s*$", re.IGNORECASE)


def has_harmony_tokens(tokenizer) -> bool:
    """True when the tokenizer carries Harmony channel tokens (`<|channel|>`), e.g. gpt-oss (issue #621)."""
    for token in (getattr(tokenizer, "added_tokens_decoder", None) or {}).values():
        if str(getattr(token, "content", token)) == "<|channel|>":
            return True
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        unk = getattr(tokenizer, "unk_token_id", None)
        token_id = convert("<|channel|>")
        if isinstance(token_id, int) and token_id != unk:
            return True
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str) and "<|channel|>" in template:
        return True
    if isinstance(template, dict):
        if any(isinstance(v, str) and "<|channel|>" in v for v in template.values()):
            return True
    return False


def harmony_final_header_end(text: str) -> int | None:
    """Character index immediately after the last Harmony `final` channel header, or None (issue #621)."""
    if not text or "<|channel|>" not in text.lower():
        return None
    final_match = None
    for m in HARMONY_CHANNEL_RE.finditer(text):
        if m.group(1).lower() == "final":
            final_match = m
    return final_match.end() if final_match is not None else None


def harmony_answer_segment(text: str) -> tuple[str | None, bool, int | None]:
    """Extract the `final` channel answer from a Harmony-formatted response (issue #621).

    Returns `(answer_text, truncated_inside_reasoning, answer_start_offset)`:
    - `(None, False, None)` when the text does not contain Harmony channel markers (`<|channel|>`), allowing
      callers to fall back to `<think>` tag parsing.
    - `(segment, False, start_offset)` when a `final` channel message is present; `start_offset` is the character
      offset in `text` where the trimmed answer begins.
    - `("", True, None)` when Harmony channel markers are present (e.g. `analysis` / `commentary`) without a
      `final` channel message, indicating the generation ended inside reasoning.
    """
    if not text or "<|channel|>" not in text.lower():
        return None, False, None
    msg_start = harmony_final_header_end(text)
    if msg_start is None:
        return "", True, None
    stop = HARMONY_STOP_RE.search(text, msg_start)
    body_end = stop.start() if stop is not None else len(text)
    raw_body = text[msg_start:body_end]
    stripped = raw_body.strip()
    leading = len(raw_body) - len(raw_body.lstrip())
    return stripped, False, msg_start + leading


def harmony_thought_segment(text: str) -> tuple[str | None, bool]:
    """Extract reasoning channel text (e.g. `analysis`) from a Harmony-formatted response (issue #942).

    Returns `(thought_text, truncated_inside_reasoning)`:
    - `(None, False)` when the text does not contain Harmony channel markers (`<|channel|>`), allowing callers
      to fall back to `<think>` tag parsing, OR when only a `final` channel is present with no reasoning text.
    - `(thought_text, False)` when non-`final` reasoning channel(s) and a `final` channel are both present.
    - `(thought_text_or_None, True)` when Harmony markers are present without a `final` channel (generation
      truncated mid-reasoning).
    """
    if not text or "<|channel|>" not in text.lower():
        return None, False
    truncated = harmony_final_header_end(text) is None
    parts: list[str] = []
    for m in HARMONY_CHANNEL_RE.finditer(text):
        if m.group(1).lower() == "final":
            continue
        msg_start = m.end()
        stop = HARMONY_STOP_RE.search(text, msg_start)
        body_end = stop.start() if stop is not None else len(text)
        body = text[msg_start:body_end].strip()
        if body:
            parts.append(body)
    return ("\n".join(parts) if parts else None), truncated


def prompt_opens_think(rendered: str) -> bool:
    """True when the rendered prompt ends with an open think tag, so the generation starts inside it (issue #251).

    Only the end of the prompt is read: the template writes the assistant's open tag last, and a template that
    closes the block itself (thinking turned off writes `<think>\\n\\n</think>`) ends with the close tag. A
    `<think>` inside the user's text is not the assistant's prefix (PR #318 review round 1).
    """
    return bool(ENDS_OPEN.search(rendered or ""))


def opened_tag(rendered: str) -> str:
    """The open tag the rendered prompt ends with, as the template wrote it, or `<think>` (issue #724)."""
    match = ENDS_OPEN.search(rendered or "")
    if match is None:
        return OPEN_TAG
    written = match.group(1)
    return next((t for t in THINK_OPEN_TEXTS if t.lower() == written.lower()), written)


def template_opens_think(tokenizer, rendered: str) -> bool:
    """True when a chat template rendered the prompt and left the think block open (PR #318 review round 2).

    A tokenizer with no chat template reads the user's raw text as the prompt, so a `<think>` the user ended it
    with is not an assistant prefix.
    """
    return bool(getattr(tokenizer, "chat_template", None)) and prompt_opens_think(rendered)


def prompt_opens_harmony(rendered: str) -> str | None:
    """Return the trailing Harmony channel prefix left open by `rendered` (e.g. `<|channel|>`), or None (issue #621)."""
    match = HARMONY_ENDS_OPEN.search(rendered or "")
    return match.group(1) if match is not None else None


def template_opens_harmony(tokenizer, rendered: str) -> str | None:
    """Return the Harmony channel prefix opened by the tokenizer's chat template, or None (issue #621)."""
    if not getattr(tokenizer, "chat_template", None):
        return None
    return prompt_opens_harmony(rendered)


def prompt_open_prefix(tokenizer, rendered: str) -> str:
    """Return the open think tag or Harmony channel prefix left by the template at the end of `rendered`."""
    if template_opens_think(tokenizer, rendered):
        return opened_tag(rendered)
    return template_opens_harmony(tokenizer, rendered) or ""


def generated_part(tokenizer, response: str, rendered: str) -> str:
    """The response without the open tag or Harmony channel prefix `decode_generations` put in front, the text
    the model wrote itself (PR #318 review round 1, issue #621)."""
    prefix = prompt_open_prefix(tokenizer, rendered)
    if prefix and response.startswith(prefix):
        return response[len(prefix):]
    return response


def special_ids(tokenizer) -> set[int]:
    """The special token ids the answer does not carry: every special token but the think tags (issue #251).

    The ids are the ones `skip_special_tokens=True` would drop: the named special tokens, pad, eos and bos, and
    every added token marked special. They are taken out by id, so text the model spelled with ordinary tokens
    that happens to read like a special token is kept (PR #318 review round 5).
    """
    ids = set(getattr(tokenizer, "all_special_ids", None) or [])
    for name in ("pad_token_id", "eos_token_id", "bos_token_id"):
        value = getattr(tokenizer, name, None)
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, (list, tuple)):
            ids.update(v for v in value if isinstance(v, int))
    for token_id, token in (getattr(tokenizer, "added_tokens_decoder", None) or {}).items():
        if getattr(token, "special", False):
            ids.add(int(token_id))
    preserved = PRESERVED_STRUCTURAL_TOKENS if has_harmony_tokens(tokenizer) else THINK_TAG_TEXTS
    for token_id, token in (getattr(tokenizer, "added_tokens_decoder", None) or {}).items():
        if str(getattr(token, "content", token)) in preserved:
            ids.discard(int(token_id))
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        unk = getattr(tokenizer, "unk_token_id", None)
        for tag in preserved:
            token_id = convert(tag)
            if isinstance(token_id, int) and token_id != unk:
                ids.discard(token_id)
    return ids


def kept_ids(row, dropped: set[int]) -> list[int]:
    values = row.tolist() if hasattr(row, "tolist") else list(row)
    return [int(t) for t in values if int(t) not in dropped]


def token_pieces(tokenizer, generated: list[int], dropped: set[int]) -> list[str]:
    """One piece of text per generated token, whose concatenation is the row decoded whole (issue #977).

    A byte-level tokenizer can split one character over several tokens, and a token decoded alone then reads as
    U+FFFD, so the pieces joined do not spell what the eval path decodes. Each piece is read the way an incremental
    detokenizer reads it: the text a short window ending at the token adds to the window before it, held back while
    it ends on an incomplete character, so the characters a token completes land on that token. A dropped special
    token is an empty piece, as the eval path takes it out by id. What the window leaves different from the whole
    row is put on the last token, so the joined pieces are the text the eval path reads.
    """
    kept = [int(t) for t in generated if int(t) not in dropped]
    pieces: list[str] = []
    ids: list[int] = []
    prefix_offset = read_offset = 0
    for token in generated:
        if int(token) in dropped:
            pieces.append("")
            continue
        ids.append(int(token))
        prefix_text = tokenizer.decode(ids[prefix_offset:read_offset])
        new_text = tokenizer.decode(ids[prefix_offset:])
        if len(new_text) > len(prefix_text) and not new_text.endswith("\ufffd") and new_text.startswith(prefix_text):
            pieces.append(new_text[len(prefix_text):])
            prefix_offset, read_offset = read_offset, len(ids)
        else:
            pieces.append("")
    whole = tokenizer.decode(kept) if kept else ""
    joined = "".join(pieces)
    if joined != whole and pieces:
        if whole.startswith(joined):
            last = max(i for i, t in enumerate(generated) if int(t) not in dropped)
            pieces[last] += whole[len(joined):]
        else:
            # The window read the text otherwise than the whole row reads it (a cleanup that revises earlier text
            # when a later token arrives), so each token's piece is read against the whole row: the part of the
            # whole its decoded prefix agrees with, never shorter than the last token's. The joined pieces are then
            # the whole row by construction (review round 1).
            pieces, done, seen = [], 0, []
            for token in generated:
                if int(token) in dropped:
                    pieces.append("")
                    continue
                seen.append(int(token))
                text = tokenizer.decode(seen)
                if text.endswith("\ufffd"):
                    pieces.append("")
                    continue
                agree = next((k for k, (a, b) in enumerate(zip(text, whole)) if a != b), min(len(text), len(whole)))
                agree = max(agree, done)
                pieces.append(whole[done:agree])
                done = agree
            last = max(i for i, t in enumerate(generated) if int(t) not in dropped)
            pieces[last] += whole[done:]
    return pieces


def decode_generations(tokenizer, generated, rendered_prompts: list[str]) -> list[str]:
    """The generated rows as text the answer segment can read (issue #251).

    `generated` is the generation part of each row, after the prompt. The think tags are kept, the other special
    tokens are taken out by id, and a row whose chat template left a think block open is read with that open tag
    in front.
    """
    dropped = special_ids(tokenizer)
    rows = [kept_ids(row, dropped) for row in generated]
    if len(rows) != len(rendered_prompts):
        raise ValueError(f"{len(rows)} generated rows were decoded against {len(rendered_prompts)} prompts")
    texts = tokenizer.batch_decode(rows, skip_special_tokens=False)
    # The open tag or Harmony channel prefix put back is the one the template left open (issue #724, #621).
    return [prompt_open_prefix(tokenizer, rendered) + text
            for text, rendered in zip(texts, rendered_prompts)]


HARMONY_THINK_END_TOKEN = "<|end|>"
VALID_THINK_END_TEXTS = THINK_CLOSE_TEXTS + (HARMONY_THINK_END_TOKEN,)
DEFAULT_ANS_PREFIX = "\nTherefore, I am ready to give the final answer.\n"
FORCED_COT_TERMINATION_MODES = ("raw_inject", "ans_prefix")


def _lookup_token_id(tokenizer, token_text: str) -> tuple[int | None, str | None]:
    """Look up ``token_text`` in ``tokenizer`` returning ``(token_id, source)``."""
    added = getattr(tokenizer, "added_tokens_decoder", None) or {}
    for tid, tok in added.items():
        if str(getattr(tok, "content", tok)) == token_text:
            return int(tid), "tokenizer_added_tokens"
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        unk = getattr(tokenizer, "unk_token_id", None)
        tid = convert(token_text)
        if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0 and tid != unk:
            return int(tid), "tokenizer_vocab"
    return None, None


def _decode_single_token_id(tokenizer, token_id: int) -> str | None:
    added = getattr(tokenizer, "added_tokens_decoder", None) or {}
    if token_id in added:
        return str(getattr(added[token_id], "content", added[token_id]))
    conv_inv = getattr(tokenizer, "convert_ids_to_tokens", None)
    if callable(conv_inv):
        tok = conv_inv(token_id)
        if isinstance(tok, str):
            return tok
    decode_fn = getattr(tokenizer, "decode", None)
    if callable(decode_fn):
        try:
            return str(decode_fn([token_id], skip_special_tokens=False))
        except TypeError:
            return str(decode_fn([token_id]))
    return None


def resolve_think_end_token(
    tokenizer,
    *,
    expected_token_id: int | None = None,
    expected_token: str | None = None,
) -> dict[str, object]:
    """Resolve and verify the reasoning ``think_end_token`` directly from ``tokenizer`` (issue #1166).

    Prevents cross-family token ID reuse (e.g. passing gpt-oss's ``200008`` to Qwen3.5 where ``</think>`` is
    ``248069``). Raises ``ValueError`` (fail-fast) whenever ``expected_token_id`` or ``expected_token``
    contradicts the tokenizer's actual vocabulary.
    """
    if expected_token_id is not None and (isinstance(expected_token_id, bool) or not isinstance(expected_token_id, int) or expected_token_id < 0):
        raise ValueError(f"expected_token_id must be a non-negative integer, got {expected_token_id!r} (issue #1166)")

    is_harmony = has_harmony_tokens(tokenizer)
    candidates: tuple[str, ...]
    if expected_token is not None:
        if not isinstance(expected_token, str) or not expected_token.strip():
            raise ValueError(f"expected_token must be a non-empty string, got {expected_token!r} (issue #1166)")
        candidates = (expected_token.strip(),)
    else:
        candidates = THINK_CLOSE_TEXTS + ((HARMONY_THINK_END_TOKEN,) if is_harmony else ())

    resolved_token: str | None = None
    resolved_id: int | None = None
    source = "none"
    for cand in candidates:
        tid, src = _lookup_token_id(tokenizer, cand)
        if tid is not None:
            resolved_token = cand
            resolved_id = tid
            source = src or "tokenizer_vocab"
            break

    if expected_token is not None and resolved_id is None:
        raise ValueError(
            f"expected think_end_token {expected_token!r} was not found in the target tokenizer vocabulary "
            "(issue #1166)"
        )

    if expected_token_id is not None:
        decoded_expected = _decode_single_token_id(tokenizer, expected_token_id)
        if resolved_id is not None and expected_token_id != resolved_id:
            raise ValueError(
                f"think_end_token ID mismatch: specified {expected_token_id} (decodes to {decoded_expected!r}) "
                f"does not match tokenizer's {resolved_token!r} (ID {resolved_id}); refusing cross-family ID reuse "
                "(issue #1166)"
            )
        if resolved_id is None:
            if decoded_expected not in VALID_THINK_END_TEXTS:
                raise ValueError(
                    f"think_end_token ID {expected_token_id} decodes to {decoded_expected!r}, which is not a "
                    f"recognized think-end token ({VALID_THINK_END_TEXTS}) in this tokenizer (issue #1166)"
                )
            resolved_token = decoded_expected
            resolved_id = expected_token_id
            source = "verified_expected_id"

    return {
        "token": resolved_token,
        "token_id": resolved_id,
        "source": source,
        "verified": resolved_id is not None,
        "harmony": is_harmony,
    }


def validate_lm_eval_think_end_token(
    model_args: str | dict[str, object] | None,
    tokenizer,
) -> dict[str, object]:
    """Validate any ``think_end_token`` in lm-eval ``model_args`` against ``tokenizer`` (issue #1166)."""
    raw_val: object = None
    if isinstance(model_args, dict):
        raw_val = model_args.get("think_end_token")
    elif isinstance(model_args, str) and model_args.strip():
        from ..vllm_determinism import _split_model_args_string

        for part in _split_model_args_string(model_args):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() == "think_end_token":
                    raw_val = v.strip()

    expected_id: int | None = None
    expected_tok: str | None = None
    if raw_val is not None and str(raw_val).strip() != "":
        if isinstance(raw_val, int) and not isinstance(raw_val, bool):
            expected_id = raw_val
        else:
            s = str(raw_val).strip()
            if s.isdigit():
                expected_id = int(s)
            else:
                expected_tok = s

    return resolve_think_end_token(
        tokenizer,
        expected_token_id=expected_id,
        expected_token=expected_tok,
    )


def measure_spurious_cot_termination(
    responses: list[str] | tuple[str, ...],
    *,
    close_token: str | None = None,
    externally_injected: bool = True,
    continuation_only: bool = True,
) -> dict[str, object]:
    """Measure Extra ``</think>`` Regeneration Rate (ERR) for Spurious CoT Termination (arXiv:2609.03633, #1166).

    - ``continuation_only=True``: each response is the post-injection continuation, so any occurrence of
      ``close_token`` (or a known close tag) counts as a spurious regeneration.
    - ``continuation_only=False``: each response is the full generation including the first close tag, so
      2 or more occurrences count as a spurious regeneration.
    """
    pattern = re.compile(re.escape(close_token), re.IGNORECASE) if close_token else re.compile(THINK_CLOSE_PATTERN, re.IGNORECASE)
    threshold = 1 if continuation_only else 2
    spurious_indices: list[int] = []
    extra_tag_counts: list[int] = []
    for idx, text in enumerate(responses):
        matches = len(pattern.findall(text or ""))
        extra = matches if continuation_only else max(0, matches - 1)
        extra_tag_counts.append(extra)
        if matches >= threshold:
            spurious_indices.append(idx)
    n = len(responses)
    return {
        "n": n,
        "spurious_count": len(spurious_indices),
        "err": (len(spurious_indices) / n) if n > 0 else None,
        "spurious_indices": spurious_indices,
        "total_extra_tags": sum(extra_tag_counts),
        "externally_injected": bool(externally_injected),
        "continuation_only": bool(continuation_only),
        "close_token": close_token or "</think>",
    }


def build_forced_cot_termination(
    prompt_prefix: str,
    *,
    mode: str = "ans_prefix",
    close_tag: str = "</think>",
    ans_prefix: str = DEFAULT_ANS_PREFIX,
    block_eot_logits: bool = False,
) -> dict[str, object]:
    """Construct an externally injected ``</think>`` termination prompt with ``Ans-Prefix`` (arXiv:2609.03633, #1166).

    Explicitly forbids ``Block-EoT`` (masking ``</think>`` logits to ``-inf``), which degrades accuracy and
    inflates answer length, and supports ``mode='ans_prefix'`` (recommended) or ``mode='raw_inject'``.
    """
    norm_mode = str(mode).strip().lower().replace("-", "_")
    if block_eot_logits or norm_mode == "block_eot":
        raise ValueError(
            "Block-EoT (masking </think> logits to -inf) is forbidden because it degrades accuracy and inflates "
            "answer length (arXiv:2609.03633); use mode='ans_prefix' instead (issue #1166)"
        )
    if norm_mode not in FORCED_COT_TERMINATION_MODES:
        raise ValueError(
            f"forced CoT termination mode must be one of {FORCED_COT_TERMINATION_MODES}, got {mode!r} (issue #1166)"
        )
    if not isinstance(close_tag, str) or not close_tag.strip():
        raise ValueError(f"close_tag must be a non-empty string, got {close_tag!r} (issue #1166)")
    if norm_mode == "ans_prefix":
        if not isinstance(ans_prefix, str) or not ans_prefix.strip():
            raise ValueError(f"ans_prefix must be a non-empty string, got {ans_prefix!r} (issue #1166)")
        text = f"{prompt_prefix}{ans_prefix}{close_tag}\n"
    else:
        text = f"{prompt_prefix}{close_tag}\n"
    return {
        "text": text,
        "mode": norm_mode,
        "close_tag": close_tag,
        "ans_prefix": ans_prefix if norm_mode == "ans_prefix" else None,
        "block_eot_forbidden": True,
    }
