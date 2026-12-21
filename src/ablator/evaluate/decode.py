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
