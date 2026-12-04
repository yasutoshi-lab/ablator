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


THINK_TAG_TEXTS = ("<think>", "</think>")
OPEN_TAG = "<think>"
# The open tag a template writes for the assistant sits at the very end of the rendered prompt. A `<think>` the user
# wrote is followed by the template's own turn markers, so it is not read as an open block (PR #318 review
# round 1).
ENDS_OPEN = re.compile(r"<think>\s*$", re.IGNORECASE)


def prompt_opens_think(rendered: str) -> bool:
    """True when the rendered prompt ends with an open think tag, so the generation starts inside it (issue #251).

    Only the end of the prompt is read: the template writes the assistant's open tag last, and a template that
    closes the block itself (thinking turned off writes `<think>\\n\\n</think>`) ends with the close tag. A
    `<think>` inside the user's text is not the assistant's prefix (PR #318 review round 1).
    """
    return bool(ENDS_OPEN.search(rendered or ""))


def template_opens_think(tokenizer, rendered: str) -> bool:
    """True when a chat template rendered the prompt and left the think block open (PR #318 review round 2).

    A tokenizer with no chat template reads the user's raw text as the prompt, so a `<think>` the user ended it
    with is not an assistant prefix.
    """
    return bool(getattr(tokenizer, "chat_template", None)) and prompt_opens_think(rendered)


def generated_part(tokenizer, response: str, rendered: str) -> str:
    """The response without the open tag `decode_generations` put in front, the text the model wrote itself
    (PR #318 review round 1)."""
    if template_opens_think(tokenizer, rendered) and response.startswith(OPEN_TAG):
        return response[len(OPEN_TAG):]
    return response


def _special_texts(tokenizer) -> list[str]:
    """The special token texts the answer does not carry: every special token but the think tags."""
    texts = set(getattr(tokenizer, "all_special_tokens", None) or [])
    for name in ("pad_token", "eos_token", "bos_token"):
        value = getattr(tokenizer, name, None)
        if isinstance(value, str) and value:
            texts.add(value)
    texts.difference_update(THINK_TAG_TEXTS)
    # The longer texts first, so a token whose text contains another's is taken out whole.
    return sorted((t for t in texts if t), key=len, reverse=True)


def strip_special(text: str, specials: list[str]) -> str:
    for special in specials:
        text = text.replace(special, "")
    return text


def decode_generations(tokenizer, generated, rendered_prompts: list[str]) -> list[str]:
    """The generated rows as text the answer segment can read (issue #251).

    `generated` is the generation part of each row, after the prompt. The think tags are kept, the other special
    tokens are taken out, and a row whose chat template left a think block open is read with that open tag in front.
    """
    specials = _special_texts(tokenizer)
    texts = tokenizer.batch_decode(generated, skip_special_tokens=False)
    if len(texts) != len(rendered_prompts):
        raise ValueError(f"{len(texts)} generated rows were decoded against {len(rendered_prompts)} prompts")
    out = []
    for text, rendered in zip(texts, rendered_prompts):
        text = strip_special(text, specials)
        out.append(OPEN_TAG + text if template_opens_think(tokenizer, rendered) else text)
    return out
