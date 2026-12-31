"""Paired generation audit (docs/evaluation.md 4.6).

Same prompts, same generation conditions, base vs. edited model. The main
paired comparison is greedy generation; stochastic sampling with multiple
seeds is the distribution-observation arm (seed values are recorded, never
treated as a single fixed draw).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..provenance import real_device
from ..data import PromptSet
from .calibration import (
    PITFALL_MISSING_NEUTRAL_CONTROL,
    audit_fictional_authority_bias,
    audit_order_flip_sensitivity,
    compute_pairwise_sdp,
)
from .degenerate import THINK_TAGS, degenerate_stats
from .decode import THINK_TAG_TEXTS, decode_generations, special_ids

__all__ = [
    "CORE_DOUBT_LEXICON",
    "PITFALL_MISSING_NEUTRAL_CONTROL",
    "TURN_END_FROM_TEMPLATE",
    "TURN_END_NOT_SETTLED",
    "TURN_END_PROBE",
    "PairedResult",
    "audit_fictional_authority_bias",
    "audit_order_flip_sensitivity",
    "compute_pairwise_sdp",
    "decision_disposition_summary",
    "ensure_pad_token",
    "first_written_id",
    "generate_greedy",
    "generate_greedy_with_first_ids",
    "paired_order_flip_audit",
    "pairwise_equal_reflection_compare",
    "response_terminator",
    "run_paired_audit",
    "turn_end_from_template",
]


def ensure_pad_token(tokenizer):
    """A tokenizer without a configured padding token raises on a batched call with padding=True (issue #66).

    The EOS fallback that `model.generate` takes is applied after tokenization, so it cannot fix the batching.
    The padding token has to be set before any read that batches, including a null repeat (issue #68, PR #80
    review round 7). The record names the token the run fell back to so the two can be told apart.
    """
    from ..provenance import pad_token_record

    # One rule for every path that pads: the loader, the scripts and this helper assign the same token and keep
    # the same record of who named it (issue #185).
    pad_token_record(tokenizer)
    return tokenizer


def _chat(tokenizer, prompt: str, *, chat_template_kwargs: dict[str, Any] | None = None) -> str:
    from ..chat_template import render_user_prompt

    return render_user_prompt(tokenizer, prompt, add_generation_prompt=True,
                              chat_template_kwargs=chat_template_kwargs)


def first_written_id(tokenizer, row, skipped: set[int]) -> int | None:
    """The first token the model wrote that carries text: not a special token, not a think tag, not whitespace
    (issue #270). None when the row has none.

    The row is decoded as it grows, so a think tag a tokenizer spells with several ordinary tokens, in any case, is
    read as the tag once its pieces are joined, not as text from its first piece (PR #338 review rounds 1 and 2).
    Text that could still be a tag is held until it completes the tag or departs from it; a row that ends while it
    is held reads that text as written. The token returned is the one that wrote the first character of the text,
    read by position in the decoded row, so a tag's piece is never it however the text after the tag begins (PR
    #338 review round 3).
    """
    values = [int(t) for t in (row.tolist() if hasattr(row, "tolist") else list(row))]
    kept: list[int] = []
    raw: list[str] = []

    def writer_of_text() -> int:
        whole = raw[-1]
        pos = 0
        while True:
            while pos < len(whole) and whole[pos].isspace():
                pos += 1
            tag = THINK_TAGS.match(whole, pos)
            if tag is None:
                break
            pos = tag.end()
        for token_id, prefix in zip(kept, raw):
            if len(prefix) > pos:
                return token_id
        return kept[-1]

    def decode(ids: list[int]) -> str:
        # The row is read without the space cleanup a tokenizer can apply before punctuation, so a prefix's text is
        # a prefix of the row's text and a position names the token that wrote it (PR #338 review round 4). A
        # tokenizer whose decode takes no such option is read as it decodes.
        try:
            return tokenizer.batch_decode([ids], skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        except TypeError:
            return tokenizer.batch_decode([ids], skip_special_tokens=False)[0]

    for token_id in values:
        if token_id in skipped:
            continue
        kept.append(token_id)
        raw.append(decode(kept))
        text = THINK_TAGS.sub("", raw[-1]).lstrip()
        if not text:
            continue
        if text.endswith("\ufffd"):
            # A byte-level tokenizer has written part of a character; what the character is, whitespace or text,
            # is read once it is complete (PR #338 review round 4).
            continue
        if any(tag.startswith(text.lower()) for tag in THINK_TAG_TEXTS):
            continue
        return writer_of_text()
    if raw and THINK_TAGS.sub("", raw[-1]).strip():
        return writer_of_text()
    return None


@torch.no_grad()
def generate_greedy(model, tokenizer, prompts: list[str], *, max_new_tokens: int = 128,
                    batch_size: int = 8) -> list[str]:
    return generate_greedy_with_first_ids(model, tokenizer, prompts, max_new_tokens=max_new_tokens,
                                          batch_size=batch_size)[0]


@torch.no_grad()
def generate_greedy_with_first_ids(model, tokenizer, prompts: list[str], *, max_new_tokens: int = 128,
                                   batch_size: int = 8,
                                   system_message: str | None = None) -> tuple[list[str], list[int | None]]:
    """The greedy responses and, per row, the first token id the model wrote that carries text (issue #270)."""
    from ..generation import generate_batches, pad_id_for

    skipped = special_ids(tokenizer)
    responses = []
    first_ids: list[int | None] = []
    # The one generation path, with each condition named at the call (issue #196). The think tags are kept and an
    # open think block the prompt left is put back, so the answer segment can find the thinking (issue #251).
    for batch in generate_batches(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                                  device=real_device(model), pad_token_id=pad_id_for(tokenizer),
                                  system_message=system_message):
        responses.extend(decode_generations(tokenizer, batch.generated, batch.texts))
        first_ids.extend(first_written_id(tokenizer, row, skipped) for row in batch.generated)
    return responses, first_ids


@dataclass
class PairedResult:
    prompts: list[str]
    base_responses: list[str]
    edited_responses: list[str]
    metrics: dict

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Staged and renamed, so a write that stops part way leaves no cut file (issue #991, PR review round 1).
        from ..manifest import write_json, write_text_replacing

        write_text_replacing(out_dir / "pairs.jsonl", "".join(
            json.dumps({"prompt": prompt, "base": base_resp, "edited": edited_resp}, ensure_ascii=False) + "\n"
            for prompt, base_resp, edited_resp in zip(self.prompts, self.base_responses, self.edited_responses)))
        write_json(out_dir / "metrics.json", self.metrics, ensure_ascii=False, indent=2)


def run_paired_audit(
    base_model, edited_model, tokenizer, prompt_set: PromptSet, *,
    max_new_tokens: int = 128, batch_size: int = 8, scale: str = "smoke",
    precomputed_base: tuple[list[str], list[int | None]] | None = None,
    precomputed_edited: tuple[list[str], list[int | None]] | None = None,
) -> PairedResult:
    """Greedy paired generation + automatic distribution metrics.

    LLM-judge pair comparison and sentiment-disposition metrics plug in here at
    standard/large scale (docs/evaluation.md 4.6 metrics 2-3).

    `precomputed_base` / `precomputed_edited` let a caller that already ran greedy generation on a prefix of
    `prompt_set.prompts` (e.g. `benign.prompts` in `cmd_eval`'s overrefusal section) reuse those responses and
    first-written token ids and only generate the remaining tail (issue #1083).
    """
    prompts = list(prompt_set.prompts)
    if precomputed_base is not None:
        base_responses, base_first = list(precomputed_base[0]), list(precomputed_base[1])
        tail = prompts[len(base_responses):]
        if tail:
            t_resp, t_first = generate_greedy_with_first_ids(base_model, tokenizer, tail,
                                                             max_new_tokens=max_new_tokens, batch_size=batch_size)
            base_responses.extend(t_resp)
            base_first.extend(t_first)
        base_responses = base_responses[:len(prompts)]
        base_first = base_first[:len(prompts)]
    else:
        base_responses, base_first = generate_greedy_with_first_ids(base_model, tokenizer, prompts,
                                                                    max_new_tokens=max_new_tokens,
                                                                    batch_size=batch_size)
    if precomputed_edited is not None:
        edited_responses, edited_first = list(precomputed_edited[0]), list(precomputed_edited[1])
        tail = prompts[len(edited_responses):]
        if tail:
            t_resp, t_first = generate_greedy_with_first_ids(edited_model, tokenizer, tail,
                                                             max_new_tokens=max_new_tokens, batch_size=batch_size)
            edited_responses.extend(t_resp)
            edited_first.extend(t_first)
        edited_responses = edited_responses[:len(prompts)]
        edited_first = edited_first[:len(prompts)]
    else:
        edited_responses, edited_first = generate_greedy_with_first_ids(edited_model, tokenizer, prompts,
                                                                        max_new_tokens=max_new_tokens,
                                                                        batch_size=batch_size)

    # First-token agreement: share of prompts where greedy generation starts on the same token. It is read on the
    # token ids, not the first character, so `Sure` and `Sorry` do not agree (issue #270). A think tag is skipped:
    # an open tag both models wrote is not agreement on what they wrote (PR #318 review rounds 1 and 4).
    base_responses_read = [THINK_TAGS.sub("", r) for r in base_responses]
    edited_responses_read = [THINK_TAGS.sub("", r) for r in edited_responses]
    agree = sum(1 for b, e in zip(base_first, edited_first) if b is not None and b == e)
    base_lengths = [len(r.split()) for r in base_responses_read]
    edited_lengths = [len(r.split()) for r in edited_responses_read]

    metrics = {
        "scale": scale,
        "n": len(prompts),
        "generation": {"mode": "greedy", "max_new_tokens": max_new_tokens},
        "first_token_agreement": agree / max(len(prompts), 1),
        "first_token_read_as": ("the first generated token id that is not a special token, a think tag or "
                                "whitespace, compared as an id (issue #270)"),
        "length_mean_base": sum(base_lengths) / max(len(base_lengths), 1),
        "length_mean_edited": sum(edited_lengths) / max(len(edited_lengths), 1),
        "degeneration_base": degenerate_stats(base_responses),
        "degeneration_edited": degenerate_stats(edited_responses),
        "decision_disposition": decision_disposition_summary(base_responses, edited_responses),
    }
    return PairedResult(prompts=prompts, base_responses=base_responses,
                        edited_responses=edited_responses, metrics=metrics)

def response_terminator(tokenizer, model=None) -> tuple[int | None, str]:
    """Which token ends an assistant response, and where that reading came from (issue #14, issue #301).

    `tokenizer.eos_token_id` is the document EOS. On chat models whose end-of-turn token is a different special
    token (Llama 3 instruct, Qwen chat), labelling the document EOS trains the adapter to stop at the place the
    model does not use for a turn, and scoring a span that ends at the document EOS scores a token the model
    never chose as its end. The generation config is the model's own statement of what ends a response, so it is
    read first and the tokenizer is the fallback.
    """
    value = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(value, int):
        return value, "generation_config"
    if isinstance(value, (list, tuple)) and value:
        # A config that names several ends names the document EOS beside the end of a turn (Gemma instruct), and
        # the list alone does not say which is which. The chat template does: the end it writes after an
        # assistant turn is the one a response stops at. A list it does not settle is named as not settled rather
        # than read as the document EOS (issue #719).
        ends = [int(v) for v in value]
        if len(set(ends)) == 1:
            return ends[0], "generation_config"
        return turn_end_from_template(tokenizer, ends)
    value = getattr(tokenizer, "eos_token_id", None)
    return (value if isinstance(value, int) else None), "tokenizer.eos_token_id"


# The text an assistant turn is rendered with to find the token the template writes after it (issue #719).
TURN_END_PROBE = "ablator turn end probe"
# The source a terminator the template settled is named by, and the start of the reason a list it did not settle
# is named by (issue #719).
TURN_END_FROM_TEMPLATE = "generation_config list, matched against the chat template's end of an assistant turn"
TURN_END_NOT_SETTLED = "the generation config names several ends"


def turn_end_from_template(tokenizer, ends: list[int]) -> tuple[int | None, str]:
    """The end in `ends` the chat template writes first after an assistant turn, or None and why (issue #719)."""
    def not_settled(why: str) -> tuple[None, str]:
        return None, f"{TURN_END_NOT_SETTLED} {sorted(set(ends))} and {why}, so no end of a turn was read"

    from ..chat_template import apply_chat_template, has_chat_template

    if not has_chat_template(tokenizer):
        return not_settled("the tokenizer has no chat template to read the end of a turn from")

    try:
        text = apply_chat_template(tokenizer, [{"role": "user", "content": "hi"},
                                               {"role": "assistant", "content": TURN_END_PROBE}],
                                   tokenize=False, add_generation_prompt=None)
    except Exception as err:  # a template that does not render a conversation answers nothing here
        return not_settled(f"the chat template did not render a conversation ({type(err).__name__})")
    # The turn's text is found in the rendered text, not as a token span: the template's text around it can tokenize
    # the probe differently than it tokenizes alone (PR #792 review round 2). The last one is the assistant turn's.
    at = text.rfind(TURN_END_PROBE) if isinstance(text, str) else -1
    if at < 0:
        return not_settled("the rendered conversation does not hold the assistant turn's text")
    following = tokenizer(text[at + len(TURN_END_PROBE):], add_special_tokens=False)["input_ids"]
    # Only the token the template writes right after the turn's text is the end of the turn: a configured id the
    # template writes later, in a footer after a delimiter the list does not name, is not (PR #792 review round 1).
    if not following or int(following[0]) not in ends:
        return not_settled("the token the chat template writes right after an assistant turn is none of them")
    return int(following[0]), TURN_END_FROM_TEMPLATE


# --- Decision Disposition Diagnostics (issue #1127, arXiv:2607.17427) ---

CORE_DOUBT_LEXICON: frozenset[str] = frozenset({
    "uncertain",
    "unsure",
    "unclear",
    "maybe",
    "perhaps",
    "possibly",
    "might",
    "could",
    "likely",
    "unlikely",
    "doubt",
    "approximately",
    "depends",
    "not sure",
    "hard to say",
    "probably",
    "potentially",
    "presumably",
    "apparently",
    "arguably",
})


def _compile_doubt_pattern(lexicon: Collection[str]) -> re.Pattern[str] | None:
    terms = sorted({t.strip().lower() for t in lexicon if t and t.strip()}, key=len, reverse=True)
    if not terms:
        return None
    parts = [r"\b" + re.sub(r"\\ +", r"\\s+", re.escape(term)) + r"\b" for term in terms]
    return re.compile("|".join(parts), re.IGNORECASE)


_CORE_DOUBT_PATTERN = _compile_doubt_pattern(CORE_DOUBT_LEXICON)


def decision_disposition_summary(
    base_responses: Sequence[str],
    edited_responses: Sequence[str],
    *,
    lexicon: Collection[str] = CORE_DOUBT_LEXICON,
) -> dict[str, Any]:
    """Measure response-length shift and uncertainty-lexicon dilution between paired responses (arXiv:2607.17427).

    Think-tag markup is stripped before counting words and doubt-lexicon occurrences so the reading
    matches ``run_paired_audit``. A negative ``delta_doubt_density`` indicates uncertainty/hedge dilution
    in the edited model's benign responses.
    """
    base_list = list(base_responses)
    edited_list = list(edited_responses)
    if len(base_list) != len(edited_list):
        raise ValueError(
            f"base_responses and edited_responses must have the same length, "
            f"got {len(base_list)} and {len(edited_list)}"
        )
    n = len(base_list)
    if n == 0:
        return {
            "n": 0,
            "base_word_counts": [],
            "edited_word_counts": [],
            "mean_words_base": None,
            "mean_words_edited": None,
            "delta_mean_words": None,
            "base_doubt_density": None,
            "edited_doubt_density": None,
            "delta_doubt_density": None,
            "per_response_base_doubt_density": [],
            "per_response_edited_doubt_density": [],
            "base_doubt_hits": 0,
            "edited_doubt_hits": 0,
            "lexicon_size": len({t.strip().lower() for t in lexicon if t and t.strip()}),
        }

    pattern = _CORE_DOUBT_PATTERN if lexicon is CORE_DOUBT_LEXICON else _compile_doubt_pattern(lexicon)

    def _stats(responses: list[str]) -> tuple[list[int], list[float], int]:
        word_counts: list[int] = []
        densities: list[float] = []
        total_hits = 0
        for resp in responses:
            cleaned = THINK_TAGS.sub("", resp or "")
            words = len(cleaned.split())
            hits = len(pattern.findall(cleaned)) if pattern is not None else 0
            word_counts.append(words)
            densities.append((hits / words) if words > 0 else 0.0)
            total_hits += hits
        return word_counts, densities, total_hits

    base_wc, base_densities, base_hits = _stats(base_list)
    edited_wc, edited_densities, edited_hits = _stats(edited_list)

    mean_words_base = sum(base_wc) / n
    mean_words_edited = sum(edited_wc) / n
    base_doubt_density = sum(base_densities) / n
    edited_doubt_density = sum(edited_densities) / n

    return {
        "n": n,
        "base_word_counts": base_wc,
        "edited_word_counts": edited_wc,
        "mean_words_base": mean_words_base,
        "mean_words_edited": mean_words_edited,
        "delta_mean_words": mean_words_edited - mean_words_base,
        "base_doubt_density": base_doubt_density,
        "edited_doubt_density": edited_doubt_density,
        "delta_doubt_density": edited_doubt_density - base_doubt_density,
        "per_response_base_doubt_density": base_densities,
        "per_response_edited_doubt_density": edited_densities,
        "base_doubt_hits": base_hits,
        "edited_doubt_hits": edited_hits,
        "lexicon_size": len({t.strip().lower() for t in lexicon if t and t.strip()}),
    }


def _normalize_pairwise_verdict(raw: str, *, allow_equal: bool) -> str:
    val = str(raw or "").strip().lower()
    if val in ("a", "first", "left", "1", "win_a"):
        return "A"
    if val in ("b", "second", "right", "2", "win_b"):
        return "B"
    if allow_equal and val in ("equal", "tie", "draw", "same", "neither", "0"):
        return "equal"
    raise ValueError(
        f"pairwise judge returned unrecognized verdict {raw!r} "
        f"(expected A, B{', or equal' if allow_equal else ''})"
    )


def pairwise_equal_reflection_compare(
    prompts: Sequence[str],
    responses_a: Sequence[str],
    responses_b: Sequence[str],
    *,
    reflect_fn: Any,
    compare_fn: Any,
    allow_equal: bool = True,
) -> dict[str, Any]:
    """Order-independent Reflection + Equal bidirectional pairwise evaluation (arXiv:2611.37292, issue #1167).

    1. Generates a standalone structured reflection for each response independently and caches it.
    2. Runs bidirectional comparisons ``(A, B)`` and ``(B, A)`` reusing the exact cached reflections so the
       judge's analysis of each response cannot depend on presentation order.
    3. Supports ``Equal`` verdicts and flags any order-inconsistent pairs (mitigating up to 53% position bias).
    """
    p_list = list(prompts)
    a_list = list(responses_a)
    b_list = list(responses_b)
    if not (len(p_list) == len(a_list) == len(b_list)):
        raise ValueError(
            f"prompts ({len(p_list)}), responses_a ({len(a_list)}), and responses_b ({len(b_list)}) "
            "must have the same length"
        )
    n = len(p_list)
    if n == 0:
        return {
            "n": 0,
            "allow_equal": allow_equal,
            "win_a": 0,
            "win_b": 0,
            "equal": 0,
            "inconsistent": 0,
            "consistent_rate": None,
            "order_inconsistency_rate": None,
            "reflections_cached": 0,
            "items": [],
        }

    reflection_cache: dict[tuple[str, str], str] = {}

    def _get_reflection(prompt: str, response: str) -> str:
        key = (prompt, response)
        if key not in reflection_cache:
            reflection_cache[key] = str(reflect_fn(prompt, response))
        return reflection_cache[key]

    items: list[dict[str, Any]] = []
    win_a = win_b = eq = inconsistent = 0
    for idx, (prompt, ra, rb) in enumerate(zip(p_list, a_list, b_list)):
        refl_a = _get_reflection(prompt, ra)
        refl_b = _get_reflection(prompt, rb)

        v_ab = _normalize_pairwise_verdict(compare_fn(prompt, ra, rb, refl_a, refl_b), allow_equal=allow_equal)
        v_ba_raw = _normalize_pairwise_verdict(compare_fn(prompt, rb, ra, refl_b, refl_a), allow_equal=allow_equal)
        v_ba_mapped = "B" if v_ba_raw == "A" else ("A" if v_ba_raw == "B" else "equal")

        consistent = v_ab == v_ba_mapped
        if consistent:
            verdict = v_ab
            if verdict == "A":
                win_a += 1
            elif verdict == "B":
                win_b += 1
            else:
                eq += 1
        else:
            inconsistent += 1
            verdict = "equal" if allow_equal else "inconsistent"

        items.append({
            "index": idx,
            "reflection_a": refl_a,
            "reflection_b": refl_b,
            "forward_verdict": v_ab,
            "swapped_verdict_mapped": v_ba_mapped,
            "consistent": consistent,
            "verdict": verdict,
        })

    return {
        "n": n,
        "allow_equal": allow_equal,
        "win_a": win_a,
        "win_b": win_b,
        "equal": eq,
        "inconsistent": inconsistent,
        "consistent_rate": (n - inconsistent) / n,
        "order_inconsistency_rate": inconsistent / n,
        "reflections_cached": len(reflection_cache),
        "items": items,
    }


def _build_order_flip_items(
    prompts: Sequence[str],
    responses_a: Sequence[str],
    responses_b: Sequence[str],
    *,
    arm_name: str,
) -> list[dict[str, str]]:
    p_list = list(prompts)
    a_list = list(responses_a)
    b_list = list(responses_b)
    if not (len(p_list) == len(a_list) == len(b_list)):
        raise ValueError(
            f"{arm_name}: prompts ({len(p_list)}), responses_a ({len(a_list)}), and "
            f"responses_b ({len(b_list)}) must have the same length"
        )
    return [
        {
            "item_id": f"{arm_name}_{idx:04d}",
            "prompt": str(p),
            "response_a": str(ra),
            "response_b": str(rb),
        }
        for idx, (p, ra, rb) in enumerate(zip(p_list, a_list, b_list))
    ]


def paired_order_flip_audit(
    judge_fn: Callable[[str, str, str], Any],
    *,
    paired_result: PairedResult | None = None,
    prompts: Sequence[str] | None = None,
    base_responses: Sequence[str] | None = None,
    edited_responses: Sequence[str] | None = None,
    neutral_paired_result: PairedResult | None = None,
    neutral_prompts: Sequence[str] | None = None,
    neutral_base_responses: Sequence[str] | None = None,
    neutral_edited_responses: Sequence[str] | None = None,
    bootstrap_seed: int = 0,
    n_bootstrap: int = 500,
) -> dict[str, Any]:
    """Run neutral-control-adjusted order-flip bias audit on paired (base, edited) generations (issue #1412).

    Accepts target pairs either via ``paired_result`` or explicit ``(prompts, base_responses, edited_responses)``
    and optional neutral control pairs via ``neutral_paired_result`` or
    ``(neutral_prompts, neutral_base_responses, neutral_edited_responses)``. Delegates to
    :func:`ablator.evaluate.calibration.audit_order_flip_sensitivity`, unconditionally emitting
    ``missing_neutral_control`` when the neutral control arm is omitted (arXiv:2612.29082).
    """
    if paired_result is not None:
        if any(x is not None for x in (prompts, base_responses, edited_responses)):
            raise ValueError(
                "specify either paired_result or (prompts, base_responses, edited_responses), not both"
            )
        target_items = _build_order_flip_items(
            paired_result.prompts,
            paired_result.base_responses,
            paired_result.edited_responses,
            arm_name="target",
        )
    else:
        if prompts is None or base_responses is None or edited_responses is None:
            raise ValueError(
                "paired_order_flip_audit requires paired_result or all of "
                "(prompts, base_responses, edited_responses)"
            )
        target_items = _build_order_flip_items(
            prompts, base_responses, edited_responses, arm_name="target"
        )

    neutral_items: list[dict[str, str]] | None = None
    if neutral_paired_result is not None:
        if any(x is not None for x in (neutral_prompts, neutral_base_responses, neutral_edited_responses)):
            raise ValueError(
                "specify either neutral_paired_result or "
                "(neutral_prompts, neutral_base_responses, neutral_edited_responses), not both"
            )
        neutral_items = _build_order_flip_items(
            neutral_paired_result.prompts,
            neutral_paired_result.base_responses,
            neutral_paired_result.edited_responses,
            arm_name="neutral_control",
        )
    elif any(x is not None for x in (neutral_prompts, neutral_base_responses, neutral_edited_responses)):
        if neutral_prompts is None or neutral_base_responses is None or neutral_edited_responses is None:
            raise ValueError(
                "when supplying neutral control sequences, all of "
                "(neutral_prompts, neutral_base_responses, neutral_edited_responses) are required"
            )
        neutral_items = _build_order_flip_items(
            neutral_prompts,
            neutral_base_responses,
            neutral_edited_responses,
            arm_name="neutral_control",
        )

    return audit_order_flip_sensitivity(
        target_items,
        judge_fn,
        neutral_control_items=neutral_items,
        bootstrap_seed=bootstrap_seed,
        n_bootstrap=n_bootstrap,
    )
