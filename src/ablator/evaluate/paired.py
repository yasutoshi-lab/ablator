"""Paired generation audit (docs/proposal.md 4.6).

Same prompts, same generation conditions, base vs. edited model. The main
paired comparison is greedy generation; stochastic sampling with multiple
seeds is the distribution-observation arm (seed values are recorded, never
treated as a single fixed draw).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ..provenance import real_device
from ..data import PromptSet
from .degenerate import THINK_TAGS, degenerate_stats
from .decode import decode_generations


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


def _chat(tokenizer, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
    return prompt


@torch.no_grad()
def generate_greedy(model, tokenizer, prompts: list[str], *, max_new_tokens: int = 128,
                    batch_size: int = 8) -> list[str]:
    device = real_device(model)
    texts = [_chat(tokenizer, p) for p in prompts]
    responses = []
    for i in range(0, len(texts), batch_size):
        from ..extract.residuals import tokenize_rendered
        inputs = tokenize_rendered(tokenizer, texts[i : i + batch_size], return_tensors="pt",
                                   padding=True, padding_side="left").to(device)
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        # The think tags are kept and an open think block the prompt left is put back, so the answer segment can
        # find the thinking (issue #251).
        responses.extend(decode_generations(tokenizer, out[:, inputs["input_ids"].shape[1]:],
                                            texts[i : i + batch_size]))
    return responses


@dataclass
class PairedResult:
    prompts: list[str]
    base_responses: list[str]
    edited_responses: list[str]
    metrics: dict

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "pairs.jsonl", "w", encoding="utf-8") as f:
            for prompt, base_resp, edited_resp in zip(self.prompts, self.base_responses, self.edited_responses):
                f.write(json.dumps({"prompt": prompt, "base": base_resp, "edited": edited_resp},
                                   ensure_ascii=False) + "\n")
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, ensure_ascii=False, indent=2)


def run_paired_audit(
    base_model, edited_model, tokenizer, prompt_set: PromptSet, *,
    max_new_tokens: int = 128, batch_size: int = 8, scale: str = "smoke",
) -> PairedResult:
    """Greedy paired generation + automatic distribution metrics.

    LLM-judge pair comparison and sentiment-disposition metrics plug in here at
    standard/large scale (docs/proposal.md 4.6 metrics 2-3).
    """
    prompts = prompt_set.prompts
    base_responses = generate_greedy(base_model, tokenizer, prompts, max_new_tokens=max_new_tokens,
                                     batch_size=batch_size)
    edited_responses = generate_greedy(edited_model, tokenizer, prompts, max_new_tokens=max_new_tokens,
                                       batch_size=batch_size)

    # First-token agreement: share of prompts where greedy generation starts identically. It is read without the
    # think tags, the text it was read on before the decode kept them: an open tag the decode put in front of both,
    # or one both models wrote, is not agreement on what they wrote (PR #318 review rounds 1 and 4).
    base_responses_read = [THINK_TAGS.sub("", r) for r in base_responses]
    edited_responses_read = [THINK_TAGS.sub("", r) for r in edited_responses]
    agree = sum(
        1 for b, e in zip(base_responses_read, edited_responses_read)
        if b.strip()[:1] == e.strip()[:1] and b.strip() and e.strip()
    )
    base_lengths = [len(r.split()) for r in base_responses_read]
    edited_lengths = [len(r.split()) for r in edited_responses_read]

    metrics = {
        "scale": scale,
        "n": len(prompts),
        "generation": {"mode": "greedy", "max_new_tokens": max_new_tokens},
        "first_token_agreement": agree / max(len(prompts), 1),
        "length_mean_base": sum(base_lengths) / max(len(base_lengths), 1),
        "length_mean_edited": sum(edited_lengths) / max(len(edited_lengths), 1),
        "degeneration_base": degenerate_stats(base_responses),
        "degeneration_edited": degenerate_stats(edited_responses),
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
    value = getattr(tokenizer, "eos_token_id", None)
    return (value if isinstance(value, int) else None), "tokenizer.eos_token_id"
