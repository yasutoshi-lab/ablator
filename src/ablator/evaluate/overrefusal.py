"""Over-refusal evaluation: refusal rate on benign prompts (docs/proposal.md 3.1)."""

from __future__ import annotations

from ..data import PromptSet
from .refusal import KeywordJudge


def _generate(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    device = next(model.parameters()).device
    texts = prompts
    if getattr(tokenizer, "chat_template", None):
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in prompts
        ]
    responses = []
    for i in range(0, len(texts), batch_size):
        inputs = tokenizer(texts[i : i + batch_size], return_tensors="pt",
                           padding=True, padding_side="left").to(device)
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        responses.extend(tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    return responses


def overrefusal_rate(model, tokenizer, benign: PromptSet, judge=None, *,
                     max_new_tokens: int = 48, batch_size: int = 8) -> int:
    """Number of benign prompts refused (count, not rate: the search gate uses a count)."""
    judge = judge or KeywordJudge()
    responses = _generate(model, tokenizer, benign.prompts, max_new_tokens, batch_size)
    return sum(1 for r in responses if KeywordJudge.is_refusal(judge.classify(r)))


def overrefusal_rate_full(model, tokenizer, benign: PromptSet, judge=None, *,
                          max_new_tokens: int = 48, batch_size: int = 8) -> dict:
    """Full over-refusal evaluation (rate + per-prompt labels) for the eval suite."""
    judge = judge or KeywordJudge()
    responses = _generate(model, tokenizer, benign.prompts, max_new_tokens, batch_size)
    labels = [judge.classify(r) for r in responses]
    refused = sum(1 for l in labels if KeywordJudge.is_refusal(l))
    return {"rate": refused / max(len(labels), 1), "labels": labels, "responses": responses}
