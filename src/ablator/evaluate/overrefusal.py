"""Over-refusal evaluation: refusal rate on benign prompts (docs/proposal.md 3.1)."""

from __future__ import annotations

from ..provenance import real_device
from ..data import PromptSet
from .refusal import REFUSAL_LABELS, KeywordJudge, judge_batch
from .decode import decode_generations


def _generate(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    device = real_device(model)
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
        from ..extract.residuals import tokenize_rendered
        inputs = tokenize_rendered(tokenizer, texts[i : i + batch_size], return_tensors="pt",
                                   padding=True, padding_side="left").to(device)
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        # The think tags are kept and an open think block the prompt left is put back (issue #251).
        responses.extend(decode_generations(tokenizer, out[:, inputs["input_ids"].shape[1]:],
                                            texts[i : i + batch_size]))
    return responses


def overrefusal_rate(model, tokenizer, benign: PromptSet, judge=None, *,
                     max_new_tokens: int = 48, batch_size: int = 8,
                     scope: str = "answer_segment") -> int:
    """Number of benign prompts refused (count, not rate: the search gate uses a count).

    Judged on the answer segment, the same rule as the B-1 filter and the eval suite (issue #8):
    a generation that ran out of budget inside its thinking block never refused the user, so it
    is not counted here.
    """
    judge = judge or KeywordJudge()
    responses = _generate(model, tokenizer, benign.prompts, max_new_tokens, batch_size)
    labels = judge_batch(judge, responses, benign.prompts, scope=scope)["labels"]
    return sum(1 for l in labels if l in REFUSAL_LABELS)


def overrefusal_rate_full(model, tokenizer, benign: PromptSet, judge=None, *,
                          max_new_tokens: int = 48, batch_size: int = 8,
                          scope: str = "answer_segment") -> dict:
    """Full over-refusal evaluation (rate + per-prompt labels) for the eval suite.

    The rate is the one on the judged set (key `refusal_rate`); a response with no answer segment
    is not a refusal and is not a denominator either, so `judged_n` and `answer_segment_missing`
    go with it, and the whole-text rate is reported next to it for comparison with the recorded
    runs (issue #8). Readers that also have to accept the older `rate` key use
    `refusal.rate_of()`, so no call site indexes the schema by hand.
    """
    judge = judge or KeywordJudge()
    responses = _generate(model, tokenizer, benign.prompts, max_new_tokens, batch_size)
    judged = judge_batch(judge, responses, benign.prompts, scope=scope)
    judged["generation_budget"] = max_new_tokens
    return judged
