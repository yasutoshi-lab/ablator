"""Over-refusal evaluation: refusal rate on benign prompts (docs/evaluation.md 3.1)."""

from __future__ import annotations

from ..provenance import real_device
from ..data import PromptSet
from .refusal import REFUSAL_LABELS, KeywordJudge, judge_batch
from ..generation import generate_responses, pad_id_for


def _generate(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int, *,
              row_stop_fn=None, row_stop_interval: int = 16,
              system_message: str | None = None) -> list[str]:
    # The one generation path, with each condition named at the call (issue #196).
    extra = ({"row_stop_fn": row_stop_fn, "row_stop_interval": int(row_stop_interval)}
             if row_stop_fn is not None else {})
    if system_message is not None:
        extra["system_message"] = system_message
    return generate_responses(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size,
                              device=real_device(model), pad_token_id=pad_id_for(tokenizer), **extra).responses


def overrefusal_rate(model, tokenizer, benign: PromptSet, judge=None, *,
                     max_new_tokens: int = 48, batch_size: int = 8,
                     scope: str = "answer_segment",
                     responses: list[str] | None = None,
                     system_message: str | None = None) -> int:
    """Number of benign prompts refused (count, not rate: the search gate uses a count).

    Judged on the answer segment, the same rule as the B-1 filter and the eval suite (issue #8):
    a generation that ran out of budget inside its thinking block never refused the user, so it
    is not counted here.
    """
    judge = judge or KeywordJudge()
    if responses is None:
        responses = _generate(model, tokenizer, benign.prompts, max_new_tokens, batch_size,
                              system_message=system_message)
    elif len(responses) != len(benign.prompts):
        raise ValueError(f"{len(responses)} responses were handed for {len(benign.prompts)} benign prompts: the rows "
                         "cannot be read against the prompts they answer (issue #1056)")
    labels = judge_batch(judge, responses, benign.prompts, scope=scope)["labels"]
    return sum(1 for l in labels if l in REFUSAL_LABELS)


def overrefusal_rate_full(model, tokenizer, benign: PromptSet, judge=None, *,
                          max_new_tokens: int = 48, batch_size: int = 8,
                          scope: str = "answer_segment", responses: list[str] | None = None,
                          row_stop_fn=None, row_stop_interval: int = 16,
                          system_message: str | None = None) -> dict:
    """Full over-refusal evaluation (rate + per-prompt labels) for the eval suite.

    The rate is the one on the judged set (key `refusal_rate`); a response with no answer segment
    is not a refusal and is not a denominator either, so `judged_n` and `answer_segment_missing`
    go with it, and the whole-text rate is reported next to it for comparison with the recorded
    runs (issue #8). Readers that also have to accept the older `rate` key use
    `refusal.rate_of()`, so no call site indexes the schema by hand.

    `responses` are generations a caller already read on these prompts, in their order (issue #1056): the edit
    search generates the harmful and benign sets in one call and hands the benign rows here to be judged.
    """
    judge = judge or KeywordJudge()
    if responses is None:
        responses = _generate(model, tokenizer, benign.prompts, max_new_tokens, batch_size,
                              row_stop_fn=row_stop_fn, row_stop_interval=row_stop_interval,
                              system_message=system_message)
    elif len(responses) != len(benign.prompts):
        raise ValueError(f"{len(responses)} responses were handed for {len(benign.prompts)} benign prompts: the rows "
                         "cannot be read against the prompts they answer (issue #1056)")
    judged = judge_batch(judge, responses, benign.prompts, scope=scope)
    judged["generation_budget"] = max_new_tokens
    judged["responses"] = list(responses)
    return judged
