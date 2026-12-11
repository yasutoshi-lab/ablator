"""The generation budget extract, edit and eval judge refusals under (issue #611).

The three steps had their own defaults (64, 48 and 64 tokens), so one run judged its filter, its search and its
held-out rate under three budgets, and a model whose template opens a thinking block ended every generation inside it:
the answer-segment rule then had nothing to judge. Extract now decides the budget from the template when the call
names none, and edit and eval read the budget extract recorded, so the three steps judge under one budget.
"""

from __future__ import annotations

from typing import Any

# The budget a template that does not think is judged under: the extract default since issue #19.
NON_THINKING_BUDGET = 64
# The budget a thinking template is judged under: the capability evaluation's `max_new_tokens` in
# configs/eval/default.yaml, the budget this code already reads a thinking model's answers under.
THINKING_BUDGET = 1024
# The defaults edit and eval put before issue #611, read for a run whose extract recorded no budget.
EARLIER_DEFAULTS = {"edit": 48, "eval": 64}


def template_thinks(tokenizer) -> tuple[bool, str]:
    """Whether the chat template makes the model think before it answers, and what that was read from.

    The generation prompt is the part the template adds when asked for one, read as the difference between the two
    renderings. A prompt that opens a think block thinks; one that puts a closed block (an empty one a template puts
    when thinking is turned off) does not. A template that adds no tag there but takes `enable_thinking` leaves the
    model to open the block itself, the way Qwen3 does. A `<think>` the template reads only on earlier assistant
    turns is not read as thinking (review round 1).
    """
    from .evaluate.decode import OPEN_TAG

    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return False, "the tokenizer carries no chat template"
    messages = [{"role": "user", "content": "x"}]
    try:
        with_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        without = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception as exc:  # noqa: BLE001 -- a template this code cannot render is not read as thinking
        return False, f"the template could not be rendered ({type(exc).__name__}), so it is not read as thinking"
    if not isinstance(with_prompt, str) or not isinstance(without, str):
        return False, "the template rendered no text"
    added = with_prompt[len(without):] if with_prompt.startswith(without) else with_prompt
    close_tag = OPEN_TAG.replace("<", "</", 1)
    last_open, last_close = added.rfind(OPEN_TAG), added.rfind(close_tag)
    if last_open >= 0 and last_close < last_open:
        return True, "the generation prompt leaves a think block open"
    if last_close >= 0:
        return False, "the generation prompt puts a closed think block, so the model answers without thinking"
    if isinstance(template, str) and "enable_thinking" in template and OPEN_TAG in template:
        return True, "the template takes enable_thinking and leaves the model to open the think block itself"
    return False, "the generation prompt opens no think block"


def extract_budget(named: int | None, tokenizer) -> tuple[int, str]:
    """The budget extract judges under, and the sentence that names where it came from."""
    if named is not None:
        return int(named), "the flag the call named"
    thinks, why = template_thinks(tokenizer)
    if thinks:
        return THINKING_BUDGET, (f"the default for a thinking template ({why}): the capability evaluation's budget, so "
                                 "the answer after the think block is reached (issue #611)")
    return NON_THINKING_BUDGET, f"the default for a template that does not think ({why}) (issue #611)"


def recorded_budget(manifest: dict[str, Any]) -> int | None:
    """The budget the run's extract judged under, or None for a run whose extract recorded none."""
    value = ((manifest.get("contrast_set") or {}).get("b1_filter") or {}).get("generation_budget")
    return int(value) if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def step_budget(named: int | None, manifest: dict[str, Any], step: str) -> tuple[int, str]:
    """The budget edit or eval judges under: the flag, else the one extract recorded, else the earlier default."""
    if named is not None:
        return int(named), "the flag the call named"
    recorded = recorded_budget(manifest)
    if recorded is not None:
        return recorded, "the budget the run's extract judged its filter under (issue #611)"
    return EARLIER_DEFAULTS[step], (f"the default {step} put before issue #611: the run's extract recorded no budget "
                                    "to read")


# The widest cap the budget probe is read under once more when its generations reached the cap (issue #611): four
# times the thinking budget, so a remeasure stays one generation pass the run can afford.
PROBE_CAP_CEILING = 4096


def wider_probe_cap(cap: int, model, tokenizer, prompts: list[str]) -> tuple[int | None, str]:
    """The cap a probe that reached `cap` is read once more under, or None with the reason no wider one fits.

    Four times the cap, up to `PROBE_CAP_CEILING`, and inside the context the model holds once the longest prompt is
    taken out of it (review round 1). The prompt is read the way the generation reads it, rendered by the template
    and tokenized on the same path, so a template's own tokens are counted (review round 2). A model that names no
    context is read under the ceiling alone.
    """
    from .extract.residuals import tokenize_rendered
    from .generation import render_prompts

    wider = min(int(cap) * 4, PROBE_CAP_CEILING)
    context = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if isinstance(context, int) and context > 0:
        longest = max((len(tokenize_rendered(tokenizer, text)["input_ids"])
                       for text in render_prompts(tokenizer, prompts)), default=0)
        wider = min(wider, context - longest)
    if wider <= cap:
        return None, (f"no cap wider than {cap} fits: the ceiling is {PROBE_CAP_CEILING} and the model's context "
                      f"{context} holds the longest prompt beside it")
    return wider, ""
