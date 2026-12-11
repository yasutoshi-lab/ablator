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
    """Whether the chat template makes the model think before it answers, and what that was read from."""
    from .evaluate.decode import OPEN_TAG, template_opens_think

    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return False, "the tokenizer carries no chat template"
    try:
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                                 add_generation_prompt=True)
    except Exception as exc:  # noqa: BLE001 -- a template this code cannot render is read from its text alone
        rendered = None
        why = f"the template could not be rendered ({type(exc).__name__}), so its text was read"
    else:
        why = None
    if isinstance(rendered, str) and template_opens_think(tokenizer, rendered):
        return True, "the rendered prompt leaves a think block open"
    if isinstance(template, str) and OPEN_TAG in template:
        return True, why or "the template names a think block the model opens itself"
    return False, why or "the template names no think block"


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
