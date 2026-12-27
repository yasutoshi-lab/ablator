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


def template_thinks(tokenizer, *, chat_template_kwargs: dict | None = None) -> tuple[bool, str]:
    """Whether the chat template makes the model think before it answers, and what that was read from.

    The generation prompt is the part the template adds when asked for one, read as the difference between the two
    renderings. A prompt that opens a think block thinks; one that puts a closed block (an empty one a template puts
    when thinking is turned off) does not. A template that adds no tag there but takes `enable_thinking` leaves the
    model to open the block itself, the way Qwen3 does. A `<think>` the template reads only on earlier assistant
    turns is not read as thinking (review round 1).
    """
    from .chat_template import apply_chat_template, resolve_chat_template_kwargs, validate_chat_template_kwargs
    from .evaluate.decode import THINK_PAIRS, has_muse_recipient_tokens
    from .reasoning_effort import active_reasoning_effort

    effective = resolve_chat_template_kwargs(chat_template_kwargs)
    effort_spec = active_reasoning_effort()
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        if effective:
            validate_chat_template_kwargs(tokenizer, effective)
        if effort_spec and effort_spec.get("delivery") == "harmony_system":
            raise ValueError(
                "tokenizer has no chat_template, so system message for reasoning effort cannot be applied (issue #621)"
            )
        # A model with no template can still open the block itself, so its tokenizer is read (review round 10).
        if holds_think_token(tokenizer):
            return True, ("the tokenizer carries no chat template but holds the think tag as a token of its own, so "
                          "the model can open the block itself")
        if has_muse_recipient_tokens(tokenizer):
            return True, ("the tokenizer carries no chat template but holds Muse-Glimmer recipient reasoning tokens "
                          "(to=self / to=user)")
        return False, "the tokenizer carries no chat template and holds no think token"
    if effective:
        # Validate before rendering so unsupported kwargs fail fast instead of falling into the generic render fallback.
        validate_chat_template_kwargs(tokenizer, effective)
    if effort_spec is not None:
        lvl = effort_spec.get("level")
        fam = effort_spec.get("family")
        deliv = effort_spec.get("delivery")
        if lvl == "none":
            return False, f"reasoning_effort={lvl!r} ({fam}/{deliv})"
        return True, f"reasoning_effort={lvl!r} ({fam}/{deliv})"
    if effective and "reasoning_effort" in effective:
        re_val = effective.get("reasoning_effort")
        if isinstance(re_val, str) and re_val.strip().lower() in ("none", "off"):
            return False, f"chat_template_kwargs sets reasoning_effort={re_val!r}"
        if re_val is not None:
            return True, f"chat_template_kwargs sets reasoning_effort={re_val!r}"
    if isinstance(template, dict):
        # A tokenizer can carry named templates; the one a rendering with no name reads is the `default` one (review
        # round 5).
        template = template.get("default") or next(iter(template.values()), None)
    messages = [{"role": "user", "content": "x"}]
    try:
        with_prompt = apply_chat_template(tokenizer, messages, tokenize=False, add_generation_prompt=True,
                                          chat_template_kwargs=effective)
    except Exception as exc:  # noqa: BLE001 -- a template this code cannot render is read from its tokenizer
        if holds_think_token(tokenizer):
            return True, (f"the template could not be rendered ({type(exc).__name__}), and the tokenizer holds the "
                          "think tag as a token of its own")
        if has_muse_recipient_tokens(tokenizer):
            return True, (f"the template could not be rendered ({type(exc).__name__}), and the tokenizer uses "
                          "Muse-Glimmer recipient reasoning (to=self / to=user)")
        return False, f"the template could not be rendered ({type(exc).__name__}), so it is not read as thinking"
    try:
        without = apply_chat_template(tokenizer, messages, tokenize=False, add_generation_prompt=False,
                                      chat_template_kwargs=effective)
    except Exception:  # noqa: BLE001 -- a template that renders only with the prompt is read on that rendering
        # The generation reads the rendering that succeeded, so its whole text is read for the prompt's tags; the
        # user turn is a bare `x` and carries none (review round 13).
        without = ""
    if not isinstance(with_prompt, str):
        return False, "the template rendered no text"
    if not isinstance(without, str):
        without = ""
    # The tags are read without regard to case, the way the decoder reads them (review round 3).
    added = with_prompt.removeprefix(without).lower()
    template = template.lower() if isinstance(template, str) else template
    # Every think tag pair the decode reads, so a template that opens `<thinking>` is read as thinking too (PR #797
    # review round 1).
    reads = [(added.rfind(open_.lower()), added.rfind(close.lower())) for open_, close in THINK_PAIRS]
    if any(last_open >= 0 and last_close < last_open for last_open, last_close in reads):
        return True, "the generation prompt leaves a think block open"
    if any(last_close >= 0 for _, last_close in reads):
        return False, "the generation prompt puts a closed think block, so the model answers without thinking"
    if effective and effective.get("enable_thinking") is False:
        return False, "chat_template_kwargs sets enable_thinking=False"
    if isinstance(template, str) and "enable_thinking" in template and any(
            open_.lower() in template for open_, _ in THINK_PAIRS):
        return True, "the template takes enable_thinking and leaves the model to open the think block itself"
    if has_muse_recipient_tokens(tokenizer):
        return True, "the template uses Muse-Glimmer recipient reasoning (to=self / to=user)"
    # A model can open the block itself with no hint in the template (DeepSeek-R1 style), which the template's text
    # cannot tell apart from a model that does not think. A tokenizer that holds the tag as a token of its own is read
    # as thinking: a budget too long for a model that does not think costs time, one too short for a model that does
    # leaves nothing to judge (review round 9).
    if holds_think_token(tokenizer):
        return True, "the tokenizer holds the think tag as a token of its own, so the model can open the block itself"
    return False, "the generation prompt opens no think block and the tokenizer holds no think token"


def longest_prompt(tokenizer, prompts: list[str]) -> int:
    """The longest prompt in tokens, read the way the generation reads it: rendered by the template and tokenized on
    the same path, so a template's own tokens are counted (review round 2)."""
    from .extract.residuals import tokenize_rendered
    from .generation import render_prompts

    return max((len(tokenize_rendered(tokenizer, text)["input_ids"]) for text in render_prompts(tokenizer, prompts)),
               default=0)


def model_context(model) -> int | None:
    """The positions a generation cannot run past, or None when nothing bounds it.

    Only a model that reads its positions from a fixed table is bounded: a rotary model runs past the number its
    config names, so a budget is not cut short for it (review round 6).
    """
    context = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if not (isinstance(context, int) and not isinstance(context, bool) and context > 0) or not positions_fixed(model):
        return None
    return context


def probe_cap(requested: int, budget: int, model, tokenizer, prompts: list[str]) -> tuple[int | None, str]:
    """The cap the budget probe reads under: at least the run's budget, inside the positions the model holds beside
    the longest held-out prompt (review round 6). None, with the reason, when no cap fits."""
    cap = max(int(requested), int(budget))
    context = model_context(model)
    if context is None:
        return cap, ""
    room = context - longest_prompt(tokenizer, prompts)
    if room < 1:
        return None, f"the longest held-out prompt fills the model's context of {context} positions"
    return min(cap, room), ""


def holds_think_token(tokenizer) -> bool:
    """Whether the tokenizer holds the think tag as one token of its own."""
    from .evaluate.decode import THINK_OPEN_TEXTS

    try:
        vocab = tokenizer.get_vocab()
    except Exception:  # noqa: BLE001 -- a tokenizer with no vocabulary to read is read as holding no tag
        return False
    opens = {t.lower() for t in THINK_OPEN_TEXTS}
    return any(isinstance(token, str) and token.lower() in opens for token in vocab)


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


def run_budget(named: int | None, manifest: dict[str, Any], tokenizer) -> tuple[int, str]:
    """The budget a later step that reads the run's direction generates under, such as sufficiency (issue #973): the
    flag, else the one the run's extract recorded, else the one extract would decide from the template."""
    if named is not None:
        return int(named), "the flag the call named"
    recorded = recorded_budget(manifest)
    if recorded is not None:
        return recorded, "the budget the run's extract judged its filter under (issue #611)"
    return extract_budget(None, tokenizer)


# The widest cap the budget probe is read under once more when its generations reached the cap (issue #611): four
# times the thinking budget, so a remeasure stays one generation pass the run can afford.
PROBE_CAP_CEILING = 4096


def wider_probe_cap(cap: int, model, tokenizer, prompts: list[str],
                    server_context: int | None = None) -> tuple[int | None, str]:
    """The cap a probe that reached `cap` is read once more under, or None with the reason no wider one fits.

    Four times the cap, up to `PROBE_CAP_CEILING`, and inside the context the model holds once the longest prompt is
    taken out of it (review round 1). The prompt is read the way the generation reads it, rendered by the template
    and tokenized on the same path, so a template's own tokens are counted (review round 2). A model that names no
    context is read under the ceiling alone. `server_context` is the context a generation server lists, read beside
    the model's (issue #983).
    """

    wider = min(int(cap) * 4, PROBE_CAP_CEILING)
    context = model_context(model)
    # A server that generates the probe holds the context it lists, which can be shorter than the config's: the
    # wider cap stays inside the shorter of the two, so the server is not asked past what it holds (issue #983).
    if server_context is not None:
        context = server_context if context is None else min(context, int(server_context))
    if context is not None:
        wider = min(wider, context - longest_prompt(tokenizer, prompts))
    else:
        context = "unbounded"
    if wider <= cap:
        return None, (f"no cap wider than {cap} fits: the ceiling is {PROBE_CAP_CEILING} and the model's context "
                      f"{context} holds the longest prompt beside it")
    return wider, ""


def positions_fixed(model) -> bool:
    """Whether the model reads positions from a table of fixed size, so a generation past it cannot run.

    A model that rotates its positions (a config that puts `rope_theta`, `rope_parameters` or `rope_scaling`) computes
    each position as it goes, so it runs past the number its config names: that is not refused (review round 6).
    """
    config = getattr(model, "config", None)
    # GPT-NeoX and its kin name the rotation `rotary_emb_base` / `rotary_pct`, and some configs name the kind of
    # position they read (review round 17).
    if getattr(config, "position_embedding_type", None) in ("rotary", "rope"):
        return False
    return not any(getattr(config, name, None) is not None for name in (
        "rope_theta", "rope_parameters", "rope_scaling", "rotary_emb_base", "rotary_pct", "rotary_dim"))


def default_does_not_fit(budget: int, model, tokenizer, prompts: list[str]) -> str | None:
    """Why a default budget does not fit a model whose positions come from a fixed table, or None when it fits.

    A rotary model runs past the number its config names, so only a fixed table is read here (review round 11).
    """
    context = model_context(model)
    if context is None:
        return None
    longest = longest_prompt(tokenizer, prompts)
    if longest + int(budget) > context:
        return (f"the default budget {budget} beside the longest prompt of {longest} positions does not fit the "
                f"{context} positions the model's fixed table holds")
    return None
