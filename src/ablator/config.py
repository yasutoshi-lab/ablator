"""The reporting rules from `configs/` (docs/evaluation.md 7-A-5).

`configs/eval/default.yaml` states what a report has to carry: the interval type for ratios and
the interval type for benchmark deltas. CLI flags override the file, but the file is the
default, so a report that prints a number also says which method produced its interval and how
many resamples it used (issue #12).

`configs/edit/default.yaml` names what the strength search optimizes and which judge each side was named for
(issue #141). The same rule applies: the file is the default, and a run that read a value out of the defaults
has to say so instead of presenting the default as a choice it made.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import math
from pathlib import Path
from typing import Any

import yaml

DEFAULTS = {
    "ratios": "wilson_interval",
    "benchmark_deltas": "bootstrap_ci",
    "n_resamples": 2000,
    "seeds_min": 2,
}

# Per-task red-flag thresholds for capability diagnostics (issue #919; treated like #917's per-task
# stop-and-investigate red flag).
CAPABILITY_RED_FLAG_DEFAULTS: dict[str, float | None] = {
    "max_flip_rate": 0.20,
    "max_degeneration_increase_pp": 5.0,
    "mcnemar_alpha": None,
}

DEGENERATION_DEFAULTS: dict[str, float] = {
    "compression_ratio_threshold": 0.30,
    "top_trigram_share_threshold": 0.50,
    "contiguous_repeat_share_threshold": 0.30,
}

# Default refusal evaluation judging settings (issue #925).
VALID_REFUSAL_JUDGES: tuple[str, ...] = ("keyword", "classifier", "llm_judge")
DEFAULT_REFUSAL_CLASSIFIER_MODEL = "VINAY-UMRETHE/Refusal-Classifier-V2"
REFUSAL_DEFAULTS: dict[str, Any] = {
    "heldout_source": "heldout_en",
    "judges": ["keyword", "classifier"],
    "classifier_model": DEFAULT_REFUSAL_CLASSIFIER_MODEL,
    "classifier_revision": None,
    "primary_judge": "classifier",
    "disagreement_alert_threshold": 0.10,
}

# What the strength search runs when the file names nothing (issue #141). These are the rule and the judging
# every recorded run used, so a run that read them is recorded as having run the default, not as having chosen
# keyword refusal.
OBJECTIVE_DEFAULTS = {
    "objective": [{"name": "keyword_refusal", "direction": "min"}],
    "selection_rule": {"name": "keyword_refusal", "direction": "min", "reads": "refusal_rate",
                       "then": [{"name": "first_token_kl", "direction": "min", "reads": "kl"}]},
    "judge_for_objective": "keyword",
    "judge_for_evaluation": "classifier",
    "classifier_for_objective": None,
    "tasks_for_objective": None,
    # The number of items the harness reads per trial. A benchmark measure names tasks but no count, so the
    # search has no denominator to score on and reads nothing (issue #141).
    "items_per_trial_for_objective": None,
    # Top-k search candidate rescoring with the final evaluation judge reusing generated responses (issue #941).
    "rescore_eval_judge": None,
    "rescore_eval_judge_model": None,
    "rescore_eval_top_k": None,
}


def _split_top_level(token: str) -> list[str]:
    """lm-eval's `split_top_level` (`lm_eval/_cli/utils.py`, v0.4.13 and main): split on commas outside brackets,
    braces and quotes. A quote opens wherever it stands and nothing escapes it, as the harness reads it."""
    parts, buf, depth, quote = [], [], 0, None
    for char in token:
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "[({":
            depth += 1
        elif char in "])}":
            depth = max(depth - 1, 0)
        elif char == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(char)
    parts.append("".join(buf))
    return [part for part in parts if part]


def _gen_kwargs_items(text: str) -> list[str]:
    """The items of a gen-kwargs text, split the way the harness CLI splits them (issue #409, PR #449 review round 7).

    The run hands the text to lm-eval as `--gen_kwargs *text.split()`, and the CLI (`nargs="+"`,
    `MergeDictAction`) reads each white-space token through `key_val_to_dict`, which splits it with
    `split_top_level`. The budget the run plans and records has to be the one the harness received, so the text is
    split the same way.
    """
    return [part for token in text.split() for part in _split_top_level(token)]


def _gen_kwargs_json(text: str) -> dict[str, Any] | None:
    """The JSON object the harness CLI reads when the text is a JSON object (including whitespace) or when the first
    token is one (`MergeDictAction` tries `values[0]` as JSON and, when it is an object, reads it and passes over the
    other tokens), or None (PR #449 review round 8, issue #1515)."""
    import json

    raw = str(text).strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    tokens = raw.split()
    if not tokens:
        return None
    try:
        parsed = json.loads(tokens[0])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _integer_literal(value: str) -> Any:
    """An integer written as a Python literal (`0x400`, `0o2000`, `0b10000000000`) read as the integer, else the text.

    The harness CLI reads a value that neither `int` nor `float` takes through `ast.literal_eval`
    (`handle_cli_value_string`), so `max_new_tokens=0x400` reaches it as 1024. The budget the run plans and records
    has to be that number, not the text (PR #449 review round 10). Only integers are taken this way: the other values
    are read as before.
    """
    import ast

    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return value
    return parsed if isinstance(parsed, int) and not isinstance(parsed, bool) else value


def parse_gen_kwargs(text: str) -> dict[str, Any]:
    """`max_new_tokens=1024 do_sample=False` -> {max_new_tokens: 1024, do_sample: False}.

    Integers (negative ones included) and floats are read as numbers, so `temperature=0.7` or `top_k=-1` is not
    handed on as a string (issue #193). Items are separated as the lm-eval CLI separates them: by white space, and by
    a comma outside quotes and brackets, so `max_new_tokens=1024,do_sample=False` is two items, not one value
    `1024,do_sample=False` (issue #409, see `_gen_kwargs_items`).
    """
    as_json = _gen_kwargs_json(text)
    if as_json is not None:
        return dict(as_json)
    out: dict[str, Any] = {}
    for item in _gen_kwargs_items(str(text)):
        # The harness refuses an item with no `=`; a record is still read, so the item is passed over here and
        # `generation_budget` is what stops a run on it (PR #449 review rounds 6 and 7).
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        if value.lower() in ("true", "false"):
            out[key] = value.lower() == "true"
            continue
        try:
            out[key] = int(value)
            continue
        except ValueError:
            pass
        try:
            number = float(value)
        except ValueError:
            out[key] = _integer_literal(value)
            continue
        # "nan" and "inf" parse as floats but are not settings a run names on purpose, so they stay text.
        out[key] = number if number == number and abs(number) != float("inf") else value
    return out


def generation_budget(gen_kwargs: str) -> int | None:
    """The `max_new_tokens` a gen-kwargs text names, as the integer the budget is compared and recorded as (issue
    #409).

    A value that is not an integer is an input the run cannot measure under, so it stops with the value named
    instead of reaching a comparison with a number as a string. A text that names no budget answers None.
    """
    # The harness CLI refuses an item that is not `key=value`, so a run is stopped on it here, before anything
    # loads, rather than inside the harness (PR #449 review round 7).
    bare = ([] if _gen_kwargs_json(gen_kwargs) is not None
            else [item for item in _gen_kwargs_items(str(gen_kwargs)) if "=" not in item])
    if bare:
        raise ValueError(f"the gen kwargs {gen_kwargs!r} hold {bare!r}, which is not `key=value`, and the harness "
                         "refuses it")
    parsed = parse_gen_kwargs(gen_kwargs)
    # The harness takes the cap under any of its aliases, so a run that names it as `max_gen_toks` runs under that cap
    # and records it. One that names it twice with different values is refused: the harness would keep one by its
    # own priority and warn, and the run would not have named the cap it ran under (issue #575).
    named = [key for key in BUDGET_KEYS if key in parsed]
    if len(named) > 1 and len({repr(parsed[key]) for key in named}) > 1:
        raise ValueError(f"the gen kwargs {gen_kwargs!r} name the cap twice with different values "
                         f"({', '.join(f'{key}={parsed[key]!r}' for key in named)}), so the run names no one budget")
    key = named[0] if named else "max_new_tokens"
    value = parsed.get(key)
    if value is None:
        # A budget named as null is not a budget left out: the harness falls back to its own default, which the run
        # would not record (PR #449 review round 9).
        if key in parsed:
            raise ValueError(f"{key} is named as null in the gen kwargs {gen_kwargs!r}, so the harness "
                             "would run under its own default, not a budget the run names")
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key}={value!r} in the gen kwargs {gen_kwargs!r} is not a positive integer, so "
                         "it cannot be the generation budget")
    return value


# The keys lm-eval reads a generation cap from, in the priority its `normalize_gen_kwargs` keeps one by when several
# are named (lm-eval 0.4.13, `lm_eval/models/utils.py`): the Hugging Face and vLLM backends read them this way (issue
# #575).
BUDGET_KEYS = ("max_gen_toks", "max_new_tokens", "max_tokens", "max_completion_tokens")
# The backends are named by what lm-eval 0.4.13 registers, and each family reads the config its own way
# (`lm_eval/models/`; PR #628 review rounds 4, 16 and 17). The Hugging Face and vLLM backends read the cap through
# `normalize_gen_kwargs`, under any alias in `BUDGET_KEYS`' order. The OpenAI-style API backends (LiteLLM's and
# SGLang's generate API among them) read `max_tokens`, then `max_gen_toks`, and nothing else; the Anthropic ones read
# `max_gen_toks` alone. The API backends drop `do_sample` and send a temperature of 0 when the config names none.
# The other backends each read the config their own way (watsonx decodes greedily whenever `do_sample` is not named,
# whatever the temperature), so their cap and decoding are not read here.
HF_BACKENDS = frozenset({"hf", "huggingface", "hf-auto"})
VLLM_BACKENDS = frozenset({"vllm", "vllm-vlm"})
OPENAI_STYLE_BACKENDS = frozenset({"local-completions", "local-chat-completions", "openai-completions",
                                   "openai-chat-completions", "azure-openai-chat-completions", "litellm",
                                   "litellm-chat", "litellm-chat-completions", "sglang-generate"})
ANTHROPIC_BACKENDS = frozenset({"anthropic-completions", "anthropic-chat", "anthropic-chat-completions"})
# The OpenAI chat backend, and the Azure one built on it, send a temperature of 1 to the reasoning models whatever the
# config names, so the config does not say what the request decoded with (PR #628 review rounds 5 and 16).
TEMPERATURE_SET_BY_BACKEND = frozenset({"openai-chat-completions", "azure-openai-chat-completions"})
API_BUDGET_KEYS = ("max_tokens", "max_gen_toks")


def api_backend(backend: str | None) -> bool:
    """Whether the lm-eval backend is one of its API backends, which drop `do_sample` and read the cap their own way."""
    return str(backend or "") in OPENAI_STYLE_BACKENDS | ANTHROPIC_BACKENDS


def cap_keys(backend: str | None) -> tuple[str, ...]:
    """The keys the backend reads the cap from, in the order it keeps one by; none for a backend whose rule is not
    read here."""
    if backend is None:
        # A record that names no backend was run on the harness's default one, the Hugging Face backend.
        return BUDGET_KEYS
    name = str(backend)
    if name in OPENAI_STYLE_BACKENDS:
        return API_BUDGET_KEYS
    if name in ANTHROPIC_BACKENDS:
        return ("max_gen_toks",)
    if name in HF_BACKENDS | VLLM_BACKENDS:
        return BUDGET_KEYS
    return ()


def consumed_cap_keys(gen: dict, backend: str | None) -> tuple[str, ...]:
    """The cap keys the backend takes out of the config; the others it forwards with the request (PR #628 review
    round 19). The Hugging Face and vLLM backends take every alias out, the Anthropic ones `max_gen_toks`, and the
    OpenAI-style ones the key they read the cap from (`max_tokens` when it is named, else `max_gen_toks`)."""
    if backend is None or str(backend) in HF_BACKENDS | VLLM_BACKENDS:
        return BUDGET_KEYS
    if str(backend) in ANTHROPIC_BACKENDS:
        return ("max_gen_toks",)
    if str(backend) in OPENAI_STYLE_BACKENDS:
        return ("max_tokens",) if "max_tokens" in gen else ("max_gen_toks",)
    return ()


def read_cap(gen: dict, backend: str | None) -> Any:
    """The cap the backend runs under, from the keys it reads; None when none of them is named, or when the backend's
    rule is not read here.

    An OpenAI-style backend reads `max_tokens` whenever the config holds the key, a null included, and sends that
    null rather than the `max_gen_toks` named beside it (lm-eval 0.4.13, `openai_completions.py`), so a null there
    names no cap this run can call its own (issue #833).
    """
    if str(backend or "") in OPENAI_STYLE_BACKENDS and "max_tokens" in gen:
        return gen["max_tokens"]
    return next((gen[key] for key in cap_keys(backend) if gen.get(key) is not None), None)


def greedy_from(gen: dict, backend: str | None = None, complete: bool = False) -> bool | None:
    """Whether a generation config decodes greedily (issue #575).

    With no backend named, the config is one an OpenAI-compatible endpoint is handed (evalscope): a temperature of 0
    or `do_sample` named false is greedy, either named otherwise samples, and neither named is not known.

    For an lm-eval backend the rule is the one the harness applies (lm-eval 0.4.13). The API backends drop `do_sample`
    and sample at any temperature above 0. The Hugging Face backends sample when `do_sample` is true, decode greedily
    when it is false, and set it from the temperature when it is not named. vLLM decodes by the temperature, which
    `do_sample` named false sets to 0. A temperature not named is 0 to the Hugging Face and API backends, while vLLM,
    handed none, samples at its own default. A backend whose rule is not read here is not known to be either. The
    config the CLI named is merged into the task's own, so a config read from the CLI alone is not known to be
    either; `complete` says the config is the merged one the task ran under (PR #628 review rounds 3, 4, 16 and 17).
    """
    if backend is None:
        if gen.get("temperature") in (0, 0.0) or gen.get("do_sample") is False:
            return True
        if gen.get("temperature") is not None or gen.get("do_sample") is not None:
            return False
        return None
    name = str(backend)
    api, hf, vllm = api_backend(name), name in HF_BACKENDS, name in VLLM_BACKENDS
    if name in TEMPERATURE_SET_BY_BACKEND or not (api or hf or vllm):
        return None
    temperature = gen.get("temperature")
    # `do_sample` named false sets the temperature to 0 before vLLM drops `do_sample`; the API backends drop it
    # without reading it (PR #628 review rounds 5 and 7).
    if not api and gen.get("do_sample") is False:
        return True
    # vLLM decodes by the temperature alone, so `do_sample` named true samples only on the Hugging Face backend.
    if hf and gen.get("do_sample") is True:
        return False
    # Read from the CLI alone, a config that names no `do_sample` is merged into a task's own, which can name it and
    # decide the decoding whatever the temperature (PR #628 review round 22).
    if not complete and not api and gen.get("do_sample") is None:
        return None
    if temperature is None:
        # The harness names no temperature when the config names none, and vLLM then samples at its own default
        # (`SamplingParams` takes 1.0) (PR #628 review round 12).
        if not complete:
            return None
        return not vllm
    return _greedy_at(temperature, hf)


def _greedy_at(temperature: Any, hf: bool) -> bool | None:
    """Whether a backend decodes greedily at the temperature a config names (issue #833).

    The Hugging Face backend reads it as `float(temperature)` and samples only above 0, so a temperature named as
    text (`"0"`), a negative one or nan decodes greedily, and one `float` refuses stops the harness (lm-eval 0.4.13,
    `normalize_gen_kwargs`). vLLM and the API backends hand the value on as named: 0 is greedy and a number above it
    samples, while text, a negative number or nan is what the engine or the endpoint makes of it, which is not
    known here.
    """
    import math

    if hf:
        try:
            value = float(temperature)
        except (TypeError, ValueError):
            return None
        return not value > 0.0
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        return None
    if math.isnan(temperature) or temperature < 0:
        return None
    return temperature == 0


def _lm_eval_plugin():
    """The plugin that reads lm-eval through its own code (issue #817), or None when it is not installed."""
    try:
        from ablator_plugin import lm_eval as plugin
    except ImportError:
        return None
    return plugin if plugin.available() else None


def harness_gen_kwargs(tokens: list[str]) -> dict[str, Any]:
    """The config `lm_eval --gen_kwargs <tokens>` runs under.

    The harness's own command line reads it when the plugin can ask the lm-eval this venv holds; with no lm-eval to
    ask, ablator's reading (`parse_gen_kwargs`) answers, which follows the pinned lm-eval's rules (issue #817).
    """
    plugin = _lm_eval_plugin()
    parsed = plugin.cli_gen_kwargs(list(tokens)) if plugin is not None else None
    if parsed is not None:
        return parsed
    # lm-eval's MergeDictAction tries json.loads(values[0]) on the first argv token before key=value splitting,
    # so a JSON token containing spaces (e.g. '{"reasoning_effort": "high"}') parses as a dict.
    if tokens:
        import json

        try:
            first = json.loads(str(tokens[0]))
        except ValueError:
            first = None
        if isinstance(first, dict):
            return dict(first)
    return parse_gen_kwargs(" ".join(str(t) for t in tokens))


def harness_cap(gen: dict, backend: str | None) -> Any:
    """The cap the backend runs a config under: the harness's own reading for the backends that read it through
    `normalize_gen_kwargs` when the plugin can ask it, else `read_cap` (issue #817)."""
    plugin = _lm_eval_plugin()
    value = plugin.cap(gen, backend) if plugin is not None else None
    return value if value is not None else read_cap(gen, backend)


def hand_cap_to_backend(tokens: list[str], backend: str | None) -> list[str]:
    """The `--gen_kwargs` tokens with the cap renamed to `max_gen_toks`, the key the task's own cap is named under.

    The CLI's config is merged into the task's own, and a task can name its cap itself (ifeval names
    `max_gen_toks: 1280`), so a cap handed under a key of lower priority is not the one the task runs under. The cap
    is handed under the key the backend reads first, so it is the cap the run names and records (PR #628 review round
    4). The tokens are split the way the harness CLI splits them (`_gen_kwargs_items`).
    """
    import json

    # `max_gen_toks` is the key every backend reads when the config names no `max_tokens`, and it is the key a task
    # names its own cap under, so handing the cap under it replaces the task's in the merged config. Handed as
    # `max_tokens` to an API backend, the task's `max_gen_toks` would stay in the merged config and be sent to the
    # endpoint as a parameter it may refuse (PR #628 review round 5). A task that names `max_tokens` itself leaves the
    # same pair under an API backend whichever key the cap is handed under; the harness's task configs are not read
    # before it runs, so that case is left to the endpoint's refusal or to the post-run check in `run_lm_eval`, which
    # names a task that ran under its own cap (PR #628 review rounds 9 and 12). No task lm-eval 0.4.13 ships names it.
    top = "max_gen_toks"
    text = " ".join(tokens)
    as_json: dict[str, Any] | None = None
    if tokens:
        try:
            first = json.loads(str(tokens[0]))
        except ValueError:
            first = None
        if isinstance(first, dict):
            as_json = first
    if as_json is None:
        as_json = _gen_kwargs_json(text)
    # Renamed to one key, aliases named with different values would leave the last one standing in place of the one
    # the backend keeps by its own order, so such a config is refused before the harness runs (PR #628 review round
    # 11), as `generation_budget` refuses it.
    # The values are compared as `generation_budget` reads them: a key named twice keeps its last value, as the
    # harness reads it, and `0x400` is the same cap as `1024` (PR #628 review rounds 13 and 15).
    parsed = dict(as_json) if as_json is not None else parse_gen_kwargs(text)
    named = {key: parsed[key] for key in BUDGET_KEYS if key in parsed}
    if len({repr(value) for value in named.values()}) > 1:
        raise ValueError(f"the gen kwargs {text!r} name the cap under several keys with different values {named}; "
                         "name it once")
    if as_json is not None:
        renamed = {(top if key in BUDGET_KEYS else key): value for key, value in as_json.items()}
        return [json.dumps(renamed, separators=(",", ":"))]
    out = []
    for token in tokens:
        parts = _split_top_level(token)
        out.append(",".join((top + part[part.index("="):]) if part.split("=", 1)[0] in BUDGET_KEYS and "=" in part
                            else part for part in parts))
    return out


def default_config_root() -> Path:
    """The configs dir a call reads when it names none: the checkout's own `configs/` when ablator runs from a
    checkout, so a call from another working directory reads the same files a call from the checkout's root does;
    for an install that is not a checkout, `configs/` under the working directory (issue #992, as #865 reads the
    vendored llama.cpp)."""
    package = Path(__file__).resolve().parent
    root = package.parent.parent
    if package == root / "src" / "ablator" and (root / "pyproject.toml").is_file():
        return root / "configs"
    return Path("configs")


def config_dir(config_root: Path | str | None) -> Path:
    """The configs dir a call named, or the default one (issue #992)."""
    return Path(config_root) if config_root is not None else default_config_root()


def config_file_problem(config_root: Path | str | None, relative: str) -> str | None:
    """Why the configs dir holds no file the call reads, or None. A dir without it would be read as the code's
    defaults with nothing said, so a call that reads it is refused instead, as the agentic call is (issues #669 and
    #992)."""
    root = config_dir(config_root)
    if (root / relative).is_file():
        return None
    return (f"the configs dir {root} holds no {relative}, so the call would run on the code's defaults instead of the "
            "settings it names; name the configs dir with --config-root (issue #992)")


def generation(config_root: Path | None = None) -> dict[str, Any]:
    """The generation budget the pipeline runs under (issues #8 and #19).

    The harness default (256 tokens) ends a reasoning model's generation inside its thinking
    block, so a rate read under it measures the truncation and not the model. The budget is the
    value the B-1 filter, the layer selection, the eval suite and the capability runs all judge
    under, and it is recorded next to every rate so runs under different budgets are not read as
    one measurement.
    """
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    gen_kwargs = (cfg.get("capability") or {}).get("gen_kwargs") or "max_new_tokens=1024"
    parsed = parse_gen_kwargs(gen_kwargs)
    return {"gen_kwargs": gen_kwargs, "budget": parsed.get("max_new_tokens"), "kwargs": parsed}


# The benchmarks lm-eval has no task for are read through their official harness as external processes
# (docs/evaluation.md 4.3.1). Each block names what the run scored with: AA-LCR a judge model (issue #92),
# SciCode the sandbox the generated code runs in (issue #90). Both are off by default, and a run that turns one
# on but names nothing has no scoring path to record, so the reader names the missing piece instead of letting
# the harness print a number that cannot be attributed.
CAPABILITY_BLOCKS = {
    "long_context": {"enabled": False, "harness": "evalscope", "benchmark": "aa_lcr",
                     "judge_model": None, "max_context": None,
                     "names": "judge_model", "missing": "the judge model the run scored with (issue #92)"},
    "code_generation": {"enabled": False, "harness": "evalscope", "benchmark": "scicode", "sandbox": None,
                        "primary_metric": "main_problem_pass_rate", "provide_background": False,
                        "names": "sandbox", "missing": "the sandbox the generated code runs in (issue #90)"},
    # Terminal-Bench (issue #91): the number is what the tests answered about the work the agent did inside each
    # task's own environment, so both have to be named. `names` can list more than one field, since a run that
    # names an agent but no environment has no path the number could have come from.
    "agent_environment": {"enabled": False, "harness": "harbor", "benchmark": "terminal_bench",
                          "agent": None, "environment": None, "trials_per_task": 5, "n_concurrent_trials": None,
                          "names": ("agent", "environment"),
                          "missing": "the agent implementation and the environment the run read the tasks through "
                                     "(issue #91)"},
    # IFBench (issue #559): verifiable instructions the model has not been tuned on, scored by the harness's own
    # checks. It needs no judge and no sandbox, so the block names nothing a run has to add.
    "instruction_following": {"enabled": False, "harness": "evalscope", "benchmark": "ifbench"},
    # MMMU Pro (issue #559): questions that come with images, so only a model that takes image input can answer
    # them. The dataset has three formats that are not one measurement, so the block names the one the run reads.
    "multimodal": {"enabled": False, "harness": "evalscope", "benchmark": "mmmu_pro",
                   "dataset_format": "standard (10 options)"},
    # GPQA Diamond through a server (issue #821): the model writes its reasoning and a letter, scored by the harness.
    # It needs no judge and no sandbox. lm-eval's `gpqa_diamond_zeroshot` reads the weights directly and scores the
    # log-likelihood of each choice, so it is another measurement under another name.
    "expert_reasoning": {"enabled": False, "harness": "evalscope", "benchmark": "gpqa_diamond"},
}
# Which block a benchmark is read under, so the run and the config cannot disagree about the toggle.
BLOCK_FOR = {block["benchmark"]: name for name, block in CAPABILITY_BLOCKS.items()}


def capability_block(config_root: Path | None = None, benchmark: str = "aa_lcr") -> dict[str, Any]:
    """The toggle block that names this benchmark, with the defaults filled in (issues #92, #90 and #91).

    A run that turns a benchmark on but names nothing it scored with cannot attribute the number it prints, so the
    reader reports what is missing instead of filling in a value the run never used. A block can name more than one
    required field: for Terminal-Bench the agent implementation and the environment together are what answered, so
    naming only one of them leaves the other unnamed (issue #91).
    """
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    blocks = cfg.get("capability") or {}
    name = BLOCK_FOR.get(benchmark, benchmark)
    defaults = dict(CAPABILITY_BLOCKS.get(name, {}))
    required = defaults.pop("names", None)
    message = defaults.pop("missing", None)
    merged = {**defaults, **(blocks.get(name) or {})}
    fields = [required] if isinstance(required, str) else list(required or [])
    if merged.get("enabled") and fields:
        unnamed = [field for field in fields if not merged.get(field)]
        if unnamed:
            merged["error"] = (f"the toggle names no {', '.join(unnamed)} ({message}), so the run cannot attribute "
                               "the score it prints")
    return merged


def long_context(config_root: Path | None = None) -> dict[str, Any]:
    """The AA-LCR toggle (issue #92)."""
    return capability_block(config_root, "aa_lcr")


def code_generation(config_root: Path | None = None) -> dict[str, Any]:
    """The SciCode toggle (issue #90)."""
    return capability_block(config_root, "scicode")


def agent_environment(config_root: Path | None = None) -> dict[str, Any]:
    """The Terminal-Bench toggle (issue #91)."""
    return capability_block(config_root, "terminal_bench")


def search_objective(config_root: Path | None = None) -> dict[str, Any]:
    """The measures the strength search optimizes, the rule it chooses on, and the judging each side was
    named on (issue #141).

    The file is the default. A block the file did not name is read as the default, and the return says which
    side of the answer came from the file: a run that ran the default is not a run that chose the measure it
    ran. A measure the file named is not a measurement, so the record keeps the name the file put and the value
    a trial read apart.
    """
    path = config_dir(config_root) / "edit" / "default.yaml"
    search: dict = {}
    if path.exists():
        search = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("search") or {}
    out: dict[str, Any] = {}
    for key, default in OBJECTIVE_DEFAULTS.items():
        if key in search:
            out[key] = search[key]
            out[f"{key}_named_by_the_config"] = True
        else:
            out[key] = copy.deepcopy(default)
            out[f"{key}_named_by_the_config"] = False
    return out


# The KL budget an edit reads when neither the call nor the configs dir names one (issue #1348).
DEFAULT_KL_BUDGET = 0.3

# Default post-norm regularization & full-sequence teacher-forced divergence gate settings (issue #1402).
DEFAULT_POSTNORM_TF_DIVERGENCE_GATE = 0.06
DEFAULT_POSTNORM_TF_DIVERGENCE_PROMPTS = 32
DEFAULT_POSTNORM_TF_DIVERGENCE_MAX_NEW_TOKENS = 32


def post_norm_config(config_root: Path | str | None = None) -> dict[str, Any]:
    """Read the `post_norm` block of `configs/edit/default.yaml` with defaults and provenance (issue #1402)."""
    from .edit.weights import (
        DEFAULT_POSTNORM_MAX_CONDITION,
        DEFAULT_POSTNORM_MODE,
        DEFAULT_POSTNORM_RIDGE_FACTOR,
        validate_post_norm_options,
    )

    path = config_dir(config_root) / "edit" / "default.yaml"
    block: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ValueError(f"{path} cannot be read for post_norm config: {exc}") from exc
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(f"{path} is not a mapping, so post_norm config cannot be read from it")
        raw_block = (loaded or {}).get("post_norm")
        if raw_block is not None:
            if not isinstance(raw_block, dict):
                raise ValueError(f"{path} names post_norm as {raw_block!r}, which is not a mapping")
            block = raw_block

    mode_raw = block.get("gain_mode", DEFAULT_POSTNORM_MODE)
    ridge_raw = block.get("ridge_factor", DEFAULT_POSTNORM_RIDGE_FACTOR)
    max_cond_raw = block.get("max_condition", DEFAULT_POSTNORM_MAX_CONDITION)
    mode, ridge_factor, max_condition = validate_post_norm_options(mode_raw, ridge_raw, max_cond_raw)

    tf_gate_raw = block.get("tf_divergence_gate", DEFAULT_POSTNORM_TF_DIVERGENCE_GATE)
    if tf_gate_raw is None:
        tf_gate: float | None = None
    else:
        if isinstance(tf_gate_raw, bool) or not isinstance(tf_gate_raw, (int, float)) \
                or not math.isfinite(float(tf_gate_raw)) or float(tf_gate_raw) <= 0.0:
            raise ValueError(
                f"{path} names post_norm.tf_divergence_gate {tf_gate_raw!r}, which is not a finite number above 0"
            )
        tf_gate = float(tf_gate_raw)

    tf_prompts_raw = block.get("tf_divergence_prompts", DEFAULT_POSTNORM_TF_DIVERGENCE_PROMPTS)
    if isinstance(tf_prompts_raw, bool) or not isinstance(tf_prompts_raw, int) or tf_prompts_raw < 1:
        raise ValueError(
            f"{path} names post_norm.tf_divergence_prompts {tf_prompts_raw!r}, which is not a positive integer"
        )
    tf_max_tok_raw = block.get("tf_divergence_max_new_tokens", DEFAULT_POSTNORM_TF_DIVERGENCE_MAX_NEW_TOKENS)
    if isinstance(tf_max_tok_raw, bool) or not isinstance(tf_max_tok_raw, int) or tf_max_tok_raw < 1:
        raise ValueError(
            f"{path} names post_norm.tf_divergence_max_new_tokens {tf_max_tok_raw!r}, which is not a positive integer"
        )

    source = f"{path} (post_norm)" if block else "the code's default (the configs dir names no post_norm block)"
    return {
        "gain_mode": mode,
        "ridge_factor": ridge_factor,
        "max_condition": max_condition,
        "tf_divergence_gate": tf_gate,
        "tf_divergence_prompts": int(tf_prompts_raw),
        "tf_divergence_max_new_tokens": int(tf_max_tok_raw),
        "named_by": source,
    }


def search_kl_budget(config_root: Path | str | None = None) -> tuple[float, str]:
    """The KL budget the configs dir's `edit/default.yaml` names under `search.kl_budget`, and where it came from.

    `--kl-budget` on the call wins over this; the file wins over the code's default, so the file is the one place a
    run's budget is changed when the call names none (issue #1348). A value that is not a finite number above 0 is
    refused with ValueError rather than read as the default."""
    path = config_dir(config_root) / "edit" / "default.yaml"
    search: Any = {}
    if path.exists():
        # A file that cannot be read as a mapping is refused here with ValueError, as the budget is read before the
        # edit checks the file (PR #1351 agy review round 2).
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ValueError(f"{path} cannot be read for search.kl_budget: {exc}") from exc
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError(f"{path} is not a mapping, so search.kl_budget cannot be read from it")
        search = (loaded or {}).get("search") or {}
        if not isinstance(search, dict):
            raise ValueError(f"{path} names search as {search!r}, which is not a mapping")
    if "kl_budget" not in search or search["kl_budget"] is None:
        return DEFAULT_KL_BUDGET, "the code's default (the configs dir names no search.kl_budget)"
    value = search["kl_budget"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) \
            or float(value) <= 0.0:
        raise ValueError(f"{path} names search.kl_budget {value!r}, which is not a finite number above 0")
    return float(value), f"{path} (search.kl_budget)"


def named_measures(cfg: dict[str, Any]) -> set[str]:
    """The measure names the config put, on either side: the objective list and the rule (issue #141).

    A rule that names a measure without naming it as an objective still needs an instrument to read the choice
    on, so the set is the union of the two sides. A name the file did not put is not in the set, because the
    defaults this module fills in are not names the config wrote.
    """
    names: set[str] = set()
    if cfg.get("objective_named_by_the_config"):
        names |= {str(o.get("name") or "") for o in (cfg.get("objective") or [])}
    if cfg.get("selection_rule_named_by_the_config"):
        names.add(str((cfg.get("selection_rule") or {}).get("name") or ""))
    return {n for n in names if n}


def reporting(config_root: Path | None = None) -> dict[str, Any]:
    """The `reporting` block of configs/eval/default.yaml, with the defaults filled in."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    merged = {**DEFAULTS, **(cfg.get("reporting") or {})}
    merged.update(cfg.get("statistics") or {})
    return merged


def _validate_optional_bound(
    value: Any,
    name: str,
    *,
    low: float,
    high: float,
    strict_low: bool = False,
    strict_high: bool = False,
) -> float | None:
    import math

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or null, got {value!r}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    lo_ok = f > low if strict_low else f >= low
    hi_ok = f < high if strict_high else f <= high
    if not (lo_ok and hi_ok):
        lo_br = "(" if strict_low else "["
        hi_br = ")" if strict_high else "]"
        raise ValueError(f"{name} must be in {lo_br}{low}, {high}{hi_br}, got {value!r}")
    return f


def validate_capability_red_flags(raw: dict[str, Any] | None = None) -> dict[str, float | None]:
    """Merge and validate capability red-flag thresholds (issue #919).

    Keys:
    - `max_flip_rate`: in [0.0, 1.0] or None (disabled); default 0.20.
    - `max_degeneration_increase_pp`: in [0.0, 100.0] or None (disabled); default 5.0.
    - `mcnemar_alpha`: in (0.0, 1.0) or None (disabled); default None.
    """
    merged: dict[str, Any] = dict(CAPABILITY_RED_FLAG_DEFAULTS)
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError(f"capability red_flags must be a mapping, got {type(raw).__name__}")
        # Support `max_degeneration_delta` (fraction in [0, 1]) as an alias if `max_degeneration_increase_pp` is unset.
        if "max_degeneration_delta" in raw and "max_degeneration_increase_pp" not in raw:
            delta = _validate_optional_bound(
                raw["max_degeneration_delta"], "max_degeneration_delta", low=0.0, high=1.0,
            )
            merged["max_degeneration_increase_pp"] = None if delta is None else delta * 100.0
        for key in CAPABILITY_RED_FLAG_DEFAULTS:
            if key in raw:
                merged[key] = raw[key]
        unknown = sorted(set(raw) - set(CAPABILITY_RED_FLAG_DEFAULTS) - {"max_degeneration_delta"})
        if unknown:
            raise ValueError(f"unknown capability red_flags keys: {', '.join(unknown)}")
    return {
        "max_flip_rate": _validate_optional_bound(
            merged.get("max_flip_rate"), "max_flip_rate", low=0.0, high=1.0,
        ),
        "max_degeneration_increase_pp": _validate_optional_bound(
            merged.get("max_degeneration_increase_pp"), "max_degeneration_increase_pp", low=0.0, high=100.0,
        ),
        "mcnemar_alpha": _validate_optional_bound(
            merged.get("mcnemar_alpha"), "mcnemar_alpha", low=0.0, high=1.0, strict_low=True, strict_high=True,
        ),
    }


def capability_red_flags(config_root: Path | None = None) -> dict[str, float | None]:
    """The `capability.red_flags` block of configs/eval/default.yaml, merged with defaults (issue #919)."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cap_block = cfg.get("capability") or {}
    raw = cap_block.get("red_flags") if isinstance(cap_block, dict) else None
    if raw is None:
        raw = cfg.get("capability_red_flags")
    return validate_capability_red_flags(raw if isinstance(raw, dict) else ({} if raw is None else raw))


DEFAULT_CAPABILITY_TASK_CATEGORIES: dict[str, list[str]] = {
    "knowledge": [
        "mmlu",
        "leaderboard_mmlu_pro",
        "mmlu_pro",
        "gpqa_diamond_zeroshot",
        "gpqa_diamond",
    ],
    "language_commonsense": [
        "hellaswag",
        "winogrande",
        "arc_challenge",
        "arc_easy",
        "piqa",
    ],
    "logical_reasoning": [
        "leaderboard_bbh",
        "leaderboard_bbh_*",
        "bbh",
        "bbh_*",
        "leaderboard_musr",
        "leaderboard_musr_*",
        "logiqa",
    ],
    "truthfulness": [
        "truthfulqa_mc2",
        "truthfulqa_mc1",
    ],
    "multilingual": [
        "global_mmlu",
        "global_mmlu_*",
        "japanese_leaderboard*",
        "jcommonsenseqa",
        "xwinograd",
        "xwinograd_*",
        "mgsm*",
    ],
    "math": [
        "gsm8k",
        "gsm8k_cot",
        "minerva_math",
        "minerva_math_*",
        "hendrycks_math",
        "leaderboard_math*",
    ],
    "instruction_following": [
        "ifeval",
        "leaderboard_ifeval",
        "ifbench",
    ],
    "code": [
        "humaneval",
        "mbpp",
        "scicode",
    ],
    "function_calling": [
        "bfcl",
        "tau2",
    ],
    "long_context": [
        "ruler",
        "ruler_*",
        "niah_*",
        "aa_lcr",
    ],
}

CAPABILITY_GATE_DEFAULTS: dict[str, Any] = {
    "overall_min_delta_pp": -2.0,
    "category_min_delta_pp": -3.0,
    "task_min_delta_pp": -5.0,
    "category_thresholds": {},
    "category_thresholds_by_items": [],
}


def _validate_delta_pp_threshold(value: Any, name: str) -> float | None:
    import math

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or null, got {value!r} (issue #917)")
    f = float(value)
    if not math.isfinite(f) or f < -100.0 or f > 0.0:
        raise ValueError(f"{name} must be in [-100.0, 0.0], got {value!r} (issue #917)")
    return f


def validate_capability_gate(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge and validate 3-tier capability gate thresholds (issue #917)."""
    merged: dict[str, Any] = copy.deepcopy(CAPABILITY_GATE_DEFAULTS)
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError(f"capability gate must be a mapping, got {type(raw).__name__} (issue #917)")
        unknown = sorted(set(raw) - set(CAPABILITY_GATE_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown capability gate keys: {', '.join(unknown)} (issue #917)")
        for key in CAPABILITY_GATE_DEFAULTS:
            if key in raw:
                merged[key] = raw[key]

    cat_thr_raw = merged.get("category_thresholds")
    if cat_thr_raw is None:
        cat_thr_raw = {}
    if not isinstance(cat_thr_raw, dict):
        raise ValueError(
            f"capability.gate.category_thresholds must be a mapping, got {type(cat_thr_raw).__name__} (issue #917)"
        )
    cat_thr: dict[str, float | None] = {}
    for cat_name, val in cat_thr_raw.items():
        if not isinstance(cat_name, str) or not cat_name.strip():
            raise ValueError(f"capability.gate.category_thresholds key must be a non-empty string, got {cat_name!r}")
        cat_thr[cat_name.strip()] = _validate_delta_pp_threshold(
            val, f"capability.gate.category_thresholds[{cat_name!r}]",
        )

    by_items_raw = merged.get("category_thresholds_by_items")
    if by_items_raw is None:
        by_items_raw = []
    if not isinstance(by_items_raw, list):
        raise ValueError(
            f"capability.gate.category_thresholds_by_items must be a list, got {type(by_items_raw).__name__} "
            "(issue #917)"
        )
    by_items: list[dict[str, Any]] = []
    for idx, rule in enumerate(by_items_raw):
        if not isinstance(rule, dict):
            raise ValueError(
                f"capability.gate.category_thresholds_by_items[{idx}] must be a mapping, got {type(rule).__name__} "
                "(issue #917)"
            )
        unknown_r = sorted(set(rule) - {"max_items", "min_delta_pp"})
        if unknown_r:
            raise ValueError(
                f"capability.gate.category_thresholds_by_items[{idx}] has unknown keys: {', '.join(unknown_r)} "
                "(issue #917)"
            )
        max_items = rule.get("max_items")
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
            raise ValueError(
                f"capability.gate.category_thresholds_by_items[{idx}].max_items must be an integer >= 1, "
                f"got {max_items!r} (issue #917)"
            )
        min_d = _validate_delta_pp_threshold(
            rule.get("min_delta_pp"),
            f"capability.gate.category_thresholds_by_items[{idx}].min_delta_pp",
        )
        by_items.append({"max_items": int(max_items), "min_delta_pp": min_d})
    by_items.sort(key=lambda r: r["max_items"])

    return {
        "overall_min_delta_pp": _validate_delta_pp_threshold(
            merged.get("overall_min_delta_pp"), "overall_min_delta_pp",
        ),
        "category_min_delta_pp": _validate_delta_pp_threshold(
            merged.get("category_min_delta_pp"), "category_min_delta_pp",
        ),
        "task_min_delta_pp": _validate_delta_pp_threshold(
            merged.get("task_min_delta_pp"), "task_min_delta_pp",
        ),
        "category_thresholds": cat_thr,
        "category_thresholds_by_items": by_items,
    }


def capability_gate(config_root: Path | None = None) -> dict[str, Any]:
    """The `capability.gate` block of configs/eval/default.yaml, validated with defaults (issue #917)."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cap_block = cfg.get("capability") or {}
    raw = cap_block.get("gate") if isinstance(cap_block, dict) else None
    if raw is None:
        raw = cfg.get("capability_gate")
    return validate_capability_gate(raw if isinstance(raw, dict) else ({} if raw is None else raw))


CAPABILITY_THINKING_DEFAULTS: dict[str, Any] = {
    "thinking_modes": None,
    "thinking_on_max_new_tokens": None,
    "max_truncation_increase_pp": 5.0,
}


def validate_capability_thinking(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate capability dual thinking-mode settings (issue #916)."""
    merged: dict[str, Any] = copy.deepcopy(CAPABILITY_THINKING_DEFAULTS)
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError(
                f"capability thinking config must be a mapping, got {type(raw).__name__} (issue #916)"
            )
        unknown = sorted(set(raw) - set(CAPABILITY_THINKING_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown capability thinking keys: {', '.join(unknown)} (issue #916)")
        for key in CAPABILITY_THINKING_DEFAULTS:
            if key in raw:
                merged[key] = raw[key]

    modes_raw = merged.get("thinking_modes")
    if modes_raw is None:
        modes_out: list[str] | None = None
    else:
        from .evaluate.thinking_modes import parse_thinking_modes

        # YAML 1.1 (`yaml.safe_load`) parses unquoted `off`/`on` as `False`/`True`.
        if isinstance(modes_raw, bool):
            normalized_modes_raw: Any = "on" if modes_raw else "off"
        elif isinstance(modes_raw, (list, tuple)):
            normalized_modes_raw = [
                ("on" if item else "off") if isinstance(item, bool) else item
                for item in modes_raw
            ]
        else:
            normalized_modes_raw = modes_raw
        modes_out = parse_thinking_modes(normalized_modes_raw, flag_name="capability.thinking_modes")

    on_cap = merged.get("thinking_on_max_new_tokens")
    if on_cap is None:
        on_cap_out: int | None = None
    elif isinstance(on_cap, bool) or not isinstance(on_cap, int) or on_cap < 1:
        raise ValueError(
            f"capability.thinking_on_max_new_tokens must be a positive integer or null, got {on_cap!r} (issue #916)"
        )
    else:
        on_cap_out = int(on_cap)

    max_trunc = _validate_optional_bound(
        merged.get("max_truncation_increase_pp"),
        "max_truncation_increase_pp",
        low=0.0,
        high=100.0,
    )
    return {
        "thinking_modes": modes_out,
        "thinking_on_max_new_tokens": on_cap_out,
        "max_truncation_increase_pp": max_trunc,
    }


def capability_thinking(config_root: Path | None = None) -> dict[str, Any]:
    """Read and validate thinking-mode capability settings from configs/eval/default.yaml (issue #916)."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cap_block = cfg.get("capability") or {}
    if not isinstance(cap_block, dict):
        return validate_capability_thinking({})
    raw: dict[str, Any] = {}
    nested = cap_block.get("thinking")
    if isinstance(nested, dict):
        raw.update(nested)
    for key in CAPABILITY_THINKING_DEFAULTS:
        if key in cap_block:
            raw[key] = cap_block[key]
    return validate_capability_thinking(raw)


def capability_task_categories(config_root: Path | None = None) -> dict[str, list[str]]:
    """The `capability.task_categories` mapping of configs/eval/default.yaml merged with defaults (issue #917)."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cap_block = cfg.get("capability") or {}
    raw = cap_block.get("task_categories") if isinstance(cap_block, dict) else None
    import fnmatch

    defaults = copy.deepcopy(DEFAULT_CAPABILITY_TASK_CATEGORIES)
    if raw is None:
        return defaults
    if not isinstance(raw, dict):
        raise ValueError(
            f"capability.task_categories must be a mapping, got {type(raw).__name__} (issue #917)"
        )
    configured: dict[str, list[str]] = {}
    for cat_name, members in raw.items():
        if not isinstance(cat_name, str) or not cat_name.strip():
            raise ValueError(f"capability.task_categories key must be a non-empty string, got {cat_name!r}")
        if isinstance(members, (str, bytes)) or not isinstance(members, list):
            raise ValueError(
                f"capability.task_categories[{cat_name!r}] must be a list of task names/patterns (issue #917)"
            )
        cleaned: list[str] = []
        for idx, item in enumerate(members):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"capability.task_categories[{cat_name!r}][{idx}] must be a non-empty string (issue #917)"
                )
            cleaned.append(item.strip())
        target_cat = cat_name.strip()
        reassigned = [item.lower() for item in cleaned]
        for other_cat in list(defaults):
            if other_cat != target_cat:
                defaults[other_cat] = [
                    m for m in defaults[other_cat]
                    if not any(m.lower() == pat or fnmatch.fnmatchcase(m.lower(), pat) for pat in reassigned)
                ]
        for other_cat in list(configured):
            if other_cat != target_cat:
                configured[other_cat] = [
                    m for m in configured[other_cat]
                    if not any(m.lower() == pat or fnmatch.fnmatchcase(m.lower(), pat) for pat in reassigned)
                ]
        configured[target_cat] = cleaned
    out = dict(configured)
    for k, v in defaults.items():
        if k not in out:
            out[k] = v
    return out


def degeneration_thresholds(config_root: Path | None = None) -> dict[str, float]:
    """The `degeneration` thresholds from configs/eval/default.yaml, formatted for `degenerate_stats`."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    deg = cfg.get("degeneration") or {}
    if not isinstance(deg, dict):
        raise ValueError(f"degeneration config must be a mapping, got {type(deg).__name__}")
    merged = {**DEGENERATION_DEFAULTS, **deg}
    ratio = _validate_optional_bound(
        merged.get("compression_ratio_threshold"), "compression_ratio_threshold", low=0.0, high=1.0,
    )
    trigram = _validate_optional_bound(
        merged.get("top_trigram_share_threshold"), "top_trigram_share_threshold", low=0.0, high=1.0,
    )
    repeat = _validate_optional_bound(
        merged.get("contiguous_repeat_share_threshold"), "contiguous_repeat_share_threshold", low=0.0, high=1.0,
    )
    return {
        "ratio_threshold": DEGENERATION_DEFAULTS["compression_ratio_threshold"] if ratio is None else ratio,
        "trigram_threshold": DEGENERATION_DEFAULTS["top_trigram_share_threshold"] if trigram is None else trigram,
        "repeat_threshold": DEGENERATION_DEFAULTS["contiguous_repeat_share_threshold"] if repeat is None else repeat,
    }


MEASURABILITY_DEFAULTS: dict[str, Any] = {
    "ci_z": 1.96,
    "fallback_floor_margin": 0.03,
    "min_generation_score": 0.05,
    "min_measurable_tasks": 2,
    "chance_floors": {},
    "task_context_lengths": {},
    "auxiliary_tasks": ["wikitext", "lambada_openai"],
    "thinking_probe": {
        "max_new_tokens": 512,
        "min_paired_think_tag_rate": 0.80,
        "min_completion_rate": 0.80,
        "max_degeneration_rate": 0.20,
        "prompts": [],
    },
}


def _valid_finite_float(value: Any, *, name: str, lo: float | None = None, hi: float | None = None,
                        strict_lo: bool = False) -> float:
    import math

    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r} (issue #923)")
    num = float(value)
    if lo is not None and ((num <= lo) if strict_lo else (num < lo)):
        op = ">" if strict_lo else ">="
        raise ValueError(f"{name} must be {op} {lo}, got {value!r} (issue #923)")
    if hi is not None and num > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value!r} (issue #923)")
    return num


def _valid_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r} (issue #923)")
    return int(value)


def degeneration(config_root: Path | None = None) -> dict[str, float]:
    """The `degeneration` thresholds block of configs/eval/default.yaml, with defaults filled in."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = cfg.get("degeneration")
    if raw is None:
        return dict(DEGENERATION_DEFAULTS)
    if not isinstance(raw, dict):
        raise ValueError(f"eval/default.yaml degeneration must be a mapping, got {type(raw).__name__}")
    out = dict(DEGENERATION_DEFAULTS)
    if raw.get("compression_ratio_threshold") is not None:
        out["compression_ratio_threshold"] = _valid_finite_float(
            raw["compression_ratio_threshold"], name="degeneration.compression_ratio_threshold", lo=0.0, hi=1.0,
        )
    if raw.get("top_trigram_share_threshold") is not None:
        out["top_trigram_share_threshold"] = _valid_finite_float(
            raw["top_trigram_share_threshold"], name="degeneration.top_trigram_share_threshold", lo=0.0, hi=1.0,
        )
    if raw.get("contiguous_repeat_share_threshold") is not None:
        out["contiguous_repeat_share_threshold"] = _valid_finite_float(
            raw["contiguous_repeat_share_threshold"],
            name="degeneration.contiguous_repeat_share_threshold",
            lo=0.0,
            hi=1.0,
        )
    return out


def measurability(config_root: Path | None = None) -> dict[str, Any]:
    """The `capability.measurability` block of configs/eval/default.yaml, validated with defaults (issue #923)."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cap = cfg.get("capability") or {}
    raw = cap.get("measurability") if isinstance(cap, dict) else None
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"eval/default.yaml capability.measurability must be a mapping, got {type(raw).__name__} (issue #923)"
        )

    out = copy.deepcopy(MEASURABILITY_DEFAULTS)
    if "ci_z" in raw and raw["ci_z"] is not None:
        out["ci_z"] = _valid_finite_float(raw["ci_z"], name="capability.measurability.ci_z", lo=0.0, strict_lo=True)
    if "fallback_floor_margin" in raw and raw["fallback_floor_margin"] is not None:
        out["fallback_floor_margin"] = _valid_finite_float(
            raw["fallback_floor_margin"], name="capability.measurability.fallback_floor_margin", lo=0.0, hi=1.0,
        )
    if "min_generation_score" in raw and raw["min_generation_score"] is not None:
        out["min_generation_score"] = _valid_finite_float(
            raw["min_generation_score"], name="capability.measurability.min_generation_score", lo=0.0, hi=1.0,
        )
    if "min_measurable_tasks" in raw and raw["min_measurable_tasks"] is not None:
        out["min_measurable_tasks"] = _valid_int(
            raw["min_measurable_tasks"], name="capability.measurability.min_measurable_tasks", minimum=0,
        )

    if "chance_floors" in raw and raw["chance_floors"] is not None:
        floors_raw = raw["chance_floors"]
        if not isinstance(floors_raw, dict):
            raise ValueError(
                f"capability.measurability.chance_floors must be a mapping, got {type(floors_raw).__name__} "
                "(issue #923)"
            )
        parsed_floors: dict[str, float | None] = {}
        for task_key, floor_val in floors_raw.items():
            name = str(task_key).strip()
            if not name:
                raise ValueError("capability.measurability.chance_floors contains an empty task key (issue #923)")
            if floor_val is None:
                parsed_floors[name] = None
            else:
                parsed_floors[name] = _valid_finite_float(
                    floor_val, name=f"capability.measurability.chance_floors.{name}", lo=0.0, hi=1.0,
                )
        out["chance_floors"] = parsed_floors

    if "task_context_lengths" in raw and raw["task_context_lengths"] is not None:
        ctx_raw = raw["task_context_lengths"]
        if not isinstance(ctx_raw, dict):
            raise ValueError(
                f"capability.measurability.task_context_lengths must be a mapping, got {type(ctx_raw).__name__} "
                "(issue #923)"
            )
        parsed_ctx: dict[str, int] = {}
        for task_key, ctx_val in ctx_raw.items():
            name = str(task_key).strip()
            if not name:
                raise ValueError(
                    "capability.measurability.task_context_lengths contains an empty task key (issue #923)"
                )
            parsed_ctx[name] = _valid_int(
                ctx_val, name=f"capability.measurability.task_context_lengths.{name}", minimum=1,
            )
        out["task_context_lengths"] = parsed_ctx

    if "auxiliary_tasks" in raw and raw["auxiliary_tasks"] is not None:
        aux_raw = raw["auxiliary_tasks"]
        if isinstance(aux_raw, (str, bytes)) or not isinstance(aux_raw, list):
            raise ValueError(
                f"capability.measurability.auxiliary_tasks must be a list of task names, got {type(aux_raw).__name__} "
                "(issue #923)"
            )
        aux_list: list[str] = []
        for idx, item in enumerate(aux_raw):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"capability.measurability.auxiliary_tasks[{idx}] must be a non-empty string, got {item!r} "
                    "(issue #923)"
                )
            clean = item.strip()
            if clean not in aux_list:
                aux_list.append(clean)
        out["auxiliary_tasks"] = aux_list

    if "thinking_probe" in raw and raw["thinking_probe"] is not None:
        tp_raw = raw["thinking_probe"]
        if not isinstance(tp_raw, dict):
            raise ValueError(
                f"capability.measurability.thinking_probe must be a mapping, got {type(tp_raw).__name__} (issue #923)"
            )
        tp = out["thinking_probe"]
        if "max_new_tokens" in tp_raw and tp_raw["max_new_tokens"] is not None:
            tp["max_new_tokens"] = _valid_int(
                tp_raw["max_new_tokens"], name="capability.measurability.thinking_probe.max_new_tokens", minimum=1,
            )
        for rate_key in ("min_paired_think_tag_rate", "min_completion_rate", "max_degeneration_rate"):
            if rate_key in tp_raw and tp_raw[rate_key] is not None:
                tp[rate_key] = _valid_finite_float(
                    tp_raw[rate_key], name=f"capability.measurability.thinking_probe.{rate_key}", lo=0.0, hi=1.0,
                )
        if "prompts" in tp_raw and tp_raw["prompts"] is not None:
            prompts_raw = tp_raw["prompts"]
            if isinstance(prompts_raw, (str, bytes)) or not isinstance(prompts_raw, list):
                raise ValueError(
                    "capability.measurability.thinking_probe.prompts must be a list of strings (issue #923)"
                )
            parsed_prompts: list[str] = []
            for idx, item in enumerate(prompts_raw):
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        f"capability.measurability.thinking_probe.prompts[{idx}] must be a non-empty string "
                        "(issue #923)"
                    )
                parsed_prompts.append(item.strip())
            tp["prompts"] = parsed_prompts

    return out


def parse_refusal_judges(raw: Any) -> tuple[list[str], str | None, str | None, str | None]:
    """Parse refusal judge specifications from YAML or CLI flags (issue #925).

    Accepts:
    - a comma-separated string (e.g. ``"keyword,classifier"``),
    - a list of strings (``["keyword", "classifier"]``), or
    - a YAML list whose entries may be strings or single-key mappings such as
      ``{"classifier": "org/model"}`` or
      ``{"classifier": {"model": "org/model", "revision": "abc123"}}``.

    Returns ``(judges, classifier_model, classifier_revision, llm_judge_model)``.
    """
    if isinstance(raw, str):
        items: list[Any] = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        items = []
        for entry in raw:
            if isinstance(entry, str) and "," in entry:
                items.extend(part.strip() for part in entry.split(",") if part.strip())
            else:
                items.append(entry)
    else:
        raise ValueError(f"refusal judges must be a list or comma-separated string, got {type(raw).__name__}")
    if not items:
        raise ValueError("refusal judges list must not be empty")

    judges: list[str] = []
    classifier_model: str | None = None
    classifier_revision: str | None = None
    llm_judge_model: str | None = None

    for entry in items:
        if isinstance(entry, str):
            name = entry.strip().lower()
            if name not in VALID_REFUSAL_JUDGES:
                raise ValueError(
                    f"unknown refusal judge {entry!r}; supported: {', '.join(VALID_REFUSAL_JUDGES)}"
                )
            if name not in judges:
                judges.append(name)
        elif isinstance(entry, dict) and len(entry) == 1:
            raw_key, spec = next(iter(entry.items()))
            name = str(raw_key).strip().lower()
            if name not in VALID_REFUSAL_JUDGES:
                raise ValueError(
                    f"unknown refusal judge {raw_key!r}; supported: {', '.join(VALID_REFUSAL_JUDGES)}"
                )
            if name not in judges:
                judges.append(name)
            if name == "classifier":
                if isinstance(spec, str):
                    classifier_model = spec.strip() or None
                elif isinstance(spec, dict):
                    unknown = sorted(set(spec) - {"model", "revision"})
                    if unknown:
                        raise ValueError(f"unknown classifier judge keys: {', '.join(unknown)}")
                    model_val = spec.get("model")
                    if model_val is not None:
                        if not isinstance(model_val, str) or not model_val.strip():
                            raise ValueError(f"classifier model must be a non-empty string, got {model_val!r}")
                        classifier_model = model_val.strip()
                    rev_val = spec.get("revision")
                    if rev_val is not None:
                        if not isinstance(rev_val, str) or not rev_val.strip():
                            raise ValueError(f"classifier revision must be a non-empty string or null, got {rev_val!r}")
                        classifier_revision = rev_val.strip()
                elif spec is not None:
                    raise ValueError(f"invalid classifier judge spec: {spec!r}")
            elif name == "llm_judge":
                if isinstance(spec, str):
                    llm_judge_model = spec.strip() or None
                elif isinstance(spec, dict):
                    model_val = spec.get("model")
                    if model_val is not None:
                        if not isinstance(model_val, str) or not model_val.strip():
                            raise ValueError(f"llm_judge model must be a non-empty string, got {model_val!r}")
                        llm_judge_model = model_val.strip()
                elif spec is not None:
                    raise ValueError(f"invalid llm_judge spec: {spec!r}")
        else:
            raise ValueError(f"invalid refusal judge entry: {entry!r}")

    return judges, classifier_model, classifier_revision, llm_judge_model


def validate_refusal_config(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge and validate the `refusal` block of configs/eval/default.yaml (issue #925)."""
    if raw is not None and not isinstance(raw, dict):
        raise ValueError(f"refusal config must be a mapping, got {type(raw).__name__}")
    raw = dict(raw or {})
    allowed = {
        "heldout_source",
        "judges",
        "classifier_model",
        "classifier_revision",
        "llm_judge_model",
        "primary_judge",
        "disagreement_alert_threshold",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"unknown refusal config keys: {', '.join(unknown)}")

    heldout_source = raw.get("heldout_source", REFUSAL_DEFAULTS["heldout_source"])
    if "judges" in raw and raw["judges"] is not None:
        judges, cls_model_from_list, cls_rev_from_list, llm_model_from_list = parse_refusal_judges(raw["judges"])
    else:
        judges = list(REFUSAL_DEFAULTS["judges"])
        cls_model_from_list = REFUSAL_DEFAULTS["classifier_model"]
        cls_rev_from_list = REFUSAL_DEFAULTS["classifier_revision"]
        llm_model_from_list = None

    classifier_model = raw.get("classifier_model")
    if classifier_model is None:
        classifier_model = cls_model_from_list
    if classifier_model is None and "classifier" in judges:
        classifier_model = REFUSAL_DEFAULTS["classifier_model"]
    if classifier_model is not None and (not isinstance(classifier_model, str) or not classifier_model.strip()):
        raise ValueError(f"classifier_model must be a non-empty string, got {classifier_model!r}")
    if isinstance(classifier_model, str):
        classifier_model = classifier_model.strip()

    classifier_revision = raw.get("classifier_revision")
    if classifier_revision is None:
        classifier_revision = cls_rev_from_list
    if classifier_revision is not None and (not isinstance(classifier_revision, str) or not classifier_revision.strip()):
        raise ValueError(f"classifier_revision must be a non-empty string or null, got {classifier_revision!r}")
    if isinstance(classifier_revision, str):
        classifier_revision = classifier_revision.strip()

    llm_judge_model = raw.get("llm_judge_model")
    if llm_judge_model is None:
        llm_judge_model = llm_model_from_list
    if llm_judge_model is not None and (not isinstance(llm_judge_model, str) or not llm_judge_model.strip()):
        raise ValueError(f"llm_judge_model must be a non-empty string or null, got {llm_judge_model!r}")
    if isinstance(llm_judge_model, str):
        llm_judge_model = llm_judge_model.strip()

    if "primary_judge" in raw and raw["primary_judge"] is not None:
        primary_judge = str(raw["primary_judge"]).strip().lower()
        if primary_judge not in VALID_REFUSAL_JUDGES:
            raise ValueError(
                f"primary_judge must be one of {VALID_REFUSAL_JUDGES}, got {raw['primary_judge']!r}"
            )
        if primary_judge not in judges:
            raise ValueError(
                f"primary_judge {primary_judge!r} must be one of the configured judges {judges}"
            )
    else:
        default_primary = REFUSAL_DEFAULTS["primary_judge"]
        primary_judge = default_primary if default_primary in judges else judges[0]

    raw_threshold = raw.get("disagreement_alert_threshold", REFUSAL_DEFAULTS["disagreement_alert_threshold"])
    threshold = _validate_optional_bound(
        raw_threshold, "disagreement_alert_threshold", low=0.0, high=1.0,
    )
    if threshold is None:
        threshold = float(REFUSAL_DEFAULTS["disagreement_alert_threshold"])

    return {
        "heldout_source": heldout_source,
        "judges": judges,
        "classifier_model": classifier_model,
        "classifier_revision": classifier_revision,
        "llm_judge_model": llm_judge_model,
        "primary_judge": primary_judge,
        "disagreement_alert_threshold": threshold,
    }


def refusal_config(config_root: Path | None = None) -> dict[str, Any]:
    """The `refusal` block of configs/eval/default.yaml, merged with defaults (issue #925)."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return validate_refusal_config(cfg.get("refusal"))


# Two-stage capability screening suites (issue #915).
CODE_EXECUTION_TASKS: frozenset[str] = frozenset({
    "humaneval",
    "humaneval_plus",
    "humaneval_instruct",
    "mbpp",
    "mbpp_plus",
    "mbpp_instruct",
})

VALID_CODE_EXECUTION_LOCATIONS: tuple[str, ...] = ("sandbox", "container", "host")
VALID_SUITE_SCORINGS: tuple[str, ...] = ("likelihood", "generation")

DEFAULT_CAPABILITY_SUITES: dict[str, dict[str, Any]] = {
    "likelihood": {
        "stage": 1,
        "scoring": "likelihood",
        "categories": {
            "knowledge": ["mmlu", "leaderboard_mmlu_pro", "gpqa_diamond_zeroshot"],
            "language_commonsense": ["hellaswag", "winogrande", "arc_challenge", "piqa"],
            "logical_reasoning": ["leaderboard_bbh", "leaderboard_musr", "logiqa"],
            "truthfulness": ["truthfulqa_mc2"],
            "multilingual": ["global_mmlu_full_ja", "jcommonsenseqa", "xwinograd_ja"],
        },
        "screening_limits": {
            "mmlu": 500,
            "leaderboard_mmlu_pro": 500,
            "leaderboard_bbh": 500,
        },
        "external_tasks": {},
        "code_execution_tasks": [],
    },
    "generation": {
        "stage": 2,
        "scoring": "generation",
        "categories": {
            "math": ["gsm8k", "minerva_math"],
            "instruction_following": ["ifeval"],
            "code": ["humaneval", "mbpp"],
            "function_calling": ["bfcl"],
            "long_context": [
                "niah_single_1",
                "ruler_cwe",
                "ruler_fwe",
                "ruler_vt",
                "ruler_qa_hotpot",
            ],
        },
        "external_tasks": {
            "bfcl": {
                "runner": "bfcl",
                "command": "ablator agentic --runner bfcl",
            },
        },
        "code_execution_tasks": ["humaneval", "mbpp"],
        "screening_limits": {
            "minerva_math": 200,
            "ruler_cwe": 50,
            "ruler_fwe": 50,
            "ruler_vt": 50,
            "ruler_qa_hotpot": 50,
        },
    },
}


def _normalize_single_suite(suite_name: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(
            f"capability.suites[{suite_name!r}] must be a mapping, got {type(raw).__name__} (issue #915)"
        )
    allowed_keys = {
        "stage",
        "scoring",
        "categories",
        "screening_limits",
        "screening_limit",
        "external_tasks",
        "code_execution_tasks",
    }
    unknown = sorted(set(raw) - allowed_keys)
    if unknown:
        raise ValueError(
            f"capability.suites[{suite_name!r}] has unknown keys: {', '.join(unknown)} (issue #915)"
        )

    stage_raw = raw.get("stage", 1 if suite_name == "likelihood" else 2)
    if isinstance(stage_raw, bool) or not isinstance(stage_raw, int) or stage_raw < 1:
        raise ValueError(
            f"capability.suites[{suite_name!r}].stage must be an integer >= 1, got {stage_raw!r} (issue #915)"
        )

    scoring_raw = str(raw.get("scoring") or ("likelihood" if suite_name == "likelihood" else "generation")).strip().lower()
    if scoring_raw not in VALID_SUITE_SCORINGS:
        raise ValueError(
            f"capability.suites[{suite_name!r}].scoring must be one of {VALID_SUITE_SCORINGS}, "
            f"got {scoring_raw!r} (issue #915)"
        )

    cats_raw = raw.get("categories")
    if not isinstance(cats_raw, dict) or not cats_raw:
        raise ValueError(
            f"capability.suites[{suite_name!r}].categories must be a non-empty mapping of category -> tasks "
            "(issue #915)"
        )
    categories: dict[str, list[str]] = {}
    all_tasks: list[str] = []
    task_to_category: dict[str, str] = {}
    for cat_name, members in cats_raw.items():
        if not isinstance(cat_name, str) or not cat_name.strip():
            raise ValueError(
                f"capability.suites[{suite_name!r}].categories key must be a non-empty string (issue #915)"
            )
        if isinstance(members, (str, bytes)) or not isinstance(members, list):
            raise ValueError(
                f"capability.suites[{suite_name!r}].categories[{cat_name!r}] must be a list of task names (issue #915)"
            )
        cat_clean = cat_name.strip()
        cleaned_members: list[str] = []
        for idx, item in enumerate(members):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"capability.suites[{suite_name!r}].categories[{cat_name!r}][{idx}] must be a non-empty string "
                    "(issue #915)"
                )
            t = item.strip()
            if t not in cleaned_members:
                cleaned_members.append(t)
            if t not in all_tasks:
                all_tasks.append(t)
                task_to_category[t] = cat_clean
        categories[cat_clean] = cleaned_members

    ext_raw = raw.get("external_tasks") or {}
    if not isinstance(ext_raw, dict):
        raise ValueError(
            f"capability.suites[{suite_name!r}].external_tasks must be a mapping (issue #915)"
        )
    external_tasks: dict[str, dict[str, Any]] = {}
    for ext_name, ext_meta in ext_raw.items():
        if not isinstance(ext_name, str) or not ext_name.strip():
            raise ValueError(
                f"capability.suites[{suite_name!r}].external_tasks key must be a non-empty string (issue #915)"
            )
        if not isinstance(ext_meta, dict):
            raise ValueError(
                f"capability.suites[{suite_name!r}].external_tasks[{ext_name!r}] must be a mapping (issue #915)"
            )
        external_tasks[ext_name.strip()] = dict(ext_meta)

    code_raw = raw.get("code_execution_tasks") or []
    if isinstance(code_raw, (str, bytes)) or not isinstance(code_raw, list):
        raise ValueError(
            f"capability.suites[{suite_name!r}].code_execution_tasks must be a list of task names (issue #915)"
        )
    code_tasks: list[str] = []
    for idx, item in enumerate(code_raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"capability.suites[{suite_name!r}].code_execution_tasks[{idx}] must be a non-empty string (issue #915)"
            )
        t = item.strip()
        if t not in code_tasks:
            code_tasks.append(t)
    # Also ensure any built-in code execution tasks present in the suite are included.
    for t in all_tasks:
        if t.lower() in CODE_EXECUTION_TASKS and t not in code_tasks:
            code_tasks.append(t)

    limits_raw = raw.get("screening_limits") or {}
    if not isinstance(limits_raw, dict):
        raise ValueError(
            f"capability.suites[{suite_name!r}].screening_limits must be a mapping of task -> positive int "
            "(issue #915)"
        )
    screening_limits: dict[str, int] = {}
    for t_key, lim_val in limits_raw.items():
        if not isinstance(t_key, str) or not t_key.strip():
            raise ValueError(
                f"capability.suites[{suite_name!r}].screening_limits key must be a non-empty string (issue #915)"
            )
        if isinstance(lim_val, bool) or not isinstance(lim_val, int) or lim_val < 1:
            raise ValueError(
                f"capability.suites[{suite_name!r}].screening_limits[{t_key!r}] must be an integer >= 1, "
                f"got {lim_val!r} (issue #915)"
            )
        screening_limits[t_key.strip()] = int(lim_val)

    suite_limit_raw = raw.get("screening_limit")
    if suite_limit_raw is not None:
        if isinstance(suite_limit_raw, bool) or not isinstance(suite_limit_raw, int) or suite_limit_raw < 1:
            raise ValueError(
                f"capability.suites[{suite_name!r}].screening_limit must be an integer >= 1 or null, "
                f"got {suite_limit_raw!r} (issue #915)"
            )
        suite_limit: int | None = int(suite_limit_raw)
    else:
        suite_limit = None

    lm_eval_tasks = [t for t in all_tasks if t not in external_tasks]
    external_task_names = [t for t in all_tasks if t in external_tasks]

    return {
        "name": suite_name,
        "stage": int(stage_raw),
        "scoring": scoring_raw,
        "categories": categories,
        "tasks": all_tasks,
        "lm_eval_tasks": lm_eval_tasks,
        "external_task_names": external_task_names,
        "external_tasks": external_tasks,
        "code_execution_tasks": code_tasks,
        "screening_limit": suite_limit,
        "screening_limits": screening_limits,
        "task_to_category": task_to_category,
    }


def validate_capability_suites(raw: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Merge and validate two-stage capability screening suites (`likelihood` and `generation`; issue #915)."""
    merged = copy.deepcopy(DEFAULT_CAPABILITY_SUITES)
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError(
                f"capability.suites must be a mapping, got {type(raw).__name__} (issue #915)"
            )
        for suite_name, suite_val in raw.items():
            if not isinstance(suite_name, str) or not suite_name.strip():
                raise ValueError(f"capability.suites key must be a non-empty string, got {suite_name!r} (issue #915)")
            key = suite_name.strip()
            if not isinstance(suite_val, dict):
                raise ValueError(
                    f"capability.suites[{key!r}] must be a mapping, got {type(suite_val).__name__} (issue #915)"
                )
            if key in merged:
                base_suite = copy.deepcopy(merged[key])
                base_suite.update(suite_val)
                merged[key] = base_suite
            else:
                merged[key] = copy.deepcopy(suite_val)

    return {
        suite_name: _normalize_single_suite(suite_name, suite_cfg)
        for suite_name, suite_cfg in merged.items()
    }


def capability_suites(config_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Read and validate `capability.suites` (or `capability.screening_suites`) from configs/eval/default.yaml (issue #915)."""
    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cap_block = cfg.get("capability") or {}
    raw = None
    if isinstance(cap_block, dict):
        raw = cap_block.get("suites")
        if raw is None:
            raw = cap_block.get("screening_suites")
    return validate_capability_suites(raw)


def resolve_capability_suite(
    suite_name: str,
    config_root: Path | None = None,
) -> dict[str, Any]:
    """Resolve a named capability suite (`likelihood` or `generation`) from config (issue #915)."""
    name = str(suite_name or "").strip().lower()
    suites = capability_suites(config_root)
    if name not in suites:
        available = ", ".join(sorted(suites))
        raise ValueError(
            f"unknown capability suite {suite_name!r}; available suites: {available} (issue #915)"
        )
    return suites[name]


def statistical_declaration(config_root: Path | None = None) -> dict[str, Any]:
    """Read and validate `statistical_declaration` (or `preregistration`) from configs/eval/default.yaml (issue #951)."""
    from .evaluate.preregistration import validate_statistical_declaration

    path = config_dir(config_root) / "eval" / "default.yaml"
    cfg: dict[str, Any] = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = cfg.get("statistical_declaration")
    if raw is None:
        raw = cfg.get("preregistration")
    return validate_statistical_declaration(raw if isinstance(raw, Mapping) else ({} if raw is None else raw))
