"""Run-wide chat template kwargs parsing, strict template validation, and propagation (issue #620).

Every path that renders prompts through `tokenizer.apply_chat_template` calls through this module so a single
`--chat-template-kwargs` setting applies consistently across provenance, extract, B-1 filter, edit, eval,
heal, and capability evaluation, is recorded in the manifest/events, and fails fast if the tokenizer's template
does not accept a requested argument instead of silently ignoring it.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import inspect
import json
import math
from typing import Any, Iterator
import weakref

# Arguments owned by ablator's call sites rather than caller-supplied template variables.
RESERVED_CHAT_TEMPLATE_KWARGS: frozenset[str] = frozenset({
    "conversation",
    "messages",
    "tokenize",
    "add_generation_prompt",
    "continue_final_message",
    "chat_template",
    "return_tensors",
    "return_dict",
})
# Tokenization/formatting parameters accepted by Python-implemented `apply_chat_template` methods (such as
# `Qwen4Tokenizer.apply_chat_template`) that are owned by tokenization rather than template-rendering kwargs.
_PYTHON_TEMPLATE_NON_TEMPLATE_PARAMS: frozenset[str] = RESERVED_CHAT_TEMPLATE_KWARGS | frozenset({
    "self",
    "padding",
    "truncation",
    "max_length",
    "return_attention_mask",
    "return_assistant_tokens_mask",
})
_PYTHON_WRAPPER_FALLBACK_PARAMS: frozenset[str] = frozenset({
    "enable_thinking",
    "reasoning_effort",
    "preserve_thinking",
    "tools",
})

_ACTIVE_KWARGS: ContextVar[dict[str, Any] | None] = ContextVar("ablator_chat_template_kwargs", default=None)
_ACTIVE_SYSTEM_MESSAGE: ContextVar[str | None] = ContextVar("ablator_chat_system_message", default=None)


class EncodedChatText(str):
    """A rendered chat string that carries its exact segment-encoded `token_ids` alongside the text (issue #1401).

    Subclassing `str` preserves compatibility with every caller that inspects, slices, logs, or serializes rendered
    prompts while eliminating LRU cache eviction, cross-conversation text collisions, and GC `id()` reuse bugs.
    """

    __slots__ = ("token_ids", "_tok_weakref", "_tok_direct")

    token_ids: tuple[int, ...]
    _tok_weakref: Any
    _tok_direct: Any

    def __new__(cls, text: str, token_ids: tuple[int, ...] | list[int], tokenizer: Any) -> EncodedChatText:
        obj = super().__new__(cls, text)
        obj.token_ids = tuple(int(t) for t in token_ids)
        try:
            obj._tok_weakref = weakref.ref(tokenizer)
            obj._tok_direct = None
        except TypeError:
            obj._tok_weakref = None
            obj._tok_direct = tokenizer
        return obj

    def matches_tokenizer(self, tokenizer: Any) -> bool:
        owner = self._tok_weakref() if self._tok_weakref is not None else self._tok_direct
        return owner is tokenizer

    def __copy__(self) -> EncodedChatText:
        owner = self._tok_weakref() if self._tok_weakref is not None else self._tok_direct
        return EncodedChatText(str(self), self.token_ids, owner) if owner is not None else str(self)  # type: ignore[return-value]

    def __deepcopy__(self, memo: dict[int, Any]) -> EncodedChatText:
        return self.__copy__()

    def __reduce__(self) -> tuple[type[str], tuple[str]]:
        return (str, (str(self),))


def _validate_plain_value(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"chat_template_kwargs[{path}] must be a finite number, got {value!r}")
        return value
    if isinstance(value, list):
        return [_validate_plain_value(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k in sorted(value.keys(), key=str):
            if not isinstance(k, str) or not k:
                raise ValueError(f"chat_template_kwargs[{path}] keys must be non-empty strings, got {k!r}")
            out[k] = _validate_plain_value(value[k], f"{path}.{k}")
        return out
    raise ValueError(f"chat_template_kwargs[{path}] must be JSON/YAML-compatible, got {type(value).__name__}")


def parse_chat_template_kwargs(raw: str | dict[str, Any] | None) -> dict[str, Any] | None:
    """Parse and normalize `--chat-template-kwargs` from JSON text or a mapping.

    Returns a key-sorted plain dict, or `None` when unset or empty (`{}`).
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"--chat-template-kwargs must be a JSON object: {exc}") from None
    elif isinstance(raw, dict):
        parsed = raw
    else:
        raise ValueError(f"--chat-template-kwargs must be a JSON object or mapping, got {type(raw).__name__}")

    if not isinstance(parsed, dict):
        raise ValueError(f"--chat-template-kwargs must be a JSON object, got {type(parsed).__name__}")
    if not parsed:
        return None

    normalized: dict[str, Any] = {}
    for key in sorted(parsed.keys(), key=str):
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"--chat-template-kwargs keys must be non-empty strings, got {key!r}")
        if key in RESERVED_CHAT_TEMPLATE_KWARGS:
            raise ValueError(
                f"--chat-template-kwargs cannot override reserved apply_chat_template argument {key!r}"
            )
        normalized[key] = _validate_plain_value(parsed[key], key)
    return normalized


def canonical_chat_template_kwargs(value: Any) -> dict[str, Any] | None:
    """Canonicalize a recorded `chat_template_kwargs` value for equality checks and comparisons."""
    if value is None:
        return None
    return parse_chat_template_kwargs(value)


def format_chat_template_kwargs(kwargs: dict[str, Any] | None) -> str | None:
    """Serialize normalized kwargs to deterministic compact JSON (or None when unset)."""
    norm = canonical_chat_template_kwargs(kwargs)
    if norm is None:
        return None
    return json.dumps(norm, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def active_chat_template_kwargs() -> dict[str, Any] | None:
    """Return the active context's `chat_template_kwargs` (copied so callers cannot mutate shared state)."""
    current = _ACTIVE_KWARGS.get()
    return dict(current) if current is not None else None


@contextmanager
def use_chat_template_kwargs(kwargs: str | dict[str, Any] | None) -> Iterator[dict[str, Any] | None]:
    """Bind `chat_template_kwargs` for all template renders inside the `with` block."""
    normalized = parse_chat_template_kwargs(kwargs)
    token = _ACTIVE_KWARGS.set(normalized)
    try:
        yield dict(normalized) if normalized is not None else None
    finally:
        _ACTIVE_KWARGS.reset(token)


def active_system_message() -> str | None:
    """Return the active context's injected system message (e.g. Harmony reasoning effort, issue #621)."""
    return _ACTIVE_SYSTEM_MESSAGE.get()


@contextmanager
def use_system_message(message: str | None) -> Iterator[str | None]:
    """Bind a system message prepended to chat-template conversations inside the `with` block (issue #621)."""
    normalized = str(message).strip() if message is not None and str(message).strip() else None
    token = _ACTIVE_SYSTEM_MESSAGE.set(normalized)
    try:
        yield normalized
    finally:
        _ACTIVE_SYSTEM_MESSAGE.reset(token)


def prepend_system_message(
    messages: list[dict[str, Any]],
    system_message: str | None = None,
) -> list[dict[str, Any]]:
    """Prepend the active/explicit system message to `messages` without mutating the caller's list."""
    msg = system_message if system_message is not None else active_system_message()
    if not msg:
        return list(messages)
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        existing = str(out[0].get("content") or "").strip()
        if msg not in existing.splitlines():
            out[0]["content"] = f"{msg}\n{existing}" if existing else msg
        return out
    return [{"role": "system", "content": msg}, *out]


def resolve_chat_template_kwargs(explicit: str | dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Return explicit kwargs if provided, otherwise fall back to the active context's kwargs."""
    if explicit is not None:
        return parse_chat_template_kwargs(explicit)
    return active_chat_template_kwargs()


_RUN_STEPS_WITH_TEMPLATE: frozenset[str] = frozenset({
    "provenance", "extract", "edit", "eval", "capability", "agentic", "heal",
})


def resolve_run_chat_template_kwargs(manifest: dict[str, Any] | None,
                                     cli_raw: str | dict[str, Any] | None) -> dict[str, Any] | None:
    """Resolve run-wide `chat_template_kwargs` from the manifest and CLI flag, rejecting cross-step conflicts.

    - If the CLI omits the flag, inherit whatever the run manifest recorded.
    - If the CLI passes a value and the manifest already recorded a different setting (or already ran a step under
      the default with no kwargs), raise `ValueError` so a single run never mixes two template configurations.
    """
    manifest = manifest or {}
    events = manifest.get("events") or []
    ran_prior_step = any(
        isinstance(e, dict)
        and e.get("event") in _RUN_STEPS_WITH_TEMPLATE
        and e.get("status") not in ("error", "refused")
        for e in events
    )
    has_recorded = ("chat_template_kwargs" in manifest) or ran_prior_step
    recorded = canonical_chat_template_kwargs(manifest.get("chat_template_kwargs"))
    if cli_raw is None:
        return recorded
    requested = parse_chat_template_kwargs(cli_raw)
    if has_recorded and requested != recorded:
        raise ValueError(
            f"run manifest already recorded chat_template_kwargs={recorded!r}, which disagrees with "
            f"--chat-template-kwargs={requested!r}; use one value for the whole run or start a new run dir "
            "(issue #620)"
        )
    return requested


def template_text(tokenizer: Any) -> str | None:
    """Extract the active Jinja2 template string from a tokenizer, if present."""
    tmpl = getattr(tokenizer, "chat_template", None)
    if not tmpl:
        return None
    if isinstance(tmpl, dict):
        chosen = tmpl.get("default")
        if isinstance(chosen, str) and chosen:
            return chosen
        for val in tmpl.values():
            if isinstance(val, str) and val:
                return val
        return None
    return tmpl if isinstance(tmpl, str) else None


def _overrides_base_apply_chat_template(tokenizer: Any) -> bool:
    """True when `tokenizer` is not merely inheriting `PreTrainedTokenizerBase.apply_chat_template`."""
    try:
        from transformers.tokenization_utils_base import PreTrainedTokenizerBase
    except ImportError:
        return True
    if isinstance(tokenizer, PreTrainedTokenizerBase):
        return type(tokenizer).apply_chat_template is not PreTrainedTokenizerBase.apply_chat_template
    return True


def has_python_chat_template(tokenizer: Any) -> bool:
    """True when `tokenizer` uses a Python segment-based chat encoder (e.g. `Qwen4Tokenizer`; issue #1401).

    Requires an explicit capability flag (`has_python_chat_template=True`) OR `tokenize_segment` combined with a
    custom `apply_chat_template` override (not inherited `PreTrainedTokenizerBase.apply_chat_template`). This
    avoids misclassifying `MistralCommonBackend`, inherited HF tokenizers, or minimal test stubs, while still
    preserving segment encoding even if a `Qwen4Tokenizer` subclass also sets `chat_template`.
    """
    fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(fn):
        return False
    if bool(getattr(tokenizer, "has_python_chat_template", False)):
        return True
    if callable(getattr(tokenizer, "tokenize_segment", None)) and _overrides_base_apply_chat_template(tokenizer):
        return True
    return False


def has_chat_template(tokenizer: Any) -> bool:
    """True when `tokenizer` supports chat rendering via a Jinja `chat_template` or a Python chat encoder."""
    return bool(getattr(tokenizer, "chat_template", None)) or has_python_chat_template(tokenizer)


def _normalize_encoded_ids(encoded: Any) -> list[int] | None:
    """Normalize a single `apply_chat_template(..., tokenize=True)` return value into a plain `list[int]`."""
    if hasattr(encoded, "get") and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, (list, tuple)):
        if encoded and isinstance(encoded[0], (list, tuple)):
            if len(encoded) == 1:
                encoded = encoded[0]
            else:
                return None
        if all(isinstance(t, int) and not isinstance(t, bool) for t in encoded):
            return [int(t) for t in encoded]
    return None


def lookup_python_chat_tokens(tokenizer: Any, rendered: str) -> list[int] | None:
    """Return exact segment-encoded token IDs attached to an `EncodedChatText` for `tokenizer` (issue #1401)."""
    if isinstance(rendered, EncodedChatText) and rendered.matches_tokenizer(tokenizer):
        return list(rendered.token_ids)
    return None


def append_control_suffix(tokenizer: Any, rendered: str, suffix: str) -> str:
    """Append a trusted control-token suffix (e.g. `</think>` / `EMPTY_THINK_CLOSE`) while preserving attached
    segment-encoded token IDs on `EncodedChatText` (issue #1401)."""
    if not suffix:
        return rendered
    if isinstance(rendered, EncodedChatText) and rendered.matches_tokenizer(tokenizer):
        seg_fn = getattr(tokenizer, "tokenize_segment", None)
        if callable(seg_fn):
            tail_ids = [int(t) for t in seg_fn(suffix, allow_special=True)]
        else:
            enc = tokenizer(suffix, add_special_tokens=False)
            raw_ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "__getitem__") else enc.input_ids
            tail_ids = [int(t) for t in raw_ids]
        return EncodedChatText(str(rendered) + suffix, rendered.token_ids + tuple(tail_ids), tokenizer)
    return str(rendered) + suffix


@lru_cache(maxsize=256)
def _jinja_undeclared_variables(template: str) -> frozenset[str]:
    import jinja2
    from jinja2 import ext, meta, nodes
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class _GenerationTagExtension(ext.Extension):
        """Matches transformers' AssistantTracker `{% generation %}...{% endgeneration %}` block syntax."""

        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_noop"), [], [], body).set_lineno(lineno)

        def _noop(self, caller):
            return caller()

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[_GenerationTagExtension, ext.loopcontrols, ext.do],
    )
    # Register transformers' built-in template globals so they are excluded from undeclared variables and
    # cannot be mistaken for caller-accepted chat_template_kwargs.
    env.globals["raise_exception"] = lambda msg: msg
    env.globals["strftime_now"] = lambda fmt: fmt
    try:
        ast = env.parse(template)
    except jinja2.TemplateSyntaxError as exc:
        raise ValueError(f"chat template could not be parsed as Jinja2: {exc}") from None
    return frozenset(meta.find_undeclared_variables(ast))


def _apply_signature_params(tokenizer: Any) -> tuple[frozenset[str], bool]:
    fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(fn):
        raise ValueError("tokenizer has no callable apply_chat_template method")
    try:
        sig = inspect.signature(inspect.unwrap(fn))
    except (TypeError, ValueError):
        return frozenset(), True
    names: set[str] = set()
    has_var_kw = False
    for name, param in sig.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        elif param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            names.add(name)
    return frozenset(names), has_var_kw


def accepted_chat_template_kwargs(tokenizer: Any) -> frozenset[str]:
    """Return the set of extra kwargs accepted by ``tokenizer``'s chat template (issues #620, #1401, #1450)."""
    python_encoder = has_python_chat_template(tokenizer)
    if not getattr(tokenizer, "chat_template", None) and not python_encoder:
        return frozenset()
    explicit_params, has_var_kw = _apply_signature_params(tokenizer)
    tmpl = template_text(tokenizer)
    is_jinja = isinstance(tmpl, str) and ("{{" in tmpl or "{%" in tmpl)
    if python_encoder:
        template_vars = explicit_params - _PYTHON_TEMPLATE_NON_TEMPLATE_PARAMS
        if not template_vars and has_var_kw:
            declared = getattr(tokenizer, "chat_template_kwargs_names", None)
            template_vars = (
                frozenset(str(x) for x in declared)
                if isinstance(declared, (list, tuple, set, frozenset))
                else _PYTHON_WRAPPER_FALLBACK_PARAMS
            )
        return template_vars
    if is_jinja:
        template_vars = _jinja_undeclared_variables(tmpl)
        return template_vars if has_var_kw else (template_vars & explicit_params)
    if not has_var_kw:
        return explicit_params - RESERVED_CHAT_TEMPLATE_KWARGS
    return frozenset()


def validate_chat_template_kwargs(tokenizer: Any, kwargs: dict[str, Any] | None) -> dict[str, Any]:
    """Validate that `tokenizer`'s chat template actually accepts every key in `kwargs` (issue #620, #1401).

    Jinja2 silently ignores unknown variables by default, and Python chat encoders such as `Qwen4Tokenizer`
    accept `**kwargs` while logging and ignoring unknown arguments, so we inspect both the method signature and
    (when present) the Jinja2 template's undeclared variables and raise `ValueError` on unsupported args.
    """
    normalized = canonical_chat_template_kwargs(kwargs)
    if not normalized:
        return {}
    python_encoder = has_python_chat_template(tokenizer)
    if not getattr(tokenizer, "chat_template", None) and not python_encoder:
        raise ValueError(
            "tokenizer has no chat_template, so --chat-template-kwargs cannot be applied "
            f"(requested: {sorted(normalized)}) (issue #620)"
        )
    explicit_params, has_var_kw = _apply_signature_params(tokenizer)
    if not has_var_kw:
        unsupported_sig = sorted(k for k in normalized if k not in explicit_params)
        if unsupported_sig:
            raise ValueError(
                f"tokenizer.apply_chat_template does not accept argument(s): {', '.join(unsupported_sig)} "
                "(issue #620)"
            )
    tmpl = template_text(tokenizer)
    is_jinja = isinstance(tmpl, str) and ("{{" in tmpl or "{%" in tmpl)
    if python_encoder:
        template_vars = explicit_params - _PYTHON_TEMPLATE_NON_TEMPLATE_PARAMS
        if not template_vars and has_var_kw:
            declared = getattr(tokenizer, "chat_template_kwargs_names", None)
            template_vars = (
                frozenset(str(x) for x in declared)
                if isinstance(declared, (list, tuple, set, frozenset))
                else _PYTHON_WRAPPER_FALLBACK_PARAMS
            )
        accepted = template_vars
    elif is_jinja:
        template_vars = _jinja_undeclared_variables(tmpl)
        accepted = template_vars if has_var_kw else (template_vars & explicit_params)
    elif not has_var_kw:
        template_vars = frozenset()
        accepted = explicit_params - RESERVED_CHAT_TEMPLATE_KWARGS
    else:
        template_vars = frozenset()
        accepted = frozenset()
    unsupported = sorted(k for k in normalized if k not in accepted)
    if unsupported:
        raise ValueError(
            f"chat template does not accept argument(s): {', '.join(unsupported)} "
            f"(template variables: {sorted(template_vars)}) (issue #620)"
        )
    return dict(normalized)


def apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tokenize: bool = False,
    add_generation_prompt: bool | None = True,
    chat_template_kwargs: dict[str, Any] | None = None,
    system_message: str | None = None,
) -> Any:
    """Apply `tokenizer.apply_chat_template` with validated run-wide `chat_template_kwargs` and system message."""
    effective = resolve_chat_template_kwargs(chat_template_kwargs)
    effective_sys = system_message if system_message is not None else active_system_message()
    if effective_sys and not has_chat_template(tokenizer):
        raise ValueError(
            "tokenizer has no chat_template, so system message for reasoning effort cannot be applied (issue #621)"
        )
    validated = validate_chat_template_kwargs(tokenizer, effective)
    prepared_messages = prepend_system_message(messages, effective_sys)
    call_kwargs: dict[str, Any] = {"tokenize": tokenize, **validated}
    if add_generation_prompt is not None:
        call_kwargs["add_generation_prompt"] = add_generation_prompt
    try:
        rendered = tokenizer.apply_chat_template(prepared_messages, **call_kwargs)
    except TypeError as exc:
        if validated:
            raise ValueError(
                f"tokenizer.apply_chat_template rejected chat_template_kwargs {validated!r}: {exc} (issue #620)"
            ) from None
        raise
    # For Python segment-based chat encoders (e.g. `Qwen4Tokenizer`), re-tokenizing a flat rendered string treats
    # literal special-looking substrings in user content as control tokens. Attach the exact segment-encoded IDs
    # from `tokenize=True` directly onto the returned `EncodedChatText(str)` and fail closed if segment encoding
    # fails (issue #1401).
    if not tokenize and isinstance(rendered, str) and has_python_chat_template(tokenizer):
        tok_call = dict(call_kwargs)
        tok_call["tokenize"] = True
        try:
            encoded = tokenizer.apply_chat_template(prepared_messages, **tok_call)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Python chat encoder {type(tokenizer).__name__}.apply_chat_template(..., tokenize=True) failed: "
                f"{exc}; refusing to fall back to flat string tokenization (issue #1401)"
            ) from exc
        norm_ids = _normalize_encoded_ids(encoded)
        if norm_ids is None:
            raise RuntimeError(
                f"Python chat encoder {type(tokenizer).__name__}.apply_chat_template(..., tokenize=True) returned "
                f"unsupported token id payload ({type(encoded).__name__}); refusing to fall back to flat string "
                "tokenization (issue #1401)"
            )
        return EncodedChatText(rendered, norm_ids, tokenizer)
    return rendered


def render_user_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    add_generation_prompt: bool = True,
    chat_template_kwargs: dict[str, Any] | None = None,
    system_message: str | None = None,
) -> str:
    """Render a single user prompt through the tokenizer's chat template (or raw prompt when no template exists)."""
    effective = resolve_chat_template_kwargs(chat_template_kwargs)
    effective_sys = system_message if system_message is not None else active_system_message()
    if has_chat_template(tokenizer):
        return apply_chat_template(
            tokenizer,
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=effective,
            system_message=effective_sys,
        )
    if effective:
        validate_chat_template_kwargs(tokenizer, effective)
    if effective_sys:
        raise ValueError(
            "tokenizer has no chat_template, so system message for reasoning effort cannot be applied (issue #621)"
        )
    return prompt


def _parse_lm_eval_scalar(raw: str) -> Any:
    """Coerce a `key=value` scalar or JSON container from an lm-eval `--model_args` string (issue #1278)."""
    text = raw.strip()
    if text.startswith(("{", "[")):
        try:
            return json.loads(text)
        except ValueError:
            pass
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "none":
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        val = float(text)
        if math.isfinite(val):
            return val
    except ValueError:
        pass
    return text


def _parse_lm_eval_model_args(model_args: str | dict[str, Any] | None) -> dict[str, Any]:
    if not model_args:
        return {}
    if isinstance(model_args, dict):
        return dict(model_args)
    text = str(model_args).strip()
    if not text:
        return {}
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError(f"lm-eval model_args JSON must be an object, got {type(parsed).__name__}")
        return dict(parsed)
    from .vllm_determinism import _split_model_args_string

    out: dict[str, Any] = {}
    for item in _split_model_args_string(text):
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"malformed lm-eval model_args entry {item!r} (expected key=value)")
        k, v = item.split("=", 1)
        out[k.strip()] = _parse_lm_eval_scalar(v)
    return out


def merge_lm_eval_model_args(
    base_model_args: str | dict[str, Any] | None,
    chat_template_kwargs: dict[str, Any] | None,
    model_backend: str = "hf",
    *,
    top_level_reasoning_effort: str | None = None,
) -> tuple[str | None, list[str], dict[str, Any] | None]:
    """Merge `chat_template_kwargs` into a single lm-eval `--model_args` value plus optional CLI flags/API patch.

    Returns `(effective_model_args, extra_cli_flags, api_gen_kwargs_patch)`:
    - For `hf` and `vllm` backends (pinned `lm-evaluation-harness` v0.4.13 has no top-level `--chat_template_args`
      CLI flag; `HFLM.__init__` in `lm_eval/models/huggingface.py` and `VLLM.__init__` in
      `lm_eval/models/vllm_causallms.py` accept `chat_template_args` / `enable_thinking` via `--model_args`,
      parsed as JSON by `MergeDictAction` in `lm_eval/_cli/utils.py`): merges `chat_template_args` (and top-level
      `enable_thinking` for `vllm`, working around `vllm_causallms.py`'s overwrite of `self.enable_thinking`) into
      the single `--model_args` JSON object so `pretrained`, `revision`, `dtype`, `parallelize`, etc. are preserved.
    - For OpenAI-compatible chat API backends (`local-chat-completions`, `openai-chat-completions`), leaves
      `base_model_args` intact, adds `--apply_chat_template`, and returns `{"chat_template_kwargs": ...}` (plus
      top-level `"reasoning_effort"` when `top_level_reasoning_effort` is provided for `gpt_oss` Harmony servers;
      issue #1443) to merge into request `gen_kwargs`.
    """
    normalized = canonical_chat_template_kwargs(chat_template_kwargs)
    if not normalized and top_level_reasoning_effort is None:
        return (json.dumps(base_model_args, ensure_ascii=False, sort_keys=True)
                if isinstance(base_model_args, dict) else base_model_args), [], None
    backend = (model_backend or "hf").strip().lower()
    if "chat-completions" in backend or "openai" in backend:
        preserved = (json.dumps(base_model_args, ensure_ascii=False, sort_keys=True)
                     if isinstance(base_model_args, dict) else base_model_args)
        api_patch: dict[str, Any] = {}
        if normalized:
            api_patch["chat_template_kwargs"] = dict(normalized)
        if top_level_reasoning_effort is not None:
            api_patch["reasoning_effort"] = str(top_level_reasoning_effort).strip().lower()
        return preserved, ["--apply_chat_template"], api_patch
    if not normalized:
        return (json.dumps(base_model_args, ensure_ascii=False, sort_keys=True)
                if isinstance(base_model_args, dict) else base_model_args), [], None
    merged = _parse_lm_eval_model_args(base_model_args)
    existing_cta = merged.get("chat_template_args")
    if isinstance(existing_cta, dict):
        merged["chat_template_args"] = {**existing_cta, **normalized}
    else:
        merged["chat_template_args"] = dict(normalized)
    if backend == "vllm" and "enable_thinking" in normalized:
        merged["enable_thinking"] = normalized["enable_thinking"]
        if normalized["enable_thinking"] is True and not merged.get("think_end_token"):
            merged["think_end_token"] = "</think>"
    return json.dumps(merged, ensure_ascii=False, sort_keys=True), ["--apply_chat_template"], None


def merge_evalscope_chat_template_kwargs(
    gen_kwargs: str | None,
    chat_template_kwargs: dict[str, Any] | None,
    *,
    top_level_reasoning_effort: str | None = None,
) -> str | None:
    """Merge `chat_template_kwargs` into evalscope's `--generation-config` JSON as `extra_body.chat_template_kwargs`
    so OpenAI-compatible servers (vLLM / llama.cpp) apply the same template kwargs on every request (issue #620).

    When `top_level_reasoning_effort` is provided (used for `gpt_oss`, whose vLLM Harmony online renderer reads
    top-level `request.reasoning_effort` instead of `chat_template_kwargs`; issue #1443), also sets
    `extra_body.reasoning_effort` and refuses any conflicting pre-existing `reasoning_effort` setting.
    """
    normalized = canonical_chat_template_kwargs(chat_template_kwargs)
    if not normalized and top_level_reasoning_effort is None:
        return gen_kwargs
    from .evaluate.capability import evalscope_generation_config

    cfg = evalscope_generation_config(gen_kwargs) if gen_kwargs else {}
    extra_body = dict(cfg.get("extra_body") or {}) if isinstance(cfg.get("extra_body"), dict) else {}
    if normalized:
        existing_top = cfg.get("chat_template_kwargs")
        existing_extra = extra_body.get("chat_template_kwargs")
        for label, existing in (
            ("chat_template_kwargs", existing_top),
            ("extra_body.chat_template_kwargs", existing_extra),
        ):
            if existing is not None and canonical_chat_template_kwargs(existing) != normalized:
                raise ValueError(
                    f"evalscope generation config already sets {label}={existing!r}, which conflicts with "
                    f"--chat-template-kwargs={normalized!r} (issue #620)"
                )
        extra_body["chat_template_kwargs"] = dict(normalized)
    if top_level_reasoning_effort is not None:
        norm_re = str(top_level_reasoning_effort).strip().lower()
        for label, existing_re in (
            ("reasoning_effort", cfg.get("reasoning_effort")),
            ("extra_body.reasoning_effort", extra_body.get("reasoning_effort")),
        ):
            if existing_re is not None and str(existing_re).strip().lower() != norm_re:
                raise ValueError(
                    f"evalscope generation config already sets {label}={existing_re!r}, which conflicts with "
                    f"--reasoning-effort={norm_re!r} (issue #1443)"
                )
        extra_body["reasoning_effort"] = norm_re
    cfg["extra_body"] = extra_body
    return json.dumps(cfg, ensure_ascii=False, sort_keys=True)
