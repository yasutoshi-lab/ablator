"""OpenAI and Anthropic commercial API provider helpers for reference evaluations (issue #914).

Allows `ablator capability` (lm-eval) and `ablator agentic` (evalscope / harbor) to score pinned commercial API
models as reference baselines under the same harness and generation settings as local base/edited models, while:
- Reading API keys strictly from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) and never writing
  any secret into command arguments, manifests, records, or Hub uploads.
- Rejecting unpinned floating model aliases unless explicitly opted in, and checking returned response model IDs.
- Excluding loglikelihood-only tasks cleanly on chat API backends with recorded reasons instead of crashing or
  comparing mismatched scoring methods.
- Distinguishing API-specific failures (429 rate limits, billing/quota errors, provider outages) from model errors.
- Verifying condition parity between reference readings and local base/edited runs before displaying reference rows
  on model cards (kept strictly separate from base-vs-edited paired statistical tests).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
from typing import Any, Mapping, Sequence

SUPPORTED_PROVIDERS: tuple[str, ...] = ("openai", "anthropic")
DEFAULT_API_MAX_CONCURRENT = 4

# Explicitly out-of-scope commercial hosts named by issue #914.
UNSUPPORTED_PROVIDER_HINTS: dict[str, str] = {
    "azure": "Azure OpenAI uses distinct endpoints, deployment IDs, and auth headers (out of scope for issue #914)",
    "azure-openai": "Azure OpenAI is out of scope for issue #914",
    "vertex": "Vertex AI uses distinct endpoints and auth flows (out of scope for issue #914)",
    "vertex-ai": "Vertex AI is out of scope for issue #914",
    "bedrock": "AWS Bedrock uses distinct endpoints and SigV4 auth (out of scope for issue #914)",
}

PROVIDER_SPECS: dict[str, dict[str, Any]] = {
    "openai": {
        "name": "openai",
        "env_var": "OPENAI_API_KEY",
        "default_base_url": "https://api.openai.com/v1",
        "lm_eval_chat_backend": "openai-chat-completions",
        "lm_eval_completions_backend": "openai-completions",
        "lm_eval_backends": ("openai-chat-completions", "openai-completions"),
        "evalscope_eval_type": "openai_api",
        "evalscope_api_mode": "openai_native",
        "evalscope_compatibility_note": None,
        "harbor_api_format": "openai_chat_completions",
        "harbor_api_mode": "openai_chat_completions",
        "reasoning_model_prefixes": ("o1", "o3", "o4", "gpt-5"),
        "prompt_format": "chat_template",
    },
    "anthropic": {
        "name": "anthropic",
        "env_var": "ANTHROPIC_API_KEY",
        "default_base_url": "https://api.anthropic.com/v1",
        "lm_eval_chat_backend": "anthropic-chat",
        "lm_eval_completions_backend": "anthropic-completions",
        "lm_eval_backends": ("anthropic-chat", "anthropic-chat-completions", "anthropic-completions"),
        "evalscope_eval_type": "openai_api",
        "evalscope_api_mode": "openai_compatible",
        "evalscope_compatibility_note": (
            "evalscope calls Anthropic via its OpenAI-compatible endpoint (https://api.anthropic.com/v1); "
            "Anthropic's compatibility layer ignores unsupported OpenAI parameters such as `seed` and "
            "disallows specifying both `temperature` and `top_p` simultaneously on some models"
        ),
        "harbor_api_format": "anthropic_messages",
        "harbor_api_mode": "anthropic_messages",
        "reasoning_model_prefixes": (),
        "prompt_format": "chat_template",
    },
}

BACKEND_TO_PROVIDER: dict[str, str] = {
    "openai-chat-completions": "openai",
    "openai-completions": "openai",
    "anthropic-chat": "anthropic",
    "anthropic-chat-completions": "anthropic",
    "anthropic-completions": "anthropic",
}

CHAT_API_BACKENDS: frozenset[str] = frozenset({
    "openai-chat-completions",
    "anthropic-chat",
    "anthropic-chat-completions",
})

ALL_PROVIDER_LM_EVAL_BACKENDS: frozenset[str] = frozenset(BACKEND_TO_PROVIDER)

# Known loglikelihood / multiple-choice tasks in lm-eval v0.4.13 that cannot run on chat completion APIs.
LOGLIKELIHOOD_TASKS: frozenset[str] = frozenset({
    "mmlu",
    "gpqa_diamond_zeroshot",
    "gpqa_main_zeroshot",
    "gpqa_extended_zeroshot",
    "hellaswag",
    "winogrande",
    "arc_challenge",
    "arc_easy",
    "piqa",
    "truthfulqa_mc1",
    "truthfulqa_mc2",
    "leaderboard_mmlu_pro",
    "leaderboard_bbh",
    "leaderboard_musr",
    "leaderboard_gpqa",
    "logiqa",
    "logiqa2",
    "boolq",
    "openbookqa",
    "copa",
    "sciq",
    "lambada_openai",
    "lambada_standard",
    "wikitext",
    "jcommonsenseqa",
    "xwinograd",
    "xwinograd_ja",
    "global_mmlu",
    "anli",
    "rte",
    "cb",
    "wic",
    "wsc",
    "mnli",
    "qnli",
    "sst2",
})

_LOGLIKELIHOOD_PREFIXES: tuple[str, ...] = (
    "mmlu_",
    "global_mmlu_",
    "leaderboard_mmlu_pro_",
    "leaderboard_bbh_",
    "leaderboard_musr_",
    "leaderboard_gpqa_",
    "xwinograd_",
    "gpqa_",
)

# Pinned snapshot suffix patterns:
# - YYYY-MM-DD (e.g. gpt-4o-2024-11-20, o3-mini-2025-01-31)
# - YYYYMMDD (e.g. claude-sonnet-4-20250514, claude-3-7-sonnet-20250219)
# - MMDD legacy OpenAI snapshots (e.g. gpt-4-0613, gpt-3.5-turbo-0125)
_PINNED_MODEL_RE = re.compile(r"(?:-\d{4}-\d{2}-\d{2}|-\d{8}|-(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))$")
_FLOATING_ALIAS_RE = re.compile(r"(?:-latest|-preview)$", re.IGNORECASE)

# Secret-token pattern complementing hub_card.SECRET_TOKEN (catches sk-ant-... and sk-proj-... too).
_SECRET_VALUE_RE = re.compile(
    r"(?:sk-ant-[A-Za-z0-9_-]{12,}|sk-proj-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{16,}|"
    r"hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
)
_HTTP_URL_CREDENTIALS_RE = re.compile(r"(\bhttps?://)[^\s/@\"'<>]+@", re.IGNORECASE)
_ACRONYM_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_URL_QUERY_SECRET_TOKENS: frozenset[str] = frozenset({
    "key",
    "apikey",
    "accesskey",
    "privatekey",
    "secretkey",
    "token",
    "apitoken",
    "authtoken",
    "accesstoken",
    "bearertoken",
    "refreshtoken",
    "sessiontoken",
    "idtoken",
    "sastoken",
    "secret",
    "apisecret",
    "clientsecret",
    "appsecret",
    "pass",
    "passcode",
    "passphrase",
    "passwd",
    "password",
    "pwd",
    "auth",
    "authorization",
    "bearer",
    "sig",
    "signature",
    "credential",
    "credentials",
    "jwt",
    "session",
    "sessionid",
    "cookie",
})
_URL_QUERY_PAIR_RE = re.compile(r"([?&])([^=&\s#\"'<>]+)=([^&\s#\"'<>]+)")
_URL_FRAGMENT_RE = re.compile(r"(\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>`#]+)#([^\s\"'<>`]*)")
_REDACTED_PLACEHOLDER_RE = re.compile(r"\[REDACTED(?:_[A-Z0-9_]+)?\]")
_BEARER_TOKEN_RE = re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/-]{8,}=*", re.IGNORECASE)
_FULL_URL_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://\S+$")
_EMBEDDED_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>`]+")
_MALFORMED_JSON_CONTAINER_START_RE = re.compile(r"^(?:\{|\[\s*[\[{])")
_MALFORMED_JSON_KEY_RE = re.compile(
    r"""(?:["']([A-Za-z0-9_.-]+)["']|(?:(?<=[{,])\s*)([A-Za-z0-9_.-]+))\s*:"""
)
_MALFORMED_JSON_KV_RE = re.compile(
    r"""(?:["']([A-Za-z0-9_.-]+)["']|(?:(?<=[{,])\s*)([A-Za-z0-9_.-]+))\s*:\s*"""
    r"""(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|["']([^"'\\,\}\]\r\n]+)$|([^\s"'\{\}\[\],]+))"""
)
_MALFORMED_JSON_HEADERS_BLOCK_RE = re.compile(
    r"""(?:["']([A-Za-z0-9_.-]+)["']|(?:(?<=[{,])\s*)([A-Za-z0-9_.-]+))\s*:\s*\{([^{}]*)"""
)
_MALFORMED_JSON_QUOTED_STR_RE = re.compile(
    r"""(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|["']([^"'\\,\}\]\r\n]+)$)"""
)
_MALFORMED_JSON_LITERAL_VALUES: frozenset[str] = frozenset({"null", "true", "false", "none"})
_HEADERS_KEY_RE = re.compile(r"(?:^|[_-])headers?$", re.IGNORECASE)
_USERNAME_KEY_RE = re.compile(
    r"^(?:(?:api|access|auth|client|db|proxy|basic|http|https|judge|service)[_-]?)?"
    r"(?:user(?:[_-]?name)?|login|account)$",
    re.IGNORECASE,
)
_JUDGE_SECRET_KEY_RE = re.compile(
    r"(?:^key$|api[_-]?key|apikey|secret|passw(?:or)?d|pass(?:phrase|code)|"
    r"(?:^|[_-])pass[_-](?:word|phrase|code)|"
    r"(?:^|[_-])pwd(?:$|[_-])|(?:^|[_-])pass$|"
    r"^(?:auth|api|db|user|proxy|judge|client|basic|http|https|smtp|redis|mongo|pg|sql)(?:pwd|pass)$|"
    r"credential|access[_-]?key|private[_-]?key|"
    r"authorization|cookie|bearer|(?:^|[_-])auth(?:$|[_-]))|"
    r"(?:(?:^|[_-])token$|^(?:auth|access|api|bearer|refresh|session|id|hf|github|judge)token$)",
    re.IGNORECASE,
)
_SAFE_TOKEN_KEY_RE = re.compile(
    r"^(?:(?:pad|eos|bos|unk|sep|cls|mask)[_-]token|token[_-]?type)$",
    re.IGNORECASE,
)

# API infrastructure failure classifiers (distinct from model task errors).
_API_FAILURE_PATTERNS: dict[str, re.Pattern[str]] = {
    "rate_limit": re.compile(
        r"\b429\b|rate[_\s-]?limit|too many requests|RateLimitError|requests per min",
        re.IGNORECASE,
    ),
    "billing_error": re.compile(
        r"\b402\b|insufficient[_\s-]?quota|credit balance|billing[_\s-]?(?:hard[_\s-]?limit|error|inactive)|"
        r"exceeded your current quota|payment required",
        re.IGNORECASE,
    ),
    "provider_outage": re.compile(
        r"\b(?:500|502|503|504|529)\b|overloaded[_\s-]?error|InternalServerError|"
        r"ServiceUnavailableError|bad gateway|service unavailable|api is currently overloaded",
        re.IGNORECASE,
    ),
    "auth_error": re.compile(
        r"\b(?:401|403)\b|invalid[_\s-]?api[_\s-]?key|AuthenticationError|incorrect api key|"
        r"permission[_\s-]?denied",
        re.IGNORECASE,
    ),
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_provider(provider: str | None, *, backend: str | None = None) -> dict[str, Any] | None:
    """Resolve provider spec from `--provider` and/or an lm-eval API `--backend`, rejecting mismatches."""
    prov_norm = str(provider).strip().lower() if provider is not None and str(provider).strip() else None
    backend_norm = str(backend).strip().lower() if backend is not None and str(backend).strip() else None

    if prov_norm is not None:
        if prov_norm in UNSUPPORTED_PROVIDER_HINTS:
            raise ValueError(UNSUPPORTED_PROVIDER_HINTS[prov_norm])
        if prov_norm not in PROVIDER_SPECS:
            raise ValueError(
                f"unsupported --provider {provider!r}; supported providers: {', '.join(SUPPORTED_PROVIDERS)} "
                "(issue #914)"
            )

    inferred = BACKEND_TO_PROVIDER.get(backend_norm) if backend_norm else None
    if prov_norm is None and inferred is None:
        return None
    if prov_norm is not None and inferred is not None and prov_norm != inferred:
        raise ValueError(
            f"--provider {prov_norm!r} conflicts with --backend {backend_norm!r} (belongs to {inferred!r}) "
            "(issue #914)"
        )
    chosen = prov_norm or inferred
    assert chosen is not None
    spec = dict(PROVIDER_SPECS[chosen])
    if backend_norm and backend_norm in spec["lm_eval_backends"]:
        spec["selected_lm_eval_backend"] = backend_norm
    else:
        spec["selected_lm_eval_backend"] = spec["lm_eval_chat_backend"]
    return spec


def is_pinned_model_id(model_id: str) -> bool:
    """True when `model_id` carries an explicit dated snapshot suffix rather than a floating alias."""
    text = str(model_id or "").strip()
    if not text or _FLOATING_ALIAS_RE.search(text):
        return False
    return bool(_PINNED_MODEL_RE.search(text))


def validate_pinned_model_id(model_id: str, *, allow_unpinned: bool = False) -> dict[str, Any]:
    """Validate that a commercial API model ID names a pinned snapshot (unless `allow_unpinned=True`)."""
    text = str(model_id or "").strip()
    if not text:
        raise ValueError("API model ID must be non-empty (issue #914)")
    pinned = is_pinned_model_id(text)
    if not pinned and not allow_unpinned:
        raise ValueError(
            f"API model ID {text!r} does not name a dated snapshot version (e.g. gpt-4o-2024-11-20 or "
            "claude-sonnet-4-20250514); use a pinned snapshot ID or pass --allow-unpinned-model (issue #914)"
        )
    return {
        "requested_model": text,
        "pinned": pinned,
        "read_as": (
            "pinned snapshot model ID"
            if pinned
            else "unpinned model alias explicitly allowed via --allow-unpinned-model (not reproducible over time)"
        ),
    }


def require_provider_api_key(
    provider: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Verify the provider's API key env var is set; return `(env_var_name, read_as)` without returning the secret."""
    spec = resolve_provider(provider)
    if spec is None:
        raise ValueError(f"unknown provider {provider!r} (issue #914)")
    env_var = spec["env_var"]
    env = os.environ if environ is None else environ
    value = (env.get(env_var) or "").strip()
    if not value:
        raise RuntimeError(
            f"API provider {spec['name']!r} requires environment variable {env_var} to be set and non-empty "
            "(the key is read from the environment only and never written to records; issue #914)"
        )
    return env_var, f"read from environment variable {env_var} (value never recorded)"


EVALSCOPE_JUDGE_FLAGS = frozenset({
    "--judge",
    "--judge-model-args",
    "--judge-strategy",
    "--judge-worker-num",
})


def evalscope_uses_judge(judge: Any, extra_args: Sequence[str] | None = None) -> bool:
    """Return True when an evalscope invocation configures an LLM judge via `--judge` or raw `--harness-args`."""
    if judge:
        return True
    for arg in extra_args or ():
        flag = str(arg).split("=", 1)[0]
        if flag in EVALSCOPE_JUDGE_FLAGS:
            return True
    return False


def build_provider_subprocess_env(
    provider: str,
    *,
    harness: str,
    environ: Mapping[str, str] | None = None,
    has_judge: bool = False,
) -> tuple[dict[str, str], str]:
    """Build subprocess environment for `harness` targeting `provider`, never exposing secrets in CLI argv/records.

    For `evalscope` targeting Anthropic via Anthropic's OpenAI-compatible endpoint, maps `ANTHROPIC_API_KEY` into
    `OPENAI_API_KEY` inside the child process environment only (without mutating the parent environment or records).
    Because `evalscope` also reads `OPENAI_API_KEY` for its LLM judge client, Anthropic + `evalscope` with a judge
    cannot isolate `ANTHROPIC_API_KEY` from the judge's credentials and is refused (issue #914).
    """
    env_var, read_as = require_provider_api_key(provider, environ=environ)
    child_env = dict(os.environ if environ is None else environ)
    if provider == "anthropic" and harness == "evalscope":
        if has_judge:
            raise RuntimeError(
                "evalscope reads OPENAI_API_KEY for both the evaluated OpenAI-compatible endpoint and its LLM judge, "
                "so running --provider anthropic with an evalscope judge cannot isolate ANTHROPIC_API_KEY from judge "
                "credentials; run judge-free evalscope benchmarks or a harness that separates model and judge "
                "credentials (issue #914)"
            )
        # evalscope's openai_api runner reads OPENAI_API_KEY; supply Anthropic's key solely in the child env.
        child_env["OPENAI_API_KEY"] = child_env[env_var]
        read_as = (
            f"read from {env_var} and forwarded to evalscope's OpenAI-compatible client via child process "
            "environment only (value never recorded)"
        )
    return child_env, read_as


def _iter_strings(obj: Any, path: str = "$") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(obj, str):
        found.append((path, obj))
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            found.extend(_iter_strings(k, f"{path}.<key>"))
            found.extend(_iter_strings(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple, set)):
        for i, item in enumerate(obj):
            found.extend(_iter_strings(item, f"{path}[{i}]"))
    return found


def _split_camel_case(text: str) -> str:
    """Insert underscores at camelCase and acronym boundaries for key-name classification."""
    return _CAMEL_BOUNDARY_RE.sub(r"\1_\2", _ACRONYM_BOUNDARY_RE.sub(r"\1_\2", text))


def _is_headers_key(key: str) -> bool:
    """Return True when a config key name represents HTTP headers."""
    raw = str(key or "").strip()
    if not raw:
        return False
    return bool(_HEADERS_KEY_RE.search(raw) or _HEADERS_KEY_RE.search(_split_camel_case(raw)))


def _is_username_key(key: str) -> bool:
    """Return True when a config key name represents a credential username/login/account field."""
    raw = str(key or "").strip()
    if not raw:
        return False
    return bool(_USERNAME_KEY_RE.match(raw) or _USERNAME_KEY_RE.match(_split_camel_case(raw)))


def _is_judge_secret_key(key: str) -> bool:
    """Return True when a judge/harness config key name indicates a credential or secret value."""
    raw = str(key or "").strip()
    if not raw:
        return False
    split_camel = _split_camel_case(raw)
    if _SAFE_TOKEN_KEY_RE.match(raw) or _SAFE_TOKEN_KEY_RE.match(split_camel):
        return False
    return bool(_JUDGE_SECRET_KEY_RE.search(raw) or _JUDGE_SECRET_KEY_RE.search(split_camel))


def _is_secret_url_query_key(key: str) -> bool:
    """Return True when a URL query parameter name indicates a credential or secret value."""
    from urllib.parse import unquote_plus

    raw = unquote_plus(str(key or "")).strip()
    if not raw:
        return False
    split_camel = _split_camel_case(raw).lower()
    if _SAFE_TOKEN_KEY_RE.match(raw) or _SAFE_TOKEN_KEY_RE.match(split_camel):
        return False
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", split_camel) if tok]
    return any(tok in _URL_QUERY_SECRET_TOKENS for tok in tokens)


_SHORT_SECRET_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in",
    "is", "it", "me", "my", "no", "of", "ok", "on", "or", "so", "to", "up",
    "us", "we",
    "the", "and", "for", "not", "are", "was", "has", "had", "can", "may",
    "but", "all", "any", "use", "get", "set", "out", "off", "via", "per",
    "from", "with", "that", "this", "must", "will", "have", "been", "were",
    "does", "only", "into", "over", "when", "none", "null", "true", "false",
    "error", "failed", "invalid", "missing", "empty", "found", "valid",
    "denied", "rejected", "expired", "unknown",
})
_CONTEXT_ONLY_SHORT_SECRETS: frozenset[str] = _SHORT_SECRET_STOPWORDS | frozenset({
    "http", "https", "json", "yaml", "pass", "base", "run", "test", "key",
    "token", "secret", "auth", "user", "admin", "root", "guest", "pwd",
    "status", "model", "com", "org", "net", "tmp", "var", "src", "end",
    "one", "two", "new", "now", "yes", "docker", "harbor", "local",
})
_SHORT_SECRET_KEY_SRC = (
    r"(?:(?:api|access|private|secret|auth|client|user|db|proxy|basic|http|https|judge|service)[_-]?)?"
    r"(?:api[_-]?key|apikey|passw(?:or)?d|pwd|pass(?:phrase|code)?|"
    r"token|secret|key|auth(?:orization|entication)?|bearer|"
    r"credentials?|userinfo|user(?:[_-]?name)?|login|account|cookie|sig(?:nature)?)"
    r"|unauthori[sz]ed"
    r"|auth(?:orization|entication)?\s+(?:failed|error|denied|rejected)"
)
_PATH_INDEX_RE = re.compile(r"\[[^\]]*\]")


def _collect_secrets_by_tier(
    environ: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
) -> tuple[list[str], list[str], list[str]]:
    """Partition active secrets into `(long >=8, standalone 3..7, contextual)`, sorted longest-first (#914, #1504)."""
    env = os.environ if environ is None else environ
    long_secrets: list[str] = []
    medium_secrets: list[str] = []
    contextual_secrets: list[str] = []
    for key_name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ABULATOR_GENERATION_SERVER_KEY"):
        val = (env.get(key_name) or "").strip()
        if len(val) >= 8 and not _REDACTED_PLACEHOLDER_RE.fullmatch(val):
            long_secrets.append(val)
    for item in extra_secrets:
        s = str(item or "").strip()
        if not s or _REDACTED_PLACEHOLDER_RE.fullmatch(s):
            continue
        if len(s) >= 8:
            long_secrets.append(s)
        elif len(s) >= 3 and not s.isdigit() and s.lower() not in _CONTEXT_ONLY_SHORT_SECRETS:
            medium_secrets.append(s)
        else:
            contextual_secrets.append(s)
    return (
        sorted(set(long_secrets), key=len, reverse=True),
        sorted(set(medium_secrets), key=len, reverse=True),
        sorted(set(contextual_secrets), key=len, reverse=True),
    )


def _short_token_re(secret: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(secret)}(?![A-Za-z0-9_])")


def _short_secret_context_patterns(secret: str) -> list[re.Pattern[str]]:
    escaped = re.escape(secret)
    tail = r"(?=$|[\s'\",;)\]}&!?]|\.(?:$|\s))"
    key_prefix = rf"(?<![A-Za-z0-9])(?:{_SHORT_SECRET_KEY_SRC})"
    patterns = [
        re.compile(rf"(?i)({key_prefix}['\"]?\s*[:=]\s*['\"(]?){escaped}{tail}"),
        re.compile(rf"(?i)(\bAuthorization['\"]?\s*[:=]\s*['\"]?(?:Bearer|Basic)\s+){escaped}{tail}"),
        re.compile(rf"(?i)((?:\bBearer|--(?:{_SHORT_SECRET_KEY_SRC}))\s+['\"]?){escaped}{tail}"),
        re.compile(rf"(?i)({key_prefix}\s+['\"(]){escaped}(?=['\")])"),
    ]
    if secret.lower() not in _SHORT_SECRET_STOPWORDS:
        patterns.append(re.compile(rf"(?i)({key_prefix}\s+){escaped}{tail}"))
    return patterns


def _is_secret_field_path(loc: str) -> bool:
    """Return True when a JSON-path location from `_iter_strings` addresses a secret, header, or username value."""
    parts = [_PATH_INDEX_RE.sub("", part) for part in str(loc or "").split(".") if part]
    if not parts or parts[-1] in ("$", "<key>"):
        return False
    leaf = parts[-1]
    if _is_judge_secret_key(leaf) or _is_headers_key(leaf) or _is_username_key(leaf):
        return True
    if len(parts) >= 2 and _is_headers_key(parts[-2]):
        return True
    return False


def _secret_field_contains_short_secret(text: str, secret: str) -> bool:
    """Return True when a secret/headers field value contains a contextual short secret."""
    stripped = text.strip()
    if not stripped or _REDACTED_PLACEHOLDER_RE.fullmatch(stripped):
        return False
    if stripped == secret:
        return True
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            token_re = _short_token_re(secret)
            for val in parsed.values():
                if isinstance(val, str):
                    vs = val.strip()
                    if vs and not _REDACTED_PLACEHOLDER_RE.fullmatch(vs) and (vs == secret or token_re.search(vs)):
                        return True
            return False
    return False


def _strip_url_fragment(match: re.Match[str]) -> str:
    """Drop `#fragment` from a URL in free-form text while preserving trailing sentence/wrapper punctuation."""
    frag = match.group(2)
    stripped = frag.rstrip(".,;:)]}")
    trailing = frag[len(stripped):]
    return f"{match.group(1)}{trailing}"


def sanitize_secret_text(
    text: str,
    *,
    environ: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
) -> str:
    """Redact any provider API key, URL credential, or token-like secret from free-form error/log text (#914, #1504)."""
    out = str(text or "")
    long_secrets, medium_secrets, contextual_secrets = _collect_secrets_by_tier(
        environ=environ, extra_secrets=extra_secrets,
    )
    out = _URL_FRAGMENT_RE.sub(_strip_url_fragment, out)
    for secret in long_secrets:
        out = out.replace(secret, "[REDACTED_API_KEY]")
    out = _HTTP_URL_CREDENTIALS_RE.sub(r"\1", out)
    out = _URL_QUERY_PAIR_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}=[REDACTED]" if _is_secret_url_query_key(m.group(2)) else m.group(0),
        out,
    )
    out = _BEARER_TOKEN_RE.sub(r"\1[REDACTED_API_KEY]", out)
    out = _SECRET_VALUE_RE.sub("[REDACTED_API_KEY]", out)
    for secret in medium_secrets:
        out = _short_token_re(secret).sub("[REDACTED]", out)
    for secret in contextual_secrets:
        for pat in _short_secret_context_patterns(secret):
            out = pat.sub(r"\g<1>[REDACTED]", out)
    return out


def assert_no_secrets_in_record(
    payload: Any,
    *,
    environ: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
) -> None:
    """Fail fast if any provider API key, URL credential, or token-like secret appears anywhere inside a record."""
    from urllib.parse import unquote, unquote_plus

    long_secrets, medium_secrets, contextual_secrets = _collect_secrets_by_tier(
        environ=environ, extra_secrets=extra_secrets,
    )
    medium_patterns = [_short_token_re(secret) for secret in medium_secrets]
    contextual_patterns = [(secret, _short_secret_context_patterns(secret)) for secret in contextual_secrets]

    for loc, text in _iter_strings(payload):
        for secret in long_secrets:
            if secret in text:
                raise RuntimeError(
                    f"REFUSED to write record: API key leaked into field {loc} (issue #914)"
                )
        for pat in medium_patterns:
            if pat.search(text):
                raise RuntimeError(
                    f"REFUSED to write record: API key leaked into field {loc} (issue #914)"
                )
        if contextual_patterns:
            secret_field = _is_secret_field_path(loc)
            for secret, patterns in contextual_patterns:
                if (secret_field and _secret_field_contains_short_secret(text, secret)) or any(
                    pat.search(text) for pat in patterns
                ):
                    raise RuntimeError(
                        f"REFUSED to write record: API key leaked into field {loc} (issue #914)"
                    )
        if _SECRET_VALUE_RE.search(text):
            raise RuntimeError(
                f"REFUSED to write record: secret token pattern detected in field {loc} (issue #914)"
            )
        if _HTTP_URL_CREDENTIALS_RE.search(text):
            raise RuntimeError(
                f"REFUSED to write record: URL credentials detected in field {loc} (issue #1504)"
            )
        for match in _URL_QUERY_PAIR_RE.finditer(text):
            if _is_secret_url_query_key(match.group(2)):
                val = match.group(3).rstrip(".,;:)}")
                if val and not _REDACTED_PLACEHOLDER_RE.fullmatch(val):
                    raise RuntimeError(
                        f"REFUSED to write record: URL query credentials detected in field {loc} (issue #1504)"
                    )
        for match in _URL_FRAGMENT_RE.finditer(text):
            frag = match.group(2).rstrip(".,;:)]}")
            if not frag:
                continue
            if contextual_secrets and (
                frag in contextual_secrets
                or any(unquote(frag) == s or unquote_plus(frag) == s for s in contextual_secrets)
            ):
                raise RuntimeError(
                    f"REFUSED to write record: URL fragment credentials detected in field {loc} (issue #1504)"
                )
            frag_pairs_src = frag.split("?", 1)[-1]
            for raw_pair in re.split(r"[&;]", frag_pairs_src):
                if "=" not in raw_pair:
                    continue
                raw_k, raw_v = raw_pair.split("=", 1)
                val = raw_v.strip()
                norm_k = unquote_plus(raw_k).strip().lower()
                if (
                    val
                    and norm_k not in ("token_type", "expires_in", "scope")
                    and _is_secret_url_query_key(raw_k)
                    and not _REDACTED_PLACEHOLDER_RE.fullmatch(val)
                ):
                    raise RuntimeError(
                        f"REFUSED to write record: URL fragment credentials detected in field {loc} (issue #1504)"
                    )


def sanitize_url_without_credentials(url: str) -> str:
    """Strip any embedded credentials/query/fragment from a URL before recording."""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(str(url or "").strip())
    if not parts.scheme:
        return str(url or "").strip()
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def sanitize_url_preserving_non_secret_query(url: str) -> str:
    """Strip userinfo, fragment, and secret query params from a URL while preserving non-secret query params (#1504)."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

    raw = str(url or "").strip()
    parts = urlsplit(raw)
    if not parts.scheme:
        return raw
    clean_netloc = parts.netloc.rsplit("@", 1)[-1]
    if not parts.query:
        return urlunsplit((parts.scheme, clean_netloc, parts.path, "", ""))
    kept = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_secret_url_query_key(k) and not _SECRET_VALUE_RE.search(v)
    ]
    clean_query = urlencode(sorted(kept), doseq=False) if kept else ""
    return urlunsplit((parts.scheme, clean_netloc, parts.path, clean_query, ""))


def extract_url_credentials(url: str | None) -> list[str]:
    """Extract secret substrings (userinfo, username, password, credential query values, fragments) from a URL (#1504)."""
    from urllib.parse import parse_qsl, unquote, unquote_plus, urlsplit

    raw = str(url or "").strip()
    if not raw or "://" not in raw:
        return []
    parts = urlsplit(raw)
    found: list[str] = []

    def _add(candidate: str) -> None:
        stripped = candidate.strip()
        if stripped and not _REDACTED_PLACEHOLDER_RE.fullmatch(stripped):
            found.append(candidate)
            if stripped.lower().startswith("bearer "):
                tok = stripped[7:].strip()
                if tok and not _REDACTED_PLACEHOLDER_RE.fullmatch(tok):
                    found.append(tok)

    if "@" in parts.netloc:
        userinfo = parts.netloc.rsplit("@", 1)[0]
        for candidate in (userinfo, unquote(userinfo)):
            _add(candidate)
        if parts.username:
            for candidate in (parts.username, unquote(parts.username)):
                _add(candidate)
        if parts.password:
            for candidate in (parts.password, unquote(parts.password)):
                _add(candidate)
    if parts.query:
        for raw_pair in parts.query.split("&"):
            if not raw_pair or "=" not in raw_pair:
                continue
            raw_k, raw_v = raw_pair.split("=", 1)
            if not raw_v or not _is_secret_url_query_key(raw_k):
                continue
            for candidate in (raw_v, unquote(raw_v), unquote_plus(raw_v)):
                _add(candidate)
        for qk, qv in parse_qsl(parts.query, keep_blank_values=False):
            if _is_secret_url_query_key(qk):
                _add(qv)
    if parts.fragment:
        for candidate in (parts.fragment, unquote(parts.fragment), unquote_plus(parts.fragment)):
            _add(candidate)
        frag_pairs_src = parts.fragment.split("?", 1)[-1]
        for raw_pair in re.split(r"[&;]", frag_pairs_src):
            if not raw_pair or "=" not in raw_pair:
                continue
            raw_k, raw_v = raw_pair.split("=", 1)
            if not raw_k.strip() or not raw_v or not raw_v.strip("="):
                continue
            norm_k = unquote_plus(raw_k).strip().lower()
            if norm_k in ("token_type", "expires_in", "scope") and not _SECRET_VALUE_RE.search(raw_v):
                continue
            for candidate in (raw_v, unquote(raw_v), unquote_plus(raw_v)):
                _add(candidate)
    return list(dict.fromkeys(found))


def _malformed_json_has_secret_key(text: str, *, ignore_pass: bool = False) -> bool:
    """Return True when malformed JSON-like text contains a secret, header, or username key (#1504)."""
    stripped = str(text or "").strip()
    if not _MALFORMED_JSON_CONTAINER_START_RE.match(stripped):
        return False
    for match in _MALFORMED_JSON_KEY_RE.finditer(stripped):
        key = match.group(1) or match.group(2) or ""
        if ignore_pass and key.strip().lower() == "pass":
            continue
        if _is_judge_secret_key(key) or _is_headers_key(key) or _is_username_key(key):
            return True
    return False


def extract_secret_values_from_judge(judge: Any) -> list[str]:
    """Extract raw secret values from a judge/config dict or list so leak checks catch non-prefixed secrets too."""
    found: list[str] = []

    def _decode_malformed_match_val(match: re.Match[str]) -> str | None:
        dq, sq, trunc, bare = match.group(3), match.group(4), match.group(5), match.group(6)
        if dq is not None:
            try:
                decoded = json.loads(f'"{dq}"')
                return decoded if isinstance(decoded, str) else dq
            except json.JSONDecodeError:
                return dq
        if sq is not None:
            return sq
        if trunc is not None:
            return trunc
        if bare is not None:
            if bare.lower() in _MALFORMED_JSON_LITERAL_VALUES:
                return None
            return bare
        return None

    def _collect_malformed_json(text: str, *, all_values_secret: bool, depth: int) -> None:
        for url_match in _EMBEDDED_URL_RE.finditer(text):
            raw_url = url_match.group(0).rstrip(",}])")
            found.extend(extract_url_credentials(raw_url))
        if not all_values_secret:
            for hdr_match in _MALFORMED_JSON_HEADERS_BLOCK_RE.finditer(text):
                hdr_key = hdr_match.group(1) or hdr_match.group(2) or ""
                if _is_headers_key(hdr_key):
                    _collect_malformed_json(
                        "{" + hdr_match.group(3),
                        all_values_secret=True,
                        depth=depth,
                    )
        kv_matched = False
        for kv_match in _MALFORMED_JSON_KV_RE.finditer(text):
            kv_matched = True
            key = kv_match.group(1) or kv_match.group(2) or ""
            val = _decode_malformed_match_val(kv_match)
            if val is None:
                continue
            if all_values_secret or _is_headers_key(key) or _is_judge_secret_key(key) or _is_username_key(key):
                _collect_secret_val(val, _depth=depth + 1)
        if all_values_secret and not kv_matched and text.lstrip().startswith("["):
            for str_match in _MALFORMED_JSON_QUOTED_STR_RE.finditer(text):
                dq, sq, trunc = str_match.group(1), str_match.group(2), str_match.group(3)
                if dq is not None:
                    try:
                        decoded = json.loads(f'"{dq}"')
                        val: str | None = decoded if isinstance(decoded, str) else dq
                    except json.JSONDecodeError:
                        val = dq
                else:
                    val = sq if sq is not None else trunc
                if val is not None:
                    _collect_secret_val(val, _depth=depth + 1)

    def _collect_secret_val(val: Any, *, _depth: int = 0) -> None:
        if isinstance(val, str):
            s = val.strip()
            if not s or _REDACTED_PLACEHOLDER_RE.fullmatch(s):
                return
            if s.startswith(("{", "[")):
                try:
                    parsed = json.loads(s)
                except (json.JSONDecodeError, RecursionError):
                    parsed = None
                if isinstance(parsed, (Mapping, list)):
                    try:
                        _collect_secret_val(parsed, _depth=_depth + 1)
                        return
                    except RecursionError:
                        pass
                if _depth < 3:
                    _collect_malformed_json(s, all_values_secret=True, depth=_depth)
            found.append(s)
            if s.lower().startswith("bearer "):
                tok = s[7:].strip()
                if tok and not _REDACTED_PLACEHOLDER_RE.fullmatch(tok):
                    found.append(tok)
            if "://" in s:
                found.extend(extract_url_credentials(s))
        elif isinstance(val, Mapping):
            for v in val.values():
                _collect_secret_val(v, _depth=_depth)
        elif isinstance(val, (list, tuple)):
            for item in val:
                _collect_secret_val(item, _depth=_depth)

    def _walk(obj: Any) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                key_str = str(k)
                if _is_headers_key(key_str) or _is_judge_secret_key(key_str) or _is_username_key(key_str):
                    _collect_secret_val(v)
                else:
                    _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)
        elif isinstance(obj, str):
            stripped = obj.strip()
            if not stripped or _REDACTED_PLACEHOLDER_RE.fullmatch(stripped):
                return
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(stripped)
                except (json.JSONDecodeError, RecursionError):
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    try:
                        _walk(parsed)
                        return
                    except RecursionError:
                        pass
                _collect_malformed_json(stripped, all_values_secret=False, depth=0)
            found.extend(extract_url_credentials(obj))

    try:
        _walk(judge)
    except RecursionError:
        pass
    return list(dict.fromkeys(found))


def sanitize_judge_record(
    judge: Any,
    *,
    environ: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
    preserve_non_secret_query: bool = False,
) -> Any:
    """Return a copy of a judge/config structure with all credentials, secret fields, headers, and URL secrets masked."""
    if judge is None:
        return None
    if isinstance(judge, Mapping):
        out: dict[Any, Any] = {}
        for k, v in judge.items():
            key_str = str(k)
            out_key: Any = sanitize_secret_text(k, environ=environ, extra_secrets=extra_secrets) if isinstance(k, str) else k
            if _is_headers_key(key_str):
                if isinstance(v, Mapping):
                    out[out_key] = {
                        (
                            sanitize_secret_text(hk, environ=environ, extra_secrets=extra_secrets)
                            if isinstance(hk, str)
                            else hk
                        ): ("[REDACTED]" if hv not in (None, "") else hv)
                        for hk, hv in v.items()
                    }
                elif isinstance(v, str) and v.strip().startswith("{"):
                    try:
                        parsed_hdr = json.loads(v.strip())
                    except (json.JSONDecodeError, RecursionError):
                        parsed_hdr = None
                    if isinstance(parsed_hdr, Mapping):
                        out[out_key] = json.dumps(
                            {
                                (
                                    sanitize_secret_text(hk, environ=environ, extra_secrets=extra_secrets)
                                    if isinstance(hk, str)
                                    else hk
                                ): ("[REDACTED]" if hv not in (None, "") else hv)
                                for hk, hv in parsed_hdr.items()
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    else:
                        out[out_key] = "[REDACTED]"
                elif v not in (None, "", False):
                    out[out_key] = "[REDACTED]"
                else:
                    out[out_key] = v
            elif _is_judge_secret_key(key_str) or _is_username_key(key_str):
                if v is None or isinstance(v, bool) or v == "":
                    out[out_key] = v
                else:
                    out[out_key] = "[REDACTED]"
            else:
                out[out_key] = sanitize_judge_record(
                    v,
                    environ=environ,
                    extra_secrets=extra_secrets,
                    preserve_non_secret_query=preserve_non_secret_query,
                )
        return out
    if isinstance(judge, (list, tuple)):
        return [
            sanitize_judge_record(
                item,
                environ=environ,
                extra_secrets=extra_secrets,
                preserve_non_secret_query=preserve_non_secret_query,
            )
            for item in judge
        ]
    if isinstance(judge, str):
        stripped = judge.strip()
        if _REDACTED_PLACEHOLDER_RE.fullmatch(stripped):
            return judge
        if _FULL_URL_RE.match(stripped):
            cleaned_url = (
                sanitize_url_preserving_non_secret_query(stripped)
                if preserve_non_secret_query
                else sanitize_url_without_credentials(stripped)
            )
            return sanitize_secret_text(cleaned_url, environ=environ, extra_secrets=extra_secrets)
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
                if not isinstance(parsed, (dict, list)):
                    return "[REDACTED]"
                scrubbed_parsed = sanitize_judge_record(
                    parsed,
                    environ=environ,
                    extra_secrets=extra_secrets,
                    preserve_non_secret_query=preserve_non_secret_query,
                )
                if scrubbed_parsed != parsed:
                    return json.dumps(scrubbed_parsed, ensure_ascii=False, sort_keys=True)
            except (json.JSONDecodeError, RecursionError):
                return "[REDACTED]"
        return sanitize_secret_text(judge, environ=environ, extra_secrets=extra_secrets)
    return judge


def is_loglikelihood_task(task: str) -> bool:
    """True when `task` is scored by loglikelihood/multiple-choice (unsupported by chat completion APIs)."""
    name = str(task or "").strip().lower()
    if not name:
        return False
    # Generative / CoT variants (e.g. mmlu_pro, mmlu_cot_*, gpqa_*_cot*) run via generate_until, not loglikelihood.
    if (
        name == "mmlu_pro"
        or name.startswith("mmlu_pro_")
        or "_cot" in name
        or "_generative" in name
    ):
        return False
    if name in LOGLIKELIHOOD_TASKS:
        return True
    if any(name.startswith(prefix) for prefix in _LOGLIKELIHOOD_PREFIXES):
        return True
    if name.endswith("_mc") or name.endswith("_mc1") or name.endswith("_mc2"):
        return True
    return False


def partition_api_tasks(
    tasks: Sequence[str],
    backend: str,
    *,
    model_id: str | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    """Split `tasks` into `(runnable_tasks, excluded_tasks)` for an lm-eval commercial API backend (issue #914).

    Chat completion APIs (`openai-chat-completions`, `anthropic-chat`, `anthropic-chat-completions`) cannot compute
    prompt loglikelihoods, so multiple-choice/loglikelihood tasks are excluded with an explicit reason rather than
    crashing mid-run or silently switching to a different scoring method.
    """
    backend_norm = str(backend or "").strip().lower()
    chat_backend = backend_norm in CHAT_API_BACKENDS
    completions_no_ll = (
        backend_norm == "openai-completions"
        and str(model_id or "").strip().lower() not in ("babbage-002", "davinci-002")
    ) or backend_norm == "anthropic-completions"

    runnable: list[str] = []
    excluded: list[dict[str, str]] = []
    for raw in tasks:
        task = str(raw).strip()
        if not task:
            continue
        if (chat_backend or completions_no_ll) and is_loglikelihood_task(task):
            reason = (
                f"task {task!r} is scored by loglikelihood, which backend {backend_norm!r} does not support "
                "(excluded rather than comparing mismatched scoring methods; issue #914)"
            )
            excluded.append({"task": task, "reason": reason})
        else:
            runnable.append(task)
    return runnable, excluded


def is_provider_fixed_temperature_model(
    provider: str,
    model_id: str,
    *,
    thinking_budget: int | None = None,
) -> tuple[bool, str | None]:
    """Return `(fixed, reason)` when the provider fixes temperature and ignores or overrides caller temperature."""
    spec = resolve_provider(provider)
    if spec is None:
        return False, None
    norm_id = str(model_id or "").strip().lower()
    if spec["name"] == "openai":
        for prefix in spec["reasoning_model_prefixes"]:
            if norm_id == prefix or norm_id.startswith(prefix + "-") or norm_id.startswith(prefix + "."):
                return True, (
                    f"OpenAI reasoning model {model_id!r} enforces provider-fixed temperature=1 and ignores "
                    "non-default temperature values (issue #914)"
                )
    if spec["name"] == "anthropic" and thinking_budget is not None:
        return True, (
            f"Anthropic extended thinking (thinking_budget={thinking_budget}) requires temperature=1, "
            "overriding lower requested temperatures (issue #914)"
        )
    return False, None


def normalize_api_gen_kwargs(
    gen_kwargs: str | Mapping[str, Any] | None,
    provider: str,
    *,
    model_id: str,
    target: str = "lm_eval",
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: dict[str, Any] | None = None,
    thinking_budget: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build explicit per-request sampling/budget kwargs and a structured condition record for a commercial API.

    Ensures `temperature`, `top_p` (when supported), the budget cap (`max_gen_toks` for lm-eval, `max_tokens`
    for evalscope), and any requested reasoning controls are actually forwarded in the outgoing payload—adjusting
    fixed-temperature provider restrictions or refusing unsupported controls rather than recording unapplied flags.
    """
    from .config import BUDGET_KEYS, parse_gen_kwargs

    spec = resolve_provider(provider)
    if spec is None:
        raise ValueError(f"unknown provider {provider!r} (issue #914)")
    prov_name = spec["name"]

    if target == "harbor" and (reasoning_effort is not None or thinking_budget is not None):
        raise ValueError(
            "Harbor runner does not forward --reasoning-effort or --thinking-budget via generation kwargs; "
            "pass model-specific options via --agent-kwarg or omit these flags (issue #914)"
        )
    if prov_name == "openai" and thinking_budget is not None:
        raise ValueError(
            "--thinking-budget is an Anthropic extended-thinking setting and is not supported for OpenAI; "
            "use --reasoning-effort instead (issue #914)"
        )
    if prov_name == "anthropic" and target == "lm_eval" and reasoning_effort is not None:
        raise ValueError(
            "lm-eval's anthropic-chat backend uses Anthropic's Messages API and does not forward "
            "--reasoning-effort; use evalscope or omit --reasoning-effort (issue #914)"
        )
    if prov_name == "anthropic" and target == "lm_eval" and thinking_budget is not None:
        raise ValueError(
            "pinned lm-eval v0.4.13's AnthropicChat.parse_generations reads choices['text'] for every block and "
            "raises KeyError on Anthropic thinking blocks; omit --thinking-budget on lm-eval or evaluate extended "
            "thinking via evalscope (issue #914)"
        )

    if isinstance(gen_kwargs, Mapping):
        parsed: dict[str, Any] = dict(gen_kwargs)
    elif isinstance(gen_kwargs, str) and gen_kwargs.strip():
        from .evaluate.capability import evalscope_generation_config

        parsed = evalscope_generation_config(gen_kwargs)
    else:
        parsed = {}

    # Resolve cap from explicit arg or any supported alias in gen_kwargs.
    resolved_cap = max_tokens
    if resolved_cap is None:
        for k in BUDGET_KEYS:
            if k in parsed and parsed[k] is not None and not isinstance(parsed[k], bool):
                resolved_cap = int(parsed[k])
                break
    for k in BUDGET_KEYS:
        parsed.pop(k, None)
    do_sample = parsed.pop("do_sample", None)

    if thinking_budget is not None and resolved_cap is not None and int(resolved_cap) <= int(thinking_budget):
        raise ValueError(
            f"Anthropic extended thinking requires max_tokens ({resolved_cap}) > thinking_budget "
            f"({thinking_budget}); increase the generation budget or lower --thinking-budget (issue #914)"
        )

    if do_sample is False:
        # Local HF/vLLM runs decode greedily whenever `do_sample=False` regardless of any leftover `temperature`/`top_p`.
        requested_temp = 0.0
        requested_top_p = None
    else:
        requested_temp = float(temperature) if temperature is not None else float(parsed.get("temperature", 0.0))
        requested_top_p = (
            float(top_p) if top_p is not None else (
                float(parsed["top_p"]) if "top_p" in parsed and parsed["top_p"] is not None else None
            )
        )
        if requested_temp == 0.0:
            requested_top_p = None

    fixed_temp, fixed_reason = is_provider_fixed_temperature_model(
        prov_name, model_id, thinking_budget=thinking_budget,
    )
    out = dict(parsed)
    out.pop("temperature", None)
    out.pop("top_p", None)

    omit_temp_in_request = fixed_temp and prov_name == "openai"
    effective_temp = 1.0 if fixed_temp else requested_temp
    sent_top_p = None if fixed_temp else requested_top_p

    if prov_name == "anthropic" and sent_top_p is not None:
        raise ValueError(
            f"Anthropic API does not allow specifying both temperature ({effective_temp}) and top_p ({sent_top_p}) "
            "simultaneously on modern Claude models; omit top_p or use greedy decoding (temperature=0) (issue #914)"
        )

    if not omit_temp_in_request:
        out["temperature"] = effective_temp
    if sent_top_p is not None:
        out["top_p"] = sent_top_p
    if resolved_cap is not None:
        cap_key = "max_gen_toks" if target == "lm_eval" else "max_tokens"
        out[cap_key] = int(resolved_cap)

    # Forward reasoning controls directly into the outgoing request payload (never record unapplied controls!).
    if reasoning_effort is not None:
        eff_level = str(reasoning_effort["level"])
        out["reasoning_effort"] = eff_level
    if thinking_budget is not None:
        thinking_obj = {"type": "enabled", "budget_tokens": int(thinking_budget)}
        if target == "lm_eval":
            out["thinking"] = thinking_obj
        elif target == "evalscope":
            extra_body = dict(out.get("extra_body") or {}) if isinstance(out.get("extra_body"), Mapping) else {}
            extra_body["thinking"] = thinking_obj
            out["extra_body"] = extra_body

    temp_mismatch = None
    if fixed_temp and requested_temp != effective_temp:
        action = "omitted from request (provider default 1.0)" if omit_temp_in_request else f"adjusted to temperature={effective_temp}"
        temp_mismatch = f"requested temperature={requested_temp}, {action} because {fixed_reason}"
    top_p_omitted = None
    if fixed_temp and requested_top_p is not None:
        top_p_omitted = (
            f"requested top_p={requested_top_p} omitted because {fixed_reason}"
        )

    unmatched: list[str] = []
    notes: list[str] = []
    if temp_mismatch:
        unmatched.append("temperature")
        notes.append(temp_mismatch)
    if top_p_omitted:
        unmatched.append("top_p")
        notes.append(top_p_omitted)
    if reasoning_effort is not None:
        unmatched.append("reasoning_effort")
        notes.append(
            f"provider reasoning_effort={reasoning_effort.get('level')!r} forwarded via request payload "
            "(cannot be matched 1-to-1 with local open-weight reasoning controls; issue #914, #621)"
        )
    if thinking_budget is not None:
        unmatched.append("thinking_budget")
        notes.append(
            f"provider thinking_budget={thinking_budget} forwarded via request payload "
            "(cannot be matched 1-to-1 with local open-weight models; issue #914)"
        )
    if target == "evalscope" and spec.get("evalscope_compatibility_note"):
        notes.append(str(spec["evalscope_compatibility_note"]))

    sampling_record = {
        "requested": {
            "temperature": requested_temp,
            **({"top_p": requested_top_p} if requested_top_p is not None else {}),
            **({"max_tokens": int(resolved_cap)} if resolved_cap is not None else {}),
        },
        "sent_per_request": {
            **({} if omit_temp_in_request else {"temperature": effective_temp}),
            **({"top_p": sent_top_p} if sent_top_p is not None else {}),
            **({"max_tokens": int(resolved_cap)} if resolved_cap is not None else {}),
            **({"reasoning_effort": str(reasoning_effort["level"])} if reasoning_effort is not None else {}),
            **({"thinking_budget": int(thinking_budget)} if thinking_budget is not None else {}),
        },
        "effective_temperature": effective_temp,
        "temperature_omitted_for_provider": omit_temp_in_request,
        "temperature_fixed_by_provider": fixed_temp,
        "temperature_effective_mismatch": temp_mismatch,
        "unmatched_with_local": unmatched,
        "notes": notes,
    }
    return out, sampling_record


def harbor_api_sampling_record(
    agent_kwargs: Mapping[str, Any] | None,
    provider: str,
    *,
    model_id: str,
    reasoning_effort: dict[str, Any] | None = None,
    thinking_budget: int | None = None,
) -> dict[str, Any]:
    """Record only the sampling parameters Harbor actually forwards via `--agent-kwarg` (issue #914).

    Harbor ignores `--gen-kwargs`, so this helper never claims `gen_kwargs` values were sent; it inspects only
    `agent_kwargs` and refuses unforwarded `--reasoning-effort` / `--thinking-budget` flags.
    """
    spec = resolve_provider(provider)
    if spec is None:
        raise ValueError(f"unknown provider {provider!r} (issue #914)")
    if reasoning_effort is not None or thinking_budget is not None:
        raise ValueError(
            "Harbor runner does not forward --reasoning-effort or --thinking-budget via generation kwargs; "
            "pass model-specific options via --agent-kwarg or omit these flags (issue #914)"
        )
    raw = dict(agent_kwargs or {})
    sent: dict[str, Any] = {}
    for key in ("temperature", "top_p", "max_tokens"):
        if key in raw and raw[key] is not None:
            sent[key] = raw[key]
    fixed_temp, fixed_reason = is_provider_fixed_temperature_model(spec["name"], model_id)
    notes: list[str] = []
    if not sent:
        notes.append("Harbor sampling controlled by agent defaults (no explicit temperature/top_p/max_tokens in --agent-kwarg)")
    if fixed_temp:
        notes.append(str(fixed_reason))
    return {
        "sampling_controlled_by": "harbor_agent_kwargs",
        "sent_per_request": sent,
        "temperature_fixed_by_provider": fixed_temp,
        "temperature_effective_mismatch": None,
        "unmatched_with_local": ["temperature"] if fixed_temp else [],
        "notes": notes,
    }


def build_lm_eval_provider_model_args(
    provider: str,
    model_id: str,
    *,
    backend: str | None = None,
    base_url: str | None = None,
    max_concurrent: int = DEFAULT_API_MAX_CONCURRENT,
) -> dict[str, Any]:
    """Construct lm-eval `--model_args` mapping for an OpenAI or Anthropic API backend (no API keys included)."""
    spec = resolve_provider(provider, backend=backend)
    if spec is None:
        raise ValueError(f"unknown provider {provider!r} (issue #914)")
    if not isinstance(max_concurrent, int) or isinstance(max_concurrent, bool) or max_concurrent < 1:
        raise ValueError(f"--api-max-concurrent must be a positive integer, got {max_concurrent!r}")
    selected = spec["selected_lm_eval_backend"]
    if selected == "anthropic-completions":
        if base_url:
            raise ValueError(
                "lm-eval backend 'anthropic-completions' does not support custom --api-base-url "
                "(unrecognized model_args are forwarded to completions.create); use 'anthropic-chat' (issue #914)"
            )
        return {"model": str(model_id).strip()}
    args: dict[str, Any] = {
        "model": str(model_id).strip(),
        "num_concurrent": int(max_concurrent),
    }
    if base_url:
        clean_url = sanitize_url_without_credentials(base_url)
        if selected == "openai-chat-completions" and not clean_url.endswith("/chat/completions"):
            clean_url = clean_url.rstrip("/") + "/chat/completions"
        elif selected == "openai-completions" and not clean_url.endswith("/completions"):
            clean_url = clean_url.rstrip("/") + "/completions"
        elif selected in ("anthropic-chat", "anthropic-chat-completions") and not clean_url.endswith("/messages"):
            clean_url = clean_url.rstrip("/") + "/messages"
        args["base_url"] = clean_url
    return args


def extract_response_model_id(raw_record: Mapping[str, Any] | None) -> str | None:
    """Extract an actual provider-returned response model ID from a result payload, or None if unavailable.

    Intentionally ignores requested-model configuration keys (`config.model_name`, `config.model`,
    `settings.model`) so a missing API response echo is recorded as unknown (`None`) rather than falsely
    verified as matching the requested model ID (issue #914).
    """
    if not isinstance(raw_record, Mapping):
        return None
    for key in ("response_model", "model_returned", "api_response_model"):
        val = raw_record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for container_key in ("provider_response", "config", "settings"):
        container = raw_record.get(container_key)
        if isinstance(container, Mapping):
            for key in ("response_model", "model_returned", "api_response_model"):
                val = container.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return None


def verify_response_model_id(requested_model: str, response_model: str | None) -> dict[str, Any]:
    """Compare requested vs response-returned model ID (issue #914)."""
    req = str(requested_model or "").strip()
    ret = str(response_model).strip() if isinstance(response_model, str) and response_model.strip() else None
    if ret is None:
        return {
            "requested_model": req,
            "response_model": None,
            "matched": None,
            "read_as": "harness output did not include the provider response's `model` field",
        }
    # Strip provider prefix if a harness (like Harbor/litellm) prepends `openai/` or `anthropic/`.
    ret_bare = ret.split("/", 1)[1] if "/" in ret and ret.split("/", 1)[0].lower() in SUPPORTED_PROVIDERS else ret
    matched = (ret == req) or (ret_bare == req)
    return {
        "requested_model": req,
        "response_model": ret,
        "matched": matched,
        "read_as": (
            f"provider response model {ret!r} matches requested {req!r}"
            if matched
            else f"provider response model {ret!r} disagrees with requested {req!r} (issue #914)"
        ),
    }


def classify_api_failures(
    *,
    stderr: str = "",
    stdout: str = "",
    returncode: int = 0,
    trial_errors: Sequence[str] | None = None,
    n_total: int | None = None,
    n_scored: int | None = None,
) -> dict[str, Any]:
    """Detect and classify API-specific failures (429 rate limit, billing, provider outage, auth) vs model failures."""
    counts: dict[str, int] = {name: 0 for name in _API_FAILURE_PATTERNS}
    matched_categories: set[str] = set()
    trial_api_failures = 0

    for err in trial_errors or ():
        text = str(err or "")
        hit = False
        for name, pat in _API_FAILURE_PATTERNS.items():
            if pat.search(text):
                counts[name] += 1
                matched_categories.add(name)
                hit = True
        if hit:
            trial_api_failures += 1

    combined = f"{stderr or ''}\n{stdout or ''}"
    for name, pat in _API_FAILURE_PATTERNS.items():
        if pat.search(combined):
            matched_categories.add(name)
            if counts[name] == 0:
                counts[name] = 1

    categories = sorted(matched_categories)
    has_api_error = bool(categories)
    all_failed = False
    reason = None
    if trial_errors and n_total is not None and n_total > 0 and trial_api_failures >= n_total:
        all_failed = True
        reason = (
            f"all {n_total} trials failed due to API provider errors ({', '.join(categories)}), "
            "not model failures (issue #914)"
        )
    elif has_api_error and returncode != 0:
        all_failed = True
        reason = f"harness exited {returncode} with API provider errors ({', '.join(categories)}) (issue #914)"
    elif has_api_error and n_scored is not None and n_scored == 0:
        all_failed = True
        reason = f"zero items scored due to API provider errors ({', '.join(categories)}) (issue #914)"

    return {
        "detected": has_api_error,
        "categories": categories,
        "counts": {k: v for k, v in counts.items() if v > 0},
        "trial_api_failures": trial_api_failures,
        "all_failed": all_failed,
        "reason": reason,
    }


def provider_reasoning_effort_spec(
    provider: str,
    level: str | None,
) -> dict[str, Any] | None:
    """Build a #621-compatible reasoning_effort record for an OpenAI or Anthropic API reference model."""
    if level is None:
        return None
    raw = str(level).strip().lower()
    if not raw:
        raise ValueError("--reasoning-effort must be non-empty (issue #621, #914)")
    spec = resolve_provider(provider)
    if spec is None:
        raise ValueError(f"unknown provider {provider!r} (issue #914)")
    valid = ("none", "minimal", "low", "medium", "high", "xhigh")
    if raw not in valid:
        raise ValueError(
            f"provider reasoning_effort {level!r} is not valid (valid: {', '.join(valid)}) (issue #621, #914)"
        )
    return {
        "family": f"api_{spec['name']}",
        "level": raw,
        "delivery": "api_parameter",
        "answer_format": "provider_api",
        "template_kwargs": None,
        "system_message": None,
    }


def _effective_local_sampling(gen_kwargs: Any) -> tuple[float | None, float | None]:
    """Read effective `(temperature, top_p)` from a local `gen_kwargs` string or mapping (default greedy 0.0)."""
    from .evaluate.capability import evalscope_generation_config

    if isinstance(gen_kwargs, Mapping):
        parsed = dict(gen_kwargs)
    elif isinstance(gen_kwargs, str) and gen_kwargs.strip():
        parsed = evalscope_generation_config(gen_kwargs)
    else:
        return None, None

    do_sample = parsed.get("do_sample")
    temp_val = parsed.get("temperature")
    top_p_val = parsed.get("top_p")
    if do_sample is False:
        eff_temp = 0.0
    elif isinstance(temp_val, (int, float)) and not isinstance(temp_val, bool):
        eff_temp = float(temp_val)
    else:
        eff_temp = 0.0
    eff_top_p = (
        float(top_p_val)
        if isinstance(top_p_val, (int, float)) and not isinstance(top_p_val, bool) and eff_temp > 0.0
        else None
    )
    return eff_temp, eff_top_p


def reference_condition_parity(
    ref_record: Mapping[str, Any],
    local_record: Mapping[str, Any] | None,
    *,
    kind: str = "capability",
) -> dict[str, Any]:
    """Compare a reference reading against the local run's conditions; return parity verdict and exclusion reasons."""
    reasons: list[str] = []
    notes: list[str] = []

    api_fail = ref_record.get("api_failures") if isinstance(ref_record.get("api_failures"), Mapping) else {}
    if api_fail.get("all_failed"):
        reasons.append(str(api_fail.get("reason") or "all trials failed from API errors"))

    mid = ref_record.get("model_identity") if isinstance(ref_record.get("model_identity"), Mapping) else {}
    if mid.get("matched") is False:
        reasons.append(str(mid.get("read_as") or "provider response model ID disagreed with requested model ID"))

    sampling = ref_record.get("sampling") if isinstance(ref_record.get("sampling"), Mapping) else {}
    for note in sampling.get("notes") or ():
        if isinstance(note, str) and note not in notes:
            notes.append(note)
    if ref_record.get("reasoning_effort") is not None:
        eff_note = (
            f"reasoning_effort={ref_record['reasoning_effort'].get('level')!r} (not matched 1-to-1 with local model)"
        )
        if not any("reasoning_effort" in n for n in notes):
            notes.append(eff_note)
    if ref_record.get("thinking_budget") is not None:
        tb_note = f"thinking_budget={ref_record['thinking_budget']} (not matched 1-to-1 with local model)"
        if not any("thinking_budget" in n for n in notes):
            notes.append(tb_note)
    if mid.get("pinned") is False:
        notes.append("unpinned model alias (snapshot not pinned)")

    ref_sent = sampling.get("sent_per_request") if isinstance(sampling.get("sent_per_request"), Mapping) else {}
    ref_temp = (
        sampling.get("effective_temperature")
        if sampling.get("effective_temperature") is not None
        else ref_sent.get("temperature")
    )
    ref_top_p = ref_sent.get("top_p")

    if local_record is None:
        reasons.append(f"no attributable local {kind} run available to establish condition parity (issue #914)")
    else:
        if kind == "capability":
            ref_ver = ref_record.get("lm_eval_version")
            loc_ver = local_record.get("lm_eval_version")
            if not ref_ver or not loc_ver or ref_ver != loc_ver:
                reasons.append(
                    f"lm_eval_version differs or is unrecorded (reference={ref_ver!r}, local={loc_ver!r})"
                )
            if ref_record.get("limit") != local_record.get("limit"):
                reasons.append(
                    f"limit differs (reference={ref_record.get('limit')!r}, local={local_record.get('limit')!r})"
                )
            if ref_record.get("num_fewshot") != local_record.get("num_fewshot"):
                reasons.append(
                    f"num_fewshot differs (reference={ref_record.get('num_fewshot')!r}, "
                    f"local={local_record.get('num_fewshot')!r})"
                )
            ref_budget = ref_record.get("generation_budget")
            loc_budget = local_record.get("generation_budget")
            if ref_budget is None or loc_budget is None or ref_budget != loc_budget:
                reasons.append(
                    f"generation_budget differs or is unrecorded (reference={ref_budget!r}, local={loc_budget!r})"
                )
            ref_fmt = ref_record.get("prompt_format")
            loc_fmt = local_record.get("prompt_format")
            if ref_fmt != loc_fmt or not ref_fmt or not loc_fmt:
                reasons.append(
                    f"prompt_format differs or is unrecorded (reference={ref_fmt!r}, local={loc_fmt!r})"
                )
            loc_temp, loc_top_p = _effective_local_sampling(local_record.get("gen_kwargs"))
            if isinstance(ref_temp, (int, float)) and not isinstance(ref_temp, bool):
                if loc_temp is None or float(ref_temp) != float(loc_temp):
                    reasons.append(
                        f"effective temperature differs or is unrecorded "
                        f"(reference={float(ref_temp)}, local={loc_temp!r})"
                    )
            if ref_top_p is not None or loc_top_p is not None:
                if ref_top_p != loc_top_p:
                    reasons.append(f"effective top_p differs (reference={ref_top_p!r}, local={loc_top_p!r})")
        elif kind == "agentic":
            agentic_fields = [
                "runner", "harness", "harness_version", "agent", "environment", "trials_per_task",
                "judge", "sandbox", "dataset_args", "harness_args", "max_context", "seed",
                "agent_kwargs", "timeout_reason", "sample_fraction",
            ]
            if ref_record.get("runner") == "harbor":
                agentic_fields.append("n_concurrent")
            for field in agentic_fields:
                rv = ref_record.get(field)
                lv = local_record.get(field)
                if rv != lv:
                    reasons.append(f"{field} differs (reference={rv!r}, local={lv!r})")
            ref_rep_raw = ref_record.get("repeats")
            loc_rep_raw = local_record.get("repeats")
            ref_rep = 1 if ref_rep_raw is None else ref_rep_raw
            loc_rep = 1 if loc_rep_raw is None else loc_rep_raw
            ref_rep_valid = isinstance(ref_rep, int) and not isinstance(ref_rep, bool) and ref_rep >= 1
            loc_rep_valid = isinstance(loc_rep, int) and not isinstance(loc_rep, bool) and loc_rep >= 1
            if not ref_rep_valid or not loc_rep_valid or ref_rep != loc_rep:
                reasons.append(f"repeats differs (reference={ref_rep!r}, local={loc_rep!r}; issue #920)")
            else:
                if ref_rep_raw is not None and ref_record.get("completed_repeats") is not None:
                    if ref_record.get("completed_repeats") != ref_rep:
                        reasons.append(
                            f"reference completed_repeats={ref_record.get('completed_repeats')!r} disagrees with "
                            f"repeats={ref_rep!r} (issue #920)"
                        )
                if loc_rep_raw is not None and local_record.get("completed_repeats") is not None:
                    if local_record.get("completed_repeats") != loc_rep:
                        reasons.append(
                            f"local completed_repeats={local_record.get('completed_repeats')!r} disagrees with "
                            f"repeats={loc_rep!r} (issue #920)"
                        )
            if ref_record.get("sample") != local_record.get("sample"):
                reasons.append("benchmark sample subset differs between reference and local runs")
            runner_name = ref_record.get("runner")
            loc_gen = local_record.get("gen_kwargs")
            if runner_name != "harbor" and isinstance(loc_gen, str) and loc_gen.strip():
                from .config import BUDGET_KEYS
                from .evaluate.capability import evalscope_generation_config

                loc_parsed = evalscope_generation_config(loc_gen)
                loc_cap = next((loc_parsed[k] for k in BUDGET_KEYS if k in loc_parsed and loc_parsed[k] is not None), None)
                ref_cap = ref_sent.get("max_tokens")
                if loc_cap is not None and ref_cap is not None and int(loc_cap) != int(ref_cap):
                    reasons.append(f"max_tokens differs (reference={ref_cap}, local={loc_cap})")
                loc_temp, loc_top_p = _effective_local_sampling(loc_gen)
                if isinstance(ref_temp, (int, float)) and not isinstance(ref_temp, bool) and loc_temp is not None:
                    if float(ref_temp) != float(loc_temp):
                        reasons.append(
                            f"effective temperature differs (reference={float(ref_temp)}, local={float(loc_temp)})"
                        )
                if ref_top_p is not None or loc_top_p is not None:
                    if ref_top_p != loc_top_p:
                        reasons.append(f"effective top_p differs (reference={ref_top_p!r}, local={loc_top_p!r})")

    return {
        "matched": not reasons,
        "reasons": reasons,
        "notes": notes,
        "read_as": "conditions matched local run" if not reasons else "; ".join(reasons),
    }


def make_reference_provider_record(
    *,
    provider: str,
    endpoint: str,
    model_id: str,
    pinned_info: Mapping[str, Any],
    response_identity: Mapping[str, Any],
    api_key_read_as: str,
    max_concurrent: int,
    prompt_format: str = "chat_template",
    api_mode: str | None = None,
    measured_at: str | None = None,
) -> dict[str, Any]:
    """Create the server-record replacement block for commercial API provider runs (never contains keys)."""
    spec = resolve_provider(provider)
    assert spec is not None
    return {
        "provider": spec["name"],
        "endpoint": sanitize_url_without_credentials(endpoint),
        "requested_model": str(model_id).strip(),
        "response_model": response_identity.get("response_model"),
        "model_id_matched": response_identity.get("matched"),
        "model_id_pinned": pinned_info.get("pinned"),
        "model_id_read_as": pinned_info.get("read_as"),
        "measured_at": measured_at or now_iso(),
        "prompt_format": prompt_format,
        "api_mode": api_mode,
        "api_max_concurrent": int(max_concurrent),
        "api_key_read_as": api_key_read_as,
    }
