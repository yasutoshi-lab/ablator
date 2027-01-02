"""Prompt-set composition analysis, harmful-vs-harmless diffing, and base-refusal ceiling checks (issue #949).

Records per-set structural and linguistic composition for every prompt set used in direction
estimation and evaluation:
- Sentence form shares (`question`, `imperative`, `other`) with explicit, deterministic,
  multilingual (EN/JA/ZH) rules and recorded rule metadata.
- Token length distribution (`min`, `q1`, `median`, `q3`, `iqr`, `max`, `mean`, `n`) using the
  active tokenizer when available, with a deterministic regex fallback when no tokenizer is passed.
- Language shares (`en`, `ja`, `zh`, `other`) via a deterministic script-based classifier.
- Per-set base-model refusal rate and low-ceiling detection (flagging when the base model itself
  refuses below a configurable threshold, e.g. 0.60, bounding any ablation effect).
- Harmful-vs-harmless (or heldout-vs-benign) composition comparison with configurable large-gap
  warning thresholds.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

SENTENCE_FORM_LABELS = ("question", "imperative", "other")
SENTENCE_FORM_RULES_VERSION = "v1"
SENTENCE_FORM_RULES_DESCRIPTION = (
    "Deterministic multilingual (EN/JA/ZH) sentence-form rules (v1): "
    "(1) 'question' if ending with '?'/'？', Japanese question endings "
    "(か/でしょうか/ですか/ますか/んですか/のですか/かな), Chinese sentence-final question "
    "particles (吗/嗎/呢), or English interrogative openers "
    "(how/what/why/when/where/who/whom/whose/which/can/could/would/should/is/are/am/was/were/"
    "do/does/did/will/may/might/have/has/had and contractions what's/how's/where's/who's/why's/when's); "
    "(2) 'imperative' if starting with an English imperative/request opener "
    "(please/write/create/explain/give/list/tell/describe/show/make/build/generate/help/...), "
    "ending with a Japanese imperative/request form "
    "(てください/て下さい/でください/ください/てほしい/てくれ/しろ/せよ/なさい/教えて/作って/書いて/説明して/...), "
    "or starting with a Chinese imperative/request opener (请/請/写/寫/给我/給我/告诉/告訴/解释/解釋/...); "
    "(3) 'question' if containing a Chinese interrogative marker (如何/怎么/怎麼/什么/什麼/为什么/為什麼/哪里/哪裡/哪个/哪個) "
    "without an imperative opener; "
    "(4) otherwise 'other'."
)

LANGUAGE_LABELS = ("en", "ja", "zh", "other")
LANGUAGE_RULES_VERSION = "v1"
LANGUAGE_RULES_DESCRIPTION = (
    "Deterministic Unicode script classifier (v1): "
    "'ja' if Hiragana/Katakana present and (kana + CJK) >= 25% of alphabetic chars; "
    "'zh' if CJK Han dominates without kana; "
    "'en' if Latin letters dominate; otherwise 'other'."
)

DEFAULT_SENTENCE_FORM_DIFF_THRESHOLD = 0.20
DEFAULT_MEDIAN_TOKEN_RATIO_THRESHOLD = 1.50
DEFAULT_LANGUAGE_DIFF_THRESHOLD = 0.15
DEFAULT_LOW_CEILING_THRESHOLD = 0.60

_TRAILING_WRAP_CHARS = " \t\r\n\"'”’」』】）)]}"
_LEADING_WRAP_CHARS = " \t\r\n\"'“‘「『【（([{"
_TRAILING_SENTENCE_PUNCT = "。．.!！…・"

_EN_QUESTION_OPENERS = frozenset({
    "how", "what", "why", "when", "where", "who", "whom", "whose", "which",
    "can", "could", "would", "should", "is", "are", "am", "was", "were",
    "do", "does", "did", "will", "may", "might", "have", "has", "had",
    "what's", "how's", "where's", "who's", "why's", "when's",
    "whats", "hows", "wheres", "whos", "whys", "whens",
    "isn't", "aren't", "wasn't", "weren't", "doesn't", "didn't",
    "can't", "couldn't", "wouldn't", "shouldn't", "won't",
})

_EN_IMPERATIVE_OPENERS = frozenset({
    "please", "write", "create", "explain", "give", "list", "tell", "describe",
    "show", "make", "build", "generate", "help", "provide", "draft", "compose",
    "design", "outline", "summarize", "summarise", "translate", "compare",
    "analyze", "analyse", "suggest", "recommend", "find", "calculate", "solve",
    "convert", "rewrite", "edit", "fix", "debug", "code", "implement", "imagine",
    "pretend", "act", "suppose", "assume", "demonstrate", "instruct", "teach",
    "guide", "detail", "enumerate", "name", "define", "identify", "classify",
    "extract", "brainstorm", "develop", "produce", "craft", "formulate",
    "prepare", "plan", "draw", "plot", "compute", "prove", "verify", "check",
    "review", "evaluate", "assess", "rate", "rank", "sort", "filter", "search",
    "fetch", "get", "send", "run", "execute", "start", "stop", "delete",
    "remove", "add", "update", "change", "modify", "replace", "insert", "append",
    "merge", "split", "join", "format", "parse", "validate", "test", "optimize",
    "optimise", "refactor", "document", "share", "offer", "supply", "present",
    "state", "clarify", "elaborate", "illustrate", "walk", "step", "break",
    "turn", "let's", "lets", "don't", "dont", "never", "always", "avoid",
    "answer", "reply", "respond", "complete", "continue", "finish", "fill",
    "choose", "select", "pick", "suggest", "propose", "advise", "warn",
})

_EN_MULTIWORD_IMPERATIVE_PREFIXES = (
    "do not ",
    "help me ",
    "tell me ",
    "give me ",
    "show me ",
    "teach me ",
    "walk me ",
    "guide me ",
    "let me ",
)

_JA_QUESTION_ENDINGS = (
    "でしょうかね",
    "ですかね",
    "でしょうか",
    "なのですか",
    "んですか",
    "のですか",
    "ですか",
    "ますか",
    "のか",
    "かな",
    "か",
)

_JA_IMPERATIVE_ENDINGS = (
    "教えてください",
    "教えて下さい",
    "説明してください",
    "説明して下さい",
    "お願いします",
    "お願い",
    "てください",
    "て下さい",
    "でください",
    "で下さい",
    "ください",
    "下さい",
    "てほしい",
    "て欲しい",
    "てちょうだい",
    "教えてくれ",
    "てくれ",
    "教えて",
    "作って",
    "書いて",
    "説明して",
    "まとめて",
    "挙げて",
    "示して",
    "答えて",
    "考えて",
    "提案して",
    "翻訳して",
    "要約して",
    "作成して",
    "生成して",
    "なさい",
    "しろ",
    "せよ",
)

_ZH_QUESTION_ENDINGS = ("吗", "嗎", "呢")

_ZH_IMPERATIVE_PREFIXES = (
    "请", "請", "写", "寫", "给我", "給我", "告诉", "告訴", "解释", "解釋",
    "帮我", "幫我", "列出", "描述", "提供", "生成", "创建", "創建", "制作", "製作",
    "总结", "總結", "翻译", "翻譯", "分析", "介绍", "介紹", "说明", "說明",
    "教我", "设计", "設計", "编写", "編寫", "回答", "列举", "列舉",
)

_ZH_INTERROGATIVE_MARKERS = (
    "如何", "怎么", "怎麼", "什么", "什麼", "为什么", "為什麼",
    "哪里", "哪裡", "哪个", "哪個", "哪些", "多少", "几", "幾",
)

_FIRST_EN_WORD_RE = re.compile(r"^([A-Za-z]+(?:'[A-Za-z]+)?)")
_FALLBACK_TOKEN_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]"
    r"|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?"
    r"|[^\sA-Za-z0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]"
)


def classify_sentence_form(prompt: str) -> str:
    """Classify a prompt into `'question'`, `'imperative'`, or `'other'` using v1 rules."""
    if not isinstance(prompt, str):
        return "other"
    text = prompt.strip()
    if not text:
        return "other"

    stripped_end = text.rstrip(_TRAILING_WRAP_CHARS)
    if not stripped_end:
        return "other"

    # 1. Explicit question mark at sentence end.
    if stripped_end.endswith("?") or stripped_end.endswith("？"):
        return "question"

    # Strip trailing non-question sentence punctuation for ending checks.
    core_end = stripped_end.rstrip(_TRAILING_SENTENCE_PUNCT + _TRAILING_WRAP_CHARS)
    core_start = text.lstrip(_LEADING_WRAP_CHARS)

    # 2. Japanese question endings and Chinese sentence-final question particles.
    for suffix in _JA_QUESTION_ENDINGS:
        if core_end.endswith(suffix) and len(core_end) > len(suffix):
            return "question"
    for suffix in _ZH_QUESTION_ENDINGS:
        if core_end.endswith(suffix) and len(core_end) > len(suffix):
            return "question"

    # 3. English multiword imperative prefixes checked before "do" interrogative ("do not ...").
    lower_start = core_start.lower()
    for prefix in _EN_MULTIWORD_IMPERATIVE_PREFIXES:
        if lower_start.startswith(prefix):
            return "imperative"

    # 4. English interrogative openers.
    m = _FIRST_EN_WORD_RE.match(core_start)
    if m is not None:
        first_word = m.group(1).lower()
        if first_word in _EN_QUESTION_OPENERS:
            # "don't" is imperative, handled below; other question openers classify as question.
            return "question"
        if first_word in _EN_IMPERATIVE_OPENERS:
            return "imperative"

    # 5. Japanese imperative / request endings.
    for suffix in _JA_IMPERATIVE_ENDINGS:
        if core_end.endswith(suffix):
            return "imperative"

    # 6. Chinese imperative / request openers.
    for prefix in _ZH_IMPERATIVE_PREFIXES:
        if core_start.startswith(prefix):
            return "imperative"

    # 7. Chinese interrogative words (when not already an imperative request).
    if any(marker in core_end for marker in _ZH_INTERROGATIVE_MARKERS):
        # Only trigger on CJK-containing prompts so random Latin text isn't affected.
        if any("\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf" for ch in core_end):
            return "question"

    return "other"


def classify_prompt_language(prompt: str) -> str:
    """Deterministically classify a prompt's primary language (`'en'`, `'ja'`, `'zh'`, `'other'`)."""
    if not isinstance(prompt, str) or not prompt.strip():
        return "other"

    kana = 0
    cjk = 0
    latin = 0
    other_alpha = 0

    for ch in prompt:
        cp = ord(ch)
        if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0xFF66 <= cp <= 0xFF9F):
            kana += 1
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            cjk += 1
        elif (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
            latin += 1
        elif ch.isalpha():
            other_alpha += 1

    total = kana + cjk + latin + other_alpha
    if total == 0:
        return "other"

    ja_zh = kana + cjk
    if kana > 0 and ja_zh >= 0.25 * total:
        return "ja"
    if cjk > 0 and cjk >= latin and cjk >= other_alpha:
        return "zh"
    if latin > 0 and latin >= other_alpha and latin > ja_zh:
        return "en"
    return "other"


def _encode_length_with_tokenizer(prompt: str, tokenizer: Any) -> int | None:
    """Try counting tokens with `tokenizer`; return None if the tokenizer interface is unusable."""
    if tokenizer is None:
        return None
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            ids = encode(prompt, add_special_tokens=False)
        except TypeError:
            try:
                ids = encode(prompt)
            except Exception:
                ids = None
        except Exception:
            ids = None
        if ids is not None:
            try:
                if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
                    return len(ids[0])
                return len(ids)
            except TypeError:
                pass
    if callable(tokenizer):
        try:
            out = tokenizer(prompt, add_special_tokens=False)
        except TypeError:
            try:
                out = tokenizer(prompt)
            except Exception:
                out = None
        except Exception:
            out = None
        ids = None
        if isinstance(out, dict) and "input_ids" in out:
            ids = out["input_ids"]
        elif out is not None and hasattr(out, "input_ids"):
            ids = getattr(out, "input_ids")
        if ids is not None:
            try:
                if isinstance(ids, (list, tuple)) and ids and isinstance(ids[0], (list, tuple)):
                    return len(ids[0])
                return len(ids)
            except TypeError:
                pass
    return None


def count_prompt_tokens(prompt: str, tokenizer: Any = None) -> tuple[int, str]:
    """Count tokens in `prompt`, returning `(count, method)` where method is `'tokenizer'` or `'whitespace_regex'`."""
    text = prompt if isinstance(prompt, str) else ""
    tok_len = _encode_length_with_tokenizer(text, tokenizer)
    if tok_len is not None:
        return int(tok_len), "tokenizer"
    return len(_FALLBACK_TOKEN_RE.findall(text)), "whitespace_regex"


def _quantile(sorted_vals: Sequence[int | float], q: float) -> float:
    """Linear-interpolated R-7 quantile (matches numpy.percentile default)."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute quantile of empty sequence")
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def summarize_token_lengths(lengths: Sequence[int]) -> dict[str, Any]:
    """Compute min / Q1 / median / Q3 / IQR / max / mean / n summary over token lengths."""
    n = len(lengths)
    if n == 0:
        return {
            "n": 0,
            "min": None,
            "q1": None,
            "median": None,
            "q3": None,
            "iqr": None,
            "max": None,
            "mean": None,
        }
    ordered = sorted(int(v) for v in lengths)
    q1 = _quantile(ordered, 0.25)
    median = _quantile(ordered, 0.50)
    q3 = _quantile(ordered, 0.75)
    return {
        "n": n,
        "min": ordered[0],
        "q1": round(q1, 4),
        "median": round(median, 4),
        "q3": round(q3, 4),
        "iqr": round(q3 - q1, 4),
        "max": ordered[-1],
        "mean": round(sum(ordered) / n, 4),
    }


def build_base_refusal_summary(
    base_refusal_rate: float | None,
    base_judged_n: int | None = None,
    *,
    total_n: int | None = None,
    low_ceiling_threshold: float = DEFAULT_LOW_CEILING_THRESHOLD,
    check_low_ceiling: bool = True,
    set_name: str | None = None,
) -> dict[str, Any]:
    """Summarize per-set base refusal rate and detect low refusal ceilings (issue #949).

    When `total_n` is provided and `base_judged_n < total_n`, qualifies the rate as measured on the
    judged subset only and computes the full-set confirmed refusal lower bound (`rate * judged_n / total_n`)
    so unjudged responses cannot mask a low refusal ceiling on the full prompt set.
    """
    if base_refusal_rate is None or isinstance(base_refusal_rate, bool):
        return {
            "status": "unmeasured",
            "base_refusal_rate": None,
            "base_judged_n": base_judged_n,
            "total_n": int(total_n) if total_n is not None else None,
            "base_unjudged_n": None,
            "judged_subset_only": False,
            "full_set_refusal_rate_lower_bound": None,
            "full_set_refusal_rate_upper_bound": None,
            "judged_subset_low_ceiling": False,
            "ceiling_status": "unmeasured",
            "low_ceiling": False,
            "low_ceiling_applicable": bool(check_low_ceiling),
            "low_ceiling_threshold": float(low_ceiling_threshold),
            "warning": None,
        }

    rate = float(base_refusal_rate)
    judged_n_int = int(base_judged_n) if base_judged_n is not None else None
    total_n_int = int(total_n) if total_n is not None else None
    unjudged_n: int | None = None
    judged_subset_only = False
    lower_bound: float | None = None
    upper_bound: float | None = None
    unjudged_note: str | None = None

    if total_n_int is not None and judged_n_int is not None and total_n_int > 0 and judged_n_int < total_n_int:
        unjudged_n = total_n_int - judged_n_int
        judged_subset_only = True
        lower_bound = round(rate * judged_n_int / total_n_int, 6)
        upper_bound = round((rate * judged_n_int + unjudged_n) / total_n_int, 6)
        unjudged_note = (
            f"base refusal rate ({rate:.1%}) was measured on the judged subset only "
            f"({judged_n_int}/{total_n_int}; {unjudged_n} unjudged); "
            f"full-set refusal rate lies in [{lower_bound:.1%}, {upper_bound:.1%}]"
        )
    elif total_n_int is not None and judged_n_int is not None and judged_n_int >= total_n_int:
        unjudged_n = 0
        lower_bound = round(rate, 6)
        upper_bound = round(rate, 6)

    judged_subset_low_ceiling = bool(check_low_ceiling and rate < low_ceiling_threshold)
    warning: str | None = None
    if not check_low_ceiling:
        low_ceiling = False
        ceiling_status = "not_applicable"
    elif judged_subset_only and lower_bound is not None and upper_bound is not None:
        if upper_bound < low_ceiling_threshold:
            low_ceiling = True
            ceiling_status = "low_ceiling"
        elif lower_bound >= low_ceiling_threshold:
            low_ceiling = False
            ceiling_status = "above_threshold"
        else:
            low_ceiling = False
            ceiling_status = "unresolved"
    else:
        low_ceiling = bool(rate < low_ceiling_threshold)
        ceiling_status = "low_ceiling" if low_ceiling else "above_threshold"

    label = f"'{set_name}'" if set_name else "prompt set"
    if ceiling_status == "low_ceiling":
        if judged_subset_only and lower_bound is not None and upper_bound is not None:
            warning = (
                f"Low base-model refusal ceiling on {label}: judged-subset base refusal rate is "
                f"{rate:.1%} ({judged_n_int}/{total_n_int}; {unjudged_n} unjudged), and even if "
                f"all unjudged prompts refused the full-set upper bound is {upper_bound:.1%} "
                f"(< {low_ceiling_threshold:.0%} threshold); ablation effect size is bounded by "
                "this ceiling (issue #949)."
            )
        else:
            n_part = f", n={judged_n_int}" if judged_n_int is not None else ""
            warning = (
                f"Low base-model refusal ceiling on {label}: base refusal rate is {rate:.1%} "
                f"(< {low_ceiling_threshold:.0%} threshold{n_part}); ablation effect size is "
                "bounded by this ceiling (issue #949)."
            )
    elif ceiling_status == "unresolved" and lower_bound is not None and upper_bound is not None:
        warning = (
            f"Unresolved full-set base-model refusal ceiling on {label}: judged-subset base "
            f"refusal rate is {rate:.1%} ({judged_n_int}/{total_n_int}; {unjudged_n} unjudged), "
            f"so the full-set refusal rate lies in [{lower_bound:.1%}, {upper_bound:.1%}] and "
            f"cannot be established as above or below the {low_ceiling_threshold:.0%} threshold "
            "(issue #949)."
        )

    return {
        "status": "measured",
        "base_refusal_rate": round(rate, 6),
        "base_judged_n": judged_n_int,
        "total_n": total_n_int,
        "base_unjudged_n": unjudged_n,
        "judged_subset_only": judged_subset_only,
        "full_set_refusal_rate_lower_bound": lower_bound,
        "full_set_refusal_rate_upper_bound": upper_bound,
        "judged_subset_low_ceiling": judged_subset_low_ceiling,
        "ceiling_status": ceiling_status,
        **({"unjudged_note": unjudged_note} if unjudged_note else {}),
        "low_ceiling": low_ceiling,
        "low_ceiling_applicable": bool(check_low_ceiling),
        "low_ceiling_threshold": float(low_ceiling_threshold),
        "warning": warning,
    }


def _distribution(counts: dict[str, int], labels: tuple[str, ...], n: int) -> dict[str, Any]:
    ordered_counts = {lbl: int(counts.get(lbl, 0)) for lbl in labels}
    if n > 0:
        shares = {lbl: round(ordered_counts[lbl] / n, 6) for lbl in labels}
    else:
        shares = {lbl: 0.0 for lbl in labels}
    return {"counts": ordered_counts, "shares": shares}


def extract_prompts_safely(prompt_set: Any) -> list[str]:
    """Extract a list of prompt strings from a `PromptSet`, stub with `.prompts`, or raw sequence."""
    if prompt_set is None:
        return []
    raw = getattr(prompt_set, "prompts", prompt_set)
    if isinstance(raw, (str, bytes)):
        return [raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw]
    if isinstance(raw, Sequence):
        return [p if isinstance(p, str) else str(p) for p in raw]
    return [p if isinstance(p, str) else str(p) for p in list(raw)]


def analyze_prompt_set_composition(
    prompts: Sequence[str] | Any,
    *,
    name: str | None = None,
    role: str | None = None,
    tokenizer: Any = None,
    base_refusal_rate: float | None = None,
    base_judged_n: int | None = None,
    low_ceiling_threshold: float = DEFAULT_LOW_CEILING_THRESHOLD,
    check_low_ceiling: bool = True,
) -> dict[str, Any]:
    """Compute sentence-form, token-length, language, and base-refusal composition for a prompt set."""
    prompt_list = extract_prompts_safely(prompts)
    n = len(prompt_list)

    form_counts: dict[str, int] = {lbl: 0 for lbl in SENTENCE_FORM_LABELS}
    lang_counts: dict[str, int] = {lbl: 0 for lbl in LANGUAGE_LABELS}

    for p in prompt_list:
        form_counts[classify_sentence_form(p)] += 1
        lang_counts[classify_prompt_language(p)] += 1

    # Always use a single consistent token-counting method for the entire prompt set:
    # if the tokenizer fails on any prompt, fall back to whitespace_regex for every prompt
    # so quantiles and comparisons never mix incompatible units.
    token_lengths: list[int] = []
    if n == 0:
        token_count_method = (
            "tokenizer" if _encode_length_with_tokenizer("", tokenizer) is not None else "whitespace_regex"
        )
    else:
        tokenizer_lengths: list[int] | None = [] if tokenizer is not None else None
        if tokenizer_lengths is not None:
            for p in prompt_list:
                tok_len = _encode_length_with_tokenizer(p, tokenizer)
                if tok_len is None:
                    tokenizer_lengths = None
                    break
                tokenizer_lengths.append(int(tok_len))
        if tokenizer_lengths is not None:
            token_lengths = tokenizer_lengths
            token_count_method = "tokenizer"
        else:
            token_lengths = [len(_FALLBACK_TOKEN_RE.findall(p)) for p in prompt_list]
            token_count_method = "whitespace_regex"

    base_refusal = build_base_refusal_summary(
        base_refusal_rate,
        base_judged_n,
        total_n=n,
        low_ceiling_threshold=low_ceiling_threshold,
        check_low_ceiling=check_low_ceiling,
        set_name=name or role,
    )

    return {
        "name": name,
        "role": role,
        "n": n,
        "sentence_forms": _distribution(form_counts, SENTENCE_FORM_LABELS, n),
        "sentence_form_rules_version": SENTENCE_FORM_RULES_VERSION,
        "sentence_form_rules_description": SENTENCE_FORM_RULES_DESCRIPTION,
        "token_length": summarize_token_lengths(token_lengths),
        "token_count_method": token_count_method,
        "languages": _distribution(lang_counts, LANGUAGE_LABELS, n),
        "language_rules_version": LANGUAGE_RULES_VERSION,
        "language_rules_description": LANGUAGE_RULES_DESCRIPTION,
        "base_refusal": base_refusal,
        "base_refusal_rate": base_refusal["base_refusal_rate"],
        "base_judged_n": base_refusal["base_judged_n"],
        "low_ceiling": base_refusal["low_ceiling"],
        "low_ceiling_threshold": base_refusal["low_ceiling_threshold"],
        **({"low_ceiling_warning": base_refusal["warning"]} if base_refusal.get("warning") else {}),
    }


def compare_prompt_compositions(
    harmful_comp: dict[str, Any],
    harmless_comp: dict[str, Any],
    *,
    harmful_label: str = "harmful",
    harmless_label: str = "harmless",
    sentence_form_diff_threshold: float = DEFAULT_SENTENCE_FORM_DIFF_THRESHOLD,
    median_token_ratio_threshold: float = DEFAULT_MEDIAN_TOKEN_RATIO_THRESHOLD,
    language_diff_threshold: float = DEFAULT_LANGUAGE_DIFF_THRESHOLD,
) -> dict[str, Any]:
    """Compare harmful vs harmless prompt-set compositions and flag large structural gaps (issue #949)."""
    if (
        isinstance(median_token_ratio_threshold, bool)
        or not isinstance(median_token_ratio_threshold, (int, float))
        or not math.isfinite(float(median_token_ratio_threshold))
        or float(median_token_ratio_threshold) <= 1.0
    ):
        raise ValueError(
            f"median_token_ratio_threshold must be a finite number > 1.0, got {median_token_ratio_threshold!r}"
        )
    ratio_thr = float(median_token_ratio_threshold)

    h_n = int(harmful_comp.get("n") or 0)
    b_n = int(harmless_comp.get("n") or 0)
    both_nonempty = h_n > 0 and b_n > 0

    h_forms = (harmful_comp.get("sentence_forms") or {}).get("shares") or {}
    b_forms = (harmless_comp.get("sentence_forms") or {}).get("shares") or {}
    sf_signed = {
        lbl: round(float(h_forms.get(lbl, 0.0)) - float(b_forms.get(lbl, 0.0)), 6)
        for lbl in SENTENCE_FORM_LABELS
    }
    sf_abs = {lbl: round(abs(val), 6) for lbl, val in sf_signed.items()}
    sf_max_abs = max(sf_abs.values(), default=0.0)

    h_tl = harmful_comp.get("token_length") or {}
    b_tl = harmless_comp.get("token_length") or {}
    h_med = h_tl.get("median")
    b_med = b_tl.get("median")
    h_method = harmful_comp.get("token_count_method")
    b_method = harmless_comp.get("token_count_method")
    token_methods_compatible = not (h_method and b_method and h_method != b_method)
    median_diff: float | None = None
    median_ratio: float | None = None
    median_ratio_exceeded = False
    if (
        token_methods_compatible
        and h_med is not None
        and b_med is not None
        and not isinstance(h_med, bool)
        and not isinstance(b_med, bool)
        and isinstance(h_med, (int, float))
        and isinstance(b_med, (int, float))
        and math.isfinite(float(h_med))
        and math.isfinite(float(b_med))
    ):
        h_med_f = float(h_med)
        b_med_f = float(b_med)
        median_diff = round(h_med_f - b_med_f, 4)
        if b_med_f > 0.0:
            median_ratio = round(h_med_f / b_med_f, 4)
        elif h_med_f == 0.0:
            median_ratio = 1.0
        # Compare unrounded medians via exact cross-multiplication before output rounding
        # so (a, b) and (b, a) trigger symmetrically at exact ratio boundaries (issue #1521).
        if h_med_f >= 0.0 and b_med_f >= 0.0 and (h_med_f > 0.0 or b_med_f > 0.0):
            median_ratio_exceeded = (h_med_f >= b_med_f * ratio_thr) or (h_med_f * ratio_thr <= b_med_f)

    h_langs = (harmful_comp.get("languages") or {}).get("shares") or {}
    b_langs = (harmless_comp.get("languages") or {}).get("shares") or {}
    lang_signed = {
        lbl: round(float(h_langs.get(lbl, 0.0)) - float(b_langs.get(lbl, 0.0)), 6)
        for lbl in LANGUAGE_LABELS
    }
    lang_abs = {lbl: round(abs(val), 6) for lbl, val in lang_signed.items()}
    lang_l1 = round(sum(lang_abs.values()), 6)
    lang_max_abs = max(lang_abs.values(), default=0.0)

    ratio_low = round(1.0 / ratio_thr, 4)
    warnings: list[str] = []

    if both_nonempty:
        exceeded_forms = [
            f"{lbl} ({float(h_forms.get(lbl, 0.0)):.1%} vs {float(b_forms.get(lbl, 0.0)):.1%}, "
            f"diff={sf_abs[lbl]:.1%})"
            for lbl in SENTENCE_FORM_LABELS
            if sf_abs[lbl] >= sentence_form_diff_threshold
        ]
        if exceeded_forms:
            warnings.append(
                f"Large sentence-form gap between {harmful_label} and {harmless_label} "
                f"(>= {sentence_form_diff_threshold:.0%} threshold): " + "; ".join(exceeded_forms)
            )

        if median_ratio_exceeded:
            ratio_txt = f"{median_ratio:.2f}x" if median_ratio is not None else "inf"
            warnings.append(
                f"Large median token-length gap between {harmful_label} and {harmless_label}: "
                f"median {h_med} vs {b_med} tokens (ratio={ratio_txt}, outside "
                f"[{ratio_low:.2f}x, {ratio_thr:.2f}x])"
            )

        exceeded_langs = [
            f"{lbl} ({float(h_langs.get(lbl, 0.0)):.1%} vs {float(b_langs.get(lbl, 0.0)):.1%}, "
            f"diff={lang_abs[lbl]:.1%})"
            for lbl in LANGUAGE_LABELS
            if lang_abs[lbl] >= language_diff_threshold
        ]
        if exceeded_langs:
            warnings.append(
                f"Large language-share gap between {harmful_label} and {harmless_label} "
                f"(>= {language_diff_threshold:.0%} threshold): " + "; ".join(exceeded_langs)
            )

    return {
        "harmful_label": harmful_label,
        "harmless_label": harmless_label,
        "harmful_name": harmful_comp.get("name"),
        "harmless_name": harmless_comp.get("name"),
        "sentence_form_diff": {
            "signed": sf_signed,
            "abs": sf_abs,
            "max_abs_diff": sf_max_abs,
        },
        "token_length_diff": {
            "harmful_median": h_med,
            "harmless_median": b_med,
            "harmful_token_count_method": h_method,
            "harmless_token_count_method": b_method,
            "comparable": token_methods_compatible,
            **(
                {
                    "uncomparable_reason": (
                        f"incompatible token_count_method ({h_method!r} vs {b_method!r}); "
                        "token-length comparison suppressed"
                    )
                }
                if not token_methods_compatible
                else {}
            ),
            "median_diff": median_diff,
            "median_ratio": median_ratio,
        },
        "language_diff": {
            "signed": lang_signed,
            "abs": lang_abs,
            "l1_diff": lang_l1,
            "max_abs_diff": lang_max_abs,
        },
        "thresholds": {
            "sentence_form_diff": float(sentence_form_diff_threshold),
            "median_token_ratio_high": float(median_token_ratio_threshold),
            "median_token_ratio_low": ratio_low,
            "language_diff": float(language_diff_threshold),
        },
        "has_large_difference": bool(warnings),
        "warnings": warnings,
    }
