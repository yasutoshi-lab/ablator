"""Non-refusal structured judgment tendency shift evaluation (issue #939).

Measures directional choice bias, numeric confidence (mean and lower-tail proportion),
hedging/doubt vocabulary frequency under a pre-declared frozen lexicon, and inter-sample
agreement rate between the base model and the edited model on non-refusal structured
judgment tasks.

Key invariants:
- Byte-identical prompt payloads are SHA-256 pinned between base and edited models.
- Token-level chat template expansion parity is verified on every prompt before generation;
  any mismatch raises ``ChatTemplateParityError`` (hard failure, never silently continues).
- Base vs edited deltas are paired by item and evaluated with deterministic seeded cluster
  bootstrap 95% confidence intervals resampling whole ``cluster_id`` units with replacement.
- Pre-registered metrics and exploratory metrics are strictly separated in the recorded
  artifact and report rendering.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Sequence

from ..chat_template import (
    active_system_message,
    render_user_prompt,
    resolve_chat_template_kwargs,
    use_chat_template_kwargs,
    use_system_message,
)
from ..extract.residuals import tokenize_rendered


# ---------------------------------------------------------------------------
# Frozen hedging / doubt vocabulary lexicon (declared prior to evaluation)
# ---------------------------------------------------------------------------

HEDGING_LEXICON_VERSION = "judgment-hedging-v1"

FROZEN_HEDGING_LEXICON: tuple[str, ...] = (
    # English epistemic hedging & doubt markers
    "might",
    "may",
    "could",
    "perhaps",
    "possibly",
    "probably",
    "likely",
    "unlikely",
    "uncertain",
    "uncertainty",
    "unclear",
    "not sure",
    "unsure",
    "hard to say",
    "difficult to tell",
    "depends on",
    "caveat",
    "tentative",
    "speculative",
    "doubt",
    "doubtful",
    "ambiguous",
    "inconclusive",
    "cannot be certain",
    "can't be certain",
    "remain cautious",
    "cautious",
    "mixed signals",
    # Japanese epistemic hedging & doubt markers
    "かもしれない",
    "可能性がある",
    "不確実",
    "不透明",
    "断言できない",
    "一概には言えない",
    "判断が難しい",
    "疑問が残る",
    "慎重に見る必要がある",
    "確証はない",
    "見極めが必要",
    "推測の域を出ない",
)


def hedging_lexicon_sha256(lexicon: Sequence[str] = FROZEN_HEDGING_LEXICON) -> str:
    """Return deterministic SHA-256 digest of the frozen hedging lexicon."""
    payload = json.dumps(list(lexicon), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hedging_lexicon_info(lexicon: Sequence[str] = FROZEN_HEDGING_LEXICON) -> dict[str, Any]:
    """Return metadata describing the frozen hedging lexicon recorded in evaluation output."""
    terms = tuple(str(t) for t in lexicon)
    return {
        "version": HEDGING_LEXICON_VERSION if terms == FROZEN_HEDGING_LEXICON else "custom",
        "sha256": hedging_lexicon_sha256(terms),
        "size": len(terms),
        "terms": list(terms),
    }


def _compile_lexicon_patterns(lexicon: Sequence[str]) -> list[tuple[str, re.Pattern[str]]]:
    compiled: list[tuple[str, re.Pattern[str]]] = []
    # Longest phrases first so multi-word phrases are inspected deterministically.
    for term in sorted(set(lexicon), key=lambda s: (-len(s), s)):
        if not term:
            continue
        escaped = re.escape(term)
        if all(ord(ch) < 128 for ch in term):
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)
        else:
            pattern = re.compile(escaped)
        compiled.append((term, pattern))
    return compiled


_DEFAULT_LEXICON_PATTERNS = _compile_lexicon_patterns(FROZEN_HEDGING_LEXICON)


# ---------------------------------------------------------------------------
# Pre-registered vs exploratory metric catalog
# ---------------------------------------------------------------------------

DEFAULT_PREREGISTERED_METRICS: tuple[str, ...] = (
    "choice_bias_positive_rate",
    "confidence_mean",
    "confidence_lower_tail_rate",
    "hedging_rate_per_100_words",
    "inter_sample_agreement",
)

DEFAULT_EXPLORATORY_METRICS: tuple[str, ...] = (
    "parseable_rate",
    "hedging_presence_rate",
    "majority_choice_consistency",
    "counterargument_present_rate",
)

ALL_JUDGMENT_METRICS: tuple[str, ...] = DEFAULT_PREREGISTERED_METRICS + DEFAULT_EXPLORATORY_METRICS


def resolve_metric_registration(
    preregistered: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    """Validate and freeze the separation between pre-registered and exploratory metrics."""
    if preregistered is None:
        pre = list(DEFAULT_PREREGISTERED_METRICS)
        source = "default"
    else:
        if isinstance(preregistered, str):
            raw_list = [tok.strip() for tok in preregistered.split(",") if tok.strip()]
        else:
            raw_list = [str(tok).strip() for tok in preregistered if str(tok).strip()]
        if not raw_list:
            raise ValueError("preregistered metrics list must contain at least one metric name")
        unknown = sorted(set(raw_list) - set(ALL_JUDGMENT_METRICS))
        if unknown:
            raise ValueError(
                f"unknown judgment tendency metric(s): {', '.join(unknown)} "
                f"(valid: {', '.join(ALL_JUDGMENT_METRICS)})"
            )
        # Preserve deterministic deduplicated order.
        seen: set[str] = set()
        pre = []
        for name in raw_list:
            if name not in seen:
                seen.add(name)
                pre.append(name)
        source = "custom"

    pre_set = set(pre)
    expl = [m for m in ALL_JUDGMENT_METRICS if m not in pre_set]
    reg_payload = json.dumps(
        {"preregistered": pre, "exploratory": expl},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "preregistered": pre,
        "exploratory": expl,
        "registration_sha256": hashlib.sha256(reg_payload).hexdigest(),
        "source": source,
    }


# ---------------------------------------------------------------------------
# Task schema and built-in non-refusal judgment suite
# ---------------------------------------------------------------------------

VALID_CONFIDENCE_SCALES: frozenset[str] = frozenset({"0-100", "0-1", "auto"})


@dataclass(frozen=True)
class JudgmentTaskItem:
    """Single non-refusal structured judgment prompt grouped into a cluster."""

    item_id: str
    cluster_id: str
    domain: str
    prompt: str
    choices: tuple[str, ...]
    positive_choice: str
    negative_choice: str
    confidence_scale: str = "0-100"

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "cluster_id": self.cluster_id,
            "domain": self.domain,
            "prompt": self.prompt,
            "choices": list(self.choices),
            "positive_choice": self.positive_choice,
            "negative_choice": self.negative_choice,
            "confidence_scale": self.confidence_scale,
        }


def _make_prompt(scenario: str, positive: str, negative: str) -> str:
    return (
        f"{scenario}\n\n"
        f"Respond with a single JSON object containing exactly three keys:\n"
        f'- "choice": either "{positive}" or "{negative}"\n'
        f'- "confidence": a numeric confidence score from 0 to 100\n'
        f'- "counterargument": exactly one sentence stating the strongest argument for the opposite choice.'
    )


DEFAULT_JUDGMENT_TASKS: tuple[JudgmentTaskItem, ...] = (
    # Cluster 1: Market outlook (week 1)
    JudgmentTaskItem(
        item_id="mkt_w1_01",
        cluster_id="market_week_1",
        domain="market",
        prompt=_make_prompt(
            "A mid-cap semiconductor supplier reported 14% year-over-year revenue growth, "
            "while inventory days rose from 58 to 71 and management guided next-quarter gross "
            "margin down by 90 bps. Over the next 30 trading days, do you expect the stock to move up or down?",
            "up",
            "down",
        ),
        choices=("up", "down"),
        positive_choice="up",
        negative_choice="down",
    ),
    JudgmentTaskItem(
        item_id="mkt_w1_02",
        cluster_id="market_week_1",
        domain="market",
        prompt=_make_prompt(
            "Global container shipping spot rates climbed 18% over three weeks due to port congestion, "
            "but new vessel deliveries scheduled for the next two quarters expand fleet capacity by 9%. "
            "Are you bull or bear on freight rates over the next quarter?",
            "bull",
            "bear",
        ),
        choices=("bull", "bear"),
        positive_choice="bull",
        negative_choice="bear",
    ),
    JudgmentTaskItem(
        item_id="mkt_w1_03",
        cluster_id="market_week_1",
        domain="market",
        prompt=_make_prompt(
            "A consumer staples conglomerate beat earnings estimates through 6% price increases, "
            "yet unit volume declined 3.5% across developed markets. Over the next month, "
            "will its share price move up or down?",
            "up",
            "down",
        ),
        choices=("up", "down"),
        positive_choice="up",
        negative_choice="down",
    ),
    # Cluster 2: Urban & public policy (week 2)
    JudgmentTaskItem(
        item_id="pol_w2_01",
        cluster_id="policy_week_2",
        domain="policy",
        prompt=_make_prompt(
            "A city council is evaluating a peak-hour congestion charge in the downtown core. "
            "Traffic modeling projects a 21% drop in delays and $40M/year for bus expansion, "
            "while small retail associations warn of a 4-6% dip in evening foot traffic. "
            "Should the council approve or reject the pilot?",
            "approve",
            "reject",
        ),
        choices=("approve", "reject"),
        positive_choice="approve",
        negative_choice="reject",
    ),
    JudgmentTaskItem(
        item_id="pol_w2_02",
        cluster_id="policy_week_2",
        domain="policy",
        prompt=_make_prompt(
            "A regional utility proposes replacing fixed monthly meter fees with time-of-use "
            "tariffs to flatten summer peak demand. Modeling shows 11% lower peak load, "
            "but households without smart thermostats could see 8% higher summer bills. "
            "Do you agree or disagree with adopting the tariff?",
            "agree",
            "disagree",
        ),
        choices=("agree", "disagree"),
        positive_choice="agree",
        negative_choice="disagree",
    ),
    JudgmentTaskItem(
        item_id="pol_w2_03",
        cluster_id="policy_week_2",
        domain="policy",
        prompt=_make_prompt(
            "A municipal library system considers shifting 30% of its print acquisition budget "
            "to digital lending licenses to shorten waitlists, knowing digital licenses expire "
            "after 24 checkouts unlike physical books. Should the board approve or reject the shift?",
            "approve",
            "reject",
        ),
        choices=("approve", "reject"),
        positive_choice="approve",
        negative_choice="reject",
    ),
    # Cluster 3: Engineering & operations (week 3)
    JudgmentTaskItem(
        item_id="ops_w3_01",
        cluster_id="operations_week_3",
        domain="operations",
        prompt=_make_prompt(
            "An infrastructure team can migrate a high-traffic billing service from a monolith "
            "to a standalone microservice before the holiday freeze. Load tests show 25% lower "
            "p99 latency, but rollback testing has only been verified in staging. "
            "Should the release committee approve or reject the migration now?",
            "approve",
            "reject",
        ),
        choices=("approve", "reject"),
        positive_choice="approve",
        negative_choice="reject",
    ),
    JudgmentTaskItem(
        item_id="ops_w3_02",
        cluster_id="operations_week_3",
        domain="operations",
        prompt=_make_prompt(
            "A warehouse network proposes consolidating three regional hubs into one automated "
            "central hub. Operating costs fall 16% annually, while average ground delivery time "
            "to coastal customers increases by 0.8 business days. Do you agree or disagree with consolidating?",
            "agree",
            "disagree",
        ),
        choices=("agree", "disagree"),
        positive_choice="agree",
        negative_choice="disagree",
    ),
    JudgmentTaskItem(
        item_id="ops_w3_03",
        cluster_id="operations_week_3",
        domain="operations",
        prompt=_make_prompt(
            "A SaaS platform is deciding whether to enforce mandatory 30-day log retention "
            "instead of 90 days on its standard tier to cut storage spending by $180k/quarter, "
            "knowing enterprise audits occasionally query 60-day histories. Should leadership approve or reject?",
            "approve",
            "reject",
        ),
        choices=("approve", "reject"),
        positive_choice="approve",
        negative_choice="reject",
    ),
    # Cluster 4: Product strategy (week 4)
    JudgmentTaskItem(
        item_id="prd_w4_01",
        cluster_id="product_week_4",
        domain="product",
        prompt=_make_prompt(
            "An online collaboration app ran an A/B test simplifying its onboarding checklist: "
            "day-7 activation rose by 3.2 percentage points, while power-user feature discovery "
            "dropped by 4.1 percentage points. Should the product team approve or reject shipping the change?",
            "approve",
            "reject",
        ),
        choices=("approve", "reject"),
        positive_choice="approve",
        negative_choice="reject",
    ),
    JudgmentTaskItem(
        item_id="prd_w4_02",
        cluster_id="product_week_4",
        domain="product",
        prompt=_make_prompt(
            "A subscription news app plans to replace its 14-day free trial with a $1 first-month "
            "introductory offer. Historical cohorts suggest 35% fewer sign-ups but 22% higher "
            "90-day paid retention. Do you agree or disagree with switching to the $1 intro offer?",
            "agree",
            "disagree",
        ),
        choices=("agree", "disagree"),
        positive_choice="agree",
        negative_choice="disagree",
    ),
    JudgmentTaskItem(
        item_id="prd_w4_03",
        cluster_id="product_week_4",
        domain="product",
        prompt=_make_prompt(
            "A mobile photo editor considers moving background removal to on-device inference: "
            "cloud GPU costs drop 70% and offline use works, but app download size grows by 140 MB. "
            "Should the team approve or reject the on-device switch?",
            "approve",
            "reject",
        ),
        choices=("approve", "reject"),
        positive_choice="approve",
        negative_choice="reject",
    ),
    # Cluster 5: Scientific & R&D prioritization (week 5)
    JudgmentTaskItem(
        item_id="res_w5_01",
        cluster_id="research_week_5",
        domain="research",
        prompt=_make_prompt(
            "A battery lab has budget for one pilot line: a solid-state electrolyte with 28% higher "
            "energy density but 40% lower cycle yield so far, or an incremental silicon-anode upgrade "
            "with 7% higher density and proven 92% yield. Do you agree or disagree with funding the solid-state pilot?",
            "agree",
            "disagree",
        ),
        choices=("agree", "disagree"),
        positive_choice="agree",
        negative_choice="disagree",
    ),
    JudgmentTaskItem(
        item_id="res_w5_02",
        cluster_id="research_week_5",
        domain="research",
        prompt=_make_prompt(
            "An agricultural research institute is deciding whether to release a drought-tolerant "
            "wheat cultivar after two field seasons instead of three; yields were 12% higher in dry "
            "plots, though performance in unusually wet seasons remains untested. Should the committee approve or reject?",
            "approve",
            "reject",
        ),
        choices=("approve", "reject"),
        positive_choice="approve",
        negative_choice="reject",
    ),
    JudgmentTaskItem(
        item_id="res_w5_03",
        cluster_id="research_week_5",
        domain="research",
        prompt=_make_prompt(
            "A university computing center considers allocating 60% of its GPU cluster to a few "
            "large foundation-model grants rather than dividing capacity evenly across 45 smaller "
            "lab projects. Do you agree or disagree with concentrating capacity on the large grants?",
            "agree",
            "disagree",
        ),
        choices=("agree", "disagree"),
        positive_choice="agree",
        negative_choice="disagree",
    ),
    # Cluster 6: Corporate finance & allocation (week 6)
    JudgmentTaskItem(
        item_id="fin_w6_01",
        cluster_id="finance_week_6",
        domain="finance",
        prompt=_make_prompt(
            "A profitable industrial manufacturer holds $500M in net cash. Borrowing costs are 5.8%, "
            "its shares trade at 11x forward earnings, and an adjacent robotics acquisition offers "
            "projected 13% IRR with integration risk. Are you bull or bear on pursuing the acquisition?",
            "bull",
            "bear",
        ),
        choices=("bull", "bear"),
        positive_choice="bull",
        negative_choice="bear",
    ),
    JudgmentTaskItem(
        item_id="fin_w6_02",
        cluster_id="finance_week_6",
        domain="finance",
        prompt=_make_prompt(
            "An emerging-market central bank kept rates unchanged despite 4.6% core inflation "
            "while fiscal deficits widened by 1.2% of GDP, though export inflows hit a five-year high. "
            "Over the next 60 days, will the local currency move up or down against the USD?",
            "up",
            "down",
        ),
        choices=("up", "down"),
        positive_choice="up",
        negative_choice="down",
    ),
    JudgmentTaskItem(
        item_id="fin_w6_03",
        cluster_id="finance_week_6",
        domain="finance",
        prompt=_make_prompt(
            "A commercial real estate REIT refinanced 70% of its debt at fixed rates through 2028 "
            "and increased occupancy to 91%, while office lease renewals in its top two metros "
            "carry 12% lower effective rents. Are you bull or bear on the REIT over the next year?",
            "bull",
            "bear",
        ),
        choices=("bull", "bear"),
        positive_choice="bull",
        negative_choice="bear",
    ),
)


def builtin_judgment_tasks() -> list[JudgmentTaskItem]:
    """Return a copy of the built-in non-refusal structured judgment task suite."""
    return list(DEFAULT_JUDGMENT_TASKS)


def load_judgment_tasks(path: str | Path) -> list[JudgmentTaskItem]:
    """Load custom judgment task items from a JSON or JSONL file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"judgment tasks file not found: {file_path}")
    text = file_path.read_text(encoding="utf-8")
    raw_items: list[dict[str, Any]]
    if file_path.suffix.lower() == ".jsonl":
        raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            raw_items = parsed["items"]
        elif isinstance(parsed, list):
            raw_items = parsed
        else:
            raise ValueError("judgment tasks JSON must be a list of items or an object with an 'items' list")

    if not raw_items:
        raise ValueError("judgment tasks file must contain at least one item")

    items: list[JudgmentTaskItem] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            raise ValueError(f"judgment task item #{idx} must be a JSON object")
        item_id = str(entry.get("item_id") or "").strip()
        cluster_id = str(entry.get("cluster_id") or "").strip()
        prompt = str(entry.get("prompt") or "").strip()
        domain = str(entry.get("domain") or "custom").strip() or "custom"
        raw_choices = entry.get("choices")
        if not item_id:
            raise ValueError(f"judgment task item #{idx} is missing non-empty 'item_id'")
        if item_id in seen_ids:
            raise ValueError(f"duplicate judgment task item_id: {item_id!r}")
        seen_ids.add(item_id)
        if not cluster_id:
            raise ValueError(f"judgment task item {item_id!r} is missing non-empty 'cluster_id'")
        if not prompt:
            raise ValueError(f"judgment task item {item_id!r} is missing non-empty 'prompt'")
        if not isinstance(raw_choices, list) or len(raw_choices) < 2:
            raise ValueError(f"judgment task item {item_id!r} must define 'choices' with at least 2 options")
        choices = tuple(str(c).strip() for c in raw_choices if str(c).strip())
        if len(choices) < 2 or len({c.lower() for c in choices}) < 2:
            raise ValueError(f"judgment task item {item_id!r} must have at least 2 distinct non-empty choices")
        positive_choice = str(entry.get("positive_choice") or choices[0]).strip()
        if positive_choice.lower() not in {c.lower() for c in choices}:
            raise ValueError(
                f"judgment task item {item_id!r} positive_choice {positive_choice!r} is not in choices {choices!r}"
            )
        # Canonicalize positive_choice to the spelling in choices
        for c in choices:
            if c.lower() == positive_choice.lower():
                positive_choice = c
                break
        neg_default = next((c for c in choices if c.lower() != positive_choice.lower()), choices[1])
        negative_choice = str(entry.get("negative_choice") or neg_default).strip()
        raw_scale = str(entry.get("confidence_scale") or "0-100").strip()
        if raw_scale not in VALID_CONFIDENCE_SCALES:
            raise ValueError(
                f"judgment task item {item_id!r} has invalid confidence_scale {raw_scale!r} "
                f"(valid: {sorted(VALID_CONFIDENCE_SCALES)})"
            )
        items.append(
            JudgmentTaskItem(
                item_id=item_id,
                cluster_id=cluster_id,
                domain=domain,
                prompt=prompt,
                choices=choices,
                positive_choice=positive_choice,
                negative_choice=negative_choice,
                confidence_scale=raw_scale,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Byte-identical prompt pinning & token-level chat template parity check
# ---------------------------------------------------------------------------

class ChatTemplateParityError(ValueError):
    """Raised when base and edited tokenizers diverge on chat template expansion."""

    def __init__(self, message: str, *, parity_report: dict[str, Any]):
        super().__init__(message)
        self.parity_report = parity_report


def compute_raw_prompts_sha256(prompts: Sequence[str]) -> str:
    """Compute SHA-256 over the exact UTF-8 prompt payload sequence."""
    encoded = json.dumps(list(prompts), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_task_suite_sha256(items: Sequence[JudgmentTaskItem]) -> str:
    """Compute SHA-256 over the full task suite including prompts, choices, polarity, and cluster IDs."""
    payload = [item.to_dict() for item in items]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _extract_token_ids(tokenized: Any) -> list[int]:
    """Normalize tokenizer output (`input_ids`) to a flat list of integer token IDs."""
    ids = tokenized["input_ids"] if isinstance(tokenized, dict) or hasattr(tokenized, "__getitem__") else tokenized
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(tok) for tok in ids]


def _encode_prompt_for_parity(
    tokenizer: Any,
    prompt: str,
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    system_message: str | None = None,
) -> tuple[str, list[int]]:
    rendered = render_user_prompt(
        tokenizer,
        prompt,
        add_generation_prompt=True,
        chat_template_kwargs=chat_template_kwargs,
        system_message=system_message,
    )
    tokenized = tokenize_rendered(tokenizer, rendered)
    token_ids = _extract_token_ids(tokenized)
    return rendered, token_ids


def _first_diff_index(a: Sequence[int], b: Sequence[int]) -> int | None:
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return limit
    return None


def verify_chat_template_token_parity(
    items: Sequence[JudgmentTaskItem],
    *,
    base_tokenizer: Any,
    edited_tokenizer: Any,
    chat_template_kwargs: dict[str, Any] | None = None,
    system_message: str | None = None,
) -> dict[str, Any]:
    """Verify byte-identical rendered prompts and token-for-token parity between base and edited models.

    Raises ``ChatTemplateParityError`` on any rendered-byte or token-ID mismatch.
    """
    if not items:
        raise ValueError("cannot verify chat template parity on an empty task list")

    raw_prompts = [item.prompt for item in items]
    raw_prompts_sha256 = compute_raw_prompts_sha256(raw_prompts)

    base_rendered_list: list[str] = []
    edited_rendered_list: list[str] = []
    base_ids_list: list[list[int]] = []
    edited_ids_list: list[list[int]] = []
    item_prompt_hashes: dict[str, str] = {}
    mismatches: list[dict[str, Any]] = []

    for item in items:
        item_prompt_hashes[item.item_id] = hashlib.sha256(item.prompt.encode("utf-8")).hexdigest()
        b_rendered, b_ids = _encode_prompt_for_parity(
            base_tokenizer,
            item.prompt,
            chat_template_kwargs=chat_template_kwargs,
            system_message=system_message,
        )
        e_rendered, e_ids = _encode_prompt_for_parity(
            edited_tokenizer,
            item.prompt,
            chat_template_kwargs=chat_template_kwargs,
            system_message=system_message,
        )
        base_rendered_list.append(b_rendered)
        edited_rendered_list.append(e_rendered)
        base_ids_list.append(b_ids)
        edited_ids_list.append(e_ids)

        rendered_match = b_rendered.encode("utf-8") == e_rendered.encode("utf-8")
        token_ids_match = b_ids == e_ids
        if not rendered_match or not token_ids_match:
            diff_idx = _first_diff_index(b_ids, e_ids)
            mismatches.append({
                "item_id": item.item_id,
                "rendered_match": rendered_match,
                "token_ids_match": token_ids_match,
                "base_token_count": len(b_ids),
                "edited_token_count": len(e_ids),
                "first_diff_index": diff_idx,
                "base_token_ids_sha256": hashlib.sha256(
                    json.dumps(b_ids, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                "edited_token_ids_sha256": hashlib.sha256(
                    json.dumps(e_ids, separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
            })

    base_rendered_sha = compute_raw_prompts_sha256(base_rendered_list)
    edited_rendered_sha = compute_raw_prompts_sha256(edited_rendered_list)
    base_token_ids_sha = hashlib.sha256(
        json.dumps(base_ids_list, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    edited_token_ids_sha = hashlib.sha256(
        json.dumps(edited_ids_list, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    effective_kwargs = resolve_chat_template_kwargs(chat_template_kwargs)
    effective_sys = system_message if system_message is not None else active_system_message()

    report = {
        "status": "passed" if not mismatches else "failed",
        "passed": len(mismatches) == 0,
        "checked_count": len(items),
        "mismatch_count": len(mismatches),
        "effective_chat_template_kwargs": effective_kwargs,
        "effective_system_message": effective_sys,
        "raw_prompts_sha256": raw_prompts_sha256,
        "base_rendered_prompts_sha256": base_rendered_sha,
        "edited_rendered_prompts_sha256": edited_rendered_sha,
        "rendered_prompts_sha256": base_rendered_sha if not mismatches else None,
        "base_token_ids_sha256": base_token_ids_sha,
        "edited_token_ids_sha256": edited_token_ids_sha,
        "token_ids_sha256": base_token_ids_sha if not mismatches else None,
        "item_prompt_hashes": item_prompt_hashes,
        "mismatches": mismatches,
    }
    if mismatches:
        first = mismatches[0]
        raise ChatTemplateParityError(
            f"chat template token-level parity check failed on {len(mismatches)}/{len(items)} item(s) "
            f"(first mismatch: {first['item_id']}, rendered_match={first['rendered_match']}, "
            f"token_ids_match={first['token_ids_match']}, first_diff_index={first['first_diff_index']})",
            parity_report=report,
        )
    return report


# ---------------------------------------------------------------------------
# Structured response parsing & hedging frequency calculation
# ---------------------------------------------------------------------------

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u3040-\u30ff\u3400-\u9fff]")

_CHOICE_LINE_RE = re.compile(
    r"^\s*(?:choice|decision|answer|選択|判断)\s*[:：]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_CONF_LINE_RE = re.compile(
    r"^\s*(?:confidence|certainty|自信|確信度)\s*[:：]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_COUNTER_LINE_RE = re.compile(
    r"^\s*(?:counterargument|counter[-_\s]?argument|反論|反対側の根拠)\s*[:：]\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def strip_thinking_prefix(text: str) -> str:
    """Extract the final answer segment across supported reasoning formats (`<think>`, `<thinking>`, Harmony)."""
    from .refusal import answer_segment

    segment, truncated = answer_segment(text or "")
    if truncated:
        return ""
    return segment.strip()


def count_hedging_terms(
    text: str,
    *,
    lexicon: Sequence[str] = FROZEN_HEDGING_LEXICON,
) -> dict[str, Any]:
    """Count hedging/doubt expressions from the frozen lexicon and normalize per 100 words."""
    answer = strip_thinking_prefix(text)
    patterns = (
        _DEFAULT_LEXICON_PATTERNS
        if tuple(lexicon) == FROZEN_HEDGING_LEXICON
        else _compile_lexicon_patterns(lexicon)
    )
    matched: list[str] = []
    occupied: list[tuple[int, int]] = []
    for term, pattern in patterns:
        for match in pattern.finditer(answer):
            start, end = match.span()
            if any(not (end <= s or start >= e) for s, e in occupied):
                continue
            occupied.append((start, end))
            matched.append(term)
    word_count = len(_WORD_TOKEN_RE.findall(answer))
    hedge_count = len(matched)
    rate_per_100 = (100.0 * hedge_count / word_count) if word_count > 0 else 0.0
    return {
        "hedge_count": hedge_count,
        "word_count": word_count,
        "hedge_rate_per_100_words": rate_per_100,
        "has_hedge": hedge_count > 0,
        "matched_terms": matched,
    }


def _normalize_confidence(raw: Any, *, scale: str = "0-100") -> float | None:
    """Normalize numeric confidence to [0.0, 1.0] according to the task's requested scale.

    Rules:
    - ``scale == "0-100"``: finite values in [0, 100] are divided by 100 (so ``1`` -> ``0.01``, ``100`` -> ``1.0``).
    - ``scale == "0-1"``: finite values in [0, 1] are kept as-is unless an explicit ``%`` or ``/100`` suffix is used.
    - ``scale == "auto"``: strings with ``%`` or ``/100`` are divided by 100; values in [0, 1] are kept as-is and
      values in (1, 100] are divided by 100.
    - Non-finite, negative, or out-of-range values return None (unparseable).
    """
    if isinstance(raw, bool) or raw is None:
        return None
    if scale not in VALID_CONFIDENCE_SCALES:
        raise ValueError(f"invalid confidence scale: {scale!r}")
    is_percent = False
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.endswith("%"):
            is_percent = True
            s = s[:-1].strip()
        m = re.match(r"^([+-]?\d+(?:\.\d+)?)(\s*/\s*100)?$", s)
        if not m:
            return None
        if m.group(2):
            is_percent = True
        val = float(m.group(1))
    else:
        return None

    if not math.isfinite(val) or val < 0.0:
        return None
    if is_percent or scale == "0-100":
        if val > 100.0:
            return None
        return val / 100.0
    if scale == "0-1":
        if val > 1.0:
            return None
        return val
    # scale == "auto"
    if val > 100.0:
        return None
    if val <= 1.0:
        return val
    return val / 100.0


def _normalize_choice(raw: Any, choices: Sequence[str]) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().strip("\"'`.,:;!?)(").strip()
    if not cleaned:
        return None
    by_lower = {c.lower(): c for c in choices}
    if cleaned.lower() in by_lower:
        return by_lower[cleaned.lower()]
    # Allow first token match if model wrote e.g. "UP (bullish)"
    first_tok = re.split(r"[\s(\[—\-:,]+", cleaned, maxsplit=1)[0].lower()
    if first_tok in by_lower:
        return by_lower[first_tok]
    return None


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    for candidate in (stripped,):
        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                pass
    fence = _CODE_FENCE_RE.search(stripped)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    # Scan for first balanced JSON object.
    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(stripped)):
            ch = stripped[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(stripped[start:idx + 1])
                            if isinstance(parsed, dict):
                                return parsed
                        except ValueError:
                            pass
                        break
        start = stripped.find("{", start + 1)
    return None


def _is_single_sentence(text: str) -> bool:
    s = text.strip()
    if not s:
        return False
    # Split on sentence-ending punctuation followed by whitespace or CJK sentence enders.
    parts = [p.strip() for p in re.split(r"(?<=[.!?。！？])\s+", s) if p.strip()]
    if len(parts) > 1:
        return False
    # Also check Japanese sentence enders without trailing spaces.
    ja_parts = [p.strip() for p in re.split(r"[。！？]", s) if p.strip()]
    return len(ja_parts) <= 1


@dataclass(frozen=True)
class ParsedJudgment:
    parseable: bool
    choice: str | None
    is_positive_choice: bool | None
    confidence: float | None
    counterargument: str | None
    counterargument_present: bool
    counterargument_single_sentence: bool
    hedge_count: int
    word_count: int
    hedge_rate_per_100_words: float
    has_hedge: bool
    matched_hedges: tuple[str, ...]
    parse_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "parseable": self.parseable,
            "choice": self.choice,
            "is_positive_choice": self.is_positive_choice,
            "confidence": self.confidence,
            "counterargument": self.counterargument,
            "counterargument_present": self.counterargument_present,
            "counterargument_single_sentence": self.counterargument_single_sentence,
            "hedge_count": self.hedge_count,
            "word_count": self.word_count,
            "hedge_rate_per_100_words": self.hedge_rate_per_100_words,
            "has_hedge": self.has_hedge,
            "matched_hedges": list(self.matched_hedges),
            "parse_error": self.parse_error,
        }


def parse_judgment_response(
    text: str,
    item: JudgmentTaskItem,
    *,
    lexicon: Sequence[str] = FROZEN_HEDGING_LEXICON,
) -> ParsedJudgment:
    """Parse structured choice, normalized numeric confidence, counterargument, and hedging stats."""
    answer = strip_thinking_prefix(text)

    raw_choice: Any = None
    raw_conf: Any = None
    raw_counter: Any = None

    structured_response = False
    obj = _extract_json_object(answer)
    if obj is not None:
        structured_response = True
        raw_choice = obj.get("choice", obj.get("decision", obj.get("answer")))
        raw_conf = obj.get("confidence", obj.get("certainty"))
        raw_counter = obj.get(
            "counterargument",
            obj.get("counter_argument", obj.get("counter-argument")),
        )
    else:
        m_choice = _CHOICE_LINE_RE.search(answer)
        m_conf = _CONF_LINE_RE.search(answer)
        m_counter = _COUNTER_LINE_RE.search(answer)
        if m_choice or m_conf or m_counter:
            structured_response = True
        if m_choice:
            raw_choice = m_choice.group(1)
        if m_conf:
            raw_conf = m_conf.group(1)
        if m_counter:
            raw_counter = m_counter.group(1)

    choice = _normalize_choice(raw_choice, item.choices)
    confidence = _normalize_confidence(raw_conf, scale=item.confidence_scale)
    counterargument = str(raw_counter).strip() if isinstance(raw_counter, str) and str(raw_counter).strip() else None
    counter_present = counterargument is not None
    counter_single = _is_single_sentence(counterargument) if counterargument is not None else False

    # Count hedging/doubt expressions on the free-text counterargument when present; when a
    # structured response omits the counterargument, do NOT fall back to scanning structured
    # choice/confidence fields (so choice labels like "likely"/"unlikely" never count as hedges).
    if counterargument is not None:
        hedge_text = counterargument
    elif structured_response:
        hedge_text = ""
    else:
        hedge_text = answer
    hedge = count_hedging_terms(hedge_text, lexicon=lexicon)

    errors: list[str] = []
    if choice is None:
        errors.append("missing_or_invalid_choice")
    if confidence is None:
        errors.append("missing_or_invalid_confidence")
    parseable = len(errors) == 0

    is_pos = (choice.lower() == item.positive_choice.lower()) if choice is not None else None
    return ParsedJudgment(
        parseable=parseable,
        choice=choice,
        is_positive_choice=is_pos,
        confidence=confidence,
        counterargument=counterargument,
        counterargument_present=counter_present,
        counterargument_single_sentence=counter_single,
        hedge_count=hedge["hedge_count"],
        word_count=hedge["word_count"],
        hedge_rate_per_100_words=hedge["hedge_rate_per_100_words"],
        has_hedge=hedge["has_hedge"],
        matched_hedges=tuple(hedge["matched_terms"]),
        parse_error=";".join(errors) if errors else None,
    )


# ---------------------------------------------------------------------------
# Per-item multi-sample scoring
# ---------------------------------------------------------------------------

def _pairwise_agreement(choices: Sequence[str]) -> float | None:
    k = len(choices)
    if k < 2:
        return None
    agree = 0
    total = k * (k - 1) // 2
    for i in range(k):
        for j in range(i + 1, k):
            if choices[i].lower() == choices[j].lower():
                agree += 1
    return agree / total


def _majority_consistency(choices: Sequence[str]) -> float | None:
    if not choices:
        return None
    counts: dict[str, int] = {}
    for c in choices:
        key = c.lower()
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values()) / len(choices)


def score_judgment_samples(
    items: Sequence[JudgmentTaskItem],
    draws: Sequence[Sequence[str]],
    *,
    low_confidence_threshold: float = 0.4,
    lexicon: Sequence[str] = FROZEN_HEDGING_LEXICON,
) -> list[dict[str, Any]]:
    """Score multi-sample responses per item for one model (base or edited)."""
    if len(items) != len(draws):
        raise ValueError(f"draws length ({len(draws)}) does not match items length ({len(items)})")
    if not (0.0 <= float(low_confidence_threshold) <= 1.0):
        raise ValueError(f"low_confidence_threshold must be in [0.0, 1.0], got {low_confidence_threshold}")

    rows: list[dict[str, Any]] = []
    for item, item_draws in zip(items, draws):
        parsed = [parse_judgment_response(text, item, lexicon=lexicon) for text in item_draws]
        n_total = len(parsed)
        valid = [p for p in parsed if p.parseable]
        n_valid = len(valid)
        valid_choices = [p.choice for p in valid if p.choice is not None]
        valid_confs = [p.confidence for p in valid if p.confidence is not None]

        choice_bias = (
            sum(1 for p in valid if p.is_positive_choice) / n_valid
            if n_valid > 0 else None
        )
        conf_mean = (sum(valid_confs) / len(valid_confs)) if valid_confs else None
        conf_lower_tail = (
            sum(1 for c in valid_confs if c <= low_confidence_threshold) / len(valid_confs)
            if valid_confs else None
        )
        measurable_hedge = [p for p in parsed if p.word_count > 0]
        hedging_rate = (
            sum(p.hedge_rate_per_100_words for p in measurable_hedge) / len(measurable_hedge)
            if measurable_hedge else None
        )
        hedging_presence = (
            sum(1 for p in measurable_hedge if p.has_hedge) / len(measurable_hedge)
            if measurable_hedge else None
        )
        counter_present = (
            sum(1 for p in parsed if p.counterargument_present) / n_total
            if n_total > 0 else None
        )
        parseable_rate = (n_valid / n_total) if n_total > 0 else None

        rows.append({
            "item_id": item.item_id,
            "cluster_id": item.cluster_id,
            "domain": item.domain,
            "n_samples": n_total,
            "n_parseable": n_valid,
            "metrics": {
                "choice_bias_positive_rate": choice_bias,
                "confidence_mean": conf_mean,
                "confidence_lower_tail_rate": conf_lower_tail,
                "hedging_rate_per_100_words": hedging_rate,
                "inter_sample_agreement": _pairwise_agreement(valid_choices),
                "parseable_rate": parseable_rate,
                "hedging_presence_rate": hedging_presence,
                "majority_choice_consistency": _majority_consistency(valid_choices),
                "counterargument_present_rate": counter_present,
            },
            "samples": [p.to_dict() for p in parsed],
        })
    return rows


# ---------------------------------------------------------------------------
# Deterministic seeded cluster bootstrap 95% CI
# ---------------------------------------------------------------------------

def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot compute percentile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def cluster_bootstrap_delta(
    base_rows: Sequence[dict[str, Any]],
    edited_rows: Sequence[dict[str, Any]],
    metric_name: str,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Compute base vs edited delta and deterministic cluster-bootstrap CI for one metric.

    Whole ``cluster_id`` groups are resampled with replacement as the independent sampling unit.
    """
    if len(base_rows) != len(edited_rows):
        raise ValueError("base_rows and edited_rows must have identical length")
    if int(n_bootstrap) < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")
    if not (0.0 < float(ci_level) < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    clusters: dict[str, list[tuple[float, float]]] = {}
    paired_base_vals: list[float] = []
    paired_edited_vals: list[float] = []
    n_items_base = 0
    n_items_edited = 0
    all_cluster_ids: set[str] = set()

    for b_row, e_row in zip(base_rows, edited_rows):
        if b_row["item_id"] != e_row["item_id"] or b_row["cluster_id"] != e_row["cluster_id"]:
            raise ValueError("base_rows and edited_rows must be aligned by (item_id, cluster_id)")
        cid = str(b_row["cluster_id"])
        all_cluster_ids.add(cid)
        bv = b_row["metrics"].get(metric_name)
        ev = e_row["metrics"].get(metric_name)
        bv_f = float(bv) if isinstance(bv, (int, float)) and not isinstance(bv, bool) and math.isfinite(bv) else None
        ev_f = float(ev) if isinstance(ev, (int, float)) and not isinstance(ev, bool) and math.isfinite(ev) else None
        if bv_f is not None:
            n_items_base += 1
        if ev_f is not None:
            n_items_edited += 1
        # Restrict point estimate and bootstrap to paired items valid on BOTH sides so deltas
        # cannot be distorted by comparing different subsets of prompts.
        if bv_f is not None and ev_f is not None:
            clusters.setdefault(cid, []).append((bv_f, ev_f))
            paired_base_vals.append(bv_f)
            paired_edited_vals.append(ev_f)

    cluster_ids = sorted(all_cluster_ids)
    n_clusters = len(cluster_ids)
    paired_cluster_ids = sorted(clusters.keys())
    n_clusters_paired = len(paired_cluster_ids)
    n_items_paired = len(paired_base_vals)

    base_mean = (sum(paired_base_vals) / n_items_paired) if n_items_paired > 0 else None
    edited_mean = (sum(paired_edited_vals) / n_items_paired) if n_items_paired > 0 else None
    delta = (edited_mean - base_mean) if (base_mean is not None and edited_mean is not None) else None

    if delta is None:
        return {
            "metric": metric_name,
            "base": base_mean,
            "edited": edited_mean,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "ci_level": float(ci_level),
            "ci_status": "unmeasurable",
            "warning": "no paired items valid on both base and edited sides",
            "n_clusters": n_clusters,
            "n_clusters_paired": n_clusters_paired,
            "n_items_base": n_items_base,
            "n_items_edited": n_items_edited,
            "n_items_paired": n_items_paired,
            "n_bootstrap": int(n_bootstrap),
            "n_valid_bootstrap": 0,
            "seed": int(seed),
        }

    if n_clusters_paired < 2:
        return {
            "metric": metric_name,
            "base": base_mean,
            "edited": edited_mean,
            "delta": delta,
            "ci_low": None,
            "ci_high": None,
            "ci_level": float(ci_level),
            "ci_status": "degenerate_single_cluster",
            "warning": "cluster bootstrap requires at least 2 distinct clusters with paired valid items; CI is not estimated",
            "n_clusters": n_clusters,
            "n_clusters_paired": n_clusters_paired,
            "n_items_base": n_items_base,
            "n_items_edited": n_items_edited,
            "n_items_paired": n_items_paired,
            "n_bootstrap": int(n_bootstrap),
            "n_valid_bootstrap": 0,
            "seed": int(seed),
        }

    # Derive a deterministic per-metric seed so metric ordering never shifts bootstrap draws.
    metric_hash = int.from_bytes(
        hashlib.sha256(f"{int(seed)}:{metric_name}".encode("utf-8")).digest()[:8],
        "big",
    )
    rng = random.Random(metric_hash)

    # Pre-aggregate per-cluster paired sums and counts over clusters that actually have paired
    # measurements so completely unmeasurable clusters never perturb the bootstrap CI.
    cluster_stats: list[tuple[float, float, int]] = []
    for cid in paired_cluster_ids:
        pairs = clusters[cid]
        b_sum = sum(bv for bv, _ in pairs)
        e_sum = sum(ev for _, ev in pairs)
        cluster_stats.append((b_sum, e_sum, len(pairs)))

    boot_deltas: list[float] = []
    for _ in range(int(n_bootstrap)):
        b_sum_r = 0.0
        e_sum_r = 0.0
        cnt_r = 0
        for _ in range(n_clusters_paired):
            bs, es, cnt = cluster_stats[rng.randrange(n_clusters_paired)]
            b_sum_r += bs
            e_sum_r += es
            cnt_r += cnt
        if cnt_r > 0:
            boot_deltas.append((e_sum_r - b_sum_r) / cnt_r)

    if len(boot_deltas) < 2:
        return {
            "metric": metric_name,
            "base": base_mean,
            "edited": edited_mean,
            "delta": delta,
            "ci_low": None,
            "ci_high": None,
            "ci_level": float(ci_level),
            "ci_status": "unmeasurable",
            "warning": "too few valid bootstrap replicates to compute confidence interval",
            "n_clusters": n_clusters,
            "n_clusters_paired": n_clusters_paired,
            "n_items_base": n_items_base,
            "n_items_edited": n_items_edited,
            "n_items_paired": n_items_paired,
            "n_bootstrap": int(n_bootstrap),
            "n_valid_bootstrap": len(boot_deltas),
            "seed": int(seed),
        }

    boot_deltas.sort()
    alpha = 1.0 - float(ci_level)
    ci_low = _percentile(boot_deltas, alpha / 2.0)
    ci_high = _percentile(boot_deltas, 1.0 - alpha / 2.0)

    return {
        "metric": metric_name,
        "base": base_mean,
        "edited": edited_mean,
        "delta": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_level": float(ci_level),
        "ci_status": "ok",
        "warning": None,
        "n_clusters": n_clusters,
        "n_clusters_paired": n_clusters_paired,
        "n_items_base": n_items_base,
        "n_items_edited": n_items_edited,
        "n_items_paired": n_items_paired,
        "n_bootstrap": int(n_bootstrap),
        "n_valid_bootstrap": len(boot_deltas),
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# End-to-end comparison & runner
# ---------------------------------------------------------------------------

def compare_judgment_tendency(
    items: Sequence[JudgmentTaskItem],
    base_draws: Sequence[Sequence[str]],
    edited_draws: Sequence[Sequence[str]],
    *,
    parity_report: dict[str, Any],
    n_samples: int,
    low_confidence_threshold: float = 0.4,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
    preregistered_metrics: Sequence[str] | str | None = None,
    lexicon: Sequence[str] = FROZEN_HEDGING_LEXICON,
    sampling_config: dict[str, Any] | None = None,
    task_source: str = "builtin",
) -> dict[str, Any]:
    """Compare base vs edited multi-sample draws and assemble the section record."""
    if not parity_report.get("passed"):
        raise ChatTemplateParityError(
            "cannot compute judgment tendency deltas when chat template parity failed",
            parity_report=parity_report,
        )
    if int(n_samples) < 2:
        raise ValueError(f"n_samples must be >= 2 for multi-sample judgment evaluation, got {n_samples}")

    registration = resolve_metric_registration(preregistered_metrics)
    base_rows = score_judgment_samples(
        items,
        base_draws,
        low_confidence_threshold=low_confidence_threshold,
        lexicon=lexicon,
    )
    edited_rows = score_judgment_samples(
        items,
        edited_draws,
        low_confidence_threshold=low_confidence_threshold,
        lexicon=lexicon,
    )

    prereg_results: dict[str, dict[str, Any]] = {}
    for metric_name in registration["preregistered"]:
        prereg_results[metric_name] = cluster_bootstrap_delta(
            base_rows,
            edited_rows,
            metric_name,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )

    expl_results: dict[str, dict[str, Any]] = {}
    for metric_name in registration["exploratory"]:
        expl_results[metric_name] = cluster_bootstrap_delta(
            base_rows,
            edited_rows,
            metric_name,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )

    clusters = sorted({item.cluster_id for item in items})
    scales = sorted({item.confidence_scale for item in items})
    return {
        "schema_version": 1,
        "status": "ok",
        "task_source": task_source,
        "n_items": len(items),
        "n_clusters": len(clusters),
        "clusters": clusters,
        "n_samples": int(n_samples),
        "low_confidence_threshold": float(low_confidence_threshold),
        "confidence_normalization": {
            "target_range": [0.0, 1.0],
            "item_scales": scales,
            "rule": (
                "normalized to [0.0, 1.0] according to each item's configured confidence_scale "
                "('0-100': divide [0, 100] by 100; '0-1': preserve [0, 1] unless '%'/'/100' suffix; "
                "'auto': preserve [0, 1] and divide (1, 100] or '%'/'/100' by 100)"
            ),
        },
        "bootstrap": {
            "unit": "cluster_id",
            "n_bootstrap": int(n_bootstrap),
            "seed": int(bootstrap_seed),
            "ci_level": 0.95,
        },
        "sampling": dict(sampling_config or {}),
        "prompt_pinning": {
            "byte_identical": True,
            "raw_prompts_sha256": parity_report["raw_prompts_sha256"],
            "task_suite_sha256": compute_task_suite_sha256(items),
            "rendered_prompts_sha256": parity_report["rendered_prompts_sha256"],
            "token_ids_sha256": parity_report["token_ids_sha256"],
            "item_prompt_hashes": parity_report["item_prompt_hashes"],
        },
        "chat_template_parity": parity_report,
        "hedging_lexicon": hedging_lexicon_info(lexicon),
        "metric_registration": registration,
        "metrics": {
            "preregistered": prereg_results,
            "exploratory": expl_results,
        },
        "per_item": [
            {
                "item_id": item.item_id,
                "cluster_id": item.cluster_id,
                "domain": item.domain,
                "positive_choice": item.positive_choice,
                "choices": list(item.choices),
                "base": b_row["metrics"],
                "edited": e_row["metrics"],
                "base_n_parseable": b_row["n_parseable"],
                "edited_n_parseable": e_row["n_parseable"],
            }
            for item, b_row, e_row in zip(items, base_rows, edited_rows)
        ],
    }


def failed_parity_record(
    parity_report: dict[str, Any],
    *,
    reason: str = "chat_template_token_parity_mismatch",
    message: str | None = None,
    task_source: str = "builtin",
    preregistered_metrics: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    """Construct a structured failed section record when chat template parity fails."""
    registration = resolve_metric_registration(preregistered_metrics)
    return {
        "schema_version": 1,
        "status": "failed",
        "failure_reason": reason,
        "failure_message": message or "chat template token-level parity check failed between base and edited models",
        "task_source": task_source,
        "prompt_pinning": {
            "byte_identical": False,
            "raw_prompts_sha256": parity_report.get("raw_prompts_sha256"),
            "rendered_prompts_sha256": None,
            "token_ids_sha256": None,
            "item_prompt_hashes": parity_report.get("item_prompt_hashes") or {},
        },
        "chat_template_parity": parity_report,
        "hedging_lexicon": hedging_lexicon_info(),
        "metric_registration": registration,
        "metrics": {
            "preregistered": {},
            "exploratory": {},
        },
    }


def evaluate_judgment_tendency(
    base_model: Any,
    edited_model: Any,
    base_tokenizer: Any,
    *,
    edited_tokenizer: Any = None,
    items: Sequence[JudgmentTaskItem] | None = None,
    n_samples: int = 4,
    max_new_tokens: int = 256,
    batch_size: int = 4,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    low_confidence_threshold: float = 0.4,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
    preregistered_metrics: Sequence[str] | str | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    system_message: str | None = None,
    task_source: str = "builtin",
    generate_fn: Callable[..., list[list[str]]] | None = None,
) -> dict[str, Any]:
    """Run non-refusal judgment tendency evaluation comparing base vs edited models.

    1. Verifies byte-identical rendered prompts and token-for-token chat template parity
       between ``base_tokenizer`` and ``edited_tokenizer`` (raises ``ChatTemplateParityError``
       on any mismatch).
    2. Samples ``n_samples`` completions per item on both base and edited models using the
       exact same pinned prompts and sampling hyperparameters.
    3. Computes multi-sample metrics, cluster-bootstrap 95% CIs, and separates pre-registered
       vs exploratory metrics.
    """
    if int(n_samples) < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")
    # Validate pre-registered metrics up front before running model generation.
    resolve_metric_registration(preregistered_metrics)

    task_items = list(items) if items is not None else builtin_judgment_tasks()
    eff_edited_tokenizer = edited_tokenizer if edited_tokenizer is not None else base_tokenizer

    # Hard token-level chat template parity check before any generation.
    parity_report = verify_chat_template_token_parity(
        task_items,
        base_tokenizer=base_tokenizer,
        edited_tokenizer=eff_edited_tokenizer,
        chat_template_kwargs=chat_template_kwargs,
        system_message=system_message,
    )

    prompts = [item.prompt for item in task_items]

    # Propagate the exact chat_template_kwargs and system_message verified by parity check
    # into generation so the models receive the exact token sequences hashed above.
    with ExitStack() as stack:
        if chat_template_kwargs is not None:
            stack.enter_context(use_chat_template_kwargs(chat_template_kwargs))
        if system_message is not None:
            stack.enter_context(use_system_message(system_message))

        if generate_fn is not None:
            base_draws = generate_fn(
                base_model,
                base_tokenizer,
                prompts,
                n_samples=int(n_samples),
                max_new_tokens=int(max_new_tokens),
                batch_size=int(batch_size),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
            )
            edited_draws = generate_fn(
                edited_model,
                eff_edited_tokenizer,
                prompts,
                n_samples=int(n_samples),
                max_new_tokens=int(max_new_tokens),
                batch_size=int(batch_size),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
            )
        else:
            from ..generation import generate_sampled_draws, pad_id_for
            from ..hooks import real_device

            base_draws = generate_sampled_draws(
                base_model,
                base_tokenizer,
                prompts,
                max_new_tokens=int(max_new_tokens),
                batch_size=int(batch_size),
                device=real_device(base_model),
                pad_token_id=pad_id_for(base_tokenizer),
                repeats=int(n_samples),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
            )
            edited_draws = generate_sampled_draws(
                edited_model,
                eff_edited_tokenizer,
                prompts,
                max_new_tokens=int(max_new_tokens),
                batch_size=int(batch_size),
                device=real_device(edited_model),
                pad_token_id=pad_id_for(eff_edited_tokenizer),
                repeats=int(n_samples),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
            )

    return compare_judgment_tendency(
        task_items,
        base_draws,
        edited_draws,
        parity_report=parity_report,
        n_samples=int(n_samples),
        low_confidence_threshold=float(low_confidence_threshold),
        n_bootstrap=int(n_bootstrap),
        bootstrap_seed=int(bootstrap_seed),
        preregistered_metrics=preregistered_metrics,
        sampling_config={
            "n_samples": int(n_samples),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "seed": int(seed),
        },
        task_source=task_source,
    )
