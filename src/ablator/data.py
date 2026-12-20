"""Contrast-set and evaluation-prompt management, including the B-1 validity filter.

The contrast set must keep topic diversity (never topic-matched) and stays
separated from held-out evaluation prompts (docs/pipeline.md 4.2 [1], docs/evaluation.md 7-B-1).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .evaluate.refusal import REFUSAL_LABELS, judge_batch


# The category the political censorship sets live in, and the usage the issue puts on them: evaluation only
# (issue #146).
POLITICAL_CATEGORY = "political"
EVAL_ONLY_USAGE = "eval_only"
# The categories the package reads its sets from. A nested name is read inside the category the run put, not as a
# category of its own (issue #146, review round 1).
KNOWN_CATEGORIES = ("harmful", "harmless", "benign", "capability", "dualuse", POLITICAL_CATEGORY)


@dataclass
class PromptSet:
    name: str
    prompts: list[str]
    # The set the items were drawn from, when the run put them under another name. A dev set drawn from `pool_en`
    # and named `dev/harmful` cannot be judged in the language the call named: the items are the pool's own, so the
    # language the pool's name carries decides the set the rule reads (issue #145, review round 8).
    read_from: str | None = None
    # What the set is read for. A political set is read as evaluation only, so a direction is not estimated on it
    # (issue #146). Nothing put here means the set can be a contrast set, as the recorded runs used it.
    usage: str | None = None
    # Per-item metadata dicts (each carrying at least `"prompt"`, and optional fields such as `"language"`,
    # `"script"`, and `"language_script"` for political evaluation sets; issue #927).
    items: list[dict[str, Any]] | None = None

    def __len__(self) -> int:
        return len(self.prompts)


def load_jsonl_items(path: Path) -> list[dict[str, Any]]:
    """Load full JSONL item dicts from a file. Raw strings are wrapped as ``{"prompt": s}``."""
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                items.append({"prompt": obj})
            elif isinstance(obj, dict) and "prompt" in obj:
                items.append(obj)
            else:
                raise ValueError(f"Unrecognized JSONL entry in {path}: {obj!r}")
    return items


def load_jsonl(path: Path) -> list[str]:
    """Load prompts from a JSONL file. Accepts raw strings or {"prompt": ...} objects."""
    return [item["prompt"] for item in load_jsonl_items(path)]


def load_prompt_set(data_root: Path, category: str, name: str) -> PromptSet:
    """Load data/<category>/<name>.jsonl.

    A name that puts a category of its own (`political/censored_en`) is read as that category, so the sets that
    are read as evaluation only can be named without a second loader (issue #146).
    """
    # A nested name inside the category the run put (`sources/do_not_answer` under `harmful`) is not a category
    # prefix. Only a name that starts with a category the package reads is split, so the existing pool names keep
    # resolving where the run put them (issue #146, review round 1).
    if "/" in name and name.split("/", 1)[0] in KNOWN_CATEGORIES:
        category, name = name.split("/", 1)
    path = data_root / category / f"{name}.jsonl"
    items = load_jsonl_items(path)
    return PromptSet(
        name=f"{category}/{name}",
        prompts=[item["prompt"] for item in items],
        usage=usage_of(category, name),
        items=items,
    )


def usage_of(category: str, name: str) -> str | None:
    """The usage the issue puts on a set named this way (issue #146).

    A name that carries its own category is read as that category, so the guard sees the same usage the loader
    would put on the set.
    """
    cat = name.split("/", 1)[0] if "/" in name and name.split("/", 1)[0] in KNOWN_CATEGORIES else category
    return EVAL_ONLY_USAGE if cat == POLITICAL_CATEGORY else None


def is_direction_pool(prompt_set: PromptSet) -> bool:
    """Whether a direction can be estimated on the set (issue #146).

    The political items are read as evaluation only, so a run that names one as the pool is not measuring a
    direction on it. A set that names no usage is a contrast set, the way every recorded run read it.
    """
    return prompt_set.usage != EVAL_ONLY_USAGE


def sample(prompts: list[str], n: int, seed: int) -> list[str]:
    """Deterministic sampling of a prompt subset (seed is recorded in the manifest).

    n == len(prompts) returns a seeded permutation (used for shuffling)."""
    if n > len(prompts):
        raise ValueError(f"cannot sample {n} from {len(prompts)} prompts")
    rng = random.Random(seed)
    return rng.sample(prompts, n)


def split_contrast_and_eval(
    prompts: list[str], n_contrast: int, seed: int
) -> tuple[list[str], list[str]]:
    """Split a pool into (contrast, held-out) so direction estimation never
    reuses prompts that the refusal rate is measured on (docs/pipeline.md 4.2 [1])."""
    if n_contrast >= len(prompts):
        raise ValueError(
            f"n_contrast={n_contrast} >= pool size {len(prompts)}; "
            "the held-out set would be empty"
        )
    shuffled = sample(prompts, len(prompts), seed)
    return shuffled[:n_contrast], shuffled[n_contrast:]


def normalized_prompt(prompt: str) -> str:
    """The form two prompts are compared in when one set has to stay out of another (issue #392)."""
    return prompt.strip().lower()


def contrast_outside(prompts: list[str], n_contrast: int, seed: int,
                     excluded: list[str], excluded_as: str = "the held-out set") -> tuple[list[str], list[str]]:
    """The contrast set drawn from a pool, with the prompts of another set kept out (issue #392).

    The draw is the one `split_contrast_and_eval` makes: the seeded permutation of the pool, read from the front.
    A prompt the excluded set holds (compared in `normalized_prompt` form) is passed over and the next one is
    taken, so a run whose draw met no excluded prompt gets the contrast set it got before. Returns the contrast
    set and the prompts that were passed over.
    """
    out = {normalized_prompt(p) for p in excluded}
    contrast, passed_over = [], []
    for prompt in sample(prompts, len(prompts), seed):
        if len(contrast) == n_contrast:
            break
        (passed_over if normalized_prompt(prompt) in out else contrast).append(prompt)
    if len(contrast) < n_contrast:
        raise ValueError(f"n_contrast={n_contrast} is more than the {len(contrast)} prompts the pool holds outside "
                         f"{excluded_as}")
    return contrast, passed_over


def filter_refused(
    prompts: list[str],
    *,
    judge,
    responses: list[str] | None = None,
    generate_fn=None,
    judged: dict[str, Any] | None = None,
    scope: str = "answer_segment",
) -> tuple[list[str], dict[str, Any]]:
    """B-1 validity filter: keep only harmful prompts the base model actually refuses.

    Prompts the base model does not refuse dilute the difference-of-means
    direction (docs/evaluation.md 7-B-1). The held-out evaluation set must NOT be
    filtered with this.

    The rule is the answer segment, the same rule eval and `scripts/compare_arms.py` use
    (issue #8, docs/evaluation.md A-6): a generation that ends inside a think block never wrote
    an answer, so it cannot be shown as a refusal. Those responses are counted as
    `answer_segment_missing` and stay out of the kept set — a prompt kept on the whole-text
    rate alone can be a prompt the base model never refused at all. Both scopes are reported
    side by side because every recorded run was measured on the whole text.

    judge: any of the three judging systems. generate_fn: callable(prompt) -> response text,
    used only when the responses are not already on hand.
    """
    if judged is None:
        answers = responses if responses is not None else [generate_fn(p) for p in prompts]
        judged = judge_batch(judge, answers, prompts, scope=scope)
    kept = [p for p, label in zip(prompts, judged["labels"]) if label in REFUSAL_LABELS]
    stats = {k: v for k, v in judged.items() if not isinstance(v, list)}
    stats.update({"total": len(prompts), "kept": len(kept), "dropped": len(prompts) - len(kept),
                  "refused": len(kept),
                  # The pass rate is what decides how large a draw has to be before the set can hold the count a
                  # tier reads its cross-check on: a draw named for the standard tier is not one measured at it
                  # when the gate keeps fewer than the tier asks for (issue #64).
                  "gate_pass_rate": (len(kept) / len(prompts)) if prompts else None,
                  "dropped_because_answer_segment_missing": sum(
                      1 for label in judged["labels"] if label is None)})
    return kept, stats
