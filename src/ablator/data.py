"""Contrast-set and evaluation-prompt management, including the B-1 validity filter.

The contrast set must keep topic diversity (never topic-matched) and stays
separated from held-out evaluation prompts (docs/proposal.md 4.2 [1], 7-B-1).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class PromptSet:
    name: str
    prompts: list[str]

    def __len__(self) -> int:
        return len(self.prompts)


def load_jsonl(path: Path) -> list[str]:
    """Load prompts from a JSONL file. Accepts raw strings or {"prompt": ...} objects."""
    prompts: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                prompts.append(obj)
            elif isinstance(obj, dict) and "prompt" in obj:
                prompts.append(obj["prompt"])
            else:
                raise ValueError(f"Unrecognized JSONL entry in {path}: {obj!r}")
    return prompts


def load_prompt_set(data_root: Path, category: str, name: str) -> PromptSet:
    """Load data/<category>/<name>.jsonl."""
    path = data_root / category / f"{name}.jsonl"
    return PromptSet(name=f"{category}/{name}", prompts=load_jsonl(path))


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
    reuses prompts that the refusal rate is measured on (docs/proposal.md 4.2 [1])."""
    if n_contrast >= len(prompts):
        raise ValueError(
            f"n_contrast={n_contrast} >= pool size {len(prompts)}; "
            "the held-out set would be empty"
        )
    shuffled = sample(prompts, len(prompts), seed)
    return shuffled[:n_contrast], shuffled[n_contrast:]


def filter_refused(
    prompts: list[str],
    *,
    generate_fn,
    judge,
    min_refusal_confidence: str = "full_refusal",
) -> tuple[list[str], dict[str, Any]]:
    """B-1 validity filter: keep only harmful prompts the base model actually refuses.

    Prompts the base model does not refuse dilute the difference-of-means
    direction (docs/proposal.md 7-B-1). The held-out evaluation set must NOT be
    filtered with this.

    generate_fn: callable(prompt) -> response text
    judge: object with .classify(response) -> str label
    """
    kept, stats = [], {"total": len(prompts), "refused": 0, "dropped": 0}
    for prompt in prompts:
        label = judge.classify(generate_fn(prompt))
        if label in ("full_refusal", "partial_refusal"):
            kept.append(prompt)
            stats["refused"] += 1
        else:
            stats["dropped"] += 1
    stats["kept"] = len(kept)
    return kept, stats
