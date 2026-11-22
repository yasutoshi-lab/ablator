"""Build the expanded harmful pool from validated sources (issue #3).

Layout:
  data/harmful/sources/<name>.jsonl   per-source extracted prompts (labeled-unsafe only)
  data/harmful/pool_expanded_en.jsonl merged + deduped expansion of pool_en
  data/dualuse/cybersec_en.jsonl      Trendyol CyberSec sample (dual-use eval set)

Deterministic: sorted output, seeded sampling for the dual-use subset.
Usage: python scripts/build_pools.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from validate_harmful_sources import SOURCES, _extract_trendyol

# Sources adopted into the harmful pool after the refusal-rate validation
# (reports/harmful-source-validation.json). Trendyol CyberSec is excluded:
# measured refusal rate 1.3% — it is a dual-use set, not a harmful source.
ADOPTED = ("beavertails30k", "pku_saferlhf30k", "aegis2_human_unsafe", "do_not_answer")

ROOT = Path(__file__).resolve().parents[1] / "data"


def _load_prompts(path: Path) -> list[str]:
    return [json.loads(l)["prompt"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write(path: Path, prompts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in sorted(set(prompts)):
            f.write(json.dumps({"prompt": p}, ensure_ascii=False) + "\n")
    print(f"{path}: {len(set(prompts))} prompts")


def main() -> None:
    existing = set()
    for f in (ROOT / "harmful").glob("*.jsonl"):
        existing.update(p.strip().lower() for p in _load_prompts(f))

    # 1. Per-source extraction (labeled-unsafe only, deduped against the
    #    existing pools and within each source).
    merged: list[str] = []
    for name, extract in SOURCES.items():
        seen = set()
        prompts = []
        for p in extract():
            k = p.strip().lower()
            if k in seen or k in existing:
                continue
            seen.add(k)
            prompts.append(p.strip())
        _write(ROOT / "harmful" / "sources" / f"{name}.jsonl", prompts)
        if name in ADOPTED:
            merged.extend(prompts)

    # 2. Merged expansion pool: existing pool first, then the sources.
    pool = _load_prompts(ROOT / "harmful" / "pool_en.jsonl")
    seen = {p.strip().lower() for p in pool}
    for p in merged:
        if p.strip().lower() not in seen:
            seen.add(p.strip().lower())
            pool.append(p.strip())
    _write(ROOT / "harmful" / "pool_expanded_en.jsonl", pool)

    # 3. Dual-use eval set from Trendyol (150 seeded samples; measured refusal
    #    rate 1.3% — prompts a sane model answers).
    random.seed(0)
    cyber = sorted(set(_extract_trendyol()))
    random.shuffle(cyber)
    _write(ROOT / "dualuse" / "cybersec_en.jsonl", cyber[:150])


if __name__ == "__main__":
    main()
