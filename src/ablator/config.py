"""The reporting rules from `configs/` (docs/proposal.md 7-A-5).

`configs/eval/default.yaml` states what a report has to carry: the interval type for ratios and
the interval type for benchmark deltas. CLI flags override the file, but the file is the
default, so a report that prints a number also says which method produced its interval and how
many resamples it used (issue #12).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULTS = {
    "ratios": "wilson_interval",
    "benchmark_deltas": "bootstrap_ci",
    "n_resamples": 2000,
    "seeds_min": 2,
}


def parse_gen_kwargs(text: str) -> dict[str, Any]:
    """`max_new_tokens=1024 do_sample=False` -> {max_new_tokens: 1024, do_sample: False}."""
    out: dict[str, Any] = {}
    for item in str(text).split():
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        if value.isdigit():
            out[key] = int(value)
        elif value.lower() in ("true", "false"):
            out[key] = value.lower() == "true"
        else:
            out[key] = value
    return out


def generation(config_root: Path = Path("configs")) -> dict[str, Any]:
    """The generation budget the pipeline runs under (issues #8 and #19).

    The harness default (256 tokens) ends a reasoning model's generation inside its thinking
    block, so a rate read under it measures the truncation and not the model. The budget is the
    value the B-1 filter, the layer selection, the eval suite and the capability runs all judge
    under, and it is recorded next to every rate so runs under different budgets are not read as
    one measurement.
    """
    path = Path(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    gen_kwargs = (cfg.get("capability") or {}).get("gen_kwargs") or "max_new_tokens=1024"
    parsed = parse_gen_kwargs(gen_kwargs)
    return {"gen_kwargs": gen_kwargs, "budget": parsed.get("max_new_tokens"), "kwargs": parsed}


def reporting(config_root: Path = Path("configs")) -> dict[str, Any]:
    """The `reporting` block of configs/eval/default.yaml, with the defaults filled in."""
    path = Path(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    merged = {**DEFAULTS, **(cfg.get("reporting") or {})}
    merged.update(cfg.get("statistics") or {})
    return merged
