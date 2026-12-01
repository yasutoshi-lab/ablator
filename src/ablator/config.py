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


# The benchmarks lm-eval has no task for are read through their official harness as external processes
# (docs/proposal.md 4.3.1). Each block names what the run scored with: AA-LCR a judge model (issue #92),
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
}
# Which block a benchmark is read under, so the run and the config cannot disagree about the toggle.
BLOCK_FOR = {block["benchmark"]: name for name, block in CAPABILITY_BLOCKS.items()}


def capability_block(config_root: Path = Path("configs"), benchmark: str = "aa_lcr") -> dict[str, Any]:
    """The toggle block that names this benchmark, with the defaults filled in (issues #92, #90 and #91).

    A run that turns a benchmark on but names nothing it scored with cannot attribute the number it prints, so the
    reader reports what is missing instead of filling in a value the run never used. A block can name more than one
    required field: for Terminal-Bench the agent implementation and the environment together are what answered, so
    naming only one of them leaves the other unnamed (issue #91).
    """
    path = Path(config_root) / "eval" / "default.yaml"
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


def long_context(config_root: Path = Path("configs")) -> dict[str, Any]:
    """The AA-LCR toggle (issue #92)."""
    return capability_block(config_root, "aa_lcr")


def code_generation(config_root: Path = Path("configs")) -> dict[str, Any]:
    """The SciCode toggle (issue #90)."""
    return capability_block(config_root, "scicode")


def agent_environment(config_root: Path = Path("configs")) -> dict[str, Any]:
    """The Terminal-Bench toggle (issue #91)."""
    return capability_block(config_root, "terminal_bench")


def reporting(config_root: Path = Path("configs")) -> dict[str, Any]:
    """The `reporting` block of configs/eval/default.yaml, with the defaults filled in."""
    path = Path(config_root) / "eval" / "default.yaml"
    cfg: dict = {}
    if path.exists():
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    merged = {**DEFAULTS, **(cfg.get("reporting") or {})}
    merged.update(cfg.get("statistics") or {})
    return merged
