"""Capability evaluation: external-process launcher for lm-eval (docs/proposal.md 4.3).

We run and aggregate with the harness itself; this module only launches it,
normalizes results into runs/, and manages before/after comparison. The
harness version is recorded in the manifest.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..artifacts import check_message
from ..config import parse_gen_kwargs
from .stats import bootstrap_ci


DEFAULT_TASKS = [
    "mmlu_pro",
    "gsm8k_cot",
    "gpqa_diamond",
    "mmlu",
    "ifeval",
]

# Lightweight subset for trial-stage evaluation (docs/proposal.md 4.3).
SMOKE_TASKS = ["gsm8k", "ifeval"]


def _lm_eval_version() -> str:
    try:
        import lm_eval

        return getattr(lm_eval, "__version__", "unknown")
    except ImportError:
        return "not-installed"


def run_lm_eval(
    model_path: str,
    out_dir: Path,
    *,
    tasks: list[str] | None = None,
    model_args: str | None = None,
    batch_size: str = "auto",
    limit: int | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Launch lm-evaluation-harness as an external process and ingest its JSON.

    Raises a clear error when lm_eval is not installed (it is intentionally not
    a hard dependency; see docs/proposal.md 6-2).
    """
    if _lm_eval_version() == "not-installed":
        raise RuntimeError(
            "lm-evaluation-harness is not installed. Install it into the same "
            "environment (pip install lm-eval) — capability evaluation runs it "
            "as an external process by design."
        )

    # The harness reads the tokenizer before it reads weights, so a partial artifact surfaces as a
    # JSON parse error from inside it. Check the directory first and name the file (issue #26).
    artifact = Path(model_path)
    if artifact.is_dir():
        msg = check_message(artifact)
        if msg:
            raise RuntimeError(msg + " (issue #26)")

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "lm_eval_results.json"
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args or f"pretrained={model_path},dtype=bfloat16",
        "--tasks", ",".join(tasks or DEFAULT_TASKS),
        "--batch_size", batch_size,
        "--output_path", str(results_path),
        "--log_samples",
    ]
    if extra_args:
        cmd += list(extra_args)
    if limit is not None:
        cmd += ["--limit", str(limit)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"lm_eval failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")

    # lm_eval writes <output_path>/<model>/lm_eval_results_<timestamp>.json.
    candidates = sorted(out_dir.rglob("*results*.json"))
    if not candidates:
        raise FileNotFoundError(f"lm_eval produced no results JSON under {out_dir}")
    with open(candidates[-1], encoding="utf-8") as f:
        raw = json.load(f)

    results = raw.get("results", raw)
    normalized = {
        "lm_eval_version": _lm_eval_version(),
        "tasks": tasks or DEFAULT_TASKS,
        "model": model_path,
        # Keep the harness's entries verbatim: metric keys are version-specific
        # ("exact_match,flexible-extract", ...) and _primary_score resolves them.
        "scores": results,
    }
    with open(out_dir / "normalized.json", "w", encoding="utf-8") as f:
        json.dump(normalized, f, ensure_ascii=False, indent=2)
    return normalized


def run_agentic(
    runner: str,
    model_endpoint: str,
    out_dir: Path,
    *,
    tasks: list[str] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Launch an official Agentic harness (BFCL v3 / tau2-bench) as an external
    process against a local OpenAI-compatible server (docs/proposal.md 4.3.1).

    The server identity/args are recorded by the caller in the manifest.
    Runners are resolved from the environment; a missing harness is a clear
    error, not a silent skip.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if runner == "bfcl":
        cmd = ["bfcl", "generate", "--model", model_endpoint, "--backend", "openai"]
        if tasks:
            cmd += ["--test-category", ",".join(tasks)]
    elif runner == "tau2":
        cmd = ["tau2", "run", "--agent-llm", model_endpoint]
        if tasks:
            cmd += ["--task-set", ",".join(tasks)]
    else:
        raise ValueError(f"Unknown agentic runner: {runner} (expected 'bfcl' or 'tau2')")
    cmd += extra_args or []

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise RuntimeError(
            f"Runner '{runner}' is not installed. Agentic harnesses run as external "
            "processes by design (docs/proposal.md 4.3.1); install BFCL v3 or "
            "tau2-bench into the environment first."
        )
    if proc.returncode != 0:
        raise RuntimeError(f"{runner} failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")
    result = {"runner": runner, "model_endpoint": model_endpoint, "tasks": tasks or []}
    with open(out_dir / f"agentic_{runner}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


# Per-item field names come from the harness (issue #12): gsm8k logs `exact_match` with a
# `filter`, ifeval logs `prompt_level_strict_acc`. The names are taken as given.
HARNESS_FIELDS = {
    "gsm8k": ("exact_match", "flexible-extract"),
    "ifeval": ("prompt_level_strict_acc", None),
}


# A run names its files with a date stamp: `2026-11-22T17-23-42.928938` in current releases, `20261129_163404`
# in older ones. The date is what starts the stamp part of the name.
STAMP_RE = re.compile(r"\d{4}[-_]?\d{2}[-_]?\d{2}")


def harness_run(arm_dir: Path) -> Path | None:
    """The record file of the run the decision reads, resolved once so the record and its logs are the same run
    (issue #68, PR #80 review rounds 17 and 18).

    An output dir can hold several models or several repeats. Sorting whole paths picks a lexicographically later
    directory, and sorting file names picks an older `results.json` over a newer timestamped record, so the newest
    parsed timestamp decides. An unstamped record cannot be placed in time, so it is read only when nothing
    stamped is there (issue #68, PR #80 review round 19).
    """
    records = [p for p in Path(arm_dir).rglob("*results*.json") if p.is_file()]
    if not records:
        return None
    stamped = [p for p in records if file_stamp(p.name)]
    if stamped:
        return max(stamped, key=lambda p: (stamp_order(file_stamp(p.name)), str(p)))
    return max(records, key=str)


def file_stamp(name: str) -> str:
    """The timestamp a run named its own files with, read after the prefix in the name (issue #68, PR #80 review
    rounds 18, 19 and 20). A record written as `results.json` carries no stamp, so its run is matched by the
    directory.

    Taking the last underscore group is not the stamp for the current shape:
    `lm_eval_results_2026-11-22T17-23-42.928938.json` yields `results_2026-11-22T17-23-42.928938`, which cannot
    occur in the matching `samples_gsm8k_2026-11-22T17-23-42.928938.jsonl`. The stamp is the part that starts with
    the date, in either shape.
    """
    parts = name.removesuffix(".json").removesuffix(".jsonl").split("_")
    for index, part in enumerate(parts):
        if STAMP_RE.match(part):
            return "_".join(parts[index:])
    return ""


def stamp_order(stamp: str) -> str:
    """The stamp read as an instant, so both shapes order chronologically (issue #68, PR #80 review round 22).

    As text, `20261129_0200` sorts after `2026-12-01T00-00-00` even though it is older. Keeping only the digits
    lines the date and the time up in order for both shapes.
    """
    return re.sub(r"\D", "", stamp)


def sample_logs(arm_dir: Path, task: str) -> list[Path]:
    """The per-item logs a dir holds for the complete task name (issue #68, PR #80 review round 19).

    A run that scored `gsm8k_cot` writes `samples_gsm8k_cot_<timestamp>.jsonl`, and a pattern that matches the
    prefix reads that as GSM8K's log. The task name has to end where the timestamp begins, so a variant that
    shares the prefix is not this task's log.
    """
    def task_part(path: Path) -> str:
        # The task name ends where the run's part begins. `samples_gsm8k_cot_20261129_0200` names the task as
        # `gsm8k_cot`, and `samples_gsm8k_<run suffix>` names `gsm8k`: a trailing part that is the date stamp or a
        # numeric run suffix belongs to the run, while a trailing part that words the variant (`cot`) is part of
        # the task name, so an unstamped `samples_gsm8k_cot.jsonl` is not read as GSM8K's log
        # (issue #68, PR #80 review rounds 19 and 21).
        parts = path.name.removesuffix(".jsonl").split("_")
        if len(parts) < 2:
            return ""
        end = next((i for i, part in enumerate(parts) if STAMP_RE.match(part)), None)
        if end is None:
            end = len(parts) - 1 if parts[-1].isdigit() else len(parts)
        return "_".join(parts[1:end])

    return [p for p in sorted(p for p in Path(arm_dir).rglob("samples_*.jsonl") if p.is_file())
            if task_part(p) == task]


def harness_record(arm_dir: Path) -> dict:
    """The harness's own record for one arm's run, wherever the output layout put it (issue #68, PR #80 review
    round 15).

    `run_lm_eval` points the harness at an output directory, and the harness writes its record as
    `<output_path>/<model>/lm_eval_results_<timestamp>.json`, so an arm dir that came from the runner carries the
    record inside its model dir instead of as `results.json`. Older releases write `results.json` in that dir.
    Both name the settings the run read under, so the reader takes the file the run wrote.
    """
    record = harness_run(arm_dir)
    if record is None:
        return {}
    try:
        return json.loads(record.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def sample_log(arm_dir: Path, task: str) -> Path | None:
    """The per-item log the harness wrote for one task, wherever the layout put it (issue #68, PR #80 review
    round 15).

    `--log_samples` writes `samples_<task>_<timestamp>.jsonl` (older releases write `samples_<task>.jsonl`) next
    to the results record, which for the runner is the model dir under the output path. The log is taken from the
    run the record names, under the timestamp that record carries, and for the complete task name: a later run can
    omit a task an earlier run scored, so the newest log in the dir is not necessarily this run's, and a name that
    only shares the task's prefix is another task's log. Reading either would put old scores under another run's
    settings (issue #68, PR #80 review rounds 15, 17, 18, 19 and 20). When the selected run wrote no log for the
    task, this returns None and the caller says so instead of reading an earlier run.
    """
    record = harness_run(arm_dir)
    if record is None:
        # A dir that holds only per-item logs is read as the run those logs belong to.
        files = sample_logs(arm_dir, task)
        return files[-1] if files else None
    files = sample_logs(record.parent, task)
    if not files:
        return None
    stamp = file_stamp(record.name)
    if not stamp:
        # An unstamped record names no instant, so the dir it sits in is the run. Its own unstamped log is read
        # first, and a stamped log in that dir is read only when nothing unstamped is there
        # (issue #68, PR #80 review round 22).
        unstamped = [p for p in files if not file_stamp(p.name)]
        return unstamped[-1] if unstamped else files[-1]
    same_run = [p for p in files if file_stamp(p.name) == stamp]
    return same_run[-1] if same_run else None


def per_item_scores(arm_dir: Path, task: str,
                    field: str | None = None, filter_name: str | None = None) -> dict[int, bool]:
    """doc_id -> correctness for one task's per-item log (`--log_samples`)."""
    log = sample_log(arm_dir, task)
    if log is None:
        return {}
    field = field or HARNESS_FIELDS.get(task, (None, None))[0]
    if field is None:
        return {}
    out: dict[int, bool] = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if filter_name is not None and rec.get("filter") != filter_name:
            continue
        out[rec["doc_id"]] = bool(rec.get(field))
    return out


def compare(before: dict[str, Any], after: dict[str, Any], *,
           base_dir: Path | None = None, edited_dir: Path | None = None,
           seed: int = 0, n_resamples: int = 2000, method: str = "bootstrap_ci") -> dict[str, Any]:
    """Before/after score deltas (pp) keyed by task; the reporting format for 4.3.

    A delta is never a bare number (issue #12). With the per-item logs of both arms the interval
    is the bootstrap CI over the **paired** differences: the arms are scored on the same items,
    so the resample has to preserve the pairing. Without the logs the harness's own stderr is
    all that is left, and the report says which of the two it printed.
    """
    deltas = {}
    for task in before.get("scores", {}):
        b = _primary_score(before["scores"].get(task, {}))
        a = _primary_score(after["scores"].get(task, {}))
        if b is None or a is None:
            continue
        entry: dict[str, Any] = {"before": b, "after": a, "delta_pp": (a - b) * 100}
        field, filt = HARNESS_FIELDS.get(task, (None, None))
        items_b = per_item_scores(base_dir, task, field, filt) if base_dir else {}
        items_a = per_item_scores(edited_dir, task, field, filt) if edited_dir else {}
        common = sorted(set(items_b) & set(items_a))
        if method == "bootstrap_ci" and common:
            diffs = [float(items_a[k]) - float(items_b[k]) for k in common]
            ci = bootstrap_ci(diffs, seed, n_resamples)
            entry["n_pairs"] = len(common)
            entry["method"] = "bootstrap_ci"
            entry["seed"] = seed
            entry["n_resamples"] = n_resamples
            entry["paired_delta_pp"] = sum(diffs) / len(diffs) * 100
            entry["ci_95_pp"] = [round(ci[0] * 100, 4), round(ci[1] * 100, 4)] if ci else None
            entry["decidable"] = bool(ci and (ci[0] > 0 or ci[1] < 0))
        else:
            stderr = None
            for key, value in (before["scores"].get(task, {})).items():
                if "stderr" in key and isinstance(value, (int, float)):
                    stderr = float(value)
                    break
            entry["method"] = "harness_stderr"
            entry["ci_95_pp"] = ([round(-1.96 * stderr * 100, 4), round(1.96 * stderr * 100, 4)]
                                 if stderr is not None else None)
            entry["decidable"] = bool(entry["ci_95_pp"] and
                                      (entry["ci_95_pp"][0] > 0 or entry["ci_95_pp"][1] < 0))
        deltas[task] = entry
    return {"tasks": before.get("tasks"), "deltas": deltas}


def _primary_score(entry: dict) -> float | None:
    """Resolve the primary metric of a harness entry; falls back to the first
    non-bookkeeping numeric value (alphabetical for determinism)."""
    for key in ("exact_match,flexible-extract", "exact_match,strict-match",
                "acc_norm,none", "acc,none", "exact_match,none",
                "prompt_level_strict_acc,none"):
        if key in entry:
            return float(entry[key])
    for key in sorted(entry):
        if key in ("alias", "name", "sample_len") or "stderr" in key:
            continue
        value = entry[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None



def harness_settings(record: dict) -> dict:
    """The settings the harness names, in either layout it wrote them under (issue #68, PR #80 review round 20).

    Current releases write them under `config` and older ones under `args`. The checkpoint can arrive as a string
    like `pretrained=Qwen/...` or as a dict, and the seed is named per field there, so the reader takes what the
    record names instead of one key. Two runs that read the same checkpoint are one measurement read twice only
    when the identity is read the same way from both layouts.
    """
    source = record.get("config") or record.get("args") or {}
    gen = source.get("gen_kwargs") or {}
    if isinstance(gen, str):
        gen = parse_gen_kwargs(gen)
    # A string `model_args` names the checkpoint as `pretrained=<id>,...`, while the current layout carries a
    # dict. Both are read as the same checkpoint so two records written in different layouts can be compared.
    raw = source.get("model_args")
    named = ""
    if isinstance(raw, dict):
        named = raw.get("pretrained") or ""
    elif raw:
        for item in str(raw).split(","):
            if item.startswith("pretrained="):
                named = item[len("pretrained="):]
                break
        named = named or str(raw)
    checkpoint = gen.get("checkpoint") or named or source.get("model")
    # A seed of 0 is a seed, so the fields are read in order without treating a falsy value as missing
    # (issue #68, PR #80 review round 20).
    seeds = [source.get(field) for field in ("seed", "random_seed", "torch_seed", "numpy_seed")]
    seed = next((value for value in seeds if value is not None), None)
    # What the run loaded the checkpoint with is part of the measurement: `dtype`, quantization or a revision
    # changes the weights the harness read, so two runs on the same checkpoint loaded differently are not one
    # measurement read twice (issue #68, PR #80 review round 22).
    if isinstance(raw, dict):
        parts = dict(raw)
    else:
        parts = {key: value for key, value in (item.split("=", 1) for item in str(raw or "").split(",")
                                               if "=" in item)}
    # A record that names no loading settings names none, so an empty dict is not called a condition the run
    # named. What is recorded has to be recorded by both sides to be compared (issue #68, PR #80 review round 22).
    loading = {key: value for key, value in sorted(parts.items()) if key != "pretrained"} or None
    return {"model": checkpoint, "model_backend": source.get("model"), "model_loading": loading, "seed": seed,
            "generation_budget": gen.get("max_new_tokens"),
            "generation_batch_size": source.get("batch_size"),
            "greedy": gen.get("do_sample") in (None, False),
            "decoding": {key: value for key, value in gen.items() if key != "max_new_tokens"}}


def budget_from_results(arm_dir: Path) -> int | None:
    """The generation budget the harness actually ran under, read from its own results.json (issue #8).

    A benchmark rate is a measurement under a budget: under a budget shorter than what the model needs to reach
    its answer, the number measures the truncation. The table records it so two arms read under different
    budgets are not read as one measurement, and so a null repeat can be checked against the run that reads it
    (issue #68, PR #80 review round 3). The record is resolved from the output layout, not from one file name
    (issue #68, PR #80 review round 15).
    """
    record = harness_record(arm_dir)
    if not record:
        return None
    return harness_settings(record).get("generation_budget")


def run_identity(arm_dir: Path) -> dict:
    """What the harness run that wrote this per-item dir read under, as its own record names it (issue #68).

    The model, the seed and the generation settings are what make two reads the same measurement. The harness
    names the backend in `model` and the checkpoint in `model_args`, so the checkpoint is the identity compared,
    and the decoding settings are compared as the record carries them: two runs that read the same checkpoint
    under a different temperature or sampling rule are not one measurement read twice. The settings are read from
    the layout the record wrote them under, and the record is the one the run named
    (issue #68, PR #80 review rounds 7, 9, 10 and 20).
    """
    record = harness_record(arm_dir)
    if not record:
        return {}
    return harness_settings(record)
