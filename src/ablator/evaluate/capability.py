"""Capability evaluation: external-process launcher for lm-eval (docs/proposal.md 4.3).

We run and aggregate with the harness itself; this module only launches it,
normalizes results into runs/, and manages before/after comparison. The
harness version is recorded in the manifest.
"""

from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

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


def harness_version(harness: str) -> str:
    """The version of the harness the run launched, as this environment has it installed.

    The harness is not a dependency of ablator, so a run that cannot import it says so in the record instead of
    reading as an evaluation that happened (docs/proposal.md 6-2, issue #92).
    """
    try:
        module = importlib.import_module(harness)
    except ImportError:
        return "not-installed"
    return getattr(module, "__version__", "unknown")


def _lm_eval_version() -> str:
    return harness_version("lm_eval")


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
    model_name: str | None = None,
    judge: dict[str, Any] | None = None,
    seed: int | None = None,
    gen_kwargs: str | None = None,
    eval_batch_size: int | None = None,
    max_context: int | None = None,
) -> dict[str, Any]:
    """Launch an official Agentic harness (BFCL v3 / tau2-bench) as an external
    process against a local OpenAI-compatible server (docs/proposal.md 4.3.1).

    The server identity/args are recorded by the caller in the manifest.
    Runners are resolved from the environment; a missing harness is a clear
    error, not a silent skip.

    `evalscope` is the official harness for benchmarks lm-eval has no task for, AA-LCR among them
    (issue #92). Its scoring side is an LLM judge, so the judge is part of the measurement: a run that
    names no judge names no scoring path, and the record says so instead of printing a rate.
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
    elif runner == "evalscope":
        if not judge:
            raise RuntimeError(
                f"Runner '{runner}' needs the judge model the run scores with. {AA_LCR['benchmark']} is "
                "scored by an LLM judge (issue #92), so a run that names no judge has no scoring path to "
                "record."
            )
        # `--work-dir` is where the harness puts its own run dir, so the record, the config snapshot and the
        # per-item rows stay together and can be resolved as one run (issue #68, PR #80 review round 15).
        cmd = ["evalscope", "eval", "--api-url", model_endpoint, "--work-dir", str(out_dir)]
        if model_name:
            cmd += ["--model-id", model_name]
        if tasks:
            cmd += ["--datasets", *tasks]
        cmd += ["--judge", json.dumps(judge, ensure_ascii=False, sort_keys=True)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        if gen_kwargs:
            cmd += ["--generation-config", str(gen_kwargs)]
        if eval_batch_size is not None:
            cmd += ["--eval-batch-size", str(eval_batch_size)]
    else:
        raise ValueError(f"Unknown agentic runner: {runner} (expected 'bfcl', 'tau2' or 'evalscope')")
    cmd += extra_args or []

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise RuntimeError(
            f"Runner '{runner}' is not installed. Agentic harnesses run as external "
            "processes by design (docs/proposal.md 4.3.1); install BFCL v3, tau2-bench or "
            "evalscope into the environment first."
        )
    if proc.returncode != 0:
        raise RuntimeError(f"{runner} failed (exit {proc.returncode}):\n{proc.stderr[-4000:]}")

    result: dict[str, Any] = {"runner": runner, "model_endpoint": model_endpoint, "tasks": tasks or []}
    if runner == "evalscope":
        benchmark = tasks[0] if tasks else AA_LCR["benchmark"]
        budget = parse_gen_kwargs(gen_kwargs or "").get("max_tokens")
        result.update({
            "harness": runner,
            "harness_version": harness_version(runner),
            "model_id": model_name,
            "judge": judge,
            "judge_version": judge_version(judge),
            "seed": seed,
            "generation_budget": budget,
            "eval_batch_size": eval_batch_size,
            "max_context": max_context,
        })
        if benchmark == AA_LCR["benchmark"]:
            result["benchmark"] = {"name": benchmark,
                                   "evaluation_version": AA_LCR["evaluation_version"],
                                   "dataset": AA_LCR["dataset"], "split": AA_LCR["split"],
                                   "license": AA_LCR["license"], "items_named": AA_LCR["items"]}
        report = evalscope_report(out_dir, benchmark)
        if report:
            # The score is kept as the report wrote it, so the reporting rule reads the same number the harness
            # printed and not a copy ablator made (issue #92).
            result["scores"] = {benchmark: report}
        items = judge_items(out_dir, benchmark)
        usable = [item for item in items.values() if item["status"] in USABLE_JUDGE_STATUSES]
        # The record names the items even when nothing landed: a run that wrote no rows measured nothing, and
        # saying so is what keeps it from reading as a rate.
        result["items"] = {"named": len(items), "usable": len(usable),
                           "unusable": {item["item_id"]: item["status"] for item in items.values()
                                        if item["status"] not in USABLE_JUDGE_STATUSES},
                           "judged_by": sorted({name for item in items.values() for name in item["judge_models"]}),
                           "rows_named_by": str(item_log(out_dir, benchmark)) if item_log(out_dir, benchmark)
                           else None}
        budget = parse_gen_kwargs(gen_kwargs or "").get("max_tokens")
        result["context_check"] = context_check(items, max_context, budget)

    with open(out_dir / f"agentic_{runner}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


# -- AA-LCR through the official harness (issue #92) ----------------------------------
#
# The facts below are the record's provenance, read from the primary sources on 2026-12-01: the dataset card
# (license, split, row count, the `input_tokens` column) and the official adapter (the benchmark name, the
# evaluation version it declares, the judge contract). `data/README.md` carries the same record at the same
# granularity.
AA_LCR = {
    "harness": "evalscope",
    "benchmark": "aa_lcr",
    "evaluation_version": "v1.1",
    "dataset": "ArtificialAnalysis/AA-LCR",
    "split": "test",
    "license": "apache-2.0",
    "items": 100,
    # The tokens the harness is handed per item, read from the dataset's own `input_tokens` column: min 71,691,
    # max 114,563, mean 95,248.3 over the 100 rows. The adapter's char counts are a different measure
    # (mean 414,674, min 240,709, max 548,771), so the two are recorded separately.
    "input_tokens": {"min": 71691, "max": 114563, "mean": 95248.3},
    "prompt_chars": {"min": 240709, "max": 548771, "mean": 414674.06},
    "source": "https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR",
    "revision": "9a77ef56b717057ade24ceab4d273712a0b4f19e",
}

# A judge that produced no verdict is not a zero. Only these statuses carry a score the harness aggregates; the
# rest mean the item is unavailable and the sample drops out of the metric instead of scoring 0 (evalscope's own
# rule for `ScoreStatus`, docs/proposal.md 7-A-5, issue #92).
USABLE_JUDGE_STATUSES = ("success", "fallback", "degraded")


def judge_models(judge: dict[str, Any]) -> list[dict[str, Any]]:
    """The judge entries the run configured, in either shape `--judge` accepts."""
    models = judge.get("models")
    if isinstance(models, list):
        return [model for model in models if isinstance(model, dict)]
    if isinstance(judge.get("model_id"), str):
        return [judge]
    return []


def judge_version(judge: dict[str, Any]) -> Any:
    """The version the run names for the judge model.

    A judge is identified by its model id, and its version only by what the run names for it: a hosted model's id
    carries no revision, so a run that names none records the model alone and does not pretend the judge was
    pinned (issue #92). A run that names no version is recorded as `None`.
    """
    versions = sorted({str((model.get("model_args") or {}).get("revision") or "")
                       for model in judge_models(judge)} - {""})
    if not versions:
        return None
    return versions[0] if len(versions) == 1 else versions


def evalscope_run_dir(arm_dir: Path) -> Path:
    """The run dir the harness wrote, resolved once so the report, its config snapshot and its per-item rows are
    one run (issue #68, PR #80 review round 15; issue #92).

    evalscope puts everything a run produced under `<work_dir>/<timestamp>/`. `--no-timestamp` writes into the work
    dir itself, so a run that names no stamp is read as the dir it wrote into. Taking the newest file in the tree
    can put one run's scores beside another run's rows, so the run is picked before any file is read.
    """
    root = Path(arm_dir)
    if not root.is_dir():
        return root
    runs = [p for p in root.iterdir() if p.is_dir() and STAMP_RE.match(p.name)]
    if runs:
        return max(runs, key=lambda p: (stamp_order(p.name), str(p)))
    return root


def evalscope_snapshot(arm_dir: Path, benchmark: str = "aa_lcr") -> dict:
    """The config snapshot the run wrote (`configs/task_config.yaml` in its run dir).

    That is where evalscope names what it read under: the judge, the generation settings, the seed, the batch. The
    settings are read from the record the run wrote, not from the flags ablator passed, so a run whose flags were
    dropped by the harness cannot be read as having run under them (issue #92).
    """
    run = evalscope_run_dir(arm_dir)
    path = next((p for p in (run / "configs").glob("task_config.yaml") if p.is_file()), None)
    if path is None:
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def evalscope_report(arm_dir: Path, benchmark: str = "aa_lcr") -> dict:
    """The harness's own report for one run, read from the run dir that names it (issue #92)."""
    run = evalscope_run_dir(arm_dir)
    reports = [p for p in sorted((run / "reports").rglob(f"{benchmark}.json")) if p.is_file()]
    if not reports:
        return {}
    try:
        return json.loads(reports[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def judge_rows(arm_dir: Path, benchmark: str = "aa_lcr") -> list[Path]:
    """The per-item rows the run wrote, in the layout it wrote them under
    (`reviews/<model>/<benchmark>_<subset>.jsonl`, issue #92)."""
    run = evalscope_run_dir(arm_dir)
    return [p for p in sorted((run / "reviews").rglob(f"{benchmark}*.jsonl")) if p.is_file()]


def judge_items(arm_dir: Path, benchmark: str = "aa_lcr", field: str | None = None) -> dict[str, dict]:
    """item id -> what the judge produced for that item, as the harness names it (issue #92).

    The item is keyed by the name the harness gives it (`sample_id`), because that is the name two runs of the
    same dataset put on the same item; a row that names no id is keyed by the index the row itself carries. An
    item whose judge produced no usable verdict keeps its status and is not read as wrong, so it stays out of the
    paired sample (docs/proposal.md 7-A-5, issue #8).
    """
    field = field or HARNESS_FIELDS.get(benchmark, (None, None))[0]
    out: dict[str, dict] = {}
    for path in judge_rows(arm_dir, benchmark):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            score = row.get("sample_score") or {}
            value = score.get("score") or {}
            status = str(value.get("status") or "unjudged")
            key = score.get("sample_id")
            key = str(key) if key is not None else str(row.get("index"))
            summary = value.get("judge_summary") or {}
            values = value.get("value") or {}
            # A value that a status outside the usable set carries is not a score the harness aggregates, so it
            # is not read as a verdict either (issue #92, docs/proposal.md 7-A-5).
            usable = status in USABLE_JUDGE_STATUSES
            out[key] = {
                "item_id": key,
                "status": status,
                "metric_named": field in values,
                "correct": bool(values[field]) if usable and field in values else None,
                "judge_models": summary.get("judge_models") or [],
                "input_tokens": (score.get("sample_metadata") or {}).get("input_tokens"),
                # The answer the model wrote, kept so a repeat can show whether the generation moved or only the
                # judgement did (issue #68, PR #80 review round 5; issue #92).
                "generation": value.get("prediction"),
                "judged_by_the_run": bool(summary),
            }
    return out


def item_log(arm_dir: Path, task: str) -> Path | None:
    """The per-item file the reader takes for one task (issue #68, PR #80 review round 15; issue #92).

    lm-eval writes `samples_<task>_<timestamp>.jsonl` next to its record, evalscope writes
    `reviews/<model>/<benchmark>_<subset>.jsonl` inside its run dir. The reader takes the one the layout names, so
    a script that reports a missing file names the file the reader actually looked for.
    """
    rows = judge_rows(arm_dir, task)
    if rows:
        return rows[0]
    return sample_log(arm_dir, task)


def judge_pairing(task: str, first_dir: Path, second_dir: Path) -> dict[str, Any] | None:
    """What the two reads of a judge-scored benchmark shared, and which side could have moved (issue #92).

    The judge can only move the judgement, so the record has to show the generations behind the two reads were the
    same. When the two reads wrote different answers, the repeat read the generation, and the record says which
    side moved instead of calling the difference the judge's noise (issue #68, PR #80 review round 5). A dir the
    harness wrote no per-item rows for is not a judge-scored read, so this names nothing and the caller pairs by
    the harness's item id alone.
    """
    left, right = judge_items(first_dir, task), judge_items(second_dir, task)
    common = sorted(set(left) & set(right))
    if not common:
        return None
    same = sum(1 for key in common
               if left[key].get("generation") is not None and left[key]["generation"] == right[key]["generation"])
    return {"measured": "judge" if same == len(common) else "generation",
            "generations_equal_count": same, "generations_matched": same == len(common),
            "paired_by": HARNESS_ITEM_KEY.get(task, "doc_id")}


def context_check(items: dict[str, dict], max_context: int | None,
                  budget: int | None) -> dict[str, Any]:
    """Whether the items fit in the context the run read under, on the token counts the harness named.

    The context length is the setting the server was started with, so a run that names no context length cannot
    make the check and says so instead of reading every item as answerable. An item whose input and answer budget
    exceed the context is named as an item this run could not read; it is not counted as a wrong answer
    (issue #92, issue #8's rule that a rate is a measurement under a budget).
    """
    counts = [item["input_tokens"] for item in items.values() if item.get("input_tokens") is not None]
    record = {"named_items": len(items), "items_naming_input_tokens": len(counts),
              "max_input_tokens": max(counts) if counts else None,
              "generation_budget": budget,
              # The count is the prompt the harness was handed. It does not include the chat template or the
              # judge call, so the check is read as the harness's own number, not as a tokenization ablator did.
              "tokens_named_by": "the dataset's `input_tokens` column, kept per item by the harness"}
    if max_context is not None:
        record["context_length"] = max_context
    if not counts:
        # Nothing was read: an item whose input the harness did not name cannot be checked against a context.
        record["status"] = ("cannot check; the run named no input tokens for its items" if items
                            else "cannot check; the run wrote no per-item rows")
        return record
    if max_context is None:
        record["status"] = "cannot check; the run named no context length"
        return record
    if budget is None:
        # The answer needs room inside the context as well, so a run that names no budget cannot call the input
        # fitted: the harness can still generate up to the context's own limit (issue #92, issue #8).
        record["status"] = "cannot check; the run named no generation budget for the answer"
        return record
    over = [item["item_id"] for item in items.values()
            if item.get("input_tokens") is not None and item["input_tokens"] + budget > max_context]
    record["context_length"] = max_context
    record["status"] = "fits" if not over else "does not fit"
    record["items_that_do_not_fit"] = sorted(over)
    return record


def evalscope_settings(snapshot: dict) -> dict:
    """The settings an evalscope run names in its own snapshot, in the field names the noise record compares
    (issue #68, PR #80 review round 20; issue #92).

    The judge is part of the identity: two runs that scored the same generations with a different judge model are
    not one measurement read twice. A setting the snapshot does not name is not called a setting the run read
    under.
    """
    gen = snapshot.get("generation_config")
    gen = gen if isinstance(gen, dict) else {}
    model_args = snapshot.get("model_args")
    model_args = model_args if isinstance(model_args, dict) else {}
    budget = gen.get("max_tokens") or gen.get("max_new_tokens")
    names = sorted({(model.get("judge_id") or model.get("model_id"))
                    for model in judge_models(snapshot.get("judge") or {})}) or None
    if gen.get("temperature") in (0, 0.0) or gen.get("do_sample") is False:
        greedy = True
    elif gen.get("temperature") is not None or gen.get("do_sample") is not None:
        greedy = False
    else:
        greedy = None
    return {"model": snapshot.get("model_id") or snapshot.get("model"),
            "model_backend": snapshot.get("eval_type"),
            "model_loading": {key: value for key, value in sorted(model_args.items())} or None,
            "seed": snapshot.get("seed"),
            "generation_budget": budget,
            "generation_batch_size": snapshot.get("eval_batch_size"),
            "greedy": greedy,
            "judge": names[0] if names and len(names) == 1 else names,
            "decoding": {key: value for key, value in sorted(gen.items())
                         if key not in ("max_tokens", "max_new_tokens")} or None}


# Per-item field names come from the harness (issue #12): gsm8k logs `exact_match` with a
# `filter`, ifeval logs `prompt_level_strict_acc`. The names are taken as given.
HARNESS_FIELDS = {
    "gsm8k": ("exact_match", "flexible-extract"),
    "ifeval": ("prompt_level_strict_acc", None),
    # AA-LCR is scored by an LLM judge that writes one metric, `acc`, per item (issue #92).
    "aa_lcr": ("acc", None),
}

# The name each harness puts on an item. The pairing a noise record has to be checked against is read on that
# name, so a record that pairs by something else does not show the two reads hit the same items
# (issue #68, PR #80 review round 5; issue #92).
HARNESS_ITEM_KEY = {"gsm8k": "doc_id", "ifeval": "doc_id", "aa_lcr": "sample_id"}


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
                    field: str | None = None, filter_name: str | None = None) -> dict[str | int, bool]:
    """item -> correctness for one task's per-item log (`--log_samples`), or for the per-item rows an evalscope
    run wrote (issue #12, issue #92).

    An item the judge produced no usable verdict for is not in the result, since a judge that could not verdict
    an item is not a wrong answer: the statuses are named by `judge_items` and the paired test is read on the
    items both sides could judge (docs/proposal.md 7-A-5, issue #8).
    """
    field = field or HARNESS_FIELDS.get(task, (None, None))[0]
    if field is None:
        return {}
    items = judge_items(arm_dir, task, field)
    if items:
        # Only a usable status carries a score the harness aggregates, so an item whose judge failed is not in
        # the paired sample even when its row still names a value (issue #92, docs/proposal.md 7-A-5).
        return {key: item["correct"] for key, item in items.items()
                if item["status"] in USABLE_JUDGE_STATUSES and item["correct"] is not None}
    log = sample_log(arm_dir, task)
    if log is None:
        return {}
    out: dict[str | int, bool] = {}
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
        unusable_b = {key: item["status"] for key, item in judge_items(base_dir, task, field).items()
                      if item["status"] not in USABLE_JUDGE_STATUSES} if base_dir else {}
        unusable_a = {key: item["status"] for key, item in judge_items(edited_dir, task, field).items()
                      if item["status"] not in USABLE_JUDGE_STATUSES} if edited_dir else {}
        if unusable_b or unusable_a:
            # The interval is read on the items both sides could judge (docs/proposal.md 7-A-5, issue #8), so the
            # items the judge could not verdict are named as unjudged instead of counted as wrong (issue #92).
            entry["judge_unusable"] = {"before": unusable_b, "after": unusable_a}
        deltas[task] = entry
    return {"tasks": before.get("tasks"), "deltas": deltas}


def report_score(report: dict, field: str | None = None) -> float | None:
    """The score an evalscope report names for one benchmark (issue #92).

    The report keeps its metrics as a list, so the number is the metric the report names as primary, or the metric
    the task table names when the report names no primary. A count (`num`) is bookkeeping, not a score, and a
    report whose metric list holds no usable score is not read as 0.
    """
    metrics = [metric for metric in (report.get("metrics") or []) if isinstance(metric, dict)]
    named = (report.get("primary_metric_identity") or {}).get("name")
    for metric in metrics:
        if metric.get("name") in (field, named) and isinstance(metric.get("score"), (int, float)) \
                and not isinstance(metric.get("score"), bool):
            return float(metric["score"])
    for metric in metrics:
        score = metric.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            return float(score)
    return None


def _primary_score(entry: dict) -> float | None:
    """Resolve the primary metric of a harness entry; falls back to the first
    non-bookkeeping numeric value (alphabetical for determinism).

    An evalscope report carries its metrics as a list, so `schema_version` is not its score (issue #92).
    """
    if isinstance(entry.get("metrics"), list):
        return report_score(entry)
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


def budget_from_results(arm_dir: Path, benchmark: str = "aa_lcr") -> int | None:
    """The generation budget the harness actually ran under, read from its own record (issue #8).

    A benchmark rate is a measurement under a budget: under a budget shorter than what the model needs to reach
    its answer, the number measures the truncation. The table records it so two arms read under different
    budgets are not read as one measurement, and so a null repeat can be checked against the run that reads it
    (issue #68, PR #80 review round 3). The record is resolved from the output layout, not from one file name
    (issue #68, PR #80 review round 15). An evalscope run names its budget in the config snapshot it wrote, so the
    same reader takes it from there (issue #92).
    """
    return run_identity(arm_dir, benchmark).get("generation_budget")


def run_identity(arm_dir: Path, benchmark: str = "aa_lcr") -> dict:
    """What the harness run that wrote this per-item dir read under, as its own record names it (issue #68).

    The model, the seed and the generation settings are what make two reads the same measurement. The harness
    names the backend in `model` and the checkpoint in `model_args`, so the checkpoint is the identity compared,
    and the decoding settings are compared as the record carries them: two runs that read the same checkpoint
    under a different temperature or sampling rule are not one measurement read twice. The settings are read from
    the layout the record wrote them under, and the record is the one the run named
    (issue #68, PR #80 review rounds 7, 9, 10 and 20). An evalscope run names what it read under in the config
    snapshot it wrote, including the judge, so the identity is read from that snapshot when the dir holds one
    (issue #92).
    """
    snapshot = evalscope_snapshot(arm_dir, benchmark)
    if snapshot:
        return evalscope_settings(snapshot)
    record = harness_record(arm_dir)
    if not record:
        return {}
    return harness_settings(record)
