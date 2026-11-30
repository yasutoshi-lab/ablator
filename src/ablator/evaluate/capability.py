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
    sandbox: dict[str, Any] | None = None,
    dataset_args: dict[str, Any] | None = None,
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

    `evalscope` is the official harness for benchmarks lm-eval has no task for, AA-LCR and SciCode among
    them (issues #92 and #90). AA-LCR is scored by an LLM judge and SciCode by running the model's code in a
    sandbox, so the scoring path is part of the measurement: a run that names no judge or no sandbox names no
    way the number could have been produced, and the record says so instead of printing a rate.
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
        benchmarks = list(tasks) or [AA_LCR["benchmark"]]
        # Every benchmark the run submits has to name the path that scored it, since the number is what that path
        # answered. A run that names several benchmarks cannot record one of them alone (issue #90, issue #92).
        for benchmark in benchmarks:
            required = SCORING_PATH.get(benchmark)
            if required == "judge" and not judge:
                raise RuntimeError(
                    f"Runner '{runner}' needs the judge model the run scores with. {benchmark} is scored by an "
                    "LLM judge (issue #92), so a run that names no judge has no scoring path to record."
                )
            if required == "sandbox" and not sandbox:
                raise RuntimeError(
                    f"Runner '{runner}' needs the sandbox the generated code runs in. {benchmark} is scored by "
                    "running each subproblem's tests (issue #90), so a run that names no sandbox has no execution "
                    "path to record."
                )
        # `--work-dir` is where the harness puts its own run dir, so the record, the config snapshot and the
        # per-item rows stay together and can be resolved as one run (issue #68, PR #80 review round 15).
        cmd = ["evalscope", "eval", "--api-url", model_endpoint, "--work-dir", str(out_dir)]
        if model_name:
            cmd += ["--model-id", model_name]
        if benchmarks:
            cmd += ["--datasets", *benchmarks]
        if judge:
            cmd += ["--judge", json.dumps(judge, ensure_ascii=False, sort_keys=True)]
        if sandbox:
            cmd += ["--sandbox", json.dumps(sandbox, ensure_ascii=False, sort_keys=True)]
        if dataset_args:
            cmd += ["--dataset-args", json.dumps(dataset_args, ensure_ascii=False, sort_keys=True)]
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
        benchmarks = list(tasks) or [AA_LCR["benchmark"]]
        budget = parse_gen_kwargs(gen_kwargs or "").get("max_tokens")
        result.update({
            "harness": runner,
            "harness_version": harness_version(runner),
            "model_id": model_name,
            "judge": judge,
            "judge_version": judge_version(judge),
            "sandbox": sandbox,
            "dataset_args": dataset_args,
            "seed": seed,
            "generation_budget": budget,
            "eval_batch_size": eval_batch_size,
            "max_context": max_context,
        })
        # Every benchmark the run submitted is recorded, not only the first one it was handed: a run that asked for
        # two benchmarks cannot keep one of their results and lose the other (issue #90, issue #92).
        result["benchmarks"] = {benchmark: benchmark_record(benchmark) for benchmark in benchmarks}
        scores: dict[str, Any] = {}
        items: dict[str, Any] = {}
        checks: dict[str, Any] = {}
        metrics: dict[str, Any] = {}
        for benchmark in benchmarks:
            report = evalscope_report(out_dir, benchmark)
            if report:
                # The score is kept as the report wrote it, so the reporting rule reads the same number the harness
                # printed and not a copy ablator made (issue #92).
                scores[benchmark] = report
                metrics[benchmark] = report_metrics(report)
            entries = item_entries(out_dir, benchmark)
            # The record names the items even when nothing landed: a run that wrote no rows measured nothing, and
            # saying so is what keeps it from reading as a rate.
            items[benchmark] = {"named": len(entries),
                                "usable": sum(1 for entry in entries.values() if entry.get("usable")),
                                "unusable": unusable_names(entries),
                                "rows_named_by": str(item_log(out_dir, benchmark)) if item_log(out_dir, benchmark)
                                else None}
            if benchmark == AA_LCR["benchmark"]:
                items[benchmark]["judged_by"] = sorted({name for entry in entries.values()
                                                        for name in entry.get("judge_models") or []})
                checks[benchmark] = context_check(entries, max_context, budget)
            elif benchmark == SCICODE["benchmark"]:
                steps = {f"{key}:{step}": step_entry for key, entry in entries.items()
                         for step, step_entry in (entry.get("subproblems") or {}).items()}
                # A subproblem the sandbox could not run is named apart from one whose tests failed, since the
                # first is not an answer the model got wrong (issue #90, docs/proposal.md 7-A-5).
                checks[benchmark] = {"named": len(steps),
                                     "executed": sum(1 for step in steps.values()
                                                     if step["status"] in EXECUTED_STATUSES),
                                     "not_executed": {name: step["status"] for name, step in steps.items()
                                                      if step["status"] not in EXECUTED_STATUSES}}
        result["scores"] = scores
        result["items"] = items
        result["checks"] = checks
        result["metrics_named"] = metrics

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


def judge_models(judge: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The judge entries the run configured, in either shape `--judge` accepts.

    A run that names no judge configures none, so the reader takes an empty list instead of reading a value that
    is not there (issue #92).
    """
    judge = judge or {}
    models = judge.get("models")
    if isinstance(models, list):
        return [model for model in models if isinstance(model, dict)]
    if isinstance(judge.get("model_id"), str):
        return [judge]
    return []


def judge_version(judge: dict[str, Any] | None) -> Any:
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
                "usable": usable,
                "scoring": "judge",
            }
    return out


# -- SciCode through the official harness (issue #90) --------------------------------
#
# The facts are the record's provenance, read from the primary sources on 2026-12-01: the dataset (row count,
# columns, license) and the official adapter (the benchmark name, the evaluation version it declares, the metrics
# it names, the sandbox image it builds). `data/README.md` carries the same record at the same granularity.
SCICODE = {
    "harness": "evalscope",
    "benchmark": "scicode",
    "evaluation_version": "v1.2",
    "dataset": "evalscope/SciCode",
    "hf_dataset": "SciCode1/SciCode",
    "split": "test",
    "license": "apache-2.0",
    "problems": 65,
    # The subproblem count is read from the dataset's `sub_steps` column: 291 over the 65 rows, 1 to 15 per
    # problem. The two metrics the adapter names have different denominators, so a rate on one is not a rate on
    # the other (issue #90).
    "subproblems": 291,
    "subproblems_per_problem": {"min": 1, "max": 15},
    "primary_metric": "main_problem_pass_rate",
    "second_metric": "subproblem_pass_rate",
    "sandbox_image": "scicode-benchmark:latest",
    "source": "https://huggingface.co/datasets/SciCode1/SciCode",
    "paper": "arxiv:2407.13168",
}

# The key the harness writes for a whole problem, apart from the metric names it aggregates.
MAIN_PROBLEM_KEY = "main_problem"
# The level each task's paired sample is read on: the level the metric the record prints is read on. SciCode
# prints a problem-level rate, so its paired sample is the problems both arms could read, and its step level is
# reported as a second reading by `subproblem_pairs` (issue #90, issue #12).
PAIR_LEVEL = {"scicode": "problem"}
# The field the record uses to name the items a run could not read, by scoring path: a verdict the judge could
# not produce, or code the sandbox could not run (issue #90, issue #92).
UNUSABLE_FIELD = {"scicode": "execution_unusable"}
# What each benchmark is scored with. A run that submits a benchmark has to name that path, since the number the
# record prints is what it answered (issues #90 and #92).
SCORING_PATH = {AA_LCR["benchmark"]: "judge", SCICODE["benchmark"]: "sandbox"}
# The provenance read from the primary sources, keyed by the benchmark name the harness uses. A benchmark the
# record has no provenance for is named only as what the run asked for, so no other dataset's license or count is
# written under its name (issue #90, issue #92).
PROVENANCE = {AA_LCR["benchmark"]: AA_LCR, SCICODE["benchmark"]: SCICODE}


def benchmark_record(benchmark: str) -> dict[str, Any]:
    """The provenance the record carries for one benchmark read through the official harness (issues #90, #92).

    What the run scored with is part of the record: a judge model for AA-LCR, a sandbox image for SciCode. The
    numbers here are the ones read from the primary sources, not counts the run produced.
    """
    facts = PROVENANCE.get(benchmark)
    if not facts:
        return {"name": benchmark, "provenance_named": None}
    record = {"name": benchmark, "evaluation_version": facts["evaluation_version"], "dataset": facts["dataset"],
             "split": facts["split"], "license": facts["license"]}
    if benchmark == SCICODE["benchmark"]:
        record.update({"hf_dataset": facts["hf_dataset"], "problems_named": facts["problems"],
                       "subproblems_named": facts["subproblems"], "primary_metric": facts["primary_metric"],
                       "second_metric": facts["second_metric"], "sandbox_image_named": facts["sandbox_image"]})
    else:
        record["items_named"] = facts["items"]
    return record

# What the harness can say about a subproblem: the code ran and its tests answered, or the code never ran.
# The adapter counts a run that errored as 0, so a rate the harness printed includes subproblems the sandbox
# could not execute. The record keeps those apart from a test that failed: an item the sandbox could not run is
# not read as the model answering wrong (issue #90, docs/proposal.md 7-A-5, issue #8).
EXECUTION_BENCHMARKS = ("scicode",)
EXECUTED_STATUSES = ("executed", "test_failed")


def execution_status(entry: dict) -> str:
    """What one subproblem's record can say about the code the model wrote (issue #90)."""
    result = entry.get("execution_result")
    if isinstance(result, dict):
        return "executed" if result.get("status") == "success" else "test_failed"
    if "error occurred during code execution" in str(entry.get("explanation") or ""):
        return "not_executed"
    return "unknown"


def execution_items(arm_dir: Path, benchmark: str = "scicode") -> dict[str, dict]:
    """item id -> what the sandbox said about the model's code, per subproblem, as the harness wrote it
    (issue #90).

    The item is the problem the harness names, and each subproblem keeps the step number the dataset put on it.
    A problem whose code could not be executed on one of its steps is not read as solved or unsolved: the step is
    named as unexecuted and stays out of the paired sample.
    """
    out: dict[str, dict] = {}
    for path in judge_rows(arm_dir, benchmark):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sample_score = row.get("sample_score") or {}
            value = sample_score.get("score") or {}
            metadata = value.get("metadata") or {}
            key = sample_score.get("sample_id")
            key = str(key) if key is not None else str(row.get("index"))
            steps = {}
            for name, score_value in (value.get("value") or {}).items():
                if name == MAIN_PROBLEM_KEY:
                    continue
                entry = metadata.get(name) or {}
                steps[name] = {"status": execution_status(entry), "correct": bool(score_value),
                               # The code the sandbox ran for this step, kept so a repeat can show the two reads
                               # hit the same code path (issue #90, issue #68 PR #80 review round 5).
                               "code": entry.get("executed_code")}
            usable = bool(steps) and all(step["status"] in EXECUTED_STATUSES for step in steps.values())
            out[key] = {
                "item_id": key,
                "problem_id": (sample_score.get("sample_metadata") or {}).get("problem_id"),
                "status": str(value.get("status") or "unjudged"),
                "subproblems": steps,
                "correct": bool((value.get("value") or {}).get(MAIN_PROBLEM_KEY)) if usable else None,
                "generation": value.get("prediction"),
                "usable": usable,
                "scoring": "execution",
            }
    return out


def subproblem_scores(arm_dir: Path, benchmark: str = "scicode") -> dict[str, bool]:
    """step name -> correctness for the subproblems whose code the sandbox ran (issue #90).

    A step that never reached its tests is not in the result, since nothing answered on it. The record cannot call
    the model wrong there, so the paired step reading is taken on the steps both arms executed.
    """
    return {f"{key}:{step}": step_entry["correct"] for key, entry in execution_items(arm_dir, benchmark).items()
            for step, step_entry in (entry.get("subproblems") or {}).items()
            if step_entry["status"] in EXECUTED_STATUSES}


def subproblem_pairs(base_dir: Path, edited_dir: Path, benchmark: str = "scicode",
                     seed: int = 0, n_resamples: int = 2000) -> dict[str, Any]:
    """The step-level paired reading, on the steps both arms executed (issue #90, issue #12).

    SciCode's problem-level rate and its step-level rate have different denominators, so the record keeps the two
    readings apart instead of putting a step-level interval under a problem-level delta.
    """
    before, after = subproblem_scores(base_dir, benchmark), subproblem_scores(edited_dir, benchmark)
    common = sorted(set(before) & set(after))
    if not common:
        return {"level": "subproblem", "n_pairs": 0}
    diffs = [float(after[k]) - float(before[k]) for k in common]
    ci = bootstrap_ci(diffs, seed, n_resamples)
    return {"level": "subproblem", "n_pairs": len(common),
            "base_acc": sum(before[k] for k in common) / len(common),
            "arm_acc": sum(after[k] for k in common) / len(common),
            "paired_delta_pp": sum(diffs) / len(diffs) * 100,
            "method": "bootstrap_ci", "seed": seed, "n_resamples": n_resamples,
            "ci_95_pp": [round(ci[0] * 100, 4), round(ci[1] * 100, 4)] if ci else None}


def item_entries(arm_dir: Path, task: str, field: str | None = None) -> dict[str, dict]:
    """The per-item entries the harness wrote for one task, in either scoring path (issues #90 and #92).

    A benchmark scored by a judge is read as a verdict, and a benchmark that runs the model's code is read as an
    execution. Both name the items they could not read instead of counting them as wrong.
    """
    if task in EXECUTION_BENCHMARKS:
        return execution_items(arm_dir, task)
    return judge_items(arm_dir, task, field)


def unusable_names(entries: dict[str, dict]) -> dict[str, str]:
    """The items a run could not read, keyed by the name the harness put on them (issues #90 and #92).

    For a benchmark scored by execution the key is the step, since that is the item the tests answered on: a
    problem is only unreadable through a step that never ran.
    """
    out: dict[str, str] = {}
    for key, entry in entries.items():
        if entry.get("usable"):
            continue
        sub = entry.get("subproblems")
        if not sub:
            out[key] = entry["status"]
            continue
        for step, step_entry in sub.items():
            if step_entry["status"] not in EXECUTED_STATUSES:
                out[f"{key}:{step}"] = step_entry["status"]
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


def read_path(entry: dict) -> tuple | str | None:
    """What the run produced for one item, so a repeat can show the two reads hit the same thing
    (issue #68, PR #80 review round 5; issues #92 and #90).

    For a judged benchmark this is the answer the model wrote. For a benchmark that runs code it is the code the
    sandbox ran for each step, since the tests answer on the code and not on the text around it. A step that names
    no code does not show which code ran, so the path is left unknown instead of matching another unknown.
    """
    if entry.get("scoring") == "execution":
        steps = list((entry.get("subproblems") or {}).items())
        if not steps or any(step_entry.get("code") is None for _, step_entry in steps):
            return None
        return tuple(sorted((step, step_entry["code"]) for step, step_entry in steps))
    return entry.get("generation")


def item_pairing(task: str, first_dir: Path, second_dir: Path) -> dict[str, Any] | None:
    """What the two reads of one benchmark shared, and which side could have moved (issues #92 and #90).

    A path that only judges can move the judgement, so the record has to show the generations behind the two reads
    were the same. A path that runs the model's code can move the code, the run of it, or both. When the two reads
    produced different answers the repeat read the generation, and the record says which side moved instead of
    calling the difference the judging path's noise (issue #68, PR #80 review round 5). A dir the harness wrote no
    per-item rows for is not a scored read, so this names nothing and the caller pairs by the harness's item id
    alone.
    """
    left, right = item_entries(first_dir, task), item_entries(second_dir, task)
    common = sorted(set(left) & set(right))
    if not common:
        return None
    same = sum(1 for key in common
               if read_path(left[key]) is not None and read_path(left[key]) == read_path(right[key]))
    side = "execution" if task in EXECUTION_BENCHMARKS else "judge"
    return {"measured": side if same == len(common) else "generation",
            "generations_equal_count": same, "generations_matched": same == len(common),
            "paired_by": HARNESS_ITEM_KEY.get(task, "doc_id")}


def judge_pairing(task: str, first_dir: Path, second_dir: Path) -> dict[str, Any] | None:
    """`item_pairing` for a benchmark scored by a judge, kept for the reader that names it (issue #92)."""
    return item_pairing(task, first_dir, second_dir)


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
    not one measurement read twice. The sandbox is part of it for a benchmark that runs the model's code: the
    image the tests ran in, and the dependencies it carries, are what made the answer pass or fail (issues #90
    and #92). A setting the snapshot does not name is not called a setting the run read under.
    """
    gen = snapshot.get("generation_config")
    gen = gen if isinstance(gen, dict) else {}
    model_args = snapshot.get("model_args")
    model_args = model_args if isinstance(model_args, dict) else {}
    sandbox = snapshot.get("sandbox")
    sandbox = sandbox if isinstance(sandbox, dict) else {}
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
            "sandbox": {key: value for key, value in sorted(sandbox.items())
                        if key in ("engine", "image")} or None,
            "decoding": {key: value for key, value in sorted(gen.items())
                         if key not in ("max_tokens", "max_new_tokens")} or None}


# Per-item field names come from the harness (issue #12): gsm8k logs `exact_match` with a
# `filter`, ifeval logs `prompt_level_strict_acc`. The names are taken as given.
HARNESS_FIELDS = {
    "gsm8k": ("exact_match", "flexible-extract"),
    "ifeval": ("prompt_level_strict_acc", None),
    # AA-LCR is scored by an LLM judge that writes one metric, `acc`, per item (issue #92).
    "aa_lcr": ("acc", None),
    # SciCode is scored by running the model's code against each subproblem's tests. The metric names are the
    # ones the adapter declares, and the per-item value is the step number the dataset put on it (issue #90).
    "scicode": ("main_problem_pass_rate", None),
}

# The name each harness puts on an item. The pairing a noise record has to be checked against is read on that
# name, so a record that pairs by something else does not show the two reads hit the same items
# (issue #68, PR #80 review round 5; issues #92 and #90).
HARNESS_ITEM_KEY = {"gsm8k": "doc_id", "ifeval": "doc_id", "aa_lcr": "sample_id", "scicode": "sample_id"}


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
    run wrote (issue #12, issues #92 and #90).

    An item the judge produced no usable verdict for, or whose code the sandbox could not run, is not in the
    result: those are not wrong answers, they are items this run could not read. The statuses are named by
    `item_entries`, and the paired test is read on the items both sides could read (docs/proposal.md 7-A-5,
    issue #8).

    For SciCode the item the harness can read is one subproblem, so the keys name the problem and the step the
    dataset put on it (issue #90).
    """
    field = field or HARNESS_FIELDS.get(task, (None, None))[0]
    if field is None:
        return {}
    entries = item_entries(arm_dir, task, field)
    if entries:
        # The result is read on the level the metric the record prints is read on, so a step-level interval is not
        # put under a problem-level delta (issue #90, issue #12). A step the sandbox could not run is named by
        # `unusable_names` instead of being read as wrong.
        return {key: entry["correct"] for key, entry in entries.items()
                if entry.get("usable") and entry.get("correct") is not None}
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
        # The name and the level the pairing is read on are named whether or not the sample resolved to an
        # interval, since a run with no pair on that level still read on it (issue #90, issue #12).
        entry["paired_by"] = HARNESS_ITEM_KEY.get(task, "doc_id")
        entry["paired_level"] = PAIR_LEVEL.get(task, "item")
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
        unusable_b = unusable_names(item_entries(base_dir, task, field)) if base_dir else {}
        unusable_a = unusable_names(item_entries(edited_dir, task, field)) if edited_dir else {}
        if unusable_b or unusable_a:
            # The interval is read on the items both sides could read, so the items the judge could not verdict
            # or the code the sandbox could not run are named instead of counted as wrong (docs/proposal.md
            # 7-A-5, issue #8, issues #92 and #90).
            entry[UNUSABLE_FIELD.get(task, "judge_unusable")] = {"before": unusable_b, "after": unusable_a}
        if task in EXECUTION_BENCHMARKS and base_dir and edited_dir:
            # Both levels are kept apart: the delta above is the problem-level rate the report printed, and the
            # step level is read on the steps both arms executed (issue #90, issue #12).
            entry["metrics"] = {"before": report_metrics(before["scores"].get(task, {})),
                                "after": report_metrics(after["scores"].get(task, {}))}
            entry["subproblem_pairs"] = subproblem_pairs(base_dir, edited_dir, task, seed, n_resamples)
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


def report_metrics(report: dict) -> dict[str, dict]:
    """The metrics an evalscope report names, each with the count it was read on (issue #90).

    SciCode's two metrics have different denominators, so a rate read on one is not a rate read on the other and
    the record has to keep them apart.
    """
    out: dict[str, dict] = {}
    for metric in (report.get("metrics") or []):
        if not isinstance(metric, dict):
            continue
        score = metric.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            out[str(metric.get("name"))] = {"score": float(score), "num": metric.get("num")}
    return out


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
