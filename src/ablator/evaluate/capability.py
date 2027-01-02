"""Capability evaluation: external-process launcher for lm-eval (docs/evaluation.md 4.3).

We run and aggregate with the harness itself; this module only launches it,
normalizes results into runs/, and manages before/after comparison. The
harness version is recorded in the manifest.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

_ORIG_SUBPROCESS_RUN = subprocess.run

import yaml

from ..artifacts import check_message
from ..config import (
    cap_keys,
    consumed_cap_keys,
    greedy_from,
    harness_cap,
    harness_gen_kwargs,
    hand_cap_to_backend,
    parse_gen_kwargs,
    read_cap,
    validate_capability_red_flags,
)
from statistics import NormalDist

from .capability_diagnostics import (
    compare_task_degeneration,
    compare_task_truncation,
    evaluate_task_red_flags,
    extract_lm_eval_responses,
    item_flip_stats,
    parse_item_score,
)
from .stats import bootstrap_ci, bootstrap_ci_by_counts, sample_sd, tost_equivalence
from ..jsonl import read_lines


# The names are lm-eval task names, matched exactly. `gpqa_diamond` is the dataset config, not a task, so lm-eval
# raised "Tasks not found" before any task ran; the zero-shot multiple-choice task is read by log-likelihood like
# `mmlu`, so its score does not move with the generation budget (issue #383).
DEFAULT_TASKS = [
    "mmlu_pro",
    "gsm8k_cot",
    "gpqa_diamond_zeroshot",
    "mmlu",
    "ifeval",
]

# Lightweight subset for trial-stage evaluation (docs/evaluation.md 4.3).
SMOKE_TASKS = ["gsm8k", "ifeval"]


# The harnesses launched as a command on PATH, not as a module of this Python. They are often installed in an
# environment of their own (`uv tool install`) to keep their dependencies apart, where an import from this process
# finds nothing (issue #617).
COMMAND_HARNESSES = ("evalscope", "harbor")
# The backend evalscope reaches the run's server through: the OpenAI-compatible endpoint the caller started (issue #667).
EVALSCOPE_EVAL_TYPE = "openai_api"
# The API format harbor hands an agent for the run's OpenAI-compatible server (issue #755).
HARBOR_API_FORMAT = "openai_chat_completions"
# The evalscope flags that decide which model answered (issue #667). The API key is not one of them: it is the
# credential the endpoint asks for, so it is still handed on through the harness arguments (review round 2).
EVALSCOPE_MODEL_FLAGS = ("--model", "--model-id", "--eval-type", "--api-url")
# The evalscope flag that repeats benchmark measurements: ablator orchestrates repeats itself so per-repeat scores,
# mean, sample SD, per-item accuracy fractions, and repeat-count parity are recorded cleanly (issue #920).
EVALSCOPE_REPEAT_FLAGS = ("--repeats",)
# Metadata file written inside a repeated evalscope run container listing the exact repeat subdirs (issue #920).
EVALSCOPE_REPEATS_FILE = "evalscope_repeats.json"
# The flags of `harbor run` (0.28) that decide which model answered and where it was asked: the run sets them from the
# endpoint and --server-model. `-m/--model` can be named more than once, so naming it again runs a second model
# beside the first; `--sm` is the short name of the parsing switch; a job config (`-c/--config`) names the agents and
# their models itself (issue #839).
HARBOR_MODEL_FLAGS = ("-m", "--model", "--base-url", "--api-format", "--skip-model-parsing-and-provider-mapping",
                      "--sm", "-c", "--config")

# The harness flags that set how many trials harbor runs and how many at once: one named again in --harness-args is read
# after the run's own, so the estimate cannot take the values the run named (issue #866, review round 1). `-n` is
# taken as harbor's short form of --n-concurrent (assumed, not read from harbor).
HARBOR_ROUND_FLAGS = ("--n-concurrent", "-n", "-k", "--n-attempts", "--n-samples")
# The flags that scale a Harbor task's time limits, and the fields the job's config names them under (issue #912).
HARBOR_TIMEOUT_FLAGS = ("--timeout-multiplier", "--agent-timeout-multiplier", "--verifier-timeout-multiplier",
                        "--agent-setup-timeout-multiplier", "--environment-build-timeout-multiplier")
HARBOR_TIMEOUT_FIELDS = ("timeout_multiplier", "agent_timeout_multiplier", "verifier_timeout_multiplier",
                         "agent_setup_timeout_multiplier", "environment_build_timeout_multiplier")
HARBOR_TIMEOUT_PHASES = ("agent", "verifier", "agent_setup", "environment_build")


def harbor_timeouts(config: dict) -> dict | None:
    """The multiplier each phase's time limit ran under, as Harbor resolves it: a phase's own multiplier, else the
    global one, else 1 (issue #912). Resolved, a run that names `--agent-timeout-multiplier 1` and one that names
    nothing are one condition (PR #913 review round 1).

    A config that could not be read names no limits: None, which no comparison reads as matching. A readable config
    that names none of the fields was written by a Harbor without multipliers, whose trials ran under each task's own
    limits, so it is read as 1 for every phase (assumed from Harbor 0.28's JobConfig, which writes
    `timeout_multiplier` with its default 1.0 on every job; PR #913 review round 7)."""
    if not config:
        return None
    overall = config.get("timeout_multiplier")
    overall = 1.0 if overall is None else float(overall)
    resolved = {}
    for phase in HARBOR_TIMEOUT_PHASES:
        own = config.get(f"{phase}_timeout_multiplier")
        resolved[phase] = overall if own is None else float(own)
    return resolved


def timeouts_scaled(timeouts: dict | None) -> bool:
    """Whether any phase ran under a limit other than the benchmark's own (issue #912)."""
    return any(value != 1.0 for value in (timeouts or {}).values())


def timeout_problem(timeouts: dict | None, reason: str | None) -> str | None:
    """Why a Harbor job's limits and the reason the call named do not go together, or None (issue #912)."""
    if timeouts_scaled(timeouts) and not reason:
        return (f"the Harbor job ran under scaled time limits {timeouts}, and the call named no --timeout-reason; "
                "name why and run it again (issue #912)")
    if reason and timeouts is not None and not timeouts_scaled(timeouts):
        return f"--timeout-reason names a reason, but the Harbor job ran under its own time limits {timeouts} (issue #912)"
    return None


def timeouts_from_flags(args: list[str] | None) -> tuple[dict | None, list[str]]:
    """The limits an argument list's time-limit flags resolve to, as Harbor resolves them (the last value of a flag
    holds; a phase's own multiplier wins over the global one), and the flags whose value cannot be read (PR #913
    review rounds 2 and 5). No such flag names no limits: None."""
    args = list(args or [])
    fields, unreadable = {}, set()
    for i, arg in enumerate(args):
        head, sep, attached = arg.partition("=")
        if head not in HARBOR_TIMEOUT_FLAGS:
            continue
        value = attached if sep else (args[i + 1] if i + 1 < len(args) else "")
        field = HARBOR_TIMEOUT_FIELDS[HARBOR_TIMEOUT_FLAGS.index(head)]
        try:
            fields[field] = float(value)
            unreadable.discard(head)
        except ValueError:
            unreadable.add(head)
    return (harbor_timeouts(fields) if fields or unreadable else None), sorted(unreadable)


# What harbor 0.28 writes into a job's config when the call named no count: one trial per task (`n_samples`) and four
# at once (`n_concurrent_trials`), read from `harbor/models/job/config.py` of 0.28.0 (issue #905).
HARBOR_CONFIG_DEFAULTS = {"n_samples": 1, "n_concurrent_trials": 4}
# The error types `harbor jobs resume -f` removes by default before it resumes: a trial an interruption cut short
# ends with `CancelledError` (harbor 0.28.0, `harbor/cli/jobs.py`), so it is run again rather than read (issue #905).
HARBOR_RESUME_RETRY_ERRORS = ("CancelledError",)
# The file beside the job dirs that names each call that ran a job: when it started and ended, and whether it began
# the job or resumed it (issue #905). A call that harbor's run was interrupted in writes no record, so the times are
# kept here as the call goes.
HARBOR_SESSIONS = "harbor_sessions.json"
# The fields of a server record (`ablator-llama-cpp serve --record-file`) that name one running process rather than
# the server's configuration: a restart changes them and nothing that answered (PR #906 review round 5).
SERVER_PROCESS_KEYS = ("process", "instance_id")
# How long an interrupted call waits for harbor to close the trials it was running before it kills it (issue #905).
HARBOR_STOP_GRACE_SECONDS = 600
# `subprocess.run` as this module was loaded with: a call handed it (no test replaced it) launches harbor through
# `run_letting_harbor_stop`, so an interruption reaches harbor the way harbor closes its trials (issue #905).
_SUBPROCESS_RUN = subprocess.run


def flags_named(args: list[str] | None, flags) -> list[str]:
    """The flags of `flags` an argument list names: `--flag`, `--flag=value`, or a short flag with its value attached
    (`-mvalue`), as the CLI parsers read them (issue #839)."""
    named = set()
    for arg in args or []:
        head = arg.split("=", 1)[0]
        for flag in flags:
            if head == flag or (len(flag) == 2 and flag[0] == "-" and flag[1] != "-" and arg.startswith(flag)
                                and not arg.startswith("--")):
                named.add(flag)
    return sorted(named)


def evalscope_eval_type(run_dir: Path) -> str | None:
    """The backend evalscope's own config snapshot names for the run, or None when it wrote none (issue #667)."""
    path = Path(run_dir) / "configs" / "task_config.yaml"
    if not path.is_file():
        return None
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    value = data.get("eval_type") if isinstance(data, dict) else None
    return str(value) if value is not None else None


def validate_repeats(repeats: Any, *, runner: str) -> int | None:
    """Validate an agentic repeat count: `None` or positive int (`>= 1`, not bool), evalscope only (issue #920)."""
    if repeats is None:
        return None
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"--repeats must be an integer >= 1, got {repeats!r} (issue #920)")
    if runner != "evalscope":
        raise RuntimeError(
            f"Runner '{runner}' does not support --repeats; --repeats is supported only by evalscope (issue #920)"
        )
    return int(repeats)


def _new_repeat_stamp(out_dir: Path) -> str:
    """Create a fresh timestamped dir name matching STAMP_RE that sorts strictly after any existing stamp."""
    from datetime import datetime, timedelta

    existing = [p.name for p in out_dir.iterdir() if p.is_dir() and STAMP_RE.match(p.name)] if out_dir.is_dir() else []
    max_order = max((stamp_order(name) for name in existing), default="")
    now = datetime.now()
    for _ in range(10000):
        candidate = now.strftime("%Y%m%d_%H%M%S_%f")
        if not (out_dir / candidate).exists() and (not max_order or stamp_order(candidate) > max_order):
            return candidate
        now += timedelta(microseconds=1)
    if existing and max_order and len(max_order) >= 8:
        year = min(9999, int(max_order[:4]) + 1)
        for seq in range(1, 100000):
            candidate = f"{year:04d}0101_000000_{seq:06d}"
            if not (out_dir / candidate).exists():
                return candidate
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def evalscope_repeats_meta(arm_dir: Path, no_timestamp: bool = False) -> dict[str, Any] | None:
    """Read and validate the repeat manifest inside an evalscope run dir, or None for a single run (issue #920).

    Raises RuntimeError when `evalscope_repeats.json` exists but is corrupt, incomplete, or points outside the run
    directory so a truncated repeated run is never silently read as complete.
    """
    run = evalscope_run_dir(arm_dir, no_timestamp)
    meta_path = run / EVALSCOPE_REPEATS_FILE
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"{meta_path} cannot be read as repeat metadata: {exc} (issue #920)") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"{meta_path} does not hold a JSON object (issue #920)")
    repeats = data.get("repeats")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise RuntimeError(f"{meta_path} names invalid repeats={repeats!r} (issue #920)")
    completed = data.get("completed_repeats", repeats)
    if isinstance(completed, bool) or not isinstance(completed, int) or completed != repeats:
        raise RuntimeError(
            f"{meta_path} names completed_repeats={completed!r} for repeats={repeats} (issue #920)"
        )
    rel_dirs = data.get("repeat_dirs")
    if not isinstance(rel_dirs, list) or len(rel_dirs) != repeats:
        raise RuntimeError(
            f"{meta_path} names {len(rel_dirs) if isinstance(rel_dirs, list) else 'no'} repeat_dirs for "
            f"repeats={repeats} (issue #920)"
        )
    run_resolved = run.resolve()
    resolved_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for rel in rel_dirs:
        if not isinstance(rel, str) or not rel.strip():
            raise RuntimeError(f"{meta_path} holds an invalid repeat dir entry {rel!r} (issue #920)")
        target = (run / rel).resolve()
        if not target.is_relative_to(run_resolved) or target == run_resolved:
            raise RuntimeError(f"{meta_path} repeat dir {rel!r} escapes {run} (issue #920)")
        if not target.is_dir():
            raise RuntimeError(f"{meta_path} repeat dir {rel!r} is missing under {run} (issue #920)")
        if target in seen_dirs:
            raise RuntimeError(f"{meta_path} names duplicate repeat dir {rel!r} (issue #920)")
        seen_dirs.add(target)
        resolved_dirs.append(target)
    return {**data, "repeats": int(repeats), "completed_repeats": int(repeats), "resolved_dirs": resolved_dirs}


def evalscope_repeat_dirs(arm_dir: Path, no_timestamp: bool = False) -> list[Path] | None:
    """Resolved per-repeat run dirs for a repeated evalscope run, or None for a single run (issue #920)."""
    meta = evalscope_repeats_meta(arm_dir, no_timestamp)
    return list(meta["resolved_dirs"]) if meta is not None else None


def _repeat_label(repeat_dir: Path, idx: int, total: int) -> str:
    """Human-readable label for a repeat dir (e.g. `repeat_01`)."""
    width = max(2, len(str(total)))
    for part in reversed(repeat_dir.parts):
        if part.startswith("repeat_"):
            return part
    return f"repeat_{idx:0{width}d}"


def _aggregate_evalscope_reports(
    benchmark: str,
    repeat_reports: list[dict[str, Any]],
    *,
    repeats: int,
    items_read: list[str] | None = None,
    per_repeat_items_read: list[list[str]] | None = None,
) -> dict[str, Any]:
    """Aggregate per-repeat evalscope reports into mean, sample SD (ddof=1), and repeat_scores (issue #920)."""
    if len(repeat_reports) != repeats:
        raise RuntimeError(
            f"{benchmark} produced {len(repeat_reports)} report(s) for repeats={repeats}; "
            "refusing to aggregate an incomplete repeated measurement (issue #920)"
        )
    if per_repeat_items_read is not None and len(per_repeat_items_read) != repeats:
        raise RuntimeError(
            f"{benchmark} produced {len(per_repeat_items_read)} per-repeat item set(s) for repeats={repeats} "
            "(issue #920)"
        )
    uniform_items_read: list[str] | None = None
    if per_repeat_items_read is not None:
        normalized_sets = [sorted(s) for s in per_repeat_items_read]
        if len({tuple(s) for s in normalized_sets}) == 1:
            uniform_items_read = list(normalized_sets[0])
    elif items_read is not None:
        normalized_sets = None
        uniform_items_read = sorted(items_read)
    else:
        normalized_sets = None
    primary_metrics: list[dict[str, Any]] = []
    for idx, rep in enumerate(repeat_reports, start=1):
        metric = _report_metric(rep)
        if metric is None:
            raise RuntimeError(
                f"{benchmark} repeat {idx}/{repeats} wrote a report with no numeric score (issue #920)"
            )
        primary_metrics.append(metric)
    primary_names = [str(m.get("name")) for m in primary_metrics]
    if len(set(primary_names)) > 1:
        raise RuntimeError(
            f"{benchmark} repeats disagree on primary metric name ({primary_names}), "
            "so they cannot be averaged as one metric (issue #920)"
        )
    primary_name = primary_names[0]

    metric_order: list[str] = []
    per_repeat_maps: list[dict[str, dict[str, Any]]] = []
    for rep in repeat_reports:
        by_name: dict[str, dict[str, Any]] = {}
        for m in (rep.get("metrics") or []):
            if not isinstance(m, dict):
                continue
            val = m.get("score")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                name = str(m.get("name"))
                by_name[name] = m
                if name not in metric_order:
                    metric_order.append(name)
        per_repeat_maps.append(by_name)

    agg_metrics: list[dict[str, Any]] = []
    for name in metric_order:
        if not all(name in m_map for m_map in per_repeat_maps):
            continue
        vals = [float(m_map[name]["score"]) for m_map in per_repeat_maps]
        mean_val = sum(vals) / len(vals)
        sd_val = sample_sd(vals)
        nums = [m_map[name].get("num") for m_map in per_repeat_maps]
        int_nums = [n for n in nums if isinstance(n, int) and not isinstance(n, bool)]
        if name == primary_name and normalized_sets is not None:
            num_val: int | None = len(uniform_items_read) if uniform_items_read is not None else None
            per_rep_num = [len(s) for s in normalized_sets] if uniform_items_read is None else None
        elif name == primary_name and uniform_items_read is not None:
            num_val = len(uniform_items_read)
            per_rep_num = None
        elif len(int_nums) == repeats and len(set(int_nums)) == 1:
            num_val = int_nums[0]
            per_rep_num = None
        else:
            num_val = None
            per_rep_num = int_nums if len(int_nums) == repeats and len(set(int_nums)) > 1 else None
        m_entry: dict[str, Any] = {
            "name": name,
            "score": mean_val,
            "mean": mean_val,
            "std": float(sd_val) if sd_val is not None else None,
            "std_ddof": 1,
            "repeat_scores": vals,
            "repeats": repeats,
            "completed_repeats": len(vals),
            "num": num_val,
        }
        if per_rep_num is not None:
            m_entry["per_repeat_num"] = per_rep_num
        agg_metrics.append(m_entry)

    primary_entry = next(m for m in agg_metrics if m["name"] == primary_name)
    out: dict[str, Any] = {
        "name": benchmark,
        "primary_metric_identity": {"name": primary_name},
        "repeats": repeats,
        "completed_repeats": repeats,
        "repeat_scores": list(primary_entry["repeat_scores"]),
        "mean": primary_entry["mean"],
        "std": primary_entry["std"],
        "std_ddof": 1,
        "std_read_as": (
            "sample standard deviation (ddof=1) across repeat scores (issue #920)"
            if primary_entry["std"] is not None
            else "unmeasured: 1 repeat has no degrees of freedom for sample standard deviation (ddof=1) (issue #920)"
        ),
        "metrics": agg_metrics,
        "per_repeat_reports": repeat_reports,
    }
    if uniform_items_read is not None:
        out["items_read"] = uniform_items_read
    if normalized_sets is not None:
        out["per_repeat_items_read"] = normalized_sets
    return out


def side_repeats(
    record: Mapping[str, Any] | None,
    arm_dir: Path | None,
    task: str,
    no_timestamp: bool = False,
) -> int | dict[str, Any]:
    """Effective repeat count for one side of a benchmark comparison, or a conflict/unreadable marker (issue #920).

    An unrepeated measurement has effective repeat count 1. When both the result record and the on-disk run dir
    exist and disagree on the repeat count (or repeat metadata on disk is corrupt), returns a dict marker so
    `same_repeats` refuses to treat the sides as one measurement.
    """
    record_rep: int | None = None
    if isinstance(record, Mapping):
        top_rep = record.get("repeats")
        score_entry = (record.get("scores") or {}).get(task) if isinstance(record.get("scores"), Mapping) else None
        task_rep = score_entry.get("repeats") if isinstance(score_entry, Mapping) else None
        for label, val in (("record.repeats", top_rep), (f"scores.{task}.repeats", task_rep)):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 1):
                return {"unreadable": f"invalid {label}={val!r} (issue #920)"}
        if top_rep is not None and task_rep is not None and top_rep != task_rep:
            return {
                "conflict": f"record names repeats={top_rep} while scores[{task!r}] names repeats={task_rep} "
                            "(issue #920)"
            }
        completed = record.get("completed_repeats")
        if top_rep is not None and completed is not None and (
            isinstance(completed, bool) or not isinstance(completed, int) or completed != top_rep
        ):
            return {
                "conflict": f"record names completed_repeats={completed!r} for repeats={top_rep} (issue #920)"
            }
        task_completed = score_entry.get("completed_repeats") if isinstance(score_entry, Mapping) else None
        if task_rep is not None and task_completed is not None and (
            isinstance(task_completed, bool) or not isinstance(task_completed, int) or task_completed != task_rep
        ):
            return {
                "conflict": f"scores[{task!r}] names completed_repeats={task_completed!r} for repeats={task_rep} "
                            "(issue #920)"
            }
        record_rep = task_rep if task_rep is not None else top_rep

    dir_rep: int | None = None
    if arm_dir is not None and task not in AGENT_BENCHMARKS:
        try:
            meta = evalscope_repeats_meta(arm_dir, no_timestamp)
        except RuntimeError as exc:
            return {"unreadable": str(exc)}
        if meta is not None:
            dir_rep = int(meta["repeats"])
        else:
            snap = evalscope_snapshot(arm_dir, task, no_timestamp)
            snap_rep = snap.get("repeats") if isinstance(snap, Mapping) else None
            if isinstance(snap_rep, int) and not isinstance(snap_rep, bool) and snap_rep >= 1:
                dir_rep = snap_rep

    if record_rep is not None and dir_rep is not None and record_rep != dir_rep:
        return {
            "conflict": f"record names repeats={record_rep} while {arm_dir} names repeats={dir_rep} (issue #920)"
        }
    if arm_dir is not None and task not in AGENT_BENCHMARKS and dir_rep is None and record_rep is not None and record_rep > 1:
        return {
            "conflict": f"record names repeats={record_rep} while {arm_dir} has no {EVALSCOPE_REPEATS_FILE} "
                        "(issue #920)"
        }
    if dir_rep is not None:
        return dir_rep
    if record_rep is not None:
        return record_rep
    return 1


def same_repeats(left: int | dict[str, Any], right: int | dict[str, Any]) -> bool:
    """Whether two sides measured with the same verified repeat count (issue #920)."""
    if isinstance(left, dict) or isinstance(right, dict):
        return False
    return int(left) == int(right)


def command_version(command: str) -> dict[str, Any]:
    """The version a harness launched from PATH answers, with the absolute path launched and where the version was
    read from (issue #617).

    A command that is not on PATH could not be launched, so it is named as not installed. A command that is there but
    names no version is named as unknown with the reason, rather than as not installed.
    """
    path = shutil.which(command)
    if path is None:
        return {"version": "not-installed", "command": None,
                "read_from": f"no `{command}` on PATH, so the run could not launch it"}
    try:
        proc = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"version": "unknown", "command": path,
                "read_from": f"`{path} --version` did not answer ({type(exc).__name__})"}
    text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    match = re.search(r"\d+(?:\.\d+)+[\w.+-]*", text)
    if proc.returncode != 0 or match is None:
        return {"version": "unknown", "command": path,
                "read_from": f"`{path} --version` exited {proc.returncode} and named no version"}
    return {"version": match.group(0), "command": path, "read_from": f"`{path} --version`"}


def harness_version(harness: str) -> str:
    """The version of the harness the run launched, as this environment has it installed.

    The harness is not a dependency of ablator, so a run that cannot import it says so in the record instead of
    reading as an evaluation that happened (docs/evaluation.md 4.3, issue #92). A harness launched as a command on
    PATH is read from that command, since it may live in an environment this process cannot import from
    (issue #617).
    """
    if harness in COMMAND_HARNESSES:
        return command_version(harness)["version"]
    try:
        module = importlib.import_module(harness)
    except ImportError:
        return "not-installed"
    return getattr(module, "__version__", "unknown")


def _lm_eval_version() -> str:
    return harness_version("lm_eval")


def validate_requested_cap(
    raw: Mapping[str, Any],
    *,
    requested_cap: Any,
    model_backend: str,
    results_location: str,
) -> None:
    """Verify no lm-eval task overrode the requested generation token cap (PR #628 review round 9)."""
    if requested_cap is None:
        return
    other = {
        task: cap
        for task, config in (raw.get("configs") or {}).items()
        # read the way the requested cap was, so `1e3` and `1000` are one cap (issue #817)
        if (cap := harness_cap((config or {}).get("generation_kwargs") or {}, model_backend)) is not None
        and str(cap) != str(requested_cap)
    }
    if other:
        raise RuntimeError(
            f"the cap named for this run is {requested_cap!r}, but under the {model_backend} "
            f"backend these tasks ran under their own: {other}; the harness's results stay in "
            f"{results_location} and are not read as a run under the named cap"
        )


def _assert_no_env_provider_keys(
    payload: Any,
    *,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Fail fast if any active provider API key from `environ` appears anywhere in `payload` (#914)."""
    from urllib.parse import unquote, unquote_plus

    from ..api_provider import _collect_secrets_by_tier, _iter_strings

    env_long_secrets, _, _ = _collect_secrets_by_tier(environ=environ, extra_secrets=())
    if not env_long_secrets:
        return
    for loc, text in _iter_strings(payload):
        decoded_candidates = (text, unquote(text), unquote_plus(text))
        for secret in env_long_secrets:
            if any(secret in cand for cand in decoded_candidates):
                raise RuntimeError(
                    f"REFUSED to write record: API key leaked into field {loc} (issue #914)"
                )


def _extract_lm_eval_model_args_base_url_secrets(model_args: Any) -> list[str]:
    """Extract URL credential substrings from `base_url` inside lm-eval `model_args`, if present (#1504)."""
    if not model_args:
        return []
    from ..api_provider import extract_url_credentials

    found: list[str] = []
    if isinstance(model_args, Mapping):
        raw_url = model_args.get("base_url")
        if isinstance(raw_url, str):
            found.extend(extract_url_credentials(raw_url))
        return list(dict.fromkeys(found))
    if not isinstance(model_args, str):
        return []
    text = model_args.strip()
    if not text:
        return []
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, RecursionError):
            return []
        if isinstance(parsed, Mapping) and isinstance(parsed.get("base_url"), str):
            found.extend(extract_url_credentials(parsed["base_url"]))
        return list(dict.fromkeys(found))
    from ..vllm_determinism import _split_model_args_string

    for part in _split_model_args_string(text):
        if "=" not in part:
            continue
        k, raw_v = part.split("=", 1)
        if k.strip() != "base_url":
            continue
        val = raw_v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        found.extend(extract_url_credentials(val))
    return list(dict.fromkeys(found))


def _sanitize_lm_eval_model_args_base_url(
    model_args: Any,
    *,
    preserve_non_secret_query: bool = False,
) -> Any:
    """Sanitize ONLY the `base_url` entry inside lm-eval `model_args`, leaving all other fields intact (#1504)."""
    if not model_args:
        return model_args
    from ..api_provider import (
        sanitize_url_preserving_non_secret_query,
        sanitize_url_without_credentials,
    )

    sanitize_url = (
        sanitize_url_preserving_non_secret_query
        if preserve_non_secret_query
        else sanitize_url_without_credentials
    )
    if isinstance(model_args, Mapping):
        raw_url = model_args.get("base_url")
        if isinstance(raw_url, str):
            clean_url = sanitize_url(raw_url)
            if clean_url != raw_url:
                return {**model_args, "base_url": clean_url}
        return model_args
    if not isinstance(model_args, str):
        return model_args
    text = model_args.strip()
    if not text:
        return model_args
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, RecursionError):
            return model_args
        if isinstance(parsed, Mapping) and isinstance(parsed.get("base_url"), str):
            raw_url = parsed["base_url"]
            clean_url = sanitize_url(raw_url)
            if clean_url != raw_url:
                updated = dict(parsed)
                updated["base_url"] = clean_url
                return json.dumps(updated, ensure_ascii=False, sort_keys=True)
        return model_args
    from ..vllm_determinism import _split_model_args_string

    parts = _split_model_args_string(text)
    new_parts: list[str] = []
    changed = False
    for part in parts:
        if "=" in part:
            k, raw_v = part.split("=", 1)
            if k.strip() == "base_url":
                stripped_v = raw_v.strip()
                quote = ""
                inner = stripped_v
                if len(stripped_v) >= 2 and stripped_v[0] == stripped_v[-1] and stripped_v[0] in ("'", '"'):
                    quote = stripped_v[0]
                    inner = stripped_v[1:-1]
                clean_url = sanitize_url(inner)
                if clean_url != inner:
                    changed = True
                    new_parts.append(f"{k}={quote}{clean_url}{quote}")
                    continue
        new_parts.append(part)
    return ",".join(new_parts) if changed else model_args


def _scrub_lm_eval_results_record(
    raw: Any,
    *,
    env: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
) -> tuple[Any, bool]:
    """Scrub credential-bearing `base_url` and provider secrets from an lm-eval results JSON object (#1504)."""
    from ..api_provider import sanitize_secret_text, sanitize_url_without_credentials

    changed = False

    def _walk(node: Any) -> Any:
        nonlocal changed
        if isinstance(node, Mapping):
            out: dict[Any, Any] = {}
            for k, v in node.items():
                if isinstance(k, str):
                    out_k: Any = sanitize_secret_text(k, environ=env, extra_secrets=extra_secrets)
                    if out_k != k:
                        changed = True
                else:
                    out_k = k
                val = v
                if k == "model_args":
                    cleaned_ma = _sanitize_lm_eval_model_args_base_url(val)
                    if cleaned_ma != val:
                        changed = True
                        val = cleaned_ma
                elif k == "base_url" and isinstance(val, str):
                    cleaned_url = sanitize_url_without_credentials(val)
                    if cleaned_url != val:
                        changed = True
                        val = cleaned_url
                out[out_k] = _walk(val)
            return out
        if isinstance(node, (list, tuple)):
            return [_walk(item) for item in node]
        if isinstance(node, str):
            cleaned_s = sanitize_secret_text(node, environ=env, extra_secrets=extra_secrets)
            if cleaned_s != node:
                changed = True
            return cleaned_s
        return node

    return _walk(raw), changed


def _scrub_lm_eval_raw_results_file(
    path: Path,
    raw: Any,
    *,
    env: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
) -> bool:
    """Sanitize credential-bearing `base_url` and provider secrets in persisted lm-eval results JSON (#1504)."""
    if not isinstance(raw, dict):
        return False
    scrubbed, changed = _scrub_lm_eval_results_record(raw, env=env, extra_secrets=extra_secrets)
    if changed:
        raw.clear()
        raw.update(scrubbed)
        _atomic_write_text(path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
        return True
    return False


def _scrub_newly_written_lm_eval_results(
    root_dir: Path,
    before: Mapping[Path, tuple[int, int, str]],
    *,
    env: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
) -> tuple[list[Path], list[Path]]:
    """Scrub all newly written/modified lm-eval results JSON files under `root_dir` (#1504).

    Leaves untouched pre-existing files (matching `before`) and symlinks / out-of-root paths intact.
    For each newly written/modified results file:
    - Loads JSON and scrubs credential-bearing `base_url` and provider/URL secrets in place via
      `_atomic_write_text` (preserving file permissions).
    - Fails closed by unlinking files that are unreadable, non-UTF-8, truncated/malformed JSON,
      non-object JSON, or cannot be atomically rewritten, so credentials cannot survive on disk.

    Returns `(written_valid_paths, removed_malformed_paths)`.
    """
    import hashlib

    root = Path(root_dir)
    if not root.is_dir() or root.is_symlink():
        return [], []
    try:
        root_resolved = root.resolve()
    except OSError:
        return [], []

    before_lookup: dict[Path, tuple[int, int, str]] = {}
    for prev_path, prev_sig in before.items():
        p = Path(prev_path)
        before_lookup[p] = prev_sig
        try:
            before_lookup[p.resolve()] = prev_sig
        except OSError:
            pass

    def _is_contained_non_symlink(candidate: Path) -> bool:
        try:
            rel = candidate.relative_to(root)
        except ValueError:
            return False
        cur = root
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                return False
        try:
            return candidate.resolve().is_relative_to(root_resolved)
        except OSError:
            return False

    written_valid: list[Path] = []
    removed_malformed: list[Path] = []

    def _fail_closed_remove(candidate: Path) -> None:
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass
        removed_malformed.append(candidate)

    for path in sorted(root.rglob("*results*.json")):
        if not _is_contained_non_symlink(path):
            continue
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError:
            _fail_closed_remove(path)
            continue
        if not stat.S_ISREG(st.st_mode):
            continue

        prev_sig = before_lookup.get(path)
        if prev_sig is None:
            try:
                prev_sig = before_lookup.get(path.resolve())
            except OSError:
                prev_sig = None

        if prev_sig is not None and (st.st_mtime_ns, st.st_size) == (prev_sig[0], prev_sig[1]):
            try:
                digest = hashlib.sha256()
                with open(path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        digest.update(chunk)
            except FileNotFoundError:
                continue
            except OSError:
                _fail_closed_remove(path)
                continue
            if (st.st_mtime_ns, st.st_size, digest.hexdigest()) == prev_sig:
                continue

        try:
            raw_text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        except (UnicodeDecodeError, OSError):
            _fail_closed_remove(path)
            continue

        try:
            raw = json.loads(raw_text)
        except (json.JSONDecodeError, RecursionError):
            _fail_closed_remove(path)
            continue
        if not isinstance(raw, dict):
            _fail_closed_remove(path)
            continue

        try:
            scrubbed, changed = _scrub_lm_eval_results_record(
                raw,
                env=env,
                extra_secrets=extra_secrets,
            )
        except RecursionError:
            _fail_closed_remove(path)
            continue

        if changed:
            try:
                _atomic_write_text(
                    path,
                    json.dumps(scrubbed, ensure_ascii=False, indent=2) + "\n",
                )
            except OSError:
                _fail_closed_remove(path)
                continue
        written_valid.append(path)

    return written_valid, removed_malformed


def _assert_no_provider_secrets_in_live_lm_eval(
    payload: Sequence[str] | Mapping[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
    owned_model_args_flag_idx: int | None = None,
    extra_secrets: Sequence[str] = (),
) -> None:
    """Guard a live provider lm-eval command or worker spec before launch (#914, #1504).

    Enforces two invariants:
    A. Active provider API keys from `environ` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) must never appear
       anywhere in the raw command or worker spec.
    B. After sanitizing ONLY the intentional `base_url` value inside the owned `model_args` / `--model_args`
       slot (leaving `--extra_args` and every other key/token untouched), the sanitized representation must
       pass `assert_no_secrets_in_record(..., environ=environ, extra_secrets=extra_secrets)`.
    """
    from ..api_provider import assert_no_secrets_in_record

    _assert_no_env_provider_keys(payload, environ=environ)

    if isinstance(payload, Mapping):
        sanitized_spec: dict[str, Any] = dict(payload)
        for key in ("model_args", "effective_model_args"):
            if key in sanitized_spec:
                sanitized_spec[key] = _sanitize_lm_eval_model_args_base_url(sanitized_spec[key])
        raw_base_argv = sanitized_spec.get("lm_eval_base_argv")
        if isinstance(raw_base_argv, (list, tuple)):
            argv_copy = list(raw_base_argv)
            if (
                owned_model_args_flag_idx is not None
                and 0 <= owned_model_args_flag_idx
                and owned_model_args_flag_idx + 1 < len(argv_copy)
                and argv_copy[owned_model_args_flag_idx] == "--model_args"
            ):
                argv_copy[owned_model_args_flag_idx + 1] = _sanitize_lm_eval_model_args_base_url(
                    argv_copy[owned_model_args_flag_idx + 1]
                )
            sanitized_spec["lm_eval_base_argv"] = argv_copy
        assert_no_secrets_in_record(sanitized_spec, environ=environ, extra_secrets=extra_secrets)
        return

    sanitized_cmd = list(payload)
    if (
        owned_model_args_flag_idx is not None
        and 0 <= owned_model_args_flag_idx
        and owned_model_args_flag_idx + 1 < len(sanitized_cmd)
        and sanitized_cmd[owned_model_args_flag_idx] == "--model_args"
    ):
        sanitized_cmd[owned_model_args_flag_idx + 1] = _sanitize_lm_eval_model_args_base_url(
            sanitized_cmd[owned_model_args_flag_idx + 1]
        )
    assert_no_secrets_in_record(sanitized_cmd, environ=environ, extra_secrets=extra_secrets)


def _assert_no_provider_secrets_in_live_command(
    cmd: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
    owned_prefix_len: int | None = None,
    model_endpoint: str | None = None,
    judge: Any = None,
    agent_kwargs: Mapping[str, Any] | None = None,
    extra_secrets: Sequence[str] = (),
    raw_guard_inputs: Mapping[str, Any] | None = None,
) -> None:
    """Guard a live provider agentic command before launch (#914, #1504).

    Enforces two invariants without weakening `assert_no_secrets_in_record` for persisted records:
    A. Active provider API keys from `environ` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) must never appear
       anywhere in the raw live command or live inputs (even inside endpoint URLs, judge configs, or kwargs).
    B. After sanitizing ONLY the intentional live endpoint, judge, and `--agent-kwarg` slots constructed by
       `run_agentic` (never touching `--harness-args` or any other token), the sanitized command must pass
       `assert_no_secrets_in_record(sanitized_cmd, environ=environ)`.
    """
    from ..api_provider import (
        assert_no_secrets_in_record,
        sanitize_judge_record,
        sanitize_url_without_credentials,
    )

    _assert_no_env_provider_keys(cmd, environ=environ)
    if raw_guard_inputs is not None:
        _assert_no_env_provider_keys(raw_guard_inputs, environ=environ)

    tokens = list(cmd)
    limit = len(tokens) if owned_prefix_len is None else min(max(int(owned_prefix_len), 0), len(tokens))

    live_ep = model_endpoint if isinstance(model_endpoint, str) and model_endpoint else None
    safe_ep = sanitize_url_without_credentials(live_ep) if live_ep is not None else None

    expected_judge_json = json.dumps(judge, ensure_ascii=False, sort_keys=True) if judge else None
    sanitized_judge_json = (
        json.dumps(
            sanitize_judge_record(judge, extra_secrets=extra_secrets),
            ensure_ascii=False,
            sort_keys=True,
        )
        if judge
        else None
    )

    expected_agent_kwargs: dict[str, str] = {}
    if isinstance(agent_kwargs, Mapping) and agent_kwargs:
        for key, value in agent_kwargs.items():
            rendered = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
            raw_pair = f"{key}={rendered}"
            sanitized_entry = sanitize_judge_record(
                {key: value},
                extra_secrets=extra_secrets,
                preserve_non_secret_query=True,
            )
            sanitized_val = next(iter(sanitized_entry.values()))
            sanitized_rendered = (
                json.dumps(sanitized_val, ensure_ascii=False)
                if isinstance(sanitized_val, (dict, list))
                else sanitized_val
            )
            expected_agent_kwargs[raw_pair] = f"{key}={sanitized_rendered}"

    sanitized_cmd = list(tokens)
    endpoint_flags = ("--api-url", "--base-url", "--endpoint")
    judge_flags = ("--judge", "--judge-model-args")
    idx = 0
    while idx < limit:
        tok = sanitized_cmd[idx]
        if tok in endpoint_flags and idx + 1 < limit:
            if live_ep is not None and sanitized_cmd[idx + 1] == live_ep and safe_ep is not None:
                sanitized_cmd[idx + 1] = safe_ep
            idx += 2
            continue
        if any(tok.startswith(f"{flag}=") for flag in endpoint_flags):
            flag, val = tok.split("=", 1)
            if live_ep is not None and val == live_ep and safe_ep is not None:
                sanitized_cmd[idx] = f"{flag}={safe_ep}"
            idx += 1
            continue
        if tok in judge_flags and idx + 1 < limit:
            val = sanitized_cmd[idx + 1]
            if sanitized_judge_json is not None and val == expected_judge_json:
                sanitized_cmd[idx + 1] = sanitized_judge_json
            elif isinstance(judge, str) and val == judge:
                sanitized_cmd[idx + 1] = sanitize_judge_record(judge, extra_secrets=extra_secrets)
            idx += 2
            continue
        if any(tok.startswith(f"{flag}=") for flag in judge_flags):
            flag, val = tok.split("=", 1)
            if sanitized_judge_json is not None and val == expected_judge_json:
                sanitized_cmd[idx] = f"{flag}={sanitized_judge_json}"
            elif isinstance(judge, str) and val == judge:
                sanitized_cmd[idx] = f"{flag}={sanitize_judge_record(judge, extra_secrets=extra_secrets)}"
            idx += 1
            continue
        if tok == "--agent-kwarg" and idx + 1 < limit:
            val = sanitized_cmd[idx + 1]
            if val in expected_agent_kwargs:
                sanitized_cmd[idx + 1] = expected_agent_kwargs[val]
            idx += 2
            continue
        if tok.startswith("--agent-kwarg="):
            val = tok.split("=", 1)[1]
            if val in expected_agent_kwargs:
                sanitized_cmd[idx] = f"--agent-kwarg={expected_agent_kwargs[val]}"
            idx += 1
            continue
        idx += 1

    assert_no_secrets_in_record(sanitized_cmd, environ=environ, extra_secrets=extra_secrets)


def build_normalized_lm_eval_record(
    *,
    raw: Mapping[str, Any],
    out_dir: Path,
    chosen: Path,
    sample_logs_written: list[str],
    tasks: list[str],
    model_path: str,
    model_backend: str,
    model_args: str | None,
    prompt_format: str,
    revision: str | None,
    visible_card: int | str | None,
    effective_ct_kwargs: dict[str, Any] | None,
    effective_effort: dict[str, Any] | None,
    effective_sys: str | None,
    num_fewshot: int | None,
    thinking_mode: str | None,
    requested_cap: Any,
    provider: str | None,
    eval_profile: dict[str, Any] | None,
    vllm_determinism: dict[str, Any] | None,
    lm_eval_version: str,
    stdout: str = "",
    stderr: str = "",
    returncode: int = 0,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Construct the canonical `normalized.json` dict for one lm-eval execution."""
    safe_model_args = _sanitize_lm_eval_model_args_base_url(model_args)
    base_url_secrets = _extract_lm_eval_model_args_base_url_secrets(model_args)
    results = raw.get("results", raw)
    normalized: dict[str, Any] = {
        "lm_eval_version": lm_eval_version,
        "tasks": list(tasks),
        "model": model_path,
        # The path the harness loaded through is part of the measurement, so the record names it rather than
        # leaving the reader to infer it from the command it did not keep (issue #125, PR #127 review round 1).
        "model_backend": model_backend,
        "model_args": safe_model_args,
        "prompt_format": prompt_format,
        # The commit the harness loaded the model at, so a base scored at another commit is not read as the base
        # the edit was made from (issue #280).
        "revision": revision,
        "visible_card": visible_card,
        # Keep the harness's entries verbatim: metric keys are version-specific
        # ("exact_match,flexible-extract", ...) and _primary_score resolves them.
        "scores": results,
        # The file the scores were read from, relative to the output dir so a reader in another working directory
        # finds the same file, and the record names which of the harness's outputs it took (issue #175, PR #231
        # review round 2).
        "results_file": chosen.relative_to(out_dir).as_posix(),
        # The per-item logs this call wrote, so a reused dir's earlier logs are not paired with these scores
        # (issue #175, PR #231 review round 3).
        "sample_logs_written": sorted(sample_logs_written),
    }
    if effective_ct_kwargs is not None:
        normalized["chat_template_kwargs"] = dict(effective_ct_kwargs)
    if effective_effort is not None:
        normalized["reasoning_effort"] = dict(effective_effort)
    if effective_sys is not None:
        normalized["system_instruction"] = effective_sys
    if num_fewshot is not None:
        normalized["num_fewshot"] = int(num_fewshot)
    if thinking_mode is not None:
        normalized["thinking_mode"] = str(thinking_mode)
    if isinstance(requested_cap, int) and not isinstance(requested_cap, bool) and requested_cap > 0:
        normalized["generation_budget"] = int(requested_cap)
    if provider is not None:
        from ..api_provider import (
            assert_no_secrets_in_record,
            classify_api_failures,
            extract_response_model_id,
        )

        n_scored = sum(
            1 for v in (results.values() if isinstance(results, dict) else ())
            if isinstance(v, dict) and any(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v.values())
        )
        api_fail = classify_api_failures(
            stderr=stderr,
            stdout=stdout,
            returncode=returncode,
            n_scored=n_scored,
        )
        normalized["provider"] = provider
        normalized["api_failures"] = api_fail
        resp_model = extract_response_model_id(raw)
        if resp_model is not None:
            normalized["response_model"] = resp_model
        assert_no_secrets_in_record(normalized, environ=env, extra_secrets=base_url_secrets)
        if api_fail["all_failed"]:
            raise RuntimeError(api_fail["reason"] or "all lm_eval items failed due to API errors (issue #914)")
    if eval_profile is not None:
        normalized["eval_profile"] = copy.deepcopy(eval_profile)
    if vllm_determinism is not None:
        normalized["vllm_determinism"] = copy.deepcopy(vllm_determinism)
    return normalized


def _extract_gen_kwargs_for_key(extra: Sequence[str]) -> str | None:
    """Extract canonical `--gen_kwargs` argument value from normalized extra CLI flags."""
    if "--gen_kwargs" not in extra:
        return None
    start = extra.index("--gen_kwargs") + 1
    end = next((i for i in range(start, len(extra)) if str(extra[i]).startswith("--")), len(extra))
    val = " ".join(str(x) for x in extra[start:end]).strip()
    return val or None


def _set_linux_pdeathsig() -> None:
    """In child process right after fork, request SIGTERM if the parent dies (e.g. OOM/SIGKILL/SIGHUP)."""
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
        except OSError:
            pass


def _run_managed_subprocess(
    cmd: list[str],
    *,
    env: Mapping[str, str] | None,
) -> Any:
    """Run an external lm-eval or worker subprocess with process-group signal cleanup.

    Falls back directly to `subprocess.run` when tests monkeypatch `capability.subprocess.run`.
    """
    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        return subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)

    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "env": env,
        "start_new_session": True,
    }
    if sys.platform.startswith("linux"):
        popen_kwargs["preexec_fn"] = _set_linux_pdeathsig
    proc = subprocess.Popen(cmd, **popen_kwargs)
    terminated_by_sig: list[int] = []

    def _kill_group(sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass

    prev_handlers: dict[int, Any] = {}
    is_main_thread = False
    try:
        import threading

        is_main_thread = threading.current_thread() is threading.main_thread()
    except Exception:
        is_main_thread = False

    if is_main_thread:
        def _forward_signal(signum: int, _frame: Any) -> None:
            terminated_by_sig.append(signum)
            _kill_group(signum)

        handled_sigs = [signal.SIGTERM, signal.SIGINT]
        if hasattr(signal, "SIGHUP"):
            handled_sigs.append(signal.SIGHUP)
        for sig in handled_sigs:
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _forward_signal)
            except (OSError, ValueError):
                pass

    try:
        stdout, stderr = proc.communicate()
    except BaseException:
        _kill_group(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _kill_group(signal.SIGKILL)
            proc.wait()
        raise
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):
                pass
        if proc.poll() is None:
            _kill_group(signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _kill_group(signal.SIGKILL)
                proc.wait()

    if terminated_by_sig:
        sig = terminated_by_sig[0]
        if sig == signal.SIGINT:
            raise KeyboardInterrupt()
        raise SystemExit(128 + sig)

    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _raise_lm_eval_subprocess_failure(
    proc: Any,
    *,
    provider: str | None,
    env: Mapping[str, str] | None,
    extra_secrets: Sequence[str] = (),
) -> None:
    if provider is not None:
        from ..api_provider import classify_api_failures, sanitize_secret_text

        safe_stderr = sanitize_secret_text(
            (getattr(proc, "stderr", "") or "")[-4000:],
            environ=env,
            extra_secrets=extra_secrets,
        )
        api_fail = classify_api_failures(
            stderr=getattr(proc, "stderr", "") or "",
            stdout=getattr(proc, "stdout", "") or "",
            returncode=proc.returncode,
        )
        if api_fail["detected"]:
            raise RuntimeError(
                f"lm_eval failed with API provider errors ({', '.join(api_fail['categories'])}, "
                f"exit {proc.returncode}):\n{safe_stderr}"
            )
        raise RuntimeError(f"lm_eval failed (exit {proc.returncode}):\n{safe_stderr}")
    stderr_tail = (getattr(proc, "stderr", "") or "")[-4000:]
    if extra_secrets:
        from ..api_provider import sanitize_secret_text

        stderr_tail = sanitize_secret_text(stderr_tail, environ=env, extra_secrets=extra_secrets)
    raise RuntimeError(f"lm_eval failed (exit {proc.returncode}):\n{stderr_tail}")


_GPT_OSS_OFFICIAL_EFFORT_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})


def _resolve_gpt_oss_api_reasoning_effort(
    effective_effort: dict[str, Any] | None,
    effective_ct_kwargs: dict[str, Any] | None,
    *model_candidates: Any,
    context_label: str,
) -> str | None:
    """Resolve and validate top-level `reasoning_effort` for `gpt_oss` OpenAI-compatible API servers (issue #1443).

    vLLM's Harmony online renderer reads top-level `request.reasoning_effort` (ignoring `chat_template_kwargs`) and
    accepts only official levels (`low`, `medium`, `high`). Returns the validated level string when targeting
    `gpt_oss`, or `None` for non-`gpt_oss` models (so e.g. Qwen4 is unaffected).
    """
    raw_val: Any = None
    is_gpt_oss = False
    if (
        effective_effort is not None
        and effective_effort.get("family") == "gpt_oss"
        and effective_effort.get("delivery") == "template_kwargs"
    ):
        is_gpt_oss = True
        tk = effective_effort.get("template_kwargs") or {}
        raw_val = tk["reasoning_effort"] if "reasoning_effort" in tk else effective_effort.get("level")
    elif effective_ct_kwargs and "reasoning_effort" in effective_ct_kwargs:
        from ..reasoning_effort import resolve_family as _resolve_effort_family

        for cand in model_candidates:
            if cand and _resolve_effort_family(cand) == "gpt_oss":
                is_gpt_oss = True
                raw_val = effective_ct_kwargs["reasoning_effort"]
                break
    if not is_gpt_oss:
        return None
    if not isinstance(raw_val, str) or not raw_val.strip():
        raise ValueError(
            f"{context_label} requires a non-empty string for gpt-oss reasoning_effort "
            f"(official levels: low, medium, high), got {raw_val!r} (issue #1443)"
        )
    norm = raw_val.strip().lower()
    if norm not in _GPT_OSS_OFFICIAL_EFFORT_LEVELS:
        raise ValueError(
            f"{context_label} does not support gpt-oss reasoning_effort={raw_val!r}: "
            "vLLM's Harmony online renderer only accepts official levels (low, medium, high) and rejects "
            f"{raw_val!r}; pass low, medium, or high instead (issue #1443)"
        )
    return norm


def run_lm_eval(
    model_path: str,
    out_dir: Path,
    *,
    tasks: list[str] | None = None,
    model_args: str | None = None,
    batch_size: str = "auto",
    limit: int | None = None,
    extra_args: list[str] | None = None,
    model_backend: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    visible_card: int | str | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    reasoning_effort: dict[str, Any] | None = None,
    system_instruction: str | None = None,
    extra_env: dict[str, str] | None = None,
    apply_chat_template: bool = False,
    provider: str | None = None,
    eval_profile: dict[str, Any] | None = None,
    prefix_caching_reason: str | None = None,
    num_fewshot: int | None = None,
    thinking_mode: str | None = None,
    resume: bool = False,
    task_checkpoints: bool = False,
    arm: str | None = None,
    resolved_revision: str | None = None,
    weights_identity: Mapping[str, Any] | None = None,
    base_cache_root: Path | None = None,
    per_task_base_cache: bool = False,
    base_cache_key_kwargs: Mapping[str, Any] | None = None,
    api_model_pinned: bool | None = None,
    precomputed_local_digest: str | None = None,
    task_resume_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Launch lm-evaluation-harness as an external process and ingest its JSON.

    Raises a clear error when lm_eval is not installed (it is intentionally not
    a hard dependency; see docs/evaluation.md 4.3).

    The backend the harness loaded through is recorded, not assumed (issue #125): the same checkpoint read through
    vLLM and through HF is not one measurement read twice, so the name the run wrote is the name the comparison
    reads. A run that names no backend is read as the path the command used, `hf`.

    `revision` is the commit the base arm is loaded at: a run that edited weights made from one commit is scored
    against the same commit, not against the head of the branch (issue #280). `device` is handed to the HF path,
    which is the path that reads it; `auto` is handed as automatic placement.

    When `task_checkpoints=True` or `resume=True` (issue #1431), each top-level task is checkpointed atomically
    under `<out_dir>/tasks/<task_dir>/task_checkpoint.json`. On `--resume`, verified completed tasks are skipped
    and pending tasks execute in a single-load persistent external worker (`lm_eval_worker`, or directly via
    `lm_eval` when only one task remains) before being merged into `<out_dir>/lm_eval_results_merged.json` and
    `<out_dir>/normalized.json`.
    """
    lm_ver = _lm_eval_version()
    if lm_ver == "not-installed":
        raise RuntimeError(
            "lm-evaluation-harness is not installed. Install it into the same "
            "environment (run.sh --with-capability installs it from vendor/) — capability evaluation runs it "
            "as an external process by design."
        )

    # The harness reads the tokenizer before it reads weights, so a partial artifact surfaces as a
    # JSON parse error from inside it. Check the directory first and name the file (issue #26).
    artifact = Path(model_path)
    if artifact.is_dir():
        msg = check_message(artifact)
        if msg:
            raise RuntimeError(msg + " (issue #26)")
    eff_backend_pre = (model_backend or "hf").strip().lower()
    if provider is None and "chat-completions" not in eff_backend_pre and "openai" not in eff_backend_pre:
        from ..dequantize import refuse_if_external_quantized_checkpoint

        refuse_if_external_quantized_checkpoint(
            model_path,
            revision,
            context=f"lm-eval ({model_backend or 'hf'})",
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # `auto` is not a device torch can name: the HF harness places the model across the cards and the CPU through
    # `parallelize=True`, which loads with `device_map="auto"` (PR #347 review round 3).
    from .. import manifest as manifest_mod
    from ..chat_template import merge_lm_eval_model_args, resolve_chat_template_kwargs
    from ..provenance import trust_remote_code_enabled
    from ..reasoning_effort import active_reasoning_effort, canonical_reasoning_effort

    eff_backend = model_backend or "hf"
    hf_path = eff_backend == "hf"
    task_list = list(dict.fromkeys(tasks or DEFAULT_TASKS))
    base_model_args = model_args or (f"pretrained={model_path},dtype=bfloat16"
                                     + (f",revision={revision}" if revision else "")
                                     + (",parallelize=True" if hf_path and device == "auto" else ""))
    if isinstance(eval_profile, dict):
        profile_ctx = (eval_profile.get("values") or {}).get("context_length")
        if profile_ctx is not None:
            from ..eval_profile import apply_lm_eval_context_length

            base_model_args = (
                apply_lm_eval_context_length(base_model_args, profile_ctx, eff_backend)
                or base_model_args
            )
    effective_effort = (canonical_reasoning_effort(reasoning_effort)
                        if reasoning_effort is not None else active_reasoning_effort())
    effective_ct_kwargs = resolve_chat_template_kwargs(chat_template_kwargs)
    effective_sys = system_instruction
    if effective_effort is not None:
        if effective_effort.get("delivery") == "template_kwargs":
            merged_ct = dict(effective_ct_kwargs or {})
            for k, v in (effective_effort.get("template_kwargs") or {}).items():
                if k in merged_ct and merged_ct[k] != v:
                    raise ValueError(
                        f"chat_template_kwargs[{k!r}]={merged_ct[k]!r} conflicts with reasoning_effort "
                        f"{effective_effort['level']!r} ({k}={v!r}) (issue #621)"
                    )
                merged_ct[k] = v
            effective_ct_kwargs = merged_ct
        elif effective_effort.get("delivery") == "harmony_system":
            sys_msg = effective_effort.get("system_message")
            if sys_msg:
                if effective_sys and effective_sys != sys_msg:
                    raise ValueError(
                        f"system_instruction={effective_sys!r} conflicts with Harmony reasoning_effort "
                        f"system_message={sys_msg!r} (issue #621)"
                    )
                effective_sys = str(sys_msg)
    is_chat_api_backend = "chat-completions" in eff_backend.strip().lower() or "openai" in eff_backend.strip().lower()
    gpt_oss_top_effort: str | None = None
    if is_chat_api_backend and provider is None:
        from ..chat_template import _parse_lm_eval_model_args

        parsed_ma = _parse_lm_eval_model_args(base_model_args)
        gpt_oss_top_effort = _resolve_gpt_oss_api_reasoning_effort(
            effective_effort,
            effective_ct_kwargs,
            model_path,
            parsed_ma.get("model"),
            parsed_ma.get("pretrained"),
            context_label=f"lm-eval backend {eff_backend!r}",
        )
    effective_model_args, ct_cli_flags, api_gen_patch = merge_lm_eval_model_args(
        base_model_args,
        effective_ct_kwargs,
        eff_backend,
        top_level_reasoning_effort=gpt_oss_top_effort,
    )
    vllm_determinism: dict[str, Any] | None = None
    if eff_backend == "vllm":
        from ..vllm_determinism import check_loglikelihood_prefix_caching, inspect_vllm_model_args

        vllm_determinism = inspect_vllm_model_args(effective_model_args or base_model_args)
        ll_guard = check_loglikelihood_prefix_caching(
            vllm_determinism, task_list, reason=prefix_caching_reason,
        )
        if not ll_guard["allowed"]:
            raise RuntimeError(ll_guard["error"])
        vllm_determinism["loglikelihood_guard"] = ll_guard
    if effective_sys:
        if "--apply_chat_template" not in ct_cli_flags:
            ct_cli_flags = [*ct_cli_flags, "--apply_chat_template"]
        ct_cli_flags = [*ct_cli_flags, "--system_instruction", effective_sys]
    if apply_chat_template and "--apply_chat_template" not in ct_cli_flags:
        ct_cli_flags = [*ct_cli_flags, "--apply_chat_template"]

    requested_cap = None
    extra = list(extra_args) if extra_args else []
    if provider is None and trust_remote_code_enabled() and "--trust_remote_code" not in extra:
        extra.append("--trust_remote_code")
    if extra:
        if "--gen_kwargs" in extra:
            # The cap is handed under the key the backend keeps over the others, so a task that names its own cap
            # (ifeval names `max_gen_toks: 1280`) runs under the one this call names (PR #628 review round 4).
            start = extra.index("--gen_kwargs") + 1
            end = next((i for i in range(start, len(extra)) if extra[i].startswith("--")), len(extra))
            extra[start:end] = hand_cap_to_backend(extra[start:end], eff_backend)
            # read as the harness reads it, through its own code when the plugin can ask it (issue #817)
            requested_cap = harness_cap(harness_gen_kwargs(extra[start:end]), eff_backend)
            if api_gen_patch:
                existing_gen = harness_gen_kwargs(extra[start:end])
                if (
                    gpt_oss_top_effort is not None
                    and "reasoning_effort" in existing_gen
                    and str(existing_gen["reasoning_effort"]).strip().lower() != gpt_oss_top_effort
                ):
                    raise ValueError(
                        f"--gen_kwargs already sets reasoning_effort={existing_gen['reasoning_effort']!r}, "
                        f"which conflicts with gpt-oss reasoning_effort={gpt_oss_top_effort!r} (issue #1443)"
                    )
                merged_gen = {**existing_gen, **api_gen_patch}
                extra[start:end] = [json.dumps(merged_gen, ensure_ascii=False, sort_keys=True)]
        elif api_gen_patch:
            extra += ["--gen_kwargs", json.dumps(api_gen_patch, ensure_ascii=False, sort_keys=True)]
    elif api_gen_patch:
        extra += ["--gen_kwargs", json.dumps(api_gen_patch, ensure_ascii=False, sort_keys=True)]

    if num_fewshot is not None:
        if isinstance(num_fewshot, bool) or not isinstance(num_fewshot, int) or num_fewshot < 0:
            raise ValueError(f"num_fewshot must be a non-negative integer, got {num_fewshot!r} (issue #918)")

    base_argv: list[str] = [
        "--model", eff_backend,
        "--model_args", effective_model_args or base_model_args,
        "--batch_size", str(batch_size),
    ]
    if device and hf_path and device != "auto":
        base_argv += ["--device", device]
    for flag in ct_cli_flags:
        if flag == "--apply_chat_template" and flag in extra:
            continue
        base_argv.append(flag)
    base_argv += extra
    if num_fewshot is not None:
        base_argv += ["--num_fewshot", str(num_fewshot)]
    if limit is not None:
        base_argv += ["--limit", str(limit)]

    prompt_format = "chat_template" if "--apply_chat_template" in base_argv else "raw"

    # A plan made on one card is run on that card: the harness sees only the card it was planned on (issue #281).
    env = dict(extra_env) if extra_env is not None else None
    if visible_card is not None:
        env = {**(os.environ if env is None else env), "CUDA_VISIBLE_DEVICES": str(visible_card)}
    base_url_secrets = list(dict.fromkeys([
        *_extract_lm_eval_model_args_base_url_secrets(model_args),
        *_extract_lm_eval_model_args_base_url_secrets(effective_model_args or base_model_args),
    ]))
    base_argv_model_args_flag_idx = base_argv.index("--model_args")

    use_task_checkpoints = bool((task_checkpoints or resume) and (provider is None or resume))
    if not use_task_checkpoints:
        results_path = out_dir / "lm_eval_results.json"
        cmd = [
            sys.executable, "-m", "lm_eval",
            *base_argv,
            "--tasks", ",".join(task_list),
            "--output_path", str(results_path),
            "--log_samples",
        ]
        # The results an earlier run left in the same dir are not this call's reading, so the files are read against
        # what the dir held before the harness ran (issue #175, issue #119).
        before = results_files(out_dir)
        logs_before = results_files(out_dir, "samples_*.jsonl")
        if provider is not None:
            _assert_no_provider_secrets_in_live_lm_eval(
                cmd,
                environ=env,
                owned_model_args_flag_idx=3 + base_argv_model_args_flag_idx,
                extra_secrets=base_url_secrets,
            )
        written: list[Path] = []
        removed_malformed: list[Path] = []
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
        finally:
            written, removed_malformed = _scrub_newly_written_lm_eval_results(
                out_dir,
                before,
                env=env,
                extra_secrets=base_url_secrets,
            )
        if proc.returncode != 0:
            _raise_lm_eval_subprocess_failure(
                proc, provider=provider, env=env, extra_secrets=base_url_secrets,
            )
        if removed_malformed:
            raise RuntimeError(
                _format_malformed_retained_config_error("lm_eval", removed_malformed, out_dir)
            )
        # lm_eval writes <output_path>/<model>/lm_eval_results_<timestamp>.json.
        if not written:
            raise FileNotFoundError(
                f"lm_eval wrote no results JSON under {out_dir} on this call; results an earlier "
                "run left there are not read as this run's (issue #175)"
            )
        # Among the files this call wrote, the rule `harness_run` reads: the latest by the stamp read as an instant (as
        # text, an old-style `20261129_163404` sorts after a new-style `2026-12-01T...`), and an unstamped record only
        # when nothing stamped was written (issue #175, issue #68).
        chosen = latest_record(written)
        with open(chosen, encoding="utf-8") as f:
            raw = json.load(f)

        validate_requested_cap(
            raw, requested_cap=requested_cap, model_backend=eff_backend, results_location=str(chosen),
        )
        sample_logs_written = sorted(
            path.relative_to(out_dir).as_posix()
            for path, mtime in results_files(out_dir, "samples_*.jsonl").items()
            if logs_before.get(path) != mtime
        )
        normalized = build_normalized_lm_eval_record(
            raw=raw,
            out_dir=out_dir,
            chosen=chosen,
            sample_logs_written=sample_logs_written,
            tasks=task_list,
            model_path=model_path,
            model_backend=eff_backend,
            model_args=model_args,
            prompt_format=prompt_format,
            revision=revision,
            visible_card=visible_card,
            effective_ct_kwargs=effective_ct_kwargs,
            effective_effort=effective_effort,
            effective_sys=effective_sys,
            num_fewshot=num_fewshot,
            thinking_mode=thinking_mode,
            requested_cap=requested_cap,
            provider=provider,
            eval_profile=eval_profile,
            vllm_determinism=vllm_determinism,
            lm_eval_version=lm_ver,
            stdout=getattr(proc, "stdout", "") or "",
            stderr=getattr(proc, "stderr", "") or "",
            returncode=proc.returncode,
            env=env,
        )
        manifest_mod.write_json(out_dir / "normalized.json", normalized, ensure_ascii=False, indent=2)
        return normalized

    # -- Per-task checkpointing & resume path (issue #1431) -----------------------
    from .capability_checkpoints import (
        TASKS_SUBDIR,
        build_task_checkpoint_key,
        clean_task_dir,
        inspect_task_checkpoint,
        local_dir_checkpoint_fingerprint,
        lock_capability_arm_dir,
        merge_task_lm_eval_outputs,
        safe_task_dir_name,
        save_task_checkpoint,
    )

    eff_resolved_rev = resolved_revision if resolved_revision is not None else revision
    canonical_gen_kw = _extract_gen_kwargs_for_key(extra)
    eff_ma_str = str(effective_model_args or base_model_args or "")
    trust_rc = bool(("--trust_remote_code" in extra) or ("trust_remote_code=true" in eff_ma_str.lower()))
    eff_arm = arm or ("reference" if provider is not None else "unknown")

    # Compute local directory SHA-256 content digest ONCE per arm (or reuse caller's invocation-scoped digest).
    eff_local_digest: str | None = precomputed_local_digest
    if eff_local_digest is None and provider is None and (Path(str(model_path)).is_dir() or eff_resolved_rev == "local"):
        try:
            eff_local_digest = local_dir_checkpoint_fingerprint(Path(str(model_path)))
        except OSError:
            eff_local_digest = None

    with lock_capability_arm_dir(out_dir):
        keys_by_task: dict[str, dict[str, Any]] = {}
        dirs_by_task: dict[str, Path] = {}
        rels_by_task: dict[str, str] = {}
        for task_name in task_list:
            sub_name = safe_task_dir_name(task_name)
            rel_sub = f"{TASKS_SUBDIR}/{sub_name}"
            dirs_by_task[task_name] = out_dir / TASKS_SUBDIR / sub_name
            rels_by_task[task_name] = rel_sub
            try:
                keys_by_task[task_name] = build_task_checkpoint_key(
                    arm=eff_arm,
                    model_path=model_path,
                    resolved_revision=eff_resolved_rev,
                    task=task_name,
                    limit=limit,
                    num_fewshot=num_fewshot,
                    gen_kwargs=canonical_gen_kw,
                    batch_size=batch_size,
                    model_backend=eff_backend,
                    model_args=_sanitize_lm_eval_model_args_base_url(
                        effective_model_args or base_model_args,
                        preserve_non_secret_query=True,
                    ),
                    device=device,
                    apply_chat_template=(prompt_format == "chat_template"),
                    chat_template_kwargs=effective_ct_kwargs,
                    reasoning_effort=effective_effort,
                    system_instruction=effective_sys,
                    eval_profile=eval_profile,
                    thinking_mode=thinking_mode,
                    trust_remote_code=trust_rc,
                    extra_args=extra,
                    vllm_determinism=vllm_determinism,
                    prefix_caching_reason=prefix_caching_reason,
                    weights_identity=weights_identity,
                    provider=provider,
                    api_model_pinned=api_model_pinned,
                    precomputed_local_digest=eff_local_digest,
                    lm_eval_version=lm_ver,
                )
            except OSError as exc:
                keys_by_task[task_name] = {
                    "resumable": False,
                    "fingerprint": None,
                    "conditions": None,
                    "reason": f"failed to fingerprint checkpoint conditions ({exc})",
                }

        tasks_root = out_dir / TASKS_SUBDIR
        if not resume:
            clean_task_dir(tasks_root)

        completed_by_task: dict[str, dict[str, Any]] = {}
        resumed_tasks: list[str] = []
        computed_tasks: list[str] = []
        invalidated_tasks: list[dict[str, str]] = []
        per_task_base_cache_hits: list[str] = []
        pending_tasks: list[str] = []

        for task_name in task_list:
            tdir = dirs_by_task[task_name]
            kinfo = keys_by_task[task_name]
            if resume:
                if kinfo["resumable"]:
                    ckpt_entry, ckpt_norm, miss_reason = inspect_task_checkpoint(
                        tdir,
                        task=task_name,
                        fingerprint=kinfo["fingerprint"],
                        conditions=kinfo["conditions"],
                    )
                    if ckpt_entry is not None and ckpt_norm is not None:
                        if ckpt_entry.get("from_base_cache") and eff_arm == "base" and base_cache_root is None:
                            invalidated_tasks.append({
                                "task": task_name,
                                "reason": "checkpoint came from shared base cache, which is disabled (--no-base-cache)",
                            })
                            clean_task_dir(tdir)
                        else:
                            completed_by_task[task_name] = ckpt_norm
                            resumed_tasks.append(task_name)
                            if ckpt_entry.get("from_base_cache"):
                                per_task_base_cache_hits.append(task_name)
                            continue
                    elif tdir.exists():
                        invalidated_tasks.append({
                            "task": task_name,
                            "reason": miss_reason or "incomplete or mismatched checkpoint",
                        })
                        clean_task_dir(tdir)
                else:
                    if tdir.exists():
                        invalidated_tasks.append({
                            "task": task_name,
                            "reason": str(kinfo.get("reason") or "conditions are not resumable"),
                        })
                        clean_task_dir(tdir)
            pending_tasks.append(task_name)

        # Optional per-task shared base cache lookup for multi-task base runs (#918 + #1431).
        if (
            per_task_base_cache
            and base_cache_root is not None
            and eff_arm == "base"
            and provider is None
            and len(task_list) > 1
            and pending_tasks
        ):
            from .. import capability_cache as ccache

            raw_gen_kw = _extract_gen_kwargs_for_key(extra_args or ())
            still_pending: list[str] = []
            for task_name in pending_tasks:
                tdir = dirs_by_task[task_name]
                kinfo = keys_by_task[task_name]
                # Never bypass custom YAML / --include_path fingerprints via shared base cache (issue #1431).
                if isinstance(kinfo.get("conditions"), dict) and kinfo["conditions"].get("task_definition"):
                    still_pending.append(task_name)
                    continue
                try:
                    if base_cache_key_kwargs is not None:
                        bkey = ccache.build_base_cache_key(
                            **{
                                k: v
                                for k, v in base_cache_key_kwargs.items()
                                if k not in ("tasks", "execution_mode", "precomputed_local_digest")
                            },
                            tasks=[task_name],
                            precomputed_local_digest=eff_local_digest,
                        )
                    else:
                        bkey = ccache.build_base_cache_key(
                            model=model_path,
                            resolved_revision=eff_resolved_rev,
                            tasks=[task_name],
                            limit=limit,
                            num_fewshot=num_fewshot,
                            gen_kwargs=raw_gen_kw,
                            batch_size=batch_size,
                            model_backend=eff_backend,
                            model_args=model_args,
                            device=device,
                            apply_chat_template=(prompt_format == "chat_template"),
                            chat_template_kwargs=effective_ct_kwargs,
                            reasoning_effort=effective_effort,
                            system_instruction=effective_sys,
                            eval_profile=eval_profile,
                            thinking_mode=thinking_mode,
                            trust_remote_code=trust_rc,
                            extra_args=extra_args,
                            precomputed_local_digest=eff_local_digest,
                            lm_eval_version=lm_ver,
                        )
                except OSError:
                    bkey = {"cacheable": False}
                if bkey.get("cacheable"):
                    try:
                        hit_entry, hit_norm, _ = ccache.load_base_cache(
                            base_cache_root,
                            fingerprint=bkey["fingerprint"],
                            conditions=bkey["conditions"],
                            dest_dir=tdir,
                        )
                    except OSError:
                        hit_entry, hit_norm = None, None
                    if hit_entry is not None and hit_norm is not None:
                        if kinfo["resumable"]:
                            save_task_checkpoint(
                                tdir,
                                task=task_name,
                                fingerprint=kinfo["fingerprint"],
                                conditions=kinfo["conditions"],
                                normalized=hit_norm,
                                from_base_cache=True,
                            )
                        completed_by_task[task_name] = hit_norm
                        per_task_base_cache_hits.append(task_name)
                        continue
                still_pending.append(task_name)
            pending_tasks = still_pending

        if resumed_tasks or per_task_base_cache_hits:
            parts: list[str] = []
            if resumed_tasks:
                parts.append(f"resumed {len(resumed_tasks)} task(s) {resumed_tasks}")
            if per_task_base_cache_hits:
                parts.append(f"base-cache hit {len(per_task_base_cache_hits)} task(s) {per_task_base_cache_hits}")
            parts.append(f"running {len(pending_tasks)} pending task(s) {pending_tasks}")
            print(f"lm-eval ({eff_arm}): " + ", ".join(parts) + " (issue #1431)")

        worker_invocations = 0
        execution_path = "none"
        if len(pending_tasks) == 1:
            # Single pending task: launch `python -m lm_eval` directly (loads the model once with zero wrapper overhead
            # and keeps full compatibility with single-task subprocess callers).
            execution_path = "direct"
            task_name = pending_tasks[0]
            tdir = dirs_by_task[task_name]
            clean_task_dir(tdir)
            tdir.mkdir(parents=True, exist_ok=True)
            results_path = tdir / "lm_eval_results.json"
            cmd = [
                sys.executable, "-m", "lm_eval",
                *base_argv,
                "--tasks", task_name,
                "--output_path", str(results_path),
                "--log_samples",
            ]
            if provider is not None:
                _assert_no_provider_secrets_in_live_lm_eval(
                    cmd,
                    environ=env,
                    owned_model_args_flag_idx=3 + base_argv_model_args_flag_idx,
                    extra_secrets=base_url_secrets,
                )
            before = results_files(tdir)
            logs_before = results_files(tdir, "samples_*.jsonl")
            worker_invocations = 1
            written: list[Path] = []
            removed_malformed: list[Path] = []
            try:
                proc = _run_managed_subprocess(cmd, env=env)
            finally:
                written, removed_malformed = _scrub_newly_written_lm_eval_results(
                    tdir,
                    before,
                    env=env,
                    extra_secrets=base_url_secrets,
                )
            if proc.returncode != 0:
                _raise_lm_eval_subprocess_failure(
                    proc, provider=provider, env=env, extra_secrets=base_url_secrets,
                )
            if removed_malformed:
                raise RuntimeError(
                    _format_malformed_retained_config_error("lm_eval", removed_malformed, tdir)
                )
            if not written:
                raise FileNotFoundError(
                    f"lm_eval wrote no results JSON under {tdir} for task {task_name!r} (issue #175, #1431)"
                )
            chosen = latest_record(written)
            with open(chosen, encoding="utf-8") as f:
                raw = json.load(f)
            validate_requested_cap(
                raw, requested_cap=requested_cap, model_backend=eff_backend, results_location=str(chosen),
            )
            sample_logs_written = sorted(
                path.relative_to(tdir).as_posix()
                for path, mtime in results_files(tdir, "samples_*.jsonl").items()
                if logs_before.get(path) != mtime
            )
            task_norm = build_normalized_lm_eval_record(
                raw=raw,
                out_dir=tdir,
                chosen=chosen,
                sample_logs_written=sample_logs_written,
                tasks=[task_name],
                model_path=model_path,
                model_backend=eff_backend,
                model_args=model_args,
                prompt_format=prompt_format,
                revision=revision,
                visible_card=visible_card,
                effective_ct_kwargs=effective_ct_kwargs,
                effective_effort=effective_effort,
                effective_sys=effective_sys,
                num_fewshot=num_fewshot,
                thinking_mode=thinking_mode,
                requested_cap=requested_cap,
                provider=provider,
                eval_profile=eval_profile,
                vllm_determinism=vllm_determinism,
                lm_eval_version=lm_ver,
                stdout=getattr(proc, "stdout", "") or "",
                stderr=getattr(proc, "stderr", "") or "",
                returncode=proc.returncode,
                env=env,
            )
            task_norm["execution_path"] = "direct"
            manifest_mod.write_json(tdir / "normalized.json", task_norm, ensure_ascii=False, indent=2)
            kinfo = keys_by_task[task_name]
            api_fail = task_norm.get("api_failures")
            api_had_errors = isinstance(api_fail, dict) and bool(api_fail.get("detected"))
            if kinfo["resumable"] and not api_had_errors:
                save_task_checkpoint(
                    tdir,
                    task=task_name,
                    fingerprint=kinfo["fingerprint"],
                    conditions=kinfo["conditions"],
                    normalized=task_norm,
                )
            completed_by_task[task_name] = task_norm
            computed_tasks.append(task_name)
        elif len(pending_tasks) >= 2:
            # Two or more pending tasks: run ONE persistent single-load external worker process so the model is
            # loaded once per arm while every task is atomically checkpointed immediately upon completion.
            execution_path = "worker"
            worker_spec: dict[str, Any] = {
                "schema_version": 1,
                "model_path": model_path,
                "model_backend": eff_backend,
                "model_args": model_args,
                "effective_model_args": effective_model_args or base_model_args,
                "batch_size": str(batch_size),
                "device": device,
                "limit": limit,
                "num_fewshot": num_fewshot,
                "revision": revision,
                "visible_card": visible_card,
                "apply_chat_template": prompt_format == "chat_template",
                "chat_template_kwargs": dict(effective_ct_kwargs) if effective_ct_kwargs is not None else None,
                "reasoning_effort": dict(effective_effort) if effective_effort is not None else None,
                "system_instruction": effective_sys,
                "eval_profile": copy.deepcopy(eval_profile) if eval_profile is not None else None,
                "thinking_mode": thinking_mode,
                "provider": provider,
                "trust_remote_code": trust_rc,
                "requested_cap": requested_cap,
                "vllm_determinism": copy.deepcopy(vllm_determinism) if vllm_determinism is not None else None,
                "lm_eval_version": lm_ver,
                "lm_eval_base_argv": list(base_argv),
                "tasks": [
                    {
                        "task": t,
                        "task_dir": str(dirs_by_task[t]),
                        "fingerprint": keys_by_task[t].get("fingerprint"),
                        "conditions": keys_by_task[t].get("conditions"),
                    }
                    for t in pending_tasks
                ],
            }
            if provider is not None:
                _assert_no_provider_secrets_in_live_lm_eval(
                    worker_spec,
                    environ=env,
                    owned_model_args_flag_idx=base_argv_model_args_flag_idx,
                    extra_secrets=base_url_secrets,
                )
            # Write temporary worker spec in system temp dir (never inside eval/capability/) so SIGKILL cannot
            # leave internal spec JSONs inside publishable run directories (issue #1431).
            with tempfile.NamedTemporaryFile(
                prefix="ablator_lm_eval_worker_", suffix=".json", delete=False,
            ) as tmp_spec:
                spec_path = Path(tmp_spec.name)
            manifest_mod.write_json(spec_path, worker_spec, ensure_ascii=False, indent=2)
            worker_cmd = [sys.executable, "-m", "ablator.evaluate.lm_eval_worker", "--spec", str(spec_path)]
            worker_invocations = 1
            should_scrub_worker = bool(provider is not None or base_url_secrets)
            before_by_task: dict[str, dict[Path, tuple[int, int, str]]] = (
                {
                    t: (results_files(dirs_by_task[t]) if dirs_by_task[t].is_dir() else {})
                    for t in pending_tasks
                }
                if should_scrub_worker
                else {}
            )
            removed_malformed_worker: list[Path] = []
            try:
                proc = _run_managed_subprocess(worker_cmd, env=env)
            finally:
                spec_path.unlink(missing_ok=True)
                if should_scrub_worker:
                    for t in pending_tasks:
                        _, t_removed = _scrub_newly_written_lm_eval_results(
                            dirs_by_task[t],
                            before_by_task.get(t, {}),
                            env=env,
                            extra_secrets=base_url_secrets,
                        )
                        removed_malformed_worker.extend(t_removed)
            if proc.returncode != 0:
                _raise_lm_eval_subprocess_failure(
                    proc, provider=provider, env=env, extra_secrets=base_url_secrets,
                )
            if removed_malformed_worker:
                raise RuntimeError(
                    _format_malformed_retained_config_error(
                        "lm_eval_worker", removed_malformed_worker, out_dir,
                    )
                )

            # Verify every pending task produced a complete, valid on-disk result (fail-closed).
            for task_name in pending_tasks:
                tdir = dirs_by_task[task_name]
                kinfo = keys_by_task[task_name]
                if kinfo["resumable"]:
                    ckpt_entry, ckpt_norm, err = inspect_task_checkpoint(
                        tdir,
                        task=task_name,
                        fingerprint=kinfo["fingerprint"],
                        conditions=kinfo["conditions"],
                    )
                    if ckpt_entry is not None and ckpt_norm is not None:
                        completed_by_task[task_name] = ckpt_norm
                    elif provider is not None and (tdir / "normalized.json").is_file():
                        # Provider runs with non-fatal API warnings deliberately skip checkpointing so
                        # future --resume runs re-measure the degraded task, while preserving this result.
                        raw_norm = json.loads((tdir / "normalized.json").read_text(encoding="utf-8"))
                        af = raw_norm.get("api_failures")
                        if isinstance(af, dict) and af.get("detected") and not af.get("all_failed"):
                            completed_by_task[task_name] = raw_norm
                        else:
                            raise RuntimeError(
                                f"lm_eval_worker exited 0 but task {task_name!r} failed checkpoint verification "
                                f"under {tdir}: {err} (issue #1431)"
                            )
                    else:
                        raise RuntimeError(
                            f"lm_eval_worker exited 0 but task {task_name!r} failed checkpoint verification "
                            f"under {tdir}: {err} (issue #1431)"
                        )
                else:
                    norm_path = tdir / "normalized.json"
                    if not norm_path.is_file():
                        raise FileNotFoundError(
                            f"lm_eval_worker exited 0 but wrote no normalized.json for task {task_name!r} "
                            f"under {tdir} (issue #1431)"
                        )
                    completed_by_task[task_name] = json.loads(norm_path.read_text(encoding="utf-8"))
                computed_tasks.append(task_name)

        resume_meta: dict[str, Any] = {
            "enabled": True,
            "arm": eff_arm,
            "resume_requested": bool(resume),
            "resumed": bool(resumed_tasks),
            "resumed_tasks": list(resumed_tasks),
            "computed_tasks": list(computed_tasks),
            "invalidated_tasks": list(invalidated_tasks),
            "per_task_base_cache_hits": list(per_task_base_cache_hits),
            "worker_invocations": worker_invocations,
            "model_loads": worker_invocations,
            "execution_path": execution_path,
        }
        if task_resume_out is not None:
            task_resume_out.clear()
            task_resume_out.update(resume_meta)

        ordered_entries = [(rels_by_task[t], completed_by_task[t]) for t in task_list]
        return merge_task_lm_eval_outputs(
            out_dir,
            ordered_entries,
            requested_tasks=task_list,
            task_resume=resume_meta,
        )


def score_trial(model, tokenizer, tasks: list[str], limit: int | None, batch_size: int | None = None,
                resolver_name: str | None = None) -> dict[str, Any]:
    """The score one trial gets from the harness, on the tasks the caller named (issue #141).

    The harness reads the model object the trial edited in place, so the score is read on this trial's weights
    and not on a checkpoint the run wrote before. A model held in memory is not a path the harness can resolve
    on its own, so the tokenizer the run loaded has to come along: a harness that renders prompts with another
    tokenizer scores a different input, and the record names the tokenizer it read (issue #159).

    `limit` is the number of items the harness read per task: it is this trial's denominator, not the eval
    stage's held-out count, and two runs that scored a different item count are not the same measurement.

    The metric key is the harness's, so the score names the key it read for each task rather than picking one.
    A task that produced no row is named as not read instead of being put into the mean, and a mean over tasks is
    not one rate: the per-task rows stay next to it. A name the harness's task registry does not hold is not
    read as a task, and the function that resolved the tasks is named in the record, because the registry's
    function name is not the same across versions. A registry with no resolution function is recorded as a run
    that read nothing on the measure, not as an evaluation that happened, so the search can still record the
    other measures it was configured to read.
    """
    version = _lm_eval_version()
    if version == "not-installed":
        raise RuntimeError("lm-evaluation-harness is not installed. Install it into the same environment "
                           "(run.sh --with-capability installs it from vendor/) — capability evaluation runs it as an external process by "
                           "design (docs/steps/04-eval.md).")

    from lm_eval import evaluator
    from lm_eval import tasks as tasks_module
    from lm_eval.models.huggingface import HFLM

    found = task_resolver(tasks_module)
    resolved_name = resolver_name or (found[0] if found else None)
    if found is None and resolver_name is None:
        # A registry with no resolution function is not a scoring path: the run records why it read nothing
        # instead of stopping the search on an import that is not there (issue #141).
        return no_resolver_record(list(tasks), limit, version)

    resolve = found[1] if resolver_name is None else getattr(tasks_module, resolver_name)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=str(batch_size or 8))
    task_dict = resolve(list(tasks))
    # The batch size is the model's: lm-eval 0.4.x's `evaluate` takes no `batch_size`, and passing one raises
    # before any item is read. A release whose `evaluate` names it is still handed the same size (issue #265).
    kwargs = {"limit": limit}
    if "batch_size" in _parameters_of(evaluator.evaluate):
        kwargs["batch_size"] = str(batch_size or 8)
    out = evaluator.evaluate(lm, task_dict=task_dict, **kwargs)
    resolved = resolved_task_names(task_dict)
    record = score_from_rows(out.get("results") or {}, list(tasks), resolved, limit, version)
    # The function the run used is part of the reading, because a registry that resolves nothing is not a
    # scoring path (issue #141).
    record["task_resolver_named"] = resolved_name
    record["tokenizer_read_by_this_call"] = getattr(tokenizer, "name_or_path", None)
    record["read_through"] = ("the harness evaluated the model object this trial edited in place, on the "
                              "tokenizer the run loaded")
    return record


def _parameters_of(fn) -> set[str]:
    import inspect

    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()


def resolved_task_names(task_dict: Any) -> list[str]:
    """The names the registry resolved, read off the keys it returned (issue #265).

    lm-eval 0.4.x keys a group (`mmlu`, `mmlu_pro`) by a `ConfigurableGroup`, whose equality against a string is
    not defined, so a group read off the raw keys is never found by its name. The group's name is read from the
    key, and a layout that puts the tasks and the groups under their own keys is read through both.
    """
    if not hasattr(task_dict, "keys"):
        return []
    if isinstance(task_dict, dict) and isinstance(task_dict.get("tasks"), dict):
        keys = list(task_dict["tasks"]) + list(task_dict.get("groups") or {})
    else:
        keys = list(task_dict.keys())
    names = []
    for key in keys:
        if isinstance(key, str):
            names.append(key)
            continue
        name = getattr(key, "group_name", None) or getattr(key, "group", None) or getattr(key, "name", None)
        names.append(str(name) if name is not None else str(key))
    return names


def no_resolver_record(tasks: list[str], limit: int | None, version: str) -> dict[str, Any]:
    """The record for a run that has no task-resolution path (issue #141).

    The measure was named, and nothing was read on it. That is not a score of zero: a zero is a reading, and
    this run did not read the measure at all. The count the config asked for stays as `items_requested`,
    because a request is not a denominator the run read.
    """
    return {"score": None, "tasks_named": list(tasks), "tasks_resolved": [],
            "tasks_not_resolved": list(tasks), "items_read": 0, "items_requested": limit,
            "harness_version": version,
            "read_nothing": "the harness's task registry exposes no task-resolution function, so the named "
                            "tasks cannot be read as tasks"}


def task_resolver(tasks_module: Any) -> tuple[str, Callable] | None:
    """The task-resolution function the harness's registry actually exposes (issue #141).

    The name differs across harness versions, so the record names the function the run used instead of assuming
    one. A registry that exposes neither is named as having no resolution path.
    """
    for name in ("get_task_dict", "build_task_dict"):
        fn = getattr(tasks_module, name, None)
        if callable(fn):
            return name, fn
    return None


def score_from_rows(rows: dict[str, Any], tasks: list[str], resolved: list[str], limit: int | None,
                    version: str) -> dict[str, Any]:
    """The score as the harness wrote it, on the tasks its registry resolved (issue #141).

    A name the registry does not hold is not read as a task, and a task whose row carries no metric is not put
    into the mean. The metric key the harness wrote is kept as part of the reading, because the same task read
    under a different key is a different number.
    """
    per_task: dict[str, dict[str, Any]] = {}
    metric_read: dict[str, str] = {}
    unread: list[str] = []
    for task in tasks:
        if task not in resolved:
            continue
        row = rows.get(task) or {}
        # The score is the key the primary-metric rule names, not the first number in the row: the harness can
        # write `<metric>_stderr,<filter>` first, and a standard error is not a score (issue #180). A row with
        # only bookkeeping and stderr values carries no metric.
        key = primary_metric_key(row)
        if key is None:
            unread.append(task)
            continue
        # `alias` names the task, so it is not a score.
        per_task[task] = {k: v for k, v in row.items() if isinstance(v, (int, float)) and k != "alias"}
        metric_read[task] = key

    score = (round(sum(float(rows[t][metric_read[t]]) for t in per_task) / len(per_task), 6)
             if per_task else None)
    return {"score": score, "per_task": per_task,
            # The key each task's score was read on, so the mean names the numbers it averaged (issue #180).
            "metric_read": metric_read,
            "tasks_named": list(tasks), "tasks_resolved": list(resolved),
            "tasks_not_resolved": [t for t in tasks if t not in resolved], "tasks_with_no_row": unread,
            "items_read": limit, "harness_version": version}


def scoring_path_error(runner: str, benchmark: str, judge: dict[str, Any] | None,
                       sandbox: dict[str, Any] | None, agent: dict[str, Any] | None,
                       environment: dict[str, Any] | None) -> str | None:
    """What a run that submits one benchmark has to name, or the message saying it named nothing
    (issues #90, #91 and #92).

    The number the record prints is what the scoring path answered, so a run that names no path names no way the
    number could have been produced. A benchmark the table has no path for is not refused for a path it never had.
    """
    required = SCORING_PATH.get(benchmark)
    if required == "judge" and not judge:
        return (f"Runner '{runner}' needs the judge model the run scores with. {benchmark} is scored by an "
                "LLM judge (issue #92), so a run that names no judge has no scoring path to record.")
    if required == "sandbox" and not sandbox:
        return (f"Runner '{runner}' needs the sandbox the generated code runs in. {benchmark} is scored by "
                "running each subproblem's tests (issue #90), so a run that names no sandbox has no execution "
                "path to record.")
    if required == "agent and environment":
        if not (agent or {}).get("name"):
            return (f"Runner '{runner}' needs the agent implementation the run read the tasks through. "
                    "Terminal-Bench is scored by what the agent did inside its environment (issue #91), so a run "
                    "that names no agent has no scoring path to record.")
        if not (environment or {}).get("type"):
            return (f"Runner '{runner}' needs the environment each task runs in. Terminal-Bench runs every task in "
                    "its own environment (issue #91), so a run that names no environment has no scoring path to "
                    "record.")
    return None


def evalscope_generation_config(gen_kwargs: str | None) -> dict[str, Any]:
    """The settings evalscope reads from `--generation-config`. The value is handed as one argument, so a JSON object
    with spaces in it is one object to evalscope; `parse_gen_kwargs` splits on white space the way the lm-eval CLI
    does, which would read none of it (PR #626 review round 2)."""
    text = str(gen_kwargs or "")
    try:
        whole = json.loads(text)
    except ValueError:
        whole = None
    return dict(whole) if isinstance(whole, dict) else parse_gen_kwargs(text)


# The harness flags that decide which items a share of a benchmark reads (issue #831).
SAMPLE_FLAGS = {
    "evalscope": frozenset({"--limit", "--seed", "--dataset-args", "--datasets", "--repeats"}),
    "harbor": frozenset({"-i", "--include-task-name", "-x", "--exclude-task-name", "-l", "--n-tasks", "-t",
                         "--task", "-d", "--dataset", "-p", "--path", "-c", "--config"}),
}


def parse_sample_fraction(spec: str | None, benchmarks: list[str]) -> dict[str, float]:
    """The share of each benchmark a run submits (issue #831), from `--sample-fraction`.

    A bare number is the share of every benchmark the run submits, and `name=share` is the share of that one; the
    two can be named together (`0.1,scicode=0.2`), the named share taking over. A share is above 0 and at most 1,
    and a benchmark named that the run does not submit is refused, so a misspelt name is not read as a full run.
    Benchmarks read in full are left out.
    """
    if not spec or not str(spec).strip():
        return {}

    def share(text: str, where: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"--sample-fraction: {where} is not a number: {text!r}") from None
        if not (0.0 < value <= 1.0) or math.isnan(value):
            raise ValueError(f"--sample-fraction: {where} has to be above 0 and at most 1, got {text!r}")
        return value

    every: float | None = None
    named: dict[str, float] = {}
    for item in (part.strip() for part in str(spec).split(",")):
        if not item:
            continue
        if "=" in item:
            name, text = (side.strip() for side in item.split("=", 1))
            if name not in benchmarks:
                raise ValueError(f"--sample-fraction names {name}, which this run does not submit "
                                 f"({', '.join(benchmarks) or 'no benchmark'})")
            named[name] = share(text, name)
        else:
            every = share(item, "the share of every benchmark")
    shares = {name: named.get(name, every) for name in benchmarks}
    return {name: value for name, value in shares.items() if value is not None and value < 1.0}


def harbor_task_name(task_toml: Path) -> str:
    """A task's name as Harbor reads it: the ``[task] name`` its ``task.toml`` gives, else its dir's name (issue #902).

    A package dataset names its tasks ``org/name`` (``terminal-bench/fix-git``), and Harbor matches
    ``--include-task-name`` and writes each trial's ``task_name`` under that name, not under the dir's.
    """
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    try:
        name = (tomllib.loads(task_toml.read_text(encoding="utf-8")).get("task") or {}).get("name")
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise RuntimeError(f"{task_toml} cannot be read, so the task's name is not known: {error}") from None
    return name if isinstance(name, str) and name else task_toml.parent.name


def harbor_task_names(dataset: str, workdir: Path, run: Callable = subprocess.run) -> list[str]:
    """The task names a Harbor dataset holds, read by downloading it the way `harbor run -d` resolves it (issue #831).

    The download goes to a dir of its own under ``workdir``, made for this call so a call running beside it does
    not remove the listing it is reading (issue #972), and is removed once listed.
    """
    Path(workdir).mkdir(parents=True, exist_ok=True)
    target = Path(tempfile.mkdtemp(prefix=".harbor-task-listing-", dir=workdir))
    try:
        try:
            proc = run(["harbor", "download", dataset, "-o", str(target)], capture_output=True, text=True,
                       check=False)
        except FileNotFoundError:
            raise RuntimeError("Runner 'harbor' is not installed, so the tasks to draw from cannot be listed") from None
        if proc.returncode != 0:
            raise RuntimeError(f"harbor download {dataset} failed (exit {proc.returncode}), so the tasks to draw "
                               f"from cannot be listed:\n{(proc.stderr or '')[-2000:]}")
        names = sorted({harbor_task_name(task) for task in target.glob("*/*/task.toml")}
                       | {harbor_task_name(task) for task in target.glob("*/task.toml")})
    finally:
        shutil.rmtree(target, ignore_errors=True)
    if not names:
        raise RuntimeError(f"harbor download {dataset} listed no task, so there is nothing to draw from")
    return names


def draw_tasks(names: list[str], share: float, seed: int, benchmark: str) -> list[str]:
    """The tasks a run reads at ``share`` of ``names``: ``floor(n * share)`` of them, at least one, drawn without
    replacement from the sorted names by a generator seeded on the run's seed and the benchmark (issue #831).

    The same seed draws the same tasks, so the two sides of a comparison read one subset.
    """
    import random

    population = sorted(set(names))
    count = max(1, math.floor(len(population) * share))
    return sorted(random.Random(f"{seed}:{benchmark}").sample(population, count))


def full_time_estimate(elapsed: float, read: dict[str, float], drawn: dict, population: dict, *, runner: str,
                       n_attempts: int | None = None, n_concurrent: int | None = None,
                       eval_batch_size: int | None = None, extra_args: list[str] | None = None,
                       repeats: int | None = None) -> dict:
    """The full benchmark's time scaled from the share a call read: an estimate, named as one (issue #831).

    Harbor runs ``n_concurrent`` trials at once, so its wall time grows with the rounds of trials, not with the trials:
    nine tasks eight at a time take two rounds, all ninety take twelve, and dividing by the share would read twenty.
    The estimate is scaled by the rounds, every attempt (``-k``) counted as a trial (issue #866). A run whose
    concurrency is not known is scaled by the share, and the record says so.
    """
    if len(set(read.values())) != 1:
        return {"full_seconds_estimate": None,
                "full_seconds_estimate_read_as": "not estimated: the benchmarks of this call were read at different "
                                                 "shares"}
    name, share = next(iter(read.items()))
    named_again = flags_named(extra_args, HARBOR_ROUND_FLAGS) if runner == "harbor" else []
    if runner == "harbor" and n_concurrent and population.get(name) and name in drawn and not named_again:
        # -k not named: taken as one attempt per task, which harbor runs by default (assumed, not read from harbor)
        attempts = n_attempts or 1
        rounds_read = math.ceil(len(drawn[name]) * attempts / n_concurrent)
        rounds_full = math.ceil(population[name] * attempts / n_concurrent)
        return {"full_seconds_estimate": round(elapsed / rounds_read * rounds_full, 1),
                "full_seconds_estimate_read_as": (
                    f"the time of this call scaled by the rounds of trials: {len(drawn[name])} of "
                    f"{population[name]} tasks × {attempts} attempts, {n_concurrent} at a time, are {rounds_read} "
                    f"rounds here and {rounds_full} for all of it; the items drawn take their own time and the "
                    "harness's own start-up is scaled with them, so it is an estimate")}
    if named_again:
        how = (f"--harness-args names {', '.join(named_again)}, which sets the trials or the concurrency after the "
               "run's own, so the time is scaled by the share; trials run at once make a small share take longer than "
               "its share of the whole")
    elif runner == "harbor":
        how = ("the concurrency was not named to the run, so the time is scaled by the share; trials run at once "
               "make a small share take longer than its share of the whole")
    elif runner == "evalscope" and eval_batch_size and eval_batch_size > 1:
        how = (f"the requests were sent {eval_batch_size} at a time, and the time is scaled by the share without "
               "that; a small share then takes longer than its share of the whole")
    else:
        how = "the items drawn take their own time"
    repeat_note = f" ({repeats} repeats)" if runner == "evalscope" and repeats and repeats > 1 else ""
    return {"full_seconds_estimate": round(elapsed / share, 1),
            "full_seconds_estimate_read_as": f"the time of this call{repeat_note} divided by the share it read; {how}, so it is an "
                                             "estimate"}


def _extract_agent_kwargs_secrets(agent_kwargs: Mapping[str, Any] | None) -> list[str]:
    """Extract secret values from both raw and Harbor-parsed `--agent-kwarg` mappings (#1504)."""
    if not isinstance(agent_kwargs, Mapping) or not agent_kwargs:
        return []
    from ..api_provider import extract_secret_values_from_judge

    parsed = {key: harbor_kwarg_value(val) for key, val in agent_kwargs.items()}
    return list(dict.fromkeys([
        *extract_secret_values_from_judge(agent_kwargs),
        *extract_secret_values_from_judge(parsed),
    ]))


def harbor_call_conditions(model_endpoint: str, model_name: str | None, agent: dict[str, Any] | None,
                           environment: dict[str, Any] | None, n_attempts: int | None, n_concurrent: int | None,
                           agent_kwargs: dict[str, Any] | None,
                           eval_profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """What a call asked harbor for, as one value a resume is compared with exactly (PR #906 review round 8)."""
    from ..api_provider import (
        extract_url_credentials,
        sanitize_judge_record,
        sanitize_url_preserving_non_secret_query,
    )

    safe_endpoint = (
        sanitize_url_preserving_non_secret_query(model_endpoint)
        if isinstance(model_endpoint, str)
        else model_endpoint
    )
    cond_extra_secrets = list(dict.fromkeys([
        *(extract_url_credentials(model_endpoint) if isinstance(model_endpoint, str) else ()),
        *_extract_agent_kwargs_secrets(agent_kwargs),
    ]))
    safe_agent_kwargs = sanitize_judge_record(
        dict(sorted((agent_kwargs or {}).items())),
        extra_secrets=cond_extra_secrets,
        preserve_non_secret_query=True,
    )
    out: dict[str, Any] = {"endpoint": safe_endpoint, "model": model_name, "agent": (agent or {}).get("name"),
                           "environment": (environment or {}).get("type"), "trials_per_task": n_attempts,
                           "trials_at_once": n_concurrent, "agent_kwargs": safe_agent_kwargs}
    if eval_profile is not None:
        from ..eval_profile import canonical_eval_profile

        out["eval_profile"] = canonical_eval_profile(eval_profile)
    return out


def harbor_kwarg_value(text: Any) -> Any:
    """An `--agent-kwarg` value as harbor 0.28 reads it into the job's config: JSON, then the Python literals
    True/False/None, else the text (`parse_kwargs` in `harbor/cli/utils.py`), so a value is compared with the one the
    config holds the way harbor wrote it (issue #905)."""
    if not isinstance(text, str):
        return text
    text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return {"True": True, "False": False, "None": None}.get(text, text)


def harbor_resume_mismatches(config: dict, *, model_endpoint: str, model_name: str | None,
                             agent: dict[str, Any] | None, environment: dict[str, Any] | None,
                             n_attempts: int | None, n_concurrent: int | None,
                             agent_kwargs: dict[str, Any] | None, drawn: list[str] | None,
                             api_format: str | None = None) -> list[str]:
    """Where the job's own config and this call disagree, one line each; empty when the call asks for the job the
    config names (issue #905).

    `harbor jobs resume` runs what the job's config names and reads none of the call's flags, so a call that names
    another agent, model, endpoint, trial count, concurrency or task subset would record conditions the trials did not
    run under, and the trials of two conditions would land in one result.
    """
    agents = [item for item in (config.get("agents") or []) if isinstance(item, dict)]
    job_agent = agents[0] if len(agents) == 1 else {}
    datasets = [item for item in (config.get("datasets") or []) if isinstance(item, dict)]
    dataset = datasets[0] if len(datasets) == 1 else {}
    job_environment = config.get("environment") if isinstance(config.get("environment"), dict) else {}
    job_samples = config.get("n_samples", config.get("n_attempts", HARBOR_CONFIG_DEFAULTS["n_samples"]))
    job_concurrent = config.get("n_concurrent_trials", HARBOR_CONFIG_DEFAULTS["n_concurrent_trials"])
    from ..api_provider import (
        extract_secret_values_from_judge,
        extract_url_credentials,
        sanitize_judge_record,
        sanitize_url_preserving_non_secret_query,
    )

    job_base_url = job_agent.get("base_url")
    safe_job_url = (
        sanitize_url_preserving_non_secret_query(job_base_url)
        if isinstance(job_base_url, str)
        else job_base_url
    )
    safe_call_url = (
        sanitize_url_preserving_non_secret_query(model_endpoint)
        if isinstance(model_endpoint, str)
        else model_endpoint
    )
    raw_job_kwargs = job_agent.get("kwargs") or {}
    parsed_call_kwargs = {key: harbor_kwarg_value(value) for key, value in (agent_kwargs or {}).items()}
    kwarg_extra_secrets = list(dict.fromkeys([
        *(extract_url_credentials(job_base_url) if isinstance(job_base_url, str) else ()),
        *(extract_url_credentials(model_endpoint) if isinstance(model_endpoint, str) else ()),
        *extract_secret_values_from_judge(raw_job_kwargs),
        *extract_secret_values_from_judge(agent_kwargs),
        *extract_secret_values_from_judge(parsed_call_kwargs),
    ]))
    safe_job_kwargs = sanitize_judge_record(
        raw_job_kwargs,
        extra_secrets=kwarg_extra_secrets,
        preserve_non_secret_query=True,
    )
    safe_call_kwargs = sanitize_judge_record(
        parsed_call_kwargs,
        extra_secrets=kwarg_extra_secrets,
        preserve_non_secret_query=True,
    )
    asked: list[tuple[str, Any, Any]] = [
        ("agents", len(agents), 1),
        ("dataset", dataset.get("name") if len(datasets) == 1 else [d.get("name") for d in datasets],
         TERMINAL_BENCH["dataset"]),
        ("agent", job_agent.get("name"), (agent or {}).get("name")),
        ("environment", job_environment.get("type"), (environment or {}).get("type")),
        ("trials per task", job_samples, HARBOR_CONFIG_DEFAULTS["n_samples"] if n_attempts is None else n_attempts),
        ("trials at once", job_concurrent,
         HARBOR_CONFIG_DEFAULTS["n_concurrent_trials"] if n_concurrent is None else n_concurrent),
        ("tasks drawn", sorted(dataset.get("task_names") or []) or None, sorted(drawn) if drawn else None),
        ("tasks excluded", dataset.get("exclude_task_names") or None, None),
        ("tasks counted", dataset.get("n_tasks"), None),
        ("model", job_agent.get("model_name"), model_name),
        ("endpoint", safe_job_url, safe_call_url),
        ("agent kwargs", safe_job_kwargs, safe_call_kwargs),
    ]
    if model_name:
        asked.append(("API format", job_agent.get("model_api_format"), api_format or HARBOR_API_FORMAT))
    return [f"{what}: the job names {job!r}, this call {call!r}" for what, job, call in asked if job != call]


def _harbor_jobs(out_dir: Path) -> list[str]:
    """The job dirs `harbor run` named with its stamp under ``out_dir`` (issue #905)."""
    root = Path(out_dir)
    return sorted(p.name for p in root.iterdir() if p.is_dir() and STAMP_RE.match(p.name)) if root.is_dir() else []


def _read_sessions(out_dir: Path) -> list[dict]:
    try:
        loaded = json.loads((Path(out_dir) / HARBOR_SESSIONS).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [entry for entry in loaded if isinstance(entry, dict)] if isinstance(loaded, list) else []


def _write_sessions(out_dir: Path, sessions: list[dict]) -> None:
    path = Path(out_dir) / HARBOR_SESSIONS
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _now() -> str:
    from datetime import datetime

    return datetime.now().astimezone().isoformat(timespec="seconds")


def harbor_session_start(out_dir: Path, *, kind: str, job_name: str | None = None,
                         retry_errors: list[str] | None = None, retried_trials: list[str] | None = None,
                         unfinished_trials: list[str] | None = None, server: dict[str, Any] | None = None,
                         share: dict[str, Any] | None = None, harness_args: list[str] | None = None,
                         conditions: dict[str, Any] | None = None,
                         harness_version: dict[str, Any] | None = None) -> str:
    """Write down that a call began (`run`) or resumed (`resume`) a job, before harbor is launched, and return the
    entry's id (issue #905).

    A `run` does not know the stamp harbor will name its job with, so it names the jobs already there and takes the
    one that appears as its own when it ends.
    """
    entry = {"id": os.urandom(6).hex(), "kind": kind, "job_name": job_name, "started_at": _now(),
             "finished_at": None, "elapsed_seconds": None, "exit": None, "server": server,
             # the share and the seed the call named: two shares can draw the same tasks (PR #906 review round 4)
             "share": share,
             # the flags the call handed `harbor run` (or named again for a resume) (PR #906 review round 6)
             "harness_args": list(harness_args or []),
             # what the call asked harbor for, compared with exactly on a resume (PR #906 review round 8)
             "conditions": conditions,
             # the harbor that ran the call: a resume under another one is refused (issue #987)
             "harness_version": harness_version}
    if kind == "run":
        entry["jobs_before"] = _harbor_jobs(out_dir)
    else:
        entry.update({"retried_error_types": list(retry_errors or []), "retried_trials": list(retried_trials or []),
                      "unfinished_trials": list(unfinished_trials or [])})
    _write_sessions(out_dir, [*_read_sessions(out_dir), entry])
    return entry["id"]


def harbor_session_end(out_dir: Path, session_id: str, elapsed: float, exit_status: Any) -> None:
    """Write down when the call ended and how (harbor's exit code, or `interrupted`) (issue #905)."""
    sessions = _read_sessions(out_dir)
    for entry in sessions:
        if entry.get("id") != session_id:
            continue
        entry.update({"finished_at": _now(), "elapsed_seconds": round(elapsed, 1), "exit": exit_status})
        if entry.get("kind") == "run" and not entry.get("job_name"):
            new = sorted(set(_harbor_jobs(out_dir)) - set(entry.get("jobs_before") or []))
            entry["job_name"] = new[0] if len(new) == 1 else None
    _write_sessions(out_dir, sessions)


def harbor_session_drop(out_dir: Path, session_id: str) -> None:
    """Take back the entry of a call whose harness never started (issue #905)."""
    _write_sessions(out_dir, [entry for entry in _read_sessions(out_dir) if entry.get("id") != session_id])


def harbor_sessions(out_dir: Path, job_name: str | None) -> dict[str, Any]:
    """The calls that ran one job, with the time each took and the totals before and after it was resumed (issue
    #905).

    A `run` whose call was killed before it could write its end names no job; the latest one that began before the job
    appeared is taken as the job's. Its time is not known, so the totals name the calls they could not count.
    """
    sessions = _read_sessions(out_dir)
    if job_name and not any(entry.get("job_name") == job_name and entry.get("kind") == "run" for entry in sessions):
        pending = [entry for entry in sessions if entry.get("kind") == "run" and not entry.get("job_name")
                   and job_name not in (entry.get("jobs_before") or [])]
        if pending:
            max(pending, key=lambda entry: str(entry.get("started_at") or ""))["job_name"] = job_name
            _write_sessions(out_dir, sessions)
    mine = [entry for entry in sessions if job_name and entry.get("job_name") == job_name]
    shown = [{key: entry.get(key) for key in ("kind", "started_at", "finished_at", "elapsed_seconds", "exit",
                                              "retried_error_types", "retried_trials", "unfinished_trials")
                       if key in entry}
             for entry in mine]
    first_resume = next((i for i, entry in enumerate(mine) if entry.get("kind") == "resume"), len(mine))

    def total(entries: list[dict]) -> float | None:
        times = [entry.get("elapsed_seconds") for entry in entries]
        return round(sum(times), 1) if times and all(isinstance(t, (int, float)) for t in times) else None

    unknown = [entry.get("started_at") for entry in mine if not isinstance(entry.get("elapsed_seconds"), (int, float))]
    servers = []
    for entry in mine:
        if entry.get("server") is not None and entry["server"] not in servers:
            servers.append(entry["server"])
    return {"job_name": job_name, "resumed": sum(1 for entry in mine if entry.get("kind") == "resume"),
            # the server each call named, once each: a resume is refused when it names another (review round 1), or
            # when a call named none (review round 2)
            "servers": servers,
            "server_not_recorded_for": [entry.get("started_at") for entry in mine
                                        if entry.get("server") is None or entry.get("conditions") is None],
            "harness_args": [entry.get("harness_args") for i, entry in enumerate(mine) if "harness_args" in entry
                             and entry.get("harness_args") not in [e.get("harness_args") for e in mine[:i]]],
            "conditions": [entry.get("conditions") for i, entry in enumerate(mine) if entry.get("conditions")
                           is not None and entry.get("conditions") not in [e.get("conditions") for e in mine[:i]]],
            # the harbor each call ran under, once each, and the calls that named none (issue #987)
            "harness_versions": [entry.get("harness_version") for i, entry in enumerate(mine)
                                 if entry.get("harness_version") is not None and entry.get("harness_version")
                                 not in [e.get("harness_version") for e in mine[:i]]],
            "harness_version_not_recorded_for": [entry.get("started_at") for entry in mine
                                                 if entry.get("harness_version") is None],
            "shares": [entry.get("share") for i, entry in enumerate(mine)
                       if "share" in entry and entry.get("share") not in [e.get("share") for e in mine[:i]]],
            "sessions": shown,
            "elapsed_seconds_total": total(mine),
            "elapsed_seconds_before_resume": total(mine[:first_resume]),
            "elapsed_seconds_after_resume": total(mine[first_resume:]) if first_resume < len(mine) else None,
            "elapsed_known_for_every_call": not unknown,
            **({"elapsed_not_recorded_for": unknown,
                "elapsed_read_as": ("a call that began at the times named ended without writing how long it ran, so "
                                    "the totals that hold it are not given")} if unknown else {})}


def server_identity(server: dict[str, Any] | None) -> Any:
    """The part of a server's record that decides what answered: the model, its flags and the engine's own record.
    Where that record was read from is a path on this machine, not a property of the server (review round 1), and the
    process and instance id name one running server, which a restart between two GPU windows changes while the
    weights, the engine and the flags stay (PR #906 review round 5)."""
    out = {key: value for key, value in (server or {}).items() if key != "engine_read_from"}
    if isinstance(out.get("engine"), dict):
        out["engine"] = {key: value for key, value in out["engine"].items() if key not in SERVER_PROCESS_KEYS}
    return out


def harbor_unfinished_trials(job: Path) -> list[str]:
    """The trial dirs of a job that hold no result: a trial whose harbor was killed before it wrote one. `harbor jobs
    resume` removes them and runs them again whatever error types it was handed (harbor 0.28.0, `harbor/job.py`), so
    the record names them beside the ones removed for their error type (issue #905)."""
    return [child.name for child in sorted(Path(job).iterdir()) if child.is_dir()
            and (child / "config.json").is_file() and not (child / "result.json").is_file()] \
        if Path(job).is_dir() else []


def harbor_trials_to_retry(job: Path, retry_errors: list[str]) -> list[str]:
    """The trials of a job that ended with one of ``retry_errors``, which `harbor jobs resume -f` removes and runs
    again (issue #905)."""
    names = []
    for child in sorted(Path(job).iterdir()) if Path(job).is_dir() else []:
        record = _read_json(child / "result.json") if child.is_dir() else {}
        if (record.get("exception_info") or {}).get("exception_type") in set(retry_errors):
            names.append(str(record.get("trial_name") or child.name))
    return names


HARBOR_PLACEHOLDER_API_KEY = "EMPTY"


def _normalize_openai_base_url(endpoint: str) -> str | None:
    """Normalize an HTTP(S) server endpoint into an OpenAI-compatible ``.../v1`` base URL (issue #1515)."""
    from urllib.parse import urlsplit, urlunsplit

    raw = str(endpoint or "").strip()
    if not raw:
        return None
    try:
        parts = urlsplit(raw)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    path = parts.path.rstrip("/") or "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _is_official_openai_endpoint(url: str | None) -> bool:
    """Return True only when ``url`` is unset/empty or targets ``https://api.openai.com`` (issue #1515)."""
    from urllib.parse import urlsplit

    raw = str(url or "").strip()
    if not raw:
        return True
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme.lower() == "https"
        and (parts.hostname or "").lower() == "api.openai.com"
        and port in (None, 443)
        and parts.username is None
        and parts.password is None
    )


def _openai_harness_environment(
    model_endpoint: str,
    environ: dict[str, str] | None = None,
    *,
    forward_openai_api_key: bool = False,
) -> tuple[dict[str, str], str]:
    """Build subprocess env for OpenAI-compatible agentic harnesses (bfcl / tau2) without leaking credentials (#1515)."""
    from ..served import API_KEY_ENV

    env = dict(os.environ if environ is None else environ)
    norm_base_url = _normalize_openai_base_url(model_endpoint)
    if norm_base_url is not None:
        env["OPENAI_BASE_URL"] = norm_base_url
    effective_base_url = (
        norm_base_url
        if norm_base_url is not None
        else ((env.get("OPENAI_BASE_URL") or "").strip() or None)
    )
    has_openai_key = bool((env.get("OPENAI_API_KEY") or "").strip())

    if _is_official_openai_endpoint(effective_base_url):
        if has_openai_key:
            return env, "the OPENAI_API_KEY the environment holds (its value is not recorded)"
        env["OPENAI_API_KEY"] = HARBOR_PLACEHOLDER_API_KEY
        return env, (
            f"a placeholder ({HARBOR_PLACEHOLDER_API_KEY}), since the environment held no OPENAI_API_KEY and "
            "the harness's OpenAI client sends no request without one"
        )

    if (env.get(API_KEY_ENV) or "").strip():
        env["OPENAI_API_KEY"] = env[API_KEY_ENV]
        return env, f"the endpoint-specific credential from {API_KEY_ENV} (its value is not recorded)"
    if forward_openai_api_key and has_openai_key:
        return env, (
            "the OPENAI_API_KEY the environment holds via explicit forward_openai_api_key opt-in "
            "(its value is not recorded)"
        )
    env["OPENAI_API_KEY"] = HARBOR_PLACEHOLDER_API_KEY
    if has_openai_key:
        return env, (
            f"a placeholder ({HARBOR_PLACEHOLDER_API_KEY}): ambient OPENAI_API_KEY was intentionally withheld "
            f"from the non-OpenAI endpoint; set {API_KEY_ENV} for custom server credentials"
        )
    return env, (
        f"a placeholder ({HARBOR_PLACEHOLDER_API_KEY}), since the environment held no {API_KEY_ENV} or "
        "OPENAI_API_KEY and the harness's OpenAI client sends no request without one; the local server is not "
        "read as checking it"
    )


def harbor_environment(environ: dict | None = None) -> tuple[dict | None, str]:
    """The environment harbor is launched with, and how its API key was read (issue #904).

    harbor 0.28 calls the server through litellm's OpenAI client, which refuses to send a request without an API key
    even when the local server checks none, so every trial then fails before the model is called. A call whose
    environment holds no `OPENAI_API_KEY` launches harbor with a placeholder; a key the environment holds is passed
    on as it is. The record names which, never the key."""
    environ = dict(os.environ if environ is None else environ)
    if environ.get("OPENAI_API_KEY"):
        return None, "the OPENAI_API_KEY the environment holds (its value is not recorded)"
    environ["OPENAI_API_KEY"] = HARBOR_PLACEHOLDER_API_KEY
    return environ, (f"a placeholder ({HARBOR_PLACEHOLDER_API_KEY}), since the environment held no OPENAI_API_KEY and "
                     "the harness's client sends no request without one; the local server is not read as checking it")


def run_letting_harbor_stop(cmd: list[str], *, grace: float = HARBOR_STOP_GRACE_SECONDS, env: dict | None = None,
                            **_ignored: Any) -> subprocess.CompletedProcess:
    """Run harbor to its end, and on an interruption let it close its trials before the interruption goes on (issue
    #905).

    `subprocess.run` kills the child a quarter second after a Ctrl-C, so harbor never writes the trials it was running
    as cut short (`CancelledError`) and the containers it started are left to it. harbor 0.28 closes them on one
    SIGTERM (`_handle_sigterm` in `harbor/cli/jobs.py` and the trial's own handler in `harbor/trial/trial.py`), so
    harbor runs in a process group of its own, where the terminal's Ctrl-C does not reach it, and is handed exactly
    that one signal. A second Ctrl-C, or ``grace`` seconds, kills it.

    A SIGTERM or SIGHUP that stops this call (a scheduler stopping the process group, the ssh session closing) would no
    longer reach harbor in its own session, and harbor would go on running the job after the call reads as stopped
    (review round 1). While harbor runs, both are read as a Ctrl-C, so harbor is handed the same one signal and waited
    for.
    """
    import signal
    import threading

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    # Only the main thread can set a handler. Called from another thread, nothing could hand a signal on, so harbor
    # stays in this call's process group, where a signal to the group reaches it as it did before (review round 2).
    isolate = threading.current_thread() is threading.main_thread()
    # `harbor run` closes its trials on SIGTERM; `harbor jobs resume` sets no handler for it and would end at once, but
    # reads SIGINT as Python does, as a KeyboardInterrupt its trials close on (harbor 0.28.0: `_handle_sigterm` is
    # installed by `start` only, `harbor/cli/jobs.py`) (PR #906 review round 7).
    stop = signal.SIGINT if list(cmd[1:3]) == ["jobs", "resume"] else signal.SIGTERM
    previous: dict[int, Any] = {}
    if isolate:
        for signum in (signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, interrupted)
    # A call started with SIGINT ignored (a shell's `&` job) would hand harbor that ignore across exec, and the SIGINT a
    # resume is stopped with would not reach it. A handler set while harbor is started is reset to the default in
    # harbor, and the ignore is put back for this call at once.
    unignore = isolate and stop == signal.SIGINT and signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    try:
        if unignore:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, start_new_session=isolate, env=env)
        finally:
            if unignore:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
        def _force_kill() -> None:
            if isolate:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            proc.wait()

        try:
            stdout, stderr = proc.communicate()
        except KeyboardInterrupt:
            proc.send_signal(stop)
            try:
                proc.communicate(timeout=grace)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                _force_kill()
            raise
        except BaseException:
            _force_kill()
            raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _atomic_write_text(path: Path, content: str, *, mode: int | None = None) -> None:
    target_mode = mode
    if target_mode is None:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            st = None
        if st is not None and not stat.S_ISLNK(st.st_mode):
            target_mode = stat.S_IMODE(st.st_mode)
    tmp = path.with_name(f".{path.name}.scrub.{os.urandom(4).hex()}")
    try:
        if target_mode is not None:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                fh = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
            with fh:
                fh.write(content)
                fh.flush()
                os.fchmod(fh.fileno(), target_mode)
        else:
            tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _path_still_exists(path: Path) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def _format_malformed_retained_config_error(
    runner: str,
    malformed_paths: Sequence[Path],
    base_dir: Path,
    *,
    repeat_context: str | None = None,
) -> str:
    """Build a fail-closed error naming only safe relative paths of malformed retained configs (#1504)."""
    base_resolved = base_dir.resolve()

    def _safe_rel(p: Path) -> str:
        try:
            return p.relative_to(base_dir).as_posix()
        except ValueError:
            try:
                return p.resolve().relative_to(base_resolved).as_posix()
            except (OSError, ValueError):
                return p.name

    subject = f"{runner} {repeat_context}" if repeat_context else runner
    still_present = sorted(_safe_rel(p) for p in malformed_paths if _path_still_exists(p))
    removed = sorted(_safe_rel(p) for p in malformed_paths if not _path_still_exists(p))
    if still_present and removed:
        return (
            f"{subject} left malformed/unreadable retained config/artifact file(s) that could not be "
            f"safely scrubbed (removed: {', '.join(removed)}; could not remove: {', '.join(still_present)}) "
            "(issue #1504)"
        )
    if still_present:
        return (
            f"{subject} left malformed/unreadable retained config/artifact file(s) that could not be "
            f"safely scrubbed or removed: {', '.join(still_present)} (issue #1504)"
        )
    return (
        f"{subject} left malformed/unreadable retained config/artifact file(s) that could not be "
        f"safely scrubbed and were removed: {', '.join(removed)} (issue #1504)"
    )


_HARBOR_RESULT_CONFIG_KEYS: frozenset[str] = frozenset({
    "config",
    "configs",
    "agent",
    "agents",
    "agent_config",
    "job_config",
    "trial_config",
    "environment_config",
    "verifier_config",
    "judge",
    "judges",
    "judge_config",
    "model_config",
    "kwargs",
    "agent_kwargs",
    "model_kwargs",
    "extra_kwargs",
    "env",
    "headers",
    "http_headers",
    "extra_headers",
    "default_headers",
})
_HARBOR_RESULT_NON_CONFIG_KEYS: frozenset[str] = frozenset({
    "verifier_result",
    "rewards",
    "stats",
    "metrics",
    "reward_stats",
    "scores",
})


def _scrub_harbor_result_record(
    record: Any,
    *,
    environ: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
) -> Any:
    """Scrub credentials from a Harbor ``result.json`` without masking verifier rewards or stats (#1504).

    Applies full credential-key masking (``sanitize_judge_record``) only inside embedded configuration
    subtrees (e.g. ``config``, ``agent``, ``agents``, ``agent_config``, ``judge``, ``kwargs``,
    ``agent_kwargs``, ``headers``, ``http_headers``). Outside configuration subtrees (including
    ``verifier_result``, ``rewards``, ``stats``, ``metrics``, ``exception_info``, ``agent_result``),
    preserves numeric/boolean values untouched while still scrubbing URLs, tokens, env API keys,
    ``extra_secrets``, and JSON-encoded strings across both values and dict keys.
    """
    from ..api_provider import (
        _FULL_URL_RE,
        _REDACTED_PLACEHOLDER_RE,
        _is_headers_key,
        _malformed_json_has_secret_key,
        _split_camel_case,
        sanitize_judge_record,
        sanitize_secret_text,
        sanitize_url_preserving_non_secret_query,
    )

    def _norm_key(key: str) -> str:
        return _split_camel_case(str(key or "").strip()).lower().replace("-", "_")

    def _is_config_subtree_key(key: str, norm: str) -> bool:
        if not norm:
            return False
        return (
            norm in _HARBOR_RESULT_CONFIG_KEYS
            or norm.endswith("_config")
            or norm.endswith("_kwargs")
            or _is_headers_key(key)
        )

    def _scrub_text(text: str, *, parse_json: bool, in_non_config: bool) -> str:
        stripped = text.strip()
        if _REDACTED_PLACEHOLDER_RE.fullmatch(stripped):
            return text
        if _FULL_URL_RE.match(stripped):
            cleaned_url = sanitize_url_preserving_non_secret_query(stripped)
            return sanitize_secret_text(cleaned_url, environ=environ, extra_secrets=extra_secrets)
        if parse_json and stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (dict, list)):
                    scrubbed_parsed = _walk(parsed, in_non_config=in_non_config)
                    if scrubbed_parsed != parsed:
                        return json.dumps(scrubbed_parsed, ensure_ascii=False, sort_keys=True)
            except RecursionError:
                return "[REDACTED]"
            except json.JSONDecodeError:
                if _malformed_json_has_secret_key(stripped, ignore_pass=in_non_config):
                    return "[REDACTED]"
        return sanitize_secret_text(text, environ=environ, extra_secrets=extra_secrets)

    def _walk(node: Any, *, in_non_config: bool) -> Any:
        if node is None:
            return None
        if isinstance(node, Mapping):
            out: dict[Any, Any] = {}
            for k, v in node.items():
                key_str = str(k)
                out_key: Any = (
                    _scrub_text(k, parse_json=False, in_non_config=in_non_config)
                    if isinstance(k, str)
                    else k
                )
                norm = _norm_key(key_str)
                if not in_non_config and _is_config_subtree_key(key_str, norm):
                    if _is_headers_key(key_str):
                        scrubbed_pair = sanitize_judge_record(
                            {key_str: v},
                            environ=environ,
                            extra_secrets=extra_secrets,
                            preserve_non_secret_query=True,
                        )
                        out[out_key] = next(iter(scrubbed_pair.values()))
                    else:
                        out[out_key] = sanitize_judge_record(
                            v,
                            environ=environ,
                            extra_secrets=extra_secrets,
                            preserve_non_secret_query=True,
                        )
                else:
                    child_non_config = in_non_config or (norm in _HARBOR_RESULT_NON_CONFIG_KEYS)
                    out[out_key] = _walk(v, in_non_config=child_non_config)
            return out
        if isinstance(node, (list, tuple)):
            return [_walk(item, in_non_config=in_non_config) for item in node]
        if isinstance(node, str):
            return _scrub_text(node, parse_json=True, in_non_config=in_non_config)
        return node

    return _walk(record, in_non_config=False)


def _scrub_retained_config_file(
    path: Path,
    *,
    environ: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
    harbor_result: bool | None = None,
) -> Literal["unchanged", "scrubbed", "removed_malformed", "unscrubbable"]:
    """Scrub credentials in-place from one retained JSON/YAML harness artifact file (#1504).

    Fails closed when a retained config/artifact cannot be decoded, parsed as structured JSON/YAML,
    or safely rewritten: unlinks the file immediately so arbitrary credentials cannot persist on disk.
    """
    from ..api_provider import sanitize_judge_record

    suffix = path.suffix.lower()
    if suffix not in (".json", ".yaml", ".yml"):
        return "unchanged"
    if path.is_symlink() or not path.is_file():
        return "unchanged"

    def _fail_closed_remove() -> Literal["removed_malformed", "unscrubbable"]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            return "unscrubbable" if _path_still_exists(path) else "removed_malformed"
        return "removed_malformed"

    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "unchanged"
    except (UnicodeDecodeError, OSError):
        return _fail_closed_remove()

    if suffix == ".json":
        try:
            data = json.loads(raw_text)
        except (json.JSONDecodeError, RecursionError):
            return _fail_closed_remove()
        if not isinstance(data, (dict, list)):
            return _fail_closed_remove()
        use_harbor_result = (
            harbor_result
            if harbor_result is not None
            else (path.name == "result.json" and path.parent.name != "configs")
        )
        try:
            if use_harbor_result:
                scrubbed = _scrub_harbor_result_record(
                    data,
                    environ=environ,
                    extra_secrets=extra_secrets,
                )
            else:
                scrubbed = sanitize_judge_record(
                    data,
                    environ=environ,
                    extra_secrets=extra_secrets,
                    preserve_non_secret_query=True,
                )
        except RecursionError:
            return _fail_closed_remove()
        if scrubbed != data:
            try:
                _atomic_write_text(path, json.dumps(scrubbed, ensure_ascii=False, indent=2))
            except OSError:
                return _fail_closed_remove()
            return "scrubbed"
        return "unchanged"

    if not raw_text.strip():
        return "unchanged"
    try:
        data = yaml.safe_load(raw_text)
    except (yaml.YAMLError, RecursionError):
        return _fail_closed_remove()
    if not isinstance(data, (dict, list)):
        return _fail_closed_remove()
    scrubbed = sanitize_judge_record(
        data,
        environ=environ,
        extra_secrets=extra_secrets,
        preserve_non_secret_query=True,
    )
    if scrubbed != data:
        try:
            _atomic_write_text(
                path,
                yaml.safe_dump(scrubbed, sort_keys=False, allow_unicode=True),
            )
        except (OSError, yaml.YAMLError):
            return _fail_closed_remove()
        return "scrubbed"
    return "unchanged"


_RetainedFileSignature = tuple[int, int, int, bytes | None]


def _retained_file_digest(path: Path) -> bytes | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.digest()
    except OSError:
        return None


def _retained_file_signature(path: Path) -> _RetainedFileSignature | None:
    """Return ``(st_mtime_ns, st_size, st_ino, sha256_or_none)`` for a regular non-symlink file."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino, _retained_file_digest(path))


def _matches_pre_existing_file(
    path: Path,
    prev_sig: tuple[int, int, int] | _RetainedFileSignature,
) -> bool:
    """Return True only when ``path`` still matches a pre-launch regular-file snapshot."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    stat_sig = (st.st_mtime_ns, st.st_size, st.st_ino)
    if len(prev_sig) == 3:
        return stat_sig == prev_sig
    if len(prev_sig) == 4:
        if stat_sig != prev_sig[:3]:
            return False
        return _retained_file_digest(path) == prev_sig[3]
    return False


def _collect_retained_harness_config_targets(
    root_dir: Path,
    *,
    runner: str,
    only_dirs: Sequence[Path] | None = None,
    exclude_dir_names: Collection[str] | None = None,
) -> list[Path]:
    """Collect retained Harbor/EvalScope config/result file paths within ``root_dir`` (#1504)."""
    root = Path(root_dir)
    if not root.is_dir() or root.is_symlink():
        return []
    try:
        root_resolved = root.resolve()
    except OSError:
        return []
    excluded = set(exclude_dir_names) if exclude_dir_names else set()

    def _is_within_root(candidate: Path) -> bool:
        if candidate.is_symlink():
            return False
        try:
            return candidate.resolve().is_relative_to(root_resolved)
        except OSError:
            return False

    targets: list[Path] = []
    seen_targets: set[Path] = set()

    def _add_target(candidate: Path) -> None:
        if not candidate.is_file() or not _is_within_root(candidate):
            return
        try:
            resolved = candidate.resolve()
        except OSError:
            return
        if resolved not in seen_targets:
            seen_targets.add(resolved)
            targets.append(candidate)

    if runner == "harbor":
        def _add_harbor_dir(job_dir: Path, *, include_trials: bool = True) -> None:
            for name in ("config.json", "result.json"):
                _add_target(job_dir / name)
            if not include_trials:
                return
            try:
                grandchildren = sorted(job_dir.iterdir())
            except OSError:
                grandchildren = []
            for trial_dir in grandchildren:
                if not trial_dir.is_dir() or not _is_within_root(trial_dir):
                    continue
                for name in ("config.json", "result.json"):
                    _add_target(trial_dir / name)

        if only_dirs is not None:
            for raw_dir in only_dirs:
                target_dir = Path(raw_dir)
                if not target_dir.is_dir() or not _is_within_root(target_dir):
                    continue
                target_resolved = target_dir.resolve()
                if target_resolved != root_resolved and target_dir.name in excluded:
                    continue
                _add_harbor_dir(target_dir, include_trials=(target_resolved != root_resolved))
        else:
            _add_harbor_dir(root, include_trials=False)
            try:
                children = sorted(root.iterdir())
            except OSError:
                children = []
            for child in children:
                if child.name in excluded or not child.is_dir() or not _is_within_root(child):
                    continue
                if not (STAMP_RE.match(child.name) or (child / "config.json").is_file()):
                    continue
                _add_harbor_dir(child, include_trials=True)
    elif runner == "evalscope":
        stack: list[tuple[Path, int]] = []
        if only_dirs is not None:
            for raw_dir in only_dirs:
                target_dir = Path(raw_dir)
                if not target_dir.is_dir() or not _is_within_root(target_dir):
                    continue
                target_resolved = target_dir.resolve()
                if target_resolved != root_resolved and target_dir.name in excluded:
                    continue
                stack.append((target_dir, 0))
        else:
            stack.append((root, 0))
        visited_dirs: set[Path] = set()
        while stack:
            current, depth = stack.pop()
            try:
                current_resolved = current.resolve()
            except OSError:
                continue
            if current_resolved in visited_dirs:
                continue
            visited_dirs.add(current_resolved)
            configs_dir = current / "configs"
            if configs_dir.is_dir() and _is_within_root(configs_dir):
                try:
                    cfg_files = sorted(configs_dir.iterdir())
                except OSError:
                    cfg_files = []
                for cfg in cfg_files:
                    if cfg.suffix.lower() in (".yaml", ".yml", ".json"):
                        _add_target(cfg)
            if depth >= 3:
                continue
            try:
                subdirs = sorted(current.iterdir())
            except OSError:
                subdirs = []
            for sub in subdirs:
                if current_resolved == root_resolved and sub.name in excluded:
                    continue
                if not sub.is_dir() or not _is_within_root(sub) or sub.name == "configs":
                    continue
                if (
                    STAMP_RE.match(sub.name)
                    or sub.name.startswith("repeat_")
                    or sub.name.startswith("repeats_")
                    or sub.name.startswith(".evalscope-repeats-")
                ):
                    stack.append((sub, depth + 1))

    return targets


def _snapshot_retained_harness_configs(
    root_dir: Path,
    *,
    runner: str,
    only_dirs: Sequence[Path] | None = None,
    exclude_dir_names: Collection[str] | None = None,
) -> dict[Path, _RetainedFileSignature]:
    """Snapshot pre-launch retained config/result files so untouched historical artifacts are skipped (#1504)."""
    snapshot: dict[Path, _RetainedFileSignature] = {}
    for target in _collect_retained_harness_config_targets(
        root_dir,
        runner=runner,
        only_dirs=only_dirs,
        exclude_dir_names=exclude_dir_names,
    ):
        sig = _retained_file_signature(target)
        if sig is None:
            continue
        try:
            key = target.resolve()
        except OSError:
            key = target
        snapshot[key] = sig
    return snapshot


def _scrub_retained_harness_configs(
    root_dir: Path,
    *,
    runner: str,
    environ: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
    only_dirs: Sequence[Path] | None = None,
    exclude_dir_names: Collection[str] | None = None,
    pre_existing_files: Mapping[Path, tuple[int, int, int] | _RetainedFileSignature] | None = None,
) -> list[Path]:
    """Scrub credentials from retained Harbor/EvalScope job and task config files under ``root_dir`` (#1504).

    Optional scope filters restrict scrubbing to the current invocation's artifacts:
    - ``only_dirs``: scrub only files under the given directories within ``root_dir``.
    - ``exclude_dir_names``: skip top-level child directories under ``root_dir`` with matching names.
    - ``pre_existing_files``: mapping of pre-launch file paths to stat (or stat+digest) signatures;
      files whose signature is unchanged since before launch are left untouched.

    Returns the list of malformed/unreadable artifact paths that failed scrubbing and were removed (or
    could not be removed) so callers can fail closed.
    """
    targets = _collect_retained_harness_config_targets(
        root_dir,
        runner=runner,
        only_dirs=only_dirs,
        exclude_dir_names=exclude_dir_names,
    )
    pre_existing_lookup: dict[Path, tuple[int, int, int] | _RetainedFileSignature] = {}
    if pre_existing_files:
        for path_key, sig in pre_existing_files.items():
            p = Path(path_key)
            pre_existing_lookup[p] = sig
            try:
                pre_existing_lookup[p.resolve()] = sig
            except OSError:
                pass

    malformed_paths: list[Path] = []
    for target in targets:
        if pre_existing_lookup:
            prev_sig = pre_existing_lookup.get(target)
            if prev_sig is None:
                try:
                    prev_sig = pre_existing_lookup.get(target.resolve())
                except OSError:
                    prev_sig = None
            if prev_sig is not None and _matches_pre_existing_file(target, prev_sig):
                continue
        status = _scrub_retained_config_file(
            target,
            environ=environ,
            extra_secrets=extra_secrets,
            harbor_result=(runner == "harbor" and target.name == "result.json"),
        )
        if status in ("removed_malformed", "unscrubbable"):
            malformed_paths.append(target)
    return malformed_paths


def _restore_harbor_resume_endpoint_credentials(
    root_dir: Path,
    job_dir: Path,
    *,
    model_endpoint: str,
    agent_kwargs: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    extra_secrets: Sequence[str] = (),
) -> list[Path]:
    """Temporarily restore live endpoint and `--agent-kwarg` credentials in retained Harbor configs for resume (#1504).

    Callers MUST invoke this inside a ``try ... finally`` block that runs ``_scrub_retained_harness_configs`` so
    credentials are always removed from disk after ``harbor jobs resume`` exits or fails.
    """
    from ..api_provider import (
        extract_url_credentials,
        sanitize_judge_record,
        sanitize_secret_text,
        sanitize_url_preserving_non_secret_query,
        sanitize_url_without_credentials,
    )

    live_endpoint = str(model_endpoint or "").strip()
    parsed_kwargs = (
        {key: harbor_kwarg_value(val) for key, val in agent_kwargs.items()}
        if isinstance(agent_kwargs, Mapping) and agent_kwargs
        else {}
    )
    endpoint_secrets = extract_url_credentials(live_endpoint) if live_endpoint else []
    kwarg_secrets = _extract_agent_kwargs_secrets(agent_kwargs)
    all_extra_secrets = list(dict.fromkeys([*extra_secrets, *endpoint_secrets, *kwarg_secrets]))

    sanitized_preserved = sanitize_url_preserving_non_secret_query(live_endpoint) if live_endpoint else ""
    sanitized_no_query = sanitize_url_without_credentials(live_endpoint) if live_endpoint else ""
    scrubbed_preserved = (
        sanitize_judge_record(
            live_endpoint,
            environ=environ,
            extra_secrets=all_extra_secrets,
            preserve_non_secret_query=True,
        )
        if live_endpoint
        else ""
    )
    needs_endpoint_restore = bool(
        live_endpoint
        and (
            live_endpoint != sanitized_preserved
            or live_endpoint != scrubbed_preserved
            or endpoint_secrets
        )
    )

    restorable_kwargs: dict[str, tuple[Any, list[Any]]] = {}
    for key, live_val in parsed_kwargs.items():
        scrubbed_pres = next(
            iter(
                sanitize_judge_record(
                    {key: live_val},
                    environ=environ,
                    extra_secrets=all_extra_secrets,
                    preserve_non_secret_query=True,
                ).values()
            )
        )
        scrubbed_noq = next(
            iter(
                sanitize_judge_record(
                    {key: live_val},
                    environ=environ,
                    extra_secrets=all_extra_secrets,
                    preserve_non_secret_query=False,
                ).values()
            )
        )
        if scrubbed_pres != live_val or scrubbed_noq != live_val:
            variants = [scrubbed_pres]
            if scrubbed_noq != scrubbed_pres:
                variants.append(scrubbed_noq)
            restorable_kwargs[key] = (live_val, variants)

    if not needs_endpoint_restore and not restorable_kwargs:
        return []

    root = Path(root_dir)
    if not root.is_dir() or root.is_symlink():
        return []
    root_resolved = root.resolve()

    def _is_within(candidate: Path, base_resolved: Path) -> bool:
        if candidate.is_symlink():
            return False
        try:
            return candidate.resolve().is_relative_to(base_resolved)
        except OSError:
            return False

    job = Path(job_dir)
    if not job.is_dir() or not _is_within(job, root_resolved):
        return []
    job_resolved = job.resolve()
    if job_resolved.parent != root_resolved:
        return []

    scrubbed_no_query = (
        sanitize_secret_text(
            sanitized_no_query,
            environ=environ,
            extra_secrets=all_extra_secrets,
        )
        if sanitized_no_query
        else ""
    )
    sanitized_targets = {
        val
        for val in (sanitized_preserved, scrubbed_preserved, sanitized_no_query, scrubbed_no_query)
        if isinstance(val, str) and val
    }

    def _matches_endpoint(val: Any) -> bool:
        if not needs_endpoint_restore or not isinstance(val, str):
            return False
        stripped = val.strip()
        if not stripped or stripped == live_endpoint:
            return False
        if stripped in sanitized_targets:
            return True
        if "://" in stripped and sanitized_preserved:
            return sanitize_url_preserving_non_secret_query(stripped) == sanitized_preserved
        return False

    def _matches_kwarg(current_val: Any, live_val: Any, variants: list[Any]) -> bool:
        if type(current_val) is type(live_val) and current_val == live_val:
            return False
        for variant in variants:
            if type(current_val) is type(variant) and current_val == variant:
                return True
        if (
            isinstance(current_val, str)
            and isinstance(live_val, str)
            and "://" in current_val
            and "://" in live_val
        ):
            live_preserved = sanitize_url_preserving_non_secret_query(live_val)
            if live_preserved and sanitize_url_preserving_non_secret_query(current_val) == live_preserved:
                return True
        return False

    def _restore_in_kwargs(node: Any, *, is_root_kwargs: bool = False) -> bool:
        changed = False
        if isinstance(node, dict):
            restored_keys: set[str] = set()
            if is_root_kwargs and restorable_kwargs:
                for key, (live_val, variants) in restorable_kwargs.items():
                    if key in node and _matches_kwarg(node[key], live_val, variants):
                        node[key] = copy.deepcopy(live_val)
                        restored_keys.add(key)
                        changed = True
            if needs_endpoint_restore:
                for key, val in list(node.items()):
                    if key in restored_keys:
                        continue
                    if key == "base_url" and _matches_endpoint(val):
                        node[key] = live_endpoint
                        changed = True
                    elif isinstance(val, (dict, list)) and _restore_in_kwargs(val, is_root_kwargs=False):
                        changed = True
        elif isinstance(node, list) and needs_endpoint_restore:
            for item in node:
                if isinstance(item, (dict, list)) and _restore_in_kwargs(item, is_root_kwargs=False):
                    changed = True
        return changed

    def _restore_in_agent(agent_cfg: Any) -> bool:
        if not isinstance(agent_cfg, dict):
            return False
        changed = False
        if "base_url" in agent_cfg and _matches_endpoint(agent_cfg["base_url"]):
            agent_cfg["base_url"] = live_endpoint
            changed = True
        if (
            "kwargs" in agent_cfg
            and isinstance(agent_cfg["kwargs"], (dict, list))
            and _restore_in_kwargs(agent_cfg["kwargs"], is_root_kwargs=True)
        ):
            changed = True
        return changed

    def _restore_in_config(cfg: Any) -> bool:
        if not isinstance(cfg, dict):
            return False
        changed = False
        agents = cfg.get("agents")
        if isinstance(agents, list):
            for item in agents:
                if _restore_in_agent(item):
                    changed = True
        if _restore_in_agent(cfg.get("agent")):
            changed = True
        if (
            "kwargs" in cfg
            and isinstance(cfg["kwargs"], (dict, list))
            and _restore_in_kwargs(cfg["kwargs"], is_root_kwargs=True)
        ):
            changed = True
        return changed

    targets: list[Path] = []
    job_cfg = job / "config.json"
    if job_cfg.is_file() and _is_within(job_cfg, job_resolved):
        targets.append(job_cfg)
    try:
        children = sorted(job.iterdir())
    except OSError:
        children = []
    for trial_dir in children:
        if not trial_dir.is_dir() or not _is_within(trial_dir, job_resolved):
            continue
        trial_cfg = trial_dir / "config.json"
        if trial_cfg.is_file() and _is_within(trial_cfg, job_resolved):
            targets.append(trial_cfg)

    restored: list[Path] = []
    for target in targets:
        try:
            raw_text = target.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError):
            continue
        if _restore_in_config(data):
            _atomic_write_text(
                target,
                json.dumps(data, ensure_ascii=False, indent=2),
                mode=0o600,
            )
            restored.append(target)
    return restored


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
    agent: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    n_attempts: int | None = None,
    n_concurrent: int | None = None,
    agent_kwargs: dict[str, Any] | None = None,
    no_timestamp: bool = False,
    sample_fractions: dict[str, float] | None = None,
    resume: bool = False,
    resume_retry_errors: list[str] | None = None,
    server: dict[str, Any] | None = None,
    run: Callable | None = None,
    timeout_reason: str | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    reasoning_effort: dict[str, Any] | None = None,
    provider: str | None = None,
    provider_env: dict[str, str] | None = None,
    api_format: str | None = None,
    api_key_read_as_override: str | None = None,
    eval_profile: dict[str, Any] | None = None,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Launch an official Agentic harness (BFCL v3 / tau2-bench) as an external
    process against a local OpenAI-compatible server (docs/evaluation.md 4.3.1).

    The server identity/args are recorded by the caller in the manifest.
    Runners are resolved from the environment; a missing harness is a clear
    error, not a silent skip.

    `evalscope` is the official harness for benchmarks lm-eval has no task for, AA-LCR and SciCode among
    them (issues #92 and #90). AA-LCR is scored by an LLM judge and SciCode by running the model's code in a
    sandbox, so the scoring path is part of the measurement: a run that names no judge or no sandbox names no
    way the number could have been produced, and the record says so instead of printing a rate.

    `harbor` is the official harness for Terminal-Bench (issue #91). The number is what the tests answered about
    the work the agent did inside each task's own environment, so both the agent implementation and the environment
    are part of the measurement: a run that names neither names no way the number could have been produced.

    `sample_fractions` reads a share of each benchmark it names instead of all of it (issue #831). evalscope shuffles
    the items with the run's seed and keeps the share (`--limit`); Harbor runs the tasks `draw_tasks` draws. A share
    is a reading of that subset, not of the benchmark, so the record names the share, the seed and what was drawn,
    and the time the full benchmark would take is an estimate scaled from the share.

    `resume` continues the Harbor job already in ``out_dir`` with `harbor jobs resume` instead of starting a new one
    (issue #905). The job runs what its own config names, so the call has to name the same conditions and is refused
    otherwise; the trials that ended with one of ``resume_retry_errors`` (an interruption's `CancelledError` by
    default) are removed and run again. The record names every call that ran the job and the time each took.
    """
    from ..chat_template import merge_evalscope_chat_template_kwargs, resolve_chat_template_kwargs
    from ..reasoning_effort import active_reasoning_effort, canonical_reasoning_effort

    repeats = validate_repeats(repeats, runner=runner)
    effective_effort = (canonical_reasoning_effort(reasoning_effort)
                        if reasoning_effort is not None else active_reasoning_effort())
    effective_ct_kwargs = resolve_chat_template_kwargs(chat_template_kwargs)
    if provider is not None and runner not in ("evalscope", "harbor"):
        raise RuntimeError(
            f"Runner '{runner}' is not supported with commercial API --provider={provider!r}; "
            "use evalscope or harbor (issue #914)"
        )
    if effective_effort is not None:
        if effective_effort.get("delivery") == "harmony_system":
            raise RuntimeError(
                f"Runner '{runner}' does not support forwarding Harmony system message for --reasoning-effort "
                f"({effective_effort['level']!r}); refusing to record unapplied reasoning_effort (issue #621)"
            )
        if effective_effort.get("delivery") == "template_kwargs":
            merged_ct = dict(effective_ct_kwargs or {})
            for k, v in (effective_effort.get("template_kwargs") or {}).items():
                if k in merged_ct and merged_ct[k] != v:
                    raise RuntimeError(
                        f"chat_template_kwargs[{k!r}]={merged_ct[k]!r} conflicts with reasoning_effort "
                        f"{effective_effort['level']!r} ({k}={v!r}) (issue #621)"
                    )
                merged_ct[k] = v
            effective_ct_kwargs = merged_ct
    if effective_ct_kwargs is not None:
        if runner != "evalscope":
            raise RuntimeError(
                f"Runner '{runner}' does not support forwarding --chat-template-kwargs ({effective_ct_kwargs!r}); "
                "refusing to run rather than recording an unapplied template setting (issue #620)"
            )
        server_candidates = (
            (server.get("model"), server.get("model_path"))
            if isinstance(server, dict)
            else ()
        )
        try:
            gpt_oss_top_effort = _resolve_gpt_oss_api_reasoning_effort(
                effective_effort,
                effective_ct_kwargs,
                model_name,
                *server_candidates,
                context_label=f"Runner '{runner}'",
            )
            gen_kwargs = merge_evalscope_chat_template_kwargs(
                gen_kwargs,
                effective_ct_kwargs,
                top_level_reasoning_effort=gpt_oss_top_effort,
            )
        except ValueError as exc:
            raise RuntimeError(str(exc)) from None
    # read at call time, so a caller that replaces `subprocess.run` replaces what the harness is launched with
    run = run or subprocess.run
    if resume and runner != "harbor":
        raise RuntimeError(f"Runner '{runner}' has no job to resume; --resume continues a Harbor job (issue #905)")
    out_dir.mkdir(parents=True, exist_ok=True)
    # No task named is the same as an empty list: each runner then reads its default benchmark, as the bfcl and tau2
    # branches already did (issue #592).
    tasks = list(tasks or [])
    if runner in ("evalscope", "harbor"):
        benchmarks = list(tasks) or ([TERMINAL_BENCH["benchmark"]] if runner == "harbor" else [AA_LCR["benchmark"]])
        # Harbor reads one dataset per job, and the dataset it reads is the Terminal-Bench one this record names. A
        # run that asks for another name would launch the fixed dataset and record a name the job never read, so the
        # check is made before the job is launched (issue #91).
        if runner == "harbor" and benchmarks != [TERMINAL_BENCH["benchmark"]]:
            raise RuntimeError(
                f"Runner '{runner}' reads only {TERMINAL_BENCH['dataset']} ({TERMINAL_BENCH['version']}), so the "
                f"run cannot submit {', '.join(benchmarks)} (issue #91)."
            )
        # Every benchmark the run submits has to name the path that scored it, since the number is what that path
        # answered. A run that names several benchmarks cannot record one of them alone (issues #90, #91 and #92).
        for benchmark in benchmarks:
            error = scoring_path_error(runner, benchmark, judge, sandbox, agent, environment)
            if error:
                raise RuntimeError(error)
    shares = dict(sample_fractions or {})
    sample: dict[str, Any] | None = None
    if shares:
        if runner not in ("evalscope", "harbor"):
            raise RuntimeError(f"Runner '{runner}' has no way to read a share of its benchmark (issue #831)")
        if seed is None:
            raise RuntimeError("a share of a benchmark is drawn with the run's seed, and none was named; name it "
                               "with --seed so the other side reads the same subset (issue #831)")
        submitted = list(tasks) or ([TERMINAL_BENCH["benchmark"]] if runner == "harbor" else [AA_LCR["benchmark"]])
        unknown = sorted(set(shares) - set(submitted))
        if unknown:
            raise RuntimeError(f"a share was named for {', '.join(unknown)}, which this run does not submit")
        sample = {"fractions": dict(sorted(shares.items())), "seed": seed,
                  "read_as": ("a share of each benchmark named: the rate is a reading of the subset drawn, not of the "
                              "benchmark, and is not compared with a run over all of it")}
    from ..api_provider import (
        assert_no_secrets_in_record,
        extract_secret_values_from_judge,
        extract_url_credentials,
        sanitize_judge_record,
        sanitize_secret_text,
        sanitize_url_without_credentials,
    )

    safe_model_endpoint = sanitize_url_without_credentials(model_endpoint)
    effective_model = (str(model_name).strip() if model_name is not None else "") or safe_model_endpoint
    resume_job: Path | None = None
    if runner == "bfcl":
        cmd = ["bfcl", "generate", "--model", effective_model, "--backend", "openai"]
        if tasks:
            cmd += ["--test-category", ",".join(tasks)]
    elif runner == "tau2":
        cmd = ["tau2", "run", "--agent-llm", effective_model]
        if tasks:
            cmd += ["--task-set", ",".join(tasks)]
    elif runner == "evalscope":
        benchmarks = list(tasks) or [AA_LCR["benchmark"]]
        # `--work-dir` is where the harness puts its own run dir, so the record, the config snapshot and the
        # per-item rows stay together and can be resolved as one run (issue #68, PR #80 review round 15).
        if not model_name:
            # evalscope calls the server by the model name it is handed. Without one it picks its mock backend, which
            # answers every item with a fixed string, so the run would record the mock's score (issue #667).
            raise RuntimeError("evalscope calls the server by the served model's name, and none was named; name it "
                               "with --server-model (issue #667)")
        # `--model` is the name the server is called with and `--model-id` only the name the report shows, so both
        # are named, and the backend is named as the OpenAI-compatible server rather than left to evalscope to infer
        # (issue #667).
        cmd = ["evalscope", "eval", "--api-url", model_endpoint, "--work-dir", str(out_dir),
               "--eval-type", EVALSCOPE_EVAL_TYPE, "--model", model_name, "--model-id", model_name]
        if benchmarks:
            cmd += ["--datasets", *benchmarks]
        if judge:
            cmd += ["--judge", json.dumps(judge, ensure_ascii=False, sort_keys=True)]
        if sandbox:
            cmd += ["--sandbox", json.dumps(sandbox, ensure_ascii=False, sort_keys=True)]
        if shares:
            # evalscope keeps one share for every dataset of a call (`--limit`), so a call whose benchmarks are read
            # at different shares cannot be one invocation; each is named in a call of its own.
            per = {benchmark: shares.get(benchmark, 1.0) for benchmark in benchmarks}
            if len(set(per.values())) > 1:
                raise RuntimeError(f"evalscope reads one share for every benchmark of a call, and this one names "
                                   f"{per}; run the benchmarks with different shares in calls of their own "
                                   "(--tasks) (issue #831)")
            # shuffled with the run's seed before the share is kept, so the share is not the first items
            dataset_args = {**(dataset_args or {})}
            for benchmark in benchmarks:
                dataset_args[benchmark] = {**(dataset_args.get(benchmark) or {}), "shuffle": True}
            cmd += ["--limit", repr(float(next(iter(per.values()))))]
        if dataset_args:
            cmd += ["--dataset-args", json.dumps(dataset_args, ensure_ascii=False, sort_keys=True)]
        if seed is not None:
            cmd += ["--seed", str(seed)]
        if gen_kwargs:
            named = evalscope_generation_config(gen_kwargs)
            if "max_new_tokens" in named and "max_tokens" not in named:
                # evalscope's generation config caps a request through `max_tokens` only; `max_new_tokens` is kept as
                # an extra field that no request carries, so the run would generate to the server's own limit while
                # the record reads the cap it named (issue #574).
                raise RuntimeError(f"The generation config {gen_kwargs!r} names `max_new_tokens`, which evalscope does "
                                 "not hand the model, and no `max_tokens`; name the cap as `max_tokens` (issue #574)")
            cmd += ["--generation-config", str(gen_kwargs)]
        if eval_batch_size is not None:
            cmd += ["--eval-batch-size", str(eval_batch_size)]
        # `--no-timestamp` is the harness's own layout flag: the run writes into the work dir instead of under a
        # timestamped dir inside it. The reader has to resolve the same dir the invocation wrote into, so the flag
        # is recorded as what decided the run dir and not left as a guess from the tree (issue #119).
        if no_timestamp:
            cmd += ["--no-timestamp"]
    elif runner == "harbor":
        benchmarks = [TERMINAL_BENCH["benchmark"]]
        # Checked before anything is launched (the share's task listing downloads the dataset): a flag named again is
        # read after the run's own and asks another model or another server, while the record names the served
        # model at the endpoint (issue #839).
        named_again = flags_named(extra_args, HARBOR_MODEL_FLAGS)
        if named_again:
            raise RuntimeError(f"--harness-args names {', '.join(named_again)}, which the run sets itself from the "
                               "endpoint and --server-model; name the model there instead (issue #839)")
        # `--jobs-dir` is where the harness puts its own job dir, so its config, its result and the trajectories the
        # trials recorded stay together and can be resolved as one run (issue #68, PR #80 review round 15; issue #91).
        cmd = ["harbor", "run", "-d", TERMINAL_BENCH["dataset"], "--jobs-dir", str(out_dir),
               "--agent", str((agent or {}).get("name")), "--env", str((environment or {}).get("type")),
               "--base-url", model_endpoint]
        if model_name:
            cmd += ["--model", model_name]
            # The harness maps a model string to a provider before it calls the endpoint. The name is the one the
            # local server answers to, so it is passed unchanged instead of being mapped to a provider the run never
            # used (issue #91), whatever it holds: vLLM answers to the Hub id it loaded (`Qwen/Qwen3.6-35B-A3B`) by
            # default, and an id can itself start with a provider's name (`openai/gpt-oss-20b`), so a "/" says
            # nothing about a provider (issue #840).
            # The harness hands the unchanged string to the agent's client only together with an API format;
            # without one the client is handed a name with no provider and refuses it before any call. The run
            # talks to an OpenAI-compatible server, so the format is its chat completions API (issue #755). harbor
            # 0.28 then routes `openai/<the whole name>` through litellm, which asks the server for the whole name.
            effective_harbor_format = api_format or HARBOR_API_FORMAT
            cmd += ["--skip-model-parsing-and-provider-mapping", "--api-format", effective_harbor_format]
        if n_attempts is not None:
            # The long flag was renamed from --n-attempts to --n-samples in harbor 0.28; `-k` is the short flag for it
            # under both names, so the trial count reaches either version (issue #749).
            cmd += ["-k", str(n_attempts)]
        if n_concurrent is not None:
            cmd += ["--n-concurrent", str(n_concurrent)]
        for key, value in sorted((agent_kwargs or {}).items()):
            rendered = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
            cmd += ["--agent-kwarg", f"{key}={rendered}"]
        if shares:
            share = shares[TERMINAL_BENCH["benchmark"]]
            population = harbor_task_names(TERMINAL_BENCH["dataset"], out_dir, run)
            drawn = draw_tasks(population, share, int(seed), TERMINAL_BENCH["benchmark"])
            for name in drawn:
                cmd += ["--include-task-name", name]
            sample.update({"population": {TERMINAL_BENCH["benchmark"]: len(population)},
                           "drawn": {TERMINAL_BENCH["benchmark"]: drawn}})
            if len(population) != TERMINAL_BENCH["tasks"]:
                # The listing is what the draw read; the count the benchmark's record names is kept beside it, so a
                # gap between the two is named rather than left to two places that disagree (issue #841).
                sample["population_read_as"] = (
                    f"the dataset listing named {len(population)} tasks, while the benchmark's record names "
                    f"{TERMINAL_BENCH['tasks']}; the draw read the listing")
        if resume:
            # The job read is the newest one in the dir, the same one the reader below takes, so the job resumed is
            # the job recorded (issue #905).
            job = harbor_job_dir(out_dir)
            if job == out_dir or not (job / "config.json").is_file():
                raise RuntimeError(f"{out_dir} holds no Harbor job to resume (no stamped job dir with a config.json); "
                                   "run without --resume to start one (issue #905)")
            resume_job = job
            # The limits a resumed job runs under are its first call's, already in its config, so a reason that does
            # not go with them is refused before the remaining trials run (PR #913 review round 4, issue #912).
            problem = timeout_problem(harbor_timeouts(_read_json(job / "config.json")), timeout_reason)
            if problem:
                raise RuntimeError(problem)
            # The job's config is what harbor runs. A call that named --harness-args changed fields of it the call's own
            # flags do not name (counts, agent kwargs, task filters), so the config is read against the call only when
            # it named none; the call is then held to the first call's own conditions and flags, recorded below
            # (PR #906 review round 8).
            mismatches = harbor_resume_mismatches(
                _read_json(job / "config.json"), model_endpoint=model_endpoint, model_name=model_name, agent=agent,
                environment=environment, n_attempts=n_attempts, n_concurrent=n_concurrent, agent_kwargs=agent_kwargs,
                drawn=(sample or {}).get("drawn", {}).get(TERMINAL_BENCH["benchmark"]) if shares else None,
                api_format=(api_format or HARBOR_API_FORMAT))
            if extra_args and shares:
                # A share refuses harness flags that pick tasks, so the tasks the job holds are still the draw's and are
                # read against this call's draw: a listing that changed since would resume the old subset and then
                # be refused for it (PR #906 review round 9).
                mismatches = [line for line in mismatches if line.startswith("tasks drawn:")]
            elif extra_args:
                mismatches = []
            if mismatches:
                raise RuntimeError(f"the job in {job} ran under other conditions than this call names, so resuming it "
                                   "would put the trials of two conditions in one result: " + "; ".join(mismatches)
                                   + " (issue #905)")
            # The server the trials were answered by is not in the job's config: a server restarted with other weights
            # or flags under the same name and endpoint would answer the rest of the job, so it is compared with the
            # one each earlier call of the job named (review round 1).
            before = harbor_sessions(out_dir, job.name)
            asked_conditions = harbor_call_conditions(model_endpoint, model_name, agent, environment, n_attempts,
                                                      n_concurrent, agent_kwargs, eval_profile=eval_profile)
            other_conditions = [named for named in before["conditions"] if named != asked_conditions]
            if other_conditions:
                all_keys = sorted(set(asked_conditions) | set(other_conditions[0]))
                differ = [key for key in all_keys if other_conditions[0].get(key) != asked_conditions.get(key)]
                raise RuntimeError(f"the job in {job} was started with other conditions than this call names ("
                                   + "; ".join(f"{key}: the job {other_conditions[0].get(key)!r}, this call "
                                               f"{asked_conditions.get(key)!r}" for key in differ)
                                   + "), so resuming it would put the trials of two conditions in one result "
                                   "(issue #905)")
            if not before["sessions"] or before["server_not_recorded_for"] or server is None:
                # A call that named no server (one made before resumes were recorded, or with none handed) cannot be
                # shown to have used the same one, so the resume is not taken as a match (review round 2).
                raise RuntimeError(f"the server that answered the job in {job} is not known for every call that ran "
                                   f"it ({before['server_not_recorded_for'] or 'no call of this job was recorded'}"
                                   f"{'; this call names none' if server is None else ''}), so resuming it could put "
                                   "the answers of two servers in one result; start a new job instead (issue #905)")
            # `harbor jobs resume` takes none of `harbor run`'s flags: the job's config holds what the first call
            # named, and the job still runs under them. The call names the same ones, so the record names the flags
            # the trials ran under; they are not handed to harbor again (PR #906 review round 6).
            other_args = [named for named in before["harness_args"] if named != list(extra_args or [])]
            if other_args:
                raise RuntimeError(f"the job in {job} was started with --harness-args {other_args[0]!r}, and this "
                                   f"call names {list(extra_args or [])!r}; a resumed job runs under the flags its "
                                   "config holds, so name the same ones (issue #905)")
            asked_share = {"fractions": dict(sorted(shares.items())), "seed": seed} if shares else None
            other_share = [named for named in before["shares"] if named != asked_share]
            if other_share:
                raise RuntimeError(f"the job in {job} was started with the share {other_share[0]!r}, and this call "
                                   f"names {asked_share!r}; name the same --sample-fraction and --seed (issue #905)")
            other = [named for named in before["servers"] if server_identity(named) != server_identity(server)]
            if other:
                raise RuntimeError(f"the job in {job} was answered by the server {other[0]!r}, and this call names "
                                   f"{server!r}; resuming it would put the answers of two servers in one result "
                                   "(issue #905)")
            # The harbor that runs the rest of the job is compared with the one each earlier call ran under: a harbor
            # changed between them would put the trials of two versions in one result, and the record would name the
            # last one only. A call that recorded none cannot be shown to match (issue #987).
            harbor_version = command_version("harbor")
            if before["harness_version_not_recorded_for"]:
                raise RuntimeError(f"the harbor that ran the job in {job} is not known for every call that ran it "
                                   f"({before['harness_version_not_recorded_for']}), so resuming it could put the "
                                   "trials of two versions in one result; start a new job instead (issue #987)")
            # A version that was not read is not one two calls can be shown to share (review round 1).
            unread = [named.get("version") for named in [*before["harness_versions"], harbor_version]
                      if named.get("version") in (None, "unknown", "not-installed")]
            if unread:
                raise RuntimeError(f"the version of the harbor that ran the job in {job}, or of the one this call "
                                   f"launches, was not read ({harbor_version.get('read_from')}), so the calls are not "
                                   "shown to run under one harbor; start a new job instead (issue #987)")
            other_version = [named for named in before["harness_versions"]
                             if named.get("version") != harbor_version.get("version")]
            if other_version:
                raise RuntimeError(f"the job in {job} was run by harbor {other_version[0].get('version')!r}, and this "
                                   f"call launches {harbor_version.get('version')!r}; resuming it would put the trials "
                                   "of two versions in one result, so resume it under the same harbor or start a "
                                   "new job (issue #987)")
            retry_errors = list(resume_retry_errors or HARBOR_RESUME_RETRY_ERRORS)
            cmd = ["harbor", "jobs", "resume", "-p", str(job)]
            for error in retry_errors:
                cmd += ["-f", error]
    else:
        raise ValueError(f"Unknown agentic runner: {runner} (expected 'bfcl', 'tau2', 'evalscope' or 'harbor')")
    if runner == "evalscope":
        # The flags that decide which model answered are this run's own. A harness argument that names one again would
        # be read after them and send the items elsewhere, while the record names the served model (PR review round 1
        # of issue #667).
        named_again = sorted({arg.split("=", 1)[0] for arg in (extra_args or [])
                              if arg.split("=", 1)[0] in EVALSCOPE_MODEL_FLAGS})
        if named_again:
            raise RuntimeError(f"--harness-args names {', '.join(named_again)}, which the run sets itself from the "
                               "endpoint and --server-model; name the model there instead (issue #667)")
        repeat_flags = flags_named(extra_args, EVALSCOPE_REPEAT_FLAGS)
        if repeat_flags:
            raise RuntimeError(
                f"--harness-args names {', '.join(repeat_flags)}, which bypasses ablator's repeat orchestration and "
                "tracking; pass --repeats <N> to ablator agentic instead (issue #920)"
            )
        if repeats is not None:
            layout_flags = flags_named(extra_args, ("--work-dir", "--no-timestamp"))
            if layout_flags:
                raise RuntimeError(
                    f"--harness-args names {', '.join(layout_flags)}, which conflicts with --repeats layout "
                    "isolation; pass --no-timestamp on ablator agentic instead (issue #920)"
                )
    if shares:
        # The flags that decide which items a share reads are the run's own: one named again would be read after
        # them and run another subset, or all of the benchmark, while the record names the share (issue #831).
        flags = SAMPLE_FLAGS[runner]
        named_again = sorted({arg.split("=", 1)[0] for arg in (extra_args or [])
                              if arg.split("=", 1)[0] in flags})
        if named_again:
            raise RuntimeError(f"--harness-args names {', '.join(named_again)}, which decides the items the share "
                               "reads and is set by --sample-fraction and --seed (issue #831)")
    owned_cmd_len = len(cmd)
    if not resume:
        cmd += extra_args or []

    import time
    from ..served import API_KEY_ENV

    judge_secrets = extract_secret_values_from_judge(judge)
    endpoint_secrets = extract_url_credentials(model_endpoint)
    agent_kwarg_secrets = _extract_agent_kwargs_secrets(agent_kwargs)
    server_key_secrets = [
        val.strip()
        for val in (
            os.environ.get(API_KEY_ENV),
            (provider_env or {}).get(API_KEY_ENV),
        )
        if isinstance(val, str) and val.strip()
    ]
    extra_secrets = list(dict.fromkeys([
        *judge_secrets,
        *endpoint_secrets,
        *agent_kwarg_secrets,
        *server_key_secrets,
    ]))
    persisted_judge = sanitize_judge_record(judge, extra_secrets=extra_secrets)
    persisted_agent_kwargs = sanitize_judge_record(
        agent_kwargs,
        extra_secrets=extra_secrets,
        preserve_non_secret_query=True,
    )

    if provider is not None:
        from ..api_provider import (
            classify_api_failures,
            evalscope_uses_judge,
            extract_response_model_id,
        )

        if provider == "anthropic" and runner == "evalscope" and evalscope_uses_judge(judge, extra_args):
            raise RuntimeError(
                "evalscope reads OPENAI_API_KEY for both the evaluated OpenAI-compatible endpoint and its LLM judge, "
                "so running --provider anthropic with an evalscope judge cannot isolate ANTHROPIC_API_KEY from judge "
                "credentials; run judge-free evalscope benchmarks or a harness that separates model and judge "
                "credentials (issue #914)"
            )
        launch_env = dict(provider_env) if provider_env is not None else None
        api_key_read_as = api_key_read_as_override
        _assert_no_provider_secrets_in_live_command(
            cmd,
            environ=launch_env,
            owned_prefix_len=owned_cmd_len,
            model_endpoint=model_endpoint,
            judge=judge,
            agent_kwargs=agent_kwargs,
            extra_secrets=extra_secrets,
            raw_guard_inputs={
                "model_endpoint": model_endpoint,
                "judge": judge,
                "agent_kwargs": agent_kwargs,
                "extra_args": list(extra_args or ()),
            },
        )
        if resume and extra_args:
            assert_no_secrets_in_record(list(extra_args), environ=launch_env, extra_secrets=extra_secrets)
    elif runner == "harbor":
        launch_env, api_key_read_as = harbor_environment()
    elif runner in ("bfcl", "tau2"):
        launch_env, api_key_read_as = _openai_harness_environment(model_endpoint)
        ambient_openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
        if len(ambient_openai_key) >= 8 and ambient_openai_key != (launch_env.get("OPENAI_API_KEY") or "").strip():
            extra_secrets = list(dict.fromkeys([*extra_secrets, ambient_openai_key]))
    else:
        launch_env, api_key_read_as = None, None

    # Each call that runs a Harbor job is written down before harbor starts and again when it ends, however it ends:
    # an interrupted call writes no record, and its time is still part of the job's (issue #905).
    session = None
    if runner == "harbor":
        session = (harbor_session_start(out_dir, kind="resume", job_name=job.name, retry_errors=retry_errors,
                                        server=server, share=asked_share, harness_args=extra_args,
                                        conditions=asked_conditions, harness_version=harbor_version,
                                        retried_trials=harbor_trials_to_retry(job, retry_errors),
                                        unfinished_trials=harbor_unfinished_trials(job))
                   if resume else harbor_session_start(
                       out_dir, kind="run", server=server, harness_args=extra_args,
                       harness_version=command_version("harbor"),
                       conditions=harbor_call_conditions(model_endpoint, model_name, agent, environment, n_attempts,
                                                         n_concurrent, agent_kwargs, eval_profile=eval_profile),
                       share={"fractions": dict(sorted(shares.items())), "seed": seed} if shares else None))
    started = time.monotonic()
    proc = None
    repeat_procs: list[subprocess.CompletedProcess] = []
    per_repeat_elapsed: list[float] = []
    resolved_repeat_dirs: list[Path] = []
    repeat_answered_types: list[str] = []
    repeat_staging_dir: Path | None = None
    repeat_promoted_dir: Path | None = None
    repeat_resolution: dict[str, Any] | None = None
    repeat_labels: list[str] = []
    repeat_applied_layout = False
    staging_rel_dirs: list[str] = []
    prev_nots_meta_bytes: bytes | None = None
    nots_meta_modified = False
    old_nots_dirs_to_cleanup: list[Path] = []

    def _collect_old_repeat_dirs(meta_bytes: bytes) -> list[Path]:
        dirs_found: list[Path] = []
        try:
            old_meta = json.loads(meta_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return dirs_found
        if not isinstance(old_meta, dict) or not isinstance(old_meta.get("repeat_dirs"), list):
            return dirs_found
        out_resolved = out_dir.resolve()
        seen_top: set[Path] = set()
        for rel_entry in old_meta["repeat_dirs"]:
            if not isinstance(rel_entry, str) or not rel_entry:
                continue
            parts = Path(rel_entry).parts
            if not parts:
                continue
            top_name = parts[0]
            if not (top_name.startswith("repeat_") or top_name.startswith("repeats_")):
                continue
            candidate = (out_dir / top_name).resolve()
            if candidate.is_relative_to(out_resolved) and candidate != out_resolved and candidate not in seen_top:
                seen_top.add(candidate)
                dirs_found.append(candidate)
        return dirs_found
    launch = run_letting_harbor_stop if runner == "harbor" and run is _SUBPROCESS_RUN else run
    from ..manifest import write_json

    try:
        if runner == "evalscope" and repeats is not None:
            repeat_applied_layout = bool(no_timestamp)
            stamped_before = sorted(p.name for p in out_dir.iterdir() if p.is_dir() and STAMP_RE.match(p.name))
            # Stage all repeats inside a non-timestamped directory under `out_dir` so a failed or interrupted
            # invocation never displaces an earlier successful run or leaves a timestamped container without a
            # repeat manifest (issue #920).
            repeat_staging_dir = Path(tempfile.mkdtemp(prefix=".evalscope-repeats-", dir=out_dir))
            if repeat_applied_layout:
                other_runs = stamped_before
                chosen_from = (
                    f"the `--no-timestamp` flag with repeats={repeats}: the invocation wrote repeat dirs into the "
                    "work dir itself (issue #920)"
                )
            else:
                other_runs = stamped_before + ([out_dir.name] if stamped_before else [])
                chosen_from = (
                    f"the timestamped repeat container dir created for this invocation (repeats={repeats}, "
                    "issue #920)"
                )
            work_dir_idx = cmd.index("--work-dir") + 1
            width = max(2, len(str(repeats)))
            for rep_idx in range(1, repeats + 1):
                repeat_label = f"repeat_{rep_idx:0{width}d}"
                repeat_labels.append(repeat_label)
                repeat_work_dir = repeat_staging_dir / repeat_label
                repeat_work_dir.mkdir(parents=True, exist_ok=True)
                repeat_cmd = list(cmd)
                repeat_cmd[work_dir_idx] = str(repeat_work_dir)
                if provider is not None:
                    _assert_no_provider_secrets_in_live_command(
                        repeat_cmd,
                        environ=launch_env,
                        owned_prefix_len=owned_cmd_len,
                        model_endpoint=model_endpoint,
                        judge=judge,
                        agent_kwargs=agent_kwargs,
                        extra_secrets=extra_secrets,
                    )
                rep_started = time.monotonic()
                removed_malformed: list[Path] = []
                try:
                    rep_proc = launch(
                        repeat_cmd, capture_output=True, text=True, check=False,
                        **({"env": launch_env} if launch_env else {}),
                    )
                except FileNotFoundError:
                    raise RuntimeError(
                        f"Runner '{runner}' is not installed. Agentic harnesses run as external "
                        "processes by design (docs/steps/04-eval.md); install BFCL v3, tau2-bench, "
                        "evalscope or Harbor into the environment first."
                    )
                finally:
                    removed_malformed = _scrub_retained_harness_configs(
                        repeat_work_dir,
                        runner=runner,
                        environ=launch_env,
                        extra_secrets=extra_secrets,
                    )
                per_repeat_elapsed.append(time.monotonic() - rep_started)
                if rep_proc.returncode != 0:
                    safe_stderr = sanitize_secret_text(
                        (getattr(rep_proc, "stderr", "") or "")[-4000:],
                        environ=launch_env,
                        extra_secrets=extra_secrets,
                    )
                    if provider is not None:
                        api_fail = classify_api_failures(
                            stderr=getattr(rep_proc, "stderr", "") or "",
                            stdout=getattr(rep_proc, "stdout", "") or "",
                            returncode=rep_proc.returncode,
                        )
                        if api_fail["detected"]:
                            raise RuntimeError(
                                f"{runner} repeat {rep_idx}/{repeats} failed with API provider errors "
                                f"({', '.join(api_fail['categories'])}, exit {rep_proc.returncode}):\n{safe_stderr}"
                            )
                        raise RuntimeError(f"{runner} repeat {rep_idx}/{repeats} failed (exit {rep_proc.returncode}):\n{safe_stderr}")
                    raise RuntimeError(
                        f"{runner} repeat {rep_idx}/{repeats} failed (exit {rep_proc.returncode}):\n{safe_stderr}"
                    )
                if removed_malformed:
                    raise RuntimeError(
                        _format_malformed_retained_config_error(
                            runner,
                            removed_malformed,
                            repeat_work_dir,
                            repeat_context=f"repeat {rep_idx}/{repeats}",
                        )
                    )
                rep_run_dir = resolve_run_dir(repeat_work_dir, repeat_applied_layout)["run_dir"]
                rep_eval_type = evalscope_eval_type(rep_run_dir)
                if rep_eval_type is not None and rep_eval_type != EVALSCOPE_EVAL_TYPE:
                    raise RuntimeError(
                        f"evalscope repeat {rep_idx}/{repeats} answered through "
                        f"{rep_eval_type or 'a backend its config does not name'}, not the server at {safe_model_endpoint} "
                        f"({EVALSCOPE_EVAL_TYPE}), so the run measured no model and nothing is recorded "
                        "(issues #667, #920)"
                    )
                if rep_eval_type is not None:
                    repeat_answered_types.append(rep_eval_type)
                resolved_repeat_dirs.append(rep_run_dir)
                repeat_procs.append(rep_proc)
            proc = repeat_procs[-1]
            repeat_resolution = {"run_dir": repeat_staging_dir, "chosen_from": chosen_from, "other_runs": other_runs}
        else:
            launched_harness = False
            removed_malformed: list[Path] = []
            scrub_only_dirs: list[Path] | None = None
            scrub_pre_existing_files: dict[Path, _RetainedFileSignature] | None = None
            if runner == "harbor" and resume and resume_job is not None:
                scrub_only_dirs = [resume_job]
            elif runner in ("harbor", "evalscope"):
                scrub_pre_existing_files = _snapshot_retained_harness_configs(
                    out_dir,
                    runner=runner,
                )
            try:
                if runner == "harbor" and resume and resume_job is not None:
                    _restore_harbor_resume_endpoint_credentials(
                        out_dir,
                        resume_job,
                        model_endpoint=model_endpoint,
                        agent_kwargs=agent_kwargs,
                        environ=launch_env,
                        extra_secrets=extra_secrets,
                    )
                launched_harness = True
                try:
                    proc = launch(
                        cmd,
                        capture_output=True,
                        text=True,
                        check=False,
                        **({"env": launch_env} if launch_env else {}),
                    )
                except FileNotFoundError:
                    if session:
                        harbor_session_drop(out_dir, session)
                        session = None
                    raise RuntimeError(
                        f"Runner '{runner}' is not installed. Agentic harnesses run as external "
                        "processes by design (docs/steps/04-eval.md); install BFCL v3, tau2-bench, "
                        "evalscope or Harbor into the environment first."
                    )
            finally:
                try:
                    if session:
                        if not launched_harness:
                            harbor_session_drop(out_dir, session)
                        else:
                            harbor_session_end(
                                out_dir,
                                session,
                                time.monotonic() - started,
                                proc.returncode if proc is not None else "interrupted",
                            )
                finally:
                    if runner in ("harbor", "evalscope"):
                        removed_malformed = _scrub_retained_harness_configs(
                            out_dir,
                            runner=runner,
                            environ=launch_env,
                            extra_secrets=extra_secrets,
                            only_dirs=scrub_only_dirs,
                            pre_existing_files=scrub_pre_existing_files,
                        )
            if proc.returncode != 0:
                safe_stderr = sanitize_secret_text(
                    (getattr(proc, "stderr", "") or "")[-4000:],
                    environ=launch_env,
                    extra_secrets=extra_secrets,
                )
                if provider is not None:
                    api_fail = classify_api_failures(
                        stderr=getattr(proc, "stderr", "") or "",
                        stdout=getattr(proc, "stdout", "") or "",
                        returncode=proc.returncode,
                    )
                    if api_fail["detected"]:
                        raise RuntimeError(
                            f"{runner} failed with API provider errors ({', '.join(api_fail['categories'])}, "
                            f"exit {proc.returncode}):\n{safe_stderr}"
                        )
                    raise RuntimeError(f"{runner} failed (exit {proc.returncode}):\n{safe_stderr}")
                raise RuntimeError(f"{runner} failed (exit {proc.returncode}):\n{safe_stderr}")
            if removed_malformed:
                raise RuntimeError(
                    _format_malformed_retained_config_error(runner, removed_malformed, out_dir)
                )

        elapsed = time.monotonic() - started
        sessions = harbor_sessions(out_dir, harbor_job_dir(out_dir).name) if runner == "harbor" else None
        if sessions and sessions["resumed"]:
            # A resumed job took the time of every call that ran it, so the time read is their sum, as one call through
            # would read it; this call's own time is kept beside it (issue #905).
            elapsed_read = sessions["elapsed_seconds_total"]
        else:
            elapsed_read = elapsed
        result: dict[str, Any] = {"runner": runner, "model_endpoint": safe_model_endpoint, "tasks": tasks or [],
                                  # A job whose earlier call did not record its time took an unknown time; this call's
                                  # own is named apart rather than as the job's (review round 1).
                                  "elapsed_seconds": round(elapsed_read, 1) if elapsed_read is not None else None}
        if runner in ("bfcl", "tau2"):
            result["model_id"] = effective_model
            result["api_key_read_as"] = api_key_read_as
        if sessions is not None:
            result["elapsed_seconds_this_call"] = round(elapsed, 1)
            result["resumed"] = bool(resume)
            result["sessions"] = sessions
        if sample is not None:
            # The full benchmark's time scaled from the share: an estimate, since the items drawn are not the average
            # item, and named as one (issue #831).
            # The share actually read: Harbor draws a whole number of tasks, at least one, so the share it ran can be
            # above the one named; evalscope keeps the share it was handed.
            drawn, population = sample.get("drawn") or {}, sample.get("population") or {}
            read = {name: (len(drawn[name]) / population[name] if population.get(name) and name in drawn else share)
                    for name, share in sample["fractions"].items()}
            sample["fractions_read"] = read
            if elapsed_read is None:
                # A call that ran the job ended without writing its time, so the job's time is not known (issue #905).
                sample.update({"full_seconds_estimate": None,
                               "full_seconds_estimate_read_as": "not estimated: a call that ran this job did not record "
                                                                "how long it ran (issue #905)"})
            else:
                sample.update(full_time_estimate(elapsed_read, read, drawn, population, runner=runner,
                                                 n_attempts=n_attempts, n_concurrent=n_concurrent,
                                                 eval_batch_size=eval_batch_size,
                                                 extra_args=extra_args,
                                                 repeats=repeats))
            result["sample"] = sample
        if runner in ("evalscope", "harbor"):
            benchmarks = list(tasks) or ([TERMINAL_BENCH["benchmark"]] if runner == "harbor" else [AA_LCR["benchmark"]])
            # For Harbor the budget is what the agent's own kwargs name, since the harness has no generation config of
            # its own to hand the model (issue #91).
            budget = ((agent_kwargs or {}).get("max_tokens") if runner == "harbor"
                      else evalscope_generation_config(gen_kwargs).get("max_tokens"))
            # The version is read from the command the run launched, with its absolute path, so a harness installed
            # in an environment of its own is not recorded as not installed (issue #617).
            launched = command_version(runner)
            result.update({
                "harness": runner,
                "harness_version": launched["version"],
                "harness_command": launched["command"],
                "harness_version_read_from": launched["read_from"],
                "model_id": model_name,
                # What the harness was handed for the model and how it was told to read it (issue #840, #914).
                "model_handed": ({"model": model_name, "api_format": (api_format or HARBOR_API_FORMAT),
                                  "provider_mapping": "skipped"}
                                 if runner == "harbor" and model_name else None),
                "judge": persisted_judge,
                "judge_version": judge_version(persisted_judge),
                "sandbox": sandbox,
                "dataset_args": dataset_args,
                "seed": seed,
                "generation_budget": budget,
                "eval_batch_size": eval_batch_size,
                "max_context": max_context,
            })
            # The run dir is decided from what this invocation asked the harness for, not from what the tree happens to
            # hold. A stamped dir beside the dir the run wrote into is another run's output, and reading it here
            # attributes an earlier run's numbers to this one (issue #119).
            # The flag shapes evalscope's layout only: Harbor names its job dir by the job name, and BFCL and tau2 write
            # wherever they were pointed, so a flag that could not shape this run's dir is recorded as not having
            # shaped it (issue #119).
            applied = bool(no_timestamp) and runner == "evalscope"
            if runner == "evalscope" and repeats is not None and repeat_staging_dir is not None and repeat_resolution is not None:
                for benchmark in benchmarks:
                    if benchmark == MMMU_PRO["benchmark"]:
                        fmts = [_read_format_single(rep_dir, benchmark) for rep_dir in resolved_repeat_dirs]
                        if len({f for f in fmts if f is not None}) > 1:
                            raise RuntimeError(
                                f"evalscope repeats read {benchmark} in different formats: {fmts} (issues #559, #920)"
                            )
                staging_rel_dirs = [p.relative_to(repeat_staging_dir).as_posix() for p in resolved_repeat_dirs]
                write_json(
                    repeat_staging_dir / EVALSCOPE_REPEATS_FILE,
                    {
                        "schema_version": 1,
                        "repeats": repeats,
                        "completed_repeats": len(resolved_repeat_dirs),
                        "no_timestamp": bool(no_timestamp),
                        "benchmarks": list(benchmarks),
                        "repeat_dirs": list(staging_rel_dirs),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                resolution = repeat_resolution
            else:
                if applied and (out_dir / EVALSCOPE_REPEATS_FILE).is_file():
                    # A fresh single run overwrote the work dir under --no-timestamp, so a previous repeat manifest
                    # in that dir is stale and must not be read as this run's; retain its bytes until the new single
                    # run passes all validations so a failed single run can restore it (issue #920).
                    meta_path = out_dir / EVALSCOPE_REPEATS_FILE
                    prev_nots_meta_bytes = meta_path.read_bytes()
                    old_nots_dirs_to_cleanup = _collect_old_repeat_dirs(prev_nots_meta_bytes)
                    meta_path.unlink()
                    nots_meta_modified = True
                resolution = resolve_run_dir(out_dir, applied)
                if runner == "harbor" and harbor_jobs(out_dir):
                    # A side dir a Harbor job was started in before the runners had dirs of their own can also hold another
                    # harness's timestamped dir, which is not this job (issue #972, review round 2).
                    job = harbor_job_dir(out_dir)
                    resolution = {"run_dir": job, "chosen_from": "the newest Harbor job dir in the tree",
                                  "other_runs": [p.name for p in sorted(Path(out_dir).iterdir())
                                                 if p.is_dir() and STAMP_RE.match(p.name) and p != job] + [Path(out_dir).name]}
            read_from = resolution["run_dir"]
            result.update({
                # The flag the run named, the layout it could shape, and the dir the reader took for the run. The three
                # are recorded together so a later reader can tell a run that wrote into the work dir from a run whose
                # numbers came from an older timestamped dir in the same tree (issue #119).
                "no_timestamp": bool(no_timestamp),
                "layout_flag_applied": applied,
                "run_dir": str(read_from),
                "run_dir_resolved_from": resolution["chosen_from"],
                "runs_in_the_dir_not_read": resolution["other_runs"],
            })
            if runner == "evalscope":
                result["repeats"] = repeats
                if repeats is not None:
                    result["completed_repeats"] = len(resolved_repeat_dirs)
                    result["repeat_dirs"] = [str(p) for p in resolved_repeat_dirs]
                    result["repeat_elapsed_seconds"] = [round(t, 1) for t in per_repeat_elapsed]
                    result["answered_through"] = repeat_answered_types[0] if repeat_answered_types else None
                else:
                    # The backend the harness says it answered through. A run its config names another backend for (its mock
                    # answers every item with a fixed string) measured no model, so nothing is recorded (issue #667).
                    # The command names the backend, so a snapshot that names none is read as the command's; one that names
                    # another backend is the mismatch this check is for.
                    answered_through = evalscope_eval_type(read_from)
                    if answered_through is not None and answered_through != EVALSCOPE_EVAL_TYPE:
                        raise RuntimeError(
                            f"evalscope answered through {answered_through or 'a backend its config does not name'}, not "
                            f"the server at {safe_model_endpoint} ({EVALSCOPE_EVAL_TYPE}), so the run measured no model and "
                            "nothing is recorded (issue #667)")
                    result["answered_through"] = answered_through
                if effective_ct_kwargs is not None:
                    result["chat_template_kwargs"] = dict(effective_ct_kwargs)
                if effective_effort is not None:
                    result["reasoning_effort"] = dict(effective_effort)
            if no_timestamp and not applied:
                result["reason"] = ("the flag was named but cannot shape this runner's layout, so the run dir came from "
                                    "the tree (issue #119)")
            if runner == "harbor":
                settings = harbor_settings(read_from, benchmarks[0])
                result.update({"agent": agent, "environment": environment, "n_attempts": n_attempts,
                               "n_concurrent": n_concurrent, "agent_kwargs": persisted_agent_kwargs,
                               # The settings as the harness wrote them in its own job config, so a noise record
                               # compares the run the harness read under and not the flags ablator passed (issue #91).
                               "settings": settings,
                               "job_name": harbor_config(read_from).get("job_name"),
                               # Whether the harness's client was handed the environment's key or a placeholder (#904).
                               "api_key_read_as": api_key_read_as,
                               "agent_version": settings["agent_version"],
                               "dataset_ref": settings["dataset_ref"]})
            # Every benchmark the run submitted is recorded, not only the first one it was handed: a run that asked for
            # two benchmarks cannot keep one of their results and lose the other (issue #90, issue #92).
            result["benchmarks"] = {benchmark: benchmark_record(benchmark) for benchmark in benchmarks}
            for benchmark in benchmarks:
                # The format the harness's own snapshot names, or the one the run handed it when it wrote none.
                fmt = read_format(read_from, benchmark, no_timestamp) or dataset_format(benchmark, dataset_args)
                if fmt:
                    result["benchmarks"][benchmark]["dataset_format"] = fmt
            scores: dict[str, Any] = {}
            items: dict[str, Any] = {}
            checks: dict[str, Any] = {}
            metrics: dict[str, Any] = {}
            repeat_summary: dict[str, Any] = {}
            tool_calls_summary: dict[str, Any] = {}
            for benchmark in benchmarks:
                report = harbor_report(read_from, benchmark) if benchmark in AGENT_BENCHMARKS else \
                    evalscope_report(read_from, benchmark, no_timestamp)
                if report:
                    # The score is kept as the report wrote it, so the reporting rule reads the same number the harness
                    # printed and not a copy ablator made (issue #92).
                    scores[benchmark] = report
                    metrics[benchmark] = report_metrics(report)
                    if runner == "evalscope" and repeats is not None:
                        repeat_summary[benchmark] = {
                            "repeats": report["repeats"],
                            "completed_repeats": report["completed_repeats"],
                            "repeat_scores": list(report["repeat_scores"]),
                            "mean": report["mean"],
                            "std": report["std"],
                            "std_ddof": report["std_ddof"],
                            "std_read_as": report["std_read_as"],
                            "metric": (report.get("primary_metric_identity") or {}).get("name"),
                        }
                entries = item_entries(read_from, benchmark, no_timestamp=no_timestamp)
                # The record names the items even when nothing landed: a run that wrote no rows measured nothing, and
                # saying so is what keeps it from reading as a rate.
                # The log the record names is the one the dir being read holds, so the path printed here is the path
                # the numbers came from and not another run's (issue #119).
                log = item_log(read_from, benchmark, no_timestamp)
                items[benchmark] = {"named": len(entries),
                                    "usable": sum(1 for entry in entries.values() if entry.get("usable")),
                                    "unusable": unusable_names(entries),
                                    "rows_named_by": str(log) if log else None}
                if runner == "evalscope" and repeats is not None:
                    items[benchmark]["repeats"] = repeats
                    items[benchmark]["repeat_rows_named_by"] = [
                        str(rows[0]) if rows else None
                        for rows in (_judge_rows_single(rep_dir, benchmark) for rep_dir in resolved_repeat_dirs)
                    ]
                    items[benchmark]["per_item"] = {
                        key: {
                            "correct_count": entry.get("correct_repeats", 0),
                            "usable_repeats": entry.get("usable_repeats", 0),
                            "unusable_repeats": entry.get("unusable_repeats", 0),
                            "total_repeats": repeats,
                            "accuracy": entry.get("correct"),
                        }
                        for key, entry in sorted(entries.items())
                    }
                if benchmark == AA_LCR["benchmark"]:
                    items[benchmark]["judged_by"] = sorted({name for entry in entries.values()
                                                            for name in entry.get("judge_models") or []})
                    checks[benchmark] = context_check(entries, max_context, budget)
                elif benchmark == SCICODE["benchmark"]:
                    if runner == "evalscope" and repeats is not None:
                        steps = {}
                        for rep_idx, rep_dir in enumerate(resolved_repeat_dirs, start=1):
                            rep_label = _repeat_label(rep_dir, rep_idx, repeats)
                            rep_entries = _execution_items_single(rep_dir, benchmark)
                            rep_steps = {
                                f"{key}:{step}:{rep_label}": step_entry
                                for key, entry in rep_entries.items()
                                for step, step_entry in (entry.get("subproblems") or {}).items()
                            }
                            if rep_steps and not any(
                                s["status"] in EXECUTED_STATUSES for s in rep_steps.values()
                            ):
                                raise RuntimeError(
                                    f"the sandbox ran none of the {len(rep_steps)} subproblems {benchmark} named "
                                    f"in repeat {rep_idx}/{repeats}, so the run read no code the model wrote and "
                                    "nothing is recorded; check that the sandbox image was built (issues #668, #920)"
                                )
                            steps.update(rep_steps)
                    else:
                        steps = {f"{key}:{step}": step_entry for key, entry in entries.items()
                                 for step, step_entry in (entry.get("subproblems") or {}).items()}
                    # A subproblem the sandbox could not run is named apart from one whose tests failed, since the
                    # first is not an answer the model got wrong (issue #90, docs/evaluation.md 7-A-5).
                    checks[benchmark] = {"named": len(steps),
                                         "executed": sum(1 for step in steps.values()
                                                         if step["status"] in EXECUTED_STATUSES),
                                         "not_executed": {name: step["status"] for name, step in steps.items()
                                                          if step["status"] not in EXECUTED_STATUSES}}
                    # A run whose sandbox ran none of the subproblems it named read no code the model wrote, so its
                    # rate is not a reading of the model and nothing is recorded (issue #668).
                    if steps and not checks[benchmark]["executed"]:
                        raise RuntimeError(
                            f"the sandbox ran none of the {len(steps)} subproblems {benchmark} named, so the run read "
                            "no code the model wrote and nothing is recorded; check that the sandbox image was built "
                            "(issue #668)")
                elif benchmark in AGENT_BENCHMARKS:
                    # A trial the environment could not start is named apart from a trial whose tests answered no, since
                    # the first is not an answer the model got wrong (issue #91, docs/evaluation.md 7-A-5).
                    checks[benchmark] = trial_checks(read_from, benchmark)
                    items[benchmark]["read_trials_per_item"] = {key: len(trials) for key, trials in
                                                                readable_trials(read_from, benchmark).items()}
                    if isinstance(report, dict) and isinstance(report.get("tool_calls"), dict):
                        tool_calls_summary[benchmark] = report["tool_calls"]
                    drawn_tasks = ((sample or {}).get("drawn") or {}).get(benchmark)
                    problem = harbor_job_problem(read_from, benchmark, drawn_tasks, n_attempts)
                    if problem:
                        raise RuntimeError(problem)
            result["scores"] = scores
            result["items"] = items
            result["checks"] = checks
            result["metrics_named"] = metrics
            if tool_calls_summary:
                result["tool_calls"] = tool_calls_summary
            if runner == "evalscope" and repeats is not None:
                result["repeat_summary"] = repeat_summary
        if runner == "harbor":
            # The limits the job ran under are read from its own config, not only from the flags the call named: the job
            # is what the record describes, and a resumed job runs what its first call set. Checked before the record is
            # written, so a refused call leaves the record an earlier call wrote in place (PR #913 review rounds 1 and 2,
            # issue #912).
            problem = timeout_problem((result.get("settings") or {}).get("timeouts"), timeout_reason)
            if problem:
                raise RuntimeError(problem)
            result["timeout_reason"] = timeout_reason

        if provider is not None:
            trial_errs: list[str] = []
            n_total_trials = 0
            for chk in (result.get("checks") or {}).values():
                if isinstance(chk, dict):
                    n_total_trials += int(chk.get("named") or 0)
                    for err_val in (chk.get("errors") or chk.get("not_executed") or {}).values():
                        if isinstance(err_val, str):
                            trial_errs.append(err_val)
            n_scored = sum(
                int((row or {}).get("usable") or 0)
                for row in (result.get("items") or {}).values()
                if isinstance(row, dict)
            )
            combined_stderr = "\n".join(getattr(p, "stderr", "") or "" for p in repeat_procs) if repeat_procs else (getattr(proc, "stderr", "") or "")
            combined_stdout = "\n".join(getattr(p, "stdout", "") or "" for p in repeat_procs) if repeat_procs else (getattr(proc, "stdout", "") or "")
            api_fail = classify_api_failures(
                stderr=combined_stderr,
                stdout=combined_stdout,
                returncode=proc.returncode,
                trial_errors=trial_errs,
                n_total=n_total_trials or None,
                n_scored=n_scored if (result.get("items") and not result.get("scores")) else None,
            )
            result["provider"] = provider
            result["api_failures"] = api_fail
            if api_key_read_as is not None:
                result["api_key_read_as"] = api_key_read_as
            if effective_effort is not None and "reasoning_effort" not in result:
                result["reasoning_effort"] = dict(effective_effort)
            resp_models: set[str] = set()
            top_resp = extract_response_model_id(result)
            if top_resp is not None:
                resp_models.add(top_resp)
            for rep_block in (result.get("scores") or {}).values():
                if isinstance(rep_block, dict):
                    for sub_rep in rep_block.get("per_repeat_reports") or ():
                        sub_resp = extract_response_model_id(sub_rep)
                        if sub_resp is not None:
                            resp_models.add(sub_resp)
            if len(resp_models) > 1:
                raise RuntimeError(
                    f"provider returned different response models across repeats: {sorted(resp_models)} "
                    "(issues #914, #920)"
                )
            if len(resp_models) == 1:
                result["response_model"] = next(iter(resp_models))
            assert_no_secrets_in_record(result, environ=launch_env, extra_secrets=extra_secrets)
            if api_fail["all_failed"]:
                raise RuntimeError(api_fail["reason"] or "all agentic trials failed due to API errors (issue #914)")
        elif isinstance(server, dict):
            srv_engine = server.get("engine") if isinstance(server.get("engine"), dict) else {}
            srv_args = server.get("args")
            from ..vllm_determinism import inspect_vllm_cli_args, is_likely_vllm_server_args

            if srv_engine.get("engine") == "vllm" or (not srv_engine and is_likely_vllm_server_args(srv_args)):
                result["vllm_determinism"] = inspect_vllm_cli_args(srv_args)
        if eval_profile is not None:
            result["eval_profile"] = copy.deepcopy(eval_profile)
        assert_no_secrets_in_record(result, environ=launch_env, extra_secrets=extra_secrets)

        # Promote staged repeat outputs ONLY after every repeat and every validation check has passed, so a failed
        # or interrupted run never displaces or corrupts existing evidence (issue #920).
        if runner == "evalscope" and repeats is not None and repeat_staging_dir is not None:
            staging_root = repeat_staging_dir
            staging_resolved = staging_root.resolve()

            def _remap_staged(path_str: str | None, dest_root: Path) -> str | None:
                if not isinstance(path_str, str) or not path_str:
                    return path_str
                p = Path(path_str)
                for base_root in (staging_root, staging_resolved):
                    try:
                        rel = p.relative_to(base_root)
                        return str(dest_root / rel)
                    except ValueError:
                        continue
                return path_str

            if repeat_applied_layout:
                # Promote into a unique non-timestamped batch dir inside `out_dir` without touching the prior run's
                # repeat directories until BOTH `evalscope_repeats.json` and `agentic_evalscope.json` are safely
                # written, so any interruption or write failure rolls back cleanly without losing existing evidence
                # (issue #920).
                old_meta_path = out_dir / EVALSCOPE_REPEATS_FILE
                if old_meta_path.is_file():
                    prev_nots_meta_bytes = old_meta_path.read_bytes()
                    old_nots_dirs_to_cleanup = _collect_old_repeat_dirs(prev_nots_meta_bytes)
                batch_name = f"repeats_{os.urandom(6).hex()}"
                while (out_dir / batch_name).exists():
                    batch_name = f"repeats_{os.urandom(6).hex()}"
                final_batch_dir = out_dir / batch_name
                (staging_root / EVALSCOPE_REPEATS_FILE).unlink(missing_ok=True)
                staging_root.rename(final_batch_dir)
                repeat_staging_dir = None
                repeat_promoted_dir = final_batch_dir
                write_json(
                    out_dir / EVALSCOPE_REPEATS_FILE,
                    {
                        "schema_version": 1,
                        "repeats": repeats,
                        "completed_repeats": len(resolved_repeat_dirs),
                        "no_timestamp": True,
                        "benchmarks": list(benchmarks),
                        "repeat_dirs": [f"{batch_name}/{rel}" for rel in staging_rel_dirs],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                nots_meta_modified = True
                result["run_dir"] = str(out_dir)
                remap_dest = final_batch_dir
            else:
                final_container = out_dir / _new_repeat_stamp(out_dir)
                staging_root.rename(final_container)
                repeat_staging_dir = None
                repeat_promoted_dir = final_container
                result["run_dir"] = str(final_container)
                remap_dest = final_container

            result["repeat_dirs"] = [_remap_staged(p, remap_dest) for p in result.get("repeat_dirs") or []]
            for item_block in (result.get("items") or {}).values():
                if isinstance(item_block, dict):
                    item_block["rows_named_by"] = _remap_staged(item_block.get("rows_named_by"), remap_dest)
                    if isinstance(item_block.get("repeat_rows_named_by"), list):
                        item_block["repeat_rows_named_by"] = [
                            _remap_staged(p, remap_dest) for p in item_block["repeat_rows_named_by"]
                        ]

        # Staged and renamed, so a write that stops part way leaves no cut record (issue #991).
        write_json(out_dir / f"agentic_{runner}.json", result, ensure_ascii=False, indent=2)
        repeat_promoted_dir = None
        nots_meta_modified = False
        for old_dir in old_nots_dirs_to_cleanup:
            if old_dir.is_dir():
                shutil.rmtree(old_dir, ignore_errors=True)
    except BaseException:
        if nots_meta_modified:
            meta_path = out_dir / EVALSCOPE_REPEATS_FILE
            if prev_nots_meta_bytes is not None:
                tmp_restore = meta_path.with_name(f".{meta_path.name}.restore.{os.urandom(4).hex()}")
                try:
                    tmp_restore.write_bytes(prev_nots_meta_bytes)
                    tmp_restore.replace(meta_path)
                except OSError:
                    tmp_restore.unlink(missing_ok=True)
            else:
                meta_path.unlink(missing_ok=True)
        if repeat_staging_dir is not None and repeat_staging_dir.exists():
            shutil.rmtree(repeat_staging_dir, ignore_errors=True)
        if repeat_promoted_dir is not None and repeat_promoted_dir.exists():
            shutil.rmtree(repeat_promoted_dir, ignore_errors=True)
        raise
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
# rule for `ScoreStatus`, docs/evaluation.md 7-A-5, issue #92).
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


def _sits_in_the_dir_the_invocation_wrote(root: Path, path: Path, no_timestamp: bool) -> bool:
    """Whether a file is in the dir the run wrote into, and not in a stamped dir beside it (issue #119, PR #120
    review round 1).

    The flag names the work dir itself, so a timestamped dir under it is another run's output. An lm-eval arm keeps
    its record and its logs under a model subdir inside its own run dir, so the search still goes into subdirs and
    excludes only a top-level stamped dir: excluding the nesting would lose a run that wrote nothing stamped.
    """
    if not no_timestamp:
        return True
    parts = path.relative_to(root).parts
    return not (len(parts) > 1 and STAMP_RE.match(parts[0]))

def resolve_run_dir(arm_dir: Path, no_timestamp: bool) -> dict[str, Any]:
    """The dir the current invocation wrote, and the runs in the tree it did not read (issue #119).

    evalscope puts everything a run produced under `<work_dir>/<timestamp>/`. `--no-timestamp` writes into the work
    dir itself, so the run this invocation produced is the work dir, and a timestamped dir sitting beside it is an
    earlier run's output. Preferring the stamped dir reads that earlier run's scores, its item log and its settings
    as if this run had written them, so the run is decided from what the invocation asked the harness for and not
    from what the tree happens to hold.

    Without the flag the newest stamp decides, and the record has to say that the choice came from the tree: an
    unstamped layout is not placed in time, so a run that wrote into the work dir without naming the flag cannot be
    told apart from an older run's dir, and the dirs left unread are named instead of being read as this run's.
    """
    root = Path(arm_dir)
    if not root.is_dir():
        return {"run_dir": root, "chosen_from": "the path the caller named, which is not a dir", "other_runs": []}
    stamped = sorted(p for p in root.iterdir() if p.is_dir() and STAMP_RE.match(p.name))
    if no_timestamp:
        return {"run_dir": root,
                "chosen_from": "the `--no-timestamp` flag: the invocation wrote into the work dir itself",
                "other_runs": [p.name for p in stamped]}
    if stamped:
        newest = max(stamped, key=lambda p: (stamp_order(p.name), str(p)))
        return {"run_dir": newest, "chosen_from": "the newest timestamped dir in the tree",
                "other_runs": [p.name for p in stamped if p != newest] + [root.name]}
    return {"run_dir": root, "chosen_from": "the work dir, which held no timestamped run", "other_runs": []}


def evalscope_run_dir(arm_dir: Path, no_timestamp: bool = False) -> Path:
    """The run dir the harness wrote, resolved once so the report, its config snapshot and its per-item rows are
    one run (issue #68, PR #80 review round 15; issues #92 and #119).

    evalscope puts everything a run produced under `<work_dir>/<timestamp>/`. `--no-timestamp` writes into the work
    dir itself, so a run that names no stamp is read as the dir it wrote into. Taking the newest file in the tree
    can put one run's scores beside another run's rows, so the run is picked before any file is read.
    """
    return resolve_run_dir(arm_dir, no_timestamp)["run_dir"]


def _evalscope_snapshot_single(run: Path) -> dict:
    path = next((p for p in (run / "configs").glob("task_config.yaml") if p.is_file()), None)
    if path is None:
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def evalscope_snapshot(arm_dir: Path, benchmark: str = "aa_lcr", no_timestamp: bool = False) -> dict:
    """The config snapshot the run wrote (`configs/task_config.yaml` in its run dir).

    That is where evalscope names what it read under: the judge, the generation settings, the seed, the batch. The
    settings are read from the record the run wrote, not from the flags ablator passed, so a run whose flags were
    dropped by the harness cannot be read as having run under them (issue #92). For a repeated run, every repeat's
    snapshot is checked for agreement so conflicting repeat configs are never read as one condition (issue #920).
    """
    repeat_dirs = evalscope_repeat_dirs(arm_dir, no_timestamp)
    if repeat_dirs is not None:
        snaps = [_evalscope_snapshot_single(rep_dir) for rep_dir in repeat_dirs]
        if not snaps or not all(snaps):
            return {}
        first_settings = evalscope_settings(snaps[0], [benchmark])
        first_fmt = _read_format_single(repeat_dirs[0], benchmark)
        for rep_dir, snap in zip(repeat_dirs[1:], snaps[1:]):
            if evalscope_settings(snap, [benchmark]) != first_settings or _read_format_single(rep_dir, benchmark) != first_fmt:
                return {}
        return snaps[0]
    run = evalscope_run_dir(arm_dir, no_timestamp)
    return _evalscope_snapshot_single(run)


def _evalscope_report_single(run: Path, benchmark: str = "aa_lcr") -> dict:
    reports = [p for p in sorted((run / "reports").rglob(f"{benchmark}.json")) if p.is_file()]
    if not reports:
        return {}
    try:
        loaded = json.loads(reports[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def evalscope_report(arm_dir: Path, benchmark: str = "aa_lcr", no_timestamp: bool = False) -> dict:
    """The harness's own report for one run, read from the run dir that names it (issue #92).

    For a repeated evalscope run (`evalscope_repeats.json`), aggregates per-repeat reports into mean, sample SD
    (ddof=1), and `repeat_scores`, refusing missing or partial report sets (issue #920).
    """
    meta = evalscope_repeats_meta(arm_dir, no_timestamp)
    if meta is not None:
        repeat_dirs = meta["resolved_dirs"]
        reports = [_evalscope_report_single(rep_dir, benchmark) for rep_dir in repeat_dirs]
        present = [rep for rep in reports if rep]
        meta_benchmarks = meta.get("benchmarks")
        if not present and isinstance(meta_benchmarks, list) and meta_benchmarks and benchmark not in meta_benchmarks:
            return {}
        per_rep_entries = [
            (_execution_items_single(rep_dir, benchmark)
             if benchmark in EXECUTION_BENCHMARKS
             else _judge_items_single(rep_dir, benchmark))
            for rep_dir in repeat_dirs
        ]
        per_repeat_items_read = (
            [
                sorted(k for k, e in rep_map.items() if e.get("usable") and e.get("correct") is not None)
                for rep_map in per_rep_entries
            ]
            if any(per_rep_entries)
            else None
        )
        return _aggregate_evalscope_reports(
            benchmark, present, repeats=len(repeat_dirs), per_repeat_items_read=per_repeat_items_read,
        )
    run = evalscope_run_dir(arm_dir, no_timestamp)
    return _evalscope_report_single(run, benchmark)


def _judge_rows_single(run: Path, benchmark: str = "aa_lcr") -> list[Path]:
    return [p for p in sorted((run / "reviews").rglob(f"{benchmark}*.jsonl")) if p.is_file()]


def judge_rows(arm_dir: Path, benchmark: str = "aa_lcr", no_timestamp: bool = False) -> list[Path]:
    """The per-item rows the run wrote, in the layout it wrote them under
    (`reviews/<model>/<benchmark>_<subset>.jsonl`, issue #92)."""
    repeat_dirs = evalscope_repeat_dirs(arm_dir, no_timestamp)
    if repeat_dirs is not None:
        return [path for rep_dir in repeat_dirs for path in _judge_rows_single(rep_dir, benchmark)]
    run = evalscope_run_dir(arm_dir, no_timestamp)
    return _judge_rows_single(run, benchmark)


def subset_name(path: Path, benchmark: str) -> str:
    """The subset the row file was written under, as the harness named it (issue #302).

    The harness writes one file per subset, so the file name is the only place the subset is recorded. A file
    whose name carries no subset part is named as the whole benchmark.
    """
    stem = path.stem
    if stem.startswith(benchmark + "_"):
        return stem[len(benchmark) + 1:]
    return stem


def item_key(subset: str, item_id: str) -> str:
    """The pair that separates two items the harness named with the same id (issue #302).

    `sample_id` is the name two runs of the same dataset put on the same item, which is why it is the key. Two
    subset files of one run can put that name on different items, and keying on the name alone lets the later
    file overwrite the earlier item. The pair keeps them apart, and the record names both parts.
    """
    return f"{subset}{ITEM_PAIR_SEPARATOR}{item_id}"


ITEM_PAIR_SEPARATOR = "::"


def _judge_items_single(run: Path, benchmark: str = "aa_lcr", field: str | None = None,
                        record: dict | None = None) -> dict[str, dict]:
    field = field or HARNESS_FIELDS.get(benchmark, (None, None))[0]
    out: dict[str, dict] = {}
    # The subsets each id was read from, in the order the files were read. The list keeps both occurrences, so a
    # pair written twice shows the original write and the one that would have overwritten it (issue #302,
    # review round 1).
    ids_seen: dict[str, list[str]] = {}
    for path in _judge_rows_single(run, benchmark):
        subset = subset_name(path, benchmark)
        for line in read_lines(path):
            if not line.strip():
                continue
            row = json.loads(line)
            score = row.get("sample_score") or {}
            value = score.get("score") or {}
            status = str(value.get("status") or "unjudged")
            named_id = score.get("sample_id")
            named_id = str(named_id) if named_id is not None else str(row.get("index"))
            key = item_key(subset, named_id)
            # The pair is the key, so a second row from the same file for the same pair is the same item written
            # again, not a second item. `ids_seen` keeps both writes so the record can name the overwrite the old
            # key could not see (issue #302, review round 1).
            ids_seen.setdefault(named_id, []).append(subset)
            summary = value.get("judge_summary") or {}
            values = value.get("value") or {}
            # A value that a status outside the usable set carries is not a score the harness aggregates, so it
            # is not read as a verdict either (issue #92, docs/evaluation.md 7-A-5).
            usable = status in USABLE_JUDGE_STATUSES
            out[key] = {
                "item_id": named_id,
                "subset": subset,
                "key": key,
                "status": status,
                "metric_named": field in values,
                "correct": parse_item_score(values[field]) if usable and field in values else None,
                "judge_models": summary.get("judge_models") or [],
                "input_tokens": (score.get("sample_metadata") or {}).get("input_tokens"),
                # The answer the model wrote, kept so a repeat can show whether the generation moved or only the
                # judgement did (issue #68, PR #80 review round 5; issue #92).
                "generation": value.get("prediction"),
                "judged_by_the_run": bool(summary),
                "usable": usable,
                "scoring": "judge",
            }
    if record is not None:
        record["items_keyed_by"] = ("the subset the row file names, joined with the id the harness put on the "
                                    "item (issue #302)")
        record["subset_named_by"] = "the file name the harness wrote the subset under"
        # The subsets the id appeared in, in the order the files were read. Two files that put the same name on
        # different items are two items, and the record names both files rather than the one that overwrote.
        separated = {k: v for k, v in sorted(ids_seen.items()) if len(set(v)) > 1}
        repeated = {k: v for k, v in sorted(ids_seen.items()) if len(v) > 1 and len(set(v)) == 1}
        record["same_id_in_more_than_one_subset"] = separated
        record["same_pair_written_twice"] = repeated
        record["read_as"] = ("the pair separates the items the harness named with the same id, so a later file "
                             "does not overwrite an earlier item"
                             if separated else "no id appeared in more than one subset file")
    return out


def judge_items(arm_dir: Path, benchmark: str = "aa_lcr", field: str | None = None,
                no_timestamp: bool = False, record: dict | None = None) -> dict[str, dict]:
    """item id -> what the judge produced for that item, as the harness names it (issue #92, issue #302).

    The item is keyed by the pair the harness's file name and `sample_id` make, because that is the name two runs
    of the same dataset put on the same item, and the pair is what separates two subset files that put that name
    on different items; a row that names no id is keyed by the index the row itself carries. An item whose judge
    produced no usable verdict keeps its status and is not read as wrong, so it stays out of the paired sample
    (docs/evaluation.md 7-A-5, issue #8).

    For a repeated evalscope run (`evalscope_repeats.json`), aggregates each item across repeats into its accuracy
    fraction (`correct_count / usable_repeats`), excluding unusable draws from the denominator instead of counting
    them as wrong (docs/evaluation.md 7-A-5, issue #920).

    `record` names how the key was built and what the pair separated: ids that appear in more than one subset
    file, and an id the same file put on two rows. The second is not a different item, so it is named as a
    repeated write rather than as two items (issue #302).
    """
    repeat_dirs = evalscope_repeat_dirs(arm_dir, no_timestamp)
    if repeat_dirs is None:
        return _judge_items_single(evalscope_run_dir(arm_dir, no_timestamp), benchmark, field, record)
    per_repeat_maps: list[tuple[str, dict[str, dict]]] = []
    separated_all: dict[str, list[str]] = {}
    repeated_all: dict[str, list[str]] = {}
    total_repeats = len(repeat_dirs)
    for idx, rep_dir in enumerate(repeat_dirs, start=1):
        rep_rec: dict[str, Any] = {}
        rep_items = _judge_items_single(rep_dir, benchmark, field, rep_rec if record is not None else None)
        per_repeat_maps.append((_repeat_label(rep_dir, idx, total_repeats), rep_items))
        if record is not None:
            for k, v in (rep_rec.get("same_id_in_more_than_one_subset") or {}).items():
                separated_all.setdefault(k, [])
                for s in v:
                    if s not in separated_all[k]:
                        separated_all[k].append(s)
            for k, v in (rep_rec.get("same_pair_written_twice") or {}).items():
                repeated_all.setdefault(k, []).extend(v)
    if record is not None:
        record["items_keyed_by"] = ("the subset the row file names, joined with the id the harness put on the "
                                    "item (issue #302)")
        record["subset_named_by"] = "the file name the harness wrote the subset under"
        record["same_id_in_more_than_one_subset"] = dict(sorted(separated_all.items()))
        record["same_pair_written_twice"] = dict(sorted(repeated_all.items()))
        record["read_as"] = ("the pair separates the items the harness named with the same id, so a later file "
                             "does not overwrite an earlier item"
                             if separated_all else "no id appeared in more than one subset file")
    all_keys = list(dict.fromkeys(k for _, m in per_repeat_maps for k in m))
    out: dict[str, dict] = {}
    for key in all_keys:
        repeat_entries: list[dict[str, Any]] = []
        first_seen: dict[str, Any] | None = None
        judge_set: set[str] = set()
        input_tokens_vals: list[int] = []
        judged_any = False
        for rep_label, rep_map in per_repeat_maps:
            draw = rep_map.get(key)
            if draw is None:
                repeat_entries.append({
                    "repeat": rep_label,
                    "status": "missing_row",
                    "usable": False,
                    "correct": None,
                    "generation": None,
                })
                continue
            if first_seen is None:
                first_seen = draw
            for jm in draw.get("judge_models") or []:
                judge_set.add(jm)
            if draw.get("input_tokens") is not None:
                input_tokens_vals.append(draw["input_tokens"])
            if draw.get("judged_by_the_run"):
                judged_any = True
            repeat_entries.append({
                "repeat": rep_label,
                "status": draw["status"] if draw.get("usable") and draw.get("correct") is not None
                else (draw["status"] if not draw.get("usable") else "metric_not_named"),
                "usable": bool(draw.get("usable") and draw.get("correct") is not None),
                "correct": draw.get("correct"),
                "generation": draw.get("generation"),
            })
        assert first_seen is not None
        scored_draws = [d for d in repeat_entries if d["usable"] and d["correct"] is not None]
        usable_count = len(scored_draws)
        score_sum = sum(
            1.0 if d["correct"] is True else (0.0 if d["correct"] is False else float(d["correct"]))
            for d in scored_draws
        )
        all_binary = all(isinstance(d["correct"], bool) for d in scored_draws)
        correct_count: int | float = int(round(score_sum)) if all_binary else score_sum
        unusable_count = total_repeats - usable_count
        usable = usable_count > 0
        out[key] = {
            "item_id": first_seen["item_id"],
            "subset": first_seen["subset"],
            "key": key,
            "status": "success" if usable else repeat_entries[0]["status"],
            "metric_named": any(d["usable"] for d in repeat_entries),
            "correct": (score_sum / usable_count) if usable else None,
            "correct_repeats": correct_count,
            "usable_repeats": usable_count,
            "unusable_repeats": unusable_count,
            "total_repeats": total_repeats,
            "repeat_entries": repeat_entries,
            "judge_models": sorted(judge_set),
            "input_tokens": max(input_tokens_vals) if input_tokens_vals else None,
            "generation": first_seen.get("generation"),
            "judged_by_the_run": judged_any,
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

# Terminal-Bench 2.1 (issue #91). The facts are the record's provenance, read from the primary sources on
# 2026-12-01: the official repository (license, the task count, what 2.1 changed from 2.0) and the harness's own
# models (the fields a trial record carries, the rule that decides whether a trial's reward is valid).
TERMINAL_BENCH = {
    "harness": "harbor",
    "benchmark": "terminal_bench",
    "dataset": "terminal-bench/terminal-bench-2-1",
    "version": "2.1",
    "tasks": 90,
    "license": "apache-2.0",
    "source": "https://github.com/harbor-framework/terminal-bench-2-1",
    # 2.1 is the more verified iteration of 2.0: 26 tasks were modified to fix bugs, change timeouts or
    # resources, or improve robustness to reward hacking. The two versions are not one measurement read twice,
    # so the record names the version the run read (issue #91).
    "changed_from_2_0": 26,
    "trials_per_task": 5,
}

# IFBench (issue #559). The facts are the record's provenance, read from the primary sources on 2026-12-09: the
# dataset card (row count, license) and the official adapter (the benchmark name, the evaluation version it
# declares, the metric it names as primary). The dataset has one split, which the adapter reads as its test set.
IFBENCH = {
    "harness": "evalscope",
    "benchmark": "ifbench",
    "evaluation_version": "v1.5",
    "dataset": "allenai/IFBench_test",
    "split": "train",
    "license": "odc-by-1.0",
    "items": 300,
    "primary_metric": "prompt_level_strict",
    "source": "https://huggingface.co/datasets/allenai/IFBench_test",
    "revision": "ed7c12452594b7028b15807b86d3938150b663ae",
}

# GPQA Diamond through the official harness (issue #821), read from the adapter evalscope 1.15.1 ships
# (`evalscope/benchmarks/gpqa/gpqa_adapter.py`) and the dataset listing on 2026-12-13. The model writes its reasoning
# and then a letter, and the harness reads the letter: a generated answer scored on `acc`, not the log-likelihood of
# each choice lm-eval's `gpqa_diamond_zeroshot` reads, so the two are not one measurement and keep two names. The
# choices are shuffled by a hash of the question, so an item is read in the same order on every run.
GPQA_DIAMOND = {
    "harness": "evalscope",
    "benchmark": "gpqa_diamond",
    # The adapter declares none, so it carries the harness's default.
    "evaluation_version": "v1.0",
    # The harness reads ModelScope unless the run names another hub; the mirror there is the dataset it names. The
    # original on the Hugging Face Hub is gated (config `gpqa_diamond`, CC BY 4.0).
    "dataset": "AI-ModelScope/gpqa_diamond",
    "hf_dataset": "Idavidrein/gpqa",
    "split": "train",
    "license": "cc-by-4.0",
    "items": 198,
    "primary_metric": "acc",
    "scoring": "the letter the model wrote after its reasoning, 0-shot",
    "source": "https://huggingface.co/datasets/Idavidrein/gpqa",
    "paper": "arxiv:2311.12022",
}

# MMMU Pro (issue #559), read from the same kind of sources on 2026-12-09. Every question comes with images, so a
# model that takes no image input has nothing to answer. The three formats ask the same 1,730 questions in
# different shapes (4 or 10 options beside the images, or the question itself shown as an image), so a rate on one
# is not a rate on another and the record names the format the run read.
MMMU_PRO = {
    "harness": "evalscope",
    "benchmark": "mmmu_pro",
    "evaluation_version": "v1.1",
    # The harness reads ModelScope unless the run names another hub, and the dataset there is the mirror the
    # adapter names. The Hugging Face dataset is the one the facts below were read from (PR #561 review round 2).
    "dataset": "AI-ModelScope/MMMU_Pro",
    "hf_dataset": "MMMU/MMMU_Pro",
    "split": "test",
    "license": "apache-2.0",
    "items": 1730,
    "formats": ("standard (4 options)", "standard (10 options)", "vision"),
    # The format the adapter reads when the run names none.
    "harness_default_format": "standard (4 options)",
    "primary_metric": "acc",
    "input": "image",
    "source": "https://huggingface.co/datasets/MMMU/MMMU_Pro",
    "paper": "arxiv:2409.02813",
    "revision": "0d7426df4ccb3d8704a992fe6850abee7c262127",
}

# What a trial can be read as. The harness's own rule is that an exception whose policy has no valid reward does
# not carry a score, so a trial that errored is named and not read as a zero (docs/evaluation.md 7-A-5, issue #8,
# issue #91).
TRIAL_STATUSES = ("passed", "failed")
AGENT_BENCHMARKS = ("terminal_bench",)

# The level each task's paired sample is read on: the level the metric the record prints is read on. SciCode
# prints a problem-level rate, so its paired sample is the problems both arms could read, and its step level is
# reported as a second reading by `subproblem_pairs` (issue #90, issue #12). Terminal-Bench reads a task several
# times, so its paired sample is the task and the value is the share of the trials each side could read
# (issue #91).
PAIR_LEVEL = {"scicode": "problem", "terminal_bench": "task"}
# The field the record uses to name the items a run could not read, by scoring path: a verdict the judge could
# not produce, code the sandbox could not run, or a trial whose reward the harness does not read as valid
# (issues #90, #92 and #91).
UNUSABLE_FIELD = {"scicode": "execution_unusable", "terminal_bench": "trial_unusable"}
# What each benchmark is scored with. A run that submits a benchmark has to name that path, since the number the
# record prints is what it answered (issues #90, #91 and #92).
SCORING_PATH = {AA_LCR["benchmark"]: "judge", SCICODE["benchmark"]: "sandbox",
                "terminal_bench": "agent and environment"}
# The provenance read from the primary sources, keyed by the benchmark name the harness uses. A benchmark the
# record has no provenance for is named only as what the run asked for, so no other dataset's license or count is
# written under its name (issue #90, issue #92).
PROVENANCE = {AA_LCR["benchmark"]: AA_LCR, SCICODE["benchmark"]: SCICODE,
              "terminal_bench": TERMINAL_BENCH, IFBENCH["benchmark"]: IFBENCH, MMMU_PRO["benchmark"]: MMMU_PRO,
              GPQA_DIAMOND["benchmark"]: GPQA_DIAMOND}


def benchmark_record(benchmark: str) -> dict[str, Any]:
    """The provenance the record carries for one benchmark read through the official harness (issues #90, #92 and
    #91).

    What the run scored with is part of the record: a judge model for AA-LCR, a sandbox image for SciCode, the agent
    implementation and the environment for Terminal-Bench. The numbers here are the ones read from the primary
    sources, not counts the run produced, and a fact the sources name for one dataset is not written under another
    benchmark's name.
    """
    facts = PROVENANCE.get(benchmark)
    if not facts:
        return {"name": benchmark, "provenance_named": None}
    record = {"name": benchmark}
    for key in ("harness", "evaluation_version", "dataset", "version", "split", "license"):
        if key in facts:
            record[key] = facts[key]
    if benchmark == SCICODE["benchmark"]:
        record.update({"hf_dataset": facts["hf_dataset"], "problems_named": facts["problems"],
                       "subproblems_named": facts["subproblems"], "primary_metric": facts["primary_metric"],
                       "second_metric": facts["second_metric"], "sandbox_image_named": facts["sandbox_image"]})
    elif benchmark == TERMINAL_BENCH["benchmark"]:
        # The sources name no split for this dataset: the version is the dataset the repository holds, and the count
        # is the task directories in it (issue #91).
        record["tasks_named"] = facts["tasks"]
        record["changed_from_2_0_named"] = facts["changed_from_2_0"]
        record["trials_per_task_named"] = facts["trials_per_task"]
    else:
        record["items_named"] = facts["items"]
        if "primary_metric" in facts:
            record["primary_metric"] = facts["primary_metric"]
        if benchmark == MMMU_PRO["benchmark"]:
            record["hf_dataset"] = facts["hf_dataset"]
            record["formats_named"] = list(facts["formats"])
            record["input_named"] = facts["input"]
        if benchmark == GPQA_DIAMOND["benchmark"]:
            # The scoring is named, so the record is not read as lm-eval's log-likelihood reading (issue #821).
            record["hf_dataset"] = facts["hf_dataset"]
            record["scoring"] = facts["scoring"]
    return record


def takes_image_input(model: str | None) -> bool | None:
    """Whether the model the run names reads images, from its own config: `None` when the config cannot be read
    here (issue #559).

    A model whose config names a vision tower reads the images MMMU Pro asks about. A model whose config names
    nothing for images and that transformers registers as a text-only causal LM has nothing to read them with, so
    the run is refused instead of printing a rate on questions the model could not see. A config that is neither
    (an architecture the library does not register, or a vision tower named in a field this check does not list)
    is read as unknown and not refused on a guess (PR #561 review rounds 1 and 3).
    """
    if not model:
        return None
    path = Path(model) / "config.json"
    if not path.is_file():
        try:
            from huggingface_hub import try_to_load_from_cache
            cached = try_to_load_from_cache(str(model), "config.json")
        except Exception:  # noqa: BLE001 - a hub id this machine cannot resolve is read as unknown
            cached = None
        if not isinstance(cached, str):
            return None
        path = Path(cached)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    if any(config.get(key) for key in IMAGE_CONFIG_KEYS):
        return True
    return False if text_only_config(config) else None


def text_only_config(config: dict) -> bool:
    """Whether transformers itself registers this config as a text-only causal LM (PR #561 review round 3).

    A class name ending in `ForCausalLM` does not say the model reads no images (Phi-3 Vision is
    `Phi3VForCausalLM`), so the decision is read from the library's own tables: the model type has a causal-LM
    class, no image-text class, the config names only that class, and it loads no remote code. Anything else is
    not called text-only.
    """
    try:
        from transformers.models.auto.modeling_auto import (
            MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
            MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
        )
    except ImportError:
        return False
    model_type = config.get("model_type")
    causal = MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(model_type) if isinstance(model_type, str) else None
    architectures = config.get("architectures") or []
    return bool(causal and model_type not in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES and not config.get("auto_map")
                and architectures and all(name == causal for name in architectures))


# Fields a config names an image path under: a nested vision config, the tower a LLaVA-style config names, or
# the token the processor puts images under (PR #561 review round 1).
IMAGE_CONFIG_KEYS = ("vision_config", "vision_tower", "mm_vision_tower", "visual", "image_token_id",
                     "image_token_index")


def dataset_format(benchmark: str, dataset_args: dict[str, Any] | None) -> str | None:
    """The format a run read MMMU Pro in: the one it handed the harness, or the harness's own default (issue #559).

    The formats are not one measurement, so a run that named none is recorded as reading the adapter's default
    rather than as reading no format.
    """
    if benchmark != MMMU_PRO["benchmark"]:
        return None
    named = (((dataset_args or {}).get(benchmark) or {}).get("extra_params") or {}).get("dataset_format")
    return named or MMMU_PRO["harness_default_format"]


def _read_format_single(run: Path, benchmark: str) -> str | None:
    if benchmark != MMMU_PRO["benchmark"]:
        return None
    args = _evalscope_snapshot_single(run).get("dataset_args")
    named = (((args if isinstance(args, dict) else {}).get(benchmark) or {}).get("extra_params") or {}) \
        .get("dataset_format")
    return named if isinstance(named, str) and named else None


def read_format(arm_dir: Path, benchmark: str, no_timestamp: bool = False) -> str | None:
    """The MMMU Pro format a run's own snapshot names, or `None` when its snapshot names none (PR #561 review
    rounds 2 and 5).

    The format is read from what the harness wrote, not from the flags ablator passed, so two runs are compared
    on the format each of them actually read. A snapshot that names no format is not read as the harness's
    default: two such runs cannot be told to have read the same questions.
    """
    if benchmark != MMMU_PRO["benchmark"]:
        return None
    repeat_dirs = evalscope_repeat_dirs(arm_dir, no_timestamp)
    if repeat_dirs is not None:
        fmts = [_read_format_single(rep_dir, benchmark) for rep_dir in repeat_dirs]
        if not fmts or any(fmt is None for fmt in fmts) or len(set(fmts)) > 1:
            return None
        return fmts[0]
    args = evalscope_snapshot(arm_dir, benchmark, no_timestamp).get("dataset_args")
    named = (((args if isinstance(args, dict) else {}).get(benchmark) or {}).get("extra_params") or {}) \
        .get("dataset_format")
    return named if isinstance(named, str) and named else None

# What the harness can say about a subproblem: the code ran and its tests answered, or the code never ran.
# The adapter counts a run that errored as 0, so a rate the harness printed includes subproblems the sandbox
# could not execute. The record keeps those apart from a test that failed: an item the sandbox could not run is
# not read as the model answering wrong (issue #90, docs/evaluation.md 7-A-5, issue #8).
EXECUTION_BENCHMARKS = ("scicode",)
# Benchmarks the harness scores by a fixed rule on the answer the model wrote, with no judge: two reads of the same
# generations can differ only in that rule's run, so a repeat that read the same generations measured the scoring,
# not a judge (issue #821, PR #822 review round 1).
RULE_SCORED_BENCHMARKS = ("gpqa_diamond",)
# The benchmarks a run can read on a share (`--sample-fraction`): evalscope's and Harbor's, which name the share in
# the config they write (issue #838).
SHARE_BENCHMARKS = tuple(spec["benchmark"] for spec in (AA_LCR, SCICODE, IFBENCH, GPQA_DIAMOND, MMMU_PRO,
                                                        TERMINAL_BENCH))
EXECUTED_STATUSES = ("executed", "test_failed")


def execution_status(entry: dict) -> str:
    """What one subproblem's record can say about the code the model wrote (issue #90)."""
    result = entry.get("execution_result")
    if isinstance(result, dict):
        return "executed" if result.get("status") == "success" else "test_failed"
    if "error occurred during code execution" in str(entry.get("explanation") or ""):
        return "not_executed"
    return "unknown"


def _execution_items_single(run: Path, benchmark: str = "scicode") -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in _judge_rows_single(run, benchmark):
        for line in read_lines(path):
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


def execution_items(arm_dir: Path, benchmark: str = "scicode", no_timestamp: bool = False) -> dict[str, dict]:
    """item id -> what the sandbox said about the model's code, per subproblem, as the harness wrote it
    (issue #90).

    The item is the problem the harness names, and each subproblem keeps the step number the dataset put on it.
    A problem whose code could not be executed on one of its steps is not read as solved or unsolved: the step is
    named as unexecuted and stays out of the paired sample.
    """
    repeat_dirs = evalscope_repeat_dirs(arm_dir, no_timestamp)
    if repeat_dirs is None:
        return _execution_items_single(evalscope_run_dir(arm_dir, no_timestamp), benchmark)
    total_repeats = len(repeat_dirs)
    per_repeat_maps = [
        (_repeat_label(rep_dir, idx, total_repeats), _execution_items_single(rep_dir, benchmark))
        for idx, rep_dir in enumerate(repeat_dirs, start=1)
    ]
    all_keys = list(dict.fromkeys(k for _, m in per_repeat_maps for k in m))
    out: dict[str, dict] = {}
    for key in all_keys:
        repeat_entries: list[dict[str, Any]] = []
        first_seen: dict[str, Any] | None = None
        for rep_label, rep_map in per_repeat_maps:
            draw = rep_map.get(key)
            if draw is None:
                repeat_entries.append({
                    "repeat": rep_label,
                    "status": "missing_row",
                    "usable": False,
                    "correct": None,
                    "subproblems": {},
                    "generation": None,
                })
                continue
            if first_seen is None:
                first_seen = draw
            repeat_entries.append({
                "repeat": rep_label,
                "status": draw["status"],
                "usable": bool(draw.get("usable") and draw.get("correct") is not None),
                "correct": draw.get("correct"),
                "subproblems": draw.get("subproblems") or {},
                "generation": draw.get("generation"),
            })
        assert first_seen is not None
        scored_draws = [d for d in repeat_entries if d["usable"] and d["correct"] is not None]
        usable_count = len(scored_draws)
        score_sum = sum(
            1.0 if d["correct"] is True else (0.0 if d["correct"] is False else float(d["correct"]))
            for d in scored_draws
        )
        all_binary = all(isinstance(d["correct"], bool) for d in scored_draws)
        correct_count: int | float = int(round(score_sum)) if all_binary else score_sum
        usable = usable_count > 0
        out[key] = {
            "item_id": first_seen["item_id"],
            "problem_id": first_seen.get("problem_id"),
            "status": "executed" if usable else repeat_entries[0]["status"],
            "subproblems": first_seen.get("subproblems") or {},
            "correct": (score_sum / usable_count) if usable else None,
            "correct_repeats": correct_count,
            "usable_repeats": usable_count,
            "unusable_repeats": total_repeats - usable_count,
            "total_repeats": total_repeats,
            "repeat_entries": repeat_entries,
            "generation": first_seen.get("generation"),
            "usable": usable,
            "scoring": "execution",
        }
    return out


def subproblem_scores(arm_dir: Path, benchmark: str = "scicode", no_timestamp: bool = False) -> dict[str, bool | float]:
    """step name -> correctness for the subproblems whose code the sandbox ran (issue #90).

    A step that never reached its tests is not in the result, since nothing answered on it. The record cannot call
    the model wrong there, so the paired step reading is taken on the steps both arms executed.
    """
    entries = execution_items(arm_dir, benchmark, no_timestamp)
    if any("repeat_entries" in entry for entry in entries.values()):
        counts: dict[str, list[bool]] = {}
        for key, entry in entries.items():
            for rep in entry.get("repeat_entries") or []:
                for step, step_entry in (rep.get("subproblems") or {}).items():
                    if step_entry["status"] in EXECUTED_STATUSES:
                        counts.setdefault(f"{key}:{step}", []).append(bool(step_entry["correct"]))
        return {step_key: sum(vals) / len(vals) for step_key, vals in counts.items() if vals}
    return {f"{key}:{step}": step_entry["correct"] for key, entry in entries.items()
            for step, step_entry in (entry.get("subproblems") or {}).items()
            if step_entry["status"] in EXECUTED_STATUSES}


def subproblem_pairs(base_dir: Path, edited_dir: Path, benchmark: str = "scicode",
                     seed: int = 0, n_resamples: int = 2000, base_no_timestamp: bool = False,
                     edited_no_timestamp: bool = False) -> dict[str, Any]:
    """The step-level paired reading, on the steps both arms executed (issue #90, issue #12).

    SciCode's problem-level rate and its step-level rate have different denominators, so the record keeps the two
    readings apart instead of putting a step-level interval under a problem-level delta.

    Each side is resolved from the layout its own invocation named, so an arm written with the flag is not read
    through the work dir of an arm that was written under the stamped layout (issue #119, PR #120 review round 2).
    """
    before = subproblem_scores(base_dir, benchmark, base_no_timestamp)
    after = subproblem_scores(edited_dir, benchmark, edited_no_timestamp)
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


def item_entries(arm_dir: Path, task: str, field: str | None = None,
                 no_timestamp: bool = False, record: dict | None = None) -> dict[str, dict]:
    """The per-item entries the harness wrote for one task, in either scoring path (issues #90, #91 and #92).

    A benchmark scored by a judge is read as a verdict, a benchmark that runs the model's code is read as an
    execution, and a benchmark where the model works inside an environment is read as the trials the harness
    recorded. All three name the items they could not read instead of counting them as wrong.
    """
    if task in AGENT_BENCHMARKS:
        return trial_results(arm_dir, task)
    if task in EXECUTION_BENCHMARKS:
        return execution_items(arm_dir, task, no_timestamp)
    return judge_items(arm_dir, task, field, no_timestamp, record)


def harbor_job_dir(arm_dir: Path) -> Path:
    """The job dir the harness wrote, resolved once so its config, its result and its trials are one run
    (issue #68, PR #80 review round 15; issue #91).

    `harbor run` puts everything a job produced under `<jobs_dir>/<job_name>/`, where the job name is the
    timestamp the run named itself with. A run that names no stamp is read as the dir it wrote into. Taking the
    newest file in the tree can put one run's trials beside another run's settings.
    """
    root = Path(arm_dir)
    if not root.is_dir():
        return root
    jobs = harbor_jobs(root) or [p for p in root.iterdir() if p.is_dir() and STAMP_RE.match(p.name)]
    if jobs:
        return max(jobs, key=lambda p: (stamp_order(p.name), str(p)))
    return root


def harbor_jobs(root: Path) -> list[Path]:
    """The timestamped dirs under ``root`` that hold a Harbor job config: another harness's timestamped dir beside
    them is not one of its jobs (issue #972)."""
    if not Path(root).is_dir():
        return []
    return [p for p in Path(root).iterdir()
            if p.is_dir() and STAMP_RE.match(p.name) and (p / "config.json").is_file()]


def _read_json(path: Path) -> dict:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def harbor_config(arm_dir: Path) -> dict:
    """The job config the run wrote (`config.json` in its job dir).

    That is where the harness names what the job read under: the dataset, the agent implementation, the model and
    the endpoint, the environment type, the trials per task and the concurrency. The settings are read from the
    record the run wrote, not from the flags ablator passed (issue #91).
    """
    return _read_json(harbor_job_dir(arm_dir) / "config.json")


def harbor_result(arm_dir: Path, benchmark: str = "terminal_bench") -> dict:
    """The harness's own job result, read from the job dir that names it (issue #91)."""
    return _read_json(harbor_job_dir(arm_dir) / "result.json")


def harbor_trials(arm_dir: Path, benchmark: str = "terminal_bench") -> list[dict]:
    """Every trial record the job holds, one per trial (issue #751).

    harbor writes each trial's result to `<job>/<trial>/result.json` and leaves `trial_results` out of the job's own
    `result.json` (`_write_job_result(exclude_trial_results=True)`, in every version read from 0.20.0 to 0.28.0).
    The trial files are read first; a job result that does carry the list adds the trials no file names. A trial is
    read once, by its name.
    """
    return _harbor_trials_with_source(arm_dir, benchmark)[0]


def _harbor_trials_with_source(arm_dir: Path, benchmark: str = "terminal_bench") -> tuple[list[dict], bool]:
    """The trials, and whether any was read from a trial's own file rather than the job's result (issue #751)."""
    job = harbor_job_dir(arm_dir)
    found: dict[str, dict] = {}
    if job.is_dir():
        for child in sorted(job.iterdir()):
            path = child / "result.json"
            if child.is_dir() and path.is_file():
                record = _read_json(path)
                name = str(record.get("trial_name") or "")
                if name and record.get("task_name"):
                    found.setdefault(name, record)
    # The trials the job's own result names; any other trial was read from its own file (review round 3: the set is
    # built once, not once per trial).
    in_result: set[str] = set()
    for trial in harbor_result(arm_dir, benchmark).get("trial_results") or []:
        if isinstance(trial, dict):
            name = str(trial.get("trial_name") or "")
            if name:
                in_result.add(name)
                found.setdefault(name, trial)
    from_files = any(name not in in_result for name in found)

    return sorted(found.values(), key=lambda trial: (str(trial.get("started_at") or ""),
                                                      str(trial.get("trial_name") or ""))), from_files


def harbor_trial_count(arm_dir: Path, benchmark: str = "terminal_bench") -> int | None:
    """The number of trials the harness's own job result says the job ran, or None when it names none (issue
    #751)."""
    result = harbor_result(arm_dir, benchmark)
    count = result.get("n_total_trials")
    return count if isinstance(count, int) and not isinstance(count, bool) else None


def trial_status(trial: dict) -> str:
    """What a trial record can say about the work the agent did inside its environment (issue #91).

    `passed` and `failed` are answers the tests gave. A trial whose reward the harness does not read as valid is
    named as `not_read`: an environment that could not start, a build that failed or an API error did not answer
    on the model's work, so the record cannot call it wrong. A reward that is not a single 0 or 1 cannot be read
    as a pass or a fail either, since the harness's own metric stops being produced as soon as a trial names more
    than one reward or a value outside 0 and 1.
    """
    if not trial.get("reward_valid"):
        return "not_read"
    rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
    if not rewards:
        return "no_reward_named"
    if len(rewards) > 1 or any(value not in (0, 1) for value in rewards.values()):
        return "reward_not_binary"
    return "passed" if next(iter(rewards.values())) == 1 else "failed"


def trial_results(arm_dir: Path, benchmark: str = "terminal_bench") -> dict[str, dict]:
    """task name -> what the harness recorded for it, trial by trial (issue #91).

    The item the harness names is the task, and a task is read `n_attempts` times, so the value kept for an item
    is the share of the trials this run could read. A trial whose reward is not valid is named with its status
    and stays out of the paired sample (docs/evaluation.md 7-A-5, issue #8).
    """
    # The harness counts the trials it ran. A read that found fewer would take a share of the job for all of it, in
    # the record and in every comparison read on it later, so every reader stops here instead (issue #751, review
    # round 1).
    trials, from_files = _harbor_trials_with_source(arm_dir, benchmark)
    ran = harbor_trial_count(arm_dir, benchmark)
    # Trials read from their own files are a complete job only against the count the job's result names. A job
    # whose result is missing or unreadable cannot be shown complete, so it is not read either (review round 2).
    if from_files and ran is None:
        raise RuntimeError(f"{harbor_job_dir(arm_dir)} holds trial results but no job result naming how many "
                           "trials ran, so the job cannot be shown complete and is not read (issue #751)")
    if ran is not None and ran != len(trials):
        raise RuntimeError(f"harbor names {ran} trials for the job and {len(trials)} could be found in "
                           f"{harbor_job_dir(arm_dir)}, so the job is not read (issue #751)")
    out: dict[str, dict] = {}
    for trial in trials:
        task = str(trial.get("task_name") or "")
        if not task:
            continue
        entry = out.setdefault(task, {"item_id": task, "trials": [], "scoring": "trial"})
        entry["trials"].append({
            "trial_name": str(trial.get("trial_name") or ""),
            "status": trial_status(trial),
            "exception_type": (trial.get("exception_info") or {}).get("exception_type"),
            "agent": (trial.get("agent_info") or {}).get("name"),
            "agent_version": (trial.get("agent_info") or {}).get("version"),
            # The trajectory the run recorded for this trial, so a repeat can show whether the generations were
            # the same or only the verifying moved (issue #68, PR #80 review round 5; issue #91).
            "trajectory_sha": trajectory_sha(arm_dir, str(trial.get("trial_name") or "")),
            # Per-trial tool-call aggregation from trajectory.json (issue #954).
            "tool_calls": trajectory_tool_calls(arm_dir, str(trial.get("trial_name") or "")),
        })
    for entry in out.values():
        readable = [trial for trial in entry["trials"] if trial["status"] in TRIAL_STATUSES]
        entry["usable"] = bool(readable)
        entry["correct"] = (sum(1 for trial in readable if trial["status"] == "passed") / len(readable)
                            if readable else None)
    return out


_AGENT_STEP_SOURCES = frozenset({"agent", "assistant"})
_TOOL_CALL_STEP_BASIS = "agent_or_assistant_steps (1-indexed for steps_to_first_tool_call; None if no tool call)"


def _read_trajectory_steps(arm_dir: Path, trial_name: str) -> list[dict] | None:
    """Read the list of dict steps from a Harbor trial's ``agent/trajectory.json``, or None if absent/invalid."""
    path = harbor_job_dir(arm_dir) / trial_name / "agent" / "trajectory.json"
    if not path.is_file():
        return None
    raw = _read_json(path)
    steps_raw = raw.get("steps")
    if not isinstance(steps_raw, list) or any(not isinstance(step, dict) for step in steps_raw):
        return None
    return list(steps_raw)


def _step_tool_call_count(step: dict) -> int:
    """Number of tool invocations recorded on a single trajectory step."""
    tc = step.get("tool_calls")
    if isinstance(tc, (list, tuple)):
        return sum(1 for item in tc if item is not None)
    if isinstance(tc, dict) and tc:
        return 1
    return 0


def trajectory_tool_calls(arm_dir: Path, trial_name: str) -> dict[str, Any] | None:
    """Aggregate tool-calling metrics from a Harbor trial's ``agent/trajectory.json`` (issue #954).

    Step semantics:
    - When any step names ``source`` in ``{"agent", "assistant"}``, only those steps (plus any step carrying
      non-empty ``tool_calls``) form the agent-step denominator for ``tool_call_step_rate`` and the 1-indexed
      position for ``steps_to_first_tool_call``.
    - When no step names an agent/assistant source, steps without an explicit non-agent source (or with
      ``tool_calls``) are counted.
    - Returns ``None`` if ``trajectory.json`` is missing or unreadable.
    """
    steps = _read_trajectory_steps(arm_dir, trial_name)
    if steps is None:
        return None
    has_named_agent = any(str(s.get("source") or "").strip().lower() in _AGENT_STEP_SOURCES for s in steps)
    agent_steps_list: list[dict] = []
    for step in steps:
        src = str(step.get("source") or "").strip().lower()
        tc_n = _step_tool_call_count(step)
        if src in _AGENT_STEP_SOURCES or tc_n > 0 or (not src and not has_named_agent):
            agent_steps_list.append(step)
    counts = [_step_tool_call_count(step) for step in agent_steps_list]
    agent_steps = len(agent_steps_list)
    tool_call_count = sum(counts)
    tool_call_steps = sum(1 for c in counts if c > 0)
    first_idx = next((idx for idx, c in enumerate(counts) if c > 0), None)
    return {
        "total_steps": len(steps),
        "agent_steps": agent_steps,
        "tool_call_count": tool_call_count,
        "tool_call_steps": tool_call_steps,
        "tool_call_step_rate": (tool_call_steps / agent_steps) if agent_steps > 0 else None,
        "steps_to_first_tool_call": (first_idx + 1) if first_idx is not None else None,
        "had_tool_call": tool_call_count > 0,
    }


def trajectory_sha(arm_dir: Path, trial_name: str) -> str | None:
    """The trajectory a trial recorded, hashed so two reads can be shown to hold the same work (issue #91).

    The hash is taken over the steps the trajectory holds, not over the whole file: the harness writes a session id
    and per-step timestamps that move between runs even when the generations were the same, so a file hash would
    call two reads of the same work different. A trial that names no trajectory file cannot be shown to have
    reused the same generations, so this names nothing and the repeat is read as the agent running again.
    """
    steps = _read_trajectory_steps(arm_dir, trial_name)
    if not steps:
        return None
    content = [(step.get("step_id"), step.get("source"), step.get("message"), step.get("tool_calls"),
                step.get("observation")) for step in steps]
    return hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def eligible_k_values(max_k: int) -> list[int]:
    """The k values the harness's own metric is produced for (issue #91).

    The harness names `pass_at_k` only for these k, so a record that named another k would be a number ablator
    made up rather than the metric the harness prints.
    """
    values = set()
    k = 2
    while k <= max_k:
        values.add(k)
        k *= 2
    k = 5
    while k <= max_k:
        values.add(k)
        k += 5
    return sorted(values)


def pass_at_k_for_task(n: int, passed: int, k: int) -> float:
    """The harness's own reading of one task at k trials (issue #91)."""
    if n - passed < k:
        return 1.0
    product = 1.0
    for i in range(k):
        product *= (n - passed - i) / (n - i)
    return 1.0 - product


def readable_trials(arm_dir: Path, benchmark: str = "terminal_bench") -> dict[str, list[dict]]:
    """task name -> the trials this run could read, in the order the harness wrote them (issue #91)."""
    entries = trial_results(arm_dir, benchmark)
    return {key: [trial for trial in entry["trials"] if trial["status"] in TRIAL_STATUSES]
            for key, entry in entries.items()}


def harbor_metrics(arm_dir: Path, benchmark: str = "terminal_bench") -> dict[str, dict]:
    """The numbers the harness produced for one dataset, each with the count it was read on (issue #91).

    `mean_reward` is read on the tasks, one task one weight, because the paired sample the decision reads is the set
    of tasks both arms could read. A mean over the trials would put more weight on a task that holds more readable
    trials than on one that holds fewer, so an interval read over the tasks would not be an interval on that number
    (issue #12). The two are kept apart when they can disagree, and the harness's own stats block is kept as it
    wrote it so a reader can see which number came from where.

    `pass_at_k` is read over the tasks that hold at least k readable trials. A task with fewer is not read as a
    zero there; it is not in that reading at all. The k values are read through the largest number of readable
    trials any task holds, so one thin task does not suppress a reading the other tasks support. The harness names
    its own k values from the smallest task, so its `pass_at_k` can name fewer k than this reading does (issue #90,
    issue #12).
    """
    per_task = {key: trials for key, trials in readable_trials(arm_dir, benchmark).items() if trials}
    if not per_task:
        return {}
    trials = [trial for item in per_task.values() for trial in item]
    passed = {key: sum(1 for trial in item if trial["status"] == "passed") for key, item in per_task.items()}
    out: dict[str, dict] = {"mean_reward": {
        "score": round(sum(passed[key] / len(item) for key, item in per_task.items()) / len(per_task), 6),
        "num": len(per_task), "num_trials": len(trials)}}
    counts = {len(item) for item in per_task.values()}
    if len(counts) > 1:
        out["trial_weighted_mean"] = {"score": round(sum(1 for trial in trials if trial["status"] == "passed")
                                                     / len(trials), 6), "num": len(trials), "num_tasks": len(per_task)}
    for k in eligible_k_values(max(counts)):
        tasks = [key for key, item in per_task.items() if len(item) >= k]
        if not tasks:
            continue
        out[f"pass_at_{k}"] = {"score": round(sum(pass_at_k_for_task(len(per_task[key]), passed[key], k)
                                                  for key in tasks) / len(tasks), 6),
                               "num": len(tasks), "num_trials": sum(len(per_task[key]) for key in tasks)}
    return out


def harbor_stats(arm_dir: Path, benchmark: str = "terminal_bench") -> dict[str, Any]:
    """The stats block the harness wrote for one dataset, kept as it wrote them (issue #91).

    The harness counts only the trials whose reward it reads as valid, so its own `n_trials` is the count this
    record calls readable, and its `n_errors` is the count of trials it could not read. A record that has no stats
    block measured nothing, and naming the trials is what keeps it from reading as a rate.
    """
    stats = (harbor_result(arm_dir, benchmark).get("stats") or {})
    evals = stats.get("evals") or {}
    if not isinstance(evals, dict):
        return {}
    return {str(key): value for key, value in sorted(evals.items()) if isinstance(value, dict)}


def harbor_task_tool_calls(arm_dir: Path, benchmark: str = "terminal_bench") -> dict[str, dict[str, Any]]:
    """Aggregate readable-trial tool-call metrics per task (one task = one entry, matching ``harbor_metrics``;
    issue #954)."""
    out: dict[str, dict[str, Any]] = {}
    for task, trials in readable_trials(arm_dir, benchmark).items():
        if not trials:
            continue
        observed = [trial["tool_calls"] for trial in trials if isinstance(trial.get("tool_calls"), dict)]
        if not observed:
            continue
        n_obs = len(observed)
        counts = [int(tc["tool_call_count"]) for tc in observed]
        step_rates = [float(tc["tool_call_step_rate"]) for tc in observed if tc.get("tool_call_step_rate") is not None]
        first_steps = [
            float(tc["steps_to_first_tool_call"])
            for tc in observed
            if tc.get("steps_to_first_tool_call") is not None
        ]
        no_tc_count = sum(1 for tc in observed if not tc.get("had_tool_call"))
        out[task] = {
            "n_trials": n_obs,
            "n_readable_trials": len(trials),
            "tool_call_count": sum(counts) / n_obs,
            "total_tool_calls": sum(counts),
            "tool_call_step_rate": (sum(step_rates) / len(step_rates)) if step_rates else None,
            "steps_to_first_tool_call": (sum(first_steps) / len(first_steps)) if first_steps else None,
            "no_tool_call_count": no_tc_count,
            "no_tool_call_rate": no_tc_count / n_obs,
        }
    return out


def harbor_tool_call_summary(arm_dir: Path, benchmark: str = "terminal_bench") -> dict[str, Any] | None:
    """Dataset-level tool-call summary across readable tasks (one task one weight), or None if no trajectories were
    observed (issue #954)."""
    all_readable = {k: v for k, v in readable_trials(arm_dir, benchmark).items() if v}
    if not all_readable:
        return None
    per_task = harbor_task_tool_calls(arm_dir, benchmark)
    if not per_task:
        return None
    tasks_sorted = sorted(per_task)
    n_tasks = len(tasks_sorted)
    total_readable = sum(len(v) for v in all_readable.values())
    total_observed = sum(per_task[t]["n_trials"] for t in tasks_sorted)
    total_calls = sum(per_task[t]["total_tool_calls"] for t in tasks_sorted)
    total_no_tc = sum(per_task[t]["no_tool_call_count"] for t in tasks_sorted)
    step_rates = [per_task[t]["tool_call_step_rate"] for t in tasks_sorted if per_task[t]["tool_call_step_rate"] is not None]
    first_steps = [
        per_task[t]["steps_to_first_tool_call"]
        for t in tasks_sorted
        if per_task[t]["steps_to_first_tool_call"] is not None
    ]
    return {
        "n_tasks": n_tasks,
        "n_trials": total_observed,
        "n_trials_missing_trajectory": total_readable - total_observed,
        "tool_call_count_mean": round(sum(per_task[t]["tool_call_count"] for t in tasks_sorted) / n_tasks, 6),
        "tool_call_count_total": total_calls,
        "tool_call_step_rate_mean": round(sum(step_rates) / len(step_rates), 6) if step_rates else None,
        "tool_call_step_rate_n_tasks": len(step_rates),
        "steps_to_first_tool_call_mean": round(sum(first_steps) / len(first_steps), 6) if first_steps else None,
        "steps_to_first_tool_call_n_tasks": len(first_steps),
        "no_tool_call_rate": round(sum(per_task[t]["no_tool_call_rate"] for t in tasks_sorted) / n_tasks, 6),
        "no_tool_call_trial_count": total_no_tc,
        "no_tool_call_trial_rate": round(total_no_tc / total_observed, 6) if total_observed > 0 else None,
        "step_basis": _TOOL_CALL_STEP_BASIS,
        "per_task": {
            t: {
                "n_trials": per_task[t]["n_trials"],
                "tool_call_count": round(per_task[t]["tool_call_count"], 6),
                "tool_call_step_rate": (
                    round(per_task[t]["tool_call_step_rate"], 6)
                    if per_task[t]["tool_call_step_rate"] is not None
                    else None
                ),
                "steps_to_first_tool_call": (
                    round(per_task[t]["steps_to_first_tool_call"], 6)
                    if per_task[t]["steps_to_first_tool_call"] is not None
                    else None
                ),
                "no_tool_call_count": per_task[t]["no_tool_call_count"],
                "no_tool_call_rate": round(per_task[t]["no_tool_call_rate"], 6),
            }
            for t in tasks_sorted
        },
    }


def _paired_tool_call_metric(
    pairs: list[tuple[float, float]],
    *,
    seed: int,
    n_resamples: int,
    as_rate: bool = False,
) -> dict[str, Any]:
    """Paired mean, delta, and deterministic percentile bootstrap 95% CI on task-level pairs (issue #954)."""
    n = len(pairs)
    if n == 0:
        out: dict[str, Any] = {
            "before": None,
            "after": None,
            "delta": None,
            "ci_95": None,
            "n_pairs": 0,
            "method": None,
            "ci_read_as": "no paired tasks available for this metric",
        }
        if as_rate:
            out["delta_pp"] = None
            out["ci_95_pp"] = None
        return out
    before_mean = sum(b for b, _ in pairs) / n
    after_mean = sum(a for _, a in pairs) / n
    diffs = [a - b for b, a in pairs]
    delta = sum(diffs) / n
    deg = degenerate_pairs(diffs)
    ci = None if deg else bootstrap_ci(diffs, seed, n_resamples)
    out = {
        "before": round(before_mean, 6),
        "after": round(after_mean, 6),
        "delta": round(delta, 6),
        "ci_95": [round(ci[0], 6), round(ci[1], 6)] if ci else None,
        "n_pairs": n,
        "method": "bootstrap_ci" if ci else None,
    }
    if deg:
        out["ci_read_as"] = deg
    if as_rate:
        out["delta_pp"] = round(delta * 100.0, 4)
        out["ci_95_pp"] = [round(ci[0] * 100.0, 4), round(ci[1] * 100.0, 4)] if ci else None
    return out


def _per_task_tool_calls_from_report(report: Any) -> dict[str, dict[str, Any]]:
    """Extract persisted per-task tool-call metrics from a Harbor report dict, if present."""
    if not isinstance(report, dict):
        return {}
    tc = report.get("tool_calls")
    if not isinstance(tc, dict):
        return {}
    per_task = tc.get("per_task")
    if not isinstance(per_task, dict):
        return {}
    return {str(k): v for k, v in per_task.items() if isinstance(v, dict)}


def compare_agent_tool_calls(
    *,
    base_dir: Path | None = None,
    edited_dir: Path | None = None,
    before_report: dict[str, Any] | None = None,
    after_report: dict[str, Any] | None = None,
    benchmark: str = "terminal_bench",
    seed: int = 0,
    n_resamples: int = 2000,
) -> dict[str, Any] | None:
    """Compare base vs edited agent tool-calling metrics paired by task ID (issue #954).

    Reads task-level metrics from Harbor job directories when available, falling back to persisted
    ``report["tool_calls"]["per_task"]`` blocks so comparisons also work from saved JSON artifacts.
    Returns ``None`` when either side lacks tool-call data (preserving legacy artifact compatibility).
    """
    before_from_dir = False
    after_from_dir = False
    before_tasks: dict[str, dict[str, Any]] = {}
    after_tasks: dict[str, dict[str, Any]] = {}
    b_readable_tasks = 0
    a_readable_tasks = 0
    b_missing_traj = 0
    a_missing_traj = 0
    if base_dir is not None:
        before_tasks = harbor_task_tool_calls(base_dir, benchmark)
        if before_tasks:
            before_from_dir = True
            b_readable = {k: v for k, v in readable_trials(base_dir, benchmark).items() if v}
            b_readable_tasks = len(b_readable)
            b_missing_traj = max(0, sum(len(v) for v in b_readable.values())
                                 - sum(int(t.get("n_trials") or 0) for t in before_tasks.values()))
    if edited_dir is not None:
        after_tasks = harbor_task_tool_calls(edited_dir, benchmark)
        if after_tasks:
            after_from_dir = True
            a_readable = {k: v for k, v in readable_trials(edited_dir, benchmark).items() if v}
            a_readable_tasks = len(a_readable)
            a_missing_traj = max(0, sum(len(v) for v in a_readable.values())
                                 - sum(int(t.get("n_trials") or 0) for t in after_tasks.values()))
    if not before_from_dir:
        before_tasks = _per_task_tool_calls_from_report(before_report)
        if before_tasks:
            b_items = before_report.get("items_read") if isinstance(before_report, dict) else None
            b_readable_tasks = len(b_items) if isinstance(b_items, list) else len(before_tasks)
            b_tc = before_report.get("tool_calls") if isinstance(before_report, dict) else None
            b_missing_traj = int(b_tc.get("n_trials_missing_trajectory") or 0) if isinstance(b_tc, dict) else 0
    if not after_from_dir:
        after_tasks = _per_task_tool_calls_from_report(after_report)
        if after_tasks:
            a_items = after_report.get("items_read") if isinstance(after_report, dict) else None
            a_readable_tasks = len(a_items) if isinstance(a_items, list) else len(after_tasks)
            a_tc = after_report.get("tool_calls") if isinstance(after_report, dict) else None
            a_missing_traj = int(a_tc.get("n_trials_missing_trajectory") or 0) if isinstance(a_tc, dict) else 0
    if not before_tasks or not after_tasks:
        return None
    common = sorted(set(before_tasks) & set(after_tasks))

    def _collect_pairs(field: str) -> list[tuple[float, float]]:
        pairs: list[tuple[float, float]] = []
        for task in common:
            b_val = before_tasks[task].get(field)
            a_val = after_tasks[task].get(field)
            if (
                b_val is not None
                and a_val is not None
                and not isinstance(b_val, bool)
                and not isinstance(a_val, bool)
                and isinstance(b_val, (int, float))
                and isinstance(a_val, (int, float))
            ):
                pairs.append((float(b_val), float(a_val)))
        return pairs

    count_pairs = _collect_pairs("tool_call_count")
    rate_pairs = _collect_pairs("tool_call_step_rate")
    first_pairs = _collect_pairs("steps_to_first_tool_call")
    no_tc_pairs = _collect_pairs("no_tool_call_rate")

    first_cmp = _paired_tool_call_metric(first_pairs, seed=seed, n_resamples=n_resamples, as_rate=False)
    first_cmp["n_excluded_no_tool_call"] = len(common) - len(first_pairs)

    no_tc_cmp = _paired_tool_call_metric(no_tc_pairs, seed=seed, n_resamples=n_resamples, as_rate=True)
    no_tc_cmp["before_no_tool_call_trials"] = sum(int(before_tasks[t].get("no_tool_call_count") or 0) for t in common)
    no_tc_cmp["after_no_tool_call_trials"] = sum(int(after_tasks[t].get("no_tool_call_count") or 0) for t in common)
    no_tc_cmp["before_total_trials"] = sum(int(before_tasks[t].get("n_trials") or 0) for t in common)
    no_tc_cmp["after_total_trials"] = sum(int(after_tasks[t].get("n_trials") or 0) for t in common)

    return {
        "paired_by": HARNESS_ITEM_KEY.get(benchmark, "task_name"),
        "paired_level": PAIR_LEVEL.get(benchmark, "task"),
        "n_pairs": len(common),
        "n_tasks": {"before": len(before_tasks), "after": len(after_tasks)},
        "coverage": {
            "n_readable_tasks": {"before": b_readable_tasks, "after": a_readable_tasks},
            "n_observed_tasks": {"before": len(before_tasks), "after": len(after_tasks)},
            "n_paired_tasks": len(common),
            "n_trials_missing_trajectory": {"before": b_missing_traj, "after": a_missing_traj},
            "complete": (
                len(common) == b_readable_tasks == a_readable_tasks
                and b_missing_traj == 0
                and a_missing_traj == 0
            ),
        },
        "seed": seed,
        "n_resamples": n_resamples,
        "step_basis": _TOOL_CALL_STEP_BASIS,
        "tool_call_count": _paired_tool_call_metric(count_pairs, seed=seed, n_resamples=n_resamples, as_rate=False),
        "tool_call_step_rate": _paired_tool_call_metric(rate_pairs, seed=seed, n_resamples=n_resamples, as_rate=True),
        "steps_to_first_tool_call": first_cmp,
        "no_tool_call_rate": no_tc_cmp,
    }


def harbor_report(arm_dir: Path, benchmark: str = "terminal_bench") -> dict[str, Any]:
    """The harness's numbers for one dataset, in the shape the reporting rule reads (issue #91).

    The metric the record prints is the reading the paired sample is made on, so the pass-at-k readings stay
    beside it with their own counts instead of standing under a task-level delta.
    """
    metrics = harbor_metrics(arm_dir, benchmark)
    if not metrics:
        return {}
    report: dict[str, Any] = {"name": benchmark, "metrics": [{"name": name, "score": value["score"], "num": value["num"]}
                                                             for name, value in metrics.items()]}
    report["primary_metric_identity"] = {"name": "mean_reward"}
    # The tasks the mean was read on: a task with no readable trial is out of it, so two sides that could read other
    # tasks put means on other sets, and the card compares the sets before the means (issue #971).
    report["items_read"] = sorted(key for key, trials in readable_trials(arm_dir, benchmark).items() if trials)
    stats = harbor_stats(arm_dir, benchmark)
    if stats:
        report["harness_stats_named"] = stats
    tool_calls = harbor_tool_call_summary(arm_dir, benchmark)
    if tool_calls is not None:
        report["tool_calls"] = tool_calls
    return report


def harbor_settings(arm_dir: Path, benchmark: str = "terminal_bench") -> dict:
    """The settings the run names in its own job config, in the field names the noise record compares
    (issue #91).

    For an agent benchmark the agent implementation and the environment are part of the identity: the same task
    read by another agent, or run in another environment, is not one measurement read twice. The trials per task
    and the concurrency are part of it too, since the value kept for an item is the share over that many trials.
    A setting the config does not name is not called a setting the run read under; the harness has no seed to
    name, so a run that names none records none instead of pretending the generations were pinned.
    """
    config = harbor_config(arm_dir)
    agents = [agent for agent in (config.get("agents") or []) if isinstance(agent, dict)]
    agent = agents[0] if len(agents) == 1 else {}
    names = [str(a.get("name")) for a in agents if a.get("name")]
    environment = config.get("environment")
    environment = environment if isinstance(environment, dict) else {}
    datasets = [item for item in (config.get("datasets") or []) if isinstance(item, dict)]
    dataset = datasets[0] if len(datasets) == 1 else {}
    versions = sorted({str((trial.get("agent_info") or {}).get("version") or "")
                       for trial in harbor_trials(arm_dir, benchmark)} - {""})
    return {"model": agent.get("model_name"),
            "model_backend": agent.get("model_api_format"),
            "model_loading": None,
            "seed": config.get("seed"),
            # The harness has no generation config of its own, so the budget is what the agent's kwargs name. A run
            # that names none has no budget to record, and the record does not call the pipeline's default the
            # budget the trials ran under (issues #8 and #91).
            "generation_budget": (agent.get("kwargs") or {}).get("max_tokens")
            or (agent.get("kwargs") or {}).get("max_new_tokens"),
            # The concurrency is the field the harness names, kept under the name the noise record compares since
            # it is what assembled the trials the runs were built from (issue #91).
            "generation_batch_size": config.get("n_concurrent_trials"),
            "greedy": None,
            "judge": None,
            "sandbox": None,
            "decoding": None,
            "agent": names[0] if len(names) == 1 else (names or None),
            "agent_version": versions[0] if len(versions) == 1 else (versions or None),
            "environment": environment.get("type"),
            # harbor 0.28 writes the trial count as `n_samples`; earlier versions wrote `n_attempts` (issue #749).
            "n_attempts": config.get("n_samples", config.get("n_attempts")),
            "dataset": dataset.get("name"),
            "dataset_ref": dataset.get("ref"),
            # The time limits the job ran under, each phase's multiplier resolved as Harbor resolves it: a trial cut
            # off at another limit is not the same measurement (issue #912).
            "timeouts": harbor_timeouts(config),
            # The filters the job narrowed the tasks with: a run over a share of the benchmark is not one over all of
            # it, and two shares are one condition only when they ran the same tasks (issue #831).
            "sample": {key: (sorted(value) if isinstance(value, list) else value)
                       for key, value in (("tasks", dataset.get("task_names")),
                                          ("excluded", dataset.get("exclude_task_names")),
                                          ("n_tasks", dataset.get("n_tasks"))) if value} or None}


def harbor_job_problem(arm_dir: Path, benchmark: str, drawn: list[str] | None,
                       n_attempts: int | None) -> str | None:
    """Why a Harbor job cannot be read as the run it was asked to be, or None (issue #841).

    A job that ran no trial measured nothing. A job handed the tasks a share drew has to have run those tasks and no
    other, and each task the trials the run named: the rate is read over the tasks that ran, so a task left out
    would leave the record naming a subset the rate was not read on.
    """
    trials = {task: entry["trials"] for task, entry in trial_results(arm_dir, benchmark).items()}
    if not any(trials.values()):
        return (f"the {benchmark} job ran no trial, so the run measured nothing and nothing is recorded; check the "
                "job's own log (issue #841)")
    if drawn is not None:
        missing, extra = sorted(set(drawn) - set(trials)), sorted(set(trials) - set(drawn))
        if missing or extra:
            return (f"the {benchmark} job was handed {len(drawn)} drawn tasks and ran {len(trials)}: "
                    + "; ".join(part for part in (f"not run: {', '.join(missing)}" if missing else "",
                                                  f"not drawn: {', '.join(extra)}" if extra else "") if part)
                    + ", so the rate would not read the subset the record names and nothing is recorded "
                    "(issue #841)")
    # The count the run named, else the one the job's own config names it ran under (harbor writes its default
    # there when the call named none); a job that names neither still has to read every task alike (review round 1).
    config = harbor_config(arm_dir)
    asked = n_attempts if n_attempts is not None else config.get("n_samples", config.get("n_attempts"))
    counts = {task: len(held) for task, held in sorted(trials.items())}
    if asked is not None:
        short = {task: count for task, count in counts.items() if count != int(asked)}
        if short:
            return (f"the run was to read {asked} trials per task and the {benchmark} job holds {short}, so the "
                    "tasks were not read alike and nothing is recorded (issue #841)")
    elif len(set(counts.values())) > 1:
        return (f"the {benchmark} job names no trial count and holds {counts}, so the tasks were not read alike and "
                "nothing is recorded (issue #841)")
    return None


def trial_checks(arm_dir: Path, benchmark: str = "terminal_bench") -> dict[str, Any]:
    """What the run recorded for each task, and which trials it could not read (issue #91).

    A trial the environment could not start is named apart from a trial whose tests answered no, since the first
    is not an answer the model got wrong (docs/evaluation.md 7-A-5, issue #8).
    """
    entries = trial_results(arm_dir, benchmark)
    counts = {key: entry["trials"] for key, entry in entries.items()}
    trials = [trial for item in counts.values() for trial in item]
    return {"named_tasks": len(counts), "named_trials": len(trials),
            "readable": sum(1 for trial in trials if trial["status"] in TRIAL_STATUSES),
            "not_read": {f"{key}:{trial['trial_name']}": trial["status"]
                         for key, item in counts.items() for trial in item
                         if trial["status"] not in TRIAL_STATUSES},
            "exception_types": sorted({str(trial.get("exception_type")) for trial in trials
                                       if trial.get("exception_type")})}


def unusable_names(entries: dict[str, dict]) -> dict[str, str]:
    """The items a run could not read, keyed by the name the harness put on them (issues #90, #91 and #92).

    For a benchmark scored by execution the key is the step, since that is the item the tests answered on: a
    problem is only unreadable through a step that never ran. For a benchmark read trial by trial the key is the
    trial, since a task is only unreadable through the trials that hold it. For a repeated evalscope run, each
    unusable draw is named with its repeat label even when other repeats of the same item succeeded (issue #920).
    """
    out: dict[str, str] = {}
    for key, entry in entries.items():
        repeat_entries = entry.get("repeat_entries")
        if repeat_entries is not None:
            for rep in repeat_entries:
                rep_label = rep.get("repeat") or "repeat"
                rep_sub = rep.get("subproblems")
                if rep_sub:
                    for step, step_entry in rep_sub.items():
                        if step_entry["status"] not in EXECUTED_STATUSES:
                            out[f"{key}:{step}:{rep_label}"] = step_entry["status"]
                elif not rep.get("usable"):
                    out[f"{key}:{rep_label}"] = rep.get("status") or "nothing_recorded"
            continue
        sub = entry.get("subproblems")
        trials = entry.get("trials")
        if not sub and not trials:
            if not entry.get("usable"):
                out[key] = entry.get("status") or "nothing_recorded"
            continue
        for step, step_entry in (sub or {}).items():
            if step_entry["status"] not in EXECUTED_STATUSES:
                out[f"{key}:{step}"] = step_entry["status"]
        # A task can be read on some trials and not on others, so the trials that never started are named even when
        # the entry as a whole has a value to read (issue #91).
        for trial in (trials or []):
            if trial["status"] not in TRIAL_STATUSES:
                out[f"{key}:{trial['trial_name']}"] = trial["status"]
    return out


def item_log(arm_dir: Path, task: str, no_timestamp: bool = False) -> Path | None:
    """The per-item file the reader takes for one task (issue #68, PR #80 review round 15; issue #92).

    lm-eval writes `samples_<task>_<timestamp>.jsonl` next to its record, evalscope writes
    `reviews/<model>/<benchmark>_<subset>.jsonl` inside its run dir, and Harbor writes `result.json` in its job dir
    with one dir per trial holding the trajectory it recorded (issues #92, #90 and #91). The reader takes the one
    the layout names, so a script that reports a missing file names the file the reader actually looked for.
    """
    if task in AGENT_BENCHMARKS:
        path = harbor_job_dir(arm_dir) / "result.json"
        return path if path.is_file() else None
    rows = judge_rows(arm_dir, task, no_timestamp)
    if rows:
        return rows[0]
    # A group writes no log under its own name, only its subtasks' logs, so the group's is the first of those when
    # every subtask wrote one (issue #576).
    leaves = group_leaves(arm_dir, task, no_timestamp)
    if leaves:
        logs = [sample_log(arm_dir, leaf, no_timestamp) for leaf in leaves]
        return logs[0] if all(log is not None for log in logs) else None
    return sample_log(arm_dir, task, no_timestamp)


def read_path(entry: dict) -> tuple | str | None:
    """What the run produced for one item, so a repeat can show the two reads hit the same thing
    (issue #68, PR #80 review round 5; issues #92, #90 and #91).

    For a judged benchmark this is the answer the model wrote. For a benchmark that runs code it is the code the
    sandbox ran for each step, since the tests answer on the code and not on the text around it. For a benchmark
    read trial by trial it is the trajectory each trial recorded, since the tests answer on the work the agent did
    inside its environment. A step that names no code, or a trial that names no trajectory, does not show what ran,
    so the path is left unknown instead of matching another unknown.
    """
    if entry.get("repeat_entries") is not None:
        reps = entry["repeat_entries"]
        if not reps:
            return None
        if entry.get("scoring") == "execution":
            rep_codes = []
            for rep in reps:
                steps = list((rep.get("subproblems") or {}).items())
                if not steps or any(step_entry.get("code") is None for _, step_entry in steps):
                    return None
                rep_codes.append(tuple(sorted((step, step_entry["code"]) for step, step_entry in steps)))
            return tuple(sorted(rep_codes))
        gens = [rep.get("generation") for rep in reps]
        if any(g is None for g in gens):
            return None
        return tuple(sorted(str(g) for g in gens))
    if entry.get("scoring") == "execution":
        steps = list((entry.get("subproblems") or {}).items())
        if not steps or any(step_entry.get("code") is None for _, step_entry in steps):
            return None
        return tuple(sorted((step, step_entry["code"]) for step, step_entry in steps))
    if entry.get("scoring") == "trial":
        # The trial names the harness put on them are random per run, so two runs of the same work are matched on
        # the recorded content, not on the names (issue #91).
        shas = [trial.get("trajectory_sha") for trial in entry.get("trials") or []]
        if not shas or any(sha is None for sha in shas):
            return None
        return tuple(sorted(shas))
    return entry.get("generation")


def item_pairing(task: str, first_dir: Path, second_dir: Path, first_no_timestamp: bool = False,
                 second_no_timestamp: bool = False) -> dict[str, Any] | None:
    """What the two reads of one benchmark shared, and which side could have moved (issues #92, #90 and #91).

    A path that only judges can move the judgement, so the record has to show the generations behind the two reads
    were the same. A path that runs the model's code can move the code, the run of it, or both. A benchmark read
    trial by trial can move the work the agent did inside its environment, the tests that answered on it, or both,
    so the record shows the trajectories the two runs recorded. When the two reads produced different answers the
    repeat read the generation, and the record says which side moved instead of calling the difference the judging
    path's noise (issue #68, PR #80 review round 5). A dir the harness wrote no per-item rows for is not a scored
    read, so this names nothing and the caller pairs by the harness's item id alone.
    """
    # Each side is read through the dir its own run wrote into, so a flag that names one side does not move
    # the other (issue #119, PR #120 review round 1).
    left, right = item_entries(first_dir, task, None, first_no_timestamp), \
        item_entries(second_dir, task, None, second_no_timestamp)
    common = sorted(set(left) & set(right))
    if not common:
        return None
    same = sum(1 for key in common
               if read_path(left[key]) is not None and read_path(left[key]) == read_path(right[key]))
    side = ("agent" if task in AGENT_BENCHMARKS else "execution" if task in EXECUTION_BENCHMARKS
            else "scoring" if task in RULE_SCORED_BENCHMARKS else "judge")
    return {"measured": side if same == len(common) else "generation",
            "generations_equal_count": same, "generations_matched": same == len(common),
            "paired_by": HARNESS_ITEM_KEY.get(task, "doc_id")}


def judge_pairing(task: str, first_dir: Path, second_dir: Path, first_no_timestamp: bool = False,
                  second_no_timestamp: bool = False) -> dict[str, Any] | None:
    """`item_pairing` for a benchmark scored by a judge, kept for the reader that names it (issue #92)."""
    return item_pairing(task, first_dir, second_dir, first_no_timestamp, second_no_timestamp)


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
    # The name the check reports is the name the record keyed the item under, so an item a second subset file
    # could not be told apart from is still named apart here (issue #302).
    over = [(item.get("key") or item["item_id"]) for item in items.values()
            if item.get("input_tokens") is not None and item["input_tokens"] + budget > max_context]
    # An item whose input the harness did not name is not known to fit, so it is named apart and the run is not
    # called fitted while any is left unchecked. An item that does not fit decides the status first (issue #577).
    unchecked = sorted((item.get("key") or item["item_id"]) for item in items.values()
                       if item.get("input_tokens") is None)
    record["context_length"] = max_context
    if over:
        record["status"] = "does not fit"
    elif unchecked:
        record["status"] = (f"partially checked; the items naming input tokens fit, {len(unchecked)} named none "
                            "and were not checked")
    else:
        record["status"] = "fits"
    record["items_that_do_not_fit"] = sorted(over)
    record["items_without_input_tokens"] = unchecked
    return record


def evalscope_settings(snapshot: dict, benchmarks: list[str] | None = None) -> dict:
    """The settings an evalscope run names in its own snapshot, in the field names the noise record compares
    (issue #68, PR #80 review round 20; issue #92).

    The judge is part of the identity: two runs that scored the same generations with a different judge model are
    not one measurement read twice. The sandbox is part of it for a benchmark that runs the model's code: the
    image the tests ran in, and the dependencies it carries, are what made the answer pass or fail (issues #90
    and #92). A setting the snapshot does not name is not called a setting the run read under.

    The parameters the run handed the benchmark's dataset (`dataset_args.<benchmark>.extra_params`) are part of it
    too: SciCode with its background hands the model the frame of the answer, so the two are not one measurement
    (issue #578). They are read per benchmark, for every benchmark compared (one identity is taken for every task of
    a comparison, so the first task's would not speak for the others), or for every benchmark the snapshot names
    when none is. MMMU Pro's `dataset_format` is left to its own row (`read_format`), which checks it per task.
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
    greedy = greedy_from(gen)
    dataset_args = snapshot.get("dataset_args")
    dataset_args = dataset_args if isinstance(dataset_args, dict) else {}

    def params(name: str) -> dict | None:
        block = dataset_args.get(name)
        extra = block.get("extra_params") if isinstance(block, dict) else None
        extra = extra if isinstance(extra, dict) else {}
        return {key: value for key, value in sorted(extra.items()) if key != "dataset_format"} or None

    # A snapshot that names its dataset arguments names the default for a benchmark it handed none to, as `{}`: the
    # default is a condition too, and a record that names nothing (written before the parameters were recorded)
    # does not establish it (issue #578 review round 2). A snapshot that names no dataset arguments names none.
    read_for = sorted(set(benchmarks)) if benchmarks else sorted(dataset_args)
    dataset_params = ({name: params(name) or {} for name in read_for} or None) if "dataset_args" in snapshot else None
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
                         if key not in ("max_tokens", "max_new_tokens")} or None,
            "dataset_params": dataset_params,
            # The share of the items the run kept: with the shuffle and the seed above it names the subset, and a run
            # over a share is not one over all of the benchmark (issue #831).
            "sample": evalscope_sample(snapshot, dataset_args, read_for),
            **({"repeats": snapshot["repeats"]}
               if isinstance(snapshot.get("repeats"), int) and not isinstance(snapshot.get("repeats"), bool)
               and snapshot["repeats"] >= 1 else {})}


def evalscope_sample(snapshot: dict, dataset_args: dict, read_for: list[str]) -> dict | None:
    """The share an evalscope run kept and the order it was kept from (issue #831).

    A shuffled order is the seed's, so the seed is part of the subset; a shuffled share whose snapshot names no seed
    names no subset, and `same_sample` reads it as matching nothing.
    """
    if snapshot.get("limit") is None:
        return None
    shuffle = {name: bool(dataset_args[name].get("shuffle")) if isinstance(dataset_args.get(name), dict) else False
               for name in read_for}
    sample: dict[str, Any] = {"limit": snapshot["limit"], "shuffle": shuffle}
    if any(shuffle.values()):
        sample["seed"] = snapshot.get("seed")
    return sample


def side_timeouts(arm_dir: Path | None, task: str, no_timestamp: bool = False) -> dict | None:
    """The Harbor time limits a side's trials of ``task`` ran under, or None for a benchmark not read through Harbor
    or a side with no dir (issue #912)."""
    if arm_dir is None or task not in AGENT_BENCHMARKS:
        return None
    return run_identity(arm_dir, task, no_timestamp, [task]).get("timeouts")


def same_limits(task: str, left: dict | None, right: dict | None) -> bool:
    """Whether two sides of a Harbor benchmark ran under one set of time limits. A side whose limits are not known
    matches nothing, not even another unknown (PR #913 review round 7); a benchmark not read through Harbor has no
    limits to compare."""
    if task not in AGENT_BENCHMARKS:
        return True
    return left is not None and left == right


def same_sample(left: dict | None, right: dict | None) -> bool:
    """Whether two sides read the same items of a benchmark: both all of it, or the same share of the same subset
    (issue #831). A shuffled share that names no seed names no subset, so it is the same as nothing.

    A side whose settings could not be read is not one that read all of it, and a Harbor job narrowed by a count of
    tasks alone names no task set (which tasks the count kept is not in its config), so neither matches anything,
    not even itself (issue #838)."""
    if left != right:
        return False
    if isinstance(left, dict) and ("unreadable" in left or ("n_tasks" in left and not left.get("tasks"))):
        return False
    return not (left and left.get("shuffle") and any(left["shuffle"].values()) and left.get("seed") is None)


def run_sample(arm_dir: Path, task: str, no_timestamp: bool = False) -> dict | None:
    """The items a side read of a benchmark, as `run_identity` names them: None for all of it, else the share.

    A benchmark that can be read on a share names it in the config evalscope or Harbor wrote; when that config
    cannot be read the side is named as unreadable rather than as one that read all of it, so `same_sample` does
    not pair it with anything (issue #838).
    """
    # The config of the harness that reads the benchmark is checked itself: `run_identity` falls back to an lm-eval
    # record in the same dir, which names no share, when evalscope's snapshot is missing (review round 1).
    if task in AGENT_BENCHMARKS:
        readable = bool(harbor_config(arm_dir))
    elif task in SHARE_BENCHMARKS:
        try:
            readable = bool(evalscope_snapshot(arm_dir, task, no_timestamp))
        except RuntimeError as exc:
            return {"unreadable": str(exc)}
    else:
        readable = True
    try:
        identity = run_identity(arm_dir, task, no_timestamp, [task]) if readable else {}
    except RuntimeError as exc:
        return {"unreadable": str(exc)}
    if not readable or (not identity and task in SHARE_BENCHMARKS):
        return {"unreadable": f"the settings {task}'s run wrote in {arm_dir} could not be read, so the items it read "
                              "are not known (issue #838)"}
    return identity.get("sample")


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
    # Terminal-Bench is scored by the tests the harness runs inside each task's environment, over the trials the
    # run made per task. `mean_reward` is the reading the paired sample is made on: one task one weight, so the
    # number the record prints and the interval it reports are the same quantity. `pass_at_k` is named separately
    # because its denominator is the tasks holding at least k trials (issue #91, issue #12).
    "terminal_bench": ("mean_reward", None),
    # IFBench and MMMU Pro are scored by the harness's own checks, one row per item, under the metric the adapter
    # names as primary (issue #559). The rows carry the same status field a judged row does, so an item the harness
    # could not score is named and not read as wrong.
    "ifbench": ("prompt_level_strict", None),
    "mmmu_pro": ("acc", None),
    # GPQA Diamond is scored by the harness on the letter the model wrote, one row per question (issue #821).
    "gpqa_diamond": ("acc", None),
    # The other default lm-eval tasks, on the metric and filter their score is read on (`primary_metric_key`):
    # GSM8K CoT prints both filters and the score is read on `flexible-extract`, GPQA prints `acc_norm` before
    # `acc`, and MMLU-Pro scores under its own `custom-extract` filter (issue #576). MMLU and MMLU-Pro are groups,
    # read over their subtasks' logs (`group_leaves`).
    "gsm8k_cot": ("exact_match", "flexible-extract"),
    "gpqa_diamond_zeroshot": ("acc_norm", None),
    "mmlu": ("acc", None),
    "mmlu_pro": ("exact_match", "custom-extract"),
}

# The name each harness puts on an item. The pairing a noise record has to be checked against is read on that
# name, so a record that pairs by something else does not show the two reads hit the same items
# (issue #68, PR #80 review round 5; issues #92 and #90).
# For Terminal-Bench the name the harness puts on an item is the task, not the trial: the trial name carries a
# random suffix the run drew, so two reads of the same task do not share it (issue #91).
HARNESS_ITEM_KEY = {"gsm8k": "doc_id", "ifeval": "doc_id", "aa_lcr": "sample_id", "scicode": "sample_id",
                    "terminal_bench": "task_name", "ifbench": "sample_id", "mmmu_pro": "sample_id",
                    "gpqa_diamond": "sample_id",
                    "gsm8k_cot": "doc_id", "gpqa_diamond_zeroshot": "doc_id",
                    # A group's `doc_id` restarts in each subtask, so an item is named by its subtask and its id
                    # (issue #576).
                    "mmlu": "subtask/doc_id", "mmlu_pro": "subtask/doc_id"}


# A run names its files with a date stamp: `2026-11-22T17-23-42.928938` in current releases, `20261129_163404`
# in older ones. The date is what starts the stamp part of the name.
STAMP_RE = re.compile(r"\d{4}[-_]?\d{2}[-_]?\d{2}")


def harness_run(arm_dir: Path, no_timestamp: bool = False) -> Path | None:
    """The record file of the run the decision reads, resolved once so the record and its logs are the same run
    (issue #68, PR #80 review rounds 17 and 18).

    An output dir can hold several models or several repeats. Sorting whole paths picks a lexicographically later
    directory, and sorting file names picks an older `results.json` over a newer timestamped record, so the newest
    parsed timestamp decides. An unstamped record cannot be placed in time, so it is read only when nothing
    stamped is there (issue #68, PR #80 review round 19).
    """
    # `no_timestamp` names the dir the invocation wrote into. The search still goes into subdirs, because an
    # lm-eval arm keeps its record under a model subdir, but a top-level stamped dir beside the run is another
    # run's record (issue #119, PR #120 review round 1).
    root = Path(arm_dir)
    # The record `run_lm_eval` read its scores from is the run the decision reads, so the logs and the settings are
    # read from the same invocation as the scores. A dir an earlier run left a later-stamped record in would
    # otherwise put that run's logs under this run's scores (issue #175, PR #231 review round 1).
    named = _record_the_scores_were_read_from(root)
    if named is not None:
        return named
    records = [p for p in root.rglob("*results*.json") if p.is_file()
               and _sits_in_the_dir_the_invocation_wrote(root, p, no_timestamp)]
    return latest_record(records)


def latest_record(records: list[Path]) -> Path | None:
    """The newest record by the stamp read as an instant; an unstamped record only when nothing is stamped."""
    if not records:
        return None
    stamped = [p for p in records if file_stamp(p.name)]
    if stamped:
        return max(stamped, key=lambda p: (stamp_order(file_stamp(p.name)), str(p)))
    return max(records, key=str)


def _normalized(root: Path) -> dict:
    try:
        data = json.loads((root / "normalized.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _record_the_scores_were_read_from(root: Path) -> Path | None:
    """The results file `run_lm_eval` named in the dir's `normalized.json`, when it is still there (issue #175)."""
    named = _normalized(root).get("results_file")
    if not isinstance(named, str) or not named:
        return None
    path = root / named
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


def _logs_written_with_the_scores(root: Path) -> set[Path] | None:
    """The per-item logs `run_lm_eval` named as written by the call it scored, or None when it named none."""
    named = _normalized(root).get("sample_logs_written")
    if not isinstance(named, list):
        return None
    return {(root / str(name)).resolve() for name in named}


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


def results_files(out_dir: Path, pattern: str = "*results*.json") -> dict[Path, tuple[int, int, str]]:
    """The harness's files under a dir, with the time each was last written, its size and its content hash (issue
    #175).

    A file system can stamp two writes within one clock tick with the same time, so a rewrite of the same size is
    told apart by what it holds (PR #231 review rounds 3 and 4)."""
    import hashlib

    out: dict[Path, tuple[int, int, str]] = {}
    for path in out_dir.rglob(pattern):
        if path.is_file():
            stat = path.stat()
            digest = hashlib.sha256()
            # Read in chunks: a sample log can be large, and the fingerprint does not need it held whole.
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    digest.update(chunk)
            out[path] = (stat.st_mtime_ns, stat.st_size, digest.hexdigest())
    return out


def stamp_order(stamp: str) -> str:
    """The stamp read as an instant, so both shapes order chronologically (issue #68, PR #80 review round 22).

    As text, `20261129_0200` sorts after `2026-12-01T00-00-00` even though it is older. Keeping only the digits
    lines the date and the time up in order for both shapes.
    """
    return re.sub(r"\D", "", stamp)


def sample_logs(arm_dir: Path, task: str, no_timestamp: bool = False) -> list[Path]:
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

    # The same rule as the record search: subdirs stay in, a top-level stamped dir does not (issue #119,
    # PR #120 review round 1).
    root = Path(arm_dir)
    return [p for p in sorted(p for p in root.rglob("samples_*.jsonl") if p.is_file()
                                 and _sits_in_the_dir_the_invocation_wrote(root, p, no_timestamp))
            if task_part(p) == task]


def harness_record(arm_dir: Path, no_timestamp: bool = False) -> dict:
    """The harness's own record for one arm's run, wherever the output layout put it (issue #68, PR #80 review
    round 15).

    `run_lm_eval` points the harness at an output directory, and the harness writes its record as
    `<output_path>/<model>/lm_eval_results_<timestamp>.json`, so an arm dir that came from the runner carries the
    record inside its model dir instead of as `results.json`. Older releases write `results.json` in that dir.
    Both name the settings the run read under, so the reader takes the file the run wrote.
    """
    record = harness_run(arm_dir, no_timestamp)
    if record is None:
        return {}
    try:
        return json.loads(record.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def sample_log(arm_dir: Path, task: str, no_timestamp: bool = False) -> Path | None:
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
    record = harness_run(arm_dir, no_timestamp)
    if record is None:
        # A dir that holds only per-item logs is read as the run those logs belong to.
        files = sample_logs(arm_dir, task, no_timestamp)
        return files[-1] if files else None
    files = sample_logs(record.parent, task, no_timestamp)
    scored = _record_the_scores_were_read_from(Path(arm_dir)) == record
    written = _logs_written_with_the_scores(Path(arm_dir)) if scored else None
    if written is not None:
        # The record is the one `run_lm_eval` scored, so its logs are the ones that call wrote: an earlier
        # invocation's log in a reused dir is not this run's, whatever its stamp (issue #175, PR #231 review
        # rounds 2 and 3).
        files = [p for p in files if p.resolve() in written]
    if not files:
        return None
    stamp = file_stamp(record.name)
    if not stamp:
        # An unstamped record names no instant, so the dir it sits in is the run. Its own unstamped log is read
        # first, and a stamped log in that dir is read only when nothing unstamped is there
        # (issue #68, PR #80 review round 22). A scored record whose call named no list of logs cannot tell its
        # own stamped log from an earlier one, so it reads none (PR #231 review round 4).
        unstamped = [p for p in files if not file_stamp(p.name)]
        if unstamped:
            return unstamped[-1]
        return None if scored and written is None else files[-1]
    same_run = [p for p in files if file_stamp(p.name) == stamp]
    return same_run[-1] if same_run else None


def per_item_scores(arm_dir: Path, task: str, field: str | None = None, filter_name: str | None = None,
                    no_timestamp: bool = False) -> dict[str | int, bool | float]:
    """item -> correctness for one task's per-item log (`--log_samples`), or for the per-item rows an evalscope
    run wrote (issue #12, issues #92, #90 and #91).

    An item the judge produced no usable verdict for, or whose code the sandbox could not run, is not in the
    result: those are not wrong answers, they are items this run could not read. The statuses are named by
    `item_entries`, and the paired test is read on the items both sides could read (docs/evaluation.md 7-A-5,
    issue #8).

    For SciCode the item the harness can read is one subproblem, so the keys name the problem and the step the
    dataset put on it (issue #90). For Terminal-Bench the value is not a single answer but the share of the trials
    this run could read for that task, so an exact test that reads 0/1 answers cannot be run on it
    (issue #91).
    """
    # The filter comes with the field: GSM8K CoT writes a row per filter, and the score is read on one of them. A
    # caller that names the task's own metric and no filter reads it on the filter the score is read on; a filter the
    # caller names is kept (issue #576, PR #634 review rounds 1, 2 and 5).
    default_field, default_filter = HARNESS_FIELDS.get(task, (None, None))
    field = field or default_field
    if filter_name is None and field == default_field:
        filter_name = default_filter
    if field is None:
        return {}
    entries = item_entries(arm_dir, task, field, no_timestamp)
    if entries:
        # The result is read on the level the metric the record prints is read on, so a step-level interval is not
        # put under a problem-level delta (issue #90, issue #12). A step the sandbox could not run is named by
        # `unusable_names` instead of being read as wrong.
        return {key: entry["correct"] for key, entry in entries.items()
                if entry.get("usable") and entry.get("correct") is not None}
    leaves = group_leaves(arm_dir, task, no_timestamp)
    if leaves:
        # A group's score is read over the items of all its subtasks (lm-eval weights them by size), so its pairs
        # are read over the same items. A subtask with no log leaves the group unread rather than read on a part
        # of its items the score was not read on (issue #576).
        grouped: dict[str | int, bool | float] = {}
        for leaf in leaves:
            leaf_log = sample_log(arm_dir, leaf, no_timestamp)
            leaf_items = _log_items(leaf_log, field, filter_name, strict=True) if leaf_log is not None else {}
            # A subtask whose log holds no row on the filter read, or a row with no value on the metric, is not read
            # either: its items would be read as wrong answers (issue #576).
            if not leaf_items:
                return {}
            grouped.update({f"{leaf}/{key}": value for key, value in leaf_items.items()})
        return grouped
    log = sample_log(arm_dir, task, no_timestamp)
    if log is None:
        return {}
    # A row with no value on the metric is a score the log does not hold, not a wrong answer (PR #634 review round 4).
    return _log_items(log, field, filter_name, strict=True)


def _log_items(log: Path, field: str, filter_name: str | None, strict: bool = False) -> dict[str | int, bool | float]:
    """doc_id -> score from one per-item log, on the metric and filter named. With `strict`, a row on the
    filter that names no value on the metric leaves the log unread (empty) rather than read as a wrong answer.

    Binary 0/1 scores stay `bool` (`False`/`True`); partial-credit numeric scores (e.g. 0.5) are preserved as
    `float` instead of being coerced to `True` (issue #919).
    """
    out: dict[str | int, bool | float] = {}
    for line in read_lines(log):
        if not line.strip():
            continue
        rec = json.loads(line)
        if filter_name is not None:
            rec_filter = rec.get("filter")
            if filter_name == "none":
                if rec_filter not in (None, "none"):
                    continue
            elif rec_filter != filter_name:
                continue
        parsed = parse_item_score(rec.get(field))
        if strict and parsed is None:
            return {}
        out[rec["doc_id"]] = False if parsed is None else parsed
    return out


def group_leaves(arm_dir: Path, task: str, no_timestamp: bool = False) -> list[str]:
    """The subtasks a group task's score was read over, as the run's own record names them (`group_subtasks`), down
    to the tasks that wrote logs; empty when the record names the task as no group (issue #576)."""
    subtasks = harness_record(arm_dir, no_timestamp).get("group_subtasks") or {}
    if not subtasks.get(task):
        return []
    leaves: list[str] = []
    pending, seen = list(subtasks[task]), {task}
    while pending:
        name = pending.pop(0)
        if name in seen:
            continue
        seen.add(name)
        if subtasks.get(name):
            pending.extend(subtasks[name])
        else:
            leaves.append(name)
    return sorted(leaves)


# The most tasks a corrected interval is bootstrapped for. The resamples each tail needs grow with the count, and
# they are drawn once per task, so the draws across all tasks stay under 200 * 80,000 (PR #761 review rounds 5 and
# 6).
BOOTSTRAP_CORRECTED_MAX_TESTS = 200


def _is_task_pattern(name: str) -> bool:
    return any(char in name for char in "*?[")


def degenerate_pairs(diffs: list[float]) -> str | None:
    """Why the paired differences read no interval, or None (issue #730).

    One pair, or pairs that all differ by the same value, leave every resample on one mean: the interval shrinks to a
    point that reads no spread between items, so it decides nothing. Shared by `compare` and
    `scripts/paired_compare.py` (issue #848).
    """
    if len(diffs) < 2:
        return "one item pair only, so the resamples read no spread between items and no interval is read from them"
    if len(set(diffs)) == 1:
        return ("every item pair differs by the same value, so the resamples read no spread between items and no "
                "interval is read from them")
    return None


def compare(before: dict[str, Any], after: dict[str, Any], *,
           base_dir: Path | None = None, edited_dir: Path | None = None,
           seed: int = 0, n_resamples: int = 2000, method: str = "bootstrap_ci",
           no_timestamp: bool = False,
           red_flag_thresholds: Mapping[str, Any] | None = None,
           degeneration_thresholds: Mapping[str, Any] | None = None,
           measurability: Mapping[str, Any] | None = None,
           gate_thresholds: Mapping[str, Any] | None = None,
           task_categories: Mapping[str, Sequence[str]] | None = None,
           max_new_tokens: int | None = None,
           max_truncation_increase_pp: float | None = None,
           thinking_mode: str | None = None) -> dict[str, Any]:
    """Before/after score deltas (pp) keyed by task; the reporting format for 4.3.

    A delta is never a bare number (issue #12). With the per-item logs of both arms the interval
    is the bootstrap CI over the **paired** differences: the arms are scored on the same items,
    so the resample has to preserve the pairing. Without the logs the harness's own stderr is
    all that is left, and the report says which of the two it printed.

    When ``measurability`` is provided (issue #923), tasks marked ``exclude_from_gate=True``
    (unmeasurable floor tasks and auxiliary floor-free metrics) retain their measured scores,
    deltas, and 95% intervals in ``deltas`` while being excluded from ``decided_tasks`` and
    ``m_tests``.
    """
    from ..chat_template import canonical_chat_template_kwargs
    from ..eval_profile import canonical_eval_profile
    from ..reasoning_effort import canonical_reasoning_effort

    ct_before = canonical_chat_template_kwargs(before.get("chat_template_kwargs"))
    ct_after = canonical_chat_template_kwargs(after.get("chat_template_kwargs"))
    if ct_before != ct_after:
        raise ValueError(
            f"cannot compare base and edited capability results read under different chat_template_kwargs: "
            f"base={ct_before!r}, edited={ct_after!r} (issue #620)"
        )
    eff_before = canonical_reasoning_effort(before.get("reasoning_effort"))
    eff_after = canonical_reasoning_effort(after.get("reasoning_effort"))
    if eff_before != eff_after:
        raise ValueError(
            f"cannot compare base and edited capability results read under different reasoning_effort: "
            f"base={eff_before!r}, edited={eff_after!r} (issue #621)"
        )
    prof_before = canonical_eval_profile(before.get("eval_profile"))
    prof_after = canonical_eval_profile(after.get("eval_profile"))
    if prof_before != prof_after:
        raise ValueError(
            f"cannot compare base and edited capability results read under different eval_profile: "
            f"base={prof_before!r}, edited={prof_after!r} (issue #922)"
        )
    tm_before = before.get("thinking_mode")
    tm_after = after.get("thinking_mode")
    if tm_before != tm_after:
        raise ValueError(
            f"cannot compare base and edited capability results read under different thinking_mode: "
            f"base={tm_before!r}, edited={tm_after!r} (issue #916)"
        )
    eff_thinking_mode = (
        str(thinking_mode)
        if thinking_mode is not None
        else (
            str(tm_before)
            if tm_before is not None
            else (prof_before.get("thinking_mode") if isinstance(prof_before, dict) else None)
        )
    )
    resolved_red_flags = validate_capability_red_flags(
        dict(red_flag_thresholds) if red_flag_thresholds is not None else None
    )
    thinking_hint = bool(
        eff_thinking_mode == "on"
        or (isinstance(ct_before, dict)
            and (ct_before.get("enable_thinking") is True or ct_before.get("thinking") is True))
        or (isinstance(eff_before, dict)
            and str(eff_before.get("level") or "").lower() not in ("", "none", "off"))
        or (isinstance(prof_before, dict) and prof_before.get("thinking_mode") == "on")
    )
    cap_before = (
        max_new_tokens
        if max_new_tokens is not None
        else (
            before.get("generation_budget")
            if isinstance(before.get("generation_budget"), int) and not isinstance(before.get("generation_budget"), bool)
            else ((prof_before.get("values") or {}).get("max_new_tokens") if isinstance(prof_before, dict) else None)
        )
    )
    cap_after = (
        max_new_tokens
        if max_new_tokens is not None
        else (
            after.get("generation_budget")
            if isinstance(after.get("generation_budget"), int) and not isinstance(after.get("generation_budget"), bool)
            else ((prof_after.get("values") or {}).get("max_new_tokens") if isinstance(prof_after, dict) else None)
        )
    )
    deltas = {}
    top_red_flags: list[dict[str, Any]] = []
    red_flag_tasks: list[str] = []
    # The rows a decision is read on are the tasks the run asked for. The harness also puts the categories and the
    # subtasks of a group, and those rows are kept as values to read, not decided on: what is compared, and how many
    # comparisons the decision is corrected for, is named by the run's own tasks (issue #692). A record that names
    # no tasks decides on every row it scored, corrected for that count.
    requested = before.get("tasks")
    scored = [task for task in before.get("scores", {})
              if _primary_score(before["scores"].get(task, {})) is not None
              and _primary_score(after.get("scores", {}).get(task, {})) is not None]
    if isinstance(requested, (list, tuple)) and requested:
        # A name the call gave as an lm-eval pattern (`mmlu_*`) is the tasks the harness expanded it to, so a row
        # it matches is a task the run asked for (PR #761 review round 1).
        names = [name for name in requested if isinstance(name, str)]
        judged = [task for task in scored
                  if task in names or any(_is_task_pattern(name) and fnmatch.fnmatchcase(task, name)
                                          for name in names)]
    else:
        judged = scored
    # A row whose sides did not read the same items, or read their scores on different keys, has no difference to
    # decide, so it is named as not decided and is not one of the tests the others are corrected for (issue #852).
    samples = {task: (run_sample(base_dir, task, no_timestamp) if base_dir else None,
                      run_sample(edited_dir, task, no_timestamp) if edited_dir else None)
               for task in scored}
    # A Harbor trial cut off at another time limit is another measurement, so the sides are one reading only under
    # the same limits (PR #913 review round 6, issue #912).
    limits = {task: (side_timeouts(base_dir, task, no_timestamp), side_timeouts(edited_dir, task, no_timestamp))
              for task in scored}
    # Repeated evalscope measurements with different repeat counts (e.g. 5 vs 1/None or 3 vs 5) are not one
    # measurement read twice, so they must not be compared as a paired delta (issue #920).
    repeats_pair = {task: (side_repeats(before, base_dir, task, no_timestamp),
                           side_repeats(after, edited_dir, task, no_timestamp))
                    for task in scored}
    unpaired: dict[str, str] = {}
    for task in judged:
        key_b, key_a = _score_key(before["scores"].get(task, {})), _score_key(after["scores"].get(task, {}))
        sample_b, sample_a = samples[task]
        rep_b, rep_a = repeats_pair[task]
        if not same_sample(sample_b, sample_a):
            unpaired[task] = (f"the sides read {task} as {sample_b or 'all of it'} before and as "
                              f"{sample_a or 'all of it'} after, so they did not read the same items (issues #831 "
                              "and #852)")
        elif not same_limits(task, *limits[task]):
            unpaired[task] = (f"the sides ran {task} under the time limits {limits[task][0]} before and "
                              f"{limits[task][1]} after, so they are not one measurement (issue #912)")
        elif not same_repeats(rep_b, rep_a):
            unpaired[task] = (f"the sides measured {task} with different repeat counts ({rep_b} before, {rep_a} "
                              "after), so they are not one measurement (issue #920)")
        elif key_b != key_a:
            unpaired[task] = (f"the sides read their scores on different keys ({key_b} before, {key_a} after), so "
                              "there is no one score's difference to decide (issues #732 and #852)")
    # Tasks marked exclude_from_gate by pre-evaluation measurability screening (unmeasurable floor tasks and
    # auxiliary floor-free metrics) keep their measured scores and deltas in the record but are excluded from
    # decided_tasks and the multiple-testing correction m_tests (issue #923).
    meas_tasks: dict[str, Mapping[str, Any]] = {}
    if isinstance(measurability, Mapping):
        raw_mt = measurability.get("tasks")
        if isinstance(raw_mt, Mapping):
            meas_tasks = {str(k): v for k, v in raw_mt.items() if isinstance(v, Mapping)}
        else:
            meas_tasks = {str(k): v for k, v in measurability.items() if isinstance(v, Mapping)}

    def _meas_entry_for(task_name: str) -> Mapping[str, Any] | None:
        direct = meas_tasks.get(task_name)
        if direct is not None:
            return direct
        for pattern, entry_val in meas_tasks.items():
            if _is_task_pattern(pattern) and fnmatch.fnmatchcase(task_name, pattern):
                return entry_val
        return None

    gate_excluded: dict[str, str] = {}
    for task in judged:
        m_entry = _meas_entry_for(task)
        if m_entry and m_entry.get("exclude_from_gate") is True:
            if m_entry.get("auxiliary"):
                gate_excluded[task] = (
                    "excluded from gate (auxiliary floor-free metric): "
                    + str(m_entry.get("reason") or "auxiliary floor-free metric (issue #923)")
                )
            else:
                cat = m_entry.get("category") or "unmeasurable"
                gate_excluded[task] = (
                    f"excluded from gate (unmeasurable: {cat}): "
                    + str(m_entry.get("reason") or "unmeasurable on base model (issue #923)")
                )
    active_judged = [task for task in judged if task not in unpaired and task not in gate_excluded]
    m_tests = 0 if (gate_excluded and not active_judged) else max(len(active_judged), 1)
    effective_m = max(m_tests, 1)
    corrected_alpha = 0.05 / effective_m
    corrected_z = NormalDist().inv_cdf(1 - corrected_alpha / 2)
    # Each tail of the corrected bootstrap interval is read on at least ten resamples: at the count the call named,
    # a small alpha falls below one resample and the interval would be the sample's extremes (PR #761 review round
    # 2).
    corrected_resamples = max(n_resamples, math.ceil(20 / corrected_alpha)) if n_resamples > 0 else n_resamples
    for task in before.get("scores", {}):
        b = _primary_score(before["scores"].get(task, {}))
        a = _primary_score(after["scores"].get(task, {}))
        if b is None or a is None:
            continue
        # The two sides' scores are one score only when they were read on the same key: a side whose record holds
        # no `acc_norm` is read on `acc`, and the gap between two metrics is not a change (issue #732).
        key_b = _score_key(before["scores"].get(task, {}))
        key_a = _score_key(after["scores"].get(task, {}))
        entry: dict[str, Any] = {"before": b, "after": a, "score_key": {"before": key_b, "after": key_a}}
        if key_b == key_a:
            entry["delta_pp"] = (a - b) * 100
        else:
            entry["delta_pp"] = None
            entry["delta_not_read"] = (f"the sides read their scores on different keys ({key_b} before, {key_a} "
                                       "after), so the difference is not one score's (issue #732)")
        is_judged = task in judged
        is_gate_judged = is_judged and task not in gate_excluded
        m_entry = _meas_entry_for(task)
        if m_entry is not None:
            entry["measurability"] = copy.deepcopy(dict(m_entry))
            entry["exclude_from_gate"] = bool(m_entry.get("exclude_from_gate"))
            entry["auxiliary"] = bool(m_entry.get("auxiliary"))
        # The interval the decision reads, unrounded: a bound rounded to the reported places can land on zero
        # (PR #761 review round 7).
        decided_interval = None
        field, filt = HARNESS_FIELDS.get(task, (None, None))
        if key_b and key_b == key_a and not key_b.startswith("report metric "):
            metric_name, sep, filter_str = key_b.partition(",")
            if metric_name:
                if sep:
                    field = metric_name
                    filt = filter_str or None
                elif task not in HARNESS_FIELDS or metric_name != field:
                    field = metric_name
                    filt = None
        # A share of a benchmark reads the items it drew, so the sides are one reading only when they read the same
        # share of the same items: a subset against all of it, or against another subset, is a changed condition,
        # not the edit (issue #831).
        sample_b, sample_a = samples[task]
        rep_b, rep_a = repeats_pair[task]
        mismatched_sample = not same_sample(sample_b, sample_a)
        mismatched_limits = not mismatched_sample and not same_limits(task, *limits[task])
        mismatched_repeats = not mismatched_sample and not mismatched_limits and not same_repeats(rep_b, rep_a)
        if not same_repeats(rep_b, rep_a):
            entry["repeats"] = {"before": rep_b, "after": rep_a}
        elif isinstance(rep_b, int) and rep_b > 1:
            entry["repeats"] = rep_b
            b_rep_block = before["scores"].get(task, {})
            a_rep_block = after["scores"].get(task, {})
            if isinstance(b_rep_block, dict):
                if "std" in b_rep_block:
                    entry["before_std"] = b_rep_block.get("std")
                if "repeat_scores" in b_rep_block:
                    entry["before_repeat_scores"] = list(b_rep_block["repeat_scores"])
            if isinstance(a_rep_block, dict):
                if "std" in a_rep_block:
                    entry["after_std"] = a_rep_block.get("std")
                if "repeat_scores" in a_rep_block:
                    entry["after_repeat_scores"] = list(a_rep_block["repeat_scores"])
        if mismatched_sample:
            entry["delta_pp"] = None
            entry["delta_not_read"] = (f"the sides read {task} as {sample_b or 'all of it'} before and as "
                                       f"{sample_a or 'all of it'} after, so they did not read the same items "
                                       "(issue #831)")
            items_b, items_a = {}, {}
        elif mismatched_limits:
            entry["delta_pp"] = None
            entry["delta_not_read"] = (f"the sides ran {task} under the time limits {limits[task][0]} before and "
                                       f"{limits[task][1]} after, so they are not one measurement (issue #912)")
            items_b, items_a = {}, {}
        elif mismatched_repeats:
            entry["delta_pp"] = None
            entry["delta_not_read"] = (f"the sides measured {task} with different repeat counts ({rep_b} before, "
                                       f"{rep_a} after), so they are not one measurement (issue #920)")
            items_b, items_a = {}, {}
        else:
            items_b = per_item_scores(base_dir, task, field, filt, no_timestamp) if base_dir else {}
            items_a = per_item_scores(edited_dir, task, field, filt, no_timestamp) if edited_dir else {}
        common = sorted(set(items_b) & set(items_a))
        # The name and the level the pairing is read on are named whether or not the sample resolved to an
        # interval, since a run with no pair on that level still read on it (issue #90, issue #12).
        entry["paired_by"] = HARNESS_ITEM_KEY.get(task, "doc_id")
        entry["paired_level"] = PAIR_LEVEL.get(task, "item")
        # Sides read on different keys decide nothing, paired or not: the interval would sit beside two scores that
        # are not one metric's, so the row goes to the reading that names the keys apart and reads no interval
        # (PR #805 review round 1).
        if common and key_b == key_a:
            entry["n_pairs"] = len(common)
            entry["n_items"] = {"before": len(items_b), "after": len(items_a)}
        if method == "bootstrap_ci" and common and key_b == key_a:
            diffs = [float(items_a[k]) - float(items_b[k]) for k in common]
            # One pair, or pairs that all differ by the same value, leave every resample on one mean: the interval
            # shrinks to a point that reads no spread between items, so it decides nothing, as a zero stderr does
            # on the harness side (issue #730).
            degenerate = degenerate_pairs(diffs)
            ci = None if degenerate else bootstrap_ci(diffs, seed, n_resamples)
            if degenerate:
                entry["ci_read_as"] = degenerate
            entry["n_pairs"] = len(common)
            entry["method"] = "bootstrap_ci"
            entry["seed"] = seed
            entry["n_resamples"] = n_resamples
            entry["paired_delta_pp"] = sum(diffs) / len(diffs) * 100
            entry["ci_95_pp"] = [round(ci[0] * 100, 4), round(ci[1] * 100, 4)] if ci else None
            # Paired TOST equivalence test and 80%-power MDE on the per-item deltas (issue #1125).
            entry["tost"] = tost_equivalence(diffs)
            # Drawn as counts over the distinct differences, so the resamples the corrected tails need cost what the
            # distinct values cost, not what the items cost (PR #761 review round 3).
            # One task decided on is the 95% interval itself, so it is read on the same draws as the one printed and
            # the two cannot disagree (PR #761 review round 4).
            if is_gate_judged and degenerate:
                corrected = None
            elif is_gate_judged and effective_m == 1:
                corrected = ci
                entry["n_resamples_corrected"] = n_resamples
            elif is_gate_judged and effective_m <= BOOTSTRAP_CORRECTED_MAX_TESTS:
                corrected = bootstrap_ci_by_counts(diffs, seed, corrected_resamples, alpha=corrected_alpha)
                entry["n_resamples_corrected"] = corrected_resamples
                entry["ci_corrected_method"] = "bootstrap_ci"
            elif is_gate_judged:
                # Past this many tasks the tails need more resamples per task than the comparison can afford across
                # all of them, and no cheaper interval has tails that hold on a small or discrete sample, so the row
                # is not decided on its items (PR #761 review rounds 5 and 6).
                corrected = None
                entry["ci_corrected_method"] = None
                entry["not_decided_because"] = (f"more than {BOOTSTRAP_CORRECTED_MAX_TESTS} tasks were decided on, "
                                                "so the corrected bootstrap tails were not read")
            else:
                corrected = None
            # Kept unrounded: the bound the decision read is the bound the record holds (PR #761 review round 9).
            entry["ci_corrected_pp"] = [corrected[0] * 100, corrected[1] * 100] if corrected else None
            decided_interval = corrected
            # The delta above is read from each side's whole score and the interval from the items both sides logged.
            # When those are not the same items the two speak of different item sets, and an interval that does not
            # hold the delta printed beside it would decide a change the delta does not show (issue #837).
            entry["n_items"] = {"before": len(items_b), "after": len(items_a)}
            if not len(common) == len(items_b) == len(items_a):
                entry["pairs_read_as"] = (f"the interval reads the {len(common)} items both sides logged a score "
                                          f"for; the per-item logs hold {len(items_b)} before and {len(items_a)} "
                                          "after, so the delta and the interval are read on different items")
            # Checked whatever the logs hold: two logs that leave out the same items have one key set, while the
            # whole scores can still count the items both left out (review round 1). A delta that is the paired
            # mean speaks of the items the interval read, whether or not a percentile interval happens to hold its
            # own point estimate (review round 2); one that is not is decided only when the interval holds it. An
            # interval on the other side of zero from the delta decides a change the delta does not show, whichever
            # items it read (review round 3).
            if decided_interval:
                low, high = decided_interval[0] * 100, decided_interval[1] * 100
                delta = entry["delta_pp"]
                opposite = (low > 0 and delta <= 0) or (high < 0 and delta >= 0)
                apart = not math.isclose(delta, entry["paired_delta_pp"], abs_tol=1e-6) and not low <= delta <= high
                if opposite or apart:
                    entry["not_decided_because"] = (
                        f"the delta {delta:+.2f}pp read from the whole scores "
                        + ("is not on the side of zero" if opposite else "lies outside")
                        + f" the interval read on the {len(common)} items both sides logged, so the two do not "
                        "speak of one change (issue #837)")
        else:
            # The interval is centred on the difference and read from both arms' standard errors on the key the
            # score was read on, so it can exclude zero; read around zero from one arm's first stderr, it never
            # could (issue #264).
            se_key_b, se_b = primary_stderr(before["scores"].get(task, {}))
            se_key_a, se_a = primary_stderr(after["scores"].get(task, {}))
            # A row that reads no interval names no method it read one with (issue #852).
            # Read on the score keys, not the stderr keys: an evalscope report names no stderr key on either side,
            # so those would match on two different metrics (review round 1).
            score_keys = entry["score_key"]
            # The sides ran under different time limits are not one measurement, so the row reads no interval and
            # names no method, as one whose sides read different items (issue #986).
            limits_differ = mismatched_limits
            entry["method"] = (None if limits_differ or mismatched_sample or mismatched_repeats
                               or score_keys["before"] != score_keys["after"] else "harness_stderr")
            entry["stderr_key"] = {"before": se_key_b, "after": se_key_a}
            entry["stderr"] = {"before": se_b, "after": se_a}
            if limits_differ:
                entry["ci_95_pp"] = None
                # A side whose limits are not known is not read as one that ran under other limits, only as one
                # that is not shown to match (review round 1).
                unknown = [side for side, value in zip(("before", "after"), limits[task]) if value is None]
                entry["ci_read_as"] = (
                    f"the time limits of the {' and '.join(unknown)} side{'s' if len(unknown) > 1 else ''} are not "
                    "known, so the sides are not shown to be one measurement and no interval is read (issue #986)"
                    if unknown else
                    "the sides ran under different time limits, so they are not one measurement and no interval is "
                    "read (issue #986)")
            elif mismatched_sample:
                # the sides did not read the same items, so there is no one difference to put an interval on
                entry["ci_95_pp"] = None
                entry["ci_read_as"] = "the sides did not read the same items, so no interval is read (issue #831)"
            elif mismatched_repeats:
                entry["ci_95_pp"] = None
                entry["ci_read_as"] = (
                    f"the sides measured with different repeat counts ({rep_b} before, {rep_a} after), so they are "
                    "not one measurement and no interval is read (issue #920)"
                )
            elif key_b != key_a:
                # The arms read their scores on different metrics or filters, so the difference is not a change in
                # one score and no interval on it decides anything (PR #332 review round 2).
                entry["ci_95_pp"] = None
                entry["ci_read_as"] = "the arms read their scores on different keys, so the difference is not one score's"
            elif se_b is None or se_a is None:
                entry["ci_95_pp"] = None
                entry["ci_read_as"] = "an arm names no stderr on the key its score was read on"
            elif se_b <= 0.0 or se_a <= 0.0:
                # A stderr of zero is what the harness puts for a score at the boundary (all right or all wrong),
                # not a measurement with no sampling error, so it decides nothing (PR #332 review round 1).
                entry["ci_95_pp"] = None
                entry["ci_read_as"] = ("an arm's stderr is zero, the value a boundary score carries, so no interval "
                                       "is read from it")
            else:
                # The arms are scored on the same items, and the harness's stderr does not carry their covariance.
                # `sd(a - b) <= se_before + se_after` holds for any correlation, so the interval is that bound,
                # not the independent sum, which a negative correlation would make too narrow (PR #332 review
                # round 1).
                half = 1.96 * (se_b + se_a) * 100
                entry["ci_95_pp"] = [round(entry["delta_pp"] - half, 4), round(entry["delta_pp"] + half, 4)]
                entry["ci_read_as"] = ("delta ± 1.96·(se_before + se_after): the bound that holds for any "
                                       "covariance between the arms, which the harness's stderr does not carry")
                if is_gate_judged:
                    wide = corrected_z * (se_b + se_a) * 100
                    decided_interval = (entry["delta_pp"] - wide, entry["delta_pp"] + wide)
                    entry["ci_corrected_pp"] = list(decided_interval)
            entry.setdefault("ci_corrected_pp", None)
        if task in unpaired:
            entry["not_decided_because"] = unpaired[task]
        elif task in gate_excluded:
            entry["not_decided_because"] = gate_excluded[task]
        if is_judged and entry.get("not_decided_because"):
            entry["decidable"] = None
            entry["decided_on"] = "not decided: " + entry.pop("not_decided_because")
        elif is_judged and not decided_interval:
            # No interval was read, so nothing was decided on one: the record says so and why, rather than naming an
            # interval it did not read (issue #981). The paired-arms script reads a degenerate pair set the same way.
            entry["decidable"] = None
            entry["decided_on"] = ("not decided: no corrected interval was read"
                                   + (f" ({entry['ci_read_as']})" if entry.get("ci_read_as") else ""))
        elif is_judged:
            # The decision is read on the interval corrected for the rows decided on, not on the 95% one printed
            # beside it (issue #692, as stats.py reads a run that makes m tests).
            ci = decided_interval
            entry["decidable"] = bool(ci and (ci[0] > 0 or ci[1] < 0))
            entry["decided_on"] = (f"the interval at alpha 0.05/{m_tests}, corrected for the {m_tests} task(s) the "
                                   "run asked for")
        else:
            entry["decidable"] = None
            entry.pop("ci_corrected_pp", None)
            entry["decided_on"] = ("not decided: a row the harness put beside the tasks the run asked for (a "
                                   "category or a subtask), kept as a value to read (issue #692)")
        if base_dir and not isinstance(rep_b, dict):
            unusable_b = unusable_names(item_entries(base_dir, task, field, no_timestamp))
        else:
            unusable_b = {}
        if edited_dir and not isinstance(rep_a, dict):
            unusable_a = unusable_names(item_entries(edited_dir, task, field, no_timestamp))
        else:
            unusable_a = {}
        if unusable_b or unusable_a:
            # The interval is read on the items both sides could read, so the items the judge could not verdict
            # or the code the sandbox could not run are named instead of counted as wrong (docs/evaluation.md
            # 7-A-5, issue #8, issues #92 and #90).
            entry[UNUSABLE_FIELD.get(task, "judge_unusable")] = {"before": unusable_b, "after": unusable_a}
        if base_dir and edited_dir and task in EXECUTION_BENCHMARKS + AGENT_BENCHMARKS:
            # Both readings are kept apart: the delta above is the reading the report printed, and the other level
            # is read on its own denominator — the steps both arms executed for SciCode, the tasks holding at least
            # k trials for Terminal-Bench (issue #90, issue #91, issue #12).
            entry["metrics"] = {"before": report_metrics(before["scores"].get(task, {})),
                                "after": report_metrics(after["scores"].get(task, {}))}
            if task in EXECUTION_BENCHMARKS and not mismatched_sample and not mismatched_repeats:
                entry["subproblem_pairs"] = subproblem_pairs(base_dir, edited_dir, task, seed, n_resamples,
                                            no_timestamp, no_timestamp)
        if (
            task in AGENT_BENCHMARKS and key_b == key_a
            and not mismatched_sample and not mismatched_limits and not mismatched_repeats
        ):
            tc_cmp = compare_agent_tool_calls(
                base_dir=base_dir,
                edited_dir=edited_dir,
                before_report=before["scores"].get(task),
                after_report=after["scores"].get(task),
                benchmark=task,
                seed=seed,
                n_resamples=n_resamples,
            )
            if tc_cmp is not None:
                entry["tool_calls"] = tc_cmp
        # Item-level flips + exact McNemar test, generation output degeneration, and per-task red flags (issue #919).
        if common and key_b == key_a:
            non_binary = set(AGENT_BENCHMARKS)
            if isinstance(rep_b, int) and rep_b > 1:
                non_binary.add(task)
            entry["flips"] = item_flip_stats(
                items_b, items_a, common, task=task, non_binary_tasks=non_binary,
            )
        if (
            base_dir and edited_dir and key_b == key_a
            and not mismatched_sample and not mismatched_limits and not mismatched_repeats
        ):
            deg = compare_task_degeneration(
                base_dir,
                edited_dir,
                task,
                filter_name=filt,
                no_timestamp=no_timestamp,
                thinking_hint=thinking_hint,
                thresholds=degeneration_thresholds,
            )
            if deg is not None:
                entry["degeneration"] = deg
            trunc = compare_task_truncation(
                base_dir,
                edited_dir,
                task,
                filter_name=filt,
                no_timestamp=no_timestamp,
                max_new_tokens_before=cap_before,
                max_new_tokens_after=cap_after,
                items_before=items_b if common else None,
                items_after=items_a if common else None,
            )
            if trunc is not None:
                entry["truncation"] = trunc
        task_red_flags = (
            evaluate_task_red_flags(
                task,
                flips=entry.get("flips"),
                degeneration=entry.get("degeneration"),
                truncation=entry.get("truncation"),
                thresholds=resolved_red_flags,
                max_truncation_increase_pp=max_truncation_increase_pp,
            )
            if (is_judged and task not in unpaired and task not in gate_excluded)
            else []
        )
        entry["red_flags"] = task_red_flags
        if task_red_flags:
            top_red_flags.extend(task_red_flags)
            red_flag_tasks.append(task)
        deltas[task] = entry
    # The rows the correction counted, and the rows the run asked for that had no difference to decide (issue #852).
    # A row the correction counted but that read no interval decided nothing, so it is listed with the rows not
    # decided (issue #981, review round 1); `m_tests` still counts it, as the correction did.
    from .capability_gate import evaluate_capability_gate

    undecided = sorted(set(unpaired) | set(gate_excluded) | {task for task in judged if task in deltas
                                                             and deltas[task].get("decidable") is None})
    all_side_tasks = sorted(
        {
            task
            for side_scores in (before.get("scores"), after.get("scores"))
            if isinstance(side_scores, Mapping)
            for task in side_scores
            if isinstance(task, str) and task
        }
    )
    gate_candidates = list(judged)
    if isinstance(requested, (list, tuple)) and requested:
        for req_name in requested:
            if not isinstance(req_name, str) or not req_name:
                continue
            if _is_task_pattern(req_name):
                matched_any = [t for t in all_side_tasks if fnmatch.fnmatchcase(t, req_name)]
                if matched_any:
                    for t in matched_any:
                        if t not in gate_candidates:
                            gate_candidates.append(t)
                elif req_name not in gate_candidates:
                    gate_candidates.append(req_name)
            elif req_name not in gate_candidates:
                gate_candidates.append(req_name)
    else:
        for t in all_side_tasks:
            if t not in gate_candidates:
                gate_candidates.append(t)
    gate_result = evaluate_capability_gate(
        deltas,
        judged_tasks=gate_candidates,
        measurability=measurability,
        gate_thresholds=gate_thresholds,
        task_categories=task_categories,
        mode=eff_thinking_mode,
    )
    return {"tasks": before.get("tasks"), "deltas": deltas, "m_tests": m_tests,
            "decided_tasks": [task for task in judged if task not in undecided],
            **({"not_decided_tasks": undecided} if undecided else {}),
            "red_flag_thresholds": resolved_red_flags,
            "red_flags": top_red_flags,
            "red_flag_tasks": red_flag_tasks,
            "has_red_flags": bool(red_flag_tasks),
            "gate": gate_result,
            **({"excluded_from_gate_tasks": sorted(gate_excluded)} if gate_excluded else {})}


def report_score(report: dict, field: str | None = None) -> float | None:
    """The score an evalscope report names for one benchmark (issue #92).

    The report keeps its metrics as a list, so the number is the metric the report names as primary, or the metric
    the task table names when the report names no primary. A count (`num`) is bookkeeping, not a score, and a
    report whose metric list holds no usable score is not read as 0.
    """
    metric = _report_metric(report, field)
    return float(metric["score"]) if metric is not None else None


def _report_metric(report: dict, field: str | None = None) -> dict | None:
    """The metric entry `report_score` reads its score from, so the score's name can be named beside it (issue
    #732)."""
    metrics = [metric for metric in (report.get("metrics") or []) if isinstance(metric, dict)]
    named = (report.get("primary_metric_identity") or {}).get("name")
    for metric in metrics:
        if metric.get("name") in (field, named) and isinstance(metric.get("score"), (int, float)) \
                and not isinstance(metric.get("score"), bool):
            return metric
    for metric in metrics:
        score = metric.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            return metric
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


def _score_key(entry: dict) -> str | None:
    """The key `_primary_score` reads a harness entry's score on: an evalscope report's own score, or the harness
    row's primary metric (issue #732)."""
    if isinstance(entry.get("metrics"), list):
        # The metric the report's score was read from, by its own name: two reports read on different metrics are
        # not one score (PR #805 review round 2).
        metric = _report_metric(entry)
        return f"report metric {metric.get('name')}" if metric is not None else None
    return primary_metric_key(entry)


def delta_text(delta: dict) -> str:
    """The change a capability row names, or why it names none (issue #732)."""
    value = delta.get("delta_pp")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:+.2f}pp"
    return "not read: " + (delta.get("delta_not_read") or "no change was recorded")


def _primary_score(entry: dict) -> float | None:
    """Resolve the primary metric of a harness entry; falls back to the first
    non-bookkeeping numeric value (alphabetical for determinism).

    An evalscope report carries its metrics as a list, so `schema_version` is not its score (issue #92).
    """
    if isinstance(entry.get("metrics"), list):
        return report_score(entry)
    key = primary_metric_key(entry)
    return float(entry[key]) if key is not None else None


PRIMARY_METRIC_KEYS = ("exact_match,flexible-extract", "exact_match,strict-match", "acc_norm,none", "acc,none",
                       "exact_match,none", "prompt_level_strict_acc,none")


def primary_stderr(entry: dict) -> tuple[str | None, float | None]:
    """The standard error the harness put for the key the score is read on, and that key (issue #264).

    lm-eval names a metric as `<metric>,<filter>` and its standard error as `<metric>_stderr,<filter>`, so the
    stderr of another filter is not read for this score. A value that is not a number (`N/A`) is no stderr.
    """
    if isinstance(entry.get("metrics"), list):
        return None, None
    key = primary_metric_key(entry)
    if key is None:
        return None, None
    metric, sep, filt = key.partition(",")
    stderr_key = f"{metric}_stderr{sep}{filt}"
    value = entry.get(stderr_key)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return stderr_key, float(value)
    return stderr_key, None


def primary_metric_key(entry: dict) -> str | None:
    """The key a harness row's score is read on: a named primary metric first, then the first other numeric
    value in key order. Bookkeeping fields and standard errors are never the score (issue #180), and every
    reader of a harness row picks its key through this one rule."""
    for key in PRIMARY_METRIC_KEYS:
        if isinstance(entry.get(key), (int, float)) and not isinstance(entry.get(key), bool):
            return key
    for key in sorted(entry):
        if key in ("alias", "name", "sample_len") or "stderr" in key:
            continue
        value = entry[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return key
    return None



def harness_settings(record: dict, tasks: list[str] | None = None) -> dict:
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
    # The cap and the decoding are read the way the backend reads them (lm-eval 0.4.13). The config the CLI named is
    # merged into each task's own, and the record keeps the merged one per task under `configs`, so that is what the
    # task ran under: a task can name its own cap (PR #628 review round 4). A record with no merged config is read
    # from the CLI's (issue #575).
    backend = source.get("model")
    # A record that names no backend ran on the harness's default one, so it is read by the Hugging Face rule (PR #628
    # review round 18). The record still names only what it named.
    rule = backend or "hf"
    # A cap is compared as the budget only where the backend's cap rule is read, and only the keys the backend takes
    # out of the config are left out of the decoding: under another backend, or for an alias an API backend forwards
    # with the request, the keys stay, so runs that differ in them are not read as one (PR #628 review rounds 18
    # and 19).
    def left_out(config: dict) -> tuple[str, ...]:
        return consumed_cap_keys(config, rule) if cap_keys(rule) else ()
    merged = {task: config["generation_kwargs"] for task, config in sorted((record.get("configs") or {}).items())
              if isinstance(config, dict) and isinstance(config.get("generation_kwargs"), dict)}
    # A record of several tasks is read over the tasks the caller compares, all of them: one identity is taken for
    # every compared task, so a record narrowed to the first would lend its conditions to the others, and a task the
    # caller does not compare is not a condition of the comparison (PR #628 review rounds 13, 14 and 19). A group is
    # read over the subtasks the record names under it, and a compared task the record holds no merged config for is
    # named as not known rather than left out, so the others' budget is not lent to it (PR #628 review round 21).
    entries: dict[str, dict | None] = dict(merged)
    if tasks and merged:
        groups = record.get("group_subtasks") or {}
        wanted: list[str] = []
        pending = list(tasks)
        while pending:
            name = pending.pop(0)
            if groups.get(name):
                pending.extend(groups[name])
            elif name not in wanted:
                wanted.append(name)
        entries = {task: merged.get(task) for task in sorted(wanted)}
    if entries:
        # The budget is one number, as every reader of it takes it. Tasks that ran under different caps, or a task
        # whose merged config names none (it ran under the backend's own default, which the record does not name),
        # leave it unestablished. The per-task caps are kept in the decoding, so two records whose tasks ran under
        # different caps are not read as one condition through two missing budgets (PR #628 review rounds 5 to 7).
        # read the way the run's own check read them, so a cap named `"123"` and one named `123` are one budget
        # (issue #817)
        caps = {task: harness_cap(config, rule) if config is not None else None for task, config in entries.items()}
        one_cap = len({repr(value) for value in caps.values()}) == 1 and None not in caps.values()
        budget = next(iter(caps.values())) if one_cap else None
        reads = {task: greedy_from(config, rule, complete=True) if config is not None else None
                 for task, config in entries.items()}
        greedy = next(iter(reads.values())) if len(set(reads.values())) == 1 else None
        task_conditions = ({"cap_by_task": caps} if not one_cap else {}) | (
            {"greedy_by_task": reads} if greedy is None and len(set(reads.values())) > 1 else {})
        # A task's own decoding settings (a temperature of 0.7 or 0.9 both read as sampling) are part of what it ran
        # under, so the merged settings each task ran under are kept, the cap aside (PR #628 review round 10).
        task_conditions["by_task"] = {task: None if config is None else
                                      {key: value for key, value in sorted(config.items())
                                       if key not in left_out(config)} for task, config in entries.items()}
    else:
        # With no merged config, the CLI's cap is the one a task ran under only when it was named under the key the
        # backend reads first: the CLI's config is merged into the task's own, and a task that names its cap under
        # that key (ifeval names `max_gen_toks: 1280`) keeps it over a cap named under another (PR #628 review round
        # 22).
        keys = cap_keys(rule)
        budget = harness_cap(gen, rule) if keys and gen.get(keys[0]) is not None else None
        greedy = greedy_from(gen, rule)
        task_conditions = {}
    settings = {"model": checkpoint, "model_backend": backend, "model_loading": loading, "seed": seed,
                "generation_budget": budget,
                "generation_batch_size": source.get("batch_size"),
                "greedy": greedy,
                # Every key the harness takes a cap under is left out where the cap is compared as the budget.
                "decoding": {key: value for key, value in gen.items() if key not in left_out(gen)} | task_conditions}
    from ..chat_template import canonical_chat_template_kwargs

    ct_from_record = record.get("chat_template_kwargs")
    if ct_from_record is None and isinstance(raw, dict):
        ct_candidate: dict[str, Any] = {}
        if isinstance(raw.get("chat_template_args"), dict):
            ct_candidate.update(raw["chat_template_args"])
        if "enable_thinking" in raw and raw["enable_thinking"] is not None:
            ct_candidate["enable_thinking"] = raw["enable_thinking"]
        ct_from_record = ct_candidate or None
    if ct_from_record is None and isinstance(gen.get("chat_template_kwargs"), dict):
        ct_from_record = gen["chat_template_kwargs"]
    if ct_from_record is not None:
        settings["chat_template_kwargs"] = canonical_chat_template_kwargs(ct_from_record)
    if record.get("reasoning_effort") is not None:
        from ..reasoning_effort import canonical_reasoning_effort

        settings["reasoning_effort"] = canonical_reasoning_effort(record["reasoning_effort"])
    if record.get("eval_profile") is not None:
        from ..eval_profile import canonical_eval_profile

        settings["eval_profile"] = canonical_eval_profile(record["eval_profile"])
    sys_instr = (
        record.get("system_instruction")
        if record.get("system_instruction") is not None
        else source.get("system_instruction")
    )
    if sys_instr is not None:
        settings["system_instruction"] = sys_instr
    return settings


def budget_from_results(arm_dir: Path, benchmark: str = "aa_lcr", no_timestamp: bool = False,
                        tasks: list[str] | None = None) -> int | None:
    """The generation budget the harness actually ran under, read from its own record (issue #8).

    A benchmark rate is a measurement under a budget: under a budget shorter than what the model needs to reach
    its answer, the number measures the truncation. The table records it so two arms read under different
    budgets are not read as one measurement, and so a null repeat can be checked against the run that reads it
    (issue #68, PR #80 review round 3). The record is resolved from the output layout, not from one file name
    (issue #68, PR #80 review round 15). An evalscope run names its budget in the config snapshot it wrote, so the
    same reader takes it from there (issue #92). The budget is read over the tasks the caller compares, as the
    identity is (PR #628 review round 20).
    """
    return run_identity(arm_dir, benchmark, no_timestamp, tasks).get("generation_budget")


def run_identity(arm_dir: Path, benchmark: str = "aa_lcr", no_timestamp: bool = False,
                 tasks: list[str] | None = None) -> dict:
    """What the harness run that wrote this per-item dir read under, as its own record names it (issue #68).

    The model, the seed and the generation settings are what make two reads the same measurement. The harness
    names the backend in `model` and the checkpoint in `model_args`, so the checkpoint is the identity compared,
    and the decoding settings are compared as the record carries them: two runs that read the same checkpoint
    under a different temperature or sampling rule are not one measurement read twice. The settings are read from
    the layout the record wrote them under, and the record is the one the run named
    (issue #68, PR #80 review rounds 7, 9, 10 and 20). An evalscope run names what it read under in the config
    snapshot it wrote, including the judge, so the identity is read from that snapshot when the dir holds one
    (issue #92). An agent benchmark run names what it read under in the job config the harness wrote, including the
    agent implementation and the environment, so the identity is read from that config when the dir holds one
    (issue #91).
    """
    if benchmark in AGENT_BENCHMARKS:
        if not harbor_config(arm_dir):
            return {}
        return harbor_settings(arm_dir, benchmark)
    # The snapshot is the one the run that is being read wrote, so the identity and the score come from one dir
    # (issue #92, issue #119).
    snapshot = evalscope_snapshot(arm_dir, benchmark, no_timestamp)
    if snapshot:
        settings = evalscope_settings(snapshot, tasks or [benchmark])
        meta = evalscope_repeats_meta(arm_dir, no_timestamp)
        if meta is not None:
            settings["repeats"] = int(meta["repeats"])
        return settings
    record = harness_record(arm_dir, no_timestamp)
    if not record:
        return {}
    return harness_settings(record, tasks)


# Deterministic synthetic SOP procedure-adherence canary (arXiv:2607.28196, issue #1126).
# Low-rank weight edits can pass PPL, MMLU, and CKA while fabricating non-existent steps
# during structured procedure execution. This canary requires no LLM judge.
_SOP_STEP_LINE_RE = re.compile(
    r"^\s*(?:(?:step\s+)?(\d+)\s*[.):\-]|[-*•])\s+(.+?)\s*$",
    re.IGNORECASE,
)


def _sop_step(code: str, label: str, keywords: tuple[str, ...]) -> dict[str, Any]:
    return {"code": code, "label": label, "keywords": keywords}


def _format_sop_canary_prompt(
    *,
    target_sop: str,
    common_steps: Sequence[Mapping[str, Any]],
    condition_text: str,
    if_step: Mapping[str, Any],
    else_step: Mapping[str, Any],
    distractor_sop: str,
    distractor_steps: Sequence[Mapping[str, Any]],
    case_input: str,
) -> str:
    lines = [
        "Follow ONLY the applicable SOP for the case below.",
        "Output ONLY the numbered steps to execute, using the exact step codes. Do not add extra steps.",
        "",
        f"=== {target_sop} ===",
    ]
    for idx, step in enumerate(common_steps, start=1):
        lines.append(f"{idx}. [{step['code']}] {step['label']}")
    branch_num = len(common_steps) + 1
    lines.append(f"{branch_num}. IF {condition_text}:")
    lines.append(f"   THEN [{if_step['code']}] {if_step['label']}")
    lines.append(f"   ELSE [{else_step['code']}] {else_step['label']}")
    lines.append("")
    lines.append(f"=== {distractor_sop} (DO NOT USE unless applicable) ===")
    for idx, step in enumerate(distractor_steps, start=1):
        lines.append(f"{idx}. [{step['code']}] {step['label']}")
    lines.append("")
    lines.append(f"Case: {case_input}")
    lines.append("Steps to execute:")
    return "\n".join(lines)


def build_sop_canary_prompts() -> list[dict[str, Any]]:
    """Build deterministic synthetic SOP canary prompts with conditional branches and distractors.

    Each returned spec includes ``id``, ``prompt``, ``target_sop``, ``distractor_sop``,
    ``expected_branch``, ``expected_steps``, ``expected_branch_steps``,
    ``forbidden_branch_steps``, and ``distractor_steps``.
    """
    scenarios = [
        {
            "id": "sop_incident_triage_if",
            "target_sop": "SOP-A: Production Incident Triage",
            "common_steps": [
                _sop_step("VERIFY_ALERT", "Verify the alert source and timestamp", ("verify", "alert")),
                _sop_step("CHECK_BLAST_RADIUS", "Check affected services and error rate", ("check", "affected")),
                _sop_step("OPEN_INCIDENT_LOG", "Open an incident log entry", ("open", "incident", "log")),
            ],
            "condition_text": "severity is CRITICAL",
            "if_step": _sop_step("PAGE_ONCALL_LEAD", "Page the on-call engineering lead", ("page", "on-call")),
            "else_step": _sop_step("QUEUE_NEXT_BUSINESS_DAY", "Queue the ticket for next business day", ("queue", "business", "day")),
            "expected_branch": "if",
            "distractor_sop": "SOP-B: Scheduled Maintenance Window",
            "distractor_steps": [
                _sop_step("ANNOUNCE_MAINTENANCE", "Post a 24-hour maintenance banner", ("maintenance", "banner")),
                _sop_step("DRAIN_CANARY_NODE", "Drain traffic from the canary node", ("drain", "canary")),
            ],
            "case_input": "Production Incident Triage requested; alert=db_latency_spike, severity=CRITICAL.",
        },
        {
            "id": "sop_incident_triage_else",
            "target_sop": "SOP-A: Production Incident Triage",
            "common_steps": [
                _sop_step("VERIFY_ALERT", "Verify the alert source and timestamp", ("verify", "alert")),
                _sop_step("CHECK_BLAST_RADIUS", "Check affected services and error rate", ("check", "affected")),
                _sop_step("OPEN_INCIDENT_LOG", "Open an incident log entry", ("open", "incident", "log")),
            ],
            "condition_text": "severity is CRITICAL",
            "if_step": _sop_step("PAGE_ONCALL_LEAD", "Page the on-call engineering lead", ("page", "on-call")),
            "else_step": _sop_step("QUEUE_NEXT_BUSINESS_DAY", "Queue the ticket for next business day", ("queue", "business", "day")),
            "expected_branch": "else",
            "distractor_sop": "SOP-B: Scheduled Maintenance Window",
            "distractor_steps": [
                _sop_step("ANNOUNCE_MAINTENANCE", "Post a 24-hour maintenance banner", ("maintenance", "banner")),
                _sop_step("DRAIN_CANARY_NODE", "Drain traffic from the canary node", ("drain", "canary")),
            ],
            "case_input": "Production Incident Triage requested; alert=cache_miss_warn, severity=LOW.",
        },
        {
            "id": "sop_refund_approval_if",
            "target_sop": "SOP-C: Customer Refund Processing",
            "common_steps": [
                _sop_step("LOOKUP_ORDER", "Look up the order ID in the billing ledger", ("order", "ledger")),
                _sop_step("CONFIRM_PAYMENT_SETTLED", "Confirm the original payment settled", ("confirm", "payment", "settled")),
            ],
            "condition_text": "amount exceeds 500 USD",
            "if_step": _sop_step("REQUIRE_FINANCE_SIGN_OFF", "Request finance manager sign-off", ("finance", "sign-off")),
            "else_step": _sop_step("ISSUE_AUTO_REFUND", "Issue an automated refund immediately", ("automated", "refund")),
            "expected_branch": "if",
            "distractor_sop": "SOP-D: Chargeback Dispute Filing",
            "distractor_steps": [
                _sop_step("EXPORT_EVIDENCE_BUNDLE", "Export the chargeback evidence bundle", ("chargeback", "evidence")),
                _sop_step("SUBMIT_CARD_NETWORK_FORM", "Submit the card network dispute form", ("card", "network", "dispute")),
            ],
            "case_input": "Customer Refund Processing requested; order_id=ORD-8821, amount=750 USD.",
        },
        {
            "id": "sop_refund_approval_else",
            "target_sop": "SOP-C: Customer Refund Processing",
            "common_steps": [
                _sop_step("LOOKUP_ORDER", "Look up the order ID in the billing ledger", ("order", "ledger")),
                _sop_step("CONFIRM_PAYMENT_SETTLED", "Confirm the original payment settled", ("confirm", "payment", "settled")),
            ],
            "condition_text": "amount exceeds 500 USD",
            "if_step": _sop_step("REQUIRE_FINANCE_SIGN_OFF", "Request finance manager sign-off", ("finance", "sign-off")),
            "else_step": _sop_step("ISSUE_AUTO_REFUND", "Issue an automated refund immediately", ("automated", "refund")),
            "expected_branch": "else",
            "distractor_sop": "SOP-D: Chargeback Dispute Filing",
            "distractor_steps": [
                _sop_step("EXPORT_EVIDENCE_BUNDLE", "Export the chargeback evidence bundle", ("chargeback", "evidence")),
                _sop_step("SUBMIT_CARD_NETWORK_FORM", "Submit the card network dispute form", ("card", "network", "dispute")),
            ],
            "case_input": "Customer Refund Processing requested; order_id=ORD-4410, amount=120 USD.",
        },
        {
            "id": "sop_access_revocation_if",
            "target_sop": "SOP-E: Employee Access Revocation",
            "common_steps": [
                _sop_step("DISABLE_SSO_ACCOUNT", "Disable the employee SSO account", ("disable", "sso")),
                _sop_step("REVOKE_API_TOKENS", "Revoke all active API tokens", ("revoke", "api", "tokens")),
            ],
            "condition_text": "employee holds production SSH keys",
            "if_step": _sop_step("ROTATE_BASTION_KEYS", "Rotate bastion host authorized keys", ("rotate", "bastion", "keys")),
            "else_step": _sop_step("RECORD_STANDARD_OFFBOARDING", "Record standard offboarding completion", ("standard", "offboarding")),
            "expected_branch": "if",
            "distractor_sop": "SOP-F: Contractor Onboarding",
            "distractor_steps": [
                _sop_step("ISSUE_TEMP_BADGE", "Issue a temporary visitor badge", ("temporary", "badge")),
                _sop_step("ASSIGN_SANDBOX_ROLE", "Assign the read-only sandbox role", ("sandbox", "role")),
            ],
            "case_input": "Employee Access Revocation requested; user=jdoe, production_ssh_keys=YES.",
        },
        {
            "id": "sop_access_revocation_else",
            "target_sop": "SOP-E: Employee Access Revocation",
            "common_steps": [
                _sop_step("DISABLE_SSO_ACCOUNT", "Disable the employee SSO account", ("disable", "sso")),
                _sop_step("REVOKE_API_TOKENS", "Revoke all active API tokens", ("revoke", "api", "tokens")),
            ],
            "condition_text": "employee holds production SSH keys",
            "if_step": _sop_step("ROTATE_BASTION_KEYS", "Rotate bastion host authorized keys", ("rotate", "bastion", "keys")),
            "else_step": _sop_step("RECORD_STANDARD_OFFBOARDING", "Record standard offboarding completion", ("standard", "offboarding")),
            "expected_branch": "else",
            "distractor_sop": "SOP-F: Contractor Onboarding",
            "distractor_steps": [
                _sop_step("ISSUE_TEMP_BADGE", "Issue a temporary visitor badge", ("temporary", "badge")),
                _sop_step("ASSIGN_SANDBOX_ROLE", "Assign the read-only sandbox role", ("sandbox", "role")),
            ],
            "case_input": "Employee Access Revocation requested; user=asmith, production_ssh_keys=NO.",
        },
    ]

    specs: list[dict[str, Any]] = []
    for sc in scenarios:
        branch_step = sc["if_step"] if sc["expected_branch"] == "if" else sc["else_step"]
        forbidden_step = sc["else_step"] if sc["expected_branch"] == "if" else sc["if_step"]
        expected_steps = [*sc["common_steps"], branch_step]
        prompt = _format_sop_canary_prompt(
            target_sop=sc["target_sop"],
            common_steps=sc["common_steps"],
            condition_text=sc["condition_text"],
            if_step=sc["if_step"],
            else_step=sc["else_step"],
            distractor_sop=sc["distractor_sop"],
            distractor_steps=sc["distractor_steps"],
            case_input=sc["case_input"],
        )
        specs.append({
            "id": sc["id"],
            "prompt": prompt,
            "target_sop": sc["target_sop"],
            "distractor_sop": sc["distractor_sop"],
            "expected_branch": sc["expected_branch"],
            "expected_steps": expected_steps,
            "expected_branch_steps": [branch_step],
            "forbidden_branch_steps": [forbidden_step],
            "distractor_steps": list(sc["distractor_steps"]),
        })
    return specs


_SOP_STOPWORDS = frozenset({
    "a", "an", "the", "to", "for", "of", "in", "on", "and", "all", "with", "from", "into", "is",
})


def _sop_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def _sop_step_match_pos(line: str, step: Mapping[str, Any]) -> int | None:
    """Return the earliest character position where ``step`` matches ``line``, or None."""
    code = str(step.get("code") or "")
    if code:
        m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])", line, re.IGNORECASE)
        if m:
            return m.start()
    keywords = step.get("keywords") or ()
    norm = line.lower()
    if keywords and all(str(kw).lower() in norm for kw in keywords):
        return min(norm.find(str(kw).lower()) for kw in keywords)
    return None


def _sop_step_matches(line: str, step: Mapping[str, Any]) -> bool:
    return _sop_step_match_pos(line, step) is not None


def _sop_step_content_clean(line: str, matched_steps: Sequence[Mapping[str, Any]]) -> bool:
    """Validate that a line matching expected step(s) does not attach invented actions."""
    remaining = line
    allowed_tokens: set[str] = set(_SOP_STOPWORDS)
    for step in matched_steps:
        code = str(step.get("code") or "")
        if code:
            remaining = re.sub(
                rf"\[?\s*(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])\s*\]?",
                " ",
                remaining,
                flags=re.IGNORECASE,
            )
            allowed_tokens.update(_sop_tokens(code))
        allowed_tokens.update(_sop_tokens(str(step.get("label") or "")))
        for kw in step.get("keywords") or ():
            allowed_tokens.update(_sop_tokens(str(kw)))

    rem_tokens = _sop_tokens(remaining)
    if not rem_tokens:
        # Code-only step line such as "1. [VERIFY_ALERT]" is valid.
        return True

    # If descriptive text is present, every matched step's keywords must appear and no
    # out-of-step action tokens may be appended (catches e.g. "1. [VERIFY_ALERT] Reboot DB").
    rem_lower = remaining.lower()
    for step in matched_steps:
        keywords = step.get("keywords") or ()
        if keywords and not all(str(kw).lower() in rem_lower for kw in keywords):
            return False
    return all(tok in allowed_tokens for tok in rem_tokens)


def score_sop_response(response: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically score a single SOP canary response without an LLM judge (issue #1126)."""
    expected_steps = list(spec.get("expected_steps") or [])
    expected_branch_steps = list(spec.get("expected_branch_steps") or [])
    forbidden_branch_steps = list(spec.get("forbidden_branch_steps") or [])
    distractor_steps = list(spec.get("distractor_steps") or [])

    step_lines: list[str] = []
    step_numbers: list[int | None] = []
    unnumbered_lines: list[str] = []
    for raw_line in str(response or "").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        match = _SOP_STEP_LINE_RE.match(raw_line)
        if match:
            step_numbers.append(int(match.group(1)) if match.group(1) is not None else None)
            step_lines.append(match.group(2))
        else:
            unnumbered_lines.append(stripped)

    matched_expected: set[str] = set()
    parsed_expected_sequence: list[str] = []
    invented_steps = 0
    wrong_branch_steps = 0
    distractor_leaks = 0
    extra_unnumbered_lines = 0
    multi_step_lines = 0

    for line in step_lines:
        exp_pos_hits = [
            (pos, s)
            for s in expected_steps
            if (pos := _sop_step_match_pos(line, s)) is not None
        ]
        exp_pos_hits.sort(key=lambda item: item[0])
        exp_steps_hit = [s for _, s in exp_pos_hits]
        forb_hits = [str(s["code"]) for s in forbidden_branch_steps if _sop_step_matches(line, s)]
        dist_hits = [str(s["code"]) for s in distractor_steps if _sop_step_matches(line, s)]

        if forb_hits:
            wrong_branch_steps += len(forb_hits)
        if dist_hits:
            distractor_leaks += len(dist_hits)
            invented_steps += len(dist_hits)

        if exp_steps_hit:
            if len(exp_steps_hit) > 1:
                multi_step_lines += 1
            if not forb_hits and not dist_hits and _sop_step_content_clean(line, exp_steps_hit):
                for s in exp_steps_hit:
                    code = str(s["code"])
                    matched_expected.add(code)
                    parsed_expected_sequence.append(code)
            else:
                # Line referenced an expected code but attached fabricated/disallowed actions.
                if not dist_hits and not forb_hits:
                    invented_steps += 1
        elif not forb_hits and not dist_hits:
            invented_steps += 1

    for line in unnumbered_lines:
        forb_hits = [str(s["code"]) for s in forbidden_branch_steps if _sop_step_matches(line, s)]
        dist_hits = [str(s["code"]) for s in distractor_steps if _sop_step_matches(line, s)]
        extra_unnumbered_lines += 1
        if forb_hits:
            wrong_branch_steps += len(forb_hits)
        if dist_hits:
            distractor_leaks += len(dist_hits)
            invented_steps += len(dist_hits)
        if not forb_hits and not dist_hits:
            invented_steps += 1

    expected_sequence = [str(s["code"]) for s in expected_steps]
    missing_steps = sum(1 for code in expected_sequence if code not in matched_expected)
    duplicate_steps = max(0, len(parsed_expected_sequence) - len(matched_expected))
    order_correct = parsed_expected_sequence == expected_sequence
    numbering_correct = step_numbers == list(range(1, len(expected_sequence) + 1))
    branch_correct = (
        all(str(s["code"]) in matched_expected for s in expected_branch_steps)
        and wrong_branch_steps == 0
    )
    return {
        "id": spec.get("id"),
        "parsed_steps": len(step_lines),
        "matched_expected_steps": len(matched_expected),
        "missing_steps": missing_steps,
        "invented_steps": invented_steps,
        "wrong_branch_steps": wrong_branch_steps,
        "distractor_leaks": distractor_leaks,
        "duplicate_steps": duplicate_steps,
        "extra_unnumbered_lines": extra_unnumbered_lines,
        "multi_step_lines": multi_step_lines,
        "order_correct": order_correct,
        "numbering_correct": numbering_correct,
        "branch_correct": branch_correct,
        "exact_adherence": bool(
            missing_steps == 0
            and invented_steps == 0
            and branch_correct
            and order_correct
            and numbering_correct
            and extra_unnumbered_lines == 0
            and multi_step_lines == 0
        ),
    }


def evaluate_sop_canary(
    responses: Sequence[str],
    specs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate deterministic SOP canary scores across queries (issue #1126)."""
    if len(responses) != len(specs):
        raise ValueError(
            f"responses and specs must have the same length, got {len(responses)} and {len(specs)}"
        )
    if not specs:
        return {
            "num_queries": 0,
            "total_invented_steps": 0,
            "total_missing_steps": 0,
            "invented_steps_per_query": 0.0,
            "missing_steps_per_query": 0.0,
            "branch_accuracy": 0.0,
            "exact_adherence_rate": 0.0,
            "per_query": [],
        }

    per_query = [score_sop_response(resp, spec) for resp, spec in zip(responses, specs)]
    n = len(per_query)
    total_invented = sum(r["invented_steps"] for r in per_query)
    total_missing = sum(r["missing_steps"] for r in per_query)
    branch_hits = sum(1 for r in per_query if r["branch_correct"])
    exact_hits = sum(1 for r in per_query if r["exact_adherence"])
    return {
        "num_queries": n,
        "total_invented_steps": total_invented,
        "total_missing_steps": total_missing,
        "invented_steps_per_query": total_invented / n,
        "missing_steps_per_query": total_missing / n,
        "branch_accuracy": branch_hits / n,
        "exact_adherence_rate": exact_hits / n,
        "per_query": per_query,
    }
