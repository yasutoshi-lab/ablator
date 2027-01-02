"""Single-load persistent external worker for per-task lm-eval checkpointing (issue #1431).

Launched as an isolated subprocess (`python -m ablator.evaluate.lm_eval_worker --spec <spec.json>`) by
`ablator.evaluate.capability.run_lm_eval` when two or more pending tasks remain for an arm (`base` or `edited`).

Design goals:
- Apply configured harness RNG seeds BEFORE model construction, matching `lm_eval.evaluator.simple_evaluate`.
- Load the underlying `lm_eval` model (`HFLM` / `VLLM` / API backend) ONCE per arm rather than once per task.
- Evaluate each top-level requested task sequentially via `lm_eval.evaluator.simple_evaluate(model=lm, ...)`,
  resetting per-task auto-batch caches (`lm.batch_sizes`) and re-applying canonical RNG seeds per task.
- Capture per-task stdout, stderr, and logging diagnostics so commercial API failure classification (#914)
  runs identically to `python -m lm_eval`, refusing to checkpoint tasks with API errors.
- Persist each task's `lm_eval_results_*.json`, `samples_*.jsonl`, `normalized.json`, and atomic verified
  `task_checkpoint.json` immediately upon task completion so any mid-run interruption (`SIGINT`, `SIGTERM`,
  OOM, VM preemption) preserves all completed tasks and restarts only the interrupted task from the beginning.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import ctypes
import glob
import inspect
import io
import itertools
import json
import logging
import os
from pathlib import Path
import random
import signal
import sys
from types import SimpleNamespace
from typing import Any

from .. import manifest as manifest_mod
from .capability_checkpoints import (
    _extract_seeds_from_extra_args,
    clean_task_dir,
    save_task_checkpoint,
)

_PR_SET_PDEATHSIG = 1


def _install_parent_death_and_signal_guards() -> None:
    """Ensure the worker terminates immediately if its parent dies or SIGTERM/SIGINT arrives (issue #1431)."""
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
        except OSError:
            pass

    def _on_signal(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except (OSError, ValueError):
            pass


def _apply_initial_seeds(seeds: list[int | None] | None) -> None:
    """Apply configured harness RNG seeds BEFORE model initialization, matching `lm_eval.evaluator`."""
    if not seeds:
        return
    py_seed = seeds[0] if len(seeds) > 0 else None
    np_seed = seeds[1] if len(seeds) > 1 else None
    torch_seed = seeds[2] if len(seeds) > 2 else None
    if py_seed is not None:
        random.seed(py_seed)
    if np_seed is not None:
        try:
            import numpy as np

            np.random.seed(np_seed)
        except ImportError:
            pass
    if torch_seed is not None:
        try:
            from lm_eval.evaluator import set_torch_seed

            set_torch_seed(torch_seed)
        except ImportError:
            try:
                import torch

                torch.manual_seed(torch_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(torch_seed)
            except ImportError:
                pass


class _TeeStream:
    """Write-through stream that tees output into an in-memory capture buffer while preserving live output."""

    def __init__(self, wrapped: Any, buf: io.StringIO) -> None:
        self._wrapped = wrapped
        self._buf = buf

    def write(self, data: str) -> int:
        if data:
            self._buf.write(data)
        return self._wrapped.write(data)

    def flush(self) -> None:
        self._wrapped.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._wrapped, "isatty", lambda: False)())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _BufferLogHandler(logging.Handler):
    """Capture warning/error log lines emitted by `lm_eval` / provider SDKs during a single task."""

    def __init__(self, buf: io.StringIO) -> None:
        super().__init__(level=logging.WARNING)
        self._buf = buf
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._buf.write(self.format(record) + "\n")
        except Exception:
            pass


@contextmanager
def _capture_task_diagnostics() -> Iterator[tuple[io.StringIO, io.StringIO]]:
    """Capture per-task stdout and stderr+logging output without suppressing live streams.

    Attaches the buffer handler to both the root logger and `lm_eval` (plus any non-propagating
    `lm_eval.*` loggers) because `lm_eval.utils.setup_logging()` sets `lm_eval.propagate = False`
    and binds its StreamHandler directly to the original stderr before this context opens (issue #1431).
    """
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    orig_out = sys.stdout
    orig_err = sys.stderr
    log_handler = _BufferLogHandler(err_buf)

    attached_loggers: list[logging.Logger] = []
    root_logger = logging.getLogger()
    root_logger.addHandler(log_handler)
    attached_loggers.append(root_logger)

    lm_eval_logger = logging.getLogger("lm_eval")
    if not lm_eval_logger.propagate:
        lm_eval_logger.addHandler(log_handler)
        attached_loggers.append(lm_eval_logger)
    for name, logger_obj in list(logging.Logger.manager.loggerDict.items()):
        if (
            isinstance(logger_obj, logging.Logger)
            and name.startswith("lm_eval.")
            and not logger_obj.propagate
            and logger_obj not in attached_loggers
        ):
            logger_obj.addHandler(log_handler)
            attached_loggers.append(logger_obj)

    sys.stdout = _TeeStream(orig_out, out_buf)  # type: ignore[assignment]
    sys.stderr = _TeeStream(orig_err, err_buf)  # type: ignore[assignment]
    try:
        yield out_buf, err_buf
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        for lg in attached_loggers:
            lg.removeHandler(log_handler)


def _extract_flag_value(tokens: list[str], flag: str) -> str | None:
    idx = 0
    found: str | None = None
    prefix = f"{flag}="
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == flag and idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--"):
            found = tokens[idx + 1]
            idx += 2
            continue
        if tok.startswith(prefix):
            found = tok[len(prefix):]
        idx += 1
    return found


def _parse_lm_eval_config(
    base_argv: list[str],
    first_task: str,
    first_output_path: Path,
    spec: Mapping[str, Any],
) -> Any:
    """Parse `lm_eval` CLI arguments using `lm_eval`'s own CLI/EvaluatorConfig when available."""
    argv = [
        *base_argv,
        "--tasks",
        first_task,
        "--output_path",
        str(first_output_path),
        "--log_samples",
    ]
    try:
        from lm_eval._cli.run import Run
        from lm_eval.config.evaluate_config import EvaluatorConfig

        parser = argparse.ArgumentParser(prog="lm-eval")
        sub = parser.add_subparsers(dest="command")
        Run(sub)
        ns = parser.parse_args(["run", *argv])
        return EvaluatorConfig.from_cli(ns)
    except ImportError:
        pass

    # Fallback for older lm-eval versions without `lm_eval._cli.run` / `EvaluatorConfig`.
    from lm_eval.utils import simple_parse_args_string

    raw_ma = spec.get("effective_model_args") or spec.get("model_args") or ""
    parsed_ma: dict[str, Any] = {}
    if isinstance(raw_ma, str) and raw_ma.strip():
        if raw_ma.strip().startswith("{"):
            parsed_ma = json.loads(raw_ma)
        else:
            parsed_ma = simple_parse_args_string(raw_ma)
    elif isinstance(raw_ma, dict):
        parsed_ma = dict(raw_ma)

    tokens = [str(t) for t in base_argv]
    trust_rc = bool(spec.get("trust_remote_code", False)) or ("--trust_remote_code" in tokens)
    if trust_rc:
        try:
            import datasets

            datasets.config.HF_DATASETS_TRUST_REMOTE_CODE = True
        except ImportError:
            pass
        parsed_ma["trust_remote_code"] = True

    gen_kwargs: dict[str, Any] = {}
    confirm_unsafe = "--confirm_run_unsafe_code" in tokens
    if "--gen_kwargs" in tokens:
        start = tokens.index("--gen_kwargs") + 1
        end = next((i for i in range(start, len(tokens)) if tokens[i].startswith("--")), len(tokens))
        val = " ".join(tokens[start:end]).strip()
        if val:
            gen_kwargs = json.loads(val) if val.startswith("{") else simple_parse_args_string(val)

    apply_ct = bool(spec.get("apply_chat_template", False)) or ("--apply_chat_template" in tokens)
    raw_fewshot_mt = _extract_flag_value(tokens, "--fewshot_as_multiturn")
    if raw_fewshot_mt is not None:
        fewshot_mt = raw_fewshot_mt.lower() in ("true", "1", "yes")
    elif "--fewshot_as_multiturn" in tokens:
        fewshot_mt = True
    else:
        fewshot_mt = bool(apply_ct)

    raw_max_bs = _extract_flag_value(tokens, "--max_batch_size")
    max_batch_size = int(raw_max_bs) if raw_max_bs is not None else None
    include_path = _extract_flag_value(tokens, "--include_path")
    use_cache = _extract_flag_value(tokens, "--use_cache")
    verbosity = _extract_flag_value(tokens, "--verbosity")
    cache_requests_dict: dict[str, bool] = {}
    if "--cache_requests" in tokens or any(t.startswith("--cache_requests=") for t in tokens):
        cr_val = (_extract_flag_value(tokens, "--cache_requests") or "true").lower()
        if cr_val in ("true", "1", "yes"):
            cache_requests_dict = {"cache_requests": True}
        elif cr_val == "refresh":
            cache_requests_dict = {"rewrite_requests_cache": True}
        elif cr_val == "delete":
            cache_requests_dict = {"delete_requests_cache": True}

    metadata = dict(parsed_ma)
    raw_meta = _extract_flag_value(tokens, "--metadata")
    if raw_meta:
        extra_meta = json.loads(raw_meta) if raw_meta.strip().startswith("{") else simple_parse_args_string(raw_meta)
        if isinstance(extra_meta, dict):
            metadata.update(extra_meta)

    wandb_args = _extract_flag_value(tokens, "--wandb_args")
    trackio_args = _extract_flag_value(tokens, "--trackio_args")
    raw_hub_log = _extract_flag_value(tokens, "--hf_hub_log_args")
    hub_log_args: dict[str, Any] = {"output_path": str(first_output_path)}
    if raw_hub_log:
        parsed_hub = (
            json.loads(raw_hub_log)
            if raw_hub_log.strip().startswith("{")
            else simple_parse_args_string(raw_hub_log)
        )
        if isinstance(parsed_hub, dict):
            hub_log_args.update(parsed_hub)

    return SimpleNamespace(
        model=str(spec.get("model_backend") or "hf"),
        model_args=parsed_ma,
        tasks=[first_task],
        num_fewshot=spec.get("num_fewshot"),
        batch_size=spec.get("batch_size") or "auto",
        max_batch_size=max_batch_size,
        device=spec.get("device"),
        limit=spec.get("limit"),
        samples=None,
        use_cache=use_cache,
        cache_requests=cache_requests_dict,
        check_integrity="--check_integrity" in tokens,
        write_out="--write_out" in tokens,
        log_samples=True,
        output_path=str(first_output_path),
        predict_only="--predict_only" in tokens,
        system_instruction=spec.get("system_instruction"),
        apply_chat_template=apply_ct,
        fewshot_as_multiturn=fewshot_mt,
        include_path=include_path,
        gen_kwargs=gen_kwargs,
        verbosity=verbosity,
        wandb_args=wandb_args,
        trackio_args=trackio_args,
        hf_hub_log_args=hub_log_args,
        seed=_extract_seeds_from_extra_args(tokens),
        trust_remote_code=trust_rc,
        confirm_run_unsafe_code=confirm_unsafe,
        metadata=metadata,
    )


def _validate_supported_worker_options(cfg: Any) -> None:
    """Reject CLI-only external logger/push options rather than silently dropping them in the worker."""
    if getattr(cfg, "wandb_args", None):
        raise ValueError(
            "lm_eval_worker does not support --wandb_args; remove --wandb_args or run a single-task invocation "
            "(issue #1431)"
        )
    if getattr(cfg, "trackio_args", None):
        raise ValueError(
            "lm_eval_worker does not support --trackio_args; remove --trackio_args or run a single-task invocation "
            "(issue #1431)"
        )
    hub_args = getattr(cfg, "hf_hub_log_args", None)
    if isinstance(hub_args, dict) and (
        hub_args.get("push_results_to_hub") or hub_args.get("push_samples_to_hub")
    ):
        raise ValueError(
            "lm_eval_worker does not support Hub pushing via --hf_hub_log_args (issue #1431)"
        )


def _initialize_lm(cfg: Any) -> Any:
    """Instantiate the `lm_eval` LM backend once for reuse across all pending tasks."""
    import lm_eval.api.registry

    try:
        import lm_eval.models  # noqa: F401 - ensures legacy model registries are populated
    except ImportError:
        pass

    model_cls = lm_eval.api.registry.get_model(cfg.model)
    additional_config = {
        "batch_size": cfg.batch_size,
        "max_batch_size": getattr(cfg, "max_batch_size", None),
        "device": cfg.device,
    }
    if isinstance(cfg.model_args, dict):
        return model_cls.create_from_arg_obj(cfg.model_args, additional_config)
    return model_cls.create_from_arg_string(cfg.model_args or "", additional_config)


def _resolve_single_task_spec(task_spec: str, task_manager: Any) -> list[Any]:
    """Resolve one requested task specifier (task name, group, glob, or YAML path) as lm-eval does."""
    if not task_spec.endswith(".yaml") and Path(task_spec).is_dir() and not task_manager.match_tasks([task_spec]):
        from lm_eval.tasks._yaml_loader import load_yaml

        yaml_files = sorted(glob.glob(str(Path(task_spec) / "*.yaml")))
        resolved = [load_yaml(yf, resolve_func=True) for yf in yaml_files]
        if not resolved:
            raise ValueError(f"Tasks not found: {task_spec}")
        return resolved

    if task_spec.endswith(".yaml"):
        from lm_eval.tasks._yaml_loader import load_yaml

        abs_pattern = str(Path(task_spec).absolute())
        matches = [load_yaml(yf, resolve_func=True) for yf in sorted(glob.glob(abs_pattern))]
    else:
        matches = list(task_manager.match_tasks([task_spec]))

    if not matches:
        raise ValueError(f"Tasks not found: {task_spec}")

    deduped: list[Any] = []
    for item in itertools.chain(matches):
        if item not in deduped:
            deduped.append(item)
    return deduped


def _reset_lm_per_task_state(lm: Any) -> None:
    """Reset mutable per-task caches (such as HFLM auto-detected batch sizes) between tasks."""
    bs = getattr(lm, "batch_sizes", None)
    if isinstance(bs, dict):
        bs.clear()


def run_worker_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Execute every pending task in `spec['tasks']` using a single loaded `lm_eval` LM instance."""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    task_items = list(spec.get("tasks") or ())
    if not task_items:
        return {"completed_tasks": [], "model_loads": 0}

    from lm_eval import simple_evaluate
    from lm_eval.loggers import EvaluationTracker
    from lm_eval.tasks import TaskManager

    try:
        from lm_eval.utils import setup_logging

        setup_logging()
    except ImportError:
        pass

    from .capability import (
        _extract_lm_eval_model_args_base_url_secrets,
        _sanitize_lm_eval_model_args_base_url,
        _scrub_lm_eval_raw_results_file,
        build_normalized_lm_eval_record,
        latest_record,
        results_files,
        validate_requested_cap,
    )

    first_item = task_items[0]
    first_dir = Path(first_item["task_dir"])
    cfg = _parse_lm_eval_config(
        list(spec.get("lm_eval_base_argv") or ()),
        str(first_item["task"]),
        first_dir / "lm_eval_results.json",
        spec,
    )
    _validate_supported_worker_options(cfg)

    seeds = getattr(cfg, "seed", None)
    random_seed = seeds[0] if seeds else None
    numpy_seed = seeds[1] if seeds and len(seeds) > 1 else None
    torch_seed = seeds[2] if seeds and len(seeds) > 2 else None
    fewshot_seed = seeds[3] if seeds and len(seeds) > 3 else None

    # Seed Python / NumPy / Torch BEFORE model construction so initialization RNG matches `python -m lm_eval`.
    _apply_initial_seeds(list(seeds) if isinstance(seeds, (list, tuple)) else None)

    lm = _initialize_lm(cfg)
    safe_metadata = _sanitize_lm_eval_model_args_base_url(getattr(cfg, "metadata", None) or {})
    task_manager = TaskManager(
        include_path=getattr(cfg, "include_path", None),
        metadata=safe_metadata,
    )

    cache_req = getattr(cfg, "cache_requests", None) or {}
    completed: list[str] = []
    total = len(task_items)
    provider = spec.get("provider")
    base_url_secrets = list(dict.fromkeys([
        *_extract_lm_eval_model_args_base_url_secrets(spec.get("model_args")),
        *_extract_lm_eval_model_args_base_url_secrets(spec.get("effective_model_args")),
        *_extract_lm_eval_model_args_base_url_secrets(cfg.model_args),
    ]))

    for idx, item in enumerate(task_items, start=1):
        task_name = str(item["task"])
        task_dir = Path(item["task_dir"])
        clean_task_dir(task_dir)
        task_dir.mkdir(parents=True, exist_ok=True)

        _reset_lm_per_task_state(lm)

        results_path = task_dir / "lm_eval_results.json"
        tracker_kwargs = dict(getattr(cfg, "hf_hub_log_args", None) or {})
        tracker_kwargs["output_path"] = str(results_path)
        if os.environ.get("HF_TOKEN"):
            tracker_kwargs["token"] = os.environ["HF_TOKEN"]
        tracker = EvaluationTracker(**tracker_kwargs)

        resolved_tasks = _resolve_single_task_spec(task_name, task_manager)
        safe_model_args = _sanitize_lm_eval_model_args_base_url(cfg.model_args)
        eval_kwargs: dict[str, Any] = dict(
            model=lm,
            model_args=safe_model_args,
            tasks=resolved_tasks,
            num_fewshot=cfg.num_fewshot,
            batch_size=cfg.batch_size,
            max_batch_size=getattr(cfg, "max_batch_size", None),
            device=cfg.device,
            use_cache=getattr(cfg, "use_cache", None),
            cache_requests=cache_req.get("cache_requests", False),
            rewrite_requests_cache=cache_req.get("rewrite_requests_cache", False),
            delete_requests_cache=cache_req.get("delete_requests_cache", False),
            limit=cfg.limit,
            samples=getattr(cfg, "samples", None),
            check_integrity=getattr(cfg, "check_integrity", False),
            write_out=getattr(cfg, "write_out", False),
            log_samples=True,
            evaluation_tracker=tracker,
            system_instruction=cfg.system_instruction,
            apply_chat_template=cfg.apply_chat_template,
            fewshot_as_multiturn=cfg.fewshot_as_multiturn,
            gen_kwargs=cfg.gen_kwargs or None,
            task_manager=task_manager,
            verbosity=getattr(cfg, "verbosity", None),
            predict_only=getattr(cfg, "predict_only", False),
            random_seed=random_seed,
            numpy_random_seed=numpy_seed,
            torch_random_seed=torch_seed,
            fewshot_random_seed=fewshot_seed,
            confirm_run_unsafe_code=getattr(cfg, "confirm_run_unsafe_code", False),
            metadata=safe_metadata,
        )
        sig = inspect.signature(simple_evaluate)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        call_kwargs = eval_kwargs if accepts_var_kw else {
            k: v for k, v in eval_kwargs.items() if k in sig.parameters
        }

        with _capture_task_diagnostics() as (out_buf, err_buf):
            results = simple_evaluate(**call_kwargs)
        task_stdout = out_buf.getvalue()
        task_stderr = err_buf.getvalue()

        if results is None:
            is_primary_rank = (
                getattr(lm, "rank", 0) == 0 and int(os.environ.get("LOCAL_RANK", "0")) == 0
            )
            if is_primary_rank:
                raise RuntimeError(
                    f"simple_evaluate returned None on primary rank for task {task_name!r} (issue #1431)"
                )
            continue

        # Restore canonical backend & model_args identity (simple_evaluate stamps `CUSTOM`/class name when
        # given a pre-initialized LM object; keeping `cfg.model` preserves schema parity with `python -m lm_eval`).
        results.setdefault("config", {})
        results["config"]["model"] = cfg.model
        results["config"]["model_args"] = safe_model_args
        if hasattr(tracker, "general_config_tracker"):
            tracker.general_config_tracker.model_source = cfg.model

        # Save raw results before requested_cap validation so forensic output matches direct CLI behavior,
        # while normalized.json and task_checkpoint.json remain unwritten on cap failure (fail-closed).
        samples = results.pop("samples", None)
        tracker.save_results_aggregated(results=results, samples=samples)
        if samples:
            for tn in (results.get("configs") or ()):
                if tn in samples:
                    tracker.save_results_samples(task_name=tn, samples=samples[tn])

        written = list(results_files(task_dir).keys())
        if not written:
            raise FileNotFoundError(
                f"lm_eval_worker wrote no results JSON under {task_dir} for task {task_name!r} (issue #1431)"
            )
        chosen = latest_record(written)
        raw = json.loads(chosen.read_text(encoding="utf-8"))
        if provider is not None or base_url_secrets:
            _scrub_lm_eval_raw_results_file(
                chosen,
                raw,
                env=os.environ,
                extra_secrets=base_url_secrets,
            )
        validate_requested_cap(
            raw,
            requested_cap=spec.get("requested_cap"),
            model_backend=str(spec.get("model_backend") or "hf"),
            results_location=str(chosen),
        )
        sample_logs = sorted(p.relative_to(task_dir).as_posix() for p in results_files(task_dir, "samples_*.jsonl"))

        normalized = build_normalized_lm_eval_record(
            raw=raw,
            out_dir=task_dir,
            chosen=chosen,
            sample_logs_written=sample_logs,
            tasks=[task_name],
            model_path=str(spec["model_path"]),
            model_backend=str(spec.get("model_backend") or "hf"),
            model_args=spec.get("model_args"),
            prompt_format="chat_template" if cfg.apply_chat_template else "raw",
            revision=spec.get("revision"),
            visible_card=spec.get("visible_card"),
            effective_ct_kwargs=spec.get("chat_template_kwargs"),
            effective_effort=spec.get("reasoning_effort"),
            effective_sys=spec.get("system_instruction"),
            num_fewshot=spec.get("num_fewshot"),
            thinking_mode=spec.get("thinking_mode"),
            requested_cap=spec.get("requested_cap"),
            provider=provider,
            eval_profile=spec.get("eval_profile"),
            vllm_determinism=spec.get("vllm_determinism"),
            lm_eval_version=str(spec.get("lm_eval_version") or "unknown"),
            stdout=task_stdout,
            stderr=task_stderr,
            returncode=0,
            env=os.environ if provider is not None else None,
        )
        normalized["execution_path"] = "worker"
        manifest_mod.write_json(task_dir / "normalized.json", normalized, ensure_ascii=False, indent=2)

        api_fail = normalized.get("api_failures")
        api_had_errors = isinstance(api_fail, dict) and bool(api_fail.get("detected"))

        fp = item.get("fingerprint")
        conds = item.get("conditions")
        if isinstance(fp, str) and isinstance(conds, dict) and not api_had_errors:
            saved = save_task_checkpoint(
                task_dir,
                task=task_name,
                fingerprint=fp,
                conditions=conds,
                normalized=normalized,
            )
            if saved is None:
                raise RuntimeError(
                    f"failed to persist verified task checkpoint for {task_name!r} under {task_dir} "
                    "(missing/incomplete sample logs or unverifiable dataset signature; issue #1431)"
                )

        completed.append(task_name)
        print(f"[lm-eval-worker] completed task {idx}/{total}: {task_name}", flush=True)

    return {"completed_tasks": completed, "model_loads": 1}


def main(argv: list[str] | None = None) -> int:
    _install_parent_death_and_signal_guards()
    parser = argparse.ArgumentParser(description="Persistent single-load lm-eval task worker (issue #1431)")
    parser.add_argument("--spec", required=True, help="Path to worker JSON specification file")
    args = parser.parse_args(argv)
    spec_path = Path(args.spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    run_worker_spec(spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
