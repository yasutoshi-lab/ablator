"""Launch and verify a vLLM OpenAI-compatible server from a run's recorded provenance and weights (issue #619).

``ablator agentic`` runs an evaluation harness against an external OpenAI-compatible endpoint. To pair ``--side base``
and ``--side edited`` cleanly on the model card, both sides must run with matching server flags, ``--side base`` must
pin the exact base commit that produced the edited artifact, and the recorded ``server_args`` must match the arguments
actually passed to vLLM.

``ablator serve --run-dir <RUN_DIR> --side base|edited`` reads the pinned base model + commit (for ``base``) or the
verified saved/exported BF16 weights directory + content digest (for ``edited``) directly from ``manifest.yaml``,
enforces the BF16 policy and guards against conflicting flags, starts ``vllm serve``, verifies the live server via
``/v1/models`` (plus process identity), and writes a server record JSON compatible with
``ablator agentic --server-record``.
"""

from __future__ import annotations

import copy
import fcntl
import importlib.metadata
import importlib.util
import ipaddress
import json
import os
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from . import artifacts as artifacts_mod
from . import backend as backend_mod
from . import manifest as manifest_mod
from . import vendor as vendor_mod
from . import vllm_determinism as vllm_det_mod

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_READY_TIMEOUT = 1800.0
BF16_DTYPE = "bfloat16"
ALLOWED_BF16_VALUES = frozenset({"bfloat16", "bf16"})
VALID_SIDES = ("base", "edited")

# Flags owned by `ablator serve` rather than arbitrary user passthrough args, so the recorded flags, the live endpoint
# probe, and the weights loaded by vLLM cannot silently diverge.
FORBIDDEN_EXTRA_FLAGS = frozenset({"--model", "-m", "--host", "--port", "--served-model-name", "--hf-config-path"})
SECRET_EXTRA_FLAGS = {
    "--api-key": "VLLM_API_KEY",
    "--hf-token": "HF_TOKEN",
}
UNSUPPORTED_TRANSPORT_FLAGS = frozenset({"--ssl-keyfile", "--ssl-certfile", "--ssl-ca-certs", "--uds"})
QUANTIZATION_FLAGS = frozenset({"--quantization", "-q"})
ALLOWED_LOAD_FORMATS = frozenset({"auto", "safetensors", "pt", "fastsafetensors", "npcache", "runai_streamer"})
REVISION_EXTRA_FLAGS = frozenset({"--revision", "--tokenizer-revision"})
# Immutable git commit hash (matching vendor.py and llama_cpp/convert.py): mutable branches, tags, and short hashes
# are refused so `--side base` cannot drift from the weights that produced the edited artifact.
FULL_COMMIT = re.compile(r"[0-9a-f]{40}")

# Direct HTTP opener bypassing proxy environment variables when probing a local vLLM server.
_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class SideTarget:
    """What ``manifest.yaml`` resolves for ``--side base`` or ``--side edited``."""

    side: str
    run_dir: Path
    model: str
    revision: str | None
    is_local: bool
    source_repo: str
    source_revision: str | None
    weights_dir: Path | None
    resolved_from: str
    verified_fingerprint: dict[str, tuple[int, int, int, int]] | None = None


@dataclass
class LaunchPlan:
    """The fully validated vLLM launch command, recorded flags, and engine metadata."""

    target: SideTarget
    argv: list[str]
    server_args: list[str]
    host: str
    port: int
    served_model_name: str
    endpoint: str
    engine_info: dict[str, Any]
    is_local_env: bool = True
    eval_profile: dict[str, Any] | None = None
    env: dict[str, str] = field(default_factory=dict)
    deterministic_audit: bool = False
    language_model_only: bool = False
    vlm_recommendation: str | None = None
    batch_invariant: dict[str, Any] | None = None
    prefix_cache_guard: dict[str, Any] | None = None

    def record(
        self,
        proc: Any = None,
        *,
        verified_model: dict[str, Any] | None = None,
        live_version: str | None = None,
        start_ticks: int | None = None,
        smoke_check: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the server record JSON read by ``ablator agentic --server-record``."""
        pid = getattr(proc, "pid", None)
        if pid is not None and start_ticks is None:
            start_ticks = process_started_at(pid)
        version = live_version or self.engine_info.get("version")
        rec: dict[str, Any] = {
            "engine": "vllm",
            "version": version,
            "commit": self.engine_info.get("commit"),
            "gpu_archs": self.engine_info.get("gpu_archs"),
            "gguf": None,
            "model": self.target.model,
            "served_model_name": self.served_model_name,
            "side": self.target.side,
            "run_dir": str(self.target.run_dir),
            "source": {
                "repo": self.target.source_repo,
                "revision": self.target.source_revision,
            },
            "process": {"pid": pid, "start_ticks": start_ticks} if pid is not None else None,
            "endpoint": self.endpoint,
            "server_args": shlex.join(self.server_args),
            "determinism": vllm_det_mod.inspect_vllm_cli_args(self.server_args),
            "deterministic_audit": self.deterministic_audit,
            "launch_parameters": {
                "max_model_len": _flag_int(self.server_args, "--max-model-len"),
                "max_num_seqs": _flag_int(self.server_args, "--max-num-seqs"),
                "max_num_batched_tokens": _flag_int(self.server_args, "--max-num-batched-tokens"),
                "gpu_memory_utilization": _flag_float(self.server_args, "--gpu-memory-utilization"),
                "kv_cache_dtype": _extract_flag_value(self.server_args, "--kv-cache-dtype"),
                "seed": _flag_int(self.server_args, "--seed"),
                "language_model_only": "--language-model-only" in self.server_args,
            },
        }
        if verified_model is not None:
            rec["verified_models"] = verified_model
        if self.eval_profile is not None:
            rec["eval_profile"] = copy.deepcopy(self.eval_profile)
        if self.env:
            rec["env"] = dict(self.env)
        if self.vlm_recommendation is not None:
            rec["vlm_recommendation"] = self.vlm_recommendation
        if self.batch_invariant is not None:
            rec["batch_invariant"] = copy.deepcopy(self.batch_invariant)
        if self.prefix_cache_guard is not None:
            rec["prefix_cache_thrashing_guard"] = copy.deepcopy(self.prefix_cache_guard)
        if smoke_check is not None:
            rec["smoke_check"] = copy.deepcopy(smoke_check)
        return rec


def normalize_host(host: str) -> str:
    """Normalize a bind host (stripping optional IPv6 brackets and surrounding whitespace)."""
    if not isinstance(host, str):
        raise ValueError(f"--host must be a string, got {host!r}")  # noqa: TRY004
    text = host.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text or any(ch.isspace() for ch in text):
        raise ValueError(f"--host must be a non-empty host address without whitespace, got {host!r}")
    return text


def validate_port(port: int) -> int:
    """Validate a TCP port number in 1..65535."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"--port must be an integer from 1 to 65535, got {port!r}")
    return port


def probe_base_url(host: str, port: int) -> str:
    """Local HTTP origin reaching a server bound to ``host:port`` (loopback for wildcard binds, brackets for IPv6)."""
    norm = normalize_host(host)
    if norm in ("", "0.0.0.0"):
        target = "127.0.0.1"
    elif norm == "::":
        target = "::1"
    else:
        target = norm
    if ":" in target and not target.startswith("["):
        target = f"[{target}]"
    return f"http://{target}:{port}"


def process_started_at(pid: int | None, proc_root: Path = Path("/proc")) -> int | None:
    """Clock tick process ``pid`` started at (field 22 of ``/proc/<pid>/stat``), or None if unavailable."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        stat = (proc_root / str(pid) / "stat").read_text(encoding="utf-8")
        return int(stat[stat.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError, TypeError):
        return None


def _hf_hub_cache_dirs(download_dir: str | Path | None = None) -> list[Path]:
    """Candidate local Hugging Face Hub cache directories (honoring --download-dir and HF env vars at runtime)."""
    dirs: list[Path] = []
    if download_dir is not None and str(download_dir).strip():
        dirs.append(Path(download_dir).expanduser())
    for env_var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(env_var)
        if val and val.strip():
            dirs.append(Path(val).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home and hf_home.strip():
        dirs.append(Path(hf_home).expanduser() / "hub")
    else:
        dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _find_cached_hub_config(
    model: str,
    revision: str,
    *,
    download_dir: str | Path | None = None,
) -> Path | None:
    """Locate cached ``config.json`` for Hub ``model`` at pinned ``revision``, or None if not cached locally."""
    cache_name = "models--" + model.strip("/").replace("/", "--")
    for cache_root in _hf_hub_cache_dirs(download_dir):
        candidate = cache_root / cache_name / "snapshots" / revision / "config.json"
        if candidate.is_file():
            return candidate
    return None


def _find_quantization_in_config(obj: Any, prefix: str = "") -> str | None:
    """Return the first dotted path declaring quantization in a HF config dict, or None if unquantized."""
    if not isinstance(obj, dict):
        return None
    for key in ("quantization_config", "quantization"):
        val = obj.get(key)
        if val not in (None, False, "", {}, []):
            return f"{prefix}{key}"
    for key, val in obj.items():
        if isinstance(val, dict) and (key.endswith("_config") or key in ("text_config", "vision_config", "llm_config")):
            found = _find_quantization_in_config(val, prefix=f"{prefix}{key}.")
            if found is not None:
                return found
    return None


def _validate_unquantized_config_file(config_path: Path) -> None:
    """Verify a checkpoint's ``config.json`` declares no quantization configuration."""
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read checkpoint config {config_path}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError(f"checkpoint config {config_path} is not a JSON object")  # noqa: TRY004
    q_key = _find_quantization_in_config(data)
    if q_key is not None:
        raise ValueError(
            f"checkpoint config {config_path} sets {q_key}, which causes vLLM to load quantized weights "
            f"and violates the BF16 policy"
        )


def _validate_hf_overrides(raw: str, *, context: str) -> None:
    """Refuse ``--hf-overrides`` JSON that introduces quantization or overrides dtype away from BF16."""
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{context} has invalid JSON for --hf-overrides: {exc}") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"{context} --hf-overrides must be a JSON object")  # noqa: TRY004
    q_key = _find_quantization_in_config(parsed)
    if q_key is not None:
        raise ValueError(
            f"{context} --hf-overrides sets {q_key}, which violates the BF16 no-quantization policy"
        )
    for dtype_key in ("dtype", "torch_dtype"):
        val = parsed.get(dtype_key)
        if val is not None and str(val).strip().lower() not in ALLOWED_BF16_VALUES:
            raise ValueError(
                f"{context} --hf-overrides sets non-BF16 {dtype_key}={val!r}; only {BF16_DTYPE} is allowed"
            )


def _extract_flag_value(args: list[str], name: str) -> str | None:
    val: str | None = None
    for idx, arg in enumerate(args):
        if arg == name and idx + 1 < len(args):
            val = args[idx + 1]
        elif arg.startswith(name + "="):
            val = arg.split("=", 1)[1]
    return val


def dir_fingerprint(path: Path) -> dict[str, tuple[int, int, int, int]]:
    """Fast filesystem fingerprint of every regular file in ``path`` (for TOCTOU detection during load)."""
    out: dict[str, tuple[int, int, int, int]] = {}
    for entry in sorted(Path(path).iterdir()):
        if entry.is_file():
            st = entry.stat()
            out[entry.name] = (st.st_size, st.st_ino, st.st_dev, st.st_mtime_ns)
    return out


def _latest_merged_write(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Latest successful non-adapter ``save`` or ``export`` event in ``manifest``."""
    for event in reversed(manifest.get("events") or []):
        details = event.get("details") or {}
        if (
            event.get("event") in ("save", "export")
            and event.get("status") == "ok"
            and details.get("format") != "adapter"
        ):
            return event
    return None


def _resolve_edited_dir(run_dir: Path, writer_details: dict[str, Any]) -> Path:
    """Resolve the saved/exported edited weights directory for ``run_dir``."""
    default_dir = run_dir / "artifacts"
    recorded_raw = writer_details.get("path")
    if isinstance(recorded_raw, str) and recorded_raw.strip():
        recorded = Path(recorded_raw)
        if recorded.is_dir():
            return recorded.resolve()
        # Handle a run dir moved or invoked from a different working directory when the write targeted `artifacts/`.
        if recorded.name == "artifacts" and default_dir.is_dir():
            return default_dir.resolve()
        raise ValueError(
            f"edited weights directory recorded by manifest ({recorded}) does not exist; "
            "re-export or check the run directory"
        )
    if default_dir.is_dir():
        return default_dir.resolve()
    raise ValueError(
        f"edited weights directory {default_dir} does not exist; save or export the edited model first"
    )


def resolve_side(run_dir: Path | str, side: str, *, verify_hashes: bool = True) -> SideTarget:
    """Resolve the model, pinned revision, or edited weights directory from ``<run_dir>/manifest.yaml``."""
    if side not in VALID_SIDES:
        raise ValueError(f"--side must be one of {VALID_SIDES}, got {side!r}")
    resolved_run = Path(run_dir).resolve()
    manifest_path = resolved_run / manifest_mod.MANIFEST_NAME
    if not manifest_path.is_file():
        raise ValueError(
            f"{resolved_run} has no {manifest_mod.MANIFEST_NAME}; record the model first with "
            f"`ablator provenance --model <model> --run-dir {resolved_run}`"
        )
    manifest = manifest_mod.load(resolved_run)
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} is not a valid YAML mapping")  # noqa: TRY004

    if side == "base":
        return _resolve_base_side(resolved_run, manifest)
    return _resolve_edited_side(resolved_run, manifest, verify_hashes=verify_hashes)


def _resolve_base_side(run_dir: Path, manifest: dict[str, Any]) -> SideTarget:
    writer = _latest_merged_write(manifest)
    writer_details = (writer.get("details") or {}) if writer is not None else {}
    provenance = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
    edit_block = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}

    if writer_details.get("model"):
        model = str(writer_details["model"])
        raw_rev = writer_details.get("resolved_revision")
        resolved_from = f"{writer.get('event')} event"
    elif writer_details.get("read_from"):
        raise ValueError(
            f"{run_dir / manifest_mod.MANIFEST_NAME} recorded only read_from ({writer_details['read_from']!r}) "
            "without a verified base model/revision on the artifact writer; cannot pin --side base safely"
        )
    else:
        if edit_block.get("model"):
            model = str(edit_block["model"])
            raw_rev = edit_block.get("resolved_revision")
            resolved_from = "manifest edit block"
        else:
            raw_model = manifest.get("model") or provenance.get("source")
            model = str(raw_model) if raw_model else ""
            raw_rev = (
                provenance.get("resolved_revision")
                if "resolved_revision" in provenance
                else provenance.get("revision")
            )
            resolved_from = "manifest provenance"

    model = model.strip()
    if not model:
        raise ValueError(
            f"{run_dir / manifest_mod.MANIFEST_NAME} names no base model; run "
            f"`ablator provenance --model <model> --run-dir {run_dir}` first"
        )

    rev_str = str(raw_rev).strip() if raw_rev is not None else ""
    if rev_str == "local":
        local_dir = Path(model).expanduser()
        if not local_dir.is_dir():
            raise ValueError(
                f"manifest.yaml names local base model {model!r} (resolved_revision='local'), "
                "but that directory does not exist"
            )
        resolved_dir = local_dir.resolve()
        fp_before = dir_fingerprint(resolved_dir)
        cfg_path = resolved_dir / "config.json"
        if not cfg_path.is_file():
            raise ValueError(f"local base model {resolved_dir} has no config.json to verify unquantized BF16 weights")
        _validate_unquantized_config_file(cfg_path)
        fp_after = dir_fingerprint(resolved_dir)
        if fp_after != fp_before:
            raise ValueError(f"local base model directory {resolved_dir} changed while being verified; try again")
        return SideTarget(
            side="base",
            run_dir=run_dir,
            model=str(resolved_dir),
            revision=None,
            is_local=True,
            source_repo=str(resolved_dir),
            source_revision="local",
            weights_dir=resolved_dir,
            resolved_from=resolved_from,
            verified_fingerprint=fp_after,
        )

    if not rev_str or rev_str.lower() == "unknown":
        raise ValueError(
            f"{run_dir / manifest_mod.MANIFEST_NAME} names no pinned base revision for {model!r}; run "
            f"`ablator provenance --model {model} --run-dir {run_dir}` so --side base pins the exact commit"
        )

    if not FULL_COMMIT.fullmatch(rev_str):
        raise ValueError(
            f"{run_dir / manifest_mod.MANIFEST_NAME} names base revision {rev_str!r} for {model!r}, which is not "
            "an immutable 40-character commit SHA (branches, tags, and short hashes can drift); run "
            f"`ablator provenance --model {model} --run-dir {run_dir}` to pin the resolved commit"
        )

    prov_q = _find_quantization_in_config(provenance)
    if prov_q is not None:
        raise ValueError(
            f"{run_dir / manifest_mod.MANIFEST_NAME} provenance records {prov_q}, which violates the BF16 policy"
        )
    prov_dtype = provenance.get("dtype")
    if isinstance(prov_dtype, str) and prov_dtype.strip():
        norm_dtype = prov_dtype.strip().lower().removeprefix("torch.")
        if norm_dtype not in ALLOWED_BF16_VALUES:
            raise ValueError(
                f"{run_dir / manifest_mod.MANIFEST_NAME} provenance records non-BF16 dtype {prov_dtype!r}; "
                f"`ablator serve` enforces {BF16_DTYPE}"
            )
    cached_cfg = _find_cached_hub_config(model, rev_str)
    if cached_cfg is not None:
        _validate_unquantized_config_file(cached_cfg)

    return SideTarget(
        side="base",
        run_dir=run_dir,
        model=model,
        revision=rev_str,
        is_local=False,
        source_repo=model,
        source_revision=rev_str,
        weights_dir=None,
        resolved_from=resolved_from,
    )


def _resolve_edited_side(run_dir: Path, manifest: dict[str, Any], *, verify_hashes: bool = True) -> SideTarget:
    failed_after = artifacts_mod.failed_write_after_record(manifest)
    if failed_after:
        raise ValueError(
            f"a {failed_after.get('event')} failed at {failed_after.get('time')} after the last recorded artifact, "
            "so the edited weights directory cannot be served as a finished artifact"
        )
    stale = artifacts_mod.stale_artifact_reason(manifest)
    if stale:
        raise ValueError(f"edited weights are stale: {stale}")

    writer = _latest_merged_write(manifest)
    if writer is None:
        raise ValueError(
            f"{run_dir / manifest_mod.MANIFEST_NAME} has no successful merged save or export event; "
            "save or export the edited BF16 weights before serving --side edited"
        )
    details = writer.get("details") or {}
    weights_dir = _resolve_edited_dir(run_dir, details)

    recorded_sizes = dict(details.get("sizes") or {})
    recorded_hashes = dict(details.get("hashes") or {})
    if not recorded_hashes:
        raise ValueError(
            f"{run_dir / manifest_mod.MANIFEST_NAME}'s latest {writer.get('event')} event recorded no content "
            f"hashes for {weights_dir}; re-save or re-export the edited weights so `ablator serve` can verify "
            "and attribute their content"
        )
    fp_before = dir_fingerprint(weights_dir)
    check = artifacts_mod.verify_artifact(
        weights_dir,
        expected=recorded_sizes or None,
        expected_hashes=(recorded_hashes if verify_hashes else None),
    )
    if not check["ok"]:
        raise ValueError(_format_artifact_failure(check))
    _validate_unquantized_config_file(weights_dir / "config.json")
    unnamed = sorted(p.name for p in weights_dir.iterdir() if p.is_file() and p.name not in recorded_hashes)
    if unnamed:
        raise ValueError(
            f"edited weights directory {weights_dir} contains files not recorded by the "
            f"{writer.get('event')} event: {', '.join(unnamed)}"
        )
    digest = artifacts_mod.content_digest(recorded_hashes)
    fp_after = dir_fingerprint(weights_dir)
    if fp_after != fp_before:
        raise ValueError(f"edited weights directory {weights_dir} changed while being verified; try again")

    return SideTarget(
        side="edited",
        run_dir=run_dir,
        model=str(weights_dir),
        revision=None,
        is_local=True,
        source_repo=str(weights_dir),
        source_revision=digest,
        weights_dir=weights_dir,
        resolved_from=f"{writer.get('event')} event",
        verified_fingerprint=fp_after,
    )


def _split_flag(token: str) -> tuple[str, str | None, bool]:
    """Return ``(flag_name, attached_value, has_attached_value)`` for a CLI token."""
    if token.startswith("--") and "=" in token:
        name, value = token.split("=", 1)
        return name, value, True
    if token.startswith("-") and not token.startswith("--") and len(token) > 2:
        # Short attached form like `-mfoo`, `-m=foo`, `-qfp8`, `-q=fp8`.
        short = token[:2]
        if short in ("-m", "-q"):
            rest = token[2:].removeprefix("=")
            return short, rest, True
    return token, None, False


def validate_vllm_extra_args(extra_args: list[str], target: SideTarget) -> list[str]:
    """Validate user-supplied vLLM flags against managed flags and the BF16 policy.

    Returns the sanitized extra flags in their original order, deduplicating matching ``--dtype bfloat16`` and
    (for Hub base) matching ``--revision`` / ``--tokenizer-revision`` while refusing any conflicting, shadowed,
    quantization, or non-BF16 flag.
    """
    tokens = [str(t) for t in extra_args]
    if not tokens:
        return []
    if tokens[0] == "--" or not tokens[0].startswith("-"):
        raise ValueError(
            f"unexpected positional argument {tokens[0]!r} in vLLM args; the model is chosen from "
            "--run-dir and --side"
        )

    kept: list[str] = []
    seen_max_model_len: str | None = None
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            raise ValueError("unexpected '--' inside vLLM args; pass only option flags after '--'")
        name, attached, has_attached = _split_flag(tok)

        if name in SECRET_EXTRA_FLAGS:
            env_var = SECRET_EXTRA_FLAGS[name]
            raise ValueError(
                f"{name} is refused in vLLM args so credentials are never printed or persisted in server records; "
                f"set the {env_var} environment variable instead"
            )

        if name in UNSUPPORTED_TRANSPORT_FLAGS:
            raise ValueError(
                f"{name} is not supported by `ablator serve`; the launcher manages local HTTP endpoints on "
                "--host and --port"
            )

        if name in FORBIDDEN_EXTRA_FLAGS:
            if name in ("--model", "-m", "--hf-config-path"):
                raise ValueError(
                    f"conflicting {name} in vLLM args; `ablator serve` chooses the model ({target.model!r}) "
                    "and its config from --run-dir and --side"
                )
            raise ValueError(
                f"conflicting {name} in vLLM args; pass {name} directly to `ablator serve` instead"
            )

        if name in QUANTIZATION_FLAGS:
            raise ValueError(
                f"{name} is refused by `ablator serve`: quantization violates the BF16 policy and measures a "
                "different model than the saved weights"
            )

        if name == "--load-format":
            if has_attached:
                lf_val = attached
                lf_tokens = [tok]
                step = 1
            else:
                if idx + 1 >= len(tokens):
                    raise ValueError("--load-format requires a value")
                lf_val = tokens[idx + 1]
                lf_tokens = [tok, lf_val]
                step = 2
            if lf_val is None or lf_val.strip().lower() not in ALLOWED_LOAD_FORMATS:
                raise ValueError(
                    f"--load-format {lf_val!r} is refused by `ablator serve` (allowed: "
                    f"{', '.join(sorted(ALLOWED_LOAD_FORMATS))}); dummy or quantized formats do not load the "
                    "recorded BF16 checkpoint"
                )
            kept.extend(lf_tokens)
            idx += step
            continue

        if name == "--hf-overrides":
            if has_attached:
                ov_val = attached
                ov_tokens = [tok]
                step = 1
            else:
                if idx + 1 >= len(tokens):
                    raise ValueError("--hf-overrides requires a JSON object value")
                ov_val = tokens[idx + 1]
                ov_tokens = [tok, ov_val]
                step = 2
            _validate_hf_overrides(str(ov_val), context="vLLM args")
            kept.extend(ov_tokens)
            idx += step
            continue

        if name == "--dtype":
            if has_attached:
                value = attached
                step = 1
            else:
                if idx + 1 >= len(tokens):
                    raise ValueError("--dtype requires a value (only bfloat16 is allowed)")
                value = tokens[idx + 1]
                step = 2
            if value is None or value.strip().lower() not in ALLOWED_BF16_VALUES:
                raise ValueError(
                    f"non-BF16 --dtype {value!r} is refused; `ablator serve` enforces --dtype {BF16_DTYPE}"
                )
            # Deduplicate matching BF16 request since `ablator serve` always passes `--dtype bfloat16`.
            idx += step
            continue

        if name in REVISION_EXTRA_FLAGS:
            if has_attached:
                value = attached
                step = 1
            else:
                if idx + 1 >= len(tokens):
                    raise ValueError(f"{name} requires a value")
                value = tokens[idx + 1]
                step = 2
            if target.revision is None:
                raise ValueError(
                    f"{name} cannot be passed for --side {target.side} (local weights have no git revision)"
                )
            if value != target.revision:
                raise ValueError(
                    f"conflicting {name} {value!r}; manifest.yaml pins {target.revision!r} for {target.model!r}"
                )
            # Deduplicate matching revision since `ablator serve` emits both `--revision` and `--tokenizer-revision`.
            idx += step
            continue

        if name == "--max-model-len":
            if has_attached:
                ml_val = attached
                ml_tokens = [tok]
                step = 1
            else:
                if idx + 1 >= len(tokens):
                    raise ValueError("--max-model-len requires a positive integer value")
                ml_val = tokens[idx + 1]
                ml_tokens = [tok, ml_val]
                step = 2
            try:
                parsed_ml = int(str(ml_val))
            except ValueError:
                raise ValueError(f"--max-model-len must be a positive integer, got {ml_val!r}") from None
            if parsed_ml <= 0:
                raise ValueError(f"--max-model-len must be a positive integer, got {ml_val!r}")
            if seen_max_model_len is not None and seen_max_model_len != str(parsed_ml):
                raise ValueError(
                    f"conflicting duplicate --max-model-len values ({seen_max_model_len} vs {parsed_ml})"
                )
            seen_max_model_len = str(parsed_ml)
            kept.extend(ml_tokens)
            idx += step
            continue

        norm_name = name.replace("_", "-")
        if norm_name in (
            "--enable-flashinfer-autotune",
            "--no-enable-flashinfer-autotune",
            "--disable-flashinfer-autotune",
            "--enable-prefix-caching",
            "--no-enable-prefix-caching",
            "--disable-prefix-caching",
            "--kernel-config.no-enable-flashinfer-autotune",
        ):
            if has_attached:
                raise ValueError(
                    f"vLLM boolean flag {name} does not accept an attached value ({tok!r}); "
                    "pass the --enable-* or --no-enable-* form without '=value'"
                )
            kept.append(tok)
            idx += 1
            continue

        if norm_name == "--kernel-config.enable-flashinfer-autotune":
            if has_attached and vllm_det_mod._parse_bool_value(attached) is None:
                raise ValueError(f"{name} requires a boolean value (true/false), got {attached!r}")
            kept.append(tok)
            idx += 1
            continue

        if norm_name == "--kernel-config":
            if has_attached:
                kc_val = attached
                kc_tokens = [tok]
                step = 1
            else:
                if idx + 1 >= len(tokens):
                    raise ValueError("--kernel-config requires a JSON object value")
                kc_val = tokens[idx + 1]
                kc_tokens = [tok, kc_val]
                step = 2
            try:
                kc_parsed = json.loads(str(kc_val))
            except ValueError as exc:
                raise ValueError(f"vLLM args has invalid JSON for --kernel-config: {exc}") from None
            if not isinstance(kc_parsed, dict):
                raise ValueError("vLLM args --kernel-config must be a JSON object")
            if "enable_flashinfer_autotune" in kc_parsed and kc_parsed["enable_flashinfer_autotune"] is not None:
                if vllm_det_mod._parse_bool_value(kc_parsed["enable_flashinfer_autotune"]) is None:
                    raise ValueError(
                        f"vLLM args --kernel-config enable_flashinfer_autotune must be boolean, "
                        f"got {kc_parsed['enable_flashinfer_autotune']!r}"
                    )
            kept.extend(kc_tokens)
            idx += step
            continue

        kept.append(tok)
        idx += 1

    det = vllm_det_mod.inspect_vllm_cli_args(kept)
    if det["flashinfer_autotune"].get("conflict"):
        raise ValueError(det["flashinfer_autotune"]["conflict"])

    return kept


def _in_same_env(executable: Path) -> bool:
    try:
        return executable.parent.resolve() == Path(sys.executable).parent.resolve()
    except OSError:
        return False


def _has_vllm_cli_module() -> bool:
    if importlib.util.find_spec("vllm") is None:
        return False
    try:
        return importlib.util.find_spec("vllm.entrypoints.cli.main") is not None
    except (ImportError, ValueError):
        return False


def resolve_vllm_command(
    vllm_bin: str | Path | None = None,
    *,
    require_present: bool = True,
) -> tuple[list[str], bool]:
    """Resolve the argv prefix for ``vllm serve`` and whether it belongs to the current Python environment."""
    if vllm_bin is not None:
        candidate = Path(vllm_bin).expanduser()
        if require_present:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved = candidate.resolve()
                return [str(resolved), "serve"], _in_same_env(resolved)
            found = shutil.which(str(vllm_bin))
            if found:
                resolved = Path(found).resolve()
                return [str(resolved), "serve"], _in_same_env(resolved)
            raise RuntimeError(f"--vllm-bin {vllm_bin!r} is not an executable file or on PATH")
        return [str(vllm_bin), "serve"], _in_same_env(candidate)

    sibling = Path(sys.executable).parent / "vllm"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        cmd = [str(sibling), "serve"]
        is_local_env = True
    else:
        on_path = shutil.which("vllm")
        if on_path:
            resolved = Path(on_path).resolve()
            cmd = [str(resolved), "serve"]
            is_local_env = _in_same_env(resolved)
        elif _has_vllm_cli_module():
            cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
            is_local_env = True
        elif not require_present:
            return ["vllm", "serve"], False
        else:
            why = backend_mod.vllm_unusable() or "vllm executable is not on PATH and vllm is not importable"
            raise RuntimeError(
                f"cannot launch vLLM: {why}. Install vLLM or build the vendored checkout with "
                "`ablator vendor --only vllm`, or pass --vllm-bin <path>"
            )

    if require_present and is_local_env:
        why = backend_mod.vllm_unusable()
        if why is not None:
            raise RuntimeError(f"cannot launch vLLM in this environment: {why}")
    return cmd, is_local_env


def describe_vllm_engine(*, is_local_env: bool = True, live_version: str | None = None) -> dict[str, Any]:
    """Read vLLM version, vendored commit, and built GPU archs when available in the active environment."""
    version: str | None = live_version or None
    commit: str | None = None
    gpu_archs: str | None = None

    if is_local_env:
        if version is None:
            try:
                version = importlib.metadata.version("vllm")
            except importlib.metadata.PackageNotFoundError:
                version = None
        checkout = backend_mod.vllm_checkout()
        if checkout is not None:
            stamp = vendor_mod.read_stamp(checkout)
            if isinstance(stamp, dict):
                pin = stamp.get("pin") if isinstance(stamp.get("pin"), dict) else {}
                commit = pin.get("commit") if isinstance(pin.get("commit"), str) else None
                archs = stamp.get("gpu_archs")
                gpu_archs = str(archs) if archs is not None else None

    return {"engine": "vllm", "version": version, "commit": commit, "gpu_archs": gpu_archs}


def _strip_flag_values(args: list[str], name: str) -> tuple[list[str], list[str]]:
    """Remove every occurrence of ``name`` from ``args`` and return ``(remaining_args, values)``."""
    kept: list[str] = []
    values: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == name:
            if idx + 1 >= len(args):
                raise ValueError(f"{name} requires a value")
            values.append(args[idx + 1])
            idx += 2
        elif tok.startswith(name + "="):
            values.append(tok.split("=", 1)[1])
            idx += 1
        else:
            kept.append(tok)
            idx += 1
    return kept, values


def _parse_json_object_flag(values: list[str], *, flag: str) -> dict[str, Any] | None:
    if not values:
        return None
    merged: dict[str, Any] = {}
    for raw in values:
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"{flag} must be a JSON object: {exc}") from None
        if not isinstance(parsed, dict):
            raise ValueError(f"{flag} must be a JSON object, got {type(parsed).__name__}")  # noqa: TRY004
        merged.update(parsed)
    return merged


def _python_interpreter_for_vllm_cmd(vllm_cmd: list[str]) -> str | None:
    """Return the Python interpreter backing an external ``vllm`` console script, or None if not inspectable."""
    if not vllm_cmd:
        return None
    exe = Path(vllm_cmd[0])
    if Path(exe.name).name.startswith("python"):
        return str(exe)
    if not exe.is_file():
        return None
    try:
        with open(exe, "rb") as fh:
            first_line = fh.readline(512)
    except OSError:
        return None
    if not first_line.startswith(b"#!"):
        return None
    try:
        shebang_parts = shlex.split(first_line[2:].decode("utf-8", errors="ignore").strip())
    except ValueError:
        return None
    if not shebang_parts:
        return None
    prog = Path(shebang_parts[0]).name
    if prog == "env":
        idx = 1
        while idx < len(shebang_parts) and shebang_parts[idx].startswith("-"):
            idx += 1
        if idx >= len(shebang_parts):
            return None
        candidate = shutil.which(shebang_parts[idx])
        if not candidate:
            return None
        return candidate if Path(candidate).name.startswith("python") else None
    if prog.startswith("python") and Path(shebang_parts[0]).is_file():
        return shebang_parts[0]
    return None


def vllm_command_supports_flashinfer_autotune(vllm_cmd: list[str], *, is_local_env: bool) -> bool | None:
    """Detect whether the target ``vllm`` executable's ``EngineArgs`` exposes ``enable_flashinfer_autotune``."""
    if is_local_env:
        return backend_mod.vllm_takes_flashinfer_autotune()
    interp = _python_interpreter_for_vllm_cmd(vllm_cmd)
    if not interp:
        return None
    probe = (
        "import dataclasses; "
        "from vllm.engine.arg_utils import EngineArgs; "
        "print('1' if any(f.name == 'enable_flashinfer_autotune' for f in dataclasses.fields(EngineArgs)) else '0')"
    )
    try:
        proc = subprocess.run(
            [interp, "-c", probe],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    if out == "1":
        return True
    if out == "0":
        return False
    return None


def _load_target_config(target: SideTarget, *, download_dir: str | None = None) -> dict[str, Any] | None:
    """Read local or cached ``config.json`` for ``target`` if available, else None."""
    cfg_path: Path | None = None
    if target.weights_dir is not None:
        candidate = target.weights_dir / "config.json"
        if candidate.is_file():
            cfg_path = candidate
    elif target.revision is not None:
        cfg_path = _find_cached_hub_config(target.model, target.revision, download_dir=download_dir)
    if cfg_path is None:
        return None
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _replace_flag_value(args: list[str], name: str, new_value: str) -> list[str]:
    """Replace existing occurrences of ``name`` in ``args`` with ``[name, new_value]``."""
    out: list[str] = []
    replaced = False
    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == name and idx + 1 < len(args):
            if not replaced:
                out.extend([name, new_value])
                replaced = True
            idx += 2
        elif tok.startswith(name + "="):
            if not replaced:
                out.extend([name, new_value])
                replaced = True
            idx += 1
        else:
            out.append(tok)
            idx += 1
    if not replaced:
        out.extend([name, new_value])
    return out


def build_plan(
    run_dir: Path | str,
    side: str,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    served_model_name: str | None = None,
    extra_args: list[str] | None = None,
    vllm_bin: str | Path | None = None,
    require_vllm: bool = True,
    verify_hashes: bool = True,
    eval_profile: str | Path | None = None,
    thinking_mode: str | None = None,
    config_root: Path | str | None = None,
    deterministic_audit: bool = False,
    language_model_only: bool = False,
    batch_invariant: bool = False,
    prefix_cache_kv_tokens: int | None = None,
    prefix_cache_l_max: int | None = None,
    prefix_cache_l_post: int | None = None,
    prefix_cache_replicas: int = 1,
    prefix_cache_cap_mode: str = "clamp",
    prefix_cache_sweep: Any = None,
) -> LaunchPlan:
    """Resolve the side target from ``manifest.yaml``, validate all flags, and construct a ``LaunchPlan``."""
    norm_host = normalize_host(host)
    valid_port = validate_port(port)
    target = resolve_side(run_dir, side, verify_hashes=verify_hashes)
    sanitized_extra = validate_vllm_extra_args(list(extra_args or []), target)
    download_dir = _extract_flag_value(sanitized_extra, "--download-dir")
    if target.weights_dir is None and target.revision is not None and download_dir:
        cached_cfg = _find_cached_hub_config(target.model, target.revision, download_dir=download_dir)
        if cached_cfg is not None:
            _validate_unquantized_config_file(cached_cfg)
    target_cfg = _load_target_config(target, download_dir=download_dir)

    resolved_profile_record: dict[str, Any] | None = None
    profile_extra_args: list[str] = []
    if eval_profile is not None or thinking_mode is not None:
        from .chat_template import (
            format_chat_template_kwargs,
            parse_chat_template_kwargs,
        )
        from .eval_profile import SAMPLING_FIELDS, resolve_eval_profile

        manifest = manifest_mod.load(target.run_dir)
        prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
        manifest_base_model = manifest.get("model") or prov.get("source")
        explicit_max_len = _flag_int(sanitized_extra, "--max-model-len")

        sanitized_extra, raw_gen_overrides = _strip_flag_values(sanitized_extra, "--override-generation-config")
        sanitized_extra, raw_ct_defaults = _strip_flag_values(sanitized_extra, "--default-chat-template-kwargs")
        explicit_gen_override = _parse_json_object_flag(raw_gen_overrides, flag="--override-generation-config")
        explicit_ct_default_raw = _parse_json_object_flag(raw_ct_defaults, flag="--default-chat-template-kwargs")
        explicit_ct_default = (
            parse_chat_template_kwargs(explicit_ct_default_raw)
            if explicit_ct_default_raw is not None
            else None
        )

        explicit_max_new: int | None = None
        explicit_sampling: dict[str, Any] = {}
        explicit_details: dict[str, str] = {}
        if explicit_max_len is not None:
            explicit_details["context_length"] = "--max-model-len"
        if explicit_gen_override:
            if explicit_gen_override.get("max_new_tokens") is not None:
                explicit_max_new = explicit_gen_override["max_new_tokens"]
                explicit_details["max_new_tokens"] = "--override-generation-config"
            for skey in SAMPLING_FIELDS:
                if skey in explicit_gen_override and explicit_gen_override[skey] is not None:
                    explicit_sampling[skey] = explicit_gen_override[skey]
                    explicit_details[f"sampling.{skey}"] = "--override-generation-config"
        if explicit_ct_default is not None:
            explicit_details["thinking_toggle"] = "--default-chat-template-kwargs"

        resolved_profile = resolve_eval_profile(
            model=target.model,
            revision=target.revision,
            base_model=manifest_base_model,
            profile=eval_profile,
            thinking_mode=thinking_mode,
            config_root=config_root,
            download_dir=download_dir,
            explicit_context_length=explicit_max_len,
            explicit_max_new_tokens=explicit_max_new,
            explicit_sampling=explicit_sampling or None,
            explicit_thinking_toggle=explicit_ct_default,
            explicit_details=explicit_details or None,
        )
        resolved_profile.ensure_eos_enforceable("ablator serve (vLLM)")
        if explicit_max_len is None and resolved_profile.values.get("context_length") is not None:
            profile_extra_args += ["--max-model-len", str(resolved_profile.values["context_length"])]
        gen_override = resolved_profile.vllm_override_generation_config(explicit_gen_override)
        if gen_override:
            profile_extra_args += [
                "--override-generation-config",
                json.dumps(gen_override, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            ]
        effective_toggle = resolved_profile.values.get("thinking_toggle")
        formatted_toggle = format_chat_template_kwargs(effective_toggle) if effective_toggle else None
        if formatted_toggle is not None:
            profile_extra_args += ["--default-chat-template-kwargs", formatted_toggle]
        resolved_profile_record = resolved_profile.to_record()

    if served_model_name is not None:
        served_name = served_model_name.strip()
        if not served_name:
            raise ValueError("--served-model-name must not be empty")
    else:
        served_name = target.model

    vllm_cmd, is_local_env = resolve_vllm_command(vllm_bin, require_present=require_vllm)

    # Default to disabling FlashInfer autotune on ablator-launched vLLM servers when the target vLLM executable is
    # confirmed to support `enable_flashinfer_autotune`, unless the caller explicitly configured it. Older vLLM
    # versions (supports=False) refuse explicit autotune flags and omit the default; uninspectable external wrappers
    # (supports=None) omit the unverified default so older external executables do not fail to start (issue #921).
    extra_det = vllm_det_mod.inspect_vllm_cli_args(sanitized_extra)
    supports_autotune = vllm_command_supports_flashinfer_autotune(vllm_cmd, is_local_env=is_local_env)
    if supports_autotune is False:
        if extra_det["flashinfer_autotune"]["explicit"] or deterministic_audit:
            raise ValueError(
                "target vLLM EngineArgs does not expose enable_flashinfer_autotune; upgrade vLLM or omit "
                "the FlashInfer autotune flag (issue #921)"
            )
        default_determinism_args: list[str] = []
    elif supports_autotune is True and not extra_det["flashinfer_autotune"]["explicit"]:
        default_determinism_args = ["--no-enable-flashinfer-autotune"]
    else:
        default_determinism_args = []

    audit_args: list[str] = []
    if deterministic_audit:
        if extra_det["flashinfer_autotune"]["explicit"] and extra_det["flashinfer_autotune"]["effective"] is not False:
            raise ValueError("--deterministic-audit refuses --enable-flashinfer-autotune (issue #1163)")
        if extra_det["prefix_caching"]["explicit"] and extra_det["prefix_caching"]["effective"] is not False:
            raise ValueError("--deterministic-audit refuses --enable-prefix-caching (issue #1163)")
        for spec_flag in ("--speculative-config", "--speculative-model", "--num-speculative-tokens"):
            if _collect_flag_values(sanitized_extra, (spec_flag,)):
                raise ValueError(
                    f"--deterministic-audit disables speculative decoding and refuses {spec_flag} (issue #1163)"
                )
        kv_vals = _collect_flag_values(sanitized_extra, ("--kv-cache-dtype",))
        if kv_vals:
            for kv in kv_vals:
                if kv.strip().lower() not in ALLOWED_BF16_VALUES:
                    raise ValueError(
                        f"--deterministic-audit enforces --kv-cache-dtype {BF16_DTYPE} and refuses {kv!r} (issue #1163)"
                    )
        else:
            audit_args += ["--kv-cache-dtype", BF16_DTYPE]
        seed_vals = _collect_flag_values(sanitized_extra, ("--seed",))
        if seed_vals:
            for sv in seed_vals:
                try:
                    sv_int = int(sv)
                except ValueError:
                    raise ValueError(f"--deterministic-audit requires integer --seed 0, got {sv!r} (issue #1163)") from None
                if sv_int != 0:
                    raise ValueError(f"--deterministic-audit enforces --seed 0 and refuses --seed {sv_int} (issue #1163)")
        else:
            audit_args += ["--seed", "0"]
        if not extra_det["flashinfer_autotune"]["explicit"] and "--no-enable-flashinfer-autotune" not in default_determinism_args:
            audit_args.append("--no-enable-flashinfer-autotune")
        if not extra_det["prefix_caching"]["explicit"]:
            audit_args.append("--no-enable-prefix-caching")

    lm_only_args: list[str] = []
    vlm_recommendation: str | None = None
    has_lm_only = language_model_only or ("--language-model-only" in sanitized_extra)
    if language_model_only and "--language-model-only" not in sanitized_extra:
        lm_only_args.append("--language-model-only")
    elif not has_lm_only and target_cfg is not None:
        is_vlm, vlm_why = backend_mod.is_vlm_config(target_cfg)
        if is_vlm:
            vlm_recommendation = (
                f"detected VLM checkpoint ({vlm_why}); pass --language-model-only for text-only evaluation "
                "to avoid vision tower and encoder cache VRAM overhead (issue #1163)"
            )

    launch_env: dict[str, str] = {}
    batch_invariant_rec: dict[str, Any] | None = None
    if batch_invariant:
        if target_cfg is not None:
            incompat, incompat_why = backend_mod.is_gdn_or_batch_invariant_incompatible(target_cfg)
            if incompat:
                raise ValueError(
                    f"--batch-invariant (VLLM_BATCH_INVARIANT=1) is not supported for this architecture: "
                    f"{incompat_why} (arXiv:2612.29041, issue #1163)"
                )
            check_note = f"verified compatible ({incompat_why})"
        else:
            check_note = "config.json unavailable locally; verify model is not GDN/linear-attention before launch"
        launch_env["VLLM_BATCH_INVARIANT"] = "1"
        batch_invariant_rec = {
            "enabled": True,
            "env": {"VLLM_BATCH_INVARIANT": "1"},
            "config_checked": target_cfg is not None,
            "note": check_note,
        }

    server_args: list[str] = []
    if target.revision is not None:
        server_args += ["--revision", target.revision, "--tokenizer-revision", target.revision]
    server_args += [
        "--dtype", BF16_DTYPE,
        "--host", norm_host,
        "--port", str(valid_port),
        "--served-model-name", served_name,
        *profile_extra_args,
        *default_determinism_args,
        *audit_args,
        *lm_only_args,
        *sanitized_extra,
    ]

    prefix_cache_guard: dict[str, Any] | None = None
    if prefix_cache_kv_tokens is not None:
        eff_l_max = prefix_cache_l_max if prefix_cache_l_max is not None else _flag_int(server_args, "--max-model-len")
        if eff_l_max is None:
            raise ValueError(
                "prefix-cache thrashing guard requires --prefix-cache-l-max or --max-model-len (issue #1163)"
            )
        cap_rec = backend_mod.compute_prefix_cache_session_cap(
            prefix_cache_kv_tokens,
            eff_l_max,
            l_post=prefix_cache_l_post,
            n_replicas=prefix_cache_replicas,
            sweep_points=prefix_cache_sweep,
        )
        req_seqs = _flag_int(server_args, "--max-num-seqs")
        if req_seqs is not None:
            eff_seqs, guard_rec = backend_mod.enforce_prefix_cache_concurrency(
                req_seqs, cap_rec, mode=prefix_cache_cap_mode,
            )
            if guard_rec["clamped"]:
                server_args = _replace_flag_value(server_args, "--max-num-seqs", str(eff_seqs))
            prefix_cache_guard = guard_rec
        else:
            cap_val = int(cap_rec["n_cap_per_replica"])
            if cap_val < 1:
                raise ValueError(
                    f"KV cache capacity M={prefix_cache_kv_tokens} cannot fit even a single session "
                    f"(L_post={cap_rec['l_post']}); increase KV memory or reduce context length (issue #1163)"
                )
            server_args += ["--max-num-seqs", str(cap_val)]
            prefix_cache_guard = {
                **cap_rec,
                "requested_per_replica": None,
                "effective_per_replica": cap_val,
                "enforcement_mode": prefix_cache_cap_mode,
                "clamped": False,
                "enforced": True,
                "injected_max_num_seqs": True,
            }

    argv = [*vllm_cmd, target.model, *server_args]
    endpoint = f"{probe_base_url(norm_host, valid_port)}/v1"
    engine_info = describe_vllm_engine(is_local_env=is_local_env)

    return LaunchPlan(
        target=target,
        argv=argv,
        server_args=server_args,
        host=norm_host,
        port=valid_port,
        served_model_name=served_name,
        endpoint=endpoint,
        engine_info=engine_info,
        is_local_env=is_local_env,
        eval_profile=resolved_profile_record,
        env=launch_env,
        deterministic_audit=deterministic_audit,
        language_model_only=has_lm_only,
        vlm_recommendation=vlm_recommendation,
        batch_invariant=batch_invariant_rec,
        prefix_cache_guard=prefix_cache_guard,
    )


def _origin_path(endpoint: str, path: str) -> str:
    parsed = urlsplit(endpoint)
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _first_env_token(var: str) -> str | None:
    raw = os.environ.get(var)
    if not raw:
        return None
    for part in raw.split(","):
        token = part.strip()
        if token:
            return token
    return None


def _open_json(
    url: str,
    *,
    timeout: float,
    api_key: str | None = None,
    allow_openai_fallback: bool = False,
) -> Any | None:
    token = api_key if api_key is not None else _first_env_token("VLLM_API_KEY")

    def _fetch(bearer: str | None) -> Any:
        headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
        req = urllib.request.Request(url, headers=headers)
        with _DIRECT_OPENER.open(req, timeout=timeout) as response:
            if getattr(response, "status", 200) != 200:
                return None
            return json.loads(response.read().decode("utf-8"))

    try:
        return _fetch(token)
    except urllib.error.HTTPError as exc:
        if allow_openai_fallback and token is None and exc.code in (401, 403):
            fallback = _first_env_token("OPENAI_API_KEY")
            if fallback:
                try:
                    return _fetch(fallback)
                except (urllib.error.URLError, OSError, ValueError):
                    return None
        return None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def fetch_vllm_models(
    endpoint: str,
    timeout: float = 5.0,
    *,
    api_key: str | None = None,
    allow_openai_fallback: bool = False,
) -> list[dict[str, Any]] | None:
    """Fetch raw model entry dicts from ``/v1/models``, or None if unreachable or malformed."""
    url = _origin_path(endpoint, "/v1/models")
    data = _open_json(url, timeout=timeout, api_key=api_key, allow_openai_fallback=allow_openai_fallback)
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return None
    return [entry for entry in entries if isinstance(entry, dict)]


def fetch_vllm_version(
    endpoint: str,
    timeout: float = 5.0,
    *,
    api_key: str | None = None,
    allow_openai_fallback: bool = False,
) -> str | None:
    """Fetch vLLM's ``/version`` string if exposed, else None."""
    url = _origin_path(endpoint, "/version")
    data = _open_json(url, timeout=timeout, api_key=api_key, allow_openai_fallback=allow_openai_fallback)
    version = data.get("version") if isinstance(data, dict) else None
    return str(version) if isinstance(version, str) and version.strip() else None


def _root_matches_model(
    root: str,
    expected_model: str,
    *,
    expected_revision: str | None = None,
    is_local: bool | None = None,
) -> tuple[bool, str]:
    """Check whether vLLM's ``/v1/models`` ``root`` field matches the expected model (and snapshot revision)."""
    root_clean = root.rstrip("/")
    expected_clean = expected_model.rstrip("/")
    expected_path = Path(expected_model).expanduser()
    treat_local = is_local if is_local is not None else expected_path.is_absolute()

    if treat_local:
        if root_clean == expected_clean:
            return True, "exact local path match"
        root_path = Path(root).expanduser()
        if (
            expected_path.exists()
            and root_path.is_absolute()
            and root_path.exists()
            and root_path.resolve() == expected_path.resolve()
        ):
            return True, "resolved local path match"
        return False, f"root {root!r} does not match expected local weights {expected_model!r}"

    if root_clean == expected_clean:
        return True, "exact Hub repo match"

    cache_name = "models--" + expected_model.strip("/").replace("/", "--")
    parts = Path(root).parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3] == cache_name:
        snap_commit = parts[-1]
        if expected_revision and snap_commit != expected_revision:
            return False, (
                f"root {root!r} is Hub snapshot {snap_commit!r}, not the pinned revision {expected_revision!r}"
            )
        return True, f"Hub cache snapshot match ({snap_commit})"

    return False, f"root {root!r} does not match expected model {expected_model!r}"


def verify_vllm_models(
    entries: list[dict[str, Any]] | None,
    *,
    expected_id: str,
    expected_model: str | None = None,
    expected_revision: str | None = None,
    is_local: bool | None = None,
    expected_max_model_len: int | None = None,
    endpoint: str = "",
    source_label: str = "the server record",
) -> dict[str, Any]:
    """Verify a live vLLM ``/v1/models`` list against the expected model id, weights root, revision, and context."""
    where = f" at {endpoint}" if endpoint else ""
    if entries is None:
        raise ValueError(
            f"no vLLM server answers /v1/models{where}, so the server there cannot be read as the one "
            f"{source_label} names"
        )
    if not entries:
        raise ValueError(f"the vLLM server{where} returned an empty model list on /v1/models")

    ids = [str(m.get("id")) for m in entries if m.get("id") is not None]
    matched = next((m for m in entries if m.get("id") is not None and str(m.get("id")) == str(expected_id)), None)
    if matched is None:
        raise ValueError(
            f"the server{where} lists {ids or 'no models'} on /v1/models, not the {expected_id!r} "
            f"{source_label} names"
        )

    if "root" in matched and matched["root"] is not None:
        root_val = matched["root"]
        if not isinstance(root_val, str) or not root_val.strip():
            raise ValueError(f"the server{where} reported an invalid root {root_val!r} for {expected_id!r}")
        if expected_model is not None:
            ok, why = _root_matches_model(
                root_val,
                expected_model,
                expected_revision=expected_revision,
                is_local=is_local,
            )
            if not ok:
                raise ValueError(f"the server{where} disagrees with {source_label}: {why}")

    live_rev = matched.get("revision") if matched.get("revision") is not None else matched.get("model_revision")
    if live_rev is not None and str(live_rev).strip() != "":
        live_rev_str = str(live_rev).strip()
        if expected_revision is not None:
            if live_rev_str != str(expected_revision):
                raise ValueError(
                    f"the server{where} reports revision {live_rev_str!r} on /v1/models, "
                    f"not the {expected_revision!r} {source_label} names"
                )
        elif live_rev_str != "local":
            raise ValueError(
                f"the server{where} reports Hub revision {live_rev_str!r} on /v1/models, "
                f"but {source_label} names local weights with no git revision"
            )

    if expected_max_model_len is not None and matched.get("max_model_len") is not None:
        try:
            live_max_len = int(matched["max_model_len"])
        except (TypeError, ValueError):
            raise ValueError(
                f"the server{where} reported non-integer max_model_len {matched['max_model_len']!r}"
            ) from None
        if live_max_len != int(expected_max_model_len):
            raise ValueError(
                f"the server{where} reports max_model_len={live_max_len}, "
                f"not the --max-model-len {expected_max_model_len} {source_label} names"
            )

    if matched.get("quantization") not in (None, "", False):
        raise ValueError(
            f"the server{where} reports quantization={matched['quantization']!r} on /v1/models, "
            "which violates the BF16 policy"
        )

    summary = {
        key: matched[key]
        for key in ("id", "root", "owned_by", "max_model_len", "revision", "model_revision")
        if key in matched and matched[key] is not None
    }
    return summary


def port_free(host: str, port: int) -> bool:
    """Whether ``host:port`` can currently be bound (rejecting ports already held by another server)."""
    bind = "0.0.0.0" if host == "" else normalize_host(host)
    try:
        ip = ipaddress.ip_address(bind)
    except ValueError:
        ip = None

    if ip is not None:
        family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((bind, port))
            except OSError:
                return False
        return True

    try:
        infos = socket.getaddrinfo(bind, port, type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    for family, socktype, proto, _, sockaddr in infos:
        with socket.socket(family, socktype, proto) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(sockaddr)
            except OSError:
                return False
    return True


def _decode_proc_ip(hex_ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        if len(hex_ip) == 8:
            return ipaddress.IPv4Address(struct.pack("=I", int(hex_ip, 16)))
        if len(hex_ip) == 32:
            raw = b"".join(struct.pack("=I", int(hex_ip[i:i + 8], 16)) for i in range(0, 32, 8))
            return ipaddress.IPv6Address(raw)
    except ValueError:
        return None
    return None


def _listening_sockets_on_port(
    port: int,
    proc_root: Path = Path("/proc"),
) -> list[tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, str]]:
    """Return ``(local_ip, inode)`` for every TCP LISTEN socket on ``port`` from ``/proc/net/tcp{,6}``."""
    out: list[tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, str]] = []
    for table in ("tcp", "tcp6"):
        path = proc_root / "net" / table
        try:
            lines = path.read_text(encoding="utf-8").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            cols = line.split()
            if len(cols) < 10 or cols[3] != "0A":
                continue
            local = cols[1]
            if ":" not in local:
                continue
            hex_ip, hex_port = local.split(":", 1)
            try:
                if int(hex_port, 16) != port:
                    continue
            except ValueError:
                continue
            addr = _decode_proc_ip(hex_ip)
            inode = cols[9]
            if addr is not None and inode and inode != "0":
                out.append((addr, inode))
    return out


def _process_tree_pids(root_pid: int, proc_root: Path = Path("/proc")) -> set[int]:
    """Return ``root_pid``, its descendants, and any processes sharing its session when ``root_pid`` is session leader."""
    children: dict[int, list[int]] = {}
    sessions: dict[int, int] = {}
    root_exists = False
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return set()
    for entry in entries:
        if not entry.name.isdigit():
            continue
        p = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8")
            fields = stat_text[stat_text.rindex(")") + 2:].split()
            ppid = int(fields[1])
            sid = int(fields[3])
        except (OSError, ValueError, IndexError):
            continue
        if p == root_pid:
            root_exists = True
        children.setdefault(ppid, []).append(p)
        sessions[p] = sid
    if not root_exists:
        return set()
    tree = {root_pid}
    stack = [root_pid]
    while stack:
        cur = stack.pop()
        for child in children.get(cur, ()):
            if child not in tree:
                tree.add(child)
                stack.append(child)
    if sessions.get(root_pid) == root_pid:
        for p, sid in sessions.items():
            if sid == root_pid:
                tree.add(p)
    return tree


def _socket_inodes_of_pids(pids: set[int], proc_root: Path = Path("/proc")) -> set[str]:
    inodes: set[str] = set()
    for p in pids:
        fd_dir = proc_root / str(p) / "fd"
        try:
            fd_entries = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd_path in fd_entries:
            try:
                target = os.readlink(fd_path)
            except OSError:
                continue
            if target.startswith("socket:[") and target.endswith("]"):
                inodes.add(target[len("socket:["):-1])
    return inodes


def _listener_priority(
    listener_ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    target_ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> int | None:
    """Priority tier of ``listener_ip`` serving ``target_ip`` (lower wins, matching Linux TCP demux rules)."""
    if isinstance(target_ip, ipaddress.IPv4Address):
        if listener_ip == target_ip:
            return 0
        if isinstance(listener_ip, ipaddress.IPv6Address) and listener_ip.ipv4_mapped == target_ip:
            return 0
        if listener_ip == ipaddress.IPv4Address("0.0.0.0"):
            return 1
        if listener_ip == ipaddress.IPv6Address("::"):
            return 2
        return None
    if listener_ip == target_ip:
        return 0
    if listener_ip == ipaddress.IPv6Address("::"):
        return 1
    return None


def process_owns_listening_socket(
    pid: int | None,
    host: str,
    port: int,
    *,
    proc_root: Path = Path("/proc"),
) -> bool:
    """Whether ``pid`` (or a child/session member) owns the TCP listening socket(s) serving ``host:port``.

    Prevents attributing a live server to a recorded PID that stayed alive after losing its listening socket while
    another process bound the port, or a foreign process shadowing a wildcard listener on a more specific IP.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    norm = normalize_host(host)
    if norm in ("", "0.0.0.0"):
        target_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ipaddress.IPv4Address("127.0.0.1")]
    elif norm == "::":
        target_ips = [ipaddress.IPv6Address("::1")]
    else:
        try:
            target_ips = [ipaddress.ip_address(norm)]
        except ValueError:
            try:
                infos = socket.getaddrinfo(norm, port, type=socket.SOCK_STREAM)
            except OSError:
                return False
            resolved_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
            for _, _, _, _, sockaddr in infos:
                try:
                    addr = ipaddress.ip_address(sockaddr[0])
                except ValueError:
                    continue
                if addr not in resolved_ips:
                    resolved_ips.append(addr)
            target_ips = resolved_ips
    if not target_ips:
        return False

    listeners = _listening_sockets_on_port(port, proc_root=proc_root)
    if not listeners:
        return False

    tree = _process_tree_pids(pid, proc_root=proc_root)
    if not tree:
        return False
    owned_inodes = _socket_inodes_of_pids(tree, proc_root=proc_root)
    if not owned_inodes:
        return False

    matched_any = False
    for target_ip in target_ips:
        tiered = [
            (prio, inode)
            for addr, inode in listeners
            if (prio := _listener_priority(addr, target_ip)) is not None
        ]
        if not tiered:
            continue
        best = min(prio for prio, _ in tiered)
        active = [inode for prio, inode in tiered if prio == best]
        matched_any = True
        if not all(inode in owned_inodes for inode in active):
            return False
    return matched_any


def process_owns_endpoint(
    pid: int | None,
    endpoint: str,
    *,
    proc_root: Path = Path("/proc"),
) -> bool:
    """Whether ``pid`` (or its children) owns the listening TCP socket serving ``endpoint``."""
    parsed = urlsplit(endpoint)
    host = parsed.hostname
    if not host:
        return False
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return False
    return process_owns_listening_socket(pid, host, port, proc_root=proc_root)


def _signal_process(proc: Any, sig: int, fallback: Callable[[], Any]) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError, AttributeError, TypeError, OSError):
        fallback()


def stop_process(proc: Any, grace: float = 60.0) -> None:
    """Stop a spawned vLLM process group cleanly and wait until it exits."""
    if proc is None or proc.poll() is not None:
        return
    _signal_process(proc, signal.SIGTERM, proc.terminate)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        _signal_process(proc, signal.SIGKILL, proc.kill)
        proc.wait()


def _port_lock(path: Path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            fd = os.open(path, os.O_RDONLY)
    return os.fdopen(fd, "rb")


def _flag_int(args: list[str], name: str) -> int | None:
    for idx, arg in enumerate(args):
        val: str | None = None
        if arg == name and idx + 1 < len(args):
            val = args[idx + 1]
        elif arg.startswith(name + "="):
            val = arg.split("=", 1)[1]
        if val is not None:
            try:
                return int(val)
            except ValueError:
                return None
    return None


def _flag_float(args: list[str], name: str) -> float | None:
    for idx, arg in enumerate(args):
        val: str | None = None
        if arg == name and idx + 1 < len(args):
            val = args[idx + 1]
        elif arg.startswith(name + "="):
            val = arg.split("=", 1)[1]
        if val is not None:
            try:
                return float(val)
            except ValueError:
                return None
    return None


def _contains_nonfinite(obj: Any) -> bool:
    import math

    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_contains_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_nonfinite(v) for v in obj)
    return False


def smoke_check_vllm(
    endpoint: str,
    model_id: str,
    *,
    prompt: str = "Hello",
    max_tokens: int = 4,
    timeout: float = 30.0,
    api_key: str | None = None,
    opener: Any = None,
) -> dict[str, Any]:
    """Run a 1-request short-prompt smoke inference check against ``/v1/completions`` (issue #1163).

    Catches backends (e.g. broken KV cache dtypes or kernels) that pass ``/v1/models`` health checks but
    return NaN/Inf logprobs or empty output on actual inference.
    """
    url = _origin_path(endpoint, "/v1/completions")
    payload = json.dumps({
        "model": model_id,
        "prompt": prompt,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "logprobs": 1,
    }).encode("utf-8")
    token = api_key if api_key is not None else _first_env_token("VLLM_API_KEY")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    http = opener or _DIRECT_OPENER
    try:
        with http.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise ValueError(f"smoke check HTTP {status} from {url}")
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ValueError(f"smoke inference request failed against {url}: {exc}") from None

    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError(f"smoke check returned no choices from {url}")
    first = choices[0]
    text = first.get("text")
    if text is None and isinstance(first.get("message"), dict):
        text = first["message"].get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"smoke check returned empty output from {url}: {first!r}")
    if "nan" in text.lower().split():
        raise ValueError(f"smoke check returned NaN text output from {url}: {text!r}")
    logprobs = first.get("logprobs")
    if logprobs is not None and _contains_nonfinite(logprobs):
        raise ValueError(f"smoke check returned non-finite (NaN/Inf) logprobs from {url}")
    return {
        "ok": True,
        "prompt": prompt,
        "output_preview": text[:64],
        "has_nonfinite_logprobs": False,
    }


def launch_and_verify(
    plan: LaunchPlan,
    *,
    log: Path,
    ready_timeout: float = DEFAULT_READY_TIMEOUT,
    popen: Callable[..., Any] = subprocess.Popen,
    fetch_models: Callable[[str], list[dict[str, Any]] | None] = fetch_vllm_models,
    fetch_version: Callable[[str], str | None] = fetch_vllm_version,
    sleep: Callable[[float], Any] = time.sleep,
    is_free: Callable[[str, int], bool] = port_free,
    lock_dir: Path | None = None,
    started_at: Callable[[int | None], int | None] = process_started_at,
    owns_socket: Callable[[int | None, str, int], bool] = process_owns_listening_socket,
    echo: Callable[[str], Any] = print,
    smoke_check: bool | None = None,
    smoke_probe: Callable[[str, str], dict[str, Any]] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Start vLLM, wait until ``/v1/models`` answers, verify model/root/revision, and return ``(proc, record)``.

    Any startup failure, timeout, verification mismatch, or on-disk weight change terminates the spawned process
    before raising ``RuntimeError``.
    """
    if isinstance(ready_timeout, bool) or not isinstance(ready_timeout, (int, float)) or ready_timeout <= 0:
        raise ValueError(f"--ready-timeout must be a positive number of seconds, got {ready_timeout!r}")

    lock_root = Path(lock_dir) if lock_dir is not None else Path(tempfile.gettempdir())
    lock_root.mkdir(parents=True, exist_ok=True)
    with _port_lock(lock_root / f"ablator-vllm-server-{plan.port}.lock") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                f"another `ablator serve` is starting a server on {plan.host}:{plan.port}; "
                "wait for it or pick another --port"
            ) from None

        if not is_free(plan.host, plan.port):
            raise RuntimeError(
                f"{plan.host}:{plan.port} is already taken (a server is listening there, ready or still loading); "
                "stop it or pick another --port"
            )

        before_fp: dict[str, tuple[int, int, int, int]] | None = None
        if plan.target.weights_dir is not None:
            try:
                current_fp = dir_fingerprint(plan.target.weights_dir)
            except OSError as exc:
                raise RuntimeError(
                    f"{plan.target.weights_dir} could not be read before launching vLLM: {exc}"
                ) from None
            if (
                plan.target.verified_fingerprint is not None
                and current_fp != plan.target.verified_fingerprint
            ):
                raise RuntimeError(
                    f"{plan.target.weights_dir} changed after verification and before vLLM launched; "
                    "re-verify and restart the server"
                )
            before_fp = current_fp
        log_path = Path(log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if plan.vlm_recommendation:
            echo(f"serve recommendation: {plan.vlm_recommendation}")
        echo(f"starting vLLM ({plan.target.side}): {shlex.join(plan.argv)}")
        popen_kwargs: dict[str, Any] = {
            "stdout": None,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "start_new_session": True,
        }
        if plan.env:
            popen_kwargs["env"] = {**os.environ, **plan.env}
        with open(log_path, "ab") as out:
            popen_kwargs["stdout"] = out
            proc = popen(plan.argv, **popen_kwargs)

        try:
            entries: list[dict[str, Any]] | None = None
            waited = 0.0
            step = 0.25
            while waited < ready_timeout:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"vLLM exited early with code {proc.returncode} before /v1/models answered; see {log_path}"
                    )
                t0 = time.monotonic()
                probe = fetch_models(plan.endpoint)
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"vLLM exited with code {proc.returncode} while waiting for /v1/models; see {log_path}"
                    )
                if probe:
                    entries = probe
                    break
                delay = min(step, max(ready_timeout - waited, 0.0))
                if delay <= 0:
                    break
                sleep(delay)
                elapsed = time.monotonic() - t0
                waited += max(delay, elapsed)
                step = min(step * 2, 5.0)

            if entries is None:
                stop_process(proc)
                raise RuntimeError(
                    f"vLLM did not become ready on {plan.endpoint}/models within {ready_timeout:g}s; see {log_path}"
                )

            if not owns_socket(getattr(proc, "pid", None), plan.host, plan.port):
                stop_process(proc)
                raise RuntimeError(
                    f"the server answering on {plan.host}:{plan.port} is not owned by the launched vLLM process "
                    f"(pid {getattr(proc, 'pid', None)}); refusing to write a server record"
                )

            expected_max_len = _flag_int(plan.server_args, "--max-model-len")
            try:
                verified = verify_vllm_models(
                    entries,
                    expected_id=plan.served_model_name,
                    expected_model=plan.target.model,
                    expected_revision=plan.target.revision,
                    is_local=plan.target.is_local,
                    expected_max_model_len=expected_max_len,
                    endpoint=plan.endpoint,
                    source_label=f"ablator serve --side {plan.target.side}",
                )
            except ValueError as exc:
                stop_process(proc)
                raise RuntimeError(f"live server verification failed: {exc}") from None

            if (
                plan.target.weights_dir is None
                and plan.target.revision is not None
            ):
                cfg_candidates: list[Path] = []
                live_root = verified.get("root")
                if isinstance(live_root, str) and live_root.strip():
                    root_cfg = Path(live_root).expanduser() / "config.json"
                    if root_cfg.is_file():
                        cfg_candidates.append(root_cfg)
                download_dir = _extract_flag_value(plan.server_args, "--download-dir")
                cached_cfg = _find_cached_hub_config(
                    plan.target.model, plan.target.revision, download_dir=download_dir
                )
                if cached_cfg is not None:
                    cfg_candidates.append(cached_cfg)
                if not cfg_candidates:
                    stop_process(proc)
                    raise RuntimeError(
                        f"could not locate config.json for {plan.target.model}@{plan.target.revision} in the "
                        "local Hugging Face cache or --download-dir to verify it has no quantization_config"
                    )
                try:
                    for cfg_file in cfg_candidates:
                        _validate_unquantized_config_file(cfg_file)
                except ValueError as exc:
                    stop_process(proc)
                    raise RuntimeError(f"live server BF16 verification failed: {exc}") from None

            if before_fp is not None and plan.target.weights_dir is not None:
                try:
                    loaded_fp = dir_fingerprint(plan.target.weights_dir)
                except OSError as exc:
                    stop_process(proc)
                    raise RuntimeError(
                        f"{plan.target.weights_dir} could not be read after vLLM loaded it: {exc}"
                    ) from None
                if loaded_fp != before_fp:
                    stop_process(proc)
                    raise RuntimeError(
                        f"{plan.target.weights_dir} changed while vLLM was loading it; restart the server"
                    )

            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with code {proc.returncode} right after verification; see {log_path}")

            run_smoke = plan.deterministic_audit if smoke_check is None else bool(smoke_check)
            smoke_result: dict[str, Any] | None = None
            if run_smoke:
                probe_fn = smoke_probe or smoke_check_vllm
                try:
                    smoke_result = probe_fn(plan.endpoint, plan.served_model_name)
                except (ValueError, RuntimeError) as exc:
                    stop_process(proc)
                    raise RuntimeError(f"post-startup smoke inference check failed: {exc}") from None

            live_version = fetch_version(plan.endpoint)
            ticks = started_at(getattr(proc, "pid", None))
            record = plan.record(
                proc, verified_model=verified, live_version=live_version, start_ticks=ticks,
                smoke_check=smoke_result,
            )
            return proc, record
        except BaseException:
            stop_process(proc)
            raise


def write_record_atomic(path: Path | str, record: dict[str, Any]) -> None:
    """Write a server record JSON atomically via a per-PID temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.{os.getpid()}.partial")
    try:
        partial.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _format_artifact_failure(info: dict[str, Any]) -> str:
    parts = []
    for label, names in (
        ("empty", info.get("empty")),
        ("missing", info.get("missing")),
        ("unparseable", info.get("malformed")),
        ("shorter than saved", info.get("short")),
        ("content differs from the hash the save recorded", info.get("hash_mismatch")),
    ):
        if names:
            parts.append(f"{label}: {', '.join(names)}")
    if not parts:
        sizes = info.get("sizes") or {}
        if not any(name.endswith(artifacts_mod.WEIGHT_SUFFIXES) for name in sizes):
            parts.append("no weight files (.safetensors or .bin)")
        if "config.json" not in sizes:
            parts.append("missing: config.json")
    detail = "; ".join(parts) if parts else "verification failed"
    return f"edited weights artifact incomplete ({detail}) — {info.get('path')}"


def _collect_flag_values(args: list[str], names: tuple[str, ...]) -> list[str]:
    """Return every value given to any flag in ``names`` (raising on a trailing flag with no value)."""
    values: list[str] = []
    idx = 0
    while idx < len(args):
        tok = args[idx]
        name, attached, has_attached = _split_flag(tok)
        if name in names:
            if has_attached:
                values.append(attached or "")
                idx += 1
            elif idx + 1 < len(args):
                values.append(args[idx + 1])
                idx += 2
            else:
                raise ValueError(f"server_args has {name} with no value")
        else:
            idx += 1
    return values


def _unique_flag_value(args: list[str], names: tuple[str, ...], path: str) -> str | None:
    values = _collect_flag_values(args, names)
    if not values:
        return None
    if len(set(values)) > 1:
        raise ValueError(f"{path} names conflicting values for {'/'.join(names)}: {values}")
    return values[0]


def verify_vllm_record_fields(data: dict[str, Any], recorded: list[str], *, path: str) -> dict[str, Any]:
    """Validate internal consistency of a vLLM server record and return parsed expectations for live probing."""
    for tok in recorded:
        flag_name = _split_flag(tok)[0]
        if flag_name in SECRET_EXTRA_FLAGS:
            env_var = SECRET_EXTRA_FLAGS[flag_name]
            raise ValueError(
                f"{path} contains {flag_name} in server_args, which exposes credentials; "
                f"configure {env_var} in the environment instead"
            )
    _unique_flag_value(recorded, ("--host",), path)
    _unique_flag_value(recorded, ("--port",), path)
    recorded_served = _unique_flag_value(recorded, ("--served-model-name",), path)
    recorded_rev = _unique_flag_value(recorded, ("--revision",), path)
    recorded_tok_rev = _unique_flag_value(recorded, ("--tokenizer-revision",), path)
    recorded_dtype = _unique_flag_value(recorded, ("--dtype",), path)
    recorded_max_len_raw = _unique_flag_value(recorded, ("--max-model-len",), path)
    recorded_model_flag = _unique_flag_value(recorded, ("--model", "-m"), path)
    if _collect_flag_values(recorded, ("--quantization", "-q")):
        raise ValueError(f"{path} names --quantization/-q in server_args, which violates the BF16 policy")
    if _collect_flag_values(recorded, ("--hf-config-path",)):
        raise ValueError(f"{path} names --hf-config-path in server_args, which overrides the recorded checkpoint config")

    for lf_val in _collect_flag_values(recorded, ("--load-format",)):
        if lf_val.strip().lower() not in ALLOWED_LOAD_FORMATS:
            raise ValueError(
                f"{path} names disallowed --load-format {lf_val!r} in server_args "
                f"(allowed: {', '.join(sorted(ALLOWED_LOAD_FORMATS))})"
            )
    for ov_val in _collect_flag_values(recorded, ("--hf-overrides",)):
        _validate_hf_overrides(ov_val, context=path)

    det = vllm_det_mod.inspect_vllm_cli_args(recorded)
    if det["flashinfer_autotune"].get("conflict"):
        raise ValueError(f"{path}: {det['flashinfer_autotune']['conflict']}")

    if recorded_dtype is not None and recorded_dtype.strip().lower() not in ALLOWED_BF16_VALUES:
        raise ValueError(f"{path} names non-BF16 --dtype {recorded_dtype!r} in server_args")

    if recorded_tok_rev is not None:
        if recorded_rev is None:
            raise ValueError(f"{path} names --tokenizer-revision {recorded_tok_rev!r} without --revision")
        if recorded_tok_rev != recorded_rev:
            raise ValueError(
                f"{path} names --tokenizer-revision {recorded_tok_rev!r}, which disagrees with "
                f"--revision {recorded_rev!r}"
            )

    source = data.get("source") if isinstance(data.get("source"), dict) else {}
    source_repo = source.get("repo") if isinstance(source.get("repo"), str) and source.get("repo") else None
    source_rev = source.get("revision") if isinstance(source.get("revision"), str) and source.get("revision") else None
    record_model = data.get("model") if isinstance(data.get("model"), str) and data.get("model") else None
    record_served = (
        data.get("served_model_name")
        if isinstance(data.get("served_model_name"), str) and data.get("served_model_name")
        else None
    )

    if record_model and source_repo and record_model != source_repo:
        raise ValueError(f"{path} names model {record_model!r} but source.repo {source_repo!r}")
    if recorded_model_flag and (record_model or source_repo) and recorded_model_flag != (record_model or source_repo):
        raise ValueError(
            f"{path} names --model {recorded_model_flag!r} in server_args, which disagrees with "
            f"{(record_model or source_repo)!r}"
        )
    if recorded_rev and source_rev and recorded_rev != source_rev:
        raise ValueError(f"{path} names --revision {recorded_rev!r} but source.revision {source_rev!r}")
    if recorded_served and record_served and recorded_served != record_served:
        raise ValueError(
            f"{path} names --served-model-name {recorded_served!r} but served_model_name {record_served!r}"
        )

    expected_max_len: int | None = None
    if recorded_max_len_raw is not None:
        try:
            expected_max_len = int(recorded_max_len_raw)
        except ValueError:
            raise ValueError(f"{path} names non-integer --max-model-len {recorded_max_len_raw!r}") from None
        if expected_max_len <= 0:
            raise ValueError(f"{path} names non-positive --max-model-len {recorded_max_len_raw!r}")

    expected_model = record_model or source_repo or recorded_model_flag
    expected_id = recorded_served or record_served or expected_model
    if recorded_rev:
        expected_git_rev: str | None = recorded_rev
    elif source_rev and source_rev != "local" and not source_rev.startswith("sha256:"):
        expected_git_rev = source_rev
    else:
        expected_git_rev = None

    if expected_git_rev is not None and not FULL_COMMIT.fullmatch(expected_git_rev):
        raise ValueError(
            f"{path} names revision {expected_git_rev!r}, which is not an immutable 40-character commit SHA"
        )

    if data.get("side") == "edited" or source_rev == "local" or (source_rev and source_rev.startswith("sha256:")):
        is_local: bool | None = True
    elif expected_git_rev is not None:
        is_local = False
    elif expected_model is not None and Path(expected_model).is_absolute():
        is_local = True
    else:
        is_local = None

    return {
        "expected_id": expected_id,
        "expected_model": expected_model,
        "expected_revision": expected_git_rev,
        "is_local": is_local,
        "expected_max_model_len": expected_max_len,
    }


def verify_vllm_live(
    parsed: dict[str, Any],
    *,
    path: str,
    endpoint: str,
    fetch_models: Callable[[str], list[dict[str, Any]] | None] = fetch_vllm_models,
) -> dict[str, Any]:
    """Verify the live vLLM server at ``endpoint`` against expectations parsed by ``verify_vllm_record_fields``."""
    expected_id = parsed.get("expected_id")
    if not expected_id:
        raise ValueError(f"{path} names no served model id to check against {endpoint}")
    entries = fetch_models(endpoint)
    return verify_vllm_models(
        entries,
        expected_id=str(expected_id),
        expected_model=parsed.get("expected_model"),
        expected_revision=parsed.get("expected_revision"),
        is_local=parsed.get("is_local"),
        expected_max_model_len=parsed.get("expected_max_model_len"),
        endpoint=endpoint,
        source_label=path,
    )


def verify_vllm_record(
    data: dict[str, Any],
    recorded: list[str],
    *,
    path: str,
    endpoint: str | None = None,
    fetch_models: Callable[[str], list[dict[str, Any]] | None] = fetch_vllm_models,
) -> dict[str, Any] | None:
    """Validate internal consistency of a vLLM server record and (when ``endpoint`` is set) verify live ``/v1/models``."""
    parsed = verify_vllm_record_fields(data, recorded, path=path)
    if not endpoint:
        return None
    return verify_vllm_live(parsed, path=path, endpoint=endpoint, fetch_models=fetch_models)
