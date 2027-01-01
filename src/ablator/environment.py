"""The environment a run read on, and what a second run cannot call the same reading (issue #150).

`ablator env` prints what this process can name about itself. A run records the same block when its run dir is
made, so a reproduce run can say whether the two runs read on the same environment. Numbers that move on another
card or another torch build are not one measurement read twice, so the record names them as two readings rather
than as a failure to reproduce.

The severity rule is the decision this module holds: the fields that decide the kernel, the tokenizer path and the
harness change what a run reads. A difference on the other fields is named as a note, because it does not by
itself make two readings different.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from . import __version__

# The CUDA build torch runs on and the vLLM version decide the kernels a judge or a generation reads through, so a
# difference there is two readings (issue #291).
# A package installed from a checkout (issue #817) is named by the commit too: two checkouts of one version are
# two codes.
# Linear-attention kernels (flash-linear-attention, causal-conv1d) replace transformers' reference PyTorch
# fallback and can introduce numerical differences, so they also change the reading (issue #616).
CHANGES_THE_READING = ("torch", "torch_cuda", "cuda_available", "gpu", "gpu_count", "transformers", "vllm",
                       "transformers_source", "vllm_source",
                       "flash_linear_attention", "causal_conv1d", "hf_kernels", "linear_attention_kernels")
# The commit, the OS, the CPU and the driver name the machine a card reports, and a difference there does not by
# itself make two readings different (issue #547). RAM limit metadata is likewise host/run resource configuration
# (issue #1488).
NAMES_ONLY = (
    "python", "ablator", "lm_eval", "lm_eval_source", "ablator_commit", "os", "cpu", "gpu_driver",
    "ram_limit_bytes", "ram_limit_source", "ram_swap_allowed",
)
# The packages `ablator vendor` installs from a pinned checkout, by the name the record gives them
SOURCED = {"transformers": "transformers", "lm_eval": "lm_eval", "vllm": "vllm"}
LINEAR_ATTENTION_PACKAGES = (
    ("flash_linear_attention", "flash-linear-attention"),
    ("causal_conv1d", "causal-conv1d"),
)
HF_KERNELS_PACKAGE = "kernels"
HF_LINEAR_ATTENTION_KERNEL_REPOS = (
    "kernels-community/fla",
    "kernels-community/mamba-ssm",
)
LINEAR_ATTENTION_MODEL_TYPES = (
    "qwen3_next", "qwen3next", "qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_6",
    "qwen4_moe", "qwen4_moe_text",
    "gla", "gdn", "gated_delta", "gated_deltanet", "deltanet", "delta_net",
    "linear_attention", "linear_attn",
)
LINEAR_ATTENTION_ARCH_TOKENS = (
    "qwen3next", "qwen3_5", "qwen3_6", "qwen4moe", "deltanet", "gateddelta", "gdn",
)
QWEN4_MIN_TRANSFORMERS = "5.26.0"
QWEN4_TOKENIZER_PACKAGES = ("tiktoken", "xgrammar")
LINEAR_ATTENTION_LAYER_TOKENS = (
    "linear_attention", "linear_attn", "gated_delta", "gdn", "deltanet", "delta_net", "gla",
)
LINEAR_ATTENTION_CONFIG_KEYS = (
    "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
    "linear_value_head_dim", "linear_conv_kernel_dim", "linear_attn_type",
)
SEVERITIES = ("changes_the_reading", "names_only", "same", "not_judged")


def _package_version(distribution: str) -> str:
    from importlib import metadata

    try:
        return str(metadata.version(distribution))
    except metadata.PackageNotFoundError:
        return "not-installed"


def qwen4_dependency_hint(
    *,
    need_transformers: bool = False,
    missing_packages: tuple[str, ...] | list[str] = (),
    installed_transformers: str | None = None,
) -> str:
    """Actionable setup hint when Qwen4-MoE / Qwen4Tokenizer dependencies are missing (issue #1401)."""
    parts: list[str] = []
    if need_transformers:
        ver = installed_transformers or _package_version("transformers")
        parts.append(f"qwen4_moe requires transformers>={QWEN4_MIN_TRANSFORMERS} (installed: {ver})")
    if missing_packages:
        pkgs = ", ".join(sorted(dict.fromkeys(str(p) for p in missing_packages)))
        parts.append(
            f"Qwen4Tokenizer (`tokenization_qwen4.py`) requires {pkgs} at import time "
            "(transformers' static check_imports() checks both tiktoken and xgrammar)"
        )
    detail = "; ".join(parts) if parts else "Qwen4-MoE dependencies are incomplete"
    return (
        f"{detail}. Install them on Python>=3.11 with `./run.sh --setup-only --setup dev,qwen4` "
        f"(or `uv pip install \"transformers>={QWEN4_MIN_TRANSFORMERS}\" \"tiktoken>=0.7\" \"xgrammar>=0.1\"`) "
        "(issue #1401)."
    )


def _use_kernels_env_disabled() -> bool:
    import os

    raw = os.environ.get("USE_KERNELS")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in ("0", "false", "no", "off")


def detect_hf_hub_linear_kernels(
    *,
    kernels_version: str | None = None,
    hub_cache: Path | None = None,
) -> dict[str, Any]:
    """Detect whether HF Hub `kernels` (e.g. `kernels-community/fla`, `kernels-community/mamba-ssm`) are
    available to transformers for accelerated linear attention (issue #1196)."""
    import os

    version = _package_version(HF_KERNELS_PACKAGE) if kernels_version is None else str(kernels_version)
    installed = version != "not-installed"
    env_disabled = _use_kernels_env_disabled()

    transformers_supports = installed
    if installed and kernels_version is None:
        try:
            from transformers.utils.import_utils import is_kernels_available

            transformers_supports = bool(is_kernels_available())
        except Exception:  # noqa: BLE001
            transformers_supports = installed

    if hub_cache is None:
        env_hub = os.environ.get("HF_HUB_CACHE")
        env_home = os.environ.get("HF_HOME")
        if env_hub:
            hub_cache = Path(env_hub)
        elif env_home:
            hub_cache = Path(env_home) / "hub"
        else:
            hub_cache = Path.home() / ".cache" / "huggingface" / "hub"

    cached_repos: list[str] = []
    for repo in HF_LINEAR_ATTENTION_KERNEL_REPOS:
        repo_dir = hub_cache / ("models--" + repo.replace("/", "--"))
        if repo_dir.is_dir():
            cached_repos.append(repo)

    enabled = bool(installed and transformers_supports and not env_disabled)
    return {
        "installed": installed,
        "version": version,
        "enabled": enabled,
        "env_disabled": env_disabled,
        "cached_repos": cached_repos,
    }


def linear_attention_kernels_state(
    flash_linear_attention: str,
    causal_conv1d: str,
    cuda_available: bool,
    *,
    hf_kernels: str = "not-installed",
) -> str:
    """Summarize whether fast linear-attention kernels can be used in this environment (issues #616, #1196)."""
    installed = [v != "not-installed" for v in (flash_linear_attention, causal_conv1d)]
    if not cuda_available:
        return "not-used-on-cpu"
    if all(installed):
        return "available"
    if hf_kernels != "not-installed":
        return "available-via-hf-kernels"
    if any(installed):
        return "partial"
    return "not-installed"


def collect() -> dict[str, Any]:
    """What this process can name. A module it cannot import is named as not installed, not left out.

    The values are put as plain types. `torch.__version__` is a str subclass, and the record writes a manifest
    with a dumper that represents only plain types, so a value that is not plain cannot be put in the record at
    all (issue #150).
    """
    info: dict[str, Any] = {
        "ablator": str(__version__),
        "python": str(platform.python_version()),
    }
    try:
        import torch
    except ImportError:
        # torch is named the way the other modules are when this process cannot import it, as the docstring says,
        # rather than raising before anything is named (issue #193).
        torch = None
    info["torch"] = str(torch.__version__) if torch is not None else "not-installed"
    info["cuda_available"] = bool(torch.cuda.is_available()) if torch is not None else False
    # The CUDA build torch was compiled against; None for a CPU build (issue #291).
    cuda_build = getattr(getattr(torch, "version", None), "cuda", None) if torch is not None else None
    info["torch_cuda"] = str(cuda_build) if cuda_build else "not-built-with-cuda"
    if torch is not None and torch.cuda.is_available():
        try:
            count = int(torch.cuda.device_count())
            if count > 0:
                info["gpu"] = str(torch.cuda.get_device_name(0))
                info["gpu_count"] = count
        except RuntimeError:
            pass
    for module in ("transformers", "lm_eval"):
        try:
            info[module] = str(__import__(module).__version__)
        except (ImportError, AttributeError):
            info[module] = "not-installed"
    # vLLM and linear-attention kernels are read from installed metadata: importing them can initialize CUDA or
    # heavy native extensions, and the version is all the record needs (issues #291, #616).
    info["vllm"] = _package_version("vllm")
    for key, distribution in LINEAR_ATTENTION_PACKAGES:
        info[key] = _package_version(distribution)
    hf_hub = detect_hf_hub_linear_kernels()
    info["hf_kernels"] = hf_hub["version"]
    info["linear_attention_kernels"] = linear_attention_kernels_state(
        info["flash_linear_attention"],
        info["causal_conv1d"],
        info["cuda_available"],
        hf_kernels=(hf_hub["version"] if hf_hub["enabled"] else "not-installed"),
    )
    for key, distribution in SOURCED.items():
        info[f"{key}_source"] = package_source(distribution)
    info["ablator_commit"] = ablator_commit()
    info["os"] = os_name()
    info["cpu"] = cpu_name()
    info["gpu_driver"] = gpu_driver() if info["cuda_available"] else "no-gpu"
    from .cuda_oom import ram_limit_info

    ram_info = ram_limit_info()
    if ram_info["limit_bytes"] is not None or ram_info["source"] is not None:
        info["ram_limit_bytes"] = ram_info["limit_bytes"]
        info["ram_limit_source"] = ram_info["source"]
        info["ram_swap_allowed"] = ram_info["swap_allowed"]
    return info


def _run(command: list[str]) -> str | None:
    """The first line a command printed, or None when it could not be run or answered nothing.

    A command that fails in any way names nothing: what the machine is called does not decide whether a run goes
    ahead.
    """
    try:
        proc = subprocess.run(command, capture_output=True, text=True, check=False, timeout=10)
    except Exception:  # noqa: BLE001
        return None
    line = proc.stdout.strip().splitlines()[0].strip() if proc.returncode == 0 and proc.stdout.strip() else ""
    return line or None


def package_source(distribution: str) -> str:
    """Where an installed package came from (issue #817).

    ``git <commit>`` for one installed from a checkout (``checkout_state`` names a changed one); ``index`` for a
    wheel or sdist from a package index, which the version names; ``not-installed``. A directory copied when it was
    installed, or one git does not hold as a checkout, is named as such: no commit names its code.
    """
    import json
    from importlib import metadata
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    try:
        text = metadata.distribution(distribution).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return "not-installed"
    if not text:
        return "index"
    try:
        url = json.loads(text)
    except ValueError:
        return "unknown"
    if not isinstance(url, dict):
        return "unknown"
    vcs = url.get("vcs_info") or {}
    if vcs.get("commit_id"):
        return f"git {vcs['commit_id']}"
    parsed = urlparse(str(url.get("url") or ""))
    if parsed.scheme != "file":
        return "unknown"
    if not (url.get("dir_info") or {}).get("editable"):
        # copied into the venv when it was installed: the directory now may hold other code than what was copied
        return "a local directory, copied when installed"
    return checkout_state(Path(url2pathname(parsed.path)))


# What `ablator vendor` writes into a checkout it built (vendor.STAMP_NAME)
VENDOR_STAMP = ".ablator-vendor.json"
# Run in each submodule that differs from its own HEAD: its path, its change, and each untracked file with its
# content. A clean submodule prints nothing, so a clean checkout with submodules is named by its commit alone.
SUBMODULE_CHANGE = ("if [ -n \"$(git status --porcelain)\" ]; then "
                    "printf '%s\\0' \"$displaypath\"; git diff --binary HEAD; "
                    "git ls-files -z --others --exclude-standard | "
                    "xargs -0 -r sh -c 'for f; do printf \"%s\\0\" \"$f\"; cat -- \"$f\"; done' _; fi")


def checkout_state(where: Path) -> str:
    """``git <commit>`` for the checkout at ``where``, with ``+dirty <digest>`` when its files differ from it.

    The digest covers the change to the tracked files and the untracked files git does not ignore, which an
    editable install imports as well, so two runs on one commit with different changes are named apart. A
    directory that is not the top of a checkout (one inside another project's repository included) names no
    commit.
    """
    import hashlib

    where = Path(where)
    top = _run(["git", "-C", str(where), "rev-parse", "--show-toplevel"])
    if not top or Path(top).resolve() != where.resolve():
        # Remote sync environments (e.g. Colab without .git) can carry the local checkout's
        # precomputed state via ABLATOR_SOURCE_CHECKOUT_STATE for the ablator root only (issue #1398).
        override = (os.environ.get("ABLATOR_SOURCE_CHECKOUT_STATE") or "").strip()
        if override.startswith("git ") and where.resolve() == Path(__file__).resolve().parents[2].resolve():
            return override
        return "a local directory, not a git checkout"
    head = _run(["git", "-C", str(where), "rev-parse", "HEAD"])
    if not head:
        return "a local directory, not a git checkout"
    try:
        change = subprocess.run(["git", "-C", str(where), "diff", "--binary", "HEAD"], capture_output=True,
                                check=False, timeout=120)
        # the stamp `ablator vendor` writes into the checkout names the venv it built for, not code
        others = subprocess.run(["git", "-C", str(where), "ls-files", "-z", "--others", "--exclude-standard", "--",
                                 ".", f":(exclude){VENDOR_STAMP}"], capture_output=True, check=False, timeout=120)
        # a submodule's own change is not in the diff above, which names only that it changed
        nested = subprocess.run(["git", "-C", str(where), "submodule", "foreach", "--quiet", "--recursive",
                                 SUBMODULE_CHANGE], capture_output=True, check=False, timeout=300)
    except Exception:  # noqa: BLE001
        return f"git {head}+unread"
    if change.returncode != 0 or others.returncode != 0 or nested.returncode != 0:
        return f"git {head}+unread"
    untracked = sorted(name for name in others.stdout.decode("utf-8", "surrogateescape").split("\0") if name)
    if not change.stdout and not untracked and not nested.stdout:
        return f"git {head}"
    digest = hashlib.sha256(change.stdout)
    digest.update(b"\0submodules\0" + nested.stdout)
    for name in untracked:
        digest.update(b"\0" + name.encode("utf-8", "surrogateescape") + b"\0")
        try:
            digest.update((where / name).read_bytes())
        except OSError:
            digest.update(b"<unreadable>")
    return f"git {head}+dirty {digest.hexdigest()[:16]}"


def ablator_commit() -> str:
    """The commit of the checkout this ablator runs from (issue #547).

    A run is made from main, and the card names this commit as the version the weights were made with. The
    package version alone does not name the code, since it is not bumped on every merge. An install that is not a
    git checkout names no commit.

    git finds the repository by walking up from the package, so an install inside another project's checkout
    would find that project. The commit is named only when that repository is ablator's own: it tracks this
    package at `src/ablator` (PR #556 review round 8).
    """
    package = Path(__file__).resolve().parent
    top = _run(["git", "-C", str(package), "rev-parse", "--show-toplevel"])
    if not top or Path(top).resolve() / "src" / "ablator" != package:
        override = (os.environ.get("ABLATOR_SOURCE_COMMIT") or "").strip()
        if re.fullmatch(r"[0-9a-fA-F]{40}", override):
            return override.lower()
        return "unknown"
    if not _run(["git", "-C", str(package), "ls-files", "--error-unmatch", "__init__.py"]):
        return "unknown"
    return _run(["git", "-C", str(package), "rev-parse", "HEAD"]) or "unknown"


def os_name(release: Path = Path("/etc/os-release")) -> str:
    """The OS as its release file names it, such as `Ubuntu 24.04.5 LTS` (issue #547).

    The kernel version is left out: the card names the OS at the level a reader installs.
    """
    try:
        for line in release.read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"') or "unknown"
    except OSError:
        pass
    return f"{platform.system()} {platform.release()}".strip() or "unknown"


def cpu_name(cpuinfo: Path = Path("/proc/cpuinfo")) -> str:
    """The CPU model the kernel names, or what the platform module answers off Linux (issue #547)."""
    try:
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip() or "unknown"
    except OSError:
        pass
    return platform.processor() or "unknown"


def gpu_driver() -> str:
    """The NVIDIA driver version nvidia-smi answers, or `unknown` when it answers nothing (issue #547)."""
    return _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]) or "unknown"


def diff(original: dict[str, Any], reproduced: dict[str, Any]) -> dict[str, Any]:
    """The fields the two runs named differently, and what that difference can be called.

    A field one side named nothing cannot be compared, so the record names which side named it. When the original
    run named no environment at all, the severity is not judged: there is no reading on that side.
    """
    empty = {"severity": "not_judged", "changed": [], "changes_the_reading": [], "names_only": [],
            "not_classified": [], "not_compared": [], "values": {}}
    if not original or not reproduced:
        side = "original" if not original else "reproduce"
        return {**empty, "reason": f"the {side} run named no environment"}

    fields = sorted(set(original) | set(reproduced))
    changed = [f for f in fields if original.get(f) is not None and reproduced.get(f) is not None
               and original[f] != reproduced[f]]
    not_compared = [f for f in fields if original.get(f) is None or reproduced.get(f) is None]
    severity = ("same" if not changed else
                "changes_the_reading" if any(f in CHANGES_THE_READING for f in changed) else "names_only")

    return {"severity": severity,
            "changed": changed,
            "changes_the_reading": sorted(f for f in changed if f in CHANGES_THE_READING),
            "names_only": sorted(f for f in changed if f in NAMES_ONLY),
            "not_classified": sorted(f for f in changed if f not in CHANGES_THE_READING and f not in NAMES_ONLY),
            "not_compared": not_compared,
            "values": {f: [original[f], reproduced[f]] for f in changed}}


def _iter_config_blocks(config: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Walk top-level and nested text/language config dicts using stdlib only."""
    blocks: list[tuple[str, dict[str, Any]]] = []
    seen: set[int] = set()
    stack: list[tuple[str, Any]] = [("root", config)]
    while stack:
        where, node = stack.pop()
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        blocks.append((where, node))
        for subkey in ("text_config", "language_config", "llm_config"):
            child = node.get(subkey)
            if isinstance(child, dict):
                stack.append((f"{where}.{subkey}", child))
    return blocks


def has_linear_attention_config(config: dict[str, Any] | None) -> tuple[bool, str]:
    """Whether a Hugging Face model config includes linear-attention layers (issue #616)."""
    if not isinstance(config, dict) or not config:
        return False, "no model config provided"
    for where, block in _iter_config_blocks(config):
        model_type = block.get("model_type")
        if isinstance(model_type, str):
            norm = model_type.strip().lower().replace("-", "_")
            if norm in LINEAR_ATTENTION_MODEL_TYPES or any(
                tok in norm for tok in ("linear_attn", "linear_attention", "gated_delta", "deltanet", "qwen3_next",
                                        "qwen3next", "qwen3_5", "qwen3_6")
            ):
                return True, f"model_type={model_type!r} on {where}"
        archs = block.get("architectures")
        if isinstance(archs, list):
            for arch in archs:
                if not isinstance(arch, str):
                    continue
                lowered = arch.lower()
                matched = next((tok for tok in LINEAR_ATTENTION_ARCH_TOKENS if tok in lowered), None)
                if matched:
                    return True, f"architecture={arch!r} on {where}"
        layer_types = block.get("layer_types")
        if isinstance(layer_types, list):
            for entry in layer_types:
                if not isinstance(entry, str):
                    continue
                lowered = entry.strip().lower().replace("-", "_")
                if any(tok in lowered for tok in LINEAR_ATTENTION_LAYER_TOKENS):
                    return True, f"layer_types contains {entry!r} on {where}"
        for key in LINEAR_ATTENTION_CONFIG_KEYS:
            value = block.get(key)
            if value is not None and value is not False and value != "" and value != [] and value != {}:
                return True, f"config key {key!r} is set on {where}"
    return False, "no linear-attention markers in config"


def _hf_hub_cache_root() -> Path:
    import os

    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def load_model_config_local(model: str | Path, revision: str | None = None) -> tuple[dict[str, Any] | None, str]:
    """Read a model's `config.json` from a local path or the local Hugging Face hub cache without network calls
    (issue #616)."""
    import json

    text = str(model).strip()
    if not text:
        return None, "no model given"
    candidate = Path(text)
    if candidate.is_file() and candidate.name == "config.json":
        cfg_path = candidate
    elif candidate.is_dir():
        cfg_path = candidate / "config.json"
    else:
        cache_dir = _hf_hub_cache_root() / ("models--" + text.replace("/", "--"))
        cfg_path = None
        if cache_dir.is_dir():
            snapshots = cache_dir / "snapshots"
            repo_root = cache_dir.resolve()
            refs_root = (cache_dir / "refs").resolve()
            snaps_root = snapshots.resolve() if snapshots.is_dir() else None
            rev = revision
            if rev is None:
                ref_main = cache_dir / "refs" / "main"
                if ref_main.is_file():
                    try:
                        rev = ref_main.read_text(encoding="utf-8").strip()
                    except (OSError, UnicodeError):
                        rev = None
            else:
                try:
                    ref_cand = (cache_dir / "refs" / rev).resolve()
                    if ref_cand.is_relative_to(refs_root) and ref_cand.is_file():
                        rev = ref_cand.read_text(encoding="utf-8").strip()
                except (OSError, UnicodeError):
                    pass
            if rev and snaps_root is not None:
                try:
                    snap_dir = (snapshots / rev).resolve()
                    if snap_dir.is_relative_to(snaps_root) and snap_dir != snaps_root and snap_dir.is_dir():
                        snap_cfg = (snap_dir / "config.json").resolve()
                        # Standard HF hub snapshots symlink config.json into the repo's own `blobs/` directory,
                        # so allow targets anywhere inside `repo_root` while still rejecting external traversal.
                        if snap_cfg.is_relative_to(repo_root) and snap_cfg.is_file():
                            cfg_path = snap_cfg
                except OSError:
                    cfg_path = None
        if cfg_path is None:
            return None, "config.json not found locally or in HF cache"
    if not cfg_path.is_file():
        return None, f"{cfg_path} does not exist"
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        return None, f"could not parse {cfg_path}: {exc}"
    if not isinstance(data, dict):
        return None, f"{cfg_path} is not a JSON object"
    return data, str(cfg_path)


def linear_attention_check(model: str | Path | None = None, revision: str | None = None, *,
                           config: dict[str, Any] | None = None,
                           env_info: dict[str, Any] | None = None,
                           device: str | None = None) -> dict[str, Any]:
    """Check whether a model uses linear attention and whether the accelerated kernels are installed (issue #616).

    Never raises or stops a run: returns a plain dict describing the config check, installed kernels, and an
    optional warning message when linear attention is present without usable fast kernels.
    """
    source = "provided config"
    if config is None and model is not None:
        config, source = load_model_config_local(model, revision)
    uses_la, reason = has_linear_attention_config(config)
    kernels = {
        key: (str(env_info[key]) if env_info is not None and key in env_info else _package_version(dist))
        for key, dist in LINEAR_ATTENTION_PACKAGES
    }
    if env_info is not None:
        raw_hf = env_info.get("hf_kernels") if "hf_kernels" in env_info else env_info.get("kernels", "not-installed")
        hf_hub = detect_hf_hub_linear_kernels(kernels_version=str(raw_hf or "not-installed"))
    else:
        hf_hub = detect_hf_hub_linear_kernels()
    kernels["hf_kernels"] = hf_hub["version"]
    hf_kernels_active = bool(hf_hub["enabled"])
    missing = (
        []
        if hf_kernels_active
        else [dist for key, dist in LINEAR_ATTENTION_PACKAGES if kernels[key] == "not-installed"]
    )
    if env_info is not None and "cuda_available" in env_info:
        cuda_available = bool(env_info["cuda_available"])
    else:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except ImportError:
            cuda_available = False
    # If the caller explicitly selected a non-CUDA device (e.g. --device cpu), CUDA kernels will not run even on a
    # machine with a GPU.
    device_allows_cuda = True
    if device is not None:
        dev_norm = str(device).strip().lower()
        if dev_norm and dev_norm != "auto" and not dev_norm.startswith("cuda"):
            device_allows_cuda = False
    cuda_active = cuda_available and device_allows_cuda
    state = linear_attention_kernels_state(
        kernels["flash_linear_attention"],
        kernels["causal_conv1d"],
        cuda_active,
        hf_kernels=(hf_hub["version"] if hf_kernels_active else "not-installed"),
    )
    warning: str | None = None
    if uses_la and missing:
        warning = (
            f"model config uses linear attention ({reason}), but kernel packages are not installed: "
            f"{', '.join(missing)}. Generation will fall back to transformers' slower reference PyTorch "
            f"implementation (install with `./run.sh --setup linear-attention` or `--with-linear-attention`, "
            f"or install HF `kernels`)."
        )
    elif uses_la and not cuda_active:
        why_no_cuda = f"device={device!r}" if (cuda_available and not device_allows_cuda) else "CUDA is unavailable"
        warning = (
            f"model config uses linear attention ({reason}), and kernel packages are installed, but {why_no_cuda} "
            f"({state}). Generation will fall back to transformers' slower reference PyTorch implementation."
        )
    return {
        "uses_linear_attention": uses_la,
        "reason": reason,
        "config_source": source,
        "kernels": kernels,
        "hf_kernels_cached_repos": hf_hub["cached_repos"],
        "kernels_state": state,
        "missing_kernels": missing,
        "warning": warning,
    }


_MPL_IMPORT_LOCK = threading.Lock()


def import_matplotlib_pyplot() -> Any | None:
    """Import ``matplotlib.pyplot`` with the headless ``Agg`` backend (issue #1456).

    Jupyter and Google Colab kernels export ``MPLBACKEND=module://matplotlib_inline.backend_inline``,
    which causes ``import matplotlib`` to raise ``ValueError`` before ``matplotlib.use("Agg")`` can
    execute when running inside an isolated virtualenv that lacks ``matplotlib_inline``.
    """
    with _MPL_IMPORT_LOCK:
        prev_backend = os.environ.get("MPLBACKEND")
        try:
            import matplotlib
        except ImportError:
            return None
        except ValueError:
            if not prev_backend or prev_backend.strip().lower() == "agg":
                raise
            for mod_name in [k for k in sys.modules if k == "matplotlib" or k.startswith("matplotlib.")]:
                sys.modules.pop(mod_name, None)
            if os.environ.get("MPLBACKEND") == prev_backend:
                os.environ["MPLBACKEND"] = "Agg"
            try:
                import matplotlib
            except ImportError:
                return None

        matplotlib.use("Agg")
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        return plt
