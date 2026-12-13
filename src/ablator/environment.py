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

import platform
import subprocess
from pathlib import Path
from typing import Any

from . import __version__

# The CUDA build torch runs on and the vLLM version decide the kernels a judge or a generation reads through, so a
# difference there is two readings (issue #291).
# A package installed from a checkout (issue #817) is named by the commit too: two checkouts of one version are
# two codes.
CHANGES_THE_READING = ("torch", "torch_cuda", "cuda_available", "gpu", "gpu_count", "transformers", "vllm",
                       "transformers_source", "vllm_source")
# The commit, the OS, the CPU and the driver name the machine a card reports, and a difference there does not by
# itself make two readings different (issue #547).
NAMES_ONLY = ("python", "ablator", "lm_eval", "lm_eval_source", "ablator_commit", "os", "cpu", "gpu_driver")
# The packages `ablator vendor` installs from a pinned checkout, by the name the record gives them
SOURCED = {"transformers": "transformers", "lm_eval": "lm_eval", "vllm": "vllm"}
SEVERITIES = ("changes_the_reading", "names_only", "same", "not_judged")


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
        info["gpu"] = str(torch.cuda.get_device_name(0))
        info["gpu_count"] = int(torch.cuda.device_count())
    for module in ("transformers", "lm_eval"):
        try:
            info[module] = str(__import__(module).__version__)
        except (ImportError, AttributeError):
            info[module] = "not-installed"
    # vLLM is read from its installed metadata: importing it starts its own setup, and the version is all the record
    # needs (issue #291).
    from importlib import metadata

    try:
        info["vllm"] = str(metadata.version("vllm"))
    except metadata.PackageNotFoundError:
        info["vllm"] = "not-installed"
    for key, distribution in SOURCED.items():
        info[f"{key}_source"] = package_source(distribution)
    info["ablator_commit"] = ablator_commit()
    info["os"] = os_name()
    info["cpu"] = cpu_name()
    info["gpu_driver"] = gpu_driver() if info["cuda_available"] else "no-gpu"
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
