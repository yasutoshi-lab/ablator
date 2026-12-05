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
from typing import Any

from . import __version__

# The CUDA build torch runs on and the vLLM version decide the kernels a judge or a generation reads through, so a
# difference there is two readings (issue #291).
CHANGES_THE_READING = ("torch", "torch_cuda", "cuda_available", "gpu", "gpu_count", "transformers", "vllm")
NAMES_ONLY = ("python", "ablator", "lm_eval")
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
    return info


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
