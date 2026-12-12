"""The placement of a GGUF fitted to this host's card and RAM (issue #778).

llama.cpp's own fitting (`llama-fit-params`) decides how much of the model the card holds: it measures the model,
the context and the compute buffers against the card's free memory and names the layers and the expert tensors
that go to the CPU. ablator runs it with the context the run asks for, refuses a fit that shrank that context, and
checks the host memory the placement needs against the RAM the server may take, since the fit reads the card only.
That host memory is llama.cpp's own estimate for the fitted placement (`llama-fit-params --fit-print`): the weights,
the context and the compute buffers it keeps on the host, so it grows with the context the run asks for.

The fitted arguments are passed to the server as they are, with fitting turned off, so the server runs the
placement the record names rather than one it fitted again at start.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .engine import LlamaCpp

GIB = 2**30
# Host memory the server takes beyond llama.cpp's estimate of its buffers: the process itself. On Qwen3.6-35B-A3B
# BF16 at 8 slots of 32768 tokens the estimate was 25.0 GiB, and the server ran under a 48 GiB cap.
HOST_OVERHEAD_BYTES = 4 * GIB
MIB = 2**20
# The share of the RAM ceiling the server is given when no cap is named, so the OS and other work keep the rest.
DEFAULT_RAM_SHARE = 0.8


@dataclass
class Fit:
    ctx: int
    n_gpu_layers: int
    overrides: list[str] = field(default_factory=list)
    tensor_split: str | None = None
    host_bytes: int = 0

    def args(self) -> list[str]:
        out = ["-c", str(self.ctx), "-ngl", str(self.n_gpu_layers)]
        if self.tensor_split:
            out += ["-ts", self.tensor_split]
        if self.overrides:
            out += ["-ot", ",".join(self.overrides)]
        return out


def parse_fit(stdout: str) -> Fit:
    """The arguments `llama-fit-params` printed: ``-c N -ngl N [-ts ...] [-ot "pattern=buffer,..."]``."""
    lines = [line for line in stdout.splitlines() if line.strip().startswith("-c ")]
    if not lines:
        raise RuntimeError(f"llama-fit-params printed no fitted arguments: {stdout[-500:]!r}")
    words = shlex.split(lines[-1])
    fit, i = Fit(ctx=0, n_gpu_layers=0), 0
    while i < len(words):
        flag, value = words[i], words[i + 1] if i + 1 < len(words) else None
        if value is None:
            raise RuntimeError(f"llama-fit-params printed {flag} without a value")
        if flag == "-c":
            fit.ctx = int(value)
        elif flag == "-ngl":
            fit.n_gpu_layers = int(value)
        elif flag == "-ts":
            fit.tensor_split = value
        elif flag == "-ot":
            fit.overrides = [o for o in value.split(",") if o]
        else:
            raise RuntimeError(f"llama-fit-params printed {flag}, which this reader does not know")
        i += 2
    return fit


def _walk_limits(root: Path, rel: str, name: str, ceiling: int) -> int:
    """The smallest ``name`` limit on the cgroup ``root/rel`` and the cgroups above it."""
    node = root / rel.strip("/") if rel.strip("/") else root
    while True:
        try:
            value = (node / name).read_text().strip()
            if value != "max":
                ceiling = min(ceiling, int(value))
        except (OSError, ValueError):
            pass
        if node == root or root not in node.parents:
            return ceiling
        node = node.parent


def ram_ceiling(cgroup_root: Path = Path("/sys/fs/cgroup"), proc_cgroup: Path = Path("/proc/self/cgroup")) -> int:
    """The host memory this process may use: the smallest limit set on its cgroup or any cgroup above it, when one
    is below the RAM, else the RAM. cgroup v2 names the limit ``memory.max`` on the unified hierarchy; cgroup v1
    names it ``memory.limit_in_bytes`` on the memory controller's own hierarchy (an unset v1 limit is a number past
    the RAM, which the comparison with the RAM drops)."""
    ceiling = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        lines = proc_cgroup.read_text().splitlines()
    except OSError:
        return ceiling
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        _, controllers, rel = parts
        if controllers == "":
            ceiling = _walk_limits(cgroup_root, rel, "memory.max", ceiling)
        elif "memory" in controllers.split(","):
            ceiling = _walk_limits(cgroup_root / "memory", rel, "memory.limit_in_bytes", ceiling)
    return ceiling


def fit(engine: LlamaCpp, gguf: Path, *, ctx_per_slot: int, slots: int, ram_budget: int,
        fit_target_mib: int = 1024, extra: list[str] | None = None, run: Callable = subprocess.run) -> Fit:
    """The placement of ``gguf`` for ``slots`` streams of ``ctx_per_slot`` tokens on this host."""
    ctx = ctx_per_slot * slots
    cmd = [str(engine.program("llama-fit-params")), "-m", str(gguf), "-c", str(ctx), "-np", str(slots),
           "-fa", "on", "-fitt", str(fit_target_mib), "-fitc", str(ctx), *(extra or [])]
    res = run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"llama-fit-params could not fit {gguf.name} for {slots} x {ctx_per_slot} tokens on this "
                           f"card (exit {res.returncode}): {res.stderr[-800:]}")
    placed = parse_fit(res.stdout)
    if placed.ctx < ctx:
        raise RuntimeError(f"the fit shrank the context to {placed.ctx} tokens, below the {ctx} the run asks for "
                           f"({slots} x {ctx_per_slot}); ask for fewer slots or a shorter context")
    placed.host_bytes = host_bytes(engine, gguf, placed, slots=slots, extra=extra, run=run)
    need = placed.host_bytes + HOST_OVERHEAD_BYTES
    if need > ram_budget:
        raise RuntimeError(f"llama.cpp estimates {placed.host_bytes / GIB:.1f} GiB of host memory for this placement "
                           f"(weights, context and compute buffers left on the host); with "
                           f"{HOST_OVERHEAD_BYTES / GIB:.0f} GiB for the process that is {need / GIB:.1f} GiB, over "
                           f"the {ram_budget / GIB:.1f} GiB the server may take. A card with more free memory, a "
                           "host with more RAM, or a shorter context is needed")
    return placed


def parse_print(stdout: str) -> dict[str, int]:
    """The memory `llama-fit-params --fit-print` estimates, per device: ``<device> <model> <context> <compute>``
    in MiB, summed per device and returned in bytes."""
    out = {}
    for line in stdout.splitlines():
        m = re.fullmatch(r"\s*(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s*", line)
        if m:
            out[m.group(1)] = sum(int(m.group(i)) for i in (2, 3, 4)) * MIB
    if "Host" not in out:
        raise RuntimeError(f"llama-fit-params --fit-print named no host memory: {stdout[-500:]!r}")
    return out


def host_bytes(engine: LlamaCpp, gguf: Path, placed: Fit, *, slots: int, extra: list[str] | None = None,
               run: Callable = subprocess.run) -> int:
    """llama.cpp's estimate of the host memory ``placed`` takes: weights, context and compute buffers."""
    cmd = [str(engine.program("llama-fit-params")), "-m", str(gguf), "-np", str(slots), "-fa", "on",
           *placed.args(), "-fitp", "on", *(extra or [])]
    res = run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"llama-fit-params --fit-print failed (exit {res.returncode}): {res.stderr[-800:]}")
    return parse_print(res.stdout)["Host"]
