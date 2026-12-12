"""The placement of a GGUF fitted to this host's card and RAM (issue #778).

llama.cpp's own fitting (`llama-fit-params`) decides how much of the model the card holds: it measures the model,
the context and the compute buffers against the card's free memory and names the layers and the expert tensors
that go to the CPU. ablator runs it with the context the run asks for, refuses a fit that shrank that context, and
checks what the fit leaves on the CPU against the RAM the server may take, since the fit reads the card only.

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
# Host memory the server takes beyond the weights it keeps on the CPU: the host-side compute buffers and the
# process itself. Measured on Qwen3.6-35B-A3B BF16 with 16 layers of experts on the CPU (8 slots of 32768 tokens):
# the server ran under a 48 GiB cap with 24 GiB of expert weights on the CPU.
HOST_OVERHEAD_BYTES = 4 * GIB
# The share of the RAM ceiling the server is given when no cap is named, so the OS and other work keep the rest.
DEFAULT_RAM_SHARE = 0.8


@dataclass
class Fit:
    ctx: int
    n_gpu_layers: int
    overrides: list[str] = field(default_factory=list)
    tensor_split: str | None = None
    cpu_bytes: int = 0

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


def cpu_bytes(gguf: Path, fit: Fit) -> int:
    """The bytes of weights the fit leaves in host memory. Counted on the CPU: the tensors an override sends there,
    the layers below the ones the card holds, the token embedding (llama.cpp keeps the input layer on the CPU), and
    the other tensors outside the layers (the output layer) unless the card holds every layer and the output too.
    Tensors the model does not use are counted as well, so the figure errs high."""
    import gguf as gguf_py

    reader = gguf_py.GGUFReader(str(gguf))
    arch = reader.fields["general.architecture"].contents()
    n_layer = int(reader.fields[f"{arch}.block_count"].contents())
    on_cpu = [re.compile(o.rsplit("=", 1)[0]) for o in fit.overrides if o.rsplit("=", 1)[-1].upper() == "CPU"]
    first_gpu_layer = max(0, n_layer - fit.n_gpu_layers)
    output_on_gpu = fit.n_gpu_layers > n_layer
    total = 0
    for t in reader.tensors:
        m = re.match(r"blk\.(\d+)\.", t.name)
        if m is not None:
            here = int(m.group(1)) < first_gpu_layer
        else:
            here = t.name.startswith("token_embd") or not output_on_gpu
        if here or any(p.search(t.name) for p in on_cpu):
            total += int(t.n_bytes)
    return total


def ram_ceiling(cgroup_root: Path = Path("/sys/fs/cgroup"), proc_cgroup: Path = Path("/proc/self/cgroup")) -> int:
    """The host memory this process may use: the smallest limit set on its cgroup or any cgroup above it, when one
    is below the RAM, else the RAM."""
    ceiling = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        rel = proc_cgroup.read_text().strip().split("::", 1)[-1].strip("/")
    except OSError:
        return ceiling
    node = cgroup_root / rel if rel else cgroup_root
    while True:
        try:
            value = (node / "memory.max").read_text().strip()
            if value != "max":
                ceiling = min(ceiling, int(value))
        except (OSError, ValueError):
            pass
        if node == cgroup_root or cgroup_root not in node.parents:
            return ceiling
        node = node.parent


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
    placed.cpu_bytes = cpu_bytes(gguf, placed)
    need = placed.cpu_bytes + HOST_OVERHEAD_BYTES
    if need > ram_budget:
        raise RuntimeError(f"the fit leaves {placed.cpu_bytes / GIB:.1f} GiB of weights on the CPU; with "
                           f"{HOST_OVERHEAD_BYTES / GIB:.0f} GiB for the server that is {need / GIB:.1f} GiB, over "
                           f"the {ram_budget / GIB:.1f} GiB the server may take. A card with more free memory, or "
                           "a host with more RAM, is needed for this model at this context")
    return placed
