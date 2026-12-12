"""`ablator-strata`: build Strata's qwen35moe engine for BF16 weights and measure it (issue #778).

    ablator-strata build
    ablator-strata bench --gguf <BF16 GGUF> --ctx 4096 --tg 64 --pp 512

The engine reads a BF16 GGUF with neither the weights nor the activations quantized. Its host memory holds only the
routed experts that are not in VRAM (STRATA_Q36_LOW_RAM), so a model whose BF16 experts exceed the host's RAM runs; the
run is capped at --ram-gib through a systemd scope, as the llama.cpp plugin's server is.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import build as build_mod

GIB = 1 << 30
DEFAULT_OUT = "vendor/.plugin/strata"


def capped(argv: list[str], *, ram_gib: float | None, unit: str | None) -> list[str]:
    """argv run under a RAM cap of ram_gib (no swap), or as it is when ram_gib is None."""
    if ram_gib is None:
        return argv
    if shutil.which("systemd-run") is None:
        raise RuntimeError("systemd-run is not on PATH, so the RAM cap cannot be set; pass --no-ram-cap to run "
                           "without one")
    head = ["systemd-run", "--user", "--scope", "--quiet", "--collect"]
    if unit:
        head.append(f"--unit={unit}")
    return [*head, f"-pMemoryMax={int(ram_gib * GIB)}", "-pMemorySwapMax=0", *argv]


def bench_argv(engine: build_mod.StrataBuild, gguf: Path, *, ctx: int, pp: int, tg: int,
               cpu_threads: int | None) -> list[str]:
    # The engine's --bench-pp / --bench-tg decode one token a step (no MTP drafts), so no draft count is passed.
    argv = [str(engine.program()), "--model", str(gguf), "--max-context", str(ctx)]
    # the engine reads a prompt of at least one token before it decodes, so the prompt is always named
    argv += ["--bench-pp", str(pp)]
    if tg:
        argv += ["--bench-tg", str(tg)]
    if cpu_threads:
        argv += ["--cpu-threads", str(cpu_threads)]
    return argv


def engine_env(base: dict | None = None) -> dict:
    """The environment the engine runs in: the low-RAM placement on."""
    return {**(os.environ if base is None else base), "STRATA_Q36_LOW_RAM": "1"}


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ablator-strata", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="clone vendor/strata's pin, apply ablator's patches and build strata-q36")
    b.add_argument("--vendor-dir", default="vendor")
    b.add_argument("--out", default=DEFAULT_OUT, help=f"where the clone and the build go (default {DEFAULT_OUT})")
    b.add_argument("--archs", default=None, help="CUDA compute capabilities (default: the cards on this host)")
    b.add_argument("--jobs", type=int, default=None)
    r = sub.add_parser("bench", help="prompt and decode speed of the BF16 engine on a GGUF")
    r.add_argument("--vendor-dir", default="vendor")
    r.add_argument("--out", default=DEFAULT_OUT)
    r.add_argument("--gguf", required=True)
    r.add_argument("--ctx", type=int, default=4096)
    r.add_argument("--pp", type=_positive, default=512,
                   help="prompt tokens read before decoding (at least 1: the engine always reads a prompt first)")
    r.add_argument("--tg", type=int, default=64, help="tokens to decode (0: none)")
    r.add_argument("--cpu-threads", type=int, default=None)
    cap = r.add_mutually_exclusive_group()
    cap.add_argument("--ram-gib", type=float, default=48.0, help="RAM the run may take (default 48)")
    cap.add_argument("--no-ram-cap", action="store_true", help="run without a RAM cap")
    r.add_argument("--unit", default=None, help="systemd unit name of the capped run")
    return ap


def main(argv: list[str] | None = None, *, run=subprocess.run) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "build":
            made = build_mod.build(Path(args.vendor_dir), Path(args.out), archs=args.archs, jobs=args.jobs, run=run)
            print(f"built: {made.program()} ({made.commit[:12]}, sm_{made.gpu_archs})")
            return 0
        if args.tg < 0 or args.pp + args.tg > args.ctx:
            # the engine's bench loop does not stop at the context, so a run past it would write past its caches
            raise RuntimeError(f"--pp {args.pp} + --tg {args.tg} must fit --ctx {args.ctx} (and --tg be at least 0)")
        engine = build_mod.locate(Path(args.out), Path(args.vendor_dir))
        argv2 = capped(bench_argv(engine, Path(args.gguf), ctx=args.ctx, pp=args.pp, tg=args.tg,
                                  cpu_threads=args.cpu_threads),
                       ram_gib=None if args.no_ram_cap else args.ram_gib, unit=args.unit)
        return run(argv2, env=engine_env(), check=False).returncode
    except (RuntimeError, OSError) as exc:
        print(f"ablator-strata: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
