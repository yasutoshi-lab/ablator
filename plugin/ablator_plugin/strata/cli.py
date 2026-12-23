"""`ablator-strata`: build Strata's qwen35moe engine for BF16 weights and measure it (issue #778).

    ablator-strata build
    ablator-strata bench --gguf <BF16 GGUF> --ctx 4096 --tg 64 --pp 512
    ablator-strata serve --gguf <BF16 GGUF> --port 8000 --record-file server.json

The engine reads a BF16 GGUF with neither the weights nor the activations quantized. Its host memory holds only the
routed experts that are not in VRAM (STRATA_Q36_LOW_RAM), so a model whose BF16 experts exceed the host's RAM runs; the
run is capped at --ram-gib through a systemd scope, as the llama.cpp plugin's server is.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from ..args import port, positive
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


# Shared with the llama.cpp plugin (issue #861).
_positive = positive


def tokenizer_dir(args, gguf: Path, download: Callable | None = None) -> Path:
    """The checkpoint's tokenizer files: --tokenizer-dir, or the checkpoint the GGUF's sidecar names it was converted
    from, read from the Hugging Face cache (downloaded there when missing)."""
    from ..llama_cpp.convert import verified_source
    from .serve import TOKENIZER_FILES, TOKENIZER_OPTIONAL

    if args.tokenizer_dir:
        return Path(args.tokenizer_dir)
    source = verified_source(gguf)
    if not source or not source.get("repo") or not source.get("revision"):
        raise RuntimeError(f"{gguf} has no sidecar naming the checkpoint it was converted from; name the "
                           "checkpoint's tokenizer folder with --tokenizer-dir")
    if Path(source["repo"]).is_absolute():
        # a local checkpoint (`ablator-llama-cpp convert --model <dir>`): when the sidecar records a
        # `tokenizer_digest`, verify only the tokenizer/config files without re-hashing multi-GB weight shards
        # (issue #1078). Older sidecars without `tokenizer_digest` fall back to the full directory digest.
        from ablator.artifacts import artifact_hashes, content_digest
        from ..llama_cpp.convert import tokenizer_content_digest

        local = Path(source["repo"])
        tok_expected = source.get("tokenizer_digest")
        if tok_expected is not None:
            try:
                now = tokenizer_content_digest(local)
            except OSError:
                now = None
            if now != tok_expected:
                raise RuntimeError(f"{local} no longer holds the checkpoint {gguf} was converted from; name the "
                                   "checkpoint's tokenizer folder with --tokenizer-dir")
            return local
        try:
            now = content_digest(artifact_hashes(local))
        except OSError:
            now = None
        if now != source["revision"]:
            raise RuntimeError(f"{local} no longer holds the checkpoint {gguf} was converted from; name the "
                               "checkpoint's tokenizer folder with --tokenizer-dir")
        return local
    if download is None:
        from huggingface_hub import snapshot_download as download
    return Path(download(source["repo"], revision=source["revision"], allow_patterns=[*TOKENIZER_FILES, *TOKENIZER_OPTIONAL]))


# strata-q36 keeps at most this many sessions; a larger count would run with fewer slots than the record names
MAX_SLOTS = 8


def _slots(text: str) -> int:
    value = int(text)
    if not 1 <= value <= MAX_SLOTS:
        raise argparse.ArgumentTypeError(f"must be from 1 to {MAX_SLOTS}, the engine's session limit")
    return value


_port = port


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ablator-strata", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="clone vendor/strata's pin, apply ablator's patches and build strata-q36")
    b.add_argument("--vendor-dir", default="vendor")
    b.add_argument("--out", default=DEFAULT_OUT, help=f"where the clone and the build go (default {DEFAULT_OUT})")
    b.add_argument("--archs", default=None, help="CUDA compute capabilities (default: the cards on this host)")
    b.add_argument("--jobs", type=_positive, default=None,
                   help="parallel compile jobs (default: the CPU count, at most 16, as the vendored builds read it)")
    r = sub.add_parser("bench", help="prompt and decode speed of the BF16 engine on a GGUF")
    r.add_argument("--vendor-dir", default="vendor")
    r.add_argument("--out", default=DEFAULT_OUT)
    r.add_argument("--gguf", required=True)
    r.add_argument("--archs", default=None,
                   help="the CUDA compute capabilities to read the build against (default: the cards on this host)")
    r.add_argument("--ctx", type=int, default=4096)
    r.add_argument("--pp", type=_positive, default=512,
                   help="prompt tokens read before decoding (at least 1: the engine always reads a prompt first)")
    r.add_argument("--tg", type=int, default=64, help="tokens to decode (0: none)")
    r.add_argument("--cpu-threads", type=int, default=None)
    cap = r.add_mutually_exclusive_group()
    cap.add_argument("--ram-gib", type=float, default=48.0, help="RAM the run may take (default 48)")
    cap.add_argument("--no-ram-cap", action="store_true", help="run without a RAM cap")
    r.add_argument("--unit", default=None, help="systemd unit name of the capped run")
    s = sub.add_parser("serve", help="start Strata's OpenAI-compatible server on the BF16 engine under the RAM cap")
    s.add_argument("--vendor-dir", default="vendor")
    s.add_argument("--out", default=DEFAULT_OUT)
    s.add_argument("--gguf", required=True)
    s.add_argument("--archs", default=None,
                   help="the CUDA compute capabilities to read the build against (default: the cards on this host)")
    s.add_argument("--tokenizer-dir", default=None,
                   help="the checkpoint's tokenizer.json and chat_template.jinja (default: the checkpoint the GGUF's "
                        "sidecar names, from the Hugging Face cache)")
    s.add_argument("--alias", default=None, help="the model id the server answers to (default: the GGUF's stem)")
    s.add_argument("--ctx", type=_positive, default=8192, help="context per request (default 8192)")
    s.add_argument("--parallel", type=_slots, default=1,
                   help=f"requests decoded together, 1 to {MAX_SLOTS} (the engine's session limit; default 1)")
    s.add_argument("--host", default="127.0.0.1")
    # a port the system picks (0) would be another than the one the record names
    s.add_argument("--port", type=_port, default=8000)
    s.add_argument("--log", default=None, help="server log (default: logs/strata-server-<port>.log)")
    cap = s.add_mutually_exclusive_group()
    cap.add_argument("--ram-gib", type=float, default=48.0, help="RAM the server may take (default 48)")
    cap.add_argument("--no-ram-cap", action="store_true", help="start without the systemd scope that caps the RAM")
    s.add_argument("--background", action="store_true", help="return once the server is ready, leaving it running")
    s.add_argument("--record-file", default=None,
                   help="write the server's record here once it is ready, for `ablator agentic --server-record`")
    s.add_argument("--arch", default="qwen35moe",
                   help="GGUF general.architecture passed to Strata's server (default qwen35moe)")
    s.add_argument("--control-vector", default=None,
                   help="path to a controlvector GGUF file for inference-time projection (--control-vector-scaled; "
                        "issue #1116)")
    s.add_argument("--control-vector-scale", type=float, default=1.0,
                   help="scale passed with --control-vector-scaled <path>:<scale> (default 1.0)")
    s.add_argument("--cvec-mode", choices=("project", "add"), default=None,
                   help="Strata control vector mode (default 'project' when --control-vector is given)")
    s.add_argument("--allow-unsupported-cvec-family", action="store_true",
                   help="override the Flash-Next / qwen / coder family guard for --control-vector")
    return ap


def _serve(args) -> int:
    from ..llama_cpp import serve as llama_serve
    from . import serve as serve_mod

    engine = build_mod.locate(Path(args.out), Path(args.vendor_dir), archs=args.archs)
    gguf = Path(args.gguf).resolve()
    if not gguf.is_file():
        raise RuntimeError(f"{gguf} is not a file")
    from ..llama_cpp.convert import fingerprint, verified_source

    # the file as it was when its source chose the tokenizer: the server is recorded only if it loaded that file
    chosen = (verified_source(gguf), fingerprint(gguf))
    hf_dir = tokenizer_dir(args, gguf)
    proc, plan = serve_mod.serve(engine, gguf, hf_dir, alias=args.alias or gguf.stem, ctx=args.ctx,
                                 slots=args.parallel,
                                 ram_budget=None if args.no_ram_cap else int(args.ram_gib * GIB),
                                 log=Path(args.log or f"logs/strata-server-{args.port}.log"), host=args.host,
                                 port=args.port, unit=None if args.no_ram_cap else f"ablator-strata-server-{args.port}",
                                 chosen=chosen, arch=args.arch, control_vector=args.control_vector,
                                 control_vector_scale=args.control_vector_scale, cvec_mode=args.cvec_mode,
                                 allow_unsupported_cvec_family=args.allow_unsupported_cvec_family)
    if args.record_file:
        record = Path(args.record_file)
        try:
            record.parent.mkdir(parents=True, exist_ok=True)
            partial = record.with_name(f"{record.name}.{os.getpid()}.partial")
            partial.write_text(json.dumps(plan.record(engine, gguf, proc.pid), indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
            partial.rename(record)
        except OSError:
            # a server whose record could not be written is not one a run can name, so it is not left running
            llama_serve.stop(proc)
            raise
    if args.background:
        return 0
    try:
        return proc.wait()
    except KeyboardInterrupt:
        llama_serve.stop(proc)
        return 130


def main(argv: list[str] | None = None, *, run=subprocess.run) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "build":
            made = build_mod.build(Path(args.vendor_dir), Path(args.out), archs=args.archs, jobs=args.jobs, run=run)
            print(f"built: {made.program()} ({made.commit[:12]}, sm_{made.gpu_archs})")
            return 0
        if args.cmd == "serve":
            return _serve(args)
        if args.tg < 0 or args.pp + args.tg > args.ctx:
            # the engine's bench loop does not stop at the context, so a run past it would write past its caches
            raise RuntimeError(f"--pp {args.pp} + --tg {args.tg} must fit --ctx {args.ctx} (and --tg be at least 0)")
        engine = build_mod.locate(Path(args.out), Path(args.vendor_dir), archs=args.archs)
        argv2 = capped(bench_argv(engine, Path(args.gguf), ctx=args.ctx, pp=args.pp, tg=args.tg,
                                  cpu_threads=args.cpu_threads),
                       ram_gib=None if args.no_ram_cap else args.ram_gib, unit=args.unit)
        return run(argv2, env=engine_env(), check=False).returncode
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"ablator-strata: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
