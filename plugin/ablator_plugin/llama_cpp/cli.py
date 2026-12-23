"""`ablator-llama-cpp`: convert to a GGUF (BF16 by default), fit the placement to this host, and serve (issue #778).

    ablator-llama-cpp convert --model Qwen/Qwen3.6-35B-A3B --revision <40-char commit>
    ablator-llama-cpp convert --model Qwen/Qwen3.6-35B-A3B --revision <commit> --outtype q8_0   # another model
    ablator-llama-cpp convert --model Qwen/Qwen3.6-35B-A3B --revision <commit> --outtype q4_k_m # from the BF16 GGUF
    ablator-llama-cpp fit --gguf <file> --ctx 32768 --slots 8
    ablator-llama-cpp serve --model Qwen/Qwen3.6-35B-A3B --revision <commit> --ctx 32768 --slots 8 --background
    ablator-llama-cpp serve --gguf <file> --ctx 98304 --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 \
        --presence-penalty 1.5 --repeat-penalty 1.0 --n-predict 32768   # the model card's sampling as the default

The server's record (engine, commit, GGUF, arguments) is printed as one ``server: {...}`` line; its
``server_args`` is what ``ablator agentic --server-args`` takes.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from ..args import (
    non_negative,
    non_negative_int,
    penalty,
    port,
    positive,
    positive_float,
    token_limit,
    unit_interval,
)
from . import convert as convert_mod
from . import fit as fit_mod
from . import serve as serve_mod
from .engine import locate


def _ram_budget(args) -> int:
    if args.ram_gib is not None:
        return int(args.ram_gib * fit_mod.GIB)
    return int(fit_mod.ram_ceiling() * fit_mod.DEFAULT_RAM_SHARE)


def _gguf(args, engine) -> Path:
    """The GGUF to read, as an absolute path: the record names it, and a relative path says nothing of the directory it
    was read from (issue #860). A symlink is kept as named, not followed: its name is the default alias, and its sidecar
    is the one beside it (review round 1)."""
    return serve_mod.absolute(_weights(args, engine))


def _weights(args, engine) -> Path:
    if args.gguf:
        return Path(args.gguf)
    if args.model and Path(args.model).is_dir():
        # a local checkpoint (an edited artifact): named by its path and its content, so no revision is asked for
        return convert_mod.convert_local(engine, Path(args.model), Path(args.out_dir), outtype=args.outtype)
    if not (args.model and args.revision):
        raise ValueError("name the weights by --gguf, or by --model and --revision to convert them first")
    return convert_mod.convert(engine, args.model, args.revision, Path(args.out_dir), outtype=args.outtype)


def _common(p: argparse.ArgumentParser, *, weights: bool = True) -> None:
    p.add_argument("--vendor-dir", default="vendor", help="where `ablator vendor` built llama.cpp")
    if weights:
        p.add_argument("--gguf", default=None, help="a GGUF to read (default: convert --model at --revision)")
        p.add_argument("--model", default=None,
                       help="Hugging Face repository to convert, or a local checkpoint directory (an edited artifact)")
        p.add_argument("--revision", default=None, help="the full 40-character commit of --model")
        p.add_argument("--out-dir", default="outputs/gguf", help="where converted GGUFs are kept")
        p.add_argument("--outtype", default=convert_mod.OUTTYPE, choices=sorted(convert_mod.OUTTYPES),
                       help="the type --model is converted to (default bf16). q8_0 and q4_k_m are other models to measure, "
                            "not the bf16 one read faster; the record names the type (issues #819, #826). q4_k_m is "
                            "quantized from the BF16 GGUF, which is converted first when it is missing")


def _placement(p: argparse.ArgumentParser, *, ctx_required: bool = True) -> None:
    # Refused in the parser, naming the flag: a context or a slot count below 1 would plan a placement for a context
    # the run did not name (issue #861).
    p.add_argument("--ctx", type=positive, required=ctx_required, default=None,
                   help="tokens per stream (at least 1; defaults to eval profile context_length when --eval-profile "
                        "is used)")
    p.add_argument("--slots", type=positive, default=1, help="streams served at once (at least 1)")
    p.add_argument("--ram-gib", type=float, default=None,
                   help=f"RAM the server may take (default: {int(fit_mod.DEFAULT_RAM_SHARE * 100)}%% of this "
                        "process's RAM ceiling, its cgroup limit when one is set)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ablator-llama-cpp", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("convert", help="convert a checkpoint to one GGUF (BF16 by default)")
    _common(p)
    p = sub.add_parser("fit", help="print the placement fitted to this host's card and RAM")
    _common(p)
    _placement(p, ctx_required=True)
    p = sub.add_parser("serve", help="start llama-server with the fitted placement under the RAM cap")
    _common(p)
    _placement(p, ctx_required=False)
    p.add_argument("--alias", default=None, help="the model id the server answers to (default: --model)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=port, default=8000, help="from 1 to 65535 (default 8000)")
    p.add_argument("--threads", type=int, default=None, help="CPU threads (default: the CPU count)")
    p.add_argument("--log", default=None, help="server log (default: logs/llama-server-<port>.log)")
    p.add_argument("--no-ram-cap", action="store_true", help="start without the systemd scope that caps the RAM")
    p.add_argument("--prefix-caching", action=argparse.BooleanOptionalAction, default=True,
                   help="enable or disable llama-server prefix caching (`--no-prefix-caching` passes --no-cache-prompt "
                        "--cache-ram 0 --cache-reuse 0 and defaults cache_prompt=False; issue #1113)")
    p.add_argument("--speculative-decoding", choices=("ngram",), default=None,
                   help="opt-in training-free speculative decoding (`ngram` passes --spec-type ngram-mod; off by "
                        "default because speculative decoding can degrade high-concurrency workloads; issue #1116)")
    p.add_argument("--draft-max", type=positive, default=None,
                   help="max drafted tokens per step for --speculative-decoding ngram (--spec-ngram-mod-n-max, "
                        "1..1024; issue #1116)")
    p.add_argument("--background", action="store_true", help="return once the server answers, leaving it running")
    p.add_argument("--record-file", default=None,
                   help="write the server's record here once it answers, for `ablator agentic --server-record`")
    p.add_argument("--eval-profile", default=None,
                   help="path to a YAML/JSON evaluation profile, a built-in preset name (e.g. qwen3.6-35b-a3b), "
                        "or 'auto' to populate sampling/context defaults without overriding explicit CLI flags "
                        "(issue #922)")
    p.add_argument("--thinking-mode", choices=("on", "off"), default=None,
                   help="thinking mode ('on' or 'off') selecting sampling defaults from the evaluation profile; "
                        "refuses to start if sampling parameters cannot be determined (issue #922)")
    p.add_argument("--config-root", default=None,
                   help="configs directory holding profiles/ presets (issue #922)")
    p.add_argument("--chat-template-kwargs", default=None,
                   help="JSON object forwarded to llama-server as --chat-template-kwargs (overrides profile "
                        "thinking_toggle when both are set; issue #922)")
    s = p.add_argument_group(
        "sampling defaults", "what a request that names none is sampled with; harbor's terminus-2 names neither the "
        "temperature nor max_tokens, so an agentic run takes these. Unset, llama-server's own default holds; set ones "
        "are in the record's server_args (issue #908)")
    s.add_argument("--temp", type=non_negative, default=None, help="temperature (at least 0)")
    s.add_argument("--top-k", type=non_negative_int, default=None, help="top-k (0 turns it off)")
    s.add_argument("--top-p", type=unit_interval, default=None, help="top-p, from 0 to 1")
    s.add_argument("--min-p", type=unit_interval, default=None, help="min-p, from 0 to 1 (llama-server's default is 0.05)")
    s.add_argument("--presence-penalty", type=penalty, default=None, help="presence penalty, from -2 to 2")
    s.add_argument("--repeat-penalty", type=positive_float, default=None,
                   help="repeat penalty, above 0 (1.0 turns it off)")
    s.add_argument("--n-predict", type=token_limit, default=None,
                   help="tokens one response may take, at least 1, or -1 for no limit (llama-server's default)")
    return ap


SAMPLING_ARGS = ("temp", "top_k", "top_p", "min_p", "presence_penalty", "repeat_penalty", "n_predict")


def _resolve_serve_profile(args, *, gguf: Path | None) -> tuple[int, dict, dict | None, dict | None]:
    """Resolve ctx, sampling dict, chat_template_kwargs, and eval_profile record for ``serve`` (issue #922)."""
    explicit_cli = {key: getattr(args, key) for key in SAMPLING_ARGS}
    explicit_ct_raw = getattr(args, "chat_template_kwargs", None)
    if args.eval_profile is None and args.thinking_mode is None:
        if args.ctx is None:
            raise ValueError("--ctx is required unless --eval-profile provides context_length")
        ct_kwargs = None
        if explicit_ct_raw is not None:
            from ablator.chat_template import parse_chat_template_kwargs

            ct_kwargs = parse_chat_template_kwargs(explicit_ct_raw)
        return args.ctx, explicit_cli, ct_kwargs, None

    from ablator.chat_template import parse_chat_template_kwargs
    from ablator.eval_profile import LLAMA_CPP_SAMPLING_MAP, resolve_eval_profile

    explicit_ct = parse_chat_template_kwargs(explicit_ct_raw) if explicit_ct_raw is not None else None
    sidecar = convert_mod.verified_source(gguf) if gguf is not None else None
    sidecar_repo = sidecar.get("repo") if isinstance(sidecar, dict) else None
    sidecar_rev = sidecar.get("revision") if isinstance(sidecar, dict) else None
    profile_model = args.model or sidecar_repo or args.alias or (gguf.stem if gguf is not None else None)
    base_model = sidecar_repo if (sidecar_repo and sidecar_repo != profile_model) else args.alias
    profile_revision = args.revision or sidecar_rev

    explicit_sampling: dict[str, object] = {}
    explicit_details: dict[str, str] = {}
    if args.ctx is not None:
        explicit_details["context_length"] = "--ctx"
    for cli_key, prof_key in LLAMA_CPP_SAMPLING_MAP:
        val = explicit_cli.get(cli_key)
        if val is not None:
            explicit_sampling[prof_key] = val
            explicit_details[f"sampling.{prof_key}"] = f"--{cli_key.replace('_', '-')}"
    explicit_max_new: int | None = None
    if explicit_cli["n_predict"] is not None and explicit_cli["n_predict"] > 0:
        explicit_max_new = int(explicit_cli["n_predict"])
        explicit_details["max_new_tokens"] = "--n-predict"
    if explicit_ct is not None:
        explicit_details["thinking_toggle"] = "--chat-template-kwargs"

    resolved = resolve_eval_profile(
        model=profile_model,
        revision=profile_revision,
        base_model=base_model,
        profile=args.eval_profile,
        thinking_mode=args.thinking_mode,
        config_root=args.config_root,
        explicit_context_length=args.ctx,
        explicit_max_new_tokens=explicit_max_new,
        explicit_sampling=explicit_sampling or None,
        explicit_thinking_toggle=explicit_ct,
        explicit_details=explicit_details or None,
    )
    resolved.ensure_eos_enforceable("ablator-llama-cpp serve")
    sampling = resolved.llama_cpp_sampling(explicit_cli)
    toggle_val = resolved.values.get("thinking_toggle")
    effective_ct = dict(toggle_val) if isinstance(toggle_val, dict) and toggle_val else None
    record = resolved.to_record()
    if explicit_cli["n_predict"] == -1:
        record["values"]["max_new_tokens"] = None
        record["sources"]["max_new_tokens"] = {
            "source": "explicit",
            "detail": "--n-predict -1 (unlimited)",
        }
    ctx = args.ctx if args.ctx is not None else resolved.values.get("context_length")
    if ctx is None:
        raise ValueError(
            "--ctx is required because neither --ctx nor the evaluation profile resolved a context_length "
            "(issue #922)"
        )
    return int(ctx), sampling, effective_ct, record


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    record = Path(args.record_file) if getattr(args, "record_file", None) else None
    try:
        # A record left by an earlier launch is kept until this launch writes its own: it may name a server that
        # still runs, and one whose server stopped is refused by `ablator agentic`, which checks the recorded
        # process is still the one running (review rounds 2 and 6).
        if args.cmd == "serve":
            # Validate and resolve --eval-profile / --thinking-mode before locating/converting weights so missing
            # sampling or an invalid profile fails fast without running GGUF conversion (issue #922).
            preview_gguf = serve_mod.absolute(Path(args.gguf)) if args.gguf else None
            ctx_per_slot, sampling, chat_template_kwargs, eval_profile_record = _resolve_serve_profile(
                args, gguf=preview_gguf
            )
        engine = locate(Path(args.vendor_dir))
        gguf = _gguf(args, engine)
        if args.cmd == "convert":
            print(gguf)
            return 0
        budget = _ram_budget(args)
        if args.cmd == "fit":
            placed = fit_mod.fit(engine, gguf, ctx_per_slot=args.ctx, slots=args.slots, ram_budget=budget)
            print(json.dumps({"args": shlex.join(placed.args()), "host_memory_gib": round(placed.host_bytes / fit_mod.GIB, 2),
                              "ram_budget_gib": round(budget / fit_mod.GIB, 2)}, sort_keys=True))
            return 0
        alias = args.alias or args.model or gguf.stem
        log = Path(args.log or f"logs/llama-server-{args.port}.log")
        extra_serve: dict = {}
        if eval_profile_record is not None:
            extra_serve["eval_profile"] = eval_profile_record
        if chat_template_kwargs is not None:
            extra_serve["chat_template_kwargs"] = chat_template_kwargs
        proc, plan = serve_mod.serve(engine, gguf, alias=alias, ctx_per_slot=ctx_per_slot, slots=args.slots,
                                     ram_budget=budget, log=log, threads=args.threads, host=args.host,
                                     port=args.port, sampling=sampling,
                                     prefix_caching=args.prefix_caching,
                                     speculative_decoding=args.speculative_decoding,
                                     draft_max=args.draft_max,
                                     unit=None if args.no_ram_cap else f"ablator-llama-server-{args.port}",
                                     **extra_serve)
        if record is not None:
            try:
                record.parent.mkdir(parents=True, exist_ok=True)
                # one temporary file per launch, so two launches naming one record do not write into each other's
                partial = record.with_name(f"{record.name}.{os.getpid()}.partial")
                partial.write_text(json.dumps(plan.record(engine, gguf, proc), indent=2, sort_keys=True) + "\n",
                                   encoding="utf-8")
                partial.rename(record)
            except OSError:
                # A server whose record could not be written is not one a run can name, so it is not left running
                serve_mod.stop(proc)
                raise
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ablator-llama-cpp: {exc}", file=sys.stderr)
        return 1
    if args.background:
        return 0
    try:
        return proc.wait()
    except KeyboardInterrupt:
        serve_mod.stop(proc)
        return 130


if __name__ == "__main__":
    sys.exit(main())
