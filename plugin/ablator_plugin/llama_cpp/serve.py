"""`llama-server` on a BF16 GGUF, placed by the fit and capped in RAM (issue #778).

The server is started with the fitted placement and fitting turned off, the weights read into memory rather than
mapped (`-lm none`: a mapped file under a RAM cap has its CPU-side experts evicted and read again, which halved
the single-stream speed on ws2-arc), and inside a systemd scope whose MemoryMax is the RAM budget, so a server
that outgrows it is stopped instead of the host. A server that does not come up is fitted once more with a wider
margin on the card and started again, once.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import fit as fit_mod
from .engine import LlamaCpp

FALLBACK_MARGIN_MIB = 1024

# The server's own sampling defaults, which a request that names none is generated with. harbor's terminus-2 sends no
# temperature and no max_tokens, so an agentic run is sampled with these (issue #908). Named in this order, and only
# the ones given, so a server started without any runs on the arguments it did before.
SAMPLING_FLAGS = (("temp", "--temp"), ("top_k", "--top-k"), ("top_p", "--top-p"), ("min_p", "--min-p"),
                  ("presence_penalty", "--presence-penalty"), ("repeat_penalty", "--repeat-penalty"),
                  ("n_predict", "-n"))

# Opt-in training-free speculative decoding modes supported by llama-server (issue #1116).
# Kept off by default so high-concurrency batched workloads are not degraded unexpectedly.
SPECULATIVE_DECODING_MODES = ("ngram",)


@dataclass
class Plan:
    argv: list[str]
    server_args: list[str]
    fit: fit_mod.Fit
    ram_budget: int
    # Whether prefix caching is enabled for requests sent to this llama-server (issue #1113).
    prefix_caching: bool = True
    # Opt-in speculative decoding mode (None or "ngram") and optional --draft-max cap (issue #1116).
    speculative_decoding: str | None = None
    draft_max: int | None = None
    # The file's verified source as read before the server started, so the record names the file the server loaded
    # and not one put in its place while it loaded (review round 15). Unset, it is read when the record is made.
    loaded_source: dict | None = None
    source_read: bool = False
    # Resolved evaluation profile with per-field provenance (issue #922).
    eval_profile: dict | None = None
    # Default chat template kwargs passed to llama-server via --chat-template-kwargs (issue #922).
    chat_template_kwargs: dict | None = None

    def request_payload(self, body: dict, *, cache_prompt: bool | None = None) -> dict:
        """Build a llama-server completion/chat payload with `cache_prompt` set from this plan's policy (issue #1113)."""
        return request_payload(body, cache_prompt=cache_prompt, prefix_caching=self.prefix_caching)

    def record(self, engine: LlamaCpp, gguf: Path, proc=None) -> dict:
        """What a run names the server by (`ablator agentic --server-record` reads it; ``source`` is the checkpoint
        the GGUF's sidecar names it was converted from, or None for a GGUF converted elsewhere)."""
        from .convert import verified_source

        # only a file the conversion wrote, unchanged since, is read as converted from the sidecar's checkpoint
        made_from = (self.loaded_source if self.source_read else verified_source(gguf)) or {}
        source = ({key: made_from.get(key) for key in ("repo", "revision", "outtype", "converter")}
                  if made_from else None)
        # The process the server runs as, named by its pid and the clock tick it started at, so a run can tell this
        # server from another that took the port after it (review round 5).
        pid = getattr(proc, "pid", None)
        rec = {**engine.describe(), "gguf": str(absolute(gguf)), "source": source,
               "process": {"pid": pid, "start_ticks": process_start(pid)} if pid else None,
               "server_args": shlex.join(self.server_args),
               "prefix_caching": bool(self.prefix_caching),
               "default_cache_prompt": bool(self.prefix_caching),
               "speculative_decoding": self.speculative_decoding,
               "draft_max": self.draft_max,
               "host_memory_gib": round(self.fit.host_bytes / fit_mod.GIB, 2),
               "ram_budget_gib": round(self.ram_budget / fit_mod.GIB, 2)}
        if self.eval_profile is not None:
            rec["eval_profile"] = copy.deepcopy(self.eval_profile)
        return rec


def request_payload(body: dict, *, cache_prompt: bool | None = None, prefix_caching: bool = True) -> dict:
    """Attach llama-server's `cache_prompt` field to a completion or chat-completion request body (issue #1113).

    Defaults to ``True`` when ``prefix_caching`` is enabled and ``False`` when disabled; an explicit
    ``cache_prompt`` boolean overrides the default for that request. Returns a shallow copy without mutating ``body``.
    """
    if not isinstance(prefix_caching, bool):
        raise TypeError(f"prefix_caching must be a bool, got {prefix_caching!r} (issue #1113)")
    if cache_prompt is not None and not isinstance(cache_prompt, bool):
        raise TypeError(f"cache_prompt must be a bool or None, got {cache_prompt!r} (issue #1113)")
    return {**body, "cache_prompt": prefix_caching if cache_prompt is None else cache_prompt}


def absolute(path) -> Path:
    """The path from the root, with the file kept as named rather than followed (issue #860, review round 1).

    The directory part is resolved by the filesystem, so `link/../m.gguf` names the file the call meant; only the last
    part, the file itself, is not followed, so a symlinked GGUF keeps its name and the sidecar beside it (review
    round 2).
    """
    path = Path(path).absolute()
    return path.parent.resolve() / path.name


def process_start(pid: int | None, proc_root: Path = Path("/proc")) -> int | None:
    """The clock tick a process started at (field 22 of /proc/<pid>/stat), or None when it is not running."""
    if not pid:
        return None
    try:
        stat = (proc_root / str(pid) / "stat").read_text()
    except OSError:
        return None
    # the command name is in parentheses and can hold spaces, so the fields are counted after its closing one
    fields = stat[stat.rindex(")") + 2:].split()
    try:
        return int(fields[19])
    except (IndexError, ValueError):
        return None


def sampling_args(sampling: dict | None) -> list[str]:
    """llama-server's flags for the sampling defaults given; a key it does not take is refused, not dropped."""
    sampling = {k: v for k, v in (sampling or {}).items() if v is not None}
    unknown = set(sampling) - {key for key, _ in SAMPLING_FLAGS}
    if unknown:
        raise ValueError(f"no llama-server sampling flag for {sorted(unknown)}")
    return [arg for key, flag in SAMPLING_FLAGS if key in sampling for arg in (flag, str(sampling[key]))]


def speculative_args(
    speculative_decoding: str | None = None,
    *,
    draft_max: int | None = None,
    model_kind: str | None = None,
    allow_moe_ngram: bool = False,
    batch_size: int | None = None,
) -> list[str]:
    """llama-server's opt-in N-gram prompt-lookup speculative decoding flags (issues #1116, #1162).

    Default is off (`speculative_decoding=None`). Passing `"ngram"` emits `--spec-type ngram-mod` (and
    `--spec-ngram-mod-n-max <N>` when `draft_max` is given). Unsupported modes (including `"mtp"`) are refused.
    MoE models refuse `"ngram"` by default unless `allow_moe_ngram=True`; hybrid GDN/SSM models cap `batch_size <= 8`.
    """
    if speculative_decoding is None:
        if draft_max is not None:
            raise ValueError("draft_max requires speculative_decoding='ngram' (issue #1116)")
        return []
    if not isinstance(speculative_decoding, str) or speculative_decoding.strip().lower() not in SPECULATIVE_DECODING_MODES:
        raise ValueError(f"llama-server speculative_decoding must be None or 'ngram', got {speculative_decoding!r} "
                         "(issue #1116)")
    norm_kind = model_kind.strip().lower() if isinstance(model_kind, str) else None
    if norm_kind in ("moe", "hybrid_moe") and not allow_moe_ngram:
        raise ValueError(
            f"llama-server speculative_decoding='ngram' is disabled by default on {norm_kind} models; "
            "pass allow_moe_ngram=True to override (issue #1162)"
        )
    if norm_kind == "hybrid_gdn_ssm" and batch_size is not None and batch_size > 8:
        raise ValueError(
            f"llama-server speculative_decoding='ngram' on hybrid_gdn_ssm is capped at batch_size <= 8, "
            f"got {batch_size} (issue #1162)"
        )
    args = ["--spec-type", "ngram-mod"]
    if draft_max is not None:
        if isinstance(draft_max, bool) or not isinstance(draft_max, int) or not 1 <= draft_max <= 1024:
            raise ValueError(f"draft_max must be an integer from 1 to 1024, got {draft_max!r} (issue #1116)")
        args += ["--spec-ngram-mod-n-max", str(draft_max)]
    return args


def chat_template_kwargs_args(chat_template_kwargs: dict | None) -> list[str]:
    """llama-server's ``--chat-template-kwargs <JSON>`` flag when non-empty kwargs are given (issue #922)."""
    if not chat_template_kwargs:
        return []
    from ablator.chat_template import format_chat_template_kwargs

    formatted = format_chat_template_kwargs(chat_template_kwargs)
    return ["--chat-template-kwargs", formatted] if formatted is not None else []


def server_args(placed: fit_mod.Fit, *, alias: str, slots: int, threads: int, host: str, port: int,
                sampling: dict | None = None, prefix_caching: bool = True,
                speculative_decoding: str | None = None, draft_max: int | None = None,
                chat_template_kwargs: dict | None = None) -> list[str]:
    if not isinstance(prefix_caching, bool):
        raise TypeError(f"prefix_caching must be a bool, got {prefix_caching!r} (issue #1113)")
    cache_flags = [] if prefix_caching else ["--no-cache-prompt", "--cache-ram", "0", "--cache-reuse", "0"]
    spec_flags = speculative_args(speculative_decoding, draft_max=draft_max)
    ct_flags = chat_template_kwargs_args(chat_template_kwargs)
    return [*placed.args(), "--fit", "off", "-np", str(slots), "-fa", "on", "-lm", "none", "-t", str(threads),
            "--alias", alias, "--host", host, "--port", str(port), *cache_flags, *spec_flags, *ct_flags,
            *sampling_args(sampling)]


def plan(engine: LlamaCpp, gguf: Path, *, alias: str, ctx_per_slot: int, slots: int, ram_budget: int,
         threads: int | None = None, host: str = "127.0.0.1", port: int = 8000, fit_target_mib: int = 1024,
         unit: str | None = None, run: Callable = subprocess.run, sampling: dict | None = None,
         prefix_caching: bool = True, speculative_decoding: str | None = None,
         draft_max: int | None = None, eval_profile: dict | None = None,
         chat_template_kwargs: dict | None = None) -> Plan:
    if not isinstance(prefix_caching, bool):
        raise TypeError(f"prefix_caching must be a bool, got {prefix_caching!r} (issue #1113)")
    # Validate speculative decoding and chat template kwargs before invoking llama-fit.
    speculative_args(speculative_decoding, draft_max=draft_max)
    chat_template_kwargs_args(chat_template_kwargs)
    normalized_spec = speculative_decoding.strip().lower() if isinstance(speculative_decoding, str) else None
    placed = fit_mod.fit(engine, gguf, ctx_per_slot=ctx_per_slot, slots=slots, ram_budget=ram_budget,
                         fit_target_mib=fit_target_mib, run=run)
    args = server_args(placed, alias=alias, slots=slots, threads=threads or (os.cpu_count() or 1), host=host,
                       port=port, sampling=sampling, prefix_caching=prefix_caching,
                       speculative_decoding=normalized_spec, draft_max=draft_max,
                       chat_template_kwargs=chat_template_kwargs)
    # The path the server is handed is the one the record names, absolute, so the server's /props model_path and the
    # record's gguf are one string (issue #860).
    argv = [str(engine.program("llama-server")), "-m", str(absolute(gguf)), *args]
    if unit is not None:
        if shutil.which("systemd-run") is None:
            raise RuntimeError("systemd-run is not on PATH, so the RAM cap cannot be set; pass --no-ram-cap to "
                               "start the server without one")
        argv = ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit={unit}",
                "-p", f"MemoryMax={ram_budget}", "-p", "MemorySwapMax=0", *argv]
    return Plan(argv=argv, server_args=args, fit=placed, ram_budget=ram_budget, prefix_caching=prefix_caching,
                speculative_decoding=normalized_spec, draft_max=draft_max,
                eval_profile=copy.deepcopy(eval_profile) if eval_profile is not None else None,
                chat_template_kwargs=copy.deepcopy(chat_template_kwargs) if chat_template_kwargs else None)


def probe_url(host: str, port: int) -> str:
    """Where a client reaches a server bound to ``host``: loopback for a wildcard bind, brackets for IPv6."""
    if host in ("", "0.0.0.0"):
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}/health"


# The probe goes straight to the server: a proxy named in the environment is not the way to a local process.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def healthy(host: str, port: int) -> bool:
    try:
        with _DIRECT.open(probe_url(host, port), timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def port_free(host: str, port: int) -> bool:
    """Whether ``host:port`` can be bound: a server already listening there, ready or still loading, holds it."""
    # A wildcard is bound as it is: a port another process holds on one address only (another NIC's, or 127.0.0.2) is
    # free on loopback but not on every address, which is what the server will ask for (issue #862).
    bind = "0.0.0.0" if host == "" else host
    family = socket.AF_INET6 if ":" in bind else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # a closed connection still in TIME_WAIT is free
        try:
            s.bind((bind.strip("[]"), port))
        except OSError:
            return False
    return True


def _signal(proc, sig: int, fallback: Callable) -> None:
    # The server runs in a session of its own (start_new_session), so its process group is its pid: signalling the
    # group reaches the server whether systemd-run handed its pid over to it or is still the parent.
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError, AttributeError, TypeError):
        fallback()


def stop(proc, grace: float = 60) -> None:
    """Stop the server and wait until it is gone, so the card, the port and the unit name are free again."""
    if proc.poll() is not None:
        return
    _signal(proc, signal.SIGTERM, proc.terminate)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        _signal(proc, signal.SIGKILL, proc.kill)
        proc.wait()


def start(p: Plan, *, host: str, port: int, log: Path, timeout: float = 1800,
          popen: Callable = subprocess.Popen, is_healthy: Callable = healthy, sleep: Callable = time.sleep):
    """Start the server and wait for it to answer. Returns the process, or None when it did not come up, after
    stopping it. The server runs in a session of its own, so an interrupt while it loads stops it here."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:
        proc = popen(p.argv, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        waited = 0.0
        step = 0.25
        while waited < timeout:
            if proc.poll() is not None:
                return None
            # the answer counts only while the process started here is alive: the port was free before it started
            if is_healthy(host, port) and proc.poll() is None:
                return proc
            delay = min(step, max(timeout - waited, 0.0))
            if delay <= 0:
                break
            sleep(delay)
            waited += delay
            step = min(step * 2, 5.0)
    except BaseException:
        stop(proc)
        raise
    stop(proc)
    return None


def _port_lock(path: Path):
    """The lock file shared by every user starting a server on the port. flock needs only a descriptor, not write
    access, so a file another user created is opened read-only; a new one is made readable by all."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            fd = os.open(path, os.O_RDONLY)
    return os.fdopen(fd, "rb")


def serve(engine: LlamaCpp, gguf: Path, *, alias: str, ctx_per_slot: int, slots: int, ram_budget: int,
          log: Path, threads: int | None = None, host: str = "127.0.0.1", port: int = 8000,
          unit: str | None = "ablator-llama-server", run: Callable = subprocess.run,
          popen: Callable = subprocess.Popen, is_healthy: Callable = healthy, sleep: Callable = time.sleep,
          is_free: Callable = port_free, lock_dir: Path | None = None, echo: Callable[[str], None] = print,
          sampling: dict | None = None, prefix_caching: bool = True,
          speculative_decoding: str | None = None, draft_max: int | None = None,
          eval_profile: dict | None = None, chat_template_kwargs: dict | None = None):
    """Fit, start and wait; on a start that fails, fit once more with a wider margin and start again.

    Starts on one port are taken one at a time (a lock per port, whatever the address: a wildcard bind and a
    loopback bind on the same port overlap; held until the server answers or the start gives up), so a start cannot
    read another start's server answering as its own."""
    speculative_args(speculative_decoding, draft_max=draft_max)
    chat_template_kwargs_args(chat_template_kwargs)
    lock_dir = Path(lock_dir) if lock_dir is not None else Path(tempfile.gettempdir())
    with _port_lock(lock_dir / f"ablator-llama-server-{port}.lock") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another ablator-llama-cpp is starting a server on {host}:{port}; wait for it or "
                               "pick another --port") from None
        if not is_free(host, port):
            raise RuntimeError(f"{host}:{port} is already taken (a server there, ready or still loading); stop it "
                               "or pick another --port")
        margin = 1024
        for attempt in (1, 2):
            p = plan(engine, gguf, alias=alias, ctx_per_slot=ctx_per_slot, slots=slots, ram_budget=ram_budget,
                     threads=threads, host=host, port=port, fit_target_mib=margin, unit=unit, run=run,
                     sampling=sampling, prefix_caching=prefix_caching,
                     speculative_decoding=speculative_decoding, draft_max=draft_max,
                     eval_profile=eval_profile, chat_template_kwargs=chat_template_kwargs)
            echo(f"starting llama-server (attempt {attempt}): {shlex.join(p.argv)}")
            from .convert import verified_source

            p.loaded_source, p.source_read = verified_source(gguf), True
            proc = start(p, host=host, port=port, log=log, popen=popen, is_healthy=is_healthy, sleep=sleep)
            if proc is not None and verified_source(gguf) != p.loaded_source:
                # the file or its sidecar changed while the server loaded, so which one it read cannot be named
                stop(proc)
                raise RuntimeError(f"{gguf} or its sidecar changed while llama-server loaded it; start it again")
            if proc is not None:
                echo("server: " + json.dumps(p.record(engine, gguf), sort_keys=True))
                return proc, p
            echo(f"llama-server did not come up (see {log})")
            margin += FALLBACK_MARGIN_MIB
    raise RuntimeError(f"llama-server did not come up twice, the second time with a {margin - FALLBACK_MARGIN_MIB} "
                       f"MiB margin on the card; see {log}")
