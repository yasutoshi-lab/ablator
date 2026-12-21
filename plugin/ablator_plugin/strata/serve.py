"""Strata's OpenAI-compatible server on the BF16 engine (issue #778).

Strata's own server (`terminal/serve/server.py` of the plugin's clone) keeps `strata-q36 --serve` resident and answers
/v1/chat/completions. It runs from a Python environment of its own (Strata's pinned requirements.txt), reads a tokenizer
in Strata's format (`strata_tokenizer.extract_hf` of the checkpoint's tokenizer.json), and starts the engine named by a
JSON config. The server runs inside a systemd scope whose MemoryMax is the RAM budget, as the llama.cpp plugin's server
does, with the low-RAM placement on (STRATA_Q36_LOW_RAM).
"""
from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..llama_cpp import serve as llama_serve
from . import build as build_mod
from . import cvec as cvec_mod
from .cvec import (
    check_cvec_family,
    read_control_vector_gguf,
    request_payload,
    write_control_vector_gguf,
)

GIB = 1 << 30
# llama.cpp's converter names the pre-tokenizer of the Qwen3.5 / 3.6 family so; Strata's tokenizer splits by it
PRE = "qwen35"
# the GGUF's general.architecture: the server reads the model's own sampling defaults by it (it does not infer it from
# the qwen35 tokenizer), for a request that names none
ARCH = "qwen35moe"
TOKENIZER_FILES = ("tokenizer.json", "chat_template.jinja")
# read by extract_hf when present (the EOS token), so its contents are part of what a conversion is made from
TOKENIZER_OPTIONAL = ("tokenizer_config.json",)
VENV_STAMP = ".ablator-requirements"


def terminal(engine: build_mod.StrataBuild) -> Path:
    """The clone's terminal/ folder: the server, its tools and its requirements."""
    return engine.root / "src" / "terminal"


def runtime(engine: build_mod.StrataBuild, *, run: Callable = subprocess.run, echo: Callable = print) -> Path:
    """The Python the server runs with: a venv beside the build holding Strata's pinned requirements, made again when
    the requirements change."""
    req = terminal(engine) / "requirements.txt"
    digest = hashlib.sha256(req.read_bytes()).hexdigest()
    venv = engine.root / "venv"
    py = venv / "bin" / "python"
    stamp = venv / VENV_STAMP
    if py.exists() and stamp.exists() and stamp.read_text(encoding="utf-8").strip() == digest:
        return py
    shutil.rmtree(venv, ignore_errors=True)
    uv = shutil.which("uv")
    # uv makes the venv where the host's Python has no venv module (Ubuntu without python3-venv)
    steps = ([[uv, "venv", "-q", str(venv)], [uv, "pip", "install", "-q", "--python", str(py), "-r", str(req)]]
             if uv else
             [[sys.executable, "-m", "venv", str(venv)], [str(py), "-m", "pip", "install", "-q", "-r", str(req)]])
    for step in steps:
        echo("$ " + shlex.join(step))
        if run(step, check=False).returncode != 0:
            shutil.rmtree(venv, ignore_errors=True)
            raise RuntimeError(f"the server's Python environment could not be made: {shlex.join(step)}")
    stamp.write_text(digest + "\n", encoding="utf-8")
    return py


def tokenizer_digest(hf_dir: Path) -> str:
    h = hashlib.sha256()
    for name in TOKENIZER_FILES:
        f = Path(hf_dir) / name
        if not f.is_file():
            raise RuntimeError(f"{hf_dir} has no {name}; name a folder with the checkpoint's tokenizer files")
        h.update(name.encode() + b"\0" + f.read_bytes() + b"\0")
    for name in TOKENIZER_OPTIONAL:
        f = Path(hf_dir) / name
        h.update(name.encode() + (b"\1" + f.read_bytes() if f.is_file() else b"\0") + b"\0")
    return h.hexdigest()


def tokenizer(engine: build_mod.StrataBuild, py: Path, hf_dir: Path, *,
              run: Callable = subprocess.run) -> tuple[Path, str]:
    """The checkpoint's tokenizer in Strata's format and the digest of the files it was converted from. A conversion
    is kept per input files and per build (the converter is the clone's strata_tokenizer.py, which another pin or
    other patches can change)."""
    digest = tokenizer_digest(hf_dir)
    key = hashlib.sha256(f"{digest}\0{engine.commit}\0{engine.patches}".encode()).hexdigest()
    base = engine.root / "tokenizers" / key[:16]
    out = base / "tokenizer"
    done = base / "done"
    if done.is_file() and done.read_text(encoding="utf-8").strip() == key:
        return out, digest
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    tools = terminal(engine) / "tools"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import strata_tokenizer as st; "
            "st.extract_hf(sys.argv[2], sys.argv[3], pre=sys.argv[4])")
    step = [str(py), "-c", code, str(tools), str(hf_dir), str(base), PRE]
    if run(step, check=False).returncode != 0 or not (out / "vocab.json").is_file():
        shutil.rmtree(base, ignore_errors=True)
        raise RuntimeError(f"the tokenizer in {hf_dir} could not be converted to Strata's format")
    shutil.copyfile(Path(hf_dir) / "chat_template.jinja", out / "chat_template.jinja")
    if tokenizer_digest(hf_dir) != digest:
        # the files were written while they were converted: the conversion is of no one set of them
        shutil.rmtree(base, ignore_errors=True)
        raise RuntimeError(f"the tokenizer in {hf_dir} changed while it was converted; start again")
    done.write_text(key + "\n", encoding="utf-8")
    return out, digest


@dataclass
class Plan:
    argv: list[str]
    config: dict
    server_args: list[str]
    ready: Path
    ram_budget: int | None
    tokenizer_digest: str
    loaded_source: dict | None = None
    # the id Strata's server names itself by in its ready file and on /v1/telemetry
    instance_id: str | None = None
    # Inference-time control vector config when started with --control-vector-scaled (issue #1116).
    cvec: dict | None = None

    def request_payload(self, body: dict, *, cvec: int | bool | None = None) -> dict:
        """Build a Strata request payload with per-request `cvec: 0 | 1` toggle (issue #1116).

        When `cvec` is None, honors an explicit `body["cvec"]` if present, otherwise defaults to `1` on a server
        launched with `--control-vector-scaled` and omits the field on a server without one. Requesting `cvec=1` on a
        server launched without a control vector is refused.
        """
        if cvec is None:
            has_cvec = "cvec" in body and body["cvec"] is not None
            has_proj = "experimental_speed_projection" in body and body["experimental_speed_projection"] is not None
            if has_cvec and has_proj:
                cvec_norm = request_payload({}, cvec=body["cvec"])["cvec"]
                proj_norm = request_payload({}, cvec=body["experimental_speed_projection"])["cvec"]
                if cvec_norm != proj_norm:
                    raise ValueError("conflicting cvec and experimental_speed_projection values in request body "
                                     "(issue #1116)")
                effective = cvec_norm
            elif has_cvec:
                effective = body["cvec"]
            elif has_proj:
                effective = body["experimental_speed_projection"]
            else:
                effective = 1 if self.cvec is not None else None
        else:
            effective = cvec
        payload = request_payload(body, cvec=effective)
        if payload.get("cvec") == 1 and self.cvec is None:
            raise ValueError("cannot request cvec=1 on a Strata server started without --control-vector-scaled "
                             "(issue #1116)")
        return payload

    def record(self, engine: build_mod.StrataBuild, gguf: Path, pid: int) -> dict:
        """What a run names the server by (`ablator agentic --server-record`)."""
        made_from = self.loaded_source or {}
        source = ({key: made_from.get(key) for key in ("repo", "revision", "outtype", "converter")}
                  if made_from else None)
        return {**engine.describe(), "gguf": str(gguf), "source": source,
                "process": {"pid": pid, "start_ticks": llama_serve.process_start(pid)},
                "server_args": shlex.join(self.server_args), "tokenizer": self.tokenizer_digest,
                "instance_id": self.instance_id, "cvec": self.cvec,
                "ram_budget_gib": None if self.ram_budget is None else round(self.ram_budget / GIB, 2)}


def plan(engine: build_mod.StrataBuild, py: Path, gguf: Path, tok: Path, *, alias: str, ctx: int, slots: int,
         host: str, port: int, ram_budget: int | None, unit: str | None, workdir: Path, tok_digest: str,
         arch: str = ARCH, control_vector: Path | str | None = None, control_vector_scale: float = 1.0,
         cvec_mode: str | None = None, allow_unsupported_cvec_family: bool = False) -> Plan:
    from .cli import capped, engine_env

    cvec_args, cvec_info = cvec_mod.cvec_engine_args(
        control_vector,
        scale=control_vector_scale,
        mode=cvec_mode,
        arch=arch,
        gguf=gguf,
        allow_unsupported_family=allow_unsupported_cvec_family,
    )
    config = {"exe": str(engine.program()), "args": ["--model", str(gguf), "--max-context", str(ctx), *cvec_args],
              "tokenizer": str(tok), "model_name": alias, "parallel": slots, "arch": arch,
              "env": {"STRATA_Q36_LOW_RAM": engine_env({})["STRATA_Q36_LOW_RAM"]}}
    workdir.mkdir(parents=True, exist_ok=True)
    cfg_path = workdir / f"strata-{port}.json"
    cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    ready = workdir / f"ready-{port}.json"
    argv = [str(py), str(terminal(engine) / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg_path),
            "--host", host, "--port", str(port), "--no-api-key", "--ready-file", str(ready)]
    server_args = ["--alias", alias, "--host", host, "--port", str(port), "--ctx", str(ctx), "--parallel", str(slots),
                   *cvec_args]
    return Plan(capped(argv, ram_gib=None if ram_budget is None else ram_budget / GIB, unit=unit), config,
                server_args, ready, ram_budget, tok_digest, cvec=cvec_info)


def read_ready(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def start(p: Plan, *, cwd: Path, log: Path, timeout: float = 1800, popen: Callable = subprocess.Popen,
          sleep: Callable = time.sleep):
    """Start the server and wait until its ready file says the model is loaded. Returns the process, or None when it
    did not come up, after stopping it."""
    p.ready.unlink(missing_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:
        proc = popen(p.argv, cwd=str(cwd), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     start_new_session=True)
    try:
        waited = 0.0
        while waited < timeout:
            if proc.poll() is not None:
                return None
            ready = read_ready(p.ready)
            # the ready file is the one this process wrote: its pid. `systemd-run --scope` registers the scope and then
            # execs the command in its own process (no child), so the pid popen returned is the server's: on ws2-arc the
            # capped server's ready file named the pid popen returned, and that pid is the one the record names
            if ready and ready.get("pid") == proc.pid and ready.get("model_state") == "ready" and proc.poll() is None:
                p.instance_id = ready.get("instance_id")
                return proc
            sleep(2)
            waited += 2
    except BaseException:
        llama_serve.stop(proc)
        raise
    llama_serve.stop(proc)
    return None


def serve(engine: build_mod.StrataBuild, gguf: Path, hf_dir: Path, *, alias: str, ctx: int, slots: int,
          ram_budget: int | None, log: Path, host: str = "127.0.0.1", port: int = 8000,
          unit: str | None = "ablator-strata-server", run: Callable = subprocess.run,
          popen: Callable = subprocess.Popen, sleep: Callable = time.sleep,
          is_free: Callable = llama_serve.port_free, lock_dir: Path | None = None, echo: Callable = print,
          chosen: tuple[dict | None, dict | None] | None = None, arch: str = ARCH,
          control_vector: Path | str | None = None, control_vector_scale: float = 1.0,
          cvec_mode: str | None = None, allow_unsupported_cvec_family: bool = False):
    """Make the Python environment and the tokenizer, then start the server and wait for it.

    ``chosen`` is the GGUF's verified source and fingerprint as read when its tokenizer was chosen (from the source
    the sidecar names); the server is recorded only if the file is still that one once it has loaded."""
    from ..llama_cpp.convert import fingerprint, verified_source

    # the server runs in the clone's terminal/ folder, so every path it is handed is absolute
    engine = dataclasses.replace(engine, root=Path(engine.root).resolve())
    gguf, hf_dir, log = Path(gguf).resolve(), Path(hf_dir).resolve(), Path(log).resolve()
    cvec_path = Path(control_vector).resolve() if control_vector is not None else None
    if cvec_path is not None and not cvec_path.is_file():
        raise RuntimeError(f"{cvec_path} is not a file")
    # Validate cvec options and model-family guard (reading GGUF header) before setup or port locks (issue #1280).
    cvec_mod.cvec_engine_args(
        cvec_path,
        scale=control_vector_scale,
        mode=cvec_mode,
        arch=arch,
        gguf=gguf,
        allow_unsupported_family=allow_unsupported_cvec_family,
        warn_unsupported=False,
    )
    # the venv and the tokenizers are the build's, shared by every port: one start makes them at a time
    with open(engine.root / ".serve-setup.lock", "a+b") as setup_lock:
        fcntl.flock(setup_lock, fcntl.LOCK_EX)
        py = runtime(engine, run=run, echo=echo)
        tok, tok_digest = tokenizer(engine, py, hf_dir, run=run)
    lock_dir = Path(lock_dir) if lock_dir is not None else Path(tempfile.gettempdir())
    # one lock per port, shared with the llama.cpp plugin's server: a start cannot read another's server as its own
    with llama_serve._port_lock(lock_dir / f"ablator-llama-server-{port}.lock") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another server is being started on {host}:{port}; wait for it or pick another "
                               "--port") from None
        if not is_free(host, port):
            raise RuntimeError(f"{host}:{port} is already taken; stop the server there or pick another --port")
        p = plan(engine, py, gguf, tok, alias=alias, ctx=ctx, slots=slots, host=host, port=port,
                 ram_budget=ram_budget, unit=unit, workdir=engine.root / "serve", tok_digest=tok_digest,
                 arch=arch, control_vector=cvec_path, control_vector_scale=control_vector_scale,
                 cvec_mode=cvec_mode, allow_unsupported_cvec_family=allow_unsupported_cvec_family)
        # read before anything else when the caller chose the tokenizer by them, so a file replaced since is caught
        p.loaded_source, loaded_file = chosen if chosen is not None else (verified_source(gguf), fingerprint(gguf))
        loaded_cvec_fp = fingerprint(cvec_path) if cvec_path is not None else None
        loaded_cvec_sha = cvec_mod.sha256_file(cvec_path) if cvec_path is not None else None
        if p.cvec is not None and loaded_cvec_sha is not None:
            p.cvec["sha256"] = loaded_cvec_sha
        echo(f"starting Strata's server: {shlex.join(p.argv)}")
        proc = start(p, cwd=terminal(engine), log=log, popen=popen, sleep=sleep)
        if proc is None:
            raise RuntimeError(f"Strata's server did not come up; see {log}")
        if not p.instance_id:
            # a run ties the endpoint to the server by this id, so a server that names none cannot be recorded
            llama_serve.stop(proc)
            raise RuntimeError("Strata's server wrote no instance id in its ready file; see " + str(log))
        if verified_source(gguf) != p.loaded_source or fingerprint(gguf) != loaded_file:
            # the file or its sidecar changed while the server loaded, so which one it read cannot be named
            llama_serve.stop(proc)
            raise RuntimeError(f"{gguf} or its sidecar changed while Strata's server loaded it; start it again")
        if cvec_path is not None and (
            fingerprint(cvec_path) != loaded_cvec_fp or cvec_mod.sha256_file(cvec_path) != loaded_cvec_sha
        ):
            llama_serve.stop(proc)
            raise RuntimeError(
                f"{cvec_path} changed while Strata's server loaded it; start it again (issue #1280)"
            )
        echo("server: " + json.dumps(p.record(engine, gguf, proc.pid), sort_keys=True))
        return proc, p
