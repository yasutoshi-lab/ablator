"""The external inference engines ablator fetches, pins and builds under ``vendor/`` (issue #778).

A model that does not fit one card is served by an engine that offloads part of it, and which engine and which
build answer decides the speed several times over. The engines are named in ``vendor/manifest.yaml``, each
pinned: a git source by its full commit, a pip package by its exact version. ``ablator vendor`` brings each to
that pin under ``vendor/<name>/`` and builds it; the sources and the builds are not committed.

A finished engine carries a stamp (``vendor/<name>/.ablator-vendor.json``) naming what was built: the pin, and
for a llama.cpp build the cards it was built for (CUDA compute capabilities, or AMD gfx targets for HIP). A second call whose stamp still names the same build
does nothing, and a call that fails leaves no stamp, so a half-built engine is never read as finished.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

MANIFEST_NAME = "manifest.yaml"
STAMP_NAME = ".ablator-vendor.json"
# Raised when what a step does changes, so a build an older ablator made is made again.
STEPS_VERSION = 3
BUILDS = ("llama_cpp",)
FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
# One requirement pinned to one version: a range or a bare name would let the engine move under the record.
EXACT_PIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])?==[A-Za-z0-9.+!-]+")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# The llama.cpp programs ablator runs: the server answers the harnesses, the bench measures a placement, and the
# GGUF export quantizes with llama-quantize and rechecks each level with llama-cli (export.py), and the plugin fits
# the placement to the host's card with llama-fit-params (plugin/ablator_plugin/llama_cpp/fit.py).
LLAMA_CPP_TARGETS = ("llama-server", "llama-bench", "llama-quantize", "llama-cli", "llama-fit-params")
CONVERT_REQUIREMENTS = "requirements/requirements-convert_hf_to_gguf.txt"


@dataclass(frozen=True)
class Engine:
    name: str
    git: str | None = None
    commit: str | None = None
    pip: str | None = None
    python: str | None = None
    build: str | None = None

    def pin(self) -> dict:
        return {k: v for k, v in (("git", self.git), ("commit", self.commit), ("pip", self.pip),
                                  ("python", self.python), ("build", self.build)) if v is not None}


@dataclass(frozen=True)
class Step:
    argv: tuple[str, ...]
    why: str


def read_manifest(path: Path) -> dict[str, Engine]:
    """The engines the manifest names, each checked to be pinned. A manifest that does not pin one stops here."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: not YAML: {exc}") from exc
    engines = data.get("engines") if isinstance(data, dict) else None
    if not isinstance(engines, dict) or not engines:
        raise ValueError(f"{path}: names no engines (expected a mapping under `engines`)")
    out = {}
    for name, spec in engines.items():
        where = f"{path}: engine {name!r}"
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise ValueError(f"{where}: the name is used as a directory under vendor/, so it must be "
                             "letters, digits, '.', '_' or '-' and not start with '.'")
        if not isinstance(spec, dict):
            raise ValueError(f"{where}: expected a mapping")  # noqa: TRY004 - a manifest the reader cannot use
        unknown = set(spec) - {"git", "commit", "pip", "python", "build"}
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        for key, value in spec.items():
            if not isinstance(value, str):
                raise ValueError(f"{where}: {key} must be a string, got {value!r}")  # noqa: TRY004
        engine = Engine(name=name, **spec)
        if (engine.git is None) == (engine.pip is None):
            raise ValueError(f"{where}: names neither or both of `git` and `pip`; an engine comes from one source")
        if engine.git is not None:
            if engine.commit is None or not FULL_COMMIT.fullmatch(engine.commit):
                raise ValueError(f"{where}: a git source is pinned by its full 40-character commit, got "
                                 f"{engine.commit!r}; a branch, a tag or a short hash can come to name another tree")
            if engine.python is not None:
                raise ValueError(f"{where}: `python` names the venv of a pip engine, not of a git source")
        else:
            if engine.commit is not None:
                raise ValueError(f"{where}: `commit` pins a git source; a pip engine is pinned in `pip`")
            if not EXACT_PIN.fullmatch(engine.pip):
                raise ValueError(f"{where}: a pip engine is pinned to one version (name==version), got "
                                 f"{engine.pip!r}")
            if engine.build is not None:
                raise ValueError(f"{where}: `build` names how a git source is built; a pip engine has none")
        if engine.build is not None and engine.build not in BUILDS:
            raise ValueError(f"{where}: build {engine.build!r} is not one of {list(BUILDS)}")
        out[name] = engine
    return out


def cuda_archs(run: Callable = subprocess.run) -> str | None:
    """The compute capabilities of the cards nvidia-smi lists, as CMake names them ("86", "86;89"), or None."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        res = run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                  capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    caps = sorted({line.strip().replace(".", "") for line in res.stdout.splitlines() if line.strip()})
    if not caps or not all(c.isdigit() for c in caps):
        return None
    return ";".join(caps)


def hip_archs(run: Callable = subprocess.run) -> str | None:
    """The gfx targets of the AMD cards rocminfo lists ("gfx1100", "gfx1100;gfx90a"), or None."""
    if shutil.which("rocminfo") is None:
        return None
    try:
        res = run(["rocminfo"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    # gfx000 is the agent rocminfo lists for the CPU
    targets = sorted(set(re.findall(r"\bgfx[0-9a-f]+\b", res.stdout)) - {"gfx000"})
    return ";".join(targets) or None


def gpu_archs(run: Callable = subprocess.run) -> str | None:
    """The cards a llama.cpp build is for: CUDA compute capabilities, else AMD gfx targets, else None (CPU)."""
    return cuda_archs(run) or hip_archs(run)


def _gpu_flags(archs: str | None) -> list[str]:
    # Every backend is named on or off: CMake keeps a cached option the command leaves out, so a rebuild for other
    # cards in the same build directory would otherwise keep the backend the last build turned on.
    if not archs:
        return ["-DGGML_CUDA=OFF", "-DGGML_HIP=OFF"]
    if archs.startswith("gfx"):
        return ["-DGGML_CUDA=OFF", "-DGGML_HIP=ON", f"-DAMDGPU_TARGETS={archs}"]
    return ["-DGGML_CUDA=ON", "-DGGML_HIP=OFF", f"-DCMAKE_CUDA_ARCHITECTURES={archs}"]


def _gpu_name(archs: str | None) -> str:
    if not archs:
        return "the CPU (no card found)"
    return f"HIP {archs}" if archs.startswith("gfx") else f"CUDA {archs}"


def build_key(engine: Engine, archs: str | None) -> str:
    """What one build is: the pin, the cards a CUDA build is for, and the steps' own version."""
    body = {"pin": engine.pin(), "steps": STEPS_VERSION}
    if engine.build == "llama_cpp":
        body["gpu_archs"] = archs
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def steps(engine: Engine, dest: Path, archs: str | None, jobs: int) -> list[Step]:
    """The commands that bring one engine to its pin under ``dest`` and build it, in order."""
    d = str(dest)
    out: list[Step] = []
    if engine.git is not None:
        if not (dest / ".git").exists():
            out.append(Step(("git", "clone", "--filter=blob:none", engine.git, d),
                            "fetch the source"))
        else:
            # A manifest that moved the engine to another URL is fetched from that URL, not from the one the first
            # clone recorded: the stamp names the URL, so it has to be the one the commit came from.
            out.append(Step(("git", "-C", d, "remote", "set-url", "origin", engine.git), "point origin at the pin's URL"))
        out.append(Step(("git", "-C", d, "fetch", "--filter=blob:none", "origin", engine.commit),
                        "fetch the pinned commit"))
        out.append(Step(("git", "-C", d, "checkout", "--detach", engine.commit), "check out the pinned commit"))
    if engine.build == "llama_cpp":
        build = str(dest / "build")
        cuda = _gpu_flags(archs)
        out.append(Step(("cmake", "-S", d, "-B", build, *cuda, "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"),
                        f"configure llama.cpp for {_gpu_name(archs)}"))
        out.append(Step(("cmake", "--build", build, "-j", str(jobs), "--target", *LLAMA_CPP_TARGETS),
                        "build " + ", ".join(LLAMA_CPP_TARGETS)))
        venv = str(dest / ".venv-convert")
        out.append(Step(("uv", "venv", "--allow-existing", venv), "the venv convert_hf_to_gguf.py runs in"))
        out.append(Step(("uv", "pip", "install", "--python", f"{venv}/bin/python", "-r",
                         str(dest / CONVERT_REQUIREMENTS)), "the converter's requirements"))
    if engine.pip is not None:
        venv = str(dest / ".venv")
        python = ("--python", engine.python) if engine.python else ()
        out.append(Step(("uv", "venv", "--allow-existing", *python, venv), f"the venv {engine.name} runs in"))
        out.append(Step(("uv", "pip", "install", "--python", f"{venv}/bin/python", engine.pip,
                         "--torch-backend", "auto"), f"install {engine.pip}"))
    return out


def read_stamp(dest: Path) -> dict | None:
    try:
        stamp = json.loads((dest / STAMP_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return stamp if isinstance(stamp, dict) else None


def _git(dest: Path, *args: str, run: Callable, check: bool = True) -> str:
    res = run(["git", "-C", str(dest), *args], capture_output=True, text=True)
    if res.returncode != 0 and not check:
        return ""
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} in {dest} failed: {res.stderr.strip()}")
    return res.stdout.strip()


def _source_state(engine: Engine, dest: Path, run: Callable) -> tuple[str | None, bool]:
    """The commit checked out under ``dest`` (None before the first fetch) and whether tracked files were changed."""
    if engine.git is None or not (dest / ".git").exists():
        return None, False
    head = _git(dest, "rev-parse", "HEAD", run=run) if _git(dest, "rev-parse", "--verify", "-q", "HEAD^{commit}",
                                                             run=run, check=False) else None
    dirty = bool(head) and bool(_git(dest, "status", "--porcelain", "--untracked-files=no", run=run))
    return head, dirty


def artifacts(engine: Engine, dest: Path) -> list[Path]:
    """The files a finished build leaves, so a stamp whose build was since removed is not read as finished."""
    out = []
    if engine.build == "llama_cpp":
        out += [dest / "build" / "bin" / t for t in LLAMA_CPP_TARGETS]
        out.append(dest / ".venv-convert" / "bin" / "python")
    if engine.pip is not None:
        out.append(dest / ".venv" / "bin" / "python")
    return out


def pip_installed(engine: Engine, dest: Path, run: Callable = subprocess.run) -> bool:
    """Whether the venv of a pip engine holds the pinned distribution at the pinned version."""
    name, version = engine.pip.split("==", 1)
    name = name.split("[", 1)[0]
    python = dest / ".venv" / "bin" / "python"
    if not python.exists():
        return False
    try:
        res = run([str(python), "-c", "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))", name],
                  capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0 and res.stdout.strip() == version


def _finished(engine: Engine, dest: Path, run: Callable) -> list[str]:
    """What a finished build should hold and does not: its files, and for a pip engine the pinned package."""
    missing = [str(p) for p in artifacts(engine, dest) if not p.exists()]
    if engine.pip is not None and not missing and not pip_installed(engine, dest, run):
        missing.append(f"{engine.pip} in {dest / '.venv'}")
    return missing


def check(vendor_dir: Path, name: str, run: Callable | None = None,
          archs: str | None | bool = False) -> str | None:
    """Why ``vendor/<name>`` is not the finished engine the manifest pins, or None when it is.

    A reader that runs a vendored engine asks this first: the stamp alone says a build once finished, not that
    the checkout is still at the pin, unchanged, and still holds what the build made.
    """
    run = run or subprocess.run
    vendor_dir = Path(vendor_dir)
    try:
        engine = read_manifest(vendor_dir / MANIFEST_NAME).get(name)
    except (OSError, ValueError) as exc:
        return f"the manifest cannot be read: {exc}"
    if engine is None:
        return f"{vendor_dir / MANIFEST_NAME} names no engine {name!r}"
    dest = vendor_dir / name
    stamp = read_stamp(dest)
    if stamp is None:
        return "it has no stamp of a finished build (run `ablator vendor`)"
    if stamp.get("key") != build_key(engine, stamp.get("gpu_archs")):
        return "its stamp names another pin than the manifest's (run `ablator vendor`)"
    if engine.build == "llama_cpp":
        # A build is for the cards it was compiled for: one made for other cards may hold no code for these
        here = gpu_archs(run) if archs is False else archs
        if here != stamp.get("gpu_archs"):
            return (f"it was built for {_gpu_name(stamp.get('gpu_archs'))}, and the cards here are "
                    f"{_gpu_name(here)} (run `ablator vendor`)")
    try:
        head, dirty = _source_state(engine, dest, run)
    except (RuntimeError, OSError) as exc:
        # git missing from PATH, or failing on the checkout: the checkout cannot be shown to be the pin
        return f"the checkout cannot be read with git: {exc}"
    if engine.git is not None and head != engine.commit:
        return f"HEAD is {head}, not the pinned {engine.commit}"
    if dirty:
        return "the tracked files were changed after the checkout"
    missing = _finished(engine, dest, run)
    if missing:
        return f"the build is missing {missing}"
    return None


def setup(vendor_dir: Path, names: list[str] | None = None, *, dry_run: bool = False, force: bool = False,
          jobs: int | None = None, run: Callable = subprocess.run, archs: str | None | bool = False,
          echo: Callable[[str], None] = print) -> dict[str, str]:
    """Bring the engines named (all of the manifest's when none are) to their pins and build them.

    Returns each engine's outcome: ``up to date``, ``built``, ``fetched`` (a source the manifest names no build
    for) or, on a dry run, ``would build``.

    A pip engine is installed in a venv of its own under ``vendor/<name>/.venv`` and is run from there as a
    server; it is not the copy ablator's in-process backend imports, which stays the one in ablator's own venv.
    """
    vendor_dir = Path(vendor_dir)
    engines = read_manifest(vendor_dir / MANIFEST_NAME)
    chosen = names or list(engines)
    missing = [n for n in chosen if n not in engines]
    if missing:
        raise ValueError(f"{vendor_dir / MANIFEST_NAME} names no engine {missing}; it names {list(engines)}")
    if archs is False:
        archs = gpu_archs(run) if any(engines[n].build == "llama_cpp" for n in chosen) else None
    jobs = jobs or max(1, min(os.cpu_count() or 1, 16))
    outcome = {}
    for name in chosen:
        engine = engines[name]
        dest = vendor_dir / name
        key = build_key(engine, archs)
        # A source changed by hand is not the pinned engine, and a checkout over it would throw the change away:
        # the call stops rather than build on it or discard it.
        head, dirty = _source_state(engine, dest, run)
        if dirty:
            raise RuntimeError(f"vendor/{name}: the tracked files were changed after the checkout. Remove "
                               f"vendor/{name} to fetch it again, or keep the change outside vendor/ (plugin/ is "
                               "where ablator's own changes go)")
        stamp = read_stamp(dest)
        at_pin = engine.git is None or head == engine.commit
        if (not force and stamp is not None and stamp.get("key") == key and at_pin
                and not _finished(engine, dest, run)):
            echo(f"{name}: up to date ({_describe(engine, archs)})")
            outcome[name] = "up to date"
            continue
        plan = steps(engine, dest, archs, jobs)
        if dry_run:
            for step in plan:
                echo(f"would run: {' '.join(step.argv)}    # {step.why}")
            outcome[name] = "would build"
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        (dest / STAMP_NAME).unlink(missing_ok=True)
        for step in plan:
            echo(f"{name}: {step.why}")
            res = run(list(step.argv))
            if res.returncode != 0:
                raise RuntimeError(f"vendor/{name}: `{' '.join(step.argv)}` exited {res.returncode} ({step.why})")
        head, dirty = _source_state(engine, dest, run)
        if engine.git is not None and (head != engine.commit or dirty):
            raise RuntimeError(f"vendor/{name}: after the checkout HEAD is {head} "
                               f"({'with changed files' if dirty else 'clean'}), not the pinned {engine.commit}")
        built = engine.build is not None or engine.pip is not None
        stamp = {"name": name, "key": key, "pin": engine.pin(), "steps": STEPS_VERSION, "built": built}
        if engine.build == "llama_cpp":
            stamp["gpu_archs"] = archs
        (dest / STAMP_NAME).write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # A source with no build in the manifest is fetched and checked out, nothing more; it is reported as such,
        # not as an engine ready to run (Strata is built by its plugin, which patches it first).
        word = "built" if built else "fetched"
        echo(f"{name}: {word} ({_describe(engine, archs)})")
        if engine.pip is not None:
            echo(f"{name}: installed in {dest / '.venv'}; it serves from there (`{dest / '.venv' / 'bin'}/...`), "
                 "apart from the venv ablator itself runs in")
        outcome[name] = word
    return outcome


def _describe(engine: Engine, archs: str | None) -> str:
    what = engine.pip if engine.pip else f"{engine.git}@{engine.commit[:12]}"
    if engine.build == "llama_cpp":
        what += f", {_gpu_name(archs)}" if archs else ", CPU only"
    return what


def installed(vendor_dir: Path) -> dict[str, dict]:
    """The engines a finished build stands for under ``vendor_dir``, as their stamps name them."""
    out = {}
    vendor_dir = Path(vendor_dir)
    if not vendor_dir.is_dir():
        return out
    for dest in sorted(p for p in vendor_dir.iterdir() if p.is_dir()):
        stamp = read_stamp(dest)
        if stamp is not None:
            out[dest.name] = stamp
    return out
