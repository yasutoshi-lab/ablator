"""The external inference engines ablator fetches, pins and builds under ``vendor/`` (issue #778).

A model that does not fit one card is served by an engine that offloads part of it, and which engine and which
build answer decides the speed several times over. The engines are named in ``vendor/manifest.yaml``, each
pinned: a git source by its full commit, a pip package by its exact version. ``ablator vendor`` brings each to
that pin under ``vendor/<name>/`` and builds it; the sources and the builds are not committed.

A finished engine carries a stamp (``vendor/<name>/.ablator-vendor.json``) naming what was built: the pin, and
for a llama.cpp build the cards it was built for (CUDA compute capabilities, or AMD gfx targets for HIP). A second call whose stamp still names the same build
does nothing, and a call that fails leaves no stamp, so a half-built engine is never read as finished.

A git source can also be a Python package ablator imports itself (issue #817): its build is ``python`` (an editable
install of the checkout into the venv ``ablator vendor`` runs in) or ``vllm`` (the same, with vLLM's CUDA extension
compiled against the torch that venv already holds, so installing vLLM does not move ablator's torch). The package
is installed where ablator imports it, so the stamp names that venv, and for vLLM the torch and the cards it was
compiled for: a build for another venv, another torch or other cards is not the one a run would import.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import yaml

MANIFEST_NAME = "manifest.yaml"
COMPARISON_MANIFEST_NAME = "comparison_manifest.yaml"
STAMP_NAME = ".ablator-vendor.json"
# Raised when what a step does changes, so a build an older ablator made is made again. It is kept per kind of
# build, so a change to one kind's steps does not take away the stamps of the others. The llama.cpp, plain git and
# pip steps have not changed since version 3; version 4 was written for them while one number covered every kind,
# so a stamp of either is read as their build.
STEPS_VERSION = 4
SAME_STEPS_AS = (3,)
PACKAGE_STEPS_VERSION = 6
TOOL_VENV_STEPS_VERSION = 1

# The most compile jobs a build runs when the call names none: a CUDA compile can take several GiB of RAM each, so the
# host's CPU count alone is not a safe default (issue #859). Shared by the vendored builds and the plugin's.
BUILD_JOBS_CAP = 16


def default_jobs() -> int:
    """The compile jobs a build runs when the call names none: the CPU count, at most `BUILD_JOBS_CAP`."""
    return max(1, min(os.cpu_count() or 1, BUILD_JOBS_CAP))

def steps_version(engine: Engine) -> int:
    """The version of the steps that build ``engine``, the one a new stamp is written with."""
    if engine.build == "tool_venv":
        return TOOL_VENV_STEPS_VERSION
    return PACKAGE_STEPS_VERSION if engine.build in PACKAGE_BUILDS else STEPS_VERSION


def _steps_read_as_current(engine: Engine) -> tuple[int, ...]:
    if engine.build == "tool_venv":
        return (TOOL_VENV_STEPS_VERSION,)
    if engine.build in PACKAGE_BUILDS:
        return (PACKAGE_STEPS_VERSION,)
    return (STEPS_VERSION, *SAME_STEPS_AS)


def stamp_is_for(stamp_key: object, engine: Engine, archs: str | None, python: str | None = None,
                 torch: dict[str, str | None] | None = None) -> bool:
    """Whether a stamp's key names this build, under the steps version it was written with."""
    return any(stamp_key == build_key(engine, archs, python, torch, steps=v) for v in _steps_read_as_current(engine))
BUILDS = ("llama_cpp", "python", "vllm", "tool_venv")
# The builds that install the checkout as a Python package into the venv ablator runs in (issue #817).
PACKAGE_BUILDS = ("python", "vllm")
# The torch distributions vLLM pins; its build is held to the ones the venv already has (issue #817).
TORCH_FAMILY = ("torch", "torchvision", "torchaudio")
# nvcc jobs of a vLLM build: each can take several GiB of RAM, so the build is kept narrow unless --jobs names more.
VLLM_JOBS = 4
VLLM_BUILD_REQUIREMENTS = "requirements/build/cuda.txt"
# Where a vLLM build keeps its compiler cache, under the vendor dir. The editable build compiles in a temporary
# directory it removes afterwards, so what a second build reuses is ccache's cache, which vLLM's setup.py puts in
# front of the compilers whenever ccache is on PATH.
CCACHE_SUBDIR = ".cache/ccache"
# The temporary directory the build compiles in, also under the vendor dir: ccache matches a compilation by its paths
# relative to the base dir, and with the checkout and the build directory both under it those are the same each time.
BUILD_TMP_SUBDIR = ".cache/tmp"
FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
# One requirement pinned to one version: a range or a bare name would let the engine move under the record.
EXACT_PIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])?==[A-Za-z0-9.+!-]+")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# The Python a package build's checkout requires of the venv it is installed into, as its pyproject names it
PYTHON_RANGE = re.compile(r">=(\d+)\.(\d+)(?:,<(\d+)\.(\d+))?")
# The Python version a tool_venv build requests from uv (e.g. "3.11", "3.12", "3.11.9")
TOOL_PYTHON_VERSION = re.compile(r"\d+\.\d+(?:\.\d+)?")
# Torch wheel backend or index URL used by tool_venv to swap CPU torch for CUDA torch at the locked version
TORCH_BACKEND = re.compile(r"(?:auto|cpu|cu\d+|rocm\d+\.\d+|https?://\S+)")


def python_range(spec: str) -> tuple[tuple[int, int], tuple[int, int] | None]:
    """The lowest Python ``spec`` (``>=X.Y`` or ``>=X.Y,<X.Z``) accepts, and the first it refuses, or None."""
    lo_major, lo_minor, hi_major, hi_minor = PYTHON_RANGE.fullmatch(spec).groups()
    return (int(lo_major), int(lo_minor)), (int(hi_major), int(hi_minor)) if hi_major else None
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
    package: str | None = None
    extras: tuple[str, ...] = ()
    torch_backend: str | None = None

    def pin(self) -> dict:
        out: dict = {k: v for k, v in (("git", self.git), ("commit", self.commit), ("pip", self.pip),
                                       ("python", self.python), ("build", self.build), ("package", self.package),
                                       ("torch_backend", self.torch_backend))
                     if v is not None}
        if self.extras:
            out["extras"] = list(self.extras)
        return out


@dataclass(frozen=True)
class Step:
    argv: tuple[str, ...]
    why: str
    env: tuple[tuple[str, str], ...] = ()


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
        unknown = set(spec) - {"git", "commit", "pip", "python", "build", "package", "extras", "torch_backend"}
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        parsed: dict = {}
        for key, value in spec.items():
            if key == "extras":
                if not isinstance(value, list) or not all(isinstance(e, str) and NAME.fullmatch(e) for e in value):
                    raise ValueError(f"{where}: extras must be a list of extra names, got {value!r}")
                parsed[key] = tuple(value)
            elif not isinstance(value, str):
                raise ValueError(f"{where}: {key} must be a string, got {value!r}")  # noqa: TRY004
            else:
                parsed[key] = value
        engine = Engine(name=name, **parsed)
        if (engine.git is None) == (engine.pip is None):
            raise ValueError(f"{where}: names neither or both of `git` and `pip`; an engine comes from one source")
        if engine.git is not None:
            if engine.commit is None or not FULL_COMMIT.fullmatch(engine.commit):
                raise ValueError(f"{where}: a git source is pinned by its full 40-character commit, got "
                                 f"{engine.commit!r}; a branch, a tag or a short hash can come to name another tree")
            if engine.python is not None and engine.build not in (*PACKAGE_BUILDS, "tool_venv"):
                raise ValueError(f"{where}: `python` names the venv of a pip engine, or the Python a package "
                                 "build requires; a git source with no package build has none")
            if engine.python is not None and engine.build in PACKAGE_BUILDS and not PYTHON_RANGE.fullmatch(engine.python):
                raise ValueError(f"{where}: a package build names the Python it requires as >=X.Y or >=X.Y,<X.Z, got "
                                 f"{engine.python!r}")
            if (engine.python is not None and engine.build == "tool_venv"
                    and not (TOOL_PYTHON_VERSION.fullmatch(engine.python) or PYTHON_RANGE.fullmatch(engine.python))):
                raise ValueError(f"{where}: a tool_venv build names Python as X.Y, X.Y.Z, or >=X.Y[,<X.Z], got "
                                 f"{engine.python!r}")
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
        if (engine.build in PACKAGE_BUILDS) != (engine.package is not None):
            raise ValueError(f"{where}: `package` names the distribution a {'/'.join(PACKAGE_BUILDS)} build installs, "
                             "and such a build needs it to check the install")
        if engine.package is not None and not NAME.fullmatch(engine.package):
            raise ValueError(f"{where}: package {engine.package!r} is not a distribution name")
        if engine.extras and engine.build != "tool_venv":
            raise ValueError(f"{where}: `extras` is only valid for a tool_venv build")
        if engine.torch_backend is not None:
            if engine.build != "tool_venv":
                raise ValueError(f"{where}: `torch_backend` is only valid for a tool_venv build")
            if not TORCH_BACKEND.fullmatch(engine.torch_backend):
                raise ValueError(f"{where}: `torch_backend` must be auto, cpu, cuNNN, rocmX.Y, or an index URL, got "
                                 f"{engine.torch_backend!r}")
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


def build_key(engine: Engine, archs: str | None, python: str | None = None,
              torch: dict[str, str | None] | None = None, steps: int | None = None) -> str:
    """What one build is: the pin, the cards a CUDA build is for, and the steps' own version.

    A package build is also the venv it was installed in, and a vLLM build the torch it was compiled against.
    A tool_venv build is also its isolated venv path.
    """
    body: dict = {"pin": engine.pin(), "steps": steps_version(engine) if steps is None else steps}
    if engine.build in ("llama_cpp", "vllm"):
        body["gpu_archs"] = archs
    if engine.build in (*PACKAGE_BUILDS, "tool_venv"):
        body["python"] = python
    if engine.build == "vllm":
        body["torch"] = torch
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def venv_python(python: str | None = None) -> str:
    """The interpreter of the venv a package build installs into: the one ``ablator vendor`` runs in.

    It is named by its path in the venv, not resolved: a venv's python links to a shared interpreter, and resolving
    the link would read two venvs as one.
    """
    return python or str(Path(sys.prefix) / "bin" / "python")


def python_version(python: str, run: Callable = subprocess.run) -> tuple[int, int] | None:
    """The (major, minor) of the interpreter ``python``, or None when it cannot be asked."""
    try:
        res = run([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], capture_output=True,
                  text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.fullmatch(r"(\d+)\.(\d+)", res.stdout.strip()) if res.returncode == 0 else None
    return (int(found.group(1)), int(found.group(2))) if found else None


def installed_version(python: str, package: str, run: Callable = subprocess.run) -> str | None:
    """The version of ``package`` the venv of ``python`` holds, or None when it holds none or cannot be asked."""
    script = ("import importlib.metadata as m, sys\n"
              "try: print(m.version(sys.argv[1]))\n"
              "except m.PackageNotFoundError: sys.exit(3)")
    try:
        res = run([python, "-c", script, package], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() or None if res.returncode == 0 else None


def torch_versions(python: str, run: Callable = subprocess.run) -> dict[str, str | None]:
    """The torch distributions ``python`` holds, each by its version (None when it holds none)."""
    script = ("import importlib.metadata as m, json, sys\n"
              "out = {}\n"
              "for n in sys.argv[1:]:\n"
              "    try: out[n] = m.version(n)\n"
              "    except m.PackageNotFoundError: out[n] = None\n"
              "print(json.dumps(out))")
    try:
        res = run([python, "-c", script, *TORCH_FAMILY], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"{python} cannot be asked for its torch: {exc}") from exc
    if res.returncode != 0:
        raise RuntimeError(f"{python} cannot be asked for its torch: {res.stderr.strip()[-500:]}")
    try:
        found = json.loads(res.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError(f"{python} answered {res.stdout!r} when asked for its torch") from exc
    return {n: found.get(n) for n in TORCH_FAMILY}


def torch_overrides(torch: dict[str, str | None]) -> str:
    """The uv overrides that hold a vLLM build to the venv's torch.

    vLLM pins torch, torchvision and torchaudio to one release; built against the torch the venv holds, it keeps
    that torch. An override also replaces the torch a companion itself requires, so it cannot pick the companion: a
    companion the venv does not hold is installed first, under a constraint that keeps the venv's torch and leaves
    the companion's own torch requirement standing (``torch_constraint``). Here a companion is named at the version
    the venv holds, or without one, which the copy installed just before satisfies. vLLM imports torchvision when
    its engine starts, so a companion cannot be left out. This is the build vLLM documents as using an existing
    torch.
    """
    if not torch.get("torch"):
        raise RuntimeError("the venv holds no torch: install torch first (run.sh does), and vLLM is compiled "
                           "against it")
    return "".join(f"{name}=={version}\n" if version else f"{name}\n" for name, version in torch.items())


def torch_constraint(torch: dict[str, str | None]) -> str:
    """The uv constraint the missing companions are installed under: the venv's torch, as a bound the resolver
    checks against each companion's own torch requirement rather than replaces."""
    return f"torch=={torch['torch']}\n"


def torch_cuda_version(python: str, run: Callable = subprocess.run) -> str | None:
    """The CUDA version ``python``'s torch was built with (``torch.version.cuda``), or None."""
    script = "import torch; print(torch.version.cuda or '')"
    try:
        res = run([python, "-c", script], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    out = res.stdout.strip()
    return out or None


def torch_reinstall_steps(dest: Path, torch: dict[str, str | None], torch_backend: str) -> list[Step]:
    """Reinstall the tool venv's locked torch family from ``torch_backend`` without altering other packages.

    Strips any local version tag (e.g. ``+cpu``) so the same release is fetched from the requested CUDA/ROCm
    backend or wheel index, and passes ``--no-deps --reinstall`` so the rest of ``uv.lock`` stays untouched.
    """
    specs = [f"{name}=={ver.split('+', 1)[0]}" for name, ver in torch.items() if ver]
    if not specs:
        return []
    py = str(dest / ".venv" / "bin" / "python")
    if torch_backend.startswith(("http://", "https://")):
        backend_args = ("--index-url", torch_backend)
    else:
        backend_args = ("--torch-backend", torch_backend)
    return [Step(
        ("uv", "pip", "install", "--python", py, "--reinstall", "--no-deps", *backend_args, *specs),
        f"replace {', '.join(specs)} in {dest / '.venv'} using {torch_backend}",
    )]


def missing_companions(torch: dict[str, str | None]) -> tuple[str, ...]:
    """The torch companions vLLM needs that the venv does not hold."""
    return tuple(name for name in TORCH_FAMILY if name != "torch" and not torch.get(name))


def _cuda_arch_list(archs: str | None) -> str | None:
    # CMake names the cards "86;89", torch's extension build "8.6;8.9"
    if not archs or archs.startswith("gfx"):
        return None
    return ";".join(f"{a[:-1]}.{a[-1]}" for a in archs.split(";"))


def steps(engine: Engine, dest: Path, archs: str | None, jobs: int, python: str | None = None,
          overrides: Path | None = None, companions: tuple[str, ...] = (),
          constraints: Path | None = None) -> list[Step]:
    """The commands that bring one engine to its pin under ``dest`` and build it, in order.

    ``python`` is the venv a package build installs into, and ``overrides`` the file holding a vLLM build to that
    venv's torch (``torch_overrides``).
    """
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
        if engine.build == "vllm":
            # vLLM reads its version from the tag the commit carries (setuptools_scm): without the tags the build
            # names a version no release has
            out.append(Step(("git", "-C", d, "fetch", "--filter=blob:none", "--tags", "origin"),
                            "fetch the tags vLLM reads its version from"))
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
    if engine.build == "python":
        # Reinstalled every time: a step runs only when the build is not the stamped one, and uv would otherwise
        # read the editable install already there as satisfied
        out.append(Step(("uv", "pip", "install", "--python", venv_python(python), "--reinstall-package",
                         engine.package, "-e", d),
                        f"install {engine.package} from the checkout into the venv ablator runs in"))
    if engine.build == "vllm":
        py = venv_python(python)
        held = ("--override", str(overrides)) if overrides is not None else ()
        if companions and constraints is not None:
            out.append(Step(("uv", "pip", "install", "--python", py, *companions, "--constraint", str(constraints)),
                            f"{', '.join(companions)} at a release that accepts the venv's torch"))
        out.append(Step(("uv", "pip", "install", "--python", py, "-r", str(dest / VLLM_BUILD_REQUIREMENTS), *held),
                        "vLLM's build requirements, with the venv's torch kept"))
        env = [("MAX_JOBS", str(jobs)), ("NVCC_THREADS", "1"), ("VLLM_TARGET_DEVICE", "cuda"),
               ("CCACHE_DIR", str((dest.parent / CCACHE_SUBDIR).absolute())),
               # the build directory is a new temporary one each time; under the base dir its paths are rewritten
               # relative to it, so the objects of one build are found by the next
               ("TMPDIR", str((dest.parent / BUILD_TMP_SUBDIR).absolute())),
               ("CCACHE_BASEDIR", str(dest.parent.absolute())), ("CCACHE_NOHASHDIR", "true"),
               ("CCACHE_MAXSIZE", os.environ.get("CCACHE_MAXSIZE", "50G"))]
        arch_list = _cuda_arch_list(archs)
        if arch_list:
            env.append(("TORCH_CUDA_ARCH_LIST", arch_list))
        # The compiled extensions are copied into the checkout; what a later build of the same sources (another venv,
        # another torch, --force) reuses is the compiler cache (CCACHE_SUBDIR)
        # --reinstall-package: a rebuild for another torch or other cards has to compile, not find the install of the
        # same checkout satisfied and keep the extension compiled for the old ones
        out.append(Step(("uv", "pip", "install", "--python", py, "--no-build-isolation", "--reinstall-package",
                         engine.package, "-e", d, *held),
                        f"compile vLLM against the venv's torch for {_gpu_name(archs)} ({jobs} jobs) and install it",
                        tuple(env)))
    if engine.build == "tool_venv":
        venv = str(dest / ".venv")
        py_args = ("--python", engine.python) if engine.python else ()
        extra_args = tuple(a for e in engine.extras for a in ("--extra", e))
        # Use the checkout's uv.lock with --frozen so relative exclude-newer does not drift across days (issue #1049).
        out.append(Step(
            ("uv", "sync", "--frozen", "--no-dev", "--project", d, *py_args, *extra_args),
            f"sync {engine.name} into {venv} from its uv.lock",
            (("UV_PROJECT_ENVIRONMENT", venv),),
        ))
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


def _named(changed: list[str], most: int = 5) -> str:
    """The changed files a message names, the first few and a count of the rest."""
    shown = ", ".join(changed[:most])
    return shown + (f" and {len(changed) - most} more" if len(changed) > most else "")


# What `setup` writes into a checkout itself, by the build that writes it: the stamp on every checkout, the llama.cpp
# build and its converter's venv, and vLLM's compiled extension. Not every upstream ignores these, and none is a change
# to the pinned source; a path another engine's setup does not write is read as a change there (issue #864, review
# round 1).
OWN_OUTPUTS = {
    None: (STAMP_NAME,),
    "llama_cpp": ("build/*", ".venv-convert/*"),
    "vllm": ("vllm/_C*.so",),
    "tool_venv": (".venv/*",),
}


def _own_output(engine: Engine, path: str) -> bool:
    patterns = (*OWN_OUTPUTS[None], *OWN_OUTPUTS.get(getattr(engine, "build", None), ()))
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def _source_state(engine: Engine, dest: Path, run: Callable) -> tuple[str | None, list[str]]:
    """The commit checked out under ``dest`` (None before the first fetch) and the files changed since, empty when none.

    A file git does not ignore is counted whether it is tracked or not: an editable install imports an untracked
    module, and a build that globs its sources compiles an untracked one, so a checkout holding one is not the pinned
    engine, as `environment.checkout_state` reads a checkout (issue #864). The stamp ablator writes is left out.
    """
    if engine.git is None or not (dest / ".git").exists():
        return None, []
    head = _git(dest, "rev-parse", "HEAD", run=run) if _git(dest, "rev-parse", "--verify", "-q", "HEAD^{commit}",
                                                             run=run, check=False) else None
    if not head:
        return head, []
    lines = (_git(dest, "status", "--porcelain", "--untracked-files=all", run=run) or "").splitlines()
    # Read past the status code by splitting once: `_git` strips the output, so the first line can lose the space a
    # status code begins with. An untracked file `setup` itself writes into the checkout is not a change to it.
    entries = [line.split(maxsplit=1) for line in lines if len(line.split(maxsplit=1)) == 2]
    changed = [path for code, path in entries if not (code == "??" and _own_output(engine, path))]
    return head, changed


def artifacts(engine: Engine, dest: Path) -> list[Path]:
    """The files a finished build leaves, so a stamp whose build was since removed is not read as finished."""
    out = []
    if engine.build == "llama_cpp":
        out += [dest / "build" / "bin" / t for t in LLAMA_CPP_TARGETS]
        out.append(dest / ".venv-convert" / "bin" / "python")
    if engine.pip is not None or engine.build == "tool_venv":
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


def installed_from(python: str, package: str, run: Callable = subprocess.run) -> str | None:
    """The directory ``python`` imports ``package`` from when it is an editable install of a checkout, else None."""
    script = ("import importlib.metadata as m, json, sys\n"
              "try: d = m.distribution(sys.argv[1])\n"
              "except m.PackageNotFoundError: sys.exit(3)\n"
              "print(d.read_text('direct_url.json') or '{}')")
    try:
        res = run([python, "-c", script, package], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    try:
        url = json.loads(res.stdout.strip() or "{}")
    except ValueError:
        return None
    if not isinstance(url, dict) or not (url.get("dir_info") or {}).get("editable"):
        return None
    # The URL is percent-encoded: a checkout under a path with a space or a non-ASCII name is named escaped
    parsed = urlparse(str(url.get("url") or ""))
    if parsed.scheme != "file":
        return None
    return url2pathname(parsed.path)


def _finished(engine: Engine, dest: Path, run: Callable, python: str | None = None) -> list[str]:
    """What a finished build should hold and does not: its files, the pinned package of a pip engine, and for a
    package build the checkout installed in the venv ablator runs in."""
    missing = [str(p) for p in artifacts(engine, dest) if not p.exists()]
    if engine.pip is not None and not missing and not pip_installed(engine, dest, run):
        missing.append(f"{engine.pip} in {dest / '.venv'}")
    if engine.build == "vllm" and not any((dest / "vllm").glob("_C*.so")):
        # the extension the in-place build compiled; without it the install imports and fails at the first kernel
        missing.append(str(dest / "vllm" / "_C*.so"))
    if engine.build in PACKAGE_BUILDS:
        py = venv_python(python)
        source = installed_from(py, engine.package, run)
        if source is None or Path(source).resolve() != dest.resolve():
            missing.append(f"{engine.package} installed from {dest} in {py}")
    return missing


def check(vendor_dir: Path, name: str, run: Callable | None = None,
          archs: str | None | bool = False, python: str | None = None,
          *, manifest_name: str = MANIFEST_NAME) -> str | None:
    """Why ``vendor/<name>`` is not the finished engine the manifest pins, or None when it is.

    A reader that runs a vendored engine asks this first: the stamp alone says a build once finished, not that
    the checkout is still at the pin, unchanged, and still holds what the build made.
    """
    run = run or subprocess.run
    vendor_dir = Path(vendor_dir)
    manifest_path = vendor_dir / manifest_name
    try:
        engine = read_manifest(manifest_path).get(name)
    except (OSError, ValueError) as exc:
        return f"the manifest cannot be read: {exc}"
    if engine is None:
        return f"{manifest_path} names no engine {name!r}"
    dest = vendor_dir / name
    stamp = read_stamp(dest)
    if stamp is None:
        return "it has no stamp of a finished build (run `ablator vendor`)"
    if engine.build in PACKAGE_BUILDS:
        py = venv_python(python)
    elif engine.build == "tool_venv":
        py = str(dest / ".venv" / "bin" / "python")
    else:
        py = None
    if py is not None and stamp.get("python") != py:
        return f"it was installed in {stamp.get('python')}, and ablator runs in {py} (run `ablator vendor`)"
    torch = None
    if engine.build == "vllm":
        try:
            torch = torch_versions(py, run)
        except RuntimeError as exc:
            return str(exc)
        if torch != stamp.get("torch"):
            return (f"it was compiled against {stamp.get('torch')}, and the venv holds {torch} "
                    "(run `ablator vendor`)")
    if not stamp_is_for(stamp.get("key"), engine, stamp.get("gpu_archs"), py, torch):
        return "its stamp names another pin than the manifest's (run `ablator vendor`)"
    if engine.build in ("llama_cpp", "vllm"):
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
        return f"files were changed or added after the checkout: {_named(dirty)}"
    missing = _finished(engine, dest, run, py)
    if missing:
        return f"the build is missing {missing}"
    return None


def setup(vendor_dir: Path, names: list[str] | None = None, *, dry_run: bool = False, force: bool = False,
          jobs: int | None = None, run: Callable = subprocess.run, archs: str | None | bool = False,
          echo: Callable[[str], None] = print, python: str | None = None,
          manifest_name: str = MANIFEST_NAME) -> dict[str, str]:
    """Bring the engines named (all of the manifest's when none are) to their pins and build them.

    Returns each engine's outcome: ``up to date``, ``built``, ``fetched`` (a source the manifest names no build
    for), ``skipped`` (a package build this venv's Python or this host's cards cannot take) or, on a dry run,
    ``would build``.

    A pip engine is installed in a venv of its own under ``vendor/<name>/.venv`` and is run from there as a
    server; it is not the copy ablator's in-process backend imports, which stays the one in ablator's own venv.
    A package build (``python``, ``vllm``) is installed into the venv ablator runs in (``python``, by default the
    one this call runs in), since that is the copy ablator imports. The engines are set up in the manifest's
    order, so a package another one depends on (transformers) is named first and is the one the later install
    finds already there.
    """
    vendor_dir = Path(vendor_dir)
    manifest_path = vendor_dir / manifest_name
    engines = read_manifest(manifest_path)
    chosen = names or list(engines)
    missing = [n for n in chosen if n not in engines]
    if missing:
        raise ValueError(f"{manifest_path} names no engine {missing}; it names {list(engines)}")
    if archs is False:
        archs = gpu_archs(run) if any(engines[n].build in ("llama_cpp", "vllm") for n in chosen) else None
    named_jobs = jobs
    jobs = jobs or default_jobs()
    outcome = {}
    held_before = {} if dry_run else _venv_holds(engines, vendor_dir, python, run)
    for name in chosen:
        engine = engines[name]
        dest = vendor_dir / name
        py = venv_python(python) if engine.build in PACKAGE_BUILDS else None
        tool_py = str(dest / ".venv" / "bin" / "python") if engine.build == "tool_venv" else None
        stamp_py = py if py is not None else tool_py
        # A checkout that does not accept the venv's Python cannot be installed into it. It is left out, and
        # the copy the venv already holds stays (transformers 5.x and vLLM require 3.11, ablator runs on 3.10;
        # vLLM 0.35 refuses 3.15).
        if py is not None and engine.python is not None:
            lowest, refused = python_range(engine.python)
            have = python_version(py, run)
            if have is None or have < lowest or (refused is not None and have >= refused):
                why = (f"the checkout requires Python {engine.python}, and {py} is "
                       f"{'.'.join(map(str, have)) if have else 'not answering'}")
                held = installed_version(py, engine.package, run)
                if held is None and names is not None:
                    # named, and the venv holds no copy to keep: a success here would leave the engine missing
                    raise RuntimeError(f"vendor/{name}: {why}, and the venv holds no {engine.package} to keep")
                echo(f"{name}: skipped: {why}; " + (f"the {engine.package} {held} the venv holds stays" if held
                                                    else f"the venv holds no {engine.package}"))
                outcome[name] = "skipped"
                continue
        if engine.build == "vllm" and (not archs or archs.startswith("gfx")) and names is None:
            # every engine was asked for: a host with no CUDA card gets the others, and vLLM is named as left out
            echo(f"{name}: skipped: the vLLM build compiles for CUDA cards, and the cards here are {_gpu_name(archs)}")
            outcome[name] = "skipped"
            continue
        torch = torch_versions(py, run) if engine.build == "vllm" else None
        key = build_key(engine, archs, stamp_py, torch)
        # A source changed by hand is not the pinned engine, and a checkout over it would throw the change away:
        # the call stops rather than build on it or discard it.
        head, dirty = _source_state(engine, dest, run)
        if dirty:
            raise RuntimeError(f"vendor/{name}: files were changed or added after the checkout ({_named(dirty)}). Remove "
                               f"vendor/{name} to fetch it again, or keep the change outside vendor/ (plugin/ is "
                               "where ablator's own changes go)")
        stamp = read_stamp(dest)
        at_pin = engine.git is None or head == engine.commit
        if (not force and stamp is not None and stamp_is_for(stamp.get("key"), engine, archs, stamp_py, torch) and at_pin
                and not _finished(engine, dest, run, py)):
            echo(f"{name}: up to date ({_describe(engine, archs)})")
            outcome[name] = "up to date"
            continue
        if engine.build == "vllm" and (not archs or archs.startswith("gfx")):
            # the build compiles vLLM's CUDA kernels; it is refused before anything in the venv is changed
            raise RuntimeError(f"vendor/{name}: the vLLM build compiles for CUDA cards, and the cards here are "
                               f"{_gpu_name(archs)}")
        if engine.build == "vllm" and shutil.which("ccache") is None and shutil.which("sccache") is None:
            echo(f"{name}: ccache is not on PATH, so this build is not cached and a rebuild compiles everything "
                 "again (install ccache, e.g. `apt install ccache`)")
        overrides = vendor_dir / f".{name}-overrides.txt" if engine.build == "vllm" else None
        # A directory an earlier manifest filled another way (vLLM was a pip engine: a venv and a stamp, no checkout)
        # cannot be cloned into. It is removed when its stamp shows ablator made it for a pip pin; anything else is
        # left for the user to look at.
        stale = engine.git is not None and dest.exists() and not (dest / ".git").exists() and any(dest.iterdir())
        if stale:
            earlier = read_stamp(dest)
            if not (earlier and "pip" in (earlier.get("pin") or {})):
                raise RuntimeError(f"vendor/{name} holds files and no checkout, and no stamp shows ablator made it: "
                                   f"remove vendor/{name} to fetch {engine.git} there")
            if dry_run:
                echo(f"would remove {dest}    # the {earlier['pin']['pip']} install an earlier manifest made")
            else:
                echo(f"{name}: removing {dest}, the {earlier['pin']['pip']} install an earlier manifest made")
                shutil.rmtree(dest)
        constraints = vendor_dir / f".{name}-constraints.txt" if engine.build == "vllm" else None
        companions = missing_companions(torch) if engine.build == "vllm" else ()
        plan = steps(engine, dest, archs, (named_jobs or VLLM_JOBS) if engine.build == "vllm" else jobs, py,
                     overrides, companions, constraints)
        if dry_run:
            if overrides is not None:
                echo(f"would write {overrides}: " + torch_overrides(torch).replace(chr(10), "; ").strip("; "))
                echo(f"would write {constraints}: " + torch_constraint(torch).strip())
            for step in plan:
                echo(f"would run: {' '.join(step.argv)}    # {step.why}")
            if engine.build == "tool_venv" and engine.torch_backend is not None:
                echo(f"would replace torch in {dest / '.venv'} using {engine.torch_backend} (same locked version)")
            outcome[name] = "would build"
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        (dest / STAMP_NAME).unlink(missing_ok=True)
        if overrides is not None:
            overrides.write_text(torch_overrides(torch), encoding="utf-8")
            constraints.write_text(torch_constraint(torch), encoding="utf-8")
            (vendor_dir / BUILD_TMP_SUBDIR).mkdir(parents=True, exist_ok=True)
        for step in plan:
            echo(f"{name}: {step.why}")
            res = run(list(step.argv), env={**os.environ, **dict(step.env)}) if step.env else run(list(step.argv))
            if res.returncode != 0:
                raise RuntimeError(f"vendor/{name}: `{' '.join(step.argv)}` exited {res.returncode} ({step.why})")
        if engine.build == "tool_venv" and engine.torch_backend is not None:
            try:
                locked_torch = torch_versions(tool_py, run)
            except RuntimeError:
                locked_torch = {}
            for step in torch_reinstall_steps(dest, locked_torch, engine.torch_backend):
                echo(f"{name}: {step.why}")
                res = run(list(step.argv), env={**os.environ, **dict(step.env)}) if step.env else run(list(step.argv))
                if res.returncode != 0:
                    raise RuntimeError(f"vendor/{name}: `{' '.join(step.argv)}` exited {res.returncode} ({step.why})")
        head, dirty = _source_state(engine, dest, run)
        if engine.git is not None and (head != engine.commit or dirty):
            raise RuntimeError(f"vendor/{name}: after the checkout HEAD is {head} "
                               f"({'with changed files: ' + _named(dirty) if dirty else 'clean'}), not the pinned "
                               f"{engine.commit}")
        # An install that exited 0 is not yet the package the manifest names: a `package` the checkout does not
        # provide would be stamped as finished and then refused by every check
        if engine.build in PACKAGE_BUILDS:
            missing = _finished(engine, dest, run, py)
            if missing:
                raise RuntimeError(f"vendor/{name}: the install finished, and the venv does not hold {missing}; "
                                   "check that `package` names the distribution the checkout provides")
        if engine.build == "vllm":
            # The install brings in the companions vLLM needs that the venv did not hold (torchvision, torchaudio),
            # so the torch the build stands for is read after it. torch itself has to be the one it was compiled
            # against.
            after = torch_versions(py, run)
            if after.get("torch") != torch.get("torch"):
                raise RuntimeError(f"vendor/{name}: the install moved torch from {torch.get('torch')} to "
                                   f"{after.get('torch')}, and vLLM was compiled against the first")
            torch = after
            key = build_key(engine, archs, py, torch)
        built = engine.build is not None or engine.pip is not None
        stamp = {"name": name, "key": key, "pin": engine.pin(), "steps": steps_version(engine), "built": built}
        if engine.build in ("llama_cpp", "vllm"):
            stamp["gpu_archs"] = archs
        if stamp_py is not None:
            stamp["python"] = stamp_py
        if engine.build == "vllm":
            stamp["torch"] = torch
        if engine.build == "tool_venv":
            tool_py_ver = python_version(tool_py, run)
            try:
                tool_torch = torch_versions(tool_py, run)
            except RuntimeError:
                tool_torch = None
            stamp["python_version"] = ".".join(map(str, tool_py_ver)) if tool_py_ver else None
            stamp["extras"] = list(engine.extras)
            stamp["torch"] = tool_torch
            stamp["cuda_version"] = torch_cuda_version(tool_py, run)
        (dest / STAMP_NAME).write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # A source with no build in the manifest is fetched and checked out, nothing more; it is reported as such,
        # not as an engine ready to run (Strata is built by its plugin, which patches it first).
        word = "built" if built else "fetched"
        echo(f"{name}: {word} ({_describe(engine, archs)})")
        if py is not None:
            echo(f"{name}: {engine.package} is installed from {dest} into {py}")
        if engine.build == "tool_venv":
            echo(f"{name}: installed in {dest / '.venv'}; runs from `{tool_py}` apart from ablator's own venv")
        if engine.pip is not None:
            echo(f"{name}: installed in {dest / '.venv'}; it serves from there (`{dest / '.venv' / 'bin'}/...`), "
                 "apart from the venv ablator itself runs in")
        outcome[name] = word
    # A later install resolves its own dependencies and can replace a package an earlier engine installed from its
    # checkout (vLLM pulling a registry transformers over the vendored one), or move the torch vLLM was compiled
    # against; `--only` installing one package can move another the call did not name. What the venv holds for each
    # package build stamped for it is read again once every engine is in. An engine this call built has to still be
    # held as its stamp names it; one it did not name is taken back only when this call changed what the venv holds
    # for it, so a stamp the call had nothing to do with is left to `check` to judge.
    if not dry_run and any(engines[n].build in PACKAGE_BUILDS and outcome.get(n) == "built" for n in chosen):
        replaced = {}
        for name, (state, why) in _venv_holds(engines, vendor_dir, python, run).items():
            built_now = outcome.get(name) == "built"
            if why is not None and (built_now or held_before.get(name, (state,))[0] != state):
                (vendor_dir / name / STAMP_NAME).unlink(missing_ok=True)
                replaced[name] = why
        if replaced:
            raise RuntimeError(f"a later install changed what earlier engines installed: {replaced}. Name in the "
                               "manifest versions the later engines accept")
    return outcome


def _venv_holds(engines: dict[str, Engine], vendor_dir: Path, python: str | None,
                run: Callable) -> dict[str, tuple[tuple, str | None]]:
    """For each package build stamped for the venv: what the venv holds for it (where the package is imported from,
    and for vLLM the torch), and why that is not what the stamp names, or None when it is."""
    py = venv_python(python)
    out = {}
    for name, engine in engines.items():
        stamp = read_stamp(vendor_dir / name)
        if engine.build not in PACKAGE_BUILDS or stamp is None or stamp.get("python") != py:
            continue
        dest = vendor_dir / name
        source = installed_from(py, engine.package, run)
        torch = None
        if engine.build == "vllm":
            try:
                torch = torch_versions(py, run)
            except RuntimeError as exc:
                torch = str(exc)
        why = None
        if source is None or Path(source).resolve() != dest.resolve():
            why = f"{engine.package} is no longer installed from {dest} in {py}"
        elif engine.build == "vllm" and torch != stamp.get("torch"):
            why = f"vLLM was compiled against {stamp.get('torch')}, and the venv now holds {torch}"
        out[name] = ((source, json.dumps(torch, sort_keys=True)), why)
    return out


def _describe(engine: Engine, archs: str | None) -> str:
    what = engine.pip if engine.pip else f"{engine.git}@{engine.commit[:12]}"
    if engine.build in ("llama_cpp", "vllm"):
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
