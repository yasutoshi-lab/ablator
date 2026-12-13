"""Strata's qwen35moe engine built from vendor/strata's pin with ablator's patches over it (issue #778).

`ablator vendor` keeps vendor/strata at its pin and unchanged, so the patches are applied to a clone of it of the
build's own (``<out>/src``), and the build goes to ``<out>/build``. A stamp names what the build was made from: the
pinned commit, the patches' digest and the cards it was built for. A second call whose stamp names the same is
answered from it, and one that names another build starts again from a fresh clone.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ablator import vendor

NAME = "strata"
PATCH_DIR = Path(__file__).parent / "patches"
TARGETS = ("strata-q36",)
STAMP = "ablator-strata.json"
MARKER = ".ablator-strata"   # written before anything else: this directory is the plugin's
CMAKE_FLAGS = ("-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON")
# Raised when what a step does changes, so a build an older plugin made is made again.
STEPS_VERSION = 1


@dataclass(frozen=True)
class StrataBuild:
    root: Path
    commit: str
    patches: str
    gpu_archs: str

    def program(self, name: str = "strata-q36") -> Path:
        return self.root / "build" / name

    def describe(self) -> dict:
        """What a record names the engine by: the pin, ablator's patches over it and the cards it was built for."""
        return {"engine": NAME, "commit": self.commit, "patches": self.patches, "gpu_archs": self.gpu_archs}


def patches(patch_dir: Path = PATCH_DIR) -> list[Path]:
    return sorted(Path(patch_dir).glob("*.patch"))


def patches_digest(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return "sha256:" + h.hexdigest()


def pinned_commit(vendor_dir: Path) -> str:
    """vendor/strata's pin, while the checkout is at it and unchanged."""
    why = vendor.check(Path(vendor_dir), NAME)
    if why is not None:
        raise RuntimeError(f"vendor/{NAME} is not ready: {why}. Fetch it with `ablator vendor --only {NAME}`")
    stamp = json.loads((Path(vendor_dir) / NAME / vendor.STAMP_NAME).read_text(encoding="utf-8"))
    return stamp["pin"]["commit"]


def read_stamp(out: Path) -> dict | None:
    try:
        return json.loads((Path(out) / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _run(run: Callable, cmd: list[str], echo: Callable[[str], None]) -> None:
    echo("$ " + " ".join(cmd))
    done = run(cmd, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{cmd[0]} exited with {done.returncode}: {' '.join(cmd)}")


def build(vendor_dir: Path, out: Path, *, archs: str | None = None, jobs: int | None = None,
          patch_dir: Path = PATCH_DIR, run: Callable = subprocess.run, echo: Callable[[str], None] = print,
          detect: Callable[[], str | None] = vendor.cuda_archs) -> StrataBuild:
    """Clone vendor/strata's pin into ``out/src``, apply the patches and build the engine into ``out/build``."""
    vendor_dir, out = Path(vendor_dir), Path(out)
    commit = pinned_commit(vendor_dir)
    archs = archs or detect()
    if not archs:
        raise RuntimeError("no CUDA card was found to build for; name its compute capability with --archs (86 for "
                           "an RTX A6000 or RTX 30, 89 for an RTX 40)")
    files = patches(patch_dir)
    if not files:
        raise RuntimeError(f"no patches in {patch_dir}")
    digest = patches_digest(files)
    want = {"commit": commit, "patches": digest, "gpu_archs": archs, "targets": list(TARGETS),
            "cmake": list(CMAKE_FLAGS), "steps_version": STEPS_VERSION}
    made = StrataBuild(root=out, commit=commit, patches=digest, gpu_archs=archs)
    have = read_stamp(out)
    if have == want and all(made.program(t).is_file() for t in TARGETS):
        echo(f"{out}: built from {commit[:12]} with these patches for sm_{archs}")
        return made
    # A build made from anything else starts from a fresh clone. Only a directory this plugin made, the one holding
    # its marker, is cleared: another directory that is not empty is refused, whatever it holds (review round 1).
    src = out / "src"
    if out.exists() and any(out.iterdir()):
        if not (out / MARKER).is_file():
            raise RuntimeError(f"{out} holds files this plugin did not make; name another --out")
        (out / STAMP).unlink(missing_ok=True)
        for part in ("src", "build"):
            shutil.rmtree(out / part, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("made by ablator-strata build (issue #778); its src/ and build/ are cleared on a rebuild\n",
                              encoding="utf-8")
    _run(run, ["git", "clone", "--quiet", "--shared", "--no-checkout", str((vendor_dir / NAME).resolve()), str(src)],
         echo)
    _run(run, ["git", "-C", str(src), "checkout", "--quiet", "--detach", commit], echo)
    for f in files:
        _run(run, ["git", "-C", str(src), "apply", "--whitespace=nowarn", str(f.resolve())], echo)
    _run(run, ["cmake", "-S", str(src / "engine"), "-B", str(out / "build"), *CMAKE_FLAGS,
               f"-DCMAKE_CUDA_ARCHITECTURES={archs}"], echo)
    # The jobs the call named, or the cap the vendored builds read, not the CPU count alone (issue #859).
    jobs = jobs or vendor.default_jobs()
    echo(f"building {', '.join(TARGETS)} with {jobs} jobs")
    _run(run, ["cmake", "--build", str(out / "build"), "-j", str(jobs), "--target", *TARGETS], echo)
    missing = [t for t in TARGETS if not made.program(t).is_file()]
    if missing:
        raise RuntimeError(f"the build left no {', '.join(missing)} in {out / 'build'}")
    partial = out / f"{STAMP}.{os.getpid()}.partial"
    partial.write_text(json.dumps(want, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.rename(out / STAMP)
    return made


def locate(out: Path, vendor_dir: Path, patch_dir: Path = PATCH_DIR, *, archs: str | None = None,
           detect: Callable[[], str | None] = vendor.cuda_archs) -> StrataBuild:
    """The finished build in ``out``, while it is still the build of vendor/strata's pin and these patches, made with
    the steps `build` takes now, for the cards here (issue #863).

    ``archs`` names the cards to read the build against, for a build made with `--archs` for other cards than these;
    with none, the cards this host lists are read, as the vendored builds read theirs.
    """
    out = Path(out)
    have = read_stamp(out)
    if have is None:
        raise RuntimeError(f"{out} holds no Strata build; make it with `ablator-strata build`")
    commit, digest = pinned_commit(vendor_dir), patches_digest(patches(patch_dir))
    if have.get("commit") != commit or have.get("patches") != digest or have.get("steps_version") != STEPS_VERSION:
        raise RuntimeError(f"{out} was built from another pin or other patches; build it again with "
                           "`ablator-strata build`")
    if have.get("cmake") != list(CMAKE_FLAGS) or have.get("targets") != list(TARGETS):
        raise RuntimeError(f"{out} was built with other CMake flags or targets than `ablator-strata build` uses now; "
                           "build it again")
    # A build is for the cards it was compiled for: one made for other cards may hold no code for these (issue #863,
    # as `vendor` reads a llama.cpp build).
    here = archs or detect()
    if not here:
        raise RuntimeError(f"no CUDA card was found to read {out}'s build (made for sm_{have.get('gpu_archs')}) "
                           "against; name the cards with --archs")
    # Every card here has to be one the build holds code for; a build for more cards than these also runs here
    # (review round 1).
    def cards(value) -> set[str]:
        return {part.strip() for part in str(value or "").split(";") if part.strip()}

    if not cards(here) <= cards(have.get("gpu_archs")):
        raise RuntimeError(f"{out} was built for sm_{have.get('gpu_archs')}, and the cards here are sm_{here}; build "
                           "it again with `ablator-strata build`, or name the cards it was built for with --archs")
    made = StrataBuild(root=out, commit=commit, patches=digest, gpu_archs=have["gpu_archs"])
    missing = [t for t in TARGETS if not made.program(t).is_file()]
    if missing:
        raise RuntimeError(f"{out}'s build no longer holds {', '.join(missing)}; build it again")
    return made
