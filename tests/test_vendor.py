"""`ablator vendor`: the engines vendor/manifest.yaml pins are fetched, built and stamped (issue #778).

The git sources here are local repositories the test makes, and the card is named by the test (``archs``) or by a
stand-in nvidia-smi, so nothing reads the network or the host's cards.
"""
from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import pytest

from ablator import vendor
from ablator.cli import main

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def cards_here(monkeypatch):
    """The cards a check compares a build with are named here (CUDA 8.6), not read from the host."""
    monkeypatch.setattr(vendor, "gpu_archs", lambda run=None: "86")


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def source_repo(tmp_path, name="src"):
    src = tmp_path / name
    src.mkdir()
    git(src, "init", "-q", "-b", "main")
    git(src, "config", "user.email", "t@example.invalid")
    git(src, "config", "user.name", "t")
    git(src, "config", "uploadpack.allowAnySHA1InWant", "true")
    (src / "a.txt").write_text("one\n")
    git(src, "add", "a.txt")
    git(src, "commit", "-q", "-m", "one")
    first = git(src, "rev-parse", "HEAD")
    (src / "a.txt").write_text("two\n")
    git(src, "commit", "-q", "-am", "two")
    return src, first, git(src, "rev-parse", "HEAD")


def write_manifest(vdir, engines):
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / "manifest.yaml").write_text(json.dumps({"engines": engines}))


class Recorder:
    """Runs the commands for real and remembers the ones that change something (not the read-only git calls)."""

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def __call__(self, argv, **kw):
        reads = argv[:1] == ["git"] and any(a in argv for a in ("rev-parse", "status"))
        if not reads:
            self.calls.append(list(argv))
        if self.fail_on and self.fail_on in argv:
            return subprocess.CompletedProcess(argv, 2, "", "")
        return subprocess.run(argv, check=False, **kw)


def test_a_git_engine_is_checked_out_at_its_pin_stamped_and_then_left_alone(tmp_path):
    src, first, _ = source_repo(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": str(src), "commit": first}})
    rec = Recorder()
    assert vendor.setup(vdir, run=rec, archs=None, echo=lambda s: None) == {"eng": "fetched"}
    assert git(vdir / "eng", "rev-parse", "HEAD") == first
    assert (vdir / "eng" / "a.txt").read_text() == "one\n"
    stamp = json.loads((vdir / "eng" / vendor.STAMP_NAME).read_text())
    assert stamp["pin"] == {"git": str(src), "commit": first}
    assert stamp["built"] is False

    rec2 = Recorder()
    assert vendor.setup(vdir, run=rec2, archs=None, echo=lambda s: None) == {"eng": "up to date"}
    assert rec2.calls == []


def test_a_new_pin_in_the_manifest_is_fetched_again(tmp_path):
    src, first, second = source_repo(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": str(src), "commit": first}})
    vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None)
    write_manifest(vdir, {"eng": {"git": str(src), "commit": second}})
    assert vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None) == {"eng": "fetched"}
    assert git(vdir / "eng", "rev-parse", "HEAD") == second


def test_a_checkout_moved_off_the_pin_is_not_read_as_up_to_date(tmp_path):
    src, first, second = source_repo(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": str(src), "commit": first}})
    vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None)
    git(vdir / "eng", "checkout", "-q", "--detach", second)
    assert vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None) == {"eng": "fetched"}
    assert git(vdir / "eng", "rev-parse", "HEAD") == first


def test_a_source_changed_by_hand_stops_the_call_and_keeps_the_change(tmp_path):
    src, first, _ = source_repo(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": str(src), "commit": first}})
    vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None)
    (vdir / "eng" / "a.txt").write_text("edited\n")
    with pytest.raises(RuntimeError, match="changed or added after the checkout"):
        vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None, force=True)
    assert (vdir / "eng" / "a.txt").read_text() == "edited\n"


def test_a_failed_step_leaves_no_stamp(tmp_path):
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"pip": "pkg==1.0"}})
    (vdir / "eng").mkdir()
    (vdir / "eng" / vendor.STAMP_NAME).write_text(json.dumps({"key": "an older build"}))
    with pytest.raises(RuntimeError, match="exited 2"):
        vendor.setup(vdir, run=Recorder(fail_on="pkg==1.0"), archs=None, echo=lambda s: None)
    assert not (vdir / "eng" / vendor.STAMP_NAME).exists()


def test_a_dry_run_runs_nothing_and_writes_nothing(tmp_path):
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": "https://example.invalid/x", "commit": "a" * 40}})
    rec, lines = Recorder(), []
    assert vendor.setup(vdir, run=rec, archs=None, dry_run=True, echo=lines.append) == {"eng": "would build"}
    assert rec.calls == []
    assert sorted(p.name for p in vdir.iterdir()) == ["manifest.yaml"]
    assert any(line.startswith("would run: git clone") for line in lines)


def test_llama_cpp_is_built_for_the_cards_found_and_again_when_they_change():
    engine = vendor.Engine("llama.cpp", git="https://example.invalid/x", commit="a" * 40, build="llama_cpp")
    cuda = next(s.argv for s in vendor.steps(engine, Path("v/llama.cpp"), "86", 4) if "-S" in s.argv)
    assert "-DGGML_CUDA=ON" in cuda and "-DCMAKE_CUDA_ARCHITECTURES=86" in cuda
    cpu = next(s.argv for s in vendor.steps(engine, Path("v/llama.cpp"), None, 4) if "-S" in s.argv)
    assert "-DGGML_CUDA=OFF" in cpu and not any(a.startswith("-DCMAKE_CUDA_ARCHITECTURES") for a in cpu)
    assert vendor.build_key(engine, "86") != vendor.build_key(engine, "86;89")
    plain = vendor.Engine("strata", git="https://example.invalid/y", commit="b" * 40)
    assert vendor.build_key(plain, "86") == vendor.build_key(plain, None)


def test_the_cards_are_read_from_nvidia_smi(monkeypatch):
    monkeypatch.setattr(vendor.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    fake = lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "8.6\n8.9\n8.6\n", "")
    assert vendor.cuda_archs(fake) == "86;89"
    monkeypatch.setattr(vendor.shutil, "which", lambda name: None)
    assert vendor.cuda_archs(fake) is None


@pytest.mark.parametrize("spec, message", [
    ({"git": "u", "commit": "abc1234"}, "full 40-character commit"),
    ({"git": "u", "commit": "main"}, "full 40-character commit"),
    ({"pip": "vllm>=0.35"}, "pinned to one version"),
    ({"pip": "vllm"}, "pinned to one version"),
    ({"git": "u", "commit": "a" * 40, "pip": "x==1"}, "neither or both"),
    ({"pip": "x==1", "build": "llama_cpp"}, "a pip engine has none"),
    ({"git": "u", "commit": "a" * 40, "build": "make"}, "is not one of"),
    ({"git": "u", "commit": "a" * 40, "branch": "main"}, "unknown keys"),
    ({"git": "u", "commit": "a" * 40, "build": "python"}, "`package` names the distribution"),
    ({"git": "u", "commit": "a" * 40, "build": "vllm"}, "`package` names the distribution"),
    ({"git": "u", "commit": "a" * 40, "package": "x"}, "`package` names the distribution"),
    ({"git": "u", "commit": "a" * 40, "build": "python", "package": "a/b"}, "not a distribution name"),
    ({"git": "u", "commit": "a" * 40, "python": ">=3.11"}, "a git source with no package build has none"),
    ({"git": "u", "commit": "a" * 40, "build": "python", "package": "p", "python": "3.11"}, "as >=X.Y or"),
])
def test_an_engine_that_is_not_pinned_is_refused(tmp_path, spec, message):
    write_manifest(tmp_path, {"eng": spec})
    with pytest.raises(ValueError, match=message):
        vendor.read_manifest(tmp_path / "manifest.yaml")


@pytest.mark.parametrize("name", ["..", ".hidden", "a/b"])
def test_an_engine_name_that_is_not_a_plain_directory_is_refused(tmp_path, name):
    write_manifest(tmp_path, {name: {"pip": "x==1"}})
    with pytest.raises(ValueError, match="used as a directory"):
        vendor.read_manifest(tmp_path / "manifest.yaml")


def test_the_repository_manifest_pins_every_engine():
    engines = vendor.read_manifest(REPO / "vendor" / "manifest.yaml")
    assert {"llama.cpp", "strata", "vllm", "transformers", "lm-evaluation-harness"} <= set(engines)
    # the packages ablator imports are installed from their checkouts, transformers ahead of those that need it
    order = list(engines)
    assert all(engines[n].build in vendor.PACKAGE_BUILDS for n in ("transformers", "lm-evaluation-harness", "vllm"))
    assert order.index("transformers") < min(order.index("lm-evaluation-harness"), order.index("vllm"))


def test_the_command_names_an_engine_the_manifest_does_not(tmp_path, capsys):
    write_manifest(tmp_path, {"eng": {"pip": "x==1"}})
    assert main(["vendor", "--vendor-dir", str(tmp_path), "--only", "other", "--dry-run"]) == 1
    assert "names no engine ['other']" in capsys.readouterr().err


def test_a_new_url_in_the_manifest_is_the_one_fetched_from(tmp_path):
    old, first, _ = source_repo(tmp_path, "old")
    new, _, _ = source_repo(tmp_path, "new")
    (new / "b.txt").write_text("only at the new URL\n")
    git(new, "add", "b.txt")
    git(new, "commit", "-q", "-m", "three")
    only_new = git(new, "rev-parse", "HEAD")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": str(old), "commit": first}})
    vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None)
    write_manifest(vdir, {"eng": {"git": str(new), "commit": only_new}})
    vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None)
    assert git(vdir / "eng", "rev-parse", "HEAD") == only_new
    assert git(vdir / "eng", "remote", "get-url", "origin") == str(new)


class FakeBuild(Recorder):
    """Runs git for real; stands in for cmake and uv by leaving the files a build leaves."""

    def __init__(self, dest):
        super().__init__()
        self.dest = dest

    def __call__(self, argv, **kw):
        if argv[0] in ("cmake", "uv"):
            self.calls.append(list(argv))
            for p in vendor.artifacts(vendor.Engine("x", git="u", commit="a" * 40, build="llama_cpp"), self.dest):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("")
            return subprocess.CompletedProcess(argv, 0, "", "")
        return super().__call__(argv, **kw)


def vendored_llama_cpp(tmp_path):
    src = tmp_path / "llama-src"
    src.mkdir()
    git(src, "init", "-q", "-b", "main")
    git(src, "config", "user.email", "t@example.invalid")
    git(src, "config", "user.name", "t")
    (src / "convert_hf_to_gguf.py").write_text("# stub\n")
    git(src, "add", ".")
    git(src, "commit", "-q", "-m", "one")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"llama.cpp": {"git": str(src), "commit": git(src, "rev-parse", "HEAD"),
                                        "build": "llama_cpp"}})
    vendor.setup(vdir, run=FakeBuild(vdir / "llama.cpp"), archs="86", echo=lambda s: None)
    return vdir / "llama.cpp"


def root_at(monkeypatch, root):
    """The export's root candidates, read from ``root`` rather than from the checkout the tests run in."""
    from ablator import export as export_mod

    monkeypatch.setattr(export_mod, "REPO_ROOT", root)
    monkeypatch.delenv("ABULATOR_LLAMA_CPP", raising=False)


def test_the_export_reads_the_vendored_llama_cpp_only_while_it_is_the_pinned_build(tmp_path, monkeypatch):
    from ablator import export as export_mod

    root_at(monkeypatch, tmp_path)
    dest = vendored_llama_cpp(tmp_path)
    assert export_mod.resolve_llama_cpp(None) == tmp_path / "vendor" / "llama.cpp"

    (dest / "convert_hf_to_gguf.py").write_text("# edited\n")
    with pytest.raises(RuntimeError, match="ablator vendor --vendor-dir .* --only llama.cpp"):
        export_mod.resolve_llama_cpp(None)
    git(dest, "checkout", "--", "convert_hf_to_gguf.py")
    assert export_mod.resolve_llama_cpp(None) == tmp_path / "vendor" / "llama.cpp"

    (dest / "build" / "bin" / "llama-quantize").unlink()
    with pytest.raises(RuntimeError, match="ablator vendor --vendor-dir .* --only llama.cpp"):
        export_mod.resolve_llama_cpp(None)
    assert "missing" in vendor.check(tmp_path / "vendor", "llama.cpp")


def test_a_build_removed_after_its_stamp_is_built_again(tmp_path):
    dest = vendored_llama_cpp(tmp_path)
    (dest / ".venv-convert" / "bin" / "python").unlink()
    rec = FakeBuild(dest)
    assert vendor.setup(tmp_path / "vendor", run=rec, archs="86", echo=lambda s: None) == {"llama.cpp": "built"}
    assert any(c[0] == "cmake" for c in rec.calls)
    assert vendor.setup(tmp_path / "vendor", run=FakeBuild(dest), archs="86",
                        echo=lambda s: None) == {"llama.cpp": "up to date"}


def test_the_conversion_runs_in_the_converter_venv_when_the_checkout_has_one(tmp_path, monkeypatch):
    from ablator import export as export_mod

    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(export_mod.subprocess, "run", fake_run)
    llama = tmp_path / "llama.cpp"
    llama.mkdir()
    export_mod.convert_to_gguf(tmp_path, tmp_path / "a.gguf", llama)
    assert seen[-1][0] == "python3"
    (llama / ".venv-convert" / "bin").mkdir(parents=True)
    (llama / ".venv-convert" / "bin" / "python").write_text("")
    export_mod.convert_to_gguf(tmp_path, tmp_path / "b.gguf", llama)
    assert seen[-1][0] == str(llama / ".venv-convert" / "bin" / "python")


def test_llama_cpp_builds_the_programs_the_export_runs():
    assert {"llama-quantize", "llama-cli", "llama-server", "llama-fit-params"} <= set(vendor.LLAMA_CPP_TARGETS)


class FakePip(Recorder):
    """Stands in for uv and for the venv's python, which answers with the version ``installed`` names."""

    def __init__(self, dest, installed):
        super().__init__()
        self.dest, self.installed = dest, installed

    def __call__(self, argv, **kw):
        if argv[0] == "uv":
            self.calls.append(list(argv))
            python = self.dest / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("")
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[0].endswith("/bin/python"):
            ok = self.installed is not None
            return subprocess.CompletedProcess(argv, 0 if ok else 1, f"{self.installed}\n" if ok else "", "")
        return super().__call__(argv, **kw)


def test_a_pip_engine_whose_package_is_gone_or_moved_is_installed_again(tmp_path):
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"pip": "pkg[extra]==1.0"}})
    dest = vdir / "eng"
    assert vendor.setup(vdir, run=FakePip(dest, "1.0"), archs=None, echo=lambda s: None) == {"eng": "built"}
    assert vendor.check(vdir, "eng", run=FakePip(dest, "1.0")) is None
    assert vendor.setup(vdir, run=FakePip(dest, "1.0"), archs=None, echo=lambda s: None) == {"eng": "up to date"}
    for other in ("0.9", None):
        assert "pkg[extra]==1.0" in vendor.check(vdir, "eng", run=FakePip(dest, other))
        rec = FakePip(dest, other)
        assert vendor.setup(vdir, run=rec, archs=None, echo=lambda s: None) == {"eng": "built"}
        assert any("pkg[extra]==1.0" in c for c in rec.calls)


def test_a_manifest_that_is_not_yaml_is_refused_and_does_not_stop_a_named_checkout(tmp_path, monkeypatch):
    from ablator import export as export_mod

    (tmp_path / "vendor" / "llama.cpp").mkdir(parents=True)
    (tmp_path / "vendor" / "llama.cpp" / "convert_hf_to_gguf.py").write_text("# stub")
    (tmp_path / "vendor" / "manifest.yaml").write_text("engines: [unclosed\n")
    with pytest.raises(ValueError, match="not YAML"):
        vendor.read_manifest(tmp_path / "vendor" / "manifest.yaml")
    assert "cannot be read" in vendor.check(tmp_path / "vendor", "llama.cpp")
    named = tmp_path / "named"
    named.mkdir()
    (named / "convert_hf_to_gguf.py").write_text("# stub")
    root_at(monkeypatch, tmp_path)
    assert export_mod.resolve_llama_cpp(str(named)) == named
    with pytest.raises(RuntimeError, match="not the pinned build: .*cannot be read"):
        export_mod.resolve_llama_cpp(None)


def test_a_checkout_git_cannot_read_stops_the_export_with_the_reason(tmp_path, monkeypatch):
    """Issue #865: the unpinned checkout in the root is not taken in place of a vendored one that is not ready; the
    reason is shown, and a checkout named by the caller is still used."""
    from ablator import export as export_mod

    root_at(monkeypatch, tmp_path)
    vendored_llama_cpp(tmp_path)

    def no_git(argv, **kw):
        if argv[0] == "git":
            raise FileNotFoundError("git")
        return subprocess.run(argv, check=False, **kw)

    assert "cannot be read with git" in vendor.check(tmp_path / "vendor", "llama.cpp", run=no_git)
    fallback = tmp_path / "llama.cpp"
    fallback.mkdir()
    (fallback / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.setattr(vendor.subprocess, "run", no_git)
    with pytest.raises(RuntimeError, match="is not the pinned build: the checkout cannot be read with git"):
        export_mod.resolve_llama_cpp(None)
    assert export_mod.resolve_llama_cpp(str(fallback)) == fallback


def test_a_build_for_other_cards_is_not_ready_here(tmp_path):
    vendored_llama_cpp(tmp_path)
    vdir = tmp_path / "vendor"
    assert vendor.check(vdir, "llama.cpp") is None
    assert "built for CUDA 86, and the cards here are CUDA 89" in vendor.check(vdir, "llama.cpp", archs="89")
    assert "the CPU (no card found)" in vendor.check(vdir, "llama.cpp", archs=None)


def test_amd_cards_are_read_from_rocminfo_and_built_with_hip(monkeypatch):
    monkeypatch.setattr(vendor.shutil, "which", lambda name: "/opt/rocm/bin/rocminfo" if name == "rocminfo" else None)
    out = "Name: AMD Ryzen\n  Name: gfx000\n  Name: gfx1100\n  Name: gfx1100\n  Name: gfx90a\n"
    fake = lambda argv, **kw: subprocess.CompletedProcess(argv, 0, out, "")
    assert vendor.hip_archs(fake) == "gfx1100;gfx90a"
    engine = vendor.Engine("llama.cpp", git="https://example.invalid/x", commit="a" * 40, build="llama_cpp")
    conf = next(s.argv for s in vendor.steps(engine, Path("v/llama.cpp"), "gfx1100", 4) if "-S" in s.argv)
    assert "-DGGML_HIP=ON" in conf and "-DAMDGPU_TARGETS=gfx1100" in conf


@pytest.mark.parametrize("archs, on", [("86", "-DGGML_CUDA=ON"), ("gfx1100", "-DGGML_HIP=ON"), (None, None)])
def test_every_backend_is_named_so_a_rebuild_for_other_cards_drops_the_last_one(archs, on):
    engine = vendor.Engine("llama.cpp", git="https://example.invalid/x", commit="a" * 40, build="llama_cpp")
    conf = next(s.argv for s in vendor.steps(engine, Path("v/llama.cpp"), archs, 4) if "-S" in s.argv)
    for backend in ("CUDA", "HIP"):
        flags = [a for a in conf if a.startswith(f"-DGGML_{backend}=")]
        assert flags == [on if on and backend in on else f"-DGGML_{backend}=OFF"]


class FakeVenv(Recorder):
    """Runs git for real; stands in for uv and for the venv's python.

    The venv is named by the test (``python``), and so is the torch it holds. An editable install records the
    checkout it was made from under the package the checkout's directory is named for, which is what the venv's
    python answers when asked where a package comes from; ``replaces`` names the packages an install of one
    package replaces with a registry copy.
    """

    def __init__(self, python, torch=None, source=None, replaces=None, moves_torch=None, adds=None,
                 version="3.12", held=None):
        super().__init__()
        self.python, self.torch, self.moves_torch = python, torch or {}, moves_torch or {}
        self.adds = adds or {}
        self.version = version
        self.held = held or {}
        self.sources = {} if source is None else {Path(source).name: source}
        self.replaces = replaces or {}
        self.envs = []

    def __call__(self, argv, **kw):
        if argv[0] == "uv":
            self.calls.append(list(argv))
            self.envs.append(kw.get("env"))
            if "-e" in argv:
                checkout = argv[argv.index("-e") + 1]
                self.sources[Path(checkout).name] = checkout
                if "--no-build-isolation" in argv:  # vLLM's build leaves its extension in the checkout
                    self.torch.update(self.adds)
                    (Path(checkout) / "vllm").mkdir(exist_ok=True)
                    (Path(checkout) / "vllm" / "_C.abi3.so").write_text("")
                for gone in self.replaces.get(Path(checkout).name, ()):
                    self.sources.pop(gone, None)
                self.torch.update(self.moves_torch.get(Path(checkout).name, {}))
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[0] == self.python:
            if "version_info" in argv[2]:
                return subprocess.CompletedProcess(argv, 0, f"{self.version}\n", "")
            if "print(m.version(sys.argv[1]))" in argv[2]:
                held = self.held.get(argv[3])
                return subprocess.CompletedProcess(argv, 0 if held else 3, f"{held}\n" if held else "", "")
            if "direct_url.json" in argv[2]:
                source = self.sources.get(argv[3])
                if source is None:
                    return subprocess.CompletedProcess(argv, 3, "", "")
                url = {"url": Path(source).resolve().as_uri(), "dir_info": {"editable": True}}
                return subprocess.CompletedProcess(argv, 0, json.dumps(url) + "\n", "")
            return subprocess.CompletedProcess(argv, 0, json.dumps(self.torch) + "\n", "")
        return super().__call__(argv, **kw)


def package_source(tmp_path, files=None, name="pkg-src"):
    src = tmp_path / name
    src.mkdir()
    git(src, "init", "-q", "-b", "main")
    git(src, "config", "user.email", "t@example.invalid")
    git(src, "config", "user.name", "t")
    for rel, text in (files or {"pyproject.toml": "[project]\nname = 'pkg'\n"}).items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(text)
    git(src, "add", ".")
    git(src, "commit", "-q", "-m", "one")
    return src, git(src, "rev-parse", "HEAD")


def test_a_python_build_installs_the_checkout_into_the_venv_ablator_runs_in(tmp_path):
    src, commit = package_source(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"pkg": {"git": str(src), "commit": commit, "build": "python", "package": "pkg"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    rec = FakeVenv(py)
    assert vendor.setup(vdir, run=rec, archs=None, echo=lambda s: None, python=py) == {"pkg": "built"}
    assert ["uv", "pip", "install", "--python", py, "--reinstall-package", "pkg", "-e", str(vdir / "pkg")] in rec.calls
    assert vendor.check(vdir, "pkg", run=FakeVenv(py, source=str(vdir / "pkg")), python=py) is None
    assert vendor.setup(vdir, run=FakeVenv(py, source=str(vdir / "pkg")), archs=None, echo=lambda s: None,
                        python=py) == {"pkg": "up to date"}

    # the venv now imports the package from elsewhere (a later `pip install pkg` replaced the checkout's)
    assert "installed from" in vendor.check(vdir, "pkg", run=FakeVenv(py, source=str(tmp_path)), python=py)
    assert "installed from" in vendor.check(vdir, "pkg", run=FakeVenv(py, source=None), python=py)
    rec = FakeVenv(py, source=str(tmp_path))
    assert vendor.setup(vdir, run=rec, archs=None, echo=lambda s: None, python=py) == {"pkg": "built"}
    assert any("-e" in c for c in rec.calls)

    # another venv was never given the package
    other = str(tmp_path / "other" / "bin" / "python")
    assert "ablator runs in" in vendor.check(vdir, "pkg", run=FakeVenv(other, source=str(vdir / "pkg")),
                                             python=other)


TORCH_HERE = {"torch": "2.15.0+cu132", "torchvision": "0.30.0+cu132", "torchaudio": None}


def vendored_vllm(tmp_path, torch=TORCH_HERE, jobs=None):
    src, commit = package_source(tmp_path, {"requirements/build/cuda.txt": "torch==2.14.0\n",
                                            "pyproject.toml": "[project]\nname = 'vllm'\n"})
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"vllm": {"git": str(src), "commit": commit, "build": "vllm", "package": "vllm"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    rec = FakeVenv(py, torch=dict(torch))
    outcome = vendor.setup(vdir, run=rec, archs="86", echo=lambda s: None, python=py, jobs=jobs)
    return vdir, py, rec, outcome


def test_vllm_is_compiled_against_the_venvs_torch_with_few_jobs(tmp_path):
    vdir, py, rec, outcome = vendored_vllm(tmp_path)
    assert outcome == {"vllm": "built"}
    overrides = vdir / ".vllm-overrides.txt"
    held = overrides.read_text().splitlines()
    # the venv's torch is kept, and a companion it does not hold is named without vLLM's pin, to be resolved against it
    assert held == ["torch==2.15.0+cu132", "torchvision==0.30.0+cu132", "torchaudio"]
    uv = [c for c in rec.calls if c[0] == "uv"]
    # a companion the venv lacks is installed first, under a constraint that keeps its own torch requirement
    constraints = vdir / ".vllm-constraints.txt"
    assert constraints.read_text() == "torch==2.15.0+cu132\n"
    assert uv[0] == ["uv", "pip", "install", "--python", py, "torchaudio", "--constraint", str(constraints)]
    assert uv[1] == ["uv", "pip", "install", "--python", py, "-r", str(vdir / "vllm" / "requirements/build/cuda.txt"),
                     "--override", str(overrides)]
    assert uv[2] == ["uv", "pip", "install", "--python", py, "--no-build-isolation", "--reinstall-package", "vllm",
                     "-e", str(vdir / "vllm"), "--override", str(overrides)]
    env = rec.envs[2]
    assert env["MAX_JOBS"] == str(vendor.VLLM_JOBS) and env["NVCC_THREADS"] == "1"
    assert env["TORCH_CUDA_ARCH_LIST"] == "8.6"
    # the compiler cache is the one a later build reads, kept under the vendor dir
    assert env["CCACHE_DIR"] == str((vdir / ".cache" / "ccache").absolute())
    # the checkout and the temporary build directory are both under the base dir ccache rewrites paths against
    assert env["CCACHE_BASEDIR"] == str(vdir.absolute())
    assert env["TMPDIR"] == str((vdir / ".cache" / "tmp").absolute()) and (vdir / ".cache" / "tmp").is_dir()
    assert any(c[:3] == ["git", "-C", str(vdir / "vllm")] and "--tags" in c for c in rec.calls)
    stamp = vendor.read_stamp(vdir / "vllm")
    assert stamp["torch"] == TORCH_HERE and stamp["python"] == py and stamp["gpu_archs"] == "86"
    assert vendor.check(vdir, "vllm", run=FakeVenv(py, dict(TORCH_HERE), str(vdir / "vllm")), python=py) is None


def test_a_vllm_build_names_the_jobs_it_was_given(tmp_path):
    _, _, rec, _ = vendored_vllm(tmp_path, jobs=2)
    assert rec.envs[-1]["MAX_JOBS"] == "2"


def test_a_vllm_build_for_another_torch_or_other_cards_is_not_the_one_a_run_imports(tmp_path):
    vdir, py, _, _ = vendored_vllm(tmp_path)
    moved = {**TORCH_HERE, "torch": "2.16.0"}
    assert "compiled against" in vendor.check(vdir, "vllm", run=FakeVenv(py, moved, str(vdir / "vllm")), python=py)
    assert "built for" in vendor.check(vdir, "vllm", run=FakeVenv(py, dict(TORCH_HERE), str(vdir / "vllm")),
                                       python=py, archs="89")
    rec = FakeVenv(py, moved, str(vdir / "vllm"))
    assert vendor.setup(vdir, run=rec, archs="86", echo=lambda s: None, python=py) == {"vllm": "built"}
    assert "torch==2.16.0" in (vdir / ".vllm-overrides.txt").read_text()
    assert vendor.setup(vdir, run=FakeVenv(py, moved, str(vdir / "vllm")), archs="86", echo=lambda s: None,
                        python=py) == {"vllm": "up to date"}


def test_vllm_is_not_built_into_a_venv_without_torch(tmp_path):
    with pytest.raises(RuntimeError, match="holds no torch"):
        vendored_vllm(tmp_path, torch={"torch": None, "torchvision": None, "torchaudio": None})


def test_a_checkout_under_a_path_that_needs_escaping_is_read_as_installed(tmp_path):
    root = tmp_path / "with space ü"
    root.mkdir()
    src, commit = package_source(root)
    vdir = root / "vendor"
    write_manifest(vdir, {"pkg": {"git": str(src), "commit": commit, "build": "python", "package": "pkg"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    assert vendor.setup(vdir, run=FakeVenv(py), archs=None, echo=lambda s: None, python=py) == {"pkg": "built"}
    assert vendor.check(vdir, "pkg", run=FakeVenv(py, source=str(vdir / "pkg")), python=py) is None


def test_a_package_the_checkout_does_not_provide_is_not_stamped(tmp_path):
    src, commit = package_source(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"pkg": {"git": str(src), "commit": commit, "build": "python", "package": "other"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    with pytest.raises(RuntimeError, match="names the distribution the checkout provides"):
        vendor.setup(vdir, run=FakeVenv(py), archs=None, echo=lambda s: None, python=py)
    assert vendor.read_stamp(vdir / "pkg") is None


def test_an_install_that_replaces_an_earlier_vendored_package_is_not_reported_as_built(tmp_path):
    a_src, a_commit = package_source(tmp_path, name="a-src")
    b_src, b_commit = package_source(tmp_path, name="b-src")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"a": {"git": str(a_src), "commit": a_commit, "build": "python", "package": "a"},
                          "b": {"git": str(b_src), "commit": b_commit, "build": "python", "package": "b"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    with pytest.raises(RuntimeError, match="later install changed what earlier engines installed"):
        vendor.setup(vdir, run=FakeVenv(py, replaces={"b": ["a"]}), archs=None, echo=lambda s: None, python=py)
    assert vendor.read_stamp(vdir / "a") is None and vendor.read_stamp(vdir / "b") is not None
    assert vendor.setup(vdir, run=FakeVenv(py), archs=None, echo=lambda s: None, python=py) == {
        "a": "built", "b": "built"}


def test_a_checkout_path_with_a_literal_percent_escape_is_read_as_installed(tmp_path):
    root = tmp_path / "a%20b"
    root.mkdir()
    src, commit = package_source(root)
    vdir = root / "vendor"
    write_manifest(vdir, {"pkg": {"git": str(src), "commit": commit, "build": "python", "package": "pkg"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    assert vendor.setup(vdir, run=FakeVenv(py), archs=None, echo=lambda s: None, python=py) == {"pkg": "built"}


def test_a_vllm_build_whose_extension_is_gone_is_built_again(tmp_path):
    vdir, py, _, _ = vendored_vllm(tmp_path)
    (vdir / "vllm" / "vllm" / "_C.abi3.so").unlink()
    assert "_C*.so" in vendor.check(vdir, "vllm", run=FakeVenv(py, dict(TORCH_HERE), str(vdir / "vllm")),
                                        python=py)
    rec = FakeVenv(py, dict(TORCH_HERE), str(vdir / "vllm"))
    assert vendor.setup(vdir, run=rec, archs="86", echo=lambda s: None, python=py) == {"vllm": "built"}
    assert (vdir / "vllm" / "vllm" / "_C.abi3.so").exists()


@pytest.mark.parametrize("archs", ["gfx1100", None])
def test_vllm_is_not_built_where_there_is_no_cuda_card(tmp_path, archs):
    v_src, v_commit = package_source(tmp_path, name="v-src")
    p_src, p_commit = package_source(tmp_path, name="p-src")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"pkg": {"git": str(p_src), "commit": p_commit, "build": "python", "package": "pkg"},
                          "vllm": {"git": str(v_src), "commit": v_commit, "build": "vllm", "package": "vllm"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    # named: the call stops before anything in the venv is changed
    rec = FakeVenv(py, dict(TORCH_HERE))
    with pytest.raises(RuntimeError, match="compiles for CUDA cards"):
        vendor.setup(vdir, ["vllm"], run=rec, archs=archs, echo=lambda s: None, python=py)
    assert not any(c[0] == "uv" for c in rec.calls)
    # every engine asked for: the others are built and vLLM is named as left out
    said = []
    rec = FakeVenv(py, dict(TORCH_HERE))
    assert vendor.setup(vdir, run=rec, archs=archs, echo=said.append, python=py) == {
        "pkg": "built", "vllm": "skipped"}
    assert any("vllm: skipped" in line for line in said)
    assert not any(str(vdir / "vllm") in c for c in rec.calls if c[0] == "uv")


def test_an_install_after_vllm_that_moves_torch_takes_vllms_stamp_away(tmp_path):
    v_src, v_commit = package_source(tmp_path, {"requirements/build/cuda.txt": "torch==2.14.0\n"}, name="v-src")
    p_src, p_commit = package_source(tmp_path, name="p-src")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"vllm": {"git": str(v_src), "commit": v_commit, "build": "vllm", "package": "vllm"},
                          "pkg": {"git": str(p_src), "commit": p_commit, "build": "python", "package": "pkg"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    rec = FakeVenv(py, dict(TORCH_HERE), moves_torch={"pkg": {"torch": "2.16.0"}})
    with pytest.raises(RuntimeError, match="compiled against"):
        vendor.setup(vdir, run=rec, archs="86", echo=lambda s: None, python=py)
    assert vendor.read_stamp(vdir / "vllm") is None and vendor.read_stamp(vdir / "pkg") is not None


def test_a_selective_install_reads_the_package_builds_it_did_not_name(tmp_path):
    a_src, a_commit = package_source(tmp_path, name="a-src")
    b_src, b_commit = package_source(tmp_path, name="b-src")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"a": {"git": str(a_src), "commit": a_commit, "build": "python", "package": "a"},
                          "b": {"git": str(b_src), "commit": b_commit, "build": "python", "package": "b"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    rec = FakeVenv(py)
    assert vendor.setup(vdir, ["a"], run=rec, archs=None, echo=lambda s: None, python=py) == {"a": "built"}
    rec.replaces = {"b": ["a"]}
    with pytest.raises(RuntimeError, match="later install changed"):
        vendor.setup(vdir, ["b"], run=rec, archs=None, echo=lambda s: None, python=py)
    assert vendor.read_stamp(vdir / "a") is None and vendor.read_stamp(vdir / "b") is not None


def test_a_selective_python_install_keeps_a_vllm_build_it_did_not_touch(tmp_path, monkeypatch):
    v_src, v_commit = package_source(tmp_path, {"requirements/build/cuda.txt": "torch==2.14.0\n"}, name="v-src")
    p_src, p_commit = package_source(tmp_path, name="p-src")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"vllm": {"git": str(v_src), "commit": v_commit, "build": "vllm", "package": "vllm"},
                          "pkg": {"git": str(p_src), "commit": p_commit, "build": "python", "package": "pkg"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    rec = FakeVenv(py, dict(TORCH_HERE))
    assert vendor.setup(vdir, ["vllm"], run=rec, archs="86", echo=lambda s: None, python=py) == {"vllm": "built"}
    # the cards are not named by this call; the check reads them (CUDA 8.6, from the autouse stand-in)
    assert vendor.setup(vdir, ["pkg"], run=rec, echo=lambda s: None, python=py) == {"pkg": "built"}
    assert vendor.read_stamp(vdir / "vllm") is not None


def test_a_selective_install_leaves_a_stamp_it_did_not_change(tmp_path, monkeypatch):
    v_src, v_commit = package_source(tmp_path, {"requirements/build/cuda.txt": "torch==2.14.0\n"}, name="v-src")
    p_src, p_commit = package_source(tmp_path, name="p-src")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"vllm": {"git": str(v_src), "commit": v_commit, "build": "vllm", "package": "vllm"},
                          "pkg": {"git": str(p_src), "commit": p_commit, "build": "python", "package": "pkg"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    rec = FakeVenv(py, dict(TORCH_HERE))
    vendor.setup(vdir, ["vllm"], run=rec, archs="86", echo=lambda s: None, python=py)
    # the card here is another one now: that is the check's to judge, not a change the package install made
    monkeypatch.setattr(vendor, "gpu_archs", lambda run=None: "89")
    assert vendor.setup(vdir, ["pkg"], run=rec, echo=lambda s: None, python=py) == {"pkg": "built"}
    assert vendor.read_stamp(vdir / "vllm") is not None
    assert "built for" in vendor.check(vdir, "vllm", run=rec, python=py)


def test_the_companions_vllm_brings_in_are_what_its_stamp_names(tmp_path):
    src, commit = package_source(tmp_path, {"requirements/build/cuda.txt": "torch==2.14.0\n"})
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"vllm": {"git": str(src), "commit": commit, "build": "vllm", "package": "vllm"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    rec = FakeVenv(py, dict(TORCH_HERE), adds={"torchaudio": "2.11.1"})
    assert vendor.setup(vdir, run=rec, archs="86", echo=lambda s: None, python=py) == {"vllm": "built"}
    assert vendor.read_stamp(vdir / "vllm")["torch"]["torchaudio"] == "2.11.1"
    assert vendor.check(vdir, "vllm", run=rec, python=py) is None

    moved = FakeVenv(py, dict(TORCH_HERE), source=str(vdir / "vllm"), adds={"torch": "2.16.0"})
    with pytest.raises(RuntimeError, match="moved torch"):
        vendor.setup(vdir, run=moved, archs="86", echo=lambda s: None, python=py, force=True)


def test_a_checkout_that_needs_a_newer_python_leaves_the_venvs_copy(tmp_path):
    new_src, new_commit = package_source(tmp_path, name="new-src")
    any_src, any_commit = package_source(tmp_path, name="any-src")
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"new": {"git": str(new_src), "commit": new_commit, "build": "python", "package": "new",
                                  "python": ">=3.11"},
                          "any": {"git": str(any_src), "commit": any_commit, "build": "python", "package": "any"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    said = []
    rec = FakeVenv(py, version="3.10", held={"new": "4.57.0"})
    assert vendor.setup(vdir, ["new", "any"], run=rec, archs=None, echo=said.append, python=py) == {
        "new": "skipped", "any": "built"}
    assert any("requires Python >=3.11" in line and "new 4.57.0 the venv holds stays" in line for line in said)
    assert not any(str(vdir / "new") in c for c in rec.calls if c[0] == "uv")
    assert vendor.read_stamp(vdir / "new") is None
    assert vendor.setup(vdir, ["new"], run=FakeVenv(py, version="3.11"), archs=None, echo=lambda s: None,
                        python=py) == {"new": "built"}


def test_a_checkout_that_refuses_a_newer_python_leaves_the_venvs_copy(tmp_path):
    src, commit = package_source(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"pkg": {"git": str(src), "commit": commit, "build": "python", "package": "pkg",
                                  "python": ">=3.11,<3.15"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    said = []
    # every engine asked for: one the venv cannot take is left out, held or not
    assert vendor.setup(vdir, run=FakeVenv(py, version="3.15"), archs=None, echo=said.append, python=py) == {
        "pkg": "skipped"}
    # named, with no copy in the venv to keep: success would leave it missing
    with pytest.raises(RuntimeError, match="the venv holds no pkg to keep"):
        vendor.setup(vdir, ["pkg"], run=FakeVenv(py, version="3.15"), archs=None, echo=lambda s: None, python=py)
    assert any("requires Python >=3.11,<3.15" in line for line in said)
    assert vendor.setup(vdir, run=FakeVenv(py, version="3.14"), archs=None, echo=lambda s: None,
                        python=py) == {"pkg": "built"}


def test_vllm_installed_by_an_earlier_pip_manifest_is_replaced_by_the_checkout(tmp_path):
    src, commit = package_source(tmp_path, {"requirements/build/cuda.txt": "torch==2.14.0\n"})
    vdir = tmp_path / "vendor"
    old = vdir / "vllm"
    (old / ".venv" / "bin").mkdir(parents=True)
    (old / ".venv" / "bin" / "python").write_text("")
    (old / vendor.STAMP_NAME).write_text(json.dumps({"name": "vllm", "pin": {"pip": "vllm==0.35.0"}}))
    write_manifest(vdir, {"vllm": {"git": str(src), "commit": commit, "build": "vllm", "package": "vllm"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    said = []
    assert vendor.setup(vdir, run=FakeVenv(py, dict(TORCH_HERE)), archs="86", echo=said.append, python=py) == {
        "vllm": "built"}
    assert any("vllm==0.35.0 install an earlier manifest made" in line for line in said)
    assert (old / ".git").exists() and not (old / ".venv").exists()


def test_a_directory_ablator_did_not_make_is_not_removed(tmp_path):
    src, commit = package_source(tmp_path)
    vdir = tmp_path / "vendor"
    (vdir / "pkg").mkdir(parents=True)
    (vdir / "pkg" / "notes.txt").write_text("mine")
    write_manifest(vdir, {"pkg": {"git": str(src), "commit": commit, "build": "python", "package": "pkg"}})
    py = str(tmp_path / "venv" / "bin" / "python")
    with pytest.raises(RuntimeError, match="no stamp shows ablator made it"):
        vendor.setup(vdir, run=FakeVenv(py), archs=None, echo=lambda s: None, python=py)
    assert (vdir / "pkg" / "notes.txt").read_text() == "mine"


@pytest.mark.parametrize("written_with", [3, 4])
def test_a_change_to_the_package_steps_keeps_the_stamps_of_other_builds(tmp_path, written_with):
    # a llama.cpp build stamped before the package steps came in, under either number one version covered
    dest = vendored_llama_cpp(tmp_path)
    stamp = vendor.read_stamp(dest)
    engine = vendor.read_manifest(tmp_path / "vendor" / "manifest.yaml")["llama.cpp"]
    stamp["key"] = vendor.build_key(engine, "86", steps=written_with)
    (dest / vendor.STAMP_NAME).write_text(json.dumps(stamp))
    assert vendor.check(tmp_path / "vendor", "llama.cpp", archs="86") is None
    assert vendor.setup(tmp_path / "vendor", run=FakeBuild(dest), archs="86",
                        echo=lambda s: None) == {"llama.cpp": "up to date"}
    stamp["key"] = vendor.build_key(engine, "86", steps=2)
    (dest / vendor.STAMP_NAME).write_text(json.dumps(stamp))
    assert "another pin" in vendor.check(tmp_path / "vendor", "llama.cpp", archs="86")


def test_a_venv_holding_every_companion_installs_none_first(tmp_path):
    held = {"torch": "2.15.0", "torchvision": "0.29.2", "torchaudio": "2.11.1"}
    _, _, rec, _ = vendored_vllm(tmp_path, torch=held)
    uv = [c for c in rec.calls if c[0] == "uv"]
    assert len(uv) == 2 and "--constraint" not in uv[0]


def test_an_untracked_file_is_a_change_and_the_stamp_is_not(tmp_path):
    """Issue #864: a file git does not ignore is read as a change whether it is tracked or not, as the environment's
    record reads a checkout; the stamp ablator writes is left out, and the message names the file."""
    from types import SimpleNamespace

    src, first, _ = source_repo(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": str(src), "commit": first}})
    vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None)
    dest = vdir / "eng"
    assert (dest / vendor.STAMP_NAME).exists()
    engine = SimpleNamespace(git=str(src))
    assert vendor._source_state(engine, dest, subprocess.run) == (first, [])
    (dest / "extra.cu").write_text("// not in the pin\n")
    assert vendor._source_state(engine, dest, subprocess.run) == (first, ["extra.cu"])
    with pytest.raises(RuntimeError, match="changed or added after the checkout \\(extra.cu\\)"):
        vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None, force=True)
    assert (dest / "extra.cu").exists()


def test_a_modified_tracked_file_is_named_on_the_first_status_line(tmp_path):
    """The status code of the first line begins with a space, which the git helper strips; the path is still read."""
    from types import SimpleNamespace

    src, first, _ = source_repo(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": str(src), "commit": first}})
    vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None)
    (vdir / "eng" / "a.txt").write_text("edited\n")
    assert vendor._source_state(SimpleNamespace(git=str(src)), vdir / "eng", subprocess.run) == (first, ["a.txt"])


def test_a_build_directory_is_left_out_only_for_the_engine_that_writes_one(tmp_path):
    """Review round 1: llama.cpp's setup writes build/, so its files are not a change there; another engine's setup
    writes none, so an untracked build/ module is read as a change to it."""
    from types import SimpleNamespace

    src, first, _ = source_repo(tmp_path)
    vdir = tmp_path / "vendor"
    write_manifest(vdir, {"eng": {"git": str(src), "commit": first}})
    vendor.setup(vdir, run=Recorder(), archs=None, echo=lambda s: None)
    (vdir / "eng" / "build").mkdir()
    (vdir / "eng" / "build" / "mod.py").write_text("")
    assert vendor._source_state(SimpleNamespace(git=str(src), build="llama_cpp"), vdir / "eng", subprocess.run) \
        == (first, [])
    assert vendor._source_state(SimpleNamespace(git=str(src), build="python"), vdir / "eng", subprocess.run) \
        == (first, ["build/mod.py"])


def test_the_export_finds_the_checkouts_from_the_root_whatever_the_working_directory(tmp_path, monkeypatch):
    """Issue #865: the root candidates are read from ablator's own checkout, not from the working directory, and a
    vendored checkout that is not built yet is named with its reason instead of passing over to ./llama.cpp."""
    from ablator import export as export_mod

    assert export_mod.REPO_ROOT == Path(export_mod.__file__).resolve().parents[2]
    assert (export_mod.REPO_ROOT / "pyproject.toml").is_file()
    assert export_mod.vendored_llama_cpp() == export_mod.REPO_ROOT / "vendor" / "llama.cpp"
    root = tmp_path / "root"
    root_at(monkeypatch, root)
    (root / "llama.cpp").mkdir(parents=True)
    (root / "llama.cpp" / "convert_hf_to_gguf.py").write_text("# stub")
    elsewhere = tmp_path / "run-dir"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert export_mod.resolve_llama_cpp(None) == root / "llama.cpp"
    (root / "vendor" / "llama.cpp").mkdir(parents=True)
    (root / "vendor" / "llama.cpp" / "convert_hf_to_gguf.py").write_text("# stub")
    (root / "vendor" / "manifest.yaml").write_text(json.dumps({"engines": {"llama.cpp": {
        "git": "https://example.invalid/llama.cpp", "commit": "c" * 40, "build": "llama_cpp"}}}))
    with pytest.raises(RuntimeError, match="not the pinned build") as err:
        export_mod.resolve_llama_cpp(None)
    # the command is read as the shell reads it, so a temporary directory that needs quoting is still matched
    assert shlex.split(str(err.value).split("`")[-2]) == ["ablator", "vendor", "--vendor-dir", str(root / "vendor"),
                                                         "--only", "llama.cpp"]
    # a vendored checkout without its converter is not passed over either (review round 1)
    (root / "vendor" / "llama.cpp" / "convert_hf_to_gguf.py").unlink()
    with pytest.raises(RuntimeError, match="not the pinned build"):
        export_mod.resolve_llama_cpp(None)


def test_an_install_that_is_not_a_checkout_reads_the_working_directory_at_the_call(tmp_path, monkeypatch):
    """Review round 1: without a checkout root, the working directory is read when the call is made, not at import."""
    from ablator import export as export_mod

    monkeypatch.setattr(export_mod, "REPO_ROOT", None)
    monkeypatch.delenv("ABULATOR_LLAMA_CPP", raising=False)
    first, second = tmp_path / "first", tmp_path / "second"
    for d in (first, second):
        (d / "llama.cpp").mkdir(parents=True)
        (d / "llama.cpp" / "convert_hf_to_gguf.py").write_text("# stub")
    monkeypatch.chdir(first)
    assert export_mod.resolve_llama_cpp(None).resolve() == (first / "llama.cpp").resolve()
    monkeypatch.chdir(second)
    assert export_mod.resolve_llama_cpp(None).resolve() == (second / "llama.cpp").resolve()


def test_the_record_names_the_llama_cpp_checkout_it_converted_through(tmp_path, monkeypatch):
    """Issue #865: the recheck record keeps the path, the commit and change, and whether it was the vendored one."""
    from ablator import export as export_mod

    root_at(monkeypatch, tmp_path)
    dest = vendored_llama_cpp(tmp_path)
    used = export_mod.llama_cpp_used(dest)
    assert used["path"] == str(dest.resolve()) and used["vendored"] is True
    assert used["checkout"].startswith(f"git {git(dest, 'rev-parse', 'HEAD')}")
    other = tmp_path / "other"
    other.mkdir()
    assert export_mod.llama_cpp_used(other) == {"path": str(other.resolve()),
                                                "checkout": "a local directory, not a git checkout",
                                                "vendored": False}
    record = export_mod.recheck_record(None, tmp_path / "out", ["p"], ["p"], other, ["Q8_0"],
                                       reference={"arm": "a", "refusal_rate": 0.0, "n": 1}, m_tests=1)
    assert record["llama_cpp"]["path"] == str(other.resolve())


def test_the_vendor_command_shown_quotes_a_root_with_a_space(tmp_path, monkeypatch):
    """Review round 2: the command the error shows is one the shell reads as written."""
    from ablator import export as export_mod

    root = tmp_path / "a root"
    root_at(monkeypatch, root)
    (root / "vendor" / "llama.cpp").mkdir(parents=True)
    with pytest.raises(RuntimeError) as err:
        export_mod.resolve_llama_cpp(None)
    command = str(err.value).split("`")[-2]
    assert shlex.split(command) == ["ablator", "vendor", "--vendor-dir", str(root / "vendor"), "--only", "llama.cpp"]
