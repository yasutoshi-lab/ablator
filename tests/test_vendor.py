"""`ablator vendor`: the engines vendor/manifest.yaml pins are fetched, built and stamped (issue #778).

The git sources here are local repositories the test makes, and the card is named by the test (``archs``) or by a
stand-in nvidia-smi, so nothing reads the network or the host's cards.
"""
from __future__ import annotations

import json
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
    with pytest.raises(RuntimeError, match="changed after the checkout"):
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
    assert {"llama.cpp", "strata", "vllm"} <= set(engines)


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


def test_the_export_reads_the_vendored_llama_cpp_only_while_it_is_the_pinned_build(tmp_path, monkeypatch):
    from ablator import export as export_mod

    monkeypatch.delenv("ABULATOR_LLAMA_CPP", raising=False)
    monkeypatch.chdir(tmp_path)
    dest = vendored_llama_cpp(tmp_path)
    assert export_mod.resolve_llama_cpp(None) == Path("vendor") / "llama.cpp"

    (dest / "convert_hf_to_gguf.py").write_text("# edited\n")
    with pytest.raises(RuntimeError, match="ablator vendor --only llama.cpp"):
        export_mod.resolve_llama_cpp(None)
    git(dest, "checkout", "--", "convert_hf_to_gguf.py")
    assert export_mod.resolve_llama_cpp(None) == Path("vendor") / "llama.cpp"

    (dest / "build" / "bin" / "llama-quantize").unlink()
    with pytest.raises(RuntimeError, match="ablator vendor --only llama.cpp"):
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
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ABULATOR_LLAMA_CPP", raising=False)
    assert export_mod.resolve_llama_cpp(str(named)) == named
    with pytest.raises(RuntimeError, match="not found"):
        export_mod.resolve_llama_cpp(None)


def test_a_checkout_git_cannot_read_is_not_ready_and_the_next_candidate_is_tried(tmp_path, monkeypatch):
    from ablator import export as export_mod

    monkeypatch.delenv("ABULATOR_LLAMA_CPP", raising=False)
    monkeypatch.chdir(tmp_path)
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
    assert export_mod.resolve_llama_cpp(None) == Path("llama.cpp")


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
