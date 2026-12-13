"""plugin/strata: the BF16 build of Strata's qwen35moe engine over vendor/strata's pin (issue #778)."""
import json
import subprocess

import pytest
from ablator_plugin.strata import build as build_mod
from ablator_plugin.strata import cli as cli_mod

COMMIT = "7db50583baa0cb355bcb156cd51651260c771546"


@pytest.fixture
def pinned(monkeypatch):
    monkeypatch.setattr(build_mod, "pinned_commit", lambda vendor_dir: COMMIT)


def patch_dir(tmp_path, text="diff --git a/x b/x\n"):
    d = tmp_path / "patches"
    d.mkdir(exist_ok=True)
    (d / "0001.patch").write_text(text)
    return d


def fake_run(out, seen):
    """Records each command; the build step leaves the targets where cmake would."""
    def run(cmd, **kw):
        seen.append(cmd)
        if cmd[:2] == ["cmake", "--build"]:
            for t in build_mod.TARGETS:
                (out / "build").mkdir(parents=True, exist_ok=True)
                (out / "build" / t).write_text("bin")
        return subprocess.CompletedProcess(cmd, 0)
    return run


def test_the_pin_is_cloned_patched_and_built_for_the_cards_named_and_a_second_call_reads_the_stamp(tmp_path, pinned):
    out, seen, pd = tmp_path / "out", [], patch_dir(tmp_path)
    made = build_mod.build(tmp_path / "vendor", out, archs="86", jobs=4, patch_dir=pd, run=fake_run(out, seen),
                           echo=lambda s: None)
    names = [c[:3] for c in seen]
    assert names[0][:2] == ["git", "clone"] and "--shared" in seen[0]
    assert seen[1][-1] == COMMIT
    assert seen[2][3] == "apply" and seen[2][-1] == str((pd / "0001.patch").resolve())
    configure = next(c for c in seen if c[:2] == ["cmake", "-S"])
    assert "-DSTRATA_ENABLE_CUDA=ON" in configure and "-DCMAKE_CUDA_ARCHITECTURES=86" in configure
    assert made.describe() == {"engine": "strata", "commit": COMMIT, "patches": build_mod.patches_digest([pd / "0001.patch"]),
                               "gpu_archs": "86"}
    stamp = json.loads((out / build_mod.STAMP).read_text())
    assert stamp["commit"] == COMMIT and stamp["gpu_archs"] == "86"

    seen.clear()
    assert build_mod.build(tmp_path / "vendor", out, archs="86", patch_dir=pd, run=fake_run(out, seen),
                           echo=lambda s: None) == made
    assert seen == []


def test_other_patches_or_cards_start_again_from_a_fresh_clone(tmp_path, pinned):
    out, seen, pd = tmp_path / "out", [], patch_dir(tmp_path)
    build_mod.build(tmp_path / "vendor", out, archs="86", patch_dir=pd, run=fake_run(out, seen), echo=lambda s: None)
    (out / "src" / ".git").mkdir(parents=True)
    (out / "src" / "left-over").write_text("from the last build")
    for archs, text in (("89", "diff --git a/x b/x\n"), ("89", "diff --git a/y b/y\n")):
        patch_dir(tmp_path, text)
        seen.clear()
        build_mod.build(tmp_path / "vendor", out, archs=archs, patch_dir=pd, run=fake_run(out, seen),
                        echo=lambda s: None)
        assert seen and seen[0][:2] == ["git", "clone"]
        assert not (out / "src" / "left-over").exists()


def test_no_card_to_build_for_and_a_directory_of_other_files_are_refused(tmp_path, pinned):
    pd = patch_dir(tmp_path)
    with pytest.raises(RuntimeError, match="no CUDA card"):
        build_mod.build(tmp_path / "vendor", tmp_path / "out", patch_dir=pd, detect=lambda: None,
                        run=fake_run(tmp_path / "out", []), echo=lambda s: None)
    other = tmp_path / "mine"
    other.mkdir()
    (other / "notes.txt").write_text("keep me")
    # a checkout of the user's own where the build's clone would go is not read as an earlier build
    (other / "src" / ".git").mkdir(parents=True)
    (other / "src" / "work.c").write_text("keep me too")
    with pytest.raises(RuntimeError, match="did not make"):
        build_mod.build(tmp_path / "vendor", other, archs="86", patch_dir=pd, run=fake_run(other, []),
                        echo=lambda s: None)
    assert (other / "notes.txt").read_text() == "keep me"
    assert (other / "src" / "work.c").read_text() == "keep me too"


def test_a_failed_step_leaves_no_stamp(tmp_path, pinned):
    out, pd = tmp_path / "out", patch_dir(tmp_path)

    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1 if cmd[:3] == ["git", "-C", str(out / "src")] and "apply" in cmd else 0)

    with pytest.raises(RuntimeError, match="exited with 1"):
        build_mod.build(tmp_path / "vendor", out, archs="86", patch_dir=pd, run=run, echo=lambda s: None)
    assert build_mod.read_stamp(out) is None


def test_a_build_of_another_pin_or_other_patches_is_not_located(tmp_path, pinned):
    out, pd = tmp_path / "out", patch_dir(tmp_path)
    build_mod.build(tmp_path / "vendor", out, archs="86", patch_dir=pd, run=fake_run(out, []), echo=lambda s: None)
    # the cards are named by the test: the runner has none (issue #863)
    assert build_mod.locate(out, tmp_path / "vendor", patch_dir=pd, detect=lambda: "86").gpu_archs == "86"
    patch_dir(tmp_path, "diff --git a/z b/z\n")
    with pytest.raises(RuntimeError, match="other patches"):
        build_mod.locate(out, tmp_path / "vendor", patch_dir=pd, detect=lambda: "86")


def test_the_bench_runs_the_low_ram_placement_under_the_ram_cap(tmp_path, monkeypatch):
    made = build_mod.StrataBuild(root=tmp_path, commit=COMMIT, patches="sha256:x", gpu_archs="86")
    monkeypatch.setattr(cli_mod.build_mod, "locate", lambda out, vendor_dir, archs=None: made)
    monkeypatch.setattr(cli_mod.shutil, "which", lambda name: "/usr/bin/systemd-run")
    seen = []

    def run(cmd, **kw):
        seen.append((cmd, kw.get("env", {})))
        return subprocess.CompletedProcess(cmd, 0)

    # the engine reads a prompt before decoding, so a prompt-free bench is refused rather than run with one
    with pytest.raises(SystemExit):
        cli_mod.main(["bench", "--gguf", "m.gguf", "--pp", "0"], run=run)
    assert seen == []
    # a prompt and a decode that do not fit the context are refused before the engine runs
    assert cli_mod.main(["bench", "--gguf", "m.gguf", "--ctx", "512", "--pp", "512", "--tg", "1"], run=run) == 1
    assert cli_mod.main(["bench", "--gguf", "m.gguf", "--tg", "-1"], run=run) == 1
    assert seen == []
    assert cli_mod.main(["bench", "--gguf", "m.gguf", "--tg", "32", "--pp", "1", "--ram-gib", "40"], run=run) == 0
    cmd, env = seen[0]
    assert cmd[:2] == ["systemd-run", "--user"] and f"-pMemoryMax={40 * cli_mod.GIB}" in cmd
    assert "-pMemorySwapMax=0" in cmd
    assert cmd[cmd.index("--bench-tg") + 1] == "32" and cmd[cmd.index("--bench-pp") + 1] == "1"
    # the bench decodes without MTP drafts, so it names no draft count
    assert "--mtp" not in cmd
    assert env["STRATA_Q36_LOW_RAM"] == "1"

    seen.clear()
    assert cli_mod.main(["bench", "--gguf", "m.gguf", "--no-ram-cap"], run=run) == 0
    assert seen[0][0][0] == str(made.program())

    monkeypatch.setattr(cli_mod.shutil, "which", lambda name: None)
    assert cli_mod.main(["bench", "--gguf", "m.gguf"], run=run) == 1


def test_the_shipped_patch_names_the_files_it_changes():
    files = build_mod.patches()
    assert [f.name for f in files] == ["bf16-low-ram.patch"]
    text = files[0].read_text()
    for path in ("engine/include/strata/core/family_layout.hpp", "engine/src/qwen35/q36_engine.cu",
                 "engine/src/qwen35/q36_bf16_experts.cuh"):
        assert f"diff --git a/{path} b/{path}" in text


@pytest.mark.parametrize("cpus, named, expected", [(64, None, 16), (4, None, 4), (None, None, 1), (64, 3, 3)])
def test_the_compile_jobs_are_capped_as_the_vendored_builds_cap_them(tmp_path, pinned, monkeypatch, cpus, named,
                                                                       expected):
    """Issue #859: with no --jobs the build runs the CPU count, at most 16, and says how many it ran."""
    import os

    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    out, seen, said = tmp_path / "out", [], []
    build_mod.build(tmp_path / "vendor", out, archs="86", jobs=named, patch_dir=patch_dir(tmp_path),
                    run=fake_run(out, seen), echo=said.append)
    step = next(c for c in seen if c[:2] == ["cmake", "--build"])
    assert step[3:5] == ["-j", str(expected)]
    assert any(f"with {expected} jobs" in line for line in said)


@pytest.mark.parametrize("jobs", ["0", "-2"])
def test_jobs_below_one_are_refused(jobs):
    with pytest.raises(SystemExit):
        cli_mod.build_parser().parse_args(["build", "--jobs", jobs])


def test_a_build_for_other_cards_is_not_located_unless_its_cards_are_named(tmp_path, pinned):
    """Issue #863: a build is read against the cards here, as the vendored builds are; --archs names the cards a build
    made for others was meant for, and a host that lists no card asks for them."""
    out, pd = tmp_path / "out", patch_dir(tmp_path)
    build_mod.build(tmp_path / "vendor", out, archs="80", patch_dir=pd, run=fake_run(out, []), echo=lambda s: None)
    with pytest.raises(RuntimeError, match="built for sm_80, and the cards here are sm_89"):
        build_mod.locate(out, tmp_path / "vendor", patch_dir=pd, detect=lambda: "89")
    with pytest.raises(RuntimeError, match="no CUDA card was found"):
        build_mod.locate(out, tmp_path / "vendor", patch_dir=pd, detect=lambda: None)
    assert build_mod.locate(out, tmp_path / "vendor", patch_dir=pd, archs="80", detect=lambda: "89").gpu_archs == "80"


def test_a_build_made_with_other_cmake_flags_is_not_located(tmp_path, pinned):
    out, pd = tmp_path / "out", patch_dir(tmp_path)
    build_mod.build(tmp_path / "vendor", out, archs="86", patch_dir=pd, run=fake_run(out, []), echo=lambda s: None)
    stamp = json.loads((out / build_mod.STAMP).read_text())
    (out / build_mod.STAMP).write_text(json.dumps(dict(stamp, cmake=["-DOLD=ON"])))
    with pytest.raises(RuntimeError, match="other CMake flags"):
        build_mod.locate(out, tmp_path / "vendor", patch_dir=pd, detect=lambda: "86")


def test_a_build_for_more_cards_than_these_is_located(tmp_path, pinned):
    """Review round 1: a build for 80;89 holds code for an 89 card; one for 86 does not hold code for 86;89."""
    out, pd = tmp_path / "out", patch_dir(tmp_path)
    build_mod.build(tmp_path / "vendor", out, archs="80;89", patch_dir=pd, run=fake_run(out, []), echo=lambda s: None)
    assert build_mod.locate(out, tmp_path / "vendor", patch_dir=pd, detect=lambda: "89").gpu_archs == "80;89"
    with pytest.raises(RuntimeError, match="the cards here are sm_86;89"):
        build_mod.locate(out, tmp_path / "vendor", patch_dir=pd, detect=lambda: "86;89")
