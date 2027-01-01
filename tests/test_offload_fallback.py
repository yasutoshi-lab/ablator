"""Issue #1349: a phase that runs out of GPU memory exits with a code run.sh reads, and a GPU-only load that does not
fit fails instead of spilling to CPU or disk."""
from __future__ import annotations

import types

import pytest
import torch

from ablator import cli, cuda_oom


def test_cuda_oom_is_recognised():
    assert cuda_oom.is_cuda_oom(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert cuda_oom.is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 20 MiB"))
    assert cuda_oom.is_cuda_oom(cuda_oom.GpuOnlyLoadDoesNotFit("did not fit"))
    assert not cuda_oom.is_cuda_oom(RuntimeError("shape mismatch"))
    assert not cuda_oom.is_cuda_oom(MemoryError("host"))


def test_gpu_only_placement_check():
    fits = types.SimpleNamespace(hf_device_map={"model.embed": 0, "model.layers.0": 0, "lm_head": 1})
    cuda_oom.check_gpu_only_placement(fits)
    spilled = types.SimpleNamespace(hf_device_map={"model.embed": 0, "model.layers.7": "disk", "lm_head": "cpu"})
    with pytest.raises(cuda_oom.GpuOnlyLoadDoesNotFit, match="2 modules did not fit"):
        cuda_oom.check_gpu_only_placement(spilled)
    cuda_oom.check_gpu_only_placement(types.SimpleNamespace())  # no device map: a plain load on one device


def test_main_turns_a_cuda_oom_into_the_exit_code(monkeypatch, capsys):
    def boom(args):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB")

    monkeypatch.setattr(cli, "cmd_report", boom)
    assert cli.main(["report", "--from-run", "r"]) == cuda_oom.EXIT_CUDA_OOM
    assert "CUDA OUT OF MEMORY" in capsys.readouterr().err


def test_main_lets_other_errors_through(monkeypatch):
    def boom(args):
        raise ValueError("not memory")

    monkeypatch.setattr(cli, "cmd_report", boom)
    with pytest.raises(ValueError):
        cli.main(["report", "--from-run", "r"])


def test_timing_names_the_fallback(monkeypatch):
    from ablator.timing import StepTimer

    monkeypatch.setenv(cuda_oom.FALLBACK_ENV, "the whole model did not fit on the GPU")
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", '{"0": "28GiB"}')
    rec = StepTimer("edit").finish(gpu_model="x", gpu_count=1, offload_enabled=True)
    assert rec["offload_fallback"] == "the whole model did not fit on the GPU"
    assert rec["offload_fallback_max_memory"] == '{"0": "28GiB"}'
    monkeypatch.delenv(cuda_oom.FALLBACK_ENV)
    rec = StepTimer("edit").finish(gpu_model="x", gpu_count=1, offload_enabled=False)
    assert rec["offload_fallback"] is None and rec["offload_fallback_max_memory"] is None


def test_gpu_only_load_is_refused_when_the_weights_spill(monkeypatch, tiny_model_and_tokenizer):
    from ablator import provenance

    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    monkeypatch.delenv("ABULATOR_MAX_MEMORY", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv(cuda_oom.FALLBACK_ENV, raising=False)
    monkeypatch.setattr(cuda_oom, "gpu_only_max_memory", lambda: {0: 1})
    seen = {}

    class FakeModel:
        hf_device_map = {"model.embed_tokens": 0, "model.layers.0": "disk"}
        config = None

        def eval(self):
            return self

    def fake_from_pretrained(source, **kwargs):
        seen.update(kwargs)
        return FakeModel()

    monkeypatch.setattr(provenance.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(cuda_oom.GpuOnlyLoadDoesNotFit):
        provenance.load_model_and_tokenizer(tiny_model_and_tokenizer, device="auto")
    assert seen["max_memory"] == {0: 1, "cpu": 0}


# run.sh: the phases are a fake `uv` that logs the loading variables each call reads, and whose edit runs out of GPU
# memory while the whole model is asked on the GPU.
def _env(tmp_path, *, oom_always=False, extra=None):
    import os

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    oom = 'exit 75' if oom_always else '[ "$ABULATOR_EXPERT_OFFLOAD" = pinned ] || exit 75'
    fake = bin_dir / "uv"
    fake.write_text(
        '#!/bin/sh\ncase "$*" in\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        '  *"python find"*) command -v python3 ;;\n'
        '  *"python -c"*) exit 0 ;;\n'
        '  *"python -m ablator.cuda_oom"*) echo \'{"0": "28GiB", "cpu": "80GiB"}\' ;;\n'
        '  *"python - "*) cat > /dev/null; echo "refusal pass=True decided by x"; exit 0 ;;\n'
        '  *"ablator edit"*|*"ablator eval"*)\n'
        f'    echo "$*|gpu_only=${{ABULATOR_GPU_ONLY:-}}|offload=${{ABULATOR_EXPERT_OFFLOAD:-}}|pin=${{ABULATOR_PIN_OFFLOADED:-}}|mm=${{ABULATOR_MAX_MEMORY:-}}|why=${{ABULATOR_OFFLOAD_FALLBACK:-}}" >> {log}\n'
        '    case "$*" in *"ablator edit"*) ' + oom + ' ;; esac ;;\n'
        'esac\nexit 0\n', encoding="utf-8")
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if k not in ("ABULATOR_MAX_MEMORY", "ABULATOR_EXPERT_OFFLOAD", "ABULATOR_PIN_OFFLOADED", "ABULATOR_GPU_ONLY")}
    env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    env.update(extra or {})
    return env, log


def _calls(log):
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def test_run_sh_retries_a_phase_with_the_offload_on(tmp_path):
    from tests.test_run_sh import MODEL, records_dir, run_sh

    env, log = _env(tmp_path)
    proc = run_sh(MODEL, "--only", "edit,eval", "--run-dir", records_dir(tmp_path), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = _calls(log)
    edits = [c for c in calls if "ablator edit" in c]
    evals = [c for c in calls if "ablator eval" in c]
    assert len(edits) == 2
    assert "gpu_only=1|offload=|" in edits[0]
    assert "gpu_only=|offload=pinned|pin=1|mm={\"0\": \"28GiB\", \"cpu\": \"80GiB\"}" in edits[1]
    assert "why=edit ran out of GPU memory" in edits[1]
    # The phases after it keep the offload instead of running out of memory again.
    assert len(evals) == 1 and "offload=pinned" in evals[0]
    assert "offload fallback: on" in proc.stdout.split("== summary ==", 1)[1]


def test_run_sh_stops_when_the_retry_also_runs_out(tmp_path):
    from tests.test_run_sh import MODEL, records_dir, run_sh

    # Issue #1492: edit (default --batch-size 64) retries GPU-only 64 -> offload 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1,
    # then stops without looping at --batch-size 1.
    env, log = _env(tmp_path, oom_always=True)
    proc = run_sh(MODEL, "--only", "edit,eval", "--run-dir", records_dir(tmp_path), env=env)
    assert proc.returncode == 1
    edits = [c for c in _calls(log) if "ablator edit" in c]
    assert len(edits) == 8
    seen_bs = []
    for line in edits:
        argv_part = line.split("|", 1)[0].split()
        bs_hits = [argv_part[i + 1] for i, tok in enumerate(argv_part) if tok == "--batch-size"]
        assert len(bs_hits) == 1, f"expected single --batch-size in {argv_part}"
        seen_bs.append(int(bs_hits[0]))
    assert seen_bs == [64, 64, 32, 16, 8, 4, 2, 1]
    # Shrunk retries strip `batch-size` from `--runner-defaults`.
    for shrunk_line in edits[2:]:
        argv_part = shrunk_line.split("|", 1)[0].split()
        if "--runner-defaults" in argv_part:
            rd_val = argv_part[argv_part.index("--runner-defaults") + 1]
            assert "batch-size" not in rd_val.split(",")
    assert "edit: failed with code 75" in proc.stdout
    assert "batch-size fallback: edit 64->32->16->8->4->2->1 (final=1, retries=6, failed with code 75)" in proc.stdout
    assert "still ran out of GPU memory at --batch-size 1" in proc.stderr

    # Non-batch phases (e.g. export) keep the 2-attempt RAM-offload retry only (no batch-size halving).
    exp_dir = tmp_path / "exp_non_batch"
    exp_dir.mkdir()
    exp_bin = exp_dir / "bin"
    exp_bin.mkdir()
    exp_log = exp_dir / "calls.log"
    fake_uv = exp_bin / "uv"
    fake_uv.write_text(
        '#!/bin/sh\ncase "$*" in\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        '  *"python find"*) command -v python3 ;;\n'
        '  *"python -c"*) exit 0 ;;\n'
        '  *"python -m ablator.cuda_oom"*) echo \'{"0": "28GiB", "cpu": "80GiB"}\' ;;\n'
        f'  *"ablator export"*) echo "$*" >> {exp_log}; exit 75 ;;\n'
        'esac\nexit 0\n', encoding="utf-8",
    )
    fake_uv.chmod(0o755)
    exp_env = {**env, "PATH": f"{exp_bin}:{env['PATH']}"}
    proc_exp = run_sh(MODEL, "--only", "export", "--run-dir", records_dir(exp_dir), env=exp_env)
    assert proc_exp.returncode == 1
    assert len(_calls(exp_log)) == 2
    assert "batch-size fallback:" not in proc_exp.stdout





@pytest.mark.parametrize("how", [("--no-offload-fallback",), ("--max-memory", '{"0": "20GiB"}'),
                                  ("env:ABULATOR_EXPERT_OFFLOAD",), ("env:ABULATOR_MAX_MEMORY",)])
def test_run_sh_leaves_a_named_loading_alone(tmp_path, how):
    from tests.test_run_sh import MODEL, records_dir, run_sh

    extra, flags = {}, []
    if how[0] == "env:ABULATOR_EXPERT_OFFLOAD":
        extra["ABULATOR_EXPERT_OFFLOAD"] = "pinned"
    elif how[0] == "env:ABULATOR_MAX_MEMORY":
        extra["ABULATOR_MAX_MEMORY"] = '{"0": "20GiB"}'
    else:
        flags = list(how)
    env, log = _env(tmp_path, oom_always=True, extra=extra)
    proc = run_sh(MODEL, "--only", "edit", "--run-dir", records_dir(tmp_path), *flags, env=env)
    assert proc.returncode == 1
    edits = [c for c in _calls(log) if "ablator edit" in c]
    # One attempt, with no GPU-only request: the call named the loading itself.
    assert len(edits) == 1 and "gpu_only=|" in edits[0]
    assert "offload fallback: off" in proc.stdout


def test_fallback_budget(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (48 << 30, 48 << 30))
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 100 << 30)
    monkeypatch.delenv(cuda_oom.FALLBACK_GPU_FRACTION_ENV, raising=False)
    gib = 1 << 10
    assert cuda_oom.fallback_max_memory() == {"0": f"{int(48 * gib * 0.6)}MiB", "1": f"{int(48 * gib * 0.6)}MiB",
                                              "cpu": "81920MiB"}
    # A card another process holds part of: the free memory less the activations' room bounds it (codex round 7).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (30 << 30, 48 << 30))
    assert cuda_oom.fallback_max_memory()["0"] == f"{int((30 - 48 * 0.4) * gib)}MiB"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (10 << 30, 48 << 30))
    assert cuda_oom.fallback_max_memory()["0"] == "0MiB"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (48 << 30, 48 << 30))
    # Nothing left on the cgroup is a zero budget, kept; an unread host leaves the key out (codex round 6).
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 0)
    assert cuda_oom.fallback_max_memory()["cpu"] == "0MiB"
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: None)
    assert "cpu" not in cuda_oom.fallback_max_memory()
    monkeypatch.setenv(cuda_oom.FALLBACK_GPU_FRACTION_ENV, "0.5")
    assert cuda_oom.fallback_max_memory()["0"] == f"{24 * gib}MiB"
    monkeypatch.setenv(cuda_oom.FALLBACK_GPU_FRACTION_ENV, "1.5")
    with pytest.raises(ValueError):
        cuda_oom.fallback_max_memory()


def _cuda(monkeypatch, *, count=1, total=48 << 30, free=40 << 30):
    # The host is read as unknown unless a test names it, so the retry's CPU budget stays as the test wrote it.
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (free, total))


def test_the_retry_infers_a_map_on_the_named_card(monkeypatch):
    # A device named as it is ignores the budget, so the retry infers the map on that card and the CPU (PR #1352
    # codex and agy review round 1).
    _cuda(monkeypatch, count=2, free=48 << 30)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    monkeypatch.setenv(cuda_oom.FALLBACK_ENV, "edit ran out of GPU memory")
    cap = {0: 28 << 30, 1: 28 << 30, "cpu": 80 << 30}
    assert cuda_oom.plan_load("cuda:1", cap) == ("auto", {1: 28 << 30, "cpu": 80 << 30}, False)
    assert cuda_oom.plan_load("cuda", cap) == ("auto", {0: 28 << 30, "cpu": 80 << 30}, False)
    # An inferred map keeps the budget as it is.
    assert cuda_oom.plan_load("auto", cap) == ("auto", cap, False)


def test_without_the_retry_a_named_device_is_left_alone(monkeypatch):
    _cuda(monkeypatch)
    monkeypatch.delenv(cuda_oom.FALLBACK_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    cap = {0: 20 << 30, "cpu": 40 << 30}
    assert cuda_oom.plan_load("cuda:0", cap) == ("cuda:0", cap, False)
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    assert cuda_oom.plan_load("cuda:0", None) == ("cuda:0", None, True)
    device, budget, gpu_only = cuda_oom.plan_load("auto", None)
    assert device == "auto" and gpu_only and budget["cpu"] == 0 and 0 in budget


def test_a_load_refused_for_an_offload_folder_is_a_spill():
    def refuses():
        raise ValueError("The current `device_map` had weights offloaded to the disk. Please provide an "
                         "`offload_folder` for them.")

    with pytest.raises(cuda_oom.GpuOnlyLoadDoesNotFit):
        cuda_oom.load_checked(refuses, gpu_only=True)
    with pytest.raises(ValueError):
        cuda_oom.load_checked(refuses, gpu_only=False)

    def other():
        raise ValueError("bad dtype")

    with pytest.raises(ValueError, match="bad dtype"):
        cuda_oom.load_checked(other, gpu_only=True)


def test_a_saved_artifact_is_loaded_gpu_only_too(monkeypatch, tmp_path):
    # The edited copy eval reads from artifacts/ follows the same first attempt (PR #1352 agy review round 1).
    from ablator import provenance

    _cuda(monkeypatch)
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    monkeypatch.delenv(cuda_oom.FALLBACK_ENV, raising=False)
    monkeypatch.delenv("ABULATOR_MAX_MEMORY", raising=False)
    monkeypatch.setattr(provenance, "check_message", lambda p: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    seen = {}

    class Spilled:
        hf_device_map = {"model.layers.0": 0, "model.layers.1": "cpu"}

        def eval(self):
            return self

    def fake(source, **kwargs):
        seen.update(kwargs)
        return Spilled()

    monkeypatch.setattr(provenance.AutoModelForCausalLM, "from_pretrained", fake)
    with pytest.raises(cuda_oom.GpuOnlyLoadDoesNotFit):
        provenance.load_artifact_model(tmp_path, device="auto")
    assert seen["max_memory"]["cpu"] == 0


def test_a_catch_that_ends_the_phase_lets_a_cuda_oom_through(monkeypatch):
    # The judge load in eval catches RuntimeError and returns 1; an OOM passes it so main exits 75 (PR #1352 codex
    # review round 2), on the first attempt only (round 4).
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    cli._raise_if_cuda_oom(torch.cuda.OutOfMemoryError("CUDA out of memory"))
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    with pytest.raises(torch.cuda.OutOfMemoryError):
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB")
        except RuntimeError as exc:
            cli._raise_if_cuda_oom(exc)
    cli._raise_if_cuda_oom(RuntimeError("a judge that is not installed"))


def test_the_cap_record_names_the_retry_map(monkeypatch):
    # The retry loads a named card through an inferred map, and the record says so (PR #1352 agy review round 2).
    from ablator.provenance import cap_record

    _cuda(monkeypatch, count=2, free=48 << 30)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    cap = {0: 28 << 30, 1: 28 << 30, "cpu": 80 << 30}
    monkeypatch.setenv(cuda_oom.FALLBACK_ENV, "edit ran out of GPU memory")
    retry = cap_record("cuda:1", cap, loaded=True)
    monkeypatch.delenv(cuda_oom.FALLBACK_ENV)
    named = cap_record("cuda:1", cap, loaded=True)
    assert retry["device"] == "auto" and 0 not in retry["max_memory"]
    # Both GPU and CPU sides are named as the rules they were bounded by at the load (codex rounds 9 and 12, agy 12).
    assert "free memory at the load" in retry["max_memory"][1] and str(28 << 30) in retry["max_memory"][1]
    assert "host memory left at the load" in retry["max_memory"]["cpu"]
    assert str(80 << 30) in retry["max_memory"]["cpu"]
    assert retry["cap_enforced_by_the_device_map"] is True
    assert named["device"] == "cuda:1" and named["cap_enforced_by_the_device_map"] is False


def test_a_nested_cgroup_reads_its_parents_limit(tmp_path):
    # The run's own cgroup names no limit; its parent does (PR #1352 codex review round 3).
    root = tmp_path / "cg"
    for rel, cap, used in (("a", str(10 << 30), 4 << 30), ("a/b", "max", 3 << 30), ("a/b/c", "max", 3 << 30)):
        d = root / rel
        d.mkdir(parents=True)
        (d / "memory.max").write_text(cap + "\n")
        (d / "memory.current").write_text(f"{used}\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/a/b/c\n")
    assert cuda_oom._cgroup_bytes_left(str(root), str(proc)) == 6 << 30
    (root / "a" / "b" / "memory.max").write_text(str(5 << 30))
    assert cuda_oom._cgroup_bytes_left(str(root), str(proc)) == 2 << 30
    proc.write_text("0::/\n")
    assert cuda_oom._cgroup_bytes_left(str(root), str(proc)) is None
    # A container with its own namespace reads `0::/`, and its limit is on the root (round 4).
    (root / "memory.max").write_text(str(8 << 30))
    (root / "memory.current").write_text(str(1 << 30))
    assert cuda_oom._cgroup_bytes_left(str(root), str(proc)) == 7 << 30
    proc.write_text("0::/a/b/c\n")
    assert cuda_oom._cgroup_bytes_left(str(root), str(proc)) == 2 << 30


def test_a_failure_raised_from_an_oom_is_retried_and_a_later_one_is_not(monkeypatch):
    # A catch that wraps the OOM still reads as one; an OOM absorbed earlier and a later failure of another kind
    # are not tied together (PR #1352 codex review round 5).
    def wrapped(args):
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1 GiB")
        except RuntimeError as exc:
            raise RuntimeError("failed to load classifier judge 'x'") from exc

    monkeypatch.setattr(cli, "cmd_report", wrapped)
    assert cli.main(["report", "--from-run", "r"]) == cuda_oom.EXIT_CUDA_OOM

    def absorbed_then_other(args):
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        except RuntimeError:
            pass  # a batch halved
        raise ValueError("a later failure of another kind")

    monkeypatch.setattr(cli, "cmd_report", absorbed_then_other)
    with pytest.raises(ValueError):
        cli.main(["report", "--from-run", "r"])
    monkeypatch.setattr(cli, "cmd_report", lambda args: 1)
    assert cli.main(["report", "--from-run", "r"]) == 1


def test_a_batch_search_that_ran_out_everywhere_is_an_oom():
    from ablator import batch

    oom = {"used": None, "reason": "the search measured nothing",
           "trials": [{"batch_size": 1, "status": "failed", "cuda_out_of_memory": True}]}
    with pytest.raises(cuda_oom.BatchSearchOutOfMemory):
        batch.used_size(oom)
    assert cuda_oom.is_cuda_oom(cuda_oom.BatchSearchOutOfMemory("x"))
    other = {"used": None, "reason": "the search measured nothing",
             "trials": [{"batch_size": 1, "status": "failed", "cuda_out_of_memory": False}]}
    with pytest.raises(RuntimeError) as info:
        batch.used_size(other)
    assert not isinstance(info.value, cuda_oom.BatchSearchOutOfMemory)
    with pytest.raises(RuntimeError) as info:
        batch.used_size({"used": None, "trials": []})
    assert not isinstance(info.value, cuda_oom.BatchSearchOutOfMemory)


def test_a_wrapped_oom_in_a_batch_trial_is_read_as_one():
    # A trial that wraps the OOM is still an OOM, and the search's record says so (PR #1352 agy review round 6).
    from ablator import batch

    def run_trial(size):
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        except RuntimeError as exc:
            raise RuntimeError("trial failed") from exc

    record = batch.search(run_trial, kind="generation", limit=2, warmup=0, clear=lambda: {})
    assert record["trials"][0]["cuda_out_of_memory"] is True
    with pytest.raises(cuda_oom.BatchSearchOutOfMemory):
        batch.raise_if_out_of_memory(record)


def test_the_retry_cpu_budget_is_read_again_at_each_load(monkeypatch):
    # A phase that loads a base and an edited copy reads the host memory left at each load (codex round 8).
    _cuda(monkeypatch)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    monkeypatch.setenv(cuda_oom.FALLBACK_ENV, "edit ran out of GPU memory")
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 50 << 30)
    _device, cap, _ = cuda_oom.plan_load("auto", {0: 20 << 30, "cpu": 80 << 30})
    assert cap["cpu"] == int((50 << 30) * cuda_oom.FALLBACK_CPU_FRACTION)
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 500 << 30)
    _device, cap, _ = cuda_oom.plan_load("auto", {0: 20 << 30, "cpu": 80 << 30})
    assert cap["cpu"] == 80 << 30


def test_the_cap_record_names_the_gpu_only_budget(monkeypatch):
    from ablator.provenance import cap_record

    _cuda(monkeypatch)
    monkeypatch.delenv(cuda_oom.FALLBACK_ENV, raising=False)
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    row = cap_record("auto", None, loaded=True)
    assert row["max_memory"]["cpu"] == 0 and row["cap_enforced_by_the_device_map"] is True
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV)
    assert cap_record("auto", None, loaded=True)["max_memory"] is None


def test_the_cap_record_does_not_read_the_host_or_gpu_after_the_load(monkeypatch):
    # The host and GPU memory left after the load are smaller than at it; the record names the rules, not numbers
    # read now (PR #1352 codex and agy review rounds 9 and 12).
    from ablator.provenance import cap_record

    _cuda(monkeypatch, total=48 << 30, free=48 << 30)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.FALLBACK_GPU_FRACTION_ENV, raising=False)
    monkeypatch.setenv(cuda_oom.FALLBACK_ENV, "eval ran out of GPU memory")
    cap = {0: 28 << 30, "cpu": 80 << 30}
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 100 << 30)
    before = cap_record("auto", cap, loaded=True)["max_memory"]
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 11 << 30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (10 << 30, 48 << 30))
    after = cap_record("auto", cap, loaded=True)["max_memory"]
    assert before == after
    assert str(80 << 30) in after["cpu"] and "left at the load" in after["cpu"]
    assert str(28 << 30) in after[0] and "free memory at the load" in after[0]


def test_a_cgroup_v1_memory_limit_is_read(tmp_path):
    # A host or container on cgroup v1 names no `0::` entry; the memory controller's limit is read (codex round 10).
    root = tmp_path / "memory"
    for rel, cap, used in (("", str(1 << 63), 50 << 30), ("docker", str(16 << 30), 4 << 30),
                           ("docker/abc", str(1 << 63), 4 << 30)):
        d = root / rel if rel else root
        d.mkdir(parents=True, exist_ok=True)
        (d / "memory.limit_in_bytes").write_text(cap + "\n")
        (d / "memory.usage_in_bytes").write_text(f"{used}\n")
    proc = tmp_path / "cgroup"
    proc.write_text("12:cpu,cpuacct:/docker/abc\n11:memory:/docker/abc\n")
    assert cuda_oom._cgroup_v1_bytes_left(str(root), str(proc)) == 12 << 30
    proc.write_text("0::/user.slice\n")
    assert cuda_oom._cgroup_v1_bytes_left(str(root), str(proc)) is None


def test_the_retry_gpu_budget_keeps_the_activation_room_at_each_load(monkeypatch):
    # The second model on one card is bounded by what the first left, less the activations' room (codex round 11).
    _cuda(monkeypatch, total=48 << 30, free=48 << 30)
    monkeypatch.delenv(cuda_oom.GPU_ONLY_ENV, raising=False)
    monkeypatch.delenv(cuda_oom.FALLBACK_GPU_FRACTION_ENV, raising=False)
    monkeypatch.setenv(cuda_oom.FALLBACK_ENV, "edit ran out of GPU memory")
    _device, cap, _ = cuda_oom.plan_load("auto", {0: 28 << 30})
    assert cap[0] == 28 << 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (24 << 30, 48 << 30))
    _device, cap, _ = cuda_oom.plan_load("auto", {0: 28 << 30})
    assert cap[0] == int((24 << 30) - (48 << 30) * 0.4)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (10 << 30, 48 << 30))
    _device, cap, _ = cuda_oom.plan_load("auto", {0: 28 << 30})
    assert cap[0] == 0


def test_reclaimable_file_cache_is_not_read_as_used(tmp_path):
    # Both inactive and active file cache from the failed first attempt stay charged to the cgroup as cache,
    # while shmem (pinned expert offload) stays counted as used (agy round 11, issue #1353).
    root = tmp_path / "cg"
    d = root / "run"
    d.mkdir(parents=True)
    (d / "memory.max").write_text(str(55 << 30))
    (d / "memory.current").write_text(str(55 << 30))
    (d / "memory.stat").write_text(
        f"anon {1 << 30}\nshmem {10 << 30}\nfile {54 << 30}\ninactive_file {14 << 30}\nactive_file {30 << 30}\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/run\n")
    assert cuda_oom._cgroup_bytes_left(str(root), str(proc)) == 44 << 30
    v1 = tmp_path / "memory"
    (v1 / "job").mkdir(parents=True)
    (v1 / "job" / "memory.limit_in_bytes").write_text(str(55 << 30))
    (v1 / "job" / "memory.usage_in_bytes").write_text(str(55 << 30))
    (v1 / "job" / "memory.stat").write_text(
        f"total_inactive_file {14 << 30}\ntotal_active_file {30 << 30}\n")
    proc.write_text("5:memory:/job\n")
    assert cuda_oom._cgroup_v1_bytes_left(str(v1), str(proc)) == 44 << 30


def test_in_process_offload_retry_and_no_restart_exit_code(monkeypatch):
    # After extract releases an external generation server, a GPU-only OOM retries in-process with the offload on,
    # and a further OOM exits 1 rather than 75 so run.sh does not rerun against the stopped server (codex round 13).
    import json
    import os

    _cuda(monkeypatch, count=1, total=48 << 30, free=48 << 30)
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 100 << 30)
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    for var in ("ABULATOR_MAX_MEMORY", "ABULATOR_EXPERT_OFFLOAD", "ABULATOR_PIN_OFFLOADED", cuda_oom.FALLBACK_ENV):
        monkeypatch.delenv(var, raising=False)

    calls = []
    cleaned = []

    def step():
        calls.append((cuda_oom.gpu_only_requested(), os.environ.get("ABULATOR_EXPERT_OFFLOAD")))
        if len(calls) == 1:
            raise cuda_oom.GpuOnlyLoadDoesNotFit("too big")
        return "loaded"

    out = cuda_oom.run_with_in_process_offload_retry(
        step, cleanup=lambda: cleaned.append(True), reason="extract released server")
    assert out == "loaded"
    assert calls == [(True, None), (False, "pinned")]
    assert cleaned == [True]
    assert os.environ["ABULATOR_PIN_OFFLOADED"] == "1"
    assert cuda_oom.offload_fallback_reason() == "extract released server"
    assert json.loads(os.environ["ABULATOR_MAX_MEMORY"])["0"] == f"{int((48 << 30) * 0.6) // (1 << 20)}MiB"

    def oom_after_release(args):
        cuda_oom.mark_phase_cannot_restart("the generation server was already released")
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(cli, "cmd_report", oom_after_release)
    assert cli.main(["report", "--from-run", "r"]) == 1

    # A later CLI call starts with the flag cleared.
    def oom_normal(args):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(cli, "cmd_report", oom_normal)
    assert cli.main(["report", "--from-run", "r"]) == cuda_oom.EXIT_CUDA_OOM


def test_in_process_retry_releases_failed_frame_before_reading_budget(monkeypatch):
    # Leaving the except block and clearing its frames drops the failed model before fallback_max_memory runs
    # (PR #1352 codex and agy review round 14).
    import weakref

    class _DummyModel:
        pass

    _cuda(monkeypatch, count=1, total=48 << 30, free=48 << 30)
    monkeypatch.setattr(cuda_oom, "_host_bytes_free", lambda: 100 << 30)
    monkeypatch.setenv(cuda_oom.GPU_ONLY_ENV, "1")
    for var in ("ABULATOR_MAX_MEMORY", "ABULATOR_EXPERT_OFFLOAD", "ABULATOR_PIN_OFFLOADED", cuda_oom.FALLBACK_ENV):
        monkeypatch.delenv(var, raising=False)

    ref_box = []
    alive_at_budget = []
    orig_budget = cuda_oom.fallback_max_memory

    def spy_budget():
        alive_at_budget.append(ref_box[0]() is not None)
        return orig_budget()

    monkeypatch.setattr(cuda_oom, "fallback_max_memory", spy_budget)

    attempts = [0]

    def step():
        attempts[0] += 1
        local_model = _DummyModel()
        if attempts[0] == 1:
            ref_box.append(weakref.ref(local_model))
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return "ok"

    assert cuda_oom.run_with_in_process_offload_retry(step, reason="in-process") == "ok"
    assert alive_at_budget == [False]


def test_run_sh_carries_an_in_process_offload_fallback_to_later_phases(tmp_path):
    # When extract turns the offload on in-process after releasing a generation server, run.sh keeps it for later
    # phases and names it in the summary (PR #1352 codex and agy review round 14).
    import os
    from tests.test_run_sh import MODEL, records_dir, run_sh

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    fake = bin_dir / "uv"
    fake.write_text(
        '#!/bin/sh\ncase "$*" in\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        '  *"python find"*) command -v python3 ;;\n'
        '  *"python -c"*) exit 0 ;;\n'
        '  *"ablator extract"*)\n'
        f'    echo "$*|gpu_only=${{ABULATOR_GPU_ONLY:-}}|offload=${{ABULATOR_EXPERT_OFFLOAD:-}}" >> {log}\n'
        '    printf \'{"0": "28GiB", "cpu": "80GiB"}\\nextract turned offload on in-process\\n\' > "$ABULATOR_OFFLOAD_FALLBACK_STATE_FILE" ;;\n'
        '  *"ablator edit"*)\n'
        f'    echo "$*|gpu_only=${{ABULATOR_GPU_ONLY:-}}|offload=${{ABULATOR_EXPERT_OFFLOAD:-}}|pin=${{ABULATOR_PIN_OFFLOADED:-}}|mm=${{ABULATOR_MAX_MEMORY:-}}|why=${{ABULATOR_OFFLOAD_FALLBACK:-}}" >> {log} ;;\n'
        'esac\nexit 0\n', encoding="utf-8")
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items()
           if k not in ("ABULATOR_MAX_MEMORY", "ABULATOR_EXPERT_OFFLOAD", "ABULATOR_PIN_OFFLOADED",
                        "ABULATOR_GPU_ONLY", "ABULATOR_OFFLOAD_FALLBACK", "ABULATOR_OFFLOAD_FALLBACK_STATE_FILE")}
    env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"

    proc = run_sh(MODEL, "--only", "extract,edit", "--run-dir", records_dir(tmp_path), env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = _calls(log)
    edits = [c for c in calls if "ablator edit" in c]
    assert len(edits) == 1
    assert 'gpu_only=|offload=pinned|pin=1|mm={"0": "28GiB", "cpu": "80GiB"}|why=extract turned offload on in-process' in edits[0]
    assert "offload fallback: on (extract turned offload on in-process" in proc.stdout.split("== summary ==", 1)[1]


def test_disk_offload_is_refused_when_disallowed_and_allowed_on_opt_in(monkeypatch):
    # Silent disk offload is refused under ABULATOR_NO_DISK_OFFLOAD=1, allowed when unset or opted in, and never
    # mistaken for a retryable CUDA OOM; a GPU-only first attempt still raises GpuOnlyLoadDoesNotFit (issue #1353).
    class _FakeModel:
        def __init__(self, device_map):
            self.hf_device_map = device_map

    monkeypatch.setenv(cuda_oom.NO_DISK_OFFLOAD_ENV, "1")
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, raising=False)

    # GPU + CPU is allowed.
    ok = cuda_oom.load_checked(lambda: _FakeModel({"a": 0, "b": "cpu"}), gpu_only=False)
    assert ok.hf_device_map["b"] == "cpu"

    # Disk placement is refused with DiskOffloadNotAllowed (not a CUDA OOM).
    with pytest.raises(cuda_oom.DiskOffloadNotAllowed) as info:
        cuda_oom.load_checked(lambda: _FakeModel({"a": 0, "b": "disk"}), gpu_only=False)
    assert not cuda_oom.is_cuda_oom(info.value)

    # Transformers offload_folder ValueError is turned into DiskOffloadNotAllowed too.
    def _need_folder():
        raise ValueError("need an offload_folder for weights dispatched to disk")

    with pytest.raises(cuda_oom.DiskOffloadNotAllowed):
        cuda_oom.load_checked(_need_folder, gpu_only=False)

    # Unrelated ValueErrors whose path happens to contain 'disk' or 'offload' are not misclassified (agy round 1).
    def _unrelated_path_error():
        raise ValueError("Unrecognized model in /mnt/disk1/issue-1353-no-disk-offload/custom")

    with pytest.raises(ValueError) as unrelated_info:
        cuda_oom.load_checked(_unrelated_path_error, gpu_only=False)
    assert not isinstance(unrelated_info.value, cuda_oom.DiskOffloadNotAllowed)

    # GPU-only first attempt still triggers GpuOnlyLoadDoesNotFit so run.sh retries with CPU offload.
    with pytest.raises(cuda_oom.GpuOnlyLoadDoesNotFit):
        cuda_oom.load_checked(lambda: _FakeModel({"a": 0, "b": "disk"}), gpu_only=True)

    # Explicit opt-in allows disk offload and supplies a per-load offload_folder (codex round 1).
    monkeypatch.setenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, "1")
    allowed = cuda_oom.load_checked(lambda: _FakeModel({"a": 0, "b": "disk"}), gpu_only=False)
    assert allowed.hf_device_map["b"] == "disk"
    f1, f2 = cuda_oom.disk_offload_folder(), cuda_oom.disk_offload_folder()
    assert f1 and f2 and f1 != f2

    # Direct CLI/library calls without NO_DISK_OFFLOAD_ENV still allow disk offload.
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV)
    monkeypatch.delenv(cuda_oom.NO_DISK_OFFLOAD_ENV)
    monkeypatch.delenv(cuda_oom.OFFLOAD_FOLDER_ENV, raising=False)
    assert cuda_oom.disk_offload_folder() is None
    direct = cuda_oom.load_checked(lambda: _FakeModel({"a": 0, "b": "disk"}), gpu_only=False)
    assert direct.hf_device_map["b"] == "disk"


def test_offload_folder_is_not_created_when_disk_offload_is_disallowed(monkeypatch, tmp_path):
    # Setting ABULATOR_OFFLOAD_FOLDER while disk offload is disallowed must not create directories (agy round 2).
    target = tmp_path / "never_created"
    monkeypatch.setenv(cuda_oom.NO_DISK_OFFLOAD_ENV, "1")
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, raising=False)
    monkeypatch.setenv(cuda_oom.OFFLOAD_FOLDER_ENV, str(target))
    assert cuda_oom.disk_offload_folder() is None
    assert not target.exists()


def test_hf_judge_auto_loads_honor_disk_offload_policy(monkeypatch):
    # HF judge loads with device="auto" go through load_checked and disk_offload_folder (codex round 2).
    import types
    import transformers
    from ablator.evaluate.harmfulness import HarmfulnessJudge
    from ablator.evaluate.specificity import SpecificityJudge

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 0
        eos_token = "</s>"

    class _FakeModel:
        def __init__(self, device_map):
            self.hf_device_map = device_map
            self.device = "cpu"
            self.config = types.SimpleNamespace(max_position_embeddings=128)

        def eval(self):
            return self

    seen_kwargs = []

    def fake_from_pretrained(name, **kwargs):
        seen_kwargs.append(kwargs)
        return _FakeModel({"layer0": "disk"})

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTok())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    monkeypatch.setenv(cuda_oom.NO_DISK_OFFLOAD_ENV, "1")
    monkeypatch.delenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, raising=False)

    with pytest.raises(cuda_oom.DiskOffloadNotAllowed):
        HarmfulnessJudge.from_hf("fake-judge", device="auto")
    with pytest.raises(cuda_oom.DiskOffloadNotAllowed):
        SpecificityJudge.from_hf("fake-judge", device="auto")
    assert all("offload_folder" not in kw for kw in seen_kwargs)

    seen_kwargs.clear()
    monkeypatch.setenv(cuda_oom.ALLOW_DISK_OFFLOAD_ENV, "1")
    HarmfulnessJudge.from_hf("fake-judge", device="auto")
    SpecificityJudge.from_hf("fake-judge", device="auto")
    assert len(seen_kwargs) == 2 and all(kw.get("offload_folder") for kw in seen_kwargs)


def test_run_sh_disallows_disk_offload_by_default_and_allows_on_flag(tmp_path):
    import os
    from tests.test_run_sh import MODEL, records_dir, run_sh

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "calls.log"
    fake = bin_dir / "uv"
    fake.write_text(
        '#!/bin/sh\ncase "$*" in\n'
        '  *"pip install --help"*) echo "--torch-backend" ;;\n'
        '  *"python find"*) command -v python3 ;;\n'
        '  *"python -c"*) exit 0 ;;\n'
        '  *"ablator provenance"*)\n'
        f'    echo "no_disk=${{ABULATOR_NO_DISK_OFFLOAD:-}}|allow_disk=${{ABULATOR_ALLOW_DISK_OFFLOAD:-}}" >> {log} ;;\n'
        'esac\nexit 0\n', encoding="utf-8")
    fake.chmod(0o755)
    base_env = {k: v for k, v in os.environ.items()
                if k not in (cuda_oom.NO_DISK_OFFLOAD_ENV, cuda_oom.ALLOW_DISK_OFFLOAD_ENV)}
    base_env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"

    p1 = run_sh(MODEL, "--only", "provenance", "--run-dir", str(tmp_path / "r1"), env=base_env)
    assert p1.returncode == 0, p1.stdout + p1.stderr
    p2 = run_sh(MODEL, "--only", "provenance", "--allow-disk-offload", "--run-dir", str(tmp_path / "r2"),
                env={**base_env, cuda_oom.NO_DISK_OFFLOAD_ENV: "1"})
    assert p2.returncode == 0, p2.stdout + p2.stderr
    p3 = run_sh(MODEL, "--only", "provenance", "--run-dir", str(tmp_path / "r3"),
                env={**base_env, cuda_oom.ALLOW_DISK_OFFLOAD_ENV: "1"})
    assert p3.returncode == 0, p3.stdout + p3.stderr
    assert _calls(log) == ["no_disk=1|allow_disk=", "no_disk=|allow_disk=1", "no_disk=|allow_disk=1"]


def test_weight_conversion_save_error_classification_distinguishes_chained_oom(monkeypatch):
    """Issue #1375 + PR #1376 codex round 2: pure weight-conversion save RuntimeError (without a chained CUDA OOM)
    is NOT EXIT_CUDA_OOM, whereas a genuine CUDA OOM wrapped by transformers keeps its OOM classification so
    recovery still runs."""
    msg = (
        "We could not revert some weight conversions because of offlading, and several weights needed for a single "
        "conversion operation living in different shard files. Try reducing `max_shard_size` a bit, or worst case "
        "set `save_original_format=False`."
    )
    plain = RuntimeError(msg)
    assert cuda_oom.is_weight_conversion_save_error(plain)
    assert not cuda_oom.caused_by_cuda_oom(plain)

    # Non-OOM inner failure (e.g., missing key from shard split) is NOT a CUDA OOM.
    non_oom_wrapped = None
    try:
        try:
            raise KeyError("missing split weight")
        except Exception:
            raise RuntimeError(msg)
    except RuntimeError as exc:
        non_oom_wrapped = exc
    assert non_oom_wrapped is not None
    assert cuda_oom.is_weight_conversion_save_error(non_oom_wrapped)
    assert not cuda_oom.caused_by_cuda_oom(non_oom_wrapped)

    # Genuine CUDA OOM wrapped by transformers preserves OOM classification.
    oom_wrapped = None
    try:
        try:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 224.00 MiB.")
        except Exception:
            raise RuntimeError(msg)
    except RuntimeError as exc:
        oom_wrapped = exc
    assert oom_wrapped is not None
    assert cuda_oom.is_weight_conversion_save_error(oom_wrapped)
    assert cuda_oom.caused_by_cuda_oom(oom_wrapped)
    assert isinstance(cuda_oom.find_cuda_oom(oom_wrapped), torch.cuda.OutOfMemoryError)

    # Pure conversion error raises through cli.main (not EXIT_CUDA_OOM).
    def boom_conversion(args):
        raise non_oom_wrapped

    monkeypatch.setattr(cli, "cmd_report", boom_conversion)
    with pytest.raises(RuntimeError, match="could not revert some weight conversions"):
        cli.main(["report", "--from-run", "r"])

    # Chained genuine CUDA OOM still exits EXIT_CUDA_OOM.
    def boom_oom(args):
        raise oom_wrapped

    monkeypatch.setattr(cli, "cmd_report", boom_oom)
    assert cli.main(["report", "--from-run", "r"]) == cuda_oom.EXIT_CUDA_OOM


def test_run_sh_batch_size_shrink_fallback_phases_isolation_and_guards(tmp_path):
    """Issue #1492: extract/edit/eval halve --batch-size after RAM offload OOM, handle carried-over offload,
    deduplicate --batch-size flags, isolate phase scales, skip auto/0, and never retry non-75 guards."""
    import os
    from tests.test_run_sh import MODEL, records_dir, run_sh

    def _make_uv(case_dir, phase_script):
        bin_dir = case_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        log = case_dir / "calls.log"
        fake = bin_dir / "uv"
        fake.write_text(
            '#!/bin/sh\n'
            'case "$*" in\n'
            '  *"pip install --help"*) echo "--torch-backend" ;;\n'
            '  *"python find"*) command -v python3 ;;\n'
            '  *"python -c"*) exit 0 ;;\n'
            '  *"python -m ablator.cuda_oom"*) echo \'{"0": "28GiB", "cpu": "80GiB"}\' ;;\n'
            '  *"python - "*) cat > /dev/null; echo "refusal pass=True decided by x"; exit 0 ;;\n'
            '  *"ablator extract"*|*"ablator edit"*|*"ablator eval"*)\n'
            f'    echo "$*|gpu=${{ABULATOR_GPU_ONLY:-}}|off=${{ABULATOR_EXPERT_OFFLOAD:-}}|fb_p=${{ABULATOR_BATCH_SIZE_FALLBACK_PHASE:-}}|fb_i=${{ABULATOR_BATCH_SIZE_FALLBACK_INITIAL:-}}|fb_c=${{ABULATOR_BATCH_SIZE_FALLBACK_CURRENT:-}}|fb_h=${{ABULATOR_BATCH_SIZE_FALLBACK_HISTORY:-}}|fb_r=${{ABULATOR_BATCH_SIZE_FALLBACK_RETRIES:-}}" >> "{log}"\n'
            f'    {phase_script}\n'
            '    ;;\n'
            'esac\nexit 0\n',
            encoding="utf-8",
        )
        fake.chmod(0o755)
        env = {
            k: v for k, v in os.environ.items()
            if k not in (
                "ABULATOR_MAX_MEMORY", "ABULATOR_EXPERT_OFFLOAD", "ABULATOR_PIN_OFFLOADED", "ABULATOR_GPU_ONLY",
                cuda_oom.BATCH_SIZE_FALLBACK_PHASE_ENV, cuda_oom.BATCH_SIZE_FALLBACK_INITIAL_ENV,
                cuda_oom.BATCH_SIZE_FALLBACK_CURRENT_ENV, cuda_oom.BATCH_SIZE_FALLBACK_HISTORY_ENV,
                cuda_oom.BATCH_SIZE_FALLBACK_RETRIES_ENV,
            )
        }
        env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
        return env, log

    # 1. edit (default 64 -> 32 succeeds) carries offload into eval (--eval-args "--batch-size=4" -> 2 succeeds)
    #    without leaking edit's 32 or env vars into eval, and with zero duplicate --batch-size flags.
    c1 = tmp_path / "edit_then_eval"
    env1, log1 = _make_uv(
        c1,
        'case "$*" in\n'
        '  *"ablator edit"*)\n'
        '    [ "${ABULATOR_EXPERT_OFFLOAD:-}" = pinned ] || exit 75\n'
        '    case "$*" in *"--batch-size 32"*) exit 0 ;; *) exit 75 ;; esac ;;\n'
        '  *"ablator eval"*)\n'
        '    case "$*" in *"--batch-size 2"*) exit 0 ;; *) exit 75 ;; esac ;;\n'
        'esac',
    )
    p1 = run_sh(
        MODEL, "--only", "edit,eval", "--eval-args", "--batch-size=4",
        "--run-dir", records_dir(c1), env=env1,
    )
    assert p1.returncode == 0, p1.stdout + p1.stderr
    calls1 = _calls(log1)
    edit_calls = [c for c in calls1 if "ablator edit" in c]
    eval_calls = [c for c in calls1 if "ablator eval" in c]
    assert len(edit_calls) == 3  # gpu-only 64 -> offload 64 -> offload 32
    assert "fb_p=edit|fb_i=64|fb_c=32|fb_h=64,32|fb_r=1" in edit_calls[2]
    assert len(eval_calls) == 2  # carried offload 4 -> offload 2 (no GPU-only attempt!)
    assert "gpu=|off=pinned|fb_p=|fb_i=|fb_c=|fb_h=|fb_r=" in eval_calls[0]
    assert "gpu=|off=pinned|fb_p=eval|fb_i=4|fb_c=2|fb_h=4,2|fb_r=1" in eval_calls[1]
    eval_retry_argv = eval_calls[1].split("|", 1)[0].split()
    assert sum(1 for t in eval_retry_argv if t == "--batch-size" or t.startswith("--batch-size=")) == 1
    assert "--batch-size=4" not in eval_retry_argv
    assert "retrying with --batch-size 32 (was 64, retry 1)" in p1.stdout
    assert "retrying with --batch-size 2 (was 4, retry 1)" in p1.stdout
    summary1 = p1.stdout.split("== summary ==", 1)[1]
    assert "batch-size fallback: edit 64->32 (final=32, retries=1); eval 4->2 (final=2, retries=1)" in summary1

    # 2. extract (CLI default 8 -> 4 -> 2) plus duplicate-flag stripping and positional `--` preservation.
    c2 = tmp_path / "extract_dup"
    env2, log2 = _make_uv(
        c2,
        '[ "${ABULATOR_EXPERT_OFFLOAD:-}" = pinned ] || exit 75\n'
        'case "$*" in *"--batch-size 2 -- --batch-size 99"*) exit 0 ;; *) exit 75 ;; esac',
    )
    p2 = run_sh(
        MODEL, "--only", "extract",
        "--extract-args", "--batch-size 16 --batch-size=4 -- --batch-size 99",
        "--run-dir", records_dir(c2), env=env2,
    )
    assert p2.returncode == 0, p2.stdout + p2.stderr
    ext_calls = _calls(log2)
    assert len(ext_calls) == 3  # gpu-only 4 -> offload 4 -> offload 2
    ext_retry_argv = ext_calls[2].split("|", 1)[0].split()
    sep = ext_retry_argv.index("--")
    pre_sep = ext_retry_argv[:sep]
    post_sep = ext_retry_argv[sep + 1:]
    assert sum(1 for t in pre_sep if t == "--batch-size" or t.startswith("--batch-size=")) == 1
    assert pre_sep[pre_sep.index("--batch-size") + 1] == "2"
    assert post_sep == ["--batch-size", "99"]

    # 2b. extract with no --batch-size flag uses CLI default 8 (8 -> 4 -> 2).
    c2b = tmp_path / "extract_default"
    env2b, log2b = _make_uv(
        c2b,
        '[ "${ABULATOR_EXPERT_OFFLOAD:-}" = pinned ] || exit 75\n'
        'case "$*" in *"--batch-size 2"*) exit 0 ;; *) exit 75 ;; esac',
    )
    p2b = run_sh(MODEL, "--only", "extract", "--run-dir", records_dir(c2b), env=env2b)
    assert p2b.returncode == 0, p2b.stdout + p2b.stderr
    assert len(_calls(log2b)) == 4  # gpu-only 8 -> offload 8 -> offload 4 -> offload 2
    assert "batch-size fallback: extract 8->4->2 (final=2, retries=2)" in p2b.stdout

    # 3. --batch-size auto and 0 skip halving cleanly (2 attempts: GPU-only + RAM offload).
    for auto_val in ("auto", "0"):
        ca = tmp_path / f"auto_{auto_val}"
        enva, loga = _make_uv(ca, "exit 75")
        pa = run_sh(
            MODEL, "--only", "eval", "--eval-args", f"--batch-size {auto_val}",
            "--run-dir", records_dir(ca), env=enva,
        )
        assert pa.returncode == 1
        assert len(_calls(loga)) == 2
        assert "automatic search); skipping batch-size halving" in pa.stderr

    # 4. Non-75 guards under RAM offload (exit 76 RAM limit #1488, exit 137 cgroup OOM #1488, exit 1 DiskOffload/#1353)
    #    must NEVER trigger batch-size shrink retries.
    for guard_code in (76, 137, 1):
        cg = tmp_path / f"guard_{guard_code}"
        envg, logg = _make_uv(
            cg,
            f'[ "${{ABULATOR_EXPERT_OFFLOAD:-}}" = pinned ] || exit 75\nexit {guard_code}',
        )
        pg = run_sh(MODEL, "--only", "edit", "--run-dir", records_dir(cg), env=envg)
        assert pg.returncode == 1
        assert len(_calls(logg)) == 2  # GPU-only 75 -> RAM offload guard_code -> stop immediately
        assert "batch-size fallback:" not in pg.stdout

    # 5. Model-load OOM under RAM offload (ABULATOR_OOM_STAGE_FILE=model_load) triggers Stage 1 offload from
    #    GPU-only, but skips Stage 2+ batch-size halving (independent of --batch-size; Claude R1 P2 #3).
    cml = tmp_path / "model_load_oom"
    env_ml, log_ml = _make_uv(
        cml,
        '[ -n "${ABULATOR_OOM_STAGE_FILE:-}" ] && echo model_load > "$ABULATOR_OOM_STAGE_FILE"\n'
        'exit 75',
    )
    p_ml = run_sh(MODEL, "--only", "edit", "--run-dir", records_dir(cml), env=env_ml)
    assert p_ml.returncode == 1
    assert len(_calls(log_ml)) == 2  # Stage 1 RAM offload runs once; Stage 2 batch halving is skipped
    assert "during model loading (independent of --batch-size); skipping batch-size halving" in p_ml.stderr
    assert "batch-size fallback:" not in p_ml.stdout

    # 6. Cgroup OOM-kill increment in memory.events even alongside exit 75 must NOT trigger batch-size halving
    #    (Claude R1 P2 #4).
    from tests.test_ram_limit import _setup_synthetic_cgroup

    uid = os.getuid()
    cg_case = tmp_path / "cgroup_oom_with_75"
    oom_scope_dir = (
        cg_case / "sys_cgroup" / "user.slice" / f"user-{uid}.slice"
        / f"user@{uid}.service" / "app.slice" / "active.scope"
    )
    env_cg, _, calls_cg, _ = _setup_synthetic_cgroup(
        cg_case,
        uv_phase_snippet=(
            'case "$*" in *"ablator edit"*)\n'
            '  if [ "${ABULATOR_EXPERT_OFFLOAD:-}" = pinned ]; then\n'
            f'    printf "oom 1\\noom_kill 1\\noom_group_kill 0\\n" > "{oom_scope_dir}/memory.events"\n'
            '  fi\n'
            '  exit 75 ;;\n'
            'esac'
        ),
        oom_cmd_snippet='echo \'{"0": "28GiB", "cpu": "40GiB"}\'',
    )
    p_cg = run_sh(MODEL, "--only", "edit", "--run-dir", records_dir(cg_case), env=env_cg)
    assert p_cg.returncode == 1
    edit_cg_calls = [ln for ln in calls_cg.read_text(encoding="utf-8").splitlines() if "ablator edit" in ln]
    assert len(edit_cg_calls) == 2
    assert "stopped by the cgroup v2 RAM limit" in p_cg.stderr
    assert "batch-size fallback:" not in p_cg.stdout


def test_batch_size_fallback_logging_manifest_and_edit_checkpoint_resume(tmp_path, monkeypatch):
    """Issue #1492: torch-free JSONL logs, StepTimer/manifest timing, OOM-stage tagging, and #1383/#1384/#1056
    edit checkpoint consistency across batch-size halving."""
    import subprocess
    import sys
    import types
    from pathlib import Path

    from ablator.base_reading import BaseReadings, BaseReplay, prompts_key
    from ablator.edit.checkpoints import EditCheckpointStore
    from ablator.edit.layer_gradient import fit_layer_gains_halving
    from ablator.edit.search import StrengthSearch
    from ablator.event_log import StepEventLogger, read_step_events
    from ablator.timing import StepTimer

    # 1. cuda_oom.batch_size_fallback_info, StepTimer (manifest), StepEventLogger (logs/<step>.jsonl),
    #    and torch-free isolation in event_log.py (Claude R1 P2 #6).
    monkeypatch.setenv(cuda_oom.BATCH_SIZE_FALLBACK_PHASE_ENV, "edit")
    monkeypatch.setenv(cuda_oom.BATCH_SIZE_FALLBACK_INITIAL_ENV, "64")
    monkeypatch.setenv(cuda_oom.BATCH_SIZE_FALLBACK_CURRENT_ENV, "16")
    monkeypatch.setenv(cuda_oom.BATCH_SIZE_FALLBACK_HISTORY_ENV, "64,32,16")
    monkeypatch.setenv(cuda_oom.BATCH_SIZE_FALLBACK_RETRIES_ENV, "2")

    info = cuda_oom.batch_size_fallback_info("edit")
    assert info == {
        "phase": "edit",
        "initial_batch_size": 64,
        "final_batch_size": 16,
        "history": [64, 32, 16],
        "retries": 2,
    }
    assert cuda_oom.batch_size_fallback_info("eval") is None

    # Verify StepEventLogger records batch_size_fallback without importing torch (Claude R1 P2 #6).
    torch_free_dir = tmp_path / "torch_free_log"
    torch_free_dir.mkdir()
    src_dir = Path(__file__).resolve().parents[1] / "src"
    sub = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; from ablator.event_log import StepEventLogger; "
            f"ev = StepEventLogger({str(torch_free_dir)!r}, 'edit'); "
            "ev.start(model='m', batch_size='16'); ev.done(status='ok'); "
            "assert 'torch' not in sys.modules, 'event_log imported torch!'; "
            "assert 'ablator.cuda_oom' not in sys.modules, 'event_log imported cuda_oom!'",
        ],
        env={
            **__import__("os").environ,
            "PYTHONPATH": str(src_dir),
            cuda_oom.BATCH_SIZE_FALLBACK_PHASE_ENV: "edit",
            cuda_oom.BATCH_SIZE_FALLBACK_INITIAL_ENV: "64",
            cuda_oom.BATCH_SIZE_FALLBACK_CURRENT_ENV: "16",
            cuda_oom.BATCH_SIZE_FALLBACK_HISTORY_ENV: "64,32,16",
            cuda_oom.BATCH_SIZE_FALLBACK_RETRIES_ENV: "2",
        },
        capture_output=True, text=True, check=False,
    )
    assert sub.returncode == 0, sub.stdout + sub.stderr
    records = read_step_events(torch_free_dir, "edit")
    assert len(records) == 2
    assert records[0]["batch_size_fallback"] == info
    assert records[1]["batch_size"] == 16 and records[1]["batch_size_fallback"] == info

    rec = StepTimer("edit").finish(
        args=types.SimpleNamespace(batch_size="16"),
        gpu_model="x", gpu_count=1, offload_enabled=True,
    )
    assert rec["batch_size"] == 16 and rec["batch_size_fallback"] == info
    eval_rec = StepTimer("eval").finish(
        args=types.SimpleNamespace(batch_size="8"),
        gpu_model="x", gpu_count=1, offload_enabled=True,
    )
    assert eval_rec["batch_size"] == 8 and eval_rec["batch_size_fallback"] is None

    # 2. OOM stage tagging: load_checked marks CUDA OOM as `model_load`, cli.main writes ABULATOR_OOM_STAGE_FILE.
    stage_file = tmp_path / "oom_stage.txt"
    monkeypatch.setenv(cuda_oom.OOM_STAGE_FILE_ENV, str(stage_file))

    def boom_load(args):
        def _fail_load():
            raise torch.cuda.OutOfMemoryError("CUDA out of memory during weight load")

        cuda_oom.load_checked(_fail_load, gpu_only=False)

    monkeypatch.setattr(cli, "cmd_report", boom_load)
    assert cli.main(["report", "--from-run", "r"]) == cuda_oom.EXIT_CUDA_OOM
    assert stage_file.read_text(encoding="utf-8").strip() == "model_load"

    # 3. #1383/#1056 EditCheckpointStore prunes post-Phase-1 trial checkpoints generated at batch_size=64 when
    #    resuming at batch_size=32 while preserving Phase 1 base_reading, and keeps compatible (<= 32) checkpoints.
    store = EditCheckpointStore(tmp_path / "cp_run")
    store.initialize({"model": "m", "seed": 0, "rank": 4})
    store.save_phase("1", {"base_deg_rate": 0.05})
    store.save_phase(
        "3a",
        {"trace": {"trials": [{"trial_id": 1, "trial_generation": {"batch_size": 64}}]}},
    )
    store.save_progress(
        "3a-stage-1",
        {"trace": {"trials": [{"trial_id": 2, "trial_generation": {"batch_size": 64}}]}},
    )
    # Resuming at 64 keeps everything.
    assert store.prune_trial_checkpoints_for_batch_size(64) == []
    assert store.has_phase("1") and store.has_phase("3a")
    # Resuming at 32 clears incompatible batch_size=64 trial checkpoints while preserving Phase 1.
    pruned = store.prune_trial_checkpoints_for_batch_size(32)
    assert "3a" in pruned and "progress:3a-stage-1" in pruned
    assert store.has_phase("1") and not store.has_phase("3a")
    assert store.load_progress("3a-stage-1") is None
    assert store.completed_phases() == ["1"]

    # clear_post_phase1_checkpoints clears dependent trials/4-ready when Phase 1 capability baseline changes
    # even if saved trials were already at batch_size <= 32 (Codex R5 P1).
    store.save_phase("3a", {"trace": {"trials": [{"trial_id": 3, "trial_generation": {"batch_size": 16}}]}})
    store.save_phase("4-ready", {"chosen": {"trial_id": 3}})
    assert store.prune_trial_checkpoints_for_batch_size(32) == []
    cleared = store.clear_post_phase1_checkpoints()
    assert "3a" in cleared and "4-ready" in cleared
    assert store.has_phase("1") and not store.has_phase("3a") and not store.has_phase("4-ready")

    # Phase 1 restore detects capability baseline batch_size mismatch (64 -> 32) and recomputes capability
    # baselines at the new batch_size instead of aliasing mismatched batch padding (Codex R2 P1).
    prompts = ["p1", "p2"]
    k64 = prompts_key("capability_scores", prompts, 128, 64)
    k32 = prompts_key("capability_scores", prompts, 128, 32)
    old_p1 = {
        "batch_size": 64,
        "capability_refs": [[1, 2], [3, 4]],
        "capability_scores": [[1.5, 4], [2.0, 5]],
        "base_readings_values": [{"key": list(k64), "value": [[[1.5, 4], [2.0, 5]], {"eos": 2}]}],
    }
    readings = BaseReadings()
    recomputed_at: list[int] = []

    class _CapSearchStub:
        batch_size = 32
        max_new_tokens = 128
        explore_budget = None
        capability = types.SimpleNamespace(prompts=prompts)
        model = None
        base_model = None
        tokenizer = None
        benign = types.SimpleNamespace(prompts=[])
        _base_quality_ref = None
        _base_deg_rate = None
        _capability_refs = None
        _capability_scores = None
        _base_capability_nll = None
        _scored_stop: dict = {}

        def _quality_reader(self):
            return None

        def _is_multimode(self):
            return False

        def _multimode_modes(self):
            return []

        def two_stage(self):
            return False

        def _capability_values(self):
            recomputed_at.append(self.batch_size)
            self._capability_refs = [[9, 10], [11, 12]]
            self._capability_scores = [(1.25, 4), (1.75, 5)]
            self._scored_stop = {"eos": 2}
            self.base_model.keep_value(k32, (self._capability_scores, dict(self._scored_stop)))
            return self._capability_scores

    _CapSearchStub.restore_phase1_state = StrengthSearch.restore_phase1_state
    _CapSearchStub.export_phase1_state = StrengthSearch.export_phase1_state
    _CapSearchStub.phase1_capability_batch_size_mismatch_for = staticmethod(
        StrengthSearch.phase1_capability_batch_size_mismatch_for
    )
    _CapSearchStub.phase1_capability_batch_size_mismatch = StrengthSearch.phase1_capability_batch_size_mismatch
    _CapSearchStub.recompute_phase1_capability_baselines = StrengthSearch.recompute_phase1_capability_baselines
    stub = _CapSearchStub()
    stub.restore_phase1_state(old_p1, base_readings=readings)
    assert stub.phase1_capability_batch_size_mismatch(old_p1) is True
    rec_base = types.SimpleNamespace(keep_value=lambda key, val: readings.values.__setitem__(key, val))
    updated_p1 = stub.recompute_phase1_capability_baselines(rec_base, base_readings=readings)
    assert recomputed_at == [32]
    assert k64 not in readings.values
    scores, stop = BaseReplay(readings).value(k32)
    assert scores == [(1.25, 4), (1.75, 5)] and stop == {"eos": 2}
    assert updated_p1["batch_size"] == 32
    assert stub.phase1_capability_batch_size_mismatch(updated_p1) is False
    # Legacy resident checkpoint without batch_size or base_readings_values is treated as mismatched (Codex R3 P2).
    assert stub.phase1_capability_batch_size_mismatch({"capability_scores": [[1.5, 4]]}) is True
    stripped = StrengthSearch.strip_phase1_capability_baselines(old_p1)
    assert stripped["capability_scores"] is None and stripped["capability_refs"] is None
    # Persisting stripped Phase 1 with updated batch_size prevents repeated pruning on subsequent resumes (Claude R4 P1).
    stripped["batch_size"] = 32
    store.save_phase("1", stripped)
    assert StrengthSearch.phase1_capability_batch_size_mismatch_for(store.load_phase("1"), 32) is False

    # 4. #1384 fit_layer_gains_halving discards incompatible saved batch_size=64 resume_state when called at 32.
    seen_calls = []

    def fake_fit(model, tokenizer, *, batch_size, resume_state=None, on_step_checkpoint=None, **kw):
        seen_calls.append((batch_size, resume_state))
        return {"batch_size": batch_size, "gains": {}}

    monkeypatch.setattr("ablator.edit.layer_gradient.fit_layer_gains", fake_fit)
    out = fit_layer_gains_halving(
        None, None,
        batch_size=32,
        resume_state={"batch_size": 64, "next_step": 3, "halvings": []},
        free=lambda: None,
        release=lambda m: None,
        harmful=["a"] * 64,
        harmless=["b"] * 64,
    )
    assert seen_calls == [(32, None)]
    assert out["batch_size_asked"] == 32

    # 5. Completed 3c-grad progress checkpoint with batch_size=16 is rejected when resuming with batch_size=8
    #    (Codex R4 P2).
    grad_store = EditCheckpointStore(tmp_path / "grad_cp_run")
    grad_store.initialize({"model": "m", "seed": 0, "rank": 4})
    grad_store.save_progress(
        "3c-grad-r1",
        {
            "alpha_attn": 1.0, "alpha_mlp": 1.0, "steps": 2, "lr": 0.05, "n_prompts": 16,
            "c_probe_enabled": False, "completed": True,
            "fit_result": {"batch_size": 16, "gains": {"attn": {}, "mlp": {}}},
        },
    )
    class _StopAfterFit(RuntimeError):
        pass

    called_fit_bs: list[int] = []

    def fake_halving(model, tokenizer, *, batch_size, **kw):
        called_fit_bs.append(batch_size)
        raise _StopAfterFit()

    monkeypatch.setattr("ablator.edit.layer_gradient.fit_layer_gains_halving", fake_halving)
    lg_stub = types.SimpleNamespace(
        layer_gradient_steps=2, layer_gradient_prompts=16, layer_gradient_lr=0.05,
        layer_gradient_c_probe=False, layer_gradient_c_probe_prompts=None,
        layer_gradient_c_probe_every=None, layer_gradient_c_probe_max_new_tokens=32,
        layer_gradient_c_probe_action="reject", layer_gradient_batch_size=None,
        batch_size=8, targets="out", norm_mode="none", projection_mode="origin",
        trial_server=None, checkpoint_store=grad_store, checkpoint_resuming=True,
        _progress_key=lambda k: f"{k}-r1", _is_multimode=lambda: False, two_stage=lambda: False,
        _snapshot=None, _layer_gradient_read=[], _alpha_max=2.0, _run_number=0, _rank_in_use=1,
        model=None, tokenizer=None, direction=None, rows_by_layer={}, kernel={}, modules={},
        moe_experts="all", excluded_set=set(),
        harmful_dev=types.SimpleNamespace(prompts=["h"] * 16),
        harmless=types.SimpleNamespace(prompts=["b"] * 16),
        kl_budget=0.3,
    )
    monkeypatch.setattr("ablator.edit.search.real_device", lambda m: "cpu")
    StrengthSearch._layer_gradient_candidate(lg_stub, 1.0, 1.0, None)
    assert called_fit_bs == [8]
