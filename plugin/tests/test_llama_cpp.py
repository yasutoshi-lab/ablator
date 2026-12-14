"""The llama.cpp plugin: BF16 conversion, the fitted placement and its RAM check, and serving (issue #778).

llama.cpp's programs, the Hub, the card and the server are stood in for here; nothing reads the network, a card, or the
host's RAM.
"""
from __future__ import annotations

import json
import socket
import subprocess
from pathlib import Path

import pytest
from ablator_plugin.llama_cpp import convert as convert_mod
from ablator_plugin.llama_cpp import fit as fit_mod
from ablator_plugin.llama_cpp import serve as serve_mod
from ablator_plugin.llama_cpp.engine import LlamaCpp, locate

COMMIT = "a" * 40
REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
# What llama-fit-params printed on ws2-arc (A6000 48 GB) for Qwen3.6-35B-A3B BF16 at 8 x 32768, shortened.
FIT_OUT = ('-c 262144 -ngl 42 -ot "blk\\.24\\.ffn_(gate|up|gate_up|down).*=CPU,'
           'blk\\.25\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"\n')


def engine(tmp_path) -> LlamaCpp:
    return LlamaCpp(root=tmp_path / "llama.cpp", commit=COMMIT, gpu_archs="86")


PRINT_OUT = "CUDA0 40598 5622 620\nHost 25554 0 48\n"


def fit_run(stdout=FIT_OUT, returncode=0, seen=None, printed=PRINT_OUT):
    """Stands in for llama-fit-params: the fitted arguments, or with --fit-print the memory per device."""
    def run(cmd, **kw):
        if seen is not None:
            seen.append(cmd)
        out = printed if "-fitp" in cmd else stdout
        return subprocess.CompletedProcess(cmd, returncode, out, "fit stderr")
    return run


def test_the_printed_fit_is_read_into_its_arguments():
    placed = fit_mod.parse_fit("llama_fit_params: noise\n" + FIT_OUT)
    assert placed.ctx == 262144 and placed.n_gpu_layers == 42
    assert placed.overrides == ["blk\\.24\\.ffn_(gate|up|gate_up|down).*=CPU",
                                "blk\\.25\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"]
    assert placed.args()[:4] == ["-c", "262144", "-ngl", "42"]
    with pytest.raises(RuntimeError, match="no fitted arguments"):
        fit_mod.parse_fit("nothing\n")
    with pytest.raises(RuntimeError, match="does not know"):
        fit_mod.parse_fit("-c 10 -ngl 2 --mystery 1\n")


def test_the_host_memory_is_read_from_llama_cpps_estimate():
    est = fit_mod.parse_print("noise\n" + PRINT_OUT)
    assert est == {"CUDA0": (40598 + 5622 + 620) * fit_mod.MIB, "Host": (25554 + 0 + 48) * fit_mod.MIB}
    with pytest.raises(RuntimeError, match="no host memory"):
        fit_mod.parse_print("CUDA0 1 2 3\n")


def test_a_fit_is_asked_for_the_whole_context_and_checked_against_the_ram(tmp_path):
    g = tmp_path / "m.gguf"
    seen = []
    out = "-c 24 -ngl 99 -ot \"blk\\.2\\.ffn_(up|down|gate)_exps=CPU\"\n"
    placed = fit_mod.fit(engine(tmp_path), g, ctx_per_slot=8, slots=3, ram_budget=40 * fit_mod.GIB,
                         run=fit_run(out, seen=seen))
    cmd = seen[0]
    assert cmd[cmd.index("-c") + 1] == "24" and cmd[cmd.index("-np") + 1] == "3"
    assert cmd[cmd.index("-fitc") + 1] == "24"
    # the estimate is asked for the placement the fit printed, at the same slots
    est = seen[1]
    assert "-fitp" in est and est[est.index("-ngl") + 1] == "99" and est[est.index("-np") + 1] == "3"
    assert placed.host_bytes == (25554 + 48) * fit_mod.MIB
    # the context left on the host counts: an estimate that grows with it can cross the budget
    with pytest.raises(RuntimeError, match="over the 30.0 GiB"):
        fit_mod.fit(engine(tmp_path), g, ctx_per_slot=8, slots=3, ram_budget=30 * fit_mod.GIB,
                    run=fit_run(out, printed="CUDA0 1 1 1\nHost 20000 8000 100\n"))
    with pytest.raises(RuntimeError, match="shrank the context to 16"):
        fit_mod.fit(engine(tmp_path), g, ctx_per_slot=8, slots=3, ram_budget=40 * fit_mod.GIB,
                    run=fit_run("-c 16 -ngl 99\n"))
    with pytest.raises(RuntimeError, match="could not fit"):
        fit_mod.fit(engine(tmp_path), g, ctx_per_slot=8, slots=3, ram_budget=40 * fit_mod.GIB,
                    run=fit_run("", returncode=1))


def test_the_server_runs_the_fitted_placement_unmapped_and_under_the_ram_cap(tmp_path, monkeypatch):
    g = tmp_path / "m.gguf"
    monkeypatch.setattr(serve_mod.shutil, "which", lambda name: "/usr/bin/systemd-run")
    p = serve_mod.plan(engine(tmp_path), g, alias="m", ctx_per_slot=8, slots=3, ram_budget=40 * fit_mod.GIB,
                       threads=4, unit="u", run=fit_run("-c 24 -ngl 99\n"))
    assert p.argv[:6] == ["systemd-run", "--user", "--scope", "--quiet", "--collect", "--unit=u"]
    assert f"MemoryMax={40 * fit_mod.GIB}" in p.argv and "MemorySwapMax=0" in p.argv
    args = p.server_args
    for flag, value in (("--fit", "off"), ("-lm", "none"), ("-np", "3"), ("-c", "24"), ("-ngl", "99"),
                        ("--alias", "m"), ("-t", "4")):
        assert args[args.index(flag) + 1] == value
    assert p.record(engine(tmp_path), g)["commit"] == COMMIT
    monkeypatch.setattr(serve_mod.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="no-ram-cap"):
        serve_mod.plan(engine(tmp_path), g, alias="m", ctx_per_slot=8, slots=3, ram_budget=40 * fit_mod.GIB,
                       unit="u", run=fit_run("-c 24 -ngl 99\n"))


class Proc:
    def __init__(self, exits, stubborn=False):
        self.exits, self.stubborn, self.signals = exits, stubborn, []

    def poll(self):
        return 1 if self.exits else None

    def terminate(self):
        self.signals.append("term")
        self.exits = not self.stubborn

    def kill(self):
        self.signals.append("kill")
        self.exits = True

    def wait(self, timeout=None):
        if not self.exits:
            raise subprocess.TimeoutExpired("llama-server", timeout)
        return 1


def test_a_server_that_does_not_come_up_is_fitted_again_with_a_wider_margin_once(tmp_path):
    g = tmp_path / "m.gguf"
    seen, starts = [], []

    def popen(argv, **kw):
        starts.append(argv)
        return Proc(exits=len(starts) == 1)

    serve_mod.serve(engine(tmp_path), g, alias="m", ctx_per_slot=8, slots=3,
                    ram_budget=40 * fit_mod.GIB, log=tmp_path / "s.log", unit=None,
                    run=fit_run("-c 24 -ngl 99\n", seen=seen), popen=popen,
                    is_healthy=lambda h, port: len(starts) == 2, sleep=lambda s: None,
                    is_free=lambda h, port: True, lock_dir=tmp_path, echo=lambda s: None)
    assert len(starts) == 2
    margins = [c[c.index("-fitt") + 1] for c in seen if "-fitt" in c]
    assert margins == ["1024", "2048"]

    starts.clear()
    with pytest.raises(RuntimeError, match="did not come up twice"):
        serve_mod.serve(engine(tmp_path), g, alias="m", ctx_per_slot=8, slots=3, ram_budget=40 * fit_mod.GIB,
                        log=tmp_path / "s.log", unit=None, run=fit_run("-c 24 -ngl 99\n"),
                        popen=lambda argv, **kw: (starts.append(argv), Proc(exits=True))[1],
                        is_healthy=lambda h, port: False, sleep=lambda s: None,
                        is_free=lambda h, port: True, lock_dir=tmp_path, echo=lambda s: None)


def test_a_port_already_taken_is_refused_even_before_its_server_answers(tmp_path):
    g = tmp_path / "m.gguf"
    with pytest.raises(RuntimeError, match="already taken"):
        serve_mod.serve(engine(tmp_path), g, alias="m", ctx_per_slot=8, slots=1, ram_budget=fit_mod.GIB,
                        log=tmp_path / "s.log", unit=None, run=fit_run(), popen=None,
                        is_healthy=lambda h, port: False, is_free=lambda h, port: False, lock_dir=tmp_path,
                        echo=lambda s: None)
    with socket.socket() as listening:
        listening.bind(("127.0.0.1", 0))
        listening.listen()
        assert not serve_mod.port_free("127.0.0.1", listening.getsockname()[1])


def plan_for(tmp_path):
    return serve_mod.Plan(argv=["llama-server"], server_args=[], fit=fit_mod.Fit(ctx=8, n_gpu_layers=1),
                          ram_budget=fit_mod.GIB)


def test_an_interrupt_while_the_server_loads_stops_it(tmp_path):
    proc = Proc(exits=False)

    def interrupted(seconds):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        serve_mod.start(plan_for(tmp_path), host="127.0.0.1", port=1, log=tmp_path / "s.log",
                        popen=lambda argv, **kw: proc, is_healthy=lambda h, port: False, sleep=interrupted)
    assert proc.signals == ["term"] and proc.exits


def test_a_server_that_does_not_answer_in_time_is_stopped_and_waited_for(tmp_path):
    proc = Proc(exits=False, stubborn=True)
    assert serve_mod.start(plan_for(tmp_path), host="127.0.0.1", port=1, log=tmp_path / "s.log", timeout=10,
                           popen=lambda argv, **kw: proc, is_healthy=lambda h, port: False,
                           sleep=lambda s: None) is None
    assert proc.signals == ["term", "kill"] and proc.exits


def convert_run(seen):
    def run(cmd):
        seen.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def test_a_checkpoint_is_converted_once_to_bf16_and_named_by_its_revision(tmp_path):
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    e = engine(tmp_path)
    out = convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                              echo=lambda s: None)
    assert out == tmp_path / "gguf" / "org--model" / f"{REVISION}-BF16.gguf"
    assert seen[0][0] == str(e.python) and seen[0][seen[0].index("--outtype") + 1] == "bf16"
    side = json.loads(convert_mod.sidecar(out).read_text())
    assert side == {"repo": "org/model", "revision": REVISION, "outtype": "bf16", "converter": e.describe(),
                    "file": convert_mod.fingerprint(out)}
    assert not list(out.parent.glob("*.partial"))

    seen.clear()
    assert convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                               echo=lambda s: None) == out
    assert seen == []

    other = LlamaCpp(root=e.root, commit="b" * 40, gpu_archs="86")
    with pytest.raises(RuntimeError, match="remove it to convert again"):
        convert_mod.convert(other, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                            echo=lambda s: None)


def test_a_failed_conversion_leaves_nothing_under_the_final_name(tmp_path):
    def run(cmd):
        Path(cmd[cmd.index("--outfile") + 1]).write_text("half")
        return subprocess.CompletedProcess(cmd, 1, "", "")

    with pytest.raises(RuntimeError, match="exited 1"):
        convert_mod.convert(engine(tmp_path), "org/model", REVISION, tmp_path / "gguf", run=run,
                            snapshot=lambda repo_id, revision: "snap", echo=lambda s: None)
    left = sorted(p.name for p in (tmp_path / "gguf").rglob("*") if p.is_file())
    assert left == [f"{REVISION}-BF16.gguf.lock"]


@pytest.mark.parametrize("revision", ["main", "345d467b", "v1.0"])
def test_a_revision_that_is_not_a_full_commit_is_refused(tmp_path, revision):
    with pytest.raises(ValueError, match="full 40-character"):
        convert_mod.convert(engine(tmp_path), "org/model", revision, tmp_path, run=None, snapshot=None)


def test_a_vendor_dir_without_the_finished_build_is_refused(tmp_path):
    (tmp_path / "manifest.yaml").write_text(json.dumps(
        {"engines": {"llama.cpp": {"git": "https://example.invalid/x", "commit": COMMIT, "build": "llama_cpp"}}}))
    with pytest.raises(RuntimeError, match="ablator vendor --only llama.cpp"):
        locate(tmp_path)


def test_the_ram_ceiling_is_the_smallest_limit_on_the_cgroup_or_above_it(tmp_path):
    root = tmp_path / "cg"
    leaf = root / "user.slice" / "app.scope"
    leaf.mkdir(parents=True)
    (root / "memory.max").write_text("max\n")
    (root / "user.slice" / "memory.max").write_text(f"{3 * fit_mod.GIB}\n")
    (leaf / "memory.max").write_text("max\n")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/user.slice/app.scope\n")
    assert fit_mod.ram_ceiling(root, proc) == 3 * fit_mod.GIB
    (leaf / "memory.max").write_text(f"{2 * fit_mod.GIB}\n")
    assert fit_mod.ram_ceiling(root, proc) == 2 * fit_mod.GIB


@pytest.mark.parametrize("host, url", [
    ("127.0.0.1", "http://127.0.0.1:8000/health"),
    ("0.0.0.0", "http://127.0.0.1:8000/health"),
    ("::", "http://[::1]:8000/health"),
    ("::1", "http://[::1]:8000/health"),
    ("example.internal", "http://example.internal:8000/health"),
])
def test_the_health_probe_goes_where_a_client_reaches_the_bind(host, url):
    assert serve_mod.probe_url(host, 8000) == url


def test_stopping_signals_the_servers_process_group(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(serve_mod.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))

    class Grouped(Proc):
        pid = 4242

        def wait(self, timeout=None):
            if sent and sent[-1][1] == serve_mod.signal.SIGKILL:
                return -9
            raise subprocess.TimeoutExpired("llama-server", timeout)

    serve_mod.stop(Grouped(exits=False))
    assert sent == [(4242, serve_mod.signal.SIGTERM), (4242, serve_mod.signal.SIGKILL)]


def test_the_ram_ceiling_reads_the_cgroup_v1_memory_controller(tmp_path):
    root = tmp_path / "cg"
    leaf = root / "memory" / "docker" / "abc"
    leaf.mkdir(parents=True)
    (root / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    (root / "memory" / "docker" / "memory.limit_in_bytes").write_text(f"{5 * fit_mod.GIB}\n")
    (leaf / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    proc = tmp_path / "cgroup"
    proc.write_text("12:cpu,cpuacct:/docker/abc\n9:memory:/docker/abc\n1:name=systemd:/docker/abc\n")
    assert fit_mod.ram_ceiling(root, proc) == 5 * fit_mod.GIB


def test_a_second_conversion_of_the_same_output_waits_and_reads_the_first(tmp_path):
    import threading

    started, release, seen = threading.Event(), threading.Event(), []

    def slow(cmd):
        seen.append(cmd)
        started.set()
        release.wait(5)
        Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    snap = lambda repo_id, revision: "snap"
    kw = {"snapshot": snap, "echo": lambda s: None}
    first = threading.Thread(target=convert_mod.convert,
                             args=(engine(tmp_path), "org/model", REVISION, tmp_path / "gguf"), kwargs={"run": slow, **kw})
    first.start()
    assert started.wait(5)
    results = []
    second = threading.Thread(target=lambda: results.append(convert_mod.convert(
        engine(tmp_path), "org/model", REVISION, tmp_path / "gguf", run=slow, **kw)))
    second.start()
    second.join(0.5)
    assert second.is_alive()  # held on the lock while the first converts
    release.set()
    first.join(5)
    second.join(5)
    assert len(seen) == 1 and results == [convert_mod.gguf_path(tmp_path / "gguf", "org/model", REVISION)]


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0", "::1"])
def test_a_second_start_on_the_same_port_is_refused_while_the_first_holds_it(tmp_path, host):
    import fcntl

    # the first start's lock is the port's, whichever address it bound: the addresses overlap on one port
    with open(tmp_path / "ablator-llama-server-8000.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="another ablator-llama-cpp is starting"):
            serve_mod.serve(engine(tmp_path), tmp_path / "m.gguf", alias="m", ctx_per_slot=8, slots=1,
                            ram_budget=fit_mod.GIB, log=tmp_path / "s.log", unit=None, run=fit_run(), popen=None,
                            host=host, port=8000, is_free=lambda h, port: True, lock_dir=tmp_path,
                            echo=lambda s: None)


def test_a_port_lock_another_user_left_read_only_can_still_be_taken(tmp_path):
    import fcntl
    import os

    path = tmp_path / "ablator-llama-server-8000.lock"
    path.write_text("")
    os.chmod(path, 0o444)  # what a file another user created looks like to this one: no write access
    with serve_mod._port_lock(path) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fresh = tmp_path / "ablator-llama-server-8001.lock"
    with serve_mod._port_lock(fresh):
        pass
    assert fresh.stat().st_mode & 0o004


def test_the_record_names_the_checkpoint_the_gguf_was_converted_from(tmp_path):
    g = tmp_path / "m.gguf"
    g.write_text("gguf")
    p = serve_mod.Plan(argv=["llama-server"], server_args=["-c", "8"], fit=fit_mod.Fit(ctx=8, n_gpu_layers=1),
                       ram_budget=fit_mod.GIB)
    assert p.record(engine(tmp_path), g)["source"] is None
    made = {"repo": "org/m", "revision": REVISION, "outtype": "bf16", "converter": {}}
    convert_mod.sidecar(g).write_text(json.dumps({**made, "file": convert_mod.fingerprint(g)}))
    rec = p.record(engine(tmp_path), g)
    assert rec["source"] == made
    assert rec["server_args"] == "-c 8"
    # a sidecar that names no file, or a file written after the conversion, is not read as the source
    convert_mod.sidecar(g).write_text(json.dumps(made))
    assert p.record(engine(tmp_path), g)["source"] is None
    convert_mod.sidecar(g).write_text(json.dumps({**made, "file": convert_mod.fingerprint(g)}))
    g.write_text("other bytes")
    assert p.record(engine(tmp_path), g)["source"] is None


def test_a_server_whose_record_cannot_be_written_is_stopped(tmp_path, monkeypatch):
    from ablator_plugin.llama_cpp import cli as cli_mod

    proc = Proc(exits=False)
    stopped = []
    monkeypatch.setattr(cli_mod, "locate", lambda d: engine(tmp_path))
    monkeypatch.setattr(cli_mod.serve_mod, "serve", lambda *a, **kw: (proc, serve_mod.Plan(
        argv=[], server_args=[], fit=fit_mod.Fit(ctx=8, n_gpu_layers=1), ram_budget=fit_mod.GIB)))
    monkeypatch.setattr(cli_mod.serve_mod, "stop", lambda p, grace=60: stopped.append(p))
    real_write = Path.write_text

    def full_disk(self, *a, **kw):
        if self.name.endswith(".partial"):
            raise OSError(28, "No space left on device")
        return real_write(self, *a, **kw)

    monkeypatch.setattr(Path, "write_text", full_disk)
    code = cli_mod.main(["serve", "--gguf", str(tmp_path / "m.gguf"), "--ctx", "8", "--ram-gib", "1",
                         "--record-file", str(tmp_path / "record.json"), "--background"])
    assert code == 1 and stopped == [proc]
    assert not (tmp_path / "record.json").exists()


def test_a_local_checkpoint_is_converted_and_named_by_its_content(tmp_path):
    from ablator.artifacts import artifact_hashes, content_digest

    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "config.json").write_text("{}")
    (art / "model.safetensors").write_text("weights")
    seen = []

    def run(cmd):
        seen.append(cmd)
        Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    out = convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=run, echo=lambda s: None)
    source = convert_mod.read_source(out)
    assert source["repo"] == str(art.resolve())
    assert source["revision"] == content_digest(artifact_hashes(art))
    assert seen[0][2] == str(art.resolve())
    # the same content is read again; other content is another file
    assert convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=run, echo=lambda s: None) == out
    (art / "model.safetensors").write_text("other weights")
    assert convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=run, echo=lambda s: None) != out
    # another directory of the same name and content is another file, named by its own path
    twin = tmp_path / "run2" / "artifacts"
    twin.mkdir(parents=True)
    for f in art.iterdir():
        (twin / f.name).write_bytes(f.read_bytes())
    other = convert_mod.convert_local(engine(tmp_path), twin, tmp_path / "gguf", run=run, echo=lambda s: None)
    assert other.parent != out.parent and convert_mod.read_source(other)["repo"] == str(twin.resolve())
    with pytest.raises(ValueError, match="no config.json"):
        convert_mod.convert_local(engine(tmp_path), tmp_path, tmp_path / "gguf", run=run)


def test_a_failed_launch_keeps_the_record_of_the_server_already_running(tmp_path, monkeypatch):
    from ablator_plugin.llama_cpp import cli as cli_mod

    live = tmp_path / "record.json"
    live.write_text('{"engine": "llama.cpp", "server_args": "-c 8"}')
    monkeypatch.setattr(cli_mod, "locate", lambda d: engine(tmp_path))

    def taken(*a, **kw):
        raise RuntimeError("127.0.0.1:8000 is already taken")

    monkeypatch.setattr(cli_mod.serve_mod, "serve", taken)
    assert cli_mod.main(["serve", "--gguf", str(tmp_path / "m.gguf"), "--ctx", "8", "--ram-gib", "1",
                         "--record-file", str(live)]) == 1
    assert live.read_text() == '{"engine": "llama.cpp", "server_args": "-c 8"}'


def test_a_checkpoint_written_while_it_was_converted_is_not_named_by_the_digest_read_before(tmp_path):
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "config.json").write_text("{}")
    (art / "model.safetensors").write_text("weights")

    def run_while_a_save_writes(cmd):
        Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf")
        (art / "model.safetensors").write_text("newer weights")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with pytest.raises(RuntimeError, match="changed while it was converted"):
        convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=run_while_a_save_writes,
                                  echo=lambda s: None)
    assert not [p for p in (tmp_path / "gguf").rglob("*.gguf*") if not p.name.endswith(".lock")]


def test_the_record_names_the_server_process_by_its_pid_and_start(tmp_path):
    import os

    p = serve_mod.Plan(argv=[], server_args=[], fit=fit_mod.Fit(ctx=8, n_gpu_layers=1), ram_budget=fit_mod.GIB)

    class Running:
        pid = os.getpid()

    rec = p.record(engine(tmp_path), tmp_path / "m.gguf", Running())
    assert rec["process"]["pid"] == os.getpid()
    assert rec["process"]["start_ticks"] == serve_mod.process_start(os.getpid()) is not None
    fake = tmp_path / "proc" / "7"
    fake.mkdir(parents=True)
    (fake / "stat").write_text("7 (llama server) S " + " ".join(str(i) for i in range(4, 22)) + " 123456 rest\n")
    assert serve_mod.process_start(7, tmp_path / "proc") == 123456
    assert serve_mod.process_start(8, tmp_path / "proc") is None


def test_a_cached_conversion_is_not_returned_for_content_that_changed_since_the_digest(tmp_path, monkeypatch):
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "config.json").write_text("{}")
    (art / "model.safetensors").write_text("weights")

    def run(cmd):
        Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=run, echo=lambda s: None)
    # a save writes the directory between the digest and the lock: the cached file is not returned for it
    from ablator import artifacts

    real = artifacts.artifact_hashes
    calls = []

    def hashes_then_a_save(path):
        calls.append(path)
        if len(calls) == 2:
            (art / "model.safetensors").write_text("newer weights")
        return real(path)

    monkeypatch.setattr(artifacts, "artifact_hashes", hashes_then_a_save)
    with pytest.raises(RuntimeError, match="changed while it was converted"):
        convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=run, echo=lambda s: None)


def test_a_converted_file_written_after_its_conversion_is_not_returned(tmp_path):
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    out = convert_mod.convert(engine(tmp_path), "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen),
                              snapshot=snap, echo=lambda s: None)
    out.write_text("bytes from elsewhere")
    with pytest.raises(RuntimeError, match="written after its conversion"):
        convert_mod.convert(engine(tmp_path), "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen),
                            snapshot=snap, echo=lambda s: None)


def test_a_sidecar_from_before_the_file_was_named_is_read_but_not_verified(tmp_path):
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    e = engine(tmp_path)
    out = convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                              echo=lambda s: None)
    legacy = {k: v for k, v in json.loads(convert_mod.sidecar(out).read_text()).items() if k != "file"}
    convert_mod.sidecar(out).write_text(json.dumps(legacy))
    seen.clear()
    assert convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                               echo=lambda s: None) == out
    assert seen == []  # not converted again
    # the file may have been written since that sidecar, so the sidecar's checkpoint is not read as its source
    assert convert_mod.verified_source(out) is None
    assert "file" not in json.loads(convert_mod.sidecar(out).read_text())


def test_a_gguf_replaced_while_the_server_loads_is_not_recorded_and_the_server_is_stopped(tmp_path):
    g = tmp_path / "m.gguf"
    g.write_text("gguf")
    made = {"repo": "org/m", "revision": REVISION, "outtype": "bf16", "converter": {}}
    convert_mod.sidecar(g).write_text(json.dumps({**made, "file": convert_mod.fingerprint(g)}))
    proc = Proc(exits=False)

    def popen(argv, **kw):
        # another conversion lands in the file's place while the server loads the first
        g.write_text("other weights")
        convert_mod.sidecar(g).write_text(json.dumps({**made, "revision": "b" * 40,
                                                      "file": convert_mod.fingerprint(g)}))
        return proc

    with pytest.raises(RuntimeError, match="changed while llama-server loaded"):
        serve_mod.serve(engine(tmp_path), g, alias="m", ctx_per_slot=8, slots=1, ram_budget=40 * fit_mod.GIB,
                        log=tmp_path / "s.log", unit=None, run=fit_run("-c 8 -ngl 99\n"), popen=popen,
                        is_healthy=lambda h, port: True, sleep=lambda s: None,
                        is_free=lambda h, port: True, lock_dir=tmp_path, echo=lambda s: None)
    assert proc.signals == ["term"]


def test_the_record_is_written_through_a_file_of_this_launch_alone(tmp_path, monkeypatch):
    import os

    from ablator_plugin.llama_cpp import cli as cli_mod

    monkeypatch.setattr(cli_mod, "locate", lambda d: engine(tmp_path))
    monkeypatch.setattr(cli_mod.serve_mod, "serve", lambda *a, **kw: (Proc(exits=False), serve_mod.Plan(
        argv=[], server_args=["-c", "8"], fit=fit_mod.Fit(ctx=8, n_gpu_layers=1), ram_budget=fit_mod.GIB)))
    written = []
    real_write = Path.write_text
    monkeypatch.setattr(Path, "write_text", lambda self, *a, **kw: (written.append(self.name),
                                                                     real_write(self, *a, **kw))[1])
    # another launch's temporary file is left alone
    other = tmp_path / "record.json.999999.partial"
    other.write_text("another launch, still writing")
    assert cli_mod.main(["serve", "--gguf", str(tmp_path / "m.gguf"), "--ctx", "8", "--ram-gib", "1",
                         "--record-file", str(tmp_path / "record.json"), "--background"]) == 0
    assert f"record.json.{os.getpid()}.partial" in written
    assert other.read_text() == "another launch, still writing"
    assert json.loads((tmp_path / "record.json").read_text())["server_args"] == "-c 8"


def test_a_q8_0_conversion_is_another_file_named_by_its_type(tmp_path):
    """Issue #819: a host that cannot hold BF16 asks for Q8_0. It is another model, so it is another file with its
    type in the name and in the sidecar, and the BF16 file of the same revision is neither read nor replaced."""
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    e = engine(tmp_path)
    bf16 = convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                               echo=lambda s: None)
    q8 = convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                             echo=lambda s: None, outtype="q8_0")
    assert bf16.name == f"{REVISION}-BF16.gguf" and q8 == tmp_path / "gguf" / "org--model" / f"{REVISION}-Q8_0.gguf"
    assert seen[1][seen[1].index("--outtype") + 1] == "q8_0"
    assert convert_mod.read_source(q8)["outtype"] == "q8_0" and convert_mod.read_source(bf16)["outtype"] == "bf16"
    assert convert_mod.verified_source(q8) is not None and convert_mod.verified_source(bf16) is not None
    # each is read again from its own file
    seen.clear()
    assert convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                               echo=lambda s: None, outtype="q8_0") == q8
    assert seen == []
    # a file under the Q8_0 name whose sidecar names another type is not read as the Q8_0 conversion
    side = json.loads(convert_mod.sidecar(q8).read_text())
    convert_mod.sidecar(q8).write_text(json.dumps(dict(side, outtype="bf16")))
    with pytest.raises(RuntimeError, match="remove it to convert again"):
        convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                            echo=lambda s: None, outtype="q8_0")
    # a type neither the converter nor llama-quantize makes is refused before anything is read
    with pytest.raises(ValueError, match="outtype 'q2_k'"):
        convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=convert_run(seen), snapshot=snap,
                            echo=lambda s: None, outtype="q2_k")


def test_a_local_checkpoint_is_converted_to_q8_0_beside_its_bf16_file(tmp_path):
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "config.json").write_text("{}")
    (art / "model.safetensors").write_text("weights")

    def run(cmd):
        Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf " + cmd[cmd.index("--outtype") + 1])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    bf16 = convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=run, echo=lambda s: None)
    q8 = convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=run, echo=lambda s: None,
                                   outtype="q8_0")
    assert bf16.parent == q8.parent and bf16.name.endswith("-BF16.gguf") and q8.name.endswith("-Q8_0.gguf")
    assert q8.read_text() == "gguf q8_0" and convert_mod.read_source(q8)["outtype"] == "q8_0"


def test_the_cli_passes_the_type_and_keeps_bf16_by_default(tmp_path, monkeypatch):
    from ablator_plugin.llama_cpp import cli

    seen = {}
    monkeypatch.setattr(cli, "locate", lambda vendor: engine(tmp_path))
    monkeypatch.setattr(cli.convert_mod, "convert",
                        lambda e, repo, revision, out_dir, *, outtype: seen.setdefault("types", []).append(outtype)
                        or tmp_path / f"{outtype}.gguf")
    assert cli.main(["convert", "--model", "org/model", "--revision", REVISION]) == 0
    assert cli.main(["convert", "--model", "org/model", "--revision", REVISION, "--outtype", "q8_0"]) == 0
    assert seen["types"] == ["bf16", "q8_0"]
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["convert", "--outtype", "q2_k"])


def quantize_run(seen, fail=False):
    """A converter that writes its --outfile, and a llama-quantize that writes its output (argv[2])."""
    def run(cmd):
        seen.append(cmd)
        if Path(cmd[0]).name == "llama-quantize":
            if fail:
                Path(cmd[2]).write_text("half")
                return subprocess.CompletedProcess(cmd, 1, "", "")
            Path(cmd[2]).write_text(f"{cmd[3]} of {Path(cmd[1]).read_text()}")
        else:
            Path(cmd[cmd.index("--outfile") + 1]).write_text("gguf " + cmd[cmd.index("--outtype") + 1])
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def test_a_q4_k_m_file_is_quantized_from_the_bf16_file_of_the_same_revision(tmp_path):
    """Issue #826: Q4_K_M is not written by the converter. The BF16 GGUF is converted first and llama-quantize rounds
    it once to 4 bits; the sidecar names the type and the BF16 file it was made from."""
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    e = engine(tmp_path)
    q4 = convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                             echo=lambda s: None, outtype="q4_k_m")
    bf16 = tmp_path / "gguf" / "org--model" / f"{REVISION}-BF16.gguf"
    assert q4 == tmp_path / "gguf" / "org--model" / f"{REVISION}-Q4_K_M.gguf"
    assert seen[0][seen[0].index("--outtype") + 1] == "bf16"
    assert seen[1] == [str(e.program("llama-quantize")), str(bf16), seen[1][2], "Q4_K_M"]
    assert q4.read_text() == "Q4_K_M of gguf bf16" and not list(q4.parent.glob("*.partial"))
    side = convert_mod.verified_source(q4)
    assert side["outtype"] == "q4_k_m" and side["revision"] == REVISION and side["converter"] == e.describe()
    assert side["quantized_from"] == {"gguf": bf16.name, "file": convert_mod.fingerprint(bf16)}
    # read again from its own file, even once the BF16 file it came from is gone
    bf16.unlink()
    seen.clear()
    assert convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                               echo=lambda s: None, outtype="q4_k_m") == q4
    assert seen == []


def test_a_bf16_file_already_there_is_quantized_without_converting_again(tmp_path):
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    e = engine(tmp_path)
    convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                        echo=lambda s: None)
    seen.clear()
    convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                        echo=lambda s: None, outtype="q4_k_m")
    assert [Path(cmd[0]).name for cmd in seen] == ["llama-quantize"]


def test_a_failed_quantization_leaves_no_file_under_the_q4_k_m_name(tmp_path):
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    with pytest.raises(RuntimeError, match="llama-quantize exited 1"):
        convert_mod.convert(engine(tmp_path), "org/model", REVISION, tmp_path / "gguf",
                            run=quantize_run(seen, fail=True), snapshot=snap, echo=lambda s: None, outtype="q4_k_m")
    folder = tmp_path / "gguf" / "org--model"
    assert not (folder / f"{REVISION}-Q4_K_M.gguf").exists() and not list(folder.glob("*.partial"))
    assert not convert_mod.sidecar(folder / f"{REVISION}-Q4_K_M.gguf").exists()


def test_a_local_checkpoint_is_quantized_to_q4_k_m_from_its_own_bf16_file(tmp_path):
    art = tmp_path / "artifacts"
    art.mkdir()
    (art / "config.json").write_text("{}")
    (art / "model.safetensors").write_text("weights")
    seen = []
    q4 = convert_mod.convert_local(engine(tmp_path), art, tmp_path / "gguf", run=quantize_run(seen),
                                   echo=lambda s: None, outtype="q4_k_m")
    bf16 = q4.with_name(q4.name.replace("-Q4_K_M.gguf", "-BF16.gguf"))
    assert q4.name.endswith("-Q4_K_M.gguf") and bf16.exists()
    assert q4.read_text() == "Q4_K_M of gguf bf16"
    assert convert_mod.read_source(q4)["quantized_from"]["gguf"] == bf16.name
    assert convert_mod.read_source(q4)["revision"] == convert_mod.read_source(bf16)["revision"]


def test_the_cli_takes_q4_k_m(tmp_path, monkeypatch):
    from ablator_plugin.llama_cpp import cli

    seen = []
    monkeypatch.setattr(cli, "locate", lambda vendor: engine(tmp_path))
    monkeypatch.setattr(cli.convert_mod, "convert",
                        lambda e, repo, revision, out_dir, *, outtype: seen.append(outtype) or tmp_path / "x.gguf")
    assert cli.main(["convert", "--model", "org/model", "--revision", REVISION, "--outtype", "q4_k_m"]) == 0
    assert seen == ["q4_k_m"]


def test_a_bf16_file_whose_sidecar_does_not_name_it_is_not_quantized(tmp_path):
    """Review round 1: a BF16 file from before the sidecar named the file is read as unverified; a 4-bit file made
    from it would name a checkpoint nothing ties it to."""
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    e = engine(tmp_path)
    bf16 = convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                               echo=lambda s: None)
    side = json.loads(convert_mod.sidecar(bf16).read_text())
    del side["file"]
    convert_mod.sidecar(bf16).write_text(json.dumps(side))
    seen.clear()
    with pytest.raises(RuntimeError, match="not a verified BF16 conversion"):
        convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                            echo=lambda s: None, outtype="q4_k_m")
    assert seen == [] and not (bf16.parent / f"{REVISION}-Q4_K_M.gguf").exists()


def test_a_bf16_file_written_while_it_is_quantized_leaves_no_q4_k_m_file(tmp_path):
    """Review round 2: the 4-bit file is tied to the BF16 file read before llama-quantize, so a BF16 file replaced
    meanwhile leaves nothing under the Q4_K_M name."""
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    seen = []
    inner = quantize_run(seen)

    def run(cmd):
        res = inner(cmd)
        if Path(cmd[0]).name == "llama-quantize":
            Path(cmd[1]).write_text("another save, written meanwhile")
        return res

    with pytest.raises(RuntimeError, match="changed while it was quantized"):
        convert_mod.convert(engine(tmp_path), "org/model", REVISION, tmp_path / "gguf", run=run, snapshot=snap,
                            echo=lambda s: None, outtype="q4_k_m")
    folder = tmp_path / "gguf" / "org--model"
    assert not (folder / f"{REVISION}-Q4_K_M.gguf").exists() and not list(folder.glob("*.partial"))


def test_a_bf16_file_replaced_right_after_its_sidecar_is_verified_is_not_quantized(tmp_path, monkeypatch):
    """Review round 3: the 4-bit file names the BF16 file its sidecar verified, so one replaced between that check
    and llama-quantize is caught, even when it stays unchanged while it is read."""
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    seen = []
    e = engine(tmp_path)
    bf16 = convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                               echo=lambda s: None)
    verified = convert_mod.verified_source

    def then_replaced(gguf):
        have = verified(gguf)
        if gguf == bf16:
            replacement = gguf.with_name("replacement")
            replacement.write_text("unrelated weights")
            replacement.rename(gguf)
        return have

    monkeypatch.setattr(convert_mod, "verified_source", then_replaced)
    with pytest.raises(RuntimeError, match="changed while it was quantized"):
        convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                            echo=lambda s: None, outtype="q4_k_m")
    assert not (bf16.parent / f"{REVISION}-Q4_K_M.gguf").exists()


def test_a_rebuild_for_other_cards_reads_the_same_conversion(tmp_path):
    """Issue #858: the cards a build was made for do not change what the converter or llama-quantize writes, so a
    GGUF converted by the same pinned commit is read again after a rebuild for other cards. The sidecar keeps the
    build that converted it; another commit is still refused."""
    seen = []
    snap = lambda repo_id, revision: str(tmp_path / "snap")
    e = engine(tmp_path)
    q4 = convert_mod.convert(e, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                             echo=lambda s: None, outtype="q4_k_m")
    bf16 = tmp_path / "gguf" / "org--model" / f"{REVISION}-BF16.gguf"
    rebuilt = LlamaCpp(root=e.root, commit=COMMIT, gpu_archs="89")
    seen.clear()
    assert convert_mod.convert(rebuilt, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen),
                               snapshot=snap, echo=lambda s: None) == bf16
    assert convert_mod.convert(rebuilt, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen),
                               snapshot=snap, echo=lambda s: None, outtype="q4_k_m") == q4
    assert seen == [] and json.loads(convert_mod.sidecar(bf16).read_text())["converter"]["gpu_archs"] == "86"
    # A 4-bit file quantized again by the rebuilt build, from the BF16 file the first build wrote.
    q4.unlink()
    convert_mod.sidecar(q4).unlink()
    assert convert_mod.convert(rebuilt, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen),
                               snapshot=snap, echo=lambda s: None, outtype="q4_k_m") == q4
    assert json.loads(convert_mod.sidecar(q4).read_text())["converter"]["gpu_archs"] == "89"
    other = LlamaCpp(root=e.root, commit="b" * 40, gpu_archs="89")
    with pytest.raises(RuntimeError, match="remove it to convert again"):
        convert_mod.convert(other, "org/model", REVISION, tmp_path / "gguf", run=quantize_run(seen), snapshot=snap,
                            echo=lambda s: None)


def test_the_record_and_the_server_name_the_gguf_by_one_absolute_path(tmp_path, monkeypatch):
    """Issue #860: a relative --gguf is named absolute in the record and handed absolute to llama-server, so the
    server's model_path and the record's gguf are one string whatever directory reads them."""
    from types import SimpleNamespace

    from ablator_plugin.llama_cpp import cli as cli_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir()
    relative = "outputs/m.gguf"
    named = cli_mod._gguf(SimpleNamespace(gguf=relative), engine(tmp_path))
    assert named == tmp_path / relative and named.is_absolute()
    p = serve_mod.plan(engine(tmp_path), Path(relative), alias="m", ctx_per_slot=8, slots=1,
                       ram_budget=40 * fit_mod.GIB, threads=4, run=fit_run("-c 8 -ngl 99\n"))
    assert p.argv[p.argv.index("-m") + 1] == str(tmp_path / relative)
    assert p.record(engine(tmp_path), Path(relative))["gguf"] == str(tmp_path / relative)


def test_a_symlinked_gguf_keeps_its_name_and_its_sidecar(tmp_path, monkeypatch):
    """Review round 1: the symlink is named absolute but not followed, so its stem stays the default alias and its
    sidecar is read beside it."""
    from types import SimpleNamespace

    from ablator_plugin.llama_cpp import cli as cli_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "store").mkdir()
    target = tmp_path / "store" / "abc123.gguf"
    target.write_bytes(b"gguf")
    (tmp_path / "friendly.gguf").symlink_to(target)
    named = cli_mod._gguf(SimpleNamespace(gguf="friendly.gguf"), engine(tmp_path))
    assert named == tmp_path / "friendly.gguf" and named.stem == "friendly"


def test_a_parent_step_after_a_symlinked_directory_is_read_by_the_filesystem(tmp_path):
    """Review round 2: `link/../m.gguf` is the file beside the link's target, not beside the link."""
    (tmp_path / "real" / "inner").mkdir(parents=True)
    (tmp_path / "real" / "m.gguf").write_bytes(b"gguf")
    (tmp_path / "link").symlink_to(tmp_path / "real" / "inner")
    named = serve_mod.absolute(tmp_path / "link" / ".." / "m.gguf")
    assert named == (tmp_path / "real" / "m.gguf").resolve() and named.is_file()


@pytest.mark.parametrize("flags", [["--ctx", "0"], ["--ctx", "-1"], ["--slots", "0"], ["--port", "0"],
                                   ["--port", "70000"], ["--port", "-1"]])
def test_a_value_out_of_range_is_refused_by_the_parser(flags):
    """Issue #861: the flag is named in the parser, not left to a fit for a context 0 or a bind that overflows."""
    from ablator_plugin.llama_cpp import cli as cli_mod

    args = ["serve", "--gguf", "m.gguf", "--ctx", "8", *flags]
    with pytest.raises(SystemExit):
        cli_mod.build_parser().parse_args(args)


@pytest.mark.parametrize("flags, field, value", [(["--port", "1"], "port", 1), (["--port", "65535"], "port", 65535),
                                                 (["--ctx", "1"], "ctx", 1), (["--slots", "32"], "slots", 32)])
def test_the_bounds_are_read(flags, field, value):
    from ablator_plugin.llama_cpp import cli as cli_mod

    args = cli_mod.build_parser().parse_args(["serve", "--gguf", "m.gguf", "--ctx", "8", *flags])
    assert getattr(args, field) == value


def test_a_port_held_on_one_address_is_not_free_for_a_wildcard_server():
    """Issue #862: a server that listens on 0.0.0.0 needs the port on every address, so the check binds the wildcard
    itself, not loopback alone."""
    held = socket.socket()
    try:
        held.bind(("127.0.0.2", 0))
    except OSError:
        held.close()
        pytest.skip("127.0.0.2 cannot be bound on this host")
    with held:
        held.listen()
        port = held.getsockname()[1]
        assert serve_mod.port_free("127.0.0.1", port)
        assert not serve_mod.port_free("0.0.0.0", port)
        assert not serve_mod.port_free("", port)


def test_sampling_defaults_are_passed_to_the_server_in_a_fixed_order_and_only_when_given(tmp_path, monkeypatch):
    """harbor's terminus-2 sends no temperature and no max_tokens, so the server's defaults are what an agentic run is
    sampled with; the ones given are in server_args, which the record and the run name (issue #908)."""
    g = tmp_path / "m.gguf"
    monkeypatch.setattr(serve_mod.shutil, "which", lambda name: "/usr/bin/systemd-run")
    plain = serve_mod.plan(engine(tmp_path), g, alias="m", ctx_per_slot=8, slots=1, ram_budget=40 * fit_mod.GIB,
                           threads=4, unit="u", run=fit_run("-c 8 -ngl 99\n"))
    given = serve_mod.plan(engine(tmp_path), g, alias="m", ctx_per_slot=8, slots=1, ram_budget=40 * fit_mod.GIB,
                           threads=4, unit="u", run=fit_run("-c 8 -ngl 99\n"),
                           sampling={"n_predict": 32768, "presence_penalty": 1.5, "min_p": 0.0, "temp": 1.0,
                                     "top_k": None})
    assert given.server_args[:len(plain.server_args)] == plain.server_args
    assert given.server_args[len(plain.server_args):] == ["--temp", "1.0", "--min-p", "0.0",
                                                          "--presence-penalty", "1.5", "-n", "32768"]
    assert "--presence-penalty 1.5" in given.record(engine(tmp_path), g)["server_args"]
    assert given.argv[-len(given.server_args):] == given.server_args
    with pytest.raises(ValueError, match="frequency_penalty"):
        serve_mod.sampling_args({"frequency_penalty": 0.5})


def test_the_cli_hands_the_sampling_flags_to_serve(tmp_path, monkeypatch):
    from ablator_plugin.llama_cpp import cli as cli_mod

    seen = {}
    monkeypatch.setattr(cli_mod, "locate", lambda d: engine(tmp_path))

    def serve(*a, **kw):
        seen.update(kw)
        return Proc(exits=False), serve_mod.Plan(argv=[], server_args=[], fit=fit_mod.Fit(ctx=8, n_gpu_layers=1),
                                                 ram_budget=fit_mod.GIB)

    monkeypatch.setattr(cli_mod.serve_mod, "serve", serve)
    base = ["serve", "--gguf", str(tmp_path / "m.gguf"), "--ctx", "8", "--ram-gib", "1", "--background"]
    assert cli_mod.main(base + ["--temp", "1", "--top-k", "20", "--top-p", "0.95", "--min-p", "0",
                                "--presence-penalty", "1.5", "--repeat-penalty", "1", "--n-predict", "32768"]) == 0
    assert seen["sampling"] == {"temp": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 1.5,
                                "repeat_penalty": 1.0, "n_predict": 32768}
    assert cli_mod.main(base) == 0
    assert set(seen["sampling"].values()) == {None}


@pytest.mark.parametrize("flag,value", [("--temp", "-0.1"), ("--temp", "nan"), ("--top-k", "-1"), ("--top-p", "1.5"),
                                        ("--min-p", "-0.01"), ("--presence-penalty", "2.5"),
                                        ("--repeat-penalty", "inf"), ("--repeat-penalty", "0"), ("--n-predict", "0"), ("--n-predict", "-2")])
def test_a_sampling_value_out_of_range_is_refused_naming_its_flag(flag, value, capsys):
    from ablator_plugin.llama_cpp import cli as cli_mod

    with pytest.raises(SystemExit):
        cli_mod.build_parser().parse_args(["serve", "--gguf", "m.gguf", "--ctx", "8", flag, value])
    assert flag in capsys.readouterr().err
