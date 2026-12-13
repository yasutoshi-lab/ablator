"""`ablator-strata serve`: Strata's server on the plugin's build, its Python, its tokenizer and its record (issue #778).

No server, card or network runs here: the steps the plugin runs are recorded by a fake `run`, and the server is a fake
process that writes the ready file Strata's server writes once its model is loaded.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from ablator_plugin.strata import build as build_mod
from ablator_plugin.strata import cli as cli_mod
from ablator_plugin.strata import serve as serve_mod

COMMIT = "7db50583baa0cb355bcb156cd51651260c771546"


@pytest.fixture(autouse=True)
def no_signals(monkeypatch):
    # the fake servers' pids are not processes of this test: a signal goes to the fake's terminate()/kill()
    def killpg(pid, sig):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(serve_mod.llama_serve.os, "killpg", killpg)


@pytest.fixture
def made(tmp_path, monkeypatch):
    root = tmp_path / "plugin"
    term = root / "src" / "terminal"
    (term / "tools").mkdir(parents=True)
    (term / "serve").mkdir()
    (term / "requirements.txt").write_text("numpy==2.5.3\n")
    m = build_mod.StrataBuild(root=root, commit=COMMIT, patches="sha256:p", gpu_archs="86")
    monkeypatch.setattr(cli_mod.build_mod, "locate", lambda out, vendor_dir, archs=None: m)
    # uv and systemd-run are on this fake PATH
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    return m


@pytest.fixture
def hf(tmp_path):
    d = tmp_path / "hf"
    d.mkdir()
    (d / "tokenizer.json").write_text('{"model": {}}')
    (d / "chat_template.jinja").write_text("{{ messages }}")
    return d


def fake_run(seen, fail=None):
    def run(cmd, **kw):
        seen.append(cmd)
        if fail and fail in " ".join(map(str, cmd)):
            return subprocess.CompletedProcess(cmd, 1)
        if cmd[:2] == ["/usr/bin/uv", "venv"]:
            py = Path(cmd[-1]) / "bin" / "python"
            py.parent.mkdir(parents=True)
            py.write_text("")
        if len(cmd) > 2 and cmd[1] == "-c":   # the tokenizer conversion writes <base>/tokenizer/vocab.json
            out = Path(cmd[5]) / "tokenizer"
            out.mkdir(parents=True)
            (out / "vocab.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0)
    return run


class FakeServer:
    """A server that writes Strata's ready file once polled, as itself (pid 4321)."""

    def __init__(self, argv, ready_after=1, state="ready", pid=4321, ready_pid=None, **kw):
        self.argv, self.kw, self.pid, self.code = argv, kw, pid, None
        self.ready_pid = pid if ready_pid is None else ready_pid
        self.ready = Path(argv[argv.index("--ready-file") + 1])
        self.ready_after, self.state, self.signals = ready_after, state, []

    def poll(self):
        self.ready_after -= 1
        if self.ready_after <= 0 and self.code is None:
            self.ready.write_text(json.dumps({"pid": self.ready_pid, "model_state": self.state,
                                                     "instance_id": "inst-1"}))
        return self.code

    def wait(self, timeout=None):
        self.code = 0 if self.code is None else self.code
        return self.code

    def terminate(self):
        self.code = -15

    def kill(self):
        self.code = -9


def test_serve_makes_its_python_and_tokenizer_once_and_records_the_server_it_started(made, hf, tmp_path, monkeypatch):
    seen, started = [], []

    def popen(argv, **kw):
        started.append(FakeServer(argv, **kw))
        return started[-1]

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(serve_mod.llama_serve, "process_start", lambda pid: 99 if pid == 4321 else None)
    proc, plan = serve_mod.serve(made, gguf, hf, alias="base", ctx=8192, slots=2, ram_budget=40 * serve_mod.GIB,
                                 log=tmp_path / "log", port=8031, run=fake_run(seen), popen=popen,
                                 sleep=lambda s: None, is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None)
    # the venv holds Strata's pinned requirements, and the tokenizer is converted by Strata's own tool
    assert seen[0][:2] == ["/usr/bin/uv", "venv"] and seen[1][-2:] == ["-r", str(made.root / "src/terminal/requirements.txt")]
    assert seen[2][1] == "-c" and "extract_hf" in seen[2][2] and seen[2][-1] == "qwen35"
    tok = Path(plan.config["tokenizer"])
    assert (tok / "chat_template.jinja").read_text() == "{{ messages }}"
    # the server starts the plugin's engine on the GGUF with the low-RAM placement, capped in RAM, in its own session
    argv = started[0].argv
    assert argv[:2] == ["systemd-run", "--user"] and f"-pMemoryMax={40 * serve_mod.GIB}" in argv
    assert "--unit=ablator-strata-server" in argv and argv[argv.index("--port") + 1] == "8031"
    assert started[0].kw["start_new_session"] and started[0].kw["cwd"] == str(made.root / "src/terminal")
    cfg = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
    assert cfg["exe"] == str(made.program()) and cfg["args"] == ["--model", str(gguf), "--max-context", "8192"]
    assert cfg["env"] == {"STRATA_Q36_LOW_RAM": "1"} and cfg["model_name"] == "base" and cfg["parallel"] == 2
    assert cfg["arch"] == "qwen35moe"   # the server reads the model's sampling defaults by it
    rec = plan.record(made, gguf, proc.pid)
    assert rec["engine"] == "strata" and rec["commit"] == COMMIT and rec["patches"] == "sha256:p"
    assert rec["process"] == {"pid": 4321, "start_ticks": 99} and rec["tokenizer"] == serve_mod.tokenizer_digest(hf)
    assert rec["instance_id"] == "inst-1"
    assert rec["server_args"] == "--alias base --host 127.0.0.1 --port 8031 --ctx 8192 --parallel 2"
    assert rec["source"] is None   # a GGUF with no sidecar names no checkpoint

    # the server runs in the clone's terminal/ folder: what it is handed is absolute, whatever the caller named
    rel = build_mod.StrataBuild(root=Path(os.path.relpath(made.root)), commit=COMMIT, patches="sha256:p", gpu_archs="86")
    seen.clear()
    _, p2 = serve_mod.serve(rel, Path(os.path.relpath(gguf)), Path(os.path.relpath(hf)), alias="base", ctx=8192,
                            slots=1, ram_budget=None, log=Path(os.path.relpath(tmp_path / "log")), port=8031, unit=None,
                            run=fake_run(seen), popen=popen, sleep=lambda s: None, is_free=lambda h, p: True,
                            lock_dir=tmp_path, echo=lambda s: None)
    argv = started[-1].argv
    assert all(Path(x).is_absolute() for x in (argv[0], argv[1], argv[argv.index("--config") + 1],
                                               argv[argv.index("--ready-file") + 1], p2.config["exe"],
                                               p2.config["tokenizer"], p2.config["args"][1], started[-1].kw["cwd"]))
    # a second start reads the venv and the tokenizer it made; a changed tokenizer is converted again
    seen.clear()
    serve_mod.serve(made, gguf, hf, alias="base", ctx=8192, slots=1, ram_budget=None, log=tmp_path / "log",
                    port=8031, unit=None, run=fake_run(seen), popen=popen, sleep=lambda s: None,
                    is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None)
    assert seen == [] and started[1].argv[0] == str(made.root / "venv/bin/python")
    (hf / "chat_template.jinja").write_text("{{ other }}")
    serve_mod.serve(made, gguf, hf, alias="base", ctx=8192, slots=1, ram_budget=None, log=tmp_path / "log",
                    port=8031, unit=None, run=fake_run(seen), popen=popen, sleep=lambda s: None,
                    is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None)
    assert len(seen) == 1 and seen[0][1] == "-c"
    # another build (pin or patches) converts again: the converter is the clone's
    seen.clear()
    other = build_mod.StrataBuild(root=made.root, commit=COMMIT, patches="sha256:q", gpu_archs="86")
    serve_mod.serve(other, gguf, hf, alias="base", ctx=8192, slots=1, ram_budget=None, log=tmp_path / "log",
                    port=8031, unit=None, run=fake_run(seen), popen=popen, sleep=lambda s: None,
                    is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None)
    assert len(seen) == 1 and seen[0][1] == "-c"
    # tokenizer_config.json (read by the conversion for the EOS token) is part of what a conversion is made from
    seen.clear()
    (hf / "tokenizer_config.json").write_text('{"eos_token": "<|im_end|>"}')
    serve_mod.serve(made, gguf, hf, alias="base", ctx=8192, slots=1, ram_budget=None, log=tmp_path / "log",
                    port=8031, unit=None, run=fake_run(seen), popen=popen, sleep=lambda s: None,
                    is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None)
    assert len(seen) == 1 and seen[0][1] == "-c"
    # a GGUF written while the server loaded (no sidecar to tell it by) is refused, and the server stopped

    def popen_rewrite(argv, **kw):
        gguf.write_bytes(b"GGUF-other-weights")
        return popen(argv, **kw)

    with pytest.raises(RuntimeError, match="changed while"):
        serve_mod.serve(made, gguf, hf, alias="base", ctx=8192, slots=1, ram_budget=None, log=tmp_path / "log",
                        port=8031, unit=None, run=fake_run([]), popen=popen_rewrite, sleep=lambda s: None,
                        is_free=lambda h, p: True, lock_dir=tmp_path, echo=lambda s: None)
    assert started[-1].code == -15


def test_a_server_that_does_not_come_up_or_a_taken_port_is_refused(made, hf, tmp_path):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    common = {"alias": "base", "ctx": 4096, "slots": 1, "ram_budget": None, "log": tmp_path / "log", "unit": None,
                  "run": fake_run([]), "sleep": lambda s: None, "lock_dir": tmp_path, "echo": lambda s: None}
    with pytest.raises(RuntimeError, match="already taken"):
        serve_mod.serve(made, gguf, hf, is_free=lambda h, p: False, popen=FakeServer, **common)
    # a ready file another process wrote (a stale pid) or one whose model never loads is not this server's
    servers = []

    def popen(argv, **kw):
        servers.append(FakeServer(argv, state="loading", **kw))
        return servers[-1]

    assert serve_mod.start(serve_mod.plan(made, Path("py"), gguf, Path("tok"), alias="b", ctx=1, slots=1, host="h",
                                          port=1, ram_budget=None, unit=None, workdir=tmp_path / "w", tok_digest="x"),
                           cwd=tmp_path, log=tmp_path / "log", timeout=6, popen=popen, sleep=lambda s: None) is None
    assert servers[0].code == -15   # stopped, not left loading
    servers.clear()

    def popen_other(argv, **kw):
        # the ready file names pid 1, another process than the one started
        servers.append(FakeServer(argv, ready_pid=1, **kw))
        return servers[-1]

    assert serve_mod.start(serve_mod.plan(made, Path("py"), gguf, Path("tok"), alias="b", ctx=1, slots=1, host="h",
                                          port=1, ram_budget=None, unit=None, workdir=tmp_path / "w", tok_digest="x"),
                           cwd=tmp_path, log=tmp_path / "log", timeout=6, popen=popen_other,
                           sleep=lambda s: None) is None


def test_a_failed_venv_or_tokenizer_step_leaves_nothing_read_as_made(made, hf):
    with pytest.raises(RuntimeError, match="Python environment"):
        serve_mod.runtime(made, run=fake_run([], fail="pip install"), echo=lambda s: None)
    assert not (made.root / "venv").exists()
    py = serve_mod.runtime(made, run=fake_run([]), echo=lambda s: None)
    with pytest.raises(RuntimeError, match="could not be converted"):
        serve_mod.tokenizer(made, py, hf, run=fake_run([], fail="extract_hf"))
    assert not any((made.root / "tokenizers").iterdir())
    (hf / "chat_template.jinja").unlink()
    with pytest.raises(RuntimeError, match="no chat_template.jinja"):
        serve_mod.tokenizer(made, py, hf, run=fake_run([]))


def test_the_tokenizer_defaults_to_the_checkpoint_the_gguf_was_converted_from(tmp_path, monkeypatch):
    import argparse

    gguf = tmp_path / "m.gguf"
    called = []
    monkeypatch.setattr("ablator_plugin.llama_cpp.convert.verified_source",
                        lambda g: {"repo": "org/m", "revision": "a" * 40})

    def download(repo, revision, allow_patterns):
        called.append((repo, revision, allow_patterns))
        return str(tmp_path / "snap")

    args = argparse.Namespace(tokenizer_dir=None)
    assert cli_mod.tokenizer_dir(args, gguf, download=download) == tmp_path / "snap"
    assert called == [("org/m", "a" * 40, ["tokenizer.json", "chat_template.jinja", "tokenizer_config.json"])]
    # a GGUF with no verified sidecar names no checkpoint: the folder has to be named
    monkeypatch.setattr("ablator_plugin.llama_cpp.convert.verified_source", lambda g: None)
    with pytest.raises(RuntimeError, match="--tokenizer-dir"):
        cli_mod.tokenizer_dir(args, gguf, download=download)
    assert cli_mod.tokenizer_dir(argparse.Namespace(tokenizer_dir="x"), gguf) == Path("x")
    # a local checkpoint's sidecar names its folder and a content digest: the folder is read, nothing downloaded,
    # while it still holds that content; a folder edited since is refused
    from ablator.artifacts import artifact_hashes, content_digest

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "tokenizer.json").write_text("{}")
    digest = content_digest(artifact_hashes(ckpt))
    monkeypatch.setattr("ablator_plugin.llama_cpp.convert.verified_source",
                        lambda g: {"repo": str(ckpt), "revision": digest})
    called.clear()
    assert cli_mod.tokenizer_dir(args, gguf, download=download) == ckpt and called == []
    (ckpt / "tokenizer.json").write_text('{"edited": 1}')
    with pytest.raises(RuntimeError, match="no longer holds"):
        cli_mod.tokenizer_dir(args, gguf, download=download)


def test_a_port_the_system_would_pick_is_refused():
    # the record names the port it was started on, so the port has to be one the caller named
    for port in ("0", "65536"):
        with pytest.raises(SystemExit):
            cli_mod.build_parser().parse_args(["serve", "--gguf", "m.gguf", "--port", port])


def test_the_venv_and_tokenizer_are_made_under_a_lock_the_build_shares(made, hf, tmp_path, monkeypatch):
    # a start that finds the build's setup lock held waits for it before it reads or makes the venv
    import fcntl

    held = []
    real = fcntl.flock

    def flock(f, op):
        if str(getattr(f, "name", "")).endswith(".serve-setup.lock"):
            held.append(op)
        return real(f, op)

    monkeypatch.setattr(serve_mod.fcntl, "flock", flock)
    order = []
    monkeypatch.setattr(serve_mod, "runtime", lambda engine, **kw: order.append(("runtime", list(held))) or Path("py"))
    monkeypatch.setattr(serve_mod, "tokenizer",
                        lambda *a, **kw: order.append(("tokenizer", list(held))) or (Path("t"), "d"))
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    serve_mod.serve(made, gguf, hf, alias="b", ctx=8, slots=1, ram_budget=None, log=tmp_path / "log", unit=None,
                    run=fake_run([]), popen=FakeServer, sleep=lambda s: None, is_free=lambda h, p: True,
                    lock_dir=tmp_path, echo=lambda s: None)
    assert order == [("runtime", [fcntl.LOCK_EX]), ("tokenizer", [fcntl.LOCK_EX])]


def test_more_slots_than_the_engine_keeps_are_refused():
    # strata-q36 keeps at most 8 sessions, so a larger count would be recorded but not run
    assert cli_mod.build_parser().parse_args(["serve", "--gguf", "m.gguf", "--parallel", "8"]).parallel == 8
    for n in ("0", "9"):
        with pytest.raises(SystemExit):
            cli_mod.build_parser().parse_args(["serve", "--gguf", "m.gguf", "--parallel", n])


def test_a_tokenizer_written_while_it_was_converted_is_refused(made, hf):
    py = serve_mod.runtime(made, run=fake_run([]), echo=lambda s: None)
    inner = fake_run([])

    def run(cmd, **kw):
        result = inner(cmd, **kw)
        if cmd[1] == "-c":
            (hf / "tokenizer.json").write_text('{"model": {"edited": 1}}')
        return result

    with pytest.raises(RuntimeError, match="changed while it was converted"):
        serve_mod.tokenizer(made, py, hf, run=run)
    assert not any((made.root / "tokenizers").iterdir())
    # unchanged, the conversion and the digest it names are of the same files
    out, digest = serve_mod.tokenizer(made, py, hf, run=inner)
    assert digest == serve_mod.tokenizer_digest(hf) and (out / "vocab.json").is_file()


def test_a_gguf_replaced_after_its_tokenizer_was_chosen_is_refused(made, hf, tmp_path):
    from ablator_plugin.llama_cpp.convert import fingerprint, verified_source

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    chosen = (verified_source(gguf), fingerprint(gguf))
    gguf.write_bytes(b"GGUF-of-another-checkpoint")   # replaced between choosing the tokenizer and the start
    servers = []

    def popen(argv, **kw):
        servers.append(FakeServer(argv, **kw))
        return servers[-1]

    with pytest.raises(RuntimeError, match="changed while"):
        serve_mod.serve(made, gguf, hf, alias="b", ctx=8, slots=1, ram_budget=None, log=tmp_path / "log", unit=None,
                        run=fake_run([]), popen=popen, sleep=lambda s: None, is_free=lambda h, p: True,
                        lock_dir=tmp_path, echo=lambda s: None, chosen=chosen)
    assert servers[0].code == -15
