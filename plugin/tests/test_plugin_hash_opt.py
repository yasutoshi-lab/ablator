"""Regression tests for issue #1078: local conversion digest reuse, tokenizer-only strata check, backoff polling."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pytest

from ablator_plugin.llama_cpp import convert as convert_mod
from ablator_plugin.llama_cpp import serve as serve_mod
from ablator_plugin.llama_cpp.engine import LlamaCpp
from ablator_plugin.strata import cli as strata_cli


def _fake_engine(tmp_path: Path) -> LlamaCpp:
    return LlamaCpp(root=tmp_path / "llama.cpp", commit="a" * 40, gpu_archs="86")


def test_convert_local_q4_k_m_reuses_digest_and_records_tokenizer_digest(tmp_path: Path, monkeypatch):
    art = tmp_path / "ckpt"
    art.mkdir()
    (art / "config.json").write_text('{"model_type": "llama"}\n')
    (art / "tokenizer.json").write_text('{"version": "1.0"}\n')
    (art / "model.safetensors").write_bytes(b"fake-weights" * 10)

    from ablator import artifacts

    calls: list[Path] = []
    real_hashes = artifacts.artifact_hashes

    def tracked(path):
        calls.append(Path(path))
        return real_hashes(path)

    monkeypatch.setattr(artifacts, "artifact_hashes", tracked)

    def run(cmd):
        if "convert_hf_to_gguf.py" in cmd[1]:
            out = Path(cmd[cmd.index("--outfile") + 1])
        else:
            out = Path(cmd[2])
        out.write_bytes(b"gguf-bytes")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    gguf = convert_mod.convert_local(_fake_engine(tmp_path), art, tmp_path / "gguf", run=run,
                                     echo=lambda s: None, outtype="q4_k_m")
    # Previously q4_k_m hashed the directory 4 times (2x in q4_k_m + 2x in recursive base()).
    # Passing _precomputed into base() eliminates the recursive pre-lock hash.
    assert len(calls) <= 3
    sc = convert_mod.read_source(gguf)
    assert sc is not None and "tokenizer_digest" in sc

    # strata tokenizer_dir verifies only tokenizer files when tokenizer_digest is recorded.
    calls.clear()
    args = argparse.Namespace(tokenizer_dir=None)
    assert strata_cli.tokenizer_dir(args, gguf) == art.resolve()
    assert calls == []

    # Mutating tokenizer.json invalidates tokenizer_digest.
    (art / "tokenizer.json").write_text('{"version": "2.0"}\n')
    with pytest.raises(RuntimeError, match="no longer holds"):
        strata_cli.tokenizer_dir(args, gguf)


def test_serve_start_uses_short_initial_backoff(tmp_path: Path):
    sleeps: list[float] = []
    checks = {"n": 0}

    class FakeProc:
        def poll(self):
            return None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def is_healthy(h, p):
        checks["n"] += 1
        return checks["n"] >= 3

    class FakePlan:
        argv = ["llama-server"]

    proc = serve_mod.start(FakePlan(), host="127.0.0.1", port=8080, log=tmp_path / "log", timeout=10.0,
                           popen=lambda *a, **kw: FakeProc(), is_healthy=is_healthy, sleep=sleeps.append)
    assert proc is not None
    assert sleeps == [0.25, 0.5]
