"""Tests for `--eval-profile` / `--thinking-mode` in `ablator-llama-cpp serve` (issue #922)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from ablator_plugin.llama_cpp import cli as cli_mod
from ablator_plugin.llama_cpp import convert as convert_mod
from ablator_plugin.llama_cpp import fit as fit_mod
from ablator_plugin.llama_cpp import serve as serve_mod
from ablator_plugin.llama_cpp.engine import LlamaCpp

COMMIT = "a" * 40
REVISION = "b" * 40
QWEN36_MODEL = "Qwen/Qwen3.6-35B-A3B"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
QWEN36_PRESET = PROJECT_ROOT / "configs" / "profiles" / "qwen3.6-35b-a3b.yaml"


class _DummyProc:
    pid = 4242

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0


def _engine(tmp_path: Path) -> LlamaCpp:
    return LlamaCpp(root=tmp_path / "llama.cpp", commit=COMMIT, gpu_archs="86")


def test_llama_cpp_serve_reads_qwen36_preset_sampling_and_records_provenance(tmp_path, monkeypatch):
    seen: dict = {}
    gguf = tmp_path / "qwen36.gguf"
    gguf.write_bytes(b"gguf-bytes")
    # Write a verified sidecar pointing at Qwen/Qwen3.6-35B-A3B so preset matches even without --model.
    eng = _engine(tmp_path)
    convert_mod.sidecar(gguf).write_text(
        json.dumps({
            "repo": QWEN36_MODEL,
            "revision": REVISION,
            "outtype": "bf16",
            "converter": eng.describe(),
            "file": convert_mod.fingerprint(gguf),
        }),
        encoding="utf-8",
    )
    # Local HF cache provides generation_config.json EOS tokens (Layer 4).
    cache_root = tmp_path / "hf-hub-cache"
    snap = cache_root / "models--Qwen--Qwen3.6-35B-A3B" / "snapshots" / REVISION
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}), encoding="utf-8")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_root))
    monkeypatch.setattr(cli_mod, "locate", lambda _d: eng)

    def fake_serve(engine, g, **kw):
        seen.update(kw)
        p = serve_mod.Plan(
            argv=["llama-server"],
            server_args=[
                "--host", kw["host"], "--port", str(kw["port"]),
                *serve_mod.chat_template_kwargs_args(kw.get("chat_template_kwargs")),
                *serve_mod.sampling_args(kw["sampling"]),
            ],
            fit=fit_mod.Fit(ctx=kw["ctx_per_slot"], n_gpu_layers=42),
            ram_budget=kw["ram_budget"],
            eval_profile=kw.get("eval_profile"),
            chat_template_kwargs=kw.get("chat_template_kwargs"),
        )
        return _DummyProc(), p

    monkeypatch.setattr(cli_mod.serve_mod, "serve", fake_serve)

    rec_path = tmp_path / "server_on.json"
    rc = cli_mod.main([
        "serve",
        "--gguf", str(gguf),
        "--ram-gib", "1",
        "--background",
        "--record-file", str(rec_path),
        "--eval-profile", "auto",
        "--thinking-mode", "on",
    ])
    assert rc == 0
    assert seen["ctx_per_slot"] == 262144
    assert seen["sampling"] == {
        "temp": 1.0,
        "top_k": 20,
        "top_p": 0.95,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
        "n_predict": 32768,
    }
    assert seen["chat_template_kwargs"] == {"enable_thinking": True}
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert "--chat-template-kwargs" in rec["server_args"]
    assert '{"enable_thinking":true}' in rec["server_args"]
    prof = rec["eval_profile"]
    assert prof["thinking_mode"] == "on"
    assert prof["values"]["context_length"] == 262144
    assert prof["values"]["eos_tokens"] == [151645, 151643]
    assert prof["sources"]["context_length"]["source"] == "preset"
    assert prof["sources"]["sampling"]["temperature"]["source"] == "preset"
    assert prof["sources"]["eos_tokens"]["source"] == "config"

    # thinking-mode off selects thinking_off sampling, while explicit CLI flags take precedence!
    seen.clear()
    rec_off = tmp_path / "server_off.json"
    rc_off = cli_mod.main([
        "serve",
        "--gguf", str(gguf),
        "--ctx", "32768",
        "--temp", "0.6",
        "--n-predict", "4096",
        "--ram-gib", "1",
        "--background",
        "--record-file", str(rec_off),
        "--eval-profile", str(QWEN36_PRESET),
        "--thinking-mode", "off",
    ])
    assert rc_off == 0
    assert seen["ctx_per_slot"] == 32768
    assert seen["sampling"] == {
        "temp": 0.6,
        "top_k": 20,
        "top_p": 0.80,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repeat_penalty": 1.0,
        "n_predict": 4096,
    }
    assert seen["chat_template_kwargs"] == {"enable_thinking": False}
    rec_off_data = json.loads(rec_off.read_text(encoding="utf-8"))
    assert "--chat-template-kwargs" in rec_off_data["server_args"]
    assert '{"enable_thinking":false}' in rec_off_data["server_args"]
    prof_off = rec_off_data["eval_profile"]
    assert prof_off["sources"]["context_length"]["source"] == "explicit"
    assert prof_off["sources"]["sampling"]["temperature"]["source"] == "explicit"
    assert prof_off["sources"]["max_new_tokens"]["source"] == "explicit"
    assert prof_off["sources"]["sampling"]["top_p"]["source"] == "file"


def test_llama_cpp_serve_preserves_explicit_unlimited_n_predict(tmp_path, monkeypatch):
    seen: dict = {}
    eng = _engine(tmp_path)
    monkeypatch.setattr(cli_mod, "locate", lambda _d: eng)

    def fake_serve(engine, g, **kw):
        seen.update(kw)
        p = serve_mod.Plan(
            argv=["llama-server"],
            server_args=serve_mod.sampling_args(kw["sampling"]),
            fit=fit_mod.Fit(ctx=kw["ctx_per_slot"], n_gpu_layers=1),
            ram_budget=kw["ram_budget"],
            eval_profile=kw.get("eval_profile"),
        )
        return _DummyProc(), p

    monkeypatch.setattr(cli_mod.serve_mod, "serve", fake_serve)
    rc = cli_mod.main([
        "serve",
        "--gguf", str(tmp_path / "m.gguf"),
        "--ctx", "8192",
        "--n-predict", "-1",
        "--ram-gib", "1",
        "--background",
        "--eval-profile", str(QWEN36_PRESET),
        "--thinking-mode", "on",
    ])
    assert rc == 0
    assert seen["sampling"]["n_predict"] == -1
    assert seen["eval_profile"]["values"]["max_new_tokens"] is None
    assert seen["eval_profile"]["sources"]["max_new_tokens"]["source"] == "explicit"


def test_llama_cpp_serve_refuses_missing_sampling_before_locating_engine(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli_mod, "locate", lambda _d: pytest.fail("locate must not run on missing sampling"))
    rc = cli_mod.main([
        "serve",
        "--gguf", str(tmp_path / "unknown.gguf"),
        "--ctx", "4096",
        "--thinking-mode", "on",
    ])
    assert rc == 1
    assert "--eval-profile" in capsys.readouterr().err


def test_llama_cpp_serve_requires_ctx_without_eval_profile(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli_mod, "locate", lambda _d: pytest.fail("locate must not run without --ctx"))
    rc = cli_mod.main(["serve", "--gguf", str(tmp_path / "m.gguf")])
    assert rc == 1
    assert "--ctx" in capsys.readouterr().err


def test_llama_cpp_serve_eval_profile_without_thinking_mode_does_not_guess_sampling(tmp_path, monkeypatch):
    seen: dict = {}
    eng = _engine(tmp_path)
    monkeypatch.setattr(cli_mod, "locate", lambda _d: eng)

    def fake_serve(engine, g, **kw):
        seen.update(kw)
        p = serve_mod.Plan(
            argv=["llama-server"],
            server_args=serve_mod.sampling_args(kw["sampling"]),
            fit=fit_mod.Fit(ctx=kw["ctx_per_slot"], n_gpu_layers=1),
            ram_budget=kw["ram_budget"],
            eval_profile=kw.get("eval_profile"),
        )
        return _DummyProc(), p

    monkeypatch.setattr(cli_mod.serve_mod, "serve", fake_serve)
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        yaml.safe_dump({"context_length": 65536, "max_new_tokens": 8192}),
        encoding="utf-8",
    )
    rc = cli_mod.main([
        "serve",
        "--gguf", str(tmp_path / "m.gguf"),
        "--ram-gib", "1",
        "--background",
        "--eval-profile", str(custom),
    ])
    assert rc == 0
    assert seen["ctx_per_slot"] == 65536
    assert seen["sampling"] == {
        "temp": None,
        "top_k": None,
        "top_p": None,
        "min_p": None,
        "presence_penalty": None,
        "repeat_penalty": None,
        "n_predict": 8192,
    }
    assert seen["eval_profile"]["sources"]["context_length"]["source"] == "file"
    assert seen["eval_profile"]["sources"]["max_new_tokens"]["source"] == "file"


def test_llama_cpp_serve_refuses_unenforceable_custom_eos_tokens(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli_mod, "locate", lambda _d: pytest.fail("locate must not run on custom eos_tokens"))
    custom = tmp_path / "custom_eos.yaml"
    custom.write_text(
        yaml.safe_dump({
            "context_length": 8192,
            "max_new_tokens": 2048,
            "sampling": {"thinking_on": {"temperature": 0.6}},
            "eos_tokens": [151645, 999999],
        }),
        encoding="utf-8",
    )
    rc = cli_mod.main([
        "serve",
        "--gguf", str(tmp_path / "m.gguf"),
        "--eval-profile", str(custom),
        "--thinking-mode", "on",
    ])
    assert rc == 1
    assert "cannot enforce custom eval_profile eos_tokens" in capsys.readouterr().err


def test_llama_cpp_plan_emits_chat_template_kwargs_and_cli_override_wins(tmp_path, monkeypatch):
    g = tmp_path / "m.gguf"
    eng = _engine(tmp_path)
    p = serve_mod.plan(
        eng,
        g,
        alias="m",
        ctx_per_slot=8,
        slots=1,
        ram_budget=40 * fit_mod.GIB,
        threads=4,
        unit=None,
        run=lambda cmd, **_k: type("R", (), {"returncode": 0, "stdout": "Host 100 0 0\n" if "-fitp" in cmd else "-c 8 -ngl 99\n", "stderr": ""})(),
        sampling={"temp": 0.7, "n_predict": 32768},
        chat_template_kwargs={"enable_thinking": False},
    )
    assert "--chat-template-kwargs" in p.server_args
    idx = p.server_args.index("--chat-template-kwargs")
    assert p.server_args[idx + 1] == '{"enable_thinking":false}'
    assert p.argv[-len(p.server_args):] == p.server_args

    # Explicit --chat-template-kwargs overrides profile thinking_toggle with source="explicit".
    seen: dict = {}
    monkeypatch.setattr(cli_mod, "locate", lambda _d: eng)

    def fake_serve(engine, gguf, **kw):
        seen.update(kw)
        return _DummyProc(), serve_mod.Plan(
            argv=["llama-server"],
            server_args=serve_mod.chat_template_kwargs_args(kw.get("chat_template_kwargs")),
            fit=fit_mod.Fit(ctx=kw["ctx_per_slot"], n_gpu_layers=1),
            ram_budget=kw["ram_budget"],
            eval_profile=kw.get("eval_profile"),
            chat_template_kwargs=kw.get("chat_template_kwargs"),
        )

    monkeypatch.setattr(cli_mod.serve_mod, "serve", fake_serve)
    rc = cli_mod.main([
        "serve",
        "--gguf", str(g),
        "--ram-gib", "1",
        "--background",
        "--eval-profile", str(QWEN36_PRESET),
        "--thinking-mode", "off",
        "--chat-template-kwargs", '{"enable_thinking": true}',
    ])
    assert rc == 0
    assert seen["chat_template_kwargs"] == {"enable_thinking": True}
    assert seen["eval_profile"]["sources"]["thinking_toggle"]["source"] == "explicit"
