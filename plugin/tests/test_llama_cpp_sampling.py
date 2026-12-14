"""Sampling defaults named to `ablator-llama-cpp serve` reach the server by its own flags and stay in the record's
server_args; a default not named is left to the server (issue #909). Nothing reads a card or starts a server."""
from __future__ import annotations

import json
import subprocess

import pytest
from ablator_plugin.llama_cpp import cli as cli_mod
from ablator_plugin.llama_cpp import fit as fit_mod
from ablator_plugin.llama_cpp import serve as serve_mod
from ablator_plugin.llama_cpp.engine import LlamaCpp

CARD = {"temp": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0,
        "predict": 32768}


def _engine(tmp_path) -> LlamaCpp:
    return LlamaCpp(root=tmp_path / "llama.cpp", commit="a" * 40, gpu_archs="86")


def _fit(cmd, **kw):
    return subprocess.CompletedProcess(cmd, 0, "Host 1 0 0\n" if "-fitp" in cmd else "-c 8 -ngl 99\n", "")


def _plan(tmp_path, sampling):
    return serve_mod.plan(_engine(tmp_path), tmp_path / "m.gguf", alias="m", ctx_per_slot=8, slots=1,
                          ram_budget=40 * fit_mod.GIB, threads=4, run=_fit, sampling=sampling)


def _flag(args, flag):
    return args[args.index(flag) + 1]


def test_each_default_named_reaches_the_server_and_the_record(tmp_path):
    p = _plan(tmp_path, CARD)
    for flag, value in (("--temp", "1.0"), ("--top-k", "20"), ("--top-p", "0.95"), ("--min-p", "0.0"),
                        ("--presence-penalty", "1.5"), ("--repeat-penalty", "1.0"), ("-n", "32768")):
        assert _flag(p.server_args, flag) == value and _flag(p.argv, flag) == value
    recorded = p.record(_engine(tmp_path), tmp_path / "m.gguf")["server_args"]
    assert "--presence-penalty 1.5" in recorded and "-n 32768" in recorded


def test_a_default_not_named_is_left_to_the_server(tmp_path):
    args = _plan(tmp_path, {"presence_penalty": 1.5}).server_args
    assert _flag(args, "--presence-penalty") == "1.5"
    assert not {"--temp", "--top-k", "--top-p", "--min-p", "--repeat-penalty", "-n"} & set(args)
    assert not {"--temp", "--presence-penalty"} & set(_plan(tmp_path, None).server_args)


def test_an_unknown_default_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown sampling default"):
        _plan(tmp_path, {"mirostat": 2})


def test_the_cli_hands_the_defaults_named_to_the_server(tmp_path, monkeypatch, capsys):
    seen = {}

    def serve(*a, **kw):
        seen.update(kw)
        raise RuntimeError("stop here")

    monkeypatch.setattr(cli_mod, "locate", lambda d: _engine(tmp_path))
    monkeypatch.setattr(cli_mod.serve_mod, "serve", serve)
    cli_mod.main(["serve", "--gguf", str(tmp_path / "m.gguf"), "--ctx", "8", "--ram-gib", "1",
                  "--temp", "1.0", "--top-k", "20", "--top-p", "0.95", "--min-p", "0", "--presence-penalty", "1.5",
                  "--repeat-penalty", "1.0", "--predict", "32768"])
    assert seen["sampling"] == CARD
    cli_mod.main(["serve", "--gguf", str(tmp_path / "m.gguf"), "--ctx", "8", "--ram-gib", "1"])
    assert seen["sampling"] == {}


@pytest.mark.parametrize(("flag", "value"), [("--top-p", "1.5"), ("--min-p", "-0.1"), ("--temp", "-1"),
                                             ("--top-k", "-1"), ("--predict", "0"), ("--predict", "-2"),
                                             ("--temp", "nan"), ("--temp", "inf"), ("--top-p", "nan"),
                                             ("--repeat-penalty", "0"), ("--repeat-penalty", "inf"),
                                             ("--presence-penalty", "nan"), ("--presence-penalty", "-inf")])
def test_a_default_out_of_range_is_refused_naming_its_flag(tmp_path, flag, value, capsys):
    with pytest.raises(SystemExit):
        cli_mod.build_parser().parse_args(["serve", "--gguf", "m.gguf", "--ctx", "8", flag, value])
    assert flag in capsys.readouterr().err
