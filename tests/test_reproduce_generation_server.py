"""A reproduction does not put back the generation server or the shell command that stops it (issue #961).

No test loads a model or runs a command: each builds a manifest by hand and reads the plan `reproduce.resolve`
makes from it.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import reproduce as reproduce_mod
from ablator.cli import build_parser

RECORDED = {"generation_server": "http://u:p@h:8000/?key=s",
            "generation_server_model": "served-id",
            "generation_server_release": "touch /tmp/pwned",
            "generation_server_release_timeout": 300,
            "generation_server_trust_model": True,
            "judge_language": "ja"}


def manifest() -> dict:
    return {"model": "m", "events": [{"event": "extract", "status": "ok",
                                      "details": {"call_flags": dict(RECORDED)}}]}


def used_by_extract() -> dict:
    ns = build_parser().parse_args(["extract", "--model", "m", "--run-dir", "/tmp/unused"])
    return {f: v for f, v in vars(ns).items() if f not in ("fn", "config", "command", "run_dir")}


def test_the_recorded_server_and_release_command_are_not_read_as_inputs():
    for field in reproduce_mod.NAMED_BY_THE_REPRODUCING_CALL:
        value, _, kind = reproduce_mod.read_field(manifest(), "extract", field)
        assert kind != "input" and value is reproduce_mod.UNSET, field
    # The other flags the call recorded are still put back.
    assert reproduce_mod.read_field(manifest(), "extract", "judge_language")[2] == "input"


def test_the_plan_runs_the_parser_default_unless_the_reproducing_call_names_them():
    extract_fields = used_by_extract()
    plan = reproduce_mod.resolve(manifest(), "extract", {"model": "m"}, extract_fields)
    for field in reproduce_mod.NAMED_BY_THE_REPRODUCING_CALL:
        assert field not in plan["values"]
        if field in extract_fields:
            assert field in plan["read_the_parser_default"]
    assert plan["values"]["judge_language"]["value"] == "ja"

    caller = {"model": "m", "generation_server": "http://localhost:9000",
              "generation_server_release": "echo stop"}
    plan = reproduce_mod.resolve(manifest(), "extract", caller, used_by_extract())
    assert plan["values"]["generation_server"] == {"value": "http://localhost:9000", "named_by": "the call"}
    assert plan["values"]["generation_server_release"]["value"] == "echo stop"
    # The id the recorded server listed is not put back: the server this call names lists its own.
    assert "generation_server_model" in plan["read_the_parser_default"]
    assert "generation_server_release_timeout" in plan["read_the_parser_default"]


def test_the_reproduce_call_takes_the_server_flags():
    ns = build_parser().parse_args(["reproduce", "--run-dir", "r", "--generation-server", "http://localhost:9000",
                                    "--generation-server-model", "other-id",
                                    "--generation-server-release", "echo stop",
                                    "--generation-server-release-timeout", "5"])
    assert ns.generation_server == "http://localhost:9000" and ns.generation_server_model == "other-id"
    assert ns.generation_server_release == "echo stop" and ns.generation_server_release_timeout == 5.0
    ns = build_parser().parse_args(["reproduce", "--run-dir", "r"])
    assert ns.generation_server is None and ns.generation_server_release is None
