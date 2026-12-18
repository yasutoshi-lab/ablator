"""The flags a call records keep a URL without the credentials written into it (issue #969)."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import reproduce as reproduce_mod
from ablator.cli import build_parser


def test_the_generation_server_url_is_recorded_without_credentials():
    ns = build_parser().parse_args(["extract", "--model", "m", "--run-dir", "/tmp/unused", "--generation-server",
                                    "http://alice:s3cret@gpu-host:8000/v1?api_key=sk-XYZ#frag"])
    flags = reproduce_mod.call_flags(ns)
    assert flags["generation_server"] == "http://gpu-host:8000/v1"
    dumped = yaml.safe_dump(flags)
    assert "s3cret" not in dumped and "sk-XYZ" not in dumped and "alice" not in dumped


def test_a_url_with_no_credentials_and_an_unset_flag_are_kept_as_given():
    assert reproduce_mod.without_credentials("http://[::1]:8000") == "http://[::1]:8000"
    assert reproduce_mod.without_credentials(None) is None
    ns = build_parser().parse_args(["extract", "--model", "m", "--run-dir", "/tmp/unused"])
    assert reproduce_mod.call_flags(ns)["generation_server"] is None
