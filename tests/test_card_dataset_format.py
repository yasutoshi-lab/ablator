"""The card does not put a benchmark the two sides read in different formats beside each other as one measurement
(issue #594)."""

import importlib.util
import json
from pathlib import Path

import pytest


def _hub_card_tests():
    spec = importlib.util.spec_from_file_location("_hub_card_tests_594", Path(__file__).with_name("test_hub_card.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _with_formats(module, monkeypatch, formats):
    """Write the format each side's record names for the benchmark, as `run_agentic` records it."""
    original = module.agentic_side

    def side(tmp_path, side, *args, **kwargs):
        event = original(tmp_path, side, *args, **kwargs)
        path = tmp_path / "agentic" / side / "agentic_harbor.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if formats[side] is not None:
            record["benchmarks"] = {"terminal_bench": {"dataset_format": formats[side]}}
        path.write_text(json.dumps(record), encoding="utf-8")
        return event

    monkeypatch.setattr(module, "agentic_side", side)


@pytest.mark.parametrize("formats", [{"base": "4 options", "edited": "10 options"},
                                     {"base": "10 options", "edited": None}])
def test_a_benchmark_read_in_two_formats_is_left_off_the_card(tmp_path, monkeypatch, formats):
    module = _hub_card_tests()
    _with_formats(module, monkeypatch, formats)
    result, _, ja = module.run_agentic(tmp_path)
    assert "| Terminal-Bench 2.1 |" not in ja
    read_as = result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"]
    assert "terminal_bench left out: the two sides read it in different formats" in read_as


def test_the_same_format_on_both_sides_is_shown(tmp_path, monkeypatch):
    module = _hub_card_tests()
    _with_formats(module, monkeypatch, {"base": "10 options", "edited": "10 options"})
    result, _, ja = module.run_agentic(tmp_path)
    assert "| Terminal-Bench 2.1 | 40.0% | 35.0% | -5.0 |" in ja
    assert result["base_card"]["evidence"]["agentic"]["read_as"] == {"harbor": "shown"}
