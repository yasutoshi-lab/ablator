"""Tests for the base device choice and the placement the run records (issue #27).

`device_map=auto` decides a card by itself, so the same command succeeds or fails depending on which
card is free when it runs. The flag has to name the card, and the row has to say which card the model
actually got — including `meta`, which is a module that was put off the card. Without the placement
the record cannot tell an offloaded run from a run that kept the model on a card.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ablator.provenance import devices_used
from scripts.compare_arms import build_parser, placement


class FakeParam:
    def __init__(self, device):
        self.device = torch.device(device)


class FakeModel:
    """The shape `devices_used` reads: parameters that carry their device."""

    def __init__(self, devices):
        self.params = [FakeParam(d) for d in devices]

    def parameters(self):
        return self.params


def test_the_base_card_can_be_named():
    args = build_parser().parse_args(["--base", "Qwen/Qwen3.8-27B", "--arm", "x=/tmp/x",
                                      "--base-device", "cuda:0"])
    assert args.base_device == "cuda:0"
    # The command that was rejected with `unrecognized arguments: --device cuda:0` is the same
    # command now.
    aliased = build_parser().parse_args(["--base", "Qwen/Qwen3.8-27B", "--arm", "x=/tmp/x",
                                         "--device", "cuda:0"])
    assert aliased.base_device == "cuda:0"
    # Without a flag the placement is still recorded, so a run that used auto says what auto picked.
    assert build_parser().parse_args(["--base", "b", "--arm", "x=p"]).base_device is None


def test_the_row_records_the_devices_the_model_actually_got():
    row = placement(FakeModel(["cpu", "cuda:1", "meta"]), "auto")
    assert row["device_requested"] == "auto"
    # `meta` is the offload itself, so it is reported: an offloaded run is not the same measurement
    # as a run that kept the model on a card.
    assert row["device"] == ["cpu", "cuda:1", "meta"]
    assert placement(FakeModel(["cuda:1"]), "cuda:1")["device"] == ["cuda:1"]


def test_a_real_load_reports_the_device_it_was_put_on(tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer, device_map="cpu")
    assert devices_used(model) == ["cpu"]
