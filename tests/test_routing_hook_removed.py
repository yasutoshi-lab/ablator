"""issue #296: the router hooks come off when a forward raises, not only on the path that finished.

The loader, the search, the attach and the inputs are stand-ins and the forward raises, so nothing is loaded and no
card is weighed."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ablator import batch, cli
from ablator import manifest as manifest_mod

DATA = Path(__file__).resolve().parents[1] / "data"


class Handle:
    def __init__(self, removed):
        self.removed = removed

    def remove(self):
        self.removed.append(self)


class Model:
    config = SimpleNamespace()

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, **kwargs):
        raise torch.cuda.OutOfMemoryError("out of memory on a long batch")


def test_a_forward_that_raises_leaves_no_router_hook(tmp_path, monkeypatch):
    removed = []
    handles = [Handle(removed), Handle(removed)]
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (Model(), object()))
    monkeypatch.setattr(cli, "expert_count_from", lambda config: (4, "the test"))
    monkeypatch.setattr(cli.routing, "scoring_function_from", lambda config: (None, None))
    monkeypatch.setattr(batch, "resolve", lambda *a, **k: {"used": 2, "adopted": 2})
    monkeypatch.setattr(cli.routing, "attach_router_counters", lambda model, counters, current: (handles, []))
    monkeypatch.setattr(cli, "real_device", lambda model: "cpu")
    monkeypatch.setattr(cli, "_build_inputs",
                        lambda tokenizer, texts, device: {"input_ids": torch.ones(len(texts), 2, dtype=torch.long),
                                                          "attention_mask": torch.ones(len(texts), 2)})
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="routing", seed=0)
    argv = ["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base", "--out", str(tmp_path / "out"),
            "--data-root", str(DATA), "--batch-size", "2"]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        cli.main(argv)
    assert removed == handles
