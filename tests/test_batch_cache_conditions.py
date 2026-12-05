"""A cached batch size is reused only under the conditions it was measured under (issue #284).

The key was the model, the host, the kind and the budget, so a size measured with one model resident was used with
two, a size measured on one card was used on another, and a size above the search limit was used by a run that
capped the search. The models here are CPU stand-ins, so the tests weigh no card.
"""

from __future__ import annotations

import json

import torch

from ablator import batch


class OnDevice(torch.nn.Module):
    def __init__(self, device: str = "cpu"):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, device=device))


def _entry(conditions, adopted=64):
    return {"model": "m", "host": "h", "kind": "forward_only", "max_new_tokens": None, "adopted": adopted,
            "read_from": "the measured trials", "conditions": conditions,
            "count_method": batch.COUNT_METHODS["forward_only"]}


def test_an_entry_is_read_only_under_the_same_conditions(tmp_path):
    one = OnDevice()
    alone = batch.cache_conditions(limit=64, trial_model=one, resident_models=(one,))
    two = batch.cache_conditions(limit=64, trial_model=one, resident_models=(one, OnDevice()))
    capped = batch.cache_conditions(limit=8, trial_model=one, resident_models=(one,))
    under_cap = batch.cache_conditions(limit=64, trial_model=one, resident_models=(one,), max_memory='{"0": "8GiB"}')
    assert alone["resident_models"] == 1 and two["resident_models"] == 2 and alone["trial_devices"] == ["cpu"]
    path = tmp_path / "cache.json"
    path.write_text(json.dumps([_entry(alone)]), encoding="utf-8")
    assert batch.read_cache(path, "m", "h", "forward_only", None, alone)["adopted"] == 64
    for other in (two, capped, under_cap):
        assert batch.read_cache(path, "m", "h", "forward_only", None, other) is None
    # An entry written before the conditions were named is not read as measured under this run's.
    path.write_text(json.dumps([{k: v for k, v in _entry(alone).items() if k != "conditions"}]), encoding="utf-8")
    assert batch.read_cache(path, "m", "h", "forward_only", None, alone) is None


def test_a_cached_size_above_the_limit_is_not_used():
    cache = _entry(None)
    record = batch.search(lambda size: {"tokens": size, "seconds": 1.0, "tokens_per_s": float(size)},
                          kind="forward_only", requested="auto", limit=8, warmup=0, sample=["a"] * 8, seed=0,
                          named_by="the test", cache=cache)
    assert record["measured"] and record["used"] <= 8


def test_the_cache_entry_names_its_conditions():
    one = OnDevice()
    conditions = batch.cache_conditions(limit=16, trial_model=one, resident_models=(one,))
    entry = batch.cache_record({"kind": "generation", "max_new_tokens": 8, "adopted": 4, "trials": []}, "m", "h",
                               conditions)
    assert entry["conditions"] == conditions and entry["conditions"]["limit"] == 16


def test_the_placement_and_the_mapping_are_part_of_the_conditions(monkeypatch):
    """A resident model's own cards and the visibility mapping are named apart (PR #352 review round 1)."""
    trial, other = OnDevice(), OnDevice()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    first = batch.cache_conditions(limit=8, trial_model=trial, resident_models=(other, trial))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    second = batch.cache_conditions(limit=8, trial_model=trial, resident_models=(other, trial))
    assert first != second and first["visible_devices"] == "0"
    assert first["resident_devices"] == [["cpu"], ["cpu"]]
