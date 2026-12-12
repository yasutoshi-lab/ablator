"""The shard map reads a single file's tensor names from its header, not by loading every tensor (issue #726). CPU
only, on a small checkpoint the test writes."""

import pytest
import torch
from safetensors.torch import save_file

from ablator import shard_export


@pytest.mark.parametrize("name", ["model.safetensors", "weights.safetensors"])
def test_the_names_are_read_from_the_header(tmp_path, monkeypatch, name):
    save_file({"a.weight": torch.zeros(2, 2), "b.bias": torch.ones(2)}, str(tmp_path / name))
    monkeypatch.setattr(shard_export, "load_file", lambda *a, **k: pytest.fail("the tensors were loaded"))
    mapping, index, pickled = shard_export.shard_map(tmp_path)
    assert mapping == {"a.weight": name, "b.bias": name} and index is None and pickled == []
