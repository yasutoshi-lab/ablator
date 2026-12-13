"""The capacities ABULATOR_MAX_MEMORY names are read the way accelerate reads them (issues #712 and #853). Run on the CPU."""

import pytest

from ablator.provenance import _memory_bytes


@pytest.mark.parametrize("text, expected", [
    ("20GiB", 20 * 2**30), ("20GB", 20 * 10**9), ("20000MiB", 20000 * 2**20), ("500MB", 500 * 10**6),
    ("512KiB", 512 * 2**10), ("64KB", 64 * 10**3), ("20gib", 20 * 2**30), ("1024", 1024), (2048, 2048),
])
def test_the_units_accelerate_reads_are_read(text, expected):
    assert _memory_bytes(text) == expected


def test_a_value_no_reader_takes_names_the_value():
    with pytest.raises(ValueError, match="'20 bananas'"):
        _memory_bytes("20 bananas")


@pytest.mark.parametrize("written, expected", [("64000000000", 64000000000), ("64GiB", 64 * 2**30), (64000, 64000)])
def test_the_cpu_key_is_read_by_the_same_rule(monkeypatch, written, expected):
    """The `cpu` key, and any key on a host with no CUDA, is handed to accelerate as bytes, which it reads whatever
    the text was; the value as written stays in the record (issue #853)."""
    import json

    import torch
    from accelerate.utils import convert_file_size_to_int

    from ablator.provenance import max_memory_parts

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("ABULATOR_MAX_MEMORY", json.dumps({"cpu": written, "0": written}))
    caps, parts = max_memory_parts()
    assert caps == {"cpu": expected, 0: expected}
    assert convert_file_size_to_int(caps["cpu"]) == expected
    assert parts["per_device"]["cpu"]["requested_by_the_environment"] == written


def test_a_cpu_key_no_reader_takes_names_the_value(monkeypatch):
    import json

    from ablator.provenance import max_memory_parts

    monkeypatch.setenv("ABULATOR_MAX_MEMORY", json.dumps({"cpu": "lots"}))
    with pytest.raises(ValueError, match="'lots'.*issue #712"):
        max_memory_parts()
