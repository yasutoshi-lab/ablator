"""The capacities ABULATOR_MAX_MEMORY names are read the way accelerate reads them (issue #712). Run on the CPU."""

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
