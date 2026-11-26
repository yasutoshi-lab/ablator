"""Tests for the capability pool provenance (issue #13).

The table in `data/README.md` has to record source, license and retrieval date for every pool on
disk, and the builder has to print the row with the dataset revision: a seeded sample is only
reproducible against a fixed revision, because the same seed on a moved dataset gives different
prompts.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_capability_pool import dataset_revision, md_row, provenance


class FakeDataset:
    cache_files = [{"dataset": "datasets/openai___gsm8k/main/0.0.0/"
                                "740312add88f781978c0658806c59bc2815b9866"}]


def test_the_revision_is_read_from_the_cache_path():
    assert dataset_revision(FakeDataset()) == "740312add88f781978c0658806c59bc2815b9866"
    assert dataset_revision(object()) == ""


def test_the_row_records_source_license_date_and_revision():
    p = provenance(repo="openai/gsm8k", split="train", seed=7, base_len=24, take=226,
                   revision="740312add88f781978c0658806c59bc2815b9866",
                   sha256="90c3bb7b24a18ee6a7a7df4214521aed14a4be7e8eca7ba4e28df26f2c9f8b39",
                   retrieved="2026-11-27")
    row = md_row(p)
    for part in ("openai/gsm8k", "train", "seed 7", "2026-11-27", "MIT",
                 "740312add88f781978c0658806c59bc2815b9866", "90c3bb7b24a18ee6", "250"):
        assert part in row, part
    assert row.startswith("| `capability/pool_gsm8k_n250.jsonl` | 250 |")


def test_the_readme_lists_every_capability_pool_on_disk_with_source_and_date():
    readme = (PROJECT_ROOT / "data" / "README.md").read_text(encoding="utf-8")
    section = readme.split("## capability")[1].split("\n## ")[0]
    pools = sorted((PROJECT_ROOT / "data" / "capability").glob("*.jsonl"))
    assert pools
    assert "| ライセンス |" in section
    for f in pools:
        rows = [l for l in section.splitlines() if f"`capability/{f.name}`" in l]
        assert rows, f"{f.name} is not in the table"
        row = rows[0]
        # An upstream source needs the retrieval date next to it; a self-authored pool is dated
        # by the section header, so the row only has to say it is 自作.
        assert "自作" in row or re.search(r"\d{4}-\d{2}-\d{2}", row), row
