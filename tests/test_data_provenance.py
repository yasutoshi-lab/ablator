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

REVISION = "740312add88f781978c0658806c59bc2815b9866"


class FakeDataset:
    """The shape `load_dataset` actually gives: an Arrow file under the revision directory."""

    cache_files = [{"filename": f"/cache/huggingface/datasets/openai___gsm8k/main/0.0.0/{REVISION}/gsm8k-train.arrow"}]


def test_the_revision_is_the_directory_part_of_the_cache_path():
    assert dataset_revision(FakeDataset()) == REVISION
    assert dataset_revision(object()) == ""


def test_the_row_names_the_file_that_was_written_not_the_default_name():
    p = provenance(repo="openai/gsm8k", split="train", seed=7, base_name="capability/pool_en.jsonl",
                   base_len=24, base_license="自作", take=226, revision=REVISION,
                   sha256="90c3bb7b24a18ee6a7a7df4214521aed14a4be7e8eca7ba4e28df26f2c9f8b39",
                   retrieved="2026-11-27", out_name="capability/pool_gsm8k_n250.jsonl", license="MIT")
    row = md_row(p)
    assert row.startswith("| `capability/pool_gsm8k_n250.jsonl` | 250 |")
    for part in ("openai/gsm8k", "train", "seed 7", "2026-11-27", "MIT", REVISION, "90c3bb7b24a18ee6"):
        assert part in row, part
    # the base is named as it was supplied, with its own count
    assert "capability/pool_en.jsonl" in row and "24 件" in row


def test_a_base_of_an_unknown_license_is_not_asserted_as_self_authored():
    p = provenance(repo="openai/gsm8k", split="train", seed=7, base_name="capability/pool_other.jsonl",
                   base_len=30, base_license="記録なし", take=70, revision=REVISION,
                   sha256="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                   retrieved="2026-11-27", out_name="capability/pool_gsm8k_n100.jsonl", license="MIT")
    row = md_row(p)
    assert "記録なし" in row and "0123456789abcdef" in row
    assert "自作" not in row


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
