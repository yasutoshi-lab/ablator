"""The edit records the seed it ran under, and a reproduce run puts that seed back (issue #278).

The edit draws its KL prompts, its search and its capability sample from its own `--seed`. A record that named no
edit seed was read through the top of the manifest, which names the seed extraction ran under, so a reproduce run
replayed the edit on another sample while calling it the same run. The edit check runs on the tiny CPU fixture with
one search iteration, so it weighs no card.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ablator import reproduce as reproduce_mod

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_reproduce_puts_back_the_edits_own_seed():
    record = {"seed": 3, "events": [{"event": "edit", "details": {"seed": 5}}]}
    plan = reproduce_mod.resolve(record, "edit", {}, {"seed": 0})
    assert plan["values"]["seed"] == {"value": 5, "named_by": "the record", "read_from": "the edit event"}
    block = {"seed": 3, "edit": {"seed": 7}}
    assert reproduce_mod.resolve(block, "edit", {}, {"seed": 0})["values"]["seed"]["value"] == 7


def test_a_record_that_named_no_edit_seed_is_not_read_as_extractions():
    record = {"seed": 3, "events": [{"event": "edit", "details": {"rank": 2}}]}
    plan = reproduce_mod.resolve(record, "edit", {}, {"seed": 0})
    assert "seed" not in plan["values"] and "seed" in plan["read_the_parser_default"]
    # Extraction's own seed is still read from the top of the manifest.
    assert reproduce_mod.resolve(record, "extract", {}, {"seed": 0})["values"]["seed"]["value"] == 3


def test_run_sh_hands_the_seed_to_the_edit_too():
    proc = subprocess.run(["bash", str(PROJECT_ROOT / "run.sh"), "--dry-run", "--seed", "3", "org/model"],
                          cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    edit = [line for line in proc.stdout.splitlines() if "ablator edit" in line]
    assert edit and "--seed 3" in edit[0], proc.stdout + proc.stderr


def test_the_edit_records_its_seed(tiny_model_and_tokenizer, mini_data, tmp_path):
    import yaml

    from ablator import cli
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                     "--n-contrast", "4", "--seed", "0", "--layer", "1"]) == 0
    cli.main(["edit", *common, "--data-root", str(mini_data), "--n-harmless-kl", "4", "--max-new-tokens", "8",
              "--iterations", "1", "--seed", "2"])
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    edit = [e for e in manifest["events"] if e["event"] == "edit"][-1]
    assert edit["details"]["seed"] == 2
    if edit["details"].get("status") != "not applied":
        assert manifest["edit"]["seed"] == 2
    assert manifest["seed"] == 0
