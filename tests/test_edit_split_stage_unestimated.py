"""`edit --taxonomy-split` / `--disclaimer-split` on an extract that estimated no such row is refused before the
model is loaded, not run as the plain edit (issue #701). Run on the CPU with the tiny model the fixture builds."""

import json

import pytest

import ablator.cli as cli
from ablator import manifest as manifest_mod


@pytest.mark.parametrize("flag", ["--taxonomy-split", "--disclaimer-split"])
def test_a_stage_the_extract_did_not_estimate_is_refused_before_the_load(tiny_model_and_tokenizer, tmp_path,
                                                                         monkeypatch, flag):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "4", "--no-probe-budget"]) == 0
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    assert not (geometry.get("taxonomy_split") or {}).get("enabled")

    def no_load(*args, **kwargs):
        raise AssertionError("the model was loaded")

    monkeypatch.setattr(cli, "load_model_and_tokenizer", no_load)
    assert cli.main(["edit", *common, "--seed", "0", "--iterations", "2", flag]) == 2
    events = [e for e in manifest_mod.load(run_dir)["events"] if e.get("event") == "edit"]
    assert events[-1]["status"] == "refused" and flag in events[-1]["details"]["reason"]
