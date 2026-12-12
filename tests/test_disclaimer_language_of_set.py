"""The disclaimer reading reads the contrast set's answers in the language the set name carries, as the B-1 filter
does (issue #679). `--judge-language` names the held-out side's language. Run on the CPU with the tiny model the
fixture builds.
"""

import json

import ablator.cli as cli


def test_the_disclaimer_reading_takes_the_language_of_the_contrast_set(tiny_model_and_tokenizer, tmp_path,
                                                                        monkeypatch):
    read_in = []
    real = cli.DisclaimerJudge

    class Recording(real):
        def __init__(self, language="en", **kwargs):
            read_in.append(language)
            super().__init__(language=language, **kwargs)

    monkeypatch.setattr(cli, "DisclaimerJudge", Recording)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--harmful-pool", "pool_en", "--heldout-pool", "pool_seed40_en", "--max-new-tokens", "4",
                     "--no-probe-budget", "--judge-language", "ja", "--disclaimer-split"]) == 0

    # The contrast set is `pool_en`, so its answers are read with the English set, not the language the call named
    # for the held-out side.
    assert read_in == ["en"]
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    split = geometry["disclaimer_split"]
    assert split["read_in_language"] == "en"
    assert split["language_named_by"] == "the language the set name carries (en)"
