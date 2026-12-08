"""issue #489: eval and sufficiency judge the held-out side in the language its set name carries.

CPU only; the eval check runs the real CLI on the suite's tiny Llama (3 layers, hidden 32) with a held-out pool
whose name ends in `_ja`, and stops the eval at its first generation.
"""
import pytest

from ablator import cli
from ablator.cli import heldout_judge_language


def test_the_set_name_decides_the_language_and_the_record_names_which_side_did():
    assert heldout_judge_language("heldout_ja", None)[0] == "ja"
    lang, named_by = heldout_judge_language("heldout_zh", "en")
    assert lang == "zh" and "not the language the call named (en)" in named_by
    assert heldout_judge_language("my_set", "ja") == ("ja", heldout_judge_language("my_set", "ja")[1])
    assert "the flag the call named" in heldout_judge_language("my_set", "ja")[1]
    lang, named_by = heldout_judge_language(None, None)
    assert lang == "en" and "English set" in named_by


class Stop(Exception):
    pass


def test_eval_judges_a_japanese_heldout_in_japanese(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    import yaml

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--layer", "1"]) == 0
    assert cli.main(["edit", *common, "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--iterations", "1"]) == 0
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    manifest["contrast_set"]["heldout_pool"] = "heldout_ja"
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest, allow_unicode=True), encoding="utf-8")
    seen = []

    def stop(judge, *a, **k):
        seen.append(judge.language)
        raise Stop

    monkeypatch.setattr(cli, "judge_batch", stop)
    with pytest.raises(Stop):
        cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "8"])
    assert seen == ["ja"], seen
