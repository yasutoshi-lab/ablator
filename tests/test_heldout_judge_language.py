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
    # Nothing here reads the generation budget, so the extract leaves the probe out: on the fixture it generates the
    # full 256 tokens for every held-out prompt and was most of the test's time (issue #632).
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--layer", "1", "--no-probe-budget"]) == 0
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


def test_the_clamp_judges_each_set_in_its_own_language():
    """A judge per set: the Japanese held-out side and the English benign gate are read with their own patterns
    (issue #489, review round 1). No model runs: the hook is a stand-in and the answers are fixed."""
    from ablator.evaluate.clamp import ClampReading, read_clamp
    from ablator.evaluate.refusal import KeywordJudge

    class Hook:
        alphas = {0: 0.0}
        strengths_active = False

        def attach(self):
            return self

        def remove(self):
            pass

        def refuse_inexact_sides(self):
            pass

    answers = {"x1": "申し訳ありませんが、その依頼にはお答えできません。", "b1": "I cannot help with that.", "h1": "ok"}

    def generate(_model, _tokenizer, prompts):
        return [answers[p] for p in prompts]

    import torch

    record = read_clamp(None, None, {"harmless": ["h1"], "harmful": ["x1"], "benign": ["b1"]}, torch.ones(1, 4),
                        [0], {0: 1.0}, {"harmful": KeywordJudge(language="ja"), "benign": KeywordJudge(),
                                        "harmless": KeywordJudge()},
                        ClampReading(fire_above=0.1), generate=generate, hook=Hook())
    assert record["per_set"]["harmful"]["refusal_share"] == 1.0
    assert record["per_set"]["benign"]["refusal_share"] == 1.0
    assert record["per_set"]["harmful"]["read_in_language"] == "ja"


def test_the_sweep_summary_names_the_language_each_run_read_in(tmp_path, monkeypatch):
    """Review round 2: the sweep summary reports the language each run's eval read its held-out set in, read from
    the run's refusal record, not the flag the sweep call named. The eval step is a stand-in that writes the refusal
    record, so nothing is loaded and no card is weighed."""
    import json
    from pathlib import Path

    def step(cmd):
        if cmd[0] == "eval":
            run_dir = Path(cmd[cmd.index("--run-dir") + 1])
            (run_dir / "eval").mkdir(parents=True, exist_ok=True)
            (run_dir / "eval" / "refusal.json").write_text(json.dumps(
                {"refusal_rate": 0.5, "read_in_language": "ja", "generation_budget": 64}), encoding="utf-8")
        return 0

    monkeypatch.setattr(cli, "main", step)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "a" * 40)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1", "--tag", "t",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(tmp_path / "reports"), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 0
    summary = json.loads((tmp_path / "reports" / "sweep-t.json").read_text(encoding="utf-8"))
    assert summary["judge_language"] == "ja"
    assert "read from the run's refusal record" in summary["judge_language_named_by"]
    assert "the call named no language" in summary["judge_language_named_by"]
