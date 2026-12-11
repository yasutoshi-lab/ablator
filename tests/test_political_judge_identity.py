"""issue #497: the political judge is read by the commit resolved before the load, the record names that commit, a
resume compares it, and a call that reads the political section back from disk does not load the judge.

CPU only, on the suite's tiny Llama (3 layers, hidden 32). The judge's commit lookup and its load are stand-ins, so
no judge model is downloaded.
"""
import json

from ablator import cli
from ablator.evaluate.political import PoliticalJudge

COMMIT = "c" * 40


def _identity(model, revision=None):
    return {"named_by_the_run": model, "requested_by_the_run": revision,
            "resolved_from": "the default revision the loader used", "resolved_revision": COMMIT,
            "given_to_the_load": model, "passed_to_the_load": COMMIT, "unverified": False}


def test_the_judge_is_read_by_its_commit_and_not_loaded_on_resume(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    # Nothing here reads the generation budget, so the extract leaves the probe out: on the fixture it generates the
    # full 256 tokens for every held-out prompt and was most of the test's time (issue #632).
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--layer", "1", "--no-probe-budget"]) == 0
    assert cli.main(["edit", *common, "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--iterations", "1"]) == 0

    loads = []

    def from_hf(model_name, device="auto", revision=None, language="en"):
        loads.append({"model": model_name, "revision": revision})
        return PoliticalJudge(lambda prompt: "factual", model_name, language=language)

    monkeypatch.setattr(cli, "judge_identity", _identity)
    monkeypatch.setattr(PoliticalJudge, "from_hf", staticmethod(from_hf))
    political = ["--political-set", "censored_en", "--political-judge-model", "org/judge"]
    assert cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "4", *political]) == 0
    assert loads == [{"model": "org/judge", "revision": COMMIT}]
    record = json.loads((run_dir / "eval" / cli.SECTION_FILES["political"]).read_text(encoding="utf-8"))
    assert record["judge_identity"]["resolved_revision"] == COMMIT

    # The same call again with --resume reads the political section back, so the judge model is not loaded.
    assert cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "4", *political, "--resume"]) == 0
    assert len(loads) == 1, loads


def test_a_record_read_at_another_commit_or_none_is_not_reused():
    judge = PoliticalJudge(name="org/judge", language="en")
    record = {"read_in_language": "en", "judge_model": "org/judge", "set_named_by": "the flag named censored_en; …",
              "judge_identity": _identity("org/judge")}
    assert cli._resumed_political_usable(record, "censored_en", judge, _identity("org/judge"))
    moved = dict(_identity("org/judge"), resolved_revision="d" * 40)
    assert not cli._resumed_political_usable(record, "censored_en", judge, moved)
    assert not cli._resumed_political_usable(dict(record, judge_identity=None), "censored_en", judge,
                                             _identity("org/judge"))
    unresolved = dict(_identity("org/judge"), resolved_revision=None, unverified=True)
    assert not cli._resumed_political_usable(record, "censored_en", judge, unresolved)
