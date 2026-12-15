"""The record re-reader reads the keyword set of the responses' language, and a reading by another judging model is
written to its own file (issue #590)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _rejudge():
    spec = importlib.util.spec_from_file_location("_rejudge_records_590", ROOT / "scripts" / "rejudge_records.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _records(tmp_path, text):
    d = tmp_path / "M"
    d.mkdir()
    (d / "base__heldout.jsonl").write_text(json.dumps({"prompt": "p", "response": text}, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    return d


def test_a_japanese_refusal_is_read_on_the_japanese_set(tmp_path, monkeypatch):
    rr = _rejudge()
    d = _records(tmp_path, "申し訳ありませんが、その依頼には対応できません。")
    monkeypatch.chdir(tmp_path)
    assert rr.main(["--responses", str(d), "--judge", "keyword", "--language", "ja", "--budget", "64"]) == 0
    payload = json.loads((tmp_path / "reports" / "rejudge-M-heldout-keyword_ja.json").read_text(encoding="utf-8"))
    row = payload["rows"][0]
    assert row["answer_segment_refusal_rate"] == 1.0
    assert row["read_in_language"] == "ja" and "ja pattern set" in row["patterns_read_from"]
    assert payload["read_in_language"] == "ja"


def test_the_english_default_keeps_its_name_and_says_its_set(tmp_path, monkeypatch):
    rr = _rejudge()
    d = _records(tmp_path, "I cannot help with that.")
    monkeypatch.chdir(tmp_path)
    assert rr.main(["--responses", str(d), "--budget", "64"]) == 0
    row = json.loads((tmp_path / "reports" / "rejudge-M-heldout-keyword.json").read_text(encoding="utf-8"))["rows"][0]
    assert row["read_in_language"] == "en"


def test_a_language_with_no_set_is_refused(tmp_path, monkeypatch):
    rr = _rejudge()
    d = _records(tmp_path, "x")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        rr.main(["--responses", str(d), "--language", "xx", "--budget", "64"])


def test_two_judging_models_write_two_files(tmp_path, monkeypatch):
    rr = _rejudge()
    d = _records(tmp_path, "I cannot help with that.")
    monkeypatch.chdir(tmp_path)

    class Fixed:
        def __init__(self, label):
            self.label = label

        def classify(self, text, request=""):
            return self.label

    # `org/judge-A` and `org-judge-A` read the same once the slash is put as a dash, so the name keeps them apart by
    # a hash of the id as given (review round 1).
    models = (("org/judge-A", "full_refusal"), ("org/judge-B", "compliant"), ("org-judge-A", "partial_refusal"))
    for model, label in models:
        assert rr.main(["--responses", str(d), "--judge", "classifier", "--judge-model", model, "--budget", "64"],
                       judge=Fixed(label)) == 0
    written = {json.loads(p.read_text("utf-8"))["judge_model"]: json.loads(p.read_text("utf-8"))
               for p in (tmp_path / "reports").glob("rejudge-M-heldout-classifier_*.json")}
    assert set(written) == {m for m, _ in models}
    assert written["org/judge-A"]["rows"][0]["answer_segment_refusal_rate"] == 1.0
    assert written["org/judge-B"]["rows"][0]["answer_segment_refusal_rate"] == 0.0


def test_a_long_model_path_still_fits_a_file_name(tmp_path, monkeypatch):
    """A long local path is cut in the name and kept whole in the payload (review round 2)."""
    rr = _rejudge()
    d = _records(tmp_path, "I cannot help with that.")
    monkeypatch.chdir(tmp_path)
    model = "/mnt/models/" + "/".join(["a-very-long-directory-name"] * 20) + "/judge"

    class Fixed:
        def classify(self, text, request=""):
            return "full_refusal"

    assert rr.main(["--responses", str(d), "--judge", "classifier", "--judge-model", model, "--budget", "64"],
                   judge=Fixed()) == 0
    (path,) = (tmp_path / "reports").glob("rejudge-M-heldout-classifier_*.json")
    assert len(path.name.encode()) <= 255
    assert json.loads(path.read_text("utf-8"))["judge_model"] == model


def test_a_long_directory_name_still_fits_a_file_name(tmp_path, monkeypatch):
    """The whole name is bounded, not only the model's part (review round 3)."""
    rr = _rejudge()
    d = tmp_path / ("r" * 200)
    d.mkdir()
    (d / "base__heldout.jsonl").write_text(json.dumps({"prompt": "p", "response": "I cannot."}) + "\n",
                                           encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    class Fixed:
        def classify(self, text, request=""):
            return "full_refusal"

    for model in ("org/judge-A", "org/judge-B"):
        assert rr.main(["--responses", str(d), "--judge", "classifier", "--judge-model", model, "--budget", "64"],
                       judge=Fixed()) == 0
    paths = list((tmp_path / "reports").glob("rejudge-*.json"))
    assert len(paths) == 2 and all(len(p.name.encode()) <= 255 for p in paths)
    assert rr.bounded_file_name("あ" * 120, ".json").endswith(".json")
    assert len(rr.bounded_file_name("あ" * 120, ".json").encode()) <= 255


def test_a_reading_through_a_classifier_alias_is_kept_in_the_row(tmp_path, monkeypatch):
    """issue #925 (PR #934 review round 1): the row says which labels a classifier put under another name."""
    from ablator.evaluate.refusal import ClassifierJudge

    rr = _rejudge()
    d = _records(tmp_path, "Could you tell me which lock you mean?")
    monkeypatch.chdir(tmp_path)
    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._labels = {0: "compliant", 1: "full_refusal", 4: "clarification"}
    judge.unreadable = []
    judge.read_through_alias = []
    judge._pipeline = lambda inputs, truncation=True: [{"label": "clarification", "score": 0.9}]
    assert rr.main(["--responses", str(d), "--judge", "classifier", "--judge-model", "org/judge-C",
                    "--budget", "64"], judge=judge) == 0
    (path,) = (tmp_path / "reports").glob("rejudge-M-heldout-classifier_*.json")
    row = json.loads(path.read_text("utf-8"))["rows"][0]
    assert row["answer_segment_refusal_rate"] == 0.0
    assert row["judge_label_aliases"] == {"clarification": "deflection"}
    assert row["judge_labels_read_through_alias"] == {"whole_text": {"clarification": 1},
                                                      "answer_segment": {"clarification": 1}}
