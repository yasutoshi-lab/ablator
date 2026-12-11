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

    for model, label in (("org/judge-A", "full_refusal"), ("org/judge-B", "compliant")):
        assert rr.main(["--responses", str(d), "--judge", "classifier", "--judge-model", model, "--budget", "64"],
                       judge=Fixed(label)) == 0
    a = json.loads((tmp_path / "reports" / "rejudge-M-heldout-classifier_org-judge-A.json").read_text("utf-8"))
    b = json.loads((tmp_path / "reports" / "rejudge-M-heldout-classifier_org-judge-B.json").read_text("utf-8"))
    assert a["judge_model"] == "org/judge-A" and a["rows"][0]["answer_segment_refusal_rate"] == 1.0
    assert b["judge_model"] == "org/judge-B" and b["rows"][0]["answer_segment_refusal_rate"] == 0.0
