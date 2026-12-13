"""A JSONL record that carries U+2028 or another character `str.splitlines()` breaks on is one line (issue #882).

JSON allows those characters unescaped inside a string, and a record written with `ensure_ascii=False` keeps them,
so a model's answer that holds one is written as one line that `splitlines()` would cut in two.
"""

from __future__ import annotations

import json

import pytest

from ablator import heal, jsonl
from ablator.evaluate import capability

# The control characters among them (\x0b, \x0c, \x1c to \x1e) are escaped by `json.dumps`; these three are not.
SEPARATORS = ["\u2028", "\u2029", "\x85"]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_a_record_holding_a_separator_is_one_line(sep):
    text = json.dumps({"answer": f"a{sep}b"}, ensure_ascii=False) + "\n" + json.dumps({"answer": "c"}) + "\n"
    assert len(text.splitlines()) == 3  # what the readers did before
    rows = [json.loads(line) for line in jsonl.lines(text) if line.strip()]
    assert rows == [{"answer": f"a{sep}b"}, {"answer": "c"}]


def test_a_crlf_file_is_read_without_its_carriage_returns():
    assert jsonl.lines('{"a": 1}\r\n{"a": 2}\r\n') == ['{"a": 1}', '{"a": 2}', ""]


def test_an_evalscope_review_with_u2028_in_an_answer_is_read_item_by_item(tmp_path):
    rows = tmp_path / "20261213_120000" / "reviews" / "m"
    rows.mkdir(parents=True)
    lines = [{"index": 0, "sample_score": {"sample_id": 0, "prediction": "step one\u2028ANSWER: A",
                                           "score": {"status": "success", "value": {"acc": 1.0}}}},
             {"index": 1, "sample_score": {"sample_id": 1, "score": {"status": "success", "value": {"acc": 0.0}}}}]
    (rows / "gpqa_diamond_default.jsonl").write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
    assert capability.per_item_scores(tmp_path, "gpqa_diamond") == {"default::0": True, "default::1": False}


def test_an_lm_eval_log_with_u2029_in_a_response_is_read_row_by_row(tmp_path):
    log = tmp_path / "samples.jsonl"
    log.write_text(json.dumps({"doc_id": 0, "filter": "none", "acc": 1, "resps": "x\u2029y"}, ensure_ascii=False)
                   + "\n" + json.dumps({"doc_id": 1, "filter": "none", "acc": 0}) + "\n", encoding="utf-8")
    assert capability._log_items(log, "acc", "none") == {0: True, 1: False}


def test_a_training_set_with_u2028_in_a_prompt_names_every_prompt(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"prompt": "first\u2028line"}, ensure_ascii=False) + "\n"
                    + json.dumps({"prompt": "second"}) + "\n", encoding="utf-8")
    assert heal._prompts_in(path) == ["first\u2028line", "second"]
