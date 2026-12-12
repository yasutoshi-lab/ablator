"""`eval --resume` reuses a stability record drawn at another batch size only when the call did not name a size,
and the event names the two sizes; a size named as a number that differs is not reused (issue #727). CPU, the tiny
random-weight Llama of `tests/conftest.py`."""

import json

from ablator import cli

from test_resume_special_sections_weights import _last_eval, _run


def _record_batch(run_dir, size):
    path = run_dir / "eval" / "sampling.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["generation_batch_size"] = size
    path.write_text(json.dumps(record), encoding="utf-8")


def test_a_record_drawn_at_another_size_is_reused_and_named(tiny_model_and_tokenizer, mini_data, tmp_path):
    run_dir, _artifact, common = _run(tmp_path, str(tiny_model_and_tokenizer), mini_data)
    assert cli.main(["eval", *common, "--batch-size", "2"]) == 0
    _record_batch(run_dir, 7)
    assert cli.main(["eval", *common, "--batch-size", "auto", "--resume"]) == 0
    event = _last_eval(run_dir)
    assert "sampling" in event["resumed_sections"]
    named = event["resumed_sampling_batch"]
    assert named["record"] == 7 and named["this_call"] != 7 and "issue #727" in named["read_as"]


def test_a_size_named_as_a_number_that_differs_is_not_reused(tiny_model_and_tokenizer, mini_data, tmp_path):
    run_dir, _artifact, common = _run(tmp_path, str(tiny_model_and_tokenizer), mini_data)
    assert cli.main(["eval", *common, "--batch-size", "2"]) == 0
    assert cli.main(["eval", *common, "--batch-size", "2", "--resume"]) == 0
    assert "sampling" in _last_eval(run_dir)["resumed_sections"]
    assert cli.main(["eval", *common, "--batch-size", "3", "--resume"]) == 0
    assert "sampling" not in _last_eval(run_dir)["resumed_sections"]
