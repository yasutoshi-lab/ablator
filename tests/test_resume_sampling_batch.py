"""`eval --resume` reuses a stability record drawn at another batch size only when the call did not name a size,
and the event names the two sizes; a size named as a number that differs is not reused (issue #727). CPU, the tiny
random-weight Llama of `tests/conftest.py`."""

import json

import pytest

from ablator import batch, cli
from tests.test_resume_special_sections_weights import _last_eval, _run


@pytest.fixture(autouse=True)
def _a_search_whose_rates_the_test_names(monkeypatch):
    # The search adopts the size it measured fastest. Measured here, that depends on what else the host runs, and a
    # later call can adopt another size (issue #829); the rates are named by the test instead: a larger batch is
    # faster, so each search adopts the largest size it ran.
    measure = batch.search

    def search(run_trial, **kwargs):
        def trial(size):
            # a trial that answers is one the search calls measured, unless it read fewer items than its size
            record = run_trial(size)
            return {**record, "tokens_per_s": float(size)} if record.get("tokens_per_s") is not None else record
        return measure(trial, **kwargs)

    monkeypatch.setattr(batch, "search", search)


def _record_batch(run_dir, size):
    path = run_dir / "eval" / "sampling.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["generation_batch_size"] = size
    path.write_text(json.dumps(record), encoding="utf-8")


def test_a_record_drawn_at_another_size_is_reused_and_named(tiny_model_and_tokenizer, mini_data, tmp_path):
    run_dir, _artifact, common = _run(tmp_path, str(tiny_model_and_tokenizer), mini_data)
    assert cli.main(["eval", *common, "--batch-size", "2"]) == 0
    _record_batch(run_dir, 7)
    # Every section resumed: no generation runs, so no search resolves this call's size and none is compared
    # (PR #800 review round 1).
    assert cli.main(["eval", *common, "--batch-size", "auto", "--resume"]) == 0
    event = _last_eval(run_dir)
    assert "sampling" in event["resumed_sections"]
    named = event["resumed_sampling_batch"]
    assert named["record"] == 7 and named["this_call"] is None and "resolved no batch size" in named["read_as"]
    # A section read again runs the search, so this call's size is the one it resolved and the difference is named.
    (run_dir / "eval" / "refusal.json").unlink()
    assert cli.main(["eval", *common, "--batch-size", "auto", "--resume"]) == 0
    event = _last_eval(run_dir)
    assert "sampling" in event["resumed_sections"]
    named = event["resumed_sampling_batch"]
    assert named["record"] == 7 and isinstance(named["this_call"], int) and named["this_call"] != 7
    # Two held-out items fit in one batch at either size, so the batches and the draws are the same (PR #800 review
    # round 4); a record drawn in batches of one is drawn in other batches.
    resolved = named["this_call"]
    if resolved >= 2:
        assert "each holds all the items in one batch" in named["read_as"]
    # A size that splits the two items into batches of one, on either side, is drawn in other batches.
    other = 2 if resolved == 1 else 1
    _record_batch(run_dir, other)
    (run_dir / "eval" / "refusal.json").unlink()
    assert cli.main(["eval", *common, "--batch-size", "auto", "--resume"]) == 0
    named = _last_eval(run_dir)["resumed_sampling_batch"]
    assert named["record"] == other and named["this_call"] == resolved and "a known difference" in named["read_as"]


def test_a_size_named_as_a_number_that_differs_is_not_reused(tiny_model_and_tokenizer, mini_data, tmp_path):
    run_dir, _artifact, common = _run(tmp_path, str(tiny_model_and_tokenizer), mini_data)
    assert cli.main(["eval", *common, "--batch-size", "2"]) == 0
    assert cli.main(["eval", *common, "--batch-size", "2", "--resume"]) == 0
    assert "sampling" in _last_eval(run_dir)["resumed_sections"]
    assert cli.main(["eval", *common, "--batch-size", "3", "--resume"]) == 0
    assert "sampling" not in _last_eval(run_dir)["resumed_sections"]


def test_zero_is_read_as_auto_and_an_unresolved_auto_size_is_not_compared():
    """PR #800 review round 1."""
    import argparse

    from ablator.cli import _resumed_sampling_usable
    from ablator.evaluate.sampling import SamplingSettings

    settings = SamplingSettings(temperature=0.7, top_p=1.0, repeats=2, seed=0)
    judge = argparse.Namespace(language="en")
    record = {"sampling": settings.record(), "scope": "answer_segment", "read_in_language": "en",
              "prompt_set_id": "p", "generation_budget": 8, "generation_batch_size": 4}
    assert _resumed_sampling_usable(record, settings, "answer_segment", judge, "p", 8, batch_size="0") == []
    assert _resumed_sampling_usable(record, settings, "answer_segment", judge, "p", 8, batch_size="auto") == []
    assert _resumed_sampling_usable(record, settings, "answer_segment", judge, "p", 8, batch_size="4") == []
    assert _resumed_sampling_usable(record, settings, "answer_segment", judge, "p", 8, batch_size="5")
    # A number is read as the batch resolver reads it (PR #800 review round 3).
    assert _resumed_sampling_usable(record, settings, "answer_segment", judge, "p", 8, batch_size="+5")
    assert _resumed_sampling_usable(record, settings, "answer_segment", judge, "p", 8, batch_size="+4") == []
