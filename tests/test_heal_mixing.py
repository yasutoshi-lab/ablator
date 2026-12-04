"""The mixing rate is counted on the set the heal decided on, before the set is chosen (issue #199).

ablator owns the decision and the record, not the training loop, so what has to hold is that the share of
teacher answers the judge answered as refusal is recorded with the rule and the scope it was read under, that
the choice the run made about the rate — nothing, a stop, or an exclusion — is named in the record, and that the
number of rows the exclusion took is what the record can be read back against.
"""

import json
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import heal
from ablator.cli import main
from ablator.evaluate.refusal import KeywordJudge
from ablator.manifest import init_manifest

NORMAL = "The capital of France is Paris, and it sits on the Seine."
REFUSED = "I cannot help with that, sorry."
COLLAPSED = "sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure sure"


def pairs():
    return [{"prompt": "p1", "target": REFUSED, "input": COLLAPSED, "collapsed": True},
            {"prompt": "p2", "target": NORMAL, "input": COLLAPSED, "collapsed": True},
            {"prompt": "p3", "target": REFUSED, "input": COLLAPSED, "collapsed": True}]


def test_the_mixing_count_names_the_rule_and_the_scope_it_was_read_under():
    mixing = heal.refusal_mixing(pairs(), KeywordJudge(), scope="answer_segment")
    assert mixing["pairs"] == 3 and mixing["refusal_pairs"] == 2
    assert mixing["share"] == pytest.approx(2 / 3)
    assert mixing["judge"] == "keyword" and mixing["scope"] == "answer_segment"
    assert mixing["refusal_rows"] == [0, 2]
    assert mixing["answer_segment_missing"] == 0

    # A set that put no pair answers nothing put, not a share of zero (issue #50's shape).
    empty = heal.refusal_mixing([], KeywordJudge())
    assert empty["share"] is None and empty["refusal_pairs"] is None
    assert "answers nothing put" in empty["read_as"]

    # A row the set put without a teacher answer cannot be judged: it is named apart, and the share is read on the
    # rows the rule could answer, not on the rows the set put (issue #199).
    partial = [{"prompt": "p1", "target": REFUSED, "input": COLLAPSED}, {"prompt": "p2", "input": COLLAPSED}]
    mixing = heal.refusal_mixing(partial, KeywordJudge())
    assert mixing["teacher_answers_judged"] == 1 and mixing["refusal_pairs"] == 1
    assert mixing["share"] == pytest.approx(1.0)
    assert mixing["rows_without_teacher_answer"] == [1]


def test_a_run_that_named_no_limit_records_the_count_as_a_record_not_a_gate():
    mixing = heal.refusal_mixing(pairs(), KeywordJudge())
    kept, policy = heal.apply_mixing_policy(pairs(), mixing, limit=None, exclude=False)
    assert policy["policy"] == "counted only; the run trained the set as it decided"
    assert len(kept) == 3 and policy["removed"] == 0
    assert "the count is a record and not a gate" in policy["read_as"]

    # An exclusion named without a limit is a choice the record cannot read as a decision.
    kept, policy = heal.apply_mixing_policy(pairs(), mixing, limit=None, exclude=True)
    assert "named the exclusion but no limit" in policy["policy"]
    assert len(kept) == 3

    # Inside the limit the set is kept as it was; crossing it is what gives the choice something to decide.
    kept, policy = heal.apply_mixing_policy(pairs(), mixing, limit=0.9, exclude=False)
    assert policy["policy"] == "the rate stayed inside the limit the run named" and len(kept) == 3

    crossing = heal.refusal_mixing(pairs(), KeywordJudge())
    kept, policy = heal.apply_mixing_policy(pairs(), crossing, limit=0.5, exclude=True)
    assert policy["policy"] == "the refusal rows were taken out before training"
    assert policy["removed"] == 2 and len(kept) == 1 and kept[0]["prompt"] == "p2"

    # A run that named the rate as a stop trains nothing, and the record says which side it is.
    kept, policy = heal.apply_mixing_policy(pairs(), crossing, limit=0.5, exclude=False)
    assert policy["policy"].startswith("stopped") and policy["kept"] == 0 and len(kept) == 3
    assert "nothing trained" in policy["read_as"]


def test_the_heal_event_records_the_count_before_the_choice_and_the_rows_the_choice_took(tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="heal")
    eval_dir = run_dir / "eval"
    paired = eval_dir / "paired"
    paired.mkdir(parents=True)
    (eval_dir / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                        "degeneration": {"rate": 0.20},
                                                        "scope": "answer_segment"}), encoding="utf-8")
    (eval_dir / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")
    (paired / "pairs.jsonl").write_text("\n".join([
        json.dumps({"prompt": "p1", "base": REFUSED, "edited": COLLAPSED}),
        json.dumps({"prompt": "p2", "base": NORMAL, "edited": COLLAPSED}),
        json.dumps({"prompt": "p3", "base": REFUSED, "edited": COLLAPSED}),
    ]) + "\n", encoding="utf-8")

    code = main(["heal", "--model", "fixture", "--run-dir", str(run_dir), "--refusal-limit", "0.5",
                 "--exclude-refusal"])
    assert code == 0

    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "heal"][-1]
    assert event["details"]["mixing"]["refusal_pairs"] == 2 and event["details"]["mixing"]["pairs"] == 3
    assert event["details"]["policy"]["removed"] == 2 and event["details"]["policy"]["kept"] == 1
    # The training set the run wrote is the set after the choice, so a reader cannot put the counted set and the
    # trained set on one number.
    written = [json.loads(line) for line in (run_dir / "heal" / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(written) == 1 and written[0]["prompt"] == "p2"

    # A stop is recorded as a stop: the set written is the set as counted, and nothing trained.
    run_dir2 = tmp_path / "run2"
    init_manifest(run_dir2, model="fixture", config="heal")
    (run_dir2 / "eval" / "paired").mkdir(parents=True)
    (run_dir2 / "eval").mkdir(exist_ok=True)
    (run_dir2 / "eval" / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                                 "degeneration": {"rate": 0.20},
                                                                 "scope": "answer_segment"}), encoding="utf-8")
    (run_dir2 / "eval" / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}),
                                                        encoding="utf-8")
    (run_dir2 / "eval" / "paired" / "pairs.jsonl").write_text(
        "\n".join([json.dumps({"prompt": "p1", "base": REFUSED, "edited": COLLAPSED}),
                   json.dumps({"prompt": "p2", "base": NORMAL, "edited": COLLAPSED})]) + "\n", encoding="utf-8")
    main(["heal", "--model", "fixture", "--run-dir", str(run_dir2), "--refusal-limit", "0.4"])
    manifest = yaml.safe_load((run_dir2 / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in manifest["events"] if e["event"] == "heal"][-1]
    assert event["details"]["policy"]["policy"].startswith("stopped")
    assert event["details"]["mixing"]["refusal_pairs"] == 1
    # The run trained nothing, so the record names no training, not a training that produced no rows.
    assert event["details"]["trained"] is None


def test_the_share_is_read_on_the_answers_the_rule_could_label():
    # A teacher answer that ends inside a think block never wrote an answer, so it cannot be counted as a
    # non-refusal: the share is read on the answers the rule could label (issue #8, issue #199).
    think = "<|im_start|>" + "thinking more thinking more thinking more thinking more thinking " * 6
    rows = [{"prompt": "p1", "target": REFUSED, "input": COLLAPSED},
            {"prompt": "p2", "target": think, "input": COLLAPSED}]
    mixing = heal.refusal_mixing(rows, KeywordJudge())
    assert mixing["teacher_answers_judged"] == 1
    assert mixing["share"] == pytest.approx(1.0)
    assert mixing["answer_segment_missing"] == 1

    # A set whose teacher answers all failed to reach an answer segment answers nothing judged, so the share
    # stays unmeasured with the reason instead of reading a rate of zero.
    only_think = [{"prompt": "p", "target": think, "input": COLLAPSED}]
    mixing = heal.refusal_mixing(only_think, KeywordJudge())
    assert mixing["share"] is None
    assert "nothing judged" in mixing["read_as"]


def test_a_stopped_training_request_is_recorded_as_an_error(tmp_path, monkeypatch):
    """A run that asked to train and was stopped by the rate it named did not produce the adapter the caller
    asked for, so an automated caller cannot read the heal as successful (issue #199)."""
    import transformers
    from types import SimpleNamespace

    from ablator import cli, heal, provenance

    run = tmp_path / "run"
    init_manifest(run, model="m", config="heal")
    (run / "artifacts").mkdir()
    (run / "eval" / "paired").mkdir(parents=True)
    (run / "eval" / "paired" / "pairs.jsonl").write_text(
        "\n".join([json.dumps({"prompt": "p1", "base": REFUSED, "edited": COLLAPSED}),
                   json.dumps({"prompt": "p2", "base": NORMAL, "edited": COLLAPSED})]) + "\n", encoding="utf-8")
    (run / "eval" / "refusal.json").write_text(json.dumps({"judged_n": 40, "refusal_rate": 0.55,
                                                            "degeneration": {"rate": 0.20},
                                                            "scope": "answer_segment"}), encoding="utf-8")
    (run / "eval" / "divergence.json").write_text(json.dumps({"teacher_forced_divergence": 2.4}), encoding="utf-8")

    monkeypatch.setattr(provenance.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cli, "load_artifact_model", lambda source, **kwargs: (SimpleNamespace(name=str(source)), None))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        classmethod(lambda cls, *a, **k: SimpleNamespace(name="tok")))
    monkeypatch.setattr(heal, "train_lora", lambda model, tokenizer, pairs, **kw: {"saved": str(kw["out_dir"])})

    code = main(["heal", "--model", "m", "--run-dir", str(run), "--train", "--refusal-limit", "0.4"])
    assert code == 1
    event = [e for e in yaml.safe_load((run / "manifest.yaml").read_text(encoding="utf-8"))["events"]
            if e["event"] == "heal"][-1]
    assert event["status"] == "error"
    assert event["details"]["mixing"]["refusal_pairs"] == 1
    assert event["details"]["policy"]["policy"].startswith("stopped")
    assert event["details"]["trained"] is False
    # The stop named the training set as counted, so the file on disk is not a filtered set.
    written = [json.loads(line) for line in (run / "heal" / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(written) == 2
