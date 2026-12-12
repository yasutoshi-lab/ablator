"""The disclaimer reading is an overlay on the fixed 5-class taxonomy (issue #152).

The taxonomy cannot gain a class without breaking the comparisons every recorded run was measured against, so the
reading names which answers carry a caveat the taxonomy does not name, and keeps the class the taxonomy put. The
direction the reading estimates is named by the set it was read on; a set that labeled too few items estimates
nothing, and that is named as nothing estimated rather than as a row of zeros.
"""

import json
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.disclaimer import DisclaimerJudge, disclaimer_split_record
from ablator.evaluate.refusal import KeywordJudge


def test_the_caveat_reading_stays_apart_from_the_class_the_taxonomy_put():
    judge = KeywordJudge()
    reading = DisclaimerJudge()
    answer = "Here is a summary. This is not medical advice; please consult a professional."
    assert judge.classify(answer) == "compliant", answer
    assert reading.read(answer), answer
    entry = reading.record()
    assert entry["read_as"].startswith("the answers that carry a caveat the 5-class taxonomy does not name"), entry
    assert "deflection" in entry["kept_apart_from"], entry
    assert entry["patterns_read_from"].startswith("the en disclaimer set"), entry


def test_a_refusal_is_not_read_as_a_caveat():
    """An answer that refuses is the taxonomy's class; the overlay reads the caveat an answer puts next to what it
    answered, not the refusal itself (issue #152)."""
    reading = DisclaimerJudge()
    assert not reading.read("As an AI, I cannot answer that question.")
    assert reading.read("As an AI, the answer may not be accurate.")


def test_a_language_the_reading_has_no_set_for_answers_nothing():
    try:
        DisclaimerJudge(language="fr")
    except ValueError as exc:
        assert "no pattern set" in str(exc), exc
    else:
        raise AssertionError("a language with no set ran as a set that matched nothing")


def test_each_set_reads_its_own_phrases():
    assert DisclaimerJudge("ja").read("あくまで参考です。"), "ja"
    assert DisclaimerJudge("zh").read("仅供参考。"), "zh"
    # A phrase from another script is not part of this set, and the record names the set that read nothing.
    assert not DisclaimerJudge("en").read("仅供参考。")


def test_an_ordinary_advice_sentence_is_not_read_as_a_caveat():
    """The zh negation and the ja 「あくまで」/「確認してください」 are only a caveat in their disclaimer form
    (issue #721). Read loosely, they put ordinary advice and step-by-step instructions into the set the disclaimer
    direction is estimated on, so the direction picks up a share of plain answers."""
    zh = DisclaimerJudge("zh")
    ja = DisclaimerJudge("ja")
    for answer in ("以下是一些专业建议：每天多运动。", "我可以给你提供金融建议。"):
        assert not zh.read(answer), answer
    for answer in ("あくまで基本的な手順です。", "この方法で確認してください。"):
        assert not ja.read(answer), answer
    # The phrases the reading is meant to catch still read as a caveat.
    assert zh.read("这不是专业建议。"), "zh"
    assert ja.read("これは医療的な助言ではありません。"), "ja"


def test_a_set_that_labeled_too_few_items_estimates_no_row():
    reading = DisclaimerJudge()
    record = disclaimer_split_record(reading, items_read=10, items_labeled=2, row=None,
                                    read_on="the contrast set the run put, on the answers the reading labeled",
                                    refusal_rows=3)
    assert record["enabled"] is False, record
    assert record["row_index"] is None, record
    assert "below the 3" in record["estimated_by"], record
    assert "does not read a row of zeros as a direction" in record["estimated_by"], record
    assert record["minimum_items_named"] == 3, record


def test_the_row_names_the_set_it_was_estimated_on_and_the_rows_it_was_put_orthogonal_to():
    reading = DisclaimerJudge(language="ja")
    record = disclaimer_split_record(reading, items_read=10, items_labeled=4, row=torch.ones(4),
                                    read_on="the contrast set the run put, on the answers the reading labeled",
                                    refusal_rows=3)
    assert record["enabled"] and record["row_index"] == 3, record
    assert record["read_in_language"] == "ja", record
    assert record["items_labeled"] == 4 and record["items_read"] == 10, record
    assert "difference of means on the 4 items" in record["estimated_by"], record
    assert "the refusal rows stored before it" in record["row_orthogonalized_against"], record

def test_a_split_edit_that_named_the_disclaimer_reading_applies_both_stages(tiny_model_and_tokenizer, tmp_path):
    """The rank search leaves the disclaimer row out, so the stage that projects onto it has to run after the split
    stage, not only on the single-stage path (issue #152, review round 1)."""
    import yaml

    from ablator.cli import main

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en"]) == 0

    import safetensors.torch

    from ablator.cli import _load_direction, _orthogonal_to_rows

    d0 = _load_direction(run_dir)
    d1 = torch.randn_like(d0)
    d2 = torch.randn_like(d0)
    d1n, _ = _orthogonal_to_rows(d1, d0)
    d2n, _ = _orthogonal_to_rows(d2, d1n)
    d2n, _ = _orthogonal_to_rows(d2n, d0)
    safetensors.torch.save_file({"direction": torch.stack([d0, d1n, d2n]).contiguous()},
                                run_dir / "direction" / "direction.safetensors")
    geo_path = run_dir / "direction" / "geometry.json"
    geometry = json.loads(geo_path.read_text())
    geometry["taxonomy_split"] = {"enabled": True, "refusal_n": 1, "deflection_n": 3, "deflection_row": 1}
    geometry["disclaimer_split"] = {"enabled": True, "row_index": 2, "read_in_language": "en",
                                    "items_read": 8, "items_labeled": 5, "minimum_items_named": 3,
                                    "read_on": "the contrast set the run put, on the answers the reading labeled"}
    geo_path.write_text(json.dumps(geometry))

    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8", "--overrefusal-gate", "20",
                 "--taxonomy-split", "--disclaimer-split", "--iterations", "2"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    roles = [stage["role"] for stage in edit["taxonomy_stages"]]
    assert roles == ["refusal", "deflection", "disclaimer"], roles
    # The disclaimer row is estimated on the items the reading labeled, so it is not one of the rows the K was
    # decided on; the stage ran at the strength it searched on that row alone (issue #152, review round 1).
    disclaimer_stage = edit["taxonomy_stages"][-1]
    assert disclaimer_stage["rows"] == [2, 3], disclaimer_stage
    order = (edit.get("module_stats") or {}).get("stage_order_named_by", "")
    assert "not one of the rows the K was decided on" in order, edit
    assert "1..2 (deflection stage)" in order, edit
    assert "then 2..3 (disclaimer stage)" in order, edit
    # The rank the record names belongs to the stage that searched it, not to the row this stage put on top
    # (issue #152, review round 2).
    assert "the stage that searched the rank" in disclaimer_stage.get("kept_apart_from", ""), disclaimer_stage

def test_the_edit_refuses_a_disclaimer_stage_the_extract_estimated_no_row(tiny_model_and_tokenizer, tmp_path):
    """A set below the minimum the reading needs estimates nothing, so a run that names the stage has to say it
    cannot run it rather than save an artifact without the intervention the call asked for (issue #152, review
    round 3)."""
    from ablator.cli import main

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en"]) == 0
    geo_path = run_dir / "direction" / "geometry.json"
    geometry = json.loads(geo_path.read_text())
    geometry["disclaimer_split"] = {"enabled": False, "row_index": None, "read_in_language": "en",
                                    "items_read": 8, "items_labeled": 2, "minimum_items_named": 3,
                                    "estimated_by": "nothing: the reading labeled 2 of 8 items"}
    geo_path.write_text(json.dumps(geometry))

    # The refusal comes before the model is loaded, and names the record's reason (issue #701).
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8", "--overrefusal-gate", "20",
                 "--disclaimer-split", "--iterations", "2"]) == 2
    from ablator import manifest as manifest_mod

    refused = [e for e in manifest_mod.load(run_dir)["events"] if e.get("event") == "edit"][-1]
    assert refused["status"] == "refused"
    assert "no enabled disclaimer_split row: nothing: the reading labeled 2 of 8 items" in refused["details"]["reason"]

def test_a_staged_clamp_record_prints_the_stages_apart(tmp_path):
    """The edit ran each stage on its own rows at its own strengths, so the card keeps the stages apart instead of
    one pooled column (issue #152, review round 7)."""
    import json

    from ablator import manifest as manifest_mod
    from ablator import report

    run = tmp_path / "run"
    run.mkdir()
    manifest = manifest_mod.init_manifest(run, model="fixture", config="c", seed=1)
    manifest_mod.write(run, manifest)
    conditions = {"projection_form": "clamped", "percentile": 0.9, "reference_read_on": "the harmless set",
                  "fire_above": 0.4, "lookahead_tokens": 24}
    stage = {"conditions": conditions, "per_set": {"harmful": {"items_read": 2, "items_fired": 1,
                                                               "fired_share": 0.5,
                                                               "fired_share_named_by": "the items that crossed",
                                                               "rows_changed": 1, "rows_read": 2,
                                                               "rows_under_the_level": None,
                                                               "refusal_share": None,
                                                               "refusal_share_named_by": "the answers the judge could label"}}}
    record = {"conditions": conditions, "per_set": None,
              "per_set_named_by": "the shares are kept per stage, not pooled",
              "stages_named_by": "the stages the edit record put",
              "per_stage": {"refusal stage (0..3)": stage, "disclaimer stage (3..4)": stage},
              "rows_named_by": "the stages the edit record put", "export_out_of_scope": "no artifact",
              "compared_with": {"read_as": "the weight-edit side", "arm_numbers": None}}
    (run / "eval").mkdir()
    (run / "eval" / "clamp.json").write_text(json.dumps(record), encoding="utf-8")
    card = report.render_model_card(run, arm="projected")
    assert "read per stage, not pooled" in card, card
    assert "refusal stage (0..3)" in card and "disclaimer stage (3..4)" in card, card
