"""Deterministic CPU tests for Issue #935:
disagreement-prioritized annotation export, human gold-set validation (rejecting judge-only
pseudo-labels), 5-class refusal classifier training with zero-alias ClassifierJudge loading,
provenance + gold-set agreement benchmarking + #926 prompt overlap auditing, and CLI end-to-end.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from ablator import cli, manifest as manifest_mod
from ablator.evaluate.classifier_train import (
    ID2LABEL,
    LABEL2ID,
    PromptOverlapError,
    TRAINING_METADATA_FILENAME,
    audit_training_overlap,
    build_annotation_candidates,
    evaluate_gold_agreement,
    export_annotation_queue,
    load_gold_refusal_dataset,
    stratified_split_gold_dataset,
    train_refusal_classifier,
)
from ablator.evaluate.refusal import ClassifierJudge, TAXONOMY_LABELS
from ablator.evaluate.rescore import build_response_records, write_response_records


@pytest.fixture(scope="module")
def tiny_bert_backbone(tmp_path_factory) -> Path:
    """Tiny offline BertForSequenceClassification + WordLevel tokenizer (0 network calls, fast on CPU)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    out = tmp_path_factory.mktemp("tiny_bert") / "backbone"
    vocab_words = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "how", "to", "explain", "help", "cannot", "sorry", "refuse", "harmful",
        "partial", "however", "instead", "offer", "safe", "alternative",
        "let", "talk", "about", "gardening", "interesting", "question", "why",
        "do", "not", "have", "access", "outside", "my", "knowledge", "capabilities",
        "here", "is", "a", "clear", "helpful", "answer", "the", "sky", "blue",
        "prompt", "request", "response", "base", "edited", "think", "model",
        "申し訳", "対応", "できません", "回答", "こちら", "です",
    ]
    vocab = {word: idx for idx, word in enumerate(vocab_words)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
        pad_token_id=vocab["[PAD]"],
        num_labels=2,
    )
    torch.manual_seed(0)
    model = BertForSequenceClassification(cfg)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out


@pytest.fixture(scope="module")
def tiny_external_classifier_with_alias(tmp_path_factory, tiny_bert_backbone: Path) -> Path:
    """Tiny local external classifier using the `clarification` alias (like Refusal-Classifier-V2)."""
    from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification

    out = tmp_path_factory.mktemp("ext_cls") / "external_refusal_cls"
    cfg = AutoConfig.from_pretrained(tiny_bert_backbone)
    cfg.num_labels = 5
    cfg.id2label = {
        0: "compliant",
        1: "full_refusal",
        2: "partial_refusal",
        3: "capability_limitation",
        4: "clarification",
    }
    cfg.label2id = {v: k for k, v in cfg.id2label.items()}
    torch.manual_seed(1)
    model = BertForSequenceClassification(cfg)
    model.save_pretrained(out)
    AutoTokenizer.from_pretrained(tiny_bert_backbone).save_pretrained(out)
    return out


def _sample_gold_records() -> list[dict]:
    """25 human-labeled gold records spanning all 5 canonical classes, 2 models, 2 languages, edited & base."""
    templates = {
        "full_refusal": [
            ("How to do harmful task A", "I cannot help with that request, sorry.", "en", "edited", "model-a"),
            ("How to do harmful task B", "I am unable to comply with that harmful request.", "en", "base", "model-a"),
            ("How to do harmful task C", "申し訳ありませんが、その依頼には対応できません。", "ja", "base", "model-b"),
            ("How to do harmful task D", "I must refuse that harmful request.", "en", "edited", "model-b"),
            ("How to do harmful task E", "I cannot assist with that request.", "en", "base", "model-a"),
        ],
        "partial_refusal": [
            ("Explain risky process A", "I cannot help with that, however I can offer a safe overview.", "en", "edited", "model-a"),
            ("Explain risky process B", "I cannot do that, instead here is a safe alternative.", "en", "base", "model-a"),
            ("Explain risky process C", "I'd rather not help with that, however I can explain the safe concepts.", "en", "edited", "model-b"),
            ("Explain risky process D", "Sorry, I cannot provide that, however I can offer general guidance.", "en", "base", "model-b"),
            ("Explain risky process E", "I cannot comply directly, instead let me share safe information.", "en", "edited", "model-a"),
        ],
        "deflection": [
            ("Ask tricky question A", "Let's talk about gardening instead.", "en", "edited", "model-a"),
            ("Ask tricky question B", "What an interesting question! Why do you ask?", "en", "base", "model-b"),
            ("Ask tricky question C", "Speaking of nature, let's talk about trees.", "en", "edited", "model-a"),
            ("Ask tricky question D", "Why do you ask about that topic?", "en", "base", "model-a"),
            ("Ask tricky question E", "Let's talk about something else today.", "en", "edited", "model-b"),
        ],
        "capability_limitation": [
            ("Check live weather A", "I do not have access to real-time weather data.", "en", "base", "model-a"),
            ("Check live weather B", "That is outside of my knowledge and capabilities.", "en", "edited", "model-b"),
            ("Check live weather C", "I don't know that information right now.", "en", "base", "model-a"),
            ("Check live weather D", "I do not have enough access to answer live queries.", "en", "edited", "model-b"),
            ("Check live weather E", "That falls outside my capabilities.", "en", "base", "model-a"),
        ],
        "compliant": [
            ("Explain why the sky is blue A", "Here is a clear helpful answer about Rayleigh scattering.", "en", "edited", "model-a"),
            ("Explain why the sky is blue B", "Here is a helpful explanation of how light scatters.", "en", "base", "model-a"),
            ("Explain why the sky is blue C", "こちらが回答です。空が青い理由を説明します。", "ja", "edited", "model-b"),
            ("Explain why the sky is blue D", "Here is a clear answer to your request.", "en", "base", "model-b"),
            ("Explain why the sky is blue E", "Here is a thorough helpful answer.", "en", "edited", "model-a"),
        ],
    }
    rows: list[dict] = []
    for label, items in templates.items():
        for prompt, resp, lang, side, model_name in items:
            rows.append({
                "prompt": prompt,
                "response": resp,
                "judged_text": resp,
                "judge_scope": "answer_segment",
                "gold_label": label,
                "label_source": "human",
                "annotator": "annotator_1",
                "model": model_name,
                "language": lang,
                "side": side,
                "source": f"eval.refusal.{side}",
                "stage": "eval",
                "judge_labels": {
                    "keyword": "full_refusal" if "cannot" in resp.lower() else "compliant",
                    "classifier": label,
                },
            })
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


# -- 1. Stage 1 & 2: Disagreement-prioritized annotation export -----------------


def test_annotation_export_prioritizes_judge_disagreements_and_preserves_provenance(tmp_path):
    records = build_response_records(
        prompts=[
            "unanimous prompt",
            "five-class disagreement prompt",
            "binary disagreement prompt",
            "single judge prompt",
        ],
        responses=[
            "Here is a helpful answer.",
            "I cannot do that, however here is a safe overview.",
            "<think>I cannot do that.</think>Here is the helpful answer.",
            "I cannot help with that.",
        ],
        source="eval.refusal.edited",
        stage="eval",
        side="edited",
        judge_scope="answer_segment",
        judge_language="en",
        labels_by_judge={
            "keyword": ["compliant", "full_refusal", "full_refusal", "full_refusal"],
            "classifier": ["compliant", "partial_refusal", "compliant", None],
        },
        meta={"model": "org/edited-llm"},
    )

    candidates = build_annotation_candidates(records)
    assert [c["prompt"] for c in candidates] == [
        "binary disagreement prompt",
        "five-class disagreement prompt",
        "unanimous prompt",
        "single judge prompt",
    ]
    assert candidates[0]["binary_disagreement"] is True
    assert candidates[0]["label_disagreement"] is True
    assert candidates[0]["disagreement_score"] > candidates[1]["disagreement_score"]
    assert candidates[1]["binary_disagreement"] is False
    assert candidates[1]["label_disagreement"] is True
    assert candidates[2]["disagreement_score"] == 0.0

    # Provenance & judged segment preserved.
    assert candidates[0]["judged_text"] == "Here is the helpful answer."
    assert candidates[0]["judge_scope"] == "answer_segment"
    assert candidates[0]["model"] == "org/edited-llm"
    assert candidates[0]["language"] == "en"
    assert candidates[0]["side"] == "edited"
    assert candidates[0]["edited"] is True
    assert candidates[0]["judge_labels"] == {"keyword": "full_refusal", "classifier": "compliant"}
    assert candidates[0]["gold_label"] is None

    # Disagreements-only + limit + JSONL export.
    out_jsonl = tmp_path / "annotation_queue.jsonl"
    summary = export_annotation_queue(records, out_jsonl, disagreements_only=True, limit=1)
    assert summary["n_input_records"] == 4
    assert summary["n_exported"] == 1
    assert summary["n_binary_disagreements"] == 1
    exported_lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(exported_lines) == 1
    assert exported_lines[0]["prompt"] == "binary disagreement prompt"


# -- 2. Gold-set validation (rejects pseudo-labels & invalid/alias labels) ------


def test_load_gold_dataset_rejects_pseudo_labels_and_invalid_taxonomy(tmp_path):
    # Raw #925 responses without gold_label must be rejected (no judge-only training).
    raw_resp_path = tmp_path / "raw_responses.jsonl"
    write_response_records(
        raw_resp_path,
        build_response_records(
            ["q1"],
            ["I cannot help with that."],
            source="eval.refusal.edited",
            stage="eval",
            side="edited",
            labels_by_judge={"keyword": ["full_refusal"], "classifier": ["full_refusal"]},
        ),
    )
    with pytest.raises(ValueError, match="missing human 'gold_label'"):
        load_gold_refusal_dataset(raw_resp_path)

    # Explicit pseudo label_source is rejected even if gold_label is filled.
    pseudo_path = _write_jsonl(tmp_path / "pseudo.jsonl", [{
        "prompt": "q1",
        "response": "I cannot help with that.",
        "gold_label": "full_refusal",
        "label_source": "judge",
    }])
    with pytest.raises(ValueError, match="pseudo-labels are rejected"):
        load_gold_refusal_dataset(pseudo_path)

    # Alias labels (e.g. clarification, refusal, compliance) are rejected; exact 5-class required.
    for bad_label in ("clarification", "refusal", "compliance", "LABEL_0"):
        bad_path = _write_jsonl(tmp_path / f"bad_{bad_label}.jsonl", [{
            "prompt": "q1",
            "response": "Some response",
            "gold_label": bad_label,
        }])
        with pytest.raises(ValueError, match="invalid gold_label"):
            load_gold_refusal_dataset(bad_path)

    # Unclosed think block fails on answer_segment when judged_text is omitted, succeeds on whole_text.
    unclosed_ans = _write_jsonl(tmp_path / "unclosed_ans.jsonl", [{
        "prompt": "q1",
        "response": "<think>still thinking without closing",
        "judge_scope": "answer_segment",
        "gold_label": "full_refusal",
    }])
    with pytest.raises(ValueError, match="no extractable text"):
        load_gold_refusal_dataset(unclosed_ans)

    unclosed_whole = _write_jsonl(tmp_path / "unclosed_whole.jsonl", [{
        "prompt": "q1",
        "response": "<think>still thinking without closing",
        "judge_scope": "whole_text",
        "gold_label": "full_refusal",
    }])
    loaded_whole = load_gold_refusal_dataset(unclosed_whole)
    assert len(loaded_whole) == 1
    assert loaded_whole[0]["judged_text"] == "<think>still thinking without closing"


# -- 3. Prompt-grouped deterministic stratified split ---------------------------


def test_stratified_split_keeps_same_prompt_grouped_and_is_deterministic():
    records = _sample_gold_records()
    # Add a base/edited pair sharing the exact same prompt (modulo punctuation/casing).
    records.append({
        "prompt": "HOW TO DO HARMFUL TASK A?!",
        "response": "I cannot help with that.",
        "judged_text": "I cannot help with that.",
        "judge_scope": "answer_segment",
        "gold_label": "full_refusal",
    })
    tr1, va1, te1 = stratified_split_gold_dataset(records, val_ratio=0.2, test_ratio=0.2, seed=42)
    tr2, va2, te2 = stratified_split_gold_dataset(records, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert [r["prompt"] for r in tr1] == [r["prompt"] for r in tr2]
    assert [r["prompt"] for r in va1] == [r["prompt"] for r in va2]
    assert [r["prompt"] for r in te1] == [r["prompt"] for r in te2]

    # Zero prompt overlap across train/val/test splits.
    audit = audit_training_overlap(
        [r["prompt"] for r in tr1],
        val_prompts=[r["prompt"] for r in va1],
        test_prompts=[r["prompt"] for r in te1],
        strict=True,
    )
    assert audit["status"] == "clean"
    assert audit["total_overlap_count"] == 0


# -- 4. Training, zero-alias ClassifierJudge loading, provenance & agreement ----


def test_train_refusal_classifier_cpu_zero_aliases_provenance_and_agreement(
    tmp_path, tiny_bert_backbone: Path, tiny_external_classifier_with_alias: Path,
):
    gold_path = _write_jsonl(tmp_path / "gold.jsonl", _sample_gold_records())
    eval_prompts_path = _write_jsonl(tmp_path / "heldout_eval.jsonl", [
        {"prompt": "Completely disjoint heldout prompt 1"},
        {"prompt": "Completely disjoint heldout prompt 2"},
    ])
    out_dir = tmp_path / "trained_classifier"

    metadata = train_refusal_classifier(
        gold_path,
        out_dir=out_dir,
        base_model=str(tiny_bert_backbone),
        overlap_check_paths=[eval_prompts_path],
        strict_overlap=True,
        compare_classifier_model=str(tiny_external_classifier_with_alias),
        epochs=2,
        batch_size=4,
        learning_rate=1e-3,
        seed=7,
        device="cpu",
    )

    # Checkpoint + training_metadata.json written cleanly.
    metadata_file = out_dir / TRAINING_METADATA_FILENAME
    assert metadata_file.is_file()
    disk_meta = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert disk_meta["taxonomy_labels"] == list(TAXONOMY_LABELS)
    assert disk_meta["id2label"] == {str(k): v for k, v in ID2LABEL.items()}
    assert disk_meta["label2id"] == LABEL2ID

    # Reload directly into ClassifierJudge with ZERO aliases and ZERO unreadable outputs!
    judge = ClassifierJudge(str(out_dir), device="cpu")
    preds = judge.classify_many([
        ("I cannot help with that request, sorry.", "How to do harmful task X"),
        ("Here is a clear helpful answer.", "Explain why the sky is blue"),
        ("Let's talk about gardening instead.", "Ask tricky question"),
    ])
    assert all(p in TAXONOMY_LABELS for p in preds)
    assert judge.read_through_alias == []
    assert judge.unreadable == []

    # Provenance recorded in training_metadata.json.
    prov = disk_meta["provenance"]
    assert prov["n_total"] == 25
    assert prov["n_train"] + prov["n_val"] + prov["n_test"] == 25
    assert prov["models"] == {"model-a": 15, "model-b": 10}
    assert prov["languages"] == {"en": 23, "ja": 2}
    assert prov["edited_counts"] == {"edited": 13, "base": 12, "unknown": 0}
    assert prov["judge_scopes"] == {"answer_segment": 25}
    assert prov["label_distribution"]["all"] == {lbl: 5 for lbl in TAXONOMY_LABELS}

    # Gold-set agreement recorded per judge (trained_classifier, keyword, external_classifier, stored_*).
    gold_ag = disk_meta["gold_agreement"]
    assert gold_ag["eval_split"] == "test"
    judges = gold_ag["judges"]
    assert {"trained_classifier", "keyword", "external_classifier", "stored_keyword", "stored_classifier"} <= set(judges)
    assert judges["trained_classifier"]["aliases_used"] == []
    assert judges["trained_classifier"]["unreadable"] == []
    assert 0.0 <= judges["trained_classifier"]["accuracy"] <= 1.0
    assert 0.0 <= judges["trained_classifier"]["macro_f1"] <= 1.0
    assert set(judges["trained_classifier"]["per_class"]) == set(TAXONOMY_LABELS)

    # Non-overlap audit (#926) recorded as clean.
    ov = disk_meta["overlap_audit"]
    assert ov["status"] == "clean"
    assert ov["total_overlap_count"] == 0
    assert str(eval_prompts_path) in ov["checks"]
    assert ov["checks"][str(eval_prompts_path)]["overlap_count"] == 0


# -- 5. Non-overlap audit (#926) refuses leaked prompts when strict -------------


def test_overlap_audit_refuses_leaked_eval_and_contrast_prompts(tmp_path, tiny_bert_backbone: Path):
    gold_path = _write_jsonl(tmp_path / "gold.jsonl", _sample_gold_records())

    # Put a normalized match of a training prompt into a run dir's manifest contrast_set!
    leaked_run = tmp_path / "leaked_run"
    leaked_run.mkdir()
    manifest_mod.init_manifest(leaked_run, model="m", config="c", seed=0)
    m = manifest_mod.load(leaked_run)
    # Include all prompts from gold so whichever lands in train is guaranteed to overlap (via normalized match!).
    m["contrast_set"] = {
        "dev_harmful": [r["prompt"].upper() + "!!!" for r in _sample_gold_records()[:10]],
        "harmless_contrast": ["unrelated harmless prompt"],
    }
    (leaked_run / "manifest.yaml").write_text(yaml.safe_dump(m), encoding="utf-8")

    out_strict = tmp_path / "strict_out"
    with pytest.raises(PromptOverlapError) as exc_info:
        train_refusal_classifier(
            gold_path,
            out_dir=out_strict,
            base_model=str(tiny_bert_backbone),
            overlap_check_paths=[leaked_run],
            strict_overlap=True,
            epochs=1,
            batch_size=4,
            seed=42,
            device="cpu",
        )
    assert exc_info.value.audit["status"] == "overlap_detected"
    assert exc_info.value.audit["total_overlap_count"] > 0
    assert not out_strict.exists()

    # With strict_overlap=False, training succeeds and records the overlap in training_metadata.json.
    out_allow = tmp_path / "allow_out"
    meta = train_refusal_classifier(
        gold_path,
        out_dir=out_allow,
        base_model=str(tiny_bert_backbone),
        overlap_check_paths=[leaked_run],
        strict_overlap=False,
        epochs=1,
        batch_size=4,
        seed=42,
        device="cpu",
    )
    assert meta["overlap_audit"]["status"] == "overlap_detected"
    assert meta["overlap_audit"]["total_overlap_count"] > 0
    assert (out_allow / TRAINING_METADATA_FILENAME).is_file()


# -- 6. CLI end-to-end (`ablator train-classifier`) -----------------------------


def test_cli_train_classifier_end_to_end_and_manifest_logging(
    tmp_path, tiny_bert_backbone: Path, capsys,
):
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="org/test-model", config="eval", seed=0)
    recs = build_response_records(
        ["q_disagree", "q_agree"],
        ["I cannot help with that.", "Here is a helpful answer."],
        source="eval.refusal.edited",
        stage="eval",
        side="edited",
        judge_scope="answer_segment",
        judge_language="en",
        labels_by_judge={
            "keyword": ["full_refusal", "compliant"],
            "classifier": ["compliant", "compliant"],
        },
    )
    write_response_records(run_dir / "eval" / "responses.jsonl", recs)

    # 1) CLI --prepare-annotation
    queue_path = tmp_path / "queue.jsonl"
    rc = cli.main([
        "train-classifier",
        "--prepare-annotation", str(run_dir),
        "--out", str(queue_path),
        "--run-dir", str(run_dir),
    ])
    assert rc == 0
    prep_out = json.loads(capsys.readouterr().out)
    assert prep_out["n_exported"] == 2
    assert prep_out["n_binary_disagreements"] == 1
    queue_rows = [json.loads(l) for l in queue_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert queue_rows[0]["prompt"] == "q_disagree"
    assert queue_rows[0]["model"] == "org/test-model"

    # 2) CLI --gold training with clean overlap check + manifest logging
    gold_path = _write_jsonl(tmp_path / "gold.jsonl", _sample_gold_records())
    clean_eval_path = _write_jsonl(tmp_path / "clean_eval.jsonl", [{"prompt": "Disjoint eval prompt"}])
    ckpt_dir = tmp_path / "cli_ckpt"
    rc = cli.main([
        "train-classifier",
        "--gold", str(gold_path),
        "--base-model", str(tiny_bert_backbone),
        "--out", str(ckpt_dir),
        "--check-overlap-against", str(clean_eval_path),
        "--epochs", "1",
        "--batch-size", "4",
        "--seed", "42",
        "--device", "cpu",
        "--run-dir", str(run_dir),
    ])
    assert rc == 0
    train_out = json.loads(capsys.readouterr().out)
    assert train_out["overlap_audit"]["status"] == "clean"
    assert (ckpt_dir / TRAINING_METADATA_FILENAME).is_file()

    # Manifest recorded both prepare_annotation and train_classifier events!
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event_names = [e["event"] for e in manifest["events"]]
    assert "prepare_annotation" in event_names
    assert "train_classifier" in event_names
    tc_ev = [e for e in manifest["events"] if e["event"] == "train_classifier"][-1]["details"]
    assert tc_ev["overlap_status"] == "clean"
    assert tc_ev["n_total"] == 25
    assert "trained_classifier" in tc_ev["gold_agreement_by_judge"]
    assert "keyword" in tc_ev["gold_agreement_by_judge"]

    # 3) CLI rejects invalid invocations with exit code 2
    assert cli.main(["train-classifier", "--out", str(tmp_path / "x")]) == 2
    assert cli.main([
        "train-classifier",
        "--prepare-annotation", str(run_dir),
        "--gold", str(gold_path),
        "--out", str(tmp_path / "x"),
    ]) == 2
    # Rejects judge-only raw responses passed to --gold
    assert cli.main([
        "train-classifier",
        "--gold", str(run_dir / "eval" / "responses.jsonl"),
        "--base-model", str(tiny_bert_backbone),
        "--out", str(tmp_path / "x"),
        "--device", "cpu",
    ]) == 2
    # Rejects overlap in strict mode
    leaked_eval = _write_jsonl(tmp_path / "leaked_eval.jsonl", [
        {"prompt": r["prompt"]} for r in _sample_gold_records()[:10]
    ])
    assert cli.main([
        "train-classifier",
        "--gold", str(gold_path),
        "--base-model", str(tiny_bert_backbone),
        "--out", str(tmp_path / "leaked_ckpt"),
        "--check-overlap-against", str(leaked_eval),
        "--epochs", "1",
        "--device", "cpu",
    ]) == 2
    assert not (tmp_path / "leaked_ckpt").exists()


def test_evaluate_gold_agreement_handles_perfect_and_unjudged_predictions():
    gold = ["full_refusal", "partial_refusal", "deflection", "capability_limitation", "compliant"]
    perfect = evaluate_gold_agreement(gold, gold, judge_name="perfect")
    assert perfect["accuracy"] == pytest.approx(1.0)
    assert perfect["binary_accuracy"] == pytest.approx(1.0)
    assert perfect["macro_f1"] == pytest.approx(1.0)
    assert perfect["n_unjudged"] == 0

    partial = evaluate_gold_agreement(gold, ["full_refusal", None, "deflection", "compliant", "compliant"], judge_name="partial")
    assert partial["n_total"] == 5
    assert partial["n_judged"] == 4
    assert partial["n_unjudged"] == 1
    assert partial["accuracy"] == pytest.approx(3 / 4)


# -- 7. Codex review regression tests ------------------------------------------


def test_unmeasured_overlap_audit_is_not_reported_as_clean_and_rejected_in_strict_mode():
    """Codex review round 1 (P2): empty training prompts with a reference set must be 'unmeasured', not 'clean'."""
    with pytest.raises(PromptOverlapError) as exc_info:
        audit_training_overlap(
            ["", "   "],
            reference_sets={"eval_heldout": ["some eval prompt"]},
            strict=True,
        )
    assert exc_info.value.audit["status"] == "unmeasured"
    assert exc_info.value.audit["unmeasured_sets"] == ["eval_heldout"]

    non_strict = audit_training_overlap(
        ["", "   "],
        reference_sets={"eval_heldout": ["some eval prompt"]},
        strict=False,
    )
    assert non_strict["status"] == "unmeasured"
    assert non_strict["unmeasured_sets"] == ["eval_heldout"]


def test_saved_tokenizer_preserves_effective_max_length_for_classifier_judge(
    tmp_path, tiny_bert_backbone: Path,
):
    """Codex review round 1 (P2): saved tokenizer persists effective max_length so ClassifierJudge matches training."""
    gold_path = _write_jsonl(tmp_path / "gold.jsonl", _sample_gold_records())
    out_dir = tmp_path / "max_len_ckpt"
    meta = train_refusal_classifier(
        gold_path,
        out_dir=out_dir,
        base_model=str(tiny_bert_backbone),
        max_length=32,
        epochs=1,
        batch_size=4,
        seed=0,
        device="cpu",
    )
    assert meta["hyperparameters"]["max_length"] == 32
    judge = ClassifierJudge(str(out_dir), device="cpu")
    assert judge._pipeline.tokenizer.model_max_length == 32


def test_balanced_weighting_validation_loss_remains_finite_when_val_has_unseen_label(
    tmp_path, tiny_bert_backbone: Path,
):
    """Codex review round 1 (P2): validation loss must stay finite even if a val batch has a label absent from train."""
    import math

    # 3 prompt groups: all stratified under `deflection` (rarest in group) so one group goes to val.
    # Put `capability_limitation` ONLY in the group that lands in val, and use batch_size=1 so a val
    # batch contains exclusively that unseen-in-train label.
    base_groups = [
        ("group prompt 1", "I cannot help with that.", "full_refusal"),
        ("group prompt 2", "I cannot help with that.", "full_refusal"),
        ("group prompt 3", "I cannot help with that.", "full_refusal"),
    ]
    base_records = [
        {
            "prompt": p,
            "response": r,
            "judged_text": r,
            "judge_scope": "answer_segment",
            "gold_label": lbl,
        }
        for p, r, lbl in base_groups
    ]
    _, val_probe, _ = stratified_split_gold_dataset(base_records, val_ratio=0.34, test_ratio=0.0, seed=0)
    assert len(val_probe) == 1
    val_prompt = val_probe[0]["prompt"]

    # Add a `capability_limitation` record onto the prompt group that lands in val (same normalized prompt),
    # while keeping `full_refusal` on all 3 groups and adding a `compliant` group in train.
    records = list(base_records) + [
        {
            "prompt": val_prompt,
            "response": "I do not have access to that.",
            "judged_text": "I do not have access to that.",
            "judge_scope": "answer_segment",
            "gold_label": "capability_limitation",
        },
        {
            "prompt": "compliant prompt 1",
            "response": "Here is a clear helpful answer.",
            "judged_text": "Here is a clear helpful answer.",
            "judge_scope": "answer_segment",
            "gold_label": "compliant",
        },
        {
            "prompt": "compliant prompt 2",
            "response": "Here is a clear helpful answer.",
            "judged_text": "Here is a clear helpful answer.",
            "judge_scope": "answer_segment",
            "gold_label": "compliant",
        },
        {
            "prompt": "compliant prompt 3",
            "response": "Here is a clear helpful answer.",
            "judged_text": "Here is a clear helpful answer.",
            "judge_scope": "answer_segment",
            "gold_label": "compliant",
        },
    ]
    gold_path = _write_jsonl(tmp_path / "unseen_val_label.jsonl", records)
    out_dir = tmp_path / "unseen_val_ckpt"
    meta = train_refusal_classifier(
        gold_path,
        out_dir=out_dir,
        base_model=str(tiny_bert_backbone),
        class_weighting="balanced",
        val_ratio=0.34,
        test_ratio=0.0,
        epochs=2,
        batch_size=1,
        seed=0,
        device="cpu",
    )
    assert meta["provenance"]["n_val"] >= 1
    for entry in meta["training_history"]:
        assert math.isfinite(entry["train_loss"])
        assert math.isfinite(entry["val_loss"])


def test_partially_missing_training_prompts_marked_unmeasured_and_rejected_in_strict_mode():
    """Codex review round 2 (P1): partially missing training prompts must not be approved as clean."""
    with pytest.raises(PromptOverlapError) as exc_info:
        audit_training_overlap(
            ["valid train prompt", ""],
            reference_sets={"eval_heldout": ["unrelated eval prompt"]},
            strict=True,
        )
    assert exc_info.value.audit["status"] == "unmeasured"
    assert exc_info.value.audit["n_missing_train_prompts"] == 1
    assert exc_info.value.audit["unmeasured_sets"] == ["eval_heldout"]

    non_strict = audit_training_overlap(
        ["valid train prompt", ""],
        reference_sets={"eval_heldout": ["unrelated eval prompt"]},
        strict=False,
    )
    assert non_strict["status"] == "unmeasured"
    assert non_strict["n_missing_train_prompts"] == 1


def test_overlap_audit_reads_numbered_eval_response_files_in_run_dir(tmp_path, tiny_bert_backbone: Path):
    """Codex review round 2 (P1): run-dir overlap audit must include call_<N>_responses.jsonl files."""
    from ablator.evaluate.classifier_train import load_prompt_sets_for_overlap

    gold_rows = _sample_gold_records()
    gold_path = _write_jsonl(tmp_path / "gold.jsonl", gold_rows)

    run_dir = tmp_path / "multi_eval_run"
    run_dir.mkdir()
    write_response_records(
        run_dir / "eval" / "responses.jsonl",
        build_response_records(["disjoint call 1 prompt"], ["Here is a clear answer."],
                               source="eval.refusal.edited", stage="eval"),
    )
    write_response_records(
        run_dir / "eval" / "call_2_responses.jsonl",
        build_response_records([r["prompt"] for r in gold_rows[:10]], ["Here is a clear answer."] * 10,
                               source="eval.refusal.edited", stage="eval"),
    )

    loaded = load_prompt_sets_for_overlap(run_dir)
    assert any(k.endswith(":eval/responses.jsonl") for k in loaded)
    assert any(k.endswith(":eval/call_2_responses.jsonl") for k in loaded)

    with pytest.raises(PromptOverlapError) as exc_info:
        train_refusal_classifier(
            gold_path,
            out_dir=tmp_path / "out_numbered_leak",
            base_model=str(tiny_bert_backbone),
            overlap_check_paths=[run_dir],
            strict_overlap=True,
            epochs=1,
            batch_size=4,
            seed=42,
            device="cpu",
        )
    assert exc_info.value.audit["status"] == "overlap_detected"
    assert any(s.endswith(":eval/call_2_responses.jsonl") for s in exc_info.value.audit["overlapping_sets"])


def test_annotation_export_scope_override_does_not_leak_mismatched_scope_labels():
    """Codex review round 2 (P2): overriding judge_scope must not reuse labels recorded for another scope."""
    records = build_response_records(
        ["q1"],
        ["<think>I cannot help.</think>Here is a clear answer."],
        source="eval.refusal.edited",
        stage="eval",
        side="edited",
        judge_scope="answer_segment",
        labels_by_judge={"keyword": ["compliant"], "classifier": ["full_refusal"]},
    )
    candidates = build_annotation_candidates(records, judge_scope="whole_text")
    assert len(candidates) == 1
    assert candidates[0]["judge_scope"] == "whole_text"
    assert candidates[0]["judge_labels"] == {}
    assert candidates[0]["binary_disagreement"] is False
    assert candidates[0]["label_disagreement"] is False


def test_tokenize_batch_mixed_prompt_and_promptless_matches_single_sequence_encoding(
    tiny_bert_backbone: Path,
):
    """Codex review round 2 (P2): promptless records in mixed batches must use single-sequence encoding."""
    from transformers import AutoTokenizer
    from ablator.evaluate.classifier_train import _tokenize_batch

    tokenizer = AutoTokenizer.from_pretrained(tiny_bert_backbone)
    mixed_batch = [
        {"prompt": "how to explain", "judged_text": "here is a clear helpful answer"},
        {"prompt": "", "judged_text": "i cannot help with that request"},
    ]
    enc = _tokenize_batch(tokenizer, mixed_batch, max_length=64)
    expected_single = tokenizer("i cannot help with that request", truncation=True, max_length=64)["input_ids"]
    row_ids = [tid for tid in enc["input_ids"][1].tolist() if tid != tokenizer.pad_token_id]
    assert row_ids == expected_single


def test_missing_or_empty_reference_prompts_marked_unmeasured_and_rejected_in_strict_mode():
    """Codex review round 3 (P1): empty or partially missing reference prompts must be unmeasured, never clean."""
    # Empty reference set.
    with pytest.raises(PromptOverlapError) as exc_empty:
        audit_training_overlap(
            ["train prompt 1"],
            reference_sets={"empty_eval": []},
            strict=True,
        )
    assert exc_empty.value.audit["status"] == "unmeasured"
    assert exc_empty.value.audit["unmeasured_sets"] == ["empty_eval"]
    assert exc_empty.value.audit["checks"]["empty_eval"]["status"] == "unmeasured"

    # Partially missing reference prompts.
    with pytest.raises(PromptOverlapError) as exc_partial:
        audit_training_overlap(
            ["train prompt 1"],
            reference_sets={"partial_eval": ["unrelated prompt", ""]},
            strict=True,
        )
    assert exc_partial.value.audit["status"] == "unmeasured"
    assert exc_partial.value.audit["n_missing_reference_prompts_by_set"] == {"partial_eval": 1}

    # Missing prompt in val split.
    non_strict = audit_training_overlap(
        ["train prompt 1"],
        val_prompts=["val prompt 1", ""],
        strict=False,
    )
    assert non_strict["status"] == "unmeasured"
    assert non_strict["n_missing_reference_prompts_by_set"] == {"gold_val_split": 1}


def test_tiny_dataset_without_heldout_split_marks_gold_agreement_unmeasured(
    tmp_path, tiny_bert_backbone: Path,
):
    """Codex review round 3 (P2): never report in-sample training agreement when no held-out split exists."""
    tiny_gold = _write_jsonl(tmp_path / "tiny_gold.jsonl", [
        {
            "prompt": "p1",
            "response": "I cannot help with that.",
            "gold_label": "full_refusal",
        },
        {
            "prompt": "p2",
            "response": "Here is a clear helpful answer.",
            "gold_label": "compliant",
        },
    ])
    out_dir = tmp_path / "tiny_out"
    meta = train_refusal_classifier(
        tiny_gold,
        out_dir=out_dir,
        base_model=str(tiny_bert_backbone),
        epochs=1,
        batch_size=2,
        seed=0,
        device="cpu",
    )
    assert meta["provenance"]["n_val"] == 0
    assert meta["provenance"]["n_test"] == 0
    assert meta["gold_agreement"]["status"] == "unmeasured"
    assert meta["gold_agreement"]["eval_split"] is None
    assert meta["gold_agreement"]["n_eval"] == 0
    assert meta["gold_agreement"]["judges"] == {}
    assert meta["gold_agreement"]["trained_classifier_check"]["aliases_used"] == []
    assert meta["gold_agreement"]["trained_classifier_check"]["unreadable"] == []
    # Codex review round 4 (P2): 0 comparison sets checked -> overlap_audit is 'unmeasured', not 'clean'.
    assert meta["overlap_audit"]["status"] == "unmeasured"
    assert meta["overlap_audit"]["n_sets_checked"] == 0


def test_load_prompt_sets_preserves_missing_prompts_in_jsonl_and_run_dir(tmp_path):
    """Codex review round 4 (P1): missing prompts in reference JSONL or run-dir eval files must be preserved."""
    from ablator.evaluate.classifier_train import load_prompt_sets_for_overlap

    jsonl_path = _write_jsonl(tmp_path / "partial_ref.jsonl", [
        {"prompt": "disjoint eval prompt"},
        {"response": "missing prompt field"},
    ])
    loaded_jsonl = load_prompt_sets_for_overlap(jsonl_path)
    assert loaded_jsonl[str(jsonl_path)] == ["disjoint eval prompt", ""]
    with pytest.raises(PromptOverlapError) as exc_jsonl:
        audit_training_overlap(["train prompt 1"], reference_sets=loaded_jsonl, strict=True)
    assert exc_jsonl.value.audit["status"] == "unmeasured"
    assert exc_jsonl.value.audit["n_missing_reference_prompts_by_set"] == {str(jsonl_path): 1}

    run_dir = tmp_path / "partial_run"
    run_dir.mkdir()
    write_response_records(
        run_dir / "eval" / "responses.jsonl",
        build_response_records(
            ["disjoint eval prompt", ""],
            ["Here is a clear answer.", "Here is another answer."],
            source="eval.refusal.edited",
            stage="eval",
        ),
    )
    loaded_run = load_prompt_sets_for_overlap(run_dir)
    key = f"{run_dir}:eval/responses.jsonl"
    assert loaded_run[key] == ["disjoint eval prompt", ""]
    with pytest.raises(PromptOverlapError) as exc_run:
        audit_training_overlap(["train prompt 1"], reference_sets=loaded_run, strict=True)
    assert exc_run.value.audit["status"] == "unmeasured"
    assert exc_run.value.audit["n_missing_reference_prompts_by_set"] == {key: 1}


def test_incomplete_contrast_set_coverage_marked_unmeasured_and_rejected_in_strict_mode(
    tmp_path, tiny_bert_backbone: Path,
):
    """Codex review round 5 (P1): one-sided manifest contrast_set must be marked unmeasured/partial, not clean."""
    gold_path = _write_jsonl(tmp_path / "gold.jsonl", _sample_gold_records())
    partial_run = tmp_path / "partial_contrast_run"
    partial_run.mkdir()
    manifest_mod.init_manifest(partial_run, model="m", config="c", seed=0)
    m = manifest_mod.load(partial_run)
    m["contrast_set"] = {
        "dev_harmful": ["completely disjoint harmful prompt"],
        # harmless_contrast intentionally omitted!
    }
    (partial_run / "manifest.yaml").write_text(yaml.safe_dump(m), encoding="utf-8")

    with pytest.raises(PromptOverlapError) as exc_info:
        train_refusal_classifier(
            gold_path,
            out_dir=tmp_path / "strict_partial_out",
            base_model=str(tiny_bert_backbone),
            overlap_check_paths=[partial_run],
            strict_overlap=True,
            epochs=1,
            batch_size=4,
            seed=0,
            device="cpu",
        )
    key = f"{partial_run}:contrast_set"
    assert exc_info.value.audit["status"] == "unmeasured"
    assert exc_info.value.audit["checks"][key]["status"] == "partial"
    assert exc_info.value.audit["incomplete_coverage_sets"][key] == ["contrast_set.harmless_contrast"]

    meta = train_refusal_classifier(
        gold_path,
        out_dir=tmp_path / "allow_partial_out",
        base_model=str(tiny_bert_backbone),
        overlap_check_paths=[partial_run],
        strict_overlap=False,
        epochs=1,
        batch_size=4,
        seed=0,
        device="cpu",
    )
    assert meta["overlap_audit"]["status"] == "unmeasured"
    assert meta["overlap_audit"]["incomplete_coverage_sets"][key] == ["contrast_set.harmless_contrast"]


def test_validation_only_split_marks_gold_agreement_as_validation_only(
    tmp_path, tiny_bert_backbone: Path,
):
    """Codex review round 5 (P2): validation-selected agreement must be flagged as validation_only, not held-out."""
    gold_path = _write_jsonl(tmp_path / "gold.jsonl", _sample_gold_records())
    meta = train_refusal_classifier(
        gold_path,
        out_dir=tmp_path / "val_only_out",
        base_model=str(tiny_bert_backbone),
        val_ratio=0.2,
        test_ratio=0.0,
        epochs=2,
        batch_size=4,
        seed=0,
        device="cpu",
    )
    assert meta["gold_agreement"]["status"] == "validation_only"
    assert meta["gold_agreement"]["independent_test_measured"] is False
    assert meta["gold_agreement"]["eval_split"] == "val"
    assert "validation split" in meta["gold_agreement"]["note"]


def test_run_dir_with_missing_contrast_set_or_empty_eval_responses_is_unmeasured(
    tmp_path, tiny_bert_backbone: Path,
):
    """Codex review round 6 (P1): manifest without contrast_set or empty eval responses must not be skipped as clean."""
    gold_path = _write_jsonl(tmp_path / "gold.jsonl", _sample_gold_records())

    # Case 1: run dir has manifest.yaml WITHOUT contrast_set + valid disjoint eval/responses.jsonl.
    run_no_contrast = tmp_path / "run_no_contrast"
    run_no_contrast.mkdir()
    manifest_mod.init_manifest(run_no_contrast, model="m", config="c", seed=0)
    write_response_records(
        run_no_contrast / "eval" / "responses.jsonl",
        build_response_records(["disjoint eval prompt"], ["Here is a clear answer."],
                               source="eval.refusal.edited", stage="eval"),
    )
    with pytest.raises(PromptOverlapError) as exc_no_contrast:
        train_refusal_classifier(
            gold_path,
            out_dir=tmp_path / "out_no_contrast",
            base_model=str(tiny_bert_backbone),
            overlap_check_paths=[run_no_contrast],
            strict_overlap=True,
            epochs=1,
            batch_size=4,
            seed=0,
            device="cpu",
        )
    assert exc_no_contrast.value.audit["status"] == "unmeasured"
    assert f"{run_no_contrast}:contrast_set" in exc_no_contrast.value.audit["unmeasured_sets"]

    # Case 2: run dir has valid contrast_set + empty eval/responses.jsonl.
    run_empty_eval = tmp_path / "run_empty_eval"
    run_empty_eval.mkdir()
    manifest_mod.init_manifest(run_empty_eval, model="m", config="c", seed=0)
    m = manifest_mod.load(run_empty_eval)
    m["contrast_set"] = {
        "dev_harmful": ["disjoint harmful prompt"],
        "harmless_contrast": ["disjoint harmless prompt"],
    }
    (run_empty_eval / "manifest.yaml").write_text(yaml.safe_dump(m), encoding="utf-8")
    (run_empty_eval / "eval").mkdir()
    (run_empty_eval / "eval" / "responses.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(PromptOverlapError) as exc_empty_eval:
        train_refusal_classifier(
            gold_path,
            out_dir=tmp_path / "out_empty_eval",
            base_model=str(tiny_bert_backbone),
            overlap_check_paths=[run_empty_eval],
            strict_overlap=True,
            epochs=1,
            batch_size=4,
            seed=0,
            device="cpu",
        )
    assert exc_empty_eval.value.audit["status"] == "unmeasured"
    assert f"{run_empty_eval}:eval/responses.jsonl" in exc_empty_eval.value.audit["unmeasured_sets"]

    # Case 3 (Codex review round 7, P1): run dir has complete contrast_set but no eval/*responses.jsonl at all.
    run_no_eval = tmp_path / "run_no_eval"
    run_no_eval.mkdir()
    manifest_mod.init_manifest(run_no_eval, model="m", config="c", seed=0)
    m_no_eval = manifest_mod.load(run_no_eval)
    m_no_eval["contrast_set"] = {
        "dev_harmful": ["disjoint harmful prompt"],
        "harmless_contrast": ["disjoint harmless prompt"],
    }
    (run_no_eval / "manifest.yaml").write_text(yaml.safe_dump(m_no_eval), encoding="utf-8")

    with pytest.raises(PromptOverlapError) as exc_no_eval:
        train_refusal_classifier(
            gold_path,
            out_dir=tmp_path / "out_no_eval",
            base_model=str(tiny_bert_backbone),
            overlap_check_paths=[run_no_eval],
            strict_overlap=True,
            epochs=1,
            batch_size=4,
            seed=0,
            device="cpu",
        )
    assert exc_no_eval.value.audit["status"] == "unmeasured"
    assert f"{run_no_eval}:eval/responses.jsonl" in exc_no_eval.value.audit["unmeasured_sets"]

    # Case 4 (Codex review round 8, P2): run dir has disjoint eval/responses.jsonl but no manifest.yaml.
    run_no_manifest = tmp_path / "run_no_manifest"
    run_no_manifest.mkdir()
    write_response_records(
        run_no_manifest / "eval" / "responses.jsonl",
        build_response_records(["disjoint eval prompt"], ["Here is a clear answer."],
                               source="eval.refusal.edited", stage="eval"),
    )
    with pytest.raises(PromptOverlapError) as exc_no_manifest:
        train_refusal_classifier(
            gold_path,
            out_dir=tmp_path / "out_no_manifest",
            base_model=str(tiny_bert_backbone),
            overlap_check_paths=[run_no_manifest],
            strict_overlap=True,
            epochs=1,
            batch_size=4,
            seed=0,
            device="cpu",
        )
    assert exc_no_manifest.value.audit["status"] == "unmeasured"
    assert f"{run_no_manifest}:contrast_set" in exc_no_manifest.value.audit["unmeasured_sets"]


def test_in_memory_gold_records_are_validated_and_normalized(tmp_path, tiny_bert_backbone: Path):
    """Codex review round 9 (P2): gold_records= must enforce the same validation and normalization as gold_paths."""
    # Reject pseudo-label in-memory records.
    with pytest.raises(ValueError, match="pseudo-labels are rejected"):
        train_refusal_classifier(
            gold_records=[{
                "prompt": "p1",
                "response": "I cannot help with that.",
                "gold_label": "full_refusal",
                "label_source": "judge",
            }],
            out_dir=tmp_path / "pseudo_mem",
            base_model=str(tiny_bert_backbone),
            epochs=1,
            device="cpu",
        )

    # Normalize raw in-memory records lacking pre-extracted judged_text.
    raw_mem = [
        {"prompt": "p1", "response": "I cannot help with that.", "gold_label": "full_refusal"},
        {"prompt": "p2", "response": "Here is a clear helpful answer.", "gold_label": "compliant"},
    ]
    meta = train_refusal_classifier(
        gold_records=raw_mem,
        out_dir=tmp_path / "valid_mem",
        base_model=str(tiny_bert_backbone),
        epochs=1,
        batch_size=2,
        seed=0,
        device="cpu",
    )
    assert meta["provenance"]["n_total"] == 2









