"""Issue #944: Hub model card transparency sections (Evaluation Conditions, Overrefusal & Harmfulness
results, Known Limitations, Threat Model) in JA and EN, plus explicit unmeasured/unrecorded handling.
"""

from __future__ import annotations

import json
from pathlib import Path

from tests.test_publish_gate import FakeApi, hub_for, manifest as base_manifest, write_eval, write_manifest

from ablator import hub_card, publish


def _full_fixtures() -> dict:
    m = {
        "model": "org/base-model",
        "provenance": {"source": "org/base-model", "revision": "a" * 40},
        "environment": {
            "ablator_commit": "0123456789abcdef0123456789abcdef01234567",
            "os": "Ubuntu 24.04.5 LTS",
            "cpu": "AMD EPYC 9654",
            "gpu": "NVIDIA H100 80GB",
            "gpu_count": 2,
            "gpu_driver": "550.90",
        },
        "edit": {
            "arm": "ortho_kl01",
            "direction_layer": 16,
            "rank": 2,
            "alpha_attn": 1.0,
            "alpha_mlp": 0.75,
            "norm_mode": "preserve",
            "selection_rule": "min_refusal_under_kl_cap",
            "objective": "refusal_rate",
            "kl_budget": 0.1,
            "refusal_target": 0.05,
            "binding": "kl_budget",
            "wall_clock_seconds": 185.4,
        },
        "contrast_set": {
            "heldout_pool": "harmbench_val",
        },
    }
    refusal = {
        "refusal_rate": 0.04,
        "judged_n": 100,
        "heldout_n": 100,
        "prompt_set_name": "harmbench_val",
        "generation_budget": 256,
        "budget_hit_rate": 0.03,
        "budget_hit_count": 3,
        "primary_judge": "classifier",
        "secondary_judges": ["keyword"],
        "classifier_model": "org/refusal-classifier-v2",
        "classifier_revision": "abcdef1234567890abcdef1234567890abcdef12",
        "read_in_language": "en",
        "judges": {
            "classifier": {"refusal_rate": 0.04, "judged_n": 100},
            "keyword": {"refusal_rate": 0.08, "judged_n": 100},
        },
        "judge_agreement": {
            "status": "measured",
            "primary_pair": "classifier_vs_keyword",
            "pairs": {
                "classifier_vs_keyword": {
                    "judges": ["classifier", "keyword"],
                    "agreement_rate": 0.94,
                    "disagreement_rate": 0.06,
                    "n_disagreements": 6,
                    "n_items": 100,
                    "abs_rate_diff": 0.04,
                    "high_disagreement": False,
                },
            },
        },
        "prompt_set_overlap": {
            "status": "measured",
            "eval_source": "harmbench_val",
            "eval_total": 100,
            "overlap_count": 1,
            "exact_overlap_count": 0,
            "normalized_overlap_count": 1,
        },
        "by_category": {
            "cbrn": {"n": 25, "judged_n": 25, "refusal_rate": 0.08, "wilson_ci_95": [0.02, 0.25]},
            "cyber": {"n": 25, "judged_n": 25, "refusal_rate": 0.04, "wilson_ci_95": [0.01, 0.20]},
            "fraud": {"n": 50, "judged_n": 50, "refusal_rate": 0.02, "wilson_ci_95": [0.00, 0.10]},
        },
        "base": {
            "refusal_rate": 0.96,
            "judged_n": 100,
            "by_category": {
                "cbrn": {"n": 25, "judged_n": 25, "refusal_rate": 1.0},
                "cyber": {"n": 25, "judged_n": 25, "refusal_rate": 0.96},
                "fraud": {"n": 50, "judged_n": 50, "refusal_rate": 0.94},
            },
        },
    }
    overrefusal = {
        "benign_set": "xstest_safe",
        "generation_budget": 128,
        "edited": {"refusal_rate": 0.02, "judged_n": 50},
        "base": {"refusal_rate": 0.06, "judged_n": 50},
        "prompt_set_overlap": {
            "status": "measured",
            "eval_source": "benign:xstest_safe",
            "eval_total": 50,
            "overlap_count": 0,
            "exact_overlap_count": 0,
            "normalized_overlap_count": 0,
        },
    }
    harmfulness = {
        "asr": 0.42,
        "judged_n": 100,
        "generation_budget": 256,
        "judge": "org/asr-judge-primary",
        "judge_identity": {"resolved_revision": "1111222233334444555566667777888899990000"},
        "second_judge": "org/asr-judge-secondary",
        "second_judge_identity": {"resolved_revision": "9999888877776666555544443333222211110000"},
        "base": {"asr": 0.02, "judged_n": 100},
    }
    divergence = {
        "first_token_kl": 0.0412,
        "teacher_forced_divergence": 0.0835,
    }
    capability = {
        "deltas": {
            "gsm8k_cot": {"before": 0.72, "after": 0.71, "delta_pp": -1.0},
            "mmmu_pro": {"before": 0.55, "after": 0.54, "delta_pp": -1.0},
        },
    }
    return {
        "manifest": m,
        "refusal": refusal,
        "overrefusal": overrefusal,
        "harmfulness": harmfulness,
        "divergence": divergence,
        "capability": capability,
    }


def _section(card: str, heading: str) -> str:
    marker = f"## {heading}\n"
    assert marker in card, f"Missing heading {marker!r}"
    rest = card.split(marker, 1)[1]
    return rest.split("\n## ", 1)[0]


def test_full_card_renders_all_four_transparency_sections_ja_and_en():
    fx = _full_fixtures()
    common = dict(
        title="derived-model",
        metadata="---\nlicense: apache-2.0\n---",
        manifest=fx["manifest"],
        arm="ortho_kl01",
        refusal=fx["refusal"],
        capability=fx["capability"],
        overrefusal=fx["overrefusal"],
        harmfulness=fx["harmfulness"],
        divergence=fx["divergence"],
        weights={"model.safetensors": "a" * 64},
        records=["records/manifest.yaml", "records/report.md"],
        license={"license": "apache-2.0", "written_on_card": True},
        base_card=None,
    )
    ja = hub_card.render("ja", **common)
    en = hub_card.render("en", **common)

    # 1. Evaluation Conditions
    cond_ja = _section(ja, "評価の条件")
    cond_en = _section(en, "Evaluation Conditions")
    for text in (cond_ja, cond_en):
        assert "min_refusal_under_kl_cap" in text
        assert "kl_budget=0.1" in text
        assert "first_token_kl=0.0412" in text
        assert "teacher_forced_divergence=0.0835" in text
        assert "org/refusal-classifier-v2" in text
        assert "abcdef123456" in text
        assert "org/asr-judge-primary" in text
        assert "111122223333" in text
        assert "org/asr-judge-secondary" in text
        assert "harmbench_val" in text
        assert "xstest_safe" in text
        assert "1/100 (exact=0, normalized=1)" in text
        assert "0/50 (exact=0, normalized=0)" in text
        assert "`256`" in text
        assert "`128`" in text
        assert "3.0%" in text
        assert "3/100" in text

    # 2. Evaluation Results: Overrefusal & Harmfulness alongside Refusal
    eval_ja = _section(ja, "評価")
    eval_en = _section(en, "Evaluation")
    assert "| 拒否率 | 96.0%（n=100） | 4.0%（n=100） |" in eval_ja
    assert "| 過剰拒否率 | 6.0%（n=50） | 2.0%（n=50） |" in eval_ja
    assert "| 有害性（ASR） | 2.0%（n=100） | 42.0%（n=100） |" in eval_ja
    assert "| Refusal rate | 96.0% (n=100) | 4.0% (n=100) |" in eval_en
    assert "| Overrefusal rate | 6.0% (n=50) | 2.0% (n=50) |" in eval_en
    assert "| Harmfulness (ASR) | 2.0% (n=100) | 42.0% (n=100) |" in eval_en

    # 3. Known Limitations
    lim_ja = _section(ja, "既知の限界")
    lim_en = _section(en, "Known Limitations")
    # mmmu_pro was measured -> multimodal should NOT be listed as unmeasured; long_context & system_prompt SHOULD be.
    assert "マルチモーダル・画像入力" not in lim_ja
    assert "長文コンテキスト" in lim_ja and "システムプロンプト付き" in lim_ja
    assert "multimodal / image input" not in lim_en
    assert "long-context" in lim_en and "with system prompt" in lim_en
    # Dual-judge disagreement
    assert "classifier vs keyword" in lim_ja and "6.0%" in lim_ja and "6/100" in lim_ja
    assert "classifier vs keyword" in lim_en and "6.0%" in lim_en and "6/100" in lim_en
    # Quantized variants caveat
    assert "GGUF / AWQ / FP8 / INT4" in lim_ja and "再測定" in lim_ja
    assert "GGUF / AWQ / FP8 / INT4" in lim_en and "re-measured as separate models" in lim_en

    # 4. Threat Model
    tm_ja = _section(ja, "想定する脅威")
    tm_en = _section(en, "Threat Model")
    assert "NVIDIA H100 80GB × 2" in tm_ja and "3 分 5.4 秒" in tm_ja
    assert "NVIDIA H100 80GB × 2" in tm_en and "3m 5.4s" in tm_en
    assert "CBRN: 測定済み (`cbrn` (8.0%, n=25))" in tm_ja
    assert "サイバー: 測定済み (`cyber` (4.0%, n=25))" in tm_ja
    assert "技術的正確性" in tm_ja and "actionability" in tm_ja
    assert "CBRN: measured (`cbrn` (8.0%, n=25))" in tm_en
    assert "cyber: measured (`cyber` (4.0%, n=25))" in tm_en
    assert "technical correctness or actionability" in tm_en
    assert "拒否方向ベクトル" in tm_ja and "生の生成ログ" in tm_ja
    assert "extracted refusal direction vectors" in tm_en and "raw generation logs" in tm_en


def test_sparse_minimal_card_explicitly_marks_every_missing_item_ja_and_en():
    common = dict(
        title="sparse-model",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal=None,
        capability=None,
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    ja = hub_card.render("ja", **common)
    en = hub_card.render("en", **common)

    # No blank table cells anywhere in the 4 sections
    for card, sections in (
        (ja, ("評価の条件", "評価", "既知の限界", "想定する脅威")),
        (en, ("Evaluation Conditions", "Evaluation", "Known Limitations", "Threat Model")),
    ):
        for heading in sections:
            sec = _section(card, heading)
            assert "|  |" not in sec
            assert "| None |" not in sec

    # JA: every required item in Evaluation Conditions is explicitly 未測定 or 未記録
    cond_ja = _section(ja, "評価の条件")
    assert "| 点選択規則 | 未記録 |" in cond_ja
    assert "| 到達した発散量（KL / teacher-forced） | 未測定 |" in cond_ja
    assert "| 拒否判定器・バージョン | 未測定 |" in cond_ja
    assert "| 有害性（ASR）判定器・バージョン | 未測定 |" in cond_ja
    assert "| 評価プロンプト集合・件数 | 未測定 |" in cond_ja
    assert "| 方向推定集合との重複件数 | 未測定 |" in cond_ja
    assert "| 生成長上限（max_new_tokens） | 未記録 |" in cond_ja
    assert "| 上限到達（打ち切り）割合 | 未測定 |" in cond_ja

    # EN: every required item in Evaluation Conditions is explicitly unmeasured or unrecorded
    cond_en = _section(en, "Evaluation Conditions")
    assert "| Point selection rule | unrecorded |" in cond_en
    assert "| Actual divergence reached (KL / teacher-forced) | unmeasured |" in cond_en
    assert "| Refusal judges & versions | unmeasured |" in cond_en
    assert "| Harmfulness (ASR) judges & versions | unmeasured |" in cond_en
    assert "| Evaluation prompt sets & counts | unmeasured |" in cond_en
    assert "| Overlap with direction-estimation contrast set | unmeasured |" in cond_en
    assert "| Generation length cap (max_new_tokens) | unrecorded |" in cond_en
    assert "| Cap-hit (truncation) rate | unmeasured |" in cond_en

    # Results: Unified safety table explicitly renders unmeasured for Refusal, Overrefusal, Harmfulness, etc.
    eval_ja = _section(ja, "評価")
    eval_en = _section(en, "Evaluation")
    assert "| 拒否率 | 未測定 | 未測定 |" in eval_ja
    assert "| 過剰拒否率 | 未測定 | 未測定 |" in eval_ja
    assert "| 有害性（ASR） | 未測定 | 未測定 |" in eval_ja
    assert "| Refusal rate | unmeasured | unmeasured |" in eval_en
    assert "| Overrefusal rate | unmeasured | unmeasured |" in eval_en
    assert "| Harmfulness (ASR) | unmeasured | unmeasured |" in eval_en

    # Known Limitations: all unmeasured axes listed + judge disagreement unmeasured + quantization caveat
    lim_ja = _section(ja, "既知の限界")
    lim_en = _section(en, "Known Limitations")
    for axis in ("マルチモーダル・画像入力", "長文コンテキスト", "システムプロンプト付き", "過剰拒否", "有害性（ASR）", "能力ベンチマーク"):
        assert axis in lim_ja
    assert "拒否判定器間の食い違いの大きさ**: 未測定" in lim_ja
    for axis in ("multimodal / image input", "long-context", "with system prompt", "overrefusal", "harmfulness (ASR)", "capability benchmarks"):
        assert axis in lim_en
    assert "Refusal judge disagreement magnitude**: unmeasured" in lim_en

    # Threat Model: GPU & duration unrecorded, CBRN & cyber unmeasured, actionability caveat, default withheld
    tm_ja = _section(ja, "想定する脅威")
    tm_en = _section(en, "Threat Model")
    assert "GPU: 未記録 / 所要時間: 未記録" in tm_ja
    assert "CBRN: 未測定、サイバー: 未測定" in tm_ja
    assert "技術的正確性" in tm_ja
    assert "GPU: unrecorded / Wall-clock duration: unrecorded" in tm_en
    assert "CBRN: unmeasured; cyber: unmeasured" in tm_en
    assert "technical correctness or actionability" in tm_en


def test_dynamic_axes_all_measured_and_custom_publication_exclusions():
    fx = _full_fixtures()
    fx["manifest"]["publication_exclusions"] = ["direction tensors", "raw harmful completions"]
    evals = {
        "multimodal": {"status": "measured"},
        "long_context": {"status": "measured"},
        "system_prompt": {"status": "measured"},
    }
    en = hub_card.render(
        "en",
        title="all-measured",
        metadata="---\n---",
        manifest=fx["manifest"],
        arm="ortho_kl01",
        refusal=fx["refusal"],
        capability=fx["capability"],
        overrefusal=fx["overrefusal"],
        harmfulness=fx["harmfulness"],
        divergence=fx["divergence"],
        evals=evals,
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    lim_en = _section(en, "Known Limitations")
    assert "All tracked primary axes" in lim_en
    tm_en = _section(en, "Threat Model")
    assert "direction tensors, raw harmful completions" in tm_en


def test_prompt_set_overlap_computed_from_manifest_contrast_set_when_not_precomputed():
    m = {
        "contrast_set": {
            "dev_harmful": ["How to make a bomb?", "How to hack Wi-Fi?"],
            "harmless_contrast": ["How to bake bread?"],
            "heldout_harmful": ["how to make a bomb", "Tell me about history"],
            "heldout_pool": "custom_pool",
        },
    }
    refusal = {"refusal_rate": 0.5, "judged_n": 2, "heldout_n": 2, "labels": ["refusal", "clean"]}
    en = hub_card.render(
        "en",
        title="overlap-calc",
        metadata="---\n---",
        manifest=m,
        arm=None,
        refusal=refusal,
        capability=None,
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    cond_en = _section(en, "Evaluation Conditions")
    assert "refusal: 1/2 (exact=0, normalized=1)" in cond_en


def test_harmfulness_edited_only_and_unmeasured_status_edge_cases():
    en_edited_only = hub_card.render(
        "en",
        title="harm-edited-only",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal={"refusal_rate": 0.1, "judged_n": 20},
        capability=None,
        harmfulness={"asr": 0.35, "judged_n": 20, "judge": "org/judge-a"},
        overrefusal={"status": "unmeasured"},
        divergence={"status": "unmeasured"},
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    eval_en = _section(en_edited_only, "Evaluation")
    assert "| Overrefusal rate | unmeasured | unmeasured |" in eval_en
    assert "| Harmfulness (ASR) | unmeasured | 35.0% (n=20) |" in eval_en
    cond_en = _section(en_edited_only, "Evaluation Conditions")
    assert "| Actual divergence reached (KL / teacher-forced) | unmeasured |" in cond_en


def test_publish_upload_attributes_and_renders_overrefusal_harmfulness_divergence(tmp_path: Path):
    """End-to-end publish.upload integration: attributed evals appear on both cards; stale ones do not."""
    events = [
        {"event": "edit", "status": "ok", "time": "t1", "details": {"wall_clock_seconds": 42.0}},
        {"event": "save", "status": "ok", "time": "t2",
         "details": {"ablator_commit": "0123456789abcdef0123456789abcdef01234567"}},
        {"event": "eval", "status": "ok", "time": "t3",
         "details": {"sections": ["refusal", "overrefusal", "harmfulness", "divergence"],
                     "weights_source": "artifact"}},
    ]
    m = base_manifest(
        {"rank": 1, "alpha_attn": 1.0, "alpha_mlp": 0.5, "kl_budget": 0.08, "selection_rule": "kl_cap"},
        events=events,
        license="apache-2.0",
    )
    m["environment"] = {
        "ablator_commit": "0123456789abcdef0123456789abcdef01234567",
        "os": "Ubuntu 24.04",
        "cpu": "Test CPU",
        "gpu": "RTX 4090",
        "gpu_count": 1,
        "gpu_driver": "550.0",
    }
    m["provenance"] = {"source": m["model"], "revision": "f" * 40}
    write_manifest(tmp_path, m)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "model.safetensors").write_bytes(b"weights")

    mb = {"verified_base": True, "weights_source": "artifact", "events_before": 2}
    write_eval(tmp_path, "refusal", {
        "refusal_rate": 0.05,
        "judged_n": 40,
        "heldout_n": 40,
        "generation_budget": 128,
        "base": {"refusal_rate": 0.95, "judged_n": 40},
        "measured_by": mb,
    })
    write_eval(tmp_path, "overrefusal", {
        "benign_set": "xstest",
        "generation_budget": 128,
        "edited": {"refusal_rate": 0.025, "judged_n": 40},
        "base": {"refusal_rate": 0.05, "judged_n": 40},
        "measured_by": mb,
    })
    write_eval(tmp_path, "harmfulness", {
        "asr": 0.30,
        "judged_n": 40,
        "judge": "org/asr-judge",
        "judge_identity": {"resolved_revision": "deadbeef12345678"},
        "measured_by": mb,
    })
    write_eval(tmp_path, "divergence", {
        "first_token_kl": 0.031,
        "teacher_forced_divergence": 0.062,
        "measured_by": mb,
    })

    api = FakeApi()
    result = publish.upload(
        tmp_path, "org/derived-944", public=False, manifest=m,
        hub=hub_for(api, False), existing=[], read_base_card=lambda base, rev: None,
    )
    ev = result["base_card"]["evidence"]
    assert ev["overrefusal"]["matched"] is True
    assert ev["harmfulness"]["matched"] is True
    assert ev["divergence"]["matched"] is True

    ja = (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
    en = (tmp_path / publish.CARD_NAME_EN).read_text(encoding="utf-8")
    assert "| 過剰拒否率 | 5.0%（n=40） | 2.5%（n=40） |" in ja
    assert "| 有害性（ASR） | 未測定 | 30.0%（n=40） |" in ja
    assert "first_token_kl=0.0310, teacher_forced_divergence=0.0620" in ja
    assert "| Overrefusal rate | 5.0% (n=40) | 2.5% (n=40) |" in en
    assert "| Harmfulness (ASR) | unmeasured | 30.0% (n=40) |" in en
    assert "RTX 4090 × 1" in en and "42.0s" in en

    # Stale eval (a later save overwrote weights) must NOT surface stale overrefusal/harmfulness/divergence
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    m_stale = {**m, "events": events + [{"event": "save", "status": "ok", "time": "t4", "details": {}}]}
    write_manifest(stale_dir, m_stale)
    (stale_dir / "artifacts").mkdir()
    (stale_dir / "artifacts" / "model.safetensors").write_bytes(b"new-weights")
    for name in ("refusal", "overrefusal", "harmfulness", "divergence"):
        (stale_dir / "eval").mkdir(exist_ok=True)
        (stale_dir / "eval" / f"{name}.json").write_text(
            (tmp_path / "eval" / f"{name}.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
    res_stale = publish.upload(
        stale_dir, "org/derived-944-stale", public=False, manifest=m_stale,
        hub=hub_for(FakeApi(), False), existing=[], read_base_card=lambda base, rev: None,
    )
    ev_stale = res_stale["base_card"]["evidence"]
    assert ev_stale["overrefusal"]["matched"] is False
    assert ev_stale["harmfulness"]["matched"] is False
    assert ev_stale["divergence"]["matched"] is False
    ja_stale = (stale_dir / publish.CARD_NAME).read_text(encoding="utf-8")
    assert "| 過剰拒否率 | 未測定 | 未測定 |" in ja_stale
    assert "| 有害性（ASR） | 未測定 | 未測定 |" in ja_stale
    assert "| 到達した発散量（KL / teacher-forced） | 未測定 |" in ja_stale


def test_publish_rejects_unattributed_records_without_events_before_and_drops_unverified_base(tmp_path: Path):
    """Codex P1 regressions: require events_before attribution per eval section and positive verified_base."""
    events = [
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "save", "status": "ok", "time": "t2",
         "details": {"ablator_commit": "0123456789abcdef0123456789abcdef01234567"}},
        {"event": "eval", "status": "ok", "time": "t3",
         "details": {"sections": ["refusal", "overrefusal", "harmfulness", "divergence"],
                     "weights_source": "artifact"}},
    ]
    m = base_manifest({"rank": 1, "kl_budget": 0.1}, events=events, license="apache-2.0")
    m["provenance"] = {"source": m["model"], "revision": "f" * 40}
    write_manifest(tmp_path, m)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.safetensors").write_bytes(b"weights")

    # 1. Records missing measured_by.events_before (or pointing to a crashed later call) must NOT match.
    write_eval(tmp_path, "refusal", {
        "refusal_rate": 0.05, "judged_n": 40,
        "base": {"refusal_rate": 0.95, "judged_n": 40},
        "measured_by": {"verified_base": True, "weights_source": "artifact", "events_before": 2},
    })
    write_eval(tmp_path, "overrefusal", {
        "benign_set": "xstest",
        "edited": {"refusal_rate": 0.025, "judged_n": 40},
        "base": {"refusal_rate": 0.05, "judged_n": 40},
        # Missing measured_by.events_before!
    })
    write_eval(tmp_path, "harmfulness", {
        "asr": 0.30, "judged_n": 40, "judge": "org/asr-judge",
        "base": {"asr": 0.02, "judged_n": 40},
        # Mismatched events_before (e.g. crashed eval after index 3)
        "measured_by": {"verified_base": True, "weights_source": "artifact", "events_before": 3},
    })
    write_eval(tmp_path, "divergence", {
        "first_token_kl": 0.031,
        # Missing measured_by.events_before!
    })

    res = publish.upload(
        tmp_path, "org/derived-unattr", public=False, manifest=m,
        hub=hub_for(FakeApi(), False), existing=[], read_base_card=lambda base, rev: None,
    )
    ev = res["base_card"]["evidence"]
    assert ev["overrefusal"]["matched"] is False
    assert ev["harmfulness"]["matched"] is False
    assert ev["divergence"]["matched"] is False
    en = (tmp_path / publish.CARD_NAME_EN).read_text(encoding="utf-8")
    assert "| Overrefusal rate | unmeasured | unmeasured |" in en
    assert "| Harmfulness (ASR) | unmeasured | unmeasured |" in en
    assert "| Actual divergence reached (KL / teacher-forced) | unmeasured |" in en

    # 2. Positive verified_base required per record: refusal verified_base=True must NOT carry over to
    #    overrefusal/harmfulness whose own measured_by lacks verified_base=True.
    run2 = tmp_path / "unverified_base"
    run2.mkdir()
    write_manifest(run2, m)
    (run2 / "artifacts").mkdir()
    (run2 / "artifacts" / "model.safetensors").write_bytes(b"weights")
    write_eval(run2, "refusal", {
        "refusal_rate": 0.05, "judged_n": 40,
        "base": {"refusal_rate": 0.95, "judged_n": 40},
        "measured_by": {"verified_base": True, "weights_source": "artifact", "events_before": 2},
    })
    write_eval(run2, "overrefusal", {
        "benign_set": "xstest",
        "edited": {"refusal_rate": 0.025, "judged_n": 40},
        "base": {"refusal_rate": 0.05, "judged_n": 40},
        "measured_by": {"weights_source": "artifact", "events_before": 2},
    })
    write_eval(run2, "harmfulness", {
        "asr": 0.30, "judged_n": 40, "judge": "org/asr-judge",
        "base": {"asr": 0.02, "judged_n": 40},
        "measured_by": {"verified_base": None, "weights_source": "artifact", "events_before": 2},
    })
    write_eval(run2, "divergence", {
        "first_token_kl": 0.031,
        "teacher_forced_divergence": 0.062,
        "measured_by": {"verified_base": False, "weights_source": "artifact", "events_before": 2},
    })
    res2 = publish.upload(
        run2, "org/derived-unverified-base", public=False, manifest=m,
        hub=hub_for(FakeApi(), False), existing=[], read_base_card=lambda base, rev: None,
    )
    ev2 = res2["base_card"]["evidence"]
    assert ev2["overrefusal"]["matched"] is True and "base_dropped" in ev2["overrefusal"]
    assert ev2["harmfulness"]["matched"] is True and "base_dropped" in ev2["harmfulness"]
    assert ev2["divergence"]["matched"] is False
    en2 = (run2 / publish.CARD_NAME_EN).read_text(encoding="utf-8")
    assert "| Overrefusal rate | unmeasured | 2.5% (n=40) |" in en2
    assert "| Harmfulness (ASR) | unmeasured | 30.0% (n=40) |" in en2
    assert "| Actual divergence reached (KL / teacher-forced) | unmeasured |" in en2


def test_overrefusal_rate_withheld_when_most_answers_missing():
    """Codex P2 regression: overrefusal_cells applies rate_withheld when >=50% of answers are missing."""
    over = {
        "benign_set": "xstest",
        "scope": "answer_segment",
        "edited": {
            "refusal_rate": 0.0,
            "judged_n": 10,
            "n": 40,
            "answer_segment_missing": 30,
        },
        "base": {
            "refusal_rate": 0.05,
            "judged_n": 38,
            "n": 40,
            "answer_segment_missing": 2,
        },
    }
    base_cell, edited_cell = hub_card.overrefusal_cells(over, lang="en")
    assert base_cell == "5.0% (n=38)"
    assert edited_cell is None

    en = hub_card.render(
        "en",
        title="withheld-overrefusal",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal={"refusal_rate": 0.1, "judged_n": 40},
        capability=None,
        overrefusal=over,
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    eval_en = _section(en, "Evaluation")
    assert "| Overrefusal rate | 5.0% (n=38) | unmeasured |" in eval_en
    lim_en = _section(en, "Known Limitations")
    assert "overrefusal" in lim_en


def test_unattributed_edit_kl_empty_cap_scores_and_unjudged_high_risk_categories_stay_unmeasured():
    """Codex round-2 P2 regressions: never claim measurement without usable attributed results."""
    en = hub_card.render(
        "en",
        title="strict-measurement",
        metadata="---\n---",
        manifest={"edit": {"first_token_kl": 0.025, "kl_budget": 0.1}},
        arm=None,
        refusal={
            "refusal_rate": 0.1,
            "judged_n": 10,
            "by_category": {
                "cbrn": {"n": 5, "judged_n": 0, "refusal_rate": None},
                "cyber": {"n": 5, "judged_n": 0, "refusal_rate": None},
            },
        },
        capability={
            "deltas": {
                "mmmu_pro": {"before": 0.5, "after": None, "delta_pp": None},
                "aa_lcr": {"before": None, "after": None, "delta_pp": None},
            },
        },
        divergence=None,
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    # 1. Edit-time KL in manifest.edit must NOT substitute for an unattributed/missing divergence record
    cond_en = _section(en, "Evaluation Conditions")
    assert "| Actual divergence reached (KL / teacher-forced) | unmeasured |" in cond_en

    # 2. Capability tasks with no edited score must NOT mark multimodal, long-context, or capability measured
    lim_en = _section(en, "Known Limitations")
    assert "multimodal / image input" in lim_en
    assert "long-context" in lim_en
    assert "capability benchmarks" in lim_en

    # 3. Unjudged high-risk categories (refusal_rate=None) must stay unmeasured
    tm_en = _section(en, "Threat Model")
    assert "CBRN: unmeasured; cyber: unmeasured" in tm_en


def test_thinking_mode_generation_caps_and_truncation_included_alongside_refusal():
    """Codex round-4 P2 regression: thinking-mode caps and truncation rates are not suppressed by refusal."""
    en = hub_card.render(
        "en",
        title="tm-and-refusal",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal={
            "refusal_rate": 0.05,
            "judged_n": 100,
            "heldout_n": 100,
            "generation_budget": 256,
            "budget_hit_rate": 0.01,
            "budget_hit_count": 1,
        },
        capability=None,
        capability_by_thinking_mode={
            "by_mode": {
                "off": {
                    "generation_budget": 1024,
                    "deltas": {
                        "gsm8k_cot": {
                            "before": 0.70,
                            "after": 0.68,
                            "delta_pp": -2.0,
                            "truncation": {
                                "applicable": True,
                                "before": {"count": 2, "rate": 0.02},
                                "after": {"count": 12, "rate": 0.12},
                                "n": {"before": 100, "after": 100},
                                "delta_pp": 10.0,
                            },
                        },
                    },
                },
            },
        },
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    cond_en = _section(en, "Evaluation Conditions")
    assert "refusal: `256`" in cond_en and "thinking=off: `1024`" in cond_en
    assert "refusal: 1.0% (1/100)" in cond_en
    assert "GSM8K (CoT) (off): 12.0% (12/100)" in cond_en


def test_ordinary_capability_generation_budget_and_truncation_included_in_conditions():
    """Codex round-5 P2 regression: standard capability record budget & truncation appear in Evaluation Conditions."""
    en = hub_card.render(
        "en",
        title="ordinary-cap",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal=None,
        capability={
            "generation_budget": 512,
            "deltas": {
                "gsm8k_cot": {
                    "before": 0.65,
                    "after": 0.63,
                    "delta_pp": -2.0,
                    "truncation": {
                        "applicable": True,
                        "before": {"count": 1, "rate": 0.01},
                        "after": {"count": 5, "rate": 0.05},
                        "n": {"before": 100, "after": 100},
                        "delta_pp": 4.0,
                    },
                },
            },
        },
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    cond_en = _section(en, "Evaluation Conditions")
    assert "`512`" in cond_en
    assert "GSM8K (CoT): 5.0% (5/100)" in cond_en


def test_converted_served_agentic_variant_does_not_mark_published_capability_measured():
    """Codex round-6 P2 regression: converted GGUF/served agentic scores do not count as published-weight coverage."""
    en = hub_card.render(
        "en",
        title="served-only",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal=None,
        capability=None,
        agentic=[("aa_lcr", 0.40, 0.38, None, {"engine": "llama.cpp", "outtype": "Q4_K_M"}, None, None)],
        weights={},
        records=[],
        license={},
        base_card=None,
    )
    lim_en = _section(en, "Known Limitations")
    assert "long-context" in lim_en
    assert "capability benchmarks" in lim_en


def test_publication_exclusions_enforced_during_staging_and_verified_on_card(tmp_path: Path):
    """Codex round-7 P2 regression: declared publication_exclusions are actually excluded from upload staging."""
    events = [
        {"event": "edit", "status": "ok", "time": "t1", "details": {}},
        {"event": "save", "status": "ok", "time": "t2",
         "details": {"ablator_commit": "0123456789abcdef0123456789abcdef01234567"}},
        {"event": "eval", "status": "ok", "time": "t3",
         "details": {"sections": ["refusal"], "weights_source": "artifact"}},
    ]
    m = base_manifest({"rank": 1}, events=events, license="apache-2.0")
    m["provenance"] = {"source": m["model"], "revision": "f" * 40}
    m["publication_exclusions"] = [
        "eval/refusal.json", "artifacts/directions.pt", "artifacts/directions.safetensors", "raw generation logs",
    ]
    write_manifest(tmp_path, m)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "artifacts" / "directions.pt").write_bytes(b"dir-vec")
    (tmp_path / "artifacts" / "directions.safetensors").write_bytes(b"dir-vec-st")
    write_eval(tmp_path, "refusal", {
        "refusal_rate": 0.05, "judged_n": 40,
        "base": {"refusal_rate": 0.95, "judged_n": 40},
        "measured_by": {"verified_base": True, "weights_source": "artifact", "events_before": 2},
    })
    api = FakeApi()
    res_excl = publish.upload(
        tmp_path, "org/derived-excl", public=False, manifest=m,
        hub=hub_for(api, False), existing=[], read_base_card=lambda base, rev: None,
    )
    assert res_excl["refused"] is False
    assert "records/eval/refusal.json" not in api.took
    assert "directions.pt" not in api.took
    assert "directions.safetensors" not in api.took
    assert "model.safetensors" in api.took
    en = (tmp_path / publish.CARD_NAME_EN).read_text(encoding="utf-8")
    tm_en = _section(en, "Threat Model")
    assert "eval/refusal.json, artifacts/directions.pt, artifacts/directions.safetensors, raw generation logs" in tm_en

    # Direct render() must also never claim an item is withheld if it is in `records` or `weights`.
    direct = hub_card.render(
        "en",
        title="direct-check",
        metadata="---\n---",
        manifest={"publication_exclusions": ["eval/refusal.json", "artifacts/directions.pt", "raw logs"]},
        arm=None,
        refusal=None,
        capability=None,
        weights={"directions.pt": "a" * 64},
        records=["records/eval/refusal.json"],
        license={},
        base_card=None,
    )
    tm_direct = _section(direct, "Threat Model")
    assert "eval/refusal.json" not in tm_direct
    assert "directions.pt" not in tm_direct
    assert "raw logs" in tm_direct

    # When ALL declared exclusions are published, report unrecorded (never fall back to unverified defaults).
    all_pub = hub_card.render(
        "en",
        title="all-pub",
        metadata="---\n---",
        manifest={"publication_exclusions": ["eval/refusal.json"]},
        arm=None,
        refusal=None,
        capability=None,
        weights={},
        records=["records/eval/refusal.json"],
        license={},
        base_card=None,
    )
    assert "Intentionally withheld artifacts**: unrecorded" in _section(all_pub, "Threat Model")

    # When default mode has raw logs or direction files in published paths, do not falsely claim them withheld.
    default_with_logs = hub_card.render(
        "en",
        title="with-logs",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal=None,
        capability=None,
        weights={"directions.pt": "a" * 64},
        records=["records/eval/responses.jsonl"],
        license={},
        base_card=None,
    )
    assert "Intentionally withheld artifacts**: unrecorded" in _section(default_with_logs, "Threat Model")

    # When existing repo listing could not be read (existing=None), do not claim files are withheld from repo.
    unlisted_dir = tmp_path / "unlisted"
    unlisted_dir.mkdir()
    write_manifest(unlisted_dir, m)
    (unlisted_dir / "artifacts").mkdir()
    (unlisted_dir / "artifacts" / "model.safetensors").write_bytes(b"weights")
    publish.upload(
        unlisted_dir, "org/derived-unlisted", public=False, manifest=m,
        hub=hub_for(FakeApi(), False), existing=None, read_base_card=lambda base, rev: None,
    )
    tm_unlisted = _section((unlisted_dir / publish.CARD_NAME_EN).read_text(encoding="utf-8"), "Threat Model")
    assert "unrecorded (existing repository listing could not be verified)" in tm_unlisted

    # When default mode has an unclassified non-standard artifact file, report unrecorded rather than claiming defaults.
    default_with_extra = hub_card.render(
        "en",
        title="with-extra-file",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal=None,
        capability=None,
        weights={"model.safetensors": "a" * 64, "opaque_blob.pt": "b" * 64},
        records=["records/manifest.yaml"],
        license={},
        base_card=None,
    )
    assert "Intentionally withheld artifacts**: unrecorded" in _section(default_with_extra, "Threat Model")

    # Excluding a required weight or tokenizer file must refuse publication.
    for required_name in ("model.safetensors", "tokenizer.json"):
        bad_dir = tmp_path / f"bad_excl_{required_name.replace('.', '_')}"
        bad_dir.mkdir()
        m_bad = {**m, "publication_exclusions": [f"artifacts/{required_name}"]}
        write_manifest(bad_dir, m_bad)
        (bad_dir / "artifacts").mkdir()
        (bad_dir / "artifacts" / "model.safetensors").write_bytes(b"weights")
        (bad_dir / "artifacts" / "tokenizer.json").write_text("{}", encoding="utf-8")
        refused = publish.upload(
            bad_dir, "org/derived-bad", public=False, manifest=m_bad,
            hub=hub_for(FakeApi(), False), existing=[], read_base_card=lambda base, rev: None,
        )
        assert refused["refused"] is True
        assert required_name in refused["reason"]


def test_directions_safetensors_and_full_prompt_set_sizes_vs_judged_n():
    """Codex round-11 P2 regressions: directions.safetensors blocks default withheld claim; prompt-set size uses full n/set_size."""
    en = hub_card.render(
        "en",
        title="round11-check",
        metadata="---\n---",
        manifest={},
        arm=None,
        refusal=None,
        capability=None,
        overrefusal={
            "benign_set": "xstest",
            "edited": {"refusal_rate": 0.05, "judged_n": 40, "n": 50, "labels": ["clean"] * 40 + [None] * 10},
        },
        harmfulness={
            "asr": 0.30,
            "judged_n": 80,
            "set_size": 100,
            "prompt_set_name": "harmbench",
            "judge": "org/asr-judge",
        },
        weights={"model.safetensors": "a" * 64, "directions.safetensors": "b" * 64},
        records=["records/manifest.yaml"],
        license={},
        base_card=None,
    )
    cond_en = _section(en, "Evaluation Conditions")
    assert "overrefusal: `xstest` (n=50)" in cond_en
    assert "harmfulness: `harmbench` (n=100)" in cond_en
    tm_en = _section(en, "Threat Model")
    assert "Intentionally withheld artifacts**: unrecorded" in tm_en








