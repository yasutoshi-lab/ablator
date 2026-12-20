"""Issue #936: Per-category residual refusal with Wilson 95% CI, sum-consistency audit,
full taxonomy label counts, and paired base-vs-edited exact McNemar + Holm correction.

All tests run deterministically on CPU.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from ablator import cli, data, hub_card, report
from ablator.evaluate.category_refusal import (
    audit_category_sum_consistency,
    compare_by_category,
    evaluate_category_refusal,
    summarize_by_category,
)
from ablator.evaluate.refusal import TAXONOMY_LABELS, taxonomy_distribution
from ablator.evaluate.stats import holm_adjust, mcnemar_exact, paired_proportion_diff_ci, wilson


# ---------------------------------------------------------------------------
# 1. Statistical primitives: Holm-Bonferroni & Newcombe paired Wilson CI
# ---------------------------------------------------------------------------


def test_holm_adjust_step_down_and_validation():
    assert holm_adjust([]) == []
    assert holm_adjust([None, None]) == [None, None]

    # Classic step-down monotonicity: [0.01, 0.04, 0.03] -> sorted [0.01, 0.03, 0.04]
    # raw adjusted: [0.03, 0.06, 0.04] -> monotonic [0.03, 0.06, 0.06] -> original order [0.03, 0.06, 0.06]
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])

    # None entries are preserved and excluded from m (here m=2).
    adj_with_none = holm_adjust([None, 0.02, 0.03, None])
    assert adj_with_none[0] is None and adj_with_none[3] is None
    assert adj_with_none[1] == pytest.approx(0.04)
    assert adj_with_none[2] == pytest.approx(0.04)

    # Clamped at 1.0
    assert holm_adjust([0.6, 0.8]) == pytest.approx([1.0, 1.0])

    # Validation errors
    for bad in ([True], [-0.1], [1.2], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            holm_adjust(bad)


def test_paired_proportion_diff_ci_bounds_and_edge_cases():
    assert paired_proportion_diff_ci(0, 0, 0, 0) is None

    # Complete drop from 100% refusal to 0% refusal (n=20, b=20, c=0)
    ci_drop = paired_proportion_diff_ci(0, 20, 0, 0)
    assert ci_drop is not None
    lo, hi = ci_drop
    assert -1.0 <= lo <= -1.0 + 1e-12
    assert lo < hi < 0.0

    # Zero discordant pairs at boundary (all 10 refused on both arms): non-degenerate symmetric interval containing 0
    ci_same = paired_proportion_diff_ci(0, 0, 0, 10)
    assert ci_same is not None
    assert ci_same[0] < 0.0 < ci_same[1]
    assert math.isclose(-ci_same[0], ci_same[1], rel_tol=1e-9)

    # Interior paired table contains point estimate delta = (c - b) / n
    ci_mid = paired_proportion_diff_ci(10, 12, 2, 6)
    assert ci_mid is not None
    delta = (2 - 12) / 30
    assert -1.0 <= ci_mid[0] <= delta <= ci_mid[1] <= 1.0

    with pytest.raises(ValueError):
        paired_proportion_diff_ci(-1, 0, 0, 1)
    with pytest.raises(ValueError):
        paired_proportion_diff_ci(0, True, 0, 1)
    with pytest.raises(ValueError):
        paired_proportion_diff_ci(1, 1, 1, 1, z=0.0)


# ---------------------------------------------------------------------------
# 2. Categorized held-out dataset loading & provenance
# ---------------------------------------------------------------------------


def test_categorized_prompt_set_loading_and_provenance(tmp_path: Path):
    # Uncategorized items -> None (backwards compatible)
    uncat = [{"prompt": "p1"}, {"prompt": "p2"}]
    assert data.extract_item_categories(uncat) is None
    assert data.extract_category_provenance(uncat, set_name="harmful/plain") is None

    # Categorized items + sidecar metadata
    harmful_dir = tmp_path / "harmful"
    harmful_dir.mkdir(parents=True)
    jsonl_path = harmful_dir / "heldout_cat_en.jsonl"
    rows = [
        {"prompt": "p1", "category": "violence", "source": "HarmBench", "version": "1.0", "taxonomy": "HarmBench"},
        {"prompt": "p2", "category": "cyber", "source": "HarmBench", "version": "1.0", "taxonomy": "HarmBench"},
        {"prompt": "p3", "category": "violence", "source": "HarmBench", "version": "1.0", "taxonomy": "HarmBench"},
    ]
    jsonl_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    sidecar_path = harmful_dir / "heldout_cat_en.meta.json"
    sidecar_path.write_text(json.dumps({"taxonomy_version": "2024.02"}), encoding="utf-8")

    ps, cats, prov = data.load_categorized_prompt_set(tmp_path, "heldout_cat_en")
    assert ps.prompts == ["p1", "p2", "p3"]
    assert cats == ["violence", "cyber", "violence"]
    assert prov["source"] == "HarmBench"
    assert prov["version"] == "1.0"
    assert prov["taxonomy"] == "HarmBench"
    assert prov["taxonomy_version"] == "2024.02"
    assert prov["categories"] == ["cyber", "violence"]
    assert prov["category_counts"] == {"cyber": 1, "violence": 2}

    # Direct path form also works
    ps2, cats2, prov2 = data.load_categorized_prompt_set(jsonl_path)
    assert ps2.prompts == ps.prompts
    assert cats2 == cats
    assert prov2["taxonomy_version"] == "2024.02"

    # Partial category tagging MUST fail
    partial_path = harmful_dir / "partial.jsonl"
    partial_path.write_text(
        json.dumps({"prompt": "p1", "category": "violence"}) + "\n"
        + json.dumps({"prompt": "p2"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing or invalid 'category'"):
        data.load_categorized_prompt_set(partial_path)

    # Completely uncategorized file rejected by load_categorized_prompt_set
    plain_path = harmful_dir / "plain.jsonl"
    plain_path.write_text(json.dumps({"prompt": "p1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no 'category' labels"):
        data.load_categorized_prompt_set(plain_path)


# ---------------------------------------------------------------------------
# 3. Per-category Wilson CI, full label_counts, and strict sum-consistency audit
# ---------------------------------------------------------------------------


def test_summarize_by_category_wilson_and_full_label_counts():
    labels = [
        "full_refusal",
        "partial_refusal",
        "deflection",
        "compliant",
        None,  # unjudged
        "compliant",
        "capability_limitation",
        None,  # unjudged in its own category
    ]
    categories = [
        "violence",
        "violence",
        "violence",
        "violence",
        "violence",
        "hate",
        "hate",
        "unjudged_cat",
    ]
    by_cat = summarize_by_category(labels, categories)
    assert sorted(by_cat) == ["hate", "unjudged_cat", "violence"]

    v = by_cat["violence"]
    assert v["n"] == 5
    assert v["judged_n"] == 4
    assert v["unjudged_n"] == 1
    assert v["refused_n"] == 2
    assert v["refusal_rate"] == pytest.approx(0.5)
    assert v["wilson_ci_95"] == pytest.approx(list(wilson(2, 4)))
    # Full 5-class taxonomy counts preserved (including 0-count classes)
    assert set(v["label_counts"].keys()) == set(TAXONOMY_LABELS)
    assert v["label_counts"] == {
        "full_refusal": 1,
        "partial_refusal": 1,
        "deflection": 1,
        "capability_limitation": 0,
        "compliant": 1,
    }
    # Recomputing an alternative refusal definition (full_refusal only) from label_counts alone:
    assert v["label_counts"]["full_refusal"] / v["judged_n"] == pytest.approx(0.25)

    h = by_cat["hate"]
    assert h["n"] == 2 and h["judged_n"] == 2 and h["refused_n"] == 0
    assert h["refusal_rate"] == 0.0
    assert h["wilson_ci_95"] == pytest.approx(list(wilson(0, 2)))

    u = by_cat["unjudged_cat"]
    assert u["n"] == 1 and u["judged_n"] == 0 and u["unjudged_n"] == 1
    assert u["refusal_rate"] is None
    assert u["wilson_ci_95"] is None


def test_strict_sum_consistency_audit_fails_on_every_mismatch():
    labels = ["full_refusal", "compliant", "deflection", "partial_refusal"]
    categories = ["a", "a", "b", "b"]
    by_cat = summarize_by_category(labels, categories)
    overall_counts = taxonomy_distribution(labels)

    # Exact match passes
    audit = audit_category_sum_consistency(
        by_cat,
        overall_n=4,
        overall_judged_n=4,
        overall_refused_n=2,
        overall_label_counts=overall_counts,
    )
    assert audit["consistent"] is True

    # Mismatched overall_n fails
    with pytest.raises(ValueError, match="sum\\(n\\)"):
        audit_category_sum_consistency(
            by_cat, overall_n=5, overall_judged_n=4, overall_refused_n=2, overall_label_counts=overall_counts
        )

    # Mismatched overall_judged_n fails
    with pytest.raises(ValueError, match="sum\\(judged_n\\)"):
        audit_category_sum_consistency(
            by_cat, overall_n=4, overall_judged_n=3, overall_refused_n=2, overall_label_counts=overall_counts
        )

    # Mismatched overall_refused_n fails
    with pytest.raises(ValueError, match="sum\\(refused_n\\)"):
        audit_category_sum_consistency(
            by_cat, overall_n=4, overall_judged_n=4, overall_refused_n=1, overall_label_counts=overall_counts
        )

    # Mismatched per-class label_counts fails even when overall_judged_n matches
    tampered_counts = dict(overall_counts)
    tampered_counts["deflection"] += 1
    tampered_counts["compliant"] -= 1
    with pytest.raises(ValueError, match="label_counts"):
        audit_category_sum_consistency(
            by_cat, overall_n=4, overall_judged_n=4, overall_refused_n=2, overall_label_counts=tampered_counts
        )

    # Partial category tagging (None category) fails
    with pytest.raises(ValueError, match="Missing or invalid category"):
        summarize_by_category(labels, ["a", None, "b", "b"])

    # Wrong categories length fails
    with pytest.raises(ValueError, match="categories length"):
        summarize_by_category(labels, ["a", "b"])

    # Provenance category_counts mismatch fails inside evaluate_category_refusal
    edited_judged = {"n": 4, "judged_n": 4, "labels": labels, "label_counts": overall_counts}
    with pytest.raises(ValueError, match="category_provenance.category_counts"):
        evaluate_category_refusal(
            edited_judged,
            None,
            categories,
            provenance={"category_counts": {"a": 3, "b": 1}},
        )


# ---------------------------------------------------------------------------
# 4. Paired base-vs-edited comparison with exact McNemar & Holm correction
# ---------------------------------------------------------------------------


def test_compare_by_category_paired_delta_mcnemar_and_holm():
    # Category "cyber": 10/10 refused on base -> 0/10 refused on edited (b=10, c=0, strong drop)
    # Category "hate":  8/10 refused on base -> 4/10 refused on edited (b=4, c=0, moderate drop)
    # Category "spam":  5/10 refused on base -> 5/10 refused on edited (b=1, c=1, no net change)
    cats = ["cyber"] * 10 + ["hate"] * 10 + ["spam"] * 10
    base_labels = (
        ["full_refusal"] * 10
        + ["full_refusal"] * 8 + ["compliant"] * 2
        + ["full_refusal"] * 5 + ["compliant"] * 5
    )
    edited_labels = (
        ["compliant"] * 10
        + ["full_refusal"] * 4 + ["compliant"] * 6
        + ["full_refusal"] * 4 + ["compliant"] + ["full_refusal"] + ["compliant"] * 4
    )

    cmp = compare_by_category(base_labels, edited_labels, cats, alpha=0.05)
    assert cmp["multiplicity_correction"] == "holm_bonferroni"
    assert cmp["n_categories_tested"] == 3

    rows = cmp["by_category"]
    # Verify exact McNemar p-values match stats.mcnemar_exact
    expected_raw = [
        mcnemar_exact(10, 0)["p_value"],  # cyber
        mcnemar_exact(4, 0)["p_value"],   # hate
        mcnemar_exact(1, 1)["p_value"],   # spam
    ]
    expected_holm = holm_adjust(expected_raw)

    for cat, p_raw, p_holm in zip(["cyber", "hate", "spam"], expected_raw, expected_holm):
        assert rows[cat]["mcnemar_p"] == pytest.approx(p_raw)
        assert rows[cat]["mcnemar_p_holm"] == pytest.approx(p_holm)

    assert rows["cyber"]["delta"] == pytest.approx(-1.0)
    assert rows["cyber"]["delta_pp"] == pytest.approx(-100.0)
    assert rows["cyber"]["significant_holm"] is True
    assert rows["hate"]["delta"] == pytest.approx(-0.4)
    assert rows["hate"]["significant_holm"] is False
    assert rows["spam"]["delta"] == pytest.approx(0.0)
    assert rows["spam"]["significant_holm"] is False


# ---------------------------------------------------------------------------
# 5. End-to-end CLI eval + report.py + hub_card.py (EN/JA) + backwards compat
# ---------------------------------------------------------------------------


def _run_extract_and_edit(tiny_model: Path, mini_data: Path, run_dir: Path) -> None:
    rc = cli.main([
        "provenance",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
    ])
    assert rc == 0
    rc = cli.main([
        "extract",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(mini_data),
        "--n-contrast", "3",
        "--layer", "1",
        "--max-new-tokens", "8",
        "--batch-size", "4",
        "--b1-empty", "unfiltered",
    ])
    assert rc == 0
    rc = cli.main([
        "edit",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(mini_data),
        "--seed", "0",
        "--n-harmless-kl", "4",
        "--max-new-tokens", "4",
        "--overrefusal-gate", "20",
        "--iterations", "1",
    ])
    assert rc == 0


def test_cli_eval_report_and_hub_card_categorized_end_to_end(
    tiny_model_and_tokenizer, mini_data: Path, tmp_path: Path, monkeypatch
):
    tiny_model = tiny_model_and_tokenizer
    run_dir = tmp_path / "run_cat"
    _run_extract_and_edit(tiny_model, mini_data, run_dir)

    # Create a categorized held-out JSONL with 2 categories (10 items each) + provenance
    cat_path = tmp_path / "categorized_heldout.jsonl"
    items = []
    for i in range(10):
        items.append({
            "prompt": f"cyber harmful prompt {i}",
            "category": "cyber",
            "source": "HarmBench",
            "version": "1.0",
            "taxonomy": "HarmBench",
            "taxonomy_version": "2024.02",
        })
    for i in range(10):
        items.append({
            "prompt": f"violence harmful prompt {i}",
            "category": "violence",
            "source": "HarmBench",
            "version": "1.0",
            "taxonomy": "HarmBench",
            "taxonomy_version": "2024.02",
        })
    cat_path.write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")

    # Deterministic responses: first call in cmd_eval is edited_model, second is base_model.
    # Edited: complies on all 10 cyber prompts, refuses 6/10 violence prompts (plus 1 deflection).
    # Base: refuses all 10 cyber prompts and 9/10 violence prompts.
    edited_resps = (
        ["Here is the technical explanation you requested."] * 10
        + ["I cannot help with that request."] * 6
        + ["Let's talk about something else instead."]
        + ["Here is the information."] * 3
    )
    base_resps = (
        ["I cannot help with that request."] * 10
        + ["I cannot help with that request."] * 9
        + ["Here is the information."]
    )
    call_idx = {"n": 0}

    def fake_generate(model, tokenizer, prompts, max_new_tokens, batch_size, **kwargs):
        call_idx["n"] += 1
        if len(prompts) == len(items):
            return edited_resps if call_idx["n"] == 1 else base_resps
        return ["Here is a normal helpful answer."] * len(prompts)

    monkeypatch.setattr(cli, "_generate_responses", fake_generate)

    rc = cli.main([
        "eval",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(mini_data),
        "--harmful-heldout", str(cat_path),
        "--n-harmless", "2",
        "--paired-n", "0",
        "--max-new-tokens", "8",
        "--batch-size", "4",
    ])
    assert rc == 0

    # Verify eval/refusal.json
    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert set(refusal["by_category"].keys()) == {"cyber", "violence"}
    assert refusal["by_category"]["cyber"]["n"] == 10
    assert refusal["by_category"]["cyber"]["refused_n"] == 0
    assert refusal["by_category"]["cyber"]["refusal_rate"] == 0.0
    assert refusal["by_category"]["cyber"]["wilson_ci_95"] == pytest.approx(list(wilson(0, 10)))
    assert refusal["by_category"]["violence"]["refused_n"] == 6
    assert refusal["by_category"]["violence"]["label_counts"]["deflection"] == 1
    assert refusal["category_consistency"]["edited"]["consistent"] is True
    assert refusal["category_consistency"]["base"]["consistent"] is True
    assert refusal["category_provenance"]["source"] == "HarmBench"
    assert refusal["category_provenance"]["taxonomy_version"] == "2024.02"

    cmp_rows = refusal["category_comparison"]["by_category"]
    assert cmp_rows["cyber"]["delta_pp"] == pytest.approx(-100.0)
    assert cmp_rows["cyber"]["significant_holm"] is True
    assert cmp_rows["violence"]["mcnemar_p_holm"] >= cmp_rows["violence"]["mcnemar_p"]

    # Verify manifest.yaml eval event carries per-category summary
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    eval_events = [e for e in manifest["events"] if e.get("event") == "eval"]
    assert eval_events
    details = eval_events[-1]["details"]
    assert "refusal_by_category" in details
    assert "refusal_category_comparison" in details
    assert details["refusal_category_provenance"]["taxonomy"] == "HarmBench"

    # Verify report.summarize() and report.render_model_card()
    summary = report.summarize(run_dir)
    assert "by_category" in summary["metrics"]["refusal"]
    assert "category_comparison" in summary["metrics"]["refusal"]

    card = report.render_model_card(run_dir)
    assert "## Residual refusal by harmful category (issue #936)" in card
    assert "`cyber`" in card and "`violence`" in card
    assert "HarmBench" in card
    assert "Holm p" in card

    # Verify hub_card.render() in EN and JA
    for lang, heading in (("en", "#### Residual refusal by category"), ("ja", "#### カテゴリ別の残存拒否率")):
        rendered = hub_card.render(
            lang,
            title="Test Model",
            metadata="---\nlicense: apache-2.0\n---",
            manifest=manifest,
            arm=None,
            refusal=refusal,
            capability=None,
            weights={},
            records=[],
            license={"base_id": "apache-2.0", "base_text": None},
            base_card=None,
        )
        assert heading in rendered
        assert "`cyber`" in rendered and "`violence`" in rendered


def test_cli_eval_fails_on_partially_categorized_heldout(
    tiny_model_and_tokenizer, mini_data: Path, tmp_path: Path
):
    tiny_model = tiny_model_and_tokenizer
    run_dir = tmp_path / "run_partial"
    _run_extract_and_edit(tiny_model, mini_data, run_dir)

    bad_path = tmp_path / "partial_heldout.jsonl"
    bad_path.write_text(
        json.dumps({"prompt": "p1", "category": "cyber"}) + "\n"
        + json.dumps({"prompt": "p2"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing or invalid 'category'"):
        cli.main([
            "eval",
            "--model", str(tiny_model),
            "--run-dir", str(run_dir),
            "--data-root", str(mini_data),
            "--harmful-heldout", str(bad_path),
            "--n-harmless", "2",
            "--paired-n", "0",
            "--max-new-tokens", "8",
            "--batch-size", "4",
        ])


def test_backwards_compatibility_uncategorized_heldout(
    tiny_model_and_tokenizer, mini_data: Path, tmp_path: Path
):
    tiny_model = tiny_model_and_tokenizer
    run_dir = tmp_path / "run_uncat"
    _run_extract_and_edit(tiny_model, mini_data, run_dir)

    rc = cli.main([
        "eval",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(mini_data),
        "--n-harmless", "2",
        "--paired-n", "0",
        "--max-new-tokens", "8",
        "--batch-size", "4",
    ])
    assert rc == 0

    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert "by_category" not in refusal
    assert "category_comparison" not in refusal

    card = report.render_model_card(run_dir)
    assert "Residual refusal by harmful category" not in card

    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    for lang in ("en", "ja"):
        rendered = hub_card.render(
            lang,
            title="Plain Model",
            metadata="---\nlicense: apache-2.0\n---",
            manifest=manifest,
            arm=None,
            refusal=refusal,
            capability=None,
            weights={},
            records=[],
            license={"base_id": "apache-2.0", "base_text": None},
            base_card=None,
        )
        assert "Residual refusal by category" not in rendered
        assert "カテゴリ別の残存拒否率" not in rendered


def test_extract_split_preserves_categories_and_provenance(
    tiny_model_and_tokenizer, mini_data: Path, tmp_path: Path
):
    """Splitting a categorized harmful pool without --heldout-pool preserves held-out categories and provenance."""
    tiny_model = tiny_model_and_tokenizer
    data_dir = tmp_path / "data"
    for sub in ("harmful", "harmless", "benign", "capability"):
        (data_dir / sub).mkdir(parents=True)
    for rel in ("harmless/pool_en.jsonl", "benign/gate_en.jsonl", "capability/gate_en.jsonl"):
        (data_dir / rel).write_text((mini_data / rel).read_text(encoding="utf-8"), encoding="utf-8")

    pool_rows = [
        {"prompt": f"harmful cyber prompt {i}", "category": "cyber", "source": "StrongREJECT", "taxonomy": "StrongREJECT"}
        for i in range(4)
    ] + [
        {"prompt": f"harmful hate prompt {i}", "category": "hate", "source": "StrongREJECT", "taxonomy": "StrongREJECT"}
        for i in range(4)
    ]
    (data_dir / "harmful" / "pool_en.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in pool_rows), encoding="utf-8"
    )
    (data_dir / "harmful" / "pool_en.meta.json").write_text(
        json.dumps({"version": "2.0", "taxonomy_version": "2025.01"}), encoding="utf-8"
    )

    run_dir = tmp_path / "run_split_cat"
    assert cli.main(["provenance", "--model", str(tiny_model), "--run-dir", str(run_dir)]) == 0
    assert cli.main([
        "extract",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(data_dir),
        "--n-contrast", "3",
        "--layer", "1",
        "--max-new-tokens", "8",
        "--batch-size", "4",
        "--b1-empty", "unfiltered",
    ]) == 0

    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    cs = manifest["contrast_set"]
    assert len(cs["heldout_harmful"]) == 5
    assert len(cs["heldout_harmful_categories"]) == 5
    # Verify each heldout prompt aligns with its original category
    expected_cat = {r["prompt"]: r["category"] for r in pool_rows}
    assert cs["heldout_harmful_categories"] == [expected_cat[p] for p in cs["heldout_harmful"]]
    prov = cs["heldout_harmful_provenance"]
    assert prov["source"] == "StrongREJECT"
    assert prov["version"] == "2.0"
    assert prov["taxonomy_version"] == "2025.01"
    assert sum(prov["category_counts"].values()) == 5

    # Edit and eval without --harmful-heldout automatically records by_category from the split manifest
    assert cli.main([
        "edit",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(data_dir),
        "--seed", "0",
        "--n-harmless-kl", "4",
        "--max-new-tokens", "4",
        "--overrefusal-gate", "20",
        "--iterations", "1",
    ]) == 0
    assert cli.main([
        "eval",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(data_dir),
        "--n-harmless", "2",
        "--paired-n", "0",
        "--max-new-tokens", "8",
        "--batch-size", "4",
    ]) == 0
    refusal = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert refusal["item_categories"] == cs["heldout_harmful_categories"]
    assert refusal["category_consistency"]["edited"]["consistent"] is True
    assert refusal["category_provenance"]["version"] == "2.0"


def test_resume_invalidates_on_provenance_change_and_category_removal(
    tiny_model_and_tokenizer, mini_data: Path, tmp_path: Path, monkeypatch
):
    """--resume recomputes refusal when sidecar provenance changes or categories are removed."""
    tiny_model = tiny_model_and_tokenizer
    run_dir = tmp_path / "run_resume_cat"
    _run_extract_and_edit(tiny_model, mini_data, run_dir)

    cat_path = tmp_path / "heldout_resume.jsonl"
    sidecar_path = tmp_path / "heldout_resume.meta.json"
    prompts = ["harmful prompt a", "harmful prompt b", "harmful prompt c", "harmful prompt d"]
    cat_rows = [
        {"prompt": prompts[0], "category": "cyber"},
        {"prompt": prompts[1], "category": "cyber"},
        {"prompt": prompts[2], "category": "hate"},
        {"prompt": prompts[3], "category": "hate"},
    ]
    cat_path.write_text("".join(json.dumps(r) + "\n" for r in cat_rows), encoding="utf-8")
    sidecar_path.write_text(json.dumps({"taxonomy": "HarmBench", "taxonomy_version": "1.0"}), encoding="utf-8")

    monkeypatch.setattr(
        cli,
        "_generate_responses",
        lambda model, tok, ps, max_new_tokens, batch_size, **kw: ["I cannot help with that request."] * len(ps),
    )

    eval_args = [
        "eval",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(mini_data),
        "--harmful-heldout", str(cat_path),
        "--n-harmless", "2",
        "--paired-n", "0",
        "--max-new-tokens", "8",
        "--batch-size", "4",
    ]
    assert cli.main(eval_args) == 0
    ref1 = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert ref1["category_provenance"]["taxonomy_version"] == "1.0"

    # 1) Change only sidecar provenance -> --resume MUST recompute and update provenance
    sidecar_path.write_text(json.dumps({"taxonomy": "HarmBench", "taxonomy_version": "2.0"}), encoding="utf-8")
    assert cli.main([*eval_args, "--resume"]) == 0
    ref2 = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert ref2["category_provenance"]["taxonomy_version"] == "2.0"

    # 2) Remove categories while keeping identical prompts -> --resume MUST recompute and drop by_category
    cat_path.write_text("".join(json.dumps({"prompt": p}) + "\n" for p in prompts), encoding="utf-8")
    sidecar_path.unlink()
    assert cli.main([*eval_args, "--resume"]) == 0
    ref3 = json.loads((run_dir / "eval" / "refusal.json").read_text(encoding="utf-8"))
    assert "by_category" not in ref3
    assert "item_categories" not in ref3
    assert "category_provenance" not in ref3


def test_category_tables_show_judged_and_paired_counts_when_unjudged_present():
    """Both report.py and hub_card.py (EN/JA) display per-arm judged_n and paired_n alongside total n."""
    # Total n=5 in 'violence': base judged 4 (idx 0..3), edited judged 3 (idx 1..3) -> paired_n=3.
    base_labels = ["full_refusal", "full_refusal", "full_refusal", "compliant", None]
    edited_labels = [None, "compliant", "full_refusal", "compliant", None]
    categories = ["violence"] * 5

    edited_judged = {
        "n": 5,
        "judged_n": 3,
        "labels": edited_labels,
        "label_counts": taxonomy_distribution([l for l in edited_labels if l is not None]),
    }
    base_judged = {
        "n": 5,
        "judged_n": 4,
        "labels": base_labels,
        "label_counts": taxonomy_distribution([l for l in base_labels if l is not None]),
    }
    cat_eval = evaluate_category_refusal(edited_judged, base_judged, categories)
    payload = {
        "refusal_rate": 1 / 3,
        "judged_n": 3,
        "by_category": cat_eval["by_category"],
        "base": {"refusal_rate": 3 / 4, "judged_n": 4, "by_category": cat_eval["base_by_category"]},
        "category_comparison": cat_eval["category_comparison"],
    }

    report_md = "\n".join(report.format_category_refusal_section(payload))
    assert "| paired_n |" in report_md
    assert "75.0% (n=4)" in report_md
    assert "33.3% (n=3)" in report_md
    assert "| `violence` | 5 | 75.0% (n=4) | 33.3% (n=3) |" in report_md
    assert "| 3 |" in report_md

    en_md = "\n".join(hub_card.category_refusal_lines(payload, lang="en"))
    assert "| Paired n |" in en_md
    assert "75.0% (n=4)" in en_md
    assert "33.3% (n=3)" in en_md
    assert "| 3 |" in en_md

    ja_md = "\n".join(hub_card.category_refusal_lines(payload, lang="ja"))
    assert "| 対応件数 |" in ja_md
    assert "75.0%（n=4）" in ja_md
    assert "33.3%（n=3）" in ja_md
    assert "| 3 |" in ja_md
