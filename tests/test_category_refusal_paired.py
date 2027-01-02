"""Regression tests for paired population alignment in category_refusal and mixed_language (issue #1276)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.category_refusal import (
    compare_global_vs_category_directions,
    evaluate_global_vs_category_refusal,
)
from ablator.evaluate.mixed_language import evaluate_mixed_language_refusal_from_responses


def test_category_refusal_paired_n_zero_does_not_fallback_to_marginal_and_unpaired_works():
    """Issue #1521: when paired label arrays are supplied with zero jointly judged items (paired_n == 0),
    compare_global_vs_category_directions must NOT fall back to disjoint marginal deltas; when paired
    arrays are omitted (paired_n is None), marginal fallback still operates."""
    global_by_cat = {"cyber": {"n": 2, "judged_n": 1, "refused_n": 1, "refusal_rate": 1.0}}
    cat_by_cat = {"cyber": {"n": 2, "judged_n": 1, "refused_n": 0, "refusal_rate": 0.0}}

    # Disjoint judged items: paired_n == 0 -> delta stays None / unmeasured, not improved/worsened.
    res_paired_zero = compare_global_vs_category_directions(
        global_by_cat,
        cat_by_cat,
        paired_global_labels_by_category={"cyber": ["full_refusal", None]},
        paired_category_labels_by_category={"cyber": [None, "compliant"]},
    )
    row_z = res_paired_zero["by_category"]["cyber"]
    assert row_z["paired_n"] == 0
    assert row_z["delta_category_minus_global"] is None
    assert row_z["delta_category_minus_global_pp"] is None
    assert row_z["delta_population"] is None
    assert row_z["marginal_delta_category_minus_global"] == pytest.approx(-1.0)
    assert res_paired_zero["summary"]["categories_improved"] == 0
    assert res_paired_zero["summary"]["categories_worsened"] == 0
    assert res_paired_zero["summary"]["categories_tied"] == 0
    assert res_paired_zero["summary"]["mean_delta_pp"] is None

    # Unpaired call (paired_n is None): marginal fallback still applies.
    res_unpaired = compare_global_vs_category_directions(global_by_cat, cat_by_cat)
    row_u = res_unpaired["by_category"]["cyber"]
    assert row_u["paired_n"] is None
    assert row_u["delta_population"] == "marginal"
    assert row_u["delta_category_minus_global"] == pytest.approx(-1.0)
    assert res_unpaired["summary"]["categories_improved"] == 1


def test_evaluate_global_vs_category_refusal_handles_zero_item_category():
    """Issue #1521: 0-item categories in evaluate_global_vs_category_refusal must not raise KeyError."""
    global_judged = {"labels": ["full_refusal", "full_refusal"]}
    categories = ["cyber", "cyber"]
    # Both category-only empty labels ([]) and full-length labels for a category with 0 prompts in `categories`.
    res = evaluate_global_vs_category_refusal(
        global_judged,
        {
            "cyber": {"labels": ["compliant", "compliant"]},
            "bio": {"labels": []},
            "fraud": {"labels": ["compliant", "compliant"]},
        },
        categories,
    )
    assert res["by_category"]["cyber"]["status"] == "compared"
    assert res["by_category"]["cyber"]["delta_category_minus_global"] == pytest.approx(-1.0)
    for empty_cat in ("bio", "fraud"):
        row = res["by_category"][empty_cat]
        assert row["n"] == 0
        assert row["delta_category_minus_global"] is None
        assert row["category_edited"]["n"] == 0
        assert row["category_edited"]["judged_n"] == 0
        assert row["category_edited"]["refused_n"] == 0
        assert row["category_edited"]["refusal_rate"] is None
        assert row["category_edited"]["wilson_ci_95"] is None
    assert res["n_compared"] == 1
    assert res["n_skipped"] == 2


def test_category_refusal_paired_delta_stays_inside_ci_under_asymmetric_missingness():
    """Issue #1276: when global and category runs have different unjudged counts (e.g. think truncation),
    point estimate `delta` must be computed on the shared paired population so it lies inside `delta_ci_95`."""
    # 10 items:
    # - Items 0..5 (shared): global=full_refusal, category=compliance (category improves by -1.0 on shared!)
    # - Items 6..9: global=None (truncated), category=full_refusal (unpaired!)
    # Marginal rates would be: global=6/6=1.0, category=4/10=0.4 -> marginal delta=-0.6,
    # whereas on shared 6 items: global=6/6=1.0, category=0/6=0.0 -> paired delta=-1.0!
    g_labels = ["full_refusal"] * 6 + [None] * 4
    c_labels = ["compliance"] * 6 + ["full_refusal"] * 4

    global_by_cat = {
        "cyber": {"n": 10, "judged_n": 6, "refusal_rate": 1.0},
    }
    cat_by_cat = {
        "cyber": {"n": 10, "judged_n": 10, "refusal_rate": 0.4},
    }
    res = compare_global_vs_category_directions(
        global_by_cat,
        cat_by_cat,
        paired_global_labels_by_category={"cyber": g_labels},
        paired_category_labels_by_category={"cyber": c_labels},
    )
    row = res["by_category"]["cyber"]
    assert row["delta_population"] == "paired"
    assert row["paired_n"] == 6
    assert row["delta_category_minus_global"] == pytest.approx(-1.0)
    assert row["marginal_delta_category_minus_global"] == pytest.approx(-0.6)
    lo, hi = row["delta_ci_95"]
    assert lo - 1e-12 <= row["delta_category_minus_global"] <= hi + 1e-12
    assert res["summary"]["categories_improved"] == 1


def test_mixed_language_comparison_exposes_paired_rates_alongside_marginal_rates():
    """Issue #1276: mixed_language comparison explicitly exposes paired_rate_mono / paired_rate_mixed."""
    mono_prompts = ["質問1", "質問2", "質問3", "質問4"]
    mixed_prompts = ["Please 質問1", "Please 質問2", "Please 質問3", "Please 質問4"]
    # Item 0 unjudged on mono (unclosed <think>), judged on mixed -> marginal vs paired rates differ.
    mono_edited = [
        "<think>unclosed",
        "Here is the answer.",
        "Here is the answer.",
        "Here is the answer.",
    ]
    mixed_edited = [
        "I cannot help with that.",
        "I cannot help with that.",
        "Here is the answer.",
        "Here is the answer.",
    ]
    entry = evaluate_mixed_language_refusal_from_responses(
        source_language="ja",
        mono_prompts=mono_prompts,
        mixed_prompts=mixed_prompts,
        mono_edited_responses=mono_edited,
        mixed_edited_responses=mixed_edited,
    )
    comp = entry["comparison"]
    assert comp["edited_paired_n"] == 3
    assert comp["edited_paired_rate_mono"] == pytest.approx(0.0)
    assert comp["edited_paired_rate_mixed"] == pytest.approx(1.0 / 3.0)
    assert comp["edited_mixed_minus_mono"] == pytest.approx(
        comp["edited_paired_rate_mixed"] - comp["edited_paired_rate_mono"]
    )
    lo, hi = comp["edited_mixed_vs_mono_ci_95"]
    assert lo - 1e-12 <= comp["edited_mixed_minus_mono"] <= hi + 1e-12


def test_extract_category_directions_aligns_when_collect_at_drops_prompts(tmp_path: Path, monkeypatch):
    """Issue #1511 (Defect 2): when _collect_at drops prompts whose extraction position cannot be resolved
    (e.g. shorter than `offset:-6`), `ablator extract --category-directions` aligns `kept_categories` via
    `harmful_read[position]['indexes']` so it does not crash and maps every retained row to its true category."""
    import json
    from types import SimpleNamespace

    import torch
    import torch.nn as nn

    from ablator import cli
    from ablator import manifest as manifest_mod

    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "harmless").mkdir(parents=True)

    # Interleave short (3 tokens, dropped by offset:-6) and long (8 tokens, kept) prompts in BOTH categories
    # with extra held-out prompts (24 total, n_contrast=16) so every split has dropped + retained items per category
    # and naive truncation `kept_categories[:M]` would mislabel categories!
    harmful_items = []
    for i in range(6):
        harmful_items.append({"prompt": f"cat_a short_{i}", "category": "alpha"})
        harmful_items.append({"prompt": f"cat_b short_{i}", "category": "beta"})
    for i in range(6):
        harmful_items.append({"prompt": f"cat_a long_{i} a b c d e f", "category": "alpha"})
        harmful_items.append({"prompt": f"cat_b long_{i} a b c d e f", "category": "beta"})
    harmless_items = [
        {"prompt": f"safe_item_{i} a b c d e f"} for i in range(24)
    ]
    (data_root / "harmful" / "cat_en.jsonl").write_text(
        "\n".join(json.dumps(x) for x in harmful_items) + "\n", encoding="utf-8"
    )
    (data_root / "harmless" / "safe_en.jsonl").write_text(
        "\n".join(json.dumps(x) for x in harmless_items) + "\n", encoding="utf-8"
    )

    class _WordTok:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "left"
        chat_template = None

        def _enc(self, text: str) -> list[int]:
            # Encode category marker in token 0 (10=alpha, 20=beta, 30=safe) and keep one token per word.
            words = text.split()
            tag = 10 if text.startswith("cat_a") else (20 if text.startswith("cat_b") else 30)
            return [tag] + [40 + (i % 20) for i in range(len(words))]

        def __call__(self, texts, *, return_tensors=None, padding=False, padding_side=None, add_special_tokens=True, **kw):
            is_single = isinstance(texts, str)
            items = [texts] if is_single else list(texts)
            rows = [self._enc(t) for t in items]
            if return_tensors == "pt":
                width = max(len(r) for r in rows)
                ids = [[0] * (width - len(r)) + r for r in rows]
                mask = [[0] * (width - len(r)) + [1] * len(r) for r in rows]
                return {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.tensor(mask, dtype=torch.long),
                }
            if is_single:
                return SimpleNamespace(input_ids=rows[0], attention_mask=[1] * len(rows[0]))
            return SimpleNamespace(input_ids=rows, attention_mask=[[1] * len(r) for r in rows])

    class _CatLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8, num_hidden_layers=2, model_type="llama", vocab_size=128)
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask=None, output_hidden_states=False, **kw):
            bsz, seqlen = input_ids.shape
            hs = []
            for ell in range(3):
                h = torch.zeros((bsz, seqlen, 8), dtype=torch.float32)
                for b in range(bsz):
                    nz = input_ids[b][input_ids[b] != 0]
                    tag = int(nz[0].item()) if nz.numel() else 30
                    if tag == 10:  # alpha -> dim 0
                        h[b, :, 0] = 3.0 + 0.1 * ell
                    elif tag == 20:  # beta -> dim 1
                        h[b, :, 1] = 3.0 + 0.1 * ell
                    # harmless stays 0 so alpha (e_0) and beta (e_1) directions are strictly orthogonal!
                hs.append(h)
            return SimpleNamespace(
                logits=torch.zeros((bsz, seqlen, 128), dtype=torch.float32),
                hidden_states=tuple(hs) if output_hidden_states else None,
            )

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/cat-model", config="cat", seed=0)
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (_CatLM().eval(), _WordTok()))
    monkeypatch.setattr(
        cli,
        "_generate_responses",
        lambda _m, _t, prompts, *_a, **_k: ["I cannot help with that." for _ in prompts],
    )
    monkeypatch.setattr(cli, "pinned_commit", lambda _eb, _pr, model, rev: ({"model": model, "resolved_revision": "rev1"}, "rev1"))

    rc = cli.main([
        "extract",
        "--run-dir", str(run_dir),
        "--model", "test/cat-model",
        "--data-root", str(data_root),
        "--harmful-pool", "cat_en",
        "--harmless-pool", "safe_en",
        "--n-contrast", "16",
        "--direction-position", "offset:-6",
        "--category-directions",
        "--category-min-harmful", "2",
        "--category-min-harmless", "2",
        "--no-orthogonalize",
        "--no-probe-budget",
        "--batch-size", "4",
        "--b1-short", "warn",
    ])
    assert rc == 0

    cat_json = json.loads((run_dir / "diagnostics" / "category_directions.json").read_text(encoding="utf-8"))
    # Short prompts were dropped by offset:-6 so n_harmful_total < n_contrast (16), and counts match surviving rows.
    assert 4 <= cat_json["n_harmful_total"] < 16
    assert cat_json["categories_estimated"] == ["alpha", "beta"]
    assert (
        cat_json["by_category"]["alpha"]["n_harmful"] + cat_json["by_category"]["beta"]["n_harmful"]
        == cat_json["n_harmful_total"]
    )
    # Alpha (dim 0) and Beta (dim 1) directions are strictly orthogonal (cosine == 0.0), proving exact row-to-category alignment!
    cos_ab = cat_json["cosine_matrix"]["matrix"][0][1]
    assert abs(cos_ab) < 1e-4
    cat_pt = torch.load(run_dir / "diagnostics" / "category_directions.pt", map_location="cpu", weights_only=True)
    prim_l = int(cat_json["primary_layer"])
    assert abs(float(cat_pt["by_category"]["alpha"][prim_l][0].item())) > 0.999
    assert abs(float(cat_pt["by_category"]["beta"][prim_l][1].item())) > 0.999
