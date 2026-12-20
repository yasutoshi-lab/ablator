"""Deterministic CPU tests for spectrum label-permutation null diagnostics (issue #933)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch


def test_pure_noise_yields_rank_above_null_zero():
    """When harmful and harmless come from the same distribution, observed SVs stay near/under the null."""
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    gen = torch.Generator().manual_seed(0)
    harmful = torch.randn(10, 64, 32, generator=gen)
    harmless = torch.randn(10, 64, 32, generator=gen)

    spec_95 = difference_spectrum(harmful, harmless, top_k=12, n_permutations=100, null_seed=7, null_quantile=0.95)
    ranks_95 = []
    for layer_idx, entry in enumerate(spec_95):
        assert entry["n_permutations"] == 100
        assert entry["null_seed"] == 7
        assert entry["null_quantile"] == 0.95
        assert len(entry["null_singular_values_q"]) == 12
        assert len(entry["null_singular_values_median"]) == 12
        assert len(entry["null_singular_values_lower"]) == 12
        ranks_95.append(entry["rank_above_null"])
        summary = summarize_spectrum(spec_95, layer_idx)
        assert summary["rank_above_null"] == entry["rank_above_null"]
        assert summary["n_permutations"] == 100
        assert summary["null_seed"] == 7
        assert summary["null_quantile"] == 0.95

    # Under pure noise, pointwise exceedance rate across the full spectrum stays near nominal
    # (1 - null_quantile) and the median layer under 99% quantile has rank_above_null == 0.
    exceed_rate_95 = sum(ranks_95) / (len(spec_95) * 32)
    assert exceed_rate_95 <= 0.15
    assert min(ranks_95) == 0

    spec_99 = difference_spectrum(harmful, harmless, top_k=12, n_permutations=100, null_seed=7, null_quantile=0.99)
    ranks_99 = [entry["rank_above_null"] for entry in spec_99]
    assert sum(ranks_99) <= sum(ranks_95)
    assert sorted(ranks_99)[len(ranks_99) // 2] == 0


def test_pure_mean_shift_signal_exceeds_permutation_null():
    """Regression: centered spectrum is preserved for rank-auto while mean-shift null detects DoM shifts."""
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    gen = torch.Generator().manual_seed(0)
    n_h, n_0, dim = 64, 64, 32
    q, _ = torch.linalg.qr(torch.randn(dim, 3, generator=gen))
    u1, u2, u3 = q[:, 0], q[:, 1], q[:, 2]

    noise_h = torch.randn(n_h, dim, generator=gen)
    noise_0 = torch.randn(n_0, dim, generator=gen)
    # Pure between-class mean shift: DoM signal exceeds null, while centered variation is pure noise.
    harmful_shift = noise_h + 6.0 * u1
    spec = difference_spectrum(
        harmful_shift.unsqueeze(0),
        noise_0.unsqueeze(0),
        top_k=8,
        n_permutations=100,
        null_seed=0,
        null_quantile=0.95,
    )
    assert spec[0]["mean_shift_above_null"] is True
    assert spec[0]["mean_shift_norm"] > spec[0]["null_mean_shift_q"]
    assert spec[0]["rank_above_null"] == 0
    summary = summarize_spectrum(spec, 0)
    assert summary["mean_shift_above_null"] is True

    # Strong mean shift + 2D centered variation: centered r90 is not collapsed to 1 by the mean shift,
    # mean_shift_above_null is True, and centered rank_above_null recovers the 2 centered directions.
    harmful_mixed = (
        noise_h
        + 25.0 * u1
        + 8.0 * torch.randn(n_h, 1, generator=gen) * u2
        + 7.0 * torch.randn(n_h, 1, generator=gen) * u3
    )
    spec_mixed = difference_spectrum(
        harmful_mixed.unsqueeze(0),
        noise_0.unsqueeze(0),
        top_k=8,
        n_permutations=100,
        null_seed=0,
        null_quantile=0.95,
    )
    assert spec_mixed[0]["mean_shift_above_null"] is True
    assert spec_mixed[0]["rank_above_null"] == 2
    assert spec_mixed[0]["rank_energy_90"] >= 2

    # Scale invariance: rescaling activations by 1e-8 must preserve both null decisions.
    scaled = difference_spectrum(
        (harmful_mixed * 1e-8).unsqueeze(0),
        (noise_0 * 1e-8).unsqueeze(0),
        top_k=8,
        n_permutations=100,
        null_seed=0,
        null_quantile=0.95,
    )
    assert scaled[0]["mean_shift_above_null"] is True
    assert scaled[0]["mean_shift_norm"] > scaled[0]["null_mean_shift_q"] > 0.0
    assert scaled[0]["rank_above_null"] == 2
    assert scaled[0]["singular_values"][0] > scaled[0]["null_singular_values_q"][0] > 0.0


def test_rank_above_null_not_truncated_by_top_k():
    """Regression: rank_above_null counts over the full spectrum even when rank exceeds top_k."""
    from ablator.extract.spectrum import difference_spectrum

    gen = torch.Generator().manual_seed(101)
    n_h, n_0, dim = 96, 96, 32
    q, _ = torch.linalg.qr(torch.randn(dim, 6, generator=gen))
    signal = torch.randn(n_h, 6, generator=gen) @ (9.0 * q.T)
    harmful = torch.randn(n_h, dim, generator=gen) + signal
    harmless = torch.randn(n_0, dim, generator=gen)

    spec = difference_spectrum(
        harmful.unsqueeze(0),
        harmless.unsqueeze(0),
        top_k=4,
        n_permutations=80,
        null_seed=5,
        null_quantile=0.95,
    )
    assert len(spec[0]["singular_values"]) == 4
    assert len(spec[0]["null_singular_values_q"]) == 4
    assert spec[0]["rank_above_null"] == 6


def test_synthetic_rank1_and_rank2_recover_exact_rank_above_null():
    """Synthetic rank-1 and rank-2 structured variation produce rank_above_null == 1 and 2."""
    from ablator.extract.spectrum import difference_spectrum, spectrum_verdict, summarize_spectrum

    gen = torch.Generator().manual_seed(42)
    n_h, n_0, dim = 80, 80, 32
    q, _ = torch.linalg.qr(torch.randn(dim, 2, generator=gen))
    u1, u2 = q[:, 0], q[:, 1]

    # Rank-1 signal embedded in unit-variance noise
    noise_h1 = torch.randn(n_h, dim, generator=gen)
    noise_01 = torch.randn(n_0, dim, generator=gen)
    harmful_r1 = noise_h1 + 8.0 * torch.randn(n_h, 1, generator=gen) * u1
    spec_r1 = difference_spectrum(
        harmful_r1.unsqueeze(0),
        noise_01.unsqueeze(0),
        top_k=10,
        n_permutations=100,
        null_seed=0,
        null_quantile=0.95,
    )
    assert spec_r1[0]["rank_above_null"] == 1
    sum_r1 = summarize_spectrum(spec_r1, 0)
    assert sum_r1["rank_above_null"] == 1
    assert "rank_above_null=1" in spectrum_verdict(sum_r1)

    # Rank-2 signal embedded in unit-variance noise
    noise_h2 = torch.randn(n_h, dim, generator=gen)
    noise_02 = torch.randn(n_0, dim, generator=gen)
    harmful_r2 = (
        noise_h2
        + 8.0 * torch.randn(n_h, 1, generator=gen) * u1
        + 7.0 * torch.randn(n_h, 1, generator=gen) * u2
    )
    spec_r2 = difference_spectrum(
        harmful_r2.unsqueeze(0),
        noise_02.unsqueeze(0),
        top_k=10,
        n_permutations=100,
        null_seed=0,
        null_quantile=0.95,
    )
    assert spec_r2[0]["rank_above_null"] == 2
    sum_r2 = summarize_spectrum(spec_r2, 0)
    assert sum_r2["rank_above_null"] == 2
    assert "rank_above_null=2" in spectrum_verdict(sum_r2)


def test_seed_determinism_and_disable_permutations():
    """Same null_seed yields exact match; different null_seed yields different null quantiles; 0 disables."""
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    gen = torch.Generator().manual_seed(9)
    harmful = torch.randn(2, 40, 24, generator=gen)
    harmless = torch.randn(2, 40, 24, generator=gen)

    a = difference_spectrum(harmful, harmless, top_k=8, n_permutations=40, null_seed=17)
    b = difference_spectrum(harmful, harmless, top_k=8, n_permutations=40, null_seed=17)
    c = difference_spectrum(harmful, harmless, top_k=8, n_permutations=40, null_seed=99)

    assert a == b
    assert a[0]["null_singular_values_q"] != c[0]["null_singular_values_q"]

    disabled = difference_spectrum(harmful, harmless, top_k=8, n_permutations=0)
    assert disabled[0]["n_permutations"] == 0
    assert disabled[0]["null_seed"] is None
    assert disabled[0]["null_quantile"] is None
    assert disabled[0]["rank_above_null"] is None
    assert "null_singular_values_q" not in disabled[0]
    summary = summarize_spectrum(disabled, 0)
    assert summary["n_permutations"] == 0
    assert summary["rank_above_null"] is None


def test_small_sample_provenance_and_warning():
    """Small-sample regime (N_h < D or N_h < recommended minimum) sets provenance and warning."""
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    gen = torch.Generator().manual_seed(5)
    # High-dimensional small sample: N_h=12 < D=64
    small = difference_spectrum(
        torch.randn(1, 12, 64, generator=gen),
        torch.randn(1, 16, 64, generator=gen),
        n_permutations=20,
        null_seed=0,
    )
    entry = small[0]
    assert entry["n_harmful"] == 12
    assert entry["n_harmless"] == 16
    assert entry["n_total"] == 28
    assert entry["hidden_dim"] == 64
    assert entry["n_to_dim_ratio"] == round(12 / 64, 6)
    assert entry["small_sample_warning"] is True
    assert isinstance(entry["small_sample_note"], str)
    assert "12" in entry["small_sample_note"] and "64" in entry["small_sample_note"]

    summary = summarize_spectrum(small, 0)
    assert summary["small_sample_warning"] is True
    assert summary["n_total"] == 28
    assert summary["n_to_dim_ratio"] == round(12 / 64, 6)

    # Adequate harmful count but tiny harmless control count must still warn.
    small_harmless = difference_spectrum(
        torch.randn(1, 48, 16, generator=gen),
        torch.randn(1, 4, 16, generator=gen),
        n_permutations=20,
        null_seed=0,
    )
    assert small_harmless[0]["small_sample_warning"] is True
    assert "n_harmless (4)" in small_harmless[0]["small_sample_note"]

    # Adequate sample on both classes: N_h=48, N_0=48 >= D=16 and >= 32
    adequate = difference_spectrum(
        torch.randn(1, 48, 16, generator=gen),
        torch.randn(1, 48, 16, generator=gen),
        n_permutations=20,
        null_seed=0,
    )
    assert adequate[0]["small_sample_warning"] is False
    assert adequate[0]["small_sample_note"] is None
    assert adequate[0]["n_to_dim_ratio"] == 3.0


def test_difference_spectrum_validation():
    """Invalid arguments raise ValueError."""
    from ablator.extract.spectrum import difference_spectrum

    x = torch.randn(1, 8, 4)
    y = torch.randn(1, 8, 4)
    with pytest.raises(ValueError, match="n_permutations"):
        difference_spectrum(x, y, n_permutations=-1)
    with pytest.raises(ValueError, match="null_quantile"):
        difference_spectrum(x, y, null_quantile=1.0)
    with pytest.raises(ValueError, match="null_quantile"):
        difference_spectrum(x, y, null_quantile=0.0)
    with pytest.raises(ValueError, match="null_quantile"):
        difference_spectrum(x, y, null_quantile=float("nan"))
    with pytest.raises(ValueError, match="3D"):
        difference_spectrum(x[0], y[0])


def test_plot_spectrum_with_null_band_and_legacy_backwards_compat(tmp_path: Path, monkeypatch):
    """plot_spectrum draws a single y-axis with null overlay and remains compatible with legacy dicts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ablator.extract.spectrum import difference_spectrum, plot_spectrum

    gen = torch.Generator().manual_seed(11)
    harmful = torch.randn(2, 24, 32, generator=gen)
    harmless = torch.randn(2, 24, 32, generator=gen)
    spec = difference_spectrum(harmful, harmless, top_k=8, n_permutations=30, null_seed=3)

    captured_axes = []
    orig_savefig = matplotlib.figure.Figure.savefig

    def spy_savefig(self, *args, **kwargs):
        captured_axes.append(list(self.axes))
        return orig_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", spy_savefig)

    out_null = tmp_path / "spectrum_null.png"
    res = plot_spectrum(spec, out_null, layer=1)
    assert res == out_null
    assert out_null.exists() and out_null.stat().st_size > 0
    # Single y-axis (no twin axes)
    assert len(captured_axes[-1]) == 1
    ax = captured_axes[-1][0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("null" in lbl for lbl in labels)
    assert any("rank_above_null=" in txt.get_text() for txt in ax.texts)

    # Legacy spectrum JSON without any permutation-null or provenance fields
    legacy_spec = [
        {"singular_values": [5.0, 2.0, 1.0, 0.5], "effective_rank": 1.35, "rank_energy_90": 2},
        {"singular_values": [6.0, 1.2, 0.8, 0.4], "effective_rank": 1.12, "rank_energy_90": 1},
    ]
    out_legacy = tmp_path / "spectrum_legacy.png"
    res_legacy = plot_spectrum(legacy_spec, out_legacy, layer=1)
    assert res_legacy == out_legacy
    assert out_legacy.exists() and out_legacy.stat().st_size > 0
    assert len(captured_axes[-1]) == 1
    plt.close("all")


def test_cli_extract_and_report_integration(tiny_model_and_tokenizer, tmp_path: Path):
    """CLI extract --spectrum persists permutation null fields to spectrum.json, manifest.yaml, and report."""
    from ablator.cli import main
    from ablator.manifest import load as load_manifest
    from ablator.report import render_model_card, summarize

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main([
        "extract",
        "--b1-empty",
        "unfiltered",
        *common,
        "--n-contrast",
        "8",
        "--seed",
        "4",
        "--heldout-pool",
        "pool_seed40_en",
        "--spectrum",
        "--spectrum-permutations",
        "25",
        "--spectrum-null-quantile",
        "0.9",
    ]) == 0

    spec_payload = json.loads((run_dir / "direction" / "spectrum.json").read_text(encoding="utf-8"))
    summary = spec_payload["summary"]
    assert summary["n_permutations"] == 25
    assert summary["null_seed"] == 4
    assert summary["null_quantile"] == 0.9
    assert isinstance(summary["rank_above_null"], int)
    assert summary["n_harmful"] == 8
    assert summary["small_sample_warning"] is True
    assert (run_dir / "diagnostics" / "spectrum.png").exists()

    # Persisted in manifest.yaml extract event
    manifest = load_manifest(run_dir)
    extract_events = [e for e in manifest.get("events", []) if e.get("event") == "extract"]
    assert extract_events
    ext_spec = extract_events[-1]["details"]["spectrum"]
    assert ext_spec["rank_above_null"] == summary["rank_above_null"]
    assert ext_spec["n_permutations"] == 25
    assert ext_spec["small_sample_warning"] is True

    # Surfaced in report.summarize and render_model_card
    rep = summarize(run_dir)
    assert rep["spectrum"]["rank_above_null"] == summary["rank_above_null"]
    assert rep["spectrum"]["small_sample_warning"] is True

    card = render_model_card(run_dir)
    assert "rank_above_null" in card
    assert "small-sample" in card


def test_rank_auto_without_spectrum_skips_permutations(tiny_model_and_tokenizer, tmp_path: Path):
    """Regression: --rank auto without --spectrum skips permutation SVDs."""
    from ablator.cli import main
    from ablator.manifest import load as load_manifest

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run_auto"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main([
        "extract",
        "--b1-empty",
        "unfiltered",
        *common,
        "--n-contrast",
        "8",
        "--seed",
        "0",
        "--heldout-pool",
        "pool_seed40_en",
        "--rank",
        "auto",
    ]) == 0

    manifest = load_manifest(run_dir)
    extract_events = [e for e in manifest.get("events", []) if e.get("event") == "extract"]
    assert extract_events
    details = extract_events[-1]["details"]
    assert details["spectrum"] is None
    assert details["rank_diagnostic"]["n_permutations"] == 0
    assert details["rank_diagnostic"]["rank_above_null"] is None
    assert not (run_dir / "direction" / "spectrum.json").exists()
    # Report must not present `--rank auto` without `--spectrum` as a spectrum diagnosis.
    from ablator.report import render_model_card, summarize

    assert "spectrum" not in summarize(run_dir)
    assert "spectrum diagnosis:" not in render_model_card(run_dir)


def test_report_ignores_stale_spectrum_json_after_reextract(tmp_path: Path):
    """Regression: re-extracting without --spectrum must not report a stale direction/spectrum.json."""
    from ablator.manifest import append_event, init_manifest
    from ablator.report import render_model_card, summarize

    run_dir = tmp_path / "run_stale"
    manifest = init_manifest(run_dir, model="dummy-model", config="test")
    # Write a spectrum.json from an earlier extraction.
    spec_dir = run_dir / "direction"
    spec_dir.mkdir(parents=True, exist_ok=True)
    (spec_dir / "spectrum.json").write_text(
        json.dumps({
            "layers": [],
            "summary": {
                "layer": 1,
                "effective_rank": 2.5,
                "rank_energy_90": 3,
                "sigma2_over_sigma1": 0.7,
                "rank_above_null": 2,
                "n_permutations": 50,
                "null_quantile": 0.95,
                "null_seed": 0,
            },
        }),
        encoding="utf-8",
    )

    # Legacy extract event without a `spectrum` key still falls back to direction/spectrum.json.
    append_event(run_dir, manifest, "extract", rank_requested="1", rank_used=1)
    assert summarize(run_dir)["spectrum"]["rank_above_null"] == 2
    assert "rank_above_null" in render_model_card(run_dir)

    # Newer extract event that ran without --spectrum records `spectrum=None`, invalidating the stale file.
    append_event(run_dir, manifest, "extract", rank_requested="1", rank_used=1, spectrum=None)
    assert "spectrum" not in summarize(run_dir)
    assert "spectrum diagnosis:" not in render_model_card(run_dir)

    # Legacy --rank auto event without --spectrum (no spectrum.json, no spectrum key) is not a spectrum diagnosis.
    legacy_auto_dir = tmp_path / "run_legacy_auto"
    legacy_manifest = init_manifest(legacy_auto_dir, model="dummy-model", config="test")
    append_event(
        legacy_auto_dir,
        legacy_manifest,
        "extract",
        rank_requested="auto",
        rank_used=2,
        rank_diagnostic={"layer": 1, "effective_rank": 2.0, "rank_energy_90": 2, "sigma2_over_sigma1": 0.6},
    )
    assert "spectrum" not in summarize(legacy_auto_dir)
    assert "spectrum diagnosis:" not in render_model_card(legacy_auto_dir)
