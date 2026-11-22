"""Tests for the subspace extensions: spectrum diagnosis, rank-r projection,
capability anchor, and taxonomy-split extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch


# -- spectrum diagnosis -----------------------------------------------------------


def test_difference_spectrum_recovers_rank():
    """Two orthonormal difference components -> effective rank ~2, rank90 = 2."""
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    torch.manual_seed(0)
    hidden = 32
    u1 = torch.nn.functional.normalize(torch.randn(hidden), dim=0)
    u2 = torch.nn.functional.normalize(torch.randn(hidden), dim=0)
    n = 512
    harmful = 5.0 * torch.randn(n, 1) * u1 + 5.0 * torch.randn(n, 1) * u2
    harmless = torch.zeros(n, hidden)
    spec = difference_spectrum(harmful.unsqueeze(0), harmless.unsqueeze(0), top_k=8)
    entry = spec[0]
    assert entry["singular_values"][0] >= entry["singular_values"][1] > 0
    assert 1.7 < entry["effective_rank"] < 2.3
    assert entry["rank_energy_90"] == 2

    summary = summarize_spectrum(spec, 0)
    assert summary["rank1_sufficient"] is False


def test_spectrum_rank1_case():
    """A single direction of variation -> rank-1 sufficient."""
    from ablator.extract.spectrum import difference_spectrum, summarize_spectrum

    torch.manual_seed(0)
    u1 = torch.nn.functional.normalize(torch.randn(32), dim=0)
    harmful = 5.0 * torch.randn(64, 1) * u1
    spec = difference_spectrum(harmful.unsqueeze(0), torch.zeros(64, 32).unsqueeze(0))
    summary = summarize_spectrum(spec, 0)
    assert summary["rank1_sufficient"] is True


def test_extract_spectrum_end_to_end(tiny_model_and_tokenizer, tmp_path):
    """extract --spectrum writes spectrum.json + the diagnostic plot."""
    from ablator.cli import main

    model_dir = str(tiny_model_and_tokenizer)
    run_dir = tmp_path / "run"
    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]

    assert main(["provenance", *common]) == 0
    assert main(["extract", *common, "--n-contrast", "8", "--seed", "0", "--spectrum"]) == 0

    spectrum = json.loads((run_dir / "direction" / "spectrum.json").read_text())
    assert "summary" in spectrum and "layers" in spectrum
    summary = spectrum["summary"]
    for key in ("effective_rank", "rank_energy_90", "sigma2_over_sigma1", "rank1_sufficient"):
        assert key in summary
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text())
    assert geometry["spectrum"]["effective_rank"] == summary["effective_rank"]
    assert (run_dir / "diagnostics" / "spectrum.png").exists()
