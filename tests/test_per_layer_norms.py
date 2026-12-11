"""Issue #401: the extract record writes the size of each layer's mean difference, not the normalized 1.0."""

import json

import torch


def test_the_per_layer_norms_are_the_mean_difference_before_normalization(tiny_model_and_tokenizer, tmp_path,
                                                                         monkeypatch):
    from ablator import cli

    seen = {}
    real = cli.difference_of_means

    def keep(harmful, harmless):
        seen["raw"] = (harmful.float().mean(dim=1) - harmless.float().mean(dim=1)).norm(dim=-1)
        return real(harmful, harmless)

    monkeypatch.setattr(cli, "difference_of_means", keep)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en"]) == 0
    norms = json.loads((run_dir / "direction" / "geometry.json").read_text())["per_layer_norms"]
    assert torch.allclose(torch.tensor(norms), seen["raw"], atol=1e-4)
    assert not all(abs(v - 1.0) < 1e-6 for v in norms)
