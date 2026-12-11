"""`--no-orthogonalize` keeps the harmless-mean component at rank > 1 too (issue #255).

The rank > 1 basis was projected against the harmless mean whatever the flag said, while the record named the
projection as not applied, so the two settings stored the same basis. The check runs `extract` on the tiny CPU
fixture and reads the stored basis against the mean the run collected, so it weighs no card.
"""

from __future__ import annotations

import json

import torch


def _extract(monkeypatch, tiny_model_and_tokenizer, mini_data, run_dir, *extra):
    from ablator import cli

    seen: dict = {}
    collect = cli._collect_at

    def spy_collect(model, tokenizer, prompts, position, used):
        states, read = collect(model, tokenizer, prompts, position, used)
        seen.setdefault("states", []).append(states)
        return states, read

    monkeypatch.setattr(cli, "_collect_at", spy_collect)
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                     "--n-contrast", "4", "--seed", "0", "--rank", "2", "--layer", "1", *extra]) == 0
    from safetensors.torch import load_file
    basis = load_file(run_dir / "direction" / "direction.safetensors")["direction"]
    geometry = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    mean = seen["states"][1].mean(dim=1)[2]  # `--layer 1` stores row 2 of the stack
    return basis, geometry, mean / mean.norm()


def test_the_rank_two_basis_follows_the_flag(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path):
    on, on_geometry, mean = _extract(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path / "on")
    off, off_geometry, _ = _extract(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path / "off",
                                    "--no-orthogonalize")
    assert on.shape == off.shape == (2, mean.shape[0])
    assert on_geometry["orthogonalize"] is True and off_geometry["orthogonalize"] is False
    # With the projection, the basis holds no harmless-mean component; without it, the basis keeps some.
    assert float((on.float() @ mean).abs().max()) < 1e-4
    assert float((off.float() @ mean).abs().max()) > 1e-3
    # Both are orthonormal, so the subspace edit stays well defined either way.
    for basis in (on, off):
        assert torch.allclose(basis.float() @ basis.float().T, torch.eye(2), atol=1e-4)
