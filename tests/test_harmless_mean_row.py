"""Each layer's direction is orthogonalized against the harmless mean of its own layer (issue #249).

The last row of the hidden-state stack is the state after the final norm, not a residual. Reading the harmless
mode there and projecting it out of every layer's direction removed a post-norm vector from directions read on the
pre-norm residual. The CLI checks run `extract` on the tiny CPU fixture and read the mean the projection was handed
next to the states the run collected, so they weigh no card.
"""

from __future__ import annotations

import torch

from ablator.extract.direction import orthogonalize


def test_orthogonalize_reads_one_mean_per_row():
    torch.manual_seed(0)
    directions = torch.randn(4, 6)
    means = torch.randn(4, 6)
    out = orthogonalize(directions, means)
    for row in range(4):
        assert abs(float(out[row] @ means[row])) < 1e-5
        assert abs(float(out[row].norm()) - 1.0) < 1e-5
    # One shared vector still reads the same way as before.
    shared = orthogonalize(directions, means[0])
    assert float((shared @ means[0]).abs().max()) < 1e-5


def _run_extract(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path, *extra):
    from ablator import cli
    from ablator.extract import direction as direction_mod

    seen: dict = {}
    collect = cli._collect_at

    def spy_collect(model, tokenizer, prompts, position, used):
        states, read = collect(model, tokenizer, prompts, position, used)
        seen.setdefault("states", []).append(states)
        return states, read

    def spy_orthogonalize(direction, harmless_mean):
        seen["mean"] = harmless_mean.clone()
        return orthogonalize(direction, harmless_mean)

    subspace = direction_mod.orthogonalize_subspace

    def spy_subspace(basis, harmless_mean):
        seen["subspace_mean"] = harmless_mean.clone()
        return subspace(basis, harmless_mean)

    monkeypatch.setattr(cli, "_collect_at", spy_collect)
    monkeypatch.setattr(cli, "orthogonalize", spy_orthogonalize)
    monkeypatch.setattr(direction_mod, "orthogonalize_subspace", spy_subspace)
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                     "--n-contrast", "4", "--seed", "0", *extra]) == 0
    harmless_states = seen["states"][1]  # harmful first, harmless second
    return seen, harmless_states.mean(dim=1)


def test_extract_orthogonalizes_each_layer_against_its_own_mean(monkeypatch, tiny_model_and_tokenizer, mini_data,
                                                                tmp_path):
    seen, row_means = _run_extract(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path)
    assert seen["mean"].shape == row_means.shape
    assert torch.allclose(seen["mean"], row_means)


def test_the_subspace_basis_is_orthogonalized_against_its_layer_mean(monkeypatch, tiny_model_and_tokenizer,
                                                                     mini_data, tmp_path):
    seen, row_means = _run_extract(monkeypatch, tiny_model_and_tokenizer, mini_data, tmp_path,
                                   "--rank", "2", "--layer", "1")
    # `--layer 1` stores row 2 of the stack; the final-norm row is row 3 on the 3-layer fixture.
    assert torch.allclose(seen["subspace_mean"], row_means[2])
    assert not torch.allclose(seen["subspace_mean"], row_means[-1])
