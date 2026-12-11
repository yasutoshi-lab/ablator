"""Issue #396: the basis an edit projects onto is orthonormal, and the deflection row is put orthogonal to the
refusal rows."""

import json

import pytest
import torch

from ablator.cli import _orthogonal_to_rows
from ablator.edit.weights import refuse_not_orthonormal


def _rows(cos=0.7, h=64):
    torch.manual_seed(0)
    r1 = torch.randn(h)
    r1 /= r1.norm()
    z = torch.randn(h)
    z -= (z @ r1) * r1
    z /= z.norm()
    return r1, cos * r1 + (1 - cos ** 2) ** 0.5 * z


def test_a_basis_whose_rows_share_a_component_is_refused():
    r1, r2 = _rows()
    with pytest.raises(ValueError, match="not orthonormal"):
        refuse_not_orthonormal(torch.stack([r1, r2]), "the test")
    refuse_not_orthonormal(torch.stack([r1, _orthogonal_to_rows(r2, r1)[0]]), "the test")
    refuse_not_orthonormal(r1, "the test")


def test_the_deflection_row_is_put_orthogonal_and_its_share_inside_is_recorded():
    r1, r2 = _rows()
    row, overlap = _orthogonal_to_rows(r2, r1)
    assert abs(float(row @ r1)) < 1e-6 and abs(float(row.norm()) - 1.0) < 1e-6
    assert abs(overlap - 0.7) < 1e-5
    with pytest.raises(ValueError, match="inside the span"):
        _orthogonal_to_rows(r1 * 3.0, r1)


def _direction_with_deflection(run_dir, d1):
    import safetensors.torch

    from ablator.cli import _load_direction

    d0 = _load_direction(run_dir)
    safetensors.torch.save_file({"direction": torch.stack([d0, d1(d0)]).contiguous()},
                                run_dir / "direction" / "direction.safetensors")
    geo_path = run_dir / "direction" / "geometry.json"
    geometry = json.loads(geo_path.read_text())
    geometry["taxonomy_split"] = {"enabled": True, "refusal_n": 5, "deflection_n": 3, "deflection_row": 1}
    geo_path.write_text(json.dumps(geometry))


def test_an_edit_without_the_split_leaves_the_deflection_row_out_of_the_rank_search(tiny_model_and_tokenizer,
                                                                                    tmp_path):
    import yaml

    from ablator.cli import main

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en"]) == 0

    def orthogonal(d0):
        d1 = torch.randn_like(d0)
        return torch.nn.functional.normalize(d1 - (d1 @ d0) / (d0 @ d0) * d0, dim=0)

    _direction_with_deflection(run_dir, orthogonal)
    assert main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                 "--overrefusal-gate", "20", "--iterations", "2"]) == 0
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    assert edit["deflection_row_left_out"]["row"] == 1
    assert edit["rank"] == 1


def test_a_split_edit_on_a_deflection_row_inside_the_refusal_span_is_refused(tiny_model_and_tokenizer, tmp_path):
    from ablator.cli import main

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--heldout-pool", "pool_seed40_en"]) == 0

    def leaning(d0):
        d1 = torch.randn_like(d0)
        return torch.nn.functional.normalize(d0 / d0.norm() + 0.5 * d1 / d1.norm(), dim=0)

    _direction_with_deflection(run_dir, leaning)
    with pytest.raises(ValueError, match="re-extract the direction"):
        main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
              "--overrefusal-gate", "20", "--taxonomy-split", "--iterations", "2"])


def test_the_rank_search_checks_only_the_rows_a_trial_reaches():
    """PR #435 review round 1: a non-orthogonal row the cap leaves out does not stop the search."""
    from ablator.edit.search import StrengthSearch

    r1, r2 = _rows()

    class Stop(Exception):
        pass

    search = StrengthSearch.__new__(StrengthSearch)
    search._new_trace = list

    def run(directions, base_model, **kw):
        raise Stop(directions.shape)

    search.run = run
    with pytest.raises(Stop):
        search.run_rank_search(torch.stack([r1, r2]), None, max_rank=1)
    with pytest.raises(ValueError, match="not orthonormal"):
        search.run_rank_search(torch.stack([r1, r2]), None, max_rank=2)
