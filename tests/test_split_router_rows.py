"""Under --taxonomy-split the router and the transplant read the rows the stages projected, not every row of the
stored basis (issue #716). Run on the CPU with the suite's tiny model."""

import json

import safetensors.torch
import torch
import yaml

from ablator import cli
from ablator.edit import router as router_arm


def test_the_router_reads_the_rows_the_stages_projected(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0",
                     "--heldout-pool", "pool_seed40_en"]) == 0
    d0 = cli._load_direction(run_dir)
    torch.manual_seed(3)
    # Three orthonormal rows: refusal (0), deflection (1), and a row no stage projects (2).
    rows = [d0 / d0.norm()]
    for _ in range(2):
        v = torch.randn_like(d0)
        for r in rows:
            v = v - (v @ r) * r
        rows.append(v / v.norm())
    stack = torch.stack(rows).contiguous()
    safetensors.torch.save_file({"direction": stack}, run_dir / "direction" / "direction.safetensors")
    geo_path = run_dir / "direction" / "geometry.json"
    geometry = json.loads(geo_path.read_text())
    geometry["taxonomy_split"] = {"enabled": True, "refusal_n": 5, "deflection_n": 3, "deflection_row": 1}
    geo_path.write_text(json.dumps(geometry))

    seen = []
    real = router_arm.apply_router_arm

    def spy(model, mode, n, strength, direction=None, **kw):
        seen.append(direction.detach().clone())
        return real(model, mode, n, strength, direction=direction, **kw)

    monkeypatch.setattr(router_arm, "apply_router_arm", spy)
    assert cli.main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8",
                     "--overrefusal-gate", "20", "--taxonomy-split", "--iterations", "1"]) == 0
    assert len(seen) == 1 and seen[0].shape[0] == 2
    assert torch.allclose(seen[0].float(), stack[:2].float())
    edit = yaml.safe_load((run_dir / "manifest.yaml").read_text())["edit"]
    assert edit["router_arm"]["direction_rows"] == [[0, 1], [1, 2]]


def test_the_rows_are_named_on_the_stored_direction_through_the_acquisition():
    """PR #789 review round 1: a single-layer acquisition took a stored row, so row 0 of the edit is that row."""
    assert cli.stored_direction_rows([[0, 1]], {"mode": "single_layer", "read": [5]}) == [[5, 6]]
    assert cli.stored_direction_rows([[0, 2]], {"mode": "per_layer", "read": "every row"}) == [[0, 2]]
    assert cli.stored_direction_rows([[0, 1]], {"mode": "interpolated", "read": "a mix"}) is None
    assert cli.stored_direction_rows([[0, 1], [1, 2]], None) == [[0, 1], [1, 2]]
    assert cli.stored_direction_rows(None, {"read": [3]}) is None
