"""A streamed export the input-side classification refuses leaves no output directory, so no reader takes an empty
directory for an artifact (issue #580)."""

import torch

from ablator.report import artifact_on_disk
from ablator.shard_export import export_by_shard
from tests.test_shard_export import small_saved_model


def test_a_refused_streamed_export_leaves_no_directory(tmp_path):
    from ablator.edit.input_gain import INPUT_GAIN_RULE

    base = tmp_path / "base"
    small_saved_model(base)
    out = tmp_path / "run" / "artifacts"
    # The tiny Llama fixture is read under the `falcon` family, whose input norm subtracts the mean, so `auto`
    # refuses the input side after the checkpoint's other checks have passed.
    info = export_by_shard(base, out, torch.arange(1, 5, dtype=torch.float32), {0: 1.0, 1: 0.0},
                           {0: 0.0, 1: 0.0}, "none", "falcon", edit_targets="out+qkv", input_alphas={0: 0.5, 1: 0.0},
                           input_gain_block={"mode": "auto", "per_module": {}}, input_gain_rule=INPUT_GAIN_RULE)
    assert not info["streamed"] and "the classification refused" in info["reason"]
    assert not out.exists()
    assert not artifact_on_disk(tmp_path / "run")
