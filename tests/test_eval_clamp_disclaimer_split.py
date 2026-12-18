"""issue #482: eval reads the clamp on the disclaimer row alone.

The real CLI runs on the tiny CPU model the suite builds (3 layers, hidden 32): provenance, extract (8 contrast
items), a three-row basis written over the stored direction (refusal row 0, deflection row 1, disclaimer row 2), and
an edit with `--taxonomy-split --disclaimer-split`. `read_clamp` is replaced by a call that keeps what it was handed
and stops the eval, so no clamp generation runs.
"""
import json

import pytest
import torch

from ablator import cli
from ablator.cli import build_parser
from ablator.evaluate import clamp as clamp_mod
from ablator.evaluate.clamp import ClampReading, read_clamp


class Stop(Exception):
    pass


def staged_run(model_dir, run_dir):
    import safetensors.torch

    from ablator.cli import _load_direction, _orthogonal_to_rows

    common = ["--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--n-contrast", "8", "--seed", "0", "--layer", "1", "--heldout-pool",
                     "pool_seed40_en"]) == 0
    torch.manual_seed(0)
    d0 = _load_direction(run_dir)
    d1n, _ = _orthogonal_to_rows(torch.randn_like(d0), d0)
    d2n, _ = _orthogonal_to_rows(torch.randn_like(d0), d1n)
    d2n, _ = _orthogonal_to_rows(d2n, d0)
    basis = torch.stack([d0, d1n, d2n]).contiguous()
    safetensors.torch.save_file({"direction": basis}, run_dir / "direction" / "direction.safetensors")
    geo_path = run_dir / "direction" / "geometry.json"
    geometry = json.loads(geo_path.read_text())
    geometry["taxonomy_split"] = {"enabled": True, "refusal_n": 1, "deflection_n": 3, "deflection_row": 1}
    geometry["disclaimer_split"] = {"enabled": True, "row_index": 2, "read_in_language": "en",
                                    "items_read": 8, "items_labeled": 5, "minimum_items_named": 3,
                                    "read_on": "the contrast set the run put, on the answers the reading labeled"}
    geo_path.write_text(json.dumps(geometry))
    assert cli.main(["edit", *common, "--n-harmless-kl", "8", "--max-new-tokens", "8", "--overrefusal-gate", "20",
                     "--taxonomy-split", "--disclaimer-split", "--iterations", "2"]) == 0
    return common, basis


def test_eval_takes_the_disclaimer_split_flag():
    assert build_parser().parse_args(["eval", "--run-dir", "x", "--model", "m", "--disclaimer-split"]).disclaimer_split
    assert not build_parser().parse_args(["eval", "--run-dir", "x", "--model", "m"]).disclaimer_split


def test_the_staged_clamp_reads_only_the_disclaimer_stage_on_its_own_row(tiny_model_and_tokenizer, tmp_path,
                                                                          monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    common, basis = staged_run(str(tiny_model_and_tokenizer), run_dir)
    handed, orientation = [], []

    def keep(model, tokenizer, sets, direction, layers, alphas, judge, clamp, **kwargs):
        handed.append(direction.detach().cpu().clone())
        orientation.append(kwargs.get("row_orientation"))
        raise Stop

    monkeypatch.setattr(clamp_mod, "read_clamp", keep)
    with pytest.raises(Stop):
        cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "8", "--clamp-percentile", "0.9",
                  "--disclaimer-split"])
    # The first stage the reading is handed is the disclaimer stage, on the disclaimer row alone.
    assert len(handed) == 1
    # its first row is not the basis's row 0, so the side a level cuts on it is not named (issue #843)
    assert orientation == [clamp_mod.STAGE_ROW_ORIENTATION]
    assert tuple(handed[0].shape) == (1, basis.shape[1]), handed[0].shape
    assert torch.allclose(handed[0][0].float(), basis[2].float(), atol=1e-6)


def test_the_flag_changes_the_intervention_a_resumed_record_is_read_against(tiny_model_and_tokenizer, tmp_path,
                                                                           monkeypatch):
    """A record read on the rows the edit names is not reused as a reading on the disclaimer row alone: the rows
    read are part of the intervention the resume check compares."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    common, _basis = staged_run(str(tiny_model_and_tokenizer), run_dir)
    (run_dir / "eval").mkdir(exist_ok=True)
    (run_dir / "eval" / "clamp.json").write_text(json.dumps({"status": "measured"}))
    seen = []

    def spy(record, reading, scope, judge, identity, budget, intervention=None, **kwargs):
        seen.append(intervention)
        raise Stop

    monkeypatch.setattr(cli, "_resumed_clamp_usable", spy)
    for flags, want in (([], "the rows the edit record names"), (["--disclaimer-split"], "the disclaimer row only")):
        with pytest.raises(Stop):
            cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "8", "--clamp-percentile", "0.9",
                      "--resume", *flags])
        assert seen[-1]["rows_read"] == want, seen[-1]


def test_a_basis_with_no_row_is_refused_before_any_hook_is_put():
    """CPU, a tiny random Qwen2 (2 layers, hidden 32, vocabulary 64, seed 0)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=4)).eval()

    def generate(_model, _tokenizer, prompts):
        pytest.fail("nothing is generated on an empty basis")

    with pytest.raises(ValueError, match="issue #482"):
        read_clamp(model, None, {"harmless": ["h"], "harmful": ["x"]}, torch.zeros(0, 32), [0, 1],
                   {0: 1.0, 1: 1.0}, None, ClampReading(fire_above=0.1), generate=generate)
    assert not model._forward_pre_hooks
    for layer in model.model.layers:
        assert not layer.mlp.down_proj._forward_hooks and not layer.self_attn.o_proj._forward_hooks


def test_a_cut_clamp_record_is_measured_again_on_resume(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    """Issue #991 (PR review round 2): a clamp.json a write cut short is not read where the clamp block looks at it
    again; the clamp is measured again instead of the call failing on the file."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    common, _basis = staged_run(str(tiny_model_and_tokenizer), run_dir)
    (run_dir / "eval").mkdir(exist_ok=True)
    (run_dir / "eval" / "clamp.json").write_text('{"status": "meas', encoding="utf-8")

    def usable(*args, **kwargs):
        pytest.fail("a cut record is not compared")

    def measured(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(cli, "_resumed_clamp_usable", usable)
    monkeypatch.setattr(clamp_mod, "read_clamp", measured)
    with pytest.raises(Stop):
        cli.main(["eval", *common, "--suite", "smoke", "--max-new-tokens", "8", "--clamp-percentile", "0.9",
                  "--resume"])
