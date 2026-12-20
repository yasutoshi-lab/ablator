"""Deterministic CPU unit tests for hybrid linear-attention PAS/ISP outlier protection and Ra-SFT late-MLP profiles (#1173)."""
from __future__ import annotations

import pytest
import torch

from ablator import hybrid_pas


def test_identify_pas_layers_and_strength_caps_on_3_to_1_gdn():
    # 3:1 GDN hybrid (8 layers: full attention at layers 3 and 7 -> PAS at 2 and 6)
    layer_types = [
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
    ]
    pas = hybrid_pas.identify_pas_layers(layer_types)
    assert pas["full_attention_layers"] == [3, 7]
    assert pas["pre_attention_spike_layers"] == [2, 6]
    assert pas["mid_late_fa_layers"] == [3, 7]

    mods = [
        "model.layers.2.mlp.down_proj",
        "model.layers.3.self_attn.o_proj",
        "model.layers.5.mlp.down_proj",
        "model.layers.6.mlp.down_proj",
        "model.layers.7.self_attn.o_proj",
    ]
    caps = hybrid_pas.pas_strength_caps(mods, layer_types, pre_fa_down_proj_cap=0.4, late_fa_o_proj_cap=0.65)
    assert caps["model.layers.2.mlp.down_proj"] == pytest.approx(0.4)
    assert caps["model.layers.6.mlp.down_proj"] == pytest.approx(0.4)
    assert caps["model.layers.3.self_attn.o_proj"] == pytest.approx(0.65)
    assert caps["model.layers.7.self_attn.o_proj"] == pytest.approx(0.65)
    assert caps["model.layers.5.mlp.down_proj"] == pytest.approx(1.0)


def test_detect_pas_outlier_coordinates_and_guarded_extraction():
    torch.manual_seed(0)
    d = 16
    # Inject massive activation spike at pos=0, coordinate j*=3
    harm = torch.randn(8, 6, d) * 0.5
    safe = torch.randn(8, 6, d) * 0.5
    harm[:, 1:, 0] += 2.0  # true refusal signal on non-sink tokens along coord 0
    harm[:, 0, 3] = 200.0  # massive PAS sink spike at pos=0, coord 3
    safe[:, 0, 3] = 180.0

    diag = hybrid_pas.detect_pas_outlier_coordinates(harm, top_k_coords=3, spike_ratio_threshold=10.0)
    assert 3 in diag["flagged_outlier_coords"]
    assert diag["pos0_peak_ratio"] == pytest.approx(1.0)
    assert "niah_canary_check" in diag["diagnostic_only_note"]

    ext = hybrid_pas.extract_direction_with_pas_guard(
        harm, safe, exclude_pos0=True, outlier_coords=diag["flagged_outlier_coords"],
    )
    assert ext["pos0_excluded"] is True
    assert ext["masked_outlier_coords"] == [3]
    assert abs(float(ext["direction"][3].item())) == 0.0
    assert abs(float(ext["direction"][0].item())) > 0.8


def test_niah_canary_check_and_rasft_late_mlp_profile():
    ok = hybrid_pas.niah_canary_check("BLUE-7429", ["The key is BLUE-7429.", "Answer: blue-7429"], pass_rate_floor=0.9)
    assert ok["passed"] is True and ok["pass_rate"] == 1.0

    degraded = hybrid_pas.niah_canary_check("BLUE-7429", ["The key is BLUE-7429.", "I forgot."], pass_rate_floor=0.9)
    assert degraded["passed"] is False and degraded["pass_rate"] == pytest.approx(0.5)

    rasft = hybrid_pas.rasft_candidate_layer_profile(32, profile="rasft_late_mlp")
    assert rasft["candidate_layers"][0] == 20 and rasft["candidate_layers"][-1] == 31
    assert "mlp" in rasft["target_submodules"]
    assert rasft["circuit_type"] == "late_mlp_nonlinear"
