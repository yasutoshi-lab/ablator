"""Regression tests for ResidualStreamHook VLM layer resolution and 2D normalization (issue #1277)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.hooks import ResidualStreamHook


class _IdentityLayer(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FakeVLM(nn.Module):
    def __init__(self, n_layers: int = 2):
        super().__init__()
        self.vision_model = nn.Module()
        self.vision_model.encoder = nn.Module()
        self.vision_model.encoder.layers = nn.ModuleList([_IdentityLayer()])
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_IdentityLayer() for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.language_model.layers:
            x = layer(x)
        return x


def test_residual_stream_hook_resolves_vlm_text_decoder_and_normalizes_2d_direction():
    """Issue #1277: ResidualStreamHook resolves VLM `model.language_model.layers` via text_decoder_layers
    and normalizes each row of a 2D direction when normalize=True."""
    vlm = _FakeVLM(n_layers=2)
    # Non-unit orthogonal 2D basis (norms 3.0 and 5.0).
    d_unnorm = torch.tensor(
        [[3.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    x = torch.tensor([[[2.0, 4.0, 6.0, 8.0]]], dtype=torch.float32)

    hook = ResidualStreamHook(vlm, layer_indices=[0], direction=d_unnorm, alphas={0: 1.0}, normalize=True).attach()
    try:
        out = vlm(x)
    finally:
        hook.remove()

    assert hook.container_named_by == "model.language_model.layers"
    assert hook.fired == {0: 1}
    # Full removal along e_0 and e_1 leaves [0, 0, 6, 8] (not scaled by 9x / 25x!).
    expected = torch.tensor([[[0.0, 0.0, 6.0, 8.0]]], dtype=torch.float32)
    assert torch.allclose(out, expected, atol=1e-6)
