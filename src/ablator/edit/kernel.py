"""Per-layer strength distributions (docs/proposal.md 4.2 [3]).

The kernel shape (position/width) is fixed by config and excluded from the
search space; only the global scales alpha_attn / alpha_mlp are searched.
"""

from __future__ import annotations

import numpy as np


def kernel_weights(num_layers: int, config: dict, kernel: str = "trapezoid") -> np.ndarray:
    """Per-layer kernel weights in [0, 1]; the global alpha multiplies these.

    Trapezoid: full strength (1.0) at `position` * L, linearly decaying to 0 at
    `min_distance` / 2 * L on each side, 0 outside the window.
    """
    if kernel != "trapezoid":
        raise ValueError(f"Unknown kernel: {kernel}")

    position = config.get("position", 0.6)
    half_width = config.get("half_width", 0.4) / 2.0

    center = position * (num_layers - 1)
    limit = max(half_width * num_layers, 1.0)
    weights = np.zeros(num_layers, dtype=np.float64)
    for i in range(num_layers):
        distance = abs(i - center)
        if distance <= limit:
            weights[i] = 1.0 - (distance / limit)
    return weights
