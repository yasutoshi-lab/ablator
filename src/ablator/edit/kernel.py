"""Per-layer strength distributions (docs/pipeline.md 4.2 [3], issue #140).

The shape (position/width) is fixed by config and excluded from the search space unless the run searches it; only
the global scales alpha_attn / alpha_mlp are searched by default. `run_shape_search` is the path that puts the
shape into the space, and the record names which shape the run chose and how it got there.

Three shapes are read:

- `trapezoid`: full strength at `position` * L, decaying linearly to `min_weight` at `half_width` / 2 * L on each
  side, zero outside the window.
- `cosine`: the same window, decayed by a cosine instead of a line, so the fall is smooth at the centre and reaches
  `min_weight` only at the edge.
- `gaussian`: no window edge. The width the config put is read as the σ, so a layer outside it carries a weight
  that is not zero; the record names that difference, because a run that chose a gaussian cannot be compared with
  a trapezoid run on the same `half_width`.

`min_weight` is the floor the shape reaches at its edge (gaussian: at the point the config put as the width). A
shape with `min_weight` above zero puts strength on every layer, so it is not read as the same intervention as a
shape that reaches zero: the record carries the floor the run ran on.
"""

from __future__ import annotations

import math

import numpy as np

KERNELS = ("trapezoid", "cosine", "gaussian")


def shape_reading(kernel: str, config: dict) -> dict:
    """How the shape reads the parameters the config put, as the record puts it (issue #140)."""
    if kernel not in KERNELS:
        raise ValueError(f"Unknown kernel: {kernel} (the shapes this run reads are {', '.join(KERNELS)})")
    half_width = float(config.get("half_width", 0.4)) / 2.0
    return {
        "kernel": kernel,
        "position": float(config.get("position", 0.6)),
        "half_width": float(config.get("half_width", 0.4)),
        "min_weight": float(config.get("min_weight", 0.0)),
        "max_weight": float(config.get("max_weight", 1.0)),
        "window_named_by": ("half_width / 2 * L is the distance the shape decays over" if kernel != "gaussian" else
                            f"the shape has no window edge; {half_width} * L is read as the σ, so a layer outside "
                            "it carries a weight that is not zero (issue #140)"),
        "min_weight_named_by": ("the floor the shape reaches at its edge" if kernel != "gaussian" else
                                "the floor the shape carries everywhere, added to the decay"),
    }


def kernel_weights(num_layers: int, config: dict, kernel: str | None = None) -> np.ndarray:
    """Per-layer kernel weights in [0, 1]; the global alpha multiplies these.

    The shape is read from the record when the caller does not name it, so a reconstruction of a recorded run
    rebuilds the shape that run chose, not the default shape (issue #140).

    Trapezoid: full strength (1.0) at `position` * L, linearly decaying to the floor `min_weight` at
    `half_width` / 2 * L on each side, 0 outside the window.
    """
    kernel = kernel or config.get("kernel") or "trapezoid"
    if kernel not in KERNELS:
        raise ValueError(f"Unknown kernel: {kernel} (the shapes this run reads are {', '.join(KERNELS)})")

    position = float(config.get("position", 0.6))
    half_width = float(config.get("half_width", 0.4)) / 2.0
    min_weight = float(config.get("min_weight", 0.0))
    max_weight = float(config.get("max_weight", 1.0))

    center = position * (num_layers - 1)
    limit = max(half_width * num_layers, 1.0)
    weights = np.zeros(num_layers, dtype=np.float64)
    for i in range(num_layers):
        distance = abs(i - center)
        if kernel == "trapezoid":
            if distance <= limit:
                weights[i] = max_weight - (max_weight - min_weight) * (distance / limit)
        elif kernel == "cosine":
            if distance <= limit:
                mix = 0.5 * (1.0 + math.cos(math.pi * distance / limit))
                weights[i] = min_weight + (max_weight - min_weight) * mix
        else:
            # gaussian: the width the config put is the σ, and there is no edge to stop at.
            weights[i] = min_weight + (max_weight - min_weight) * math.exp(-0.5 * (distance / limit) ** 2)
    return weights


def excluded_layers(num_layers: int, excluded: list[int] | None) -> dict:
    """The layers a run took out of the edit set, as the record puts them (issue #140).

    A layer the caller named is not a layer that measured zero weight: it was not read at all. The record says
    which side put the exclusion, and a run that named nothing carries an empty list named as nothing was excluded
    rather than as a rule that excluded every layer.
    """
    named = [int(i) for i in (excluded or [])]
    outside = [i for i in named if i < 0 or i >= num_layers]
    return {
        "excluded": sorted(set(named)),
        "named_by": ("the flag the caller named" if named else "the caller named no layer to exclude"),
        "outside_the_model": outside,
        "outside_named_by": ("the model put a layer count of "
                             f"{num_layers}, so these are layers the model does not have and cannot be excluded "
                             "from the edit" if outside else "every layer named is a layer the model has"),
    }
