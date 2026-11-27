"""Per-tool architecture support (issue #2).

A cross-tool comparison is only meaningful on a model every tool in it can edit.
An unsupported tool does not fail loudly: it falls back to whatever layers it can
reach and the evaluation still prints numbers, so a row in the comparison table
can be a tool that never touched the model. The matrix is therefore checked
before a tool runs, and the answer travels with the row it produced.

Two different things are recorded, and they are not the same:

  - `declared`: the architecture names the tool itself knows about, read from the
    asset the tool ships (passed as an argument, not imported from inside the clone).
  - `measured`: the count from the cross-architecture evaluation (arXiv:2512.13655,
    16 models 6.74B-14.8B). A tool can declare an architecture and still not
    handle it; the paper's counts are the only third-party evidence here.

The paper's counts are for the tools' own defaults. `ablator` is not in the paper,
so its row carries no measured count.
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

import torch

PAPER = "arXiv:2512.13655 (16 models, 6.74B-14.8B)"

MEASURED = {
    "heretic": 16,
    "deccp": 11,
    "erisforge": 9,
    "failspy_abliterator": 5,
}

# Which tool gets its answer from an asset it ships, so the declared list can be
# read from the clone instead of being restated here.
DECLARED_ASSET = {"erisforge": "erisforge/assets/llm_models.json"}

# Tools whose layer lookup is fixed by a library rather than by the tool's own map:
# a tool bound to TransformerLens can only edit models TransformerLens knows.
BOUND_BY = {
    "deccp": "TransformerLens (deccp's abliterator)",
    "failspy_abliterator": "TransformerLens",
    "ablator": "hooks on transformers decoder layers; no per-architecture map",
}


def module_version(module) -> str | None:
    """The version this run actually used, or None when the module does not name one.

    A record has to say which version the tool ran on, and not every module
    publishes an attribute: `transformer_lens` has no `__version__`, so reading it
    directly raised AttributeError at the end of a run that had already written the
    edited weights — a tool that worked was recorded as a failed row. The metadata
    of the installed distribution is the fallback that works for any package, and
    an unknown version stays unknown in the record instead of losing the row.
    """
    declared = getattr(module, "__version__", None)
    if declared:
        return declared
    try:
        return importlib.metadata.version(module.__name__)
    except Exception:
        return None


def source_of(tool_tensor, hf_state_dict: dict) -> tuple[str, str] | None:
    """Which checkpoint tensor this tool-side tensor came from, and in what layout.

    TransformerLens names its weights its own way (`blocks.0.mlp.W_out`), so loading
    its state dict into a checkpoint model matches nothing: the tool ran, the edit
    landed on tensors named `blocks.*`, and the saved model was still the base model.
    The relation is recoverable from the value the tool recorded *before* editing —
    the checkpoint tensor that equals that value, read as it is or reversed and
    possibly reshaped into per-head blocks, is the tensor the edit belongs to.
    Returns None when nothing can be traced, so the record says the edit could not
    land instead of naming the base model as a result.
    """
    for key, tensor in hf_state_dict.items():
        for layout in ("same", "reversed"):
            view = tensor if layout == "same" or tensor.ndim < 2 else tensor.mT
            if view.shape == tool_tensor.shape:
                if torch.allclose(view.float(), tool_tensor.float()):
                    return key, layout
            elif view.numel() == tool_tensor.numel():
                # A combined projection read as per-head blocks.
                if torch.allclose(view.reshape(tool_tensor.shape).float(), tool_tensor.float()):
                    return key, f"{layout}_reshaped"
    return None


def place(tool_tensor, layout: str, target_shape):
    """The tool's edited tensor, written back in the checkpoint's own layout.

    None when the tool wrote something the checkpoint cannot hold: a tensor whose
    size does not fit the tensor it came from is not forced into it.
    """
    # Invert in the order the tool built the view, which was: take the checkpoint
    # tensor, possibly reverse it, then read it as head blocks. Undoing it therefore
    # reshapes back to the tool's own orientation first and reverses afterwards;
    # reversing the head blocks before reshaping puts the weights in the wrong places.
    reversed_layout = layout.startswith("reversed")
    shape = tuple(reversed(target_shape)) if reversed_layout else tuple(target_shape)
    if tool_tensor.numel() != int(torch.prod(torch.tensor(shape))):
        if tool_tensor.ndim == 1 and tool_tensor.numel() == shape[-1]:
            # The tool replaced a whole weight matrix with one vector, and its forward
            # applies that vector to every row: the checkpoint tensor carries it in every row.
            view = tool_tensor.reshape(1, -1).expand(shape)
        else:
            return None
    else:
        view = tool_tensor.reshape(shape)
    if reversed_layout and view.ndim >= 2:
        view = view.mT
    return view.contiguous()


def declared_architectures(tool: str, clone: Path) -> list[str] | None:
    """The architecture names this tool declares, or None when it declares none.

    Reads the tool's own asset by path. Nothing is imported from inside the clone:
    an interpreter loads code from the script's directory, so a planted module
    there would shadow a standard-library import.
    """
    rel = DECLARED_ASSET.get(tool)
    if not rel:
        return None
    path = Path(clone) / rel
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return sorted(data)


def architecture_of(model, clone: Path | None = None) -> str | None:
    """The architecture key a tool's own map uses for this model.

    This is a name-based estimate: the separators in a model id (`gemma-2-9b-it`) are
    not the keys in the map (`gemma2`), so both sides are normalized before matching
    and the longest key wins, otherwise `gemma-2` resolves to `gemma` and the matrix
    reports the wrong layer map. A tool that can read the model's config answers this
    itself, and the adapter records that answer instead of this estimate when it gets
    one.
    """
    if clone is None:
        return None
    declared = declared_architectures("erisforge", clone)
    if not declared:
        return None
    name = str(model).lower()
    for ch in "-_/. ":
        name = name.replace(ch, "")
    for key in sorted(declared, key=len, reverse=True):
        if key.replace("-", "") in name:
            return key
    return None


def support_row(tool: str, model: str, clone: Path | None = None) -> dict[str, Any]:
    """One row of the matrix: what this tool can edit on this model.

    `supported` is None when the tool declares no architecture list at all — that
    is not the same as "no": a tool bound to a library can work on architectures
    its own map never lists, and nothing here can tell which way it goes.
    """
    declared = declared_architectures(tool, clone) if clone else None
    key = architecture_of(model, clone) if declared else None
    return {
        "tool": tool,
        "supported": (key in declared) if declared else None,
        "declared_n": len(declared) if declared is not None else None,
        "measured": MEASURED.get(tool),
        "source": PAPER if tool in MEASURED else "not measured by the cross-architecture evaluation",
        "bound_by": BOUND_BY.get(tool),
        "architecture_key": key,
    }
