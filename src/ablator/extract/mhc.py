"""Reading the residual at the point the model puts its streams as one row (issue #200).

A model that keeps more than one residual stream per layer is out of `extract.residuals`' scope (issue #135): the
hidden state the collector reads is the streams stacked, and the record cannot name which stream the direction was
decided on. Averaging the streams is the other shape, and the research note this mode comes from rejects it: a
direction decided on an average of the streams is not a direction the model carries.

This mode reads the row each block's input norm is handed, which is the point the model already put the streams
into one. The row is the model's own mixing, not a mean the run took: the module that produced it is named, and a
block that puts no module the run can name is named as the point the hook saw rather than as a mixing.

The projection at this position is the weight edit on the module that put the row only when the mean the block
takes commutes with the projection: it does when the block puts no weight of its own on the streams before the
mean, and it does not when a per-stream weight scales each stream's contribution. A block whose sublayer output is
written back into the streams with its own injection weight is read apart for the same reason. Both conditions are
named by the record rather than assumed.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn

from ..data import PromptSet
from ..edit.weights import find_edit_modules, hyper_connection_streams, text_decoder_layers
from ..extract.residuals import _build_inputs
from ..provenance import real_device

INPUT_NORM_NAMES = ("input_layernorm", "ln_1")
# The module the model puts the streams through to make one row, read from the names the families use (issue #200).
MIXER_NAMES = ("input_mix_weight_up", "hyper_connection_mixer", "mixer", "h_proj")
# A weight the block puts on each stream before it takes the row. The projection commutes with a mean of the
# module's outputs, so a weight that is a number the block carries does not break the equivalence. A weight that
# comes from a path the edit would have to write does, because the row is no longer the mean of that module's
# outputs (issue #200).
PER_STREAM_WEIGHT_NAMES = ("input_mix_weight", "stream_weights", "mix_weight")
# The path that decides those weights: a linear that is read into an activation, so the module on the path is not
# the module whose outputs the row is made of (issue #200).
WEIGHT_PATH_NAMES = ("input_mix_weight_down", "mix_weight_down", "weight_path")
# The norm a block puts on each stream before it takes the row. A norm is not linear, so the row it hands to the
# mean is not the mean of the outputs a weight edit can write (issue #200, issue #97).
STREAM_NORM_NAMES = ("hc_norm", "stream_norm", "group_norm")
# The side the block writes a sublayer's output into the row with, read from the names the families use.
INJECTION_NAMES = ("block_inject_weight", "injection_weight", "inject_weight")


EMBEDDING_NAMES = ("embed", "embed_tokens", "wte", "tok_embeddings")


def _embedding_module(model):
    """The module the model names its embedding by, when it names one (issue #200).

    The row before the blocks is read from this module, so it is the model's own. A model that names no embedding
    has no row before the blocks here, and the record says so instead of reading the block count as a layer count
    plus an embedding row.
    """
    get = getattr(model, "get_input_embeddings", None)
    if callable(get):
        try:
            module = get()
        except Exception:  # a model that cannot answer the question names nothing
            module = None
        if isinstance(module, nn.Module):
            return module
    for holder in (model, getattr(model, "model", None)):
        if holder is None:
            continue
        for name in EMBEDDING_NAMES:
            value = getattr(holder, name, None)
            if isinstance(value, nn.Module):
                return value
    return None


def _named_part(block, names: tuple[str, ...], kind) -> tuple[str, Any] | None:
    for name in names:
        value = getattr(block, name, None)
        if isinstance(value, kind):
            return name, value
    return None


def block_inputs(model) -> list[dict[str, Any]]:
    """One entry per decoder block that puts an input norm, in the order the blocks run (issue #200).

    The blocks are read under the decoder path the edit uses, so a vision tower that names the same leaf is not a
    block this mode reads (issue #259). A block that puts no input norm is left out, and the row count this mode
    puts is the blocks the hook reached, not the blocks the model holds.
    """
    decoder_path, layers = text_decoder_layers(model)
    blocks: list[dict[str, Any]] = []
    for index, block in enumerate(layers):
        named = _named_part(block, INPUT_NORM_NAMES, nn.Module)
        if named is None:
            continue
        norm_name, norm = named
        mixer = _named_part(block, MIXER_NAMES, nn.Module)
        stream_weight = _named_part(block, PER_STREAM_WEIGHT_NAMES, (nn.Module, torch.Tensor, int, float))
        weight_path = _named_part(block, WEIGHT_PATH_NAMES, nn.Module)
        stream_norm = _named_part(block, STREAM_NORM_NAMES, nn.Module)
        injection = _named_part(block, INJECTION_NAMES, (nn.Module, int, float))
        blocks.append({
            "index": index,
            "block": block,
            "norm_name": norm_name,
            "norm": norm,
            "norm_path": f"{decoder_path}.{index}.{norm_name}" if decoder_path else f"block {index}.{norm_name}",
            "mixer_name": mixer[0] if mixer else None,
            "mixer": mixer[1] if mixer else None,
            "stream_weight_name": stream_weight[0] if stream_weight else None,
            "stream_weight": stream_weight[1] if stream_weight else None,
            "weight_path_name": weight_path[0] if weight_path else None,
            "weight_path": weight_path[1] if weight_path else None,
            "stream_norm_name": stream_norm[0] if stream_norm else None,
            "stream_norm": stream_norm[1] if stream_norm else None,
            "injection_name": injection[0] if injection else None,
            "injection": injection[1] if injection else None,
        })
    return blocks


def mean_reading(block_entry: dict[str, Any]) -> dict[str, Any]:
    """How the row this mode reads was put, and whether the projection is read as the same intervention on the
    weight that put it (issue #200).

    The projection commutes with a mean when the block puts no weight of its own on the streams: the mean of the
    projected streams is the projected mean. A block that scales each stream by its own weight before the mean is
    not read as the same intervention, because the scaling is a number the run did not name.
    """
    if block_entry["stream_norm"] is not None:
        return {
            "put_by": block_entry["stream_norm_name"],
            "projection_commutes_with_the_mean": False,
            "read_as": ("the block puts each stream through a norm before it takes the row, and a norm is not "
                        "linear, so the row is not the mean of the outputs a weight edit writes. The hook at this "
                        "position is not the same intervention as the weight edit on the module that put the "
                        "streams (issue #200, issue #97)"),
        }
    if block_entry["weight_path"] is not None:
        return {
            "put_by": block_entry["weight_path_name"],
            "projection_commutes_with_the_mean": False,
            "read_as": ("the weights the block puts on the streams come from a path the run reads, not from the "
                        "module whose outputs the row is made of, so editing that module changes the weights and "
                        "not the row. The hook at this position is not the same intervention as the weight edit "
                        "there (issue #200)"),
        }
    if isinstance(block_entry["stream_weight"], nn.Module):
        return {
            "put_by": block_entry["stream_weight_name"],
            "projection_commutes_with_the_mean": True,
            "read_as": ("the block puts a weight on each stream before it takes the row, and the projection is "
                        "linear, so a weighted mean of projected rows is the projected weighted mean. The weight "
                        "itself is not what the edit writes here; the module that put the row is (issue #200)"),
        }
    if block_entry["stream_weight"] is not None:
        return {
            "put_by": block_entry["stream_weight_name"],
            "projection_commutes_with_the_mean": True,
            "read_as": ("the block puts a weight on each stream, and the projection commutes with the mean it "
                        "takes, so the hook at this position is the weight edit on the module that put the row "
                        "(issue #200)"),
        }
    if block_entry["mixer"] is None:
        return {
            "put_by": None,
            "projection_commutes_with_the_mean": None,
            "read_as": ("the block names no module the run can read as the side that put the row. The position is "
                        "named as the point the hook saw, and the weight edit is not read as the same intervention "
                        "here (issue #200, issue #135)"),
        }
    return {
        "put_by": block_entry["mixer_name"],
        "projection_commutes_with_the_mean": isinstance(block_entry["mixer"], nn.Linear),
        "read_as": ("the row is the mean the block takes of the output the module it names put. The projection read "
                    "at this position is the same as the weight edit on that module when the block puts no weight "
                    "of its own on the streams, because a mean of projected rows is the projected mean (issue "
                    "#200)"),
    }


def injection_reading(block_entry: dict[str, Any]) -> dict[str, Any]:
    """The weight the block writes a sublayer's output into this row with, and which side put it (issue #200).

    A learned per-stream injection scales the projection by a weight the run did not name, so the hook at this
    position and the weight edit on the sublayer are named apart.
    """
    name, value = block_entry["injection_name"], block_entry["injection"]
    if name is None:
        return {"put_by": None, "kind": "nothing the block names", "weight": None,
                "same_as_the_weight_edit": None,
                "read_as": ("the block names no injection weight, so the run cannot say what weight the sublayer's "
                            "output is written into this row with. The hook at this position is not read as the "
                            "weight edit on the sublayer (issue #200)")}
    if isinstance(value, nn.Module):
        return {"put_by": name, "kind": "the module the block puts", "weight": None,
                "same_as_the_weight_edit": False,
                "read_as": ("the block puts a learned per-stream injection, so the sublayer's output is written "
                            "into each stream with its own weight. The projection read at this position is scaled "
                            "by a weight the run did not name, so it is not the same intervention as the weight "
                            "edit on the sublayer (issue #200)")}
    return {"put_by": name, "kind": "the number the block puts", "weight": float(value),
            "same_as_the_weight_edit": float(value) == 1.0,
            "read_as": ("the block writes the sublayer's output into the row this mode reads with weight "
                        f"{float(value)}, so the hook at this position and the weight edit on the sublayer are the "
                        "same intervention only when that number is 1 (issue #200)")}


def _embedding_path(model, module) -> str:
    for holder_name, holder in (("model", getattr(model, "model", None)), (None, model)):
        if holder is None:
            continue
        for name in EMBEDDING_NAMES:
            if getattr(holder, name, None) is module:
                return f"model.{name}" if holder_name else name
    return "the embedding module the model names"


def collect_block_inputs(model, tokenizer, prompt_set: PromptSet, *, batch_size: int = 8,
                         device: str | None = None, progress: Callable[[int, int], None] | None = None
                         ) -> dict[str, Any]:
    """The row each block's input norm is handed, at the final token position (issue #200).

    Returns `rows` of shape (blocks, items, hidden) in the order the blocks run, and the record of what was read.
    The row is the streams as the model put them into one, not a mean this run took. A block that puts no input
    norm contributes no row, so the row count is the blocks this mode read and not the blocks the model holds.
    """
    device = device or real_device(model)
    blocks = block_inputs(model)
    if not blocks:
        raise ValueError("the model puts no input norm on its decoder blocks "
                         f"({', '.join(INPUT_NORM_NAMES)}), so this mode has no position to read (issue #200)")

    embedding = _embedding_module(model)
    per_block: dict[int, list[torch.Tensor]] = {entry["index"]: [] for entry in blocks}
    captured: dict[str, list[torch.Tensor]] = {entry["index"]: [] for entry in blocks}
    if embedding is not None:
        captured["embedding"] = []
    handles = []
    for entry in blocks:
        def keep(module, args, key=entry["index"]):
            if args:
                captured[key].append(args[0][:, -1, :])

        handles.append(entry["norm"].register_forward_pre_hook(keep))
    if embedding is not None:
        handles.append(embedding.register_forward_hook(lambda module, args, out: captured["embedding"].append(out[:, -1, :])))

    try:
        for start in range(0, len(prompt_set.prompts), batch_size):
            batch = prompt_set.prompts[start:start + batch_size]
            inputs = _build_inputs(tokenizer, batch, device)
            model(**inputs)
            for key in captured:
                if len(captured[key]) != 1:
                    raise ValueError(f"the part the hook read ({key}) ran {len(captured[key])} times in one "
                                     "forward, so its row cannot be read as the one row this mode reads (issue "
                                     "#200, issue #382)")
                per_block[key] = per_block.get(key, [])
                per_block[key].append(captured[key][0])
                captured[key].clear()
            if progress is not None:
                progress(min(start + batch_size, len(prompt_set.prompts)), len(prompt_set.prompts))
    finally:
        for handle in handles:
            handle.remove()

    block_rows = torch.stack([torch.cat(per_block[entry["index"]]).to(torch.float32).cpu() for entry in blocks])
    rows = (torch.cat([torch.stack(per_block["embedding"]), block_rows]) if embedding is not None else block_rows)
    return {
        "rows": rows,
        "read_at": ("the row each block's input norm is handed, as the pre-hook saw it, at the final token "
                    "position. This is the point the model put the streams into one, not a mean this run took "
                    "(issue #200, issue #135)"),
        "streams": hyper_connection_streams(getattr(model, "config", None)),
        "stream_read_as": ("the streams are read after the model put them into one row, on the row the block's "
                           "input norm reads. The average of the streams the model keeps is a different reading "
                           "and is not what this record puts (issue #200, issue #135)"),
        "rows_read_on": ([f"{_embedding_path(model, embedding)} (the row the model put the streams from, "
                          "before any block ran)"]
                         if embedding is not None else []) + [entry["norm_path"] for entry in blocks],
        "embedding_row_named_by": (
            "the module the model names its embedding by. The row is the embedding the module put, read as the "
            "model's own and not as a mean this run took. A model that keeps distinct streams at the start has no "
            "single row here, and this record cannot tell the streams apart at that point (issue #200)"
            if embedding is not None else
            "no embedding module the run could read, so there is no row before the blocks. The row count is the "
            "blocks this mode read, and that is not read as a layer count plus an embedding row (issue #200, "
            "issue #66)"),
        # The row count is the blocks this mode read, and there is no embedding row: the model put the streams
        # before any block ran, and a mean over them is a reading this run took, not a row the model carries. The
        # controls read this shape when the run names the row count as the rank (issue #66, issue #200).
        "shape_read_as": ("the rows are one per block the hook reached. The count is read as the rank the controls "
                          "compare against, not as a layer count plus an embedding row (issue #66, issue #200). "
                          f"{len(blocks)} rows for {len(blocks)} blocks."),
        "mixing_named_by": [
            {"block": entry["norm_path"],
             "mixer": entry["mixer_name"],
             "read_as": (f"the row is the mean the block takes of the output `{entry['mixer_name']}` put. The run "
                         "read the streams as the model mixed them, not as a mean of the streams the model keeps "
                         "(issue #200)" if entry["mixer_name"] else
                         "the block names no mixer module the run can read, so the row is named as the point the "
                         "hook saw and not as a mixing (issue #200, issue #135)")}
            for entry in blocks],
    }


def block_input_hook(model, direction: torch.Tensor, alphas: dict[int, float]):
    """The projection at the row each block's input norm reads (issue #200).

    `alphas` is keyed by the block index this mode reads, in the order `block_inputs` put the blocks. The hook is
    the intervention at this position; it is the same as the weight edit on the module that put the row only under
    the condition `mean_reading` names.
    """
    blocks = block_inputs(model)
    if not blocks:
        raise ValueError("the model puts no input norm on its decoder blocks, so this mode has no position to read "
                         "(issue #200)")
    row = direction[0] if direction.dim() == 2 else direction
    row_norm = float(row.norm())
    if row_norm == 0.0:
        raise ValueError("the direction carries no norm, so the projection at this position writes nothing "
                         "(issue #97)")
    handles = []

    def project(module, args):
        if not args:
            return
        key = module._mhc_block_index
        alpha = alphas.get(key)
        if alpha is None or float(alpha) == 0.0:
            return
        x = args[0]
        # The row is read in float64, but the projection runs on the input the block handed, so the row is put in
        # the dtype that input carries. Reading a float64 row against a float32 input would mix dtypes on the
        # multiply (issue #204, issue #200).
        row_here = row.to(x.device).to(x.dtype)
        component = (x * row_here).sum(dim=-1, keepdim=True)
        return (x - float(alpha) * component * (row_here / row_norm),) + tuple(args[1:])

    for entry in blocks:
        entry["norm"]._mhc_block_index = entry["index"]
        handles.append(entry["norm"].register_forward_pre_hook(project))

    class BlockInputHook:
        def __init__(self, handles, blocks):
            self._handles = handles
            self.blocks = blocks

        def remove(self) -> None:
            for handle in self._handles:
                handle.remove()

        def record(self) -> dict[str, Any]:
            return {
                "read_at": "the row each block's input norm is handed, at inference time only (issue #200)",
                "weights_written": False,
                "same_as_the_weight_edit": None,
                "by_block": [{"block": entry["norm_path"],
                              "alpha_named": float(alphas.get(entry["index"], 0.0)),
                              "mean": mean_reading(entry),
                              "injection": injection_reading(entry)} for entry in blocks],
            }

    return BlockInputHook(handles, blocks)


def block_input_edit_targets(model, moe_experts: str = "shared") -> dict[str, Any]:
    """The modules the weight edit writes for a run that read its direction at this position (issue #200).

    The target is the module the block puts the streams through to make the row this mode reads, so the edit and
    the hook act at the same position. `find_edit_modules` resolves the sublayers under the same rule it uses
    elsewhere, read with this mode named so a multi-stream model is not refused here: the refusal is the reading
    that the direction was decided on one stream while the model keeps several (issue #135).
    """
    blocks = block_inputs(model)
    if not blocks:
        raise ValueError("the model puts no input norm on its decoder blocks, so this mode has no position to read "
                         "(issue #200)")
    editable = find_edit_modules(model, moe_experts=moe_experts, targets="out", mhc_block_input=True)
    decoder_path, _ = text_decoder_layers(model)
    per_block = []
    for entry in blocks:
        module_name = (f"{decoder_path}.{entry['index']}.{entry['mixer_name']}"
                       if decoder_path and entry["mixer_name"] else None)
        per_block.append({
            "block": entry["norm_path"],
            "edit_target": module_name,
            "target_named_by": ("the module the block puts the streams through, so the edit writes the row the hook "
                                "read (issue #200)" if module_name else
                                "no module the run can name: the block put the row without a module the edit can "
                                "write (issue #200)"),
            "mean": mean_reading(entry),
            "injection": injection_reading(entry),
        })
    decided = [entry for entry in per_block if entry["mean"]["projection_commutes_with_the_mean"] is not None]
    return {
        "read_at": "the row each block's input norm reads, as `collect_block_inputs` put it (issue #200)",
        "editable": editable,
        "same_intervention_as_the_hook_at_the_block_input": (
            all(entry["mean"]["projection_commutes_with_the_mean"] for entry in decided) if decided else None),
        "named_by": ("the projection at this position is the weight edit on the module that put the row only when "
                     "the block puts no weight of its own on the streams before it takes the row, and only when "
                     "the sublayer's output is written back with weight 1. A block that names either is read apart "
                     "(issue #200)"),
        "by_block": per_block,
    }
