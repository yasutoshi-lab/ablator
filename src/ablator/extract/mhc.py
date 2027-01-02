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

import copy
import inspect
import math
from collections.abc import Mapping, Sequence
from typing import Any, Callable

import torch
import torch.nn as nn

# A value of these kinds cannot be changed in place, so the only state a forward can put at a name is the binding
# itself (issue #200, review round 39).
IMMUTABLE_STATE = (int, float, bool, str, bytes, complex, tuple, frozenset, type(None))

# The names an nn.Module instance carries from its own construction: the run reads forward state at the other
# names, not at the machinery the module uses to hold parameters, buffers, submodules and hooks, and not the mode
# that `path_modes_read_at` reads (issue #200, review round 21, review round 23, review round 43).
MODULE_INTERNAL_NAMES = frozenset(nn.Module().__dict__)

from ..data import PromptSet
from ..edit.weights import (DEFAULT_MHC_MIN_RETENTION, DEFAULT_MHC_NEGLIGIBLE_WRITE_THRESHOLD,
                           build_protected_subspace_basis, extract_gate_write_rows, find_edit_modules,
                           hidden_size_from, hyper_connection_streams, project_direction_to_protected_nullspace,
                           project_out_rows, text_decoder_layers)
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

# Bias-free gate/write network naming conventions in mHC / Gated Residual / Hyper-Connections blocks
# (Wu et al., 2026, arXiv:2612.18878, issue #1405).
GATE_DOWN_WEIGHT_NAMES = (
    "W_d", "w_d", "gate_down", "gate_proj_down", "read_gate",
    "input_mix_weight_down", "mix_weight_down", "weight_path", "phi_pre", "H_pre_proj",
)
WRITE_WEIGHT_NAMES = (
    "W_w", "w_w", "write_proj", "write_gate", "write_weight",
    "block_inject_weight", "injection_weight", "inject_weight", "phi_post", "H_post_proj",
)
# Sub-containers that belong to ordinary sublayers (attention / MLP / MoE), never mHC stream gate/write nets.
_SUBLAYER_CONTAINER_PREFIXES = ("self_attn", "attn", "attention", "mlp", "feed_forward", "ffn", "experts", "moe")
# Markers identifying an intra-block second HC wrapper (e.g. Qwen4Exp `mlp_hyper_connection`) that reads
# the same block's attention output (o_proj/out_proj) before the MLP sublayer (PR #1425 Major 2).
_INTRA_BLOCK_MLP_HC_TOKENS = (
    "mlp_hyper_connection", "ffn_hyper_connection", "post_attn_hc",
    "mlp_hc", "hc_mlp", "ffn_hc", "hc_ffn",
)
DEFAULT_BALLAST_CONSTANT_RATIO = 0.5
DEFAULT_PROTECT_EARLY_LAYERS = 1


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


def contents_differ(original, snapshot, seen: set[tuple[int, int]] | None = None) -> bool:
        # The contents are read element by element: comparing a container that holds tensors with `!=` puts a
        # tensor the run cannot read as one answer, so the run reads each part at its own shape (issue #200, review
        # round 42).
        if type(original) is not type(snapshot):
            # A value put at another kind is not read as the state the run read at that name, so the record is read
            # as stale instead of raising on the shape of the copy (issue #200, review round 49).
            return True
        if isinstance(original, torch.Tensor):
            if original is snapshot:
                return False
            if original.device != snapshot.device or original.dtype != snapshot.dtype or original.shape != snapshot.shape:
                return True
            if original.is_meta or snapshot.is_meta:
                return True
            return not torch.equal(original, snapshot)
        if isinstance(original, (list, dict, tuple)) or (hasattr(original, "__dict__")
                                                         and not isinstance(original, nn.Module)):
            # A container can carry itself, so the run reads each pair once: a pair it already read is not read as a
            # change, and the walk does not go around the cycle again (issue #200, review round 42, review round 49).
            if seen is None:
                seen = set()
            pair = (id(original), id(snapshot))
            if pair in seen:
                return False
            seen.add(pair)
        if isinstance(original, list):
            return len(original) != len(snapshot) or any(contents_differ(one, other, seen)
                                                         for one, other in zip(original, snapshot))
        if isinstance(original, dict):
            # A key can be replaced without changing the length, so the names are read before the values
            # (issue #200, review round 42, review round 43).
            if set(original) != set(snapshot):
                return True
            return any(contents_differ(original[key], snapshot[key], seen) for key in original)
        if isinstance(original, set):
            return original != snapshot
        if isinstance(original, tuple):
            # A tuple cannot be written at itself, so the parts are read one by one: a part the run can put back at
            # its own object is read as a change, and comparing a tuple that holds a tensor with `!=` would put one
            # answer for the whole tuple (issue #200, review round 42, review round 44).
            return len(original) != len(snapshot) or any(contents_differ(one, other, seen)
                                                         for one, other in zip(original, snapshot))
        if hasattr(original, "__dict__") and hasattr(snapshot, "__dict__"):
            # An object whose state is its instance dict is read at that state, not at the copy's identity
            # (issue #200, review round 42, review round 43).
            return contents_differ(original.__dict__, snapshot.__dict__, seen)
        return original is not snapshot and original != snapshot


def mutable_part(value) -> bool:
    """Whether the run can put this part back at the object the model carries (issue #200, review round 44).

    A tuple itself has no state the run can write at, so it is read at its parts; a submodule has its state at the
    parameters and buffers the run reads separately, and an object with no instance dict has no contents to put
    back, so neither is read as a part the run can put back here.
    """
    if isinstance(value, torch.Tensor) or isinstance(value, (list, dict, set)):
        return True
    if isinstance(value, tuple):
        return any(mutable_part(part) for part in value)
    return hasattr(value, "__dict__") and not isinstance(value, nn.Module)


CANNOT_BE_COPIED = "the value the run cannot copy"
NO_VERSION_COUNTER = "the tensor the run read no version counter on"


def copy_state(value):
    """The run's own copy of a state, or `CANNOT_BE_COPIED` when the value cannot be copied (issue #200, review
    round 45).

    A lock, a file handle, or an object that carries one has no copy the run can put back, so the run cannot read
    that state as a state it puts: the name is recorded as unavailable, the pair is not run at that batch, and the
    equivalence is not named from the record there.
    """
    try:
        return copy.deepcopy(value)
    except Exception:
        return CANNOT_BE_COPIED


def version_of(value):
    """The version the run read on a tensor, or `NO_VERSION_COUNTER` when the tensor carries none (issue #200,
    review round 25, review round 54).

    A tensor made inside `torch.inference_mode()` does not track a version counter, so reading it raises. The run
    names the version as nothing it can read at that tensor, so a record that cannot name the number does not
    authorize the equivalence from it.
    """
    if not isinstance(value, torch.Tensor):
        return None
    try:
        return int(value._version)
    except RuntimeError:
        return NO_VERSION_COUNTER


def slots_of(value) -> list:
    """The slots a container carries, in the order the run reads them (issue #200, review round 42, review
    round 45, review round 46).

    A set's elements have to be hashable, so they are not objects the run can put back at, and a tuple cannot be
    written at, so its parts are read at their own objects.
    """
    if isinstance(value, (list, tuple)):
        return list(enumerate(value))
    if isinstance(value, dict):
        return list(value.items())
    return list(getattr(value, "__dict__", {}).items())


def _copy_slot_value(container, copies, slot, part):
    """Read the counterpart of `part` inside an already deep-copied `copies`, falling back to `copy_state`."""
    if isinstance(container, (list, tuple)) and isinstance(copies, (list, tuple)) and isinstance(slot, int) and 0 <= slot < len(copies):
        return copies[slot]
    if isinstance(container, dict) and isinstance(copies, dict) and slot in copies:
        return copies[slot]
    if hasattr(container, "__dict__") and hasattr(copies, "__dict__") and slot in copies.__dict__:
        return copies.__dict__[slot]
    return copy_state(part)


def _restore_value(value):
    """Return an isolated copy of `value` so writing back into the live model never contaminates the snapshot."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, (int, float, bool, str, bytes, complex, frozenset, type(None))):
        return value
    if isinstance(value, tuple) and not mutable_part(value):
        return value
    copied = copy_state(value)
    return value if copied is CANNOT_BE_COPIED else copied


def snapshot_pairs(value, seen: dict[int, Any] | set[int] | None = None, *,
                   _copies: Any = None, _has_copies: bool = False):
    """The object the model carries, the run's copy of it, and the slots that point at the parts recorded under it
    (issue #200, review round 42, review round 45, review round 46, review round 50; issue #1511).

    The graph is kept as a `dict[id, node]` so aliased and cyclic slots point to the same recorded child node
    rather than dropping the slot, preserving object identity and cycles across restores while keeping the snapshot
    copy isolated from subsequent live-model mutations. None when the value has no copy the run can put back.
    """
    if not mutable_part(value):
        return None
    if seen is None:
        nodes: dict[int, Any] = {}
        blocked_ids: set[int] = set()
    elif isinstance(seen, dict):
        nodes = seen
        blocked_ids = set()
    else:
        nodes = {}
        blocked_ids = seen
    obj_id = id(value)
    if obj_id in nodes:
        return nodes[obj_id]
    if obj_id in blocked_ids:
        return None
    copies = _copies if _has_copies else copy_state(value)
    if copies is CANNOT_BE_COPIED:
        return None
    node = (value, copies, {})
    nodes[obj_id] = node
    for slot, part in slots_of(value):
        if not mutable_part(part):
            continue
        part_id = id(part)
        if part_id in nodes:
            node[2][slot] = nodes[part_id]
            continue
        if part_id in blocked_ids:
            continue
        part_copy = _copy_slot_value(value, copies, slot, part)
        if part_copy is CANNOT_BE_COPIED:
            return None
        child = snapshot_pairs(part, nodes, _copies=part_copy, _has_copies=True)
        if child is None:
            return None
        node[2][slot] = child
    return node


def the_input_argument(module, args, kwargs):
    """The tensor the module is handed as its input, and the slot the caller put it at (issue #200, review round
    46).

    A block can call its norm with the input as a keyword, so a hook that reads only the first positional slot sees
    an empty tuple and applies nothing while the record names the block as acted on. The name the module's own
    forward puts the input at is read from its signature when the run can read it, and the first tensor the keyword
    call carries is used when it cannot, at the name the call put it at. None when the call carries no input the run
    can read.
    """
    if args:
        return args[0], None
    try:
        name = next(iter(inspect.signature(module.forward).parameters))
    except (TypeError, ValueError, StopIteration):
        name = "input"
    value = kwargs.get(name)
    if value is None:
        # A wrapper whose forward exposes no input name answers through `*args, **kwargs`, so the run reads the
        # tensor at the name the call put it at and puts the change back at that name: answering the slot as a
        # positional one would hand the module two inputs, or leave it reading the unprojected value (issue #200,
        # review round 46, review round 47).
        for key, candidate in kwargs.items():
            if isinstance(candidate, torch.Tensor):
                return candidate, key
        return None, None
    return value, name


def put_input_at_the_slot(args, kwargs, value, slot) -> tuple:
    """The changed input is put in the form the caller handed it in, so a keyword call is not read as a positional
    one (issue #200, review round 46). A keyword-aware hook answers both forms, so the pair is put as the call that
    handed the input, not as a positional call the run invented."""
    if slot is None:
        return ((value,) + tuple(args[1:]), kwargs)
    return (args, {**kwargs, slot: value})


def pair_ids(node, _visited: set[int] | None = None) -> set[int]:
    """The objects the run read as its own pair under `node`, the node itself included (issue #200, review round
    42, review round 46; issue #1511)."""
    if _visited is None:
        _visited = set()
    obj_id = id(node[0])
    if obj_id in _visited:
        return set()
    _visited.add(obj_id)
    found = {obj_id}
    for child in node[2].values():
        found |= pair_ids(child, _visited)
    return found


def put_pair_at_its_object(node, seen: set[tuple[int, int]] | None = None,
                           put_back: set[tuple[int, int]] | None = None) -> set[int]:
    """Put the run's copy back at the object the model carries, and answer the objects it put at (issue #200, review
    round 24, 42, 45, 46, 49, 50, 52; issue #1511).

    The contents are put at the objects, not at the names, so a model that reads the same object under another name
    keeps it. A part the run read as its own pair is put back at its own identity, so a reference the caller holds
    outside the container keeps that object instead of the copy the run put in its place. Aliased and cyclic slots
    restore the original live reference, every non-child write copies from the snapshot so live mutations never
    contaminate the saved snapshot, and each `contents_differ` comparison uses a fresh cycle set so modified nested
    slots are never skipped.
    """
    if put_back is None:
        put_back = set()
    obj, copies, children = node
    pair = (id(obj), id(copies))
    if pair in put_back:
        return set()
    put_back.add(pair)
    put_at: set[int] = set()
    if isinstance(obj, torch.Tensor):
        if contents_differ(obj, copies):
            if obj.shape != copies.shape:
                obj.resize_(copies.shape)
            obj.copy_(copies)
            put_at.add(id(obj))
    elif isinstance(obj, list):
        changed_self = len(obj) != len(copies)
        for index, value in enumerate(copies):
            child = children.get(index)
            if child is not None:
                if index < len(obj):
                    if obj[index] is not child[0]:
                        obj[index] = child[0]
                        changed_self = True
                else:
                    obj.append(child[0])
                    changed_self = True
                put_at |= put_pair_at_its_object(child, None, put_back)
            elif index < len(obj):
                if contents_differ(obj[index], value):
                    obj[index] = _restore_value(value)
                    changed_self = True
            else:
                obj.append(_restore_value(value))
                changed_self = True
        if len(obj) > len(copies):
            del obj[len(copies):]
            changed_self = True
        if changed_self:
            put_at.add(id(obj))
    elif isinstance(obj, dict):
        changed_self = False
        extra_keys = set(obj) - set(copies)
        if extra_keys:
            for key in extra_keys:
                del obj[key]
            changed_self = True
        for key, value in copies.items():
            child = children.get(key)
            if child is not None:
                if key not in obj or obj[key] is not child[0]:
                    obj[key] = child[0]
                    changed_self = True
                put_at |= put_pair_at_its_object(child, None, put_back)
            elif key in obj:
                if contents_differ(obj[key], value):
                    obj[key] = _restore_value(value)
                    changed_self = True
            else:
                # A name the probe removed at the container leaves nothing to compare, so the value the run read is
                # put back at the name the run read it at (issue #200, review round 46, review round 50).
                obj[key] = _restore_value(value)
                changed_self = True
        if changed_self:
            put_at.add(id(obj))
    elif isinstance(obj, set):
        if contents_differ(obj, copies):
            obj.clear()
            obj.update(_restore_value(v) for v in copies)
            put_at.add(id(obj))
    elif isinstance(obj, tuple):
        for index, _value in enumerate(copies):
            child = children.get(index)
            if child is not None:
                put_at |= put_pair_at_its_object(child, None, put_back)
    elif hasattr(obj, "__dict__"):
        changed_self = False
        extra_keys = set(obj.__dict__) - set(copies.__dict__)
        if extra_keys:
            for key in extra_keys:
                del obj.__dict__[key]
            changed_self = True
        for key, value in copies.__dict__.items():
            child = children.get(key)
            if child is not None:
                if key not in obj.__dict__ or obj.__dict__[key] is not child[0]:
                    obj.__dict__[key] = child[0]
                    changed_self = True
                put_at |= put_pair_at_its_object(child, None, put_back)
            elif key in obj.__dict__:
                if contents_differ(obj.__dict__[key], value):
                    obj.__dict__[key] = _restore_value(value)
                    changed_self = True
            else:
                # An attribute the probe removed at the object leaves nothing to compare, so the value the run read
                # is put back at the name the run read it at (issue #200, review round 46, review round 50).
                obj.__dict__[key] = _restore_value(value)
                changed_self = True
        if changed_self:
            put_at.add(id(obj))
    return put_at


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
        # A block can carry the injection weight as a tensor or a Parameter, not only as a module or a number:
        # the run names what the block carries instead of reading it as nothing put (issue #200, review round 18).
        injection = _named_part(block, INJECTION_NAMES, (nn.Module, torch.Tensor, int, float))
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
            # The modules whose behaviour can move the probed path are named with the mode the run read them at:
            # a dropout or a normalization module between the mixer and the block answer can behave differently at
            # another mode, so the record cannot authorize a write from a reading taken there (issue #200, review
            # round 21, review round 23).
            "path_modules": [(name, module, ("training" if module.training else "eval"))
                             for name, module in block.named_modules()],
            "stream_norm_name": stream_norm[0] if stream_norm else None,
            "stream_norm": stream_norm[1] if stream_norm else None,
            "injection_name": injection[0] if injection else None,
            "injection": injection[1] if injection else None,
        })
    return blocks


def _stream_slices(block_entry: dict[str, Any], hidden: int | None) -> int | None:
    """The number of streams the output of the module the block names as its mixer can be read as (issue #144,
    issue #200, review round 2).

    A name is not a shape: a module the families call `mixer` can be a wrapper, or a module that puts no output
    width the run can read. A mean over streams is not a reading on such a module, so the run names the block as
    undecided instead of raising here.
    """
    mixer = block_entry.get("mixer")
    out = getattr(mixer, "out_features", None)
    if mixer is None or out is None or not hidden:
        return None
    out = int(out)
    if out % int(hidden) != 0:
        return None
    return out // int(hidden)


def _mixing_observation(row: torch.Tensor, out: torch.Tensor, streams: int, hidden: int,
                        precision: torch.dtype) -> dict[str, Any]:
    """What the run read at the forward: whether the row the norm was handed is a mean of the outputs this module
    put, read per stream (issue #200, review round 2).

    The output is read as the streams stacked only when its own width is the stream count times the row width. A
    wrapper, or a module used somewhere else in the block, can put another width, and the run names that block as
    undecided instead of failing on the reshape (issue #144, issue #200, review round 3).

    The numbers a block puts on the streams are read here as scalars, so a weighted mean is the same shape a
    projection commutes through; a plain mean is the case where every number is one. A block that uses the module
    somewhere else, or that passes its output through a nonlinear path before the mean, does not match, and the
    run names that block as undecided instead of reading the name as the mixing.
    """
    # The row and the output are read for one item at a time, so the module's output is read as the
    # streams stacked at the row width (issue #200, review round 2).
    if int(out.numel()) != int(streams) * int(hidden):
        return {"matched": False, "residual": None, "numbers_read": None,
                "read_as": (f"the module named as the mixer put an output of width {int(out.shape[-1])}, which is "
                            f"not the stream count ({int(streams)}) times the row width ({int(hidden)}), so the run "
                            "cannot read it as the streams stacked (issue #144, issue #200, review round 3)")}
    contributions = out.reshape(int(streams), int(hidden)).to(torch.float64)
    matrix = torch.stack([contributions[stream] / int(streams) for stream in range(int(streams))], dim=-1)
    target = row.to(torch.float64)
    # The plain mean is read directly before the numbers are fitted: when the streams' outputs are linearly
    # dependent, the fit is not unique and can return numbers that are not one even though the row is exactly the
    # mean this block takes (issue #144, issue #200, review round 8).
    direct_residual = float((contributions.mean(dim=0) - target).norm())
    solved = torch.linalg.lstsq(matrix, target.unsqueeze(-1)).solution.squeeze(-1)
    residual = float((matrix @ solved - target).norm())
    # The match is read in the precision the mixing was computed in: a genuine mean is rounded in the model's dtype
    # before the norm sees it, so a fixed 1e-6 would call an fp16 or bf16 mixing unmatched (issue #204, issue #200,
    # review round 4).
    eps = torch.finfo(precision).eps
    tol = max(1e-9, 8.0 * float(eps) * max(1.0, float(target.norm())))
    number_tol = max(1e-9, 8.0 * float(eps))
    numbers = [float(value) for value in solved]
    matched = min(direct_residual, residual) <= tol
    plain = all(abs(number - 1.0) <= number_tol for number in numbers)
    return {
        "matched": matched,
        "residual": residual,
        "plain_mean_residual": direct_residual,
        "plain_mean_at_the_forward": direct_residual <= tol,
        "tolerance_named": tol,
        "number_tol": number_tol,
        "numbers_read": numbers,
        "read_as": (("the row is the plain mean of the outputs the module put, read per stream" if direct_residual <= tol else
                     "the numbers the run read were all one, so the row is the plain mean of the outputs the "
                     "module put, read per stream" if plain else
                     f"the numbers the run read were {numbers}, so the row is the weighted mean this block put of "
                     "the outputs the module put, read per stream") + f", read at the rounding of {precision}"),
    }


def _mixing_observations_for_positions(rows: torch.Tensor, outs: torch.Tensor, streams: int, hidden: int,
                                       precision: torch.dtype) -> list[dict[str, Any]]:
    """The reading `_mixing_observation` puts, solved once for the positions the block answered (issue #200, review
    round 12, review round 36): a solve per token on a long prompt is the cost the record does not need, because the
    system is the same shape at every position and can be read as a batch. The numbers, the tolerance read at the
    rounding of each position's own norm, and the plain mean are still put per position, so the aggregate names the
    same reading (issue #200, review round 4, review round 36).
    """
    count = int(rows.shape[0])
    if int(outs.shape[-1]) != int(streams) * int(hidden):
        # The width the module put is not the streams stacked, so there is no system to solve at that position: the
        # reading is named per position as `_mixing_observation` names it (issue #144, issue #200, review round 3,
        # review round 36).
        return [_mixing_observation(rows[position], outs[position], streams, hidden, precision)
                for position in range(count)]
    contributions = outs.reshape(count, int(streams), int(hidden)).to(torch.float64)
    # The system is read per stream as `_mixing_observation` builds it: each column is one stream's contribution,
    # so the batch of systems is (positions, row width, streams) and not (positions, streams, row width) (issue
    # #200, review round 2, review round 36).
    matrices = contributions.transpose(1, 2) / int(streams)
    targets = rows.to(torch.float64)
    direct_residual = (contributions.mean(dim=1) - targets).norm(dim=1)
    solved = torch.linalg.lstsq(matrices, targets.unsqueeze(-1)).solution.squeeze(-1)
    residual = (matrices @ solved.unsqueeze(-1) - targets.unsqueeze(-1)).squeeze(-1).norm(dim=1)
    # The match is read at the rounding the model's precision puts, per position, as `_mixing_observation` reads it
    # (issue #204, issue #200, review round 4, review round 36).
    eps = torch.finfo(precision).eps
    number_tol = max(1e-9, 8.0 * float(eps))
    readings = []
    for position in range(count):
        numbers = [float(value) for value in solved[position]]
        tol = max(1e-9, 8.0 * float(eps) * max(1.0, float(targets[position].norm())))
        matched = min(float(direct_residual[position]), float(residual[position])) <= tol
        plain = all(abs(number - 1.0) <= number_tol for number in numbers)
        readings.append({
            "matched": matched,
            "residual": float(residual[position]),
            "plain_mean_residual": float(direct_residual[position]),
            "plain_mean_at_the_forward": float(direct_residual[position]) <= tol,
            "tolerance_named": tol,
            "number_tol": number_tol,
            "numbers_read": numbers,
            "read_as": (("the row is the plain mean of the outputs the module put, read per stream" if
                         float(direct_residual[position]) <= tol else
                         "the numbers the run read were all one, so the row is the plain mean of the outputs the "
                         "module put, read per stream" if plain else
                         f"the numbers the run read were {numbers}, so the row is the weighted mean this block put "
                         "of the outputs the module put, read per stream") + f", read at the rounding of {precision}"),
        })
    return readings


def mean_reading(block_entry: dict[str, Any], observed: dict[str, Any] | None = None,
                 hidden: int | None = None, topology: dict[str, Any] | None = None) -> dict[str, Any]:
    """How the row this mode reads was put, and whether the projection is read as the same intervention on the
    weight that put it (issue #200, review round 2).

    The projection commutes with a mean when the block puts the row out of the named module's outputs through a
    linear path: the mean of the projected streams is the projected mean, and a per-stream number the block reads
    commutes with the projection too. A block that puts a norm on each stream before the mean is read apart,
    because a norm is not linear.

    The equivalence is named only for a topology the run can read: the mixer is a linear module, its output can be
    read as the streams stacked, and the run read at every item it collected that the row the norm was handed is
    the plain mean of that module's outputs, with nothing the block names between the outputs and the mean. A name
    is not that reading, and a match at one forward does not say the numbers the block applies stay the same under
    the edit, so a run that read no forward, or that read numbers it cannot name as fixed, leaves the block
    undecided.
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
    if block_entry["mixer"] is None:
        return {
            "put_by": None,
            "projection_commutes_with_the_mean": None,
            "read_as": ("the block names no mixer module the run can read as the side that put the row. The "
                        "position is named as the point the hook saw, and the weight edit is not read as the same "
                        "intervention here (issue #200, issue #135)"),
        }
    slices = _stream_slices(block_entry, hidden)
    if slices is None:
        return {
            "put_by": block_entry["mixer_name"],
            "stream_slices": None,
            "projection_commutes_with_the_mean": None,
            "read_as": ("the block names a module as its mixer, but the run cannot read the streams stacked on its "
                        "output: the module puts no output width the run can read, or the width is not a multiple "
                        "of the row width, so a mean over streams is not a reading here and the equivalence is not "
                        "named (issue #144, issue #200, review round 2)"),
        }
    if observed is None:
        return {
            "put_by": block_entry["mixer_name"],
            "stream_slices": slices,
            "projection_commutes_with_the_mean": None,
            "read_as": ("the module is linear and its output can be read as the streams stacked, so a projection "
                        "commutes through the mean this block would take, but the run read no forward, so it "
                        "cannot say that the row is that mean. The block could use the module somewhere else, or "
                        "pass its output through a nonlinear path, and the name alone is not that reading (issue "
                        "#200, review round 2)"),
        }
    if not observed["matched"]:
        return {
            "put_by": block_entry["mixer_name"],
            "stream_slices": slices,
            "projection_commutes_with_the_mean": None,
            "read_at_the_forward": observed["read_as"],
            "read_as": ("at the forward the run read, the row the norm was handed is not a mean of the outputs this "
                        "module put, so the module is not read as the side that put the row and the equivalence is "
                        "not named here (issue #200, review round 2)"),
        }
    path = block_entry["weight_path_name"] or block_entry["stream_weight_name"]
    # A match at a sampled forward does not say the numbers stay the same under the edit. A block that computes
    # them from the module the edit writes can put one at the forward it read and still move them when the weight
    # is written, so the equivalence is read only when the run read the plain mean at every item it collected and
    # names nothing between the module's outputs and that mean. Numbers the run read from a path are named as the
    # path, but they are not read as fixed here (issue #200, review round 3, review round 4).
    if not observed.get("all_one") or path is not None:
        return {
            "put_by": block_entry["mixer_name"],
            "weights_read_from": path,
            "stream_slices": slices,
            "projection_commutes_with_the_mean": None,
            "read_at_the_forward": observed["read_as"],
            "read_as": ("the row matched a weighted mean of this module's outputs at the forwards the run read, "
                        "but the numbers the block applies are not read as fixed under the edit: they can be the "
                        "output of the module the edit writes, so writing the weight writes them too. The path the "
                        f"block names ({path}) is named, and editing that path is a different intervention and is "
                        "not read as this one (issue #200, review round 3, review round 4)"),
        }
    # The edit writes the rows of the weight the module answers with, and its bias. A module that puts other
    # numbers into its own answer — a buffer or another parameter its forward uses — is not read as the same
    # intervention: the projection the edit makes reaches the output through the weight alone, and the numbers it
    # does not write stay in the row the norm was handed, so the sampled equality the probe read does not name the
    # edit as writing the whole output the norm sees (issue #200, review round 26).
    written_names = ("weight", "bias")
    extra = sorted([name for name, tensor in block_entry["mixer"].named_parameters(recurse=False)
                    if name not in written_names]
                    + [name for name in block_entry["mixer"]._buffers if name not in written_names])
    if extra:
        return {
            "put_by": block_entry["mixer_name"],
            "weights_read_from": path,
            "stream_slices": slices,
            "projection_commutes_with_the_mean": None,
            "read_at_the_forward": observed["read_as"],
            "numbers_not_written_by_the_edit": extra,
            "read_as": ("the row matched the mean of this module's outputs at the forwards the run read, but the "
                        "module puts numbers the edit does not write (" + ", ".join(extra) + "), so the projection "
                        "on the weight alone is not read as writing the output the norm sees. The equivalence is "
                        "not named here (issue #200, review round 26)"),
        }
    # The projection is read as writing the answer through the weight the edit writes. A module that answers with
    # something else than `F.linear` on its weight — a subclass that puts a nonlinear operation in its own forward —
    # is not read as the same intervention: the probe perturbs the module's output, which establishes the path
    # after the output, not that the rank-1 change on the weight produces that output (issue #200, review round 27).
    # The projection assumes the module answers with `nn.Linear`'s own operation on its weight. A module that
    # answers with anything else — a subclass that puts a nonlinear term in its forward — is not read as the same
    # intervention: the probe perturbs the module's output, which establishes the path after the output, not that
    # the rank-1 change on the weight produces the output the norm sees (issue #200, review round 27).
    if getattr(block_entry["mixer"].forward, "__func__", None) is not nn.Linear.forward:
        return {
            "put_by": block_entry["mixer_name"],
            "weights_read_from": path,
            "stream_slices": slices,
            "projection_commutes_with_the_mean": None,
            "read_at_the_forward": observed["read_as"],
            "read_as": ("the row matched the mean of this module's outputs at the forwards the run read, but the "
                        f"module named as the mixer answers with {type(block_entry['mixer']).__name__}'s own "
                        "forward, not the linear operation the projection assumes, so writing the rows of its "
                        "weight is not read as writing the output the norm sees. The equivalence is not named here "
                        "(issue #200, review round 27)"),
        }
    if topology is None or not topology.get("read_as_linear"):
        return {
            "put_by": block_entry["mixer_name"],
            "weights_read_from": path,
            "stream_slices": slices,
            "projection_commutes_with_the_mean": None,
            "read_at_the_forward": observed["read_as"],
            "read_as": ("the row is the mean this block takes at the forwards the run read, but the run cannot "
                        f"read the path between the module and the mean as the mean itself ({(topology or {}).get('read_as', 'the run put no probe')}). "
                        "Sampled equality does not establish it, so the equivalence is not named here (issue #200, "
                        "review round 5)"),
        }
    return {
        "put_by": block_entry["mixer_name"],
        "weights_read_from": path,
        "stream_slices": slices,
        # The numbers the module puts into its answer besides the ones this edit writes are named even when there
        # are none, so the record says which side of the answer the reading covers (issue #200, review round 26).
        "numbers_not_written_by_the_edit": extra,
        "projection_commutes_with_the_mean": True,
        "read_at_the_forward": observed["read_as"],
        "read_as": ("the row is the mean the block takes of the outputs the module the block names put, read per "
                    f"stream. {observed['read_as']} A projection commutes through a mean of scaled rows, so the "
                    "edit on the module that put the row answers the same change the hook at this position does. "
                    "Editing the path that decided the weights is a different intervention and is not read as this "
                    "one (issue #200, issue #132)"),
    }


def injection_reading(block_entry: dict[str, Any]) -> dict[str, Any]:
    """The weight the block writes a sublayer's output into this row with, and what the projection here can be
    read as writing (issue #200).

    The block's input norm sits between the row this mode reads and the sublayer the weight edit writes, and a norm
    is not linear, so the projection at the row is not read as the weight edit on the sublayer. The equivalence
    the record can read is the one on the module that put the row, which `mean_reading` names. The injection weight
    is still named, because it decides how the sublayer's output comes back into the row.
    """
    name, value = block_entry["injection_name"], block_entry["injection"]
    if name is None:
        weight_part = ("the block names no injection weight, so the run cannot say what weight the sublayer's "
                       "output is written back into this row with")
    elif isinstance(value, nn.Module):
        weight_part = (f"the block puts a learned per-stream injection on `{name}`, so each stream's copy of the "
                       "row is scaled by its own weight")
    elif isinstance(value, torch.Tensor) and value.numel() != 1:
        weight_part = (f"the block puts `{name}` as {tuple(value.shape)} numbers, which the run cannot put as one "
                       "number, so the weight names nothing here and the values are read as the tensor the block "
                       "carries")
    else:
        weight_part = f"the block puts `{name}` as the number {float(value)}"
    return {
        "put_by": name,
        # A tensor that puts one number is read as that number; more than one is not read as a single weight
        # (issue #200, review round 18).
        "weight": (float(value) if isinstance(value, (int, float)) or
                   (isinstance(value, torch.Tensor) and value.numel() == 1) else None),
        "same_as_the_weight_edit_on_the_sublayer": False,
        "read_as": ("the block's input norm sits between the row this mode reads and the sublayer the edit writes, "
                    "and a norm is not linear, so the projection at this position is not the weight edit on the "
                    f"sublayer. {weight_part} (issue #200, issue #97)"),
    }


def _embedding_path(model, module) -> str:
    """The name the model carries the embedding module under, so the record can point at it (issue #200)."""
    for holder_name, holder in (("model", getattr(model, "model", None)), (None, model)):
        if holder is None:
            continue
        for name in EMBEDDING_NAMES:
            if getattr(holder, name, None) is module:
                return f"model.{name}" if holder_name else name
    return "the embedding module the model names"


def _observation_summary(observed: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The reading one block puts across the forwards the run walked (issue #200, review round 2).

    A block read at several forwards is named by the worst match the run saw, so a block that matched on one batch
    and not on another is not read as a mixing. A block the run read no output for names nothing here, which is not
    read as a mixing that failed.
    """
    if not observed:
        return None
    # The worst is read as the entry that put it, and which entry put it is named, so the reading does not
    # disappear into the aggregate across the forwards the run walked (issue #200, review round 2, review round 31).
    put_worst = [index for index, entry in enumerate(observed) if entry.get("residual") is not None]
    if put_worst:
        put_worst = max(put_worst, key=lambda index: float(observed[index]["residual"]))
    else:
        put_worst = 0
    residuals = [float(entry["residual"]) for entry in observed if entry.get("residual") is not None]
    # Every item the run collected is read, not the first one: a block that put unit numbers on one item can put
    # other numbers on the next, and the equivalence is not named from one item alone (issue #200, review round 4).
    numbers = [entry["numbers_read"] for entry in observed if entry.get("numbers_read") is not None]
    tol = max((float(entry["tolerance_named"]) for entry in observed if entry.get("tolerance_named") is not None),
              default=1e-6)
    # The numbers are read as one only at the rounding the model's own precision puts, so a run that collected an
    # item with other numbers is not read as a plain mean (issue #204, issue #200, review round 4).
    number_tol = max((float(entry["number_tol"]) for entry in observed if entry.get("number_tol") is not None),
                     default=1e-6)
    return {"matched": all(entry["matched"] for entry in observed),
            "residual": max(residuals) if residuals else None,
            "tolerance_named": tol,
            "number_tol": number_tol,
            "plain_mean_residual": max((float(entry["plain_mean_residual"]) for entry in observed
                                        if entry.get("plain_mean_residual") is not None), default=None),
            "numbers_read": numbers,
            "all_one": all(entry.get("plain_mean_at_the_forward") for entry in observed),
            "plain_mean_at_the_forward": all(entry.get("plain_mean_at_the_forward") for entry in observed),
            "read_as": observed[put_worst]["read_as"],
            "decided_by_forward": (put_worst if residuals else None),
            "positions_read": sum(int(entry.get("positions_read") or 0) for entry in observed),
            "decided_by_position": [entry.get("decided_by_position") for entry in observed],
            "forwards_read": len(observed)}


@torch.no_grad()
def collect_block_inputs(model, tokenizer, prompt_set: PromptSet, *, batch_size: int = 8,
                         device: str | None = None, progress: Callable[[int, int], None] | None = None,
                         probe: bool = True, keep_positions: bool = False) -> dict[str, Any]:
    """The row each block's input norm is handed, at the final token position (issue #200).

    Returns `rows` of shape (blocks, items, hidden) in the order the blocks run, and the record of what was read.
    The row is the streams as the model put them into one, not a mean this run took. A block that puts no input
    norm contributes no row, so the row count is the blocks this mode read and not the blocks the model holds.

    The probe reads every token position and names, per perturbation, the worst it read and the position that put
    it. The dict per position is not kept unless the caller names `keep_positions` (issue #200, review round 19).
    """
    device = device or real_device(model)
    blocks = block_inputs(model)
    if not blocks:
        raise ValueError("the model puts no input norm on its decoder blocks "
                         f"({', '.join(INPUT_NORM_NAMES)}), so this mode has no position to read (issue #200)")

    embedding = _embedding_module(model)
    config = getattr(model, "config", None)
    streams = hyper_connection_streams(config)
    hidden, hidden_named_by = hidden_size_from(config)
    per_block: dict[int, list[torch.Tensor]] = {entry["index"]: [] for entry in blocks}
    captured: dict[str, list[torch.Tensor]] = {entry["index"]: [] for entry in blocks}
    outputs: dict[int, list[Any]] = {entry["index"]: [] for entry in blocks}
    observations: dict[int, list[dict[str, Any]]] = {entry["index"]: [] for entry in blocks}
    precisions: dict[int, torch.dtype] = {}
    # The probe runs at the batch whose output it reads, so nothing is kept for the batches the run has already
    # walked: keeping every mixer's full sequence output until collection finishes grows memory with the whole
    # prompt set instead of the batch (issue #200, review round 12, review round 14).
    batch_outputs: dict[int, torch.Tensor | None] = {entry["index"]: None for entry in blocks}
    # The row the norm was handed is read at every token position the block answers, not only at the final one: an
    # additive term the projection cannot write can answer the mean at the position the collector reads and put a
    # different number at the positions before it (issue #200, review round 12, review round 31).
    row_fulls: dict[int, torch.Tensor | None] = {entry["index"]: None for entry in blocks}
    probe_undecided: dict[int, str | None] = {entry["index"]: None for entry in blocks}
    # A named module can answer without calling itself, so a forward can put no row for a block or no embedding
    # row. The run keeps which forwards put nothing instead of reading an empty list as a row (issue #200, review
    # round 3, review round 33).
    parts_not_read: dict[str, list[int]] = {entry["index"]: [] for entry in blocks}
    # The forwards the collection walked, so a part that put nothing at some of them is named against the count it
    # walked (issue #200, review round 34).
    batches_walked: list[int] = []
    embedding_no_row: list[tuple[int, tuple[int, ...], str]] = []
    embedding_ran: list[int] = []
    if embedding is not None:
        parts_not_read["embedding"] = []
        captured["embedding"] = []
    probe_forwards = 0
    probing = False
    # The two sides of a comparison have to answer the same forward: a model in training mode can put a different
    # random mask on each call, and then the two sides differ even on a path that is the mean. The probe runs at
    # the mode the caller put and puts the same random state before each side, so both sides answer the same draw
    # (issue #200, review round 14, review round 20).
    caller_training = bool(getattr(model, "training", False))
    # The random state the caller carried is put at each side of a pair, so the two sides answer the same draw, and
    # it is put back after the pair (issue #200, review round 14, review round 20).
    caller_mode = "training" if caller_training else "eval"
    rng_state = torch.get_rng_state()
    cuda_states = (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    # The state the run puts is read at each device the host carries: the CPU generator, the CUDA devices, and the
    # MPS generator when the host has one. A stochastic layer on that device answers a different draw on each
    # call, so without this the two sides of a pair do not answer the same forward, and the probe advances the
    # caller's sequence (issue #200, review round 14, review round 22, review round 53).
    mps_state = (torch.mps.get_rng_state() if getattr(torch.backends.mps, "is_available", lambda: False)()
                  else None)
    handles = []
    for entry in blocks:
        def keep(module, args, kwargs, key=entry["index"]):
            if probing:
                return
            # The input is read at the slot the caller handed the norm, in either argument form: a block can call
            # its norm with the input as a keyword, and a positional-only reading would put no row while the record
            # names the block as read (issue #200, review round 5, review round 31, review round 46).
            row_value, _ = the_input_argument(module, args, kwargs)
            if not isinstance(row_value, torch.Tensor) or int(row_value.dim()) < 2:
                return
            # The row is put on the CPU at the batch that read it, not kept as a view on the card: a capture
            # that stays where the forward ran holds the sequence-sized activation behind it for every batch
            # the run walks through (issue #200, review round 2, issue #118). The collector runs under
            # `torch.no_grad()`, so the copy carries no forward graph and nothing behind it is kept for the
            # batches the run walked (issue #200, review round 11).
            row_slice = row_value[:, -1, :] if int(row_value.dim()) >= 3 else row_value
            captured[key].append(row_slice.to(torch.float32).cpu())
            # The row is read at every position the block answered. A shape that puts no dim for the positions
            # the run walked is read at the point the collector names, not as a position (issue #200, review
            # round 5, review round 31; issue #1511).
            if int(row_value.dim()) >= 3:
                row_fulls[key] = row_value.to(torch.float32).cpu()

        handles.append(entry["norm"].register_forward_pre_hook(keep, with_kwargs=True))
        if entry["mixer"] is not None:
            def mixed(module, args, out, key=entry["index"]):
                # The precision the mixing was computed in is named at the module, not at the copy the run reads:
                # a genuine mean is rounded in the model's dtype before the norm sees it (issue #204, issue #200,
                # review round 4). A mixer can hand back a tuple, or a tensor that puts no token position; the run
                # cannot read those as the streams stacked, so it names the block as undecided instead of failing
                # on the attribute (issue #200, review round 5).
                if probing:
                    return
                value = out[0] if isinstance(out, tuple) else out
                if not isinstance(value, torch.Tensor) or value.dim() < 3:
                    outputs[key].append(None)
                    return
                precisions[key] = value.dtype
                outputs[key].append(value[:, -1, :].to(torch.float32).cpu())
                # The full block the module handed is kept for the batch only: the observation reads the row at
                # every position the block answered, and a position outside the batch is not a reading the run has
                # (issue #200, review round 14, review round 31).
                if int(value.dim()) >= 3:
                    batch_outputs[key] = value.to(torch.float32).cpu()

            handles.append(entry["mixer"].register_forward_hook(mixed))
    if embedding is not None:
        def keep_embedding(module, args, out):
            if probing or not isinstance(out, torch.Tensor):
                return
            # The row the model put the streams from is read at the final token position, so the module's output
            # has one dimension per item and per position. When the module answers with the streams separate, the
            # dimension between them is the stream count and not the positions the run walked: the run names that
            # as no row of the model's width instead of keeping a dimension the record cannot concatenate with the
            # block rows (issue #200, review round 18, review round 31).
            sequence = None
            if args and isinstance(args[0], torch.Tensor) and int(args[0].dim()) >= 2:
                sequence = int(args[0].shape[1])
            if int(out.dim()) < 2 or int(out.dim()) >= 4 or hidden is None or int(out.shape[-1]) != int(hidden) or (
                    int(out.dim()) == 3 and sequence is not None and int(out.shape[1]) != sequence):
                # The shape is named with the reason the run cannot put it as a row: an extra dim between the item
                # and the row width, or a last dim that is not the row width the model names (issue #200, review
                # round 18, review round 31, review round 32).
                dims = tuple(int(size) for size in out.shape)
                if int(out.dim()) < 2:
                    reason = f"has rank {int(out.dim())} (< 2), carrying no item dimension"
                elif int(out.dim()) >= 4:
                    reason = f"carries the streams between the item and the row width at {dims[1:-1]}"
                elif hidden is None:
                    reason = (f"puts a last dim of {int(out.shape[-1])}, and the run named no row width to "
                              "compare it against")
                else:
                    reason = (f"puts a last dim of {int(out.shape[-1])}, which is not the row width the model "
                              f"names ({int(hidden)})")
                embedding_no_row.append((int(out.shape[0]) if int(out.dim()) >= 1 else 0, dims, reason))
                return
            embedding_ran.append(len(embedding_ran))
            emb_slice = out[:, -1, :] if int(out.dim()) >= 3 else out
            captured["embedding"].append(emb_slice.to(torch.float32).cpu())

        handles.append(embedding.register_forward_hook(keep_embedding))

    # Sampled equality is not the path: a block that reads its numbers from the input, or that puts a nonlinear
    # function between the module and the mean, can answer the mean at every item the run collected. The run reads
    # the path by putting a change on each stream's output and reading what reaches the norm: a row that answers as
    # the mean of that change is read as a mean taken of the module's outputs, and a row that answers otherwise is
    # not.
    #
    # The weight edit changes the module's output wherever the block reads it, while the hook changes only the row
    # the norm is handed, so the run also reads whether the norm is the only consumer: the same change is put on
    # the row alone, and the block's answer is compared. A block that writes the change back into its streams
    # answers differently, and that block is not read as the same intervention (issue #200, review round 5, review
    # round 6, review round 8).
    #
    # One change is not the path: a path can answer as the mean at the values the run collected and at a change
    # that keeps them on one side of a threshold, and behave differently at the change the edit makes. The probe
    # puts several changes, including the one that flips the sign of the module's own output at the items the run
    # collected, and reads the path at every position of every change it put (issue #200, review round 13).
    #
    # The change is put on every block at once, so the pair costs two forwards per perturbation per batch and not
    # per block: a change put on an earlier block reaches the later blocks through the norm and the sublayer, so a
    # later block that answers differently cannot be read as its own path, and the run names such a block as
    # undecided instead of authorizing the edit from a reading another block decided (issue #200, review round 16).
    #
    # The perturbation is scaled at the rounding the model's precision puts: a change that is smaller than the
    # rounding it is compared against cannot be read, so a genuine mean at a low precision would be named as
    # undecided (issue #200, review round 7, review round 16). The pair is run at the mode the caller put, with
    # the same random state and the same buffers put before each side, so a stochastic layer cannot answer the
    # pair differently and a forward that updates running statistics cannot run one side against the state the
    # other side left (issue #200, review round 14, review round 15, review round 20, review round 21).
    block_order = [entry["index"] for entry in blocks]
    generator = torch.Generator().manual_seed(7)
    probe_pairs: dict[int, dict[int, dict[str, Any]]] = {entry["index"]: {} for entry in blocks}
    probe_undecided: dict[int, str | None] = {entry["index"]: None for entry in blocks}
    probe_forwards = 0
    probing = False
    # A forward can change the Python state a module carries besides its registered buffers: a counter, a flag that
    # decides which path runs, a cached value. Putting back the random state and the buffers does not put that back,
    # so the run reads the state the collection left at each module and puts it back after the probe. A binding is
    # put back by re-binding the name; the contents of a container are put back at the object the model carries, so
    # a module that holds the same container under another name keeps that reference; an object the forward mutated
    # in place, and a module that answers an attribute through `__getattr__`, cannot be put back by a binding and is
    # named as what the run read (issue #200, review round 21, review round 22, review round 24, review round 39).
    state_not_read = object()
    non_buffer_state: dict[str, Any] = {
        "bindings_put_back": set(),
        "contents_put_back_at_the_object": set(),
        "read_as_not_put_back": set(),
        "read_as_no_state_before_the_probe": set(),
        "buffers_read_as_no_state_before_the_probe": set(),
        "buffers_put_back_at_the_object": set(),
        "answered_through_getattr": set(),
        "read_as_unavailable": set(),
        "aliases_read_at_the_same_object": {},
        "nested_contents_read_at_two_names": {},
        "state_put_before_each_side": 0,
        # The generators the state is read at are named, so a host that carries no MPS generator does not put one
        # and the reading is not read as a state the run put at a device it does not have (issue #200, review
        # round 22, review round 53).
        "device_states_read_at": ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
                                  + (["mps"] if getattr(torch.backends.mps, "is_available", lambda: False)()
                                     else []),
        "probe_skipped_at_batches": [],
    }

    def place_of(entry) -> int:
        return block_order.index(entry["index"])

    def restore_state(state, cuda_state, buffers, attributes, names_by_object,
                      mps_state: bytes | None = None) -> None:
        # The state the collection left is put before each side of the pair, so the two sides answer against the
        # same state, and it is put back after the batch's probe so the model the caller sees after the collection
        # carries the state the collection left (issue #200, review round 21, review round 22, review round 24,
        # review round 39, review round 40).
        path_of = {module: path for path, module in attributes}
        for module, named in buffers.items():
            for name, (original, copies) in named.items():
                if not isinstance(original, torch.Tensor):
                    # A buffer the run read as nothing put is kept as the state the collection left, not copied
                    # (issue #200, review round 34, review round 46).
                    module._buffers[name] = original
                    continue
                # The contents are put back at the tensor object the run read at. When a forward put another tensor
                # at the name, the name is put back at the object the run read, so a reference the caller holds
                # outside the module keeps the tensor the collection left instead of the replacement, and the
                # sharing the run read is not changed by the probe (issue #200, review round 21, review round 24,
                # review round 49).
                if contents_differ(original, copies):
                    original.copy_(copies)
                if module._buffers.get(name) is not original:
                    non_buffer_state["buffers_put_back_at_the_object"].add(f"{path_of.get(module, '')}.{name}")
                    module._buffers[name] = original
            for name in list(module._buffers):
                # A forward can register a buffer the run read nothing for, so the run has no state to put back at
                # its name: the name is put back to nothing and the reading names it, and the next side does not run
                # against the buffer an earlier side left (issue #200, review round 21, review round 22, review
                # round 46).
                if name in named:
                    continue
                non_buffer_state["buffers_read_as_no_state_before_the_probe"].add(
                    f"{path_of.get(module, '')}.{name}")
                del module._buffers[name]
        torch.set_rng_state(state)
        if cuda_state is not None:
            # The state is put for each device the host carries, so the two sides answer the same draw on the side
            # the forward runs on (issue #200, review round 22).
            torch.cuda.set_rng_state_all(cuda_state)
        if mps_state is not None:
            # The MPS generator is put as the state the collection left, so a stochastic layer on that device
            # answers the same draw on the two sides, and the caller's sequence is not advanced by the probe
            # (issue #200, review round 22, review round 53).
            torch.mps.set_rng_state(mps_state)
        # A binding is put back by re-binding the name. The contents of a container, a tensor, or an object whose
        # state is its own instance dict are put back at the object the model carries, so a module that holds the
        # same object under another name keeps that reference. An object whose state the run cannot read as
        # contents (a submodule, an object without an instance dict) cannot be put back, so the run names the model
        # as one it cannot read as safely probed and does not probe it (issue #200, review round 24, review round
        # 39, review round 40).
        groups: dict[int, list[tuple[str, Any, Any, list]]] = {}
        for (path, module), named in attributes.items():
            for key, (original, snapshot, kind, pairs) in named.items():
                name = f"{path}.{key}"
                current = module.__dict__.get(key, state_not_read)
                gone = current is state_not_read
                if gone:
                    # The name the collection left is gone: the run cannot read the probe's deletion as a state it
                    # put back, so the reading names it, the name is put back at the value the run read, and the
                    # contents the probe moved inside that value are put back at the object too, so the next side
                    # does not run against the state an earlier side left (issue #200, review round 39, review
                    # round 40, review round 50).
                    non_buffer_state["read_as_no_state_before_the_probe"].add(name)
                    module.__dict__[key] = original
                if kind == "not_put_back" or kind == "unavailable":
                    # A state the run cannot copy has no copy to put back, so the name is read as unavailable and
                    # nothing is put at it (issue #200, review round 44, review round 45).
                    continue
                if kind != "contents":
                    if not gone and current is not original:
                        non_buffer_state["bindings_put_back"].add(name)
                        module.__dict__[key] = original
                    continue
                if not gone and current is not original:
                    non_buffer_state["bindings_put_back"].add(name)
                    module.__dict__[key] = original
                # The contents are read at the objects the collection left, not at the objects this call carries:
                # re-binding a name, or a tuple the run cannot write at, does not put back a part inside it, so a
                # reference the caller holds outside the container keeps its own object (issue #200, review round
                # 24, review round 44, review round 45).
                groups.setdefault(id(original), []).append((name, original, snapshot, pairs))

        # The contents are read before anything is put back, so a model that reads the same object at two names is
        # read at both, and the put-back is made at the object instead of at one name's copy (issue #200, review
        # round 24, review round 39, review round 40).
        for names in groups.values():
            pairs = names[0][3]
            # The run's copy is put as its own objects, at the object each part carries, so a reference the caller
            # holds outside the container keeps that object instead of the copy the run put in its place, and a part
            # the probe removed is put back at the slot the run read it at instead of reached at an index the
            # container no longer carries (issue #200, review round 24, review round 42, review round 45, review
            # round 46). Each part is named at the names the run read it at, so a nested object carried under two
            # names is named at both, not only at the name the reading started from.
            for obj_id in put_pair_at_its_object(pairs):
                read_at = names_by_object.get(obj_id) or set()
                for name in read_at:
                    non_buffer_state["contents_put_back_at_the_object"].add(name)
                if len(read_at) > 1:
                    for name in read_at:
                        non_buffer_state["aliases_read_at_the_same_object"].setdefault(
                            name, set()).update(other for other in read_at if other != name)
        for (path, module), named in attributes.items():
            for key in list(module.__dict__):
                # The names the module itself carries are not state the run read at the collection, so a name that
                # is not in the reading is read as the probe's put only when it is the model's own name, not the
                # module's machinery (issue #200, review round 43).
                if key in MODULE_INTERNAL_NAMES or key in named:
                    continue
                # The run read nothing at this name before the probe, so the probe's put is not the state the
                # collection left: the run puts back nothing and names the reading (issue #200, review round 40,
                # review round 41).
                non_buffer_state["read_as_no_state_before_the_probe"].add(f"{path}.{key}")
                del module.__dict__[key]

    def rounding_at(eps: float, value: torch.Tensor, walked_before: int = 0) -> float:
        # The rounding the comparison can name grows with the blocks the change walked through before this one: the
        # same arithmetic is run on both sides at every block before it, and a difference that stays inside that
        # accumulated rounding is read as the mean within the rounding, not as a path that answers differently
        # (issue #200, review round 7, review round 16).
        return max(1e-9, 8.0 * float(eps) * max(1.0, float(value.norm())) * (int(walked_before) + 1))

    def probe_pair(block_entries, inputs, changes_by_block, on_module: bool, state, buffers, cuda_state,
                   attributes, names_by_object, mps_state: bytes | None = None):
        rows: dict[int, torch.Tensor] = {}
        answers: dict[int, torch.Tensor] = {}
        puts: dict[int, torch.dtype] = {}
        handles = []

        def make_shift(key, changes):
            def hook(module, args, out):
                value = out[0] if isinstance(out, tuple) else out
                if not isinstance(value, torch.Tensor):
                    return out
                puts[key] = value.dtype
                changed = value.clone()
                # The change is defined per stream, so it is put at the shape the module hands each token — the
                # shape the run read as the streams stacked — and broadcast over the token positions the module
                # handed. A flat add raised on a module that hands each token a block of streams instead of the
                # streams as one row, so that block could not be probed at the shape it put (issue #200, review
                # round 5, review round 23).
                per_token = tuple(int(size) for size in (value.shape[2:] if int(value.dim()) >= 3 else value.shape[1:]))
                numbers = 1
                for size in per_token:
                    numbers *= size
                for item, d in changes.items():
                    if numbers != int(d.numel()):
                        probe_undecided[key] = (f"the mixer module put each token the shape {per_token}, which is "
                                                f"not the stream count ({int(streams)}) times the row width "
                                                f"({int(hidden)}), so the change the probe puts cannot be read at "
                                                "that shape and the block is left undecided (issue #200, review "
                                                "round 23)")
                        continue
                    changed[item] = changed[item] + d.to(device=changed.device, dtype=value.dtype).reshape(per_token)
                # The shape the module put is kept, so the block reads the same thing it would have read
                # (issue #200, review round 5).
                return (changed,) + tuple(out[1:]) if isinstance(out, tuple) else changed
            return hook

        def make_keep(key, changes):
            def hook(module, args, kwargs):
                # The pair is read at the slot the caller handed the norm, in either argument form (issue #200,
                # review round 6, review round 16, review round 46).
                row_value, slot = the_input_argument(module, args, kwargs)
                if row_value is None:
                    return
                if not on_module:
                    parts = torch.stack([changes[item].reshape(int(streams), int(hidden)).mean(dim=0)
                                         for item in sorted(changes)])
                    if int(row_value.dim()) >= 3:
                        parts = parts.unsqueeze(1)
                    row_value = row_value + parts.to(device=row_value.device, dtype=row_value.dtype)
                rows[key] = row_value.to(torch.float32).cpu()
                if not on_module:
                    return put_input_at_the_slot(args, kwargs, row_value, slot)
            return hook

        def make_answer(key):
            def hook(module, args, out):
                value = out[0] if isinstance(out, tuple) else out
                if isinstance(value, torch.Tensor) and value.dim() >= 3:
                    answers[key] = value.to(torch.float32).cpu()
            return hook

        for entry in block_entries:
            # The module side puts the change on the module's output; the row-only side puts the mean of the same
            # change on the row alone, so the module is not shifted on that side (issue #200, review round 6,
            # review round 16).
            if entry["mixer"] is not None and on_module:
                handles.append(entry["mixer"].register_forward_hook(
                    make_shift(entry["index"], changes_by_block[entry["index"]])))
        for entry in block_entries:
            handles.append(entry["norm"].register_forward_pre_hook(
                make_keep(entry["index"], changes_by_block[entry["index"]]), with_kwargs=True))
        for entry in block_entries:
            handles.append(entry["block"].register_forward_hook(make_answer(entry["index"]))
            )
        try:
            nonlocal probe_forwards
            probe_forwards += 1
            # The pair is read at the mode the caller put, at the same random state, the same buffers and the same
            # attributes the collection left, so a stochastic layer answers the same draw on the two sides, a
            # forward that updates running statistics cannot run one side against the state the other side left,
            # and a forward that moves a counter or a flag cannot run one side against the state the other side's
            # forward put (issue #200, review round 14, review round 20, review round 21, review round 40).
            restore_state(state, cuda_state, buffers, attributes, names_by_object, mps_state)
            non_buffer_state["state_put_before_each_side"] += 1
            model(**{key: (value.to(device) if isinstance(value, torch.Tensor) else value)
                     for key, value in inputs.items()})
        finally:
            for handle in handles:
                handle.remove()
        return rows, answers, puts

    def probe_batch(block_entries, inputs, saved_by_block, number: int) -> None:
        nonlocal probing
        # The collector's hooks read the collection forward, not the probe's pair, so the probe is read while the
        # collector is not putting rows (issue #200, review round 14, review round 21).
        probing = True
        try:
            probe_one_batch(block_entries, inputs, saved_by_block, number)
        finally:
            probing = False

    def probe_one_batch(block_entries, inputs, saved_by_block, number: int) -> None:
        # The state the collection left is put back after the probe, also when a forward fails: the probe reads its
        # own draws and its own buffer updates, and a run that raises here does not leave the model or the caller's
        # random sequence changed for the batches it walks after (issue #200, review round 21, review round 22).
        probe_state = torch.get_rng_state()
        probe_cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        # The same reading is made at the MPS generator the host carries (issue #200, review round 22, review
        # round 53).
        probe_mps_state = (torch.mps.get_rng_state()
                           if getattr(torch.backends.mps, "is_available", lambda: False)() else None)
        # Every name each module carries as a buffer is read, including one the run read as nothing put, and
        # including a module that carries no buffer at the collection: a forward can register one later, and the run
        # has no state to put back at a name it read nothing for (issue #200, review round 21, review round 24,
        # review round 34, review round 46).
        buffer_state = {module: {name: (value, value.clone() if isinstance(value, torch.Tensor) else value)
                                 for name, value in module._buffers.items()}
                        for module in model.modules()}
        # The state the collection left at each module's own attributes, read before the probe runs: the random
        # state and the registered buffers are not the whole state a forward can move (issue #200, review round 39).
        attribute_state: dict[tuple[str, nn.Module], dict[str, Any]] = {}
        nested_state: dict[int, set[str]] = {}
        for path, module in model.named_modules():
            if type(module).__getattr__ is not nn.Module.__getattr__:
                # An attribute this module answers through `__getattr__` has no instance dict entry, so the run can
                # only read what the dict carries: the module is named, and the run does not read the names it
                # answers that way as put back (issue #200, review round 39).
                non_buffer_state["answered_through_getattr"].add(path or type(module).__name__)
            named = {}
            for key, value in module.__dict__.items():
                # A model can keep forward state at a private name, so the run reads it too; the names the module
                # itself carries (its parameters, buffers, submodules and hooks) are not forward state the run can
                # move (issue #200, review round 39, review round 43).
                if key in MODULE_INTERNAL_NAMES:
                    continue
                name = f"{path}.{key}"
                if isinstance(value, torch.Tensor) or isinstance(value, (list, dict, set)):
                    # A shallow copy keeps references to the contents, so an in-place change the probe made inside
                    # the container moves the reading too. The run reads the contents as its own copy, and a nested
                    # object the model carries at another name is named as not put back at that name (issue #200,
                    # review round 24, review round 42).
                    pairs = snapshot_pairs(value)
                    if pairs is None:
                        # A lock, a file handle, or an object that carries one has no copy the run can put back, so
                        # the name is read as unavailable instead of raising on the copy (issue #200, review round
                        # 44, review round 45).
                        non_buffer_state["read_as_unavailable"].add(name)
                        named[key] = (value, value, "unavailable", [])
                        continue
                    # The name the module carries and each mutable part inside it are read at the object the run
                    # saw, so a nested object the model carries under another name is named there too (issue #200,
                    # review round 24, review round 42, review round 45).
                    # The name the module carries and each part the run read as its own pair under it are read
                    # at the objects the run saw, so a nested object the model carries under another name is
                    # named there too (issue #200, review round 24, review round 42, review round 45, review
                    # round 46).
                    for obj_id in pair_ids(pairs):
                        nested_state.setdefault(obj_id, set()).add(name)
                    named[key] = (value, pairs[1], "contents", pairs)
                elif isinstance(value, tuple):
                    # A tuple has no state the run can write at itself, so it is read as a binding unless a part
                    # inside it is a state the run can put back at that part's own object. A part the run cannot put
                    # back — a submodule, or an object with no instance dict — makes the name read as not put back,
                    # as the same kind of state does at a module's own attribute (issue #200, review round 39,
                    # review round 40, review round 44).
                    movable = [part for part in value if mutable_part(part)]
                    # A part that is itself immutable has no state to put back, so it is read at the name. A part
                    # whose state the run cannot read — a submodule, or an object with no instance dict and no
                    # immutable value — is the same kind of state as at a module's own attribute (issue #200,
                    # review round 39, review round 40, review round 44).
                    blocked = [part for part in value if isinstance(part, nn.Module)
                               or (not isinstance(part, IMMUTABLE_STATE) and not mutable_part(part)
                                   and not hasattr(part, "__dict__"))]
                    if blocked:
                        non_buffer_state["read_as_not_put_back"].add(name)
                        named[key] = (value, value, "not_put_back", [])
                    elif movable:
                        pairs = snapshot_pairs(value)
                        if pairs is None:
                            non_buffer_state["read_as_unavailable"].add(name)
                            named[key] = (value, value, "unavailable", [])
                        else:
                            for obj_id in pair_ids(pairs):
                                nested_state.setdefault(obj_id, set()).add(name)
                            named[key] = (value, pairs[1], "contents", pairs)
                    else:
                        named[key] = (value, value, "binding", [])
                elif isinstance(value, IMMUTABLE_STATE):
                    named[key] = (value, value, "binding", [])
                elif isinstance(value, nn.Module) or not hasattr(value, "__dict__"):
                    # A submodule's state is its parameters and buffers, and an object without an instance dict has
                    # no contents the run can read, so neither can be put back: the model is named as one the run
                    # cannot read as safely probed (issue #200, review round 39, review round 40).
                    non_buffer_state["read_as_not_put_back"].add(name)
                    named[key] = (value, value, "not_put_back", [])
                else:
                    pairs = snapshot_pairs(value)
                    if pairs is None:
                        non_buffer_state["read_as_unavailable"].add(name)
                        named[key] = (value, value, "unavailable", [])
                    else:
                        for obj_id in pair_ids(pairs):
                            nested_state.setdefault(obj_id, set()).add(name)
                        named[key] = (value, pairs[1], "contents", pairs)
            attribute_state[(path, module)] = named
        for names in nested_state.values():
            if len(names) > 1:
                for name in names:
                    non_buffer_state["nested_contents_read_at_two_names"].setdefault(name, set()).update(
                        other for other in names if other != name)
        if (non_buffer_state["answered_through_getattr"] or non_buffer_state["read_as_not_put_back"]
                or non_buffer_state["read_as_unavailable"]):
            # State the run cannot put back — a name answered through `__getattr__`, a submodule, an object with no
            # instance dict, or a state the run has no copy of — means the pair would run against state the
            # collection did not leave, so the probe is not run for this batch and the model is named as one the run
            # cannot read as safely probed (issue #200, review round 39, review round 40, review round 45).
            non_buffer_state["probe_skipped_at_batches"].append(number)
            for entry in block_entries:
                probe_undecided[entry["index"]] = (
                    "the probe was not run at this batch because the run read state it cannot put back ("
                    + ", ".join(sorted(non_buffer_state["answered_through_getattr"]
                                      | non_buffer_state["read_as_not_put_back"]
                                      | non_buffer_state["read_as_unavailable"]))
                    + "): a name answered through `__getattr__`, a submodule, an object with no instance dict, or a "
                    "state the run cannot copy is not read as a state the run can put back, so the pair would run "
                    "against state the collection did not leave (issue #200, review round 39, review round 40, "
                    "review round 45)")
            return
        try:
            base = torch.randn(1, 1, int(streams), int(hidden), generator=generator) * 0.1
            base_mean = base.mean(dim=-2).to(torch.float32)
            names = ("all_positive", "mixed_sign", "doubled", "sign_flip")
            readings_at: dict[int, dict[str, dict[str, Any]]] = {entry["index"]: {} for entry in block_entries}
            for name in names:
                changes_by_block: dict[int, dict[int, torch.Tensor]] = {}
                for entry in block_entries:
                    saved = saved_by_block[entry["index"]]
                    eps = torch.finfo(precisions.get(entry["index"], torch.float32)).eps
                    row = per_block[entry["index"]][-1]
                    # The scale has to name both sides of the comparison: the row the norm is handed, and the answer
                    # the block puts, whose rounding is read at its own width (issue #200, review round 16).
                    rounding = max(rounding_at(eps, row[item], place_of(entry)) for item in range(row.shape[0]))
                    answer_rounding = max(rounding_at(eps, saved[item], place_of(entry)) for item in range(saved.shape[0]))
                    rounding = max(rounding, answer_rounding)
                    scale = max(1.0, 6.0 * rounding / max(1e-12, float(base_mean.norm())))
                    per_item = {}
                    for item in range(saved.shape[0]):
                        if name == "sign_flip":
                            # The flip is scaled too: a change that is smaller than the rounding the answer is read at
                            # names no consumer, so the run cannot say the block has no other consumer there
                            # (issue #200, review round 16).
                            per_item[item] = -2.0 * saved[item].mean(dim=0) * scale
                        elif name == "all_positive":
                            per_item[item] = base.reshape(-1).abs() * scale
                        elif name == "doubled":
                            per_item[item] = base.reshape(-1) * 2.0 * scale
                        else:
                            per_item[item] = base.reshape(-1) * scale
                    changes_by_block[entry["index"]] = per_item
                module_side_rows, module_side_answers, puts = probe_pair(block_entries, inputs, changes_by_block,
                                                                         True, probe_state, buffer_state,
                                                                         probe_cuda_states, attribute_state,
                                                                         nested_state, probe_mps_state)
                row_only_rows, row_only_answers, _ = probe_pair(block_entries, inputs, changes_by_block, False,
                                                                 probe_state, buffer_state, probe_cuda_states,
                                                                 attribute_state, nested_state, probe_mps_state)
                for place, entry in enumerate(block_entries):
                    key = entry["index"]
                    moved_row, moved_answer = module_side_rows.get(key), module_side_answers.get(key)
                    row_only, answer_only = row_only_rows.get(key), row_only_answers.get(key)
                    if moved_row is None or row_only is None:
                        continue
                    eps = torch.finfo(puts.get(key, torch.float32)).eps
                    # The record keeps the aggregate the run read and the position that decided it, not a dict per
                    # position: a per-position retention over the whole prompt set is host memory the reading does not
                    # need, and the caller can name `keep_positions=True` to put the detail (issue #200, review round
                    # 12, review round 19).
                    read = {"perturbation": name, "signal_named": None, "positions_read": 0,
                            # The pair is run once per perturbation per batch and read at every block the run can
                            # interpret, so the cost does not grow with the block count (issue #200, review round 16).
                            "probe_forwards_read": 2, "row_residual": None, "answer_residual": None,
                            "tolerance_named": None, "rounding_named": None, "answer_rounding_named": None,
                            "probe_can_name": True, "transmits_the_change": True, "consumer_can_name": True,
                            "consumer_read_as": True, "propagated_nothing": True,
                            "consumer_nothing_named": False, "consumer_can_name_nothing": False,
                            "propagated_nothing_named": False,
                            "decided_by_position": None, "consumer_decided_by_position": None,
                            "read_at_each_position": [] if keep_positions else None}
                    for item in range(moved_row.shape[0]):
                        signal = float(changes_by_block[key][item].reshape(int(streams), int(hidden)).mean(dim=0).norm())
                        for pos in range(moved_row.shape[1]):
                            row_residual = float((moved_row[item, pos] - row_only[item, pos]).norm().detach())
                            rounding = rounding_at(eps, moved_row[item, pos], place)
                            tol = min(rounding, 0.2 * signal)
                            answer_residual = (float((moved_answer[item, pos] - answer_only[item, pos]).norm().detach())
                                               if moved_answer is not None and answer_only is not None else None)
                            answer_rounding = (rounding_at(eps, moved_answer[item, pos], place)
                                               if answer_residual is not None else None)
                            consumer_tol = (min(answer_rounding, 0.2 * signal) if answer_rounding is not None else None)
                            # The consumer is read only when the two sides hand the norm the same row at that position:
                            # a path that does not transmit the change moves the block's answer for that reason, not
                            # because the module reaches somewhere else (issue #200, review round 8, review round 12).
                            transmits = row_residual <= tol
                            can_name = rounding <= 0.2 * signal
                            consumer_can_name = (answer_rounding <= 0.2 * signal) if answer_rounding is not None else None
                            consumer = (answer_residual <= consumer_tol) if (transmits and consumer_tol is not None
                                                                            and answer_residual is not None) else None
                            propagated = (answer_residual <= answer_rounding) if (answer_rounding is not None
                                                                                 and answer_residual is not None) else None
                            if keep_positions:
                                read["read_at_each_position"].append({"item": item, "position": pos,
                                                                      "row_residual": row_residual,
                                                                      "answer_residual": answer_residual,
                                                                      "tolerance_named": tol, "rounding_named": rounding,
                                                                      "answer_rounding_named": answer_rounding,
                                                                      "consumer_tolerance_named": consumer_tol,
                                                                      "signal_named": signal, "probe_can_name": can_name,
                                                                      "transmits_the_change": transmits,
                                                                      "consumer_can_name": consumer_can_name,
                                                                      "consumer_read_as": consumer,
                                                                      "propagated_nothing": propagated})
                            if read["signal_named"] is None or signal < read["signal_named"]:
                                read["signal_named"] = signal
                            if read["row_residual"] is None or row_residual > read["row_residual"]:
                                # The position that put the worst residual is the position that decided this reading.
                                read["row_residual"] = row_residual
                                read["decided_by_position"] = {"item": item, "position": pos,
                                                               "tolerance_named": tol}
                            if answer_residual is not None and (read["answer_residual"] is None
                                                                or answer_residual > read["answer_residual"]):
                                read["answer_residual"] = answer_residual
                                read["consumer_decided_by_position"] = {"item": item, "position": pos,
                                                                        "consumer_tolerance_named": consumer_tol}
                            if read["tolerance_named"] is None or tol < read["tolerance_named"]:
                                read["tolerance_named"] = tol
                            if read["rounding_named"] is None or rounding > read["rounding_named"]:
                                read["rounding_named"] = rounding
                            if answer_rounding is not None and (read["answer_rounding_named"] is None
                                                                or answer_rounding > read["answer_rounding_named"]):
                                read["answer_rounding_named"] = answer_rounding
                            read["positions_read"] += 1
                            read["probe_can_name"] = read["probe_can_name"] and can_name
                            read["transmits_the_change"] = read["transmits_the_change"] and transmits
                            read["consumer_can_name"] = read["consumer_can_name"] and (consumer_can_name is not False)
                            read["consumer_can_name_nothing"] = read["consumer_can_name_nothing"] or (
                                consumer_can_name is None)
                            # A position that names no consumer names nothing in the aggregate either, so the aggregate
                            # does not read a missing decision as False (issue #200, review round 8, review round 12).
                            read["consumer_read_as"] = read["consumer_read_as"] and (consumer is not False)
                            read["consumer_nothing_named"] = read["consumer_nothing_named"] or (consumer is None)
                            read["propagated_nothing"] = read["propagated_nothing"] and (propagated is not False)
                            read["propagated_nothing_named"] = read["propagated_nothing_named"] or (propagated is None)
                    if read["positions_read"]:
                        readings_at[key][name] = read
            for entry in block_entries:
                key = entry["index"]
                parts = [readings_at[key][name] for name in names if readings_at[key].get(name)]
                if not parts:
                    continue
                for part in parts:
                    if part["consumer_nothing_named"]:
                        part["consumer_read_as"] = None
                    if part["consumer_can_name_nothing"]:
                        part["consumer_can_name"] = None
                    if part["propagated_nothing_named"]:
                        part["propagated_nothing"] = None
                probe_pairs[key][number] = {"batch": number,
                                            "perturbations_read": len(parts),
                                            "positions_read": sum(part["positions_read"] for part in parts),
                                            "probe_forwards_read": 2 * len(parts),
                                            "row_residual": max(part["row_residual"] for part in parts),
                                            "answer_residual": max((part["answer_residual"] for part in parts
                                                                    if part["answer_residual"] is not None), default=None),
                                            "tolerance_named": min(part["tolerance_named"] for part in parts),
                                            "rounding_named": max(part["rounding_named"] for part in parts),
                                            "answer_rounding_named": max((part["answer_rounding_named"] for part in parts
                                                                          if part["answer_rounding_named"] is not None),
                                                                         default=None),
                                            "signal_named": min(part["signal_named"] for part in parts),
                                            "probe_can_name": all(part["probe_can_name"] for part in parts),
                                            "transmits_the_change": all(part["transmits_the_change"] for part in parts),
                                            # A perturbation that names no consumer names nothing at the batch level
                                            # either, so the aggregate does not read a missing decision as False (issue
                                            # #200, review round 8, review round 12, review round 19).
                                            "consumer_can_name": (None if any(part["consumer_can_name_nothing"] for part in parts)
                                                                 else all(part["consumer_can_name"] for part in parts)),
                                            "consumer_read_as": (None if any(part["consumer_nothing_named"] for part in parts)
                                                                else all(part["consumer_read_as"] for part in parts)),
                                            "propagated_nothing": (None if any(part["propagated_nothing_named"] for part in parts)
                                                                   else all(part["propagated_nothing"] for part in parts)),
                                            # The aggregate names the worst, and the position that put it is named, so
                                            # which position decided the reading does not disappear into the aggregate
                                            # (issue #200, review round 12, review round 19).
                                            "decided_by_position": [
                                                {"perturbation": part["perturbation"], "decided_by_position": part["decided_by_position"]}
                                                for part in parts if part["row_residual"] == max(
                                                    p["row_residual"] for p in parts)],
                                            "consumer_decided_by_position": [
                                                {"perturbation": part["perturbation"],
                                                 "consumer_decided_by_position": part["consumer_decided_by_position"]}
                                                for part in parts if part["answer_residual"] is not None and
                                                part["answer_residual"] == max(
                                                    (p["answer_residual"] for p in parts if p["answer_residual"] is not None),
                                                    default=None)],
                                            "read_at_each_perturbation": parts}

        finally:
            # The put-back after the batch's probe is the reading the record names; the same state is put before
            # each side of the pair, so the two sides answer against the state the collection left (issue #200,
            # review round 21, review round 22, review round 24, review round 39, review round 40).
            restore_state(probe_state, probe_cuda_states, buffer_state, attribute_state, nested_state,
                          probe_mps_state)

    try:
        for start in range(0, len(prompt_set.prompts), batch_size):
            batch = prompt_set.prompts[start:start + batch_size]
            inputs = _build_inputs(tokenizer, batch, device)
            # The path is read at the batch the collection walked, so nothing is kept for the batches behind it
            # (issue #200, review round 14).
            model(**inputs)
            batch_number = start // int(batch_size)
            batches_walked.append(batch_number)
            for key in captured:
                if not captured[key]:
                    # A part that ran no times at this forward put nothing to read. A shape the embedding answered
                    # with is named as no row of the model's width, and the run keeps which forward put nothing
                    # instead of indexing an empty list (issue #200, review round 3, review round 31, review
                    # round 33).
                    parts_not_read[key].append(batch_number)
                    continue
                if len(captured[key]) != 1:
                    raise ValueError(f"the part the hook read ({key}) ran {len(captured[key])} times in one "
                                     "forward, so its row cannot be read as the one row this mode reads (issue "
                                     "#200, issue #382)")
                per_block[key] = per_block.get(key, [])
                per_block[key].append(captured[key][0])
                captured[key].clear()
            for entry in blocks:
                if entry["mixer"] is None:
                    continue
                key = entry["index"]
                # A name the block carries is not a reading. A mixer that ran no times at this forward put no
                # output, so the row the norm was handed is not read as a mean of it here: the block is left
                # undecided, and the row the hook reached is still collected, so the projection at the row can be
                # read for this block without the weight side (issue #200, review round 3, review round 30).
                if not outputs[key]:
                    observations[key].append({"matched": False, "residual": None, "numbers_read": None,
                                              "read_as": (f"the module the block names as its mixer "
                                                          f"({entry['mixer_name']}) ran no times at this forward, so "
                                                          "the run cannot read the row as a mean of its outputs "
                                                          "here; the block is left undecided (issue #200, review "
                                                          "round 3, review round 30)")})
                    continue
                if len(outputs[key]) > 1:
                    raise ValueError(f"the mixer the block names ({entry['mixer_name']}) ran "
                                     f"{len(outputs[key])} times in one forward, so the run cannot say which "
                                     "output the row was put from (issue #200, issue #382)")
                out = outputs[key][0]
                outputs[key].clear()
                if out is None:
                    observations[key].append({"matched": False, "residual": None, "numbers_read": None,
                                              "read_as": ("the module the block names as its mixer put an output "
                                                          "the run cannot read at a token position, so the row is not "
                                                          "read as a mean of it here (issue #200, review round 2)")})
                    continue
                if not streams or not hidden:
                    observations[key].append({"matched": False, "residual": None, "numbers_read": None,
                                              "read_as": ("the config put no stream count or no row width, so the "
                                                          "run cannot read the outputs as the streams stacked (issue "
                                                          "#209, issue #200, review round 2)")})
                    continue
                if batch_number in parts_not_read[key]:
                    # The row kept for this block is the one an earlier forward put, so the observation names this
                    # forward as putting nothing instead of reading it against a row the run did not read here
                    # (issue #200, review round 3, review round 33, review round 34).
                    observations[key].append({"matched": False, "residual": None, "numbers_read": None,
                                              "read_as": (f"the block's input norm ({entry['norm_path']}) ran no "
                                                          "times at this forward, so the run put no row from it here "
                                                          "and the block is left undecided (issue #200, review round "
                                                          "3, review round 33, review round 34)")})
                    continue
                row = per_block[key][-1]
                out_full = batch_outputs[key]
                row_full = row_fulls[key]
                for item in range(row.shape[0]):
                    if out_full is None or row_full is None or int(row_full.shape[1]) <= 1:
                        observations[key].append(_mixing_observation(row[item], out[item], streams, hidden,
                                                                      precisions.get(key, torch.float32)))
                        continue
                    # Every position the block answered is read, not the one the collector put in `rows`: a term
                    # the projection cannot write is not read as part of the mean at the positions it moved
                    # (issue #200, review round 12, review round 31).
                    # The positions are read as one batch per item, so a long prompt costs one solve per item and
                    # not one per token (issue #200, review round 12, review round 36).
                    per_position = _mixing_observations_for_positions(
                        row_full[item], out_full[item], streams, hidden, precisions.get(key, torch.float32))
                    # A position the run cannot compare puts no residual, so it is not read as the position that
                    # decided the block (issue #200, review round 3, review round 31).
                    comparable = [pos for pos, entry in enumerate(per_position) if entry["residual"] is not None]
                    if not comparable:
                        observations[key].append({"matched": False, "residual": None, "numbers_read": None,
                                                  "positions_read": len(per_position), "decided_by_position": None,
                                                  "read_as": (f"{per_position[0]['read_as']} No position the block "
                                                            f"answered ({len(per_position)} positions) put numbers "
                                                            "the run could compare, so the block is left undecided "
                                                            "there (issue #200, review round 3, review round 31)")})
                        continue
                    worst = per_position[max(comparable, key=lambda pos: float(per_position[pos]["residual"]))]
                    aggregate = dict(worst)
                    aggregate["matched"] = all(entry["matched"] for entry in per_position)
                    aggregate["all_one"] = all(entry.get("plain_mean_at_the_forward") for entry in per_position)
                    aggregate["plain_mean_at_the_forward"] = aggregate["all_one"]
                    aggregate["positions_read"] = len(per_position)
                    aggregate["decided_by_position"] = per_position.index(worst)
                    aggregate["positions_that_could_be_compared"] = comparable
                    if aggregate["matched"]:
                        aggregate["read_as"] = (f"{worst['read_as']} The row was read as the mean at every position "
                                                f"the block answered ({len(per_position)} positions), not only at "
                                                "the position the collector put in `rows` (issue #200, review round "
                                                "31).")
                    else:
                        # The position that decided the block is named, and a position the run could not read is
                        # named as no reading rather than as a failing one (issue #200, review round 12, review
                        # round 31).
                        failed = [pos for pos, entry in enumerate(per_position) if not entry["matched"]]
                        last = int(row_full.shape[1]) - 1
                        head = ("the row is the mean at the position the collector read"
                                if per_position[last]["matched"] else
                                "the row is not the mean at the position the collector read either")
                        aggregate["read_as"] = (f"{head}, but not at positions "
                                                f"{', '.join(str(pos) for pos in failed)} the block answered "
                                        f"(the run read {len(per_position)} positions, and the one that decided it "
                                                f"is {aggregate['decided_by_position']}; "
                                                f"{len(comparable)} of them put numbers the run could compare) "
                                                f"(issue #200, review round 12, review round 31); "
                                                f"{per_position[aggregate['decided_by_position']]['read_as']}")
                    observations[key].append(aggregate)
            if probe and streams and hidden:
                probed = []
                for entry in blocks:
                    if entry["mixer"] is None:
                        continue
                    key = entry["index"]
                    # An output the run could not read at the items it collected is not read as the streams
                    # stacked at the probe either: the run names the block as undecided instead of putting a
                    # change it cannot interpret (issue #144, issue #200, review round 5).
                    if any(o.get("numbers_read") is None for o in observations[key]):
                        probe_undecided[key] = ("the output this module put could not be read as the streams "
                                                 "stacked at the items the run collected, so the change the probe "
                                                 "puts cannot be read as the mean of it (issue #200, review round 5)")
                        continue
                    if batch_outputs[key] is None:
                        continue
                    probed.append(entry)
                # One pair per perturbation is read at every block the run can interpret, so the forwards do not
                # scale with the block count (issue #200, review round 16).
                if probed:
                    probing = True
                    try:
                        probe_batch(probed, inputs, batch_outputs, start // int(batch_size))
                    finally:
                        probing = False
            if progress is not None:
                progress(min(start + batch_size, len(prompt_set.prompts)), len(prompt_set.prompts))
    finally:
        for handle in handles:
            handle.remove()

    # The path is read at the batch the probe ran on, and the numbers the run read are put in the record; the
    # activations themselves are not kept (issue #200, review round 14).
    topology: dict[int, dict[str, Any] | None] = {entry["index"]: None for entry in blocks}
    if probe:
        readings_by_block: dict[int, list[dict[str, Any]]] = {}
        for entry in blocks:
            key = entry["index"]
            if entry["mixer"] is None:
                continue
            flat = [probe_pairs[key][number] for number in sorted(probe_pairs[key])]
            if flat:
                readings_by_block[key] = flat
        own_reading = {key: all(reading["probe_can_name"] and reading["transmits_the_change"]
                                and reading["consumer_read_as"] and reading["consumer_can_name"] is not False
                                for reading in flat)
                       for key, flat in readings_by_block.items()}
        # A block whose answer the run could not put names nothing, not False: the run cannot say that it put
        # nothing into the blocks after it (issue #200, review round 17).
        put_nothing = {key: (None if any(reading["propagated_nothing"] is None for reading in flat)
                             else all(reading["propagated_nothing"] for reading in flat))
                       for key, flat in readings_by_block.items()}
        # The change is put at every block at once, so a block that answers differently cannot be read as its own
        # path: the difference can have come through a block the run walked before it. A block is read as its own
        # path only when every block the run walked before it answered as the mean at every position too
        # (issue #200, review round 16).
        walked_before: list[int] = []
        prefix_ok = True
        for entry in blocks:
            key = entry["index"]
            if entry["mixer"] is None:
                continue
            if probe_undecided[key] is not None:
                topology[key] = {"read_as_linear": False, "residual": None, "tolerance_named": None,
                                 "read_as": probe_undecided[key]}
                continue
            named = readings_by_block.get(key)
            if not named:
                continue
            batches = sorted(probe_pairs[key])
            # The names are read from the block this entry describes: a block the run could not probe puts no
            # readings, and that is not read as the earlier block having put none (issue #200, review round 24).
            perturbation_names = sorted({part["perturbation"] for batch in named for part in
                                         batch["read_at_each_perturbation"]})
            failed_before = [k for k in walked_before if not own_reading.get(k, True)]
            quiet_before = [k for k in failed_before if put_nothing.get(k, True)]
            attributed = own_reading[key] and prefix_ok
            consumers = [reading["consumer_read_as"] for reading in named]
            worst_residual = max(pos["row_residual"] for pos in named)
            worst_tolerance = min(pos["tolerance_named"] for pos in named)
            if attributed:
                read_as_text = ("the change the run put on the streams reached the norm as the mean of that change "
                                "at every position of every perturbation the probe put, and reached the block's "
                                "answer only through the norm, so the row is read as the mean this block takes of "
                                "the module's outputs and the module has no other consumer here, not only as equal "
                                "to it at the items the run collected")
                if quiet_before:
                    read_as_text += (", and the blocks the run walked before it put no difference into this block's "
                                     f"input ({', '.join(str(k) for k in quiet_before)}), so the difference read "
                                     "here is read as this block's own")
            elif not all(pos["probe_can_name"] for pos in named):
                first_unreadable = [reading for reading in named if not reading["probe_can_name"]][0]
                read_as_text = ("the change the probe put is smaller than the rounding the model's precision puts "
                                f"at this width (rounding {first_unreadable['rounding_named']}, signal "
                                f"{first_unreadable['signal_named']}), so the run cannot read the path here and "
                                "names the block as undecided")
            elif not all(pos["transmits_the_change"] for pos in named):
                read_as_text = ("the path did not transmit the change as the mean at every position of every "
                                f"perturbation the probe put (worst residual {worst_residual}, tolerance "
                                f"{worst_tolerance})")
                if failed_before:
                    read_as_text += (", and the run cannot say whether that difference is this block's own path or "
                                     "a change that reached it through a block it walked before")
            elif any(reading["consumer_can_name"] is False for reading in named):
                read_as_text = ("the block's answer is compared at a rounding larger than the change the probe put "
                                "(answer rounding "
                                f"{[r['answer_rounding_named'] for r in named if r['consumer_can_name'] is False][0]}"
                                ", signal "
                                f"{[r['signal_named'] for r in named if r['consumer_can_name'] is False][0]}), so the "
                                "consumer cannot be read there and the equivalence is left undecided")
            elif any(pos["answer_residual"] is None for pos in named):
                read_as_text = ("the block's answer could not be read at some position the probe ran on, so the "
                                "consumer is not read there and the equivalence is left undecided")
            elif not all(consumers):
                read_as_text = ("the change reached the block's answer by another path than the norm at some "
                                "position of some perturbation the probe put, so the weight edit writes more than "
                                "the row the hook changes and the block is not read as the same intervention")
                if failed_before:
                    read_as_text += (", and the run cannot say whether that difference is this block's own path or "
                                     "a change that reached it through a block it walked before")
            else:
                read_as_text = ("the run read this block as answering as the mean at every position of every "
                                "perturbation it put, but a block the run walked before it answered differently, "
                                "so the difference at this block's row and answer is not read as this block's own "
                                "path and the equivalence is not established here")
            topology[key] = {
                "read_as_linear": attributed,
                "residual": worst_residual,
                "answer_residual": max((pos["answer_residual"] for pos in named
                                        if pos["answer_residual"] is not None), default=None),
                "tolerance_named": worst_tolerance,
                "rounding_named": max(pos["rounding_named"] for pos in named),
                # The rounding the answer is read at, put as nothing when the block's answer cannot be put at all
                # (issue #200, review round 17).
                "answer_rounding_named": (None if all(pos["answer_rounding_named"] is None for pos in named)
                                          else max(pos["answer_rounding_named"] for pos in named
                                                   if pos["answer_rounding_named"] is not None)),
                "signal_named": min(pos["signal_named"] for pos in named),
                "probe_can_name": all(pos["probe_can_name"] for pos in named),
                # A position where the two sides did not hand the norm the same row names no consumer, so the
                # aggregate names nothing there instead of reading a missing decision as False (issue #200, review
                # round 8, review round 10, review round 12).
                "norm_is_the_only_consumer_read_as": (None if any(value is None for value in consumers)
                                                       else all(consumers)),
                "established_for_this_block_only": attributed,
                "decided_by_earlier_block": (None if not failed_before else [str(k) for k in failed_before]),
                # A block the run could not read still puts its answer into the input of the blocks after it; a
                # block whose answer the two sides put the same put nothing, so the later reading is read as the
                # later block's own (issue #200, review round 17).
                "read_by_earlier_blocks_that_put_nothing": [str(k) for k in quiet_before],
                # Whether the answer the two sides put the same at this block, so the change put here did not
                # reach the blocks after it (issue #200, review round 17).
                "propagated_nothing": put_nothing.get(key),
                "batches_read": len(batches),
                "perturbations_read": len(perturbation_names),
                "positions_read": sum(reading["positions_read"] for reading in named),
                "probe_forwards_read": probe_forwards,
                "linearity_read_as": ("the path is read as linear at the changes the probe put, at every position "
                                      "of every batch the run walked, at the mode the caller put, with the same "
                                      "random state put before each side of a pair so a stochastic layer answers "
                                      "the same draw on the two sides. This is not read as a guarantee that the "
                                      "path is linear at a change the probe did not put, so the equivalence is "
                                      "named only at the points this run read (issue #200, review round 13, review "
                                      "round 14, review round 16)"),
                # The aggregate names the worst, but which batch and which perturbation decided it is kept: the
                # record puts the positions at every batch the run walked and every change the probe put
                # (issue #200, review round 10, review round 12, review round 13).
                "read_at_each_batch": [probe_pairs[key][batch] for batch in batches],
                "read_as": read_as_text,
            }
            walked_before.append(key)
            # The prefix decision is updated at every block the run read, including a block whose own path the run
            # could not read: such a block still puts its answer into the input of the blocks after it, so a later
            # reading that passes cannot be read as that later block's own path unless this block put nothing
            # there (issue #200, review round 17).
            prefix_ok = prefix_ok and (own_reading[key] or put_nothing.get(key, False))

    # A run that collected no prompt names no rows, and the shapes the mode already resolved are read as empty
    # instead of failing on the concatenation (issue #200, review round 5).
    counts: dict[str, int] = {}
    incomplete: list[tuple[int, str, int]] = []
    if not prompt_set.prompts:
        width = int(hidden) if hidden else 0
        block_rows = torch.zeros((len(blocks), 0, width), dtype=torch.float32)
        embedding_rows = torch.zeros((1, 0, width), dtype=torch.float32) if embedding is not None else None
        # A run that walked no prompt read no items, so no part is partial against the prompts collected: the
        # reading is put from the same names the record reads for a run that walked prompts, and the record does not
        # fail on a name only assigned when prompts were walked (issue #200, review round 35, review round 41).
        aligned, complete, incomplete, embedding_items, embedding_partial = 0, [], [], 0, False
    else:
        # A block whose named input norm ran no times at the forwards the run walked put no row here, so the row
        # count is the blocks the run actually read, and the block that put nothing is named as such (issue #200,
        # review round 3, review round 33). A block that ran its norm at some forwards and not at others put rows
        # for fewer items than the blocks that ran at every forward, so the item dimension the record puts is the
        # one the run read at every block it reads as complete: a block that put fewer items is named as read
        # incompletely instead of being stacked against a different item count (issue #200, review round 34).
        read_blocks = {entry["index"]: torch.cat(per_block[entry["index"]])
                       for entry in blocks if per_block[entry["index"]]}
        width = int(hidden) if hidden else 0
        counts.update({index: int(tensor.shape[0]) for index, tensor in read_blocks.items()})
        embedding_cat = (torch.cat(per_block["embedding"]) if embedding is not None and per_block.get("embedding")
                         else None)
        if embedding_cat is not None:
            counts["embedding"] = int(embedding_cat.shape[0])
        # The item dimension is read against the prompts the run walked: parts that skipped the same forward put
        # equal counts that are still shorter than the collection, so the largest observed count cannot mark them
        # complete (issue #200, review round 34, review round 35).
        aligned = len(prompt_set.prompts)
        complete = [entry for entry in blocks if entry["index"] in read_blocks and counts[entry["index"]] == aligned]
        block_rows = (torch.stack([read_blocks[entry["index"]] for entry in complete])
                      if complete else torch.zeros((0, aligned, width), dtype=torch.float32))
        embedding_rows = embedding_cat.unsqueeze(0) if embedding_cat is not None and int(embedding_cat.shape[0]) == aligned else None
        # A part that answered at some forwards and not at others is named against the prompts the run collected,
        # not against the count it happened to put (issue #200, review round 35).
        embedding_items = int(embedding_cat.shape[0]) if embedding_cat is not None else 0
        embedding_partial = bool(embedding_cat is not None and embedding_items != aligned)
        incomplete = [(entry["index"], entry["norm_path"], counts[entry["index"]]) for entry in blocks
                      if entry["index"] in read_blocks and counts[entry["index"]] != aligned]
    rows = torch.cat([embedding_rows, block_rows]) if embedding_rows is not None else block_rows
    rows_put_by = ([(entry["index"], entry["norm_path"]) for entry in complete]
                   if prompt_set.prompts else [(entry["index"], entry["norm_path"]) for entry in blocks])
    read_incompletely = (incomplete if prompt_set.prompts else [])

    # The equivalence is named from what the run read at the forward, not from the name the block carries. A block
    # the run read at several forwards is named by the worst match it saw, so a block that matched on one batch and
    # not on another is not read as a mixing (issue #200, review round 2).
    mixing_named_by = []
    for entry in blocks:
        summary = _observation_summary(observations[entry["index"]])
        mixing_named_by.append({
            "block": entry["norm_path"],
            "mixer": entry["mixer_name"],
            # The path name is not the module: the record can only authorize a write on the model it collected
            # on, and on the modules it read there (issue #200, review round 12).
            "norm_module": entry["norm"],
            "mixer_module": entry["mixer"],
            # The mode each module was in at the forward the run read is part of the reading: a mixed-mode model
            # can answer differently at the same path after a module's mode is changed, so the top-level flag
            # alone does not name the behaviour the equivalence was read at (issue #200, review round 21).
            "norm_mode_read_at": ("training" if entry["norm"].training else "eval"),
            # The mode each module on the path was in at the forward the run read is kept with the module, so the
            # record names the path it read and not the path this call runs (issue #200, review round 21, review
            # round 23).
            "path_modes_read_at": entry["path_modules"],
            # The numbers the path was built from are the tensors the run walked, so a parameter or a buffer moved
            # in place after the collection leaves the same modules at the same modes on different numbers. The
            # versions are read at the point the record is put — after the probe put back the contents it borrowed —
            # so the record names the numbers this call can use, not the versions the probe's own put-back moved
            # (issue #200, review round 25).
            "path_state_read_at": [(name, module,
                                    {param_name: (param, version_of(param))
                                     for param_name, param in module.named_parameters(recurse=False)},
                                    {buffer_name: (buffer, version_of(buffer))
                                     for buffer_name, buffer in module._buffers.items()})
                                   for name, module, _ in entry["path_modules"]],
            # The names each module on the path carries are read at the point the record is put, so a child, a
            # parameter or a buffer registered after the collection is a name the record put nothing for and the
            # path this call runs is not read as the path the record read (issue #200, review round 23, review
            # round 42, review round 48, review round 51).
            "path_children_read_at": {name: sorted(module._modules) for name, module, _ in entry["path_modules"]},
            # A Python attribute can decide which path the forward runs, so the state the run read at the path is
            # not only the modules, the modes, the parameters and the buffers. The values are read as copies at the
            # point the record is put, so a change inside a container after the collection is named (issue #200,
            # review round 25, review round 42).
            # The mode a module carries is read by `path_modes_read_at`, so it is not read again here as Python
            # state the forward can move (issue #200, review round 21, review round 23, review round 42).
            "path_attributes_read_at": {name: {key: copy_state(value) for key, value in module.__dict__.items()
                                                if key not in MODULE_INTERNAL_NAMES}
                                        for name, module, _ in entry["path_modules"]},
            # A state the run has no copy of cannot be read as a state the record puts, so the equivalence is not
            # named from it there. A run that cannot copy the state still puts the record instead of failing on the
            # copy (issue #200, review round 45).
            "path_attributes_read_as_unavailable": {
                name: sorted(key for key, value in module.__dict__.items()
                             if key not in MODULE_INTERNAL_NAMES and copy_state(value) is CANNOT_BE_COPIED)
                for name, module, _ in entry["path_modules"]},
            "mixer_mode_read_at": (("training" if entry["mixer"].training else "eval")
                                   if entry["mixer"] is not None else None),
            "stream_slices": _stream_slices(entry, hidden),
            "observed_at_the_forward": summary,
            "path_read_at_the_probe": topology[entry["index"]],
            "mean": mean_reading(entry, summary, hidden, topology[entry["index"]]),
            # The name the block carries for its mixer is not a reading that the row is a mean of that module's
            # outputs, so the description is put from what the run read, not from the name (issue #200, review
            # round 9).
            "read_as": ("the block names no mixer module the run can read as the side that put the row, so the "
                        "position is named as the point the hook saw and not as a mixing (issue #200, issue #135)"
                        if entry["mixer_name"] is None else
                        ("the block names `" + str(entry["mixer_name"]) + "` as its mixer, but the run read no "
                         "forward, so nothing here names the row as a mean of that module's outputs (issue #200, "
                         "review round 9)" if summary is None else
                         (f"the row is the mean the block takes of the output `{entry['mixer_name']}` put, read at "
                          "the forwards the run walked. The run read the streams as the model mixed them, not as a "
                          "mean of the streams the model keeps (issue #200)"
                          if summary["plain_mean_at_the_forward"] else
                          f"the block names `{entry['mixer_name']}` as its mixer, but at the forwards the run read "
                          f"the row is not a mean of its outputs ({summary['read_as']}); the position is named as "
                          "the point the hook saw (issue #200, review round 9)"))),
            "name_named_by": (f"the name `{entry['mixer_name']}` the block carries, read as a name and not as a "
                               "reading" if entry["mixer_name"] else None),
        })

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
                          "before any block ran)" if embedding_rows is not None else
                          (f"{_embedding_path(model, embedding)} (the module answered at the shape "
                           f"{embedding_no_row[0][1]} over {embedding_no_row[0][0]} items, which "
                           f"{embedding_no_row[0][2]}, so it put no single row of the model's width and the record "
                           "puts no row from it; the count is the blocks the hook reached)" if embedding_no_row else
                           (f"{_embedding_path(model, embedding)} (the module answered at "
                            f"{len(batches_walked) - len(parts_not_read['embedding'])} of the "
                            f"{len(batches_walked)} forwards the run walked, so it put rows for {embedding_items} "
                            f"of the {len(prompt_set.prompts)} items the run collected, and the record does not put "
                            "them here; the part is named as read incompletely (issue #200, review round 35)"
                            ) if embedding_partial else
                           f"{_embedding_path(model, embedding)} (the module the model names ran no times at the "
                           "forwards the run walked, so the run read nothing from it and put no row; the count is "
                           "the blocks the hook reached)")]
                         if embedding is not None else []) + [
                            (f"{entry['norm_path']} (the block names its input norm, but that module ran no times "
                             "at the forwards the run walked, so the run put no row from it here; the block is "
                             "named as not read (issue #200, review round 33))")
                            if prompt_set.prompts and not per_block[entry["index"]] else
                            (f"{entry['norm_path']} (the block ran its input norm at "
                             f"{len(batches_walked) - len(parts_not_read[entry['index']])} of the "
                             f"{len(batches_walked)} forwards the run "
                             f"walked, so it put rows for {counts[entry['index']]} of the "
                             f"{len(prompt_set.prompts)} items the run collected, "
                             "so the item dimension the record puts does not include the forwards it put no row at; "
                             "the block is named as read incompletely (issue #200, review round 34))")
                            if (prompt_set.prompts and entry["index"] in
                                {index for index, _, _ in read_incompletely}) else entry["norm_path"]
                            for entry in blocks],
        "embedding_row_named_by": (
            "the module the model names its embedding by. The row is the embedding the module put, read as the "
            "model's own and not as a mean this run took. A model that keeps distinct streams at the start has no "
            "single row here, and this record cannot tell the streams apart at that point (issue #200)"
            if embedding_rows is not None else
            ("the module the model names its embedding by answered at the shape "
             f"{embedding_no_row[0][1]} over {embedding_no_row[0][0]} items, which {embedding_no_row[0][2]}, so it "
             "put no single row of the model's width. The run put no embedding row, so the record's rows are the "
             "blocks the hook reached and that is not read as a layer count plus an embedding row (issue #200, "
             "review round 18, review round 31, review round 32)") if embedding_no_row else
            (f"the module the model names its embedding by answered at "
             f"{len(batches_walked) - len(parts_not_read['embedding'])} of the {len(batches_walked)} forwards the "
             f"run walked, so it put rows for {embedding_items} of the {len(prompt_set.prompts)} items the run "
             "collected. The record puts no row from it here, and the row count is the parts the run read at every "
             "forward it walked (issue #200, review round 35)") if embedding_partial else
            ("the module the model names its embedding by ran no times at the forwards the run walked, so the run "
             "read nothing from it and put no row. The row count is the blocks this mode read, and that is not "
             "read as a layer count plus an embedding row (issue #200, review round 33)") if embedding is not None
            else
            "no embedding module the run could read, so there is no row before the blocks. The row count is the "
            "blocks this mode read, and that is not read as a layer count plus an embedding row (issue #200, "
            "issue #66)"),
        # The row count is the blocks this mode read, and there is no embedding row: the model put the streams
        # before any block ran, and a mean over them is a reading this run took, not a row the model carries. The
        # controls read this shape when the run names the row count as the rank (issue #66, issue #200).
        # The description is built from the rows the record puts: a model that names an embedding module puts an
        # embedding row before the blocks, and the count the controls read is that row plus the blocks (issue #66,
        # issue #200, review round 18).
        "shape_read_as": (("the rows are the embedding row the model put plus one per block the hook reached. The "
                           "count is read as the rank the controls compare against, and the embedding row is a row "
                           f"the model carries here ({int(rows.shape[0])} rows: the embedding row and the "
                           f"{len(rows_put_by)} rows the hook reached."
                           + (f" {', '.join(path for _, path, _ in read_incompletely)} put rows for fewer items "
                              f"than the {len(prompt_set.prompts)} the run collected, so their rows are not put "
                              "here and the blocks are named as read incompletely (issue #200, review round 34, "
                              "review round 35)."
                              if read_incompletely else ""))
                          if embedding_rows is not None else
                          ("the embedding module the model names answered at the shape "
                           f"{embedding_no_row[0][1]} per call, which {embedding_no_row[0][2]}, so it put no row of "
                           f"the model's width and the "
                           "run kept no row from it. The rows are one per block the hook reached, and the count is "
                           "not read as a layer count plus an embedding row (issue #200, review round 31). "
                           f"{int(rows.shape[0])} rows for {len(blocks)} blocks.")
                          if embedding_no_row else
                          (f"the embedding module the model names answered at "
                           f"{len(batches_walked) - len(parts_not_read['embedding'])} of the "
                           f"{len(batches_walked)} forwards the run walked, so it put rows for {embedding_items} of "
                           f"the {len(prompt_set.prompts)} items the run collected, and the record keeps no row from "
                           f"it here. The rows are the parts the run read at every forward it walked, and the count "
                           f"is not read as a layer count plus an embedding row (issue #200, review round 31, "
                           f"review round 35). {int(rows.shape[0])} rows for {len(rows_put_by)} blocks the run "
                           "read.")
                          if embedding_partial else
                          ("the embedding module the model names ran no times at the forwards the run walked, so "
                           "the run read no shape from it and kept no row. The rows are one per block the hook "
                           "reached, and the count is read as the rank the controls compare against, not as a "
                           "layer count plus an embedding row (issue #200, review round 33)."
                           f"{int(rows.shape[0])} rows for {len(rows_put_by)} blocks the run read.")
                          if embedding is not None else
                          ("the rows are one per block the hook reached. The count is read as the rank the controls "
                           "compare against, not as a layer count plus an embedding row (issue #66, issue #200). "
                           f"{len(rows_put_by)} rows for {len(rows_put_by)} blocks the run read.")),
        "embedding_row_put": embedding_rows is not None,
        "rows_put_by": rows_put_by,
        "blocks_read_incompletely": [{"block": path,
                                      "forwards_read": len(batches_walked) - len(parts_not_read[index]),
                                      "items_read": count, "block_index": index}
                                     for index, path, count in read_incompletely],
        "probe_read_at_mode": caller_mode,
        "probe_read_at_mode_named_by": (f"the mode the caller put on the model when the run collected: "
                                        f"{caller_mode}. The pair is read there, with the same random state put "
                                        "before each side so a stochastic layer answers the same draw on the two "
                                        "sides, and the caller's state is put back after the pair. The equivalence "
                                        "is read at this mode only, so a run that edits the model in another mode "
                                        "cannot read this record as the path it puts there (issue #200, review "
                                        "round 14, review round 20)."),
        "collected_on": model,
        "collected_on_named_by": ("the model object this run collected on. A record put on another model cannot "
                                  "authorize a write here, because the path it read is the path that model put, "
                                  "not the path this model puts (issue #200, review round 12)"),
        "probe_forwards_read": probe_forwards,
        "probe_state_put_back": {
            "read_at": ("the state the collection left is put before each side of the pair, so the two sides "
                        "answer against the same state, and put back after the batch's probe so the model the "
                        "caller sees after the collection carries the state the collection left: the random "
                        "state at each generator the host carries — the CPU generator, the CUDA devices, and the "
                        "MPS generator when the host has one — the registered buffers, and the attributes each "
                        "module carries in its own instance dict. The generators the state was read at are named "
                        "at `device_states_read_at`; a host that carries no generator for a device puts no state "
                        "for it, so the pair is read at the generators the host has (issue #200, review round 22, "
                        "review round 53). "
                        "A binding is put back by re-binding the name, and the contents of a container or a tensor "
                        "are put back at the object the model carries, so a module that holds the same object under "
                        "another name, or a reference to it, keeps that reference and not a copy the probe put in "
                        "its place. An object the run cannot read as contents it can put back at the object (a "
                        "submodule, or an object with no instance dict) is named as state the probe can leave, and "
                        "a module that answers an attribute through `__getattr__` has no instance dict entry for "
                        "the run to read. Such state is not read as put back, so the run does not probe the model: "
                        "the batch is named as skipped instead of read against state the collection did not leave. "
                        "A container's contents are read as the run's own copy, not as references it shares with "
                        "the model, so a nested object the model carries at another name keeps the object the "
                        "probe moved and is named at `nested_contents_read_at_two_names`. A nested part the run "
                        "read as its own pair is put back at that part's identity, not replaced by the copy, so a "
                        "reference the caller holds outside the container keeps the object the collection left, and "
                        "a part the probe removed is put back at the slot the run read it at instead of reached at "
                        "an index the container no longer carries, and a name the probe removed at a dict or at an "
                        "object is put back at that name. A module attribute the probe removed is put back at the "
                        "value the run read, and the contents the probe moved inside that value are put back at the "
                        "object, so such a name is read at `read_as_no_state_before_the_probe` and at "
                        "`contents_put_back_at_the_object` together, and a later side does not run against the state "
                        "an earlier side left. A buffer a forward registered after the "
                        "collection left has no state the run read at its name, so the run puts nothing there and "
                        "names it at `buffers_read_as_no_state_before_the_probe`, so a later side does not run "
                        "against a buffer an earlier side left. A buffer name a forward replaced with another "
                        "tensor is put back at the tensor object the run read at, and that name is read at "
                        "`buffers_put_back_at_the_object`, so the sharing the run read is not changed by the probe. "
                        "A state the run has no copy of — a lock, a file handle, or an object that carries one — is "
                        "named as unavailable at `read_as_unavailable`, is not read as a state the run puts, and "
                        "the pair is not run at that batch (issue #200, review round 21, review round 22, review "
                        "round 24, review round 39, review round 40, review round 42, review round 44, review "
                        "round 45, review round 46, review round 49, review round 50)."),
            "state_put_before_each_side": non_buffer_state["state_put_before_each_side"],
            "device_states_read_at": sorted(non_buffer_state["device_states_read_at"]),
            "bindings_put_back": sorted(non_buffer_state["bindings_put_back"]),
            "contents_put_back_at_the_object": sorted(non_buffer_state["contents_put_back_at_the_object"]),
            "read_as_not_put_back": sorted(non_buffer_state["read_as_not_put_back"]),
            "read_as_no_state_before_the_probe": sorted(non_buffer_state["read_as_no_state_before_the_probe"]),
            "buffers_read_as_no_state_before_the_probe": sorted(
                non_buffer_state["buffers_read_as_no_state_before_the_probe"]),
            "buffers_put_back_at_the_object": sorted(non_buffer_state["buffers_put_back_at_the_object"]),
            "answered_through_getattr": sorted(non_buffer_state["answered_through_getattr"]),
            "read_as_unavailable": sorted(non_buffer_state["read_as_unavailable"]),
            "aliases_read_at_the_same_object": sorted(
                ({"object": name, "also_read_at": sorted(others)}
                 for name, others in non_buffer_state["aliases_read_at_the_same_object"].items()),
                key=lambda entry: entry["object"]),
            "nested_contents_read_at_two_names": sorted(
                ({"object": name, "also_read_at": sorted(others)}
                 for name, others in non_buffer_state["nested_contents_read_at_two_names"].items()),
                key=lambda entry: entry["object"]),
            "probe_skipped_at_batches": non_buffer_state["probe_skipped_at_batches"],
            "probe_can_be_read_as_put_back": not (non_buffer_state["answered_through_getattr"]
                                                  or non_buffer_state["read_as_not_put_back"]
                                                  or non_buffer_state["read_as_unavailable"]),
            "named_by": ("the run read the state at the instance dict each module carries, not through "
                         "`__getattr__`, so a module that answers an attribute that way is not read as put back, "
                         "and the probe is not run on such a model. The reading names the models the run can read "
                         "as safely probed, and does not assume a model it cannot put back (issue #200, review "
                         "round 39, review round 40). A state the run has no copy of is named at "
                         "`read_as_unavailable`, is not read as a state the run can put back, and puts no value in "
                         "the record, so the equivalence is not named from it there (issue #200, review round 45)."),
        },
        "probe_named_by": ("the path between the module and the mean is read by putting a change on each stream's "
                           "output and reading what reaches the norm, at every token position of every batch the "
                           "run walked, at the batch whose output the probe reads, so no activation is held for "
                           "the batches already walked; the two sides of a pair are read at the mode the caller "
                           "put, with the same random state and the same buffers the collection left put before "
                           "each side so a stochastic layer answers the same draw on the two sides and a forward "
                           "that updates running statistics cannot run one side against the state the other side "
                           "left; the state and the buffers the collection left are put back after the batch's "
                           "probe, so the batches the run walks later continue from where the collection forward "
                           "left them, also when a forward fails, so a collection that raises here does not leave "
                           "the model carrying a buffer the failed probe moved, or the caller's random sequence at "
                           "the state the probe put; the contents are put back at the buffer objects the modules "
                           "carry, so a model that holds a reference to a buffer, or the same buffer under another "
                           "name, keeps that reference and not a copy the probe put in its place; the "
                           "equivalence is read only at that mode, so a run that uses the model in another mode "
                           "cannot read this record as the path it puts there (issue #200, review round 20). The "
                           "change is put at every block the run can interpret at once, so the pair "
                           "costs two forwards per perturbation per batch and not per block, and a block is read "
                           "as its own path only when every block the run walked before it answered as the mean "
                           "at the same positions; the change is scaled at the rounding the model's precision puts "
                           "at the row it is compared against, so a genuine mean at a low precision is not named "
                           "as undecided. A run that names `probe=False` reads no path and names no equivalence "
                           "(issue #200, review round 5, review round 6, review round 10, review round 12, review "
                           "round 13, review round 14, review round 15, review round 16, review round 19). The "
                           "record puts the aggregate the run read at every position and the position that decided "
                           "it; the per-position detail is put only when the caller names `keep_positions`, so a "
                           "run on a long prompt set does not hold a Python object per position per item per "
                           "perturbation per block (issue #200, review round 19)."
                           if prompt_set.prompts else "no prompt was collected, so the run put no probe"),
        "mixing_named_by": mixing_named_by,
    }


def _mean_for(block_entry: dict[str, Any], record: dict[str, Any] | None, hidden: int | None,
             model=None) -> dict[str, Any]:
    """`mean_reading` read with the record the run named (issue #200, review round 5, review round 12)."""
    observed, topology, named_by = _record_for(record, block_entry, model)
    mean = mean_reading(block_entry, observed, hidden, topology)
    if named_by:
        mean = {**mean, "record_named_by": named_by}
    return mean


def _record_for(record: dict[str, Any] | None, block_entry: dict[str, Any], model=None
               ) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """The reading the collector put for one block: the numbers it read at the forwards it walked, and the path the
    probe read (issue #200, review round 2, review round 5, review round 12). A call that names no record names no
    reading, so the equivalence is left undecided there instead of read from the name the block carries.

    The record is read as the reading of the model it was put on and of the modules it read there. A run that
    edits another model with the same path name, or a block whose norm or mixer is another module, cannot inherit
    the reading, and the record names that instead of authorizing the write.
    """
    if not record:
        return None, None, None
    for entry in record.get("mixing_named_by") or []:
        if entry.get("block") != block_entry["norm_path"]:
            continue
        if record.get("collected_on") is not None and model is not None and record["collected_on"] is not model:
            return None, None, ("the record was put on another model, so the path it read is not read as the path "
                                "this model puts, and the equivalence is not named from it here (issue #200, "
                                "review round 12)")
        if entry.get("norm_module") is not None and entry["norm_module"] is not block_entry["norm"]:
            return None, None, ("the record read another norm module at this path, so the row it read is not the "
                                "row this block hands on, and the equivalence is not named from it here (issue "
                                "#200, review round 12)")
        if entry.get("mixer_module") is not None and entry["mixer_module"] is not block_entry["mixer"]:
            return None, None, ("the record read another mixer module at this path, so the outputs it read are not "
                                "the outputs this block's mixer puts, and the equivalence is not named from it "
                                "here (issue #200, review round 12)")
        # The mode the run read the pair at is part of the reading: a stochastic path can answer differently at
        # another mode, so a record put at one mode does not authorize a write made at another (issue #200, review
        # round 20).
        # The mode the run read the pair at is part of the reading: a stochastic path can answer differently at
        # another mode, so a record put at one mode does not authorize a write made at another (issue #200, review
        # round 20). The module's own mode is read too, because a model can carry mixed modes (issue #200, review
        # round 21).
        mode = record.get("probe_read_at_mode")
        if mode is not None and mode != ("training" if getattr(model, "training", False) else "eval"):
            return None, None, (f"the record read the path at {mode} mode, and this call runs the model at "
                                f"{'training' if getattr(model, 'training', False) else 'eval'} mode, so the "
                                "equivalence is not read as the path this run puts and the write is not named from "
                                "it here (issue #200, review round 20)")
        norm_mode, mixer_mode = entry.get("norm_mode_read_at"), entry.get("mixer_mode_read_at")
        current_norm = "training" if block_entry["norm"].training else "eval"
        current_mixer = (("training" if block_entry["mixer"].training else "eval")
                         if block_entry["mixer"] is not None else None)
        if norm_mode is not None and norm_mode != current_norm:
            return None, None, (f"the run read the norm module at {norm_mode} mode and this call runs it at "
                                f"{current_norm} mode, so the path the record read is not read as the path this run "
                                "puts and the equivalence is not named from it here (issue #200, review round 21)")
        if mixer_mode is not None and mixer_mode != current_mixer:
            return None, None, (f"the run read the mixer module at {mixer_mode} mode and this call runs it at "
                                f"{current_mixer} mode, so the outputs the record read are not the outputs this run "
                                "puts and the equivalence is not named from it here (issue #200, review round 21)")
        # The tensors the path was built from are part of the path the record read: a parameter or a buffer moved
        # in place after the collection can make the same path answer differently, so a record that names the same
        # modules at the same modes does not name the numbers this call puts (issue #200, review round 25).
        now_modules = {name: module for name, module, _ in block_entry.get("path_modules", [])}
        for name, module, params_read, buffers_read in entry.get("path_state_read_at", []):
            now = now_modules.get(name)
            if now is None or now is not module:
                continue
            shown = name or "block itself"
            for kind, read_in, holder in (("parameter", params_read, lambda m: m._parameters),
                                          ("buffer", buffers_read, lambda m: m._buffers)):
                for tensor_name, (tensor_read, version_read) in read_in.items():
                    current = getattr(now, tensor_name, None) if kind == "parameter" else holder(now).get(tensor_name)
                    if current is None and tensor_read is None:
                        continue
                    if current is None:
                        return None, None, (f"the run read the block's {shown} {kind} {tensor_name} at version "
                                            f"{version_read}, and this call carries no {kind} at that name, so the "
                                            "numbers the path was built from are not the numbers this run puts and "
                                            "the equivalence is not named from it here (issue #200, review round 25)")
                    if current is not tensor_read:
                        named_read = (f"as nothing" if tensor_read is None else f"as another {kind}")
                        return None, None, (f"the run read the block's {shown} {kind} {tensor_name} "
                                            f"{named_read}, and this call carries a tensor at that name, so the "
                                            "numbers the path was built from are not the numbers this run puts "
                                            "and the equivalence is not named from it here (issue #200, review "
                                            "round 26)")
                    if version_read == NO_VERSION_COUNTER:
                        # A tensor made inside `torch.inference_mode()` answers no version, so the record names the
                        # number as nothing it can read there, and the equivalence is not named from it (issue
                        # #200, review round 25, review round 54).
                        return None, None, (f"the run read the block's {shown} {kind} {tensor_name} as a tensor that "
                                            "carries no version counter, so no number is read at it there and the "
                                            "equivalence is not named from the record (issue #200, review round 25, "
                                            "review round 54)")
                    current_version = version_of(current)
                    if current_version != version_read:
                        carried = ("no version counter" if current_version == NO_VERSION_COUNTER
                                   else f"version {current_version}")
                        return None, None, (f"the run read the block's {shown} {kind} {tensor_name} at version "
                                            f"{version_read} and this call carries it at {carried}, so the numbers "
                                            "the path was built from are not the numbers this run puts and the "
                                            "equivalence is not named from it here (issue #200, review round 25, "
                                            "review round 26, review round 54)")
                # The names the module carries at the collection are read before the tensors put at them: a
                # parameter or a buffer registered after the collection can decide which path the forward runs, so
                # a name the record put nothing for is not read as the path the record read (issue #200, review
                # round 25, review round 42, review round 48, review round 51).
                carried = sorted(key for key, value in holder(now).items()
                                 if key not in read_in and value is not None)
                if carried:
                    return None, None, (f"the run read the block's {shown} {kind} names {sorted(read_in)}, and "
                                        f"this call carries {carried} as well, so a name the record put no value "
                                        "for can decide which path the forward runs, and the equivalence is not "
                                        "named from the record here (issue #200, review round 25, review round 42, "
                                        "review round 48, review round 51)")
            # The same reading is made at the submodules the module carries: a child registered after the
            # collection is a name the record put nothing for, so the path this call runs is not the path the
            # record read (issue #200, review round 23, review round 51).
            children_read = (entry.get("path_children_read_at") or {}).get(name)
            if children_read is not None:
                carried = sorted(key for key in now._modules if key not in children_read)
                if carried:
                    return None, None, (f"the run read the block's {shown} submodule names {children_read}, and "
                                        f"this call carries {carried} as well, so a name the record put no value "
                                        "for can decide which path the forward runs, and the equivalence is not "
                                        "named from the record here (issue #200, review round 23, review round 51)")
        # A Python attribute can decide which path the forward runs, so the state the record read at the path is
        # not only the modules, the modes, the parameters and the buffers: a flag the model moved after the
        # collection can make the same path answer as a nonlinear operation, and the equivalence is not read from
        # the record there (issue #200, review round 25, review round 42).
        # A state the run has no copy of puts no value in the record, so the equivalence is not named from it
        # there: the call reads the record as one that names nothing for that attribute (issue #200, review round
        # 42, review round 45).
        for name, unavailable in (entry.get("path_attributes_read_as_unavailable") or {}).items():
            for attribute in unavailable:
                shown = name or "the block itself"
                return None, None, (f"the run read {shown}'s attribute {attribute} as a state it cannot copy, so "
                                    "the record puts no value for it and the equivalence is not named from it here "
                                    "(issue #200, review round 42, review round 45)")
        not_read = object()
        for name, read_attributes in (entry.get("path_attributes_read_at") or {}).items():
            now = now_modules.get(name)
            if now is None:
                continue
            shown = name or "the block itself"
            # The names the module carries are read before the values it carries at them: an optional attribute the
            # record put no value for can decide which path the forward runs, so a name that appeared after the
            # collection is not read as the path the record read (issue #200, review round 42, review round 48).
            carried = sorted(key for key in now.__dict__
                             if key not in MODULE_INTERNAL_NAMES and key not in read_attributes)
            if carried:
                return None, None, (f"the run read {shown}'s attribute names {sorted(read_attributes)}, and this "
                                    f"call carries {carried} as well, so a name the record put no value for can "
                                    "decide which path the forward runs, and the equivalence is not named from the "
                                    "record here (issue #200, review round 42, review round 48)")
            for attribute, value_read in read_attributes.items():
                if value_read is CANNOT_BE_COPIED:
                    # The record put no value for this attribute, so there is nothing to compare (issue #200,
                    # review round 45).
                    continue
                current = getattr(now, attribute, not_read)
                if current is not_read:
                    return None, None, (f"the run read {shown}'s attribute {attribute} at "
                                        f"{value_read}, and this call carries nothing at that name, so the path the "
                                        "record read is not read as the path this run puts and the equivalence is "
                                        "not named from it here (issue #200, review round 25, review round 42)")
                if isinstance(value_read, (torch.Tensor, list, dict, set)) or hasattr(value_read, "__dict__"):
                    # The value the run read is compared part by part: a container that holds a tensor puts an
                    # answer the run cannot read as one value, and a custom object is read at the state its own
                    # dict carries, not at the copy's identity (issue #200, review round 42, review round 43).
                    same = not contents_differ(current, value_read)
                else:
                    same = current is value_read
                    if not same:
                        try:
                            same = bool(current == value_read)
                        except Exception:
                            same = False
                if not same:
                    return None, None, (f"the run read {shown}'s attribute {attribute} at "
                                        f"{value_read}, and this call carries {current} there, so the path the "
                                        "record read is not read as the path this run puts and the equivalence is "
                                        "not named from it here (issue #200, review round 25, review round 42)")
        # The record read the modes of every module on the path it walked, not only the mixer and the input norm:
        # a dropout or a normalization module between the mixer and the block's answer can behave differently at
        # another mode, so a reading taken there does not name the path this call runs (issue #200, review round
        # 21, review round 23).
        now = {name: module for name, module, _ in block_entry.get("path_modules", [])}
        for name, module, mode_read in entry.get("path_modes_read_at", []):
            current = now.get(name)
            if current is None:
                return None, None, (f"the run read the block's {name or 'block itself'} at {mode_read} mode, and "
                                    "this call carries no module at that name on the path, so the path the record "
                                    "read is not the path this run puts and the equivalence is not named from it "
                                    "here (issue #200, review round 21, review round 23)")
            if current is not module:
                return None, None, (f"the run read the block's {name or 'block itself'} as another module, so the "
                                    "path the record read is not the path this run puts and the equivalence is not "
                                    "named from it here (issue #200, review round 21, review round 23)")
            if mode_read != ("training" if current.training else "eval"):
                return None, None, (f"the run read the block's {name or 'block itself'} at {mode_read} mode and "
                                    f"this call runs it at {'training' if current.training else 'eval'} mode, so "
                                    "the path the record read is not read as the path this run puts and the "
                                    "equivalence is not named from it here (issue #200, review round 21, review "
                                    "round 23)")
        return entry.get("observed_at_the_forward"), entry.get("path_read_at_the_probe"), None
    return None, None, None


def _rows_by_block(model, blocks: list[dict[str, Any]], direction: torch.Tensor,
                   record: dict[str, Any] | None = None
                   ) -> tuple[dict[int, torch.Tensor], str | None]:
    """Which row each block projects, read in the order the collector put the rows (issue #44, issue #200, review
    round 2).

    The collector's rows are the embedding row plus one row per block it read, and the blocks it read are not the
    blocks the model holds, so a row is mapped by the order the entries came in and not by the layer number. A
    direction that carries the collector's whole shape is read with its first row as the embedding row only when the
    run names the record that put it: one more row than the blocks is also the shape of a wider basis, and a basis
    is not read as the embedding row from its count alone. This hook projects at the row each block's input norm is
    handed, so the embedding row is not projected here, and the reading names that. A wider basis is not read as one
    row for every block without the run naming which row each block takes.
    """
    # The rows the record put are the blocks it read: a block whose named input norm ran no times put no row, so
    # the order the mapping reads is the order the record put rows in, not the order the model holds blocks in. An
    # explicit empty mapping is preserved, so a record that read no block hook nothing on those blocks (issue #44,
    # issue #200, review round 2, review round 33, review round 35).
    put_by = (record.get("rows_put_by") if record is not None else None)
    if put_by is None:
        put_by = [(entry["index"], entry["norm_path"]) for entry in blocks]
    if direction.dim() == 1:
        # A single row shared by every block is read at the blocks the record put rows for: a block the run never
        # read has no row here, so the projection is not put on it (issue #44, issue #200, review round 35).
        return ({index: direction for index, _ in put_by}, None)
    rows = int(direction.shape[0])
    if rows == len(put_by):
        return {index: direction[position] for position, (index, _) in enumerate(put_by)}, None
    named_blocks = [entry["index"] for entry in blocks]
    embedding_named = record is not None and _embedding_module(model) is not None
    # The collector's rows are the embedding row plus one row per block it read, so the embedding mapping is read
    # before the row count is read as one row per block: a direction taken from the collector's own output has this
    # shape when a block put no row, and that block is named as putting no row here, not as a row the run cannot
    # place (issue #44, issue #200, review round 2, review round 31, review round 37).
    if rows == len(put_by) + 1 and embedding_named and record.get("embedding_row_put"):
        return ({index: direction[position + 1] for position, (index, _) in enumerate(put_by)},
                "row 0 is the embedding row the collector put, read before any block ran. This hook reads the "
                "projection at the row each block's input norm is handed, so that row is not projected here, and "
                "the run names it as the row the model put the streams from (issue #200, review round 2, "
                "review round 37)")
    if rows == len(named_blocks) and len(put_by) != len(named_blocks):
        skipped = [path for index, path in [(entry["index"], entry["norm_path"]) for entry in blocks]
                   if index not in {index for index, _ in put_by}]
        message = (f"the direction carries {rows} rows for {len(named_blocks)} blocks, but the record put "
                   f"rows for {len(put_by)} blocks and named {', '.join(skipped)} as putting no row, so the "
                   "run cannot read which row those blocks project")
        if embedding_named and not record.get("embedding_row_put"):
            message += (". The record named an embedding module but put no row from it, so row 0 is not read as "
                        "the embedding row here either")
        raise ValueError(message + " (issue #44, issue #200, review round 2, review round 33, review round 37)")
    if rows == len(put_by) + 1 and embedding_named and not record.get("embedding_row_put"):
        raise ValueError(f"the direction carries {rows} rows for {len(put_by)} blocks. The record named an "
                         "embedding module but put no row from it, because that module answered with the streams "
                         "separate, so row 0 is not read as the embedding row here and the run cannot read which "
                         "row each block projects (issue #200, review round 2, review round 31, review round 32)")
    raise ValueError(f"the direction carries {rows} rows for {len(put_by)} blocks the record put rows for, so the "
                     "run cannot read which row each block projects. The collector gives one row per block it read; "
                     "a basis has to name the row per block (issue #44, issue #200, review round 1, review round 2, "
                     "review round 33)")


def _alphas_read_on(alphas: dict[int, float], blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Which block each alpha key was read as, and which keys name no block this mode read (issue #200, review
    round 11). The key is read as the block index the record carries, the position `block_inputs` put in the
    decoder block list; the order the collected blocks came in is another reading, and the two are the same only
    when no block was skipped. A key that names a block the mode skipped carries no row here, so the run cannot
    read it as an alpha it applied, and it is named as nothing rather than as a change that wrote nothing.
    """
    read_on = {int(key): next((entry["norm_path"] for entry in blocks if entry["index"] == int(key)), None)
               for key in alphas}
    return {
        "alphas_read_on": read_on,
        "alphas_named_no_block": [key for key, value in read_on.items() if value is None],
        "alpha_key_read_as": ("the key is read as the block index the record carries, not as the order the "
                              "collected blocks came in. A key that names a block this mode skipped carries no "
                              "row, so it is named as an alpha the run did not apply (issue #200, review round 11)"),
    }


def block_input_hook(model, direction: torch.Tensor, alphas: dict[int, float], *,
                     record: dict[str, Any] | None = None,
                     ballast_protection: dict[str, Any] | None = None):
    """The projection at the row each block's input norm reads (issue #200).

    `alphas` is keyed by the block index the record carries: the position in the decoder block list that
    `block_inputs` put. The order the collected blocks came in is another reading, and the two are the same only
    when no block was skipped; a block that puts no input norm carries no row here, so an alpha keyed on it is not
    read as an alpha the run applied (issue #200, review round 11). The hook is the intervention at this position;
    it is the same as the weight edit on the module that put the row only under the condition `mean_reading` names,
    and that condition is named from the record `collect_block_inputs` put when the run passes one (issue #200,
    review round 2, review round 11).
    """
    blocks = block_inputs(model)
    if not blocks:
        raise ValueError("the model puts no input norm on its decoder blocks, so this mode has no position to read "
                         "(issue #200)")
    hidden, _ = hidden_size_from(getattr(model, "config", None))
    rows_by_block, embedding_row_named = _rows_by_block(model, blocks, direction, record)
    effective_alphas = dict(alphas)
    ballast_meta: dict[str, Any] | None = None
    if ballast_protection is not None:
        effective_alphas, rows_by_block, ballast_meta = _apply_ballast_protection_to_block_rows(
            blocks, effective_alphas, rows_by_block, ballast_protection
        )
    # A block the hook never projects has no reading at this position, so its row is not checked here: a direction
    # that carries a zero row for a block outside `alphas`, or for a block assigned alpha zero, is read as nothing
    # put at that block, not as a row the run has to project (issue #200, review round 10).
    unit = {}
    for index, row in rows_by_block.items():
        alpha = effective_alphas.get(index)
        if alpha is None or float(alpha) == 0.0:
            continue
        norm = float(row.norm())
        if norm == 0.0:
            raise ValueError(f"the row the run handed for block {index} carries no norm, so the projection at this "
                             "position writes nothing (issue #97, issue #200, review round 10)")
        # The width is read at this point too: a row that carries one number is broadcast over the hidden width by
        # the projection, so the hook applies a different transformation than the direction the run named, and a
        # row of another width fails only at a later forward. The rows are read before any hook is put on the
        # model (issue #97, issue #200, review round 10, review round 19, review round 29).
        if hidden is not None and int(row.shape[0]) != int(hidden):
            raise ValueError(f"the row the run handed for block {index} puts {row.shape[0]} numbers, not the "
                             f"{hidden} the model names as its row width, so the projection cannot be read there. "
                             "The rows are read before any hook is put on the model, so no hook was registered "
                             "here (issue #97, issue #200, review round 10, review round 19, review round 29)")
        unit[index] = row / norm
    handles = []
    # The index is bound to each hook, not written onto the module: a model that shares one input norm between two
    # blocks runs that module once, and an attribute on it names only the last block that registered (issue #200,
    # review round 13). A shared module cannot be read as the position of one block, so the run names the sharing
    # instead of putting one projection for two blocks.
    shared = {}
    for entry in blocks:
        shared.setdefault(id(entry["norm"]), []).append(entry["index"])
    if any(len(indexes) > 1 for indexes in shared.values()):
        raise ValueError("two blocks share one input norm module, so the run cannot say which block the hook acted "
                         "for at that position, and the projection is not read as the intervention at each block "
                         "(issue #200, review round 13)")

    def make_project(index):
        def project(module, args, kwargs):
            # The projection is read and put at the slot the caller handed the norm, in either argument form: a
            # block that calls its norm with the input as a keyword would otherwise run the projection on nothing
            # while the record names the block as projected (issue #200, review round 1, review round 46).
            x, slot = the_input_argument(module, args, kwargs)
            if x is None:
                return
            alpha = effective_alphas.get(index)
            if alpha is None or float(alpha) == 0.0:
                return
            # The row is read as a unit vector, so the change is the component along it and not the magnitude of
            # the vector the caller handed: both factors are read under the same unit row. The projection runs on
            # the dtype the block hands its input in, so the row is put in that dtype here (issue #97, #204, #200,
            # review round 1).
            r_hat = unit[index].to(x.device).to(x.dtype)
            component = (x * r_hat).sum(dim=-1, keepdim=True)
            return put_input_at_the_slot(args, kwargs, x - float(alpha) * component * r_hat, slot)
        return project

    # A block the record put no row from has no reading at this position, so no hook is put on its norm: a norm
    # that runs on a later input has no row the run read there, and the run names the block as not read instead of
    # failing on the mapping (issue #200, review round 34).
    no_row_blocks = [entry for entry in blocks if entry["index"] in effective_alphas and entry["index"] not in rows_by_block]
    for entry in blocks:
        if entry["index"] in unit:
            handles.append(entry["norm"].register_forward_pre_hook(
                make_project(entry["index"]), with_kwargs=True))

    class BlockInputHook:
        def __init__(self, handles, blocks, unit, embedding_row_named, no_row_blocks):
            self._handles = handles
            self.blocks = blocks
            self.unit_rows = unit
            self.embedding_row_named = embedding_row_named
            self.requested_blocks_the_record_put_no_row_from = [entry["norm_path"] for entry in no_row_blocks]

        def remove(self) -> None:
            for handle in self._handles:
                handle.remove()

        def record(self) -> dict[str, Any]:
            per_block = [{"block": entry["norm_path"],
                          "alpha_named": float(alphas.get(entry["index"], 0.0)),
                          "mean": _mean_for(entry, record, hidden, model),
                          "injection": injection_reading(entry)} for entry in blocks]
            undecided = [entry for entry in per_block if entry["mean"]["projection_commutes_with_the_mean"] is None]
            decided = [entry for entry in per_block if entry["mean"]["projection_commutes_with_the_mean"] is not None]
            return {
                "read_at": "the row each block's input norm is handed, at inference time only (issue #200)",
                "weights_written": False,
                # A block whose equivalence cannot be established is not read as an equivalence the model has, so
                # the aggregate names nothing when any block is undecided (issue #200, review round 1).
                "same_as_the_weight_edit": (None if undecided else
                                            (all(entry["mean"]["projection_commutes_with_the_mean"]
                                                 for entry in decided) if decided else None)),
                "undecided_blocks": [entry["block"] for entry in undecided],
                "embedding_row": self.embedding_row_named,
                "projected_at": [entry["norm_path"] for entry in self.blocks if entry["index"] in self.unit_rows],
                "requested_blocks_the_record_put_no_row_from": self.requested_blocks_the_record_put_no_row_from,
                **_alphas_read_on(effective_alphas, self.blocks),
                **({"mhc_ballast_protection": ballast_meta} if ballast_meta is not None else {}),
                "by_block": per_block,
            }

    return BlockInputHook(handles, blocks, unit, embedding_row_named, no_row_blocks)


def block_input_edit_targets(model, moe_experts: str = "shared", *,
                             record: dict[str, Any] | None = None) -> dict[str, Any]:
    """The modules the weight edit writes for a run that read its direction at this position (issue #200).

    The target is the module the block puts the streams through to make the row this mode reads, so the edit and
    the hook act at the same position. `find_edit_modules` resolves the sublayers under the same rule it uses
    elsewhere, read with this mode named so a multi-stream model is not refused here: the refusal is the reading
    that the direction was decided on one stream while the model keeps several (issue #135).

    The equivalence is named from the record a run that read a forward put. A call that names none leaves each
    block undecided, because the name a block carries for its mixer is not a reading that the row is the mean this
    block takes (issue #200, review round 2). `apply_block_input_edit` writes the weights this record names.
    """
    blocks = block_inputs(model)
    if not blocks:
        raise ValueError("the model puts no input norm on its decoder blocks, so this mode has no position to read "
                         "(issue #200)")
    editable = find_edit_modules(model, moe_experts=moe_experts, targets="out", mhc_block_input=True)
    decoder_path, _ = text_decoder_layers(model)
    per_block = []
    hidden, hidden_named_by = hidden_size_from(getattr(model, "config", None))
    for entry in blocks:
        module_name = (f"{decoder_path}.{entry['index']}.{entry['mixer_name']}"
                       if decoder_path and entry["mixer_name"] else None)
        # The row this mode reads is the hidden width the direction carries, so the sub-blocks are read at that
        # width. A module that puts no width the run can read, or a width that is not a multiple of it, cannot be
        # read as the side that put the row (issue #144, issue #200, review round 1, review round 2).
        slices = _stream_slices(entry, hidden)
        per_block.append({
            "block": entry["norm_path"],
            "edit_target": module_name,
            "edit_form": ("the rank-1 change is applied to each stream's sub-block of the module's weight, "
                          "because the row this mode reads is the mean of the module's outputs read per stream. "
                          "Reading the whole weight as one matrix would project the concatenated streams, which "
                          "is another intervention (issue #200, issue #132, review round 1)"),
            "stream_slices": ([[stream * int(hidden), (stream + 1) * int(hidden)] for stream in range(slices)]
                              if slices and hidden else None),
            "row_width_named_by": (hidden_named_by if hidden else
                                   "the config put no hidden width, so the row this mode reads cannot be named "
                                   "(issue #209, issue #144, issue #200)"),
            "target_named_by": ("the module the block puts the streams through, so the edit writes the row the hook "
                                "read (issue #200)" if module_name else
                                "no module the run can name: the block put the row without a module the edit can "
                                "write (issue #200)"),
            "mean": _mean_for(entry, record, hidden, model),
            "injection": injection_reading(entry),
        })
    # A block whose equivalence cannot be established is not read as an equivalence the model has, so the
    # aggregate names nothing when any block is undecided (issue #200, review round 1).
    undecided = [entry for entry in per_block if entry["mean"]["projection_commutes_with_the_mean"] is None]
    decided = [entry for entry in per_block if entry["mean"]["projection_commutes_with_the_mean"] is not None]
    return {
        "read_at": "the row each block's input norm reads, as `collect_block_inputs` put it (issue #200)",
        "editable": editable,
        "same_intervention_as_the_hook_at_the_block_input": (
            None if undecided else (all(entry["mean"]["projection_commutes_with_the_mean"]
                                        for entry in decided) if decided else None)),
        "undecided_blocks": [entry["block"] for entry in undecided],
        "named_by": ("the projection at this position is read as the weight edit on the module that put the row, "
                     "and not as the weight edit on the sublayer, because the block's input norm sits between them "
                     "and is not linear. A block that takes the row through a path it puts, or that puts a norm on "
                     "each stream, is read apart even there (issue #200)"),
        "by_block": per_block,
    }


@torch.no_grad()
def apply_block_input_edit(model, direction: torch.Tensor, alphas: dict[int, float], *,
                           record: dict[str, Any] | None = None, moe_experts: str = "shared",
                           ballast_protection: dict[str, Any] | None = None) -> dict[str, Any]:
    """The weight edit that acts at the row each block's input norm reads (issue #200, review round 2).

    The hook projects at the row, so the weight version writes the change on the module that put that row. The
    module's output is read as the streams stacked, so the rank-1 change is applied to each stream's sub-block: the
    mean of the projected outputs is the projected mean, and that is the reading `mean_reading` names when the run
    read the mixing at a forward. A block the run cannot read that way is not written, because writing it is another
    intervention, and the record names which blocks were written and which it left.
    """
    blocks = block_inputs(model)
    if not blocks:
        raise ValueError("the model puts no input norm on its decoder blocks, so this mode has no position to read "
                         "(issue #200)")
    hidden, hidden_named_by = hidden_size_from(getattr(model, "config", None))
    rows_by_block, embedding_row_named = _rows_by_block(model, blocks, direction, record)
    effective_alphas = dict(alphas)
    ballast_meta: dict[str, Any] | None = None
    if ballast_protection is not None:
        effective_alphas, rows_by_block, ballast_meta = _apply_ballast_protection_to_block_rows(
            blocks, effective_alphas, rows_by_block, ballast_protection
        )
    editable = find_edit_modules(model, moe_experts=moe_experts, targets="out", mhc_block_input=True)
    decoder_path, _ = text_decoder_layers(model)
    # The rank-1 change is written once per block the run asked for, so a module that two blocks share is written
    # twice: that is not the change the run read at either block alone, and the run names the sharing instead of
    # writing it (issue #200, review round 13).
    shared_mixers = {}
    for entry in blocks:
        if entry["mixer"] is not None:
            shared_mixers.setdefault(id(entry["mixer"]), []).append(entry["index"])
    if any(len(indexes) > 1 for indexes in shared_mixers.values()):
        raise ValueError("two blocks share one mixer module, so writing it for each block applies the change "
                         "twice, and the edit is not read as the intervention the hook makes at either block "
                         "(issue #200, review round 13)")
    # Distinct modules can carry the same weight or bias tensor. Writing one block writes the tensor both answers
    # with, so a block the call did not ask for can be changed by the edit, and the run names the sharing before
    # it writes anything (issue #200, review round 13, review round 27).
    shared_tensors: dict[tuple[str, int], list[int]] = {}
    for entry in blocks:
        mixer = entry["mixer"]
        if mixer is None:
            continue
        for kind in ("weight", "bias"):
            tensor = getattr(mixer, kind, None)
            if isinstance(tensor, torch.Tensor):
                shared_tensors.setdefault((kind, id(tensor)), []).append(entry["index"])
    shared = sorted([(kind, tuple(indexes)) for (kind, _), indexes in shared_tensors.items() if len(indexes) > 1])
    if shared:
        detail = "; ".join(f"{kind} shared by blocks {', '.join(str(i) for i in indexes)}" for kind, indexes in shared)
        raise ValueError(f"two blocks answer with the same tensor ({detail}), so the change is written once and "
                         "reaches both: a block the call did not ask for is changed by this edit, and the edit is "
                         "not read as the intervention the hook makes at either block alone, so no block was "
                         "written here (issue #200, review round 13, review round 27)")
    written, left = [], []
    # Every row the run asked for is read before any weight is written: a call that raises on a later block would
    # leave the earlier blocks already mutated, so the model would carry an edit the record never named. The rows
    # for blocks outside `alphas`, or with alpha zero, are not read here because the edit writes nothing at those
    # blocks (issue #97, issue #200, review round 10).
    requested_entries = [entry for entry in blocks
                         if effective_alphas.get(entry["index"]) is not None
                         and float(effective_alphas[entry["index"]]) != 0.0]
    # The same tensor can be carried by a module outside the blocks this mode read. Writing the block's mixer
    # writes that module's answer too, and the hook at the row does not change it, so the run names the sharing
    # before it writes anything (issue #200, review round 13, review round 27, review round 28).
    carriers: dict[int, list[tuple[str, nn.Module]]] = {}
    for path, module in model.named_modules():
        for param_name, tensor in module.named_parameters(recurse=False):
            if isinstance(tensor, torch.Tensor):
                carriers.setdefault(id(tensor), []).append((f"{path or 'the model'}.{param_name}", module))
    for entry in requested_entries:
        mixer = entry["mixer"]
        if mixer is None:
            continue
        for kind in ("weight", "bias"):
            tensor = getattr(mixer, kind, None)
            if not isinstance(tensor, torch.Tensor):
                continue
            others = [where for where, holder in carriers.get(id(tensor), []) if holder is not mixer]
            if others:
                raise ValueError(f"the tensor the edit writes for block {entry['index']} ({kind}) is carried by "
                                 f"{', '.join(sorted(others))} as well, so writing it changes what that module "
                                 "answers with, which the hook at the row does not change. The rows are read "
                                 "before any weight, so no block was written here (issue #200, review round 13, "
                                 "review round 27, review round 28)")

    # A requested block that the record put no row from has no reading at this position: the projection cannot be
    # read for it, so the call names it as unwritten instead of failing on the mapping (issue #200, review round 8,
    # review round 34).
    unit_rows = {}
    no_row_requested = []
    for entry in requested_entries:
        if entry["index"] not in rows_by_block:
            no_row_requested.append(entry)
            continue
        row = rows_by_block[entry["index"]]
        norm = float(row.norm())
        if norm == 0.0:
            raise ValueError(f"the row the run handed for block {entry['index']} carries no norm, so the weight edit "
                             "at this position writes nothing. The rows are read before any weight, so no block "
                             "was written here (issue #97, issue #200, review round 10)")
        # The width is read at this point too: a row that carries the wrong width is not a row the projection can
        # be read as writing, and the call has to say so before it mutated an earlier block (issue #200, review
        # round 19).
        if hidden is not None and int(row.shape[0]) != int(hidden):
            raise ValueError(f"the row the run handed for block {entry['index']} puts {row.shape[0]} numbers, not "
                             f"the {hidden} the model names as its row width, so the projection cannot be read "
                             "there. The rows are read before any weight, so no block was written here (issue #200, "
                             "review round 19)")
        unit_rows[entry["index"]] = row / norm

    for entry in blocks:
        alpha = effective_alphas.get(entry["index"])
        if alpha is None or float(alpha) == 0.0:
            continue
        module_name = (f"{decoder_path}.{entry['index']}.{entry['mixer_name']}"
                       if decoder_path and entry["mixer_name"] else None)
        if entry in no_row_requested:
            left.append({"block": entry["norm_path"],
                         "module": module_name,
                         "named_by": ("the record put no row from this block, because its named input norm ran no "
                                      "times at the forwards the collection walked, so the projection cannot be "
                                      "read at this position and nothing was written here (issue #200, review "
                                      "round 8, review round 34)"),
                         "mean": _mean_for(entry, record, hidden, model)})
            continue
        unit_row = unit_rows[entry["index"]]
        slices = _stream_slices(entry, hidden)
        mean = _mean_for(entry, record, hidden, model)
        if not isinstance(entry["mixer"], nn.Linear) or not slices:
            left.append({"block": entry["norm_path"],
                         "module": module_name,
                         "named_by": ("the run reads the rank-1 change only on a linear module whose output can be "
                                      "read as the streams stacked at the row width. This block names a module the "
                                      "run cannot read that way, so nothing was written here and the record does not "
                                      "read it as the intervention the hook makes (issue #144, issue #200, review "
                                      "round 2)"),
                         "mean": mean})
            continue
        # Writing a block the run cannot read as the same intervention mutates weights the record does not name, so
        # an undecided or a read-apart block is left as it is (issue #200, review round 3).
        if mean["projection_commutes_with_the_mean"] is not True:
            left.append({"block": entry["norm_path"],
                         "module": module_name,
                         "named_by": ("the run writes only a block whose mixing it read at a forward. This block's "
                                      "equivalence is not named as the same intervention, so its weights were left "
                                      "as they are and the record names the writing here as another intervention "
                                      "(issue #200, review round 3)"),
                         "mean": mean})
            continue
        bias_written = False
        for stream in range(slices):
            sub = entry["mixer"].weight[stream * int(hidden):(stream + 1) * int(hidden), :]
            # The row the collector put is read on the CPU, while the weight can sit on a card, so the row is moved
            # to the side the weight is on before the arithmetic (issue #118, issue #200, review round 3).
            r = unit_row.to(sub.device)
            sub.copy_(project_out_rows(sub, r, float(alpha)))
            bias = getattr(entry["mixer"], "bias", None)
            if bias is not None:
                # The bias is part of the module's output, so the same projection is read on each stream's side of
                # it; leaving it whole puts a component the hook does not take out (issue #200, review round 3).
                part = bias[stream * int(hidden):(stream + 1) * int(hidden)]
                br = r.to(part.dtype)
                part.copy_(part - float(alpha) * float(br @ part) * br)
                bias_written = True
        written.append({"block": entry["norm_path"],
                        "module": module_name,
                        "stream_slices": [[stream * int(hidden), (stream + 1) * int(hidden)]
                                          for stream in range(slices)],
                        "row_width_named_by": hidden_named_by,
                        "alpha_named": float(alpha),
                        "bias_written": bias_written,
                        "mean": mean})
    # The aggregate is read over the blocks the run asked for, not over the blocks this call wrote: a requested
    # block that was left unwritten does not stand for the edit the hook makes, so an edit that skipped it is not
    # read as the same intervention (issue #200, review round 5).
    requested = written + left
    undecided = [entry for entry in requested if entry["mean"]["projection_commutes_with_the_mean"] is None]
    decided = [entry for entry in requested if entry["mean"]["projection_commutes_with_the_mean"] is not None]
    # A block the run asked for but this call could not write is not read as an intervention the edit made, even
    # when the record can name its equivalence: the aggregate says nothing while a requested block was left
    # unwritten (issue #200, review round 8).
    excluded_by_prot = (
        [entry["norm_path"] for entry in blocks
         if int(entry["index"]) in set((ballast_meta or {}).get("excluded_layers") or ())
         and alphas.get(entry["index"]) is not None and float(alphas[entry["index"]]) != 0.0]
        if ballast_meta is not None else []
    )
    return {
        "read_at": "the row each block's input norm reads, written on the module that put it (issue #200)",
        "weights_written": bool(written),
        "same_intervention_as_the_hook_at_the_block_input": (
            None if (undecided or left or excluded_by_prot) else (
                all(entry["mean"]["projection_commutes_with_the_mean"] for entry in decided) if decided else None
            )
        ),
        "undecided_blocks": [entry["block"] for entry in undecided],
        "unwritten_requested_blocks": [entry["block"] for entry in left] + excluded_by_prot,
        **_alphas_read_on(effective_alphas, blocks),
        **({"mhc_ballast_protection": ballast_meta} if ballast_meta is not None else {}),
        "written": written,
        "left_unwritten": left,
        "embedding_row": embedding_row_named,
        "named_by": ("the rank-1 change is applied to each stream's sub-block, because the row this mode reads is "
                     "the mean of the module's outputs read per stream. Reading the whole weight as one matrix "
                     "would project the concatenated streams, which is another intervention (issue #132, issue "
                     "#200)"),
    }


# ---------------------------------------------------------------------------
# Ballast stream constant protection & gate/write nullspace constraints
# (Wu et al., 2026, arXiv:2612.18878, issue #1405)
# ---------------------------------------------------------------------------


def _normalize_gw_seq(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, (torch.Tensor, nn.Module)):
        return [raw]
    return list(raw)


def _apply_ballast_protection_to_block_rows(
    blocks: list[dict[str, Any]],
    alphas: dict[int, float],
    rows_by_block: dict[int, torch.Tensor],
    ballast_protection: dict[str, Any],
) -> tuple[dict[int, float], dict[int, torch.Tensor], dict[str, Any]]:
    """Apply mHC ballast layer exclusions and constant + gate/write nullspace projection to per-block rows (#1405)."""
    if not isinstance(ballast_protection, dict):
        raise ValueError("ballast_protection must be a dict or None (issue #1405)")
    raw_early = ballast_protection.get("protect_early_layers", 0)
    if raw_early is None:
        raw_early = 0
    if isinstance(raw_early, bool) or not isinstance(raw_early, int) or raw_early < 0:
        raise ValueError(f"protect_early_layers must be a non-negative int, got {raw_early!r} (issue #1405)")
    protect_early = int(raw_early)
    min_ret = float(ballast_protection.get("min_retention", DEFAULT_MHC_MIN_RETENTION))
    allow_unprotected = bool(ballast_protection.get("allow_unprotected_layers", False))
    raw_excl = {int(l) for l in (ballast_protection.get("exclude_layers") or ())}
    negligible_excl = {int(l) for l in (ballast_protection.get("negligible_write_layers") or ())}
    block_indices = {int(entry["index"]) for entry in blocks}
    early_excl = {idx for idx in block_indices if idx < protect_early}
    combined_excl = sorted(raw_excl | early_excl | negligible_excl)

    eff_alphas = dict(alphas)
    for idx in combined_excl:
        if idx in eff_alphas:
            eff_alphas[idx] = 0.0

    consts_map = ballast_protection.get("constants_by_layer") or {}
    gw_map = ballast_protection.get("gate_write_by_layer") or {}
    basis_map = ballast_protection.get("protected_basis_by_layer") or {}
    global_consts = ballast_protection.get("constants")
    global_gw = ballast_protection.get("gate_write_matrices")
    global_basis = ballast_protection.get("protected_basis")

    projected_rows = dict(rows_by_block)
    by_block_meta: dict[int, dict[str, Any]] = {}
    unprotected_active: list[int] = []
    missing_const_active: list[int] = []
    missing_gw_active: list[int] = []
    require_consts = bool(ballast_protection.get("require_constants", True))
    require_gw = bool(ballast_protection.get("require_gate_write", False))
    for entry in blocks:
        idx = int(entry["index"])
        alpha = eff_alphas.get(idx)
        if alpha is None or float(alpha) == 0.0 or idx not in projected_rows:
            continue
        l_const = consts_map.get(idx, consts_map.get(str(idx), global_consts))
        l_gw = _normalize_gw_seq(gw_map.get(idx, gw_map.get(str(idx), global_gw)))
        l_basis = basis_map.get(idx, basis_map.get(str(idx), global_basis))
        if l_const is None and not l_gw and l_basis is None:
            unprotected_active.append(idx)
            continue
        if require_consts and l_const is None and l_basis is None:
            missing_const_active.append(idx)
        # Block-input edits use each block's OWN entry gate/write matrices (including the final block), so
        # there is no final-layer exemption when require_gate_write=True (PR #1425 Codex P2).
        if require_gw and not l_gw and l_basis is None:
            missing_gw_active.append(idx)
        proj, rep = project_direction_to_protected_nullspace(
            projected_rows[idx],
            constants=l_const,
            gate_write_matrices=l_gw,
            protected_basis=l_basis,
            min_retention=min_ret,
            normalize=True,
        )
        projected_rows[idx] = proj
        by_block_meta[idx] = rep

    if unprotected_active and not allow_unprotected:
        raise ValueError(
            f"ballast_protection missing protection data for active block(s) {unprotected_active}; "
            "exclude those blocks, supply full diagnostics, or pass allow_unprotected_layers=True (issue #1405)"
        )
    if missing_const_active and not allow_unprotected:
        raise ValueError(
            f"ballast_protection missing stream constants for active block(s) {missing_const_active} with "
            "require_constants=True; supply stream constant diagnostics or pass require_constants=False / "
            "allow_unprotected_layers=True (issue #1405)"
        )
    if missing_gw_active and not allow_unprotected:
        raise ValueError(
            f"ballast_protection missing gate/write matrices for active block(s) {missing_gw_active} with "
            "require_gate_write=True; supply gate/write diagnostics or pass require_gate_write=False / "
            "allow_unprotected_layers=True (issue #1405)"
        )

    meta = {
        "active": True,
        "protect_early_layers": protect_early,
        "excluded_early_layers": sorted(early_excl),
        "excluded_negligible_write_layers": sorted(negligible_excl),
        "excluded_layers": combined_excl,
        "unprotected_active_layers": unprotected_active,
        "missing_constants_layers": missing_const_active,
        "missing_gate_write_layers": missing_gw_active,
        "by_layer": by_block_meta,
        "min_retention": min((r["retention_min"] for r in by_block_meta.values()), default=1.0),
        "max_constant_dot": max((r["max_constant_dot"] for r in by_block_meta.values()), default=0.0),
        "max_constant_cosine": max((r["max_constant_cosine"] for r in by_block_meta.values()), default=0.0),
        "max_gate_write_dot": max((r["max_gate_write_dot"] for r in by_block_meta.values()), default=0.0),
        "max_gate_write_cosine": max((r["max_gate_write_cosine"] for r in by_block_meta.values()), default=0.0),
    }
    return eff_alphas, projected_rows, meta


def block_gate_write_matrices(
    block: nn.Module,
    *,
    hidden_size: int | None = None,
    return_skipped: bool = False,
) -> dict[str, torch.Tensor] | tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """Collect bias-free gate/write projection weight matrices (W_d, W_w) from a multi-stream block (issue #1405).

    Skips non-matrix tensors or tensors whose last dim is incompatible with `hidden_size` (e.g. per-stream
    scalar/1-col injection weights of shape `(S, 1)`) and ignores ordinary attention/MLP/MoE sub-containers.
    """
    found: dict[str, torch.Tensor] = {}
    skipped: list[dict[str, Any]] = []
    # Retain strong references keyed by id(src) for the duration of this scan so even dynamically generated
    # property/parametrized tensors cannot be GC'd and have their memory addresses reused mid-scan.
    seen_refs: dict[int, Any] = {}

    def _consider(key: str, part: Any) -> None:
        if part is None:
            return
        if isinstance(part, nn.Linear):
            src = part.weight
        elif isinstance(part, torch.Tensor):
            src = part
        else:
            return
        src_id = id(src)
        if src_id in seen_refs:
            return
        seen_refs[src_id] = src
        w = src.detach()
        if w.dim() != 2:
            skipped.append({"name": key, "shape": list(w.shape), "reason": f"expected 2D matrix, got {w.dim()}D"})
            return
        if hidden_size is not None:
            last = int(w.shape[-1])
            if last != int(hidden_size) and not (last > int(hidden_size) and last % int(hidden_size) == 0):
                skipped.append({
                    "name": key,
                    "shape": list(w.shape),
                    "reason": f"last dim {last} is not a multiple of hidden_size {int(hidden_size)}",
                })
                return
        found[key] = w

    for name in GATE_DOWN_WEIGHT_NAMES + WRITE_WEIGHT_NAMES:
        _consider(name, getattr(block, name, None))

    # Inspect direct HC/mHC sub-containers only (skipping self_attn / mlp / experts so unrelated gates are ignored),
    # covering both nn.Linear submodules and raw nn.Parameter gate/write weights stored on eligible sub-containers.
    for sub_name, sub_mod in block.named_modules():
        if not sub_name or not isinstance(sub_mod, nn.Linear):
            continue
        top = sub_name.split(".", 1)[0]
        if top in _SUBLAYER_CONTAINER_PREFIXES:
            continue
        leaf = sub_name.split(".")[-1]
        if leaf in GATE_DOWN_WEIGHT_NAMES or leaf in WRITE_WEIGHT_NAMES:
            _consider(sub_name, sub_mod)

    for p_name, param in block.named_parameters():
        if not p_name:
            continue
        top = p_name.split(".", 1)[0]
        if top in _SUBLAYER_CONTAINER_PREFIXES:
            continue
        leaf = p_name.split(".")[-1]
        if leaf in GATE_DOWN_WEIGHT_NAMES or leaf in WRITE_WEIGHT_NAMES:
            _consider(p_name, param)

    if return_skipped:
        return found, skipped
    return found


def _lookup_layer_key(mapping: Mapping[Any, Any] | None, layer: int) -> Any:
    if mapping is None:
        return None
    if layer in mapping:
        return mapping[layer]
    return mapping.get(str(layer))


def _is_intra_block_mlp_hc_name(name: str) -> bool:
    low = str(name or "").lower()
    return any(tok in low for tok in _INTRA_BLOCK_MLP_HC_TOKENS)


def _finalize_stream_diagnostics_from_moments(
    layers_sorted: list[int],
    *,
    in_count: dict[int, int],
    in_sum: dict[int, torch.Tensor],
    in_sq: dict[int, torch.Tensor],
    out_count: dict[int, int],
    out_sum: dict[int, torch.Tensor],
    out_sq: dict[int, torch.Tensor],
    write_sq: dict[int, torch.Tensor],
    read_abs: dict[int, torch.Tensor],
    sublayer_out_sum: dict[int, torch.Tensor],
    gw_by_layer: dict[int, list[torch.Tensor]],
    intra_block_mlp_gw_by_layer: dict[int, list[torch.Tensor]] | None = None,
    final_mixer_gw: Sequence[torch.Tensor] | None = None,
    final_mixer_path: str | None = None,
    final_mixer_present: bool = False,
    skipped_gw_by_layer: dict[int, list[dict[str, Any]]],
    constant_ratio_threshold: float,
    negligible_write_threshold: float,
    protect_early_layers: int,
    stream_capture_position: dict[int, str],
    num_layers: int | None = None,
    allow_input_as_output_fallback: bool = True,
) -> dict[str, Any]:
    """Assemble full diagnostic dicts + JSON-serializable manifest_summary from streaming float64 moments (#1405)."""
    input_constants_by_layer: dict[int, torch.Tensor] = {}
    output_constants_by_layer: dict[int, torch.Tensor] = {}
    sublayer_means_by_layer: dict[int, torch.Tensor] = {}
    downstream_gw_by_layer: dict[int, list[torch.Tensor]] = {}
    per_layer_summary: dict[str, dict[str, Any]] = {}
    ballast_votes: dict[int, int] = {}
    negligible_write_sublayers: list[dict[str, Any]] = []
    negligible_write_layers: list[int] = []
    early_protected_layers = [l for l in layers_sorted if l < protect_early_layers]
    warnings_list: list[str] = []

    for idx_pos, layer in enumerate(layers_sorted):
        n_in = in_count.get(layer, 0)
        n_out = out_count.get(layer, 0)
        # Prefer input stream moments as the primary residual entering block l (Eq.2 denominator & W_d/W_w input).
        if n_in > 0:
            means_in = in_sum[layer] / float(n_in)
            total_sq_in = in_sq[layer] / float(n_in)
            input_constants_by_layer[layer] = means_in.to(dtype=torch.float32)
        else:
            means_in = None
            total_sq_in = None
        if n_out > 0:
            means_out = out_sum[layer] / float(n_out)
            total_sq_out = out_sq[layer] / float(n_out)
            output_constants_by_layer[layer] = means_out.to(dtype=torch.float32)
        else:
            means_out = None
            total_sq_out = None

        if means_in is not None:
            means_primary = means_in
            total_sq_primary = total_sq_in
            n_tokens = n_in
        elif means_out is not None:
            means_primary = means_out
            total_sq_primary = total_sq_out
            n_tokens = n_out
            # Do NOT substitute output means into input_constants_by_layer when block inputs were not observed
            # (PR #1425 Codex P2 + Claude Minor).
        else:
            raise ValueError(f"layer {layer} observed zero tokens (issue #1405)")

        if means_out is None and allow_input_as_output_fallback and layer in input_constants_by_layer:
            output_constants_by_layer[layer] = input_constants_by_layer[layer]

        if layer in sublayer_out_sum and n_tokens > 0:
            sublayer_means_by_layer[layer] = (sublayer_out_sum[layer] / float(n_tokens)).to(dtype=torch.float32)

        n_streams = int(means_primary.shape[0])
        hidden = int(means_primary.shape[1])
        mean_sq = (means_primary * means_primary).sum(dim=-1)
        const_ratios = [
            float((mean_sq[i] / total_sq_primary[i]).item()) if float(total_sq_primary[i].item()) > 1e-24 else 0.0
            for i in range(n_streams)
        ]

        # Eq.2 relative write energy e_{l,i} = E_t[(s_{i,t}^l)^2 ||y_t^l||^2] / E_t[||R_{i,t}^l||^2].
        rel_write: list[float | None] = [None] * n_streams
        if layer in write_sq:
            w_mean_sq = write_sq[layer] / float(n_tokens)
            rel_write = [
                float((w_mean_sq[i] / total_sq_primary[i]).item()) if float(total_sq_primary[i].item()) > 1e-24 else 0.0
                for i in range(n_streams)
            ]

        read_gate_means: list[float | None] = [None] * n_streams
        if layer in read_abs:
            r_mean_abs = read_abs[layer] / float(n_tokens)
            read_gate_means = [float(r_mean_abs[i].item()) for i in range(n_streams)]

        # Identify ballast stream(s) using BOTH high constant ratio AND low relative write energy
        # (never mislabeling a high-write stream as ballast merely because it exceeds constant_ratio_threshold).
        has_write = all(v is not None for v in rel_write)
        if has_write:
            write_vals = [float(v) for v in rel_write if v is not None]
            min_w = min(write_vals)
            sorted_w = sorted(write_vals)
            med_w = sorted_w[len(sorted_w) // 2]
            low_write_cap = max(min_w * 2.0, float(negligible_write_threshold) * 10.0)
            candidates = [
                i for i in range(n_streams)
                if const_ratios[i] >= float(constant_ratio_threshold)
                and write_vals[i] <= low_write_cap
                and (write_vals[i] <= med_w or write_vals[i] < 0.05)
            ]
            if candidates:
                layer_ballast = sorted(candidates)
            else:
                # Fallback when no stream passes both thresholds: pick minimal write among high-constant streams
                # only if its write energy is strictly below 0.05, otherwise leave empty.
                high_const = [i for i in range(n_streams) if const_ratios[i] >= float(constant_ratio_threshold)]
                if high_const:
                    best_i = min(high_const, key=lambda i: write_vals[i])
                    layer_ballast = [best_i] if write_vals[best_i] < 0.05 else []
                else:
                    layer_ballast = []
        else:
            high_const = [i for i in range(n_streams) if const_ratios[i] >= float(constant_ratio_threshold)]
            if high_const:
                max_c = max(const_ratios[i] for i in high_const)
                layer_ballast = sorted(i for i in high_const if const_ratios[i] >= max_c * 0.9)
            else:
                layer_ballast = []

        for s_idx in layer_ballast:
            ballast_votes[s_idx] = ballast_votes.get(s_idx, 0) + 1

        min_read_stream: int | None = None
        if all(v is not None for v in read_gate_means):
            min_read_stream = min(range(n_streams), key=lambda i: float(read_gate_means[i]))  # type: ignore[arg-type]

        stream_entries: list[dict[str, Any]] = []
        all_negligible = has_write and n_streams > 0
        for i in range(n_streams):
            e_val = rel_write[i]
            is_neg = bool(e_val is not None and e_val < float(negligible_write_threshold))
            if is_neg:
                negligible_write_sublayers.append({
                    "layer": layer,
                    "stream": i,
                    "relative_write_energy": round(float(e_val), 8),
                })
            else:
                all_negligible = False
            stream_entries.append({
                "stream": i,
                "constant_norm": round(math.sqrt(max(float(mean_sq[i].item()), 0.0)), 6),
                "mean_sq_energy": round(float(total_sq_primary[i].item()), 6),
                "constant_energy_ratio": round(const_ratios[i], 6),
                "relative_write_energy": (None if e_val is None else round(float(e_val), 8)),
                "read_gate_mean_abs": (None if read_gate_means[i] is None else round(float(read_gate_means[i]), 6)),
                "negligible_write": is_neg,
                "is_ballast": i in layer_ballast,
            })
        if all_negligible:
            negligible_write_layers.append(layer)

        # Downstream gate/write networks that read layer l's writer outputs:
        # 1) intra-block MLP HC wrapper (if present, e.g. Qwen4Exp `mlp_hyper_connection`) reading o_proj/out_proj;
        # 2) exact next block `l + 1`'s entry gate/write matrices reading block l's output (PR #1425 C1 + Major 2);
        # 3) on the final decoder layer, any model-level final `hyper_connection_mixer` (Qwen4; issue #1511).
        is_final_layer = bool(num_layers is not None and int(num_layers) > 0 and layer == int(num_layers) - 1)
        next_layer = (layer + 1) if (layer + 1) in gw_by_layer else None
        intra_mats = list((intra_block_mlp_gw_by_layer or {}).get(layer, ()))
        next_mats = list(gw_by_layer.get(next_layer, ())) if next_layer is not None else []
        final_mats = list(final_mixer_gw or ()) if is_final_layer else []
        downstream_mats = intra_mats + (final_mats if is_final_layer else next_mats)
        downstream_gw_by_layer[layer] = downstream_mats

        _, sub_meta = build_protected_subspace_basis(
            constants=output_constants_by_layer.get(layer),
            gate_write_matrices=downstream_mats,
            hidden_size=hidden,
        )

        per_layer_summary[str(layer)] = {
            "layer": layer,
            "num_streams": n_streams,
            "hidden_size": hidden,
            "tokens_measured": n_tokens,
            "stream_capture_position": stream_capture_position.get(layer, "input"),
            "has_observed_input_constants": (means_in is not None),
            "has_observed_output_constants": (means_out is not None),
            "ballast_streams": layer_ballast,
            "min_read_gate_stream": min_read_stream,
            "ballast_differs_from_min_read_gate": (
                min_read_stream is not None and bool(layer_ballast) and min_read_stream not in layer_ballast
            ),
            "early_protected": layer in early_protected_layers,
            "negligible_write_layer": all_negligible,
            "is_final_layer": is_final_layer,
            "has_final_mixer": bool(is_final_layer and final_mixer_present),
            "has_final_mixer_gate_write": bool(final_mats),
            "final_mixer_path": (final_mixer_path if is_final_layer and final_mixer_path else None),
            "has_intra_block_mlp_gate_write": bool(intra_mats),
            "has_next_block_gate_write": bool(next_mats),
            "downstream_gate_write_layer": next_layer,
            "protected_subspace_dim": sub_meta["protected_dim"],
            "protected_subspace_fraction": round(sub_meta["protected_fraction"], 6),
            "skipped_gate_write_params": list(skipped_gw_by_layer.get(layer, ())),
            "streams": stream_entries,
        }

    global_ballast = (
        sorted(s for s, cnt in ballast_votes.items() if cnt == max(ballast_votes.values()))
        if ballast_votes else []
    )
    recommended_excluded = sorted(set(early_protected_layers) | set(negligible_write_layers))
    if early_protected_layers:
        warnings_list.append(
            f"early layer(s) {early_protected_layers} generate the majority of ballast constant m_i "
            "(arXiv:2612.18878); protect/exclude them from unguarded ablation (issue #1405)"
        )
    if negligible_write_layers:
        warnings_list.append(
            f"layer(s) {negligible_write_layers} have relative write energy e_{{l,i}} < {negligible_write_threshold} "
            "across all streams and can be safely excluded from editing (issue #1405)"
        )

    final_layer_index = (int(num_layers) - 1) if (num_layers is not None and int(num_layers) > 0) else None
    manifest_summary = {
        "rule": "mhc_ballast_constant_and_write_energy_v1",
        "paper": "arXiv:2612.18878",
        "ballast_criteria": (
            "constant energy ratio ||m_{l,i}||^2 / E[||R_{l,i}||^2] combined with Eq.2 relative write energy "
            "e_{l,i} = E[(s_{i,t}^l)^2 ||y_t^l||^2] / E[||R_{i,t}^l||^2] (not minimum read gate alone)"
        ),
        "num_layers": (int(num_layers) if num_layers is not None else None),
        "final_layer_index": final_layer_index,
        "final_mixer_path": final_mixer_path,
        "has_final_mixer": bool(final_mixer_present),
        "has_final_mixer_gate_write": bool(final_mixer_gw),
        "output_constants_observed_only": (not allow_input_as_output_fallback),
        "constant_ratio_threshold": float(constant_ratio_threshold),
        "negligible_write_threshold": float(negligible_write_threshold),
        "protect_early_layers": int(protect_early_layers),
        "global_ballast_streams": global_ballast,
        "early_protected_layers": early_protected_layers,
        "negligible_write_layers": negligible_write_layers,
        "negligible_write_sublayers": negligible_write_sublayers,
        "recommended_excluded_layers": recommended_excluded,
        "warnings": warnings_list,
        "by_layer": per_layer_summary,
    }
    return {
        "manifest_summary": manifest_summary,
        "num_layers": (int(num_layers) if num_layers is not None else None),
        "final_layer_index": final_layer_index,
        "final_mixer_path": final_mixer_path,
        "has_final_mixer": bool(final_mixer_present),
        "has_final_mixer_gate_write": bool(final_mixer_gw),
        "output_constants_observed_only": (not allow_input_as_output_fallback),
        "constants_by_layer": input_constants_by_layer,
        "input_constants_by_layer": input_constants_by_layer,
        "output_constants_by_layer": output_constants_by_layer,
        "sublayer_means_by_layer": sublayer_means_by_layer,
        "gate_write_matrices_by_layer": gw_by_layer,
        "intra_block_mlp_gate_write_by_layer": dict(intra_block_mlp_gw_by_layer or {}),
        "final_mixer_gate_write_matrices": list(final_mixer_gw or ()),
        "downstream_gate_write_by_layer": downstream_gw_by_layer,
        "global_ballast_streams": global_ballast,
        "early_protected_layers": early_protected_layers,
        "negligible_write_layers": negligible_write_layers,
        "negligible_write_sublayers": negligible_write_sublayers,
        "recommended_excluded_layers": recommended_excluded,
        "warnings": warnings_list,
    }


def diagnose_stream_constants(
    streams_by_layer: Mapping[int | str, torch.Tensor],
    *,
    output_streams_by_layer: Mapping[int | str, torch.Tensor] | None = None,
    write_deltas_by_layer: Mapping[int | str, torch.Tensor] | None = None,
    write_gates_by_layer: Mapping[int | str, torch.Tensor] | None = None,
    sublayer_outputs_by_layer: Mapping[int | str, torch.Tensor] | None = None,
    read_gates_by_layer: Mapping[int | str, torch.Tensor] | None = None,
    gate_write_matrices_by_layer: Mapping[int | str, Sequence[torch.Tensor | nn.Module]] | None = None,
    num_layers: int | None = None,
    constant_ratio_threshold: float = DEFAULT_BALLAST_CONSTANT_RATIO,
    negligible_write_threshold: float = DEFAULT_MHC_NEGLIGIBLE_WRITE_THRESHOLD,
    protect_early_layers: int = DEFAULT_PROTECT_EARLY_LAYERS,
) -> dict[str, Any]:
    """Measure per-layer/per-stream constant vectors m_{l,i}, constant energy ratios ||m_{l,i}||^2 / E||R_{l,i}||^2,
    and Eq.2 relative write energy e_{l,i} = E[(s_{i,t}^l)^2 ||y_t^l||^2] / E[||R_{i,t}^l||^2] (arXiv:2612.18878,
    issue #1405).

    `streams_by_layer[l]` represents the stream tensor entering block `l` (matching Eq.2 denominator and
    block `l`'s gate/write inputs). Optionally pass `output_streams_by_layer[l]` for post-block stream means and
    `num_layers` to explicitly mark layer `num_layers - 1` as the final decoder block (otherwise no layer is
    assumed final).
    """
    if not streams_by_layer:
        raise ValueError("streams_by_layer must contain at least one layer (issue #1405)")
    if num_layers is not None:
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError(f"num_layers must be a positive int or None, got {num_layers!r} (issue #1405)")
    if not (0.0 <= float(constant_ratio_threshold) <= 1.0):
        raise ValueError(f"constant_ratio_threshold must be in [0, 1], got {constant_ratio_threshold!r}")
    if float(negligible_write_threshold) < 0.0:
        raise ValueError(f"negligible_write_threshold must be >= 0, got {negligible_write_threshold!r}")
    if isinstance(protect_early_layers, bool) or not isinstance(protect_early_layers, int) or protect_early_layers < 0:
        raise ValueError(f"protect_early_layers must be an int >= 0, got {protect_early_layers!r}")

    layers_sorted = sorted(int(k) for k in streams_by_layer)
    if num_layers is not None and layers_sorted and max(layers_sorted) >= int(num_layers):
        raise ValueError(
            f"streams_by_layer contains layer index {max(layers_sorted)} >= num_layers={int(num_layers)} (issue #1405)"
        )
    in_count: dict[int, int] = {}
    in_sum: dict[int, torch.Tensor] = {}
    in_sq: dict[int, torch.Tensor] = {}
    out_count: dict[int, int] = {}
    out_sum: dict[int, torch.Tensor] = {}
    out_sq: dict[int, torch.Tensor] = {}
    write_sq: dict[int, torch.Tensor] = {}
    read_abs: dict[int, torch.Tensor] = {}
    sub_out_sum: dict[int, torch.Tensor] = {}
    gw_by_layer: dict[int, list[torch.Tensor]] = {}
    capture_pos: dict[int, str] = {}

    for layer in layers_sorted:
        raw_r = _lookup_layer_key(streams_by_layer, layer)
        if not isinstance(raw_r, torch.Tensor) or raw_r.dim() < 3:
            raise ValueError(
                f"streams_by_layer[{layer}] must have shape (..., num_streams, hidden_size), "
                f"got {tuple(raw_r.shape) if isinstance(raw_r, torch.Tensor) else type(raw_r).__name__} "
                "(issue #1405)"
            )
        r64 = raw_r.detach().to(device="cpu", dtype=torch.float64)
        n_streams, hidden = int(r64.shape[-2]), int(r64.shape[-1])
        r_flat = r64.reshape(-1, n_streams, hidden)
        n_tokens = int(r_flat.shape[0])
        if n_tokens == 0:
            raise ValueError(f"streams_by_layer[{layer}] has zero tokens (issue #1405)")
        in_count[layer] = n_tokens
        in_sum[layer] = r_flat.sum(dim=0)
        in_sq[layer] = (r_flat * r_flat).sum(dim=-1).sum(dim=0)
        capture_pos[layer] = "input"

        raw_out = _lookup_layer_key(output_streams_by_layer, layer)
        if isinstance(raw_out, torch.Tensor):
            o64 = raw_out.detach().to(device="cpu", dtype=torch.float64).reshape(-1, n_streams, hidden)
            out_count[layer] = int(o64.shape[0])
            out_sum[layer] = o64.sum(dim=0)
            out_sq[layer] = (o64 * o64).sum(dim=-1).sum(dim=0)
            capture_pos[layer] = "input+output"

        raw_wd = _lookup_layer_key(write_deltas_by_layer, layer)
        if isinstance(raw_wd, torch.Tensor):
            wd_flat = raw_wd.detach().to(device="cpu", dtype=torch.float64).reshape(-1, n_streams, hidden)
            if int(wd_flat.shape[0]) != n_tokens:
                raise ValueError(
                    f"write_deltas_by_layer[{layer}] token count {int(wd_flat.shape[0])} != {n_tokens} (issue #1405)"
                )
            write_sq[layer] = (wd_flat * wd_flat).sum(dim=-1).sum(dim=0)
        else:
            raw_wg = _lookup_layer_key(write_gates_by_layer, layer)
            raw_yo = _lookup_layer_key(sublayer_outputs_by_layer, layer)
            if isinstance(raw_wg, torch.Tensor) and isinstance(raw_yo, torch.Tensor):
                wg = raw_wg.detach().to(device="cpu", dtype=torch.float64).reshape(-1, n_streams)
                yo = raw_yo.detach().to(device="cpu", dtype=torch.float64).reshape(-1, hidden)
                if int(wg.shape[0]) != n_tokens or int(yo.shape[0]) != n_tokens:
                    raise ValueError(f"write_gates/sublayer_outputs token count mismatch at layer {layer} (issue #1405)")
                y_sq = (yo * yo).sum(dim=-1, keepdim=True)
                write_sq[layer] = ((wg * wg) * y_sq).sum(dim=0)
                sub_out_sum[layer] = yo.sum(dim=0)

        raw_rg = _lookup_layer_key(read_gates_by_layer, layer)
        if isinstance(raw_rg, torch.Tensor):
            rg = raw_rg.detach().to(device="cpu", dtype=torch.float64).reshape(-1, n_streams)
            read_abs[layer] = rg.abs().sum(dim=0)

    # Retain static gate/write matrices for ALL layers supplied in `gate_write_matrices_by_layer`
    # (including next layer `l+1` when diagnosing a subset of layers; issue #1511).
    all_gw_layers: set[int] = set(layers_sorted)
    if gate_write_matrices_by_layer is not None:
        for k in gate_write_matrices_by_layer:
            if isinstance(k, bool):
                raise ValueError(f"gate_write_matrices_by_layer key must be a non-negative int, got {k!r} (issue #1405)")
            try:
                k_int = int(k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"gate_write_matrices_by_layer key must be an int, got {k!r} (issue #1405)") from exc
            if k_int < 0:
                raise ValueError(f"gate_write_matrices_by_layer key must be non-negative, got {k_int} (issue #1405)")
            if num_layers is not None and k_int >= int(num_layers):
                raise ValueError(
                    f"gate_write_matrices_by_layer contains layer index {k_int} >= num_layers={int(num_layers)} "
                    "(issue #1405)"
                )
            all_gw_layers.add(k_int)
    for gw_layer in sorted(all_gw_layers):
        raw_gw = _lookup_layer_key(gate_write_matrices_by_layer, gw_layer)
        gw_mats: list[torch.Tensor] = []
        for item in _normalize_gw_seq(raw_gw):
            t = getattr(item, "weight", item)
            if isinstance(t, torch.Tensor):
                gw_mats.append(t.detach().to(device="cpu"))
        gw_by_layer[gw_layer] = gw_mats

    return _finalize_stream_diagnostics_from_moments(
        layers_sorted,
        in_count=in_count,
        in_sum=in_sum,
        in_sq=in_sq,
        out_count=out_count,
        out_sum=out_sum,
        out_sq=out_sq,
        write_sq=write_sq,
        read_abs=read_abs,
        sublayer_out_sum=sub_out_sum,
        gw_by_layer=gw_by_layer,
        skipped_gw_by_layer={},
        constant_ratio_threshold=constant_ratio_threshold,
        negligible_write_threshold=negligible_write_threshold,
        protect_early_layers=protect_early_layers,
        stream_capture_position=capture_pos,
        num_layers=num_layers,
        allow_input_as_output_fallback=(output_streams_by_layer is None),
    )


def _final_layer_has_mixer(
    layer_summary: Mapping[str, Any] | None,
    summary: Mapping[str, Any] | None = None,
) -> bool:
    """Whether `layer_summary` is a final decoder block followed by a model-level final mixer."""
    if not (isinstance(layer_summary, Mapping) and layer_summary.get("is_final_layer") is True):
        return False
    if layer_summary.get("has_final_mixer") is True:
        return True
    if layer_summary.get("has_final_mixer") is False:
        return False
    return isinstance(summary, Mapping) and (
        summary.get("has_final_mixer") is True or bool(summary.get("final_mixer_path"))
    )


def _layer_is_final_without_mixer(
    layer_summary: Mapping[str, Any] | None,
    summary: Mapping[str, Any] | None = None,
) -> bool:
    """Whether `layer_summary` establishes a true final decoder block with no final mixer."""
    return (
        isinstance(layer_summary, Mapping)
        and layer_summary.get("is_final_layer") is True
        and not _final_layer_has_mixer(layer_summary, summary)
    )


def _model_has_final_mixer(summary: Mapping[str, Any] | None) -> bool:
    """Whether diagnostics summary indicates a model-level final `hyper_connection_mixer`."""
    if not isinstance(summary, Mapping):
        return False
    if summary.get("has_final_mixer") is True or bool(summary.get("final_mixer_path")):
        return True
    by_layer = summary.get("by_layer")
    if isinstance(by_layer, Mapping):
        for entry in by_layer.values():
            if (
                isinstance(entry, Mapping)
                and entry.get("is_final_layer") is True
                and entry.get("has_final_mixer") is True
            ):
                return True
    return False


def _model_missing_final_mixer_gate_write(
    summary: Mapping[str, Any] | None,
    *,
    final_mixer_gw_present: bool | None = None,
) -> bool:
    """Whether diagnostics indicate a model-level final mixer whose gate/write matrices are missing."""
    if not _model_has_final_mixer(summary):
        return False
    if final_mixer_gw_present is False:
        return True
    if not isinstance(summary, Mapping):
        return True
    by_layer = summary.get("by_layer")
    final_entries = (
        [
            entry for entry in by_layer.values()
            if isinstance(entry, Mapping)
            and entry.get("is_final_layer") is True
            and entry.get("has_final_mixer") is True
        ]
        if isinstance(by_layer, Mapping)
        else []
    )
    if any(entry.get("has_final_mixer_gate_write") is not True for entry in final_entries):
        return True
    if "has_final_mixer_gate_write" in summary:
        return summary.get("has_final_mixer_gate_write") is not True
    return not bool(final_entries)


def _final_mixer_gw_present_from_diagnostics(
    diagnostics: Mapping[str, Any],
    *,
    require_explicit: bool = False,
) -> bool | None:
    if "final_mixer_gate_write_matrices" in diagnostics:
        return bool(_normalize_gw_seq(diagnostics.get("final_mixer_gate_write_matrices")))
    return False if require_explicit else None


def _layer_missing_writer_downstream_gate_write(
    layer_summary: Mapping[str, Any] | None,
    *,
    summary: Mapping[str, Any] | None = None,
    downstream_scope: str = "next",
    final_mixer_gw_present: bool | None = None,
) -> bool:
    """Whether writer diagnostics mark a layer as missing required downstream gate/write coverage (#1511).

    - Final layer (`is_final_layer is True`):
      * Without final mixer: exempt (no downstream gate/write expected).
      * With final mixer: requires `has_final_mixer_gate_write is True` (and non-empty final-mixer matrices
        when supplied), independently of intra-block MLP gates; never requires `has_next_block_gate_write`.
    - Non-final layer (`is_final_layer is not True`):
      * Requires `has_next_block_gate_write is not False`.
      * Under `downstream_scope == 'all'`, if the model has a final mixer, also requires readable final-mixer
        gate/write matrices for complete downstream coverage.
    """
    if isinstance(layer_summary, Mapping) and layer_summary.get("is_final_layer") is True:
        if not _final_layer_has_mixer(layer_summary, summary):
            return False
        if layer_summary.get("has_final_mixer_gate_write") is not True:
            return True
        if final_mixer_gw_present is False:
            return True
        if isinstance(summary, Mapping) and "has_final_mixer_gate_write" in summary:
            if summary.get("has_final_mixer_gate_write") is not True:
                return True
        return False

    if isinstance(layer_summary, Mapping) and layer_summary.get("has_next_block_gate_write") is False:
        return True
    if downstream_scope == "all" and _model_missing_final_mixer_gate_write(
        summary, final_mixer_gw_present=final_mixer_gw_present
    ):
        return True
    return False


def build_mhc_ballast_constraints(
    diagnostics: dict[str, Any],
    *,
    target: str = "writer",
    downstream_scope: str = "next",
    protect_constants: bool = True,
    protect_gate_write: bool | None = None,
    protect_early_layers: int | None = None,
    exclude_negligible_write: bool = True,
    min_retention: float = DEFAULT_MHC_MIN_RETENTION,
    allow_unprotected_layers: bool = False,
) -> dict[str, Any]:
    """Convert `diagnose_stream_constants` / `collect_mhc_ballast_diagnostics` output into the
    `mhc_ballast_constraints` / `ballast_protection` dict accepted by `apply_edit`, `apply_block_input_edit`,
    and `block_input_hook` (issue #1405).

    Targets:
      - `'writer'` (default, for `apply_edit` on `o_proj`/`down_proj`): layer `l`'s writer output lands on
        block `l`'s output streams and is read by downstream block(s) (`l+1`, or all `k > l` when
        `downstream_scope='all'`). Protects `output_constants_by_layer[l]` and downstream `(W_d, W_w)`.
      - `'block_input'` (for `block_input_hook` / `apply_block_input_edit`): acts on block `l`'s input row.
        Protects `input_constants_by_layer[l]` (and defaults `protect_gate_write=False` because
        `block_input_hook` does not rewrite the multi-stream state read by `W_d, W_w`).
    """
    if target not in ("writer", "block_input"):
        raise ValueError(f"target must be 'writer' or 'block_input', got {target!r} (issue #1405)")
    if downstream_scope not in ("next", "all"):
        raise ValueError(f"downstream_scope must be 'next' or 'all', got {downstream_scope!r} (issue #1405)")
    summary = diagnostics.get("manifest_summary") or {}
    early = (
        int(protect_early_layers)
        if protect_early_layers is not None
        else int(summary.get("protect_early_layers", DEFAULT_PROTECT_EARLY_LAYERS))
    )
    use_gw = (target == "writer") if protect_gate_write is None else bool(protect_gate_write)

    summary_by_layer = summary.get("by_layer") or {}
    final_layers = sorted(
        int(k) for k, entry in summary_by_layer.items()
        if _layer_is_final_without_mixer(entry, summary)
    )
    observed_only_out = bool(summary.get("output_constants_observed_only", False))

    if target == "writer":
        if observed_only_out:
            consts_src = diagnostics.get("output_constants_by_layer") or {}
        else:
            consts_src = diagnostics.get("output_constants_by_layer") or diagnostics.get("constants_by_layer") or {}
        if use_gw:
            if downstream_scope == "all":
                raw_gw = diagnostics.get("gate_write_matrices_by_layer") or {}
                intra_gw = diagnostics.get("intra_block_mlp_gate_write_by_layer") or {}
                final_mixer_gw_list = list(_normalize_gw_seq(diagnostics.get("final_mixer_gate_write_matrices")))
                all_layers = sorted(
                    set(int(k) for k in consts_src)
                    | set(int(k) for k in raw_gw)
                    | set(int(k) for k in summary_by_layer)
                )
                gw_map = {
                    l: (
                        list(_normalize_gw_seq(_lookup_layer_key(intra_gw, l)))
                        + [m for k in all_layers if k > l for m in _normalize_gw_seq(_lookup_layer_key(raw_gw, k))]
                        + final_mixer_gw_list
                    )
                    for l in all_layers
                }
            else:
                gw_map = dict(diagnostics.get("downstream_gate_write_by_layer") or {})
        else:
            gw_map = {}
    else:
        consts_src = (
            (diagnostics.get("input_constants_by_layer") or {})
            if "input_constants_by_layer" in diagnostics
            else (diagnostics.get("constants_by_layer") or {})
        )
        gw_map = dict(diagnostics.get("gate_write_matrices_by_layer") or {}) if use_gw else {}

    missing_next_gw_set: set[int] = set()
    if target == "writer" and use_gw:
        if downstream_scope == "all":
            raw_gw = diagnostics.get("gate_write_matrices_by_layer") or {}
            final_mixer_gw_present = _final_mixer_gw_present_from_diagnostics(diagnostics, require_explicit=True)
            num_layers_val = summary.get("num_layers")
            all_layers = sorted(
                set(int(k) for k in consts_src)
                | set(int(k) for k in raw_gw)
                | set(int(k) for k in summary_by_layer)
            )
            for l in all_layers:
                entry = _lookup_layer_key(summary_by_layer, l)
                if _layer_missing_writer_downstream_gate_write(
                    entry,
                    summary=summary,
                    downstream_scope="all",
                    final_mixer_gw_present=final_mixer_gw_present,
                ):
                    missing_next_gw_set.add(l)
                    continue
                if isinstance(entry, Mapping) and entry.get("is_final_layer") is True:
                    # Final layer without mixer is exempt; final layer with mixer already passed final-mixer
                    # coverage above and has no later decoder blocks to check.
                    continue
                if isinstance(num_layers_val, int) and not isinstance(num_layers_val, bool) and num_layers_val > 0:
                    later = list(range(l + 1, num_layers_val))
                else:
                    later = [k for k in all_layers if k > l]
                if not later or any(not _normalize_gw_seq(_lookup_layer_key(raw_gw, k)) for k in later):
                    missing_next_gw_set.add(l)
        else:
            final_mixer_gw_present = _final_mixer_gw_present_from_diagnostics(diagnostics, require_explicit=False)
            for k, entry in summary_by_layer.items():
                if _layer_missing_writer_downstream_gate_write(
                    entry,
                    summary=summary,
                    downstream_scope="next",
                    final_mixer_gw_present=final_mixer_gw_present,
                ):
                    missing_next_gw_set.add(int(k))
    missing_next_gw_layers = sorted(missing_next_gw_set)
    return {
        "target": target,
        "downstream_scope": downstream_scope if target == "writer" else None,
        "constants_by_layer": (dict(consts_src) if protect_constants else {}),
        "gate_write_by_layer": gw_map,
        "require_constants": bool(protect_constants),
        "require_gate_write": bool(use_gw),
        "final_layers": (final_layers if target == "writer" else []),
        "missing_next_block_gate_write_layers": missing_next_gw_layers,
        "protect_early_layers": early,
        "negligible_write_layers": (
            list(diagnostics.get("negligible_write_layers") or ()) if exclude_negligible_write else []
        ),
        "min_retention": float(min_retention),
        "allow_unprotected_layers": bool(allow_unprotected_layers),
    }


def project_mhc_protected_direction(
    direction: torch.Tensor,
    diagnostics: dict[str, Any],
    *,
    layer: int | None = None,
    target: str = "writer",
    protect_constants: bool = True,
    protect_gate_write: bool = True,
    min_retention: float = DEFAULT_MHC_MIN_RETENTION,
    normalize: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Project direction `r` onto `ker([W_d; W_w]) ∩ {m_i}^perp` for a specific layer (or pooled across all
    diagnosed layers when `layer=None`) (issue #1405).

    With `target='writer'` (default), layer `l` aligns with `output_constants_by_layer[l]` and
    `downstream_gate_write_by_layer[l]` (block `l+1`'s gate/write rows reading layer `l`'s output).
    With `target='block_input'`, layer `l` aligns with `input_constants_by_layer[l]` and block `l`'s own
    `gate_write_matrices_by_layer[l]`.
    """
    if target not in ("writer", "block_input"):
        raise ValueError(f"target must be 'writer' or 'block_input', got {target!r} (issue #1405)")
    summary = diagnostics.get("manifest_summary") or {}
    summary_by_layer = summary.get("by_layer") or {}
    observed_only_out = bool(summary.get("output_constants_observed_only", False))
    if target == "writer":
        consts_by_layer = (
            (diagnostics.get("output_constants_by_layer") or {})
            if observed_only_out
            else (diagnostics.get("output_constants_by_layer") or diagnostics.get("constants_by_layer") or {})
        )
        # Fail closed: writer protection requires downstream gate/write matrices, never same-layer fallback (#1511).
        gw_by_layer = diagnostics.get("downstream_gate_write_by_layer") or {}
    else:
        consts_by_layer = (
            (diagnostics.get("input_constants_by_layer") or {})
            if "input_constants_by_layer" in diagnostics
            else (diagnostics.get("constants_by_layer") or {})
        )
        gw_by_layer = diagnostics.get("gate_write_matrices_by_layer") or {}
    fm_gw_present = _final_mixer_gw_present_from_diagnostics(diagnostics, require_explicit=False)
    if layer is not None:
        lyr_int = int(layer)
        consts = _lookup_layer_key(consts_by_layer, lyr_int) if protect_constants else None
        gw = _normalize_gw_seq(_lookup_layer_key(gw_by_layer, lyr_int)) if protect_gate_write else []
        if protect_constants and consts is None:
            raise ValueError(f"diagnostics missing stream constants for requested layer {lyr_int} (issue #1405)")
        if protect_gate_write:
            layer_summary = _lookup_layer_key(summary_by_layer, lyr_int)
            # Only writer targets without a final hyper_connection_mixer have no downstream gate/write on the
            # final layer; block_input always protects the block's own entry gates (PR #1425, issue #1511).
            is_final_no_mixer = target == "writer" and _layer_is_final_without_mixer(layer_summary, summary)
            missing_ds_gw = target == "writer" and _layer_missing_writer_downstream_gate_write(
                layer_summary,
                summary=summary,
                downstream_scope="next",
                final_mixer_gw_present=fm_gw_present,
            )
            if not is_final_no_mixer and (not gw or missing_ds_gw):
                if target == "writer" and _final_layer_has_mixer(layer_summary, summary):
                    raise ValueError(
                        f"diagnostics missing complete downstream gate/write matrices (final mixer) for final "
                        f"layer {lyr_int} (issue #1405)"
                    )
                if target == "block_input":
                    raise ValueError(
                        f"diagnostics missing complete downstream gate/write matrices for layer {lyr_int} "
                        "(target='block_input') (issue #1405)"
                    )
                raise ValueError(
                    f"diagnostics missing complete downstream gate/write matrices for non-final layer {lyr_int} "
                    "(issue #1405)"
                )
    else:
        pooled_layers = sorted(
            set(int(k) for k in consts_by_layer)
            | set(int(k) for k in gw_by_layer)
            | set(int(k) for k in summary_by_layer)
        )
        if not pooled_layers:
            raise ValueError("diagnostics contain no layers for pooled protection (issue #1405)")
        consts_list = []
        gw_list = []
        for lyr_int in pooled_layers:
            c_l = _lookup_layer_key(consts_by_layer, lyr_int) if protect_constants else None
            g_l = _normalize_gw_seq(_lookup_layer_key(gw_by_layer, lyr_int)) if protect_gate_write else []
            if protect_constants and c_l is None:
                raise ValueError(
                    f"diagnostics missing stream constants for layer {lyr_int} in pooled protection (issue #1405)"
                )
            if protect_gate_write:
                layer_summary = _lookup_layer_key(summary_by_layer, lyr_int)
                is_final_no_mixer = target == "writer" and _layer_is_final_without_mixer(layer_summary, summary)
                missing_ds_gw = target == "writer" and _layer_missing_writer_downstream_gate_write(
                    layer_summary,
                    summary=summary,
                    downstream_scope="next",
                    final_mixer_gw_present=fm_gw_present,
                )
                if not is_final_no_mixer and (not g_l or missing_ds_gw):
                    if target == "writer" and _final_layer_has_mixer(layer_summary, summary):
                        raise ValueError(
                            f"diagnostics missing complete downstream gate/write matrices (final mixer) for final "
                            f"layer {lyr_int} in pooled protection (issue #1405)"
                        )
                    if target == "block_input":
                        raise ValueError(
                            f"diagnostics missing complete downstream gate/write matrices for layer {lyr_int} "
                            "in pooled protection (target='block_input') (issue #1405)"
                        )
                    raise ValueError(
                        f"diagnostics missing complete downstream gate/write matrices for non-final layer {lyr_int} "
                        "in pooled protection (issue #1405)"
                    )
            if c_l is not None:
                consts_list.append(c_l)
            gw_list.extend(g_l)
        consts = consts_list if protect_constants else None
        gw = gw_list
        if protect_constants and not consts:
            raise ValueError("diagnostics contain no stream constants for pooled protection (issue #1405)")
    return project_direction_to_protected_nullspace(
        direction,
        constants=consts,
        gate_write_matrices=(gw if protect_gate_write else None),
        min_retention=min_retention,
        normalize=normalize,
    )


def project_streams_centered_protected(
    streams: torch.Tensor,
    direction: torch.Tensor,
    *,
    alpha: float = 1.0,
    stream_constants: torch.Tensor | None = None,
    gate_write_matrices: Sequence[torch.Tensor | Any] | None = None,
    mode: str = "nullspace",
    center_source: str = "auto",
    min_retention: float = DEFAULT_MHC_MIN_RETENTION,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply constant-preserving and gate/write-nullspace-protected projection to multi-stream residuals
    `R` of shape `(..., S, H)` (arXiv:2612.18878, issue #1405).

    Modes:
      - `'nullspace'`: projects `r` onto `ker([W_d; W_w]) ∩ {m_i}^perp` and applies
        `R' = R - alpha * (R . r_perp) * r_perp`. Both the constant vectors `m_i` and gate/write outputs are invariant.
      - `'centered'`: projects `r` onto `ker([W_d; W_w])` and applies per-stream Centered Ablation
        `R'_i = R_i - alpha * ((R_i - c_i) . r_perp) * r_perp`.
        - When `center_source='live'` (or `'auto'` with `stream_constants=None`), `c_i` is the empirical mean of
          the live input tensor `streams`, preserving the live input's stream mean identically (`m_after == m_before`).
        - When `center_source='calibration'` (or `'auto'` with `stream_constants` supplied), `c_i = stream_constants`
          preserves the calibration-distribution constant `E_cal[R'_i] = m_i` (note: live batches whose empirical mean
          differs from `stream_constants` will shift proportionally to `((m_live - m_cal) . r_perp) * r_perp`).
    """
    if mode not in ("nullspace", "centered"):
        raise ValueError(f"mode must be 'nullspace' or 'centered', got {mode!r} (issue #1405)")
    if center_source not in ("auto", "live", "calibration"):
        raise ValueError(f"center_source must be 'auto', 'live', or 'calibration', got {center_source!r} (issue #1405)")
    if not isinstance(streams, torch.Tensor) or streams.dim() < 3:
        raise ValueError("streams must have shape (..., num_streams, hidden_size) (issue #1405)")
    work_device = torch.device("cpu") if streams.device.type == "mps" else streams.device
    r64 = streams.detach().to(device=work_device, dtype=torch.float64)
    n_streams, hidden = int(r64.shape[-2]), int(r64.shape[-1])
    live_mean = r64.reshape(-1, n_streams, hidden).mean(dim=0)
    cal_m: torch.Tensor | None = None
    if stream_constants is not None:
        cal_m = stream_constants.detach().to(device=work_device, dtype=torch.float64)
        if cal_m.shape != (n_streams, hidden):
            raise ValueError(
                f"stream_constants shape {tuple(cal_m.shape)} does not match ({n_streams}, {hidden}) (issue #1405)"
            )

    if center_source == "live" or (center_source == "auto" and cal_m is None):
        resolved_center_source = "live"
        center_m = live_mean
    else:
        if cal_m is None:
            raise ValueError("center_source='calibration' requires stream_constants (issue #1405)")
        resolved_center_source = "calibration"
        center_m = cal_m

    # Honor resolved `center_m` in BOTH nullspace and centered modes so `mode='nullspace', center_source='live'`
    # orthogonalizes against live stream means rather than ignoring `center_source='live'` (issue #1511).
    r_perp, proj_report = project_direction_to_protected_nullspace(
        direction,
        constants=(center_m if mode == "nullspace" else None),
        gate_write_matrices=gate_write_matrices,
        min_retention=min_retention,
        normalize=True,
    )
    rp = r_perp.to(device=r64.device, dtype=torch.float64)
    rp2d = rp.unsqueeze(0) if rp.dim() == 1 else rp  # (k, H)

    if mode == "nullspace":
        proj_term = (r64 @ rp2d.T) @ rp2d
        out64 = r64 - float(alpha) * proj_term
    else:
        m_bcast = center_m.reshape((1,) * (r64.dim() - 2) + (n_streams, hidden))
        centered = r64 - m_bcast
        proj_term = (centered @ rp2d.T) @ rp2d
        out64 = r64 - float(alpha) * proj_term

    m_before = live_mean
    m_after = out64.reshape(-1, n_streams, hidden).mean(dim=0)
    const_norm_delta = (m_after.norm(dim=-1) - m_before.norm(dim=-1)).abs()
    const_vec_delta = (m_after - m_before).norm(dim=-1)

    gw_max_delta = 0.0
    if gate_write_matrices:
        gw_rows = extract_gate_write_rows(gate_write_matrices, hidden).to(device=r64.device, dtype=torch.float64)
        if gw_rows.shape[0] > 0:
            delta_r = (out64 - r64).reshape(-1, hidden)
            gw_max_delta = float((delta_r @ gw_rows.T).abs().max().item())

    return out64.to(device=streams.device, dtype=streams.dtype), {
        "mode": mode,
        "center_source": resolved_center_source,
        "alpha": float(alpha),
        "projection": proj_report,
        "max_constant_norm_delta": float(const_norm_delta.max().item()),
        "max_constant_vector_delta": float(const_vec_delta.max().item()),
        "max_gate_write_output_delta": gw_max_delta,
    }


def mhc_centered_stream_hook(
    model,
    direction: torch.Tensor,
    alphas: Mapping[int, float],
    *,
    diagnostics: dict[str, Any],
    downstream_scope: str = "next",
    mode: str = "nullspace",
    center_source: str = "calibration",
    protect_gate_write: bool = True,
    protect_early_layers: int | None = None,
    exclude_negligible_write: bool = True,
    min_retention: float = DEFAULT_MHC_MIN_RETENTION,
    rows_by_layer: Mapping[int, int] | bool | None = None,
):
    """Register constant-preserving, downstream gate/write-invariant forward hooks on multi-stream decoder
    block outputs (arXiv:2612.18878, issue #1405, #1511).

    Acts directly on each active decoder block's output stream tensor `(B, T, S, H)` (or stacked `(B, T, S*H)`):
      - In `'nullspace'` mode: `R'_i = R_i - alpha * (R_i . r_perp) * r_perp` with
        `r_perp in ker([W_d^{l+1}; W_w^{l+1}]) ∩ {m_out(l)}^perp`. Preserves the calibration stream constant vectors
        `m_out(l)` and downstream gate/write pre-activations on every forward pass (including `T=1` decode).
      - In `'centered'` mode: `R'_i = R_i - alpha * ((R_i - c_i) . r_perp) * r_perp` with
        `r_perp in ker([W_d^{l+1}; W_w^{l+1}])`:
        - `center_source='calibration'` (default, safe for `T=1` decode): uses `c_i = m_out(l, i)` from calibration
          diagnostics, preserving calibration-distribution stream means `E_cal[R'_i] = m_out(l, i)`.
        - `center_source='live'`: computes `c_i = mean_{b,t}(R_{b,t,i})` over all positions in the live tensor
          (requires `B * T > 1`), preserving exact live batch stream means for offline/batch analysis on shifted
          inputs. Note: `'live'` averages across batch items, sequence positions, and any unmasked padding tokens
          (breaking causal independence), so use `mode='nullspace'` or `center_source='calibration'` for causal
          generation / padded batches / single-token decode.
      - `rows_by_layer` disambiguates 2D `direction` tensors:
        - `False`: treat `direction` as a shared direction/basis across all active layers (even when `shape[0]`
          equals `L` or `L+1`).
        - `True`: treat 2D `direction` as a per-layer stack (`(L, H)` -> row `l`, `(L+1, H)` -> row `l+1`).
        - `Mapping[int, int]`: explicit `{layer: row_index}` map (matching `apply_edit`).
        - `None` (default): accepts 1D `(H,)` or unambiguous shared 2D `(k, H)` (`k == 1` or `k not in (L, L+1)`),
          and raises `ValueError` when a 2D tensor's row count `> 1` matches `L` or `L+1`.
    """
    if mode not in ("nullspace", "centered"):
        raise ValueError(f"mode must be 'nullspace' or 'centered', got {mode!r} (issue #1405)")
    if center_source not in ("calibration", "live"):
        raise ValueError(f"center_source must be 'calibration' or 'live', got {center_source!r} (issue #1405)")
    if not isinstance(direction, torch.Tensor) or direction.dim() not in (1, 2):
        raise ValueError(
            "direction must be a 1D (H,) or 2D (R, H) tensor, got "
            + (f"shape {tuple(direction.shape)}" if isinstance(direction, torch.Tensor) else type(direction).__name__)
            + " (issue #1405)"
        )
    if rows_by_layer is not None and not isinstance(rows_by_layer, (bool, Mapping)):
        raise ValueError(
            f"rows_by_layer must be None, bool, or Mapping[int, int], got {type(rows_by_layer).__name__} (issue #1511)"
        )
    _decoder_path, layers = text_decoder_layers(model)
    if not layers:
        raise ValueError("model exposes no decoder layers for mhc_centered_stream_hook (issue #1405)")
    n_layers = len(layers)
    row_map: dict[int, int] | None = None
    if isinstance(rows_by_layer, Mapping):
        if direction.dim() != 2:
            raise ValueError("rows_by_layer mapping requires a 2D direction tensor (issue #1511)")
        row_map = {}
        for k, v in rows_by_layer.items():
            if isinstance(k, bool) or isinstance(v, bool):
                raise ValueError("rows_by_layer keys and row indices must be ints, not bool (issue #1511)")
            row_map[int(k)] = int(v)
    elif rows_by_layer is True:
        if direction.dim() != 2:
            raise ValueError("rows_by_layer=True requires a 2D per-layer direction stack (L, H) or (L+1, H) (issue #1511)")
        n_rows = int(direction.shape[0])
        if n_rows == n_layers + 1:
            row_map = {l: l + 1 for l in range(n_layers)}
        elif n_rows == n_layers:
            row_map = {l: l for l in range(n_layers)}
        else:
            raise ValueError(
                f"rows_by_layer=True requires direction with {n_layers} or {n_layers + 1} rows for {n_layers} "
                f"layers, got shape {tuple(direction.shape)} (issue #1511)"
            )
    elif rows_by_layer is None and direction.dim() == 2:
        n_rows = int(direction.shape[0])
        if n_rows > 1 and n_rows in (n_layers, n_layers + 1):
            raise ValueError(
                f"ambiguous 2D direction shape {tuple(direction.shape)} matches model layer count "
                f"(L={n_layers} or L+1={n_layers + 1}); pass rows_by_layer=True for a per-layer stack, "
                "rows_by_layer=False for a shared rank-k basis, or an explicit {layer: row} mapping (issue #1511)"
            )
    config = getattr(model, "config", None)
    cfg_streams = hyper_connection_streams(config)
    hidden, _ = hidden_size_from(config)

    constraints = build_mhc_ballast_constraints(
        diagnostics,
        target="writer",
        downstream_scope=downstream_scope,
        protect_constants=True,
        protect_gate_write=protect_gate_write,
        protect_early_layers=protect_early_layers,
        exclude_negligible_write=exclude_negligible_write,
        min_retention=min_retention,
    )
    summary = diagnostics.get("manifest_summary") or {}
    summary_by_layer = summary.get("by_layer") or {}
    excluded = set(constraints["negligible_write_layers"]) | {
        i for i in range(n_layers) if i < constraints["protect_early_layers"]
    }
    final_layers = set(constraints.get("final_layers") or ())
    missing_next_gw = set(constraints.get("missing_next_block_gate_write_layers") or ())
    out_consts = constraints["constants_by_layer"]
    ds_gw = constraints["gate_write_by_layer"]

    projected_by_layer: dict[int, torch.Tensor] = {}
    const_by_layer: dict[int, torch.Tensor] = {}
    meta_by_layer: dict[int, dict[str, Any]] = {}
    for lyr in range(n_layers):
        alpha = float(alphas.get(lyr, 0.0))
        if alpha == 0.0 or lyr in excluded:
            continue
        m_l = _lookup_layer_key(out_consts, lyr)
        gw_l = _normalize_gw_seq(_lookup_layer_key(ds_gw, lyr))
        if m_l is None:
            raise ValueError(f"diagnostics missing output constants for active layer {lyr} (issue #1405)")
        if protect_gate_write and lyr not in final_layers and (not gw_l or lyr in missing_next_gw):
            layer_summary = _lookup_layer_key(summary_by_layer, lyr)
            if _final_layer_has_mixer(layer_summary, summary):
                raise ValueError(
                    f"diagnostics missing complete downstream gate/write matrices (final mixer) for final active "
                    f"layer {lyr} (issue #1405)"
                )
            if downstream_scope == "all" and _model_missing_final_mixer_gate_write(
                summary,
                final_mixer_gw_present=_final_mixer_gw_present_from_diagnostics(diagnostics, require_explicit=True),
            ):
                raise ValueError(
                    f"diagnostics missing complete downstream gate/write matrices (final mixer under "
                    f"downstream_scope='all') for active layer {lyr} (issue #1405)"
                )
            raise ValueError(
                f"diagnostics missing complete downstream gate/write matrices for non-final active layer {lyr} "
                "(issue #1405)"
            )
        if row_map is not None:
            if lyr not in row_map:
                raise ValueError(f"rows_by_layer missing active layer {lyr} (issue #1511)")
            row_idx = row_map[lyr]
            if row_idx < 0 or row_idx >= int(direction.shape[0]):
                raise ValueError(
                    f"rows_by_layer[{lyr}]={row_idx} out of range for direction with {int(direction.shape[0])} rows "
                    "(issue #1511)"
                )
            base_d = direction[row_idx]
        else:
            base_d = direction
        rp, rep = project_direction_to_protected_nullspace(
            base_d,
            constants=(m_l if mode == "nullspace" else None),
            gate_write_matrices=gw_l if protect_gate_write else None,
            min_retention=min_retention,
            normalize=True,
        )
        rp2d = rp.unsqueeze(0) if rp.dim() == 1 else rp
        projected_by_layer[lyr] = rp2d.detach().to(dtype=torch.float32)
        const_by_layer[lyr] = m_l.detach().to(dtype=torch.float32)
        meta_by_layer[lyr] = rep

    handles = []

    def _make_hook(lyr: int, alpha_val: float):
        rp_cpu = projected_by_layer[lyr]
        m_cpu = const_by_layer[lyr]
        cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

        def _hook(_mod, _inputs, output):
            primary = output[0] if isinstance(output, tuple) else output
            if not isinstance(primary, torch.Tensor):
                return output
            reshaped_from_3d = False
            if primary.dim() == 4:
                s4 = primary
            elif (
                primary.dim() == 3 and cfg_streams and hidden
                and int(primary.shape[-1]) == int(cfg_streams) * int(hidden)
            ):
                s4 = primary.reshape(primary.shape[0], primary.shape[1], int(cfg_streams), int(hidden))
                reshaped_from_3d = True
            else:
                return output
            key = (s4.device, torch.float32)
            pair = cache.get(key)
            if pair is None:
                pair = (rp_cpu.to(device=s4.device, dtype=torch.float32),
                        m_cpu.to(device=s4.device, dtype=torch.float32))
                cache[key] = pair
            rp_d, m_d = pair
            x32 = s4.to(torch.float32)
            if mode == "nullspace":
                x32 = x32 - alpha_val * ((x32 @ rp_d.T) @ rp_d)
            elif center_source == "live":
                n_pos = int(x32.shape[0]) * int(x32.shape[1])
                if n_pos <= 1:
                    raise ValueError(
                        "mhc_centered_stream_hook(mode='centered', center_source='live') requires B*T > 1 "
                        "positions; use center_source='calibration' or mode='nullspace' for single-token decode "
                        "(issue #1405)"
                    )
                m_b = x32.mean(dim=(0, 1), keepdim=True)
                x32 = x32 - alpha_val * (((x32 - m_b) @ rp_d.T) @ rp_d)
            else:
                m_b = m_d.view(1, 1, m_d.shape[0], m_d.shape[1])
                x32 = x32 - alpha_val * (((x32 - m_b) @ rp_d.T) @ rp_d)
            out_t = x32.to(dtype=primary.dtype)
            if reshaped_from_3d:
                out_t = out_t.reshape(primary.shape)
            return (out_t, *output[1:]) if isinstance(output, tuple) else out_t

        return _hook

    try:
        for lyr in sorted(projected_by_layer):
            handles.append(layers[lyr].register_forward_hook(_make_hook(lyr, float(alphas[lyr]))))
    except BaseException:
        for h in handles:
            h.remove()
        handles.clear()
        raise

    class _MhcStreamHookHandle:
        def __init__(self) -> None:
            self._handles = handles
            self.projected_by_layer = projected_by_layer
            self.excluded_layers = sorted(excluded)
            self.meta_by_layer = meta_by_layer

        def remove(self) -> None:
            for h in self._handles:
                h.remove()
            self._handles = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.remove()

    return _MhcStreamHookHandle()


@torch.no_grad()
def collect_mhc_ballast_diagnostics(
    model,
    tokenizer,
    prompt_set: PromptSet,
    *,
    batch_size: int = 8,
    device: str | None = None,
    constant_ratio_threshold: float = DEFAULT_BALLAST_CONSTANT_RATIO,
    negligible_write_threshold: float = DEFAULT_MHC_NEGLIGIBLE_WRITE_THRESHOLD,
    protect_early_layers: int = DEFAULT_PROTECT_EARLY_LAYERS,
) -> dict[str, Any]:
    """Run calibration prompts through a multi-stream Gated Residual / mHC model using O(1)-memory streaming
    float64 moment accumulators and diagnose:
      - Per-layer input & output stream constants m^{in}_{l,i}, m^{out}_{l,i} and constant energy ratios;
      - Eq.2 relative write energies e_{l,i} = E[(s_{i,t}^l)^2 ||y_t^l||^2] / E[||R^{in}_{i,t}^l||^2];
      - Bias-free gate/write weight matrices (W_d, W_w) and downstream layer l+1 gate/write mappings
        (arXiv:2612.18878, issue #1405).
    """
    device = device or real_device(model)
    _decoder_path, layers = text_decoder_layers(model)
    if not layers:
        raise ValueError("model exposes no decoder layers for mHC ballast diagnostics (issue #1405)")
    config = getattr(model, "config", None)
    cfg_streams = hyper_connection_streams(config)
    hidden, _ = hidden_size_from(config)

    in_count: dict[int, int] = {}
    in_sum: dict[int, torch.Tensor] = {}
    in_sq: dict[int, torch.Tensor] = {}
    out_count: dict[int, int] = {}
    out_sum: dict[int, torch.Tensor] = {}
    out_sq: dict[int, torch.Tensor] = {}
    write_sq: dict[int, torch.Tensor] = {}
    read_abs: dict[int, torch.Tensor] = {}
    sub_out_sum: dict[int, torch.Tensor] = {}
    capture_pos: dict[int, str] = {}

    gw_by_layer: dict[int, list[torch.Tensor]] = {}
    intra_mlp_gw_by_layer: dict[int, list[torch.Tensor]] = {}
    skipped_gw_by_layer: dict[int, list[dict[str, Any]]] = {}
    for i, block in enumerate(layers):
        found_gw, skipped_gw = block_gate_write_matrices(block, hidden_size=hidden, return_skipped=True)
        entry_mats: list[torch.Tensor] = []
        intra_mats: list[torch.Tensor] = []
        for gw_name, gw_t in found_gw.items():
            t_cpu = gw_t.to(device="cpu")
            if _is_intra_block_mlp_hc_name(gw_name):
                intra_mats.append(t_cpu)
            else:
                entry_mats.append(t_cpu)
        # Keep all block matrices in gw_by_layer while also indexing intra-block MLP HC wrappers separately so
        # attention writers in 2-HC blocks (e.g. Qwen4Exp) protect same-layer mlp_hyper_connection (PR #1425 Major 2).
        gw_by_layer[i] = entry_mats + intra_mats
        if intra_mats:
            intra_mlp_gw_by_layer[i] = intra_mats
        skipped_gw_by_layer[i] = skipped_gw

    # Collect Qwen4-style model-level final `hyper_connection_mixer` gate/write matrices so the last decoder
    # layer's writer outputs protect the final mixer before `lm_head` (issue #1511).
    final_mixer_path, final_mixer = _gated_residual_final_mixer(model)
    final_mixer_gw: list[torch.Tensor] = []
    if final_mixer is not None:
        final_found, final_skipped = block_gate_write_matrices(
            final_mixer, hidden_size=hidden, return_skipped=True
        )
        final_mixer_gw = [gw_t.to(device="cpu") for gw_t in final_found.values()]
        if final_skipped:
            last_idx = len(layers) - 1
            skipped_gw_by_layer.setdefault(last_idx, []).extend(
                {**item, "name": f"{final_mixer_path}.{item['name']}" if final_mixer_path else item["name"]}
                for item in final_skipped
            )

    def _is_stream_shape(tensor: Any) -> bool:
        if not isinstance(tensor, torch.Tensor):
            return False
        if tensor.dim() == 4:
            return True
        return bool(
            tensor.dim() == 3 and cfg_streams and hidden and int(tensor.shape[-1]) == int(cfg_streams) * int(hidden)
        )

    def _to_streams_4d(tensor: Any) -> torch.Tensor | None:
        if not isinstance(tensor, torch.Tensor):
            return None
        if tensor.dim() == 4:
            return tensor.detach().to(device="cpu", dtype=torch.float64)
        if tensor.dim() == 3 and cfg_streams and hidden and int(tensor.shape[-1]) == int(cfg_streams) * int(hidden):
            b, t, _ = tensor.shape
            return tensor.detach().to(device="cpu", dtype=torch.float64).reshape(b, t, int(cfg_streams), int(hidden))
        return None

    current_valid_mask: list[torch.Tensor | None] = [None]

    def _mask_select(flat_t: torch.Tensor, *, where: str) -> torch.Tensor:
        vm = current_valid_mask[0]
        if vm is None:
            return flat_t
        if int(vm.numel()) != int(flat_t.shape[0]):
            raise ValueError(
                f"attention_mask token count ({int(vm.numel())}) does not match {where} token count "
                f"({int(flat_t.shape[0])}); refusing to silently drop padding mask (issue #1405)"
            )
        return flat_t[vm]

    def _accum_stream(
        t4: torch.Tensor,
        layer_idx: int,
        counts: dict[int, int],
        sums: dict[int, torch.Tensor],
        sqs: dict[int, torch.Tensor],
        where: str,
    ) -> int:
        flat = _mask_select(t4.reshape(-1, int(t4.shape[-2]), int(t4.shape[-1])), where=where)
        n = int(flat.shape[0])
        if n == 0:
            return 0
        s_vec = flat.sum(dim=0)
        sq_vec = (flat * flat).sum(dim=-1).sum(dim=0)
        counts[layer_idx] = counts.get(layer_idx, 0) + n
        sums[layer_idx] = s_vec if layer_idx not in sums else (sums[layer_idx] + s_vec)
        sqs[layer_idx] = sq_vec if layer_idx not in sqs else (sqs[layer_idx] + sq_vec)
        return n

    handles = []
    for idx, block in enumerate(layers):
        def _post_hook(mod, inputs, kwargs, output, layer_idx=idx):
            in_primary = inputs[0] if inputs else None
            if in_primary is None and isinstance(kwargs, Mapping):
                for key in ("hidden_states", "x", "inputs", "stream_states", "streams"):
                    cand = kwargs.get(key)
                    if isinstance(cand, torch.Tensor):
                        in_primary = cand
                        break
                if in_primary is None:
                    _skip_kw = {
                        "attention_mask", "causal_mask", "position_ids", "cache_position",
                        "past_key_values", "position_embeddings", "cu_seqlens",
                    }
                    for k_name, cand in kwargs.items():
                        if k_name in _skip_kw or "mask" in str(k_name).lower():
                            continue
                        if isinstance(cand, torch.Tensor) and cand.is_floating_point() and _is_stream_shape(cand):
                            in_primary = cand
                            break
            out_primary = output[0] if isinstance(output, tuple) else output
            s_in = _to_streams_4d(in_primary)
            s_out = _to_streams_4d(out_primary)
            if s_in is not None:
                _accum_stream(s_in, layer_idx, in_count, in_sum, in_sq, f"layer {layer_idx} input streams")
            if s_out is not None:
                _accum_stream(s_out, layer_idx, out_count, out_sum, out_sq, f"layer {layer_idx} output streams")
            if s_in is not None and s_out is not None:
                capture_pos[layer_idx] = "input+output"
            elif s_in is not None:
                capture_pos[layer_idx] = "input"
            elif s_out is not None:
                capture_pos[layer_idx] = "output"

            wd = getattr(mod, "last_write_delta", None)
            if isinstance(wd, torch.Tensor):
                w4 = _to_streams_4d(wd)
                if w4 is not None:
                    w_flat = _mask_select(
                        w4.reshape(-1, int(w4.shape[-2]), int(w4.shape[-1])),
                        where=f"layer {layer_idx} write_delta",
                    )
                    w_sq = (w_flat * w_flat).sum(dim=-1).sum(dim=0)
                    write_sq[layer_idx] = w_sq if layer_idx not in write_sq else (write_sq[layer_idx] + w_sq)
            else:
                wg = getattr(mod, "last_write_gate", None)
                yo = getattr(mod, "last_sublayer_output", None)
                if isinstance(wg, torch.Tensor) and isinstance(yo, torch.Tensor):
                    wg_f = _mask_select(
                        wg.detach().to(device="cpu", dtype=torch.float64).reshape(-1, int(wg.shape[-1])),
                        where=f"layer {layer_idx} write_gate",
                    )
                    yo_f = _mask_select(
                        yo.detach().to(device="cpu", dtype=torch.float64).reshape(-1, int(yo.shape[-1])),
                        where=f"layer {layer_idx} sublayer_output",
                    )
                    y_sq = (yo_f * yo_f).sum(dim=-1, keepdim=True)
                    w_sq = ((wg_f * wg_f) * y_sq).sum(dim=0)
                    write_sq[layer_idx] = w_sq if layer_idx not in write_sq else (write_sq[layer_idx] + w_sq)
                    yo_s = yo_f.sum(dim=0)
                    sub_out_sum[layer_idx] = yo_s if layer_idx not in sub_out_sum else (sub_out_sum[layer_idx] + yo_s)
            rg = getattr(mod, "last_read_gate", None)
            if isinstance(rg, torch.Tensor):
                rg_f = _mask_select(
                    rg.detach().to(device="cpu", dtype=torch.float64).reshape(-1, int(rg.shape[-1])),
                    where=f"layer {layer_idx} read_gate",
                )
                r_sum = rg_f.abs().sum(dim=0)
                read_abs[layer_idx] = r_sum if layer_idx not in read_abs else (read_abs[layer_idx] + r_sum)

        handles.append(block.register_forward_hook(_post_hook, with_kwargs=True))

    # Inspect model.forward signature once upfront instead of catching TypeError (which could double-accumulate hooks).
    pass_use_cache = False
    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        if "use_cache" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            pass_use_cache = True
    except (TypeError, ValueError):
        pass_use_cache = False

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        prompts = list(prompt_set.prompts)
        step = max(int(batch_size or 1), 1)
        with torch.no_grad():
            for start in range(0, len(prompts), step):
                batch = prompts[start: start + step]
                enc = _build_inputs(tokenizer, batch, device)
                am = enc.get("attention_mask") if hasattr(enc, "get") else None
                current_valid_mask[0] = (
                    am.detach().to(device="cpu").reshape(-1).bool() if isinstance(am, torch.Tensor) else None
                )
                if pass_use_cache:
                    model(**enc, use_cache=False)
                else:
                    model(**enc)
    finally:
        current_valid_mask[0] = None
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    observed_layers = sorted(set(in_count) | set(out_count))
    if not observed_layers:
        raise ValueError(
            "no multi-stream residual tensors (B, T, S, H) or (B, T, S*H) were observed on decoder blocks "
            "during calibration forward passes (issue #1405)"
        )

    diag = _finalize_stream_diagnostics_from_moments(
        observed_layers,
        in_count=in_count,
        in_sum=in_sum,
        in_sq=in_sq,
        out_count=out_count,
        out_sum=out_sum,
        out_sq=out_sq,
        write_sq=write_sq,
        read_abs=read_abs,
        sublayer_out_sum=sub_out_sum,
        gw_by_layer=gw_by_layer,
        intra_block_mlp_gw_by_layer=intra_mlp_gw_by_layer,
        final_mixer_gw=final_mixer_gw,
        final_mixer_path=final_mixer_path,
        final_mixer_present=(final_mixer is not None),
        skipped_gw_by_layer=skipped_gw_by_layer,
        constant_ratio_threshold=constant_ratio_threshold,
        negligible_write_threshold=negligible_write_threshold,
        protect_early_layers=protect_early_layers,
        stream_capture_position=capture_pos,
        num_layers=len(layers),
        allow_input_as_output_fallback=False,
    )
    diag["constraints"] = build_mhc_ballast_constraints(diag, target="writer")
    return diag


# ---------------------------------------------------------------------------
# Gated Residual Hyper-Connections (Qwen4-MoE: `attn_hyper_connection`,
# `mlp_hyper_connection`, and final `hyper_connection_mixer`; issue #1401).
# ---------------------------------------------------------------------------
GATED_RESIDUAL_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"qwen4_moe", "qwen4_moe_text"})
GATED_RESIDUAL_LAYER_ATTRS: tuple[str, str] = ("attn_hyper_connection", "mlp_hyper_connection")
GATED_RESIDUAL_FINAL_MIXER_NAME = "hyper_connection_mixer"


def is_supported_gated_residual_hc_config(config: Any) -> bool:
    """Whether `config` declares a supported multi-stream gated-residual HC architecture (issue #1401).

    Used before weights load (e.g. `ConfigOnlyModel` during deferred server release) so known gated-residual
    architectures proceed to structural verification on the loaded model while unknown multi-stream configs fail fast.
    """
    from ..edit.weights import model_types_of

    if hyper_connection_streams(config) is None:
        return False
    return any(mt in GATED_RESIDUAL_SUPPORTED_MODEL_TYPES for mt in model_types_of(config))


def _gated_residual_final_mixer(model: Any) -> tuple[str | None, nn.Module | None]:
    """Locate the final `hyper_connection_mixer` (`streams * hidden -> hidden`) before `lm_head`."""
    decoder = model.get_decoder() if callable(getattr(model, "get_decoder", None)) else None
    inner = getattr(model, "model", None)
    candidates = [
        ("", model),
        ("model", inner),
        ("model.language_model", getattr(inner, "language_model", None)),
        ("language_model", getattr(model, "language_model", None)),
        ("transformer", getattr(model, "transformer", None)),
        ("decoder", decoder),
    ]
    seen: set[int] = set()
    for prefix, holder in candidates:
        if holder is None or id(holder) in seen:
            continue
        seen.add(id(holder))
        mixer = getattr(holder, GATED_RESIDUAL_FINAL_MIXER_NAME, None)
        if isinstance(mixer, nn.Module):
            path = f"{prefix}.{GATED_RESIDUAL_FINAL_MIXER_NAME}" if prefix else GATED_RESIDUAL_FINAL_MIXER_NAME
            return path, mixer
    return None, None


def _is_gated_residual_module(module: Any, streams: int, hidden: int, *, expect_combine: bool) -> bool:
    """Verify a module matches `Qwen4MoeTextGatedResidual`'s contraction/injection topology and widths."""
    if not isinstance(module, nn.Module):
        return False
    hc_norm = getattr(module, "hc_norm", None)
    mix_down = getattr(module, "input_mix_weight_down", None)
    mix_up = getattr(module, "input_mix_weight_up", None)
    inject = getattr(module, "block_inject_weight", None)
    if not (isinstance(hc_norm, nn.Module) and isinstance(mix_down, nn.Module) and isinstance(mix_up, nn.Module)):
        return False
    if expect_combine:
        if not isinstance(inject, nn.Module):
            return False
    elif inject is not None:
        return False

    stream_width = int(streams) * int(hidden)
    norm_w = getattr(hc_norm, "weight", None)
    if isinstance(norm_w, torch.Tensor) and int(norm_w.numel()) != stream_width:
        return False
    down_in = getattr(mix_down, "in_features", None)
    if down_in is not None and int(down_in) != stream_width:
        return False
    up_out = getattr(mix_up, "out_features", None)
    if up_out is not None and int(up_out) != stream_width:
        return False
    if expect_combine:
        inj_in = getattr(inject, "in_features", None)
        inj_out = getattr(inject, "out_features", None)
        if inj_in is not None and int(inj_in) != stream_width:
            return False
        if inj_out is not None and int(inj_out) != int(streams):
            return False
    return True


def gated_residual_hc_structure(model: Any) -> dict[str, Any] | None:
    """Inspect whether `model` implements Qwen4-style multi-stream Gated Residual Hyper-Connections (issue #1401).

    Returns `None` for single-stream models and for unsupported multi-stream architectures so the safety guard in
    `find_edit_modules` and `cmd_extract` still refuses unknown multi-stream layouts.
    """
    config = getattr(model, "config", None)
    if not is_supported_gated_residual_hc_config(config):
        return None
    streams = hyper_connection_streams(config)
    if not streams:
        return None
    hidden, hidden_named_by = hidden_size_from(config)
    if hidden is None or int(hidden) <= 0:
        return None
    decoder_path, layers = text_decoder_layers(model)
    if not layers:
        return None

    attn_hc_modules: list[tuple[str, nn.Module]] = []
    mlp_hc_modules: list[tuple[str, nn.Module]] = []
    ple_layers: list[int] = []
    prefix = f"{decoder_path}." if decoder_path else "layers."
    for idx, layer in enumerate(layers):
        attn_hc = getattr(layer, "attn_hyper_connection", None)
        mlp_hc = getattr(layer, "mlp_hyper_connection", None)
        if not (
            _is_gated_residual_module(attn_hc, streams, int(hidden), expect_combine=True)
            and _is_gated_residual_module(mlp_hc, streams, int(hidden), expect_combine=True)
        ):
            return None
        attn_hc_modules.append((f"{prefix}{idx}.attn_hyper_connection", attn_hc))
        mlp_hc_modules.append((f"{prefix}{idx}.mlp_hyper_connection", mlp_hc))
        if getattr(layer, "ple", None) is not None:
            ple_layers.append(idx)

    final_mixer_path, final_mixer = _gated_residual_final_mixer(model)
    if not _is_gated_residual_module(final_mixer, streams, int(hidden), expect_combine=False):
        return None

    return {
        "streams": int(streams),
        "hidden": int(hidden),
        "hidden_named_by": hidden_named_by,
        "stream_width": int(streams) * int(hidden),
        "decoder_path": decoder_path,
        "num_layers": len(layers),
        "attn_hc_modules": attn_hc_modules,
        "mlp_hc_modules": mlp_hc_modules,
        "final_mixer_path": final_mixer_path,
        "final_mixer": final_mixer,
        "ple_layers": ple_layers,
    }


def gated_residual_hc_record(model: Any) -> dict[str, Any] | None:
    """YAML/JSON-safe provenance record describing Gated Residual HC extraction and edit geometry (issue #1401)."""
    info = gated_residual_hc_structure(model)
    if info is None:
        return None
    n_layers = info["num_layers"]
    hidden = info["hidden"]
    streams = info["streams"]
    stream_width = info["stream_width"]
    return {
        "mode": "gated_residual_pre_norm_stream_mean",
        "streams": streams,
        "hidden_size": hidden,
        "stream_width": stream_width,
        "num_layers": n_layers,
        "decoder_path": info["decoder_path"],
        "final_mixer_path": info["final_mixer_path"],
        "ple_layers": list(info["ple_layers"]),
        "extraction_points": (
            f"row l (0..{n_layers - 1}) reads layers[l].attn_hyper_connection pre-hook input (width {stream_width}) "
            f"averaged across the {streams} residual streams to width {hidden} BEFORE hc_norm and input_mix_weight; "
            f"row {n_layers} reads {info['final_mixer_path']} output (width {hidden}) before lm_head (issue #1401)"
        ),
        "edit_space": (
            f"{hidden}-dimensional sublayer output projections (linear_attn.out_proj, self_attn.o_proj, "
            "mlp.shared_expert.down_proj, mlp.experts.down_proj); PLE residual writeback paths are not edited"
        ),
        "ple_writeback_edited": False,
        "ple_note": (
            f"PLE layer(s) {list(info['ple_layers'])} inject per-layer embeddings via value_proj/conv/gate into the "
            "4-stream residual before attn_hyper_connection; those PLE writeback projections are left unedited and any "
            "refusal signal entering through PLE is not directly projected out by sublayer output edits (issue #1401)."
        ),
        "sublayer_output_hook_equals_weight_edit": True,
        "sublayer_output_equivalence_note": (
            "Each sublayer writes y in R^hidden and the layer injects beta_s * y into each stream s with a "
            "per-stream scalar beta_s = block_inject_weight(...)[s]; scalar multiplication commutes with "
            "(I - alpha * r r^T), so hooking sublayer outputs matches weight projection exactly on edited modules."
        ),
        "extraction_space_matches_writeback": True,
        "extraction_to_writeback_linear": True,
        "nonlinearity_note": (
            "Reading the pre-hook input of attn_hyper_connection averaged across streams places extracted directions "
            "in the exact pre-hc_norm hidden_size coordinate space where sublayer output projections write "
            "(h_mean = e + sum_k mean_s(beta_{k,s}) * y_k + PLE). For fixed per-stream scalars beta_{k,s}, "
            "(I - alpha * r r^T) commutes linearly with writeback into every stream and into the stream mean. "
            "Downstream layers still pass streams through hc_norm and input-dependent gates (input_mix_weight_down/up, "
            "block_inject_weight), which respond nonlinearly to upstream stream changes as in standard pre-norm models."
        ),
    }


class _GatedResidualCapture:
    """Hook capture handle collecting `(L + 1)` `hidden_size` residual states per forward pass (issue #1401).

    Rows `0 .. L - 1` read `layers[l].attn_hyper_connection` pre-hook inputs (`width = streams * hidden`) averaged
    across streams before `hc_norm` and `input_mix_weight`, so extracted directions live in the exact pre-norm
    `hidden_size` space that sublayer output projections (`W_out`) write into. Row `L` reads `final_mixer` output.
    """

    def __init__(self, info: dict[str, Any]):
        self.info = info
        self.num_layers: int = info["num_layers"]
        self.streams: int = info["streams"]
        self.hidden: int = info["hidden"]
        self.stream_width: int = info["stream_width"]
        self._slots: list[list[torch.Tensor]] = [[] for _ in range(self.num_layers + 1)]
        self._handles: list[Any] = []

    def clear(self) -> None:
        for slot in self._slots:
            slot.clear()

    def attach(self) -> None:
        for idx, (_path, mod) in enumerate(self.info["attn_hc_modules"]):
            def _attn_pre_hook(_module, args, kwargs=None, slot_idx=idx, where=_path):
                tensor = args[0] if args else (kwargs.get("hyper_input") if isinstance(kwargs, dict) else None)
                if not torch.is_tensor(tensor):
                    return
                if int(tensor.shape[-1]) != self.stream_width:
                    raise ValueError(
                        f"gated-residual pre-hook at {where} received width {int(tensor.shape[-1])}, "
                        f"expected stream_width={self.stream_width} ({self.streams} * {self.hidden}) (issue #1401)"
                    )
                contracted = (
                    tensor.detach()
                    .unflatten(-1, (self.streams, self.hidden))
                    .mean(dim=-2, dtype=torch.float32)
                    .to(tensor.dtype)
                )
                self._slots[slot_idx].append(contracted)

            try:
                self._handles.append(mod.register_forward_pre_hook(_attn_pre_hook, with_kwargs=True))
            except TypeError:
                self._handles.append(mod.register_forward_pre_hook(_attn_pre_hook))

        def _final_hook(_module, _args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(tensor):
                self._slots[self.num_layers].append(tensor.detach())

        self._handles.append(self.info["final_mixer"].register_forward_hook(_final_hook))

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def take(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = []
        for idx, slot in enumerate(self._slots):
            if not slot:
                where = (
                    self.info["final_mixer_path"]
                    if idx == self.num_layers
                    else self.info["attn_hc_modules"][idx][0]
                )
                raise ValueError(
                    f"gated-residual contraction hook at {where} did not fire during forward pass (issue #1401)"
                )
            tensor = slot[-1]
            if int(tensor.shape[-1]) != self.hidden:
                where = (
                    self.info["final_mixer_path"]
                    if idx == self.num_layers
                    else self.info["attn_hc_modules"][idx][0]
                )
                raise ValueError(
                    f"gated-residual contraction at {where} produced width {int(tensor.shape[-1])}, "
                    f"expected hidden_size={self.hidden} (issue #1401)"
                )
            out.append(tensor)
        return tuple(out)


def capture_gated_residual_hidden_states(model: Any):
    """Context manager capturing `(L + 1)` contracted `(B, S, hidden)` states on a gated-residual HC model."""
    from contextlib import contextmanager

    info = gated_residual_hc_structure(model)
    if info is None:
        raise ValueError(
            "model does not match the gated-residual hyper-connection structure required for mixed_input capture "
            "(issue #1401)"
        )

    @contextmanager
    def _ctx():
        cap = _GatedResidualCapture(info)
        try:
            cap.attach()
            yield cap
        finally:
            cap.remove()

    return _ctx()
