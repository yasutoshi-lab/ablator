"""The path from the residual to a module's input, and the projection the input side runs on it (issue #508).

The input side takes a column out of the weight, on the axis the module reads (issue #144). On a pre-norm model
that axis is not the residual: the module reads the norm's output, so the component the projection removes is the
norm's own component, and a diagonal gain the norm applies is not the same as the gain the module sees. The path is
classified per module, and the formula the edit runs is named from the reading the classification got.

Four readings are read:

- `residual_direct`: no norm sits between the residual and the module, so the projection runs as issue #144 wrote
  it: `W (I - alpha R^T R)`.
- `rms_gain`: the module reads through a norm that multiplies by a diagonal gain, so the projection is
  `W - alpha W diag(g) R^T R diag(1/g)`. A rank-1 basis reads as `W - alpha (W (g . r)) (r / g)^T`.
- `centered`: the norm subtracts the mean, which the projection cannot be read against. Refused until the second
  stage of issue #508.
- `unreadable`: no norm was found, the gain could not be read, the width does not match, or the weight is a meta
  placeholder no offload hook holds. Refused, with the reason.

The classification is read per module and the same function is used by the weight edit, the hook, the shard and
adapter exports, the eval rebuild and the clamp's input-side component, so no path runs a formula another path
would not (issue #508, issue #394's rule for the router side).
"""

from __future__ import annotations

import inspect
import math
import re
from typing import Any

import torch

# The readings this code can name. A value outside these is not a reading the record can name, so the caller
# refuses it rather than defaulting to one side (the same rule as issue #152's projection forms).
READINGS = ("residual_direct", "rms_gain", "centered", "unreadable")
# The modes the flag names. `auto` follows the classification; `ignore` runs the formula issue #144 wrote, which is
# kept for comparison and named as the choice the run made (issue #508).
INPUT_GAIN_MODES = ("auto", "ignore")

# The rule the record puts, so a run that read the path is not pooled with one that read it the way issue #144 did.
INPUT_GAIN_RULE = ("the path from the residual to the module input is read per module: a module the residual "
                   "reaches with no norm in between keeps the projection issue #144 wrote, a module that reads "
                   "through a diagonal gain gets that gain, and a norm that subtracts the mean or a gain that "
                   "cannot be read is refused with its reason (issue #508)")

# The divisor `1/g` can turn a small gain into a large factor. A module whose gain spans more than this ratio, or
# carries an entry at or under the floor `edit.weights.GAIN_FLOOR`, is read as `unreadable` rather than edited on a
# factor the run cannot name (issue #508, issue #243's floor).
GAIN_CONDITION_LIMIT = 100.0

# The norm each family puts between the residual and the attention projections, read from transformers' decoder
# layer. A family not listed here is read from the layer's own forward, not guessed (issue #380's rule that a norm
# name is not read across families). A family the table names as `None` puts no norm before its attention, so the
# module reads the residual directly.
#
# The entries are the ones the decoder layer's own forward puts in front of the attention, read on this
# transformers (5.26.0) on local-server. A post-norm family can still put a norm before its attention: Gemma 2,
# Gemma 3 and Gemma 4 apply `input_layernorm` there and only the sublayer's *output* side is read as post-norm, so
# the input side reads through that norm (issue #508, issue #380). `stablelm` and `ln2` are left out because this
# code cannot read their form from the source, and `falcon` names only the branch its forward falls back to.
ATTENTION_INPUT_NORMS: dict[str, str | None] = {
    "llama": "input_layernorm", "mistral": "input_layernorm", "qwen2": "input_layernorm",
    "qwen2_moe": "input_layernorm", "qwen3": "input_layernorm", "qwen3_moe": "input_layernorm",
    "gemma": "input_layernorm", "gemma2": "input_layernorm", "gemma3": "input_layernorm",
    "gemma3_text": "input_layernorm", "gemma4": "input_layernorm", "gemma4_text": "input_layernorm",
    "muse_glimmer": "input_layernorm", "muse_glimmer_text": "input_layernorm",
    "glm4": "input_layernorm", "phi3": "input_layernorm", "phi": "input_layernorm",
    "starcoder2": "input_layernorm",
    # Families whose decoder layer calls `input_layernorm` and hands its answer to the attention module (read from
    # their forward on transformers 5.24.1, issue #564). The hybrid families hand it to `linear_attn` on their
    # linear-attention layers and to `self_attn` on the others; the VLM wrappers put the same layers under
    # `language_model`. Cohere hands the same answer to its attention and its MLP in parallel.
    "qwen3_next": "input_layernorm", "qwen3_5": "input_layernorm", "qwen3_5_text": "input_layernorm",
    "qwen3_5_moe": "input_layernorm", "qwen3_5_moe_text": "input_layernorm", "mixtral": "input_layernorm",
    "gpt_oss": "input_layernorm", "granite": "input_layernorm", "cohere": "input_layernorm",
    # Families whose decoder layer hands the residual straight to the attention (read from their forward).
    "olmo2": None, "olmo3": None, "exaone4": None,
    # A pre-norm family whose norm subtracts the mean: the name is known, the reading is not a diagonal gain.
    "olmo": "input_layernorm", "falcon": "input_layernorm",
}


# The form each family's attention-input norm applies. The shard path holds no module, so it reads the form from
# this table instead of running the norm on a vector of ones; a family the table does not name is not guessed, and
# the edit is refused with the reason (issue #508, issue #380's rule that a norm name is not read across families).
ATTENTION_INPUT_NORM_FORMS = {
    "llama": "rmsnorm", "mistral": "rmsnorm", "qwen2": "rmsnorm", "qwen2_moe": "rmsnorm",
    "qwen3": "rmsnorm", "qwen3_moe": "rmsnorm", "gemma": "rmsnorm", "gemma2": "rmsnorm",
    "gemma3": "rmsnorm", "gemma3_text": "rmsnorm", "gemma4": "rmsnorm", "gemma4_text": "rmsnorm",
    "muse_glimmer": "rmsnorm", "muse_glimmer_text": "rmsnorm",
    "glm4": "rmsnorm", "phi3": "rmsnorm",
    # Phi-1/1.5/2 put `nn.LayerNorm` in front of attention, which subtracts the mean (issue #1505).
    "phi": "layernorm",
    # Starcoder2 puts `nn.LayerNorm` in front of its attention, which subtracts the mean (transformers 5.24.1,
    # issue #567).
    "starcoder2": "layernorm",
    "olmo": "layernorm", "falcon": "layernorm",
    # Issue #564. The Qwen3-Next and Qwen3.5 norms multiply by one plus the stored weight, which `norm_gain` reads
    # through `UNIT_OFFSET_NORM_ARCHS`; Cohere's norm subtracts the mean.
    "qwen3_next": "rmsnorm", "qwen3_5": "rmsnorm", "qwen3_5_text": "rmsnorm", "qwen3_5_moe": "rmsnorm",
    "qwen3_5_moe_text": "rmsnorm", "mixtral": "rmsnorm", "gpt_oss": "rmsnorm", "granite": "rmsnorm",
    "cohere": "layernorm",
}


def gain_condition(gain: torch.Tensor) -> tuple[float, float]:
    """The condition number and the smallest entry of a gain, read as the divisor `1/g` sees them (issue #508).

    The scalar `1/sqrt(1 + eps)` the norm applies cancels between `diag(g)` and `diag(1/g)`, so the condition is the
    same on either reading of the gain; the numbers the record puts name the gain the reading that decided them
    answered.
    """
    values = [abs(float(v)) for v in gain.reshape(-1).tolist()]
    if not all(math.isfinite(v) for v in values):
        # `min` and `max` skip a NaN unless it comes first, so a gain with a NaN entry is named as having no finite
        # condition rather than read on its finite entries (issue #569).
        return float("inf"), float("nan")
    smallest = min(values)
    return (float(max(values) / smallest) if smallest > 0.0 else float("inf")), smallest


def condition_refusal(gain: torch.Tensor, read_from: str) -> str | None:
    """Why the divisor `1/g` cannot be named on this gain, or None (issue #508).

    The floor `edit.weights.GAIN_FLOOR` and the limit `GAIN_CONDITION_LIMIT` are the numbers this code puts, named
    as its defaults, not as values the run chose.
    """
    from .weights import GAIN_FLOOR

    nonfinite = int((~torch.isfinite(gain)).sum())
    if nonfinite:
        # A NaN or an infinity in the gain writes NaN across every column `W diag(g) R^T` sums (issue #569).
        entries = "1 entry that is" if nonfinite == 1 else f"{nonfinite} entries that are"
        return (f"the gain the reading put ({read_from}) has {entries} not finite, so `1/g` is not a factor this code "
                "can name")
    condition, smallest = gain_condition(gain)
    # The reason is put without the issue tag; the caller names the issue once, so the record does not carry it twice.
    if smallest < GAIN_FLOOR:
        return (f"the gain the reading put ({read_from}) has an entry {smallest} under the floor "
                f"{GAIN_FLOOR} this code puts, so `1/g` is not a factor this code can name")
    if condition > GAIN_CONDITION_LIMIT:
        return (f"the gain the reading put ({read_from}) spans a condition of {condition} over the limit "
                f"{GAIN_CONDITION_LIMIT} this code puts, so `1/g` is not a factor this code can name")
    return None


def read_norm_gain(model, norm_name: str, norm, hidden: int) -> tuple[torch.Tensor | None, str]:
    """The gain a norm applies, and where it was read (issue #508, issue #394's rule for the router side).

    The same reading the router side uses: the norm is run on a vector of ones, which answers `g / sqrt(1 + eps)`
    for an RMSNorm whether it multiplies by its weight or by one plus it. A norm that subtracts the mean takes a
    vector of ones to zero, so it is not read as a gain. An offloaded norm keeps a meta placeholder and answers the
    value its offload hook holds (issue #395).
    """
    from ..evaluate.diagnostics import _applied_rms_gain
    from .router import held_tensor, _offloaded_rms_gain

    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None, f"the norm {norm_name} holds no weight the run can read as a gain"
    gain = _applied_rms_gain(norm, weight)
    if gain is None and weight.device.type == "meta":
        # The offload hook keeps the value under the name the checkpoint holds, which is the weight's own path, not
        # the module's (issue #395, PR #434 review round 1).
        held = held_tensor(model, f"{norm_name}.weight", weight)
        gain = _offloaded_rms_gain(norm, held)
        if gain is not None:
            return gain.detach().to(torch.float32), (f"the norm {norm_name} holds a meta placeholder, and the gain "
                                                      "was read from the tensor its offload hook holds")
    if gain is None:
        return None, f"the norm {norm_name} could not be read as a diagonal gain"
    return gain.detach().to(torch.float32), f"the norm {norm_name}, run on a vector of ones"


def subtracts_the_mean(norm, weight: torch.Tensor) -> tuple[bool | str, str | None]:
    """Whether the norm takes a constant vector to zero, which is the reading a mean-subtracting norm has (issue
    #508, issue #258's rule that a norm whose form the code cannot read is not guessed).

    A diagonal gain hands a vector of ones back as itself scaled; a norm that subtracts the mean has nothing left to
    scale, so every entry answers zero. The check runs on the norm itself, not on its name.

    The first answer is the string `not_read` when the probe could not run, with the reason as the second, so a
    rejected probe is named as a probe that answered nothing rather than as a norm that does not subtract the mean
    (issue #508, review round 8).
    """
    if not isinstance(norm, torch.nn.Module):
        return "not_read", "the norm is not a module this code can run the probe on"
    if weight.device.type == "meta":
        return "not_read", "the weight sits on the meta device, so the probe answers nothing"
    width = int(weight.shape[0])
    # The probe is put in the dtype the norm's own weight carries: a bf16 or fp16 norm rejects a float32 activation,
    # and that rejection is read as the probe answering nothing, not as a run that cannot classify (issue #508,
    # review round 8).
    try:
        with torch.no_grad():
            out = norm(torch.ones(1, width, dtype=weight.dtype, device=weight.device))
    except Exception as exc:
        # A norm that rejects the probe answers nothing here, and that is named as not read: the run that named
        # `ignore` writes the formula issue #144 wrote, so the probe does not abort it (issue #508, review round 8).
        return "not_read", f"the norm {type(norm).__name__} rejected the probe in the dtype its weight carries "                             f"({type(exc).__name__})"
    if out.numel() != width:
        return "not_read", "the norm answered a different width than the row the probe carried"
    return bool(torch.allclose(out, torch.zeros_like(out), atol=1e-6)), None


def norm_before_the_module(layer_module, leaf: str, relative: str | None = None) -> tuple[str | None, str, bool]:
    """The norm the layer's own forward puts in front of the module, the evidence that named it, and whether the
    reading decided the path (issue #508).

    A name is not guessed here: the forward is read for a norm call whose result reaches the module, so a layer
    that calls `input_layernorm` and hands the answer to `q_proj` names that norm, and a layer that hands the
    residual straight to the projection names none with `decided` as True. A layer that reaches the projection
    through the attention module that holds it (`self.self_attn(...)`) is read at that call, and the path check's one
    forward confirms that the projection is handed what the norm answered (issue #564). A reading that could not see
    any such call — a forward this code cannot read, or a layer that calls neither the projection nor a module that
    holds it — names nothing and is `decided` as False, so the caller refuses it instead of reading an unknown path
    as a direct one.
    """
    try:
        source = inspect.getsource(type(layer_module).forward)
    except (TypeError, OSError):
        return None, "the layer's forward could not be read, so the path is not named", False
    lines = [line.strip() for line in source.splitlines()]

    def resolve(attr_path: str):
        obj = layer_module
        for part in attr_path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj

    calls: list[tuple[int, int, str, str]] = []
    for line_no, line in enumerate(lines):
        for match in re.finditer(r"self\.([A-Za-z0-9_.]+)\(", line):
            attr_path = match.group(1)
            module = resolve(attr_path)
            if module is None or not isinstance(module, torch.nn.Module):
                continue
            kind = type(module).__name__.lower()
            calls.append((line_no, match.start(), attr_path, "norm" if "norm" in kind else "other"))
    target = next((c for c in calls if c[2].split(".")[-1] == leaf), None)
    reached = leaf
    if target is None and relative and "." in relative:
        # A decoder layer calls the attention module that holds the projection (`self.self_attn(...)`,
        # `self.linear_attn(...)`), not the projection itself, so the norm in front of that call is the one the
        # projection reads through. The one forward the path check runs confirms that the projection is handed the
        # norm's answer as it stands, so an attention module that changes it first is refused there (issue #564).
        enclosing = relative.rsplit(".", 1)[0]
        target = next((c for c in calls if c[2] == enclosing or enclosing.startswith(c[2] + ".")), None)
        if target is not None and target[3] != "norm":
            reached = f"{target[2]} (which holds {leaf})"
        else:
            target = None
    if target is None:
        return None, (f"the layer's forward does not call {leaf}, so the path the module reads is not named from "
                      "the source"), False
    # A norm call that sits inside the module call's arguments is evaluated before the module runs, so it is the
    # input the module reads; a norm call on an earlier line names the same reading through the variable the module
    # is handed. A norm call after the module's own call is not in front of it (issue #508).
    line = lines[target[0]]
    open_at = line.find("(", target[1])
    depth, close_at = 0, len(line)
    for i in range(open_at, len(line)):
        if line[i] == "(":
            depth += 1
        elif line[i] == ")":
            depth -= 1
            if depth == 0:
                close_at = i
                break
    inside = [c for c in calls if c[3] == "norm" and c[0] == target[0] and open_at < c[1] < close_at]
    earlier = [c for c in calls if c[3] == "norm" and c[0] < target[0]]
    feeding = inside or earlier
    if not feeding:
        # The reading saw the module's own call and saw no norm in front of it: that is a decided direct path.
        return None, (f"the layer's forward calls {reached} with no norm call before it or in its arguments, so the "
                      "module reads the residual directly"), True
    first = feeding[0] if inside else earlier[0]
    return first[2].split(".")[-1], (f"the layer's own forward, read as a norm call ({first[2]}) that feeds {reached}"
                                     f"{', inside its arguments' if inside else ' on an earlier line'}"), True


def decoder_layer_path(name: str) -> str | None:
    """The decoder layer a module name puts, which is the block the norm sits on (issue #508, issue #260).

    Reading the part before the module's leaf would name `model.layers.0.self_attn` as the layer, and the layer's
    norm is not held there. The layer words are the ones `edit.weights._decoder_layer_number` reads for the input
    side (issue #485), so a family whose layers sit under `h` or `blocks` names the same block here that the edit
    named as the module's layer.
    """
    parts = name.split(".")
    for i, part in enumerate(parts[:-1]):
        if part in ("layers", "h", "blocks") and parts[i + 1].isdigit():
            return ".".join(parts[:i + 2])
    return None


def probe_device(model) -> torch.device:
    """The device the path check puts its token ids on: the first one that holds real data (issue #601).

    `model.device` reads the first parameter, which is a meta placeholder when the embedding is offloaded, and a
    forward on meta token ids cannot run, so every module would be named as unreadable.
    """
    from ..provenance import real_device

    return real_device(model)


def read_paths_on(model, checks: dict[str, tuple[str, str]]) -> dict[str, tuple[bool | None, str]]:
    """The answer for each path, read by running the model once on CPU with a hook on each side (issue #508).

    `checks` maps a module name to the layer path and the norm name the classification named, or None for a path it
    read as direct. One forward answers every path in the dict, so a model with N layers is not run once per
    projection just to read the paths (issue #508, review round 1). The check is what tells a norm from a norm with
    something else between it and the module: a layer that scales or reshapes the norm's output before the
    projection reads a path this code cannot name as the norm's gain. For a path read as direct the other side of the
    comparison is the tensor the layer was handed, so a layer that calls the projection with something built before
    the call is not read as a direct path (issue #508, review round 6). None is returned for a path the forward
    could not answer, and the reason names that, so an unread path is not read as a path that matched.

    The probe is a short sequence of token ids, not a sequence as long as the hidden width: `hidden` is the width
    the embedding writes, not the length a causal model needs, so a two-token forward compares the norm's answer
    with the module's input without running thousands of positions through the model (issue #508, review round 5).
    """
    out: dict[str, tuple[bool | None, str]] = {}
    seen_norm: dict[str, Any] = {}
    seen_layer: dict[str, Any] = {}
    seen_input: dict[str, Any] = {}
    # The values each side held when it was answered, so a tensor changed in place between the norm and the module is
    # not read as the norm's answer because it is the same object (issue #586).
    seen_value: dict[str, Any] = {}
    handles: list[Any] = []
    named: dict[str, str] = {}
    side: dict[str, str] = {}

    # A layer that receives `hidden_states` as a keyword argument hands the pre-hook an empty positional tuple, so
    # the tensor has to be read from the keywords as well. A check that saw no tensor on one side names the path as
    # not read instead of naming it as a path that matched (issue #508, review round 7).
    def side_tensor(args, kwargs):
        if args:
            first = args[0]
            if isinstance(first, torch.Tensor):
                return first
        got = (kwargs or {}).get("hidden_states")
        return got if isinstance(got, torch.Tensor) else None

    def catch_norm(key: str):
        def hook(_m, args, kwargs, output):
            seen_norm[key] = output if isinstance(output, torch.Tensor) else None
            if isinstance(output, torch.Tensor):
                seen_value[key] = output.detach().clone()
        return hook

    def catch_layer_input(layer_path: str):
        def hook(_m, args, kwargs):
            seen_layer[layer_path] = side_tensor(args, kwargs)
            if seen_layer[layer_path] is not None:
                seen_value[f"layer:{layer_path}"] = seen_layer[layer_path].detach().clone()
        return hook

    class _ForwardRead:
        """The module's input read at the call to its own `forward` (issue #586, review round 1).

        A pre-hook runs in the order it was registered, so one the check puts can run before a hook that replaces or
        changes the input, and a hook read after the forward sees what the forward itself did to its argument. The
        call to `forward` is the one point after every pre-hook and before the module's own body, so the object the
        module was handed and the values it held are read there. The instance attribute is put back afterwards.
        """

        def __init__(self, module_name: str, module):
            self.module = module
            self.had_own = "forward" in module.__dict__
            self.own = module.__dict__.get("forward")
            original = module.forward

            def forward(*args, **kwargs):
                got = side_tensor(args, kwargs)
                seen_input[module_name] = got
                seen_value[f"input:{module_name}"] = got.detach().clone() if got is not None else None
                return original(*args, **kwargs)

            module.forward = forward

        def remove(self):
            if self.had_own:
                self.module.forward = self.own
            else:
                del self.module.forward

    for module_name, (layer_path, norm_name) in checks.items():
        try:
            layer = model.get_submodule(layer_path)
            module = model.get_submodule(module_name)
        except AttributeError:
            out[module_name] = (None, "the module or its norm could not be read under the names the record puts")
            continue
        if module is None:
            out[module_name] = (None, f"the name {module_name} puts no module the run can read")
            continue
        if norm_name is None:
            named[module_name] = f"layer:{layer_path}"
            side[module_name] = f"layer {layer_path} was handed"
            handles.append(layer.register_forward_pre_hook(catch_layer_input(layer_path), with_kwargs=True))
            handles.append(_ForwardRead(module_name, module))
            continue
        norm = getattr(layer, norm_name, None)
        if norm is None:
            out[module_name] = (None, f"the layer {layer_path} holds no {norm_name} the run can read")
            continue
        key = f"{layer_path}.{norm_name}"
        named[module_name] = key
        side[module_name] = f"norm {key} answered"
        handles.append(norm.register_forward_hook(catch_norm(key), with_kwargs=True))
        handles.append(_ForwardRead(module_name, module))

    if handles:
        # The probe is put on the first device that holds real data (issue #601), so a model resident on a card is not run
        # with a CPU token tensor that the embedding rejects. For a CPU-resident model this is the CPU forward the
        # issue names (issue #508, review round 3).
        device = probe_device(model)
        try:
            # A model that holds meta parameters is read through the hooks that materialize them, so the forward is
            # attempted here: a check this code cannot run is named as not read, and the model is not refused before
            # the forward is tried (issue #508, review round 5).
            with torch.no_grad():
                model(torch.zeros(1, 2, dtype=torch.long, device=device))
        except Exception as exc:  # a forward this check cannot run is named, not read as a mismatch
            reason = (f"the one forward the check ran on {device} could not be run ({type(exc).__name__}), so the "
                      "path is not named")
            for module_name in named:
                out[module_name] = (None, reason)
        finally:
            # Removed last first: two names that resolve to one module put one forward wrapper over the other, and the
            # outer one has to go before the inner one is put back (issue #586, review round 2).
            for handle in reversed(handles):
                handle.remove()
        for module_name, key in named.items():
            if module_name in out:
                # The path was already named as not read, so the comparison does not put a second reason over it.
                continue
            key = named[module_name]
            other = seen_layer.get(key[6:]) if key.startswith("layer:") else seen_norm.get(key)
            module_in = seen_input.get(module_name)
            if other is None or module_in is None:
                out[module_name] = (None, "the forward answered no tensor on one side of the path, so the path is "
                                          "not named")
                continue
            if int(other.shape[-1]) != int(module_in.shape[-1]):
                out[module_name] = (None, (f"the {side[module_name]} {int(other.shape[-1])} and the module reads "
                                           f"{int(module_in.shape[-1])}, so the two are not the same axis"))
                continue
            same_object = other is module_in
            answered, read = seen_value.get(key), seen_value.get(f"input:{module_name}")
            # The same object is not the same values: a change made in place between the norm and the module leaves
            # the object and changes what the module reads, so the values the two sides held are compared too
            # (issue #586).
            # Values are compared only for the same object: a different object is already not a direct path, and
            # the copy of an activation moved to another device between the two sides cannot be compared there
            # (issue #586, review round 3). One object holds one device, so the copies taken of it share it.
            if same_object and any(t is not None and t.device.type == "meta" for t in (answered, read)):
                # A meta tensor holds no values, so the comparison cannot be read; the path is named as not read,
                # not as one that matched or one that was changed (issue #586, review round 4).
                out[module_name] = (None, (f"the one forward the check ran on {device} answered the same tensor on "
                                           f"both sides, but it holds no values (meta), so whether it was changed "
                                           "in place is not read (issue #586)"))
                continue
            same_values = (same_object and answered is not None and read is not None
                           and answered.shape == read.shape and answered.device == read.device
                           and bool(torch.equal(answered, read)))
            matched = bool(same_object and same_values)
            if matched:
                reason = (f"the one forward the check ran on {device}, and the module's input is the same tensor the "
                          f"{side[module_name]}, holding the same values")
            elif same_object:
                reason = (f"the one forward the check ran on {device}, and the module's input is the tensor the "
                          f"{side[module_name]}, but its values were changed in place before the module read them, "
                          "so the module does not read the norm's answer (issue #586)")
            else:
                reason = (f"the one forward the check ran on {device}, and the module's input is not the tensor the "
                          f"{side[module_name]}")
            out[module_name] = (matched, reason)
    return out


def classify_input_paths(model, names: list[str], hidden: int, mode: str = "auto",
                         verify: bool = True) -> dict[str, dict]:
    """The per-module classification the record puts, keyed by the module name (issue #508).

    Every number names what decided it. A path the check could not run is named as not read, not as a path that
    matched, and a mode the run chose is named as the mode the flag put.
    """
    if mode not in INPUT_GAIN_MODES:
        raise ValueError(f"The input gain mode {mode!r} is not one of {INPUT_GAIN_MODES}, so no formula can be "
                         "read as named by the run (issue #508)")
    model_type = (getattr(getattr(model, "config", None), "model_type", None) or "").lower()
    out: dict[str, dict] = {}
    checks: dict[str, tuple[str, str]] = {}
    for name in names:
        leaf = name.split(".")[-1]
        layer_path = decoder_layer_path(name)
        try:
            layer = model.get_submodule(layer_path) if layer_path else None
        except AttributeError:
            layer = None
        if layer_path is None or layer is None:
            norm_name, read_from, decided = None, (f"the name {name} puts no decoder layer this code can read, so "
                                                   "the norm it reads through is not named"), False
        elif model_type in ATTENTION_INPUT_NORMS:
            norm_name = ATTENTION_INPUT_NORMS[model_type]
            read_from = (f"the family table this code puts for {model_type}" if norm_name
                         else f"the family table this code puts for {model_type}, which names no norm before the "
                              "attention")
            decided = True
        else:
            norm_name, read_from, decided = norm_before_the_module(layer, leaf, name[len(layer_path) + 1:])
        named_by = f"the layer's forward, read by this code ({read_from})" if (decided and norm_name
                                                                              and model_type not in
                                                                              ATTENTION_INPUT_NORMS) else read_from
        entry: dict[str, Any] = {"reading": "unreadable", "read_from": named_by, "gain_read_from": None,
                                 "norm_name": norm_name,
                                 "gain_min": None, "gain_max": None, "condition": None,
                                 "applied": False, "path_read_as": None, "gain": None}
        if not decided:
            entry["read_as"] = (f"{named_by}, so the path is named as not decided and the edit is refused (issue "
                                "#508)")
            out[name] = entry
            continue
        if norm_name is None:
            # A direct path is a reading the source gave, not a path the forward confirmed: a layer that builds the
            # tensor before the call, or calls the projection through a function this code cannot read, is not read
            # as direct until the one forward answers it (issue #508, review round 6).
            entry["reading"] = "residual_direct"
            entry["applied"] = False
            base = (f"the module {name} reads the residual with no norm named between it and the residual "
                    f"({named_by})")
            if verify:
                checks[name] = (layer_path, None)
                entry["pending_read_as"] = base
            else:
                entry["read_as"] = (f"{base}, and the path was not checked because the run named no check. The "
                                    "projection runs as issue #144 wrote it, and no gain is named as applied (issue "
                                    "#508)")
            out[name] = entry
            continue

        norm = getattr(layer, norm_name, None)
        weight = getattr(norm, "weight", None) if norm is not None else None
        if norm is None or not isinstance(weight, torch.Tensor):
            entry["read_as"] = (f"the layer names {norm_name} but the module holds no tensor the run can read, so "
                                "the gain is named as not read and the edit is refused (issue #508)")
            out[name] = entry
            continue
        if int(weight.shape[0]) != int(hidden):
            entry["read_as"] = (f"the norm {norm_name} carries {int(weight.shape[0])} entries, not the {hidden} the "
                                "direction carries, so the gain is not read against the module and the edit is "
                                "refused (issue #508)")
            out[name] = entry
            continue

        gain, gain_read_from = read_norm_gain(model, f"{layer_path}.{norm_name}", norm, hidden)
        # `read_from` names the evidence that decided the path; `gain_read_from` names where the gain was read. The
        # two are kept apart so a run cannot read a norm name as a gain reading (issue #508).
        entry["gain_read_from"] = gain_read_from
        # The vector the classification read, kept for the paths that run the formula. The record view drops it, so
        # the numbers the manifest carries are the ones the classification named, not a tensor the record cannot put.
        entry["gain"] = gain
        if gain is None:
            centered, why = subtracts_the_mean(norm, weight)
            if centered == "not_read":
                # The gain is named as not read, and the probe that could not run is named as the reason for the mean
                # reading, not as a reading that found no mean (issue #508, review round 8).
                entry["read_as"] = (f"the norm {norm_name} could not be read as a diagonal gain, and {why}, so the "
                                    "mean reading is not named here and the edit is refused (issue #508, review "
                                    "round 8)")
                out[name] = entry
                continue
            entry["reading"] = "centered" if centered else "unreadable"
            entry["read_as"] = (f"the norm {norm_name} takes a vector of ones to zero, so it subtracts the mean and "
                                "the projection cannot be read against it (issue #508)" if entry["reading"] ==
                                "centered" else f"the norm {norm_name} could not be read as a diagonal gain, so the "
                                                 "edit is refused (issue #508)")
            out[name] = entry
            continue

        entry["gain_min"], entry["gain_max"] = float(gain.min()), float(gain.max())
        entry["condition"] = gain_condition(gain)[0]
        entry["reading"] = "rms_gain"
        reason = condition_refusal(gain, entry["gain_read_from"])
        if reason:
            entry["reading"] = "unreadable"
            entry["read_as"] = reason + " (issue #508)"
            out[name] = entry
            continue

        entry["applied"] = mode == "auto"
        base_read_as = (f"the path was named by {entry['read_from']}, the gain was read at "
                        f"{entry['gain_read_from']}")
        if verify:
            # The path is read in one forward for every module the classification named, not once per module (issue
            # #508, review round 1).
            checks[name] = (layer_path, norm_name)
            entry["pending_read_as"] = base_read_as
        else:
            entry["read_as"] = (f"{base_read_as}, and the path between them was not checked because the run named "
                                "no check (issue #508)")
        out[name] = entry

    for name, (matched, path_read) in read_paths_on(model, checks).items():
        entry = out[name]
        entry["path_read_as"] = path_read
        base = entry.pop("pending_read_as")
        if matched is False:
            entry["reading"] = "unreadable"
            entry["applied"] = False
            if entry["norm_name"] is None:
                # The path was read as direct from the source, and the forward answers a different tensor on the
                # module's input, so the reading is not the residual the layer was handed (issue #508, review
                # round 6).
                entry["read_as"] = (f"{base}, and the forward read a tensor between the layer the name puts and the "
                                    f"module {name}, so the module does not read the residual directly and the edit "
                                    "is refused (issue #508, review round 6)")
            else:
                entry["read_as"] = (f"{base}, and the forward read a tensor between the norm {entry['norm_name']} "
                                    f"and the module {name}, so the module does not read the norm's answer as the "
                                    "projection reads it and the edit is refused (issue #508)")
        elif matched is None:
            # A check the run asked for but could not run leaves the path unread, so `auto` does not put the gain on
            # the formula: the edit runs the formula issue #144 wrote only when the run named no check, which is the
            # explicit opt-out (issue #508, review round 4).
            if mode == "auto":
                entry["reading"] = "unreadable"
                entry["applied"] = False
                entry["read_as"] = (f"{base}, and the check the run asked for could not read the path "
                                    f"({path_read}), so the gain is not put on the formula and the edit is refused "
                                    "(issue #508, review round 4)")
            else:
                entry["read_as"] = f"{base}, and the path between them was not read ({path_read}) (issue #508)"
        else:
            tail = (", so the projection runs as issue #144 wrote it and no gain is named as applied"
                    if entry["norm_name"] is None else "")
            entry["read_as"] = f"{base}, and {path_read}{tail} (issue #508)"
        if mode == "ignore":
            entry["read_as"] += (". The run named `ignore`, so the projection runs the formula issue #144 wrote "
                                 "without the gain, and that choice is named here (issue #508)")
    return out


def record_view(entry: dict) -> dict:
    """The record-safe copy of one classification entry (issue #508).

    The gain vector the classification read is dropped, so the manifest carries the numbers the classification named
    rather than a tensor it cannot put. The record names the reading that decided those numbers, so a consumer that
    reads the gain again on the same model gets the same numbers without the record holding the vector.
    """
    return {k: v for k, v in entry.items() if k != "gain"}


def rebuild_mode(edit_cfg: dict) -> str:
    """The mode a rebuild runs under (issue #508).

    A record that carries no rule version was written with the formula issue #144 wrote, so the rebuild writes the
    same weights under `ignore` even when the call names `auto`: rebuilding on this code's formula would put weights
    the record does not name. A record that names `ignore` is read as the mode the flag put.
    """
    if (edit_cfg or {}).get("input_gain_rule") != INPUT_GAIN_RULE:
        return "ignore"
    block = (edit_cfg or {}).get("input_gain") or {}
    return block.get("mode") or "auto"


class RecordedGains(dict):
    """The gains a rebuild read again, keyed by module name, with `unread` naming each module the record names as
    read through a gain and applied whose gain the rebuild could not read again, with the reason (issue #568).

    A module in `unread` is not in the dict, so a caller that reads `.get(name)` would write the formula issue #144
    wrote for it; the place that writes or hooks the module calls `refuse_unread_gain` first, so a module the run
    edits at a nonzero strength is refused and a module it leaves alone is not (PR #610 review round 1).
    """

    def __init__(self, *args, unread: dict[str, str] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.unread = dict(unread or {})


def refuse_unread_gain(gains, name: str) -> None:
    """Refuse a module the record names as read through a gain when the rebuild could not read it again (issue
    #568). Called only where the module is written or hooked at a nonzero strength."""
    why = (getattr(gains, "unread", None) or {}).get(name)
    if why is not None:
        raise ValueError(f"The record names {name} as read through the norm's gain, and the rebuild could not read "
                         f"that gain again ({why}). Writing it with the formula issue #144 wrote would not be the "
                         "edit the record names, so the module is refused (issue #568).")


def gains_from_record(model, edit_cfg: dict, names: list[str] | None = None) -> RecordedGains:
    """The gain a rebuild puts on its formula, read from the classification the record put (issue #508).

    A record with no rule version, or one that named `ignore`, puts nothing here: the rebuild runs the formula issue
    #144 wrote, which is the weights the record names. A module the classification refused is not read again here;
    the record names the reason it put.

    A module the record names as read through a gain and applied whose gain cannot be read again is named in
    `unread` with the reason, so the place that writes it refuses it rather than writing the formula issue #144
    wrote while the record names the gain (issue #568).
    """
    from .weights import hidden_size_from

    block = (edit_cfg or {}).get("input_gain") or {}
    if not block or (edit_cfg or {}).get("input_gain_rule") != INPUT_GAIN_RULE or block.get("mode") != "auto":
        return RecordedGains()
    per_module = block.get("per_module") or {}
    applied = [name for name in sorted(names or per_module)
               if (entry := per_module.get(name)) and entry.get("reading") == "rms_gain" and entry.get("applied")]
    if not applied:
        return RecordedGains()
    width = hidden_size_from(getattr(model, "config", None))[0]
    gains = RecordedGains()
    for name in applied:
        norm_name = per_module[name].get("norm_name")
        if width is None:
            gains.unread[name] = "the model's config names no hidden size to read the gain against"
            continue
        layer_path = decoder_layer_path(name)
        if layer_path is None:
            gains.unread[name] = "the name puts no decoder layer this code can read"
            continue
        try:
            norm = getattr(model.get_submodule(layer_path), norm_name, None) if norm_name else None
        except AttributeError:
            norm = None
        if norm is None:
            gains.unread[name] = f"the model holds no norm {layer_path}.{norm_name}"
            continue
        gain, read_from = read_norm_gain(model, f"{layer_path}.{norm_name}", norm, int(width))
        if gain is None:
            gains.unread[name] = read_from
            continue
        if int(gain.shape[0]) != int(width):
            gains.unread[name] = f"the gain carries {int(gain.shape[0])} entries, not the hidden size {int(width)}"
            continue
        gains[name] = gain
    return gains


def input_norm_name(model_type: str, layer: str, names: set[str]) -> tuple[str | None, str]:
    """The attention input norm the family table names, read from the names the checkpoint holds (issue #508).

    A family the table does not name is not guessed here: the shard path holds no module, so the path is read from
    the names the checkpoint holds or not at all. The state says which of these it is: `not_in_table` (the family is
    not named), `direct` (the family names no norm before the attention), `missing` (the table names a norm but the
    checkpoint holds no weight under that name), `held`. `missing` is not read as `direct`: a checkpoint that holds no
    norm the family puts in front of its attention cannot be written with the gain the recorded edit read through
    (issue #508, review round 2).
    """
    key = (model_type or "").lower()
    if key not in ATTENTION_INPUT_NORMS:
        return None, (f"the family table this code puts does not name {key}, so the shard path reads no norm name "
                      "for the input side"), "not_in_table"
    norm_name = ATTENTION_INPUT_NORMS[key]
    if norm_name is None:
        return None, (f"the family table this code puts for {key} names no norm before the attention, so the module "
                      "reads the residual directly"), "direct"
    if f"{layer}.{norm_name}.weight" not in names:
        return None, (f"the family table names {layer}.{norm_name}, but the checkpoint holds no weight under that "
                      "name, so the gain is read as not held"), "missing"
    return norm_name, f"the family table this code puts for {key} ({layer}.{norm_name})", "held"


def classify_input_path_from_names(model_type: str, layer: str, norm_name: str | None, weight, hidden: int,
                                   read_from: str, state: str = "held") -> dict:
    """The classification a shard path can read from the names the checkpoint holds (issue #508).

    A shard path holds no module, so it cannot run the norm on a vector of ones: the gain is read from the weight the
    table names and the form from `ATTENTION_INPUT_NORM_FORMS`. A family the table does not name is named as not
    decided, and the edit is refused with the reason. The `state` is the one `input_norm_name` read: `direct` is a
    path the table named as having no norm, and `missing` is a norm the table named but the checkpoint does not hold,
    which is refused rather than read as a direct path (issue #508, review round 2).

    `weight` is the norm's stored weight as the checkpoint holds it, in the dtype the model is loaded in. The gain is
    read from it once here, so a caller that already put it through `norm_gain` would read `1 + (1 + weight)` for the
    families whose gain is one plus the weight (issue #243, issue #508, review round 2).
    """
    key = (model_type or "").lower()
    entry = {"reading": "unreadable", "read_from": read_from, "gain_read_from": None, "norm_name": norm_name,
             "gain_min": None, "gain_max": None, "condition": None, "applied": False,
             "path_read_as": ("the shard path holds no module, so the path was read from the names the checkpoint "
                              "holds, not from a forward"),
             "gain": None}
    if state == "not_in_table":
        entry["read_as"] = f"{read_from}, so the path is named as not decided and the edit is refused"
        return entry
    if state == "missing":
        entry["read_as"] = (f"{read_from}, so the gain is not read against the module and the edit is refused: the "
                            "path is not read as a direct one just because the norm is missing")
        return entry
    if norm_name is None:
        entry["reading"] = "residual_direct"
        entry["read_as"] = (f"{read_from}, so the module reads the residual directly and the projection runs as "
                            "issue #144 wrote it")
        return entry
    form = ATTENTION_INPUT_NORM_FORMS.get(key)
    if form is None:
        entry["read_as"] = (f"the family table this code puts names the norm but not the form {key} puts on it, so "
                            "the shard path cannot read the path from the names the checkpoint holds and the edit is "
                            "refused")
        return entry
    if weight is None or weight.device.type == "meta":
        entry["read_as"] = (f"the norm {layer}.{norm_name} is named by the table but no weight is held for it, so "
                            "the gain is read as not held and the edit is refused")
        return entry
    if int(weight.shape[0]) != int(hidden):
        entry["read_as"] = (f"the norm {layer}.{norm_name} carries {int(weight.shape[0])} entries, not the {hidden} "
                            "the direction carries, so the gain is not read against the module and the edit is "
                            "refused")
        return entry
    if form == "layernorm":
        entry["reading"] = "centered"
        entry["read_as"] = (f"the family table names {layer}.{norm_name} as a norm that subtracts the mean, so the "
                            "projection cannot be read against it")
        return entry
    from .weights import norm_gain

    gain = norm_gain(weight, key).detach().to(torch.float32)
    entry["gain"] = gain
    # The path evidence and the gain reading are named apart, as on the module path: the shard path reads the gain
    # from the weight the checkpoint holds under the name the table names, and cannot run the norm on a vector of
    # ones, so the scalar `1/sqrt(1 + eps)` the norm applies is named as not read (issue #508, issue #243). The
    # factor cancels between `diag(g)` and `diag(1/g)`, so the weights the path writes are the ones the whole-model
    # path writes.
    entry["gain_read_from"] = (f"the weight the checkpoint holds under {layer}.{norm_name}, read as the gain the "
                                "family applies, with the scalar eps factor named as not read because it cancels "
                                "between `diag(g)` and `diag(1/g)`")
    entry["gain_min"], entry["gain_max"] = float(gain.min()), float(gain.max())
    entry["condition"] = gain_condition(gain)[0]
    entry["reading"] = "rms_gain"
    reason = condition_refusal(gain, entry["gain_read_from"])
    if reason:
        entry["reading"] = "unreadable"
        entry["read_as"] = reason + ""
        return entry
    entry["applied"] = True
    entry["read_as"] = (f"the path was named by {entry['read_from']}, the gain was read at "
                        f"{entry['gain_read_from']}, and {entry['path_read_as']}")
    return entry


def input_gains_for(model, names: list[str], hidden: int, mode: str = "auto") -> dict[str, torch.Tensor]:
    """The gain each path puts on its formula, read from the same classification the record names (issue #508).

    A module the classification read as `residual_direct`, or a run that named `ignore`, carries nothing here: the
    consumer runs the formula issue #144 wrote, which is not read as a gain read as zero.
    """
    entries = classify_input_paths(model, names, hidden, mode=mode, verify=False)
    return {name: entries[name]["gain"] for name in sorted(entries) if entries[name]["applied"]}


def refuse_input_gain(record: dict[str, dict], mode: str = "auto") -> dict[str, str]:
    """The modules `auto` refuses, with the reason the classification put (issue #508).

    A run that named `ignore` is not refused: the formula issue #144 wrote runs there for comparison, and the
    record names the mode the flag put. A reading the code cannot name is not read as a reading that was refused
    after the fact.
    """
    if mode == "ignore":
        return {}
    return {name: entry["read_as"] for name, entry in record.items() if entry["reading"] in ("centered", "unreadable")}


def project_in_columns(W: torch.Tensor, r: torch.Tensor, alpha: float,
                       gain: torch.Tensor | None) -> torch.Tensor:
    """The weight the input side gets under the reading the classification named (issue #508, issue #144).

    With no gain this is `W (I - alpha R^T R)`, the formula issue #144 wrote. With a diagonal gain the module reads
    `z = g . x / rms(x)`, so the component the projection removes is `R diag(1/g) z` and the weight has to answer
    the same component after the gain is put back: `W - alpha W diag(g) R^T R diag(1/g)`. The rows stay orthonormal
    in the residual space, so the form holds for a basis of more than one row.
    """
    from .weights import GAIN_BLOCK, projection_compute_dtype, safe_gain

    dtype = projection_compute_dtype(W, gain)
    if gain is not None:
        # The gain can be read on a device the weight is not mapped to, so it is put on the device the projection
        # writes on as well as on the precision it computes in (issue #508, review round 7).
        gain = gain.to(device=W.device, dtype=dtype)
    if gain is None:
        # The formula issue #144 wrote, read through the same function the other paths use.
        from .weights import project_out_columns

        return project_out_columns(W, r, alpha)

    rows = r.to(dtype).reshape(1, -1) if r.dim() == 1 else r.to(dtype)
    g = gain.to(dtype)
    inv = safe_gain(g)

    # `W diag(g) R^T` sums over every column the module reads, so a block cannot be answered from its own columns:
    # the left factor is read across the full width first, and only then is the divided gain put back on the right
    # (issue #258, issue #508, review round 1). A hidden width over `GAIN_BLOCK` would otherwise write a partial
    # term for each block.
    left = torch.zeros((int(W.shape[0]), int(rows.shape[0])), dtype=dtype, device=W.device)
    for start in range(0, W.shape[1], GAIN_BLOCK):
        stop = min(start + GAIN_BLOCK, int(W.shape[1]))
        left += (W[:, start:stop].to(dtype) * g[start:stop].unsqueeze(0)) @ rows[:, start:stop].T

    out = torch.empty(W.shape, dtype=dtype, device=W.device)
    for start in range(0, W.shape[1], GAIN_BLOCK):
        stop = min(start + GAIN_BLOCK, int(W.shape[1]))
        # The base stays the weight as it is: the term taken out of it is `W diag(g) R^T R diag(1/g)`, so `alpha = 1`
        # empties the component the norm read through the gain.
        right = rows[:, start:stop] / inv[start:stop].unsqueeze(0)           # R diag(1/g) on the same block
        out[:, start:stop] = W[:, start:stop].to(dtype) - alpha * (left @ right)
    return out


def input_gain_record(model, names: list[str], hidden: int, mode: str = "auto",
                      verify: bool = True) -> dict[str, Any]:
    """The block the record puts for the input side (issue #508).

    `per_module` holds the classification, and the block names the mode the run chose and whether the path was
    checked, so a run that named `ignore` is not pooled with one that read the path.
    """
    # Read before the forward, on the same rule the forward reads: a forward that fails can leave an offload hook's
    # weight in place and move what `model.device` reads, so the record would name a device the check did not run on
    # (issue #601).
    device = probe_device(model)
    per_module = classify_input_paths(model, names, hidden, mode=mode, verify=verify)
    refused = refuse_input_gain(per_module, mode)
    return {
        "rule": INPUT_GAIN_RULE,
        "mode": mode,
        "mode_named_by": ("the flag the run named" if mode != "auto" else
                          "the default this code puts, named as the default"),
        "path_check": (f"the one forward the check ran on the first device that holds the model's real data "
                       f"({device})"
                       if verify else "not read: the run named no check"),
        "per_module": {name: record_view(per_module[name]) for name in sorted(per_module)},
        "refused": {name: refused[name] for name in sorted(refused)},
        "refused_named_by": ("the classification this code put for each module" if refused
                             else "no module was refused, which is not read as every module being edited"),
    }
