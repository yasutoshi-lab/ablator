"""Inference-time ablation (4b): sublayer projection hooks, weights untouched.

The weight edit W' <- W - alpha r_hat r_hat^T W is exactly equivalent to
projecting that sublayer's output update:

    y = W x  ->  y' = y - alpha (y . r_hat) r_hat = W' x

so hooks are attached to the same submodules the weight edit targets
(o_proj / down_proj of the given decoder layers), and the hook version and the
weight version produce identical outputs for the same per-layer alphas (a test
item in docs/design.md 2).

The equivalence holds for modules. A fused expert parameter is one tensor holding several experts, and the
module that reads it returns the router-weighted sum of the experts' outputs, so a hook there projects the sum
instead of one expert's slice: the hook names that case as not read rather than claiming the same intervention
(issue #132).

The hook carries the side of the intervention it ran (issue #206). `removal` subtracts the projection, which is
the weight edit the equivalence above describes; `addition` puts the same projection back, which is the side the
sufficiency reading measures. An add-back run that flipped the sign at the call site was the same hook read with
a sign the caller picked, not a sign the engine named, so the sign moved here.

The equivalence above is the `full` projection. A run that takes out only the part past a level it named, or that
writes only on the rows it decided to change, is not the weight edit that equivalence describes: the weight edit
has no level and no decision, so the same input is changed on every row. The record names which of the readings
ran, and names the level and the window as the side that put them (issue #152).
"""

from __future__ import annotations

from typing import Any

import torch

from .edit.weights import (ATTENTION_SUFFIXES, DEFAULT_POSTNORM_MAX_CONDITION, DEFAULT_POSTNORM_MODE,
                           DEFAULT_POSTNORM_RIDGE_FACTOR, INPUT_ATTENTION_SUFFIXES, MLP_BLOCK_NAMES,
                           MLP_SUFFIXES, _decoder_layer_number, input_attention_suffixes_for_target,
                           is_mlp_output, classify_expert, find_edit_modules, post_norm_inject_factors,
                           post_norm_left_factors, refuse_not_exact, safe_gain, validate_post_norm_options)
from .provenance import real_device
from .evaluate.clamp import ClampReading

# The operations the engine names for a hook. A value outside these is not an operation the record can read, so
# the hook refuses it rather than defaulting to one side (issue #206, #387).
# - "removal"  : y - alpha * (y . r) * r  (projection removal, equivalent to weight edit)
# - "addition" : y + alpha * (y . r) * r  (projection amplification / legacy add-back)
# - "inject"   : y + alpha * c * r        (constant-vector activation addition for sufficiency / restore, #387)
OPERATIONS = ("removal", "addition", "inject")

OPERATION_FORMULAS: dict[str, str] = {
    "removal": "y - alpha * (y . r) * r",
    "addition": "y + alpha * (y . r) * r",
    "inject": "y + alpha * c * r",
}


def _validate_injection_scale(
    injection_scale: float | int | torch.Tensor | list[float] | tuple[float, ...] | None,
    direction: torch.Tensor,
) -> torch.Tensor | None:
    """Validate optional constant-vector injection scale ``c`` for ``operation='inject'`` (issue #387)."""
    if injection_scale is None:
        return None
    if isinstance(injection_scale, bool):
        raise ValueError(f"injection_scale must be a finite float or 1D sequence, got {injection_scale!r} (issue #387)")
    if isinstance(injection_scale, (int, float)):
        import math

        if not math.isfinite(float(injection_scale)):
            raise ValueError(f"injection_scale must be finite, got {injection_scale!r} (issue #387)")
        return torch.tensor(float(injection_scale), dtype=torch.float32)
    t = injection_scale.detach().to(dtype=torch.float32) if torch.is_tensor(injection_scale) else torch.tensor(
        list(injection_scale), dtype=torch.float32
    )
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError("injection_scale contains non-finite values (issue #387)")
    if t.dim() == 0:
        return t
    if t.dim() != 1:
        raise ValueError(f"injection_scale must be scalar or 1D, got shape {tuple(t.shape)} (issue #387)")
    if torch.is_tensor(direction):
        if direction.dim() == 1 and int(t.numel()) != 1:
            raise ValueError(
                f"1D direction requires scalar or length-1 injection_scale, got length {int(t.numel())} (issue #387)"
            )
        if direction.dim() == 2 and int(t.numel()) != int(direction.shape[0]):
            raise ValueError(
                f"2D direction with {int(direction.shape[0])} rows requires injection_scale of length "
                f"{int(direction.shape[0])}, got {int(t.numel())} (issue #387)"
            )
    return t


def _constant_injection_delta(
    r_local: torch.Tensor,
    alpha: float,
    scale_local: torch.Tensor | None,
) -> torch.Tensor:
    """Compute constant-vector shift ``alpha * c * r`` (or ``alpha * (c @ R)`` for 2D basis) (issue #387)."""
    if r_local.dim() == 1:
        c = scale_local.reshape(()) if scale_local is not None else 1.0
        return alpha * c * r_local
    # 2D basis (k, H)
    if scale_local is None:
        return alpha * r_local.sum(dim=0)
    if scale_local.dim() == 0:
        return alpha * scale_local * r_local.sum(dim=0)
    return alpha * (scale_local @ r_local)


def _gated_constant_injection_delta(
    r_local: torch.Tensor,
    alpha: float,
    scale_local: torch.Tensor | None,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Compute per-position gated constant-vector shift for ``operation='inject'`` (issues #387, #1518)."""
    gate_f = gate.to(dtype=r_local.dtype)
    if r_local.dim() == 1:
        return gate_f.unsqueeze(-1) * _constant_injection_delta(r_local, alpha, scale_local)
    # 2D basis (k, H)
    if scale_local is None:
        per_row_delta = alpha * r_local
    elif scale_local.dim() == 0:
        per_row_delta = alpha * scale_local * r_local
    else:
        per_row_delta = alpha * scale_local.unsqueeze(-1) * r_local
    return gate_f @ per_row_delta


def _validate_reference_point(reference_point: torch.Tensor | None, direction: torch.Tensor) -> torch.Tensor | None:
    """Validate an optional ACE/RDA reference point (mu_safe) against the hook direction (issue #1122)."""
    if reference_point is None:
        return None
    if not torch.is_tensor(reference_point) or reference_point.dim() != 1:
        raise ValueError("reference_point must be a 1D tensor of shape (hidden,) (issue #1122)")
    if torch.is_tensor(direction) and direction.dim() >= 1 and int(reference_point.shape[0]) != int(direction.shape[-1]):
        raise ValueError(
            f"reference_point has width {int(reference_point.shape[0])}, which does not match "
            f"direction width {int(direction.shape[-1])} (issue #1122)"
        )
    return reference_point


def component_rows(
    t: torch.Tensor,
    basis_rows: int = 1,
    has_batch: bool = True,
    *,
    has_basis_axis: bool = False,
) -> torch.Tensor:
    """The component read as one row per position, so the decision is read per item (issue #152).

    `basis_rows` is the number of rows the direction holds, which the hook knows and the shape alone does not: a
    multi-row basis answers one number per item at a decode step, and reading that axis as positions would count
    one token as several (issue #152, review round 2). `has_basis_axis` marks a trailing basis axis even when
    `basis_rows == 1` (e.g. a 2D single-row basis of shape `(1, H)`), so that singleton axis is reduced before
    `clamp.mask` reads 2D `(B, T)` sizes (issue #1518). `has_batch` is the axis the input came in on: the rows are
    the items when the forward put a batch axis, and positions when it put none.
    """
    if t.dim() == 0:
        return t.reshape(1, 1)
    # The size that decides is the largest of the basis rows, so a run that reads three rows counts one decision,
    # not three (issue #152), and a singleton 2D basis axis `(..., 1)` is also reduced (issue #1518).
    reduce_basis = has_basis_axis or basis_rows > 1
    decided = t.max(dim=-1).values if reduce_basis and t.dim() >= 2 else (t.max() if reduce_basis else t)
    if decided.dim() == 0:
        return decided.reshape(1, 1)
    if decided.dim() == 1:
        # The axis is the items when the forward came in with a batch axis, and the positions when it did not
        # (issue #152, review round 2).
        return decided.reshape(-1, 1) if has_batch else decided.reshape(1, -1)
    return decided


def flattened_items(y: torch.Tensor, clamp: ClampReading | None) -> int | None:
    """The item count to put back on a module output the forward flattened to `(B·T, H)`, or None (issue #470).

    A clamp reading opens each batch with its item count, so an output of two dims whose rows are a multiple of
    that count, and not the count itself, is read as the batch's tokens laid out item by item. An output with a
    batch axis, a reading with no batch opened, or rows that are not a multiple are left as they came.
    """
    if clamp is None or y.dim() != 2 or not getattr(clamp, "batch_opened", False):
        return None
    items = len(getattr(clamp, "batch_items", None) or {})
    rows = int(y.shape[0])
    if items <= 0 or rows == items or rows % items != 0:
        return None
    return items


def apply_change(taken: torch.Tensor, changed: torch.Tensor) -> torch.Tensor:
    """Put the decision on the rows it covers (issue #152).

    A multi-row basis is decided on the largest of its rows, so the decision covers every row at that position.
    A forward that put no batch axis answers one number per position, so the decision is put back on the shape the
    projection was read on instead of keeping an extra axis.
    """
    if taken is None:
        return taken
    if changed.dim() < taken.dim():
        changed = changed.unsqueeze(-1)
    elif changed.numel() == taken.numel() and changed.shape != taken.shape:
        changed = changed.reshape(taken.shape)
    return taken * changed


class AblationHook:
    """Attach per-layer projection hooks to editable submodules.

    For post-norm architectures, gammas maps kind ('attn'/'mlp') and layer
    index to the RMSNorm gain applied downstream, so the hooked output matches
    the gamma-corrected weight edit exactly.
    """

    def __init__(self, model, layer_indices: list[int], direction: torch.Tensor, alphas: dict[int, float],
                 gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
                 normalize: bool = True, moe_experts: str = "shared",
                 # Frozen EGA (issue #203): the projection runs on the expert outputs and writes no weight. The
                 # summed side of a fused parameter is read as what the module that holds it returns, not as the
                 # hook failing to reproduce a weight edit it was not asked to reproduce.
                 frozen_ega: bool = False,
                 # The side of the intervention the hook runs (issue #206). `removal` is the projection the weight
                 # edit takes out; `addition` is the same projection put back, and the sign is decided here rather
                 # than flipped by the caller.
                 operation: str = "removal",
                 # The side the hook runs on (issue #144). `out` is the module's output, which is what the weight
                 # edit writes; `in` projects the module's input, so the hook reproduces the input-side weight
                 # edit. A hook asked for the input side is not the same reading as a hook on the output side.
                 targets: str = "out",
                 input_alphas: dict[int, float] | None = None,
                 # The strength the record names for each module name, by layer (issue #152, review round 4). The
                 # input side keeps its own names, because the strength the run named for it is kept apart from the
                 # output side's (issue #144, review round 1; issue #152, review round 6).
                 module_strengths: dict[str, dict[int, float]] | None = None,
                 input_module_strengths: dict[str, dict[int, float]] | None = None,
                 # The gain the classification read for each input-side module (issue #508). A module the residual
                 # reaches with no norm in between carries nothing here, so the hook runs the projection issue #144
                 # wrote, which is not read as a gain read as zero.
                 input_gains: dict[str, torch.Tensor] | None = None,
                 # The per-module classification the record puts (issue #508), so the side the hook ran its
                 # projection on is named from the reading that decided it.
                 input_gain_by_name: dict[str, dict] | None = None,
                 # The clamp level and the conditional firing the run named (issue #152). None runs the whole
                 # projection on every row, which is the weight edit the module docstring's equivalence describes.
                 clamp: ClampReading | None = None,
                 # Optional ACE/RDA reference point mu_safe (arXiv:2411.09003, arXiv:2612.00787, issue #1122).
                 # When provided, projection becomes x - alpha ((x - mu_safe) R^T) R, making mu_safe an exact
                 # fixed point. When None, preserves the zero-overhead standard projection fast path.
                 reference_point: torch.Tensor | None = None,
                 # Optional constant-vector scale c for operation='inject' (y + alpha * c * r, issue #387).
                 injection_scale: float | int | torch.Tensor | list[float] | tuple[float, ...] | None = None,
                 # Post-norm gain regularization controls matching edit/weights.py (issue #1402).
                 post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                 post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                 post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION):
        """`normalize` is the projection path the weight edit takes: the row is used as a unit direction.

        A control that holds the size of the vector constant has to be injected without renormalizing, or the
        hook makes every control the same size as the direction and the control reads as the same thing as the
        arm (issue #66). A direction that `difference_of_means` produced is already unit-norm per layer, so the
        arm and a norm-matched control are read on the same size only when both sides skip the renormalization.
        """
        self.model = model
        self.layer_indices = layer_indices
        self.direction = direction
        self.alphas = alphas
        self.gammas = gammas or {}
        self.normalize = normalize
        self.moe_experts = moe_experts
        self.frozen_ega = frozen_ega
        if operation not in OPERATIONS:
            raise ValueError(f"the hook names {operation!r} as an operation, which is neither of the two the "
                             f"engine names ({', '.join(OPERATIONS)}), so the run cannot say which side of the "
                             "intervention it ran (issue #206)")
        self.operation = operation
        # The side the run named. A residual reading is read on the layer's returned residual, so naming an input
        # side there names the projections the module reads, not the projection the hook writes (issue #144).
        self.targets = targets
        self.input_alphas = input_alphas or {}
        # The strength the record names per module, kept apart from the per-layer strength: the weight edit writes
        # the attention modules at the attention strength and the MLP modules at the MLP strength, so a hook that
        # runs one number on both is not the intervention the record compares (issue #152, review round 4).
        self.module_strengths = module_strengths or {}
        self.input_module_strengths = input_module_strengths or {}
        # The gain the classification read per input-side module (issue #508). Nothing on a module means the
        # projection issue #144 wrote, not a gain read as zero.
        # `is None`, not `or`: an empty dict of gains can still name the modules it could not read (issue #568).
        self.input_gains = input_gains if input_gains is not None else {}
        self.input_gain_by_name = input_gain_by_name or {}
        # The reference pass writes nothing, so the strength it runs at is 0 on every module. A per-module strength
        # that stayed on would edit the activations the percentile is read on, and the record would name those
        # numbers as the model's own (issue #152, review round 5).
        self.strengths_active = True
        # A clamp has no level until the reading has measured one, so the level is refused at the point the hook
        # would apply it, not here: the level pass reads the components before any level exists (issue #152,
        # review round 1). A hook that was given no reading keeps its fast path: putting a default reading would
        # make every forward measure and decide, a cost the run did not ask for (issue #152, review round 1).
        self.clamp = clamp
        self.reference_point = _validate_reference_point(reference_point, direction)
        self.injection_scale = _validate_injection_scale(injection_scale, direction)
        (
            self.post_norm_mode,
            self.post_norm_ridge_factor,
            self.post_norm_max_condition,
        ) = validate_post_norm_options(post_norm_mode, post_norm_ridge_factor, post_norm_max_condition)
        # A layer the hook is asked to reach with no alpha named for it, or a scalar control asked to be renormalized,
        # is a call the hook cannot read. Both are named here instead of surfacing as a bare KeyError or a
        # "Dimension out of range" at attach time (issue #193).
        missing = [layer for layer in layer_indices if layer not in alphas]
        if missing:
            raise ValueError(f"the hook is asked to reach layers {missing} with no alpha named for them, so the "
                             "strength there is not one the run named (issue #193)")
        if normalize and torch.is_tensor(direction) and direction.dim() == 0:
            raise ValueError("a scalar control (the matched dense control) is a scale, not a direction: it cannot "
                             "be renormalized, so it has to be injected with normalize=False (issue #193)")
        self.fused_not_read: list[dict] = []
        self.summed_modules: dict[str, str] = {}
        self._handles: list[torch.nn.modules.module.RemovableHandle] = []
        self._position_handle: torch.nn.modules.module.RemovableHandle | None = None
        self._modules: dict[str, torch.nn.Module] = {}

    def strength_for(self, module_name: str, layer: int, side: str = "out") -> float:
        """The strength the hook runs at for this module at this forward (issue #152, review round 5).

        The input side keeps the strength the run named for it, kept apart from the output side's: a run that read
        the input side at a different strength cannot be read as the same intervention as the output side (issue
        #144, review round 1; issue #152, review round 6).
        """
        if not self.strengths_active:
            return 0.0
        named = (self.input_module_strengths if side == "in" else self.module_strengths).get(
            str(module_name), {}).get(layer)
        if named is not None:
            return float(named)
        # A module the record names no strength for keeps the per-layer number the run named for its side.
        return float(self.input_alphas.get(layer, self.alphas.get(layer, 0.0))) if side == "in" \
            else float(self.alphas.get(layer, 0.0))

    def _resolve_submodules(self) -> dict[str, torch.nn.Module]:
        """Find the modules the weight edit would touch, restricted to the requested layers (issue #66,
        PR #76 review round 76).

        The hook has to select the same modules as the weight edit, or the measured side is a different
        intervention: a hybrid model's linear-attention blocks are edited through `out_proj`, and a MoE model's
        routed experts are left untouched by the edit. Selecting only `o_proj` and every `down_proj` covers a
        different set of modules from the edit whose direction is being claimed.

        A fused expert parameter is not a module: it holds several experts' projections in one tensor, and the
        module that reads it sums the experts' outputs weighted by the router before returning them. Projecting
        that sum is not the same intervention as projecting one expert's slice, so the hook cannot reproduce the
        weight edit for a fused parameter. It names the parameter as not read through the hook instead of
        hooking the summed module (issue #132). A model that keeps one Linear per expert is read through that
        module, because the projection there is the expert's own.
        """
        wanted_layers = {int(i) for i in self.layer_indices}
        modules = dict(self.model.named_modules())
        # The hook has to select the same modules as the weight edit, including the side the run named (issue
        # #144). A hook on the input side reads the projections that read the residual, not the ones that write
        # it back.
        # `targets` is the side the run named; a hook that names no side is read on the output side, the way every
        # recorded run was (issue #144).
        hook_targets = getattr(self, "targets", "out")
        # A run that named both sides reaches both, so the hook resolves the same module set the weight edit would
        # (issue #144, review round 3; `out+v` OV-priority Value-only mode, issue #1407).
        # The hook reads the names alone: its gains come from the record, so the input side's classification and the
        # forward its check runs would be read by nothing here (issue #600).
        resolved_find_targets = (
            "out+v" if hook_targets == "out+v"
            else ("out+qkv" if hook_targets in ("in", "out+qkv") else "out")
        )
        editable = find_edit_modules(self.model, self.moe_experts,
                                     targets=resolved_find_targets,
                                     classify_input=False)
        found: dict[str, torch.nn.Module] = {}
        for kind in ("attn", "mlp", "attn_in"):
            # A call that named only the input side reaches only the projections that read the residual. Adding the
            # output side would project parts of the model the record did not name, and the input hook fails on a
            # `down_proj`, whose input width is the intermediate size rather than the direction the run read (issue
            # #144, review round 1).
            if hook_targets == "in" and kind != "attn_in":
                continue
            if kind == "attn_in" and hook_targets not in ("in", "out+v", "out+qkv"):
                continue
            # Frozen EGA is the projection on the expert side, so a hook in this mode reads no attention output.
            # The side it compares against edits only the MLP side, and a hook that also projected the attention
            # output would be a different intervention than the one the record is about (issue #203, PR #214
            # review round 2). The projections that read the residual are on the attention side too, so a run that
            # named both sides and ran in this mode would add an attention intervention the record does not name
            # (issue #144, review round 13).
            if self.frozen_ega and kind in ("attn", "attn_in"):
                continue
            for name in editable[kind]:
                if _decoder_layer_number(name) in wanted_layers:
                    found[name] = modules[name]
        # A fused expert parameter is on the MLP output side. A hook that named only the input side reaches the
        # projections that read the residual, so no fused parameter is part of that intervention, and the check
        # would refuse a hook that can attach (issue #144, review round 8).
        self.fused_not_read = ([] if hook_targets == "in" else
                               [{"parameter": e["parameter"],
                                 "read_as": "the module that reads this parameter sums the experts, so projecting "
                                            "its output projects the sum and not this expert's slice"}
                                for e in editable["fused"] if _decoder_layer_number(e["parameter"]) in wanted_layers])
        if self.fused_not_read:
            if self.frozen_ega:
                # The fused side is not read through the module that holds it for a weight edit, but a hook that
                # writes no weight can project on the output that module returns. The record names that as the
                # sum, not as this expert's slice (issue #132, #203).
                for e in self.fused_not_read:
                    parent = e["parameter"].rsplit(".", 1)[0]
                    if _decoder_layer_number(parent) in wanted_layers and parent in modules:
                        found[parent] = modules[parent]
                        self.summed_modules[parent] = e["parameter"]
            else:
                raise AttributeError(
                    f"The hook cannot reproduce the weight edit for the fused expert parameters it was asked to read "
                    f"({sorted(e['parameter'] for e in self.fused_not_read)}) on {type(self.model).__name__}"
                )
        if not found:
            raise AttributeError(
                f"No editable modules ({ATTENTION_SUFFIXES} or {MLP_SUFFIXES}) reached by scope "
                f"{self.moe_experts!r} found for layers {self.layer_indices} on {type(self.model).__name__}"
            )
        return found

    def _make_input_hook(self, layer: int, module_name: str = ""):
        """The hook the input side runs (issue #144).

        `input_alphas` is the strength the run named for the input side, kept apart from `alphas`: a run that
        read the input side at a different strength cannot be read as the same intervention as the output side at
        the strength it named.
        """
        device = real_device(self.model)
        d = self.direction
        if self.normalize:
            d = d / d.norm().clamp_min(1e-12) if d.dim() == 1 else d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        r = d.to(device, torch.float32)
        r_by_dev: dict[torch.device, torch.Tensor] = {r.device: r}
        ref = self.reference_point.to(device, torch.float32) if self.reference_point is not None else None
        ref_by_dev: dict[torch.device, torch.Tensor] = {ref.device: ref} if ref is not None else {}
        scale = self.injection_scale.to(device, torch.float32) if self.injection_scale is not None else None
        scale_by_dev: dict[torch.device, torch.Tensor] = {scale.device: scale} if scale is not None else {}

        def pre_hook(_module, inputs):
            # The strength is read at the point the forward runs, not captured at attach: the level pass runs at
            # strength 0 and the arm pass at the strength the run named, so a strength put after attach reaches the
            # forward that answers with it (issue #152, review round 3).
            alpha = self.strength_for(str(module_name), layer, side="in")
            if alpha == 0.0 and self.clamp is None:
                return inputs
            if alpha and r.dim() != 0:
                # A module the record names as read through a gain the rebuild could not read again is refused
                # where the hook would run a projection on it, not at a strength of zero and not for a scalar
                # control, which does not read the gain (issue #568, PR #610 review round 4).
                from .edit.input_gain import refuse_unread_gain

                refuse_unread_gain(self.input_gains, str(module_name))
            x = inputs[0]
            dev = x.device
            r_local = r_by_dev.get(dev)
            if r_local is None:
                r_local = r.to(dev)
                r_by_dev[dev] = r_local
            # The arithmetic runs in the precision the projection uses and the result is put back into the input's
            # dtype once, so a half-precision forward does not multiply a float32 direction with a bf16 input
            # (issue #144, review round 1, the same rule as issue #299). The sign follows the operation the run
            # named: an add-back reads as an add-back on the input side too.
            x32 = x.to(torch.float32)
            # The gain the classification read for this module (issue #508). The input the hook is handed is the
            # norm's answer, so the component is read on the divided side and the change is put back through the
            # gain: `z' = z - alpha ((z / g) . r) (g * r)`. A module the residual reaches with no norm named carries
            # nothing here, and the hook runs the projection issue #144 wrote.
            gain = self.input_gains.get(str(module_name))
            g_local = gain.to(dev).to(torch.float32) if isinstance(gain, torch.Tensor) and gain.numel() else None
            row_side = r_local * g_local if g_local is not None else r_local
            if r_local.dim() == 0:
                # A scalar control is not a direction, so the component the gain reads is not formed here; the
                # control is scaled as the hook scales it on the output side (issue #66, issue #152).
                delta = alpha * (r_local * r_local) * x32
                sign = -1.0 if self.operation == "removal" else 1.0
                return ((x32 + sign * delta).to(x.dtype), *inputs[1:])
            scale_local: torch.Tensor | None = None
            if self.operation == "inject":
                # Constant-vector activation addition on the input side: z + alpha * c * (g * r), matching
                # `_make_hook`'s constant-injection semantics and applying clamp observation/gating when a clamp
                # is attached (issues #387, #1518).
                if scale is not None:
                    scale_local = scale_by_dev.get(dev)
                    if scale_local is None:
                        scale_local = scale.to(dev)
                        scale_by_dev[dev] = scale_local
                if self.clamp is None:
                    if alpha == 0.0:
                        return inputs
                    delta = _constant_injection_delta(row_side, alpha, scale_local)
                    return ((x32 + delta).to(x.dtype), *inputs[1:])
            if ref is not None:
                ref_local = ref_by_dev.get(dev)
                if ref_local is None:
                    ref_local = ref.to(dev)
                    ref_by_dev[dev] = ref_local
            else:
                ref_local = None
            inv = safe_gain(g_local) if g_local is not None else None
            read_on = x32 / inv if inv is not None else x32
            if ref_local is not None:
                read_on = read_on - ref_local
            if self.clamp is None:
                # No clamp was put, so the input side runs the whole projection, which is the path the weight
                # edit takes (issue #152, review round 1). The shape follows the direction's rank, not the
                # component's, so a multi-row basis is multiplied as a matrix (issue #152, review round 2).
                if r_local.dim() == 1:
                    delta = alpha * (read_on @ r_local).unsqueeze(-1) * row_side
                else:
                    delta = alpha * (read_on @ r_local.T) @ row_side
            else:
                # A module that reads the batch flattened to `(B·T, H)` hands one row per token, not per item.
                # Restore `(B, T, H)` before clamp observation and gating so 2D `(B, T)` `valid_positions` and
                # per-item firing state align, then reshape `delta` back to `x32.shape` (issues #470, #1518).
                flat = flattened_items(x32, self.clamp)
                read_on_eff = read_on.reshape(flat, -1, read_on.shape[-1]) if flat is not None else read_on
                # The component the clamp reads is the coefficient on the residual side, which the gain sits on:
                # `(z / g) . r`, not `z . r` (issue #508, issue #479's per-module level).
                component = (read_on_eff @ r_local.T) if r_local.dim() == 2 else (read_on_eff @ r_local)
                sizes = component_rows(component.abs(),
                                       basis_rows=int(r_local.shape[0]) if r_local.dim() == 2 else 1,
                                       has_batch=read_on_eff.dim() >= 2,
                                       has_basis_axis=(r_local.dim() == 2))
                # The level is read and applied per module: each module's components sit on their own
                # scale (issue #479).
                key = self._module_key(module_name, layer)
                self.clamp.observe_components(int(layer), component, module_key=key)
                taken = self.clamp.take(int(layer), component, module_key=key)
                # A forward that put more than one position is the one that put the prompt, so the window is
                # read on the tokens the model generated after it. A forward that answered one position per
                # item is read as a generated token, not as a prompt of one token (issue #152, review round 2).
                changed = self.clamp.mask(sizes,
                                          is_prefill=(int(sizes.shape[1]) > 1) or None,
                                          module_key=key)
                if self.operation == "inject":
                    level_gate = (
                        (taken > 0).to(x32.dtype)
                        if self.clamp.projection_form == "clamped" and not self.clamp.measuring
                        else torch.ones_like(component, dtype=x32.dtype)
                    )
                    gate = apply_change(level_gate, changed)
                    if alpha == 0.0:
                        return inputs
                    delta = _gated_constant_injection_delta(row_side, alpha, scale_local, gate)
                    if flat is not None:
                        delta = delta.reshape(x32.shape)
                    return ((x32 + delta).to(x.dtype), *inputs[1:])
                taken = apply_change(taken, changed)
                delta = (alpha * taken.unsqueeze(-1) * row_side if r_local.dim() == 1
                         else alpha * taken @ row_side)
                if flat is not None:
                    delta = delta.reshape(x32.shape)
            sign = -1.0 if self.operation == "removal" else 1.0
            return ((x32 + sign * delta).to(x.dtype), *inputs[1:])

        return pre_hook

    def _make_hook(self, layer: int, gamma: torch.Tensor | None, module_name: str = ""):
        # The strength is read at the point the forward runs, not captured at attach: the level pass runs at
        # strength 0 and the arm pass at the strength the run named, so a strength put after attach reaches the
        # forward that answers with it (issue #152, review round 3).
        device = real_device(self.model)
        d = self.direction
        if self.normalize:
            if d.dim() == 1:
                d = d / d.norm().clamp_min(1e-12)
            else:
                d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        r = d.to(device, torch.float32)
        g = gamma.to(device, torch.float32) if gamma is not None else None
        if g is not None and r.dim() != 0:
            if self.operation == "inject":
                left_r = post_norm_inject_factors(
                    r, g,
                    post_norm_mode=self.post_norm_mode,
                    post_norm_ridge_factor=self.post_norm_ridge_factor,
                    post_norm_max_condition=self.post_norm_max_condition,
                )
            else:
                left_r = post_norm_left_factors(
                    r, g,
                    post_norm_mode=self.post_norm_mode,
                    post_norm_ridge_factor=self.post_norm_ridge_factor,
                    post_norm_max_condition=self.post_norm_max_condition,
                )
        else:
            left_r = r
        ref = self.reference_point.to(device, torch.float32) if self.reference_point is not None else None
        # Per-device caches inside the hook closure avoid repeated `.to()` and left-factor computation per token (#1081, #1122, #1402).
        r_by_dev: dict[torch.device, torch.Tensor] = {r.device: r}
        left_r_by_dev: dict[torch.device, torch.Tensor] = {left_r.device: left_r}
        g_by_dev: dict[torch.device, torch.Tensor] = {g.device: g} if g is not None else {}
        ref_by_dev: dict[torch.device, torch.Tensor] = {ref.device: ref} if ref is not None else {}
        scale = self.injection_scale.to(device, torch.float32) if self.injection_scale is not None else None
        scale_by_dev: dict[torch.device, torch.Tensor] = {scale.device: scale} if scale is not None else {}

        # The input side has its own hook, `_make_input_hook`, which reads the strength through `strength_for`; this
        # factory makes the output side's only. An input-side closure that was never registered, and that read the
        # per-layer number past `strength_for`, was removed (issue #504).
        def hook(_module, _inputs, output):
            # The strength is read at the point the forward runs, and the module the record names a strength for is
            # read at that strength (issue #152, review round 4).
            alpha = self.strength_for(str(module_name), layer)
            if alpha == 0.0 and self.clamp is None:
                return output
            # A sharded model puts different layers on different cards, so the vector has to be read on the
            # device the hooked output comes back on, not on the first parameter's device (issue #66).
            first = output[0] if isinstance(output, tuple) else output
            dev = first.device
            r_local = r_by_dev.get(dev)
            if r_local is None:
                r_local = r.to(dev)
                r_by_dev[dev] = r_local
            left_r_local = left_r_by_dev.get(dev)
            if left_r_local is None:
                left_r_local = left_r.to(dev)
                left_r_by_dev[dev] = left_r_local
            if g is not None:
                g_local = g_by_dev.get(dev)
                if g_local is None:
                    g_local = g.to(dev)
                    g_by_dev[dev] = g_local
            else:
                g_local = None
            if ref is not None:
                ref_local = ref_by_dev.get(dev)
                if ref_local is None:
                    ref_local = ref.to(dev)
                    ref_by_dev[dev] = ref_local
            else:
                ref_local = None
            if scale is not None:
                scale_local = scale_by_dev.get(dev)
                if scale_local is None:
                    scale_local = scale.to(dev)
                    scale_by_dev[dev] = scale_local
            else:
                scale_local = None

            if self.operation == "inject" and r_local.dim() != 0:
                # Constant-vector activation addition: y + alpha * c * a (using post-norm left factor when gamma is set,
                # issue #387, #1402).
                delta = _constant_injection_delta(left_r_local, alpha, scale_local)
                if isinstance(output, tuple):
                    y = output[0].float()
                    return (y + delta).to(output[0].dtype), *output[1:]
                return (output.float() + delta).to(output.dtype)

            def project_out(y_raw: torch.Tensor, y_eff: torch.Tensor) -> torch.Tensor:
                # A module that reads the batch flattened to `(B·T, H)` (the shared expert of Qwen2-MoE, Qwen3-Next
                # and Qwen3.5-MoE) answers one row per token, not per item. The clamp reads items and positions, so
                # the rows are put back as `(B, T, H)` for the reading and the change is put back on the shape the
                # module answered (issue #470).
                # The scalar control reads no direction, so it keeps its scaled-identity reading below whatever the
                # module reads (PR #516 review round 2).
                if self.clamp is not None and (self.clamp.projection_form == "clamped" or self.clamp.fires()) \
                        and r_local.dim() != 0 and classify_expert(str(module_name)) == "routed":
                    # A routed expert receives only the tokens its router picked, laid out with no batch or position
                    # axis, so its rows cannot be read as items: the clamp and the decision are named as not read on
                    # it and the module answers as it came (PR #516 review round 1).
                    if not any(e.get("module") == str(module_name) and e.get("control") == "routed_expert"
                               for e in self.clamp.not_read):
                        self.clamp.not_read.append({
                            "layer": int(layer), "module": str(module_name), "control": "routed_expert",
                            "read_as": "a routed expert reads only the tokens its router picked, so its rows cannot "
                                       "be read as items and positions; neither the clamp level nor the firing "
                                       "level is read on it, and it is left as it answered (issue #470)"})
                    return torch.zeros_like(y_raw)
                flat = flattened_items(y_eff, self.clamp)
                if flat is not None:
                    return project_out(
                        y_raw.reshape(flat, -1, y_raw.shape[-1]),
                        y_eff.reshape(flat, -1, y_eff.shape[-1]),
                    ).reshape(y_raw.shape)
                # rank-1: alpha ((g * y) . r) a ; subspace: alpha ((g * y) . R^T) A^T
                if r_local.dim() == 0:
                    # The matched dense control at the same budget is a scaled identity, and `R.T @ R` on it is
                    # the squared scale applied to the whole output. Reading it as a scalar keeps the run from
                    # allocating a hidden-by-hidden matrix per hooked module (issue #69, PR #86 review round 1).
                    if self.clamp is not None and (self.clamp.projection_form == "clamped" or self.clamp.fires()):
                        # A level read on the components a set put cannot be applied to a scale: the control has
                        # no component on a direction, so the clamp and the decision are named as not read there
                        # rather than run on the scale (issue #152).
                        # One entry per module: the forward runs once per token, and the reading is the same
                        # each time (PR #516 review round 3).
                        if not any(e.get("module") == str(module_name) and e.get("control") == "scalar"
                                   for e in self.clamp.not_read):
                            self.clamp.not_read.append({
                                "layer": int(layer), "module": str(module_name), "control": "scalar",
                                "read_as": "the scalar control is a scale, not a direction, so neither the clamp "
                                           "level nor the firing level can be read on it. The control keeps the "
                                           "scaled-identity reading (issue #152)"})
                    return alpha * (r_local * r_local) * y_raw
                y_proj = (y_eff - ref_local) if ref_local is not None else y_eff
                if self.clamp is None:
                    component = (y_proj @ r_local.T) if r_local.dim() == 2 else (y_proj @ r_local)
                    taken = component
                else:
                    component = (y_proj @ r_local.T) if r_local.dim() == 2 else (y_proj @ r_local)
                    sizes = component_rows(component.abs(),
                                           basis_rows=int(r_local.shape[0]) if r_local.dim() == 2 else 1,
                                           has_batch=y_eff.dim() >= 2,
                                           has_basis_axis=(r_local.dim() == 2))
                    # The level is read and applied per module (issue #479).
                    key = self._module_key(module_name, layer)
                    self.clamp.observe_components(int(layer), component, module_key=key)
                    taken = self.clamp.take(int(layer), component, module_key=key)
                    # A decode step answers one number per item per row, so the basis rows are not read as
                    # positions. A forward that put more than one position is the one that put the prompt; a
                    # forward that answered one position is read as a generated token, not as a prompt of one token
                    # (issue #152, review round 2).
                    changed = self.clamp.mask(sizes, is_prefill=(int(sizes.shape[1]) > 1) or None,
                                              module_key=self._module_key(module_name, layer))
                    taken = apply_change(taken, changed)
                if left_r_local.dim() == 1:
                    return alpha * taken.unsqueeze(-1) * left_r_local
                return alpha * taken @ left_r_local

            if isinstance(output, tuple):
                y = output[0].float()
                y_eff = g_local * y if g_local is not None else y
                delta = project_out(y, y_eff)
                return (y - delta if self.operation == "removal" else y + delta).to(output[0].dtype), *output[1:]
            y = output.float()
            y_eff = g_local * y if g_local is not None else y
            delta = project_out(y, y_eff)
            return (y - delta if self.operation == "removal" else y + delta).to(output.dtype)

        return hook

    def _module_key(self, module_name: str, layer: int) -> str:
        """The name the hook was registered on, so the window is counted once per generated token per module
        (issue #152, review round 1)."""
        return str(module_name or f"layer {int(layer)}")

    def clamp_record(self) -> dict:
        """The form, the level, the window and the decision, with the side the hook ran on (issue #152).

        The level is read from the set the run put, the window from the tokens the model generated, and the
        multiplier from the strength the run named for each layer. The hook writes no weight, so the export is out
        of this run, and a clamp or a conditional firing is not the weight edit the module docstring's equivalence
        describes.
        """
        if self.clamp is None:
            return {"read_as": ("the run put no clamp reading, so the hook took the whole component on every row. "
                                "That is the projection the weight edit writes, not a clamp (issue #152, review "
                                "round 1)")}
        entry = self.clamp.record()
        entry["side_the_hook_ran_on"] = self.targets
        entry["operation"] = self.operation
        entry["modules_reached"] = sorted(self._modules)
        if self.input_gain_by_name:
            # The path the input side read, as the classification put it, and the gain the hook ran its projection
            # through (issue #508).
            entry["input_gain"] = self.input_gain_reading()
        entry["gate_per_layer"] = {str(layer): float(self.alphas[layer]) for layer in sorted(self.alphas)}
        entry["gate_named_by"] = self.clamp.named_by["gate"]
        entry["export_out_of_scope"] = ("the hook writes no weight, so there is no artifact for the export to "
                                        "read (issue #152)")
        return entry

    def operation_record(self) -> dict:
        """The side of the intervention the engine ran, and which side decided the sign (issue #206).

        A run that flipped the sign at the call site read the hook with a sign the caller picked; the record
        cannot say the intervention was the engine's addition path unless the sign is named here, on the side the
        engine took. The alpha stays the alpha the run named: the sign is read against it, not folded into it.
        """
        applied_desc = {
            "removal": "the projection is subtracted from the hooked output",
            "addition": "the existing projection is amplified by adding it to the hooked output",
            "inject": "the constant scaled direction vector (alpha * c * r) is added to the hooked output (issue #387)",
        }[self.operation]
        rec: dict = {
            "operation": self.operation,
            "intervention_formula": OPERATION_FORMULAS[self.operation],
            "sign_decided_by": "the engine, not the caller (issue #206)",
            "applied_as": applied_desc,
            "alpha_named": dict(self.alphas),
            "applied_sign": -1.0 if self.operation == "removal" else 1.0,
        }
        if self.operation == "inject":
            rec["injection_scale"] = (
                1.0
                if self.injection_scale is None
                else (float(self.injection_scale.item()) if self.injection_scale.dim() == 0
                      else [float(v) for v in self.injection_scale.tolist()])
            )
        return rec

    def input_gain_reading(self) -> dict:
        """The path the input hook ran its projection on, per module (issue #508).

        The gain is named from the classification the run read, not from the tensor the module was handed at the
        forward. A module the hook reached with nothing named for it ran the formula issue #144 wrote, which is not
        read as a gain read as zero, and the mode the run named is named as the flag put it.
        """
        from .edit.input_gain import INPUT_GAIN_RULE

        per_module: dict[str, dict] = {}
        for name in sorted(self.input_gain_by_name):
            entry = self.input_gain_by_name[name]
            gain = self.input_gains.get(name)
            has_gain = isinstance(gain, torch.Tensor) and int(gain.numel()) > 0
            per_module[name] = {
                "reading": entry["reading"],
                "read_from": entry["read_from"],
                "gain_min": entry.get("gain_min"),
                "gain_max": entry.get("gain_max"),
                "condition": entry.get("condition"),
                "applied": bool(has_gain),
                "read_as": ((f"the hook read the gain the classification put for this module ({entry['read_from']}) "
                             "and ran its projection through it (issue #508)" if has_gain else
                             "the hook ran the projection issue #144 wrote on this module, because the "
                             "classification named no gain for it (issue #508)")
                            + f". The classification put: {entry['read_as']}"),
            }
        return {"rule": INPUT_GAIN_RULE, "per_module": per_module,
                "read_by": ("the hook, on the input the module was handed (issue #508)" if per_module
                            else "the hook reached no module with a path the classification named (issue #508)")}

    def frozen_ega_record(self) -> dict:
        """The side the projection ran on, as the record names it (issue #203).

        The hook writes no weight, so the run is not an export side: a shard path would read a tensor the hook
        did not change. The experts the scope reaches are named by kind, and the fused side is named as the
        output the module that holds the parameter returns, not as one expert's slice.
        """
        projected: dict[str, list[str]] = {}
        for name in sorted(self._modules):
            kind = "summed" if name in self.summed_modules else classify_expert(name)
            projected.setdefault(kind, []).append(name)
        return {"read_as": "the hook projects the outputs the experts put and writes no weight, so the export is "
                           "out of this run (issue #203)",
                "scope": self.moe_experts, "weights_written": False,
                "experts_projected_on": projected,
                "read_on_summed_output": [{"module": name, "parameter": self.summed_modules[name],
                                           "read_as": "the module that holds the fused parameter sums the experts, "
                                                      "so the projection ran on the sum the module returned, not on "
                                                      "that expert's slice"}
                                          for name in sorted(self.summed_modules)]}

    def _side(self, name: str) -> tuple[int, str]:
        layer = _decoder_layer_number(name)
        if layer is None:
            raise ValueError(f"Cannot parse decoder layer index from module name: {name!r}")
        parts = name.split(".")
        leaf = parts[-1]
        in_suffixes = (
            INPUT_ATTENTION_SUFFIXES
            if self.targets == "in"
            else input_attention_suffixes_for_target(self.targets)
        )
        if self.targets in ("in", "out+v", "out+qkv") and leaf in in_suffixes:
            # The projection that reads the residual is not the one that writes it back, so the hook is named on
            # the side it ran (issue #144, #1407).
            return layer, "input"
        if leaf in ATTENTION_SUFFIXES:
            return layer, "attn"
        if is_mlp_output(name) or any(part in MLP_BLOCK_NAMES for part in parts[:-1]):
            return layer, "mlp"
        if any("attn" in part.lower() or "attention" in part.lower() for part in parts[:-1]):
            return layer, "attn"
        return layer, "mlp"

    def refuse_inexact_sides(self) -> None:
        """Raise when a hooked output side runs at a strength its post-norm correction cannot make exact (issue
        #380).

        The check reads the strength the forward applies to each module, so a caller that attached the hook at
        strength 0 and put the strengths on it afterwards (the clamp reading) calls it again once they are put
        (issue #472).
        """
        dir_rows = None
        if self.operation != "inject" and torch.is_tensor(self.direction) and self.direction.dim() >= 1:
            d = self.direction
            if self.normalize:
                d = (
                    d / d.norm().clamp_min(1e-12)
                    if d.dim() == 1
                    else d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                )
            dir_rows = d
        for name in self._modules:
            layer, kind = self._side(name)
            if kind != "input":
                alpha = self.strength_for(name, layer) if self.strengths_active else self.alphas.get(layer, 0.0)
                refuse_not_exact(
                    self.gammas, kind, layer, alpha,
                    post_norm_mode=self.post_norm_mode,
                    post_norm_ridge_factor=self.post_norm_ridge_factor,
                    post_norm_max_condition=self.post_norm_max_condition,
                    rows=dir_rows,
                )

    def attach(self) -> "AblationHook":
        self._modules = self._resolve_submodules()
        side = self._side
        # A side whose post-norm correction cannot be exact is not hooked at a strength. Every module is checked
        # before the first hook is registered, so a refusal leaves no hook on the model (issue #380, PR #418 review
        # round 2).
        self.refuse_inexact_sides()
        try:
            if self.clamp is not None:
                # The clamp reads which rows of a forward are still answering, so an ended row neither enters the level
                # nor advances the firing window (issues #479, #480). It is registered after the refusal above, so a
                # refused configuration leaves no position watcher on the model either (PR review round 1).
                from .evaluate.clamp import watch_positions

                self._position_handle = watch_positions(self.model, self.clamp)
            for name, module in self._modules.items():
                layer, kind = side(name)
                gamma = (self.gammas.get(kind, {}) or {}).get(layer)
                if kind == "input":
                    # The input side has no post-norm gain between the projection and the residual, so no gamma is
                    # applied to it, and the hook runs before the module reads its input (issue #144, review round 3).
                    handle = module.register_forward_pre_hook(self._make_input_hook(layer, name))
                else:
                    handle = module.register_forward_hook(self._make_hook(layer, gamma, name))
                self._handles.append(handle)
        except BaseException:
            self.remove()
            raise
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        handle = getattr(self, "_position_handle", None)
        if handle is not None:
            handle.remove()
            self._position_handle = None
            if self.clamp is not None:
                self.clamp.positions_watched = False
                self.clamp.valid_positions = None


def single_layer_input_side(layer: int, targets: str, input_alpha: float | None, input_gains: dict | None,
                            frozen_ega: bool = False) -> dict:
    """The input side a single-layer hook runs: the side it reaches and the strength it reads there (issue #599).

    A gain is read only by a hook that reaches the input side, so a gain handed to a hook on the output side alone
    would be read by nothing while the caller reads the result as the input side's. That is refused here rather
    than measured as the output side's intervention.
    """
    # A side this code does not name would be read as the output side alone, so it is refused before the hook is
    # built rather than measured as another intervention (review round 2; `out+v` added in issue #1407).
    if targets not in ("out", "in", "out+v", "out+qkv"):
        raise ValueError(f"the hook runs on 'out', 'in', 'out+v' or 'out+qkv', not {targets!r} (issue #599, #1407)")
    # A run that edits the input side names its strength there: the hook falls back to the output side's strength
    # when none is named, which is not the edit a record without one wrote (review round 2).
    if targets in ("in", "out+v", "out+qkv") and input_alpha is None:
        raise ValueError(f"the hook on {targets!r} reaches the input side, so the input side's strength has to be "
                         "named with input_alpha (issue #599)")
    # A rebuild's gains name a module they could not read under `unread`, and a dict of them is empty then: the
    # names count as gains handed (review round 1).
    gains_handed = bool(input_gains) or bool(getattr(input_gains, "unread", None))
    named = [what for what, on in (("the input side's gains", gains_handed),
                                   ("an input-side strength", input_alpha is not None)) if on]
    if named and targets not in ("in", "out+v", "out+qkv"):
        raise ValueError(f"{' and '.join(named)} reach a hook only on the input side, but the hook runs on "
                         f"{targets!r}; name targets='out+v', 'out+qkv' or 'in' (issue #599, #1407)")
    # Frozen EGA hooks the expert outputs alone and leaves every attention input out, so an input side named there
    # would be read by nothing (review round 1).
    if frozen_ega and targets in ("in", "out+v", "out+qkv"):
        raise ValueError("frozen EGA hooks the expert outputs alone, so it reaches no input side; name targets='out' "
                         "(issue #599)")
    return {"targets": targets,
            "input_alphas": ({layer: float(input_alpha)} if input_alpha is not None else None)}


def single_layer_ablation_generation(
    model,
    tokenizer,
    prompts: list[str],
    layer: int,
    direction: torch.Tensor,
    *,
    alpha: float = 1.0,
    max_new_tokens: int = 32,
    normalize: bool = True,
    gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
    # The scope the run named for the weight edit. A generation read through a hook that reaches a different set
    # of modules is not the arm the direction was decided on (issue #132).
    moe_experts: str = "shared",
    # Frozen EGA names the generation as read through the projection on the expert outputs, with no weight
    # written (issue #203).
    frozen_ega: bool = False,
    # The side of the intervention the hook runs. The generation path that names `addition` is the sufficiency
    # side: the same projection put back, with the sign decided by the engine (issue #206).
    operation: str = "removal",
    # The prompts one `generate` call reads. None reads every prompt in one call, which is what this path did
    # before it went through the common helper (issue #505).
    batch_size: int | None = None,
    # The gain the record's classification put for the module the hook reaches (issue #508). A run that read no
    # path, or named `ignore`, runs the formula issue #144 wrote. The gain is read only on the input side, so it
    # comes with the side the hook runs on and the strength the input side reads (issue #599).
    input_gains: dict | None = None, input_gain_by_name: dict | None = None,
    targets: str = "out", input_alpha: float | None = None,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
):
    """Generate with a single-layer ablation, and return the responses with the conditions they were read on.

    `gammas` are the per-sublayer post-norm gains. The weight edit sandwiches the projection between them on
    post-norm architectures, so a generation path that leaves them out does not reproduce the edit whose
    direction is being measured (issue #66, PR #76 review round 69).

    The generation goes through `generation.generate_responses`, the one helper every generation path uses
    (issue #196), so the pad id is read with `pad_id_for` and a pad id of 0 is not handed eos (issue #301, #505).
    """
    from .generation import generate_responses, pad_id_for

    size = len(prompts) if batch_size is None else int(batch_size)
    hook = AblationHook(model, [layer], direction, {layer: alpha}, gammas=gammas,
                        normalize=normalize, moe_experts=moe_experts, frozen_ega=frozen_ega,
                        operation=operation,
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition,
                        # The gain the record's classification put for the module the hook reaches (issue #508),
                        # with the side that reads it (issue #599).
                        input_gains=input_gains, input_gain_by_name=input_gain_by_name,
                        **single_layer_input_side(layer, targets, input_alpha, input_gains,
                                                  frozen_ega=frozen_ega)).attach()
    try:
        return generate_responses(model, tokenizer, prompts, max_new_tokens=max_new_tokens,
                                  batch_size=max(size, 1), device=real_device(model),
                                  pad_token_id=pad_id_for(tokenizer))
    finally:
        hook.remove()


def single_layer_ablation_generate(model, tokenizer, prompts: list[str], layer: int, direction: torch.Tensor,
                                   **kwargs) -> list[str]:
    """The responses alone of `single_layer_ablation_generation` (used by scripts/direction_transfer.py)."""
    return single_layer_ablation_generation(model, tokenizer, prompts, layer, direction, **kwargs).responses


class ResidualStreamHook:
    """Project the direction out of the residual a decoder layer put, at inference time (issue #137).

    The sublayer hook projects one module's output update, which is the same intervention as the weight edit on
    that module. The residual hook reads the residual the layer returned, so it reaches what the sublayer hook
    cannot: on a MoE layer the routed experts enter the residual as the sum the layer put, and the hook writes no
    weight at all. The record names which of the two ran, and names the reading as inference time only.

    AbliteratedOutTheBox takes out only the part past a baseline on the direction. A run that names a floor reads
    `max((h . r) - floor, 0)`; a run that names nothing takes the whole component out, and the record says which
    side decided it.

    A hook that never ran is not a no-op the record can read as an intervention: the model that puts no layer
    container, the layer that returns something other than the residual first, and a run that read no prompt are
    each named, and the run refuses a reading that fired nowhere.
    """

    def __init__(self, model, layer_indices: list[int], direction: torch.Tensor, alphas: dict[int, float],
                 floor: float | None = None, operation: str = "removal", normalize: bool = True,
                 # The module set the run named (issue #144). A residual reading is read on the residual the layer
                 # returned, so naming the input side names the projections the module reads; it does not move the
                 # point the hook projects at, and the record says which side the hook ran on.
                 targets: str = "out", input_alphas: dict[int, float] | None = None,
                 # The clamp level and the conditional firing the run named (issue #152). A level the run put
                 # directly is kept as the level it named; a level that came from the percentile the run put is
                 # named as the percentile's reading, not as a number the engine chose.
                 clamp: ClampReading | None = None,
                 # Optional ACE/RDA reference point mu_safe (arXiv:2411.09003, arXiv:2612.00787, issue #1122).
                 # When provided, projection becomes x - alpha ((x - mu_safe) R^T) R, making mu_safe an exact
                 # fixed point. When None, preserves the zero-overhead standard projection fast path.
                 reference_point: torch.Tensor | None = None,
                 # Optional constant-vector scale c for operation='inject' (y + alpha * c * r, issue #387).
                 injection_scale: float | int | torch.Tensor | list[float] | tuple[float, ...] | None = None):
        if operation not in OPERATIONS:
            raise ValueError(f"the hook names {operation!r} as an operation, which is neither of the two the "
                             f"engine names ({', '.join(OPERATIONS)}), so the run cannot say which side of the "
                             "intervention it ran (issue #206)")
        if operation == "inject" and floor is not None:
            raise ValueError(
                "ResidualStreamHook does not support floor with operation='inject': "
                "constant-vector injection (y + alpha * c * r) does not apply a residual floor (issue #1522)"
            )
        if operation == "inject" and clamp is not None:
            raise ValueError(
                "ResidualStreamHook does not support clamp with operation='inject': "
                "constant-vector injection (y + alpha * c * r) does not apply a clamp reading (issue #1522)"
            )
        missing = [layer for layer in layer_indices if layer not in alphas]
        if missing:
            raise ValueError(f"the hook is asked to reach layers {missing} with no strength named for them, so the "
                             "strength there is not one the run named (issue #193)")
        self.model = model
        self.layer_indices = [int(l) for l in layer_indices]
        self.direction = direction
        self.alphas = {int(l): float(a) for l, a in alphas.items()}
        self.floor = float(floor) if floor is not None else None
        self.operation = operation
        self.targets = targets
        self.input_alphas = input_alphas or {}
        self.normalize = normalize
        # The floor the run named is a level, so it is read through the clamp path; a run that named neither a
        # clamp nor a floor keeps the fast path and measures nothing (issue #152, review round 1; issue #1063).
        self.clamp = clamp
        self.reference_point = _validate_reference_point(reference_point, direction)
        self.injection_scale = _validate_injection_scale(injection_scale, direction)
        # Whether the level the clamp reads is the floor. A clamp the caller put takes precedence over the floor, so
        # the record names the floor only when the clamp was built from it (issue #504, review round 1).
        self.clamp_from_floor = clamp is None and self.floor is not None
        if self.floor is not None and self.clamp is None:
            # The floor the run named directly is the level the clamp reads from. It is not a number a percentile
            # answered, so the record keeps it as the value the run put (issue #152).
            self.clamp = ClampReading(
                projection_form="clamped", reference={int(l): float(self.floor) for l in self.layer_indices},
                named_by={"projection_form": ("the run named a floor, so the clamp form reads from the level it "
                                              "put (issue #152)"),
                          "percentile": ("nothing put a percentile. The level is the floor the run named, not a "
                                         "number a reading answered (issue #152)"),
                          "read_on": ("the set the level was read on is not named. The floor is the value the run "
                                      "put (issue #152)")})
        # `normalize` is the projection path the caller asked for. The sufficiency side injects the stored vector
        # without renormalizing so the control's magnitude stays matched; a run that renormalized there would read
        # the control as the same size as the vector (issue #66, #193, #137).
        self.normalize_named_by = ("the run asked for the unit direction, so the vector was renormalized"
                                   if normalize else
                                   "the run asked the magnitude to be kept, so the vector is used as the stored "
                                   "vector (issue #66, #137)")
        self.fired: dict[int, int] = {}
        self.rows_read: dict[int, list[int]] = {}
        self.read_kind: dict[int, str] = {}
        self.not_read: list[dict] = []
        self._handles: list[torch.nn.modules.module.RemovableHandle] = []
        self._position_handle: torch.nn.modules.module.RemovableHandle | None = None
        self._layers: dict[int, torch.nn.Module] = {}
        self.container_named_by: str | None = None

    def _resolve_layers(self) -> dict[int, torch.nn.Module]:
        """The layer modules the model puts, named by the container that put them (issue #137, #1277).

        Delegates to `edit.weights.text_decoder_layers` so VLM wrappers (`model.language_model.layers`,
        `language_model.model.layers`, etc.) resolve to the text decoder rather than failing or touching a
        vision tower, with fallback to direct container attributes.
        """
        from .edit.weights import text_decoder_layers

        _known_labels = {
            "layers": "the model",
            "language_model.layers": "the text block the model puts",
            "model.layers": "the base model the wrapper holds",
        }
        path, dec_layers = text_decoder_layers(self.model)
        candidates: list[tuple[str, Any]] = []
        if path is not None:
            candidates.append((_known_labels.get(path, path), dec_layers))
        candidates.extend((
            ("the model", getattr(self.model, "layers", None)),
            ("the text block the model puts",
             getattr(getattr(self.model, "language_model", None), "layers", None)),
            ("the base model the wrapper holds",
             getattr(getattr(self.model, "model", None), "layers", None)),
        ))
        for where, container in candidates:
            if container is None:
                continue
            self.container_named_by = where
            for layer in self.layer_indices:
                if int(layer) >= int(len(container)):
                    self.not_read.append({"layer": int(layer), "read_as": f"{where} puts {len(container)} layers, so "
                                          f"layer {int(layer)} is not a module the hook can read"})
                    continue
                self._layers[int(layer)] = container[int(layer)]
            return self._layers
        raise ValueError(f"the model puts no layer container the hook can read ({type(self.model).__name__}), so "
                         "there is no residual to read. This is named as nothing read rather than run as a silent "
                         "no-op (issue #137)")

    def _make_hook(self, layer: int):
        d = self.direction
        # The sufficiency path injects the stored vector without renormalizing, so the magnitude the control was
        # matched on is kept: renormalizing here would make every control the same size as the vector and read the
        # control as the same thing as the intervention (issue #66, #137, review round 2).
        if self.normalize:
            if d.dim() == 1:
                d = d / d.norm().clamp_min(1e-12)
            elif d.dim() == 2:
                d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        r = d.to(torch.float32)
        cached_r: dict[torch.device, torch.Tensor] = {}
        ref = self.reference_point.to(torch.float32) if self.reference_point is not None else None
        cached_ref: dict[torch.device, torch.Tensor] = {}
        scale = self.injection_scale.to(torch.float32) if self.injection_scale is not None else None
        cached_scale: dict[torch.device, torch.Tensor] = {}

        # The residual hook reads the layer's output only; an input-side closure that was never registered, and that
        # read an `alpha` it never defined, was removed (issue #504).
        def hook(_module, _inputs, output):
            first = output[0] if isinstance(output, tuple) else output
            if r.dim() == 0:
                # The matched dense control is a scale, not a direction, and the sublayer path reads it as the
                # scaled identity. The residual path keeps that reading so the same control holds the same thing
                # constant on both sides (issue #69, #193, #137, review round 2).
                self.fired[layer] = self.fired.get(layer, 0) + 1
                self.rows_read.setdefault(layer, []).append(int(first.shape[-2]))
                self.read_kind.setdefault(layer, "the scalar control, read as the scaled identity (issue #69, #193)")
                y = first.float()
                delta = self.alphas[layer] * (r * r) * y
                out = y - delta if self.operation == "removal" else y + delta
                return (out.to(first.dtype), *output[1:]) if isinstance(output, tuple) else out.to(first.dtype)
            width = int(r.shape[-1]) if r.dim() == 2 else int(r.numel())
            if int(first.shape[-1]) != width:
                # The residual is read on the axis the direction was read on. A layer that returns a tensor of
                # another length answers no component, so the row is named as not read instead of padded.
                self.not_read.append({"layer": layer, "read_as": f"the output this layer put has last dim "
                                      f"{int(first.shape[-1])}, not the direction's width {width}, so no component "
                                      "on the direction was read here"})
                return output
            self.fired[layer] = self.fired.get(layer, 0) + 1
            self.rows_read.setdefault(layer, []).append(int(first.shape[-2]))
            dev = first.device
            r_local = cached_r.get(dev)
            if r_local is None:
                r_local = r.to(dev)
                cached_r[dev] = r_local
            y = first.float()
            if self.operation == "inject":
                # Constant-vector activation addition on residual stream: y + alpha * c * r (issue #387).
                scale_local = None
                if scale is not None:
                    scale_local = cached_scale.get(dev)
                    if scale_local is None:
                        scale_local = scale.to(dev)
                        cached_scale[dev] = scale_local
                self.read_kind.setdefault(
                    layer,
                    "constant-vector injection on the residual stream (y + alpha * c * r, issue #387)",
                )
                delta = _constant_injection_delta(r_local, self.alphas[layer], scale_local)
                out = y + delta
                if isinstance(output, tuple):
                    return (out.to(output[0].dtype), *output[1:])
                return out.to(output.dtype)
            # A multi-row basis is read on its rows, not as one long vector: the projection is the sum the basis
            # spans, and the width that has to match is the basis's last dim (issue #137, #143, review round 2).
            self.read_kind.setdefault(layer, ("the component on each row of the basis the vector was read on"
                                              if r_local.dim() == 2 else
                                              "the component on the direction the vector was read on"))
            if ref is not None:
                ref_local = cached_ref.get(dev)
                if ref_local is None:
                    ref_local = ref.to(dev)
                    cached_ref[dev] = ref_local
                y_proj = y - ref_local
            else:
                y_proj = y
            component = (y_proj @ r_local.T) if r_local.dim() == 2 else (y_proj @ r_local)
            if self.clamp is not None:
                # One residual per layer, read under its own key (issue #479).
                self.clamp.observe_components(int(layer), component, module_key=f"residual layer {int(layer)}")
                taken = self.clamp.take(int(layer), component, module_key=f"residual layer {int(layer)}")
                if self.clamp.fires():
                    # The basis axis is reduced before the decision is read, so a multi-row basis is not read as
                    # positions (issue #152, review round 4).
                    sizes = component_rows(component.abs(),
                                           basis_rows=int(r_local.shape[0]) if r_local.dim() == 2 else 1,
                                           has_batch=y.dim() >= 2,
                                           has_basis_axis=(r_local.dim() == 2))
                    # A row the hook decided not to change wrote nothing, so it is named as unchanged, not as a
                    # removal of 0 the reading answered (issue #152).
                    taken = apply_change(taken, self.clamp.mask(sizes,
                                                                is_prefill=(int(sizes.shape[1]) > 1) or None,
                                                                module_key=f"residual layer {int(layer)}"))
            else:
                taken = component
            delta = self.alphas[layer] * ((taken @ r_local) if r_local.dim() == 2
                                          else (taken.unsqueeze(-1) * r_local))
            out = y - delta if self.operation == "removal" else y + delta
            if isinstance(output, tuple):
                return (out.to(output[0].dtype), *output[1:])
            return out.to(output.dtype)

        return hook

    def attach(self) -> "ResidualStreamHook":
        self._resolve_layers()
        try:
            if self.clamp is not None:
                # Watch input positions before layer hooks run so left-padded and post-EOS tokens
                # do not pollute clamp statistics or firing decisions (issues #479, #480, #1518).
                from .evaluate.clamp import watch_positions

                self._position_handle = watch_positions(self.model, self.clamp)
            for layer, module in self._layers.items():
                self._handles.append(module.register_forward_hook(self._make_hook(layer)))
        except BaseException:
            self.remove()
            raise
        return self

    def clamp_record(self) -> dict:
        """The form, the level, the window and the decision, on the residual the layer put (issue #152).

        The level is named by the side that put it: a percentile reading on a set, or the floor the run named. The
        hook writes no weight, so the export is out of this run, and a clamped or conditional hook is not the
        weight edit the sublayer equivalence describes.
        """
        if self.clamp is None:
            return {"read_at": "the residual the decoder layer put, at inference time only",
                    "weights_written": False,
                    "read_as": ("the run put no clamp reading and named no floor, so the whole component on every "
                                "row was taken out. That is the projection the sublayer hook is equivalent to, not "
                                "a clamp (issue #152, review round 1)")}
        entry = self.clamp.record()
        entry["read_at"] = "the residual the decoder layer put, at inference time only"
        entry["weights_written"] = False
        # The level is the floor the run named only when the clamp was built from it; a clamp the caller put is
        # read as put, even when a floor was named next to it (issue #504, review round 1).
        if self.clamp_from_floor:
            entry["level_named_by"] = "the floor the run named, so only the part past it was taken out"
        elif self.floor is not None:
            entry["level_named_by"] = ("the run named a floor and put a clamp reading; the clamp reading was used, so "
                                       "the form and the level are the ones it put, not the floor")
        else:
            entry["level_named_by"] = "the run named no floor, so the level is the one the clamp reading put"
        entry["fired_layers"] = {str(l): int(self.fired.get(l, 0)) for l in sorted(self.layer_indices)}
        return entry

    def silent_noop_reason(self) -> str | None:
        """Why the run cannot be read as an intervention when the hook fired nowhere (issue #137)."""
        if any(self.fired.values()):
            return None
        return ("the hook was attached but no forward ran through it, so nothing was read on the residual. A model "
                "that returns something other than the residual first, a layer the hook could not reach, and a run "
                "that read no prompt are each named in `not_read`; a reading that fired nowhere is not an "
                "intervention the record can report")

    def record(self) -> dict:
        """The side the hook ran on, as the record names it (issue #137)."""
        return {"read_at": "the residual the decoder layer put, at inference time only",
                "weights_written": False,
                "read_on": ("the first element of the layer module's output, which is the residual the layer put. "
                            "A module that puts something else first is named as not read"),
                "operation": self.operation,
                "floor": self.floor,
                "floor_named_by": ("the floor the run named, so only the part past it was taken out"
                                   if self.floor is not None else
                                   ("the run named no floor; constant-vector injection (y + alpha * c * r) does not "
                                    "apply a floor"
                                    if self.operation == "inject" else
                                    "the run named no floor, so the whole component on the direction was taken out")),
                "normalize_named_by": self.normalize_named_by,
                "read_kind_per_layer": {str(l): self.read_kind.get(l) for l in sorted(self.layer_indices)},
                "layers_read_through": self.container_named_by,
                "layers_reached": sorted(self.fired) or sorted(self.layer_indices),
                "fired_per_layer": {str(l): int(self.fired.get(l, 0)) for l in sorted(self.layer_indices)},
                "rows_read_per_layer": {str(l): self.rows_read.get(l, []) for l in sorted(self.layer_indices)},
                "never_fired": [str(l) for l in sorted(self.layer_indices) if not self.fired.get(l)],
                "not_read": self.not_read,
                "compared_with": ("the sublayer hook projects one module's output update, which is the weight edit "
                                  "on that module; this reads the residual the layer put, so a MoE layer's routed "
                                  "experts enter as the sum the layer returned. The two are different "
                                  "interventions and the record names which one ran (issue #132, #137)")}

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        pos_handle = getattr(self, "_position_handle", None)
        if pos_handle is not None:
            pos_handle.remove()
            self._position_handle = None
            if self.clamp is not None:
                self.clamp.positions_watched = False
                self.clamp.valid_positions = None
