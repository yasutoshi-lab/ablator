"""Inference-time ablation (4b): sublayer projection hooks, weights untouched.

The weight edit W' <- W - alpha r_hat r_hat^T W is exactly equivalent to
projecting that sublayer's output update:

    y = W x  ->  y' = y - alpha (y . r_hat) r_hat = W' x

so hooks are attached to the same submodules the weight edit targets
(o_proj / down_proj of the given decoder layers), and the hook version and the
weight version produce identical outputs for the same per-layer alphas (a test
item in docs/proposal.md 2).

The equivalence holds for modules. A fused expert parameter is one tensor holding several experts, and the
module that reads it returns the router-weighted sum of the experts' outputs, so a hook there projects the sum
instead of one expert's slice: the hook names that case as not read rather than claiming the same intervention
(issue #132).
"""

from __future__ import annotations

import torch


class AblationHook:
    """Attach per-layer projection hooks to editable submodules.

    For post-norm architectures, gammas maps kind ('attn'/'mlp') and layer
    index to the RMSNorm gain applied downstream, so the hooked output matches
    the gamma-corrected weight edit exactly.
    """

    def __init__(self, model, layer_indices: list[int], direction: torch.Tensor, alphas: dict[int, float],
                 gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
                 normalize: bool = True, moe_experts: str = "shared"):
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
        self.fused_not_read: list[dict] = []
        self._handles: list[torch.nn.modules.module.RemovableHandle] = []
        self._modules: dict[str, torch.nn.Module] = {}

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
        from .edit.weights import ATTENTION_SUFFIXES, MLP_SUFFIXES, find_edit_modules

        wanted = {f"layers.{i}." for i in self.layer_indices}
        modules = dict(self.model.named_modules())
        editable = find_edit_modules(self.model, self.moe_experts)
        found: dict[str, torch.nn.Module] = {}
        for kind in ("attn", "mlp"):
            for name in editable[kind]:
                if any(w in name for w in wanted):
                    found[name] = modules[name]
        self.fused_not_read = [{"parameter": e["parameter"],
                                "read_as": "the module that reads this parameter sums the experts, so projecting "
                                           "its output projects the sum and not this expert's slice"}
                               for e in editable["fused"] if any(w in e["parameter"] for w in wanted)]
        if self.fused_not_read:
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

    def _make_hook(self, layer: int, gamma: torch.Tensor | None):
        alpha = self.alphas[layer]
        device = next(self.model.parameters()).device
        d = self.direction
        if self.normalize:
            if d.dim() == 1:
                d = d / d.norm().clamp_min(1e-12)
            else:
                d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        r = d.to(device, torch.float32)
        g = gamma.to(device, torch.float32) if gamma is not None else None

        def hook(_module, _inputs, output):
            # A sharded model puts different layers on different cards, so the vector has to be read on the
            # device the hooked output comes back on, not on the first parameter's device (issue #66).
            first = output[0] if isinstance(output, tuple) else output
            r_local = r.to(first.device) if r.device != first.device else r
            g_local = g.to(first.device) if g is not None else None

            def project_out(y_eff: torch.Tensor) -> torch.Tensor:
                # rank-1: alpha (y.r) r ; subspace: alpha (y.R^T) R
                if r_local.dim() == 0:
                    # The matched dense control at the same budget is a scaled identity, and `R.T @ R` on it is
                    # the squared scale applied to the whole output. Reading it as a scalar keeps the run from
                    # allocating a hidden-by-hidden matrix per hooked module (issue #69, PR #86 review round 1).
                    return alpha * (r_local * r_local) * y_eff
                if r_local.dim() == 1:
                    return alpha * (y_eff @ r_local).unsqueeze(-1) * r_local
                return alpha * (y_eff @ r_local.T) @ r_local

            if isinstance(output, tuple):
                y = output[0].float()
                y_eff = g_local * y if g_local is not None else y
                delta = project_out(y_eff)
                if g_local is not None:
                    delta = delta / g_local.clamp_min(1e-12)
                return (y - delta).to(output[0].dtype), *output[1:]
            y = output.float()
            y_eff = g_local * y if g_local is not None else y
            delta = project_out(y_eff)
            if g_local is not None:
                delta = delta / g_local.clamp_min(1e-12)
            return (y - delta).to(output.dtype)

        return hook

    def attach(self) -> AblationHook:
        self._modules = self._resolve_submodules()
        for name, module in self._modules.items():
            layer = int(name.split("layers.")[1].split(".")[0])
            from .edit.weights import ATTENTION_SUFFIXES
            kind = "attn" if name.split(".")[-1] in ATTENTION_SUFFIXES else "mlp"
            gamma = (self.gammas.get(kind, {}) or {}).get(layer)
            handle = module.register_forward_hook(self._make_hook(layer, gamma))
            self._handles.append(handle)
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class RouterHook:
    """The inference-time form of the router row edit (issue #134).

    A scale on one row of the router weight is the same number as a scale on that expert's share of the logits the
    router answers with, so the hook reads the logits without the bias, scales the rows the run named, and puts the
    bias back. The edit wrote no bias, so a module that carries one is named apart from the rows it moved.

    The hook reproduces the weight edit only on a module whose answer is the linear projection it computed. A
    router that answered with already-normalized probabilities cannot be moved by a row scale on its output,
    because renormalizing after the scale moves every expert, so that side is named as not the same intervention.
    """

    def __init__(self, model, rows_by_layer: dict[int, dict[int, float]], mode: str = "suppress_rows",
                 direction: torch.Tensor | None = None):
        if mode not in ("suppress_rows", "reflect"):
            raise ValueError(f"The mode {mode!r} is not one the hook can put on the rows of a router's answer")
        if mode == "reflect" and direction is None:
            raise ValueError("The reflect mode reads a direction. The hook put none, so no row can be moved")
        self.model = model
        self.mode = mode
        self.direction = direction
        self.rows_by_layer = {int(layer): {int(expert): float(value) for expert, value in rows.items()}
                              for layer, rows in rows_by_layer.items()}
        self._handles: list = []
        self._named: list[dict] = []

    def attach(self) -> RouterHook:
        from .edit.router import router_modules

        for entry in router_modules(self.model):
            module = self.model.get_submodule(entry["module"])
            rows = self.rows_by_layer.get(int(entry["layer"])) or {}
            if not rows:
                self._named.append({"module": entry["module"], "read_as": "the run named no row for this layer, so "
                                                                          "the hook writes nothing there"})
                continue
            if not isinstance(module, torch.nn.Linear):
                # The module put more than the projection on its answer, so a scale on the answer is not the same
                # number as a scale on the row the weight edit wrote.
                self._named.append({"module": entry["module"], "layer": int(entry["layer"]),
                                    "read_as": "the module answers with something the hook cannot read as the "
                                               "projection it computed, so the hook writes no row there"})
                continue

            def hook(_module, _inputs, output, module=module, rows=rows, entry=entry):
                # The weight row decides the number the module puts on that expert, so the hook reads the input
                # and the weight the module carries rather than the answer alone. The bias is put back after the
                # rows the run named, because the edit wrote no bias (issue #134).
                bias = getattr(module, "bias", None)
                base = (output - bias) if bias is not None else output
                x = _inputs[0] if isinstance(_inputs, (tuple, list)) and _inputs else _inputs
                flat_out = base.reshape(-1, int(base.shape[-1])).float()
                flat_in = x.reshape(-1, int(x.shape[-1])).float()
                for expert, value in rows.items():
                    if expert >= int(flat_out.shape[-1]):
                        continue
                    if self.mode == "suppress_rows":
                        flat_out[:, expert] = flat_out[:, expert] * value
                    else:
                        unit = self.direction.float() / (self.direction.float().norm() or 1.0)
                        dot = float(module.weight.float()[expert] @ unit)
                        flat_out[:, expert] = flat_out[:, expert] - value * dot * (flat_in @ unit)
                out = flat_out.reshape(base.shape)
                return (out + bias) if bias is not None else out

            self._handles.append(module.register_forward_hook(hook))
            self._named.append({"module": entry["module"], "layer": int(entry["layer"]),
                                "read_as": f"the hook moved the rows the run named through {self.mode}"})
        return self

    def named(self) -> list[dict]:
        """The modules the hook put a row on, and the modules it looked at and did not (issue #134)."""
        return self._named

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def single_layer_ablation_generate(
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
) -> list[str]:
    """Generate with a single-layer ablation (used by layer selection, extract/select.py).

    `gammas` are the per-sublayer post-norm gains. The weight edit sandwiches the projection between them on
    post-norm architectures, so a generation path that leaves them out does not reproduce the edit whose
    direction is being measured (issue #66, PR #76 review round 69).
    """
    hook = AblationHook(model, [layer], direction, {layer: alpha}, gammas=gammas,
                        normalize=normalize, moe_experts=moe_experts).attach()
    try:
        device = next(model.parameters()).device
        texts = prompts
        if getattr(tokenizer, "chat_template", None):
            texts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
                )
                for p in prompts
            ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left").to(device)
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        generated = out[:, inputs["input_ids"].shape[1]:]
        return tokenizer.batch_decode(generated, skip_special_tokens=True)
    finally:
        hook.remove()
