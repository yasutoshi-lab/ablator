"""Inference-time ablation (4b): sublayer projection hooks, weights untouched.

The weight edit W' <- W - alpha r_hat r_hat^T W is exactly equivalent to
projecting that sublayer's output update:

    y = W x  ->  y' = y - alpha (y . r_hat) r_hat = W' x

so hooks are attached to the same submodules the weight edit targets
(o_proj / down_proj of the given decoder layers), and the hook version and the
weight version produce identical outputs for the same per-layer alphas (a test
item in docs/proposal.md 2).
"""

from __future__ import annotations

import torch


class AblationHook:
    """Attach per-layer projection hooks to editable submodules."""

    def __init__(self, model, layer_indices: list[int], direction: torch.Tensor, alphas: dict[int, float]):
        self.model = model
        self.layer_indices = layer_indices
        self.direction = direction
        self.alphas = alphas
        self._handles: list[torch.nn.modules.module.RemovableHandle] = []
        self._modules: dict[str, torch.nn.Module] = {}

    def _resolve_submodules(self) -> dict[str, torch.nn.Module]:
        """Find o_proj/down_proj modules belonging to the requested layers."""
        wanted = {f"layers.{i}." for i in self.layer_indices}
        found: dict[str, torch.nn.Module] = {}
        for name, module in self.model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            leaf = name.split(".")[-1]
            if leaf in ("o_proj", "down_proj") and any(w in name for w in wanted):
                found[name] = module
        if not found:
            raise AttributeError(
                f"No o_proj/down_proj modules found for layers {self.layer_indices} "
                f"on {type(self.model).__name__}"
            )
        return found

    def _make_hook(self, layer: int):
        alpha = self.alphas[layer]
        device = next(self.model.parameters()).device
        r = (self.direction / self.direction.norm().clamp_min(1e-12)).to(device, torch.float32)

        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                y = output[0]
                coeff = (y.float() @ r).unsqueeze(-1)
                y = (y.float() - alpha * coeff * r).to(output[0].dtype)
                return (y, *output[1:])
            y = output.float()
            coeff = (y @ r).unsqueeze(-1)
            return (y - alpha * coeff * r).to(output.dtype)

        return hook

    def attach(self) -> "AblationHook":
        self._modules = self._resolve_submodules()
        for name, module in self._modules.items():
            layer = int(name.split("layers.")[1].split(".")[0])
            handle = module.register_forward_hook(self._make_hook(layer))
            self._handles.append(handle)
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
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
) -> list[str]:
    """Generate with a single-layer ablation (used by layer selection, extract/select.py)."""
    hook = AblationHook(model, [layer], direction, {layer: alpha}).attach()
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
