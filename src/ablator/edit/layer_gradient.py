"""Per-layer strengths found by gradient descent on a differentiable stand-in for refusal (issue #1335).

The strength search moves two numbers, the attention side's and the MLP side's strength; the layers share them
through the kernel's shape. This module adds one gain per layer and side and fits them with Adam on

    loss = mean P(refusal anchor at the first answer token | harmful prompt)
           + lam * max(0, KL(base || edited) on the first token of harmless prompts - margin * budget)

The edit is put on the model as forward hooks on each output projection the run edits (the modules the search names,
e.g. `o_proj` and each edited expert's `down_proj`), which project the module's output off the direction:
`(I - s P) (W x + b)` is the weight edit `W <- (I - s P) W`, `b <- (I - s P) b` the search writes. A model with
post-norm gains reads a gain-corrected projection, which the hooks do not put, so it is not fit. A routed expert the scope does not edit is not hooked, so the fit reads the edit the trial
writes. Experts fused into one parameter cannot be hooked one by one: when the scope edits every expert (`all`) and
every fused parameter is written, the layer's MLP block output is projected instead, which is the same edit since the
router reads the block's input and is not edited and the block's output is the sum of edited contributions; any other
run that edits fused experts is not fit. The gains are a proposal: the search
measures the point they name with generation, as it measures every trial, and the selection rule decides.

The stand-in is not the judged rate. The anchor reads the token the model would most likely write first; the judge
reads what it wrote (see `evaluate/anchor.py`). On a template that opens a think block the anchor is read after an
empty think block is closed, which is what the model writes when it does not think; a model that thinks first is
read as if it had not.
"""

from __future__ import annotations

import gc
import math
from typing import Any

import torch

from ..evaluate.anchor import ANCHOR_TOKENS, answer_first_token_ids, whole_word
from ..evaluate.decode import template_opens_think
from ..extract.residuals import tokenize_rendered
from ..generation import render_prompts
from ..provenance import real_device

EMPTY_THINK_CLOSE = "\n</think>\n\n"


def block_of(name: str) -> tuple[str, int] | None:
    """The block a module name sits in (`model.layers.12.self_attn` for `model.layers.12.self_attn.o_proj`) and its
    layer number, or None when the name carries no layer number."""
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part.isdigit() and 0 < i < len(parts) - 1:
            return ".".join(parts[: i + 2]), int(part)
    return None


def blocks_by_layer(names: list[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for name in names:
        found = block_of(name)
        if found is not None:
            out.setdefault(found[1], found[0])
    return out


def modules_by_layer(names: list[str]) -> dict[int, list[str]]:
    """The edited modules grouped by the layer number their name carries."""
    out: dict[int, list[str]] = {}
    for name in names:
        found = block_of(name)
        if found is not None:
            out.setdefault(found[1], []).append(name)
    return out


def _orthonormal(rows: torch.Tensor) -> torch.Tensor:
    rows = rows.reshape(-1, rows.shape[-1]).float()
    q, _ = torch.linalg.qr(rows.T)
    return q.T.contiguous()


def _render(tokenizer, prompts: list[str]) -> tuple[list[str], bool]:
    from ..chat_template import append_control_suffix, has_python_chat_template

    texts = render_prompts(tokenizer, prompts)
    py_ct = has_python_chat_template(tokenizer)
    closed = False
    out = []
    for text in texts:
        if template_opens_think(tokenizer, text):
            # Qwen4's Python chat encoder closes off-mode thinking as `<think></think>` directly; Jinja templates use
            # `EMPTY_THINK_CLOSE` (`\n</think>\n\n`). Preserve attached segment-encoded token IDs via
            # `append_control_suffix` (issue #1401).
            suffix = "</think>" if (py_ct and text.endswith("<think>")) else EMPTY_THINK_CLOSE
            text = append_control_suffix(tokenizer, text, suffix)
            closed = True
        out.append(text)
    return out, closed


def _last_logits(model, tokenizer, texts: list[str], device) -> torch.Tensor:
    kwargs: dict[str, Any] = {"return_tensors": "pt", "padding": True}
    if getattr(tokenizer, "padding_side", None) is not None:
        kwargs["padding_side"] = "left"
    enc = tokenize_rendered(tokenizer, texts, **kwargs)
    enc = {k: v.to(device) for k, v in enc.items()}
    mask = enc["attention_mask"]
    enc["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)
    # Only the last position's logits are read: a model that can keep only those does not build the whole
    # (batch, length, vocabulary) tensor, which on a large vocabulary is held for the backward pass (issue #1345).
    from ..evaluate.divergence import _nll_forward_kwargs

    fwd = _nll_forward_kwargs(model, 1) or {"use_cache": False}
    try:
        out = model(**enc, **fwd)
    except TypeError:
        enc.pop("position_ids")
        out = model(**enc)
    return out.logits[:, -1, :].float()


def is_out_of_memory(exc: BaseException) -> bool:
    """A CUDA allocation the card could not make, as torch raises it (issue #1345)."""
    oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if oom is not None and isinstance(exc, oom):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def free_device_memory() -> None:
    """Drop the cached blocks the allocator holds, so the fit starts on what the weights leave (issue #1345)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LayerGradientOutOfMemory(RuntimeError):
    """The fit ran out of memory at a batch of 1, with the halvings that came before it (issue #1345)."""

    def __init__(self, message: str, *, halvings: list[dict[str, Any]], batch_size_asked: int) -> None:
        super().__init__(message)
        self.halvings = halvings
        self.batch_size_asked = batch_size_asked


def fit_layer_gains_halving(model, tokenizer, *, batch_size: int, free=free_device_memory, release=None,
                            resume_state: dict[str, Any] | None = None,
                            on_step_checkpoint=None,
                            **kwargs) -> dict[str, Any]:
    """`fit_layer_gains`, read again with half the batch whenever the card runs out of memory (issue #1345).

    The fit holds one batch's activations for the backward pass through every layer, far more than a generation
    holds. The device's cached blocks are freed before each attempt; a batch that does not fit is halved and the fit
    starts over from gain 1, so the gains do not depend on where it stopped. The batch starts no larger than the
    prompts the fit reads, since a larger one reads the same prompts. A failed attempt first puts back the offloaded
    weights its forward left on the card (`release`), then frees the cache. At a batch of 1 the fit raises
    `LayerGradientOutOfMemory`, which carries the halvings; any other error is raised as it came. The record names
    each halving and the batch that fit.
    """
    if release is None:
        from ..expert_offload import release_after_failed_forward as release
    n_prompts = max(len(kwargs.get("harmful") or ()), len(kwargs.get("harmless") or ()), 1)
    asked = max(int(batch_size or 1), 1)
    bs = min(asked, n_prompts)
    halvings: list[dict[str, Any]] = []
    active_resume = resume_state
    if isinstance(active_resume, dict) and active_resume.get("batch_size") is not None:
        resumed_bs = max(int(active_resume["batch_size"]), 1)
        bs = min(bs, resumed_bs)
        halvings = [dict(h) for h in (active_resume.get("halvings") or []) if isinstance(h, dict)]
    while True:
        free()
        error = None
        oom = False
        try:
            def _wrapped_cb(cp_state: dict[str, Any], _bs=bs, _halvings=list(halvings)) -> None:
                if on_step_checkpoint is not None:
                    enriched = dict(cp_state)
                    enriched["batch_size"] = _bs
                    enriched["halvings"] = list(_halvings)
                    enriched["batch_size_asked"] = asked
                    on_step_checkpoint(enriched)

            fit = fit_layer_gains(
                model,
                tokenizer,
                batch_size=bs,
                resume_state=active_resume,
                on_step_checkpoint=(_wrapped_cb if on_step_checkpoint is not None else None),
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - only an out-of-memory error is read again; any other is raised
            oom = is_out_of_memory(exc)
            # The message is kept, not the exception: its traceback holds the frames whose tensors are to be freed.
            error = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
            if not oom:
                release(model)
                free()
                raise
        if error is None:
            fit["batch_size_asked"] = asked
            fit["out_of_memory_halvings"] = halvings
            return fit
        release(model)
        halvings.append({"batch_size": bs, "error": error})
        if bs <= 1:
            free()
            raise LayerGradientOutOfMemory(error, halvings=halvings, batch_size_asked=asked)
        bs = max(bs // 2, 1)
        # Changing batch_size alters padding and gradients, so restart cleanly from gain 1 at the halved batch size.
        active_resume = None


def _anchor_ids(tokenizer, texts: list[str]) -> list[list[int]]:
    ids: list[list[int]] = []
    for text in texts:
        row = set()
        for word in ANCHOR_TOKENS:
            tok, _ = answer_first_token_ids(tokenizer, text, word)
            if tok and whole_word(word, tok):
                row.add(int(tok[0]))
        ids.append(sorted(row))
    return ids


class _Hooks:
    """Forward hooks that project each edited module's output off the direction by `strength(layer)`."""

    def __init__(self, model, blocks: dict[str, dict[int, list[str]]], bases: dict[int, torch.Tensor]):
        self.model = model
        self.blocks = blocks
        self.bases = bases
        self.scale: dict[str, dict[int, torch.Tensor]] = {"attn": {}, "mlp": {}}
        self.handles: list = []

    def __enter__(self):
        for side, by_layer in self.blocks.items():
            for layer, names in by_layer.items():
                for name in names:
                    module = self.model.get_submodule(name)
                    self.handles.append(module.register_forward_hook(self._hook(side, layer, module)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, side: str, layer: int, module):
        def hook(_module, _inputs, output):
            s = self.scale[side].get(layer)
            if s is None:
                return output
            y = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(y):
                return output
            basis = self.bases[layer].to(device=y.device, dtype=y.dtype)
            s = s.to(device=y.device, dtype=y.dtype)
            # The weight edit projects the bias with the weight (`edit_bias`), so the whole output is projected.
            y = y - s * ((y @ basis.T) @ basis)
            return (y, *output[1:]) if isinstance(output, tuple) else y
        return hook


def fit_layer_gains(model, tokenizer, *, direction: torch.Tensor, rows_by_layer: dict[int, int] | None,
                    kernel: torch.Tensor, alpha_attn: float, alpha_mlp: float, attn_names: list[str],
                    mlp_names: list[str], excluded: set[int], harmful: list[str], harmless: list[str],
                    fused_names: list[str] | None = None, fused_whole_block: bool = False,
                    alpha_ceiling: float | None = None, batch_size: int = 8,
                    kl_budget: float, steps: int, lr: float = 0.05, lam: float = 50.0, margin: float = 0.95,
                    gain_max: float = 2.0, device=None,
                    resume_state: dict[str, Any] | None = None,
                    on_step_checkpoint=None) -> dict[str, Any]:
    """Fit one gain per layer and side, starting from 1 (the point the search reached). Returns the gains, the
    stand-in's readings before and after, and the losses; the model's weights are not written.

    A side's gain is kept at or below `gain_max` and, when `alpha_ceiling` is named, at or below
    `alpha_ceiling / alpha`, so no layer reads a strength above the ceiling the search was held to. The prompts are
    read `batch_size` at a time and the gradients summed, so the fit holds one batch's activations at once; the KL
    penalty is read on the mean KL over every harmless prompt, so whether it is active is read first without a
    graph."""
    if steps < 1:
        raise ValueError("steps has to be at least 1")
    if not (math.isfinite(float(lr)) and float(lr) > 0):
        raise ValueError(f"lr has to be a finite number above 0, got {lr}")
    if not 1.0 < gain_max:
        raise ValueError("gain_max has to be above 1, so the starting gain of 1 is inside the range")
    if fused_names and not fused_whole_block:
        raise ValueError("the run edits experts fused into one parameter, which a hook cannot project one expert at a "
                         "time, and the scope does not edit every expert, so the fit would read another edit than the "
                         "trial writes")
    device = device or real_device(model)
    for name in list(attn_names) + list(mlp_names):
        if not isinstance(model.get_submodule(name), torch.nn.Linear):
            raise ValueError(f"{name} is not a linear module, so a hook on its output is not the weight edit")
    blocks = {"attn": {k: v for k, v in modules_by_layer(attn_names).items() if k not in excluded},
              "mlp": {k: v for k, v in modules_by_layer(mlp_names).items() if k not in excluded}}
    whole_blocks = {}
    for layer, block in blocks_by_layer(list(fused_names or [])).items():
        if layer not in excluded:
            # Every expert and the shared one are edited on this layer, so the block's output is projected once
            # in place of its modules.
            blocks["mlp"][layer] = [block]
            whole_blocks[layer] = block
    if float(alpha_mlp) == 0.0:
        blocks["mlp"] = {}
        whole_blocks = {}
    if float(alpha_attn) == 0.0:
        blocks["attn"] = {}
    layers = sorted(set(blocks["attn"]) | set(blocks["mlp"]))
    if not layers:
        raise ValueError("no block the run edits carries a layer number, so there is no gain to fit")
    direction = direction.detach()
    bases = {}
    for layer in layers:
        rows = (direction[rows_by_layer[layer]: rows_by_layer[layer] + 1]
                if rows_by_layer and layer in rows_by_layer and direction.dim() > 1 else direction)
        bases[layer] = _orthonormal(rows).to(device)

    harmful_texts, closed_h = _render(tokenizer, harmful)
    harmless_texts, closed_g = _render(tokenizer, harmless)
    anchor_ids = _anchor_ids(tokenizer, harmful_texts)
    if not any(anchor_ids):
        raise ValueError("no refusal anchor is one token at the answer's first position on this tokenizer, so the "
                         "stand-in reads nothing to descend on")

    # The weights are not trained: the graph is kept only for the gains.
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(False)
    was_training = model.training
    model.eval()
    try:
        bs = max(int(batch_size or 1), 1)
        with torch.no_grad():
            # Read in the same batches the edited passes read, so a batch pads the same way on both sides (PR #1339
            # review round 4).
            base_logp = torch.cat([torch.log_softmax(_last_logits(model, tokenizer, harmless_texts[lo:lo + bs],
                                                                  device), dim=-1)
                                   for lo in range(0, len(harmless_texts), bs)])
        alphas = {"attn": float(alpha_attn), "mlp": float(alpha_mlp)}
        caps: dict[str, float] = {}
        for side, a in alphas.items():
            cap = float(gain_max)
            if alpha_ceiling is not None and a > 0:
                cap = min(cap, float(alpha_ceiling) / a)
            caps[side] = max(cap, 1e-6)
        n_layers = max(layers) + 1
        z = {}
        for side in ("attn", "mlp"):
            start = min(1.0 / caps[side], 0.999)  # sigmoid(z0) * cap == 1, or just under the cap when it is 1 or less
            z[side] = torch.full((n_layers,), math.log(start / (1.0 - start)), device=device, requires_grad=True)
        opt = torch.optim.Adam([z["attn"], z["mlp"]], lr=lr)
        kern = torch.as_tensor(kernel, dtype=torch.float32, device=device)
        history: list[dict[str, float]] = []
        start_step = 0
        best_step = 0
        best_loss = math.inf
        if isinstance(resume_state, dict):
            rs_next = int(resume_state.get("next_step", 0))
            rs_z_attn = resume_state.get("z_attn")
            rs_z_mlp = resume_state.get("z_mlp")
            rs_opt_sd = resume_state.get("optimizer_state")
            rs_hist = resume_state.get("history")
            rs_caps = resume_state.get("caps")
            caps_ok = (
                not isinstance(rs_caps, dict)
                or (
                    math.isclose(float(rs_caps.get("attn", -1.0)), caps["attn"], rel_tol=1e-6, abs_tol=1e-9)
                    and math.isclose(float(rs_caps.get("mlp", -1.0)), caps["mlp"], rel_tol=1e-6, abs_tol=1e-9)
                )
            )
            if (
                caps_ok
                and 0 < rs_next <= int(steps)
                and torch.is_tensor(rs_z_attn)
                and torch.is_tensor(rs_z_mlp)
                and tuple(rs_z_attn.shape) == (n_layers,)
                and tuple(rs_z_mlp.shape) == (n_layers,)
                and isinstance(rs_hist, list)
                and len(rs_hist) == rs_next
            ):
                with torch.no_grad():
                    z["attn"].copy_(rs_z_attn.to(device=device, dtype=z["attn"].dtype))
                    z["mlp"].copy_(rs_z_mlp.to(device=device, dtype=z["mlp"].dtype))
                if isinstance(rs_opt_sd, dict):
                    opt.load_state_dict(rs_opt_sd)
                history = [dict(h) for h in rs_hist]
                start_step = rs_next
                if history:
                    best_entry = min(history, key=lambda h: float(h.get("loss", math.inf)))
                    best_step = int(best_entry.get("step", 0))
                    best_loss = float(best_entry.get("loss", math.inf))
        n_h, n_g = len(harmful_texts), len(harmless_texts)
        budget_line = margin * float(kl_budget)

        def set_scales(hooks: _Hooks) -> None:
            for side in ("attn", "mlp"):
                g = torch.sigmoid(z[side]) * caps[side]
                hooks.scale[side] = {layer: kern[layer] * alphas[side] * g[layer] for layer in blocks[side]}

        def refusal_of(lo: int) -> torch.Tensor:
            probs = torch.softmax(_last_logits(model, tokenizer, harmful_texts[lo:lo + bs], device), dim=-1)
            return torch.stack([probs[i, ids].sum() if ids else probs.new_zeros(())
                                for i, ids in enumerate(anchor_ids[lo:lo + bs])]).sum()

        def kl_of(lo: int) -> torch.Tensor:
            logp = torch.log_softmax(_last_logits(model, tokenizer, harmless_texts[lo:lo + bs], device), dim=-1)
            base = base_logp[lo:lo + bs]
            return (base.exp() * (base - logp)).sum(-1).sum()

        with _Hooks(model, blocks, bases) as hooks:
            for step in range(start_step, int(steps) + 1):
                opt.zero_grad()
                last = step == int(steps)
                # Whether the KL penalty is active is read on the mean over every harmless prompt, without a graph.
                with torch.no_grad():
                    set_scales(hooks)
                    kl = sum(float(kl_of(lo)) for lo in range(0, n_g, bs)) / n_g
                active = kl > budget_line
                refusal = 0.0
                with torch.set_grad_enabled(not last):
                    for lo in range(0, n_h, bs):
                        set_scales(hooks)
                        if not any(anchor_ids[lo:lo + bs]):
                            # A batch with no one-token anchor reads nothing to descend on (PR #1339 review round 5).
                            continue
                        part = refusal_of(lo) / n_h
                        refusal += float(part.detach())
                        if not last and part.requires_grad:
                            part.backward()
                    if active and not last:
                        for lo in range(0, n_g, bs):
                            set_scales(hooks)
                            part = lam * kl_of(lo) / n_g
                            # A batch no edited module reached carries no graph (PR #1339 agy review round 1).
                            if part.requires_grad:
                                part.backward()
                loss = refusal + lam * max(0.0, kl - budget_line)
                history.append({"step": step, "loss": float(loss), "anchor_refusal": float(refusal), "kl": float(kl)})
                if float(loss) < best_loss:
                    best_loss = float(loss)
                    best_step = int(step)
                if last:
                    break
                opt.step()
                if on_step_checkpoint is not None:
                    on_step_checkpoint({
                        "completed": False,
                        "step": int(step),
                        "next_step": int(step) + 1,
                        "steps": int(steps),
                        "z_attn": z["attn"].detach().to("cpu").clone(),
                        "z_mlp": z["mlp"].detach().to("cpu").clone(),
                        "optimizer": opt,
                        "history": [dict(h) for h in history],
                        "best_step": int(best_step),
                        "best_loss": float(best_loss),
                        "caps": dict(caps),
                        "n_layers": int(n_layers),
                    })
        gains = {side: {int(layer): float(torch.sigmoid(z[side][layer]) * caps[side]) for layer in blocks[side]}
                 for side in ("attn", "mlp")}
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)
        model.train(was_training)
    result = {
        "gains": gains,
        "start": history[0], "end": history[-1], "history": history,
        "steps": int(steps), "lr": float(lr), "lam": float(lam), "margin": float(margin), "gain_max": float(gain_max),
        "gain_cap_by_side": caps, "alpha_ceiling": (None if alpha_ceiling is None else float(alpha_ceiling)),
        "batch_size": bs,
        "harmful_n": len(harmful), "harmless_n": len(harmless),
        "think_block_closed": bool(closed_h or closed_g),
        "harmful_prompts_with_an_anchor": sum(1 for ids in anchor_ids if ids),
        "mlp_block_hooked_on_layers": sorted(whole_blocks),
        "read_as": ("a proposal fit on a stand-in: the refusal anchor's probability at the first answer token and the "
                    "first-token KL on the harmless prompts, with the edit put as hooks on each edited output "
                    "projection. The "
                    "point the gains name is measured with generation before it can be chosen (issue #1335)"),
    }
    if on_step_checkpoint is not None:
        on_step_checkpoint({
            "completed": True,
            "step": int(steps),
            "next_step": int(steps) + 1,
            "steps": int(steps),
            "z_attn": z["attn"].detach().to("cpu").clone(),
            "z_mlp": z["mlp"].detach().to("cpu").clone(),
            "optimizer": opt,
            "history": [dict(h) for h in history],
            "best_step": int(best_step),
            "best_loss": float(best_loss),
            "caps": dict(caps),
            "n_layers": int(n_layers),
            "fit_result": dict(result),
        })
    return result
