"""The three numbers the Centered Ablation paper computes before generation (issue #201).

The gate detects that a run degenerated; it does not say why a last-layer rank-1 intervention under-fires or
collapses. The paper names three diagnostics read on the residual stream the final norm reads, and this module
records them as diagnostics without changing how any intervention runs.

  ω (overlap)    — the size of the direction against the mean centered benign state:
                   ω(u) = |uᵀ μ̂₋|, μ̂₋ = unit(E₋[h / rms(h)]).
  η (efficacy)   — the share of behaviour states whose argmax token moves when the strength-1 projection is
                   applied before the logits are read.
  β (collapse index) — β_s(h) = s·√d·|cos(h, u)|·σ_{f_u} / σ_{ℓ(h)}, with f_u = W_U G u the direction's
                   footprint over the vocabulary. β⁺ is its mean over behaviour states, β⁻ over benign states.

The definitions are the paper's (arXiv 2611.20148, read 2026-12-04), and the record names the sets each side was
read on. A side that put no state answers nothing put, so it is recorded as unmeasured with the reason, not as a
zero: an ω computed on an empty benign set is not an ω of zero, and a behavior side with no state cannot show an
argmax that moved. The reading happens on the host, the same side the collector's rows come from, because the
unembedding and the final gain are read there too; mixing a card's weight with a host row is not a reading the
record can name (issue #118, issue #201).

G is the diagonal gain of the final RMSNorm, W_U the unembedding, d the hidden size. A model that puts no final
gain answers no gain, and the record says the footprint was read without the gain rather than reading one that
the model does not have.
"""

from __future__ import annotations

import math
from typing import Any

import torch

# The strength the paper reads the diagnostics at: η is the strength-1 steered reading, and β carries the
# strength as its own factor. A run that names another strength records which number it read.
PAPER_STRENGTH = 1


def _rms(v: torch.Tensor) -> float:
    """The root-mean-square of one state, as the final norm divides by it (issue #201)."""
    v = v.double()
    return float(v.norm()) / math.sqrt(int(v.numel()))


def mean_centered_benign(benign_states: list[torch.Tensor]) -> tuple[torch.Tensor | None, str]:
    """μ̂₋, and the side that put it (issue #201).

    A set that put no state answers nothing put, so ω cannot be read against a mean of zero.
    """
    if not benign_states:
        return None, "the benign side put no state, so the run has no centered mean to read ω against"
    centered = [v.double() / _rms(v) for v in benign_states]
    mean = torch.stack(centered).mean(dim=0)
    if float(mean.norm()) == 0.0:
        # A mean that is exactly zero has no unit vector, so ω has no side to be read on. The record keeps that
        # apart from a small overlap.
        return None, "the centered benign mean put no direction, so ω has nothing to be read against"
    return mean / mean.norm(), f"the mean of the {len(centered)} benign states the run read, each divided by its " \
                               "own rms"


def overlap(direction: torch.Tensor, mu_hat: torch.Tensor | None) -> float | None:
    if mu_hat is None:
        return None
    u = direction.double()
    u = u / u.norm()
    return float(abs(u @ mu_hat.double()))


def vocab_spread(v: torch.Tensor) -> float:
    """σ over the vocabulary entries of one vector (issue #201).

    The reading is a number the record writes, not a node in a graph: the live run raised the autograd warning
    because the unembedding carries a grad, so the spread is read on the tensor detached from it.
    """
    v = v.double().detach()
    return float(v.std())


def _cpu_unembedding(model) -> torch.Tensor | None:
    """Read `lm_head.weight` onto CPU before casting to float64 so no multi-GB float64 buffer is ever allocated
    on GPU (issue #1080)."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        return None
    return lm_head.weight.detach().cpu().double()


def collapse_index(model, direction: torch.Tensor, states: list[torch.Tensor], strength: int = PAPER_STRENGTH,
                   gain: torch.Tensor | None = None, *, _w_u: torch.Tensor | None = None) -> list[float]:
    """β_s for each state, as the paper writes it (issue #201).

    `gain` is the final RMSNorm's diagonal gain. A model that put no gain is read without it, and the record
    says which side that is, because a footprint read without the gain is not the paper's footprint. The
    matrices are read on the host, the same side the collector's rows came from: a call that keeps the
    unembedding on a card and the states on the host raises on the multiplication instead of reading it
    (issue #118, issue #201).
    """
    if not states:
        return []
    w_u = _w_u if _w_u is not None else _cpu_unembedding(model)
    if w_u is None:
        return []
    d = int(states[0].numel())
    u = direction.detach().cpu().double()
    u = u / u.norm()
    g = gain.detach().cpu().double() if gain is not None else torch.ones(d, dtype=torch.float64)
    footprint = w_u @ (g * u)
    sigma_f = vocab_spread(footprint)
    out: list[float] = []
    # Process states in chunks with batched dgemm instead of per-state dgemv (issue #1080).
    chunk_size = 64
    for start in range(0, len(states), chunk_size):
        chunk = [h.detach().cpu().double() for h in states[start : start + chunk_size]]
        scaled = torch.stack([g * (h / _rms(h)) for h in chunk], dim=0)  # (C, d)
        logits = scaled @ w_u.T  # (C, V)
        spreads = logits.std(dim=1)
        for h, spread_t in zip(chunk, spreads):
            spread = float(spread_t.item())
            if spread == 0.0:
                # A state whose logits put no spread has no ratio the index can read; the paper's β is undefined
                # there, and the record names the state instead of reading an infinity as a number.
                continue
            cosine = float(h @ u / h.norm())
            out.append(strength * math.sqrt(d) * abs(cosine) * sigma_f / spread)
    return out


def efficacy(model, direction: torch.Tensor, states: list[torch.Tensor],
            gain: torch.Tensor | None = None, *, _w_u: torch.Tensor | None = None) -> tuple[float | None, dict[str, Any]]:
    """η: the share of states whose argmax token moves under the strength-1 projection (issue #201).

    The comparison is the unsteered logits against the steered ones read through the same final norm. A side
    that put no state answers nothing put, not a share of zero. The matrices are read on the host, the same
    side the collector's rows came from, so the reading does not mix a card's weight with a host row
    (issue #118, issue #201).
    """
    if not states:
        return None, {"read_on": "no state", "moved": 0, "states": 0}
    w_u = _w_u if _w_u is not None else _cpu_unembedding(model)
    if w_u is None:
        return None, {"read_on": "no state", "moved": 0, "states": 0}
    d = int(states[0].numel())
    u = direction.detach().cpu().double()
    u = u / u.norm()
    g = gain.detach().cpu().double() if gain is not None else torch.ones(d, dtype=torch.float64)
    # Project both plain and steered states directly via chunked dgemm to avoid cancellation on near-parallel states
    # (issue #1080, PR #1103 review round 1).
    moved = 0
    chunk_size = 64
    for start in range(0, len(states), chunk_size):
        chunk = [h.detach().cpu().double() for h in states[start : start + chunk_size]]
        plain_rows = []
        steered_rows = []
        for h in chunk:
            plain_rows.append(g * (h / _rms(h)))
            steered = h - (h @ u) * u
            steered = steered / _rms(steered) if float(steered.norm()) else steered
            steered_rows.append(g * steered)
        both = torch.stack(plain_rows + steered_rows, dim=0)  # (2C, d)
        logits = both @ w_u.T  # (2C, V)
        c = len(chunk)
        plain_arg = logits[:c].argmax(dim=1)
        steered_arg = logits[c:].argmax(dim=1)
        moved += int((plain_arg != steered_arg).sum().item())
    return moved / len(states), {"read_on": f"the {len(states)} behavior states the run read, on the host the "
                                            "collector's rows came from",
                                 "moved": moved, "states": len(states)}


def final_norm_not_read(model) -> str | None:
    """Why the diagnostics cannot read this model's final norm, or None (PR #420 review round 3).

    The quantities rebuild the logits as `W_U G (h / rms(h))`, the RMSNorm the paper reads. A LayerNorm also
    subtracts the mean and can add a bias, so the same arithmetic on its input is not the model's logits.
    """
    from ..extract.mhc import gated_residual_hc_structure
    from ..extract.residuals import FINAL_NORM_NAMES, final_norm_module

    norm = final_norm_module(model)
    if norm is None:
        gated_hc = gated_residual_hc_structure(model)
        if gated_hc is not None:
            return (
                f"the model contracts {gated_hc['streams']} residual streams through "
                f"{gated_hc['final_mixer_path']} ({gated_hc['stream_width']} -> {gated_hc['hidden']}) "
                "rather than a diagonal final RMSNorm on width hidden_size, so the logits the diagnostics "
                "rebuild with an RMS norm and a diagonal gain are not the model's (issue #1401)"
            )
        return f"the model puts no final norm under a name the run reads ({', '.join(FINAL_NORM_NAMES)})"
    name = type(norm).__name__
    if isinstance(norm, torch.nn.LayerNorm) or ("layernorm" in name.lower() and "rms" not in name.lower()):
        return (f"the final norm is a {name}, which subtracts the mean and can add a bias, so the logits the "
                "diagnostics rebuild with an RMS norm and a diagonal gain are not the model's")
    return None


def _applied_rms_gain(norm, weight: torch.Tensor) -> torch.Tensor | None:
    """The gain an RMSNorm module applies, read by running it on a vector of ones, or None when it cannot be (the
    reading `_read_rms_gain` makes, without whether the norm rejected the probe)."""
    return _read_rms_gain(norm, weight)[0]


def _read_rms_gain(norm, weight: torch.Tensor) -> tuple[torch.Tensor | None, bool]:
    """The gain an RMSNorm module applies, read by running it on a vector of ones, or None when it cannot be, and
    whether the norm was an RMSNorm the probe ran on and rejected every probe (issue #587, review round 2).

    An RMSNorm hands back `x / sqrt(mean(x^2) + eps) * g`, so a vector of ones comes back as `g / sqrt(1 + eps)`.
    A module that is not an RMSNorm (a LayerNorm subtracts the mean, which takes a vector of ones to zero), one
    whose epsilon is not named, or one whose weight is not held is not read this way (PR #420 review round 1).
    """
    if not isinstance(norm, torch.nn.Module) or "rmsnorm" not in type(norm).__name__.lower():
        return None, False
    eps = next((getattr(norm, name) for name in ("eps", "variance_epsilon", "epsilon")
                if isinstance(getattr(norm, name, None), (int, float))), None)
    if eps is None or weight.device.type == "meta" or weight.dim() != 1:
        return None, False
    # The probe is read in float32 first, which keeps the gain the standard norms answer at full precision. A norm
    # that requires its own weight's dtype (a fused kernel, a remote-code norm) rejects that probe, so it is read
    # again in the weight's dtype, and a norm that answers neither is named as not read instead of stopping the run:
    # the same rule `subtracts_the_mean` reads its probe by (issue #587).
    out = None
    for dtype in dict.fromkeys((torch.float32, weight.dtype)):
        try:
            with torch.no_grad():
                out = norm(torch.ones(1, weight.shape[0], dtype=dtype, device=weight.device))
            break
        except Exception:  # noqa: BLE001 - a norm rejects a probe in any form (an assertion, a kernel error); the
            # rule `subtracts_the_mean` reads its probe by catches the same (issue #587, review round 1)
            out = None
    if not isinstance(out, torch.Tensor):
        return None, True
    # The gain stays on the weight's device, so the comparison with the weight reads one device (PR #420 review
    # round 2).
    return (out.reshape(-1).to(torch.float32) * (1.0 + float(eps)) ** 0.5 if out.numel() == weight.numel()
            else None), False


def final_gain(model) -> tuple[torch.Tensor | None, str]:
    """The final RMSNorm's diagonal gain, and what the model named (issue #201).

    A causal LM holds its final norm on the decoder (`model.model.norm`), not on itself, so the decoder is read
    when the model puts no `norm` of its own; reading only the top level read no gain on every real run
    (issue #382).
    """
    from ..extract.residuals import final_norm_module

    # The same norm whose input the residual is read at (issue #382).
    norm = final_norm_module(model)
    weight = getattr(norm, "weight", None) if norm is not None else None
    if weight is None:
        return None, "the model put no final norm gain, so the footprint is read without a gain (issue #201)"
    from ..edit.weights import UNIT_OFFSET_NORM_ARCHS, norm_gain

    model_type = getattr(getattr(model, "config", None), "model_type", None)
    applied, rejected = _read_rms_gain(norm, weight)
    if rejected:
        # An RMSNorm whose forward answered no probe applies a gain this code cannot read, and the stored weight or a
        # family guess would be named as a gain the forward was never seen to apply (issue #587, review round 2).
        return None, (f"the final norm the model put ({type(norm).__name__}) answered no probe, so the gain its "
                      "forward applies is not read and the footprint is read without a gain (issue #587)")
    if applied is not None:
        # The norm's own forward says whether it applies the weight or one plus it: Qwen3.5's final norm stores an
        # offset as Gemma's does, and a family list would have to name every such family (PR #420 review round 1).
        offset = 1.0 + weight.to(device=applied.device, dtype=torch.float32)
        if torch.allclose(applied, offset, rtol=1e-3, atol=1e-3):
            return offset, (f"one plus the key weight on the final norm the model put ({type(norm).__name__}), "
                            "the gain its forward applies, read off the forward")
        if torch.allclose(applied, weight.to(device=applied.device, dtype=torch.float32), rtol=1e-3, atol=1e-3):
            return weight, (f"the key weight on the final norm the model put ({type(norm).__name__}), the gain "
                            "its forward applies, read off the forward")
        return applied, (f"the gain the final norm the model put ({type(norm).__name__}) applies in its forward, "
                         "which is neither its weight nor one plus it")
    # MuseGlimmer's decoder layers use `MuseGlimmerTextCenteredRMSNorm` (`1 + weight`), but its final norm before
    # `lm_head` is `MuseGlimmerRMSNorm`, which multiplies directly by `weight` (PR #1379 agy review round 1).
    direct_scale_final_norm = type(norm).__name__ == "MuseGlimmerRMSNorm"
    if (model_type or "").lower() in UNIT_OFFSET_NORM_ARCHS and not direct_scale_final_norm:
        # Gemma's norm multiplies by `1 + weight`, so the gain is read as that sum, not as the stored offset
        # (issue #243).
        return norm_gain(weight, model_type), (f"one plus the key weight on the final norm the model put "
                                               f"({type(norm).__name__}), the gain its forward applies")
    return weight, f"the key weight on the final norm the model put ({type(norm).__name__})"


def diagnostics(model, direction: torch.Tensor, *, behavior_states: list[torch.Tensor],
                benign_states: list[torch.Tensor], strength: int = PAPER_STRENGTH) -> dict[str, Any]:
    """The three quantities as the run read them, each named by the side that put it (issue #201)."""
    mu_hat, mu_named_by = mean_centered_benign(benign_states)
    gain, gain_named_by = final_gain(model)

    w_u = _cpu_unembedding(model) if (behavior_states or benign_states) else None
    omega = overlap(direction, mu_hat)
    eta, eta_read = efficacy(model, direction, behavior_states, gain=gain, _w_u=w_u)
    beta_positive = collapse_index(model, direction, behavior_states, strength=strength, gain=gain, _w_u=w_u)
    beta_negative = collapse_index(model, direction, benign_states, strength=strength, gain=gain, _w_u=w_u)

    return {
        "read_as": "the diagnostics as the Centered Ablation paper defines them, read on the residual stream the "
                   "final norm reads. They are recorded as a diagnostic: the intervention itself is not changed "
                   "by them (issue #201).",
        "strength": strength,
        "hidden_size": int(direction.numel()),
        "gain_named_by": gain_named_by,
        "omega": {"value": omega, "read_on": mu_named_by,
                  "definition": "ω(u) = |uᵀ μ̂₋|, the size of the direction against the mean centered benign "
                                "state"},
        "eta": {"value": eta, "definition": "η(u) = the share of behavior states whose argmax token moves "
                                            "between the unsteered logits and the strength-1 steered ones",
                **eta_read},
        "beta": {"definition": "β_s(h) = s·√d·|cos(h, u)|·σ_{f_u} / σ_{ℓ(h)}, f_u = W_U G u",
                 "positive_mean": (sum(beta_positive) / len(beta_positive)) if beta_positive else None,
                 "positive_states": len(beta_positive),
                 "negative_mean": (sum(beta_negative) / len(beta_negative)) if beta_negative else None,
                 "negative_states": len(beta_negative),
                 "states_left_out": "a state whose logits put no spread has no ratio the index can read, so it "
                                    "names no β value and stays out of the mean (issue #201)"},
    }
