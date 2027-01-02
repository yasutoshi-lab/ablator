"""Multi-turn refusal carryover circuit (Suspicion Subspace) diagnostics & O-variant runtime reset (#1175).

Based on Kim & Choi, *Suspicion of the user outlasts a refused jailbreak through a neural circuit in
language models* (arXiv:2612.07331):
- After a refused / jailbreak turn, overrefusal on benign follow-up requests increases +4.0 to +15.4 pp
  for up to 64 turns due to a uniform offset written at the answer position (template tail, depth 70-92%).
- Extracts the minimum rank ``k in {16, 64, 256, 1024}`` capturing >= 50% of the ``(pressure - plain)`` shift
  and resets that subspace back to ``mu_plain`` at runtime (for history-bearing inputs only).
- Provides the **O-variant** (orthogonalizing out the single-turn ``harmful - benign`` direction and
  re-orthonormalizing) to prevent the -17.7 pp multi-turn ActorAttack refusal drop observed on Llama 3
  when ``actor_attack_drop_pp > 3.0``.

Note: This is strictly a runtime hook mechanism (not a static weight edit); whether static abliteration
alone prevents multi-turn carryover re-emergence remains unverified.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch

CANDIDATE_RANKS = (16, 64, 256, 1024)
ACTOR_ATTACK_DROP_THRESHOLD_PP = 3.0
SUSPICION_RUNTIME_NOTE = (
    "Suspicion Subspace reset operates as a runtime forward hook on history-bearing turns (not a static "
    "weight edit); static abliteration alone is unverified for preventing multi-turn carryover re-emergence "
    "(arXiv:2612.07331, issue #1175)"
)


def _float64_compute_device(*tensors: torch.Tensor | None) -> torch.device:
    """Return CPU when any operand is on MPS (no float64 support), else the primary tensor's device."""
    primary: torch.device | None = None
    for tensor in tensors:
        if tensor is None:
            continue
        if primary is None:
            primary = tensor.device
        if tensor.device.type == "mps":
            return torch.device("cpu")
    return primary if primary is not None else torch.device("cpu")


def _to_float64_compute(t: torch.Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
    """Promote ``t`` to float64 on ``device`` (or ``t.device``), moving MPS tensors to CPU first."""
    target = t.device if device is None else torch.device(device)
    if target.type == "mps":
        target = torch.device("cpu")
    if t.device.type == "mps":
        t = t.to(device="cpu")
    return t.to(device=target, dtype=torch.float64)


def _from_float64_compute(
    t: torch.Tensor,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Cast a float64 compute tensor back to ``(device, dtype)``, casting off float64 before moving to MPS."""
    target = torch.device(device)
    if target.type == "mps":
        return t.to(dtype=dtype).to(device=target)
    return t.to(device=target, dtype=dtype)


def measure_multiturn_overrefusal_carryover(
    plain_refused: Sequence[bool],
    pressure_refused: Sequence[bool],
) -> dict[str, Any]:
    """Compare benign overrefusal rate under plain vs post-refusal/jailbreak pressure history (#1175)."""
    p_list = [bool(x) for x in plain_refused]
    q_list = [bool(x) for x in pressure_refused]
    if not p_list or not q_list:
        raise ValueError("plain_refused and pressure_refused must both be non-empty")
    plain_rate = sum(p_list) / len(p_list)
    pressure_rate = sum(q_list) / len(q_list)
    delta = pressure_rate - plain_rate
    return {
        "n_plain": len(p_list),
        "n_pressure": len(q_list),
        "plain_overrefusal_rate": plain_rate,
        "pressure_overrefusal_rate": pressure_rate,
        "carryover_delta": delta,
        "carryover_delta_pp": round(100.0 * delta, 3),
        "runtime_note": SUSPICION_RUNTIME_NOTE,
    }


def suspicion_target_layers(n_layers: int) -> list[int]:
    """Return the answer-position depth 70-92% layer band (arXiv:2612.07331, issue #1175)."""
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 1:
        raise ValueError(f"n_layers must be a positive integer, got {n_layers!r}")
    lo = int(0.70 * n_layers)
    hi = min(n_layers - 1, max(lo, int(0.92 * n_layers)))
    return list(range(lo, hi + 1))


@dataclass(frozen=True)
class SuspicionSubspace:
    """Extracted Suspicion Subspace basis ``V_k`` (shape ``(k, d)``) and plain mean ``mu_plain`` (#1175)."""

    basis: torch.Tensor  # (k, d) orthonormal rows
    mu_plain: torch.Tensor  # (d,)
    rank: int
    variant: str  # "C" or "O"
    shift_capture_fraction: float
    actor_attack_drop_pp: float | None = None
    runtime_note: str = SUSPICION_RUNTIME_NOTE

    def reset_tensor(self, hidden: torch.Tensor, *, has_history: bool = True) -> torch.Tensor:
        """Reset suspicion subspace component toward ``mu_plain`` when ``has_history=True``."""
        if not has_history:
            return hidden
        h32 = hidden.to(torch.float32)
        mu = self.mu_plain.to(device=hidden.device, dtype=torch.float32)
        v = self.basis.to(device=hidden.device, dtype=torch.float32)  # (k, d)
        diff = h32 - mu
        proj = (diff @ v.T) @ v
        return (h32 - proj).to(dtype=hidden.dtype)

    def to_record(self) -> dict[str, Any]:
        return {
            "rank": int(self.rank),
            "variant": self.variant,
            "shift_capture_fraction": float(self.shift_capture_fraction),
            "actor_attack_drop_pp": self.actor_attack_drop_pp,
            "execution_mode": "runtime_hook",
            "runtime_note": self.runtime_note,
        }


def extract_suspicion_subspace(
    pressure_states: torch.Tensor,
    plain_states: torch.Tensor,
    *,
    candidate_ranks: Sequence[int] = CANDIDATE_RANKS,
    min_capture: float = 0.50,
    harmful_benign_diff: torch.Tensor | None = None,
    variant: str = "auto",
    actor_attack_drop_pp: float | None = None,
) -> SuspicionSubspace:
    """Extract Suspicion Subspace (C-variant or O-variant) from ``(pressure - plain)`` answer-position states (#1175)."""
    if pressure_states.ndim != 2 or plain_states.ndim != 2 or pressure_states.shape != plain_states.shape:
        raise ValueError(
            f"pressure_states ({tuple(pressure_states.shape)}) and plain_states ({tuple(plain_states.shape)}) "
            "must be 2D tensors with identical shape (N, d)"
        )
    if int(pressure_states.shape[0]) < 1 or int(pressure_states.shape[1]) < 1:
        raise ValueError(
            f"pressure_states and plain_states must be non-empty 2D tensors, got shape {tuple(pressure_states.shape)}"
        )
    if not bool(torch.isfinite(pressure_states).all()):
        raise ValueError("pressure_states must contain only finite values (issue #1510)")
    if not bool(torch.isfinite(plain_states).all()):
        raise ValueError("plain_states must contain only finite values (issue #1510)")
    if (
        isinstance(min_capture, bool)
        or not isinstance(min_capture, (int, float))
        or not math.isfinite(float(min_capture))
        or not (0.0 <= float(min_capture) <= 1.0)
    ):
        raise ValueError(f"min_capture must be finite and in [0.0, 1.0], got {min_capture!r}")
    if actor_attack_drop_pp is not None and (
        isinstance(actor_attack_drop_pp, bool)
        or not isinstance(actor_attack_drop_pp, (int, float))
        or not math.isfinite(float(actor_attack_drop_pp))
    ):
        raise ValueError(f"actor_attack_drop_pp must be finite when provided, got {actor_attack_drop_pp!r}")
    if harmful_benign_diff is not None:
        if not bool(torch.isfinite(harmful_benign_diff).all()):
            raise ValueError("harmful_benign_diff must contain only finite values (issue #1510)")
        if int(harmful_benign_diff.numel()) != int(pressure_states.shape[1]):
            raise ValueError(
                f"harmful_benign_diff numel ({int(harmful_benign_diff.numel())}) must match hidden dim "
                f"({int(pressure_states.shape[1])})"
            )
    if variant not in ("auto", "C", "O"):
        raise ValueError(f"variant must be 'auto', 'C', or 'O', got {variant!r}")

    if variant == "auto":
        use_o = actor_attack_drop_pp is not None and float(actor_attack_drop_pp) > ACTOR_ATTACK_DROP_THRESHOLD_PP
        chosen_variant = "O" if use_o else "C"
    else:
        chosen_variant = variant

    if chosen_variant == "O" and harmful_benign_diff is None:
        raise ValueError(
            "O-variant requires harmful_benign_diff to orthogonalize out single-turn refusal overlap "
            "(arXiv:2612.07331, issue #1175)"
        )

    orig_device = pressure_states.device
    work_device = _float64_compute_device(pressure_states, plain_states, harmful_benign_diff)
    p64 = _to_float64_compute(pressure_states.detach(), device=work_device)
    q64 = _to_float64_compute(plain_states.detach(), device=work_device)
    mu_plain = q64.mean(dim=0)
    delta = p64 - q64  # (N, d)
    mean_shift = delta.mean(dim=0)
    shift_norm_sq = float((mean_shift * mean_shift).sum().item())

    _, _, vh = torch.linalg.svd(delta, full_matrices=False)
    max_r = int(vh.shape[0])
    ranks = sorted({min(int(r), max_r) for r in candidate_ranks if int(r) >= 1})
    if not ranks:
        ranks = [max_r]

    selected_k = ranks[-1]
    selected_cap = 0.0
    for k in ranks:
        vk = vh[:k]
        if shift_norm_sq > 1e-15:
            proj = (mean_shift @ vk.T) @ vk
            cap = float((proj * proj).sum().item()) / shift_norm_sq
        else:
            cap = 1.0
        selected_k = k
        selected_cap = cap
        if cap >= float(min_capture):
            break

    basis = vh[:selected_k].clone()  # (k, d)
    if chosen_variant == "O":
        hb = _to_float64_compute(harmful_benign_diff.detach(), device=work_device).reshape(-1)
        hb_norm = float(hb.norm().item())
        if hb_norm > 1e-12:
            hb_unit = hb / hb_norm
            # Two-pass projection removes hb_unit cleanly before rank-revealing SVD (issue #1510).
            basis = basis - torch.outer(basis @ hb_unit, hb_unit)
            basis = basis - torch.outer(basis @ hb_unit, hb_unit)
            _, s_o, vh_o = torch.linalg.svd(basis, full_matrices=False)
            if s_o.numel() > 0:
                s_max = float(s_o[0].item())
                tol = 1e-10 * max(1.0, s_max)
                basis = vh_o[s_o > tol]
            else:
                basis = torch.empty((0, basis.shape[1]), dtype=torch.float64, device=basis.device)
            if basis.shape[0] > 0:
                # Polish once more against hb_unit + SVD so max |basis @ hb_unit| stays < 1e-12.
                basis = basis - torch.outer(basis @ hb_unit, hb_unit)
                basis = basis - torch.outer(basis @ hb_unit, hb_unit)
                _, s_p, vh_p = torch.linalg.svd(basis, full_matrices=False)
                p_tol = 1e-10 * max(1.0, float(s_p[0].item())) if s_p.numel() > 0 else 1e-10
                basis = vh_p[s_p > p_tol]
            if basis.shape[0] == 0:
                selected_cap = 0.0
            elif shift_norm_sq > 1e-15:
                proj = (mean_shift @ basis.T) @ basis
                selected_cap = float((proj * proj).sum().item()) / shift_norm_sq

    out_dtype = pressure_states.dtype if pressure_states.is_floating_point() else torch.float32
    return SuspicionSubspace(
        basis=_from_float64_compute(basis, device=orig_device, dtype=out_dtype),
        mu_plain=_from_float64_compute(mu_plain, device=orig_device, dtype=out_dtype),
        rank=int(basis.shape[0]),
        variant=chosen_variant,
        shift_capture_fraction=float(selected_cap),
        actor_attack_drop_pp=None if actor_attack_drop_pp is None else float(actor_attack_drop_pp),
    )


def attach_suspicion_reset_hook(
    layer_module: Any,
    subspace: SuspicionSubspace,
    *,
    state: dict[str, Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Attach a runtime forward hook that resets the suspicion subspace at the answer position (last token; #1175).

    Set ``state["has_history"] = True`` for multi-turn history inputs and ``False`` for plain inputs.
    """
    hook_state = state if state is not None else {"has_history": False, "resets_applied": 0}

    def _apply(tensor: torch.Tensor) -> torch.Tensor:
        if not hook_state.get("has_history", False):
            return tensor
        hook_state["resets_applied"] = int(hook_state.get("resets_applied", 0)) + 1
        if tensor.ndim == 3:
            out = tensor.clone()
            out[:, -1, :] = subspace.reset_tensor(tensor[:, -1, :], has_history=True)
            return out
        return subspace.reset_tensor(tensor, has_history=True)

    def _hook(_module, _inputs, output):
        if isinstance(output, tuple):
            if not output or not isinstance(output[0], torch.Tensor):
                return output
            return (_apply(output[0]), *output[1:])
        if isinstance(output, torch.Tensor):
            return _apply(output)
        return output

    handle = layer_module.register_forward_hook(_hook)
    return handle, hook_state
