"""A strength-search trial's generations read on a generation server, with the trial's edit as a LoRA adapter
(issue #1058).

The trial edits the weights in the process, and its KL and capability readings stay there: they need the logits. The
generation is the slow part on an offloaded model, and the edit is a low-rank change of the weights it writes, so it is
handed to an engine that applies LoRA adapters (vLLM): the change the undo record holds as `Q @ B` (issue #1046) is
written as one adapter per trial, loaded on the server, generated on, and unloaded.

The engine applies the adapter as `x W + x A B` at its own precision, while the process writes `W + Q B` rounded to the
weight's dtype. The two need not agree token for token, so the record names the generations as read on the server
with the adapter, not as the process's generations.
"""

from __future__ import annotations

import errno
import json
import math
import os
import re
import shutil
import sys
import tempfile
import uuid
import weakref
from pathlib import Path
from typing import Any

import torch

DEV_SHM_DIR = Path("/dev/shm")
DEFAULT_SHM_MIN_FREE_BYTES = 512 * 1024 * 1024  # 512 MiB

# The names the checkpoint (and so the engine) gives a routed expert's gate, output and up projections, per model type,
# where they are not `gate_proj`, `down_proj`, `up_proj`. transformers fuses the experts into one parameter
# (`experts.down_proj`), while the engine reads them per expert under the checkpoint's own names.
EXPERT_NAMES = {"lfm2_moe": ("w1", "w2", "w3")}
DEFAULT_EXPERT_NAMES = ("gate_proj", "down_proj", "up_proj")


class AdapterNotWritable(ValueError):
    """The trial's change cannot be written as an adapter: a write held whole, or a write with no name."""


def engine_module_name(name: str, model_type: str | None) -> str:
    """The module name the engine reads for a weight the undo record names.

    A fused expert slice is named `<parameter>#<expert>` (`model.layers.3.feed_forward.experts.down_proj#7`); the
    engine reads it as `model.layers.3.feed_forward.experts.7.<output name>`. A module's weight keeps its name.
    """
    if "#" not in name:
        return name
    parameter, expert = name.rsplit("#", 1)
    if not expert.isdigit():
        raise AdapterNotWritable(f"{name!r} names no expert index after '#' (issue #1058)")
    parent, leaf = parameter.rsplit(".", 1)
    names = EXPERT_NAMES.get(str(model_type or "").lower())
    out_name = names[1] if names else leaf
    return f"{parent}.{int(expert)}.{out_name}"


def pad_experts(factors: dict[str, tuple[torch.Tensor, torch.Tensor]], *, model_type: str | None, num_experts: int,
                hidden: int, intermediate: int,
                dtype: torch.dtype = torch.bfloat16,
                zero_cache: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] | None = None
                ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Fill every expert of a layer whose experts the trial wrote with a zero change where it wrote none.

    The engine packs a layer's expert adapters into one tensor per projection, and reads the gate, output and up
    projections of every expert there (vLLM 0.35 `PackedLoRALayerWeights.pack_moe`): a layer where only the output
    side of some experts carries a change is refused. A zero adapter changes nothing, so the change the engine applies
    is still the trial's (PR #1061, found on the first served run). Zero tensors are allocated directly in `dtype`
    (bfloat16 by default) to avoid allocating hundreds of megabytes of float32 zeros per trial (issue #1072), and
    shared read-only zero tensors are cached by `(shape, dtype)` across experts and trials (issue #1114).
    """
    gate, down, up = EXPERT_NAMES.get(str(model_type or "").lower(), DEFAULT_EXPERT_NAMES)
    pattern = re.compile(rf"^(.*\.experts)\.(\d+)\.{re.escape(down)}$")
    layers = {m.group(1) for module in factors if (m := pattern.match(module))}
    if not layers:
        return factors
    rank = max(a.shape[0] for a, _ in factors.values())
    cache = zero_cache if zero_cache is not None else {}

    def _zeros(shape: tuple[int, ...]) -> torch.Tensor:
        key = (shape, dtype)
        cached = cache.get(key)
        if cached is None:
            cached = torch.zeros(shape, dtype=dtype)
            cache[key] = cached
        return cached

    down_zeros = (_zeros((rank, intermediate)), _zeros((hidden, rank)))
    gate_up_zeros = (_zeros((rank, hidden)), _zeros((intermediate, rank)))
    out = dict(factors)
    for layer in sorted(layers):
        for expert in range(num_experts):
            base = f"{layer}.{expert}"
            out.setdefault(f"{base}.{down}", down_zeros)
            for name in (gate, up):
                out.setdefault(f"{base}.{name}", gate_up_zeros)
    return out


def adapter_factors(changes: list[dict], model_type: str | None = None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """`{module: (A, B)}` with `change = B @ A` in the `(out, in)` layout the engine reads (LoRA's `lora_B @ lora_A`).

    Two writes to one module in a trial are put side by side, so the adapter's change is their sum. A write the
    record held whole, or one it holds without a name, cannot be read as low-rank: it is refused, since an adapter
    that left it out would generate on a different model than the trial measured.
    """
    by_module: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for change in changes:
        if change["form"] != "low_rank":
            raise AdapterNotWritable(f"the trial wrote {change.get('name') or 'a tensor'} whole, so its change is not "
                                     "known to be low-rank and cannot be written as an adapter (issue #1058)")
        if not change.get("name"):
            raise AdapterNotWritable("the trial wrote a tensor the record holds without a name, so the adapter could "
                                     "not say which module it changes (issue #1058)")
        Q, B = change["Q"].float(), change["B"].float()
        if change.get("layout") == "in_out":
            # Stored output-last: the change is `(Q B)^T = B^T Q^T` in the engine's layout.
            lora_b, lora_a = B.T, Q.T
        else:
            lora_b, lora_a = Q, B
        by_module.setdefault(engine_module_name(change["name"], model_type), []).append(
            (lora_a.contiguous(), lora_b.contiguous()))
    out = {}
    for module, parts in by_module.items():
        out[module] = (torch.cat([a for a, _ in parts], dim=0), torch.cat([b for _, b in parts], dim=1))
    return out


def _save_adapter_tensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    """Save adapter tensors to safetensors, supporting shared read-only zero tensors without duplicating memory.

    `safetensors.torch.save_file` rejects dicts whose values alias the same storage. When `pad_experts` reuses cached
    zero tensors (issue #1114), serialize via `safetensors.serialize_file` + `TensorSpec` so zero buffers are read
    directly without extra copies, falling back to cloning aliases on older safetensors or big-endian hosts.
    """
    import safetensors
    from safetensors.torch import save_file

    seen_storage: set[int] = set()
    has_shared = False
    for tensor in tensors.values():
        if tensor.numel() == 0:
            continue
        storage_ptr = tensor.untyped_storage().data_ptr()
        if storage_ptr in seen_storage:
            has_shared = True
            break
        seen_storage.add(storage_ptr)

    if not has_shared:
        save_file(tensors, str(path))
        return

    if hasattr(safetensors, "TensorSpec") and sys.byteorder == "little":
        keep_alive: list[torch.Tensor] = []
        specs = {}
        for key, tensor in tensors.items():
            cpu_tensor = tensor.detach().to("cpu").contiguous()
            keep_alive.append(cpu_tensor)
            specs[key] = safetensors.TensorSpec(
                dtype=str(cpu_tensor.dtype).split(".")[-1],
                shape=cpu_tensor.shape,
                data_ptr=cpu_tensor.data_ptr(),
                data_len=cpu_tensor.numel() * cpu_tensor.element_size(),
            )
        safetensors.serialize_file(specs, str(path))
        return

    unique: dict[str, torch.Tensor] = {}
    used_storage: set[int] = set()
    for key, tensor in tensors.items():
        if tensor.numel() > 0:
            storage_ptr = tensor.untyped_storage().data_ptr()
            if storage_ptr in used_storage:
                tensor = tensor.clone()
            used_storage.add(tensor.untyped_storage().data_ptr())
        unique[key] = tensor
    save_file(unique, str(path))


def _create_temp_adapter_root() -> Path:
    """Create a private (`0700`) temp directory in the system temporary directory."""
    root = Path(tempfile.mkdtemp(prefix="ablator-trial-"))
    os.chmod(root, 0o700)
    return root


def _create_adapter_root(*, shm_dir: Path | None = None,
                         min_free_bytes: int = DEFAULT_SHM_MIN_FREE_BYTES) -> tuple[Path, bool]:
    """Create a private (`0700`) temp directory for trial adapters, preferring `/dev/shm` when writable with
    sufficient free space and falling back cleanly to the system temp directory otherwise (issue #1114).

    Returns `(path, using_shm)`.
    """
    target_shm = DEV_SHM_DIR if shm_dir is None else Path(shm_dir)
    try:
        if target_shm.is_dir() and os.access(target_shm, os.W_OK | os.X_OK):
            if shutil.disk_usage(target_shm).free >= min_free_bytes:
                root = Path(tempfile.mkdtemp(prefix="ablator-trial-", dir=str(target_shm)))
                os.chmod(root, 0o700)
                return root, True
    except OSError:
        pass
    return _create_temp_adapter_root(), False


def _estimated_adapter_bytes(factors: dict[str, tuple[torch.Tensor, torch.Tensor]],
                             dtype: torch.dtype = torch.bfloat16) -> int:
    """Conservative upper bound on serialized adapter size in bytes (tensors + header/config margin)."""
    if not factors:
        return 0
    rank = max(a.shape[0] for a, _ in factors.values())
    elem_size = torch.empty((), dtype=dtype).element_size()
    total = sum((rank * a.shape[1] + b.shape[0] * rank) * elem_size for a, b in factors.values())
    return total + (1 << 20)


def _is_enospc(exc: BaseException) -> bool:
    """Whether an exception represents an out-of-space error (including Rust safetensors errors)."""
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return True
    return "no space left on device" in str(exc).lower()


def write_adapter(directory: Path, factors: dict[str, tuple[torch.Tensor, torch.Tensor]], *,
                  base_model: str, dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
    """Write the factors as a PEFT LoRA adapter the engine loads, and return what was written.

    Every module gets the same rank (the largest), padded with zeros: the engine holds one rank per adapter.
    `lora_alpha` equals the rank, so the scaling is 1 and the change is `B @ A` as computed.
    """
    if not factors:
        raise AdapterNotWritable("the trial wrote nothing, so there is no adapter to write (issue #1058)")
    rank = max(a.shape[0] for a, _ in factors.values())
    tensors = {}
    for module, (a, b) in factors.items():
        if a.shape[0] < rank:
            a = torch.cat([a, a.new_zeros(rank - a.shape[0], a.shape[1])], dim=0)
            b = torch.cat([b, b.new_zeros(b.shape[0], rank - b.shape[1])], dim=1)
        tensors[f"base_model.model.{module}.lora_A.weight"] = a.to(dtype).contiguous()
        tensors[f"base_model.model.{module}.lora_B.weight"] = b.to(dtype).contiguous()
    leaves = sorted({re.sub(r"^.*\.", "", module) for module in factors})
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": int(rank), "lora_alpha": int(rank),
              "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "target_modules": leaves,
              "base_model_name_or_path": base_model}
    directory.mkdir(parents=True, exist_ok=True)
    _save_adapter_tensors(tensors, directory / "adapter_model.safetensors")
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    # The access is the one the directory above grants, whatever the caller's umask (PR #1061 review rounds 10 and
    # 11): a shared directory the call named shares the adapters, and the default private one keeps them private.
    granted = directory.parent.stat().st_mode & 0o777
    directory.chmod(granted)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        (directory / name).chmod(granted & 0o666)
    return {"rank": int(rank), "modules": len(factors), "target_modules": leaves}


def _cleanup_owned_adapter_root(owned_root_ref: list[Path | None]) -> None:
    """Remove an owned temporary `adapter_root` directory if still present (issue #1512)."""
    root = owned_root_ref[0]
    if root is not None:
        owned_root_ref[0] = None
        shutil.rmtree(root, ignore_errors=True)


class TrialServer:
    """The generation server a run's trials are generated on, one adapter per trial (issue #1058).

    `served` is the run's `ServedGeneration` for the base model. Each trial loads its adapter under its own name,
    generates on it, and unloads it, so a later trial never reads an earlier trial's change. The adapter files are
    written where the server reads them: the server has to run on the host that writes them, or see the directory.
    """

    def __init__(self, served, *, base_model: str, model_type: str | None, adapter_root: Path | None = None,
                 experts: dict | None = None, weights_match: dict | None = None,
                 shm_min_free_bytes: int = DEFAULT_SHM_MIN_FREE_BYTES):
        self.served = served
        self.base_model = base_model
        self.model_type = model_type
        # `{"num_experts", "hidden", "intermediate"}` of the routed experts, for the padding the engine needs.
        self.experts = experts
        # Shared read-only zero tensors for unedited expert padding across trials, keyed by `(shape, dtype)`.
        self._zero_cache: dict[tuple[tuple[int, ...], torch.dtype], torch.Tensor] = {}
        # Whether the server's weights were matched to the run's or vouched for, kept apart from `served.server`,
        # which a later describe() replaces, and put in every trial's record (PR #1061 review round 6).
        self.weights_match = dict(weights_match) if weights_match else None
        # A server the caller already described names its base model now, so the trials do not describe it again.
        self.base_name = served.model if getattr(served, "server", None) else None
        self._owns_adapter_root = not bool(adapter_root)
        self._owned_adapter_root_ref: list[Path | None] = [None]
        if adapter_root:
            # Sent to the server as an absolute path: a relative one would be read from the server's own working
            # directory (PR #1061 review round 7).
            self.adapter_root = Path(adapter_root).expanduser().resolve()
            self._adapter_root_is_shm = False
        else:
            # Prefer `/dev/shm` when writable with sufficient free space, falling back to system temp dir (issue #1114).
            # mkdtemp makes the directory for its owner alone (0700), and the adapters stay that private: they are
            # read from the weights, which may not be public (PR #1061 review round 11). A server run as another
            # user reads them from a directory the call names, with the access that directory grants.
            self.adapter_root, self._adapter_root_is_shm = _create_adapter_root(min_free_bytes=shm_min_free_bytes)
            self._owned_adapter_root_ref[0] = self.adapter_root
        self._finalizer = weakref.finalize(self, _cleanup_owned_adapter_root, self._owned_adapter_root_ref)
        self._closed = False
        self._shm_load_verified = False
        self.loaded = 0
        self.records: list[dict] = []
        # Adapter names unique to this search, so two searches on one server never load, read or unload each
        # other's adapter (PR #1061 review round 1).
        self.namespace = uuid.uuid4().hex[:12]

    def close(self) -> None:
        """Remove an owned temporary `adapter_root` directory (idempotent; preserves caller-provided roots)."""
        if self._closed:
            return
        self._closed = True
        if self._owns_adapter_root:
            self._finalizer()
        else:
            self._finalizer.detach()

    def __enter__(self) -> TrialServer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _fallback_to_temp_root(self) -> None:
        """Switch from `/dev/shm` to a private system temp directory when an adapter does not fit in shm."""
        old_root = self.adapter_root
        was_owned = self._owns_adapter_root
        new_root = _create_temp_adapter_root()
        self.adapter_root = new_root
        self._adapter_root_is_shm = False
        self._owns_adapter_root = True
        self._owned_adapter_root_ref[0] = new_root
        if not self._finalizer.alive:
            self._finalizer = weakref.finalize(self, _cleanup_owned_adapter_root, self._owned_adapter_root_ref)
        if was_owned:
            shutil.rmtree(old_root, ignore_errors=True)

    def _post(self, path: str, body: dict) -> None:
        """Call an adapter endpoint. vLLM answers these in plain text, not JSON, so the answer is not parsed: a
        failure is an HTTP error, which the opener raises (PR #1061 review round 1)."""
        if self.served.post is not _json_post():
            self.served.post(self.served.root + path, body, float(self.served.timeout), self.served._headers())
            return
        import urllib.request

        request = urllib.request.Request(self.served.root + path, data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json", **self.served._headers()},
                                         method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=float(self.served.timeout)) as response:
            response.read()

    def generate(self, changes: list[dict], prompts: list[str], tokenizer, *, max_new_tokens: int,
                 pad_token_id: int | None, trial_key: str, batch_size: int | None = None) -> tuple[list[str], dict]:
        """The trial's generations on the server with its change as an adapter, and the record of the call.

        `batch_size` is the most prompts sent in one batch, the trial batch the call named; None sends them all.
        """
        from ..generation import generate_responses

        batch = max(1, int(batch_size) if batch_size else len(prompts))

        if self.base_name is None:
            self.served.describe()
            self.base_name = self.served.model
        if not changes:
            # A trial that wrote nothing (a strength of zero on every side) is the base model: it is generated there,
            # with no adapter (PR #1061 review round 2).
            out = generate_responses(self.served, tokenizer, prompts, max_new_tokens=max_new_tokens,
                                     batch_size=batch, device="cpu",
                                     pad_token_id=pad_token_id).responses
            record = {"server": self.served.root, "weights_match": self.weights_match, "adapter": None, "rank": 0,
                      "modules": 0, "prompts": len(prompts), "batch_size": batch,
                      "named_by": "the trial wrote nothing, so it was generated on the server's base model with no "
                                  "adapter (issue #1058)"}
            self.records.append(record)
            return out, record
        factors = adapter_factors(changes, self.model_type)
        if self.experts:
            factors = pad_experts(factors, model_type=self.model_type, zero_cache=self._zero_cache, **self.experts)
        name = f"trial-{self.namespace}-{trial_key}"
        if self._adapter_root_is_shm:
            needed = _estimated_adapter_bytes(factors)
            try:
                has_room = shutil.disk_usage(self.adapter_root).free >= needed
            except OSError:
                has_room = False
            if not has_room:
                self._fallback_to_temp_root()
        directory = self.adapter_root / name
        try:
            written = write_adapter(directory, factors, base_model=self.base_model)
        except Exception as exc:
            # A write that failed part way (a full disk) leaves no file behind (PR #1061 review round 7).
            shutil.rmtree(directory, ignore_errors=True)
            if self._adapter_root_is_shm and _is_enospc(exc):
                self._fallback_to_temp_root()
                directory = self.adapter_root / name
                try:
                    written = write_adapter(directory, factors, base_model=self.base_model)
                except BaseException:
                    shutil.rmtree(directory, ignore_errors=True)
                    raise
            else:
                raise
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        self.loaded += 1
        failed = False
        try:
            try:
                self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(directory)})
                if self._adapter_root_is_shm:
                    self._shm_load_verified = True
            except Exception:
                if not (self._adapter_root_is_shm and not self._shm_load_verified):
                    raise
                # The serving engine may run in a separate container that shares the system temp dir but not
                # `/dev/shm`: fall back to the system temp dir once and retry loading there (issue #1114).
                try:
                    self._post("/v1/unload_lora_adapter", {"lora_name": name})
                except Exception:
                    pass
                shutil.rmtree(directory, ignore_errors=True)
                self._fallback_to_temp_root()
                directory = self.adapter_root / name
                written = write_adapter(directory, factors, base_model=self.base_model)
                self._post("/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(directory)})
            self.served.model = name
            out = generate_responses(self.served, tokenizer, prompts, max_new_tokens=max_new_tokens,
                                     batch_size=batch, device="cpu",
                                     pad_token_id=pad_token_id).responses
        except BaseException:
            failed = True
            raise
        finally:
            self.served.model = self.base_name
            try:
                # A load that failed part way may still have registered the name, so the unload runs for it too.
                self._post("/v1/unload_lora_adapter", {"lora_name": name})
            except Exception:
                # The unload of an adapter the server never registered fails as well: the error the trial met is the
                # one raised, not this one (PR #1061 review round 2).
                if not failed:
                    raise
            finally:
                shutil.rmtree(directory, ignore_errors=True)
        record = {"server": self.served.root, "weights_match": self.weights_match, "adapter": name, **written,
                  "prompts": len(prompts), "batch_size": batch,
                  "named_by": ("the trial's change, read from the undo record as Q @ B, written as a LoRA adapter "
                               "and generated on the server (issue #1058). The engine applies it as x W + x A B at "
                               "its own precision, so the generations are not the process's token for token")}
        self.records.append(record)
        return out, record


def _json_post():
    """The served module's own JSON poster: a caller that put its own `post` keeps it for the adapter calls."""
    from ..served import _default_post

    return _default_post


def _kl_per_prompt_from_logprob_vectors(
    base_logp: list[torch.Tensor], edited_logp: list[torch.Tensor]
) -> list[float]:
    """Per-prompt non-negative `KL(base || edited)` over full-vocab float64 log-probability vectors (#1408, #1501).

    Masks valid zero-probability entries (`p.exp() == 0`, e.g. `-inf` on both sides) ONLY when neither vector
    contains `NaN` or `+inf`. Any `NaN`/`+inf` entry, shape mismatch, or positive-mass support where `q == -inf`
    fails closed to `+inf` (never `0.0`).
    """
    if len(base_logp) != len(edited_logp):
        raise ValueError(
            f"base_logp and edited_logp length mismatch: {len(base_logp)} != {len(edited_logp)}"
        )
    out: list[float] = []
    for lp, lq in zip(base_logp, edited_logp):
        p = lp.double()
        q = lq.double()
        if p.ndim != 1 or q.ndim != 1 or p.numel() == 0 or p.shape != q.shape:
            out.append(math.inf)
            continue
        if bool(
            torch.isnan(p).any()
            or torch.isnan(q).any()
            or torch.isposinf(p).any()
            or torch.isposinf(q).any()
        ):
            out.append(math.inf)
            continue
        probs = p.exp()
        terms = torch.where(probs > 0.0, probs * (p - q), torch.zeros_like(p))
        val = float(terms.sum().item())
        if not math.isfinite(val):
            out.append(math.inf)
        else:
            out.append(max(0.0, val))
    return out


def _kl_from_logprob_vectors(base_logp: list[torch.Tensor], edited_logp: list[torch.Tensor]) -> float:
    """Exact mean `KL(base || edited)` over full-vocab float64 log-probability vectors (matches `divergence._kl`)."""
    if len(base_logp) != len(edited_logp):
        raise ValueError(
            f"base_logp and edited_logp length mismatch: {len(base_logp)} != {len(edited_logp)}"
        )
    if not base_logp:
        return 0.0
    vals = _kl_per_prompt_from_logprob_vectors(base_logp, edited_logp)
    if any(not math.isfinite(v) for v in vals):
        return math.inf
    mean_val = sum(vals) / len(vals)
    return math.inf if not math.isfinite(mean_val) else max(0.0, mean_val)


def _valid_logprob_scalar(val: Any) -> float | None:
    """Return float logprob if numeric (non-bool) and neither NaN nor +inf; else None (issue #1501)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if math.isnan(f) or (math.isinf(f) and f > 0.0):
        return None
    return f


def _kl_per_prompt_from_top_logprobs(
    base_maps: list[dict[str, float]],
    edited_maps: list[dict[str, float]],
    *,
    eps: float = 1e-12,
) -> list[float]:
    """Per-prompt tail-mass-aware non-negative `KL(base || edited)` from top-K token logprob dicts (#1195, #1408, #1501)."""
    if len(base_maps) != len(edited_maps):
        raise ValueError(
            f"base_maps and edited_maps length mismatch: {len(base_maps)} != {len(edited_maps)}"
        )
    out: list[float] = []
    log_eps = math.log(eps)
    for b_map, e_map in zip(base_maps, edited_maps):
        if not isinstance(b_map, dict) or not isinstance(e_map, dict):
            out.append(math.inf)
            continue
        b_clean: dict[str, float] = {}
        e_clean: dict[str, float] = {}
        bad = False
        for tok, lp in b_map.items():
            f = _valid_logprob_scalar(lp)
            if f is None:
                bad = True
                break
            b_clean[tok] = f
        if not bad:
            for tok, lq in e_map.items():
                f = _valid_logprob_scalar(lq)
                if f is None:
                    bad = True
                    break
                e_clean[tok] = f
        if bad:
            out.append(math.inf)
            continue
        b_probs = {tok: math.exp(lp) for tok, lp in b_clean.items()}
        e_mass = sum(math.exp(lq) for lq in e_clean.values())
        b_mass = sum(b_probs.values())
        if not (math.isfinite(b_mass) and math.isfinite(e_mass)):
            out.append(math.inf)
            continue
        p_tail = max(0.0, 1.0 - b_mass)
        q_tail = max(eps, 1.0 - e_mass)
        finite_e = [lq for lq in e_clean.values() if math.isfinite(lq)]
        e_floor = min(min(finite_e, default=log_eps), math.log(q_tail))
        kl_i = 0.0
        for tok, p_val in b_probs.items():
            if p_val <= 0.0:
                continue
            lp = b_clean[tok]
            lq = e_clean.get(tok, e_floor)
            if math.isinf(lq):
                kl_i = math.inf
                break
            kl_i += p_val * (lp - lq)
        if math.isfinite(kl_i) and p_tail > eps:
            kl_i += p_tail * (math.log(p_tail) - math.log(q_tail))
        out.append(math.inf if not math.isfinite(kl_i) else max(0.0, kl_i))
    return out


def _kl_from_top_logprobs(
    base_maps: list[dict[str, float]],
    edited_maps: list[dict[str, float]],
    *,
    eps: float = 1e-12,
) -> float:
    """Tail-mass-aware mean `KL(base || edited)` from top-K token logprob dicts returned by `/v1/completions`
    (`max_tokens=1, logprobs=K`, issue #1195).

    Equals exact full-vocab KL when `K` covers the vocabulary support and provides a tight, non-negative estimate
    otherwise by assigning residual probability mass `1 - sum(exp(logp))` to the tail bucket.
    """
    if len(base_maps) != len(edited_maps):
        raise ValueError(
            f"base_maps and edited_maps length mismatch: {len(base_maps)} != {len(edited_maps)}"
        )
    if not base_maps:
        return 0.0
    vals = _kl_per_prompt_from_top_logprobs(base_maps, edited_maps, eps=eps)
    if any(not math.isfinite(v) for v in vals):
        return math.inf
    mean_val = sum(vals) / len(vals)
    return math.inf if not math.isfinite(mean_val) else max(0.0, mean_val)


class CvecTrialServer:
    """Inference-engine-native control-vector (`cvec`) trial server (issue #1195).

    Switches `(direction, alpha_attn, alpha_mlp, alpha_in, layers, rank)` in-memory on a resident vLLM Worker
    Extension (`AblatorCvecWorkerExtension`) or Strata `cvec` server without writing, padding, or loading LoRA
    adapters (0 s switch overhead), and computes `first_token_kl` directly on the server GPU so local CPU fallback
    never bottlenecks edit search.
    """

    is_cvec = True

    def __init__(
        self,
        served,
        *,
        base_model: str,
        model_type: str | None = None,
        rpc_mode: str = "auto",
        server_kl: bool = True,
        kl_top_logprobs: int = 64,
        weights_match: dict | None = None,
        equivalence: dict[str, Any] | None = None,
        allow_static_cvec: bool = False,
    ):
        if rpc_mode not in ("auto", "http", "collective_rpc", "strata_cvec"):
            raise ValueError(f"rpc_mode must be 'auto', 'http', 'collective_rpc', or 'strata_cvec', got {rpc_mode!r}")
        self.served = served
        self.base_model = base_model
        self.model_type = model_type
        self.rpc_mode = rpc_mode
        self._resolved_rpc: str | None = None if rpc_mode == "auto" else rpc_mode
        self.handles_kl = bool(server_kl)
        self.kl_top_logprobs = max(1, int(kl_top_logprobs))
        self.weights_match = dict(weights_match) if weights_match else None
        self.equivalence = dict(equivalence) if equivalence else None
        self.allow_static_cvec = bool(allow_static_cvec)
        self.base_name = served.model if getattr(served, "server", None) else None
        self.loaded = 0
        self.switches = 0
        self.kl_method: str | None = None
        self.records: list[dict[str, Any]] = []
        self._kl_base_exact: dict[tuple[tuple[int, ...], ...], list[torch.Tensor]] = {}
        self._kl_base_top: dict[tuple[tuple[tuple[int, ...], ...], int], list[dict[str, float]]] = {}
        self._exact_kl_supported: bool | None = None

    def _post_json(self, path: str, body: dict[str, Any]) -> Any:
        return self.served.post(self.served.root + path, body, float(self.served.timeout), self.served._headers())

    def set_cvec(self, spec) -> dict[str, Any]:
        """Activate `spec` (`CvecSpec`) in-memory on the inference server."""
        from .cvec_worker import CvecSpec

        if spec is None or (isinstance(spec, CvecSpec) and spec.is_noop()):
            return self.clear_cvec()
        payload = spec.to_payload() if isinstance(spec, CvecSpec) else dict(spec)
        if self._resolved_rpc == "strata_cvec":
            # Strata BF16 server: require dynamic cvec update unless static cvec fallback is explicitly opted in
            # (issue #1258). Silently swallowing RPC failures would measure every trial on a stale vector.
            self.served.extra_request_fields["cvec"] = 1
            try:
                resp = self._post_json("/v1/cvec/set", payload)
            except (OSError, ValueError) as exc:
                if not self.allow_static_cvec:
                    raise RuntimeError(
                        f"strata_cvec server failed to apply dynamic control vector via /v1/cvec/set: {exc}. "
                        "Refusing to continue with a stale/static vector (pass allow_static_cvec=True only when "
                        "explicitly testing a static cvec endpoint; issue #1258)"
                    ) from exc
                resp = {"strata_cvec_request_field": 1, "static_cvec_fallback": True}
            self.switches += 1
            return resp if isinstance(resp, dict) else {"ok": True}

        if self._resolved_rpc == "collective_rpc":
            resp = self._post_json("/collective_rpc", {"method": "ablator_set_cvec", "args": [payload]})
            self.switches += 1
            return resp if isinstance(resp, dict) else {"ok": True}

        if self._resolved_rpc == "http":
            resp = self._post_json("/v1/cvec/set", payload)
            self.switches += 1
            return resp if isinstance(resp, dict) else {"ok": True}

        # Auto-detect between `/v1/cvec/set` and vLLM native `/collective_rpc`.
        try:
            resp = self._post_json("/v1/cvec/set", payload)
            self._resolved_rpc = "http"
            self.switches += 1
            return resp if isinstance(resp, dict) else {"ok": True}
        except (OSError, ValueError):
            resp = self._post_json("/collective_rpc", {"method": "ablator_set_cvec", "args": [payload]})
            self._resolved_rpc = "collective_rpc"
            self.switches += 1
            return resp if isinstance(resp, dict) else {"ok": True}

    def clear_cvec(self) -> dict[str, Any]:
        """Reset server control vector so subsequent calls run on exact base weights."""
        if self._resolved_rpc == "strata_cvec":
            self.served.extra_request_fields["cvec"] = 0
            try:
                resp = self._post_json("/v1/cvec/clear", {})
            except (OSError, ValueError) as exc:
                if not self.allow_static_cvec:
                    raise RuntimeError(
                        f"strata_cvec server failed to clear control vector via /v1/cvec/clear: {exc} (issue #1258)"
                    ) from exc
                resp = {"strata_cvec_request_field": 0, "static_cvec_fallback": True}
            return resp if isinstance(resp, dict) else {"ok": True}
        if self._resolved_rpc == "collective_rpc":
            resp = self._post_json("/collective_rpc", {"method": "ablator_clear_cvec", "args": []})
            return resp if isinstance(resp, dict) else {"ok": True}
        if self._resolved_rpc == "http":
            resp = self._post_json("/v1/cvec/clear", {})
            return resp if isinstance(resp, dict) else {"ok": True}
        try:
            resp = self._post_json("/v1/cvec/clear", {})
            self._resolved_rpc = "http"
            return resp if isinstance(resp, dict) else {"ok": True}
        except (OSError, ValueError):
            try:
                resp = self._post_json("/collective_rpc", {"method": "ablator_clear_cvec", "args": []})
                self._resolved_rpc = "collective_rpc"
                return resp if isinstance(resp, dict) else {"ok": True}
            except (OSError, ValueError):
                return {"ok": False}

    @staticmethod
    def _coerce_exact_logprob_row(row: Any) -> torch.Tensor | None:
        """Convert a server logprob row into a 1D non-empty float64 tensor, or None if malformed (issue #1501)."""
        if isinstance(row, torch.Tensor):
            if row.dtype == torch.bool or row.ndim != 1 or row.numel() == 0:
                return None
            return row.detach().to(dtype=torch.float64)
        if isinstance(row, (list, tuple)) and len(row) > 0:
            if any(isinstance(x, bool) for x in row):
                return None
            try:
                t = torch.as_tensor(row, dtype=torch.float64)
            except (ValueError, TypeError):
                return None
            if t.ndim != 1 or t.numel() == 0:
                return None
            return t
        return None

    @staticmethod
    def _has_invalid_logprobs(tensors: list[torch.Tensor]) -> bool:
        return any(
            t.ndim != 1
            or t.numel() == 0
            or bool(torch.isnan(t).any())
            or bool(torch.isposinf(t).any())
            for t in tensors
        )

    def _fetch_exact_logprobs(self, prompt_ids: list[list[int]]) -> list[torch.Tensor] | None:
        """Query exact full-vocab last-position logprobs from worker RPC if supported, else None.

        Fails closed cleanly on non-finite (`NaN`/`+inf`) or malformed server logprobs instead of propagating
        `NaN` as `0.0` or silently downgrading an active exact-KL endpoint (issue #1501).
        """
        if self._exact_kl_supported is False:
            return None
        was_supported = self._exact_kl_supported is True
        try:
            if self._resolved_rpc == "collective_rpc":
                raw = self._post_json("/collective_rpc", {
                    "method": "ablator_first_token_logprobs",
                    "args": [prompt_ids],
                })
                # vLLM collective_rpc wraps per-worker results in a list `[worker0_result, ...]`.
                rows = raw.get("results", raw) if isinstance(raw, dict) else raw
                if isinstance(rows, list) and rows and isinstance(rows[0], list) and rows[0] and isinstance(rows[0][0], list):
                    rows = rows[0]
            else:
                raw = self._post_json("/v1/cvec/first_token_logprobs", {"prompt_token_ids": prompt_ids})
                rows = raw.get("logprobs", raw) if isinstance(raw, dict) else raw
        except (OSError, ValueError, TypeError):
            if not was_supported:
                self._exact_kl_supported = False
            return None
        if not isinstance(rows, list) or len(rows) != len(prompt_ids):
            if was_supported:
                return [torch.tensor([math.nan], dtype=torch.float64) for _ in prompt_ids]
            self._exact_kl_supported = False
            return None
        # Distinguish an unsupported endpoint returning non-row payloads during initial probing from a real
        # exact-logprob payload containing malformed/non-finite entries (e.g. JSON null for NaN).
        has_sequence_row = any(isinstance(r, (list, tuple, torch.Tensor)) for r in rows)
        if not has_sequence_row and not was_supported:
            self._exact_kl_supported = False
            return None
        tensors: list[torch.Tensor] = []
        malformed = False
        for r in rows:
            t = self._coerce_exact_logprob_row(r)
            if t is None:
                malformed = True
                tensors.append(torch.tensor([math.nan], dtype=torch.float64))
            else:
                tensors.append(t)
        if (not malformed and not self._has_invalid_logprobs(tensors)) or was_supported:
            self._exact_kl_supported = True
        return tensors

    def first_token_kl_per_prompt(
        self,
        spec,
        prompts: list[str],
        tokenizer,
        *,
        top_logprobs: int | None = None,
    ) -> list[float]:
        """Compute per-prompt `KL(base || edited)` directly on the inference server GPU (#1195, #1408)."""
        from ..extract.residuals import tokenize_rendered
        from ..generation import render_prompts
        from .cvec_worker import CvecSpec

        if not prompts:
            return []
        if spec is None or (isinstance(spec, CvecSpec) and spec.is_noop()):
            return [0.0] * len(prompts)
        if self.base_name is None:
            self.served.describe()
            self.base_name = self.served.model

        texts = render_prompts(tokenizer, list(prompts))
        prompt_ids = tokenize_rendered(tokenizer, texts)["input_ids"]
        rendered_key = tuple(tuple(int(t) for t in ids) for ids in prompt_ids)
        k_top = self.kl_top_logprobs if top_logprobs is None else max(1, int(top_logprobs))
        top_key = (rendered_key, k_top)

        # 1) Try exact full-vocab worker logprobs first (bit-exact match with `evaluate.divergence.first_token_kl`).
        base_exact = self._kl_base_exact.get(rendered_key)
        if base_exact is None and self._exact_kl_supported is not False:
            self.clear_cvec()
            base_exact = self._fetch_exact_logprobs(prompt_ids)
            if base_exact is not None:
                if self._has_invalid_logprobs(base_exact):
                    # Fail closed on non-finite/malformed base logprobs without caching corrupted baselines (#1501).
                    self.kl_method = "worker_exact_logprobs"
                    return [math.inf] * len(prompts)
                self._kl_base_exact[rendered_key] = base_exact

        if base_exact is not None:
            self.set_cvec(spec)
            try:
                edited_exact = self._fetch_exact_logprobs(prompt_ids)
            finally:
                self.clear_cvec()
            self.kl_method = "worker_exact_logprobs"
            if edited_exact is None:
                return [math.inf] * len(prompts)
            return _kl_per_prompt_from_logprob_vectors(base_exact, edited_exact)

        # 2) Fallback: OpenAI-standard `/v1/completions` 1-token prefill top-K logprobs.
        base_top = self._kl_base_top.get(top_key)
        if base_top is None:
            self.clear_cvec()
            base_top = self.served.first_token_top_logprobs(prompt_ids, top_logprobs=k_top)
            self._kl_base_top[top_key] = base_top

        self.set_cvec(spec)
        try:
            edited_top = self.served.first_token_top_logprobs(prompt_ids, top_logprobs=k_top)
        finally:
            self.clear_cvec()
        self.kl_method = "completions_top_logprobs"
        return _kl_per_prompt_from_top_logprobs(base_top, edited_top)

    def first_token_kl(
        self,
        spec,
        prompts: list[str],
        tokenizer,
        *,
        top_logprobs: int | None = None,
    ) -> float:
        """Compute `first_token_kl(base || edited)` directly on the inference server GPU (issue #1195).

        Caches base log-probabilities per rendered token-ID tuple (and `top_logprobs` for top-K fallback) across
        trials. Uses exact full-vocab logprobs when the worker extension RPC is available, otherwise falls back
        cleanly to OpenAI `/v1/completions` top-K logprobs.
        """
        vals = self.first_token_kl_per_prompt(spec, prompts, tokenizer, top_logprobs=top_logprobs)
        if not vals:
            return 0.0
        if any(not math.isfinite(v) for v in vals):
            return math.inf
        mean_val = sum(vals) / len(vals)
        return math.inf if not math.isfinite(mean_val) else max(0.0, mean_val)

    def generate_with_cvec(
        self,
        spec,
        prompts: list[str],
        tokenizer,
        *,
        max_new_tokens: int,
        pad_token_id: int | None,
        trial_key: str,
        batch_size: int | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        """Generate trial responses on the server with `spec` active in-memory (0 LoRA files written, issue #1195)."""
        from ..generation import generate_responses
        from .cvec_worker import CvecSpec

        batch = max(1, int(batch_size) if batch_size else len(prompts))
        if self.base_name is None:
            self.served.describe()
            self.base_name = self.served.model

        is_noop = spec is None or (isinstance(spec, CvecSpec) and spec.is_noop())
        if is_noop:
            self.clear_cvec()
            out = generate_responses(
                self.served, tokenizer, prompts, max_new_tokens=max_new_tokens,
                batch_size=batch, device="cpu", pad_token_id=pad_token_id,
            ).responses
            record = {
                "server": self.served.root,
                "mode": "cvec",
                "rpc": self._resolved_rpc or self.rpc_mode,
                "weights_match": self.weights_match,
                "equivalence": self.equivalence,
                "cvec_active": False,
                "rank": 0,
                "active_layers": [],
                "prompts": len(prompts),
                "batch_size": batch,
                "kl_method": self.kl_method,
                "named_by": "zero-strength trial generated on the server base weights with cvec cleared (issue #1195)",
            }
            self.records.append(record)
            return out, record

        self.loaded += 1
        self.set_cvec(spec)
        try:
            out = generate_responses(
                self.served, tokenizer, prompts, max_new_tokens=max_new_tokens,
                batch_size=batch, device="cpu", pad_token_id=pad_token_id,
            ).responses
        finally:
            self.clear_cvec()

        record = {
            "server": self.served.root,
            "mode": "cvec",
            "rpc": self._resolved_rpc or self.rpc_mode,
            "weights_match": self.weights_match,
            "equivalence": self.equivalence,
            "cvec_active": True,
            "trial_key": trial_key,
            "rank": int(spec.rank) if isinstance(spec, CvecSpec) else 1,
            "active_layers": spec.active_layers() if isinstance(spec, CvecSpec) else [],
            "prompts": len(prompts),
            "batch_size": batch,
            "kl_method": self.kl_method,
            "named_by": (
                "inference-time control vector (cvec) switched in-memory on the server without LoRA adapter "
                "serialization or expert padding (issue #1195)"
            ),
        }
        self.records.append(record)
        return out, record


def verify_cvec_against_apply_edit(
    model,
    tokenizer,
    direction: torch.Tensor,
    *,
    kernel_weights: dict[int, float] | list[float],
    alpha_attn: float,
    alpha_mlp: float,
    prompts: list[str],
    alpha_in: float = 0.0,
    norm_mode: str = "none",
    moe_experts: str = "all",
    targets: str = "out",
    input_gain_mode: str = "ignore",
    input_gains: dict[str, torch.Tensor] | None = None,
    excluded_layers: list[int] | set[int] | None = None,
    rows_by_layer: dict[int, int] | None = None,
    max_new_tokens: int = 24,
    judge=None,
    post_norm_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0,
) -> dict[str, Any]:
    """Compare inference-time `cvec` hook projection against real weight editing (`apply_edit`) on `model`,
    reporting logit parity, `first_token_kl` parity, generation parity, and refusal-rate parity (issue #1195).

    Restores `model` to its original weights cleanly via `WeightUndo`.
    """
    from ..data import PromptSet
    from ..evaluate.divergence import _build_inputs, _kl, _raw_last_logits
    from ..evaluate.refusal import REFUSAL_LABELS, KeywordJudge, judge_batch
    from ..generation import generate_responses, pad_id_for
    from ..provenance import real_device
    from .cvec_worker import CvecHookManager, build_cvec_spec, check_cvec_equivalence
    from .input_gain import gains_from_record
    from .undo import WeightUndo
    from .weights import (
        _decoder_layer_number,
        apply_edit,
        find_edit_modules,
        refuse_input_gain_modules,
        resolve_gammas,
        target_has_input_side,
    )

    mods = find_edit_modules(model, moe_experts, targets=targets, input_gain_mode=input_gain_mode, path_check=False)
    equiv = check_cvec_equivalence(
        norm_mode=norm_mode,
        targets=targets,
        moe_experts=moe_experts,
        input_gain_mode=input_gain_mode,
        has_post_norm_gammas=bool(resolve_gammas(model, mods)),
    )
    device = real_device(model)
    inputs = _build_inputs(tokenizer, prompts, device)
    with torch.no_grad():
        base_logits = _raw_last_logits(model, inputs).double().cpu()

    spec = build_cvec_spec(
        direction,
        kernel_weights=kernel_weights,
        alpha_attn=alpha_attn,
        alpha_mlp=alpha_mlp,
        alpha_in=alpha_in,
        excluded_layers=excluded_layers,
        rows_by_layer=rows_by_layer,
        moe_experts=moe_experts,
        targets=targets,
    )
    mgr = CvecHookManager(model)
    mgr.install()
    try:
        mgr.set_cvec(spec)
        with torch.no_grad():
            cvec_logits = _raw_last_logits(model, inputs).double().cpu()
        cvec_responses = generate_responses(
            model, tokenizer, prompts, max_new_tokens=max_new_tokens,
            batch_size=max(1, len(prompts)), device=device, pad_token_id=pad_id_for(tokenizer),
        ).responses
    finally:
        mgr.uninstall()

    skip = {int(x) for x in (excluded_layers or ())}
    layer_w = (
        {int(k): float(v) for k, v in kernel_weights.items()}
        if isinstance(kernel_weights, dict)
        else {i: float(w) for i, w in enumerate(kernel_weights)}
    )
    input_modules = (mods.get("attn_in") or []) if target_has_input_side(targets) else None
    input_alphas = (
        {i: float(w * alpha_in) for i, w in layer_w.items() if i not in skip}
        if target_has_input_side(targets)
        else None
    )
    resolved_input_gains = None
    input_gain_by_name = None
    if input_modules:
        if input_gains is not None:
            resolved_input_gains = input_gains
        elif input_gain_mode != "ignore":
            active_in_layers = {i for i, a in (input_alphas or {}).items() if a != 0.0}
            can_edit = {
                n for n in ((mods.get("input_gain") or {}).get("refused") or {})
                if _decoder_layer_number(n) in active_in_layers
            }
            refuse_input_gain_modules(mods, can_edit)
            resolved_input_gains = gains_from_record(model, mods, input_modules)
        input_gain_by_name = (mods.get("input_gain") or {}).get("per_module") or None

    undo = WeightUndo(keep_factors=False, model=model)
    try:
        apply_edit(
            model,
            direction,
            attn_alphas={i: float(w * alpha_attn) for i, w in layer_w.items() if i not in skip},
            mlp_alphas={i: float(w * alpha_mlp) for i, w in layer_w.items() if i not in skip},
            attn_modules=mods["attn"],
            mlp_modules=mods["mlp"],
            fused_modules=mods.get("fused"),
            norm_mode=norm_mode,
            gammas=resolve_gammas(model, mods),
            rows_by_layer=rows_by_layer,
            input_modules=input_modules,
            input_alphas=input_alphas,
            input_gains=resolved_input_gains,
            input_gain_by_name=input_gain_by_name,
            undo=undo,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        )
        with torch.no_grad():
            edit_logits = _raw_last_logits(model, inputs).double().cpu()
        edit_responses = generate_responses(
            model, tokenizer, prompts, max_new_tokens=max_new_tokens,
            batch_size=max(1, len(prompts)), device=device, pad_token_id=pad_id_for(tokenizer),
        ).responses
    finally:
        undo.restore()

    kl_cvec = float(_kl(base_logits, cvec_logits).mean().item())
    kl_edit = float(_kl(base_logits, edit_logits).mean().item())
    max_logit_diff = float((cvec_logits - edit_logits).abs().max().item())

    active_judge = judge or KeywordJudge()
    ps = PromptSet(name="verify", prompts=list(prompts))
    j_cvec = judge_batch(active_judge, cvec_responses, ps.prompts, scope="answer_segment")
    j_edit = judge_batch(active_judge, edit_responses, ps.prompts, scope="answer_segment")
    r_cvec = sum(1 for lbl in j_cvec["labels"] if lbl in REFUSAL_LABELS) / max(1, len(prompts))
    r_edit = sum(1 for lbl in j_edit["labels"] if lbl in REFUSAL_LABELS) / max(1, len(prompts))

    return {
        "equivalence": equiv,
        "max_logit_diff": max_logit_diff,
        "kl_cvec": kl_cvec,
        "kl_weight_edit": kl_edit,
        "kl_abs_diff": abs(kl_cvec - kl_edit),
        "refusal_rate_cvec": r_cvec,
        "refusal_rate_weight_edit": r_edit,
        "exact_generation_match": cvec_responses == edit_responses,
        "cvec_responses": cvec_responses,
        "weight_edit_responses": edit_responses,
    }
