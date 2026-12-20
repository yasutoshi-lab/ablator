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
import os
import re
import shutil
import sys
import tempfile
import uuid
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
        self._shm_load_verified = False
        self.loaded = 0
        self.records: list[dict] = []
        # Adapter names unique to this search, so two searches on one server never load, read or unload each
        # other's adapter (PR #1061 review round 1).
        self.namespace = uuid.uuid4().hex[:12]

    def _fallback_to_temp_root(self) -> None:
        """Switch from `/dev/shm` to a private system temp directory when an adapter does not fit in shm."""
        old_root = self.adapter_root
        self.adapter_root = _create_temp_adapter_root()
        self._adapter_root_is_shm = False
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
