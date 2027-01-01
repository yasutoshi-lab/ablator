"""The base model's readings, taken before the edited side is loaded (issue #614).

edit and eval compare an edited model against the base. Every reading the base side gives them is one the edit cannot
change: the greedy continuations the base writes, the logits it puts on the last prompt position, the NLL it puts on
its own continuations. Holding the base in memory next to the edited model therefore costs a second copy of the
weights for numbers that are fixed before the first trial runs: on a 35B model in bf16 that is about 72 GB more than
the run needs.

The run can instead read the base first. `RecordingBase` wraps the loaded base and keeps every reading it gives,
keyed on the exact inputs that produced it. Once the base is released, `BaseReplay` stands in for it and answers the
same calls from what was kept. A call the base was never asked is not answered: it raises `BaseNotRead` rather than
being read on whatever model is in memory, since the model in memory by then is the edited one, and a base reading
taken on the edited weights would compare the edit against itself.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import torch

MODES = ("resident", "precomputed")
MODE_READS = {
    "resident": "the base and the edited model were held in memory together, and the base was read when a reading "
                "was asked",
    "precomputed": "the base was read before the edited side was loaded and was released after; the comparisons "
                   "read the base's readings as they were kept, on the inputs they were taken on (issue #614)",
}


class BaseNotRead(RuntimeError):
    """A comparison asked the base for a reading the run did not take before the base was released."""


def _tensor_key(t: torch.Tensor) -> tuple:
    data = t.detach().to("cpu").contiguous()
    return (tuple(data.shape), str(data.dtype), hashlib.sha256(data.numpy().tobytes()).hexdigest())


def inputs_key(inputs: dict[str, Any]) -> tuple:
    """The identity of a batch the model was handed: every tensor's shape, dtype and contents, by name."""
    parts = []
    for name in sorted(inputs):
        value = inputs[name]
        if isinstance(value, torch.Tensor):
            parts.append((name, _tensor_key(value)))
        elif value is not None:
            parts.append((name, repr(value)))
    return tuple(parts)


def _active_mode_context_key() -> tuple[str | None, str | None] | None:
    """Canonical discriminator for active chat-template kwargs / reasoning effort (issue #1451).

    Returns ``None`` when no mode context is active so legacy single-mode keys remain unchanged,
    and isolates multi-mode base readings even when two modes share tokenized inputs on stub templates.
    """
    from .chat_template import active_chat_template_kwargs
    from .reasoning_effort import active_reasoning_effort

    ct = active_chat_template_kwargs()
    eff = active_reasoning_effort()
    if ct is None and eff is None:
        return None
    ct_key = json.dumps(ct, sort_keys=True, separators=(",", ":")) if ct is not None else None
    eff_key = json.dumps(eff, sort_keys=True, separators=(",", ":")) if eff is not None else None
    return (ct_key, eff_key)


def _generate_key(kwargs: dict[str, Any]) -> tuple:
    tensors = {k: v for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
    settings = tuple(sorted((k, repr(v)) for k, v in kwargs.items() if not isinstance(v, torch.Tensor)))
    mode_key = _active_mode_context_key()
    if mode_key is None:
        return ("generate", inputs_key(tensors), settings)
    return ("generate", inputs_key(tensors), settings, mode_key)


def _logits_key(inputs: dict[str, Any]) -> tuple:
    mode_key = _active_mode_context_key()
    if mode_key is None:
        return ("last_position_logits", inputs_key(inputs))
    return ("last_position_logits", inputs_key(inputs), mode_key)


@dataclass
class BaseReadings:
    """What the base gave, keyed on the inputs it was given, with a count of how each was used."""

    generations: dict[tuple, torch.Tensor] = field(default_factory=dict)
    last_logits: dict[tuple, torch.Tensor] = field(default_factory=dict)
    values: dict[tuple, Any] = field(default_factory=dict)
    by_mode: dict[str, dict[str, Any]] = field(default_factory=dict)
    served: dict[str, int] = field(default_factory=lambda: {"generations": 0, "last_logits": 0, "values": 0})
    device: str | None = None
    released: bool = False
    reused_in_place: bool = False

    def record(self) -> dict[str, Any]:
        read_as = (
            "the base was read before the edited side was built in place on the same loaded model (not released "
            "and reloaded); the comparisons read the base's readings as they were kept, on the inputs they were "
            "taken on (issue #614, issue #1065)"
            if self.reused_in_place else MODE_READS["precomputed"]
        )
        return {"mode": "precomputed", "read_as": read_as, "read_on_device": self.device,
                "kept": {"generations": len(self.generations), "last_logits": len(self.last_logits),
                         "values": len(self.values)},
                "served": dict(self.served), "base_released_before_the_edited_side": self.released,
                **({"base_reused_in_place": True} if self.reused_in_place else {}),
                **({"by_mode": dict(self.by_mode)} if self.by_mode else {})}


def resident_record() -> dict[str, Any]:
    return {"mode": "resident", "read_as": MODE_READS["resident"]}


class RecordingBase:
    """The loaded base, read as it is and kept: each generation and last-position logits row it gives is stored.

    Attributes the run reads off a model (`config`, `generation_config`, `parameters`, ...) are the base's own.
    """

    def __init__(self, model, readings: BaseReadings):
        self._model = model
        self._readings = readings
        if readings.device is None:
            from .provenance import real_device

            readings.device = str(real_device(model))

    @property
    def wrapped(self):
        return self._model

    @property
    def readings(self) -> BaseReadings:
        return self._readings

    def record_generation(self, kwargs: dict[str, Any], out: torch.Tensor) -> torch.Tensor:
        """Keep a generation tensor under the exact `generate(**kwargs)` key that `BaseReplay.generate` reads
        (issue #1495)."""
        self._readings.generations[_generate_key(kwargs)] = out.detach().to("cpu")
        return out

    def generate(self, **kwargs):
        return self.record_generation(kwargs, self._model.generate(**kwargs))

    def last_position_logits(self, inputs: dict[str, Any], forward) -> torch.Tensor:
        logits = forward(self._model)
        self._readings.last_logits[_logits_key(inputs)] = logits.detach().to("cpu")
        return logits

    def keep_value(self, key: tuple, value: Any) -> Any:
        self._readings.values[key] = value
        return value

    def __call__(self, *args, **kwargs):
        return self._model(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._model, name)


class BaseReplay:
    """Stands in for the released base: answers the readings that were kept, and nothing else."""

    def __init__(self, readings: BaseReadings, *, config=None, generation_config=None, name_or_path=None):
        self._readings = readings
        self.config = config
        self.generation_config = generation_config
        self.name_or_path = name_or_path
        self._device = torch.device(readings.device or "cpu")

    @property
    def readings(self) -> BaseReadings:
        return self._readings

    def parameters(self):
        # The device the base was read on, so a caller that places inputs by the model's device places them where
        # the readings were taken (`real_device` reads the first parameter).
        return iter([torch.empty(0, device=self._device)])

    def named_parameters(self, *args, **kwargs):
        return iter([])

    def generate(self, **kwargs):
        key = _generate_key(kwargs)
        out = self._readings.generations.get(key)
        if out is None:
            raise BaseNotRead("the comparison asked the base for a generation it was not asked before it was "
                              "released (issue #614). The base readings are taken on the inputs the comparison "
                              "reads; a different batch, budget or prompt set is a reading the run did not take")
        self._readings.served["generations"] += 1
        device = next((v.device for v in kwargs.values() if isinstance(v, torch.Tensor)), torch.device("cpu"))
        return out.to(device)

    def last_position_logits(self, inputs: dict[str, Any], forward) -> torch.Tensor:
        out = self._readings.last_logits.get(_logits_key(inputs))
        if out is None:
            raise BaseNotRead("the comparison asked the base for last-position logits on a batch it was not read on "
                              "before it was released (issue #614)")
        self._readings.served["last_logits"] += 1
        return out

    def value(self, key: tuple) -> Any:
        if key not in self._readings.values:
            raise BaseNotRead(f"the comparison asked the base for {key[0]!r}, which the run did not read before the "
                              "base was released (issue #614)")
        self._readings.served["values"] += 1
        return self._readings.values[key]

    def __call__(self, *args, **kwargs):
        raise BaseNotRead("the base was released before the edited side was loaded (issue #614); a forward on it is "
                          "answered only through the readings kept for it, and this call is not one of them")


def is_replay(model) -> bool:
    return isinstance(model, BaseReplay)


def is_recording(model) -> bool:
    return isinstance(model, RecordingBase)


def prompts_key(kind: str, prompts, *extra) -> tuple:
    """The key a value the base gave on a prompt set is kept under: the kind, the prompts, and what else read it."""
    digest = hashlib.sha256("\x1f".join(prompts).encode("utf-8")).hexdigest()
    return (kind, digest, len(prompts)) + tuple(repr(e) for e in extra)


def release(model) -> None:
    """Drop the base's weights from memory so the edited side can be loaded in their place."""
    import gc

    if isinstance(model, RecordingBase):
        model = model.wrapped
    # Explicitly release accelerate offload hooks (weights_map) and pinned weight buffers before moving to meta
    # so host RAM drops immediately on large offloaded models (issue #1082).
    if hasattr(model, "modules"):
        for mod in model.modules():
            hook = getattr(mod, "_hf_hook", None)
            if hook is not None:
                wmap = getattr(hook, "weights_map", None)
                if hasattr(wmap, "clear"):
                    try:
                        wmap.clear()
                    except Exception:  # noqa: BLE001
                        pass
                if hasattr(hook, "weights_map"):
                    try:
                        hook.weights_map = None
                    except Exception:  # noqa: BLE001
                        pass
            if hasattr(mod, "_ablator_pinned"):
                try:
                    delattr(mod, "_ablator_pinned")
                except Exception:  # noqa: BLE001
                    pass
    if hasattr(model, "_ablator_offload_pin"):
        try:
            delattr(model, "_ablator_offload_pin")
        except Exception:  # noqa: BLE001
            pass
    # The caller may still hold a name for the model, so the weights are moved off the devices here rather than left
    # for the last reference to drop. A model that cannot be moved (a module dispatched with hooks that refuse it) is
    # released when its last reference goes.
    to = getattr(model, "to", None)
    if callable(to):
        try:
            to("meta")
        except (RuntimeError, ValueError, NotImplementedError) as exc:
            print(f"the base could not be moved off its devices ({exc}); it is released with its last reference "
                  "(issue #614)")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
