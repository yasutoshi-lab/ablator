"""Provenance: confirm the BF16 original, byte-identical tokenizer, and chat template (step [0]).

Without this step the evaluation would measure the quantizer or the template
instead of the edit (docs/proposal.md 3.2-1, 4.2 [0]).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .artifacts import check_message

BF16 = torch.bfloat16


def _memory_bytes(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    s = str(value).strip()
    if s.endswith("GiB"):
        return int(float(s[:-3]) * 2**30)
    if s.endswith("GB"):
        return int(float(s[:-2]) * 10**9)
    return int(float(s))


def real_device(model):
    """The first device with real data (offloaded modules report the meta device)."""
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cpu")


def devices_used(model) -> list[str]:
    """Every device the model's parameters sit on, sorted.

    `meta` is reported, not skipped: a module `device_map` put off the card keeps meta parameters, so
    meta in the list is the offload itself. A run that offloaded is not the same measurement as a run
    that kept the model on a card, so the placement has to be readable from the record (issue #27).
    """
    return sorted({str(p.device) for p in model.parameters()})


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_revision(source: str, revision: str | None) -> str:
    """Resolve the commit hash of a hub model (local paths pass through)."""
    p = Path(source)
    if p.exists():
        return "local"
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(source, revision=revision)
    return info.sha or "unknown"


def resolved_commit(source: str, revision: str | None) -> str | None:
    """The commit a requested revision resolves to, or None when nothing can be resolved (issue #70, PR #95
    review round 18).

    A branch or a tag names a moving target, so the identity of a base can only be read from the commit it
    resolves to. A lookup that answers nothing — an HTTP error, a cache miss while offline, a network that
    cannot be reached — leaves the base unverified instead of guessing from the name it was given; those are the
    failures the hub raises as OSError, and a missing library is not a failed lookup but a broken environment.
    A local model directory is the sentinel the record uses.
    """
    try:
        return _resolve_revision(source, revision)
    except OSError:
        return None


def load_model_and_tokenizer(
    source: str,
    revision: str | None = None,
    *,
    dtype: torch.dtype = BF16,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Load the model in BF16 (never quantized: we must not evaluate the quantizer)."""
    # A local artifact is only read when it is whole: a half-written directory fails here as the
    # file that is short, not as a JSON parse error inside the tokenizer (issue #26).
    artifact = Path(source)
    if artifact.is_dir():
        msg = check_message(artifact)
        if msg:
            raise RuntimeError(msg + " (issue #26)")
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    kwargs: dict[str, Any] = {"device_map": device}
    if os.environ.get("ABULATOR_MAX_MEMORY"):
        parsed = {int(k) if str(k).isdigit() else k: v for k, v in json.loads(os.environ["ABULATOR_MAX_MEMORY"]).items()}
        if torch.cuda.is_available():
            # max_memory is not capped by the VRAM actually free: a second model
            # load on one card over-commits it. Cap the GPU budget to what is
            # left, leaving headroom for activations.
            free, total = torch.cuda.mem_get_info()
            headroom = total // 20
            for k, v in list(parsed.items()):
                if isinstance(k, int):
                    parsed[k] = min(_memory_bytes(v), free - headroom)
        kwargs["max_memory"] = parsed
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=revision, dtype=dtype, **kwargs
    )
    model.eval()
    return model, tokenizer


def collect(model_source: str, revision: str | None = None) -> dict[str, Any]:
    """Collect provenance facts for a base model without loading weights into memory."""
    path = Path(model_source)
    info: dict[str, Any] = {"source": model_source, "requested_revision": revision}

    if path.exists():
        info["revision"] = "local"
        weights = sorted(path.glob("*.safetensors")) + sorted(path.glob("*.bin"))
        info["weight_files"] = {f.name: _hash_file(f) for f in weights}
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            f = path / name
            if f.exists():
                info.setdefault("file_hashes", {})[name] = _hash_file(f)
    else:
        from huggingface_hub import HfApi

        api = HfApi()
        model_info = api.model_info(model_source, revision=revision)
        info["revision"] = model_info.sha
        info["weight_files"] = {}

    return info


def check_tokenizer_and_template(model, tokenizer, probe_prompt: str = "Hello") -> dict[str, Any]:
    """Verify the tokenizer/chat template behave; record template identity.

    The template is compared by its rendered token sequence on a probe prompt:
    a stale template changes tokens before any weight is touched (huihui's
    Gemma incident, docs/proposal.md 3.2-1).
    """
    check: dict[str, Any] = {}
    check["dtype"] = str(next(model.parameters()).dtype)
    check["tokenizer_class"] = type(tokenizer).__name__

    template = getattr(tokenizer, "chat_template", None)
    check["has_chat_template"] = template is not None
    if template is not None:
        try:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": probe_prompt}],
                tokenize=True,
                add_generation_prompt=True,
            )
            # Newer tokenizers return a BatchEncoding (or a per-sequence list);
            # normalize to a plain int list so the manifest stays YAML-safe.
            if hasattr(rendered, "get") and "input_ids" in rendered:
                rendered = rendered["input_ids"]
            if rendered and isinstance(rendered[0], list):
                rendered = rendered[0]
            check["chat_template_probe_tokens"] = [int(t) for t in rendered]
        except Exception as exc:  # stale template -> record, fail later stages
            check["chat_template_error"] = str(exc)
    return check


def verify(model_source: str, revision: str | None = None, *, device: str | None = None) -> dict[str, Any]:
    """Full provenance verification: file hashes + live tokenizer/template probe."""
    info = collect(model_source, revision)
    model, tokenizer = load_model_and_tokenizer(
        model_source, revision, device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    info.update(check_tokenizer_and_template(model, tokenizer))
    info["config_architectures"] = model.config.architectures
    del model
    return info
