"""Provenance: confirm the BF16 original, byte-identical tokenizer, and chat template (step [0]).

Without this step the evaluation would measure the quantizer or the template
instead of the edit (docs/proposal.md 3.2-1, 4.2 [0]).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BF16 = torch.bfloat16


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


def load_model_and_tokenizer(
    source: str,
    revision: str | None = None,
    *,
    dtype: torch.dtype = BF16,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Load the model in BF16 (never quantized: we must not evaluate the quantizer)."""
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=revision, dtype=dtype, device_map=device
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
