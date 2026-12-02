"""Apply the recorded edit shard by shard, without loading the model whole (issue #151).

`export` reads the base model into memory to apply the edit. A 27 B BF16 model needs about 54 GB for that. The
edit is per tensor: `(I - alpha r r^T) W` on the attention-out and MLP-down projections, and the post-norm gain
the update passes through is read from the layer that owns it. So the same edit runs one shard at a time: read a
shard, write the tensors the edit lands on, and copy the shards that hold nothing the edit reads.

The record names which shard each target tensor was read from, which shard each gain was read from, and which
shards were copied without their content being read. A copied shard is not a shard the run read, so the record
cannot say it verified content it did not read.

The arithmetic is the function the whole-model path uses (`edit.weights.edit_one_tensor`), so the two paths
cannot write different numbers for the same tensor.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .artifacts import weight_hashes
from .edit.weights import (
    ATTENTION_SUFFIXES,
    MLP_SUFFIXES,
    POSTNORM_ARCHS,
    _layer_index,
    edit_one_tensor,
    normalize_direction,
)

WEIGHT_SUFFIXES = (".safetensors", ".bin")
INDEX_NAMES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
# The pickled checkpoint is read whole, so the shard path cannot run on it. The record names that as the case the
# path did not run, not as a shard it copied (issue #151).
COPY_NAMES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
             "generation_config.json", "special_tokens_map.json", "vocab.json", "merges.txt")


def shard_map(artifact: Path) -> tuple[dict[str, str] | None, str | None]:
    """Which shard holds which tensor, in the order the loader picks the file (issue #154).

    A directory that saves a single shard writes no index, so the index is not what decides the file here. The
    names inside a single-file checkpoint are read from that file.
    """
    artifact = Path(artifact)
    weights = sorted(p.name for p in artifact.iterdir() if p.is_file() and p.name.endswith(WEIGHT_SUFFIXES))
    if not weights:
        return None, None
    if len(weights) == 1:
        single = weights[0]
        if single.endswith(".bin"):
            return None, None
        return {name: single for name in load_file(artifact / single)}, None
    index = next((n for n in INDEX_NAMES if (artifact / n).exists()), None)
    if index is None:
        return None, None
    with open(artifact / index, encoding="utf-8") as f:
        try:
            mapping = json.loads(f.read()).get("weight_map") or {}
        except json.JSONDecodeError:
            return None, index
    return mapping, index


def kind_of(tensor_name: str) -> str | None:
    """Which side of the edit a tensor belongs to. Routed experts are left untouched (issue #151).

    A checkpoint names a tensor as `<module>.weight`, so the module's leaf is the part before it. Reading the last
    part would call every tensor a weight and name no target at all.
    """
    parts = tensor_name.split(".")
    leaf = parts[-2] if parts[-1] == "weight" else parts[-1]
    if leaf in ATTENTION_SUFFIXES:
        return "attn"
    if leaf in MLP_SUFFIXES:
        if "routed_expert" in tensor_name or (".experts." in tensor_name and "shared_expert" not in tensor_name):
            return None
        return "mlp"
    return None


def gain_name(tensor_name: str, names: set[str]) -> str | None:
    """The gain vector the update passes through, read from the names the checkpoint holds (issue #151).

    A post-norm layer reads `post_feedforward_layernorm` when it has one, otherwise
    `post_attention_layernorm`. A name the checkpoint does not hold is not invented: the gain is named as not
    read for that tensor, and no correction is applied.
    """
    parts = tensor_name.split(".")
    layer = ".".join(parts[:parts.index("layers") + 2])
    for attr in ("post_feedforward_layernorm", "post_attention_layernorm"):
        candidate = f"{layer}.{attr}.weight"
        if candidate in names:
            return candidate
    return None


def export_by_shard(artifact: Path, out: Path, direction: torch.Tensor,
                    attn_alphas: dict[int, float], mlp_alphas: dict[int, float],
                    norm_mode: str, model_type: str) -> dict[str, Any]:
    """Write the edited weights one shard at a time and name what the run read from where (issue #151).

    A shard that holds no tensor the edit lands on is copied. A shard that holds a target with no alpha, or a
    gain only, is read but writes nothing, and is named that way: reading a shard is not the same as writing it.
    """
    artifact, out = Path(artifact), Path(out)
    mapping, index_name = shard_map(artifact)
    if not mapping:
        return {"path": str(out), "streamed": False,
                "reason": "the checkpoint names no shard the path can read one at a time"}

    out.mkdir(parents=True, exist_ok=True)
    rows = normalize_direction(direction)
    targets = {name: kind_of(name) for name in mapping if kind_of(name)}
    gains = {name: gain_name(name, set(mapping)) for name in targets} if model_type in POSTNORM_ARCHS else {}

    by_shard: dict[str, list[str]] = {}
    for name, shard in mapping.items():
        by_shard.setdefault(shard, []).append(name)

    read_for = {name: mapping[g] for name, g in gains.items() if g}
    read_shards = sorted({mapping[name] for name in targets} | set(read_for.values()))
    tensors: dict[str, dict[str, torch.Tensor]] = {shard: load_file(artifact / shard) for shard in read_shards}

    changed: dict[str, list[str]] = {}
    for shard in read_shards:
        wrote = []
        for name in sorted(by_shard[shard]):
            kind = targets.get(name)
            if kind is None:
                continue
            alpha = (attn_alphas if kind == "attn" else mlp_alphas).get(_layer_index(name), 0.0)
            if alpha == 0.0:
                continue
            gain = gains.get(name)
            gamma = None
            if gain:
                source = mapping[gain]
                gamma = tensors[source if source in tensors else load_file(artifact / source)][gain].to(
                    dtype=tensors[shard][name].dtype)
            new, _, _, _ = edit_one_tensor(tensors[shard][name], rows.to(dtype=tensors[shard][name].dtype),
                                           alpha, gamma, norm_mode)
            tensors[shard][name] = new
            wrote.append(name)
        if wrote:
            changed[shard] = wrote
            save_file({k: tensors[shard][k].contiguous() for k in sorted(by_shard[shard])}, out / shard)

    copied = sorted(shard for shard in sorted(set(mapping.values())) if shard not in changed)
    for shard in copied:
        shutil.copy2(artifact / shard, out / shard)

    copied_files = [n for n in sorted(COPY_NAMES) if (artifact / n).exists()]
    for name in copied_files:
        shutil.copy2(artifact / name, out / name)
    if index_name:
        shutil.copy2(artifact / index_name, out / index_name)

    return {"path": str(out), "streamed": True, "method": "shard by shard", "dtype": "bfloat16",
            "norm_mode": norm_mode, "model_type": model_type,
            "index": index_name, "index_written": bool(index_name),
            "tensors_named_by_the_index": len(mapping),
            "tensors_the_edit_lands_on": sorted(targets),
            "tensors_changed": changed,
            "shards_read": read_shards,
            "shards_read_but_wrote_nothing": sorted(s for s in read_shards if s not in changed),
            "shards_copied_without_read": sorted(s for s in copied if s not in read_shards),
            "gains_read_from": {name: mapping[g] for name, g in sorted(gains.items()) if g},
            "gains_not_named_by_the_checkpoint": sorted(n for n in targets if model_type in POSTNORM_ARCHS
                                                        and not gains.get(n)),
            "post_norm_correction": bool(model_type in POSTNORM_ARCHS),
            "files_copied": copied_files,
            "sizes": {p.name: p.stat().st_size for p in sorted(out.iterdir()) if p.is_file()},
            "hashes": weight_hashes(out)}
