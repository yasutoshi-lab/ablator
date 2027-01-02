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

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

import torch
from safetensors.torch import load_file, save_file

from .artifacts import (
    ALLOWED_ARTIFACT_SUBDIRS,
    _hf_snapshot_blobs_dir,
    _is_safe_artifact_entry,
    _iter_artifact_files,
    artifact_hashes,
    resolve_custom_code_files,
)
from .provenance import CHECKPOINT_ORDER, QUANTIZED_TENSOR_SUFFIXES, quantization_named_by
from .edit.weights import (
    ATTENTION_SUFFIXES,
    DEFAULT_POSTNORM_MAX_CONDITION,
    DEFAULT_POSTNORM_MODE,
    DEFAULT_POSTNORM_RIDGE_FACTOR,
    FUSED_QKV_SUFFIXES,
    MLP_SUFFIXES,
    POSTNORM_ARCHS,
    POSTNORM_MARKERS,
    POSTNORM_NORMS,
    POSTNORM_SUM_MARKERS,
    TEXT_DECODER_PATHS,
    input_attention_suffixes_for_target,
    target_has_input_side,
    norm_gain,
    _layer_index,
    classify_expert,
    edit_one_tensor,
    expert_axis,
    fused_output_side,
    fused_slice_output_mismatch,
    is_gate,
    is_mlp_output,
    post_norm_left_factors,
    project_out_vector,
    normalize_direction,
    refuse_not_orthonormal,
    reaches,
    validate_post_norm_options,
)

WEIGHT_SUFFIXES = (".safetensors", ".bin")
INDEX_NAMES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
# The names a card takes: the one the hub reads a repo's card from (huggingface_hub's REPOCARD_NAME) and the one
# publish writes its card to on disk (`publish.CARD_NAME`). publish refuses an artifact that holds either, so the
# export does not copy one (issue #391, PR #430 review round 1).
BASE_CARD_NAMES = ("README.md", "model_card.md")
_FICLONE = 0x40049409  # Linux <linux/fs.h> _IOW(0x94, 9, int)
COPY_MAX_WORKERS = 4


def _try_reflink(src: Path, dst: Path) -> bool:
    """Attempt a Linux CoW clone via `FICLONE` ioctl. Returns True on success, False if unsupported."""
    if fcntl is None:
        return False
    try:
        with open(src, "rb") as fin, open(dst, "wb") as fout:
            fcntl.ioctl(fout.fileno(), _FICLONE, fin.fileno())
        return True
    except OSError:
        try:
            dst.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _hash_file_sha256(path: Path) -> str:
    """Compute SHA-256 of a file using `hashlib.file_digest` on Python 3.11+ with a 3.10-compatible fallback."""
    with open(path, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        while True:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
        return h.hexdigest()


def _assert_safe_out_root(out: Path) -> None:
    """Reject an output root that is itself a symlink so streamed exports never write into an external dir (#1401)."""
    out = Path(out)
    if out.is_symlink():
        raise ValueError(f"refusing to write streamed export into symlink output directory: {str(out)!r} (issue #1401)")


def _assert_safe_dst(dst: Path, *, root: Path | None = None) -> None:
    """Reject writing through a symlink or symlinked parent directory (issue #1401)."""
    dst = Path(dst)
    if dst.is_symlink():
        raise ValueError(f"refusing to write through symlink destination: {str(dst)!r} (issue #1401)")
    if root is not None:
        root_path = Path(root)
        _assert_safe_out_root(root_path)
        root_resolved = root_path.resolve()
        rel = dst.relative_to(root_path)
        cur = root_path
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"refusing to write through symlink path component: {str(cur)!r} (issue #1401)")
        parent_resolved = dst.parent.resolve()
        if parent_resolved != root_resolved and root_resolved not in parent_resolved.parents:
            raise ValueError(f"destination escapes export root {str(root)!r}: {str(dst)!r} (issue #1401)")
    elif dst.parent.is_symlink():
        raise ValueError(f"refusing to write through symlink parent directory: {str(dst.parent)!r} (issue #1401)")


def _copy_and_hash(src: Path, dst: Path, *, reflink: bool = False, dst_root: Path | None = None) -> str:
    """Copy a file while computing its SHA-256 (#1077, #1114).

    When `reflink=True`, attempts Linux CoW `FICLONE` first and computes SHA-256 strictly so manifest provenance
    stays exact; transparently falls back to single-pass streaming copy+hash on `OSError`.
    """
    src, dst = Path(src), Path(dst)
    _assert_safe_dst(dst, root=dst_root)
    if dst.exists() and os.path.samefile(src, dst):
        raise shutil.SameFileError(f"{str(src)!r} and {str(dst)!r} are the same file")
    if reflink and _try_reflink(src, dst):
        shutil.copystat(src, dst)
        return _hash_file_sha256(dst)
    h = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while True:
            chunk = fin.read(4 << 20)
            if not chunk:
                break
            fout.write(chunk)
            h.update(chunk)
    shutil.copystat(src, dst)
    return h.hexdigest()


def _copy_shards_parallel(artifact: Path, out: Path, shards: list[str], *, reflink: bool = False,
                          max_workers: int = COPY_MAX_WORKERS) -> dict[str, str]:
    """Copy unchanged shards in parallel with bounded workers, preserving deterministic dict order and errors."""
    if not shards:
        return {}
    if len(shards) == 1:
        shard = shards[0]
        return {shard: _copy_and_hash(artifact / shard, out / shard, reflink=reflink, dst_root=out)}
    workers = max(1, min(max_workers, len(shards)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {shard: pool.submit(_copy_and_hash, artifact / shard, out / shard, reflink=reflink, dst_root=out)
                   for shard in shards}
        return {shard: futures[shard].result() for shard in shards}


def shard_map(artifact: Path, *, strict_symlinks: bool = False) -> tuple[dict[str, str], str | None, list[str]]:
    """Which shard holds which tensor, in the order the loader picks the file, and which shards are pickled.

    A directory that saves a single shard writes no index, so the index is not what decides the file here (issue
    #154). The names inside a single safetensors file are read from that file. A pickled file is named as a shard
    the path cannot take one at a time, so the caller names that case before it tries to open it (issue #151, PR
    #162 review round 1).

    Path traversal (`../`, absolute paths, subdirectories) is always rejected. Read-only callers keep
    `strict_symlinks=False` so local symlinked checkpoints (`--local-dir`, cross-disk symlinks, symlinked `blobs/`)
    remain readable; export paths pass `strict_symlinks=True` to refuse external symlinks before opening (#1401).
    """
    artifact = Path(artifact)
    weights = sorted(p.name for p in artifact.iterdir() if p.is_file() and p.name.endswith(WEIGHT_SUFFIXES))
    if not weights:
        return {}, None, []
    # A dir can hold more than one checkpoint: both formats a hub repo put, or a single file beside the shards an
    # index names. The file the edit reads is the one the loader reads, in the order `provenance.CHECKPOINT_ORDER`
    # names (the single file before its index, safetensors before PyTorch), so the edit does not land on shards
    # the load never reads while the file it does read is copied unedited (issue #390).
    for index_name, single in CHECKPOINT_ORDER:
        if (artifact / single).is_file() or (artifact / single).is_symlink():
            _validate_shard_filename(artifact, single, strict_symlinks=strict_symlinks)
            if single.endswith(".bin"):
                return {}, None, [single]
            return {name: single for name in _tensor_names(artifact / single)}, None, []
        if (artifact / index_name).is_file() or (artifact / index_name).is_symlink():
            _validate_shard_filename(artifact, index_name, strict_symlinks=strict_symlinks)
            return _index_map(artifact, index_name, strict_symlinks=strict_symlinks)
    if len(weights) == 1:
        single = weights[0]
        _validate_shard_filename(artifact, single, strict_symlinks=strict_symlinks)
        if single.endswith(".bin"):
            return {}, None, [single]
        return {name: single for name in _tensor_names(artifact / single)}, None, []
    return {}, None, [w for w in weights if w.endswith(".bin")]


def _tensor_names(path: Path) -> list[str]:
    """The tensor names a safetensors file holds, read from its header alone: the map needs the names, and the
    write loop reads the tensors when it writes them (issue #726)."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        return list(f.keys())


def _validate_shard_filename(artifact: Path, shard: str, *, strict_symlinks: bool = False) -> None:
    """Reject absolute paths, path traversal, subdirectories, and (when `strict_symlinks=True`) unsafe symlinks
    in shard/index filenames (issue #1401)."""
    if not isinstance(shard, str) or not shard or "/" in shard or "\\" in shard or shard in (".", ".."):
        raise ValueError(f"unsafe shard filename in checkpoint index: {shard!r} (issue #1401)")
    p = Path(shard)
    if p.is_absolute() or len(p.parts) != 1:
        raise ValueError(f"unsafe shard filename in checkpoint index: {shard!r} (issue #1401)")
    if not strict_symlinks:
        return
    full = artifact / shard
    allow_blobs = _hf_snapshot_blobs_dir(artifact) is not None
    if (full.exists() or full.is_symlink()) and not _is_safe_artifact_entry(
        artifact, full, allow_hub_blobs=allow_blobs, allow_file_symlinks=False
    ):
        raise ValueError(f"shard file {shard!r} is an unsafe symlink escaping {str(artifact)!r} (issue #1401)")


def _index_map(
    artifact: Path,
    index: str,
    *,
    strict_symlinks: bool = False,
) -> tuple[dict[str, str], str | None, list[str]]:
    """The tensors an index names, the index, and the pickled shards among them."""
    _validate_shard_filename(artifact, index, strict_symlinks=strict_symlinks)
    with open(artifact / index, encoding="utf-8") as f:
        try:
            mapping = json.loads(f.read()).get("weight_map") or {}
        except json.JSONDecodeError:
            return {}, index, []
    for shard in sorted(set(mapping.values())):
        _validate_shard_filename(artifact, shard, strict_symlinks=strict_symlinks)
    return mapping, index, sorted({s for s in mapping.values() if s.endswith(".bin")})


def checkpoint_files_left_out(artifact: Path, mapping: dict[str, str], index: str | None) -> list[str]:
    """The weight files and indexes in the dir that are not the checkpoint the edit read (issue #390).

    They are not copied: a pickled shard set or a single file the edit did not write would carry the base's
    weights into the output, hashed as if they were the edit's and uploaded with it, and a loader that reads
    that form would read the base model.
    """
    read = set(mapping.values())
    return sorted(p.name for p in Path(artifact).iterdir() if p.is_file() and p.name not in read
                  and (p.name.endswith(WEIGHT_SUFFIXES) or (p.name in INDEX_NAMES and p.name != index)))


def leaf_of(tensor_name: str) -> str:
    """The module a checkpoint names a tensor under: the weight or the bias hangs off it (issue #151, #262)."""
    parts = tensor_name.split(".")
    return parts[-2] if parts[-1] in ("weight", "bias") else parts[-1]


# The per-expert key a family's checkpoint holds for the projection the whole-model path edits as `down_proj`
# (issue #676). transformers 5 reads Mixtral's and PhiMoE's `block_sparse_moe.experts.{E}.w2.weight` into the fused
# `mlp.experts.down_proj` on load, so the whole-model path edits those experts; a shard path that read `down_proj`
# alone copied them as stored. The block and the leaf are both named, so a `w2` outside the family's expert block
# (Qwen's dense `mlp.w2` is an input projection) is not read as the output side.
PER_EXPERT_OUTPUT_LEAF = {"mixtral": ("block_sparse_moe", "w2"), "phimoe": ("block_sparse_moe", "w2")}


def fused_on_load(model_type: str | None) -> bool:
    """Whether the installed transformers loads the family's per-expert output key into the fused `down_proj` the
    whole-model path edits (PR #742 review round 2).

    transformers 4.x keeps Mixtral's `w2` as one `nn.Linear` per expert, which the whole-model path does not select,
    so the shard path reads the key only when the installed conversion rules put it on `experts.down_proj`.
    """
    family = PER_EXPERT_OUTPUT_LEAF.get((model_type or "").lower())
    if family is None:
        return False
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    except ImportError:
        return False
    source = f".experts.*.{family[1]}.weight"
    return any(source in (getattr(rule, "source_patterns", None) or [])
               and any(str(t).endswith(".experts.down_proj") for t in (getattr(rule, "target_patterns", None) or []))
               for rule in (get_checkpoint_conversion_mapping((model_type or "").lower()) or []))


def per_expert_output_leaf(tensor_name: str, model_type: str | None) -> bool:
    """Whether the name is a family's per-expert output projection the table above names, on a transformers that
    loads it into the fused `down_proj` the whole-model path edits (issue #676, PR #742 review round 2)."""
    family = PER_EXPERT_OUTPUT_LEAF.get((model_type or "").lower())
    if family is None or not fused_on_load(model_type):
        return False
    block, leaf = family
    parts = tensor_name.split(".")
    if leaf_of(tensor_name) != leaf or parts[-1] != "weight" or block not in parts:
        return False
    at = parts.index(block)
    return len(parts) > at + 3 and parts[at + 1] == "experts" and parts[at + 2].isdigit()


def kind_of(tensor_name: str, moe_experts: str = "shared", edit_targets: str = "out",
            model_type: str | None = None) -> str | None:
    """Which side of the edit a tensor belongs to, read on the scope the record named (issue #151, #132).

    The scope `shared` leaves routed experts untouched, which is what the path did before the scope existed; the
    record that names `all` reaches them, so a tensor the run named as reached is not written as untouched.
    A checkpoint names a tensor as `<module>.weight`, so the module's leaf is the part before it. Reading the last
    part would call every tensor a weight and name no target at all.
    """
    # A module's bias takes the projection its weight takes, and a fused down_proj keeps its per-expert bias as
    # `down_proj_bias` beside it, so both are read on the side their weight is (issue #262).
    leaf = leaf_of(tensor_name)
    if leaf.endswith("_bias") and leaf[:-len("_bias")] in MLP_SUFFIXES:
        leaf = leaf[:-len("_bias")]
    if target_has_input_side(edit_targets) and leaf in input_attention_suffixes_for_target(edit_targets) and not is_bias(tensor_name):
        # The side the record named: on `out+v` (Value/OV only, #1407) or `out+qkv` (#144) these are the
        # projections the module reads, so the path writes the column projection, not the row one (issue #144, #508).
        # A bias the projection holds is not read as part of that side: the input-side projection acts on the columns
        # of the weight, and the bias term passes unchanged, so the path copies it as it is stored (#262, #508).
        return "attn_in"
    if leaf in ATTENTION_SUFFIXES:
        return "attn"
    module = tensor_name.rsplit(".", 1)[0] if tensor_name.endswith((".weight", ".bias")) else tensor_name
    if (leaf in MLP_SUFFIXES or is_mlp_output(module)) and reaches(classify_expert(tensor_name), moe_experts):
        # A family's MLP output under another name is read under the parent the family puts it in (issue #976).
        return "mlp"
    if per_expert_output_leaf(tensor_name, model_type) and reaches(classify_expert(tensor_name), moe_experts):
        # The family keeps its routed experts' output side under another leaf (issue #676).
        return "mlp"
    return None


def decoder_prefix(names) -> str | None:
    """The name the text decoder's layers sit under in the checkpoint, read from the names it holds (issue #260).

    The paths are the ones the whole-model path reads (`edit.weights.TEXT_DECODER_PATHS`), in the same order, so
    a vision tower's `encoder.layers.N` or a `visual.blocks.N` is not read as a decoder layer. None when no path
    holds a numbered layer.
    """
    names = list(names)
    for path in TEXT_DECODER_PATHS:
        head = f"{path}."
        for name in names:
            if name.startswith(head) and name[len(head):].split(".", 1)[0].isdigit():
                return path
    return None


def decoder_layer_of(tensor_name: str, prefix: str) -> int | None:
    """The decoder layer a tensor belongs to, or None when it does not sit under the decoder's layers."""
    head = f"{prefix}."
    if not tensor_name.startswith(head):
        return None
    number = tensor_name[len(head):].split(".", 1)[0]
    return int(number) if number.isdigit() else None


def is_bias(tensor_name: str) -> bool:
    """A module's `.bias` or a fused parameter's `*_bias` (issue #262)."""
    last = tensor_name.split(".")[-1]
    return last == "bias" or last.endswith("_bias")


def gain_name(tensor_name: str, names: set[str], kind: str, model_type: str | None = None) -> str | None:
    """The gain vector the update passes through, read from the names the checkpoint holds (issue #151).

    The order depends on the side of the update. An attention update passes `post_attention_layernorm`, and an
    MLP update passes `post_feedforward_layernorm` when the layer holds one, otherwise `post_attention_layernorm`.
    Reading the same norm for both sides writes different weights from the whole-model path (issue #151, PR #162
    review round 1). A name the checkpoint does not hold is not invented: the gain is named as not read for that
    tensor, and no correction is applied.

    A family `POSTNORM_NORMS` names is read by its own norm for the side, the one the whole-model path reads: GLM-4's
    `post_attention_layernorm` is the norm before its MLP, not after it (issue #380).

    Post-norm gains only apply to output-side projections (`kind in ('attn', 'mlp')`). Input-side attention
    projections (`kind == 'attn_in'`) read their input-side norm via `edit.input_gain.input_norm_name`, so this
    function returns `None` rather than indexing `POSTNORM_NORMS[family]['attn_in']` (issue #1516).
    """
    if kind not in ("attn", "mlp"):
        return None
    parts = tensor_name.split(".")
    layer_idx_pos = next(
        (i for i, part in enumerate(parts[:-1]) if part == "layers" and parts[i + 1].isdigit()),
        None,
    )
    if layer_idx_pos is None:
        return None
    layer = ".".join(parts[:layer_idx_pos + 2])
    family = POSTNORM_NORMS.get((model_type or "").lower())
    if family is not None:
        attr = family.get(kind)
        order: tuple[str, ...] = (attr,) if attr else ()
    elif kind == "attn":
        order = ("post_attention_layernorm",)
    else:
        order = ("post_feedforward_layernorm", "post_attention_layernorm")
    for attr in order:
        candidate = f"{layer}.{attr}.weight"
        if candidate in names:
            return candidate
    return None


def stored_dtypes(artifact: Path, shard: str) -> dict[str, str]:
    """The dtypes the header names, read without putting the shard's tensors in memory (issue #151)."""
    from safetensors import safe_open

    with safe_open(artifact / shard, framework="pt") as f:
        return {k: str(f.get_slice(k).get_dtype()) for k in sorted(f.keys())}


def quantized_checkpoint(artifact: Path, mapping: dict[str, str]) -> str | None:
    """Where the checkpoint names a quantization, or None (issues #965, #1444): its config, `hf_quant_config.json`,
    a scale or packed tensor beside the weights, or a projection weight stored in float8 or as integers. The headers
    are read, not the tensors."""
    from .dequantize import load_hf_quant_config, quantization_named_by_hf_quant_config

    config_path = Path(artifact) / "config.json"
    if config_path.exists():
        named_by = quantization_named_by(json.loads(config_path.read_text(encoding="utf-8")))
        if named_by:
            return named_by
    try:
        hf_qcfg = load_hf_quant_config(Path(artifact))
    except ValueError as exc:
        return str(exc)
    hf_q_named = quantization_named_by_hf_quant_config(hf_qcfg)
    if hf_q_named:
        return hf_q_named
    scale = next((name for name in sorted(mapping) if name.endswith(QUANTIZED_TENSOR_SUFFIXES)), None)
    if scale:
        return f"the checkpoint holds {scale}, a quantization tensor"
    for shard in sorted(set(mapping.values())):
        if shard.endswith(".bin"):
            continue
        try:
            dtypes = stored_dtypes(Path(artifact), shard)
        except Exception:  # noqa: BLE001 - a header that cannot be read is named where the shard is read
            continue
        for name, dtype in dtypes.items():
            if quantized_dtype(name, dtype):
                return f"{name} is stored as {dtype}"
    return None


def quantized_dtype(name: str, dtype: str) -> bool:
    """Whether a tensor's stored dtype names a quantized value (issue #965, PR review rounds 1 to 3): any float8 tensor,
    and an integer weight (`*.weight`, a fused expert parameter, or a Mixtral `w2.weight`). The dtype is the
    safetensors header's (`F8_E4M3`, `I8`) or torch's (`torch.float8_e4m3fn`, `torch.int8`)."""
    spelled = dtype.lower().replace("torch.", "")
    if spelled.startswith(("f8", "float8")):
        return True
    integer = spelled.startswith(("i", "u")) and not spelled.startswith("bool")
    return integer and not name.endswith(".bias") and (name.endswith("weight") or "proj" in name
                                                        or ".experts." in name)


def is_floating_dtype(name: str) -> bool:
    """Whether a safetensors header dtype is a floating one (F8_*, F16, BF16, F32, F64)."""
    return name.startswith("F") or name == "BF16"


def per_expert_transplant(transplant_tensors: dict[str, dict] | None,
                          mapping: dict[str, str]) -> dict[str, dict] | None:
    """Name a fused parameter's transplant slices by the checkpoint's per-expert keys (issue #515).

    transformers 5.x holds routed experts as one fused parameter in memory (`...experts.down_proj`, the expert on
    an axis) and writes them under one key per expert (`...experts.{E}.down_proj.weight`). The record names the
    fused parameter, so a checkpoint that carries only the per-expert keys is read on those keys: each expert's
    slice goes to its own key, with the shape the slice had. A fused name the checkpoint carries stays as it is, and
    a fused name whose per-expert keys are not all in the checkpoint, or whose slice shape the record does not put,
    stays too, so it is named as not put back.
    """
    if not transplant_tensors:
        return transplant_tensors
    read: dict[str, dict] = {}
    for name, block in transplant_tensors.items():
        experts = block.get("experts") or {}
        shapes = block.get("slice_shapes") or {}
        head, _, leaf = name.rpartition(".")
        keys = {int(e): f"{head}.{int(e)}.{leaf}.weight" for e in experts}
        if (name in mapping or not head or not experts or block.get("axis") is None
                or not all(k in mapping for k in keys.values())
                or not all(shapes.get(int(e)) or shapes.get(str(e)) for e in experts)):
            read[name] = block
            continue
        for expert, values in experts.items():
            number = int(expert)
            read[keys[number]] = {"axis": None, "experts": {number: values},
                                  "axis_named_by": block.get("axis_named_by"),
                                  "fused_parameter": name,
                                  "slice_shape": list(shapes.get(number) or shapes.get(str(number)))}
    return read


def export_by_shard(artifact: Path, out: Path, direction: torch.Tensor,
                    attn_alphas: dict[int, float], mlp_alphas: dict[int, float],
                    norm_mode: str, model_type: str, moe_experts: str = "shared",
                    expert_count: int | None = None, expert_count_named_by: str | None = None,
                    layer_count: int | None = None,
                    router_rows: dict[str, dict[int, list[float]]] | None = None,
                    router_entries: dict[str, dict[int, float]] | None = None,
                    transplant_tensors: dict[str, dict] | None = None,
                    stages: list[tuple[torch.Tensor, dict[int, float], dict[int, float]]] | None = None,
                    edit_targets: str = "out", input_alphas: dict[int, float] | None = None,
                    # The classification the record put for the input side, and the rule version it carried. A record
                    # with no rule version was written with the formula issue #144 wrote, so this path writes that
                    # formula and not the one its own table would put (issue #508, review round 1).
                    input_gain_block: dict | None = None, input_gain_rule: str | None = None,
                    reflink: bool = False,
                    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION
                    ) -> dict[str, Any]:
    """Write the edited weights one shard at a time and name what the run read from where (issue #151).

    A shard is read, edited and released one at a time. Only the gain vectors a later shard needs stay held,
    because keeping every loaded shard would leave nearly the whole model resident and defeat the path. A shard
    that holds no tensor the edit lands on is copied, and its content is named as a copy the run made, not as a
    content it read.

    Only the text decoder's layers are edited, the ones the whole-model path loads and edits: a vision tower's
    projections, and a layer past `layer_count` (a multi-token-prediction layer the loader does not read) are not
    edited (issue #260). They take the dtype every tensor of the shard they sit in takes: a shard the run reads is
    written with its floating tensors in BF16, the dtype the whole-model path loads and writes, and a shard it
    copies keeps the source's (issue #182, PR #328 review round 1).

    `stages` names the edit as passes, each a set of rows with its own strengths, applied in order on the tensor
    the previous pass wrote: the way the whole-model path applies a recorded taxonomy stage by stage. Without it
    the one pass is `direction` at `attn_alphas` and `mlp_alphas` (issue #376).

    A record that puts a strength on the input side (`edit_targets` reads `out+qkv`, with the strength named on a
    pass) is not streamed: this path replays the projection on the output side only, so a streamed artifact would
    hold weights the run did not write. Such a record is written by the whole-model path. Every pass counts, not
    the last stage's, and a record that named the side but put no strength on it writes nothing there, so it is
    streamed as any other (issue #144, review rounds 3 and 7).
    """
    artifact, out = Path(artifact), Path(out)
    mapping, index_name, pickle_shards = shard_map(artifact, strict_symlinks=True)
    transplant_tensors = per_expert_transplant(transplant_tensors, mapping)
    if pickle_shards:
        # A pickled checkpoint is read whole, so there is no shard the path can take one at a time (issue #151).
        return {"path": str(out), "streamed": False, "pickle_shards": pickle_shards,
                "reason": "the checkpoint names pickle shards, which are read whole"}
    if not mapping:
        return {"path": str(out), "streamed": False,
                "reason": "the checkpoint names no shard the path can read one at a time"}

    # Enforce the multi-stream hyper-connection guard directly inside `export_by_shard` (and verify the checkpoint's
    # actual gated-residual mixer layout for supported Qwen4 families) so direct callers cannot bypass it (issue #1401).
    cfg_path = artifact / "config.json"
    shard_cfg: dict[str, Any] = {}
    if cfg_path.exists() or cfg_path.is_symlink():
        _validate_shard_filename(artifact, "config.json", strict_symlinks=True)
        try:
            shard_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            shard_cfg = {}
    cfg_model_type = shard_cfg.get("model_type") if isinstance(shard_cfg, dict) else None
    model_type = str(model_type or cfg_model_type or "").lower()
    if cfg_path.exists() or cfg_path.is_symlink():
        from .edit.weights import hyper_connection_streams
        from .extract.mhc import is_supported_gated_residual_hc_config

        hc_streams = hyper_connection_streams(shard_cfg)
        if hc_streams is not None:
            if not is_supported_gated_residual_hc_config(shard_cfg):
                return {
                    "path": str(out),
                    "streamed": False,
                    "reason": (
                        f"the checkpoint declares {hc_streams} residual streams (hyper-connections) and is not a "
                        "supported gated-residual family, so shard export is refused (issue #1401)"
                    ),
                }
            has_attn_hc = any(".attn_hyper_connection.hc_norm.weight" in k for k in mapping)
            has_mlp_hc = any(".mlp_hyper_connection.hc_norm.weight" in k for k in mapping)
            has_final_hc = any(k.endswith("hyper_connection_mixer.hc_norm.weight") for k in mapping)
            if not (has_attn_hc and has_mlp_hc and has_final_hc):
                return {
                    "path": str(out),
                    "streamed": False,
                    "reason": (
                        f"the checkpoint declares {hc_streams} residual streams under {model_type!r}, but its weight "
                        "names do not match Qwen4's gated-residual mixer layout (attn_hyper_connection / "
                        "mlp_hyper_connection / hyper_connection_mixer), so shard export is refused (issue #1401)"
                    ),
                }

    quantized = quantized_checkpoint(artifact, mapping)
    if quantized:
        from .dequantize import detect_auto_dequant_plan, load_hf_quant_config

        try:
            shard_hf_qcfg = load_hf_quant_config(artifact)
        except ValueError:
            shard_hf_qcfg = None
        auto_plan = detect_auto_dequant_plan(shard_cfg, hf_quant_config=shard_hf_qcfg)
        if auto_plan is not None:
            issue_tag = "#1444" if auto_plan.format == "nvfp4" else "#1445"
            return {
                "path": str(out),
                "streamed": False,
                "auto_dequant_format": auto_plan.format,
                "reason": (
                    f"the checkpoint is {auto_plan.format.upper()}-quantized ({quantized}) and cannot be edited "
                    "shard-by-shard in place; use whole-model export (`ablator export` without `--streaming`) or "
                    "`ablator edit --save` so ablator auto-dequantizes the weights to BF16 before editing and writes "
                    f"an unquantized BF16 checkpoint (issue {issue_tag})"
                ),
            }
        # The shard path writes the stored values as BF16: a quantized tensor's values without its scales are not the
        # weights, and the config would still name the quantization (issue #965).
        return {"path": str(out), "streamed": False,
                "reason": f"the checkpoint is quantized ({quantized}); ablator reads and writes the BF16 weights, so "
                          "pass the unquantized checkpoint (issue #965)"}

    prefix = decoder_prefix(mapping)
    if prefix is None:
        return {"path": str(out), "streamed": False,
                "reason": "the checkpoint names no text decoder layer under "
                          f"{', '.join(TEXT_DECODER_PATHS)}, so no tensor can be read as a decoder layer's "
                          "(issue #260)"}

    raw = list(stages) if stages else [(direction, attn_alphas, mlp_alphas, input_alphas)]
    # A pass can name the strength the record put on the input side. This path replays the output side, so the
    # value is read only to decide whether the record can be replayed at all, and every stage counts, not the
    # last one alone (issue #144, review round 7).
    passes = [(normalize_direction(d), a, m, dict(i or {})) for d, a, m, *rest in raw
              for i in [rest[0] if rest else None]]
    # Each pass projects onto its rows, which is a projection only on an orthonormal basis, as the whole-model
    # path checks (issue #396).
    for pass_rows, _, _, _ in passes:
        refuse_not_orthonormal(pass_rows, "export_by_shard")
    # The hidden width every pass shares; a shape is read against it.
    rows = passes[0][0]

    def in_decoder(name: str) -> bool:
        layer = decoder_layer_of(name, prefix)
        return layer is not None and (layer_count is None or layer < layer_count)

    targets = {name: kind_of(name, moe_experts, edit_targets, model_type) for name in mapping
               if kind_of(name, moe_experts, edit_targets, model_type) and in_decoder(name)}
    # A record whose strengths reach the routed experts of a layer, on a checkpoint whose routed experts in that layer
    # this path reads under no name, would be written with the attention side alone and the experts as stored, while
    # the whole-model path edits them (issue #676). The write is refused with the names, rather than written as the
    # edit. A layer the MLP strengths leave at zero is left as stored by both paths, so it is not read here (PR #742
    # review round 1).
    mlp_layers = {int(layer) for _, _, m, _ in passes for layer, a in (m or {}).items() if float(a) != 0.0}
    if mlp_layers and reaches("routed", moe_experts):
        reached_layers = {decoder_layer_of(name, prefix) for name, kind in targets.items()
                          if kind == "mlp" and classify_expert(name) == "routed"}
        routed = sorted(name for name in mapping
                        if in_decoder(name) and classify_expert(name) == "routed" and not is_gate(name)
                        and decoder_layer_of(name, prefix) in mlp_layers - reached_layers)
        # A family the table names whose experts the installed transformers keeps as one module each is left as
        # stored by the whole-model path too, which selects `down_proj` alone, so the two paths agree (PR #742 review
        # round 2).
        if routed and (model_type or "").lower() not in PER_EXPERT_OUTPUT_LEAF:
            return {"path": str(out), "streamed": False,
                    "reason": (f"the record reaches the routed experts ({moe_experts}), and the checkpoint holds them "
                               f"under names this path does not read as the output side ({routed[0]} and "
                               f"{len(routed) - 1} others) for {model_type or 'this family'}, so the shard write "
                               "would leave them as stored while the whole-model path edits them (issue #676)")}
    # A family's per-expert output key is the slice the whole-model path reads out of the fused parameter it loads,
    # and that path edits the fused parameter only when its shape names the expert axis against the expert count
    # (issue #132). The fused shape is the expert count put before the key's shape, so a count that also matches the
    # key's own dims, or no count at all, leaves the experts as stored on both paths and names them as not read here
    # (PR #742 review round 1).
    from safetensors import safe_open

    per_expert_not_read: dict[str, str] = {}
    for name in sorted(n for n, kind in targets.items() if kind == "mlp" and per_expert_output_leaf(n, model_type)):
        with safe_open(artifact / mapping[name], framework="pt") as f:
            shape = [int(d) for d in f.get_slice(name).get_shape()]
        fused_shape = torch.empty([int(expert_count or 0), *shape], device="meta")
        axis, note = expert_axis(fused_shape, expert_count,
                                 expert_count_named_by or "the expert count config.json put, against the fused shape "
                                                          "the whole-model path loads")
        # A layer the MLP strengths leave at zero is left as stored by both paths, so it is not named as not read
        # (PR #742 review round 2).
        if axis != 0 and decoder_layer_of(name, prefix) in mlp_layers:
            per_expert_not_read[name] = (note["read_as"] if axis is None else
                                         f"the fused shape {[int(expert_count or 0), *shape]} names axis {axis}")
    targets = {k: v for k, v in targets.items() if k not in per_expert_not_read}

    # The input side is read only on projections that take the residual width, as the whole-model path reads them
    # (issue #485): a low-rank `q_b_proj` or `kv_b_proj` the checkpoint holds is named as not reached, so the path
    # does not put a shorter axis through the column multiplication (issue #508, review round 3).

    input_not_reached: dict[str, str] = {}
    active_in_suffixes = input_attention_suffixes_for_target(edit_targets)
    if target_has_input_side(edit_targets):
        for name in sorted(targets):
            if targets[name] != "attn_in":
                continue
            with safe_open(artifact / mapping[name], framework="pt") as f:
                shape = list(f.get_slice(name).get_shape())
            if len(shape) != 2 or int(shape[1]) != int(rows.shape[-1]):
                input_not_reached[name] = (f"the tensor carries {shape}, so its input axis is not the "
                                           f"{int(rows.shape[-1])} the direction carries (issue #485, issue #508, "
                                           "review round 3)")
        targets = {k: v for k, v in targets.items() if k not in input_not_reached}
        if edit_targets == "out+v":
            for name in sorted(mapping):
                if in_decoder(name) and not is_bias(name) and leaf_of(name) in FUSED_QKV_SUFFIXES:
                    input_not_reached[name] = (
                        f"fused QKV tensor `{leaf_of(name)}` is skipped under edit_targets='out+v' to keep "
                        "Key/Query rows bit-invariant (HaRD arXiv:2612.37759, issue #1407); use explicit opt-in "
                        "edit_targets='out+qkv' for full fused QKV export"
                    )

    # A record that puts a strength on the input side is written by this path on the side the record named: the
    # classification reads the path from the names the checkpoint holds, so a family the tables do not name is not
    # guessed and the record names the reason the write stopped (issue #144, review round 3, issue #508). A record
    # with no rule version or explicit `ignore` mode runs the formula issue #144 wrote without reading any norm,
    # so it does not require `ATTENTION_INPUT_NORMS` (issue #1505).
    from .edit.input_gain import (
        ATTENTION_INPUT_NORMS,
        INPUT_GAIN_RULE,
        classify_input_path_from_names,
        input_norm_name,
        rebuild_mode,
    )

    input_gain_mode = rebuild_mode({"input_gain": input_gain_block, "input_gain_rule": input_gain_rule})
    if (input_gain_mode != "ignore" and target_has_input_side(edit_targets)
            and any(v for _, _, _, i in passes for v in i.values())):
        reached = sorted(name for name, kind in targets.items() if kind == "attn_in")
        if reached and model_type not in ATTENTION_INPUT_NORMS:
            return {"path": str(out), "streamed": False,
                    "reason": (f"the record puts a strength on the input side ({reached[0]} and others), and the "
                               f"family table this code puts names no path for {model_type or 'this family'}, so the "
                               "shard path cannot read which formula the run ran (issue #144, review round 3, issue "
                               "#508)")}
    left_outside = sorted(name for name in mapping if kind_of(name, moe_experts, model_type=model_type)
                          and not in_decoder(name))
    post_norm = model_type in POSTNORM_ARCHS
    # The same refusals as the whole-model path: a post-norm the family table does not name, or a Gemma 4 MoE layer
    # whose MLP side passes a norm of a sum, would be written without the correction (issue #380).
    # Only the text decoder is edited, so a vision or audio tower's norms do not decide the refusal (PR #418 review
    # round 3).
    held = sorted({marker for name in mapping for marker in POSTNORM_MARKERS
                   if f".{marker}." in name and in_decoder(name)})
    if not post_norm and held:
        return {"path": str(out), "streamed": False,
                "reason": f"the checkpoint holds {', '.join(held)}, a norm on the sublayer output, but the post-norm "
                          f"correction is not read for {model_type or 'this family'}, so the edit would leave the "
                          "direction in the update (issue #380)"}
    summed_layers = {decoder_layer_of(name, prefix) for name in mapping for marker in POSTNORM_SUM_MARKERS
                     if f".{marker}." in name and in_decoder(name)}
    # The family names which axis of a fused slice is its output side, as on the whole-model path (issue #261).
    side, side_named_by = fused_output_side([model_type])

    def layer_path_of(name: str) -> str:
        parts = name.split(".")
        return ".".join(parts[:parts.index("layers") + 2])

    # The gain each side reads through: the output side passes the norm the family names for that side, and the
    # input side passes the norm the module reads through, read from the names the checkpoint holds (issue #151,
    # #243, #508). The names here are the ones the checkpoint carries, so the write loop reads the vector from the
    # shard the same way the output side reads it (issue #151, review round 1).
    def input_gain_name(name: str) -> str | None:
        leaf = input_norm_name(model_type, layer_path_of(name), set(mapping))[0]
        return f"{layer_path_of(name)}.{leaf}.weight" if leaf else None

    gains = {name: (input_gain_name(name) if targets[name] == "attn_in"
                    else (gain_name(name, set(mapping), targets[name], model_type) if post_norm else None))
             for name in targets}
    input_bias_kept: dict[str, str] = {}
    # The input-side biases this path copied, named apart from the weights it wrote (issue #262, issue #508, review
    # round 1). A name the run read as the input side but that carries no strength is not read as edited.
    for name in sorted(mapping):
        if (target_has_input_side(edit_targets) and is_bias(name) and leaf_of(name) in active_in_suffixes
                and in_decoder(name) and any(v for _, _, _, i in passes for v in i.values())):
            input_bias_kept[name] = ("the input-side projection reads the columns of the weight, not the bias term "
                                     "the linear adds after them, so this path copied the bias as it is stored "
                                     "(issue #262, issue #508, review round 1)")

    by_shard: dict[str, list[str]] = {}
    for name, shard in mapping.items():
        by_shard.setdefault(shard, []).append(name)

    def alpha_of(name: str, attn: dict[int, float], mlp: dict[int, float], inp: dict[int, float]) -> float:
        kind = targets.get(name)
        if kind == "attn_in":
            return (inp or {}).get(_layer_index(name), 0.0)
        return ((attn if kind == "attn" else mlp).get(_layer_index(name), 0.0)) if kind else 0.0

    def passes_on(name: str) -> list[tuple[torch.Tensor, float]]:
        """The rows and the strength of each pass that reaches the tensor, in the order they are applied.

        The input side is read on the strength the record named for it, so a pass that put a strength there is
        written on that side, not on the output side (issue #144, review round 7, issue #508).
        """
        return [(r, alpha_of(name, a, m, i)) for r, a, m, i in passes if alpha_of(name, a, m, i) != 0.0]

    # The MLP side of a Gemma 4 MoE layer passes a norm of the dense MLP's and the experts' outputs summed, so an
    # edit that reaches it is refused; the attention side of the same layer is exact (issue #380, PR #418 review
    # round 1).
    reached = sorted(name for name, kind in targets.items()
                     if kind == "mlp" and decoder_layer_of(name, prefix) in summed_layers and passes_on(name))
    if reached:
        return {"path": str(out), "streamed": False,
                "reason": "the MLP side of a layer passes a norm of the dense MLP's and the experts' outputs summed "
                          f"({reached[0]} and others), so no single gain makes the projection exact (issue #380)"}

    def fused_weight_not_edited(weight: str) -> str | None:
        """Why the fused weight a `*_bias` belongs to is not edited, read from the header's shape, or None."""
        if weight not in mapping:
            return "the checkpoint holds no such weight"
        from safetensors import safe_open

        with safe_open(artifact / mapping[weight], framework="pt") as f:
            shape = list(f.get_slice(weight).get_shape())
        if len(shape) != 3:
            return f"the weight's shape {shape} is not a fused one"
        axis, note = expert_axis(torch.empty(shape, device="meta"), expert_count,
                                 expert_count_named_by or "the expert count config.json put")
        if axis is None:
            return note["read_as"]
        return fused_slice_output_mismatch([s for i, s in enumerate(shape) if i != axis], rows.shape[-1], side)

    from safetensors import safe_open

    gain_names = {g for g in gains.values() if g}
    gain_shards = sorted({mapping[g] for g in gain_names})
    retained: dict[str, torch.Tensor] = {}
    for shard in gain_shards:
        # Read only the small 1D gain vectors via safe_open instead of loading every full shard twice (issue #1077).
        with safe_open(artifact / shard, framework="pt") as reader:
            for name in by_shard[shard]:
                if name in gain_names:
                    retained[name] = reader.get_tensor(name)

    # The input-side classification is read before anything is written, so a module the reading refuses stops the
    # streamed export instead of leaving the artifact with a tensor the recorded edit wrote missing (issue #508,
    # review round 3). The width is checked here too: the whole-model path reads the input side only on projections
    # that read the residual width (issue #485), so a low-rank `q_b_proj` or `kv_b_proj` the checkpoint holds is not
    # read as part of the input side and is not put through a multiplication that cannot name its axis.
    input_entries: dict[str, dict] = {}
    for name in sorted(n for n in targets if targets[n] == "attn_in" and passes_on(n)):
        norm_name, path_read_from, state = input_norm_name(model_type, layer_path_of(name), set(mapping))
        held_norm = retained.get(gains.get(name))
        input_entries[name] = classify_input_path_from_names(
            model_type, layer_path_of(name), norm_name,
            held_norm.to(torch.bfloat16) if held_norm is not None else None, int(rows.shape[-1]), path_read_from,
            state)
    if input_gain_mode == "auto":
        refused = sorted(n for n, e in input_entries.items() if e["reading"] in ("centered", "unreadable"))
        if refused:
            return {"path": str(out), "streamed": False,
                    "reason": (f"the classification refused {refused[0]} ({input_entries[refused[0]]['read_as']}), "
                               "so the streamed artifact would hold a tensor the recorded edit did not write (issue "
                               "#508, review round 3)"),
                    "input_not_read": {k: input_entries[k]["read_as"] for k in refused},
                    "input_not_reached": {k: input_not_reached[k] for k in sorted(input_not_reached)},
                    "input_gain_mode": input_gain_mode}

    # The output side corrects by the post-norm gain (ridge-regularized oblique projection by default, issue #1402;
    # exact 1/g under post_norm_mode='exact', issue #975), so unusable gains are refused before anything is written.
    from .edit.input_gain import GAIN_CONDITION_LIMIT
    from .edit.weights import output_gain_read, post_norm_operator_metrics

    post_norm_mode, post_norm_ridge_factor, post_norm_max_condition = validate_post_norm_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )
    effective_max_cond = (
        float(GAIN_CONDITION_LIMIT) if (post_norm_mode == "clip" and post_norm_max_condition is None)
        else post_norm_max_condition
    )
    post_norm_gain: dict[str, dict] = {}
    for name in sorted(n for n in targets if targets[n] in ("attn", "mlp") and passes_on(n)):
        held_gain = retained.get(gains.get(name))
        if held_gain is None:
            continue
        with safe_open(artifact / mapping[name], framework="pt") as f:
            fused = len(f.get_slice(name).get_shape()) == 3
        if fused and fused_weight_not_edited(name) is not None:
            # A fused tensor the write loop leaves as stored is not divided by its gain (review round 3).
            continue
        eff_gain = norm_gain(held_gain.to(torch.bfloat16), model_type)
        read = output_gain_read(
            eff_gain,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=effective_max_cond,
        )
        post_norm_gain[name] = {
            "gain": gains.get(name),
            **{key: read[key] for key in ("min_abs", "max_abs", "rms", "condition", "over_condition_limit",
                                          "delta", "effective_amplification", "condition_capped", "mode")},
        }
        if not read["finite"]:
            return {"path": str(out), "streamed": False,
                    "reason": (f"the post-norm gain {gains.get(name)} that {name} passes through has "
                               "an entry that is not finite, so post-norm correction cannot be applied (issue #975)")}
        if post_norm_mode == "exact":
            if not read["divisible"]:
                return {"path": str(out), "streamed": False,
                        "reason": (f"the post-norm gain {gains.get(name)} that {name} passes through has "
                                   f"an entry {read['min_abs']} under the floor"
                                   ", so `1/g` is not a factor this code can name (issue #975)")}
        else:
            if not read["usable"]:
                return {"path": str(out), "streamed": False,
                        "reason": (f"the post-norm gain {gains.get(name)} that {name} passes through has "
                                   f"max_abs={read['max_abs']}, rms={read['rms']} under the floor, "
                                   f"so post-norm mode {post_norm_mode!r} cannot be applied (issue #975, #1402)")}
        op_left, op_proj, op_res = 0.0, 0.0, 0.0
        for r_pass, _ in passes_on(name):
            try:
                m_op = post_norm_operator_metrics(
                    r_pass.to(torch.float32), eff_gain.to(torch.float32),
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=effective_max_cond,
                )
            except ValueError as exc:
                return {"path": str(out), "streamed": False,
                        "reason": f"the post-norm gain {gains.get(name)} for {name}: {exc}"}
            op_left = max(op_left, m_op["left_norm"])
            op_proj = max(op_proj, m_op["projector_norm"])
            op_res = max(op_res, m_op["oblique_residual"])
        post_norm_gain[name]["left_norm"] = op_left
        post_norm_gain[name]["projector_norm"] = op_proj
        post_norm_gain[name]["oblique_residual"] = op_res

    # Nothing is written before the checks that can refuse the checkpoint, the input side's included, or any
    # filesystem safety check (output root symlink, source symlinks, nested custom-code resolution, destination
    # symlink components), so a refusal or rejection writes nothing to disk (issue #580, issue #1401).
    _assert_safe_out_root(out)
    weights = set(mapping.values())
    left_out = checkpoint_files_left_out(artifact, mapping, index_name)
    # The base's own card describes the base, and the hub shows a repo's README.md as its card, so a copied one
    # would be published as the edited model's card in place of the one publish writes (issue #391).
    card_left_out = sorted(p.name for p in artifact.iterdir() if p.is_file() and p.name in BASE_CARD_NAMES)
    extra_weight_suffixes = (*WEIGHT_SUFFIXES, ".pt", ".pth", ".gguf", ".onnx")
    allow_hub_blobs = _hf_snapshot_blobs_dir(artifact) is not None

    # Validate every top-level file and allowed subdirectory BEFORE writing any shard (#580, #1401).
    for dirpath, dirnames, filenames in os.walk(artifact, followlinks=False):
        base = Path(dirpath)
        at_root = base == artifact
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d.startswith(".") or d == "__pycache__":
                continue
            if at_root and d not in ALLOWED_ARTIFACT_SUBDIRS:
                continue
            sub = base / d
            if sub.is_symlink():
                raise ValueError(
                    f"source directory {sub.relative_to(artifact).as_posix()!r} is an unsafe symlink escaping "
                    f"{str(artifact)!r} (issue #1401)"
                )
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            full = base / fname
            rel = full.relative_to(artifact).as_posix()
            if rel in weights or rel in left_out or rel in card_left_out:
                continue
            if Path(rel).name in BASE_CARD_NAMES or ("/" in rel and rel.endswith(extra_weight_suffixes)):
                continue
            if full.is_symlink() and not _is_safe_artifact_entry(artifact, full, allow_hub_blobs=allow_hub_blobs):
                raise ValueError(
                    f"source file {rel!r} is an unsafe symlink escaping {str(artifact)!r} (issue #1401)"
                )

    # Resolve any custom-code `.py` modules (including nested packages such as `pkg/x.py`) declared by `auto_map`
    # across `config.json`, `tokenizer_config.json`, and processor configs so streaming export never drops custom
    # code while still excluding alternate checkpoint directories (`original/`, `metal/`, `onnx/`, `gguf/`) (#1401).
    from types import SimpleNamespace

    cfg_ns = SimpleNamespace(**shard_cfg) if isinstance(shard_cfg, dict) and shard_cfg else None
    custom_code_files = resolve_custom_code_files(artifact, config=cfg_ns, allow_hub=False)
    pre_copy_map: dict[str, Path] = {}
    for rel, src_path in _iter_artifact_files(
        artifact,
        allow_hub_blobs=allow_hub_blobs,
        allowed_subdirs=ALLOWED_ARTIFACT_SUBDIRS,
    ):
        if rel in weights or rel in left_out or rel in card_left_out:
            continue
        if Path(rel).name in BASE_CARD_NAMES or ("/" in rel and rel.endswith(extra_weight_suffixes)):
            continue
        pre_copy_map[rel] = src_path
    for rel, src_path in custom_code_files.items():
        if rel not in pre_copy_map and rel not in weights and rel not in left_out and rel not in card_left_out:
            pre_copy_map[rel] = src_path
    pre_copy_entries = sorted(pre_copy_map.items(), key=lambda item: item[0])

    # Pre-validate all destination paths BEFORE creating directories or writing any shard (#580, #1401).
    for shard in sorted(weights):
        _assert_safe_dst(out / shard, root=out)
    for rel, _ in pre_copy_entries:
        _assert_safe_dst(out / rel, root=out)

    out.mkdir(parents=True, exist_ok=True)
    read_shards: list[str] = []
    written: list[str] = []
    router_rows_written: dict[str, dict[str, list[int]]] = {}
    router_rows_skipped: list[dict] = []
    transplant_written: dict[str, dict[str, Any]] = {}
    transplant_skipped: list[dict] = []
    copied: list[str] = []
    experts_read: dict[str, dict] = {}
    experts_not_read: dict[str, str] = dict(per_expert_not_read)
    changed: dict[str, list[str]] = {}
    mixed: dict[str, dict] = {}
    # The input side is written on the path the classification read from the names the checkpoint holds, and a
    # module that reading refuses is named as not written rather than read as a projection that ran (issue #508).
    input_gain_written: dict[str, dict] = {}
    input_not_read: dict[str, str] = {}
    for shard in sorted(set(mapping.values())):
        held = by_shard[shard]
        # A router row the record names lives on a shard this path would otherwise copy, because the strengths do
        # not reach it. A shard that carries such a row is read and written, so the artifact is not read as the
        # copy the path made (issue #134, review round 7).
        router_names = {name for name in list(router_rows or {}) + list(router_entries or {}) if name in held}
        # The transplant wrote whole tensors, and the strengths cannot produce them, so a shard that carries such a
        # tensor is read and written too (issue #136, review round 3).
        transplant_names = {name for name in (transplant_tensors or {}) if name in held}
        if not any(passes_on(name) for name in held) and shard not in gain_shards and not router_names \
                and not transplant_names:
            copied.append(shard)
            continue
        read_shards.append(shard)
        stored = stored_dtypes(artifact, shard)
        tensors = load_file(artifact / shard)
        wrote: list[str] = []
        # The rows the intervention wrote are put back here, the way the whole-model path writes them. A parameter the
        # record names but this shard does not carry is named as not put back (issue #134, review round 7).
        for name in sorted(router_names):
            tensor = tensors[name]
            # A router that carries a bias names its entries on the bias parameter, so a name can appear in one
            # mapping and not the other. Reading the missing side as nothing put is not reading it as a row
            # (issue #134, review round 10).
            put = []
            for j, values in (router_rows or {}).get(name, {}).items():
                if int(j) >= int(tensor.shape[0]):
                    # The record named a row this tensor does not carry, so the export cannot put it back. It is
                    # named as skipped, not read as a row the write produced (issue #134, review round 14).
                    router_rows_skipped.append({"parameter": name, "row": int(j),
                                                "named_as": "the record named a row past the tensor this shard "
                                                           "carries"})
                    continue
                tensor[int(j)] = torch.tensor(values, dtype=tensor.dtype)
                put.append(int(j))
            put_entries = []
            for j, value in (router_entries or {}).get(name, {}).items():
                if int(j) >= int(tensor.shape[0]):
                    router_rows_skipped.append({"parameter": name, "entry": int(j),
                                                "named_as": "the record named an entry past the tensor this shard "
                                                           "carries"})
                    continue
                tensor[int(j)] = torch.tensor(float(value), dtype=tensor.dtype)
                put_entries.append(int(j))
            if put or put_entries:
                wrote.append(name)
                router_rows_written[name] = {"rows": put, "entries": put_entries}
        for name in sorted(held):
            if targets.get(name) is None or not passes_on(name):
                continue
            tensor = tensors[name].to(torch.bfloat16)
            # The post-norm gain is read for the output side only: the input side reads the gain the classification
            # put on the norm it named, and the write below does not take `gamma` (issue #144, issue #508).
            gamma = retained.get(gains.get(name))
            # The checkpoint holds the norm's stored weight; the gain the forward applies is read from it the way
            # the whole-model path reads it (issue #243): the weight in the bf16 the model is loaded in first, so a
            # float32 checkpoint does not hand this path a gain the loaded model does not apply (PR #304 review
            # round 2).
            gamma = norm_gain(gamma.to(torch.bfloat16), model_type) if gamma is not None else None
            if targets[name] == "attn_in":
                # The column projection the record names, read on the path the classification put (issue #508). The
                # path is read from the names the checkpoint holds, not from a forward this path cannot run, and a
                # record with no rule version is written with the formula issue #144 wrote.
                # The classification was read before the write loop, so a refused module stops the export there
                # rather than leaving this tensor as a copy the path made (issue #508, review round 3). The gain is
                # read from the norm's stored weight once, not from a `gamma` that already passed through
                # `norm_gain`: for the families whose gain is one plus the weight, reading it twice puts `2 + weight`
                # on the projection and writes a tensor the whole-model edit did not (issue #243, PR #304 review
                # round 2, issue #508 review round 2).
                entry = input_entries.get(name)
                if entry is None:
                    continue
                if input_gain_mode == "ignore":
                    # The record named `ignore`, or carries no rule version, so the streamed tensor is the one the
                    # formula issue #144 wrote. That formula reads no norm, so a centered path or a norm the
                    # checkpoint does not hold is still written here; the refusal belongs to `auto` (issue #508,
                    # review rounds 1 and 2).
                    entry["applied"] = False
                    ignore_reason = (
                        "the record carried no rule version"
                        if input_gain_rule != INPUT_GAIN_RULE
                        else "the record named the mode"
                    )
                    entry["read_as"] += (
                        f". The mode this path read from the record is `ignore` ({ignore_reason}), "
                        "so the streamed tensor is the one the formula "
                        "issue #144 wrote (issue #508, review round 1)"
                    )
                elif entry["reading"] in ("centered", "unreadable"):
                    input_not_read[name] = entry["read_as"]
                    continue
                new = tensor
                for r, alpha in passes_on(name):
                    new, _, _, _ = edit_one_tensor(new, r, alpha, None, norm_mode, side="in",
                                                   input_gain=(entry["gain"] if entry["applied"] else None))
                tensors[name] = new
                wrote.append(name)
                input_gain_written[name] = {"reading": entry["reading"], "read_from": entry["read_from"],
                                            "gain_min": entry["gain_min"], "gain_max": entry["gain_max"],
                                            "condition": entry["condition"], "applied": entry["applied"],
                                            "read_as": entry["read_as"]}
                continue
            if is_bias(name):
                # The bias takes `D^-1 (I - alpha r r^T) D b`, the projection the hook applies to the output it is
                # part of. A fused one holds a bias per expert on the axis the expert count names (issue #262).
                if name.split(".")[-1] == "bias":
                    # A module's bias. A fused `*_bias` is read per expert below, as the whole-model path reads it
                    # only with its weight and only as (experts, hidden) (PR #330 review round 2).
                    if tensor.dim() != 1:
                        experts_not_read[name] = f"the bias shape {list(tensor.shape)} is not one vector"
                        continue
                    # Each pass is put back into BF16, the dtype the whole-model path holds between stages.
                    for r, alpha in passes_on(name):
                        tensor = project_out_vector(
                            tensor, r, alpha, gamma,
                            post_norm_mode=post_norm_mode,
                            post_norm_ridge_factor=post_norm_ridge_factor,
                            post_norm_max_condition=post_norm_max_condition,
                        ).to(torch.bfloat16)
                    tensors[name] = tensor
                    wrote.append(name)
                    continue
                weight_reason = fused_weight_not_edited(name[:-len("_bias")])
                if weight_reason is not None:
                    # The whole-model path projects a fused bias only with the weight it belongs to, so a bias
                    # whose weight is left as read is left too (issue #262).
                    experts_not_read[name] = f"the weight it belongs to is not edited: {weight_reason}"
                    continue
                axes = [i for i, size in enumerate(tensor.shape) if expert_count is not None and size == expert_count]
                if tensor.dim() != 2 or len(axes) != 1 or tensor.shape[1 - axes[0]] != rows.shape[-1]:
                    experts_not_read[name] = (f"the bias shape {list(tensor.shape)} does not read as (experts, "
                                              f"{rows.shape[-1]} hidden) against the expert count "
                                              f"{expert_count}, so it is not written")
                    continue
                moved = torch.moveaxis(tensor, axes[0], 0).clone()
                for i in range(moved.shape[0]):
                    for r, alpha in passes_on(name):
                        moved[i] = project_out_vector(
                            moved[i], r, alpha, gamma,
                            post_norm_mode=post_norm_mode,
                            post_norm_ridge_factor=post_norm_ridge_factor,
                            post_norm_max_condition=post_norm_max_condition,
                        )
                tensors[name] = torch.moveaxis(moved, 0, axes[0]).contiguous()
                experts_read[name] = {"axis_named_by": f"the dim equal to the expert count {expert_count}",
                                      "experts": int(moved.shape[0]), "read_as": "a bias per expert"}
                wrote.append(name)
                continue
            if tensor.dim() == 3:
                # A fused tensor holds several experts in one tensor, so it is edited one slice per expert only
                # when the shape names the axis against the expert count config.json put. A shape that cannot
                # name the axis leaves the shard as it was read, and the tensor is named as not edited rather
                # than written under a picked axis (issue #132).
                axis, note = expert_axis(tensor, expert_count,
                                         (f"the shape the checkpoint holds against the expert count {expert_count_named_by}"
                                          if expert_count_named_by else
                                          "the shape the checkpoint holds against the expert count config.json put"))
                if axis is None:
                    experts_not_read[name] = note["read_as"]
                    continue
                mismatch = fused_slice_output_mismatch([s for i, s in enumerate(tensor.shape) if i != axis],
                                                       rows.shape[-1], side)
                if mismatch is not None:
                    experts_not_read[name] = mismatch
                    continue
                moved = torch.moveaxis(tensor, axis, 0)
                for i in range(moved.shape[0]):
                    # A slice stored output-last is read transposed, so the rows are its output side (issue #261).
                    piece = moved[i].T.contiguous() if side == "last" else moved[i]
                    # The rows are handed at the precision the projection computes in, as the whole-model
                    # path reads them; rounding them to the shard's storage dtype here would write a
                    # different number for the same basis (issue #299, review round 1, issue #151).
                    new = piece
                    for r, alpha in passes_on(name):
                        new, _, _, _ = edit_one_tensor(
                            new, r, alpha, gamma, norm_mode,
                            post_norm_mode=post_norm_mode,
                            post_norm_ridge_factor=post_norm_ridge_factor,
                            post_norm_max_condition=post_norm_max_condition,
                        )
                    moved[i].copy_(new.T if side == "last" else new)
                tensors[name] = torch.moveaxis(moved, 0, axis).contiguous()
                experts_read[name] = {"axis_named_by": note["named_by"], "experts": int(moved.shape[0]),
                                      "output_side": side, "output_side_named_by": side_named_by,
                                      "gain_read_on": ("the sublayer gain, read on the sum the router weights "
                                                       "scale, not on this expert alone" if gamma is not None
                                                       else "no gain: the architecture is pre-norm")}
                wrote.append(name)
                continue
            new = tensor
            for r, alpha in passes_on(name):
                new, _, _, _ = edit_one_tensor(
                    new, r, alpha, gamma, norm_mode,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                )
            tensors[name] = new
            wrote.append(name)
        # The recorded tensors are put back after the projection, because the record's tensor is the mean mixed
        # into the tensor as the intervention found it: putting it back before the projection would project the intervention's own
        # write a second time (issue #136, review round 3).
        for name in sorted(transplant_names):
            block = (transplant_tensors or {}).get(name) or {}
            axis = block.get("axis")
            tensor = tensors[name]
            put = []
            for expert, values in sorted((block.get("experts") or {}).items(), key=lambda item: int(item[0])):
                number = int(expert)
                if axis is not None and number >= int(tensor.shape[int(axis)]):
                    transplant_skipped.append({"parameter": name, "expert": number,
                                               "named_as": "the record named an expert past the axis the shape "
                                                          "names, so no slice of this tensor carries it"})
                    continue
                view = torch.moveaxis(tensor, int(axis), 0)[number] if axis is not None else tensor
                if int(view.numel()) != int(len(values)):
                    transplant_skipped.append({"parameter": name, "expert": number,
                                               "named_as": f"the record puts {len(values)} values, not the "
                                                          f"{int(view.numel())} the shape this shard carries"})
                    continue
                # The caller hands the values as a tensor read from the run's tensors file, or as the list a record
                # written before issue #469 holds (issue #469).
                value = torch.as_tensor(values).to(dtype=tensor.dtype)
                if block.get("fused_parameter"):
                    # A slice of a fused parameter put on the checkpoint's per-expert key: the key holds the slice
                    # as it is, or transposed. The shape decides which, and a shape neither way is not put back
                    # (issue #515).
                    shape = [int(d) for d in block.get("slice_shape") or []]
                    if len(shape) == 2 and shape[0] == shape[1]:
                        # A square slice fits the key both ways, and the shape cannot tell which one the checkpoint
                        # holds, so it is not put back rather than written in an orientation picked for it (issue
                        # #515, review round 1).
                        transplant_skipped.append({"parameter": name, "expert": number,
                                                   "fused_parameter": block["fused_parameter"],
                                                   "named_as": f"the slice the record names is square ({shape}), so "
                                                              "the shape cannot tell whether the key holds it as "
                                                              "the fused parameter does or transposed"})
                        continue
                    if [int(d) for d in view.shape] == shape:
                        value = value.reshape(shape)
                        orientation = "the slice as the fused parameter holds it"
                    elif len(shape) == 2 and [int(d) for d in view.shape] == shape[::-1]:
                        value = value.reshape(shape).T
                        orientation = "the slice transposed, the orientation the key holds"
                    else:
                        transplant_skipped.append({"parameter": name, "expert": number,
                                                   "fused_parameter": block["fused_parameter"],
                                                   "named_as": f"the slice the record names is {shape}, and the key "
                                                              f"holds {list(view.shape)}, which is neither that "
                                                              "shape nor its transpose"})
                        continue
                    block["orientation"] = orientation
                view[:] = value.reshape(view.shape)
                put.append(number)
            if put:
                wrote.append(name)
                transplant_written[name] = {"experts": put, "axis_named_by": block.get("axis_named_by")}
                if block.get("fused_parameter"):
                    transplant_written[name].update({"fused_parameter": block["fused_parameter"],
                                                     "orientation": block.get("orientation")})
        written.append(shard)
        if wrote:
            changed[shard] = wrote
        # Only the tensors that can be BF16 are converted. An integer or boolean buffer keeps its dtype, because a
        # value above BF16's exact range can change and a consumer that expects an integer would not read the same
        # tensor back (issue #151, PR #162 review round 2). Popping tensors as they are converted avoids holding
        # both the full pre-conversion shard and the converted shard in RAM simultaneously (issue #1077).
        to_save: dict[str, torch.Tensor] = {}
        kept_non_bf16 = False
        for k in sorted(held):
            t = tensors.pop(k)
            # Preserve untouched MTP and vision tower tensors in their original dtype so shard export never
            # downcasts FP32 MTP norms or vision weights that the edit did not touch (issue #1401).
            keep_dtype = k.startswith(("mtp.", "model.visual.", "visual."))
            if keep_dtype and t.is_floating_point() and t.dtype != torch.bfloat16:
                kept_non_bf16 = True
            to_save[k] = (t if (keep_dtype or not t.is_floating_point()) else t.to(torch.bfloat16)).contiguous()
        _assert_safe_dst(out / shard, root=out)
        save_file(to_save, out / shard)
        del to_save
        if any(d != "BF16" for d in stored.values()):
            written_note = (
                "bfloat16 for decoder floating tensors (mtp/visual kept in original dtype)"
                if kept_non_bf16
                else "bfloat16 for the floating tensors"
            )
            mixed[shard] = {"read_as": sorted(set(stored.values())), "written_as": written_note}
        del tensors

    copied_hashes: dict[str, str] = _copy_shards_parallel(artifact, out, copied, reflink=reflink)

    # The dtypes each weight shard holds as written, read back from the headers the output put. A copied shard
    # keeps the dtype its source stored, so a float32 source written through this path is BF16 where the run
    # read a shard and float32 where it copied one; the top-level dtype names that as mixed instead of letting
    # "bfloat16" stand for the whole output (issue #182).
    # A copied shard is not read before it is copied, so its header can be empty or malformed. That shard is named
    # as one whose dtype could not be read, and the artifact check that follows reports it, instead of the header
    # read raising before the export is checked and recorded (issue #182, PR #223 review round 1).
    dtypes_written: dict[str, list[str] | None] = {}
    dtypes_not_read: dict[str, str] = {}
    for shard in sorted(weights):
        try:
            dtypes_written[shard] = sorted(set(stored_dtypes(out, shard).values()))
        except Exception as exc:  # noqa: BLE001 - any header the reader cannot parse is named, not raised
            dtypes_written[shard] = None
            dtypes_not_read[shard] = f"{type(exc).__name__}: {exc}"
    floating_written = sorted({d for ds in dtypes_written.values() for d in (ds or []) if is_floating_dtype(d)})
    if not set(floating_written) <= {"BF16"}:
        dtype_named = "mixed"
    elif dtypes_not_read:
        # A shard whose header could not be read cannot be counted as BF16, so the output is not named as BF16.
        dtype_named = None
    else:
        dtype_named = "bfloat16"

    copied_files: list[str] = []
    for rel, src_path in pre_copy_entries:
        dst_path = out / rel
        # Re-validate destination components before creating parent directories or copying (#1401).
        _assert_safe_dst(dst_path, root=out)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        copied_hashes[rel] = _copy_and_hash(src_path, dst_path, reflink=reflink, dst_root=out)
        copied_files.append(rel)

    # Recompute `metadata.total_size` in the copied safetensors index when any rewritten shard changed tensor dtypes
    # so the index stays exact (supports both int and float `total_size` such as Qwen4's `113646523896.0`; #1401).
    if index_name and index_name.endswith(".json") and mixed and not dtypes_not_read and (out / index_name).is_file():
        try:
            idx_obj = json.loads((out / index_name).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            idx_obj = None
        orig_total = (idx_obj.get("metadata") or {}).get("total_size") if isinstance(idx_obj, dict) else None
        if isinstance(idx_obj, dict) and isinstance(orig_total, (int, float)) and not isinstance(orig_total, bool):
            _dtype_eb = {
                "F64": 8, "I64": 8, "U64": 8, "C64": 8,
                "F32": 4, "I32": 4, "U32": 4,
                "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
                "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1,
            }
            recomputed_total: int | None = 0
            try:
                for shard in sorted(weights):
                    with safe_open(out / shard, framework="pt") as rdr:
                        for tname in rdr.keys():
                            sl = rdr.get_slice(tname)
                            numel = 1
                            for d in sl.get_shape():
                                numel *= int(d)
                            dtype_key = str(sl.get_dtype()).upper()
                            if dtype_key not in _dtype_eb:
                                raise ValueError(
                                    f"unknown safetensors dtype {dtype_key!r} on {tname!r} while recomputing "
                                    "index total_size (issue #1401)"
                                )
                            assert recomputed_total is not None
                            recomputed_total += numel * _dtype_eb[dtype_key]
            except ValueError:
                raise
            except Exception:  # noqa: BLE001 - a corrupt copied shard header is reported by verify_artifact (#182)
                recomputed_total = None
            if recomputed_total is not None and float(recomputed_total) != float(orig_total):
                idx_obj["metadata"]["total_size"] = int(recomputed_total)
                (out / index_name).write_text(json.dumps(idx_obj, indent=2) + "\n", encoding="utf-8")
                copied_hashes[index_name] = _hash_file_sha256(out / index_name)

    over_post_norm = sorted(n for n, r in post_norm_gain.items() if r["over_condition_limit"])
    max_raw_cond = max((r["condition"] for r in post_norm_gain.values() if r["condition"] is not None), default=0.0)
    max_delta = max((r["delta"] for r in post_norm_gain.values() if r["delta"] is not None), default=0.0)
    max_eff_amp = max((r["effective_amplification"] for r in post_norm_gain.values()
                       if r["effective_amplification"] is not None), default=0.0)
    max_left_norm = max((r["left_norm"] for r in post_norm_gain.values() if r.get("left_norm") is not None), default=0.0)
    max_proj_norm = max((r["projector_norm"] for r in post_norm_gain.values()
                         if r.get("projector_norm") is not None), default=0.0)
    max_oblique_res = max((r["oblique_residual"] for r in post_norm_gain.values()
                           if r.get("oblique_residual") is not None), default=0.0)
    return {"path": str(out), "streamed": True, "method": "shard by shard",
            # the post-norm gains the output side corrected by, with raw condition, ridge delta, and amplification (#975, #1402)
            "post_norm_gain": {
                "mode": post_norm_mode,
                "ridge_factor": (post_norm_ridge_factor if post_norm_mode == "ridge" else None),
                "max_condition": effective_max_cond,
                "by_tensor": post_norm_gain,
                "condition_limit": GAIN_CONDITION_LIMIT,
                "over_condition_limit": over_post_norm,
                "max_raw_condition": max_raw_cond,
                "max_delta": max_delta,
                "max_effective_amplification": max_eff_amp,
                "max_left_norm": max_left_norm,
                "max_projector_norm": max_proj_norm,
                "max_oblique_residual": max_oblique_res,
            },
            "dtype": dtype_named,
            "floating_dtypes_written": floating_written,
            "shard_dtypes_written": dtypes_written,
            "shard_dtypes_not_read": dtypes_not_read,
            "norm_mode": norm_mode, "model_type": model_type,
            "index": index_name, "index_written": bool(index_name),
            "tensors_named_by_the_index": len(mapping),
            # The rows the intervention wrote are put back on the shard that carries them. A name the record put that this
            # path does not carry is named as not put back, so the artifact is not read as the intervention's edit
            # (issue #134, review round 7).
            "router_rows_written": {k: {"rows": sorted(v["rows"]), "entries": sorted(v["entries"])}
                                    for k, v in router_rows_written.items()},
            # A name the record put that no shard carries, on either side of the router: the weight rows and the
            # bias entries are read apart, and each name that could not be put back is named (issue #134, review
            # round 14).
            "router_rows_not_put_back": sorted(name for name in list(router_rows or {}) + list(router_entries or {})
                                               if name not in mapping),
            "router_rows_skipped": router_rows_skipped,
            # The tensors the transplant wrote are put back after the projection this path applies, because the
            # record's tensor is the mean mixed into the tensor as the intervention found it. A name the record put that no
            # shard carries, and an expert past the axis the record named, are named as not put back (issue #136,
            # review round 3).
            # A fused parameter put on the checkpoint's per-expert keys is named per key, with the fused name and
            # the orientation the key took (issue #515).
            "transplant_written": {k: {"experts": sorted(v["experts"]), "axis_named_by": v.get("axis_named_by"),
                                       **({"fused_parameter": v["fused_parameter"], "orientation": v["orientation"]}
                                          if v.get("fused_parameter") else {})}
                                   for k, v in transplant_written.items()},
            "transplant_not_put_back": sorted(name for name in (transplant_tensors or {}) if name not in mapping),
            "transplant_skipped": transplant_skipped,
            "tensors_the_edit_lands_on": sorted(targets),
            # The path each input-side tensor was read on, and the tensors the reading refused, so a streamed
            # artifact names the formula it ran (issue #508). A run that named no input side names no path.
            "input_gain_written": {k: input_gain_written[k] for k in sorted(input_gain_written)},
            "input_not_read": {k: input_not_read[k] for k in sorted(input_not_read)},
            # The names the input side reads as its own suffixes but that are not reached: the width the module
            # reads is not the residual width, so the whole-model path wrote nothing there (issue #485, issue #508,
            # review round 3).
            "input_not_reached": {k: input_not_reached[k] for k in sorted(input_not_reached)},
            "input_bias_kept": {k: input_bias_kept[k] for k in sorted(input_bias_kept)},
            # The mode this path wrote on, and what decided it: the record's own mode, or the formula issue #144
            # wrote for a record that carries no rule version (issue #508, review round 1).
            "input_gain_mode": input_gain_mode,
            "input_gain_mode_named_by": (
                "the mode the record put" if input_gain_block and input_gain_mode == (input_gain_block.get("mode") or
                                                                                      "auto")
                else "the record carried no rule version, so this path read the formula issue #144 wrote (issue "
                     "#508, review round 1)"),
            "input_gain_named_by": ("the classification this code read from the names the checkpoint holds, not from "
                                    "a forward this path cannot run (issue #508)"
                                    if input_gain_written or input_not_read
                                    else "the record named no input side, so no path was read (issue #508)"),
            # The decoder the edit reads, and the projections outside it (a vision tower, a layer past the layer
            # count) the edit does not write, as the whole-model path does not. Their dtype on write follows the
            # shard they sit in, named by `source_dtypes_mixed_on_write` (issue #260, PR #328 review round 1).
            "decoder_prefix": prefix,
            "decoder_layer_count": layer_count,
            "projections_outside_the_decoder": left_outside,
            "projections_outside_the_decoder_read_as": (
                "not edited; a shard the run read preserves untouched mtp.*/model.visual.*/visual.* tensors in their "
                "original dtype and writes other floating tensors in BF16, and a copied shard keeps its bytes"
            ),
            # The scope the record named, the fused tensors this path read as one tensor per expert, and the ones
            # the shape could not name. A tensor named here as not read was written as it was read, so a reader
            # cannot count it as an edited expert (issue #132).
            "moe_experts": moe_experts,
            "expert_count_named_by_config": int(expert_count) if expert_count is not None else None,
            # The key and the block the reading took the count from: the top block or the text block the config
            # put (issue #209).
            "expert_count_named_by": expert_count_named_by,
            "fused_tensors_read": {name: experts_read[name] for name in sorted(experts_read)},
            "fused_tensors_not_read": {name: experts_not_read[name] for name in sorted(experts_not_read)},
            "tensors_changed": changed,
            "shards_read": read_shards,
            "shards_written": sorted(written),
            "shards_copied_without_read": sorted(copied),
            "gains_held_across_shards": sorted(retained),
            "gains_read_from": {name: mapping[g] for name, g in sorted(gains.items()) if g},
            "gains_not_named_by_the_checkpoint": sorted(n for n in targets if post_norm and not gains.get(n)),
            "post_norm_correction": post_norm,
            "source_dtypes_mixed_on_write": mixed,
            "files_copied": copied_files,
            # The other checkpoint the dir held, which the edit did not read and the output does not carry
            # (issue #390).
            "checkpoint_files_left_out": left_out,
            # The base's card, which describes the base and is not copied (issue #391).
            "base_card_left_out": card_left_out,
            "sizes": {rel: full.stat().st_size for rel, full in _iter_artifact_files(out)},
            # Every file the export left, the copied config and tokenizer with the shards (issue #288).
            "hashes": artifact_hashes(out, precomputed=copied_hashes)}
