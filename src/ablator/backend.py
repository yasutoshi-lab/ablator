"""Backend choice and throughput tuning for evaluation generation (issue #125).

bf16 stays fixed on both paths. Quantization is not a cheaper reading of the same measurement: a level is the
same weights read through a different converter, so the run would compare a quantized arm against a BF16 arm
(docs/evaluation.md 7-A-3, memory rule). On a host where the model does not fit in VRAM the weight part is put in
RAM instead, and the record names the amount it was read with.

Splitting across cards is preferred over offload because the transfer is what makes the generation slow. vLLM
puts an equal share of the layers on each card it is given, so a share is only asked of a card that can hold it;
a card that cannot holds a different number of layers, which is the pipeline split, and the rest goes to RAM.

The number the run asks for is not the number it was read under. vLLM reads `gpu_memory_utilization` as a
fraction of the card's total memory and refuses to start when that much is not free, so the fraction is what the
card had free less a margin for the engine's own context, over its total, on the tightest card the engine is
given (issue #252). The
`cpu_offload_gb` is an amount per card, as vLLM reads it, and the RAM it takes on every card together is capped by
the RAM the environment could actually give (issue #253); both are recorded as the values
the load used (issue #83's reading of the memory cap).

Throughput decides the candidate. The fastest measured is the one the run adopts, not the biggest that fit: on
an offloaded model a bigger batch can be slower than a smaller one, because the transfer cost grows with it. A
candidate that failed is recorded as failed with the reason, and one failed candidate does not stop the others
(issue #50's reading of a level the run could not make). A candidate that was never run is not called a candidate
the tuner weighed.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

GIB = 2 ** 30
# The judge's own answer length: a single word. A candidate weighed at the run's generation budget is weighed on
# a workload the judge does not run, so the tuner can adopt a shape that is slower for the labels it actually
# answers (issue #125, PR #127 review round 11).
JUDGE_ANSWER_TOKENS = 8
# A card keeps headroom for activations; the same reading as the memory cap in provenance.py (issue #83).
HEADROOM_DIVISOR = 20


def special_token_note(counter: Callable | None, measured: bool) -> str:
    """What the record may claim about special tokens, read from the path that measured the length (issue #125).

    A character estimate does not count special tokens, and a run that measured no prompt length cannot claim a
    counting behaviour at all. A field that names a behaviour the run did not read contradicts the reading that
    decided the exclusions.
    """
    if not measured:
        return "no prompt length was measured, so no counting behaviour is claimed"
    if counter is None:
        return "not counted: the length was decided by the character estimate, which adds no special tokens"
    return "counted with the special tokens the engine tokenizes with"


def vllm_checkout() -> Path | None:
    """The checkout the vLLM here is an editable install of, or None for one installed from a wheel."""
    from importlib import metadata
    from urllib.parse import urlparse
    from urllib.request import url2pathname
    try:
        text = metadata.distribution("vllm").read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return None
    try:
        url = json.loads(text or "{}")
    except ValueError:
        return None
    if not isinstance(url, dict) or not (url.get("dir_info") or {}).get("editable"):
        return None
    parsed = urlparse(str(url.get("url") or ""))
    return Path(url2pathname(parsed.path)) if parsed.scheme == "file" else None


def vllm_unusable() -> str | None:
    """Why the vLLM path cannot be built here, or None, read from the environment the run executes in.

    A package that is importable is not a package that runs on this host's driver, so this answers whether the
    module is present and, for one `ablator vendor` compiled (issue #817), whether its build still fits: compiled
    against another torch or for other cards, its extension may fail to load or hold no kernels for these cards.
    What the import did is recorded, not what the tuner assumed.
    """
    if importlib.util.find_spec("vllm") is None:
        return "vllm is not importable in this environment"
    from ablator import vendor
    source = vllm_checkout()
    if source is None:
        return None  # a wheel: nothing here says what it was built for
    # A checkout under a vendor manifest that names it is one `ablator vendor` builds, stamped or not: a stamp it
    # took back (torch moved by a later install) leaves the editable install in place, and that build does not fit.
    try:
        named = source.name in vendor.read_manifest(source.parent / vendor.MANIFEST_NAME)
    except (OSError, ValueError):
        named = False
    if not named and not (source / vendor.STAMP_NAME).exists():
        return None  # a checkout ablator did not build
    why = vendor.check(source.parent, source.name)
    return None if why is None else f"the vLLM compiled in {source} does not fit this environment: {why}"


def vllm_available() -> bool:
    """Whether the vLLM path can be built here (``vllm_unusable`` names why not)."""
    return vllm_unusable() is None


def _why_no_vllm() -> str:
    return vllm_unusable() or "vllm is not importable in this environment"


def vllm_takes_offload_params() -> bool:
    """Whether the vLLM here names which weights `cpu_offload_gb` puts in RAM (`cpu_offload_params`, issue #778).

    A version without the field refuses the keyword, so a candidate names the targets only where the engine reads
    them; elsewhere the offload is the leading weights up to the amount, as before.
    """
    try:
        import dataclasses

        from vllm.engine.arg_utils import EngineArgs
    except (ImportError, RuntimeError, OSError):  # an engine that does not import here takes no targets
        return False
    return any(f.name == "cpu_offload_params" for f in dataclasses.fields(EngineArgs))


VLLM_CVEC_WORKER_EXTENSION = "ablator.edit.cvec_worker.AblatorCvecWorkerExtension"


def vllm_cvec_extension_args() -> list[str]:
    """Return CLI arguments to launch `vllm serve` with Ablator's in-memory `cvec` Worker Extension (issue #1195)."""
    return ["--worker-extension-cls", VLLM_CVEC_WORKER_EXTENSION]


def vllm_takes_flashinfer_autotune() -> bool | None:
    """Whether the installed vLLM exposes ``enable_flashinfer_autotune`` on ``EngineArgs`` (issue #921).

    Returns ``True`` when vLLM is importable and supports ``enable_flashinfer_autotune``, ``False`` when an older
    installed vLLM lacks the field (so callers must not pass the unsupported keyword/CLI flag), and ``None`` when
    vLLM is not importable in the current environment (e.g. dry-run or external ``--vllm-bin``).
    """
    try:
        import dataclasses

        from vllm.engine.arg_utils import EngineArgs
    except (ImportError, RuntimeError, OSError):
        return None
    return any(f.name == "enable_flashinfer_autotune" for f in dataclasses.fields(EngineArgs))


def vllm_takes_prompt_tokens_details() -> bool | None:
    """Whether the installed vLLM exposes ``enable_prompt_tokens_details`` (issue #1403).

    Checks ``EngineArgs`` and vLLM's OpenAI/common CLI argument modules (supporting both vLLM 0.33+
    ``vllm.entrypoints.common.cli_args`` and older ``vllm.entrypoints.openai.cli_args``); returns ``None``
    when vLLM is not importable in the current environment.
    """
    if importlib.util.find_spec("vllm") is None:
        return None
    try:
        import dataclasses

        from vllm.engine.arg_utils import EngineArgs

        if any(f.name == "enable_prompt_tokens_details" for f in dataclasses.fields(EngineArgs)):
            return True
    except (ImportError, RuntimeError, OSError):
        return None
    import inspect

    inspected_any = False
    for mod_name in (
        "vllm.entrypoints.common.cli_args",
        "vllm.entrypoints.openai.cli_args",
        "vllm.entrypoints.openai.api_server",
    ):
        try:
            mod = importlib.import_module(mod_name)
            src = inspect.getsource(mod)
        except (ImportError, RuntimeError, OSError, TypeError):
            continue
        inspected_any = True
        if "enable-prompt-tokens-details" in src or "enable_prompt_tokens_details" in src:
            return True
    return False if inspected_any else None


def _package_present(package_name: str) -> bool:
    """Return True if ``package_name`` is loaded in ``sys.modules`` or discoverable via top-level ``find_spec``."""
    if package_name in sys.modules:
        return sys.modules[package_name] is not None
    try:
        return importlib.util.find_spec(package_name) is not None
    except Exception:  # noqa: BLE001 - broken optional engine finder must never crash capability probe
        return False


def _package_search_roots(package_name: str) -> list[Path]:
    """Return filesystem search roots for top-level ``package_name`` without importing it."""
    roots: list[Path] = []
    loaded = sys.modules.get(package_name)
    if loaded is not None:
        pkg_path = getattr(loaded, "__path__", None)
        if pkg_path is not None:
            for entry in pkg_path:
                p = Path(entry)
                if p.is_dir():
                    roots.append(p)
        pkg_file = getattr(loaded, "__file__", None)
        if isinstance(pkg_file, str) and Path(pkg_file).is_file():
            parent = Path(pkg_file).parent
            if parent not in roots:
                roots.append(parent)
        return roots
    try:
        spec = importlib.util.find_spec(package_name)
    except Exception:  # noqa: BLE001 - broken optional engine finder must never crash capability probe
        return []
    if spec is None:
        return []
    locs = getattr(spec, "submodule_search_locations", None)
    if locs:
        for entry in locs:
            p = Path(entry)
            if p.is_dir():
                roots.append(p)
    else:
        origin = getattr(spec, "origin", None)
        if isinstance(origin, str) and Path(origin).is_file():
            roots.append(Path(origin).parent)
    return roots


def _locate_submodule_source_file(package_name: str, roots: list[Path], mod_name: str) -> Path | None:
    """Resolve a dotted submodule's ``.py`` path purely via filesystem traversal (zero imports)."""
    prefix = package_name + "."
    if not mod_name.startswith(prefix):
        return None
    parts = mod_name[len(prefix):].split(".")
    for root in roots:
        py_file = root.joinpath(*parts[:-1], f"{parts[-1]}.py")
        if py_file.is_file():
            return py_file
        pkg_init = root.joinpath(*parts, "__init__.py")
        if pkg_init.is_file():
            return pkg_init
    return None


def _probe_serving_capability(
    package_name: str,
    *,
    args_module: str,
    args_class: str,
    field_names: tuple[str, ...],
    module_names: tuple[str, ...],
    symbol_markers: tuple[str, ...],
) -> bool | None:
    """Non-intrusively probe whether an installed serving engine (vLLM / SGLang) exposes a capability (#1418).

    Returns ``None`` when the engine package is not installed (or cannot be inspected cleanly), ``True`` when
    any expected field or symbol marker is found, and ``False`` when the engine is installed and inspected
    without exposing the capability. Never imports parent packages or submodules (resolving ``.py`` files
    directly from top-level ``submodule_search_locations``), and catches any probe error safely.
    """
    try:
        if not _package_present(package_name):
            return None

        import dataclasses
        import inspect

        all_markers = tuple(dict.fromkeys((*field_names, *symbol_markers)))
        marker_re = re.compile(r"\b(?:" + "|".join(re.escape(m) for m in all_markers) + r")\b")
        field_set = set(field_names)
        marker_set = set(all_markers)
        roots = _package_search_roots(package_name)
        inspected_any = False

        def _inspect_loaded_module(mod: Any, *, check_dataclass_name: str | None = None) -> bool:
            nonlocal inspected_any
            if mod is None:
                return False
            inspected_any = True
            if check_dataclass_name is not None:
                cls = getattr(mod, check_dataclass_name, None)
                if cls is not None:
                    if dataclasses.is_dataclass(cls) and any(f.name in field_set for f in dataclasses.fields(cls)):
                        return True
                    for fname in field_names:
                        if hasattr(cls, fname):
                            return True
            if any(attr in marker_set for attr in dir(mod)):
                return True
            try:
                src = inspect.getsource(mod)
            except Exception:  # noqa: BLE001 - arbitrary synthetic/extension modules may reject getsource
                src = ""
            return bool(src and marker_re.search(src))

        def _inspect_module_name(mod_name: str, *, check_dataclass_name: str | None = None) -> bool:
            nonlocal inspected_any
            if mod_name in sys.modules:
                return _inspect_loaded_module(sys.modules[mod_name], check_dataclass_name=check_dataclass_name)
            src_path = _locate_submodule_source_file(package_name, roots, mod_name)
            if src_path is None:
                return False
            inspected_any = True
            try:
                text = src_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                return False
            return bool(marker_re.search(text))

        if _inspect_module_name(args_module, check_dataclass_name=args_class):
            return True
        for mod_name in module_names:
            if _inspect_module_name(mod_name):
                return True
        return False if inspected_any else None
    except Exception:  # noqa: BLE001 - optional serving engine probes must fail safe to None
        return None


def vllm_supports_gvr_topk() -> bool | None:
    """Detect whether installed vLLM exposes Self-Sampling GVR exact Top-K kernel support (issue #1418)."""
    return _probe_serving_capability(
        "vllm",
        args_module="vllm.engine.arg_utils",
        args_class="EngineArgs",
        field_names=("enable_gvr_topk", "gvr_topk", "use_gvr_topk"),
        module_names=(
            "vllm._custom_ops",
            "vllm.attention.ops.gvr_topk",
            "vllm.v1.attention.ops.gvr_topk",
            "vllm.v1.attention.backends.sparse",
        ),
        symbol_markers=("gvr_topk", "self_sampling_gvr", "gvr_sparse_topk", "gvr_top_k", "enable_gvr_topk"),
    )


def sglang_supports_gvr_topk() -> bool | None:
    """Detect whether installed SGLang exposes Self-Sampling GVR exact Top-K kernel support (issue #1418)."""
    return _probe_serving_capability(
        "sglang",
        args_module="sglang.srt.server_args",
        args_class="ServerArgs",
        field_names=("enable_gvr_topk", "gvr_topk", "use_gvr_topk"),
        module_names=(
            "sglang.srt.layers.attention.gvr_topk",
            "sglang.srt.layers.attention.sparse_attn",
            "sglang.srt.layers.attention.nsa_backend",
        ),
        symbol_markers=("gvr_topk", "self_sampling_gvr", "gvr_sparse_topk", "gvr_top_k", "enable_gvr_topk"),
    )


def vllm_supports_qsa_gdn_rollback() -> bool | None:
    """Detect whether installed vLLM exposes QSA / GDN transactional state rollback support (issue #1418).

    Tracks upstream support for OVERTONE Prop. 1-style GDN identity transition ``(k, v, gamma, beta) = 0``
    plus transactional recurrent-state rollback without enabling OVERTONE itself.
    """
    return _probe_serving_capability(
        "vllm",
        args_module="vllm.engine.arg_utils",
        args_class="EngineArgs",
        field_names=("enable_gdn_spec_rollback", "gdn_transactional_rollback", "qsa_spec_rollback"),
        module_names=(
            "vllm.v1.spec_decode.eagle",
            "vllm.v1.worker.gpu_model_runner",
            "vllm.model_executor.layers.mamba.gated_delta_net",
            "vllm.model_executor.layers.mamba.mamba_mixer2",
        ),
        symbol_markers=(
            "gdn_transactional_rollback",
            "qsa_spec_rollback",
            "transactional_state_rollback",
            "gdn_identity_transition",
            "enable_gdn_spec_rollback",
        ),
    )


def sglang_supports_qsa_gdn_rollback() -> bool | None:
    """Detect whether installed SGLang exposes QSA / GDN transactional state rollback support (issue #1418)."""
    return _probe_serving_capability(
        "sglang",
        args_module="sglang.srt.server_args",
        args_class="ServerArgs",
        field_names=("enable_gdn_spec_rollback", "gdn_transactional_rollback", "qsa_spec_rollback"),
        module_names=(
            "sglang.srt.speculative.spec_info",
            "sglang.srt.mem_cache.mamba_radix_cache",
            "sglang.srt.layers.attention.gated_delta_net",
        ),
        symbol_markers=(
            "gdn_transactional_rollback",
            "qsa_spec_rollback",
            "transactional_state_rollback",
            "gdn_identity_transition",
            "enable_gdn_spec_rollback",
        ),
    )


def vllm_supports_kimi_k3_projected_input() -> bool | None:
    """Detect whether installed vLLM exposes Kimi K3 projected-input reconstruction support (issue #1418)."""
    return _probe_serving_capability(
        "vllm",
        args_module="vllm.engine.arg_utils",
        args_class="EngineArgs",
        field_names=("enable_projected_input_reconstruction", "kimi_k3_projected_input"),
        module_names=(
            "vllm.model_executor.models.kimi_k3",
            "vllm.model_executor.models.kimi_k2",
            "vllm.model_executor.models.deepseek_v2",
        ),
        symbol_markers=(
            "projected_input_reconstruct",
            "reconstruct_projected_input",
            "enable_projected_input_reconstruction",
            "kimi_k3_projected_input",
            "KimiK3ForCausalLM",
        ),
    )


def sglang_supports_kimi_k3_projected_input() -> bool | None:
    """Detect whether installed SGLang exposes Kimi K3 projected-input reconstruction support (issue #1418)."""
    return _probe_serving_capability(
        "sglang",
        args_module="sglang.srt.server_args",
        args_class="ServerArgs",
        field_names=("enable_projected_input_reconstruction", "kimi_k3_projected_input"),
        module_names=(
            "sglang.srt.models.kimi_k3",
            "sglang.srt.models.kimi_k2",
            "sglang.srt.models.deepseek_v2",
        ),
        symbol_markers=(
            "projected_input_reconstruct",
            "reconstruct_projected_input",
            "enable_projected_input_reconstruction",
            "kimi_k3_projected_input",
            "KimiK3ForCausalLM",
        ),
    )


def detect_serving_speculative_capabilities() -> dict[str, Any]:
    """Summarize vLLM and SGLang runtime support for GVR Top-K, QSA/GDN rollback, and Kimi K3 (#1418)."""
    from .speculative_decode import GDN_IDENTITY_ROLLBACK_CONTRACT

    return {
        "vllm": {
            "installed": _package_present("vllm"),
            "gvr_topk": vllm_supports_gvr_topk(),
            "qsa_gdn_rollback": vllm_supports_qsa_gdn_rollback(),
            "kimi_k3_projected_input": vllm_supports_kimi_k3_projected_input(),
        },
        "sglang": {
            "installed": _package_present("sglang"),
            "gvr_topk": sglang_supports_gvr_topk(),
            "qsa_gdn_rollback": sglang_supports_qsa_gdn_rollback(),
            "kimi_k3_projected_input": sglang_supports_kimi_k3_projected_input(),
        },
        "gdn_rollback_design_contract": dict(GDN_IDENTITY_ROLLBACK_CONTRACT),
    }


def headroom_bytes(total: int) -> int:
    return max(total // HEADROOM_DIVISOR, 0)


def hardware_snapshot(read: Callable[[int], tuple[int, int]] | None = None,
                     ram: Callable[[], int] | None = None,
                     clock: Callable[[], float] | None = None,
                     count: Callable[[], int] | None = None) -> dict[str, Any]:
    """What the cards have left at the moment the run asks, and what RAM the kernel can give.

    `read(idx)` answers free and total for one card. Free is read per card, so a number named for card 0 is not
    handed to card 1: a second load on the same card gets a smaller number than a card that is free (issue #83).
    The snapshot is not a property of the machine over the run: it is the state at the instant it was read, so the
    record carries the clock it was read on and says the number can be different at the next load.
    """
    import torch

    clock = clock or time.monotonic
    read = read or (lambda idx: torch.cuda.mem_get_info(idx))
    ram = ram or available_ram_bytes
    count = count or (lambda: torch.cuda.device_count())
    cards = []
    for idx in range(count()):
        free, total = read(idx)
        cards.append({"index": idx, "free_bytes": int(free), "total_bytes": int(total),
                      "headroom_bytes": headroom_bytes(int(total))})
    return {"gpus": cards, "ram_available_bytes": int(ram()), "read_at": clock(),
            "clock": "monotonic", "device_count": len(cards)}


def available_ram_bytes() -> int:
    """MemAvailable from the kernel, not the total the machine has."""
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            values[key.strip()] = int(rest.split()[0]) * 1024
        return values.get("MemAvailable", 0)
    except OSError:
        return 0


def cache_dir(source: str | Path, revision: str | None = None) -> tuple[Path | None, str]:
    """The snapshot a repository id resolves to in the cache this environment reads (issue #125).

    A repository id is not a directory on disk, so the size cannot be read from the path the caller named. The
    cache is named by `HF_HUB_CACHE` or `HF_HOME`; a run that reads a model through an id still reads the same
    shards the cache holds. When nothing is cached, the size is not called known.

    A revision named as a commit hash is cached directly under `snapshots/<hash>`, and a branch name is cached as
    a ref that names the hash. Both are read as the revision the loader resolved. A cache that holds several
    snapshots is not read by picking the name that sorts first: that can be another revision's weights, and the
    size the record calls measured would be a size the run never loaded (issue #125, PR #127 review round 3). A
    revision that cannot be resolved is named as unresolved, and the run does not call a number it did not read.
    """
    path = Path(source)
    # A single weights file can be named directly, and it is not a repository id, so the cache is not consulted
    # for it (issue #125, PR #127 review round 4).
    if path.is_dir():
        return path, "the directory the caller named"
    if path.is_file() and path.suffix == ".safetensors":
        return path, "the file the caller named"
    env = os.environ.get("HF_HUB_CACHE") or (Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub")
    root = Path(env).expanduser() / f"models--{str(source).replace('/', '--')}"
    if not root.is_dir():
        return None, "nothing cached for this repository"
    if revision:
        named = revision.strip()
        ref = root / "refs" / named
        if ref.is_file():
            named = ref.read_text(encoding="utf-8").strip()
        snap = root / "snapshots" / named
        return (snap, f"the snapshot the revision {revision} resolves to") if snap.is_dir() else (
            None, f"the cache holds no snapshot for the revision {revision}")
    ref = root / "refs" / "main"
    if ref.is_file():
        snap = root / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if snap.is_dir():
            return snap, "the ref the cache holds for main"
    snaps = sorted((root / "snapshots").glob("*")) if (root / "snapshots").is_dir() else []
    if len(snaps) == 1:
        return snaps[0], "the only snapshot the cache holds"
    return None, "the cache holds several snapshots and no ref names one"


def weights_bytes(source: str | Path, revision: str | None = None) -> tuple[int | None, str]:
    """The weight size on disk, or an estimate when nothing is on disk.

    A safetensors index names the size of each shard, so the sum is the size the load reads. When the model is a
    remote id nothing is on disk, so the size is read from the cache the loader resolves to, and when the cache
    holds nothing the size is estimated from the parameter count and bf16's 2 bytes. The record says which of the
    three the number came from: an estimate is not a measurement, so a candidate decided on it is a candidate the
    tuner weighed against a number the environment did not confirm (issue #125).
    """
    path, resolved_from = cache_dir(source, revision)
    if path is None:
        return None, f"no size named ({resolved_from})"
    index = path / "model.safetensors.index.json"
    indexed = path.is_dir() and index.is_file()
    single = path / "model.safetensors"
    if indexed:
        size, how = _indexed_size(path, index, resolved_from)
        # Transformers reads the single file when it is there and vLLM reads the shards the index names, so a single
        # file beside an index is sized too, and the larger of the two is the one the plan weighs: it holds the load
        # whichever loader reads the directory (PR #793 review rounds 1 and 2).
        single_size = _bf16_bytes([single]) if path.is_dir() and single.is_file() else None
        if single_size is not None and (size is None or single_size != size):
            if size is None or single_size > size:
                return single_size, (f"measured from the tensor shapes model.safetensors names, at bf16's 2 bytes, "
                                     f"the larger of it and the index beside it ({how if size is not None else 'which could not be sized'}), "
                                     f"read through {resolved_from}")
            return size, f"{how}; the larger of it and the model.safetensors beside it ({single_size} bytes at bf16)"
        if size is not None:
            return size, how
    # An index that named shards it could not size leaves the shards on disk unread: a set from an older save is not
    # the files the index names (PR #793 review round 1), so the size is the config's estimate.
    if path.is_dir() and not indexed:
        # A directory with no index (a small model, or an artifact saved as one file) still holds the weights on
        # disk, so they are read there instead of estimated from the config's shape (issue #410). Only the names
        # transformers writes for the base checkpoint are read: an adapter or another file beside it is not the
        # model the load reads (PR #450 review round 2). A snapshot can hold some of its shards before the index
        # is cached; shards named `-0000k-of-0000n` say how many there are, so a set with one missing is left to
        # the estimate instead of being recorded as a measurement the load would contradict (PR #450 review
        # round 1).
        # The single file is the checkpoint the loader picks when it is there, so shards left beside it from an
        # older save are not added to it (PR #450 review round 3).
        single = path / "model.safetensors"
        shards = ([single] if single.is_file() else
                  sorted(f for f in path.glob("*.safetensors")
                         if f.is_file() and re.fullmatch(r"model-\d+-of-\d+\.safetensors", f.name)))
        if shards and _shard_set_complete(shards):
            size = _bf16_bytes(shards)
            if size is not None:
                return size, (f"measured from the tensor shapes the safetensors headers name, at bf16's 2 bytes, "
                              f"read through {resolved_from}")
    if path.suffix == ".safetensors" and path.is_file():
        return path.stat().st_size, f"measured from the file on disk, read through {resolved_from}"
    config = path / "config.json" if path.is_dir() else None
    if config is not None and config.is_file():
        named = json_loads(config) or {}
        if named.get("num_parameters"):
            return int(named["num_parameters"]) * 2, f"the count the config names, not measured ({resolved_from})"
        params, basis = params_estimate(named)
        if params:
            # The record names what the estimate counted, so a size read from the shape is not taken for the count
            # a checkpoint carries (issue #188).
            return int(params) * 2, f"{basis}, not measured ({resolved_from})"
    return None, f"no size named ({resolved_from})"


def _indexed_size(path: Path, index: Path, resolved_from: str) -> tuple[int | None, str]:
    """The size of the shards a safetensors index names, at the bf16 the load reads, or None and why (issue #720).

    Only the shards the index names are read: an adapter or a file from an older save beside them is not the model
    the load reads. The index's `total_size` is the bytes as saved, twice the load for a float32 checkpoint, so it
    is read only when the shards cannot be, and the record says so.
    """
    try:
        named = json_loads(index) or {}
    except (ValueError, OSError):
        named = {}
    weight_map = named.get("weight_map") if isinstance(named.get("weight_map"), dict) else {}
    shards = sorted({path / str(name) for name in weight_map.values()})
    have_all = bool(shards) and all(f.is_file() for f in shards)
    size = _bf16_bytes(shards) if have_all else None
    if size is not None:
        return size, (f"measured from the tensor shapes the headers of the shards the index names, at bf16's 2 "
                      f"bytes, read through {resolved_from}")
    total = (named.get("metadata") or {}).get("total_size") if isinstance(named.get("metadata"), dict) else None
    # A total that is not a whole number is not a size; the call goes on to the estimate (PR #793 review round 3).
    try:
        total = int(total) if total is not None and not isinstance(total, bool) else None
    except (TypeError, ValueError):
        total = None
    if total:
        why = ("the index names no shard" if not shards else
               "some shards the index names are not on disk" if not have_all else
               "the shard headers could not be read")
        return int(total), (f"the shard index's total_size, the bytes as saved rather than at the bf16 the load "
                            f"reads ({why}), read through {resolved_from}")
    if have_all:
        return sum(f.stat().st_size for f in shards), (
            f"measured from the files the index names on disk, as saved, read through {resolved_from}")
    return None, "the index names no shard it can size"


# The name segment a mixture-of-experts checkpoint puts its routed experts under, and the one vLLM's own parameter
# names carry (`mlp.experts.w13_weight`); a shared expert is `shared_expert`, another segment, and stays on the card.
EXPERT_SEGMENT = "experts"


def expert_bytes(source: str | Path, revision: str | None = None) -> tuple[int | None, int | None, str]:
    """The bf16 bytes of the routed experts and of the largest layer's experts, read from the safetensors headers of
    the checkpoint the load reads, or None and why (issue #778).

    When the offload is only the experts, a token reads the experts it was routed to over the bus and every other
    weight from the card. On Qwen3.6-35B-A3B at 34 GiB of offload on one RTX A6000 that doubled the rate one stream
    read, against an offload of the leading weights (9.06 to 18.88 tokens a second, issue #763). The offload can
    be only the experts when they are at least the amount the card cannot hold, so their size is what is read.
    vLLM fuses a layer's experts into whole parameters and offloads a parameter whole once it starts one, so the
    RAM the offload takes can pass the amount by up to one layer's experts; that layer is read too.
    """
    path, resolved_from = cache_dir(source, revision)
    if path is None or not path.is_dir():
        return None, None, f"no checkpoint on disk ({resolved_from})"
    index = path / "model.safetensors.index.json"
    single = path / "model.safetensors"
    if index.is_file():
        try:
            weight_map = (json_loads(index) or {}).get("weight_map") or {}
        except (ValueError, OSError):
            weight_map = {}
        shards = sorted({path / str(name) for name in weight_map.values()}) if isinstance(weight_map, dict) else []
    else:
        # The files the loader reads without an index: the single file when it is there, else a complete set of
        # `model-0000k-of-0000n` shards, as weights_bytes reads them (issue #778, review round 2).
        shards = ([single] if single.is_file() else
                  sorted(f for f in path.glob("*.safetensors")
                         if f.is_file() and re.fullmatch(r"model-\d+-of-\d+\.safetensors", f.name)))
        if shards and shards != [single] and not _shard_set_complete(shards):
            shards = []
    if not shards or not all(f.is_file() for f in shards):
        return None, None, f"the shards the checkpoint names are not all on disk ({resolved_from})"
    per_layer: dict[str, int] = {}

    def expert(name: str) -> bool:
        parts = name.split(".")
        return EXPERT_SEGMENT in parts

    def layer_of(name: str) -> str:
        # the name up to the expert segment: every tensor of one layer's experts shares it
        parts = name.split(".")
        return ".".join(parts[:parts.index(EXPERT_SEGMENT)])

    size = _bf16_bytes(shards, expert, per_layer, layer_of)
    if size is None:
        return None, None, f"the shard headers could not be read ({resolved_from})"
    return size, max(per_layer.values(), default=0), (
        f"the tensors under a `{EXPERT_SEGMENT}` name segment, at bf16's 2 bytes, read from the shard headers "
        f"through {resolved_from}")


# The largest header the safetensors format reads (its own limit is 100 MB), so a length past it is not a header.
SAFETENSORS_HEADER_LIMIT = 100_000_000


def _bf16_bytes(files: list[Path], counts: Callable[[str], bool] | None = None,
                per_group: dict[str, int] | None = None, group_of: Callable[[str], str] | None = None) -> int | None:
    """The bytes the tensors in these safetensors files take at bf16, read from their headers (PR #450 review round
    2).

    The load is bf16 whatever the checkpoint stored, so an fp32 file's size is twice what the card holds. The
    header names every tensor's shape, so the count is read there instead of from the file size. A header that
    cannot be read answers None, and the caller keeps the estimate.
    """
    total = 0
    try:
        for f in files:
            # A Git LFS pointer or a broken file can name any length in its first 8 bytes, so the length is checked
            # against the file before it is read (PR #450 review round 3).
            with open(f, "rb") as handle:
                (length,) = struct.unpack("<Q", handle.read(8))
                if length > min(f.stat().st_size - 8, SAFETENSORS_HEADER_LIMIT):
                    return None
                header = json.loads(handle.read(length))
            for name, entry in header.items():
                if name == "__metadata__" or (counts is not None and not counts(name)):
                    continue
                size = math.prod(entry["shape"]) * 2
                total += size
                if per_group is not None and group_of is not None:
                    key = group_of(name)
                    per_group[key] = per_group.get(key, 0) + size
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error):
        return None
    return total


def _shard_set_complete(files: list[Path]) -> bool:
    """Whether the `-0000k-of-0000n.safetensors` shards present are every shard their names count (PR #450 review
    round 1). Files not named that way say nothing about a count, so they do not make the set incomplete."""
    seen: dict[int, set[int]] = {}
    for f in files:
        match = re.search(r"-(\d+)-of-(\d+)\.safetensors$", f.name)
        if match:
            seen.setdefault(int(match.group(2)), set()).add(int(match.group(1)))
    return all(present == set(range(1, total + 1)) for total, present in seen.items())


def json_loads(path: Path) -> dict | None:
    import json

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def estimate_params(config: dict) -> int | None:
    """A parameter count from the shape the config names, when the config carries no count itself."""
    return params_estimate(config)[0]


# The families whose MLP is an up and a down projection with no gate.
NON_GATED_MLP_TYPES = ("opt", "gpt2", "gpt_neox", "gptj", "gpt_bigcode", "bloom", "falcon", "mpt", "phi",
                       "codegen", "bert", "roberta")


def params_estimate(config: dict) -> tuple[int | None, str | None]:
    """A parameter count from the shape the config names, and what the count was read from (issue #188).

    Each layer is read as attention (the query, key, value and output projections at the head counts the config
    names) plus its MLP: a dense MLP of three projections at `intermediate_size`, or, on a layer the config makes
    sparse, every routed expert at the expert width, the router, and the shared experts. The embedding is counted
    once more when the output head is not tied to it. A count of `hidden * hidden * 4` per layer read a 30B MoE as
    about 1B, so every candidate the derive built was one the weights do not fit.
    """
    from .edit.weights import config_blocks, layer_count_from

    def read(*keys):
        for _where, block in config_blocks(config):
            for key in keys:
                value = block.get(key) if isinstance(block, dict) else getattr(block, key, None)
                if value is not None:
                    return value
        return None

    layers, _ = layer_count_from(config)
    hidden = read("hidden_size", "d_model")
    if not layers or not hidden:
        return None, None
    layers, hidden = int(layers), int(hidden)
    heads = read("num_attention_heads")
    if heads:
        head_dim = int(read("head_dim") or hidden // int(heads))
        kv_heads = int(read("num_key_value_heads") or heads)
        attention = hidden * head_dim * (2 * int(heads) + 2 * kv_heads)
        attention_read = "the head counts"
    else:
        attention = hidden * hidden * 4
        attention_read = "four hidden-square projections (no head count named)"
    inter = read("intermediate_size", "ffn_dim")
    # A gated MLP (Llama, Qwen, Mistral, Gemma) holds three projections; the families with an up and a down
    # projection only hold two, and `ffn_dim` is the key those families name the width under (PR #234 review
    # round 1).
    gated = (read("ffn_dim") is None and str(read("model_type") or "").lower() not in NON_GATED_MLP_TYPES)
    projections = 3 if gated else 2
    dense_mlp = projections * hidden * int(inter) if inter else 0
    experts = read("num_experts", "num_local_experts", "n_routed_experts", "n_experts")
    parts = [f"attention from {attention_read}"]
    if experts:
        experts = int(experts)
        expert_width = int(read("moe_intermediate_size", "expert_intermediate_size") or inter or 0)
        shared = int(read("n_shared_experts", "num_shared_experts") or 0)
        shared_width = read("shared_expert_intermediate_size")
        shared_mlp = (3 * hidden * int(shared_width) if shared_width
                      else shared * 3 * hidden * expert_width)
        sparse_mlp = experts * 3 * hidden * expert_width + hidden * experts + shared_mlp
        # The layers the config keeps dense: the first k (DeepSeek's `first_k_dense_replace`), the listed ones
        # (Qwen's `mlp_only_layers`), or every layer off the sparse step (Qwen's `decoder_sparse_step`).
        dense_layers = set(range(int(read("first_k_dense_replace") or 0)))
        dense_layers |= {int(i) for i in (read("mlp_only_layers") or [])}
        step = int(read("decoder_sparse_step") or 1)
        if step > 1:
            dense_layers |= {i for i in range(layers) if (i + 1) % step != 0}
        dense_layers = {i for i in dense_layers if 0 <= i < layers}
        mlp_total = (layers - len(dense_layers)) * sparse_mlp + len(dense_layers) * dense_mlp
        parts.append(f"{experts} routed experts of width {expert_width} on {layers - len(dense_layers)} layers"
                     + (f", shared experts of width {shared_width or expert_width}" if shared_mlp else "")
                     + (f", {len(dense_layers)} dense layers" if dense_layers else ""))
    else:
        mlp_total = layers * dense_mlp
        parts.append((f"a dense MLP of {projections} projections") if inter
                     else "no MLP width named, so no MLP counted")
    vocab = int(read("vocab_size") or 0)
    tied = read("tie_word_embeddings")
    embedding = vocab * hidden * (1 if tied in (None, True) else 2)
    total = layers * attention + mlp_total + embedding
    parts.append("the embedding" + (" and an untied output head" if tied is False else ""))
    return (total or None), "estimated from the config's shape: " + "; ".join(parts)


CONCURRENCY_STEPS = (1, 2, 4, 8, 16, 32, 64, 128)
PROMPT_ROOM = 1024
# The room a judge prompt needs: the request, the response the judge reads (the rule caps it at 1,500 chars),
# and the instruction the judge is asked with. An answer of eight tokens does not make the prompt eight tokens,
# so the context limit has to be sized for the input the judge is handed, not for its answer (issue #125, PR
# #127 review round 12).
JUDGE_PROMPT_ROOM = 2048
RAM_RESERVE = 2 * GIB


def share_for_card(card: dict, share: int) -> bool:
    """Whether one card can hold an equal share of the weights.

    vLLM's tensor split puts the same number of layers on each card, so a share is only asked of a card that can
    hold it after the headroom. A card that cannot is not handed the same number: the split that lets cards hold
    different amounts is the pipeline split.
    """
    return card_capacity(card) >= share


def card_capacity(card: dict) -> int:
    """What one card can be asked to hold, after the headroom for activations (issue #83)."""
    return max(card["free_bytes"] - card["headroom_bytes"], 0)


# The keys a config names its attention and KV head counts under, in the order they are read (issue #693).
HEAD_KEYS = ("num_attention_heads", "n_head", "n_heads", "num_heads")
KV_HEAD_KEYS = ("num_key_value_heads", "num_kv_heads", "n_head_kv")


def head_counts(model: str | Path, revision: str | None = None) -> dict[str, Any]:
    """The attention and KV head counts the model's config names, read from the cache the run resolves to (issue
    #693). A tensor split has to divide them, so a split the config does not allow is not one the engine starts."""
    from .edit.weights import config_blocks

    path, resolved_from = cache_dir(model, revision)
    config = json_loads(path / "config.json") if path is not None else None
    if not config:
        return {"num_attention_heads": None, "num_key_value_heads": None,
                "read_from": f"no config read ({resolved_from})"}
    def first(keys: tuple[str, ...]) -> tuple[int | None, str | None]:
        for _where, block in config_blocks(config):
            for key in keys:
                value = block.get(key) if isinstance(block, dict) else getattr(block, key, None)
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    return value, key
        return None, None

    def flag(key: str) -> bool:
        return any((block.get(key) if isinstance(block, dict) else getattr(block, key, None)) is True
                   for _where, block in config_blocks(config))

    # Each family names the counts under its own key: GPT-2 and BLOOM `n_head`, MPT `n_heads`, Falcon `num_kv_heads`
    # or `n_head_kv`; a multi-query config holds one KV head (PR #762 review round 1).
    heads, heads_key = first(HEAD_KEYS)
    if heads is not None and flag("multi_query") and not flag("new_decoder_architecture"):
        # A multi-query decoder (Falcon's original one, GPT-BigCode) holds one KV head whatever KV count the config
        # also names, so the flag is read first (PR #762 review round 8).
        kv, kv_key = 1, "multi_query"
    else:
        kv, kv_key = first(KV_HEAD_KEYS)
    if kv is None:
        # MPT names a grouped-query KV count inside its attention block (PR #762 review round 2).
        for _where, block in config_blocks(config):
            attn = block.get("attn_config") if isinstance(block, dict) else getattr(block, "attn_config", None)
            value = attn.get("kv_n_heads") if isinstance(attn, dict) else getattr(attn, "kv_n_heads", None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                kv, kv_key = value, "attn_config.kv_n_heads"
                break
    if kv is None and flag("multi_query_attention"):
        # ChatGLM's group count is the KV count only when its multi-query flag is on (PR #762 review round 3).
        groups, _ = first(("multi_query_group_num",))
        if groups is not None:
            kv, kv_key = groups, "multi_query_group_num"
    if kv is None:
        kv, kv_key = heads, heads_key
    return {"num_attention_heads": heads, "num_key_value_heads": kv,
            "read_from": f"the config keys {heads_key} and {kv_key}, read through {resolved_from}"}


def tensor_sizes_allowed(heads: dict[str, Any] | None) -> tuple[Callable[[int], bool], str]:
    """Which tensor-parallel sizes the head counts allow, and what that was read from (issue #693).

    vLLM splits the attention heads over the tensor-parallel ranks, so the size has to divide them. The KV heads
    are split when the size divides them and copied when the size is a multiple of them. A config that names no
    head count allows no split: a size the run cannot check is not one it hands the engine.
    """
    attention = (heads or {}).get("num_attention_heads")
    kv = (heads or {}).get("num_key_value_heads") or attention
    if not attention:
        return (lambda n: n == 1), ("no head count was read, so no tensor split is planned: "
                                    + str((heads or {}).get("read_from") or "the caller named none"))

    def allowed(n: int) -> bool:
        return attention % n == 0 and (kv % n == 0 or n % kv == 0)

    return allowed, (f"sizes that divide the {attention} attention heads and divide, or are a multiple of, the {kv} "
                     f"KV heads ({(heads or {}).get('read_from')})")


def split_plan(snapshot: dict[str, Any], model_bytes: int, ram_reserve_bytes: int = RAM_RESERVE,
               heads: dict[str, Any] | None = None) -> dict[str, Any]:
    """Equal shares first, then a split that lets cards hold different amounts, then RAM (issue #125).

    The transfer between CPU and GPU is what makes the generation slow, so the cards are asked for the weights
    before RAM is. A tensor split is only chosen when every card it names can hold the same share; a card that
    cannot is not handed that number, and the split that fits a smaller card is the pipeline split. Only the part
    no card can hold is put in RAM, and the RAM a candidate asks for is capped by what the kernel could give. A
    candidate decided on a number the environment could not give is not the same measurement as one the run read.
    """
    host_cards = snapshot["gpus"]
    # A card with no room after the headroom, or with less free than the engine's own margin, holds no share and
    # would put the engine's memory fraction at zero, so it is left out of the split (issue #397).
    left_out = [{"index": c["index"],
                 "reason": ("no capacity after the activation headroom" if card_capacity(c) <= 0 else
                            "too little free memory above the engine's own margin: its fraction of the card rounds "
                            "down to zero")}
                for c in host_cards if card_capacity(c) <= 0 or card_fraction(c) <= 0]
    cards = [c for c in host_cards if c["index"] not in {e["index"] for e in left_out}]
    caps = [card_capacity(c) for c in cards]
    # The tensor split is read on the cards with the most room, so the plan does not change with the order the
    # host numbers its cards in, and only on the sizes the model's head counts allow (issue #693).
    allowed, tp_named_by = tensor_sizes_allowed(heads)
    # The engine is given one memory fraction for every card, the tightest card's, so a card is read at what that
    # shared fraction leaves it: a free card beside a half-held one is asked for less than its own fraction would
    # give (PR #762 review round 4). The set with the most room on its tightest card is taken, so the plan does not
    # depend on the order the host numbers its cards in.
    fractions = [card_fraction(c) for c in cards]

    def room_at(i: int, shared: float) -> float:
        # What the engine may use on the card at the shared fraction, less the activation headroom vLLM fits inside
        # it, and never more than the card has free after that headroom (PR #762 review round 6).
        pool = shared * int(cards[i]["total_bytes"]) - int(cards[i]["headroom_bytes"])
        return min(caps[i], pool)

    def best_set(n: int) -> tuple[int, ...] | None:
        # The shared fraction is one of the cards' own. At each, the cards that can give it are read at what it
        # leaves them and the n with the most room are taken; the set the engine would be given at its own tightest
        # fraction is at least as roomy, so a set found here fits, and the best set is found at its own fraction.
        # This reads each card count once per fraction, not every subset (PR #762 review round 5).
        best, best_key = None, None
        for shared in sorted(set(fractions)):
            eligible = sorted((i for i in range(len(cards)) if fractions[i] >= shared),
                              key=lambda i: (-room_at(i, shared), cards[i]["index"]))
            if len(eligible) < n:
                continue
            chosen = tuple(sorted(eligible[:n]))
            actual = min(fractions[i] for i in chosen)
            rooms = [room_at(i, actual) for i in chosen]
            if min(rooms) < model_bytes / n:
                continue
            key = (min(rooms), [-cards[i]["index"] for i in chosen])
            if best_key is None or key > best_key:
                best, best_key = chosen, key
        return best

    tp, tp_cards = 1, None
    for n in range(len(cards), 1, -1):
        if allowed(n) and (chosen := best_set(n)) is not None:
            tp, tp_cards = n, chosen
            break
    # A model one card holds is not split over cards that have to pipeline it: the card with the most room takes
    # it alone (issue #397).
    # A card alone is read at its own fraction, the one the engine is then given (PR #762 review round 7).
    alone_room = [room_at(i, fractions[i]) for i in range(len(cards))]
    alone = (max(range(len(cards)), key=lambda i: alone_room[i])
             if tp == 1 and cards and max(alone_room) >= model_bytes else None)
    pp = len(cards) if tp == 1 and alone is None and len(cards) > 1 else 1
    given = [alone] if alone is not None else list(tp_cards) if tp > 1 else list(range(len(cards)))
    # The room each card the engine is given holds is read at the fraction shared over them, so the offload below is
    # what those cards cannot hold at that fraction, on the pipeline split and on one card too (PR #762 review round
    # 7).
    shared = min((fractions[i] for i in given), default=0.0)
    cards, caps = [cards[i] for i in given], [max(room_at(i, shared), 0) for i in given]
    capacity = sum(caps)
    ram_cap = max(snapshot.get("ram_available_bytes", 0) - ram_reserve_bytes, 0)
    # vLLM reads `cpu_offload_gb` per card: each worker puts up to that much of its own share in RAM, and the
    # split hands each card the same share. So the amount is what the tightest card cannot hold of its share, the
    # RAM the run takes is that amount on every card, and the RAM cap is checked against that total, not against
    # the model's shortfall summed over the cards (issue #253).
    world = max(tp * pp, 1)
    share = model_bytes / world
    per_card_needed = max(0, math.ceil(max((share - cap for cap in caps[:world]), default=share)))
    # The amount is named in hundredths of a GiB, the unit the candidate passes. The need is rounded up and the
    # cap down before they are compared, so the value passed never exceeds the cap (PR #320 review round 1).
    needed_gb = math.ceil(round(per_card_needed / GIB * 100, 6)) / 100
    cap_gb = math.floor(round((ram_cap // world) / GIB * 100, 6)) / 100
    per_card_gb = min(needed_gb, cap_gb)
    per_card = int(per_card_gb * GIB)
    ram_taken = world * min(per_card, math.ceil(share))
    return {"tensor_parallel_size": tp, "pipeline_parallel_size": pp, "tensor_parallel_named_by": tp_named_by,
            # The cards the engine is given, in the order it is given them; the child's mapping is narrowed to
            # them, so a card the split left out is not one of the devices the engine counts (issue #397).
            "cards_used": [c["index"] for c in cards],
            "cards_left_out": left_out,
            "cards_that_cannot_hold_the_equal_share": [c["index"] for c in host_cards
                                                       if card_capacity(c) < model_bytes / tp],
            "capacity_bytes": int(capacity),
            "offload_per_card_bytes": int(per_card), "offload_per_card_gb": per_card_gb, "offload_cards": world,
            "offload_bytes": int(ram_taken),
            "offload_rule": "per card, as vLLM reads cpu_offload_gb: the tightest card's shortfall of its equal "
                            "share, taken on every card the engine is given (issue #253)",
            "offload_capped_by_ram": needed_gb > cap_gb, "ram_cap_bytes": int(ram_cap)}


def supported_context(model: str | Path, revision: str | None = None) -> tuple[int | None, str]:
    """The context the model's own config names, read from the cache the run resolves to (issue #125).

    vLLM refuses a `max_model_len` larger than the model supports, so a candidate that asks for more than the
    model's window is not a candidate the environment can make. A run that names no window cannot be said to fit
    within one; the record names what it read the limit from.

    `revision` is the commit the run resolved before the load. Reading the cache by the model id alone can name
    another snapshot than the one the run reads, because a branch can move (issue #157, PR #158 review round 4).
    """
    path, resolved_from = cache_dir(model, revision)
    if path is None:
        return None, f"no context named ({resolved_from})"
    from .edit.weights import config_blocks

    config = json_loads(path / "config.json") or {}
    tokenizer = json_loads(path / "tokenizer_config.json") or {}
    named = tokenizer.get("model_max_length")
    named = named if isinstance(named, int) and not isinstance(named, bool) and named > 0 else None
    # A wrapper config puts the language model's window on its text block, so every block the config can put it on is
    # read, the top level first as `head_counts` reads it; the tokenizer's length is a tokenizer setting and is read
    # only when no block names a window (issue #854).
    for where, block in config_blocks(config):
        if not isinstance(block, dict):
            continue
        for key in ("n_positions", "max_position_embeddings"):
            value = block.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                apart = (f"; tokenizer_config model_max_length names {named}, which is not the window"
                         if named is not None and named != value else "")
                return value, f"the key {key} on {where}, read through {resolved_from}{apart}"
    if named is not None:
        return named, f"tokenizer_config model_max_length, read through {resolved_from}"
    return None, f"no context named ({resolved_from})"


def estimate_tokens(text: str) -> int:
    """The length a prompt is read as when the run has no token count for it (issue #125).

    Four chars per token is an estimate, not a measurement, so the record says it is an estimate and names the
    items it decided on. A count the tokenizer gave is what a run calls measured.
    """
    return -(-len(text) // 4)


UTILIZATION_CAP = 0.95
# What the fraction leaves outside vLLM's budget on a card: the CUDA context the engine's own process makes before
# vLLM reads the free memory, and what another process can take between the snapshot and the start. The
# activation headroom is not left out: vLLM fits weights, activations and the KV cache inside the fraction
# (PR #319 review round 1).
UTILIZATION_MARGIN = 1 * GIB


def card_fraction(card: dict) -> float:
    """The memory fraction one card can give the engine, read the way `utilization_for` reads it: `(free - margin)
    / total`, capped and rounded down to hundredths (issue #252, issue #397)."""
    total = int(card["total_bytes"])
    left = max(int(card["free_bytes"]) - UTILIZATION_MARGIN, 0)
    return math.floor(min(UTILIZATION_CAP, left / total if total > 0 else 0.0) * 100) / 100


def utilization_for(snapshot: dict[str, Any], plan: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """The `gpu_memory_utilization` the cards can give, and the reading it was decided on (issue #252).

    vLLM reads the fraction against the card's total memory and asks for that amount at start, so the fraction is
    `(free - margin) / total` on each card the engine is given, the smallest of them, capped at 0.95. The margin
    is the engine process's own context, not the activation headroom, which vLLM fits inside the fraction. It is
    rounded down: a fraction rounded up asks for more than the card had free. A ratio of the free memory to the
    model's size is not a fraction of the card, and on a card another process holds it asked for more than was
    free, so every candidate failed alike.
    """
    # The cards the plan gives the engine, read by index; a plan that names none is read on the leading cards, as
    # it was before the plan named its cards (issue #397).
    named = plan.get("cards_used")
    used = ([c for c in snapshot["gpus"] if c["index"] in named] if isinstance(named, list) else
            snapshot["gpus"][: max(plan["tensor_parallel_size"] * plan["pipeline_parallel_size"], 1)])
    per_card = []
    for card in used:
        total = int(card["total_bytes"])
        left = max(int(card["free_bytes"]) - UTILIZATION_MARGIN, 0)
        fraction = left / total if total > 0 else 0.0
        per_card.append({"index": card["index"], "total_bytes": total, "free_bytes": int(card["free_bytes"]),
                         "margin_bytes": UTILIZATION_MARGIN, "fraction": fraction})
    tightest = min((c["fraction"] for c in per_card), default=0.0)
    utilization = math.floor(min(UTILIZATION_CAP, tightest) * 100) / 100
    return utilization, {"rule": "min over the cards given of (free - margin) / total, capped at "
                                 f"{UTILIZATION_CAP} and rounded down (issue #252)",
                         "cards": per_card}


# Hybrid/recurrent-state architectures whose coarse state checkpoint granularity makes prefix caching counterproductive
# on short single-turn prompts (TwinCore §6.3, arXiv:2612.28716; issue #1113).
HYBRID_STATE_MODEL_TYPES = (
    "mamba", "mamba2", "jamba", "bamba", "zamba", "zamba2", "rwkv", "rwkv6", "rwkv7",
    "qwen3_next", "qwen3next", "qwen3_5", "falcon_h1", "nemotron_h", "minimax_text_01",
    "minimax", "lfm2", "granite_hybrid", "plamo2", "recurrent_gemma", "recurrentgemma",
    "griffin", "hawk", "hyena", "striped_hyena", "retnet", "gla", "gdn", "gated_delta",
    "delta_net", "deltanet",
)
HYBRID_STATE_ARCHITECTURE_TOKENS = (
    "mamba", "jamba", "bamba", "zamba", "rwkv", "qwen3next", "qwen3_5", "falconh1",
    "nemotronh", "recurrentgemma", "stripedhyena", "hybrid", "lfm2", "plamo2",
    "deltanet", "gdn",
)
HYBRID_STATE_LAYER_TOKENS = (
    "linear_attention", "linear_attn", "mamba", "mamba2", "ssm", "gdn", "gated_delta",
    "deltanet", "delta_net", "recurrent", "conv", "short_conv", "rwkv", "gla",
)
HYBRID_STATE_CONFIG_KEYS = (
    "mamba_d_state", "mamba_d_conv", "mamba_expand", "mamba_num_heads",
    "ssm_cfg", "ssm_state_size",
    "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
    "linear_value_head_dim", "linear_conv_kernel_dim",
    "hybrid_override_pattern", "attn_layer_period", "attn_layer_offset",
)
# Shared-prefix length (in tokens) above which prefix caching can pay off even on hybrid-state models in "auto" mode.
HYBRID_PREFIX_CACHE_MIN_SHARED_TOKENS = 2048


def _matches_hybrid_model_type(value: str) -> bool:
    normalized = value.strip().lower().replace("-", "_")
    if not normalized:
        return False
    if normalized in HYBRID_STATE_MODEL_TYPES:
        return True
    return any(token in normalized for token in ("mamba", "ssm", "gdn", "linear_attn", "hybrid", "rwkv",
                                                 "qwen3_next", "qwen3next", "qwen3_5", "deltanet", "gated_delta",
                                                 "lfm2"))


def is_hybrid_state_config(config: dict[str, Any] | None) -> tuple[bool, str]:
    """Whether a Hugging Face config describes a hybrid or recurrent-state architecture (TwinCore §6.3, issue #1113).

    Models with Mamba/SSM, GDN (gated delta net), or linear-attention layers checkpoint recurrent state at coarse
    granularity, so prefix caching on short prompts adds overhead (+2.4-7.5%) instead of saving TTFT. Sliding-window
    attention (e.g. Gemma2/3) is standard KV attention and is not flagged as recurrent state.
    """
    if not isinstance(config, dict) or not config:
        return False, "no model config provided"
    from .edit.weights import config_blocks

    for where, block in config_blocks(config):
        if not isinstance(block, dict):
            continue
        model_type = block.get("model_type")
        if isinstance(model_type, str) and _matches_hybrid_model_type(model_type):
            return True, f"model_type={model_type!r} on {where}"
        archs = block.get("architectures")
        if isinstance(archs, list):
            for arch in archs:
                if not isinstance(arch, str):
                    continue
                lowered = arch.lower()
                matched = next((tok for tok in HYBRID_STATE_ARCHITECTURE_TOKENS if tok in lowered), None)
                if matched:
                    return True, f"architecture={arch!r} (matched {matched!r}) on {where}"
        layer_types = block.get("layer_types")
        if isinstance(layer_types, list):
            for entry in layer_types:
                if not isinstance(entry, str):
                    continue
                lowered = entry.strip().lower().replace("-", "_")
                if any(tok in lowered for tok in HYBRID_STATE_LAYER_TOKENS):
                    return True, f"layer_types contains {entry!r} on {where}"
        for key in HYBRID_STATE_CONFIG_KEYS:
            value = block.get(key)
            if value is not None and value is not False and value != "" and value != [] and value != {}:
                return True, f"config key {key!r} is set on {where}"
        interval = block.get("full_attention_interval")
        if isinstance(interval, int) and not isinstance(interval, bool) and interval > 1:
            return True, f"full_attention_interval={interval} on {where}"
    return False, "no hybrid/recurrent-state markers in config"


def is_hybrid_state_model(model: str | Path, revision: str | None = None) -> tuple[bool, str]:
    """Detect whether `model` is a hybrid/recurrent-state architecture from its cached config.json (issue #1113)."""
    path, resolved_from = cache_dir(model, revision)
    if path is None or not path.is_dir():
        return False, f"no config.json read ({resolved_from})"
    config = json_loads(path / "config.json")
    if not config:
        return False, f"no config.json read ({resolved_from})"
    is_hybrid, why = is_hybrid_state_config(config)
    return is_hybrid, f"{why}, read through {resolved_from}"


# Query-Sparse Attention (QSA) architectures (e.g. Qwen4, TwinCore arXiv:2612.28716 §6.1–6.3, issue #1403) where
# visible sequence length >= 2,052 tokens (513 candidates) triggers native GPU block-arrival reduction non-determinism.
# Boundary-aware regex matches `qwen4*` or standalone `qsa` token without false-positives like `qsar`.
QSA_MODEL_TYPE_RE = re.compile(r"(?:^|_)(?:qwen4(?:[a-z0-9_]*)|qsa(?:$|_))")
QSA_CONFIG_KEYS = (
    "qsa_top_k",
    "qsa_block_size",
    "qsa_candidates",
    "qsa_num_blocks",
    "use_qsa",
    "query_sparse_attention",
    "sparse_attention_top_k",
    "sparse_attention_block_size",
)
QSA_LAYER_TOKENS = ("qsa", "query_sparse_attention", "query_sparse")


def is_qsa_config(
    config: dict[str, Any] | None,
    *,
    model_name: str | None = None,
) -> tuple[bool, str]:
    """Detect whether a HF ``config.json`` (or model name hint) describes a QSA-equipped architecture such as
    Qwen4 (Xiao et al., 2026, arXiv:2612.28716, issue #1403)."""
    if isinstance(config, dict) and config:
        from .edit.weights import config_blocks

        for where, block in config_blocks(config):
            if not isinstance(block, dict):
                continue
            model_type = block.get("model_type")
            if isinstance(model_type, str):
                norm_mt = model_type.strip().lower().replace("-", "_").replace(".", "_")
                if QSA_MODEL_TYPE_RE.search(norm_mt):
                    return True, f"model_type={model_type!r} on {where}"
            archs = block.get("architectures")
            if isinstance(archs, list):
                for arch in archs:
                    if not isinstance(arch, str):
                        continue
                    norm_a = arch.strip().lower().replace("-", "_").replace(".", "_")
                    if QSA_MODEL_TYPE_RE.search(norm_a):
                        return True, f"architecture={arch!r} on {where}"
            layer_types = block.get("layer_types")
            if isinstance(layer_types, list):
                for entry in layer_types:
                    if not isinstance(entry, str):
                        continue
                    low = entry.strip().lower().replace("-", "_")
                    if any(
                        tok == low or tok in low.split("_") or (tok in ("query_sparse_attention", "query_sparse") and tok in low)
                        for tok in QSA_LAYER_TOKENS
                    ):
                        return True, f"layer_types contains {entry!r} on {where}"
            attn_type = block.get("attention_type")
            if isinstance(attn_type, str):
                low_at = attn_type.strip().lower().replace("-", "_")
                if low_at in QSA_LAYER_TOKENS or "query_sparse" in low_at:
                    return True, f"attention_type={attn_type!r} on {where}"
            for key in QSA_CONFIG_KEYS:
                val = block.get(key)
                if val is not None and val is not False and val != 0 and val != "" and val != [] and val != {}:
                    return True, f"config key {key!r} is set on {where}"
    if isinstance(model_name, str) and model_name.strip():
        norm_name = model_name.strip().lower().replace("/", "_").replace("-", "_").replace(".", "_")
        if QSA_MODEL_TYPE_RE.search(norm_name):
            return True, f"model_name={model_name!r}"
    return False, "no QSA markers in config or model name"


def is_qsa_model(model: str | Path, revision: str | None = None) -> tuple[bool, str]:
    """Detect whether ``model`` is a QSA-equipped architecture from cached config.json or model name (issue #1403)."""
    path, resolved_from = cache_dir(model, revision)
    config = json_loads(path / "config.json") if (path is not None and path.is_dir()) else None
    is_qsa, why = is_qsa_config(config, model_name=str(model))
    return is_qsa, f"{why}, read through {resolved_from}"


VLM_CONFIG_KEYS = ("vision_config", "visual", "image_token_index", "image_token_id", "mm_projector_type")
VLM_ARCHITECTURE_TOKENS = ("conditionalgeneration", "vision", "multimodal", "_vl", "vlfor")


def is_vlm_config(config: dict[str, Any] | None) -> tuple[bool, str]:
    """Detect whether a HF ``config.json`` represents a vision-language / multimodal checkpoint (issue #1163).

    Used to recommend or pass ``--language-model-only`` during text-only evaluation so vLLM skips initializing
    the vision tower and multimodal encoder cache.
    """
    if not isinstance(config, dict) or not config:
        return False, "no model config provided"
    for key in VLM_CONFIG_KEYS:
        val = config.get(key)
        if val not in (None, False, "", {}, []):
            return True, f"config key {key!r} is set"
    archs = config.get("architectures")
    if isinstance(archs, list):
        for arch in archs:
            if not isinstance(arch, str):
                continue
            low = arch.lower()
            matched = next((tok for tok in VLM_ARCHITECTURE_TOKENS if tok in low), None)
            if matched is not None:
                return True, f"architecture={arch!r} (matched {matched!r})"
    return False, "no VLM/multimodal markers in config"


def is_gdn_or_batch_invariant_incompatible(config: dict[str, Any] | None) -> tuple[bool, str]:
    """Detect architectures where vLLM ``VLLM_BATCH_INVARIANT=1`` is unsupported/rejected (issue #1163).

    In vLLM (arXiv:2612.29041), ``VLLM_BATCH_INVARIANT=1`` eliminates MoE peer-batch dependence on standard
    attention / MoE models (e.g. Gemma-4 MoE), but is rejected by Gated Delta Net (GDN) / hybrid linear-attention
    backends (e.g. Qwen3.5).
    """
    if not isinstance(config, dict) or not config:
        return False, "no model config provided"
    is_hybrid, why = is_hybrid_state_config(config)
    if is_hybrid:
        return True, f"hybrid/GDN/linear-attention backend detected ({why})"
    return False, "no GDN/linear-attention markers in config"


def calibrate_prefix_cache_cap(
    sweep_points: Any,
    *,
    target_fraction: float = 0.95,
) -> dict[str, Any]:
    """Calibrate practical per-replica concurrency cap ``n_cap`` from a closed-loop throughput sweep (issue #1163).

    Follows the closed-loop 95% peak-throughput calibration in Valse et al. (2026, arXiv:2612.29390):
    identifies peak throughput and selects the smallest concurrency ``n <= n_peak`` that achieves at least
    ``target_fraction * peak_throughput``, staying safely left of the prefix-cache thrashing cliff.
    """
    if not (0.0 < target_fraction <= 1.0):
        raise ValueError(f"target_fraction must be in (0, 1], got {target_fraction!r} (issue #1163)")
    if isinstance(sweep_points, dict):
        raw_items = list(sweep_points.items())
    else:
        raw_items = list(sweep_points)
    if not raw_items:
        raise ValueError("sweep_points must contain at least one (concurrency, throughput) pair (issue #1163)")

    points: list[tuple[int, float]] = []
    for item in raw_items:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"each sweep point must be a (concurrency, throughput) pair, got {item!r}")
        n_raw, tps_raw = item
        if isinstance(n_raw, bool) or not isinstance(n_raw, int) or n_raw < 1:
            raise ValueError(f"concurrency must be a positive int, got {n_raw!r}")
        if isinstance(tps_raw, bool) or not isinstance(tps_raw, (int, float)) or tps_raw < 0:
            raise ValueError(f"throughput must be a non-negative number, got {tps_raw!r}")
        points.append((int(n_raw), float(tps_raw)))

    points.sort(key=lambda pair: pair[0])
    peak_n, peak_tps = max(points, key=lambda pair: (pair[1], -pair[0]))
    threshold = target_fraction * peak_tps
    pre_peak = [(n, tps) for n, tps in points if n <= peak_n]
    qualifying = [n for n, tps in pre_peak if tps >= threshold]
    n_cap = min(qualifying) if qualifying else peak_n
    return {
        "n_cap": n_cap,
        "peak_concurrency": peak_n,
        "peak_throughput": peak_tps,
        "target_fraction": float(target_fraction),
        "threshold_throughput": threshold,
        "points": [{"concurrency": n, "throughput": tps} for n, tps in points],
    }


def compute_prefix_cache_session_cap(
    kv_cache_tokens: int,
    l_max: int,
    *,
    l_post: int | None = None,
    n_replicas: int = 1,
    sweep_points: Any = None,
    target_fraction: float = 0.95,
) -> dict[str, Any]:
    """Compute the prefix-cache thrashing admission cap ``n*`` per replica (arXiv:2612.29390, issue #1163).

    Physical safety bound per replica:
        ``(n - 1) * L_max + L_post <= M``
    where ``M`` is per-replica KV cache capacity in tokens (``kv_cache_tokens``), ``L_max`` is maximum active
    sequence/turn context length, and ``L_post`` is post-prefill/final-turn token length (defaults to ``L_max``).
    When closed-loop throughput sweep data is supplied, takes ``min(n_star_physical, n_cap_calibrated)``.
    """
    if isinstance(kv_cache_tokens, bool) or not isinstance(kv_cache_tokens, int) or kv_cache_tokens < 1:
        raise ValueError(f"kv_cache_tokens (M) must be a positive integer, got {kv_cache_tokens!r} (issue #1163)")
    if isinstance(l_max, bool) or not isinstance(l_max, int) or l_max < 1:
        raise ValueError(f"l_max must be a positive integer, got {l_max!r} (issue #1163)")
    effective_l_post = l_max if l_post is None else l_post
    if isinstance(effective_l_post, bool) or not isinstance(effective_l_post, int) or effective_l_post < 1:
        raise ValueError(f"l_post must be a positive integer, got {effective_l_post!r} (issue #1163)")
    if isinstance(n_replicas, bool) or not isinstance(n_replicas, int) or n_replicas < 1:
        raise ValueError(f"n_replicas must be a positive integer, got {n_replicas!r} (issue #1163)")

    if kv_cache_tokens < effective_l_post:
        n_star_physical = 0
        fits_single = False
    else:
        n_star_physical = 1 + (kv_cache_tokens - effective_l_post) // l_max
        fits_single = True

    calibration = (
        calibrate_prefix_cache_cap(sweep_points, target_fraction=target_fraction)
        if sweep_points is not None
        else None
    )
    if calibration is not None and fits_single:
        effective_per_replica = min(n_star_physical, int(calibration["n_cap"]))
        limiting_bound = "calibrated_sweep" if calibration["n_cap"] < n_star_physical else "physical_kv_bound"
    else:
        effective_per_replica = n_star_physical
        limiting_bound = "physical_kv_bound"

    return {
        "formula": "(n - 1) * L_max + L_post <= M",
        "kv_cache_tokens_M": kv_cache_tokens,
        "l_max": l_max,
        "l_post": effective_l_post,
        "n_replicas": n_replicas,
        "fits_single_session": fits_single,
        "n_star_physical": n_star_physical,
        "calibration": calibration,
        "n_cap_per_replica": effective_per_replica,
        "n_cap_total": effective_per_replica * n_replicas,
        "limiting_bound": limiting_bound,
    }


def enforce_prefix_cache_concurrency(
    requested_per_replica: int,
    cap_record: dict[str, Any],
    *,
    mode: str = "clamp",
) -> tuple[int, dict[str, Any]]:
    """Enforce per-replica concurrent-session cap ``n*`` against prefix-cache thrashing (issue #1163).

    ``mode="clamp"`` lowers ``requested_per_replica`` to ``cap_record["n_cap_per_replica"]``;
    ``mode="refuse"`` raises ``ValueError`` when ``requested_per_replica`` exceeds the safe cap.
    """
    if isinstance(requested_per_replica, bool) or not isinstance(requested_per_replica, int) or requested_per_replica < 1:
        raise ValueError(f"requested_per_replica must be a positive integer, got {requested_per_replica!r}")
    if mode not in ("clamp", "refuse"):
        raise ValueError(f"mode must be 'clamp' or 'refuse', got {mode!r}")

    cap = int(cap_record["n_cap_per_replica"])
    if cap < 1:
        raise ValueError(
            f"KV cache capacity M={cap_record.get('kv_cache_tokens_M')} cannot fit even a single session "
            f"(L_post={cap_record.get('l_post')}); increase KV memory or reduce context length (issue #1163)"
        )

    out = dict(cap_record)
    out["requested_per_replica"] = requested_per_replica
    out["enforcement_mode"] = mode
    if requested_per_replica > cap:
        if mode == "refuse":
            raise ValueError(
                f"per-replica concurrency {requested_per_replica} exceeds prefix-cache thrashing cap "
                f"n*={cap} (M={cap_record.get('kv_cache_tokens_M')}, L_max={cap_record.get('l_max')}, "
                f"L_post={cap_record.get('l_post')}; arXiv:2612.29390, issue #1163)"
            )
        out["effective_per_replica"] = cap
        out["clamped"] = True
        out["enforced"] = True
        return cap, out

    out["effective_per_replica"] = requested_per_replica
    out["clamped"] = False
    out["enforced"] = True
    return requested_per_replica, out


def resolve_prefix_caching(enable_prefix_caching: bool | str = "auto", *,
                           model: str | Path | None = None,
                           revision: str | None = None,
                           config: dict[str, Any] | None = None,
                           enable_lora: bool = False,
                           allow_lora_prefix_caching: bool = False,
                           shared_prefix_tokens: int | None = None) -> tuple[bool, str]:
    """Resolve explicit or automatic prefix caching for vLLM (issue #1113).

    - ``True`` / ``False`` explicitly opt in or out.
    - ``"auto"`` enables prefix caching on standard attention models, disables it on hybrid/recurrent-state models
      for short-prompt workloads (TwinCore §6.3, arXiv:2612.28716), and disables it when ``enable_lora=True``.
    - With ``enable_lora=True`` (e.g. ``TrialServer`` LoRA hot-swap via ``/v1/load_lora_adapter`` and
      ``/v1/unload_lora_adapter``), different adapters modify K/V projections so base or prior-adapter KV blocks must
      never be reused across adapters; explicit ``enable_prefix_caching=True`` requires
      ``allow_lora_prefix_caching=True`` to acknowledge that the engine hashes adapter IDs into KV block keys and
      every trial uses a unique adapter name.
    """
    if isinstance(enable_prefix_caching, bool):
        mode: bool | str = enable_prefix_caching
    elif isinstance(enable_prefix_caching, str) and enable_prefix_caching.strip().lower() == "auto":
        mode = "auto"
    else:
        raise ValueError(f"enable_prefix_caching must be True, False, or 'auto', got {enable_prefix_caching!r} "
                         "(issue #1113)")

    if mode is False:
        return False, "explicitly disabled (enable_prefix_caching=False)"

    if enable_lora:
        if mode == "auto":
            return False, ("disabled automatically with LoRA hot-swap (enable_lora=True): different trial adapters "
                           "modify K/V projections so base or prior-adapter KV blocks must not be reused across "
                           "adapters, and ephemeral per-trial adapters would thrash the prefix cache (issue #1113)")
        if not allow_lora_prefix_caching:
            raise ValueError("enable_prefix_caching=True with enable_lora=True is guarded against cross-adapter KV "
                             "reuse during LoRA hot-swap; pass allow_lora_prefix_caching=True only when the vLLM "
                             "engine isolates KV block hashes by adapter id and every trial uses a unique adapter "
                             "name (issue #1113)")
        return True, ("explicitly enabled with LoRA (allow_lora_prefix_caching=True): caller verified engine KV "
                      "block hash includes adapter id and trials use unique adapter names (issue #1113)")

    if mode is True:
        return True, "explicitly enabled (enable_prefix_caching=True)"

    if config is not None:
        hybrid, hybrid_why = is_hybrid_state_config(config)
    elif model is not None:
        hybrid, hybrid_why = is_hybrid_state_model(model, revision)
    else:
        hybrid, hybrid_why = False, "no model config provided"

    if hybrid:
        if (isinstance(shared_prefix_tokens, int) and not isinstance(shared_prefix_tokens, bool)
                and shared_prefix_tokens >= HYBRID_PREFIX_CACHE_MIN_SHARED_TOKENS):
            return True, (f"enabled automatically on hybrid-state model ({hybrid_why}) because shared_prefix_tokens "
                          f"({shared_prefix_tokens}) >= {HYBRID_PREFIX_CACHE_MIN_SHARED_TOKENS} "
                          "(TwinCore §6.3, issue #1113)")
        return False, (f"disabled automatically on hybrid-state model ({hybrid_why}): coarse recurrent-state "
                       "checkpoints add overhead on short prompts (TwinCore §6.3, arXiv:2612.28716, issue #1113)")

    return True, (f"enabled automatically: standard attention architecture ({hybrid_why}) benefits from shared-prefix "
                  "KV reuse (issue #1113)")


# Training-free speculative decoding (MTP / N-gram prompt lookup; TESS, arXiv:2612.14213, issue #1116;
# MoE/GDN-SSM/CUDA-graph guards from Ma et al., 2026, arXiv:2610.40287, issue #1162).
# Opt-in only (default None): speculative decoding adds verification overhead that can reduce throughput under
# high-concurrency batched workloads.
SPECULATIVE_DECODING_MODES = ("mtp", "ngram")
SPECULATIVE_MODEL_KINDS = ("dense", "moe", "hybrid_gdn_ssm", "hybrid_moe")
DEFAULT_MTP_SPECULATIVE_TOKENS = 1
DEFAULT_NGRAM_SPECULATIVE_TOKENS = 4
DEFAULT_NGRAM_PROMPT_LOOKUP_MAX = 4
GDN_SSM_NGRAM_RECOMMENDED_MAX_BATCH = 4
GDN_SSM_NGRAM_HARD_MAX_BATCH = 8
DEFAULT_GDN_SSM_ROLLBACK_SAFETY_MARGIN = 1.25


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r} (issue #1116)")
    return value


def is_moe_config(config: dict[str, Any] | None) -> tuple[bool, str]:
    """Detect whether a HF ``config.json`` represents a Mixture-of-Experts architecture (issue #1162)."""
    if not isinstance(config, dict):
        return False, "no config provided"
    scopes = [config]
    for sub_key in ("text_config", "llm_config", "language_config"):
        sub = config.get(sub_key)
        if isinstance(sub, dict):
            scopes.append(sub)
    for scope in scopes:
        for key in ("num_experts", "num_local_experts", "n_routed_experts", "n_experts"):
            val = scope.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True, f"{key}={val}"
        model_type = scope.get("model_type")
        if isinstance(model_type, str) and "moe" in model_type.lower():
            return True, f"model_type={model_type!r}"
        archs = scope.get("architectures")
        if isinstance(archs, list):
            for arch in archs:
                if isinstance(arch, str) and "moe" in arch.lower():
                    return True, f"architecture={arch!r}"
    return False, "no MoE markers in config"


def classify_speculative_architecture(
    model: str | Path | None = None,
    *,
    config: dict[str, Any] | None = None,
    revision: str | None = None,
    model_kind: str | None = None,
) -> tuple[str, str]:
    """Classify architecture for speculative decoding guards: dense, moe, hybrid_gdn_ssm, or hybrid_moe (#1162)."""
    if model_kind is not None:
        if not isinstance(model_kind, str) or model_kind.strip().lower() not in SPECULATIVE_MODEL_KINDS:
            raise ValueError(
                f"model_kind must be one of {SPECULATIVE_MODEL_KINDS}, got {model_kind!r} (issue #1162)"
            )
        return model_kind.strip().lower(), f"explicit model_kind={model_kind.strip().lower()!r}"

    cfg = config
    source = "explicit config"
    if cfg is None and model is not None:
        path, resolved_from = cache_dir(model, revision)
        if path is not None and path.is_dir():
            loaded = json_loads(path / "config.json")
            if isinstance(loaded, dict):
                cfg = loaded
                source = f"config.json ({resolved_from})"
    if cfg is None:
        return "dense", "no model config provided (defaulting to dense)"

    moe, moe_why = is_moe_config(cfg)
    hybrid, hybrid_why = is_hybrid_state_config(cfg)
    if moe and hybrid:
        return "hybrid_moe", f"MoE ({moe_why}) + hybrid/GDN-SSM ({hybrid_why}) from {source}"
    if moe:
        return "moe", f"MoE ({moe_why}) from {source}"
    if hybrid:
        return "hybrid_gdn_ssm", f"hybrid/GDN-SSM ({hybrid_why}) from {source}"
    return "dense", f"standard dense architecture from {source}"


def estimate_gdn_ssm_rollback_vram_bytes(
    num_linear_layers: int,
    state_bytes_per_seq: int,
    draft_tokens: int,
    batch_size: int,
    *,
    safety_margin: float = DEFAULT_GDN_SSM_ROLLBACK_SAFETY_MARGIN,
) -> int:
    """Estimate rollback state-copy VRAM for hybrid GDN/SSM speculative decoding (issue #1162).

    Formula: ``ceil(num_linear_layers * state_bytes_per_seq * draft_tokens * batch_size * safety_margin)``.
    """
    n_layers = _positive_int("num_linear_layers", num_linear_layers)
    state_bytes = _positive_int("state_bytes_per_seq", state_bytes_per_seq)
    k = _positive_int("draft_tokens", draft_tokens)
    b = _positive_int("batch_size", batch_size)
    if (
        isinstance(safety_margin, bool)
        or not isinstance(safety_margin, (int, float))
        or not math.isfinite(safety_margin)
        or safety_margin < 1.0
    ):
        raise ValueError(f"safety_margin must be a finite float >= 1.0, got {safety_margin!r} (issue #1162)")
    return int(math.ceil(n_layers * state_bytes * k * b * float(safety_margin)))


def check_gdn_ssm_rollback_vram(
    *,
    num_linear_layers: int,
    state_bytes_per_seq: int,
    draft_tokens: int,
    batch_size: int,
    available_vram_bytes: int,
    safety_margin: float = DEFAULT_GDN_SSM_ROLLBACK_SAFETY_MARGIN,
    mode: str = "reject",
) -> dict[str, Any]:
    """Guard against GDN/SSM speculative rollback state-copy OOM (arXiv:2610.40287, issue #1162)."""
    avail = _positive_int("available_vram_bytes", available_vram_bytes)
    if mode not in ("reject", "clamp"):
        raise ValueError(f"vram_guard_mode must be 'reject' or 'clamp', got {mode!r} (issue #1162)")
    est = estimate_gdn_ssm_rollback_vram_bytes(
        num_linear_layers, state_bytes_per_seq, draft_tokens, batch_size, safety_margin=safety_margin
    )
    if est <= avail:
        return {
            "ok": True,
            "adjusted": False,
            "estimated_bytes": est,
            "available_vram_bytes": avail,
            "recommended_draft_tokens": draft_tokens,
            "recommended_batch_size": batch_size,
            "safety_margin": float(safety_margin),
        }
    if mode == "reject":
        raise ValueError(
            f"hybrid GDN/SSM speculative rollback state requires ~{est:,} bytes "
            f"(num_linear_layers={num_linear_layers}, state_bytes_per_seq={state_bytes_per_seq}, "
            f"draft_tokens={draft_tokens}, batch_size={batch_size}, safety_margin={safety_margin}), "
            f"exceeding available VRAM {avail:,} bytes; reduce draft_tokens or max_num_seqs (issue #1162)"
        )
    # Clamp draft_tokens first, then batch_size.
    per_slot = int(math.ceil(num_linear_layers * state_bytes_per_seq * float(safety_margin)))
    if per_slot > avail:
        raise ValueError(
            f"hybrid GDN/SSM speculative rollback cannot fit even draft_tokens=1, batch_size=1 "
            f"({per_slot:,} > {avail:,} bytes) (issue #1162)"
        )
    rec_k = max(1, min(draft_tokens, avail // (per_slot * batch_size))) if per_slot * batch_size <= avail else 1
    rec_b = batch_size
    if estimate_gdn_ssm_rollback_vram_bytes(
        num_linear_layers, state_bytes_per_seq, rec_k, rec_b, safety_margin=safety_margin
    ) > avail:
        rec_k = 1
        rec_b = max(1, min(batch_size, avail // per_slot))
    final_est = estimate_gdn_ssm_rollback_vram_bytes(
        num_linear_layers, state_bytes_per_seq, rec_k, rec_b, safety_margin=safety_margin
    )
    if final_est > avail:
        raise ValueError(
            f"hybrid GDN/SSM speculative rollback still exceeds available VRAM after clamping "
            f"({final_est:,} > {avail:,} bytes) (issue #1162)"
        )
    return {
        "ok": True,
        "adjusted": True,
        "estimated_bytes": final_est,
        "original_estimated_bytes": est,
        "available_vram_bytes": avail,
        "recommended_draft_tokens": rec_k,
        "recommended_batch_size": rec_b,
        "safety_margin": float(safety_margin),
    }


def speculative_benchmark_provenance(
    *,
    cuda_graph_enabled: bool,
    gpu_name: str,
    chat_template_applied: bool,
    mode: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Build mandatory provenance record for speculative decoding benchmark trials (issue #1162)."""
    if not isinstance(cuda_graph_enabled, bool):
        raise TypeError(f"cuda_graph_enabled must be bool, got {cuda_graph_enabled!r} (issue #1162)")
    if not isinstance(gpu_name, str) or not gpu_name.strip():
        raise ValueError(f"gpu_name must be a non-empty string, got {gpu_name!r} (issue #1162)")
    if not isinstance(chat_template_applied, bool):
        raise TypeError(f"chat_template_applied must be bool, got {chat_template_applied!r} (issue #1162)")
    rec: dict[str, Any] = {
        "cuda_graph_enabled": cuda_graph_enabled,
        "gpu_name": gpu_name.strip(),
        "chat_template_applied": chat_template_applied,
    }
    if mode is not None:
        rec["mode"] = mode
    if batch_size is not None:
        rec["batch_size"] = _positive_int("batch_size", batch_size)
    return rec


def allow_speculative_auto_adoption(record: dict[str, Any] | None) -> tuple[bool, str]:
    """Refuse auto-adopting a speculative mode measured with CUDA graph off or without chat template (#1162)."""
    if not isinstance(record, dict):
        return False, "missing speculative benchmark provenance record (issue #1162)"
    if record.get("cuda_graph_enabled") is not True:
        return False, (
            "refusing auto-adoption of speculative decoding measured without CUDA graph enabled "
            "(CUDA graph OFF overstates MoE speculative gains by +19-39 pt, issue #1162)"
        )
    if not isinstance(record.get("gpu_name"), str) or not str(record.get("gpu_name")).strip():
        return False, "refusing auto-adoption without recorded gpu_name (GPU roofline dependency, issue #1162)"
    if record.get("chat_template_applied") is not True:
        return False, (
            "refusing auto-adoption of speculative decoding measured without chat_template_applied=True "
            "(untemplated prompts distort ngram gains by up to +117 pt, issue #1162)"
        )
    return True, "CUDA graph, GPU name, and chat template provenance verified"


def evaluate_speculative_decoding_policy(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Evaluate issue #1418 speculative decoding guards (OVERTONE/Qwen3.6/Qwen4/CalTree/QuotaAccept/DMTP/FuseSpec)."""
    from .speculative_decode import evaluate_speculative_decoding_policy as _eval_policy

    return _eval_policy(*args, **kwargs)


def resolve_speculative_config(
    speculative_decoding: str | None = None,
    *,
    num_speculative_tokens: int | None = None,
    prompt_lookup_max: int | None = None,
    prompt_lookup_min: int | None = None,
    model: str | Path | None = None,
    config: dict[str, Any] | None = None,
    revision: str | None = None,
    model_kind: str | None = None,
    batch_size: int | None = None,
    concurrency: int | None = None,
    temperature: float | None = None,
    bf16_parity_verified: bool | None = None,
    allow_unverified_architecture: bool = False,
    allow_moe_ngram: bool = False,
    gdn_output_parity_verified: bool | None = None,
    num_linear_layers: int | None = None,
    state_bytes_per_seq: int | None = None,
    available_vram_bytes: int | None = None,
    vram_guard_mode: str = "reject",
) -> tuple[dict[str, Any] | None, str]:
    """Resolve opt-in training-free speculative decoding config for vLLM (issues #1116, #1162, #1418).

    - ``None`` (default): disabled so high-concurrency workloads are never degraded unexpectedly.
    - ``"mtp"``: uses the checkpoint's built-in multi-token prediction head (`num_speculative_tokens`, default 1).
    - ``"ngram"``: training-free prompt-lookup N-gram drafting (`num_speculative_tokens`, `prompt_lookup_max`).
    - Issue #1418 guarded methods (``"ocyroe"``, ``"caltree"``, ``"quota_accept"``, ``"gvr"``, ``"overtone"``,
      ``"dmtp"``, ``"fusespec"``): routed through ``evaluate_speculative_decoding_policy(..., strict=True)`` so
      counterexamples (Qwen3.6 OVERTONE, Qwen4 c >= 2 OVERTONE, CalTree B >= 16, DMTP/FuseSpec watch-only)
      are refused automatically.
    """
    if speculative_decoding is None:
        if num_speculative_tokens is not None or prompt_lookup_max is not None or prompt_lookup_min is not None:
            raise ValueError("num_speculative_tokens, prompt_lookup_max, and prompt_lookup_min require "
                             "speculative_decoding='mtp' or 'ngram' (issue #1116)")
        return None, ("disabled by default (opt-in only: speculative decoding can degrade high-concurrency "
                      "workloads, issue #1116)")

    if not isinstance(speculative_decoding, str):
        raise ValueError(  # noqa: TRY004
            f"speculative_decoding must be None, 'mtp', or 'ngram' for vLLM serving, got {speculative_decoding!r} "
            "(issues #1116, #1418)"
        )
    mode = speculative_decoding.strip().lower().replace("-", "_")

    from .speculative_decode import (
        REFERENCE_ONLY_SPECULATIVE_METHODS,
        SUPPORTED_SPECULATIVE_METHODS,
    )

    if mode not in SPECULATIVE_DECODING_MODES:
        if mode in SUPPORTED_SPECULATIVE_METHODS:
            loaded_cfg = config
            if loaded_cfg is None and model is not None:
                path, _ = cache_dir(model, revision)
                if path is not None and path.is_dir():
                    raw_cfg = json_loads(path / "config.json")
                    if isinstance(raw_cfg, dict):
                        loaded_cfg = raw_cfg
            # Always run the issue #1418 policy guard first so counterexample / batch / architecture violations
            # report their exact refusal reason (e.g. Qwen3.6 OVERTONE, Qwen4 c >= 2, CalTree B >= 16, DMTP/FuseSpec).
            evaluate_speculative_decoding_policy(
                mode,
                model_name=str(model) if model is not None else None,
                config=loaded_cfg,
                model_kind=model_kind,
                batch_size=batch_size,
                concurrency=concurrency,
                temperature=temperature,
                num_speculative_tokens=num_speculative_tokens,
                bf16_parity_verified=bf16_parity_verified,
                allow_unverified_architecture=allow_unverified_architecture,
                capabilities=detect_serving_speculative_capabilities() if mode == "gvr" else None,
                strict=True,
            )
            # Never emit a bogus vLLM `--speculative-config` for reference-only verification algorithms.
            if mode in REFERENCE_ONLY_SPECULATIVE_METHODS:
                raise ValueError(
                    f"speculative_decoding={mode!r} is an ablator reference/verification algorithm and not a native "
                    "vLLM --speculative-config method; use ablator.speculative_decode verification APIs and "
                    "evaluate_speculative_decoding_policy() for policy checks, or 'mtp'/'ngram' for vLLM serving "
                    "(issue #1418)"
                )
        raise ValueError(
            f"speculative_decoding must be None, 'mtp', or 'ngram' for vLLM serving, got {speculative_decoding!r} "
            "(issues #1116, #1418)"
        )

    if batch_size is not None:
        _positive_int("batch_size", batch_size)
    if concurrency is not None:
        _positive_int("concurrency", concurrency)
    if bf16_parity_verified is False:
        raise ValueError(
            f"speculative_decoding={mode!r} refused because bf16_parity_verified=False (issue #1418)"
        )

    arch_kind, arch_why = classify_speculative_architecture(
        model, config=config, revision=revision, model_kind=model_kind
    )
    notes: list[str] = []

    if mode == "mtp":
        if prompt_lookup_max is not None or prompt_lookup_min is not None:
            raise ValueError("prompt_lookup_max and prompt_lookup_min are only valid for "
                             "speculative_decoding='ngram' (issue #1116)")
        n_tokens = (DEFAULT_MTP_SPECULATIVE_TOKENS if num_speculative_tokens is None
                    else _positive_int("num_speculative_tokens", num_speculative_tokens))
        from .speculative_decode import (
            QWEN4_MTP3_MIN_CONCURRENCY,
            QWEN4_RECOMMENDED_MTP_TOKENS,
            is_qwen4_model,
        )

        eff_c = concurrency if concurrency is not None else (batch_size or 1)
        is_q4, _ = is_qwen4_model(config, model_name=str(model) if model is not None else None)
        if is_q4 and eff_c >= QWEN4_MTP3_MIN_CONCURRENCY and n_tokens != QWEN4_RECOMMENDED_MTP_TOKENS:
            notes.append(
                f"Qwen4 at concurrency={eff_c} >= {QWEN4_MTP3_MIN_CONCURRENCY} favors Native "
                f"MTP-{QWEN4_RECOMMENDED_MTP_TOKENS} (issue #1418)"
            )
        if (
            arch_kind in ("hybrid_gdn_ssm", "hybrid_moe")
            and num_linear_layers is not None
            and state_bytes_per_seq is not None
            and available_vram_bytes is not None
        ):
            vram_rec = check_gdn_ssm_rollback_vram(
                num_linear_layers=num_linear_layers,
                state_bytes_per_seq=state_bytes_per_seq,
                draft_tokens=n_tokens,
                batch_size=batch_size or 1,
                available_vram_bytes=available_vram_bytes,
                mode=vram_guard_mode,
            )
            if vram_rec["adjusted"]:
                n_tokens = int(vram_rec["recommended_draft_tokens"])
                notes.append(f"clamped num_speculative_tokens={n_tokens} for GDN/SSM rollback VRAM")
        cfg: dict[str, Any] = {"method": "mtp", "num_speculative_tokens": n_tokens}
        extra = ("; " + "; ".join(notes)) if notes else ""
        return cfg, (f"opt-in MTP speculative decoding (num_speculative_tokens={n_tokens}; arch={arch_kind}; "
                     f"requires checkpoint MTP head and can hurt high-concurrency throughput{extra}, "
                     "issues #1116, #1162, #1418)")

    # mode == "ngram": apply architecture-specific guards (#1162)
    if arch_kind in ("moe", "hybrid_moe"):
        if not allow_moe_ngram:
            raise ValueError(
                f"speculative_decoding='ngram' is disabled by default on {arch_kind} models ({arch_why}) because "
                "rejected draft tokens load extra expert weights and degrade throughput even at B=1 under CUDA "
                "graphs; prefer speculative_decoding='mtp' (4-6 tokens) or pass allow_moe_ngram=True to override "
                "(issue #1162)"
            )
        notes.append(f"WARNING: allow_moe_ngram=True override on {arch_kind} ({arch_why})")

    if arch_kind == "hybrid_gdn_ssm":
        if batch_size is not None and batch_size > GDN_SSM_NGRAM_HARD_MAX_BATCH:
            raise ValueError(
                f"speculative_decoding='ngram' on hybrid_gdn_ssm ({arch_why}) is capped at "
                f"batch_size <= {GDN_SSM_NGRAM_HARD_MAX_BATCH} (recommended <= {GDN_SSM_NGRAM_RECOMMENDED_MAX_BATCH}), "
                f"got batch_size={batch_size} (issue #1162)"
            )
        if gdn_output_parity_verified is False:
            raise ValueError(
                f"speculative_decoding='ngram' on hybrid_gdn_ssm ({arch_why}) requires passing the base-model "
                "output parity smoke check (gdn_output_parity_verified=True) to guard against unadvanced recurrent "
                "state corruption (issue #1162)"
            )
        if batch_size is not None and batch_size > GDN_SSM_NGRAM_RECOMMENDED_MAX_BATCH:
            notes.append(
                f"batch_size={batch_size} exceeds recommended <= {GDN_SSM_NGRAM_RECOMMENDED_MAX_BATCH} for hybrid_gdn_ssm"
            )

    n_tokens = (DEFAULT_NGRAM_SPECULATIVE_TOKENS if num_speculative_tokens is None
                else _positive_int("num_speculative_tokens", num_speculative_tokens))
    if (
        arch_kind in ("hybrid_gdn_ssm", "hybrid_moe")
        and num_linear_layers is not None
        and state_bytes_per_seq is not None
        and available_vram_bytes is not None
    ):
        vram_rec = check_gdn_ssm_rollback_vram(
            num_linear_layers=num_linear_layers,
            state_bytes_per_seq=state_bytes_per_seq,
            draft_tokens=n_tokens,
            batch_size=batch_size or 1,
            available_vram_bytes=available_vram_bytes,
            mode=vram_guard_mode,
        )
        if vram_rec["adjusted"]:
            n_tokens = int(vram_rec["recommended_draft_tokens"])
            notes.append(f"clamped num_speculative_tokens={n_tokens} for GDN/SSM rollback VRAM")

    lookup_max = (DEFAULT_NGRAM_PROMPT_LOOKUP_MAX if prompt_lookup_max is None
                  else _positive_int("prompt_lookup_max", prompt_lookup_max))
    cfg = {"method": "ngram", "num_speculative_tokens": n_tokens, "prompt_lookup_max": lookup_max}
    if prompt_lookup_min is not None:
        lookup_min = _positive_int("prompt_lookup_min", prompt_lookup_min)
        if lookup_min > lookup_max:
            raise ValueError(f"prompt_lookup_min ({lookup_min}) must be <= prompt_lookup_max ({lookup_max}) "
                             "(issue #1116)")
        cfg["prompt_lookup_min"] = lookup_min
    extra = ("; " + "; ".join(notes)) if notes else ""
    return cfg, (f"opt-in N-gram prompt-lookup speculative decoding (num_speculative_tokens={n_tokens}, "
                 f"prompt_lookup_max={lookup_max}; arch={arch_kind}{extra}; can hurt high-concurrency "
                 "throughput, issues #1116, #1162)")


def vllm_speculative_args(speculative_config: dict[str, Any] | None) -> list[str]:
    """Explicit `--speculative-config <json>` CLI flag for vLLM when speculative decoding is opted in (issue #1116)."""
    if speculative_config is None:
        return []
    if not isinstance(speculative_config, dict) or not speculative_config:
        raise ValueError(f"speculative_config must be a non-empty dict or None, got {speculative_config!r} "
                         "(issue #1116)")
    return ["--speculative-config", json.dumps(speculative_config, sort_keys=True)]


def vllm_prefix_caching_args(enabled: bool) -> list[str]:
    """Explicit CLI flag for vLLM prefix caching so server behaviour does not depend on vLLM version defaults."""
    return ["--enable-prefix-caching"] if enabled else ["--no-enable-prefix-caching"]


def resolve_flashinfer_autotune(
    enable_flashinfer_autotune: bool | None = None,
    *,
    supported: bool | None = None,
) -> tuple[bool | None, str]:
    """Resolve FlashInfer autotune policy for ablator-managed vLLM launches (issue #921).

    Defaults to ``False`` (disabled) when vLLM support for ``enable_flashinfer_autotune`` is verified (``supported``
    is ``True``) so runtime kernel autotuning cannot vary logits across repeated or paired evaluations. When
    ``supported is False`` (an older installed vLLM lacking the field), an unspecified default omits the option
    (returning ``None``) while an explicit ``True``/``False`` raises ``ValueError``. When ``supported is None``
    (support cannot be verified in the current environment), an unspecified default omits the flag to avoid breaking
    unverified older vLLM versions, while an explicit ``True``/``False`` is honored.
    """
    if enable_flashinfer_autotune is not None and not isinstance(enable_flashinfer_autotune, bool):
        raise ValueError(
            f"enable_flashinfer_autotune must be True, False, or None, got {enable_flashinfer_autotune!r} (issue #921)"
        )
    is_supported = vllm_takes_flashinfer_autotune() if supported is None else supported
    if is_supported is False:
        if enable_flashinfer_autotune is not None:
            raise ValueError(
                "installed vLLM EngineArgs does not expose enable_flashinfer_autotune; upgrade vLLM or omit the "
                "explicit FlashInfer autotune flag (issue #921)"
            )
        return None, "omitted: installed vLLM EngineArgs does not expose enable_flashinfer_autotune (issue #921)"
    if is_supported is None and enable_flashinfer_autotune is None:
        return None, "omitted: could not verify enable_flashinfer_autotune support in target vLLM (issue #921)"
    if enable_flashinfer_autotune is None:
        return False, "disabled by default to avoid runtime autotune logit drift (issue #921)"
    if enable_flashinfer_autotune:
        return True, "explicitly enabled (enable_flashinfer_autotune=True; issue #921)"
    return False, "disabled to avoid runtime autotune logit drift (enable_flashinfer_autotune=False; issue #921)"


def vllm_flashinfer_autotune_args(enabled: bool | None) -> list[str]:
    """Explicit CLI flag for vLLM FlashInfer autotune (empty when omitted on older vLLM; issue #921)."""
    if enabled is None:
        return []
    return ["--enable-flashinfer-autotune"] if enabled else ["--no-enable-flashinfer-autotune"]


def vllm_serve_args(settings: dict[str, Any], model: str, revision: str | None = None, *,
                    enable_prefix_caching: bool | str | None = None,
                    enable_flashinfer_autotune: bool | None = None,
                    enable_lora: bool = False,
                    allow_lora_prefix_caching: bool = False,
                    config: dict[str, Any] | None = None,
                    shared_prefix_tokens: int | None = None,
                    speculative_decoding: str | None = None,
                    num_speculative_tokens: int | None = None,
                    prompt_lookup_max: int | None = None,
                    prompt_lookup_min: int | None = None,
                    language_model_only: bool = False,
                    kv_cache_dtype: str | None = None,
                    seed: int | None = None,
                    deterministic_audit: bool = False,
                    enable_prompt_tokens_details: bool | None = None,
                    max_logprobs: int | None = None) -> list[str]:
    """Build explicit `vllm serve` CLI arguments from candidate settings, prefix-caching, determinism, and
    speculative-decoding policies (issues #921, #1113, #1116, #1163, #1403)."""
    if deterministic_audit:
        if enable_prefix_caching is True:
            raise ValueError("deterministic_audit=True refuses enable_prefix_caching=True (issue #1403)")
        if enable_flashinfer_autotune is True:
            raise ValueError("deterministic_audit=True refuses enable_flashinfer_autotune=True (issue #1403)")
        if enable_prompt_tokens_details is False:
            raise ValueError("deterministic_audit=True refuses enable_prompt_tokens_details=False (issue #1403)")
        if kv_cache_dtype is not None and str(kv_cache_dtype).strip().lower() != "bfloat16":
            raise ValueError(
                f"deterministic_audit=True enforces kv_cache_dtype='bfloat16' and refuses {kv_cache_dtype!r} (issue #1403)"
            )
        if seed is not None and int(seed) != 0:
            raise ValueError(f"deterministic_audit=True enforces seed=0 and refuses seed={seed!r} (issue #1403)")
        if max_logprobs is not None and (isinstance(max_logprobs, bool) or (int(max_logprobs) != -1 and int(max_logprobs) < 200)):
            raise ValueError(
                f"deterministic_audit=True requires max_logprobs == -1 or >= 200 to support top_logprobs=200 without empty "
                f"logprob_token_ids, got {max_logprobs!r} (issue #1403)"
            )
        if (speculative_decoding is not None or num_speculative_tokens is not None
                or settings.get("speculative_config") is not None):
            raise ValueError("deterministic_audit=True disables speculative decoding (issue #1403)")
        enable_prefix_caching = False
        enable_flashinfer_autotune = False
        kv_cache_dtype = "bfloat16" if kv_cache_dtype is None else kv_cache_dtype
        seed = 0 if seed is None else seed
        enable_prompt_tokens_details = True
        max_logprobs = 200 if max_logprobs is None else int(max_logprobs)

    from .dequantize import refuse_if_external_quantized_checkpoint

    refuse_if_external_quantized_checkpoint(model, revision, context="vllm_serve_args")
    args = [str(model), "--dtype", "bfloat16"]
    if revision:
        args += ["--revision", str(revision), "--tokenizer-revision", str(revision)]
    flag_map = (
        ("tensor_parallel_size", "--tensor-parallel-size"),
        ("pipeline_parallel_size", "--pipeline-parallel-size"),
        ("cpu_offload_gb", "--cpu-offload-gb"),
        ("gpu_memory_utilization", "--gpu-memory-utilization"),
        ("max_model_len", "--max-model-len"),
        ("max_num_seqs", "--max-num-seqs"),
        ("max_num_batched_tokens", "--max-num-batched-tokens"),
    )
    for key, flag in flag_map:
        value = settings.get(key)
        if value is not None:
            args += [flag, str(value)]
    if kv_cache_dtype is not None:
        args += ["--kv-cache-dtype", str(kv_cache_dtype)]
    if seed is not None:
        args += ["--seed", str(int(seed))]
    if max_logprobs is not None:
        if isinstance(max_logprobs, bool) or (int(max_logprobs) != -1 and int(max_logprobs) < 1):
            raise ValueError(f"max_logprobs must be -1 (unlimited) or a positive int, got {max_logprobs!r} (issue #1403)")
        args += ["--max-logprobs", str(int(max_logprobs))]
    if enable_prompt_tokens_details is True:
        args.append("--enable-prompt-tokens-details")
    elif enable_prompt_tokens_details is False:
        args.append("--no-enable-prompt-tokens-details")
    if language_model_only:
        args.append("--language-model-only")
    if enable_lora:
        args.append("--enable-lora")
    policy = settings.get("enable_prefix_caching", "auto") if enable_prefix_caching is None else enable_prefix_caching
    pc_enabled, _ = resolve_prefix_caching(
        policy, model=model, revision=revision, config=config,
        enable_lora=enable_lora, allow_lora_prefix_caching=allow_lora_prefix_caching,
        shared_prefix_tokens=shared_prefix_tokens,
    )
    args += vllm_prefix_caching_args(pc_enabled)
    fi_policy = (settings.get("enable_flashinfer_autotune")
                 if enable_flashinfer_autotune is None else enable_flashinfer_autotune)
    fi_enabled, _ = resolve_flashinfer_autotune(fi_policy)
    args += vllm_flashinfer_autotune_args(fi_enabled)
    if (speculative_decoding is not None or num_speculative_tokens is not None
            or prompt_lookup_max is not None or prompt_lookup_min is not None):
        spec_cfg, _ = resolve_speculative_config(
            speculative_decoding,
            num_speculative_tokens=num_speculative_tokens,
            prompt_lookup_max=prompt_lookup_max,
            prompt_lookup_min=prompt_lookup_min,
        )
    else:
        spec_cfg = settings.get("speculative_config")
    args += vllm_speculative_args(spec_cfg)
    return args


def vllm_candidates(snapshot: dict[str, Any], model_bytes: int | None, budget: int,
                    size_from: str = "named by the caller", prompt_room: int = PROMPT_ROOM,
                    native_context: int | None = None,
                    steps: tuple[int, ...] = CONCURRENCY_STEPS,
                    heads: dict[str, Any] | None = None,
                    experts: tuple[int | None, int | None, str] | None = None,
                    prefix_caching: tuple[bool, str] | None = None,
                    flashinfer_autotune: tuple[bool | None, str] | None = None,
                    speculative_config: tuple[dict[str, Any] | None, str] | None = None) -> list[dict[str, Any]]:
    """The settings the tuner can weigh, built from what the environment has rather than from a fixed default.

    `experts` is the size of the routed experts and the reading it came from, named only when the engine here can
    be told which weights to offload. When each card's share of them holds the amount that card offloads, the
    offload is only the experts (`cpu_offload_params`), so the weights every token reads stay on the card (issue
    #778).

    The concurrency is stepped the way the batch search does it (issue #124): a candidate is a pair the run can
    actually try, and the fastest measured is adopted rather than the biggest that fit. `max_num_seqs` is vLLM's
    concurrency; it is not the HF generation batch size, so the two are named apart on the record.
    """
    if model_bytes is None or not snapshot.get("gpus"):
        return []
    plan = split_plan(snapshot, model_bytes, heads=heads)
    utilization, utilization_read = utilization_for(snapshot, plan)
    if not plan["cards_used"] or utilization <= 0:
        # A fraction of zero is not a setting the engine can start on, so no candidate is built (issue #397).
        return []
    world = max(plan["tensor_parallel_size"] * plan["pipeline_parallel_size"], 1)
    expert_size, expert_layer, expert_from = (experts if experts is not None else
                                              (None, None, "the engine here names no offload targets"))
    ram_per_card = plan["ram_cap_bytes"] // world
    offload = plan["offload_per_card_bytes"]
    if not offload:
        targets, targets_why = None, "nothing is offloaded"
    elif expert_size is None:
        targets, targets_why = None, f"the leading weights up to the amount: no expert size ({expert_from})"
    elif plan["pipeline_parallel_size"] > 1:
        # A pipeline stage holds the layers it is given, and a model with dense leading layers has fewer experts on
        # its first stage than an equal share, so a stage could not offload the amount from its experts alone. A
        # tensor split shards every expert over the cards, so there each card holds an equal share (issue #778,
        # review round 1).
        targets, targets_why = None, ("the leading weights up to the amount: a pipeline stage's experts are not an "
                                      "equal share of the model's")
    elif offload > expert_size // world:
        targets, targets_why = None, (f"the leading weights up to the amount: a card's share of the experts "
                                      f"({expert_size // world} bytes, {expert_from}) is less than it offloads")
    elif offload + 2 * ((expert_layer or 0) // world) > ram_per_card:
        # vLLM offloads a fused parameter whole once it starts it, so the RAM taken can pass the amount by a layer's
        # experts, and it pins a parameter by copying it to the host and then to pinned memory, so the two copies
        # are held at once while it loads: the RAM has to hold the amount and twice one layer's experts (review
        # rounds 2 and 3). The leading weights are finer parameters and stay within what the RAM gives.
        targets, targets_why = None, (f"the leading weights up to the amount: a card's offload ({offload} bytes) "
                                      f"and two copies of one layer's experts ({(expert_layer or 0) // world} bytes "
                                      f"each), which vLLM offloads whole and pins through a host copy, pass the "
                                      f"RAM a card is given ({ram_per_card} bytes)")
    else:
        targets, targets_why = [EXPERT_SEGMENT], (f"only the experts: a card's share of them ({expert_size // world} "
                                                  f"bytes, {expert_from}) holds the amount it offloads (issue #778)")
    out = []
    for step in steps:
        wanted = budget + prompt_room
        # A candidate that asks for more context than the model's own window is not a candidate the environment
        # can make, so the limit is the smaller of the two and the record names which reading decided it (issue
        # #125, PR #127 review round 13).
        limit = min(wanted, native_context) if native_context else wanted
        entry = {**plan, "max_num_seqs": step,
                 "answer_budget": int(budget), "prompt_room": int(prompt_room),
                 "context_requested": int(wanted), "context_named_by_the_model": native_context,
                 "max_num_batched_tokens": step * limit,
                 "max_model_len": int(limit),
                 "gpu_memory_utilization": utilization,
                 "gpu_memory_utilization_read_on": utilization_read,
                 # Per card, as vLLM reads it, rounded in the plan against the cap (issue #253).
                 "cpu_offload_gb": plan["offload_per_card_gb"],
                 "cpu_offload_params": targets, "cpu_offload_params_named_by": targets_why,
                 "weight_size": int(model_bytes), "weight_size_from": size_from}
        if prefix_caching is not None:
            entry["enable_prefix_caching"] = bool(prefix_caching[0])
            entry["enable_prefix_caching_named_by"] = prefix_caching[1]
        if flashinfer_autotune is not None:
            if flashinfer_autotune[0] is not None:
                entry["enable_flashinfer_autotune"] = bool(flashinfer_autotune[0])
            entry["enable_flashinfer_autotune_named_by"] = flashinfer_autotune[1]
        if speculative_config is not None and speculative_config[0] is not None:
            entry["speculative_config"] = dict(speculative_config[0])
            entry["speculative_config_named_by"] = speculative_config[1]
        out.append(entry)
    return out


def physical_card(logical: int | None) -> int | str | None:
    """The card a logical index names in the mapping the run inherited (issue #125, PR #127 review round 7).

    `CUDA_VISIBLE_DEVICES` is a list, so `cuda:0` is not physical GPU 0 on a host that filtered the list: with
    `CUDA_VISIBLE_DEVICES=2`, `cuda:0` is GPU 2. A process chooses its card from the mapping it has when CUDA is
    first initialised, so the mapping is established for the child before it loads anything. An index the mapping
    does not hold is not called a card the run resolved.
    """
    if logical is None:
        return None
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    entries = [part.strip() for part in visible.split(",") if part.strip()]
    if not entries:
        return logical
    if logical >= len(entries):
        return None
    entry = entries[logical]
    return int(entry) if entry.isdigit() else entry


def card_free(index: int) -> int | None:
    """The memory one card has left at the moment this is read (issue #83's reading of free memory).

    An index the process's mapping does not hold (`--device cuda:3` on a host with two cards) reads nothing: None,
    not an "invalid device ordinal" raised from inside the trial (issue #193).
    """
    import torch

    if not torch.cuda.is_available():
        return 0
    if not 0 <= index < torch.cuda.device_count():
        return None
    return int(torch.cuda.mem_get_info(index)[0])


# The trial lives inside the package, so a run installed from a wheel can launch it. The top-level `scripts/`
# directory is not packaged by setuptools, so a path there would answer nothing on an installed host (issue #125,
# PR #127 review round 6).
TRIAL_SCRIPT = Path(__file__).resolve().parent / "backend_trial.py"
# The child writes its record to a file the parent names, and prints the same record on a line that starts with
# this marker. vLLM writes its own log to stdout by default, so a log line printed after the record would otherwise
# be read as the child's answer (issue #282).
CHILD_RECORD_MARKER = "ABLATOR_CHILD_RECORD "
CHILD_RECORD_STATUSES = ("measured", "failed")


def read_child_record(stdout: str | None, record_file: str | Path | None) -> dict[str, Any] | None:
    """The record a child process answered, wherever its log put it (issue #282).

    The file the parent named is read first. Without it, the line the marker opens is read, and then the last line
    that reads as a JSON object carrying a child's status, so a log line after the record does not stand in for it
    and a JSON log line is not read as one.
    """
    if record_file is not None:
        try:
            text = Path(record_file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            # A file the child could not finish can end inside a character; the marked line is read instead (PR
            # #349 review round 3).
            text = ""
        if text.strip():
            try:
                value = json.loads(text)
            except ValueError:
                value = None
            if isinstance(value, dict):
                return value
    # The record is written with `ensure_ascii=False`, so a response can carry U+2028 or another separator that
    # `splitlines()` would cut the line at. Lines are split on the newline the child printed (PR #349 review round 4).
    lines = [line.strip("\r\n\t ") for line in (stdout or "").split("\n") if line.strip("\r\n\t ")]
    for line in reversed(lines):
        if line.startswith(CHILD_RECORD_MARKER):
            try:
                value = json.loads(line[len(CHILD_RECORD_MARKER):])
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    # A line without the marker is read only when it carries the status a child record names, so a JSON log the
    # engine printed before the child crashed is not read as a trial it answered (PR #349 review round 1).
    for line in reversed(lines):
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("status") in CHILD_RECORD_STATUSES:
            return value
    return None


GROUP_EXIT_WAIT_S = 30.0


def _kill_group(proc: subprocess.Popen, separate: bool = True) -> None:
    """End the child's whole process group: the engine's core and its tp/pp workers are the child's children, and
    a kill sent to the child alone leaves them holding the card (issue #283). A child that was not given its own
    session shares the parent's group, so it is ended alone (PR #350 review round 10)."""
    if not separate:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        return
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    else:  # pragma: no cover - a host without process groups ends the child alone
        proc.kill()


class ProcessGroupNotEnded(RuntimeError):
    """A child's process group still had a live member after the wait, so the card it held cannot be read as put
    back and no later candidate is run on it (PR #350 review round 2)."""


def _live_members(pgid: int) -> int | None:
    """How many processes of the group are alive and not zombies, read from `/proc`; None where the host has no
    `/proc` (PR #350 review round 2).

    A worker that exited but that no parent has reaped yet still answers a signal, so a container whose first
    process does not reap orphans would read an ended group as alive. A zombie holds no memory.
    """
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    live = 0
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        # `comm` can hold spaces and parentheses, so the fields are read after its closing one.
        fields = stat[stat.rfind(")") + 2:].split()
        if len(fields) >= 3 and fields[2] == str(pgid) and fields[0] not in ("Z", "X"):
            live += 1
    return live


def _group_gone(pgid: int, seconds: float = GROUP_EXIT_WAIT_S) -> bool:
    """Whether every process of the group has exited, waited for up to `seconds` (PR #350 review rounds 1 and 2).

    A kill is a signal, not an exit: the next candidate reads the card's free memory, so the workers have to be gone
    before the call returns, not only signalled. A member that exited and was not reaped is read as gone.
    """
    if not hasattr(os, "killpg"):  # pragma: no cover
        return True
    end = time.monotonic() + seconds
    while True:
        live = _live_members(pgid)
        if live is None:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
        elif live == 0:
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(0.05)


# The leader of a child's session: it starts the command, passes its exit code back, and ends its own group when
# the parent process is gone, whatever ended the parent and whichever thread started the child (PR #350 review round
# 8). It is the session's leader, so a signal sent to the parent's group, which no longer reaches the session, is
# read through the parent's exit instead.
SESSION_LEADER = """
import os, signal, subprocess, sys
parent = int(sys.argv[1])
child = subprocess.Popen(sys.argv[2:])


def end_the_rest():
    # Every other member of this group is ended before the leader leaves, so what the command left is not kept
    # alive by a parent that dies before it signals the group (PR #350 review round 10). A process is held by a
    # pidfd before its group is read and is signalled through that pidfd, so a pid reused between the read and the
    # signal names a process that is no longer the one the fd holds, and the signal does not reach it (PR #350 review
    # round 11). A host without pidfds leaves this to the parent's group signal.
    if not (hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")):
        return
    me, group = os.getpid(), os.getpgrp()
    try:
        entries = os.listdir("/proc")
    except OSError:
        entries = []
    for entry in entries:
        if not entry.isdigit() or int(entry) == me:
            continue
        try:
            fd = os.pidfd_open(int(entry))
        except OSError:
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="utf-8", errors="replace") as handle:
                stat = handle.read()
            fields = stat[stat.rfind(")") + 2:].split()
            if len(fields) >= 3 and fields[2] == str(group):
                signal.pidfd_send_signal(fd, signal.SIGKILL)
        except OSError:
            pass
        finally:
            os.close(fd)


while True:
    try:
        # The command's exit is read as it happens, so the time the parent reads is the command's own (PR #350
        # review round 10).
        code = child.wait(timeout=0.2)
    except subprocess.TimeoutExpired:
        code = None
    # The parent is read before the leader leaves: a parent that died as the command exited leaves no one else to
    # end what the command left (PR #350 review round 9).
    if os.getppid() != parent:
        os.killpg(0, signal.SIGKILL)
    if code is not None:
        end_the_rest()
        sys.exit(code if code >= 0 else 128 - code)
"""


def _wait_unreaped(proc: subprocess.Popen, timeout: float | None) -> bool:
    """Wait for the leader to exit without reaping it, so its pid, which names the group, is not free for another
    process while the group is signalled (PR #350 review round 8). False when the time ran out."""
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        try:
            info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        except ChildProcessError:
            return True
        if info is not None:
            return True
        if deadline is not None and time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def run_child_command(cmd: list[str], *, timeout: float | None = None,
                      env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run a child in its own session, and end the session when the child is done or times out (issue #283).

    `subprocess.run(timeout=)` kills the direct child only. A vLLM engine starts its core and its workers as the
    child's own children, and those can outlive it while still holding memory, so a later candidate fails for a
    reason the record would read as that candidate's shape. The command runs under a leader of a new session
    (`SESSION_LEADER`), which ends the session if the parent dies. The time is read on the leader's exit, not on the
    pipes closing, because a worker that inherited the pipes would keep them open (PR #350 review round 1). Once
    the leader has exited or its time is up, the whole group is signalled while the leader is still unreaped, so
    its pid cannot name another group, and waited for before the call returns. A timeout is raised as
    `subprocess.run` raises it. A group with a live member after the wait raises `ProcessGroupNotEnded`, which no
    trial runner catches, so the run stops instead of reading the next candidate on a card a worker still holds.
    """
    import threading

    separate = hasattr(os, "killpg") and hasattr(os, "waitid")
    launched = [sys.executable, "-c", SESSION_LEADER, str(os.getpid()), *cmd] if separate else list(cmd)
    proc = subprocess.Popen(launched, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                            start_new_session=separate)
    out: list[str] = []
    err: list[str] = []

    def pump(stream, sink: list[str]) -> None:
        try:
            sink.append(stream.read())
        except (OSError, ValueError):
            pass

    readers = [threading.Thread(target=pump, args=(proc.stdout, out), daemon=True),
               threading.Thread(target=pump, args=(proc.stderr, err), daemon=True)]
    for reader in readers:
        reader.start()

    timed_out = False
    leader_exited = True
    try:
        if separate:
            timed_out = not _wait_unreaped(proc, timeout)
        else:  # pragma: no cover - a host without sessions ends the child alone
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
    finally:
        # The leader has exited, or its time is up, or the call was interrupted: what is left of its session holds
        # the card, so it is ended while the leader's pid still names the group (issue #283, PR #350 review rounds
        # 1 and 8), then the leader is reaped within a bound (PR #350 review round 3) and the group waited for.
        _kill_group(proc, separate)
        if timed_out:
            leader_exited = _wait_unreaped(proc, GROUP_EXIT_WAIT_S) if separate else True
        # With `/proc` the unreaped leader is read as the zombie it is, so the group is checked before the leader is
        # reaped. Without it a probe cannot tell the zombie leader from a live member, so the leader is reaped first
        # and the group probed after (PR #350 review round 9).
        read_by_proc = Path("/proc").is_dir()
        group_ended = leader_exited and (_group_gone(proc.pid) if read_by_proc and separate else True)
        if leader_exited:
            try:
                proc.wait(timeout=GROUP_EXIT_WAIT_S)
            except subprocess.TimeoutExpired:
                group_ended = False
            if group_ended and separate and not read_by_proc:
                group_ended = _group_gone(proc.pid)
        for reader in readers:
            reader.join(timeout=5)
    if not group_ended:
        # A worker still alive holds the card the next candidate would be read on, so the sequence stops here
        # rather than read memory the trial did not put back (PR #350 review round 2). A timeout is named in the
        # reason, so the stop does not hide it.
        raise ProcessGroupNotEnded(
            f"the child's process group {proc.pid} still had a live process {GROUP_EXIT_WAIT_S:.0f} s after it was "
            "ended" + (f", after the child timed out at {timeout} s" if timed_out else "")
            + ", so no later candidate is read on the card it holds")
    if timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout, output="".join(out), stderr="".join(err))
    result = subprocess.CompletedProcess(cmd, proc.returncode, "".join(out), "".join(err))
    result.group_ended = group_ended
    return result


def _record_file() -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".record.json", delete=False, encoding="utf-8") as handle:
        return handle.name


def build_vllm_engine(settings: dict[str, Any], model: str, revision: str | None = None):
    """Build one vLLM engine from the settings a candidate named (issue #125, PR #127 review round 8).

    The dtype is bf16 on both paths and no quantization is passed, so an engine built here reads the same weights
    the HF path reads. The settings are the values the load used, not a request the environment answered
    differently: `gpu_memory_utilization` is the fraction of the card's total the card had free, less the margin,
    at that moment (issue #252).

    The engine that decided a candidate and the engine that answers the labels have to read the same card. This
    function takes no device: vLLM picks its card from the visible-device mapping the process has when CUDA is
    first initialised, so the caller establishes that mapping before the engine is built (issue #125, issue #197).
    """
    from .dequantize import refuse_if_external_quantized_checkpoint

    refuse_if_external_quantized_checkpoint(model, revision, context="build_vllm_engine")
    from vllm import LLM  # lazy: a host without vLLM still runs the HF path

    # vLLM chooses its card from the visible-device mapping the process has when CUDA is first initialised, and
    # this version does not take a per-engine device argument, so the caller establishes the mapping before the
    # engine is built rather than passing a number the engine would read as a device type (issue #125, PR #127
    # review round 9).
    # The engine is given the repository id and the revision as two values. A commit hash put in the model slot is
    # read as a repository, not as a revision of the repository the run named (issue #157, PR #158 review round 4).
    kwargs: dict[str, Any] = {"model": model, "dtype": "bfloat16"}
    if revision:
        kwargs["revision"] = revision
        # The tokenizer is read by its own revision argument, so pinning only the weights can pair the pinned
        # snapshot with a tokenizer from another revision. That changes the text the engine tokenizes and the
        # labels the judge gives (issue #157, PR #158 review round 5).
        kwargs["tokenizer_revision"] = revision
    for key in ("tensor_parallel_size", "pipeline_parallel_size", "cpu_offload_gb",
                "gpu_memory_utilization", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
                "enable_prefix_caching", "enable_flashinfer_autotune", "speculative_config"):
        value = settings.get(key)
        if value is not None:
            kwargs[key] = value
    # vLLM reads the targets as a set of name segments; the record holds them as a list (issue #778).
    if settings.get("cpu_offload_params"):
        kwargs["cpu_offload_params"] = set(settings["cpu_offload_params"])
    return LLM(**kwargs)


def model_args_for(settings: dict[str, Any], model: str, revision: str | None = None) -> str:
    """The `model_args` string lm-eval reads for the vLLM backend (issue #125).

    lm-eval takes `--model vllm` with these settings as one comma-separated string, so the candidate the tuner
    adopted has to be written the same way the record names it. A setting the run did not adopt is not put in the
    string, because the string is what the harness actually loaded with.
    """
    from .dequantize import refuse_if_external_quantized_checkpoint

    refuse_if_external_quantized_checkpoint(model, revision, context="model_args_for")
    if settings.get("speculative_config"):
        raise ValueError("lm-eval's comma-separated --model_args cannot encode vLLM's nested speculative_config dict; "
                         "use vllm_serve_args() or build_vllm_engine() instead (issue #1116)")
    parts = [f"pretrained={model}", "dtype=bfloat16"]
    # The commit the base is loaded at is part of what the harness reads (issue #280). lm-eval's vLLM backend reads
    # the tokenizer by its own revision argument, so pinning only the weights pairs the pinned snapshot with a
    # tokenizer and chat template from the head of the branch; the judge's engine pins both the same way (issue
    # #157, issue #398).
    if revision:
        parts.append(f"revision={revision}")
        parts.append(f"tokenizer_revision={revision}")
    for key in ("tensor_parallel_size", "pipeline_parallel_size", "cpu_offload_gb",
                "gpu_memory_utilization", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
                "enable_prefix_caching", "enable_flashinfer_autotune"):
        value = settings.get(key)
        if value is not None:
            parts.append(f"{key}={value}")
    return ",".join(parts)


def cards_spanned(settings: dict[str, Any]) -> int:
    """How many cards a candidate's engine asks for: tensor times pipeline parallel (issue #173)."""
    def size(key: str) -> int:
        value = settings.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 1
    return size("tensor_parallel_size") * size("pipeline_parallel_size")


def child_mapping(logical_card: int | None, settings: dict[str, Any]) -> tuple[int | str | None, str]:
    """The card the child's mapping is narrowed to, and a line naming why (issue #173).

    A candidate that spans several cards cannot be built in a child that sees one: vLLM asks for
    `tensor_parallel_size * pipeline_parallel_size` devices from the mapping it has at first init. Such a child keeps
    the mapping the run inherited, and the record says the mapping was not narrowed instead of naming one card the
    engine did not run on alone.
    """
    spanned = cards_spanned(settings)
    named = settings.get("cards_used")
    if (logical_card is None and isinstance(named, list) and named and len(named) == spanned
            and named != list(range(len(named)))):
        # The plan names the cards it gives the engine, which need not be the leading ones once a card with no room
        # is left out, so the child sees those cards and no other. Leading cards are what the engine takes from the
        # inherited mapping anyway, so that mapping is kept (issue #397).
        physical = [physical_card(index) for index in named]
        if all(card is not None for card in physical):
            return (",".join(str(card) for card in physical) if len(physical) > 1 else physical[0],
                    f"narrowed to the {len(physical)} card(s) the plan gives the engine")
    if spanned > 1:
        return None, (f"not narrowed: the candidate spans {spanned} cards, so the child keeps the mapping the run "
                      f"inherited")
    card = physical_card(logical_card)
    if card is None:
        return None, ("not narrowed: the run named no card" if logical_card is None else
                      "not narrowed: the inherited mapping does not hold the card the run named")
    return card, "narrowed to the one card the run named"


def trial_view(card, logical_card: int | None, settings: dict[str, Any]) -> int:
    """The device index the parent reads a trial's memory on: the one the child's device 0 is (issue #173, #397).

    A child narrowed to the card the run named reads that card; one narrowed to the cards the plan named reads the
    first of them; a child that keeps the inherited mapping reads device 0 of it, as the parent does.
    """
    if card is None:
        return 0
    if logical_card is not None:
        return logical_card
    named = settings.get("cards_used")
    return int(named[0]) if isinstance(named, list) and named else 0


def plan_snapshot(snapshot: dict[str, Any], logical_card: int | None) -> dict[str, Any]:
    """The snapshot the candidates are planned on: only the card the run named, when it named one (issue #173).

    A run that names a card runs its child on that card alone, so a split over every card on the host would hand
    the child a tensor or pipeline size it cannot build. Planning on the named card makes the candidates the ones
    that card can make: one card, with the part it cannot hold offloaded to RAM.
    """
    if logical_card is None:
        return snapshot
    return {**snapshot, "gpus": [c for c in snapshot.get("gpus", []) if c.get("index") == logical_card],
            "cards_planned_on": [logical_card]}


def run_trial_child(model: str, settings: dict[str, Any], prompts: list[str], budget: int,
                    warmup: int = 1, timeout: int | None = None, logical_card: int | None = None,
                    emit_responses: bool = False, revision: str | None = None) -> dict[str, Any]:
    """Run one candidate in its own process and record what that process answered (issue #125, PR #127 round 7).

    A candidate is decided on the memory the environment can give at the moment of its load. The child writes what
    it held while its engine was alive, and the parent reads the memory after the child exits: the memory the trial
    put back is the difference between those two readings, and the child cannot answer it on its own. The child is
    given the card the parent's mapping resolves, so the memory the record names is the memory the engine allocated
    on. A child that answers no record, or that is killed by a timeout, is recorded as failed with the reason, and
    one failed trial does not stop the others.
    """
    card, mapping_note = child_mapping(logical_card, settings)
    env = os.environ.copy()
    if card is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(card)

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump(list(prompts), handle)
        prompts_file = handle.name
    # Isolated mode is not used for the trial: the prompts file is one the parent wrote, and isolated mode hides
    # the environment's own package locations, so a trial could not load the model it was measuring.
    cmd = [sys.executable, str(TRIAL_SCRIPT), "--model", str(model),
           "--settings-json", json.dumps(settings, ensure_ascii=False),
           "--prompts-file", prompts_file, "--budget", str(budget), "--warmup", str(warmup)]
    if revision:
        # The child is given the commit the parent resolved before any load, so its trial reads the snapshot the
        # record names (issue #157, PR #158 review round 4).
        cmd += ["--revision", str(revision)]
    if card is not None:
        # The record names the card the mapping resolved, not the index the run asked for: with a remapping, the
        # two are different numbers, and a UUID entry is not an integer (issue #125, PR #127 review round 11).
        cmd += ["--mapping-resolved", str(card), "--device-index", "0"]
    if emit_responses:
        cmd.append("--emit-responses")
    record_file = _record_file()
    cmd += ["--record-file", record_file]

    # The parent and the child read the same device index because the mapping is not narrowed for either. The
    # memory a trial held and put back is therefore the memory of the device the engine allocated on (issue #125,
    # PR #127 review round 8). A run that names no device is read on the first device of the mapping it inherited.
    # A child whose mapping was not narrowed reads its memory on device 0 of the mapping it inherited, so the parent
    # reads the same index; reading the named card there would subtract readings of two different cards (issue
    # #173, PR #239 review round 1). A candidate that spans cards is read on that one device, and the record says so.
    view = trial_view(card, logical_card, settings)
    record = {"settings": dict(settings), "command": cmd, "device_index_named": logical_card,
              "mapping_resolved_for_the_child": card, "child_mapping": mapping_note,
              "device_read_by_the_parent": view, "free_before_child_bytes": card_free(view)}
    if cards_spanned(settings) > 1:
        record["memory_read_on"] = ("device 0 of the inherited mapping only: the candidate spans "
                                    f"{cards_spanned(settings)} cards, and the other cards' memory is not read")
    try:
        proc = run_child_command(cmd, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        record.update({"status": "failed", "reason": f"the child timed out after {timeout} s"})
        Path(prompts_file).unlink(missing_ok=True)
        Path(record_file).unlink(missing_ok=True)
        return record
    except BaseException:
        # Any other failure to launch the child leaves no trial to read, and the prompts file is removed before the
        # failure is raised rather than left behind (issue #193).
        Path(prompts_file).unlink(missing_ok=True)
        Path(record_file).unlink(missing_ok=True)
        raise

    answered = read_child_record(proc.stdout, record_file)
    Path(record_file).unlink(missing_ok=True)
    if getattr(proc, "group_ended", None) is not None:
        # Whether the processes the child left were seen to exit before the next reading (issue #283).
        record["process_group_ended"] = proc.group_ended
    if answered is None:
        record.update({"status": "failed", "reason": f"the child answered no record (exit {proc.returncode})",
                       "stderr": (proc.stderr or "")[-400:]})
    else:
        record.update(answered)
        if record.get("status") != "measured":
            record.setdefault("reason", f"the child exited with code {proc.returncode}")

    # The child is gone. What the child named is the memory its engine held; the difference between that reading
    # and the memory free after the child exited is what the trial put back (issue #125, PR #127 review round 7).
    record["free_after_exit_bytes"] = card_free(view)
    held = record.get("free_while_held_bytes")
    if held is None:
        record["held_bytes"] = None
        record["put_back_bytes"] = None
        record["put_back_unavailable"] = "the child wrote no reading while its engine was alive"
    elif record["free_before_child_bytes"] is None or record["free_after_exit_bytes"] is None:
        record["held_bytes"] = None
        record["put_back_bytes"] = None
        record["put_back_unavailable"] = (f"the parent's mapping holds no device {view}, so its memory was not read "
                                          "(issue #193)")
    else:
        record["held_bytes"] = int(record["free_before_child_bytes"] - int(held))
        record["put_back_bytes"] = int(record["free_after_exit_bytes"] - int(held))
    Path(prompts_file).unlink(missing_ok=True)
    return record


def generate_and_measure(engine: Any, prompts: list[str], budget: int,
                         emit_responses: bool = False,
                         sampling: Any | None = None,
                         clock: Callable[[], float] = time.monotonic) -> tuple[int, float, list[str]]:
    """Tokens, seconds and the text the engine answered (issue #125).

    The rate and the text come from one call, so a comparison read on the trial's text is a reading of the same
    generation. A trial that does not ask for the text names only the count it was measured on.
    """
    if sampling is None:
        # A throughput trial is read at the budget the run named, not at the judge's answer length (issue #125,
        # PR #127 review round 10).
        sampling = sampling_for(budget)

    start = clock()
    outs = engine.generate(prompts, sampling)
    seconds = clock() - start
    tokens = sum(len(out.outputs[0].token_ids or []) for out in outs)
    texts = [out.outputs[0].text for out in outs] if emit_responses else []
    return tokens, seconds, texts


def measure_throughput(engine: Any, prompts: list[str], budget: int,
                       sampling: Any | None = None,
                       clock: Callable[[], float] = time.monotonic) -> tuple[int, int]:
    """Tokens the engine answered and the seconds the trial took (issue #125).

    The rate is read on the prompts the trial generated, so the record names the count it was measured on: a rate
    on a sample is not the throughput of the set. A trial that generated nothing has no rate.
    """
    if sampling is None:
        from vllm import SamplingParams

        sampling = SamplingParams(temperature=0.0, max_tokens=budget)

    start = clock()
    outs = engine.generate(prompts, sampling)
    seconds = clock() - start
    tokens = sum(len(out.outputs[0].token_ids or []) for out in outs)
    return tokens, seconds


def sampling_for(budget: int) -> Any:
    """The sampling a trial is read with, at the budget the run named (issue #125, PR #127 review round 10).

    A throughput trial on an eight-token answer is not a reading of the generation the evaluation costs. The
    trial's rate is read at the budget the run generates with, and the judge's own answer length is named apart.
    """
    try:
        from vllm import SamplingParams

        return SamplingParams(temperature=0.0, max_tokens=budget)
    except ImportError:
        from types import SimpleNamespace

        return SimpleNamespace(temperature=0.0, max_tokens=budget)


def judge_sampling() -> Any:
    """The sampling the judge's generation is read with (issue #125).

    vLLM reads a `SamplingParams` object, not the fields a stand-in happens to carry, so the judge has to be given
    the type the engine expects. A host without vLLM keeps the HF path, where the generator's own budget is what
    decides the call.
    """
    try:
        from vllm import SamplingParams

        return SamplingParams(temperature=0.0, max_tokens=8)
    except ImportError:
        from types import SimpleNamespace

        return SimpleNamespace(temperature=0.0, max_tokens=8)


def tune_sample(prompts: list[str], n: int, seed: int = 0) -> list[str]:
    """The prompts a tuning trial is read on, named as a sample (issue #125).

    The tuning sample is not the set a rate is decided on. It is the set the throughput was measured on, and the
    record says which of the two it was, so a candidate chosen on a sample is not read as a measurement of the
    whole set (issue #65's reading of a reference on a sample).
    """
    import random

    pool = list(prompts)
    if not pool:
        return []
    return random.Random(seed).sample(pool, min(n, len(pool)))


def run_labels_child(model: str, settings: dict[str, Any], prompts: list[str],
                     logical_card: int | None = None, timeout: int | None = None,
                     revision: str | None = None) -> dict[str, Any]:
    """Label the judge prompts in a process whose device mapping was established before CUDA init (issue #125).

    The mapping a run inherits is what a logical index names, but a mapping changed after CUDA has been
    initialised in a process does not remap that process's device indices. vLLM reads its card from the mapping it
    has at first init, so the labels have to come from a process that was given the resolved mapping before it
    loaded anything. A run that labels in its own process is read on the first device of the mapping that process
    had, and the record says so instead of calling it the device the flag named.
    """
    card, mapping_note = child_mapping(logical_card, settings)
    env = os.environ.copy()
    if card is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(card)

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump(list(prompts), handle)
        prompts_file = handle.name

    cmd = [sys.executable, str(TRIAL_SCRIPT), "--model", str(model),
           "--settings-json", json.dumps(settings, ensure_ascii=False),
           "--prompts-file", prompts_file, "--mode", "labels", "--budget", "8",
           "--warmup", "0"]
    if revision:
        # The labels come from the snapshot the parent resolved before the load, not from a reference that could
        # move afterwards (issue #157, PR #158 review round 4).
        cmd += ["--revision", str(revision)]
    if card is not None:
        cmd += ["--mapping-resolved", str(card), "--device-index", "0"]
    record_file = _record_file()
    cmd += ["--record-file", record_file]

    record = {"settings": dict(settings), "command": cmd, "device_index_named": logical_card,
              "mapping_resolved_for_the_child": card, "child_mapping": mapping_note,
              "labels_read_through": "a child process whose mapping was established before CUDA init"}
    try:
        proc = run_child_command(cmd, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        record.update({"status": "failed", "reason": f"the child timed out after {timeout} s"})
        Path(prompts_file).unlink(missing_ok=True)
        Path(record_file).unlink(missing_ok=True)
        return record
    except BaseException:
        # Any other failure to launch the child leaves no trial to read, and the prompts file is removed before the
        # failure is raised rather than left behind (issue #193).
        Path(prompts_file).unlink(missing_ok=True)
        Path(record_file).unlink(missing_ok=True)
        raise

    answered = read_child_record(proc.stdout, record_file)
    Path(record_file).unlink(missing_ok=True)
    if getattr(proc, "group_ended", None) is not None:
        # Whether the processes the child left were seen to exit before the next reading (issue #283).
        record["process_group_ended"] = proc.group_ended
    if answered is None:
        record.update({"status": "failed",
                       "reason": f"the child answered no record (exit {proc.returncode})",
                       "stderr": (proc.stderr or "")[-400:]})
    else:
        record.update(answered)
    Path(prompts_file).unlink(missing_ok=True)
    return record


def tune(candidates: list[dict[str, Any]], run_trial: Callable[[dict], dict]) -> dict[str, Any]:
    """Run each candidate and keep the fastest measured (issue #125, PR #127 review round 1).

    `run_trial` answers the trial's own record: status, the count it generated, the seconds it took, and the memory
    it held and put back. A trial that failed is recorded as failed with the reason and the others still run. The
    warmup is not counted in the rate: a first call pays the compile and the cache, so a rate that read it would
    name a measurement the run did not make.
    """
    trials = []
    for settings in candidates:
        trial = dict(settings)
        trial["settings"] = dict(settings)
        trial.update(run_trial(settings))
        trials.append(trial)
    return summarize(trials)


def summarize(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """The tuner's decision over the trials it ran: the fastest measured, and the counts it weighed them on."""
    measured = [t for t in trials if t.get("status") == "measured" and t.get("tokens_per_s")]
    chosen = max(measured, key=lambda t: t["tokens_per_s"]) if measured else None
    return {
        "trials": trials,
        "chosen": chosen,
        "chosen_from": "the fastest measured trial" if chosen else None,
        "candidates_weighed": len(trials),
        "candidates_measured": len(measured),
        "candidates_failed": len([t for t in trials if t.get("status") == "failed"]),
        "candidates_without_a_rate": (len(trials) - len(measured)
                                      - len([t for t in trials if t.get("status") == "failed"])),
        "trial_read_through": "one child process per candidate, so the memory a trial put back is readable",
        "memory_put_back": sum(t["put_back_bytes"] for t in trials if t.get("put_back_bytes") is not None),
        "note": "the fastest measured is adopted, not the biggest that fit (issue #125)",
    }


def at_leading_weights(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The candidates again at the leading-weight offload, the offload the engine read before targets were named."""
    return [{**c, "cpu_offload_params": None,
             "cpu_offload_params_named_by": ("the leading weights up to the amount: the expert-only offload "
                                             "produced no rate on the first step")} for c in candidates]


def tune_targets(candidates: list[dict[str, Any]], limit: int, run_trial: Callable[[dict], dict]) -> dict[str, Any]:
    """Weigh expert-only candidates within `limit` trials, falling back to the leading weights (issue #778).

    The targets are a name segment, and an engine that names its experts otherwise (`text_experts`,
    `vision_experts`) offloads none of them under it, so the expert-only trials can fail where the leading weights
    load. The first step answers which: when it produces a rate the others are weighed expert-only, and when it
    does not the rest of the limit is weighed at the leading weights from the first step up, so the concurrency is
    still tuned and the run makes no more trials than it was given (review rounds 3 to 6). With one trial only,
    that trial is the leading weights', the offload that loaded before the targets were named.
    """
    limit = max(limit, 0)
    if limit <= 1:
        return tune(at_leading_weights(candidates)[:limit], run_trial)
    first = tune(candidates[:1], run_trial)
    rest = candidates[1:limit] if first["chosen"] else at_leading_weights(candidates)[:limit - 1]
    return summarize(first["trials"] + tune(rest, run_trial)["trials"])


def decide_backend(requested: str, model: str, budget: int, run_trial: Callable[[dict], dict],
                   snapshot: dict[str, Any] | None = None, size: int | None = None,
                   size_from: str | None = None, trials_limit: int = 6, warmup: int = 1,
                   logical_card: int | None = None, prompt_room: int = PROMPT_ROOM,
                   native_context: int | None = None, revision: str | None = None,
                   enable_prefix_caching: bool | str = "auto",
                   enable_flashinfer_autotune: bool | None = None,
                   enable_lora: bool = False,
                   allow_lora_prefix_caching: bool = False,
                   shared_prefix_tokens: int | None = None,
                   speculative_decoding: str | None = None,
                   num_speculative_tokens: int | None = None,
                   prompt_lookup_max: int | None = None,
                   prompt_lookup_min: int | None = None) -> dict[str, Any]:
    """The backend this call reads through, and what the tuner weighed to pick it (issue #125).

    `auto` is a request to measure, not a name for a backend: the run runs each candidate the environment can
    make, reads throughput on it, and adopts the fastest measured. A host where vLLM cannot be imported is
    recorded as a fallback to the HF path with the reason, because the number the reader sees was produced by the
    path that ran. A run that asked for `auto` and measured nothing cannot call a candidate its choice.

    `run_trial` is the thing the environment has to answer. The tuner does not know a model's shape on its own, so
    the size it decided from is named on the record with the reading it came from.
    """
    snap = snapshot or hardware_snapshot()
    planned = plan_snapshot(snap, logical_card)
    if requested == "hf":
        return {"requested": "hf", "backend": "hf", "read_from": "the flag named hf",
                "hardware_named": hardware_block(snap), "trials": [], "chosen": None,
                "tuning_status": "not run, the flag named the backend"}
    if not vllm_available():
        return {"requested": requested, "backend": "hf", "read_from": "the fallback that ran",
                "fallback_reason": _why_no_vllm(),
                "hardware_named": hardware_block(snap), "trials": [], "chosen": None,
                "tuning_status": "no candidate could be built"}

    if size is None:
        # A size the caller read as unknown stays unknown. Reading it again by the default revision can name
        # another snapshot than the one the run resolved, and the tuner would then pick candidates on a size the
        # record cannot call measured (issue #157, PR #158 review round 5).
        size_from = size_from or "no size named by the caller"
    experts = expert_bytes(model, revision) if vllm_takes_offload_params() else None
    prefix_caching = resolve_prefix_caching(
        enable_prefix_caching, model=model, revision=revision,
        enable_lora=enable_lora, allow_lora_prefix_caching=allow_lora_prefix_caching,
        shared_prefix_tokens=shared_prefix_tokens,
    )
    flashinfer_autotune = resolve_flashinfer_autotune(enable_flashinfer_autotune)
    speculative_config = resolve_speculative_config(
        speculative_decoding,
        num_speculative_tokens=num_speculative_tokens,
        prompt_lookup_max=prompt_lookup_max,
        prompt_lookup_min=prompt_lookup_min,
        model=model,
        revision=revision,
    )
    candidates = vllm_candidates(planned, size, budget, size_from, prompt_room, native_context,
                                 heads=head_counts(model, revision), experts=experts,
                                 prefix_caching=prefix_caching, flashinfer_autotune=flashinfer_autotune,
                                 speculative_config=speculative_config)
    candidates = candidates if any(c.get("cpu_offload_params") for c in candidates) else candidates[:max(trials_limit, 0)]
    if not candidates:
        reason = (f"the card the run named ({logical_card}) is not in the snapshot, so no candidate could be "
                  f"planned on it" if logical_card is not None and not planned["gpus"] and snap.get("gpus") else
                  f"no candidate could be built from a model size named {size_from}")
        return {"requested": requested, "backend": "hf", "read_from": "the fallback that ran",
                "fallback_reason": reason, "cards_planned_on": planned.get("cards_planned_on"),
                "hardware_named": hardware_block(snap), "trials": [], "chosen": None,
                "weight_size": size, "weight_size_from": size_from, "tuning_status": "no candidate"}

    def weighed(settings: dict) -> dict:
        record = run_trial(settings)
        # What the run asked the child to warm up and what the child recorded are named apart: a rate read on the
        # warmup call would name a measurement the run did not make (issue #125, PR #127 review round 1).
        record["warmup_asked"] = warmup
        record["card_named_by_the_flag"] = logical_card
        return record

    if any(c.get("cpu_offload_params") for c in candidates):
        decision = tune_targets(candidates, trials_limit, weighed)
    else:
        decision = tune(candidates, weighed)
    decision["requested"] = requested
    decision["weight_size"] = size
    decision["weight_size_from"] = size_from
    decision["hardware_named"] = hardware_block(snap)
    decision["card_named_by_the_flag"] = logical_card
    decision["cards_planned_on"] = (planned.get("cards_planned_on") if logical_card is not None else
                                    [c["index"] for c in snap.get("gpus", [])])
    decision["answer_budget"] = budget
    decision["prompt_room"] = prompt_room
    decision["context_named_by_the_model"] = native_context
    decision["read_from"] = "the tuner's measured trials" if decision["chosen"] else None
    if not decision["chosen"]:
        decision["backend"] = "hf"
        decision["fallback_reason"] = ("every candidate failed, so the HF path is what the run read with"
                                       if decision["candidates_failed"] == decision["candidates_weighed"] else
                                       "no candidate produced a rate")
        decision["tuning_status"] = "measured, nothing adopted"
    else:
        decision["backend"] = "vllm"
        decision["tuning_status"] = "measured"
    return decision


def derive_settings(requested: str, model: str, budget: int,
                    snapshot: dict[str, Any] | None = None,
                    size: int | None = None, size_from: str | None = None, *,
                    logical_card: int | None = None, native_context: int | None = None,
                    revision: str | None = None,
                    prompt_room: int | None = None,
                    enable_prefix_caching: bool | str = "auto",
                    enable_flashinfer_autotune: bool | None = None,
                    enable_lora: bool = False,
                    allow_lora_prefix_caching: bool = False,
                    shared_prefix_tokens: int | None = None,
                    speculative_decoding: str | None = None,
                    num_speculative_tokens: int | None = None,
                    prompt_lookup_max: int | None = None,
                    prompt_lookup_min: int | None = None) -> dict[str, Any]:
    """The settings a path the run cannot measure is handed (issue #125).

    A throughput trial is what makes `auto` a measurement. On the lm-eval path the harness loads the model itself,
    so a run that measured a candidate here would have to load it twice, and the rate it printed would come from a
    load the harness did not make. The settings are named as numbers the environment answered, and the record says
    no throughput was measured on them instead of calling a derived value a measurement.

    The plan is read the way the judge path reads it (issue #281): on the card the run named, at a context no wider
    than the model's own window, and on the size of the commit the run pinned.
    """
    snap = snapshot or hardware_snapshot()
    planned = plan_snapshot(snap, logical_card)
    size, size_from = (size, size_from) if size is not None else weights_bytes(model, revision)
    # A budget the call did not name sizes no context, so no candidate is built on it, and a budget the model's own
    # window cannot hold beside a prompt leaves the engine nothing to read the prompt into (issue #281, PR #348
    # review round 3).
    no_room = budget is not None and native_context is not None and budget >= native_context
    prefix_caching = resolve_prefix_caching(
        enable_prefix_caching, model=model, revision=revision,
        enable_lora=enable_lora, allow_lora_prefix_caching=allow_lora_prefix_caching,
        shared_prefix_tokens=shared_prefix_tokens,
    )
    flashinfer_autotune = resolve_flashinfer_autotune(enable_flashinfer_autotune)
    speculative_config = resolve_speculative_config(
        speculative_decoding,
        num_speculative_tokens=num_speculative_tokens,
        prompt_lookup_max=prompt_lookup_max,
        prompt_lookup_min=prompt_lookup_min,
        model=model,
        revision=revision,
    )
    candidates = ([] if budget is None or no_room else
                  vllm_candidates(planned, size, budget, size_from,
                                  prompt_room=(PROMPT_ROOM if prompt_room is None else prompt_room),
                                  native_context=native_context,
                                  heads=head_counts(model, revision),
                                  # lm-eval hands vLLM its model_args as strings, and vLLM reads the targets only
                                  # as a set, so this path offloads the leading weights (issue #778).
                                  experts=(None, None,
                                           "lm-eval's model_args cannot name a set of offload targets"),
                                  prefix_caching=prefix_caching, flashinfer_autotune=flashinfer_autotune,
                                  speculative_config=speculative_config))
    # No trial ranks the concurrency steps here, and the first step is one sequence at a time, so taking it handed
    # the harness the slowest setting. The concurrency is left to vLLM, which sizes it from the KV cache it
    # allocates, and the record says the run named none (issue #399).
    chosen = ({**candidates[0], "max_num_seqs": None, "max_num_batched_tokens": None,
               "concurrency_named_by": ("vLLM's own default: no trial measured a concurrency on this path, so the "
                                        "run names none rather than the first step of the ladder (issue #399)")}
              if candidates else None)
    backend_name = "vllm" if chosen and requested in ("vllm", "auto") and vllm_available() else "hf"
    no_card = logical_card is not None and not planned["gpus"] and snap.get("gpus")
    # Cards the snapshot holds but the split could give no share or no memory fraction to (issue #397).
    no_room_on_cards = (not candidates and not no_room and budget is not None and size is not None
                        and bool(planned.get("gpus"))
                        and (not (plan := split_plan(planned, size, heads=head_counts(model, revision)))["cards_used"]
                             or utilization_for(planned, plan)[0] <= 0))
    return {"requested": requested, "backend": backend_name, "chosen": chosen,
            "cards_planned_on": planned.get("cards_planned_on"), "native_context": native_context,
            "read_from": "the environment numbers, not a measured rate",
            "tuning_status": "not measured: the harness loads the model itself",
            "weight_size": size, "weight_size_from": size_from,
            "hardware_named": hardware_block(snap), "trials": [],
            "candidates_weighed": len(candidates), "candidates_measured": 0,
            "candidates_failed": 0, "candidates_without_a_rate": 0,
            "fallback_reason": None if backend_name == "vllm" or requested == "hf" else
            (_why_no_vllm() if not vllm_available() else
             "the generation kwargs name no max_new_tokens, so no vLLM context could be sized" if budget is None else
             f"the generation budget ({budget}) leaves no room for a prompt in the model's window ({native_context})"
             if no_room else
             f"the card the run named ({logical_card}) is not in the snapshot, so no candidate could be planned on "
             "it" if no_card else
             "no card has free memory above the engine's margin, so a vLLM candidate would start with a memory "
             "fraction of zero (issue #397)" if no_room_on_cards else
             f"no candidate could be built from a model size named {size_from}")}


def harness_args(decision: dict[str, Any], model: str,
                 revision: str | None = None) -> tuple[str | None, str | None]:
    """The arguments lm-eval is handed for the path that ran (issue #125, PR #127 review round 1).

    A candidate is vLLM's shape: `max_num_seqs` and `cpu_offload_gb` are settings the HF loader does not read. A
    run that requested the HF path, or that fell back to it, is not handed arguments it cannot use. The harness
    loads the model itself, so what the run named here is what the harness actually read.
    """
    if decision.get("backend") != "vllm":
        return None, None
    entry = decision.get("chosen") or {}
    chosen = entry.get("settings") or entry
    return model_args_for(chosen, model, revision), "vllm"


def release() -> None:
    """Put the memory a trial's engine held back before the next candidate is built (issue #125).

    A candidate is decided on the memory the environment can give at the moment of the load. An engine kept
    resident while the next candidate is built makes that candidate fail for a reason the record would read as the
    candidate's own shape, and the tuner would then compare fewer candidates than it named. The caller must not
    hold the engine after the trial: this only clears what the trial itself released.
    """
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def hardware_block(snap: dict[str, Any]) -> dict[str, Any]:
    """The environment numbers the candidates were decided from, named as they were read."""
    return {"clock": snap.get("clock"), "read_at": snap.get("read_at"),
            "gpus": [{"index": c["index"], "free_bytes": c["free_bytes"], "total_bytes": c["total_bytes"],
                      "headroom_bytes": c["headroom_bytes"]} for c in snap.get("gpus", [])],
            "ram_available_bytes": snap.get("ram_available_bytes")}


def backend_record(decision: dict[str, Any]) -> dict[str, Any]:
    """The block a run writes for what it read the generation through (issue #125).

    `model_backend` and `model_loading` are the names the noise record compares, so a run that read through vLLM
    and a run that read through HF on the same checkpoint are not one measurement read twice. A fallback is
    written as a fallback with the reason, not as the backend the run chose: the record has to say which reading
    produced the number. The hardware numbers are written as the snapshot read them, because a candidate was
    decided on the state at that instant and the next load can see a different number.
    """
    # A candidate the tuner weighed is stored as the trial's own settings, while a candidate the environment
    # answered without a trial is stored flat. Both are the settings the record has to name (issue #125, PR #127
    # review round 1).
    entry = decision.get("chosen") or {}
    chosen = entry.get("settings") or entry
    loading = {key: value for key, value in sorted(chosen.items())
               if key in ("tensor_parallel_size", "pipeline_parallel_size", "cpu_offload_gb",
                          "cpu_offload_params", "gpu_memory_utilization", "max_model_len", "max_num_seqs",
                          "max_num_batched_tokens", "enable_prefix_caching", "enable_flashinfer_autotune",
                          "speculative_config")} or None
    rec: dict[str, Any] = {
        "model_backend": decision.get("backend"),
        "model_loading": loading,
        "requested": decision.get("requested"),
        "read_from": decision.get("read_from"),
        "fallback_reason": decision.get("fallback_reason"),
        "tuning_status": decision.get("tuning_status"),
        "trial_read_through": decision.get("trial_read_through"),
        "memory_put_back": decision.get("memory_put_back"),
        "trials": decision.get("trials"),
        "weight_size": decision.get("weight_size"),
        "weight_size_from": decision.get("weight_size_from"),
        "hardware_named": hardware_block(decision.get("hardware_named") or {}),
        "concurrency_named_as": "max_num_seqs is vLLM's concurrency; it is not the HF generation batch size "
                                "(issue #124 reads that on the HF path)",
    }
    if decision.get("backend") == "vllm":
        from .vllm_determinism import inspect_vllm_model_args

        rec["vllm_determinism"] = inspect_vllm_model_args(loading)
    return rec


VLLM_NEEDED = ("config.json", "tokenizer_config.json", "tokenizer.json")


def vllm_readable(artifact: str | Path) -> dict[str, Any]:
    """Whether a directory the export wrote is one vLLM can read (issue #125).

    vLLM reads a HF-format directory: the config, the tokenizer files and the weight shards. A run dir that carries
    only the direction, or an artifact whose weights sit in a format vLLM does not read, is named as the file that
    is missing instead of failing inside a loader. An edited arm is read through the same backend as the base, so
    a backend that cannot open the artifact is a condition of the comparison, not a detail of the run.
    """
    path = Path(artifact)
    present = sorted(f.name for f in path.iterdir()) if path.is_dir() else []
    missing = [name for name in VLLM_NEEDED if name not in present]
    shards = [name for name in present if name.endswith(".safetensors")]
    index = path / "model.safetensors.index.json"
    named: set[str] = set()
    if index.is_file():
        # The shards are the values of the index's `weight_map`. The top level holds `metadata` and `weight_map`,
        # so reading its values read two dicts and named no shard, and a shard under its own name was taken for a
        # direction file (issue #174). The value is a path relative to the directory, read as written.
        data = json_loads(index)
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if isinstance(weight_map, dict):
            named = {str(v) for v in weight_map.values() if str(v).endswith(".safetensors")}
        else:
            # An index that holds no mapping names no shard a loader can follow (PR #230 review round 1).
            missing.append("a weight_map the index names as a mapping of tensors to shards")
    # vLLM finds the shards with a glob at the top of the directory, not below it, so a shard the index puts in a
    # subdirectory is one the loader does not read even when the file is there (PR #230 review round 2).
    nested = {name for name in named if "/" in name or "\\" in name}
    held = {name for name in named - nested if (path / name).is_file()}
    weights = sorted(held) + [n for n in present if n.endswith(".safetensors") and n not in held
                              and n.startswith("model")]
    if not weights:
        missing.append("a weight shard, not a direction file")
    # A shard the index names and the directory does not hold, at the path the index wrote, is a shard the loader
    # will look for and not find (PR #230 review round 1).
    missing.extend(f"{name} (named by the index's weight_map)" for name in sorted(named - held - nested))
    missing.extend(f"{name} (named by the index's weight_map under a subdirectory; vLLM reads the shards at the "
                   "top of the directory)" for name in sorted(nested))
    return {"artifact": str(path), "files": present, "missing": missing,
            "status": "readable" if not missing else "not readable",
            "weights_format": "safetensors" if shards else "none named"}


def cross_backend_guard(record: dict[str, Any], run: dict[str, Any]) -> list[str]:
    """What a record and a run disagree on when the generation was read through different backends (issue #125).

    The condition fields already carry `model_backend` and `model_loading`, so a comparison across backends is not
    read as one measurement. What is added here is the reading that names the difference itself: a rate read
    through vLLM and a rate read through HF on the same text can still be printed side by side in a table, and a
    table that does so has to say which backend produced which number. A field one side names and the other does
    not is not called a match.
    """
    parts = []
    for field in ("model_backend", "model_loading"):
        recorded, running = record.get(field), run.get(field)
        if recorded is None and running is None:
            continue
        if recorded is None or running is None:
            parts.append(f"{field} is named by one side only, so the backend cannot be attributed")
        elif recorded != running:
            parts.append(f"{field} ({recorded} against {running})")
    return parts


def backend_difference(hf_labels: list[str | None], vllm_labels: list[str | None],
                       hf_rate: float | None, vllm_rate: float | None, model: str,
                       rendered_by: str = "named by the caller") -> dict[str, Any]:
    """The difference between two backends on the same prompts, recorded as two readings of one input.

    The prompts have to be rendered the same way for both paths. A chat template applied on one side and a raw
    prompt on the other is not one input read twice: the model saw different text, so a difference there is not
    attributable to the backend alone. An item one side could not label is not counted as agreement: the number is
    written on the items both sides labelled, and the record names that count. Nothing was measured when the two
    sides share no labelled item, so the record says so instead of printing a rate (issue #65, issue #125).
    """
    pairs = [(a, b) for a, b in zip(hf_labels, vllm_labels) if a is not None and b is not None]
    agree = sum(1 for a, b in pairs if a == b)
    return {
        "model": model,
        "items_both_labelled": len(pairs),
        "agreement_share": round(agree / len(pairs), 6) if pairs else None,
        "disagreements": len(pairs) - agree,
        "hf_rate": hf_rate,
        "vllm_rate": vllm_rate,
        "movement_pp": round((vllm_rate - hf_rate) * 100, 4) if hf_rate is not None and vllm_rate is not None else None,
        "read_on": "the same prompts, rendered once and generated through each backend",
        "rendered_by": rendered_by,
        "note": "a difference on a sample names the sample; it is not the rate of the set (issue #65)",
    }
