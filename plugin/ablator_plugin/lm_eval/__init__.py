"""lm-evaluation-harness read through its own code (issue #817).

ablator runs lm-eval as `python -m lm_eval` in the venv it runs in, and records the generation config the harness
ran under: the cap and the settings `--gen_kwargs` named. This package answers those from the harness itself, so
the record follows the lm-eval the venv holds (vendor/lm-evaluation-harness, pinned in vendor/manifest.yaml) and
not a copy of its rules. ablator keeps its own reading (`ablator.config`) for a venv with no lm-eval, and the
evalscope and report paths that read a config with no harness to ask; `plugin/tests/test_lm_eval.py` holds the
two readings against each other.

The functions read here are lm-eval's own but not a promised interface (`lm_eval._cli`, `lm_eval.models.utils`):
a pin that moves them is caught by the tests, and each function answers None when it cannot ask the harness, so
the caller falls back to ablator's reading rather than failing a run.
"""
from __future__ import annotations

import functools
import importlib.util
from typing import Any

# The backends that read the cap through `normalize_gen_kwargs` (lm_eval/models/huggingface.py,
# lm_eval/models/vllm_causallms.py); the API backends read it in their own request code, which is not a function
# this package can call.
NORMALIZING_BACKENDS = frozenset({"hf", "huggingface", "hf-auto", "vllm", "vllm-vlm"})


def available() -> bool:
    """Whether the venv holds an lm-eval this package can read."""
    return importlib.util.find_spec("lm_eval") is not None


@functools.lru_cache(maxsize=1)
def _harness_parser():
    """Build lm-eval's CLI ArgumentParser once per process instead of reconstructing it on every call (#1078)."""
    from lm_eval._cli.harness import HarnessCLI

    return HarnessCLI()._parser


def cli_gen_kwargs(tokens: list[str]) -> dict[str, Any] | None:
    """The config `lm_eval run --gen_kwargs <tokens>` reads, parsed by the harness's own command line.

    None when the venv holds no lm-eval, or its command line cannot be built or refuses the tokens.
    """
    if not available():
        return None
    try:
        parser = _harness_parser()
    except Exception:  # noqa: BLE001 - a harness whose CLI moved answers nothing here
        return None
    try:
        namespace = parser.parse_args(["run", "--gen_kwargs", *[str(t) for t in tokens]])
    except (SystemExit, Exception):  # noqa: BLE001 - argparse exits on a token it refuses
        return None
    gen = getattr(namespace, "gen_kwargs", None)
    return dict(gen) if isinstance(gen, dict) else None


def cap(gen: dict[str, Any], backend: str | None) -> int | None:
    """The cap a Hugging Face or vLLM backend runs a config under, as `normalize_gen_kwargs` reads it.

    None when the config names no cap (the harness then runs at its own default), when the backend reads the cap
    in code this package cannot call, or when the harness cannot be asked.
    """
    from ablator.config import BUDGET_KEYS

    if str(backend or "hf") not in NORMALIZING_BACKENDS or not any(gen.get(k) is not None for k in BUDGET_KEYS):
        return None
    if not available():
        return None
    try:
        from lm_eval.models.utils import normalize_gen_kwargs

        value = normalize_gen_kwargs(dict(gen)).get("max_gen_toks")
    except Exception:  # noqa: BLE001 - a value the harness refuses is one this package names nothing for
        return None
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None
