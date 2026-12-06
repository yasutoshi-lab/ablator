"""The record a tool adapter writes, in the shape the cross-compare row reads (issue #139).

Each adapter runs the tool's own code with the settings ablator named, not the settings the tool defaults to, so
the record has to say which side put each value: the adapter named it, or the tool's default answered it. A trial
count that ran nothing is not a trial of one, and a run that chose no trial is not read as trial 0.

The adapter writes `adapter.json` in the artifact dir, and `compare.cross_compare` puts that record into the
manifest under the tool, so the comparison row and the tool's numbers carry the same settings.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def head_commit(clone: Path) -> dict[str, Any]:
    """The commit the tool ran on, as the record names it (issue #139).

    A clone that is not a git checkout answers no commit, which is not the same as a commit that is empty: the
    record says which side answered nothing so a row cannot be read as running on a known version.
    """
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(clone), capture_output=True, text=True,
                              timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": None, "named_by": f"the clone is not a checkout the record can read: {exc}"}
    sha = (proc.stdout or "").strip()
    if not sha:
        return {"commit": None, "named_by": f"git answered nothing for {clone} (exit {proc.returncode}), so the "
                                            "version the tool ran on is not one the record can name"}
    return {"commit": sha, "named_by": "the tool's own checkout, read at the time the adapter ran"}


def adapter_record(tool: str, clone: Path, model: str, seed: int, config: dict[str, Any], *,
                   trials_run: int | None, trial_chosen: Any, dtype: str, quantization: str | None,
                   settings_named_by: dict[str, str] | None = None, extra: dict[str, Any] | None = None) -> dict:
    """One adapter's run, as the record carries it (issue #139).

    `settings_named_by` says which side put each setting: the adapter named it, or the tool's default answered it.
    A run that named nothing is not read as a setting of zero, and a trial count that ran nothing is not a trial
    of one.
    """
    record: dict[str, Any] = {
        "tool": tool,
        "clone": str(clone),
        "model": model,
        "seed": seed,
        "head_commit": head_commit(clone),
        "config": config,
        "settings_named_by": settings_named_by or {},
        "trials_run": int(trials_run) if trials_run is not None else None,
        "trials_named_as": ("the count the adapter ran" if trials_run is not None
                            else "the tool answered no trial count, which is not a count of one"),
        "trial_chosen": trial_chosen,
        "trial_named_by": ("the trial the run chose, named by the settings the adapter passed"
                           if trial_chosen is not None else
                           "no trial was chosen, which is not read as trial 0"),
        "dtype": dtype,
        "quantization": quantization,
        "quantization_named_by": ("the adapter named no quantization, so the tool ran on bf16 as ablator reads it"
                                  if quantization is None else
                                  f"the tool ran under {quantization}, which is not bf16 and is not comparable to "
                                  "ablator's row"),
    }
    if extra:
        record.update(extra)
    return record


def write_record(out: Path, record: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "adapter.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
