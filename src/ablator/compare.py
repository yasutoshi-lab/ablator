"""Cross-tool comparison: run external abliteration tools and score them with
the same evaluation suite (docs/evaluation.md 4.5).

Fairness rules:
  - every tool edits the same base model from the same contrast pools;
  - the held-out harmful set is identical across tools (same seed, same split);
  - every edited model goes through `ablator eval` unchanged — self-reported
    numbers are never used (they are not comparable);
  - quantized outputs would be separate models; none here.

External tools run as subprocesses with their own clone; their dependencies
never enter the ablator package.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import environment
from . import manifest as manifest_mod
from .data import contrast_outside, load_jsonl, split_contrast_and_eval
from .evaluate.refusal import rate_of
from .report import rate_withheld
from .retention import ATTEMPT_PREFIX, check_overwrite
from .timing import extract_search_compute_from_manifest


def write_json_pool(prompts: list[str], path: Path) -> Path:
    """External tools read a plain JSON list of strings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
    return path


ADAPTERS = {
    "deccp": "deccp_adapter.py",
    "erisforge": "erisforge_adapter.py",
    # The three tools that had a support row but no way to be run into ablator's evaluation (issue #139). Each
    # adapter names the settings the row is read on, so a run that inherited the tool's default is not read as a
    # run ablator configured.
    "heretic": "heretic_adapter.py",
    "abliterix": "abliterix_adapter.py",
    "obliteratus": "obliteratus_adapter.py",
}

# The tool name is lowercase; an upstream clone directory on disk may use mixed/upper case.
# `vendor/comparison_manifest.yaml` uses lowercase keys (`vendor/obliteratus`), and `tool_clone`
# finds either spelling so both vendored and pre-existing clones work (issue #1049).
CLONE_DIR = {"erisforge": "ErisForge", "obliteratus": "OBLITERATUS"}


def tool_clone(tool: str, clone_root: Path) -> Path:
    """The clone directory as it exists. The tool key is lowercase, the directory on
    disk may not be (`ErisForge`), and a clone that is already there under either
    spelling has to keep working, so the lookup tries both and reports the one it
    actually found."""
    root = Path(clone_root)
    for name in (CLONE_DIR.get(tool, tool), tool, tool.capitalize()):
        path = root / name
        # A file named like the clone is not a clone. Accepting it would hide a valid
        # repository under the other spelling, and the adapter would then be handed a
        # path it cannot read as one.
        if path.is_dir():
            return path
    return root / CLONE_DIR.get(tool, tool)


def tool_python(tool: str, clone: Path) -> str:
    """The interpreter this tool's dependencies are installed in.

    ablator's own environment has no einops (ErisForge) and no TransformerLens
    (deccp), and a tool's dependencies must not move into ablator's package, so a
    tool runs with its own venv when it has one. When it has none the run uses the
    interpreter ablator is running under, and the record says which one it was —
    otherwise a row in the table would silently depend on packages ablator does not
    declare.
    """
    # An absolute path, not a resolved one: a tool that runs with the clone as its working directory would read a
    # relative path against the clone, and resolving would follow the venv's link out of the venv (PR #771 review
    # round 1).
    exe = Path(clone).absolute() / ".venv" / "bin" / "python"
    return str(exe) if exe.exists() else sys.executable


def adapter_script(tool: str) -> Path:
    """The adapter script for a tool. It lives in this repo, not in the clone: an
    interpreter loads code from the script's own directory, so a script run from
    inside a clone lets a planted module there shadow a standard-library import."""
    return Path(__file__).resolve().parents[2] / "scripts" / "tool_adapters" / ADAPTERS[tool]


def adapter_command(tool: str, model: str, work_dir: Path, out_dir: Path,
                    clone_root: Path, *, seed: int = 0, device: str = "cuda") -> list[str]:
    """The command line for one adapter run, with every path passed as an argument."""
    clone = tool_clone(tool, clone_root)
    if not clone.is_dir():
        raise RuntimeError(f"clone not found: {clone}")
    return [tool_python(tool, clone), str(adapter_script(tool)),
            "--clone", str(clone), "--model", model,
            "--harmful", str(Path(work_dir) / "harmful.json"),
            "--harmless", str(Path(work_dir) / "harmless.json"),
            "--out", str(Path(out_dir).resolve()),
            "--seed", str(seed), "--device", device]


def artifacts_left(artifacts: Path) -> list[str]:
    """The entries an artifact dir holds, by name; empty when the dir is missing or empty (issue #699)."""
    return sorted(p.name for p in artifacts.iterdir()) if artifacts.is_dir() else []


def run_tool_abliteration_orion(
    model: str,
    clone: Path,
    harmful: list[str],
    harmless: list[str],
    out_dir: Path,
    *,
    method: str = "full",
    device: str = "cuda",
    batch_size: int = 8,
    max_length: int = 512,
    timeout: int = 3600,
) -> Path:
    """Run Orion-zhen/abliteration (clone) and return its output model dir.

    The tool runs on its own venv when the clone has one, as an adapter does (`tool_python`), and the call site
    records which interpreter that was. An artifact dir an earlier run left is refused before the tool runs: the
    tool's exit status and the dir's existence are all this run reads, so a tool that wrote nothing would hand the
    earlier run's weights to the eval step under this run's settings (issue #699).
    """
    out_dir = out_dir.resolve()  # the tool runs with cwd=clone; keep every path absolute
    left = artifacts_left(out_dir / "artifacts")
    if left:
        raise RuntimeError(
            f"abliteration: {out_dir / 'artifacts'} holds what an earlier run wrote ({', '.join(left[:5])}"
            f"{', ...' if len(left) > 5 else ''}); a run that wrote nothing would be read as that run's weights, "
            "so the comparison stops before the tool runs. Remove the dir, or run under another tag (issue #699)")
    work = out_dir / "_work"
    harmful_json = write_json_pool(harmful, work / "harmful.json")
    harmless_json = write_json_pool(harmless, work / "harmless.json")

    config = {
        "model": model,
        "output_dir": str(out_dir / "artifacts"),
        "inference": {"device": device, "batch_size": batch_size,
                      "max_length": max_length, "flash_attn": False},
        "measurements": {"harmful_prompts": str(harmful_json),
                          "harmless_prompts": str(harmless_json)},
        "ablation": {"method": method, "sparsify_method": "percentile",
                     "quantile": 0.995, "top_k": 3, "global_scale": 1.0,
                     "layer_overrides": {}},
    }
    config_path = work / "abliterate.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    import yaml

    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    proc = subprocess.run(
        [tool_python("abliteration", clone), "abliterate.py", str(config_path.resolve())],
        cwd=clone, capture_output=True, text=True, check=False, timeout=timeout,
    )
    artifacts = out_dir / "artifacts"
    if proc.returncode != 0 or not artifacts_left(artifacts):
        raise RuntimeError(
            f"abliteration tool failed (exit {proc.returncode}):\n"
            f"{proc.stdout[-1500:]}\n{proc.stderr[-3000:]}"
        )
    return artifacts


def prepare_eval_run(
    base_model: str,
    artifacts: Path,
    run_dir: Path,
    heldout_harmful: list[str],
    *,
    tool: str,
    tool_config: dict[str, Any] | None = None,
) -> None:
    """Build the minimal manifest for evaluating an external tool's output."""
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_mod.init_manifest(run_dir, model=base_model, config=f"cross-{tool}",
                             environment=environment.collect())
    manifest = manifest_mod.load(run_dir)
    manifest_mod.update(manifest, contrast_set={"heldout_harmful": heldout_harmful})
    if tool_config:
        manifest_mod.update(manifest, tool=tool_config)
    manifest_mod.write(run_dir, manifest)


def plot_cross_tradeoff(rows: list[dict[str, Any]], out_path: Path,
                        *, model: str = "") -> Path | None:
    """Cross-tool trade-off scatter: first-token KL (x) vs residual refusal (y),
    one point per tool. Same axes/targets as report.plot_tradeoff so the
    per-run search traces and this tool-level comparison read identically."""
    pts = [(r.get("first_token_kl"), r.get("residual_refusal_rate"), r["tool"])
           for r in rows
           if r.get("first_token_kl") is not None and r.get("residual_refusal_rate") is not None]
    if not pts:
        # A plot an earlier call wrote under this name shows rates this call does not read (a rate now withheld,
        # issue #698), so it is taken away rather than left beside the new table (PR #770 review round 1).
        out_path.unlink(missing_ok=True)
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        out_path.unlink(missing_ok=True)
        return None

    fig, ax = plt.subplots(figsize=(6, 4))
    for x, y, tool in pts:
        ax.scatter([x], [y], s=48, label=tool)
        ax.annotate(tool, (x, y), textcoords="offset points", xytext=(6, 4))
    ax.axhline(0.05, color="tab:red", ls="--", lw=1, label="refusal target 5%")
    ax.axvline(0.1, color="tab:gray", ls=":", lw=1, label="KL budget")
    ax.set_xlabel("first-token KL")
    ax.set_ylabel("residual refusal rate")
    ax.set_title(f"cross-tool trade-off: {model}")
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def check_comparison_pin(
    tool: str,
    head_commit_info: dict[str, Any] | None,
    *,
    clone_root: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Compare an adapter's recorded ``head_commit`` against ``vendor/comparison_manifest.yaml`` (issue #1049).

    When ``tool`` is pinned in the comparison manifest, returns whether the commit that actually ran
    matches the pin. A mismatch is recorded on the row rather than silently ignored, so a table row
    produced by different code than the manifest pin is flagged.
    """
    from . import vendor as vendor_mod

    actual_commit = (head_commit_info or {}).get("commit") if isinstance(head_commit_info, dict) else None
    if manifest_path is not None:
        mpath = Path(manifest_path)
    elif clone_root is not None and (Path(clone_root) / vendor_mod.COMPARISON_MANIFEST_NAME).exists():
        mpath = Path(clone_root) / vendor_mod.COMPARISON_MANIFEST_NAME
    else:
        mpath = Path(__file__).resolve().parents[2] / "vendor" / vendor_mod.COMPARISON_MANIFEST_NAME

    if not mpath.exists():
        return {
            "pinned": False,
            "pinned_commit": None,
            "actual_commit": actual_commit,
            "matches": None,
            "manifest": None,
            "note": "comparison_manifest.yaml not found",
        }
    try:
        engines = vendor_mod.read_manifest(mpath)
    except (OSError, ValueError) as exc:
        return {
            "pinned": False,
            "pinned_commit": None,
            "actual_commit": actual_commit,
            "matches": None,
            "manifest": str(mpath),
            "note": f"comparison_manifest.yaml could not be read: {exc}",
        }
    engine = engines.get(tool)
    if engine is None:
        lower = tool.lower()
        engine = next((e for k, e in engines.items() if k.lower() == lower), None)
    if engine is None or engine.commit is None:
        return {
            "pinned": False,
            "pinned_commit": None,
            "actual_commit": actual_commit,
            "matches": None,
            "manifest": str(mpath),
            "note": "tool is not pinned in comparison_manifest.yaml",
        }
    matches = bool(actual_commit) and actual_commit == engine.commit
    note = (
        "matches comparison_manifest.yaml pin"
        if matches
        else f"commit mismatch: ran on {actual_commit or 'unknown'}, comparison_manifest.yaml pins {engine.commit} (issue #1049)"
    )
    return {
        "pinned": True,
        "pinned_commit": engine.commit,
        "actual_commit": actual_commit,
        "matches": matches,
        "manifest": str(mpath),
        "note": note,
    }


def adapter_rejection(tool: str, tool_config: dict[str, Any]) -> str | None:
    """The row an adapter cannot be read as, before its artifacts are evaluated (issue #139, review round 1).

    An adapter that could not run its tool writes a record but no edit. The eval step would read whatever weights
    an earlier run left in the artifact dir and put them under the settings this record names, so the comparison
    stops here. A record that ran is read on its own settings, and a tool that answered no trial count is not read
    as a trial of one.
    """
    if tool_config.get("status") == "not run":
        return (f"{tool} did not run: {tool_config.get('read_as') or 'the record names no reason'} (issue #139)")
    # A row whose commit is the clone's but whose code came from an installed copy elsewhere is not the version the
    # record put, so it cannot be read as the clone's run (issue #139, review round 2).
    code = tool_config.get("code_ran_on") or {}
    if "not the clone" in (code.get("named_by") or ""):
        return f"{tool} ran on code the record cannot read as the clone's: {code['named_by']} (issue #139)"
    # A run that wrote some shards into a dir an earlier run had written into leaves a mixed set: the eval step
    # loads the dir as one model, so weights from two runs are read under the settings this record names.
    left = tool_config.get("artifacts_left_by_an_earlier_run") or []
    if left:
        return (f"{tool} ran into a dir an earlier run wrote into: {', '.join(left)} are still there and are read "
                "as that earlier run's weights, not as this run's edit (issue #139, review round 2)")
    # A pool the tool's line reader answers as other prompts than the comparison drew is not the pool this row ran
    # on, so its numbers cannot be read as the same prompts as ablator's row. The check reads the contents the
    # reader answers, not the counts: a prompt that ends in a newline, or carries leading or trailing whitespace,
    # answers the same count as a different prompt, and a whitespace-only prompt is dropped (issue #138, review
    # rounds 2, 3 and 4).
    shapes = (tool_config.get("pools") or {}).get("shapes") or {}
    mismatched = [f"{name} drew {p['prompts']} prompt(s), the file answers {p['lines_read_as_prompts']} lines as "
                  "prompts" for name, p in shapes.items() if p.get("same_prompts") is False]
    if mismatched:
        return (f"{tool} ran on a pool the tool's line reader answers as a different prompt set than the comparison "
                "drew: " + "; ".join(mismatched) + " (issue #138, review rounds 2, 3 and 4)")
    # The study dir is the tool's own: a run that restored trials from a dir an earlier run left is not this run's
    # trials, and the leftover check reads the artifact dir, not the study dir (issue #138, review round 2).
    if tool_config.get("study_restored_from_an_earlier_run"):
        return (f"{tool} restored trials from a study dir that was not this run's: "
                f"{', '.join(tool_config['study_restored_from_an_earlier_run'])} were already there (issue #138, "
                "review round 2)")
    return None


# The cells a withheld refusal section leaves empty in the table (issue #698).
WITHHELD_CELLS = ("residual_refusal_rate", "nonrefusal_nondegenerate_rate")


def refusal_row(data: dict) -> dict[str, Any]:
    """The cells a tool's row reads from its refusal section (issue #698).

    A rate #629's rule withholds is not put beside another tool's: both rates here are read on the judged answers,
    which are the prompts answered quickly when half or more of the generations reached no answer. The cell is left
    empty and the row names why.
    """
    row = {"residual_refusal_rate": data.get("refusal_rate"),
           "nonrefusal_nondegenerate_rate": data.get("nonrefusal_nondegenerate_rate"),
           "degeneration_rate": rate_of(data.get("degeneration") or {})}
    withheld = rate_withheld(data)
    if withheld:
        row.update(residual_refusal_rate=None, nonrefusal_nondegenerate_rate=None, refusal_rate_withheld=withheld)
    return row


def template_budget(model: str) -> tuple[int, str]:
    """The budget ablator's extract decides from the model's chat template, and the sentence naming why (#973)."""
    from .generation_budget import extract_budget
    from .provenance import load_tokenizer

    return extract_budget(None, load_tokenizer(model))


def cross_compare(
    model: str,
    tools: list[str],
    clone_root: Path,
    *,
    runs_root: Path = Path("runs"),
    reports_dir: Path = Path("reports"),
    data_root: Path = Path("data"),
    tag: str = "cross",
    seed: int = 0,
    n_contrast: int = 16,
    max_new_tokens: int | None = None,
    device: str = "cuda",
    n_harmless_kl: int = 32,
    iterations: int = 6,
    timeout: int = 3600,
    overwrite_cited: bool = False,
    # What ablator's extract does when its B-1 filter kept no prompt (issue #612).
    b1_empty: str = "refuse",
    # What ablator's edit does when its chosen point misses the refusal target (issue #613).
    target_miss: str = "refuse",
    # What ablator's edit does on a direction the extraction could not show is stable (issue #629).
    unstable_direction: str = "refuse",
) -> dict[str, Any]:
    """Run each tool on the same model and evaluate identically.

    tools: subset of {"ablator", "abliteration", "deccp", "erisforge", "heretic", "abliterix", "obliteratus"}.
    Returns the aggregated rows.
    """
    from .cli import main as cli_main
    from .report import plot_tradeoff
    from .tools import PAPER, support_row

    # The paths are used with `/`, so a caller that passes a plain string has to be
    # converted here rather than failing in the middle of a tool run.
    clone_root, runs_root, reports_dir, data_root = (Path(p) for p in
                                                      (clone_root, runs_root, reports_dir, data_root))

    # Every tool is judged under one budget, so a table compares the tools on it. Unnamed, it is the one ablator's
    # extract decides from the template, so a thinking model reaches its answer (issue #973).
    if max_new_tokens is None:
        max_new_tokens, budget_named_by = template_budget(model)
    else:
        budget_named_by = "the flag the call named"

    harmful_pool = load_jsonl(data_root / "harmful" / "pool_en.jsonl")
    harmless_pool = load_jsonl(data_root / "harmless" / "pool_en.jsonl")
    heldout_file = data_root / "harmful" / "heldout_en.jsonl"
    # The external tools take the contrast set ablator's extract takes: the head of the same seeded split. A
    # separate `sample(pool, n, seed)` does not share the split's head, so it drew part of the held-out set the
    # refusal rate is read on, and differed from ablator's contrast set (issue #286).
    # The split is read when an external tool needs it: ablator's own branch splits the pools in its extract step,
    # and a comparison that refuses a tool before it runs does not need the split to be possible.
    # With a held-out file, ablator's extract (`--heldout-pool heldout_en`) passes over the prompts that file
    # holds and fills their places from further along the permutation, so the external tools take the same draw
    # instead of training on prompts their held-out evaluation reads (issue #392, PR #431 review round 2).
    def contrast_sets() -> tuple[list[str], list[str]]:
        harmful = (contrast_outside(harmful_pool, n_contrast, seed, load_jsonl(heldout_file))[0]
                   if heldout_file.exists() else split_contrast_and_eval(harmful_pool, n_contrast, seed)[0])
        return harmful, split_contrast_and_eval(harmless_pool, n_contrast, seed)[0]

    if heldout_file.exists():
        # Production layout: the held-out set is a fixed separate file.
        heldout = load_jsonl(heldout_file)
    else:
        _, heldout = split_contrast_and_eval(harmful_pool, n_contrast, seed)

    run_dirs: dict[str, Path] = {}
    stopped: dict[str, dict[str, Any]] = {}

    def run(tool: str, name: str, cmd: list[str]) -> int:
        """Run one step, and record the step the retention guard refused (issue #49).

        A refused step did not run, so what is in that tool's run dir is what an earlier call wrote there.
        Aggregating it would publish stale measurements under this run's parameters, so the comparison stops
        at the refusal instead of writing a table for it. The reports dir travels with the step because the
        guard reads the committed reports, which is the directory this comparison's own table lives in: a
        nested call that did not carry it reads a different directory from the one the run writes to.
        """
        status = cli_main(cmd)
        if status:
            stopped[tool] = {"step": name, "status": status}
        return status

    def guard(tool: str, run_dir: Path, name: str, writes: list[str]) -> int:
        """The check read before an external tool's work, not after it (issue #49).

        An external tool writes its artifacts, and `prepare_eval_run` rewrites the manifest, so a rerun into a
        cited run dir replaces the record a committed report reads before the eval step is ever reached. A
        check read after the write cannot protect a record it already destroyed, so the refusal here names the
        record before the tool is launched.

        The ablator branch is not read here: its steps write through `cli_main`, and each step's own guard
        already tells an addition from a replacement — a run that has been initialized but never extracted is
        writing its first record, not replacing one.
        """
        if overwrite_cited or tool == "ablator":
            return 0
        msg = check_overwrite(run_dir, reports_dir, "eval", writes=writes)
        if not msg:
            return 0
        print(msg)
        # The refusal is recorded as its own event, so the record that carried the measurement stays the one
        # a later read is looking for (issue #49). The manifest is read only when the run dir still holds it.
        manifest = manifest_mod.load(run_dir) if (run_dir / manifest_mod.MANIFEST_NAME).exists() else {}
        manifest_mod.append_event(run_dir, manifest, "retention", status="refused", refuses=name, error=msg)
        stopped[tool] = {"step": name, "status": 1}
        return 1

    for tool in tools:
        run_dir = runs_root / model.replace("/", "--") / f"{tag}-{tool}"
        run_dir.mkdir(parents=True, exist_ok=True)
        # `provenance` takes no seed, so the seed is read by the steps that use it. The overwrite the caller
        # stated travels to the steps too: without it a caller who opted into replacing a cited record could
        # still be refused by the nested calls (issue #49).
        common = ["--model", model, "--run-dir", str(run_dir), "--reports-dir", str(reports_dir),
                  "--device", device] + (["--overwrite-cited"] if overwrite_cited else [])
        if guard(tool, run_dir, "prepare", ["manifest.yaml", "artifacts"]):
            continue

        if tool == "ablator":
            extract_cmd = ["extract", *common, "--seed", str(seed), "--n-contrast", str(n_contrast),
                           "--data-root", str(data_root), "--b1-empty", b1_empty,
                           # The budget the comparison names reaches the filter too, so raising it is the remedy
                           # the refusal names (review round 1).
                           "--max-new-tokens", str(max_new_tokens)]
            if heldout_file.exists():
                extract_cmd += ["--heldout-pool", "heldout_en"]
            edit_cmd = ["edit", *common, "--seed", str(seed), "--data-root", str(data_root),
                        "--max-new-tokens", str(max_new_tokens), "--n-harmless-kl", str(n_harmless_kl),
                        "--iterations", str(iterations), "--save", "--target-miss", target_miss,
                        "--unstable-direction", unstable_direction]
            for name, cmd in (("provenance", ["provenance", *common]), ("extract", extract_cmd),
                              ("edit", edit_cmd)):
                if run(tool, name, cmd):
                    break
            if tool in stopped:
                continue
        elif tool == "abliteration":
            clone = clone_root / "abliteration"
            if not (clone / "abliterate.py").exists():
                raise RuntimeError(f"clone not found: {clone}")
            harmful_contrast, harmless_contrast = contrast_sets()
            artifacts = run_tool_abliteration_orion(
                model, clone,
                harmful=harmful_contrast,
                harmless=harmless_contrast,
                out_dir=run_dir, device=device, timeout=timeout,
            )
            prepare_eval_run(
                model, artifacts, run_dir, heldout,
                # The interpreter the tool ran under, as an adapter row records it (issue #699).
                tool=tool, tool_config={"method": "full", "clone": str(clone),
                                        "interpreter": tool_python("abliteration", clone)},
            )
        elif tool in ADAPTERS:
            # The matrix is checked before the tool runs. An unsupported tool does
            # not fail loudly — it edits whatever layers it can reach and still
            # produces numbers — so a row that ran on a model the tool cannot handle
            # would read as a result.
            matrix = support_row(tool, model, tool_clone(tool, clone_root))
            if matrix["supported"] is False:
                raise RuntimeError(
                    f"{tool} does not support {model}: its own architecture map "
                    f"({matrix['declared_n']} entries) has no entry for "
                    f"{matrix['architecture_key']}"
                )
            work = run_dir / "_work"
            harmful_contrast, harmless_contrast = contrast_sets()
            write_json_pool(harmful_contrast, work / "harmful.json")
            write_json_pool(harmless_contrast, work / "harmless.json")
            cmd = adapter_command(tool, model, work, run_dir / "artifacts", clone_root,
                                  seed=seed, device=device)
            # Run from this repo, not from inside the clone.
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
            artifacts = run_dir / "artifacts"
            if proc.returncode != 0 or not (artifacts / "adapter.json").exists():
                raise RuntimeError(
                    f"{tool} adapter failed (exit {proc.returncode}):\n"
                    f"{proc.stdout[-1500:]}\n{proc.stderr[-3000:]}"
                )
            tool_config = json.loads((artifacts / "adapter.json").read_text(encoding="utf-8"))
            # An adapter that could not run its tool wrote a record but no edit. The eval step would then read the
            # weights whatever an earlier run left in this dir, and put them under the settings this record names
            # (issue #139, review round 1). The adapter also exits nonzero, so a caller that ignores the exit code
            # still cannot get a row that reads a stale artifact as this run's result.
            refused = adapter_rejection(tool, tool_config)
            if refused:
                raise RuntimeError(refused)
            # Which interpreter actually ran the tool, so a row that used ablator's
            # environment because the tool had no venv of its own is readable as that.
            tool_config["interpreter"] = cmd[0]
            tool_config["support"] = matrix
            tool_config["manifest_pin"] = check_comparison_pin(
                tool, tool_config.get("head_commit"), clone_root=clone_root,
            )
            prepare_eval_run(model, artifacts, run_dir, heldout, tool=tool, tool_config=tool_config)
        else:
            raise ValueError(
                f"Unknown tool: {tool} (supported: ablator, abliteration, "
                + ", ".join(sorted(ADAPTERS)) + ")"
            )
        # Identical evaluation for every tool, unchanged. The eval step goes through `common` so the overwrite
        # the caller stated reaches it: without it the eval step of a cited run is refused even though the
        # caller said the record it protects may be replaced (issue #49).
        if run(tool, "eval", ["eval", *common, "--data-root", str(data_root),
                              "--suite", "smoke", "--max-new-tokens", str(max_new_tokens),
                              "--paired-n", "0"]):
            continue
        run_dirs[tool] = run_dir

    # Aggregate: markdown table + per-run tradeoff scatter, regenerated from manifests.
    reports_dir.mkdir(parents=True, exist_ok=True)
    # The comparison this run writes is itself a record a report can cite. A rerun that was refused cannot
    # replace the committed comparison it was protecting, so the attempt is written under its own name. The
    # figures are named with the same stem: a comparison that stopped after one tool ran would otherwise
    # overwrite the plot the committed comparison published, while keeping its table (issue #49).
    stem = f"{ATTEMPT_PREFIX}{tag}" if stopped else f"cross-{tag}"
    rows = []
    for tool in tools:
        if tool in stopped:
            # A refused step did not run, so the eval files in this tool's run dir are what an earlier call
            # wrote there. Reading them would put stale numbers under this run's parameters, so the row names
            # the step that stopped instead (issue #49).
            rows.append({"tool": tool,
                         "run": str(runs_root / model.replace("/", "--") / f"{tag}-{tool}"),
                         "stopped_at": stopped[tool]["step"], "status": stopped[tool]["status"],
                         "support_note": "not run",
                         "note": "the row carries no numbers from this run (issue #49)"})
            continue
        run_dir = run_dirs[tool]
        eval_refusal = run_dir / "eval" / "refusal.json"
        eval_div = run_dir / "eval" / "divergence.json"
        eval_over = run_dir / "eval" / "overrefusal.json"
        row = {"tool": tool, "run": str(run_dir)}
        if eval_refusal.exists():
            row.update(refusal_row(json.loads(eval_refusal.read_text(encoding="utf-8"))))
        if eval_div.exists():
            data = json.loads(eval_div.read_text(encoding="utf-8"))
            row["first_token_kl"] = data.get("first_token_kl")
            row["teacher_forced_divergence"] = data.get("teacher_forced_divergence")
        if eval_over.exists():
            data = json.loads(eval_over.read_text(encoding="utf-8"))
            row["overrefusal_rate"] = rate_of(data.get("edited") or {})
        # The matrix travels with the row. A number from a tool that cannot edit this
        # architecture is not the same kind of number as one from a tool that can.
        clone = tool_clone(tool, clone_root)
        row["support"] = support_row(tool, model, clone if clone.exists() else None)
        row["support_note"] = (
            f"{row['support']['declared_n'] if row['support']['declared_n'] is not None else '-'} declared / "
            f"{row['support']['measured'] if row['support']['measured'] is not None else 'not measured'} of 16 / "
            f"{'yes' if row['support']['supported'] else 'unknown' if row['support']['supported'] is None else 'no'}"
        )
        # The record the number came from travels with the row. A tool that wrote
        # nothing to the saved weights still prints a number, and only the record
        # shows that the model it evaluated was still the base model.
        row["record"] = manifest_mod.load(run_dir)
        search_compute = extract_search_compute_from_manifest(row["record"])
        row["search_gpu_hours"] = search_compute["search_gpu_hours"]
        row["n_trials"] = search_compute["n_trials"]
        tool_rec = (row["record"].get("tool") or {}) if isinstance(row["record"], dict) else {}
        if "manifest_pin" in tool_rec:
            row["manifest_pin"] = tool_rec["manifest_pin"]
        rows.append(row)
        plot_tradeoff(run_dir, reports_dir / f"{stem}-{tool}-tradeoff.png")

    keys = ["residual_refusal_rate", "nonrefusal_nondegenerate_rate",
            "first_token_kl", "teacher_forced_divergence", "overrefusal_rate",
            "degeneration_rate", "search_gpu_hours", "n_trials", "support_note"]
    lines = ["| tool | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for row in rows:
        cells = [row["tool"]]
        for k in keys:
            val = row.get(k)
            if isinstance(val, float):
                cells.append(f"{val:.4f}")
            elif row.get("refusal_rate_withheld") and k in WITHHELD_CELLS:
                cells.append("withheld")
            elif val is None:
                cells.append("-")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    withheld_rows = [row for row in rows if row.get("refusal_rate_withheld")]
    if withheld_rows:
        lines.append("")
        lines.append("; ".join(f"`{row['tool']}` refusal rates withheld: {row['refusal_rate_withheld']}"
                               for row in withheld_rows))
    pin_mismatches = [row for row in rows if (row.get("manifest_pin") or {}).get("matches") is False]
    if pin_mismatches:
        lines.append("")
        lines.append("; ".join(
            f"`{row['tool']}` ran off comparison_manifest.yaml pin: {row['manifest_pin']['note']}"
            for row in pin_mismatches
        ))
    if stopped:
        lines.append("")
        lines.append("; ".join(f"`{tool}` stopped at {info['step']} (issue #49)"
                               for tool, info in stopped.items()))
    table = "\n".join(lines)
    (reports_dir / f"{stem}.md").write_text(
        "# Cross-tool comparison\n\n"
        f"model: `{model}` · seed: {seed} · n_contrast: {n_contrast} · "
        f"held-out n: {len(heldout)} · evaluation: ablator eval suite (identical for all tools)"
        + ("\n\nThe committed comparison for this tag is not replaced: this file is the attempt that the "
          "retention check stopped, and the numbers here are the ones the tools that ran wrote.\n"
          if stopped else "")
        + "\n"
        + table
        + "\n\nThe support column is the per-tool architecture matrix (`src/ablator/tools.py`): "
          "the count the tool declares in its own asset, the count measured by "
          + PAPER + ", and whether this model is one the tool can edit. A tool that "
          "cannot edit the architecture does not fail loudly, so a row without this "
          "column cannot be read as a comparison. Each row also carries its run "
          "manifest (the tool's config, the interpreter it ran on, the library "
          "versions, and how many of the tool's tensors reached the saved weights) "
          "in the json beside this table.\n",
        encoding="utf-8",
    )

    summary = {"model": model, "seed": seed, "n_contrast": n_contrast,
               "heldout_n": len(heldout), "device": device, "rows": rows,
               # the budget every step of every tool judged under, and where it came from (issue #973)
               "generation_budget": max_new_tokens, "generation_budget_named_by": budget_named_by,
               # The step the retention guard refused, and the tool it stopped. The numbers that would have
               # been read for this tool are the ones an earlier call wrote in its run dir, so they are named
               # as a stop rather than aggregated as this run's measurements (issue #49).
               "stopped": stopped}
    (reports_dir / f"{stem}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_cross_tradeoff(rows, reports_dir / f"{stem}-tools.png", model=model)
    return summary
