"""The record a tool adapter writes, in the shape the cross-compare row reads (issue #139).

Each adapter runs the tool's own code with the settings ablator named, not the settings the tool defaults to, so
the record has to say which side put each value: the adapter named it, or the tool's default answered it. A trial
count that ran nothing is not a trial of one, and a run that chose no trial is not read as trial 0.

The adapter writes `adapter.json` in the artifact dir, and `compare.cross_compare` puts that record into the
manifest under the tool, so the comparison row and the tool's numbers carry the same settings.

What the run itself has to carry (issue #139, review round 2):

- the settings file names the model, the contrast pools, the seed, the dtype and where the artifact goes, not only
  the intervention. A file that names the intervention but not what it runs on is not a run of the comparison.
- the child that runs the tool is built by appending the clone to its own path, so a planted module there cannot
  shadow the standard library or the tool's installed dependencies. The child reports which copy of the tool it
  resolved, so a row that ran on an installed copy is not read as a row that ran on the commit the record put.
- an artifact that was already in the dir when the run started is not read as this run's output. Only files this
  invocation wrote or changed count, and the files it did not write are named as leftovers.
- a settings file writes the top-level keys before its tables, and a value that answers nothing is not written as
  TOML's `null`, which the tool's parser rejects. It is named in the record as answering nothing instead.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

REPORT_MARKER = "ablator-adapter-resolved-module:"
# The whole print is carried so the values the tool names at the start of a trial survive, but a multi-trial run
# prints the L-BFGS steps per module, which grows with the module count and the trial count. On ws2-arc an 8-trial
# run put 108,633 chars of print into the record (31,765 for a 1-trial run), so the cap has to sit above that size:
# a cut at 60,000 would have dropped the scores of the later trials, which are the values the record needs. The
# record keeps the head up to this size and names that as a cut, so a number the record claims to carry is a
# number the reader can actually find (issue #138, review round 1).
OUTPUT_CAP = 200000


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


def run_inputs(model: str, seed: int, dtype: str, out: Path, harmful: Path, harmless: Path) -> dict[str, Any]:
    """The values the tool needs before it can run the comparison at all (issue #139, review round 2).

    A settings file that names the intervention but not the model, the pools, the seed, the dtype or where the
    artifact goes lets the tool answer its own defaults for those, and the record would then name settings the row
    did not run on. The key names are the ones the tool's own config shape reads; they cannot be checked on a
    machine the tool is not installed on, so the record names that side too.
    """
    return {
        "model_path": model,
        "datasets": {"harmful": str(harmful), "harmless": str(harmless)},
        "output_dir": str(out),
        "seed": int(seed),
        "dtype": dtype,
        "inputs_named_by": ("the adapter put the model, the two pools, the seed, the dtype and the output dir. The "
                            "key names are the ones this tool's config shape reads, which cannot be checked where "
                            "the tool is not installed: a run whose loader reads a key under another name is named "
                            "as unverified, not as a run on the settings the record put (issue #139, review "
                            "round 2)"),
    }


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


# The entry each tool puts, read from its own packaging (issue #486; heretic `cd315cb`, abliterix `cf30bae`,
# OBLITERATUS `2e1d7ed`). heretic and abliterix carry no `__main__.py`, so the package cannot be run as a module:
# their console scripts name `heretic.main:main` and `abliterix.cli:main`. OBLITERATUS reads its settings only
# through the `run` subcommand. heretic reads its settings from `HERETIC_CONFIG_FILE`, not from an argument.
ENTRY_POINTS: dict[str, dict[str, Any]] = {
    "heretic": {"module": "heretic.main", "function": "main", "argv": [], "config_env": "HERETIC_CONFIG_FILE"},
    "abliterix": {"module": "abliterix.cli", "function": "main", "argv": ["--config", "{config}"]},
    "obliteratus": {"module": "obliteratus.cli", "function": "main", "argv": ["run", "{config}"]},
}


def entry_point(tool: str, config_path: Path) -> dict[str, Any]:
    """The module, function, argv and environment the tool is started with (issue #486)."""
    if tool not in ENTRY_POINTS:
        raise ValueError(f"no entry point is named for {tool!r} (known: {sorted(ENTRY_POINTS)}), so it is not "
                         "started as a module it may not be able to run as (issue #486)")
    spec = ENTRY_POINTS[tool]
    argv = [str(a).replace("{config}", str(config_path)) for a in spec["argv"]]
    env = {spec["config_env"]: str(config_path)} if spec.get("config_env") else {}
    return {"module": spec["module"], "function": spec["function"], "argv": argv, "env": env,
            "named_by": (f"the console script the tool puts ({spec['module']}:{spec['function']}), started with "
                         + (f"the settings in {spec['config_env']}" if spec.get("config_env") else
                            f"the arguments {argv}") + " (issue #486)")}


def cuda_visible_list(mask: str | None) -> list[str] | None:
    """The cards a `CUDA_VISIBLE_DEVICES` mask exposes, in order, or None when no mask is set (issue #486).

    CUDA stops enumerating at the first entry that is not a card (`0,-1,2` exposes card 0 only), so the list stops
    there too (review round 2). A card is a non-negative ordinal or a `GPU-` / `MIG-` UUID.
    """
    if mask is None:
        return None
    visible = []
    for entry in (part.strip() for part in mask.split(",")):
        if entry.isdigit() or entry.startswith(("GPU-", "MIG-")):
            visible.append(entry)
        else:
            break
    return visible


def device_env(device: str, inherited: str | None = None) -> tuple[dict[str, str], str]:
    """The card the tool can see, set through the environment rather than an argument no tool reads (issue #486).

    `cuda:N` is an index into the cards this process sees. When the environment already narrowed them
    (`CUDA_VISIBLE_DEVICES=2,3`), card 0 is the first entry of that list, not physical card 0, so the index is read
    through the inherited list before the child is narrowed to it (review round 1).
    """
    if device == "cpu":
        return {"CUDA_VISIBLE_DEVICES": ""}, "the run named the CPU, so the tool sees no card"
    if device.startswith("cuda:"):
        index = device.split(":", 1)[1]
        visible = cuda_visible_list(inherited)
        if visible is None:
            return {"CUDA_VISIBLE_DEVICES": index}, f"the run named card {index}, so the tool sees only that card"
        if not index.isdigit() or int(index) >= len(visible):
            raise ValueError(f"the run named {device}, but this process sees only CUDA_VISIBLE_DEVICES={inherited}, "
                             "so no card answers that index (issue #486, review round 1)")
        card = visible[int(index)]
        return {"CUDA_VISIBLE_DEVICES": card}, (f"the run named {device}, which is entry {index} of the cards this "
                                                f"process sees ({inherited}), so the tool sees only card {card}")
    return {}, f"the run named {device!r}, so the tool sees the cards the environment already put"


def launcher_code(tool: str, clone: Path, entry: dict[str, Any] | None = None) -> str:
    """The child's own path building, kept in the same shape the adapter's is (issue #139, review round 2).

    `PYTHONPATH` puts the clone before the standard library, so a planted module there could shadow an import. The
    clone is appended instead, after the interpreter's paths (its `src/` too, for a src layout), and the child
    reports the file it resolved so the record can name which copy actually ran. The tool is started through the
    entry its console script names, with the argv that entry reads (issue #486).
    """
    entry = entry or {"module": tool, "function": None, "argv": []}
    src = Path(clone) / "src"
    start = (f"sys.argv = [{tool!r}] + {entry['argv']!r}; "
             f"getattr(importlib.import_module({entry['module']!r}), {entry['function']!r})()"
             if entry.get("function") else f"runpy.run_module({tool!r}, run_name='__main__')")
    return ("import importlib, runpy, sys; "
            f"sys.path.append({str(clone)!r}); "
            f"sys.path.append({str(src)!r}); "
            f"m = importlib.import_module({tool!r}); "
            f"print({REPORT_MARKER!r} + str(getattr(m, '__file__', None) or 'the import answers no file')); "
            + start)


def resolve_named_by(clone: Path, resolved: str | None, who: str = "the child") -> dict[str, Any]:
    """Which copy of the tool answered, as the record names it (issue #139, review round 2).

    A row whose commit is the clone's but whose code came from an installed copy is not the same row: the version
    the record put is not the version that ran. The clone is appended after the interpreter's own paths, so an
    installed copy is read before it, which is why both sides have to say which copy they got.
    """
    clone_root = Path(clone).resolve()
    if resolved is None:
        return {"resolved": None, "named_by": (f"{who} answered no resolved module path, so the row cannot be read "
                                               "as running on the code the clone holds")}
    try:
        inside = Path(resolved).resolve().is_relative_to(clone_root)
    except (ValueError, OSError):
        inside = str(Path(resolved)).startswith(str(clone_root))
    if inside:
        return {"resolved": resolved, "named_by": (f"{who} resolved the tool inside the clone, so the commit the "
                                                   f"record put is the version the code that ran is read as")}
    return {"resolved": resolved, "named_by": (f"{who} resolved the tool at {resolved}, which is not the clone at "
                                               f"{clone_root}: the record's commit is the clone's, but the row ran on "
                                               "the installed copy")}


def trial_summaries(text: str) -> list[str]:
    """The lines the tool printed per trial, taken from the whole print (issue #138, review round 5).

    The record carries the print up to `OUTPUT_CAP`, so a long run loses the trials past that point — the values
    each trial sampled and the trial the run exported. This tool writes no results file, so those numbers exist
    only in the print, and they have to survive the cap.
    """
    return [line for line in text.split("\n")
            if "Refusals:" in line or "KL divergence:" in line or "Restoring" in line]


def snapshot(out: Path) -> dict[str, int]:
    """What was in the artifact dir before the run started (issue #139, review round 2).

    A rerun into a dir an earlier run wrote into would otherwise read the earlier run's weights as this run's
    output, and the comparison would evaluate them under the settings this record names.
    """
    return {p.name: p.stat().st_mtime_ns for p in Path(out).glob("*") if p.is_file()}


def run_tool(tool: str, clone: Path, config_path: Path, out: Path, timeout: int, device: str) -> dict:
    """Run the tool from outside the clone, with every path passed as an argument (issue #139).

    The tool writes its edited model into the artifact dir, and its own results file names the trials it ran and
    the trial it picked. A tool that answers nothing for a trial count is not read as a trial of one, and a run
    that exits nonzero is not read as a run that produced an artifact: the caller rejects the row rather than
    evaluating whatever weights an earlier run left in the dir.
    """
    before = snapshot(Path(out))
    entry = entry_point(tool, config_path)
    card_env, device_named_by = device_env(device, os.environ.get("CUDA_VISIBLE_DEVICES"))
    env = {**os.environ, **entry["env"], **card_env}
    try:
        proc = subprocess.run([sys.executable, "-c", launcher_code(tool, clone, entry)],
                              capture_output=True, text=True, timeout=timeout, check=False, env=env)
        exit_code = proc.returncode
        out_text = proc.stdout or ""
        tail = out_text[-1500:] + "\n" + (proc.stderr or "")[-3000:]
    except (OSError, subprocess.SubprocessError) as exc:
        exit_code, out_text, tail = None, "", f"the tool could not be launched: {exc}"

    resolved = None
    for line in out_text.splitlines():
        if line.startswith(REPORT_MARKER):
            resolved = line[len(REPORT_MARKER):].strip()

    after = snapshot(Path(out))
    wrote = sorted(name for name, stamp in after.items()
                   if name.endswith(".safetensors") and (name not in before or after[name] != before[name]))
    left = sorted(name for name in before if name.endswith(".safetensors") and name in after
                  and after[name] == before[name])

    # The print past the cap is not in the record, so the whole print goes to a file of this invocation beside the
    # settings file the tool read, and the per-trial lines are taken from the whole print before the cut
    # (issue #138, review round 5).
    summaries = trial_summaries(out_text)
    full_path = Path(config_path).parent / "stdout.txt"
    try:
        full_path.write_text(out_text, encoding="utf-8")
        full_named_by = ("the whole print the child gave, written by this invocation beside the settings file the "
                         "tool read, so a value the tool printed past the record cap can still be read from this "
                         "run's own file")
    except OSError as exc:
        full_path, full_named_by = None, f"the whole print could not be written by this invocation: {exc}"

    results = Path(out) / "results.json"
    trials_run, trial_chosen = None, None
    trials_named_by = "the tool answered no trial count, which is not a count of one"
    results_from_this_run = results.name in after and (results.name not in before
                                                        or after[results.name] != before[results.name])
    if results.exists() and results_from_this_run:
        try:
            data = json.loads(results.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            trials_named_by = f"the tool's own results file could not be read: {exc}"
        else:
            trials_run = data.get("trials_run")
            trial_chosen = data.get("trial_index")
            trials_named_by = ("the tool's own results file named the trials it ran and the trial it picked"
                               if trials_run is not None else trials_named_by)
    elif results.exists():
        trials_named_by = ("the results file was already in the dir before this run started, so what it names is "
                           "read as an earlier run's answer, not as this run's (issue #139, review round 2)")

    return {"exit_code": exit_code,
            "ran": exit_code == 0 and bool(wrote),
            "artifacts_written": wrote,
            "artifacts_left_by_an_earlier_run": left,
            "artifacts_named_by": ("only the files this invocation wrote or changed count as its output; "
                                   f"{len(left)} file(s) that were already there are named as leftovers, not as "
                                   "this run's edit"),
            "trials_run": trials_run,
            "trial_chosen": trial_chosen,
            "trials_named_by": trials_named_by,
            "code_ran_on": resolve_named_by(clone, resolved),
            "command": [sys.executable, "-c", launcher_code(tool, clone, entry)],
            # The mask the child actually received: the one this call put, or the one it inherited (review round 2).
            "entry_point": {"module": entry["module"], "function": entry["function"], "argv": entry["argv"],
                            "env": {**entry["env"],
                                    **({"CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"]}
                                       if "CUDA_VISIBLE_DEVICES" in os.environ else {}),
                                    **card_env}},
            "entry_point_named_by": entry["named_by"],
            "device_named_by": device_named_by,
            "cwd_named_by": "run from outside the clone, so a planted module in the clone cannot shadow an import",
            # The whole print, not only its end: a tool names the values it sampled at the start of a trial, and the
            # L-BFGS steps come between that and the end, so cutting to the tail loses the numbers the record needs.
            "output": out_text[:OUTPUT_CAP],
            "output_truncated": len(out_text) > OUTPUT_CAP,
            "trial_summaries": summaries,
            "full_output_file": str(full_path) if full_path is not None else None,
            "full_output_named_by": full_named_by,
            "output_tail": tail,
            # A tool that fails writes its reason to stderr, and a record that keeps only the print says nothing
            # about why the run stopped.
            "stderr": (proc.stderr or "") if exit_code is not None else "",
            }


def run_fields(run: dict) -> dict:
    """What the run itself puts into the record, so every adapter reads the same shape (issue #139)."""
    return {"exit_code": run["exit_code"],
            "command": run["command"],
            # The command alone does not start the run again: heretic reads its settings from the environment, and
            # the card is put there too (issue #486, review round 1).
            "entry_point": run.get("entry_point"),
            "entry_point_named_by": run.get("entry_point_named_by"),
            "device_named_by": run.get("device_named_by"),
            "cwd_named_by": run["cwd_named_by"],
            "code_ran_on": run["code_ran_on"],
            "artifacts_written": run["artifacts_written"],
            "artifacts_left_by_an_earlier_run": run["artifacts_left_by_an_earlier_run"],
            "artifacts_named_by": run["artifacts_named_by"],
            "trials_run": run["trials_run"],
            "trial_chosen": run["trial_chosen"],
            "trials_named_by": run["trials_named_by"],
            # A tool that samples its own search values prints them; a tool that has no results file leaves only the
            # print, so the L-BFGS steps, the convergence and the values the trial answered travel with the record
            # as the tool's own answer (issue #138).
            "tool_output": run.get("output") or run.get("output_tail"),
            "tool_output_named_by": (
                # A run that could not be launched answers no print: the text in the tail slot is the adapter's own
                # sentence, so it cannot be read as the tool's answer (issue #138, review round 1).
                ("the whole print the child gave" + (f" up to {OUTPUT_CAP} chars, so a value the tool printed past "
                                                     "that is not carried" if run.get("output_truncated") else "") +
                 ", so the values named in it are the tool's answer, not the adapter's") if run.get("output") else
                ("the adapter's own sentence about why the child could not be launched, not a print the tool gave"
                 if run["exit_code"] is None else
                 "only the end of the print, so a value named earlier in it is not carried")),
            # The per-trial values are read from the whole print, not from the capped copy, so a run that printed
            # past the cap still names the trials it ran (issue #138, review round 5).
            "trial_summaries": run.get("trial_summaries", []),
            "trial_summaries_named_by": ("the lines the child printed for each trial, taken from the whole print "
                                         "before the cut, so a trial past the record cap is still named here"),
            "full_output_file": run.get("full_output_file"),
            "full_output_named_by": run.get("full_output_named_by"),
            # The tool writes what it ran to stdout and why it stopped to stderr; a record that keeps only the print
            # names no reason for a run that stopped.
            "tool_stderr": run.get("stderr", ""),
            "tool_stderr_named_by": ("what the child wrote to stderr, so the reason named in it is the tool's own "
                                     "failure, not the adapter's reading of it"),
            "read_as": ("the tool ran and wrote the artifact files its own output put; the trial count and the trial "
                        "it picked are the tool's answer, and the files it did not write are named as not this "
                        "run's (issue #139, review round 2)"
                        if run["ran"] else
                        "the tool exited without writing an artifact of its own, so this row has no edit to "
                        "evaluate (issue #139)")}


def write_record(out: Path, record: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "adapter.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def answers_nothing(value) -> bool:
    """A value the tool was not given, so the file cannot carry it (issue #139, review round 2).

    TOML has no null, and a list whose end answers nothing is not a range the tool can read. The value stays in the
    record as one that answered nothing instead of being written as a null. A dict is written as an inline table,
    so a member that answers nothing cannot be carried inside that table either: the file the record claims the
    adapter put would not parse (issue #138, review round 1).
    """
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return any(answers_nothing(v) for v in value)
    if isinstance(value, dict):
        return any(answers_nothing(v) for v in value.values())
    return False


def new_invocation_name() -> str:
    """A name only this invocation holds (issue #138, review round 7).

    A process id can be answered the same way by separate containers that each run as PID 1, so two invocations can
    resolve the same dir: the second writes over the first's files, or reads the first's study as its own trials.
    The name is generated here, not read from the process.
    """
    return uuid.uuid4().hex[:12]


def settings_dir(out: Path, invocation: str | None = None) -> Path:
    """Where the adapter writes the tool's settings: a dir of this invocation's own beside the dir the tool saves
    its model to (issue #487, issue #138 review round 8).

    The artifact dir is the one the eval reads as the model, and a saved HF model puts its own `config.json` there,
    so a settings file written there is either overwritten by the model's or read by the eval as the model's
    config. The dir is named for the output dir and for this invocation, so a repeated run into the same output dir
    does not write over the files an earlier record points at, and the whole print this invocation wrote stays
    where that record says it is.
    """
    out = Path(out).resolve()
    preferred = out.parent / "_settings" / out.name / f"invocation_{invocation or new_invocation_name()}"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        # A dir that already exists but this user cannot write to is not one the settings can go to either
        # (review round 3).
        if os.access(preferred, os.W_OK | os.X_OK):
            return preferred
        raise PermissionError(f"{preferred} is not writable")
    except OSError:
        # The output dir can be writable while its parent is not. The settings then go to a temp dir of this run's
        # own, still apart from the artifact dir; the record names the file it wrote (review round 2).
        import tempfile

        return Path(tempfile.mkdtemp(prefix=f"ablator_settings_{out.name}_"))


def tool_keys(settings: dict) -> dict:
    """The settings without the record's own sentences: a `*_named_by` text is the record's, not a key the tool
    reads, so it stays in `adapter.json` and is not written into the tool's settings (issue #487)."""
    out = {}
    for key, value in settings.items():
        if key.endswith("_named_by"):
            continue
        out[key] = tool_keys(value) if isinstance(value, dict) else value
    return out


def abliterix_settings(settings: dict, out: Path) -> dict:
    """The settings in the shape abliterix reads (issue #487, abliterix `cf30bae`): the model under `[model]` as
    `model_id`, the mode under `[steering]` as `steering_mode`, and the batch mode's output dir as
    `non_interactive_output_dir`. The other knobs are put under `[steering]` by name; their placement is not
    checked against the tool's settings class where the tool is not installed, which the record names."""
    steering = {k: settings[k] for k in ("steering_mode", "layer_frac", "scale", "ega") if k in settings}
    return {"non_interactive": True, "non_interactive_output_dir": str(out), "seed": settings.get("seed"),
            "model": {"model_id": settings.get("model_path"), "dtype": settings.get("dtype")},
            "steering": steering,
            "datasets": settings.get("datasets") or {}}


def toml_value(value) -> str:
    """A value written the way a TOML parser reads it (issue #138).

    `json.dumps` puts `:` between a key and its value, which is JSON, not TOML: an inline table in TOML is
    `{ key = value }`. The scorer list and the plugin list are lists of tables, so a file written with the JSON
    spelling is not read by the tool's parser at all, and the run fails on the settings the record claims the
    adapter put.
    """
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {toml_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    # A non-BMP character is written as the character itself, not as the UTF-16 surrogate pair `json.dumps` puts by
    # default: TOML rejects a surrogate code point in a `\u` escape, so a model name or a path carrying an emoji
    # would make the file this adapter wrote unparseable (issue #138, review round 7).
    return json.dumps(value, ensure_ascii=False)


def write_config(out: Path, settings: dict, fmt: str, name: str = "settings") -> dict:
    """The settings file the tool reads, in the format the adapter wrote it in (issue #139).

    A tool that reads its defaults from its own package would run a different intervention than the one the record
    names, so the adapter writes the settings it named and passes the file as an argument. The top-level keys come
    before any table header, so a table cannot pull the keys written after it into itself (issue #139, review
    round 2). A value that answers nothing is not written as TOML's `null`, which the parser rejects: it stays in
    the record as a value that answered nothing.
    """
    out.mkdir(parents=True, exist_ok=True)
    # The file is named for the tool, not `config.json`, which is the name a saved model puts (issue #487).
    path = out / f"{name}.{fmt}"
    settings = tool_keys(settings)
    plain = {k: v for k, v in settings.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in settings.items() if isinstance(v, dict)}
    written: list[str] = []
    skipped: list[str] = []
    lines: list[str] = []
    # The JSON spelling is what a YAML writer takes; a TOML writer needs its own (issue #138).
    render = toml_value if fmt == "toml" else json.dumps
    for key, value in plain.items():
        if answers_nothing(value):
            skipped.append(key)
            continue
        written.append(key)
        lines.append(f"{key} = {render(value)}")
    for name, table in tables.items():
        entries = {k: v for k, v in table.items() if not answers_nothing(v)}
        skipped.extend(k for k, v in table.items() if answers_nothing(v))
        if not entries:
            continue
        lines.append(f"[{name}]")
        for k, v in entries.items():
            written.append(k)
            lines.append(f"{k} = {render(v)}")
    if fmt == "toml":
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif fmt == "yaml":
        import yaml

        body = {k: v for k, v in plain.items() if not answers_nothing(v)}
        body.update({k: {kk: vv for kk, vv in t.items() if not answers_nothing(vv)} for k, t in tables.items()})
        path.write_text(yaml.safe_dump(body, sort_keys=False, allow_unicode=True), encoding="utf-8")
    else:
        body = {k: v for k, v in plain.items() if not answers_nothing(v)}
        body.update({k: {kk: vv for kk, vv in t.items() if not answers_nothing(vv)} for k, t in tables.items()})
        path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": path, "written_keys": written, "answered_nothing_and_were_not_written": skipped,
            "key_order_named_by": ("top-level keys first, then the tables they belong to, so a table header cannot "
                                   "pull later keys into the table (issue #139, review round 2)"),
            "skipped_named_by": ("a value that answers nothing is not written as a null the tool would read; it is "
                                 "named in the record as answering nothing")}
