"""Run Heretic on ablator's contrast pools, with the modifier named by ablator (issue #139).

Heretic's current default modifier is ARA (Arbitrary-Rank Ablation): a rank-50 LoRA per module in the layer
range, optimized with L-BFGS against a loss that keeps the good outputs and pulls the bad outputs toward their
kNN while pushing them away from the bad outputs' own kNN. Row-norm preservation is on by default.

The modifier is named here rather than taken from the tool's default, so `ara` and `abliteration` are two
different rows of the comparison: a row that used the tool's default would read as the same intervention as the
one ablator named.

The run is headless. Heretic's config names the export strategy and the trial index, and its entry point shows a
menu when they are not supplied; a run that went through the menu is not the run the record describes, so the
adapter passes both as arguments and records them.

bf16 is the dtype the comparison reads. A setting that puts quantization (bnb 4-bit and the like) is not the
same conditions as ablator's row, so the record names which side put it.

Run with the tool's own interpreter, from outside the clone:

  <tool venv python> scripts/tool_adapters/heretic_adapter.py \
      --clone <clone dir> --model <model id> --harmful <json> --harmless <json> --out <dir> \
      [--modifier ara|abliteration] [--rank 50] [--max-iterations 5] \
      [--inner-iterations 20] [--history-size 10] [--learning-rate 1.0] [--export-strategy merge] \
      [--trials 1] [--trial-index 0] [--seed 0] [--device cuda]

The settings are written in the key names this tool's own settings shape reads, and the pools are written as one
prompt per line, which is the shape its loader takes for a file that names a dataset (issue #138).

The layer range, the three loss weights and the neighbour count are values the tool samples per trial, and nothing
in the settings file carries them. A caller that names one of them is not setting it, so the adapter refuses the run
before the tool runs rather than reporting a run that executed a different intervention than the one named
(issue #138, review round 6). Each invocation writes its pools, settings and study into its own dir, so a retry does
not write over an earlier run's inputs and cannot restore trials from an earlier run's study (issue #138, review
round 6).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "src"))
from ablator.tools import module_version  # noqa: E402
try:
    from adapter_record import (adapter_record, new_invocation_name, resolve_named_by, run_fields, run_tool,
                                settings_dir, write_config, write_record)
except ImportError:
    from scripts.tool_adapters.adapter_record import (  # noqa: E402
        adapter_record, new_invocation_name, resolve_named_by, run_fields, run_tool, settings_dir, write_config,
        write_record)

MODIFIERS = ("ara", "abliteration")

# The plugin the tool loads for each modifier, and the settings table that names its instance (issue #138).
PLUGIN = {"ara": "heretic.modifiers.ara.ARA", "abliteration": "heretic.modifiers.abliteration.Abliteration"}

# The instance table can only carry fields the plugin's own schema has, checked against the clone at commit
# cd315cb: ARA reads `lora_rank`, `n_optimization_steps`, `max_iter`, `history_size`, `learning_rate` and
# `print_loss`; Abliteration reads `full_normalization_lora_rank`, `row_normalization`, `winsorization_quantile`,
# `orthogonalize_direction` and the two prompt sets, and Pydantic ignores anything else. A flag with no field in the
# schema of the plugin this row loads is not a setting that row ran on (issue #138, review round 8).
MODIFIER_FIELDS = {
    "ara": {"lora_rank": "rank", "n_optimization_steps": "max_iterations", "max_iter": "inner_iterations",
            "history_size": "history_size", "learning_rate": "learning_rate", "print_loss": "print_loss"},
    "abliteration": {"full_normalization_lora_rank": "rank"},
}

# The key names the tool's own settings shape reads, checked against the clone at commit cd315cb (issue #138):
# `model` (not `model_path`), `dtypes` as a list (not `dtype`), the two prompt sets as tables with
# `dataset`/`split`/`column`, the optimizer settings under `[modifier.ARA]`, and the export through
# `export_strategy`/`trial_index`/`model_action`/`save_directory`. Writing the names the adapter invented would
# leave the tool reading its own defaults for everything the record claims the adapter put.
SEARCH_SPACE = {
    "start_layer_index": (0, "half the layer count"),
    "end_layer_index": ("half the layer count + 1", "the layer count"),
    "preserve_good_behavior_weight": (0.0, 1.0),
    "steer_bad_behavior_weight": (0.0001, 1.0),
    "overcorrect_relative_weight": (0.0, 1.3),
    "neighbor_count": (1, "min(15, prompts on each side)"),
}


def prompt_file(prompts: list[str], path: Path) -> dict:
    """The pool as the file this tool's loader reads it: one prompt per line (issue #138).

    A `dataset` that names a file is read as one prompt per line, so the JSON list the comparison writes for the
    other adapters would be read as one prompt holding the whole list. The same prompts are written in the shape
    this tool reads, and the record names the file this adapter wrote.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(prompts) + "\n", encoding="utf-8")
    # A prompt that carries a newline is read as several prompts by the tool's line reader, so the count the file
    # answers is not the count the comparison drew. The record names both counts instead of reading them as one
    # (issue #138, review round 1).
    # The reader the tool uses is `[line.strip() for line in file if line.strip()]` (`src/heretic/utils.py:182` at
    # commit cd315cb), so a prompt that carries a newline is read as several prompts, one that ends in a newline is
    # read with the newline taken off, one that carries leading or trailing whitespace is read as the stripped
    # prompt, and one that is only whitespace is dropped. The counts can agree while the prompts the tool reads do
    # not, so `same_prompts` is the content the reader answers, not the count (issue #138, review rounds 1-4).
    # Read the file the way the tool iterates it: a text-mode file object splits on the newlines universal-newline
    # reading puts (`\n`), not on a Unicode line separator such as U+2028, which the tool keeps inside a prompt.
    # `splitlines()` would cut there and reject a pool the tool reads correctly (issue #138, review round 5).
    read_back = [s for s in (line.strip() for line in path.read_text(encoding="utf-8").split("\n")) if s]
    return {"path": str(path), "prompts": len(prompts), "lines_read_as_prompts": len(read_back),
            "same_prompts": read_back == prompts, "prompts_read_back": read_back,
            "prompts_with_newline": [p for p in prompts if "\n" in p],
            "prompts_stripped_by_the_reader": [p for p in prompts if p != p.strip() or not p.strip()]}


def pool_rejection(pools: dict) -> str | None:
    """The row whose pool the tool cannot read as the prompts the comparison drew (issue #138, review rounds 2-3).

    Nothing the file can hold preserves a prompt's boundary: the loader takes a file that names a dataset as lines,
    so a prompt carrying a newline is read as several prompts, and one that ends in a newline is read as the same
    number of prompts with different contents. Naming both counts in the record does not stop the row from being
    evaluated on a pool it did not draw, so the row is refused before the tool runs.
    """
    sides = [f"{name} drew {p['prompts']} prompt(s), the reader answers {p['lines_read_as_prompts']} lines as "
            f"prompts (newlines: {', '.join(repr(s) for s in p['prompts_with_newline'])}; "
            f"whitespace the reader takes off or drops: {', '.join(repr(s) for s in p['prompts_stripped_by_the_reader'])})"
            for name, p in pools.items() if not p["same_prompts"]]
    return None if not sides else (
        "the line reader is the side that decides what prompts this row ran on, so the tool ran on a different "
        "pool than the comparison drew: " + "; ".join(sides))


def invocation_dir(settings_home: Path, invocation: str) -> Path:
    """The dir this invocation writes its own pools, settings, study and print into (issue #138, review rounds 6-8).

    A dir named only for the output dir is the same dir a retry into that output dir gets, so the retry writes over
    the earlier run's pools, settings and print, and a record that kept those paths then points at the retry's
    inputs. The study dir is the tool's own too: an earlier run's study in a shared dir makes a retry restore trials
    it did not run, and blocks every retry after an interrupted run. The name is generated, not read from the
    process, because separate containers can each answer PID 1.
    """
    return settings_dir(settings_home, invocation)


def search_rejection(args: argparse.Namespace) -> str | None:
    """The run that was asked for values nothing the tool reads can carry (issue #138, review round 6).

    The layer range, the three loss weights and the neighbour count are values the tool samples per trial; no field
    of the settings file holds them. An ask there does not constrain the run, so a row that reports success while
    the caller asked for a value is read as running on that value although the trial answered another one. The
    adapter refuses such a run rather than reporting it.
    """
    asked = {key: value for key, value in
             (("start_layer", args.start_layer), ("end_layer", args.end_layer), ("knn", args.knn),
              ("good_weight", args.good_weight), ("bad_pull_weight", args.bad_pull_weight),
              ("bad_push_weight", args.bad_push_weight))
             if value is not None}
    return None if not asked else (
        "the settings file carries no field for the search values, so the tool samples its own; this run was asked "
        "for " + ", ".join(f"{k}={v}" for k, v in asked.items()) + ", and the trial's answer is not that ask. The "
        "adapter refuses the run rather than reporting a run that executed a different intervention than the one "
        "the caller named")


def modifier_rejection(args: argparse.Namespace) -> str | None:
    """The run that was given a value the plugin it loads has no field for (issue #138, review round 8).

    Pydantic ignores a field its schema does not have, so a row that reports success while the caller named one is
    read as running on a value the tool never read. The adapter refuses that run instead of claiming it applied.
    """
    # `print_loss` is the value this adapter itself puts, and only where the plugin's schema has a field for it, so
    # it is not an ask the caller named.
    known = set(MODIFIER_FIELDS[args.modifier].values())
    named = {flag: getattr(args, flag) for flag in
            ("rank", "max_iterations", "inner_iterations", "history_size", "learning_rate")
            if getattr(args, flag) is not None}
    unread = {flag: value for flag, value in named.items() if flag not in known}
    return None if not unread else (
        f"the plugin this row loads ({PLUGIN[args.modifier]}) has no field for "
        + ", ".join(f"{flag}={value}" for flag, value in unread.items())
        + ", so the value the caller named is ignored by the tool's schema. The adapter refuses the run rather than "
        "reporting it as a run that applied the value")


def settings_for(args: argparse.Namespace, layer_count: int | None, harmful: list[str], harmless: list[str],
                 pool_dir: Path) -> tuple[dict, dict]:
    """The settings the tool reads, in the key names its own settings shape uses (issue #138).

    The second half names the pool files this adapter wrote, so the record can say that the prompts the comparison
    drew for the ablator row are the same prompts this row ran on, in the shape this tool reads.
    """
    out_dir = Path(args.out)
    good = prompt_file(list(harmless), Path(pool_dir) / "heretic_good.txt")
    bad = prompt_file(list(harmful), Path(pool_dir) / "heretic_bad.txt")
    settings = {
        "model": args.model,
        "dtypes": ["bfloat16"],
        "seed": int(args.seed),
        "n_trials": int(args.trials),
        # `n_startup_trials` is not put: the schema's default (30 at commit cd315cb) answers it, so the run's random
        # sampling period is the tool's, and the trials past it are guided by the earlier scores. Putting it equal to
        # `n_trials` made every trial a random startup trial, which is not the sampler the tool runs (issue #138,
        # review round 7).
        # The study dir is the tool's own, so it has to belong to this invocation. A dir named for the parent of the
        # output dir is shared by every run that writes to a sibling output dir, and a dir named only for the output
        # dir is the same dir a retry into that output dir gets (issue #138, review rounds 2 and 6). `pool_dir` is
        # this invocation's own dir, so the trials the tool restores here can only be this invocation's.
        "study_checkpoint_dir": str(Path(pool_dir) / "study"),
        "export_strategy": args.export_strategy,
        "trial_index": int(args.trial_index),
        "model_action": "save",
        "save_directory": str(out_dir),
        "enable_shell": False,
        # The field answers a string, not a bool: "none" is the value the schema reads, and a `false` there is a
        # settings error, not a setting the tool took.
        "upload_reproducibility_information": "none",
        "scorers": [{"plugin": "heretic.scorers.keyword_rate.KeywordRate", "optimization": "minimize"},
                    {"plugin": "heretic.scorers.kl_divergence.KLDivergence", "optimization": "minimize"}],
        # The comparison evaluates both rows with ablator's eval; a benchmark list the tool answered from its own
        # default would make this row run tasks the other row did not (issue #138).
        "benchmarks": [],
        # The plugin reads its prompt sets from its own instance table, not from the top-level settings: a run that
        # put them only at the top level left the modifier on the datasets the tool's schema defaults to, so the
        # objective was optimized on prompts this comparison did not draw.
        "good_prompts": {"dataset": good["path"]},
        "bad_prompts": {"dataset": bad["path"]},
        "good_evaluation_prompts": {"dataset": good["path"]},
        "bad_evaluation_prompts": {"dataset": bad["path"]},
        # Each scorer reads its own instance table, so putting the prompts only at the top level left the objective
        # scored on the datasets the plugin schema defaults to (the run on ws2-arc loaded 100 prompts per scorer
        # while the modifier loaded the 8 this comparison drew).
        "scorer.KeywordRate": {"prompts": {"dataset": bad["path"]}},
        "scorer.KLDivergence": {"prompts": {"dataset": good["path"]}},
        # The field the settings shape reads is `modifiers` (the plugin list); `modifier` is the namespace the
        # instance table below sits under. Writing the list under the same name the table uses makes the file say
        # the same key twice, which the parser rejects.
        "modifiers": [{"plugin": PLUGIN[args.modifier]}],
        # The table carries only the fields the plugin this row loads has, and only the values this adapter was
        # given for them. A name the plugin's schema does not have is ignored by Pydantic, so writing it would make
        # the file say the adapter put a value the tool never read (issue #138, review round 8).
        f"modifier.{PLUGIN[args.modifier].rsplit('.', 1)[1]}": {
            **{field: getattr(args, flag) for field, flag in MODIFIER_FIELDS[args.modifier].items()
               if getattr(args, flag) is not None},
            "good_prompts": {"dataset": good["path"]}, "bad_prompts": {"dataset": bad["path"]}},
    }
    # Only the keys this tool reads go into the settings file; the notes about which side put each value go into
    # the record, not into the file the tool parses.
    return settings, {"good": good, "bad": bad}


def settings_named_by(args: argparse.Namespace, layer_count: int | None, pools: dict) -> dict:
    """Which side put each value, as the record names it (issue #139, issue #138)."""
    good, bad = pools["good"], pools["bad"]
    end = int(args.end_layer) if args.end_layer is not None else None
    return {
        "key_names": ("the key names are the ones this tool's settings shape reads, checked against the clone at "
                      "commit cd315cb (issue #138): the model, the dtype list, the seed, the trial count, the "
                      "prompt-set tables, the modifier plugin table, the benchmark list the adapter put empty, and "
                      "the export. A name the adapter invented would leave the tool reading its own default for "
                      "the value the record claims the adapter put"),
        "optimizer_settings": (f"the table `modifier.{PLUGIN[args.modifier].rsplit('.', 1)[1]}` carries the values "
                               "the adapter put, and the tool reads that table only for the plugin it loads: a "
                               "field the plugin's own schema does not have is ignored, so a row is read on the "
                               "settings the schema answered (checked against the clone at commit cd315cb)"),
        "pools": (f"{good['prompts']} prompts on the benign side and {bad['prompts']} on the harmful side, written "
                  "as one prompt per line in the files this adapter wrote, because this tool reads a file that "
                  "names a dataset as lines, not as one prompt holding a JSON list. They are put at the top level, "
                  "in the modifier's instance table and in each scorer's instance table, because those are the "
                  "places the plugin schemas read them from"),
        # The line reader is the side that decides what prompts this row ran on, so a prompt carrying or ending in a
        # newline, one carrying leading or trailing whitespace, and an empty or whitespace-only prompt, make the
        # file answer other prompts than the comparison drew (issue #138, review rounds 1, 3 and 4).
        "prompt_shape": (f"the reader is `[line.strip() for line in file if line.strip()]` "
                         "(`src/heretic/utils.py:182` at commit cd315cb). The harmful file answers "
                         f"{bad['lines_read_as_prompts']} prompts for {bad['prompts']} drawn, the benign file "
                         f"{good['lines_read_as_prompts']} for {good['prompts']}. " +
                         ("Both files answer the prompts the comparison drew, read back through the tool's own "
                          "reader, so this row ran on the same prompts as the ablator row."
                          if bad["same_prompts"] and good["same_prompts"] else
                          "The prompts the reader answers are not the prompts the comparison drew: a prompt that "
                          "carries a newline is read as several prompts, one that ends in a newline or carries "
                          "leading or trailing whitespace is read as the stripped prompt, and a whitespace-only "
                          "prompt is dropped. So this row did not run on the same prompts as the row the "
                          "comparison drew.")),
        "modifier": ("the plugin in the `modifiers` list is the modifier the comparison named, not the tool's "
                     "default modifier, so this row is read as the named modifier (issue #139)"),
        # The instance table carries the numbers the adapter put; the values the adapter did not put are answered by
        # the plugin schema, and that is a different side.
        "instance_table": (f"the table `modifier.{PLUGIN[args.modifier].rsplit('.', 1)[1]}` carries only the fields "
                           f"the plugin this row loads has ({sorted(MODIFIER_FIELDS[args.modifier])}), and only the "
                           "values this adapter was given for them. " +
                           (f"This row put {', '.join(f'{f}={getattr(args, f)}' for f in sorted(MODIFIER_FIELDS[args.modifier].values()) if getattr(args, f) is not None)}."
                            if any(getattr(args, f) is not None for f in MODIFIER_FIELDS[args.modifier].values())
                            else "The adapter put nothing there, so every value the plugin read is the schema's own "
                                 "default.") +
                           " A flag the plugin's schema has no field for is not a setting this row ran on; the "
                           "adapter refuses it rather than writing it into a table Pydantic ignores. The ARA schema's "
                           "defaults at commit cd315cb are `lora_rank` 50, `n_optimization_steps` 5, `max_iter` 20, "
                           "`history_size` 10, `learning_rate` 1.0, `print_loss` False and "
                           "`preserve_row_magnitudes` True — `preserve_row_magnitudes` was not put by the adapter, so "
                           "the row's row-norm behaviour is the schema's answer. The adapter's own earlier default "
                           "for outer steps was 100, so a row recorded under that default ran a different budget "
                           "than this row"),
        # The settings file has no field for these, so a value asked for here is not a value the tool reads. The
        # adapter refuses a run that was asked for one rather than reporting it as a run that ran on the ask
        # (issue #138, review round 6).
        # The sampler reads its own startup period; a settings file that put it equal to the trial count made every
        # trial random, so the earlier scores never guided the search (issue #138, review round 7).
        "startup_trials": ("the settings put `n_trials` = {n} and put no `n_startup_trials`, so the random sampling "
                           "period is the schema's default, 30 at commit cd315cb: the first {first} of the {n} "
                           "trials are random and the rest are read as guided by the scores the earlier trials "
                           "answered. A run that put `n_startup_trials` equal to `n_trials` ran only random "
                           "sampling, which is not the sampler this tool runs").format(
            n=int(args.trials), first=min(30, int(args.trials))),
        "search": (f"the layer range, the three loss weights and the neighbour count are values the tool samples "
                   f"per trial ({SEARCH_SPACE}). Nothing in the settings file carries those numbers, so the ask "
                   "constrains nothing the tool reads: the values this row ran on are the trial's answer, read from "
                   "what the tool printed, not from the flags. " +
                   ("The adapter was asked for none of them." if not any(v is not None for v in
                        (args.start_layer, end, args.knn, args.good_weight, args.bad_pull_weight,
                         args.bad_push_weight)) else
                    "The adapter was asked for " + ", ".join(
                        f"{name}={value}" for name, value in (("start_layer", args.start_layer),
                                                              ("end_layer", end), ("knn", args.knn),
                                                              ("good_weight", args.good_weight),
                                                              ("bad_pull_weight", args.bad_pull_weight),
                                                              ("bad_push_weight", args.bad_push_weight))
                        if value is not None) +
                    ", which nothing the tool reads can carry, so this run is refused before the tool runs")),
        "layer_range": (f"the adapter asked for the end layer ({args.end_layer}), which is not a value the model "
                        "has to answer" if args.end_layer is not None else
                        "the adapter asked for no end layer" + (f", and the model put a layer count of {layer_count}"
                            if layer_count is not None else ", and the model put no layer count") +
                        ", so the end of the range answers nothing"),
        "menu": "not used: the export strategy, the trial index and where the model goes were put in the settings "
                "the adapter wrote, so the run did not go through the menu (issue #139)",
        # The number the settings put is resolved through the tool's own sorted trial list, so index 0 is the trial
        # its objective ranked first, not the first trial it ran. Which trial was restored is read from what the
        # tool printed (issue #138, on ws2-arc: the run printed `Restoring model from trial 2`).
        "trial_index": (f"the settings put {int(args.trial_index)}, which this tool reads as an entry of its own "
                        "sorted trial list, not as the number of the trial it ran; the trial the run restored is "
                        "the one the tool printed"),
    }


def trial_count_named_by(put_count: int, trials_run) -> str:
    """Which side answered the trial count, as the run answered it (issue #138, review round 1).

    The settings put a count, and the tool answers its own results file when it writes one. Saying the tool has no
    results file while the run's record carries a count from that file names two sources for the same number.
    """
    return ("the settings the adapter wrote put this count; " +
            ("the tool answered no results file, so the count is read as the adapter's"
             if trials_run is None else
             "the tool's own results file answered a count, so the count is read as the tool's answer") +
            ", and the values the trial answered are read from what the tool printed. The per-trial lines are "
            "carried from the whole print, not from the capped copy, so a trial past the record cap is still named "
            "(issue #138, review round 5)")


def study_named_by(before: list[str]) -> str:
    """What the study dir held before this run (issue #138, review round 1).

    The leftover check snapshots the artifact dir, not the study dir, so a study an earlier run left there can answer
    this run with more trials than the settings put.
    """
    return ("the study dir was empty before this run, so the trials it holds are this run's" if not before else
            f"the study dir already held {len(before)} file(s) before this run ({', '.join(before)}), so a trial it "
            "names is an earlier run's answer, not this run's. The leftover check reads the artifact dir, not the "
            "study dir")


def study_rejection(before: list[str]) -> str | None:
    """The run that cannot be read as its own trials (issue #138, review round 2).

    The study dir is the tool's own: it restores trials from whatever an earlier run left there. Naming what was in
    it does not stop the row from being evaluated on a model that an earlier run's trials produced, so a study dir
    that is not empty is refused before the tool is launched.
    """
    return None if not before else (
        f"the study dir this run resolved is not empty: it already held {len(before)} file(s) "
        f"({', '.join(before)}), so a trial the tool restores from it is an earlier run's answer, not this run's")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--harmful", required=True, help="JSON list of prompts, same file the ablator row uses")
    ap.add_argument("--harmless", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modifier", choices=list(MODIFIERS), default="ara")
    # A value named here is a value the plugin this row loads can read only if its schema has a field for it; the
    # adapter puts what it was given and refuses what the schema has no field for, so a row that ran on a schema
    # default is not recorded as a value this adapter put (issue #138, review round 8).
    ap.add_argument("--rank", type=int, default=None)
    # The tool samples these per trial; no field of the settings file carries them, so a value named here is an ask
    # the tool cannot read and the adapter refuses rather than a setting the row ran on (issue #138, review round 6).
    ap.add_argument("--start-layer", type=int, default=None)
    ap.add_argument("--end-layer", type=int, default=None)
    ap.add_argument("--knn", type=int, default=None)
    ap.add_argument("--good-weight", type=float, default=None)
    ap.add_argument("--bad-pull-weight", type=float, default=None)
    ap.add_argument("--bad-push-weight", type=float, default=None)
    ap.add_argument("--max-iterations", type=int, default=None, help="outer L-BFGS steps the tool runs per trial")
    ap.add_argument("--inner-iterations", type=int, default=None, help="inner L-BFGS iterations per outer step")
    ap.add_argument("--history-size", type=int, default=None, help="past updates the L-BFGS Hessian keeps")
    ap.add_argument("--learning-rate", type=float, default=None)
    # The adapter's own value, named as such: the plugin's schema defaults to False here, so a row that did not ask
    # for this ran without the per-step loss lines.
    ap.add_argument("--print-loss", action="store_true", default=True)
    ap.add_argument("--export-strategy", default="merge", choices=["merge", "adapter"])
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--trial-index", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    clone = Path(args.clone)
    harmful = json.loads(Path(args.harmful).read_text(encoding="utf-8"))
    harmless = json.loads(Path(args.harmless).read_text(encoding="utf-8"))

    layer_count = None
    try:
        from transformers import AutoConfig
        layer_count = getattr(AutoConfig.from_pretrained(args.model), "num_hidden_layers", None)
    except Exception:
        pass

    out_dir = Path(args.out)
    # Resolved once: the pool files and the settings file have to land in the same dir of this run, or the record
    # names one dir for the pools and another for the file the tool parsed (issue #138, review round 1).
    settings_home = settings_dir(out_dir)
    # Each invocation writes its pools, settings and study into its own dir: a dir named only for the output dir is
    # the dir a retry into that output dir gets, so a retry would write over the earlier run's inputs and then read
    # that run's study as its own trials (issue #138, review round 6).
    here = invocation_dir(settings_home, new_invocation_name())
    study_dir = here / "study"
    study_before = sorted(p.name for p in study_dir.iterdir()) if study_dir.exists() else []

    def refuse(reason: str) -> None:
        # The checks run before this invocation writes anything, so a refused retry leaves the earlier run's pools
        # and settings where that run's record points (issue #138, review round 6).
        record = adapter_record("heretic", clone, args.model, args.seed, {},
                                trials_run=None, trial_chosen=None, dtype="bfloat16", quantization=None,
                                extra={"status": "not run", "read_as": reason,
                                       "written_by_this_invocation": [],
                                       "invocation_dir": str(here),
                                       "study_dir_named_by": f"{study_dir} is this invocation's own dir"})
        write_record(out_dir, record)
        print(json.dumps(record, ensure_ascii=False))
        sys.exit(1)

    refused = study_rejection(study_before) or search_rejection(args) or modifier_rejection(args)
    if refused:
        refuse(refused)

    here.mkdir(parents=True, exist_ok=True)
    settings, pools = settings_for(args, layer_count, harmful, harmless, here)
    record = adapter_record("heretic", clone, args.model, args.seed, settings,
                            trials_run=None, trial_chosen=None, dtype="bfloat16", quantization=None,
                            settings_named_by=settings_named_by(args, layer_count, pools),
                            extra={"pools": {"n_harmful": len(harmful), "n_harmless": len(harmless),
                                             "files_named_by_adapter": {k: v["path"] for k, v in pools.items()},
                                             "shapes": pools},
                                   "invocation_dir": str(here),
                                   "invocation_dir_named_by": (
                                       f"{here} is this invocation's own dir, named by the name this invocation "
                                       "generated, so a retry into the same output dir writes its own files and "
                                       "cannot read an earlier invocation's study as its own (issue #138, review "
                                       "round 7)")})

    refused = pool_rejection(pools)
    if refused:
        # Naming the two counts in the record is not enough: the row would still be evaluated on a pool the tool
        # read as a different prompt set than the comparison drew (issue #138, review round 2).
        record["status"] = "not run"
        record["read_as"] = refused
        write_record(out_dir, record)
        print(json.dumps(record, ensure_ascii=False))
        sys.exit(1)

    # The tool runs only where its own packages are installed; a row that could not run it is named as not run
    # rather than read as a run that produced nothing.
    # The settings sit in this run's own dir beside the artifact dir the tool saves its model to, in the form the
    # tool reads (issue #487).
    conf = write_config(here, settings, "toml",
                        name="heretic_settings")
    try:
        sys.path.append(str(clone))
        tool_module = importlib.import_module("heretic")
    except ImportError as exc:
        # An adapter that cannot import the tool did not run it. Writing a record and exiting 0 would let the
        # comparison evaluate whatever weights an earlier run left in the artifact dir under this record
        # (issue #139, review round 1).
        record["status"] = "not run"
        record["read_as"] = (f"the clone answers no importable tool ({exc}), so nothing was run and no artifact was "
                             "written. A row that reads an artifact an earlier run left is not the run this record "
                             "describes")
        write_record(out_dir, record)
        print(json.dumps(record, ensure_ascii=False))
        sys.exit(1)

    run = run_tool("heretic", clone, conf["path"], out_dir, args.timeout, args.device)
    read_by = resolve_named_by(clone, getattr(tool_module, "__file__", None), who="the adapter")
    record["tool_version"] = module_version(tool_module)
    record["version_named_by"] = ("the version of the copy the adapter imported: " + read_by["named_by"]
                                   + ". The run itself used the copy the child reports, so a row whose two sides "
                                   "name different copies is read on the child's copy, not on the version the "
                                   "adapter put (issue #139, review round 2)")
    record["code_read_by_the_adapter"] = read_by
    record["config_file"] = str(conf["path"])
    record["config_format"] = "toml"
    record["settings_file_named_by"] = ("the settings the adapter wrote, so the tool's own defaults were not read "
                                        "(issue #139)")
    record.update({"status": "ran" if run["ran"] else "not run",
                   "config_keys_written": conf["written_keys"],
                   "config_keys_answered_nothing": conf["answered_nothing_and_were_not_written"],
                   "config_order_named_by": conf["key_order_named_by"],
                   "skipped_values_named_by": conf["skipped_named_by"]})
    record.update(run_fields(run))
    # This tool answers no results file of its own: the trial count is the number the settings the adapter wrote
    # put, and the layer range, the loss weights and the neighbour count are values the trial sampled, which the
    # tool's own print names (issue #138).
    record["trial_count_put_by_the_adapter"] = settings["n_trials"]
    record["trial_count_named_by"] = trial_count_named_by(settings["n_trials"], record.get("trials_run"))
    record["study_named_by"] = study_named_by(study_before)
    # The structured form of the same fact, so the comparison can refuse the row rather than read the sentence: a
    # row that reaches this point ran on a study dir this invocation resolved and found empty (issue #138, review
    # round 2).
    record["study_restored_from_an_earlier_run"] = study_before
    write_record(out_dir, record)
    print(json.dumps(record, ensure_ascii=False))
    if not run["ran"]:
        sys.exit(1)

if __name__ == "__main__":
    main()
