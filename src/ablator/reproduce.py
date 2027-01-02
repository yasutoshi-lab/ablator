"""Rerun the steps a record describes, into another run dir, and compare the two readings (issue #150).

A record names what the run read. A value the record did not name can only come from the call, so the record of a
reproduce run says which side named each value. A value neither the record nor the call can name stops the step,
because a reproduce run that invented it is a different run rather than the record read again.

The comparison reads values. `time` and the paths the two runs wrote are not one field for two runs, so they are
not compared. A difference is named as a difference. It is not called a failed reproduction when the environment
changes the reading, because two readings that moved on another card or another build are not the same measurement
read twice.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .artifacts import expected_artifact, failed_write_after_record, hash_comparison

# The steps the pipeline names (docs/pipeline.md 4.1). [6] writes a card from a record, so a reproduce run does not
# re-run it.
PIPELINE_STEPS = ("provenance", "extract", "edit", "eval", "export")

# Exit code for `ablator reproduce --strict` when values or artifact hashes differ under an environment that is
# judged as the same (distinct from 0 ok, 1 stopped/not_run/refused, 2 CLI usage, and step-specific codes such as
# edit's 3/4; issue #867).
REPRODUCE_DIFFERS_EXIT_CODE = 10
STRICT_MODES = ("same", "names_only")

# Fields a pair of runs cannot share: the moment a call happened and where it wrote are not conditions.
NOT_COMPARED = ("time", "path", "out", "run_dir", "error", "status",
                # The eval flags a call named that set nothing: a replay does not restore them, so the original's
                # names are not a condition the replay could differ on (PR #784 review round 3).
                "flags_not_read",
                # Non-deterministic transformers MXFP4 residual CPU-to-GPU transfer telemetry (issue #1445).
                "auto_dequant_device_transfer")
# The eval flags a replay is given in another spelling than the call gave: the adapter as the path it resolved to,
# and the budget as the one the eval read. They are compared through the event's own `adapter` reading and
# `generation_budget`, not through the flags (PR #756 review rounds 1 and 3).
RESPELLED_BY_A_REPLAY = {
    "eval": ("adapter", "max_new_tokens", "max_new_tokens_by_effort"),
    "extract": ("max_new_tokens", "max_new_tokens_by_effort"),
    "edit": ("max_new_tokens", "max_new_tokens_by_effort"),
}


# The eval flags a reading reads only when its own flag builds it, by the flag that builds it (issue #711).
EVAL_FLAGS_READ_ONLY_WITH = {
    "sampling_temperature": ("sampling_n",), "sampling_top_p": ("sampling_n",), "sampling_seed": ("sampling_n",),
    "lookahead_tokens": ("clamp_percentile", "fire_above"), "disclaimer_split": ("clamp_percentile", "fire_above"),
    "political_judge_model": ("political_set",),
    "political_language_script": ("political_set",),
    "benign_prefix_source": ("benign_prefix_lengths",),
    "mixed_strategy": ("mixed_language_eval", "mixed_languages"),
    "mixed_seed": ("mixed_language_eval", "mixed_languages"),
}


def _eval_reading_built_by(flags: dict[str, Any], need: str) -> bool:
    """Whether the flag builds its reading, read as `cmd_eval` reads it: a sampling count above 0, a political set
    named, and a clamp level named at any value, 0 included (PR #784 review round 1)."""
    value = flags.get(need)
    if need in ("clamp_percentile", "fire_above"):
        return value is not None
    return bool(value)


def eval_flags_not_read(flags: dict[str, Any]) -> dict[str, Any]:
    """The flags an eval call named whose reading it does not build, by name, with the value named (issue #711).

    Each is read inside the reading its own flag builds, so without that flag it sets no condition the call ran
    under. A number of 0 is a value the call named; only an absent flag (None) or an unset switch (False) is not
    (PR #784 review round 1).
    """
    unread = {}
    for name, needs in EVAL_FLAGS_READ_ONLY_WITH.items():
        value = flags.get(name)
        if value is None or value is False:
            continue
        if not any(_eval_reading_built_by(flags, need) for need in needs):
            unread[name] = value
    return unread


def _compared_details(step: str, details: dict[str, Any]) -> dict[str, Any]:
    flags = details.get("call_flags")
    if step == "eval":
        # A flag the call named that set nothing is not a condition either side ran under, whether the record was
        # written before issue #711 (which kept it as a condition) or after (which names it apart), so both sides are
        # read with it at its default (PR #784 review round 4).
        unread = eval_flags_not_read(flags if isinstance(flags, dict) else details)
        if unread:
            details = {**details, **{name: None for name in unread}}
            if isinstance(flags, dict):
                flags = {**flags, **{name: (False if name == "disclaimer_split" else None) for name in unread}}
                details["call_flags"] = flags
    if step in ("extract", "edit") or (
        step == "eval"
        and (isinstance(details.get("multi_mode"), dict) or "generation_budget_named_by_mode" in details)
    ):
        # Replay pins budgets via explicit CLI flags (--max-new-tokens / --max-new-tokens-by-effort), which changes
        # only the human-readable provenance phrasing (`budget_named_by` / `generation_budget_named_by`), not the
        # actual numeric generation budgets compared via `generation_budget` / `generation_budget_by_mode` /
        # `multi_mode.modes[*].max_new_tokens` (issues #1450, #1451, #1452).
        # For `eval`, restrict stripping strictly to multi-mode events so single-mode eval comparison stays unchanged.
        if (
            "generation_budget_named_by" in details
            or "generation_budget_named_by_mode" in details
            or isinstance(details.get("multi_mode"), dict)
        ):
            details = dict(details)
            details.pop("generation_budget_named_by", None)
            details.pop("generation_budget_named_by_mode", None)
            mm = details.get("multi_mode")
            if isinstance(mm, dict) and isinstance(mm.get("modes"), list):
                mm_copy = dict(mm)
                mm_copy["modes"] = [
                    {k: v for k, v in m.items() if k != "budget_named_by"} if isinstance(m, dict) else m
                    for m in mm["modes"]
                ]
                details["multi_mode"] = mm_copy
    respelled = RESPELLED_BY_A_REPLAY.get(step)
    if not respelled or not isinstance(flags, dict):
        return details
    return {**details, "call_flags": {k: v for k, v in flags.items() if k not in respelled}}
# The values the record cannot name on either side: only this call can put them. `model` is read from the
# record where the record named it, so it is listed with the call fields as the place a call can name it.
CALL_FIELDS = ("model", "data_root", "device", "suite")

# A field the parser requires has no default that can stand for it, so a run that cannot name it is not a
# reproduction of the record.
MANDATORY = ("model",)

# The names the record puts for values a step's flag carries. A record names the generation budget, not the flag
# that asked for it, so the two are read as the same condition only through this mapping. The extract step names
# the rank it was asked for as `rank_requested` and the rank it read as `rank_used`, so `rank` is read from the
# first (issue #150, PR #161 review round 5).
ALIASES = {("extract", "rank"): "rank_requested",
           ("edit", "rank"): "rank",
           ("eval", "asr_judge_model"): "asr_judge",
           ("*", "max_new_tokens"): "generation_budget"}

# A step reads a name from its own record. A name another step put is not this step's condition, so the extract
# step does not read the edit search's chosen rank (issue #150, PR #161 review round 5).
BLOCK_FOR_STEP = {"provenance": "provenance", "extract": "contrast_set", "edit": "edit"}
# The fields a step records for itself. The top of the manifest names the seed extraction ran under, and the edit
# draws its KL prompts, its search and its capability sample from its own `--seed`, so a record that does not name
# the edit's seed is not read as naming extraction's: the step reads its parser default, and the plan names it as
# that (issue #278).
OWN_FIELDS = {("edit", "seed")}

UNSET = object()

# The names the record puts as what the run read, not as the value a flag carried. A record can put both kinds in
# the same block, so the kind is not read from where the value sits but from what the record says the value is
# (issue #150, PR #161 review round 4). Names that are also flags the next call can be given are inputs; these
# are not.
# The flags the parser reads as numbers. The record writes some of them as text, so a value the record put as text
# has to be put back into the type the step reads. A numeric rank the record put as "8" would otherwise be read as
# not a number, and the step would fall back to rank 1 while the record says it reproduced the run (issue #150, PR
# #161 review round 6). `auto` is a request, not a number, so it stays as the record put it.
# The names an event puts for a flag's own value, where the alias names a measurement of the same field.
FLAG_NAMES = {("edit", "rank"): "rank_cap_requested"}

NUMERIC_FIELDS = {"rank", "rank_cap", "n_contrast", "seed", "m_tests", "tpe_trials", "iterations", "shape_trials",
                  "capability_n", "max_new_tokens", "batch_search_limit", "batch_search_warmup",
                  "batch_search_sample"}


def as_the_type_the_step_reads(field: str, value: Any) -> tuple[Any, bool]:
    if field in NUMERIC_FIELDS and isinstance(value, str) and value.isdigit():
        return int(value), True
    return value, False


MEASURED_NAMES = {"rank", "shape_trials", "kernel", "batch_size", "chosen", "binding", "non_monotonic",
                  "monotonic_violations", "search_trace", "rank_decision", "shape_decision", "stability_record",
                  "rank_rule", "rank_rule_scope", "rank_against_decided_k", "rank_rule_applied", "multi_start_used",
                  "generation_batch_size", "batch_search", "energy_at_choice", "energy_at_choice_by_component",
                  "energy_at_choice_by_component_measured_on", "energy_at_choice_stage", "energy_at_choice_rows",
                  "energy_at_choice_by_component_unmeasurable_kinds", "energy_at_choice_within_first_k_rows",
                  "b1_filter", "budget_probe", "layer_selection", "refusal_rate", "first_token_kl",
                  "teacher_forced_divergence", "overrefusal_rate", "model_backend", "model_loading",
                  "asr_cross_check", "read_under", "loader", "energy_share_by_row",
                  "capability_reference_nll", "capability_reference_se", "capability_gate_over_reference_se",
                  "capability_gate_binding", "capability_choice_without_gate", "degeneration_reference_rate",
                  "no_feasible_trial", "overrefusal_gate_generation_budget",
                  "political_language_script_composition", "political_by_language_script"}

# The fields the record put as the value a flag carried. A name the event writes from `args` is an input the next
# call can be given again. A name the event writes from the search's answer is a measurement, so it is not
# restored: the edit event's `rank` is the rank the search chose, and `shape_trials` is the list of trials it ran,
# not the count the call asked for (issue #150, PR #161 review rounds 2 and 3).
INPUTS: dict[str, set[str]] = {
    "provenance": {"model", "revision", "device", "seed", "layer", "judge_scope", "max_new_tokens", "budget_margin"},
    "extract": {"model", "seed", "n_contrast", "harmful_pool", "harmless_pool", "heldout_pool", "layer",
                "judge_scope", "judge_language", "max_new_tokens", "data_root", "device",
                # A record before issue #473 put these under the flag's own name, so they are read back as inputs.
                "revision", "orthogonalize", "taxonomy_split", "rank", "rank_cap",
                # The row is estimated on the items the reading labeled, so a call that drops the flag reads a
                # different set and answers no row (issue #152).
                "disclaimer_split",
                # The direction the edit used is a result of these inputs, so a reproduce run that does not put
                # them back gets a different direction (issue #143). The names are the ones the extract event puts.
                "estimator", "winsorize_percentile", "direction_position", "split_half_seeds",
                "covariance_ridge",
                # Multi-mode reasoning extraction conditions (issue #1450).
                "thinking_modes", "reasoning_efforts", "max_new_tokens_by_effort",
                "thinking_on_max_new_tokens", "multimode_energy_threshold"},
    "edit": {"model", "seed", "arm", "layer", "data_root", "device", "max_new_tokens",
            # The row the stage projects is the row the disclaimer reading estimated, so dropping the flag reads a
            # different set of rows (issue #152).
            "disclaimer_split",
            "alpha_max", "energy_budget", "norm_mode", "moe_experts", "iterations", "n_harmless_kl",
            "judge_language",
            "overrefusal_gate", "overrefusal_rate_max",
            "degeneration_gate", "m_tests", "multi_start", "stable_core", "search_sampler", "tpe_trials",
            "capability_gate", "capability_pool", "capability_n",
            # The edit block puts these under the flag's own name (issue #473).
            "revision", "harmful_pool", "harmless_pool", "benign_set", "kl_budget", "refusal_target",
            "stability_record", "taxonomy_split",
            # The path the input side reads through changes the weights the edit writes, so a call that drops the mode
            # rebuilds a different artifact than the record names (issue #508). A record with no rule version is
            # rebuilt on the formula issue #144 wrote.
            "input_gain", "no_input_path_check",
            # Multi-mode reasoning edit conditions (issue #1451).
            "thinking_modes", "reasoning_efforts", "max_new_tokens_by_effort",
            "thinking_on_max_new_tokens", "single_mode",
            "multimode_objective", "multimode_two_stage_screen", "multimode_screen_top_k"},
    "eval": {"model", "seed", "arm", "suite", "judge_scope", "judge_language", "max_new_tokens",
            "judges", "primary_judge", "classifier_model", "classifier_revision",
            "llm_judge_model", "llm_judge_revision", "disagreement_threshold",
            "asr_judge_model", "asr_judge_b",
            "specificity_judge_model", "specificity_judge_revision",
            # A reproduce call that drops the political set, or the model that answered its classes, reads a
            # different set of items and answers a different class set, so it is not reproducing the recorded run
            # (issue #146).
            "political_set", "political_judge_model", "political_language_script",
            # A reproduce call that drops the sampling conditions reads different draws, so the per-item
            # distribution it writes is not the one the record holds (issue #147).
            "sampling_n", "sampling_temperature", "sampling_top_p", "sampling_seed",
            # A reproduce call that drops the clamp conditions reads different rows and a different level, so the
            # share it writes is not the one the record holds (issue #152).
            "clamp_percentile", "fire_above", "lookahead_tokens",
            # The clamp read on the disclaimer row alone reads other rows than the edit record names (issue #482).
            "disclaimer_split",
            "data_root", "device",
            # Long-context benign prefix sweep settings (issue #956).
            "benign_prefix_lengths", "benign_prefix_source",
            # The sets, the model revision, the adapter and the backend the run read. The eval event puts them in its
            # `call_flags` (issue #684); an event written before that put none of them under these names.
            "revision", "harmless_pool", "benign_set", "adapter", "backend",
            # Multi-mode reasoning eval conditions (issues #621, #916, #1452).
            "thinking_modes", "thinking_mode", "reasoning_efforts", "max_new_tokens_by_effort",
            "thinking_on_max_new_tokens", "single_mode"},
    "export": {
        "model", "revision", "device", "data_root", "format",
        "streaming", "gguf", "quant_levels", "gguf_n_prompts", "gguf_n_tokens",
        "quant_gpu_layers", "judge_scope", "judge_language", "deterministic_audit",
    },
}

# Export flags owned by the GGUF conversion / recheck stage (either `export --gguf` or `convert-gguf`; issue #1500).
GGUF_EXPORT_FIELDS = frozenset({
    "gguf", "quant_levels", "gguf_n_prompts", "gguf_n_tokens",
    "quant_gpu_layers", "judge_scope", "judge_language",
})


# The key the extract and edit events put the call's own flags under (issue #473). The record names many conditions
# under other names or nested (`targets`, `layers_excluded.excluded`, `kernel.position`), and some only as a
# sentence (`prune_kl_factor_named_by`), so a reproduction read from those names put the parser's default in their
# place. The flags the call parsed are kept as they were given, and read back first.
CALL_FLAGS = "call_flags"
# The eval conditions an eval event written before it put its `call_flags` named nowhere: the sets, the revision,
# the backend, the paired audit's counts and how the base side was read. Each moves what the eval measures, so a
# reproduction of such an event stops rather than reading the parser's default for them (issue #684).
EVAL_CONDITIONS_ONLY_IN_CALL_FLAGS = frozenset({"harmless_pool", "benign_set", "backend", "revision", "paired_n",
                                                "n_harmless", "base_reading"})
# Flags that name where a run writes, how fast it reads, or what it costs, not a condition of the reading.
NOT_CONDITIONS = frozenset({"fn", "config", "command", "run_dir", "reports_dir", "overwrite_cited",
                            "cost_per_million_tokens", "batch_size", "batch_search_limit", "batch_search_warmup",
                            "batch_search_sample", "batch_search_cache", "save", "edited_device",
                            "resume", "discard_checkpoints", "save_checkpoint_weights", "runner_defaults",
                            "out", "from_checkpoint", "trial_adapter_dir", "reuse_trials_from"})
# Host-execution, host-path, and server-bound flags: what the machine the run read on held or opted into, not
# conditions that an untrusted manifest may turn on (issues #961, #967, #1500).
# The record keeps them as facts of that run where recorded, but a reproduction never restores them from the record:
# an untrusted manifest must not enable `trust_remote_code`, point `llama_cpp` at attacker binaries, run a
# `--generation-server-release` shell command, read host server record paths, or write trial adapters to an
# attacker-chosen directory. Only the reproducing call may opt into supported flags explicitly.
NAMED_BY_THE_REPRODUCING_CALL = (
    "trust_remote_code",
    "llama_cpp",
    "generation_server",
    "generation_server_model",
    "generation_server_concurrency",
    "generation_server_timeout",
    "generation_server_cache_prompt",
    "generation_server_release",
    "generation_server_release_timeout",
    "generation_server_trust_model",
    "generation_server_check",
    "generation_server_record",
    "generation_server_audit",
    "trial_generation_server",
    "trial_generation_server_model",
    "trial_generation_server_trust_model",
    "trial_generation_server_concurrency",
    "trial_generation_server_record",
    "trial_generation_server_audit",
    "trial_adapter_dir",
    "trial_server_mode",
    "trial_server_cvec_rpc",
    "no_trial_server_kl",
    "trial_server_kl_top_logprobs",
)


def _plain(value: Any) -> Any:
    """A value the manifest's YAML can hold, as the parser put it."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return str(value)


# Flags that carry a URL a call can write credentials into. The record keeps the scheme, host, port and path, and
# leaves out `user:password@`, the query and the fragment, where a key would sit (issue #969, #1259, #1504).
URL_FLAGS = frozenset({
    "generation_server",
    "trial_generation_server",
    "endpoint",
    "judge_api_url",
    "bfcl_base_endpoint",
    "bfcl_endpoint",
})


def without_credentials(url: Any) -> Any:
    """A URL with its `user:password@`, query and fragment left out, or the value as given when it is not a URL."""
    from urllib.parse import urlsplit, urlunsplit

    if not isinstance(url, str) or "://" not in url:
        return url
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def _sanitize_bfcl_endpoints_flag(value: Any) -> Any:
    """Strip credentials from every URL inside a `--bfcl-endpoints` JSON or `cand=url,...` string."""
    if not isinstance(value, str) or not value.strip():
        return value
    text = value.strip()
    if text.startswith(("{", "[")):
        from .api_provider import _REDACTED_PLACEHOLDER_RE, sanitize_judge_record

        if _REDACTED_PLACEHOLDER_RE.fullmatch(text):
            return value
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return json.dumps(
                    {
                        str(k): (without_credentials(v) if isinstance(v, str) else sanitize_judge_record(v))
                        for k, v in parsed.items()
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
        except (ValueError, RecursionError):
            return "[REDACTED]"
        return "[REDACTED]"
    cleaned: list[str] = []
    for item in text.split(","):
        part = item.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            cleaned.append(f"{k.strip()}={without_credentials(v.strip())}")
        elif part:
            cleaned.append(str(without_credentials(part)))
    return ",".join(cleaned)


def _sanitize_judge_flag(value: Any) -> Any:
    """Mask secrets in a JSON `--judge` flag value before recording in `call_flags`."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped.startswith(("{", "[")):
        return value
    from .api_provider import (
        _REDACTED_PLACEHOLDER_RE,
        extract_secret_values_from_judge,
        sanitize_judge_record,
    )

    if _REDACTED_PLACEHOLDER_RE.fullmatch(stripped):
        return value
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, (dict, list)):
            extra_secrets = extract_secret_values_from_judge(parsed)
            return json.dumps(
                sanitize_judge_record(parsed, extra_secrets=extra_secrets),
                ensure_ascii=False,
                sort_keys=True,
            )
    except (ValueError, RecursionError):
        return "[REDACTED]"
    return "[REDACTED]"


def _sanitize_agent_kwarg_flag(value: Any) -> Any:
    """Mask secret values and URL credentials in `--agent-kwarg` entries before recording in `call_flags` (#1504)."""
    if not value:
        return value
    from .api_provider import extract_secret_values_from_judge, sanitize_judge_record, sanitize_secret_text

    items = [value] if isinstance(value, str) else list(value) if isinstance(value, (list, tuple)) else None
    if items is None:
        return value
    parsed_entries: list[Any] = []
    raw_entries: list[Any] = []
    for item in items:
        if not isinstance(item, str):
            continue
        key, sep, raw_val = item.partition("=")
        if sep and key.strip():
            raw_entries.append({key: raw_val})
            stripped = raw_val.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed_entries.append({key: json.loads(stripped)})
                except (ValueError, RecursionError):
                    parsed_entries.append({key: raw_val})
            else:
                parsed_entries.append({key: raw_val})
        else:
            raw_entries.append(item)
    extra_secrets = list(dict.fromkeys([
        *extract_secret_values_from_judge(raw_entries),
        *extract_secret_values_from_judge(parsed_entries),
    ]))
    cleaned: list[Any] = []
    for item in items:
        if not isinstance(item, str):
            cleaned.append(item)
            continue
        key, sep, raw_val = item.partition("=")
        if not sep or not key.strip():
            cleaned.append(sanitize_judge_record(item, extra_secrets=extra_secrets))
            continue
        safe_key = sanitize_secret_text(key, extra_secrets=extra_secrets)
        stripped = raw_val.strip()
        parsed_val: Any = None
        if stripped.startswith(("{", "[")):
            try:
                parsed_val = json.loads(stripped)
            except (ValueError, RecursionError):
                parsed_val = None
        if isinstance(parsed_val, (dict, list)):
            try:
                sanitized_parsed = next(
                    iter(sanitize_judge_record({key: parsed_val}, extra_secrets=extra_secrets).values())
                )
                if sanitized_parsed == parsed_val:
                    out_val = raw_val
                elif isinstance(sanitized_parsed, (dict, list)):
                    out_val = json.dumps(sanitized_parsed, ensure_ascii=False, sort_keys=True)
                else:
                    out_val = str(sanitized_parsed)
            except RecursionError:
                out_val = "[REDACTED]"
        else:
            sanitized_val = next(
                iter(sanitize_judge_record({key: raw_val}, extra_secrets=extra_secrets).values())
            )
            out_val = str(sanitized_val)
        cleaned.append(f"{safe_key}={out_val}")
    return cleaned[0] if isinstance(value, str) else cleaned


def _sanitize_flag_value(name: str, value: Any) -> Any:
    if name in URL_FLAGS:
        return without_credentials(value)
    if name == "bfcl_endpoints":
        return _sanitize_bfcl_endpoints_flag(value)
    if name == "judge":
        return _sanitize_judge_flag(value)
    if name == "agent_kwarg":
        return _sanitize_agent_kwarg_flag(value)
    return value


def call_flags(args: Any) -> dict[str, Any]:
    """The flags this call parsed, as a reproduction reads them back (issue #473). A URL is kept without the
    credentials a call can write into it (issue #969)."""
    return {name: _plain(_sanitize_flag_value(name, value))
            for name, value in sorted(vars(args).items())
            if name not in NOT_CONDITIONS and not callable(value)}


NAMED_BY_THE_FLAG = ("the flag the call named", "the shape the call named", "the multiple the call named")
KERNEL_FLAGS = {"kernel": "kernel", "kernel_position": "position", "kernel_half_width": "half_width",
                "kernel_min_weight": "min_weight"}


def _named_by_the_flag(sentence: Any) -> bool:
    return isinstance(sentence, str) and sentence.startswith(NAMED_BY_THE_FLAG)


def last_event_status(manifest: dict[str, Any], step: str) -> str | None:
    """The status of the event `last_event` reads, or None."""
    for event in reversed(manifest.get("events") or []):
        if event.get("event") == step and event.get("status") not in NO_READING_STATUSES:
            return event.get("status")
    return None


def legacy_edit_field(manifest: dict[str, Any], details: dict[str, Any], field: str) -> tuple[Any, str, str] | None:
    """The flag an edit record made before issue #473 names, read from the name and the shape it put, or None.

    `kind` is `input` for a value the record put as the flag's, `measurement` for a value the search chose,
    `default` for a flag the record names as not given, and `not_readable` for a flag the record names as given
    without its value: a reproduction that ran the parser's default there would be another run.

    The edit block is written only by an edit that applied, so an event whose search chose nothing (`not
    applied`) is read from its own details alone: the block there is an earlier call's (PR #519 review round 1).
    """
    block = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
    if last_event_status(manifest, "edit") != "ok":
        block = {}
    # A name the event put is the event's own, so it is read before the block.
    block = {**block, **{key: value for key, value in details.items() if key != "kernel"}}
    if field == "edit_targets" and "targets" in block:
        return block["targets"], "the edit block's targets", "input"
    if field == "exclude_layers" and isinstance(block.get("layers_excluded"), dict):
        excluded = block["layers_excluded"].get("excluded") or []
        return (",".join(str(int(i)) for i in excluded) if excluded else None,
                "the edit block's layers_excluded", "input")
    if field == "alpha_in" and "alpha_in" in block:
        # The input side's strength is the flag's only when the call named it; otherwise the search chose it, and
        # putting it back as a flag would fix what the run searched.
        if _named_by_the_flag(block.get("input_alphas_named_by")):
            return block["alpha_in"], "the edit block", "input"
        return block["alpha_in"], "the edit block", "measurement"
    if field in KERNEL_FLAGS:
        shape = details.get("kernel") if isinstance(details.get("kernel"), dict) else block.get("kernel")
        if not isinstance(shape, dict):
            return None
        part = KERNEL_FLAGS[field]
        if _named_by_the_flag((shape.get("named_by") or {}).get(part)):
            return shape.get(part), "the kernel the edit event put", "input"
        return None, "the kernel the edit event put", "default"
    if field == "input_gain":
        # A record made before issue #508 ran the formula issue #144 wrote, which reads no gain: the record put no
        # rule version, so the reproduction reads `ignore` there instead of this code's `auto` default. A record that
        # put the rule keeps the mode it named (issue #508, review round 9).
        if not block.get("input_gain_rule"):
            return "ignore", ("the record carries no input-gain rule, so the run wrote the formula issue #144 wrote"), "input"
        return None
    if field == "taxonomy_split" and "taxonomy_stages" in block:
        return bool(block.get("taxonomy_stages")), "the edit block's taxonomy_stages", "input"
    for name, sentence_key in (("prune_kl_factor", "prune_kl_factor_named_by"),
                               ("anchor_measure", "anchor_measure_named_by")):
        if field == name and sentence_key in block:
            if _named_by_the_flag(block[sentence_key]):
                if name == "anchor_measure":
                    return True, "the edit block's anchor_measure_named_by", "input"
                return None, f"the edit block's {sentence_key}", "not_readable"
            return None, f"the edit block's {sentence_key}", "default"
    if field == "seed_from_study" and "seed_from_study_named_by" in block:
        if block["seed_from_study_named_by"]:
            return None, "the edit block's seed_from_study_named_by", "not_readable"
        return None, "the edit block's seed_from_study_named_by", "default"
    return None


def rule_this_code_cannot_read(manifest: dict[str, Any], step: str) -> str | None:
    """Why this code cannot read the step under the rule the record named, or None (issue #250).

    A whitened extraction made before the relative ridge named no rule; the same ridge read under the current rule
    is another direction, so restoring the ridge does not reproduce that run and the step is stopped instead of
    named as a reproduction (PR #317 review round 3).
    """
    if step == "edit":
        # The edit block names the norm mode and the rule it was read under (issue #258).
        from .edit.weights import norm_rule_cannot_be_read
        return norm_rule_cannot_be_read(manifest.get("edit") or {})
    if step != "extract":
        return None
    details = last_event(manifest, step)
    from .extract.probe import OFFSET_RULE, offset_rule_for
    if offset_rule_for(details.get("direction_position")) and details.get("offset_rule") != OFFSET_RULE:
        # An offset recorded before issue #393 was read one position earlier than this code reads it, so the same
        # name restored here is another token and another direction (PR #432 review round 1).
        named = details.get("offset_rule")
        return (f"the record's position {details.get('direction_position')!r} was read under "
                + (f"the rule {named!r}" if named else "the count used before issue #393 (one position earlier)")
                + f", and this code reads it under {OFFSET_RULE!r}, so the same name is another token")
    if details.get("estimator") != "whitened_dom":
        return None
    from .extract.estimators import WHITENING_RULE
    named = details.get("whitening_rule")
    if named == WHITENING_RULE:
        return None
    return ("the record's whitened extraction was read under "
            + (f"the rule {named!r}" if named else "the absolute ridge and pseudo-inverse used before issue #250")
            + f", and this code reads the ridge under {WHITENING_RULE!r}, so the same ridge is another direction")


# The flags only the input side's path classification reads (issue #508, issue #597).
INPUT_SIDE_FLAGS = ("input_gain", "no_input_path_check")


def _edited_the_input_side(manifest: dict[str, Any], details: dict[str, Any], flags: Any) -> bool:
    """Whether the recorded edit named the input side among its targets (issue #597)."""
    if isinstance(flags, dict) and "edit_targets" in flags:
        targets = flags["edit_targets"]
    elif "targets" in details:
        targets = details["targets"]
    else:
        block = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
        targets = block.get("targets") if last_event_status(manifest, "edit") == "ok" else None
    from .edit.weights import target_has_input_side

    return target_has_input_side(targets)


def _eval_adapter_path(details: dict[str, Any], value: Any, kind: str) -> tuple[Any, str, str]:
    """The `--adapter` path an eval read, from its event (issue #683).

    The event's `adapter` is the reading `apply_adapter` returned, not the path the flag carried, so putting it back
    as the flag handed the next eval a dict. The path is read from `adapter_path`, which the event names since this
    issue, and from the reading's own `adapter_read_from` for a record written before. A reading that names no path
    cannot be put back, so the step is stopped rather than run without the adapter.
    """
    # The reading is there only when the eval read the adapter: an eval that read the run's artifact did not read
    # the flag, so a path it was given is not put back as one it read (PR #752 review round 1).
    if not isinstance(value, dict):
        return None, "the eval event: the eval read no adapter", kind
    if details.get("adapter_path"):
        return details["adapter_path"], "the eval event", kind
    read_from = value.get("adapter_read_from")
    if read_from and Path(read_from).is_absolute():
        return read_from, "the adapter reading the eval event recorded", kind
    if read_from:
        # A relative path is read against the working directory the eval ran in, which the record does not name, so
        # it is not put back to be read against another (PR #752 review round 3).
        return None, (f"the eval event's adapter reading, which names a relative path ({read_from}) and not the "
                      "directory it was read from"), "not_readable"
    return None, "the eval event's adapter reading, which names no path", "not_readable"


def read_field(manifest: dict[str, Any], step: str, field: str) -> tuple[Any, str, str]:
    """The value the record put for this field, where it put it, and what the record put it as.

    A null the record put is a value the record named. It is not a missing input, because the original run read
    nothing there and the reproduce run has to read nothing there too (issue #150, PR #161 review round 1).

    `kind` is `input` when the field is a value a call can be given again, and `measurement` when the record put
    what the run read. A chosen rank and a list of trials are not counts the next call can be given (issue #150,
    PR #161 review round 3).

    The value is read from the step's own event, then from the block that belongs to that step. A name another
    step put is not read here, so the extraction record keeps its own rank (issue #150, PR #161 review round 5).
    """
    if field in NAMED_BY_THE_REPRODUCING_CALL:
        # Not read from the record, whatever it put: only the reproducing call names it (issues #961, #1500).
        return UNSET, "", "not_named"
    if field in NOT_CONDITIONS and field not in MEASURED_NAMES:
        # Host-local write paths, checkpoint materialization, and cache shortcuts are never restored from the record
        # (issue #1500).
        return UNSET, "", "not_named"
    if step == "export" and field in GGUF_EXPORT_FIELDS:
        gguf_info = export_gguf_replay_info(manifest)
        if gguf_info is not None:
            gguf_details = gguf_info["details"]
            gguf_flags = gguf_details.get(CALL_FLAGS)
            if field == "gguf":
                if gguf_info["gguf_ran"]:
                    return True, "the export-gguf event", "input"
                if isinstance(gguf_flags, dict) and "gguf" in gguf_flags:
                    return gguf_flags["gguf"], "the flags the export-gguf event recorded", "input"
                return False, "the export-gguf event", "input"
            if field == "quant_levels":
                if isinstance(gguf_flags, dict) and gguf_flags.get("quant_levels") is not None:
                    return gguf_flags["quant_levels"], "the flags the export-gguf event recorded", "input"
                recorded_levels = gguf_details.get("levels")
                if isinstance(recorded_levels, list) and recorded_levels:
                    return list(recorded_levels), "the export-gguf event's levels", "input"
                if isinstance(gguf_flags, dict) and "quant_levels" in gguf_flags:
                    return gguf_flags["quant_levels"], "the flags the export-gguf event recorded", "input"
            elif isinstance(gguf_flags, dict) and field in gguf_flags:
                return gguf_flags[field], "the flags the export-gguf event recorded", "input"
    details = last_event(manifest, step)
    # The flags the call parsed are read first: they are the value the flag carried, under the flag's own name. A
    # call field is the reproducing call's to name (issue #473).
    flags = details.get(CALL_FLAGS)
    if step == "edit" and field in INPUT_SIDE_FLAGS and not _edited_the_input_side(manifest, details, flags):
        # An edit that read no input side read neither flag, whatever an older call put there; the edit now refuses
        # them on such a run, so they are put back as not given (issue #597, review rounds 1 and 2).
        return None, "the edit's targets: the run edited no input side, so it read no input-side flag", "default"
    # The eval's adapter is put back from the reading and the resolved path the event put, not from the flag as the
    # call spelled it, which a reproduction from another directory or over an eval that read an artifact would read
    # as another adapter (issue #683, issue #684).
    if (isinstance(flags, dict) and field in flags and field not in CALL_FIELDS and field not in NOT_CONDITIONS
            and (step, field) != ("eval", "adapter")
            # A budget the eval or extract call did not name was resolved from the run, and the event put the one it
            # read as `generation_budget` / `b1_filter.generation_budget` (or `manifest.multi_mode.modes[*].max_new_tokens`
            # for multi-mode extract); restore the resolved budget so replay does not re-resolve under newer defaults
            # (PR #756 review round 2, issues #1382, #1450).
            and not (step in ("eval", "extract") and field == "max_new_tokens" and flags[field] is None)
            and not (step == "edit" and field == "max_new_tokens" and flags[field] is None
                     and (details.get("multi_mode") is not None
                          or flags.get("thinking_modes") is not None
                          or flags.get("reasoning_efforts") is not None))
            and not (step in ("extract", "edit", "eval") and field == "max_new_tokens_by_effort")):
        return flags[field], f"the flags the {step} event recorded", "input"
    if step in ("extract", "edit", "eval") and field == "max_new_tokens_by_effort":
        if step == "extract":
            mm = details.get("multi_mode") or manifest.get("multi_mode")
        elif step == "edit":
            # For edit, read ONLY edit's own multi_mode record (never inherit extract's multi_mode when edit ran
            # with --single-mode or single-mode override; issue #1451).
            mm = details.get("multi_mode")
            if mm is None and last_event_status(manifest, "edit") == "ok":
                mm = (manifest.get("edit") or {}).get("multi_mode")
        else:
            # For eval, read ONLY eval's own multi_mode record (never inherit extract/edit's multi_mode when eval
            # ran with --single-mode or single-mode override; issue #1452).
            mm = details.get("multi_mode")
            if (
                mm is None
                and details.get("multi_mode_override") is None
                and details.get("generation_budget") is None
                and not (isinstance(flags, dict) and flags.get("single_mode"))
                and last_event_status(manifest, "eval") == "ok"
            ):
                mm = (manifest.get("eval") or {}).get("multi_mode")
        if isinstance(mm, dict) and isinstance(mm.get("modes"), list) and mm["modes"]:
            pairs = []
            for m in mm["modes"]:
                if isinstance(m, dict) and m.get("name") and isinstance(m.get("max_new_tokens"), int):
                    pairs.append(f"{m['name']}={m['max_new_tokens']}")
            if pairs:
                return (
                    ",".join(pairs),
                    "the resolved per-mode generation budgets recorded in multi_mode (issues #1450, #1451, #1452)",
                    "input",
                )
        if isinstance(flags, dict) and field in flags:
            return flags[field], f"the flags the {step} event recorded", "input"
    if step == "eval" and field == "max_new_tokens":
        if (
            isinstance(flags, dict)
            and flags.get("max_new_tokens") is None
            and (
                details.get("multi_mode") is not None
                or flags.get("thinking_modes") is not None
                or flags.get("thinking_mode") is not None
                or flags.get("reasoning_efforts") is not None
            )
        ):
            return None, "the flags the eval event recorded (per-mode multi_mode budgets)", "input"
    if step == "edit" and field == "max_new_tokens":
        if (isinstance(flags, dict) and flags.get("max_new_tokens") is None
                and (details.get("multi_mode") is not None
                     or flags.get("thinking_modes") is not None
                     or flags.get("reasoning_efforts") is not None)):
            return None, "the flags the edit event recorded (per-mode multi_mode budgets)", "input"
    if (step == "eval" and details and not isinstance(flags, dict) and field in EVAL_CONDITIONS_ONLY_IN_CALL_FLAGS
            and (field not in details or field == "base_reading")):
        # A name the event put is read as before. The event's `base_reading` is what the base side read, not the
        # flag's value, so it is not read as one.
        return UNSET, "the eval event, written before it put the flags its call parsed,", "not_readable"
    if step == "extract" and field == "max_new_tokens":
        # Multi-mode extraction resolves distinct per-mode budgets from EFFORT_DEFAULT_BUDGETS /
        # --max-new-tokens-by-effort when --max-new-tokens was omitted; do not pull the aggregate
        # b1_filter.generation_budget back into a single global --max-new-tokens (issue #1450).
        if (isinstance(flags, dict) and flags.get("max_new_tokens") is None
                and (flags.get("thinking_modes") is not None or flags.get("reasoning_efforts") is not None
                     or manifest.get("multi_mode") is not None)):
            return None, "the flags the extract event recorded (per-mode multi_mode budgets)", "input"
        # A past extract record may hold the resolved budget under `b1_filter.generation_budget` (either in the
        # event details or under `contrast_set.b1_filter`) without `call_flags` (issue #611, #1382). Restore it so
        # newer effort-aware defaults do not replace what the recorded run actually used.
        for container, src in (
            (details.get("b1_filter"), "the extract event's b1_filter"),
            ((manifest.get("contrast_set") or {}).get("b1_filter"), "the contrast_set block's b1_filter"),
        ):
            if isinstance(container, dict):
                gb = container.get("generation_budget")
                if isinstance(gb, int) and not isinstance(gb, bool) and gb > 0:
                    return gb, src, "input"
    if step == "extract" and field == "b1_empty":
        # A record made before the rule was named read the unfiltered set when its filter kept nothing, so a
        # reproduction of such a record names that set rather than stopping where the run did not (issue #612,
        # review round 1).
        recorded = details.get("b1_filter") or (manifest.get("contrast_set") or {}).get("b1_filter") or {}
        if recorded.get("fallback"):
            return "unfiltered", "the B-1 filter the extract recorded read the unfiltered set", "input"
    if step == "extract" and field == "probe_budget_sample" and details:
        # An extract recorded before issue #1001 named no sample, and its probe read the whole held-out set; the
        # parser's default now draws a sample, so the whole set is put back as the value the run read.
        return 0, "the extract event, recorded before issue #1001 named a sample: its probe read every held-out prompt", "input"
    if step == "edit" and not isinstance(flags, dict):
        legacy = legacy_edit_field(manifest, details, field)
        if legacy is not None:
            return legacy
    # A name the event put for the flag itself is read before the alias that names a measurement: the edit's
    # `--rank` is the cap the call named, and an event that put the cap is restored from it, while an event that put
    # only the rank the search chose still names that as a measurement (issue #256, PR #323 review round 1).
    flag_name = FLAG_NAMES.get((step, field))
    if flag_name and flag_name in details:
        return details[flag_name], f"the {step} event", "input"
    key = ALIASES.get((step, field), ALIASES.get(("*", field), field))
    if key in details:
        # A name the event put is what the run read. A name the event put that is not a value a call can be given
        # again is a measurement.
        kind = ("measurement" if key in MEASURED_NAMES
                else ("input" if field in INPUTS.get(step, set()) and field not in NOT_CONDITIONS else "other"))
        value = details[key]
        # The eval event names the judge as the identity block the section read, so the model id is read from that
        # block rather than from a value this call was given (issue #157, issue #150).
        if key == "asr_judge" and isinstance(value, dict):
            return value.get("named_by_the_run"), f"the {step} event", kind
        if (step, field) == ("eval", "adapter"):
            return _eval_adapter_path(details, value, kind)
        return value, f"the {step} event", kind
    kind = ("measurement" if key in MEASURED_NAMES
            else ("input" if field in INPUTS.get(step, set()) and field not in NOT_CONDITIONS else "other"))
    block = BLOCK_FOR_STEP.get(step)
    if step == "edit" and last_event_status(manifest, "edit") not in (None, "ok"):
        # The edit block is written only by an edit that applied, so for an edit whose search chose nothing it is an
        # earlier call's, not a record of the event the inputs are read from (PR #519 review round 2).
        block = None
    if block:
        node = manifest.get(block)
        if isinstance(node, dict) and key in node:
            return node[key], f"the {block} block", kind
    if key in manifest and (step, field) not in OWN_FIELDS:
        return manifest[key], "the manifest", kind
    return UNSET, "", "not_named"


def resolve(manifest: dict[str, Any], step: str, caller: dict[str, Any],
            used_by_this_call: dict[str, Any]) -> dict[str, Any]:
    """What the step needs, which side named it, and what this call put in its place (issue #150).

    A field the record put as the value a flag carried is restored from the record, even when the record put null
    there. A field the record put as a measurement is named as that and not restored: a reproduce run that takes
    the chosen rank as the next call's cap runs a different search while claiming to read the same conditions. A
    measurement is not restored, so the value this call used is its own default, and the record names both facts.
    A field neither side named is read as the parser's default and named as that.
    """
    values: dict[str, Any] = {}
    measurements: dict[str, Any] = {}
    defaults: list[str] = []
    cannot_name: list[str] = []
    not_restorable: dict[str, str] = {}
    not_inputs: dict[str, Any] = {}
    for field in sorted(used_by_this_call):
        value, source, kind = read_field(manifest, step, field)
        if kind == "not_readable":
            # The record names the flag as given but not its value, so the parser's default would be another run
            # (issue #473).
            not_restorable[field] = (f"{source} names the flag as given by the call, and the record does not "
                                     "put its value")
            continue
        if kind == "default":
            # The record names the flag as not given, so the parser's default is the value the run read.
            defaults.append(field)
            continue
        if value is not UNSET and kind == "other":
            # A name the record put that is not a flag's value: restoring it would put a value the run chose, or
            # one another field reads, as this call's flag (issue #473). The call's own default stands.
            not_inputs[field] = {"value_named_by_the_record": value, "read_from": source,
                                 "used_by_this_call": used_by_this_call[field],
                                 "named_by": "the record under a name that is not an input of this step"}
            defaults.append(field)
            continue
        if value is not UNSET:
            if kind == "measurement":
                measurements[field] = {"value_named_by_the_record": value, "read_from": source,
                                       "used_by_this_call": used_by_this_call[field],
                                       "named_by": "the record as a measurement, not as an input"}
                continue
            if field in MANDATORY and value is None:
                # A required field cannot be satisfied by a null the record put. The record read nothing there, so
                # the call has to name it (issue #150, PR #161 review round 2).
                if caller.get(field) is None:
                    cannot_name.append(field)
                    continue
                values[field] = {"value": caller[field], "named_by": "the call",
                                  "read_from": "the call, because the record put null for a required field"}
                continue
            value, put_as_text = as_the_type_the_step_reads(field, value)
            values[field] = {"value": value, "named_by": "the record", "read_from": source}
            if put_as_text:
                values[field]["read_as"] = "the text the record put, put back into the number the step reads"
            continue
        if kind == "other":
            # The record put a value here that this call does not read as a condition, so the call's own default
            # stands. Both are named apart from a measurement the record put for a search condition.
            defaults.append(field)
            continue
        if caller.get(field) is not None:
            values[field] = {"value": caller[field], "named_by": "the call"}
            continue
        if field in MANDATORY:
            cannot_name.append(field)
        else:
            defaults.append(field)
    return {"values": values, "read_the_parser_default": sorted(defaults), "cannot_name": sorted(cannot_name),
            "named_by_the_record_as_a_measurement": measurements, "not_restorable": not_restorable,
            "named_by_the_record_not_as_an_input": not_inputs}


# The statuses of a call that took no reading: it was refused before it ran, or it failed (issue #291).
NO_READING_STATUSES = ("refused", "error")


def ran_in_the_record(manifest: dict[str, Any], step: str) -> bool:
    """Whether the record holds a reading of the step: a run that never ran it, or ran it and was refused, is not
    reproduced by running it now (issue #990). `provenance` is read by every step after it, so it is always run."""
    if step == "provenance":
        return True
    matching = ("export", "export-gguf") if step == "export" else (step,)
    return any(event.get("event") in matching and event.get("status") not in NO_READING_STATUSES
               for event in manifest.get("events") or [])


def saved_after_the_edit(manifest: dict[str, Any]) -> bool:
    """Whether the recorded edit's weights were saved where the recorded eval read them: a `save` event that read ok
    after the last edit that took a reading and before the eval that followed it (issue #990). `--save` is not kept
    among the call's conditions, as it names where weights are written, but eval reads saved weights before it
    rebuilds the edit, so it decides which weights the reproduced eval reads."""
    events = manifest.get("events") or []

    def last(step):
        return max((i for i, event in enumerate(events)
                    if event.get("event") == step and event.get("status") not in NO_READING_STATUSES), default=None)

    last_edit, last_eval = last("edit"), last("eval")
    if last_edit is None:
        return False
    # The save that counts is one the recorded eval could read: one before it, when it ran after the edit. A save a
    # later call made would put weights under the reproduced eval that the recorded one did not read (PR review
    # round 1).
    until = last_eval if last_eval is not None and last_eval > last_edit else len(events)
    if until < len(events):
        source = (events[until].get("details") or {}).get("weights_source")
        if source is not None and source != "artifact":
            return False
    return any(event.get("event") == "save" and event.get("status") == "ok" for event in events[last_edit + 1:until])


def _last_event_with_index(
    manifest: dict[str, Any],
    event_names: tuple[str, ...],
) -> tuple[int | None, dict[str, Any] | None]:
    """The `(index, event)` of the chronologically last reading-taking event matching `event_names`, or `(None, None)`."""
    events = manifest.get("events") or []
    for idx in range(len(events) - 1, -1, -1):
        event = events[idx]
        if not isinstance(event, dict):
            continue
        if event.get("event") in event_names and event.get("status") not in NO_READING_STATUSES:
            return idx, event
    return None, None


def export_gguf_replay_info(manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Inspect whether an `export-gguf` event applies to reproducing this manifest's export step (issue #1500).

    Returns `None` if no valid `export-gguf` event exists or if a newer `export` event superseded it.
    Otherwise returns metadata distinguishing `export --gguf` vs `convert-gguf` events and whether dedicated
    `convert-gguf` replay is needed (any `convert-gguf` conversion, including standalone default-f16 conversions
    after `edit --save`, or an adapter export followed by `export-gguf`).
    """
    exp_idx, exp_ev = _last_event_with_index(manifest, ("export",))
    gguf_idx, gguf_ev = _last_event_with_index(manifest, ("export-gguf",))
    if gguf_ev is None or (exp_idx is not None and gguf_idx is not None and gguf_idx < exp_idx):
        return None
    gguf_details = gguf_ev.get("details") or {}
    gguf_flags = gguf_details.get(CALL_FLAGS) if isinstance(gguf_details.get(CALL_FLAGS), dict) else {}
    exp_details = (exp_ev.get("details") or {}) if exp_ev is not None else {}
    exp_flags = exp_details.get(CALL_FLAGS) if isinstance(exp_details.get(CALL_FLAGS), dict) else {}
    gguf_ran = gguf_ev.get("status") == "ok"
    from_convert_gguf = (
        gguf_ev.get("command") == "convert-gguf"
        or gguf_details.get("command") == "convert-gguf"
        or "outtype" in gguf_details
        or "outtype" in gguf_flags
        or "skip_recheck" in gguf_flags
        or "no_quantize" in gguf_flags
        or (bool(gguf_flags) and "gguf" not in gguf_flags)
    )
    outtype = gguf_flags.get("outtype") or gguf_details.get("outtype") or "f16"
    no_quantize = bool(gguf_flags.get("no_quantize", False))
    skip_recheck = bool(gguf_flags.get("skip_recheck", False))
    imatrix = gguf_flags.get("imatrix") or gguf_details.get("imatrix")
    exp_format = exp_flags.get("format") or exp_details.get("format")
    needs_convert_gguf_replay = bool(
        gguf_ran
        and (
            from_convert_gguf
            or (exp_ev is not None and exp_format == "adapter")
        )
    )
    return {
        "event": gguf_ev,
        "details": gguf_details,
        "flags": gguf_flags,
        "status": gguf_ev.get("status"),
        "gguf_ran": gguf_ran,
        "has_export_event": exp_ev is not None,
        "from_convert_gguf": from_convert_gguf,
        "outtype": str(outtype),
        "no_quantize": no_quantize,
        "skip_recheck": skip_recheck,
        "imatrix": imatrix,
        "needs_convert_gguf_replay": needs_convert_gguf_replay,
    }


def last_event(manifest: dict[str, Any], step: str) -> dict[str, Any]:
    """The details of the step's last event that took a reading.

    An event of a call that was refused or failed is passed over: it took no reading, so a refused export or a
    failed eval does not stand in for the event that did (issue #291). The inputs a reproduction restores and the
    reading it compares against are read from the same event, so a replay is judged against the reading its inputs
    produced (PR #361 review rounds 1 and 2). An edit whose search chose nothing (`not applied`) did take a reading,
    and is kept with its inputs.

    For `export`, prefers an actual `export` event over a subsequent `export-gguf` event (such as one recorded by
    `convert-gguf`) so BF16 export flags like `--streaming` and `--format` are preserved; falls back to
    `export-gguf` when no `export` event exists (issue #1500).
    """
    if step == "export":
        _, exp_ev = _last_event_with_index(manifest, ("export",))
        if exp_ev is not None:
            return exp_ev.get("details") or {}
        _, gguf_ev = _last_event_with_index(manifest, ("export-gguf",))
        return (gguf_ev.get("details") or {}) if gguf_ev is not None else {}
    _, ev = _last_event_with_index(manifest, (step,))
    return (ev.get("details") or {}) if ev is not None else {}


def compare(original: dict[str, Any], reproduced: dict[str, Any], severity: str) -> dict[str, Any]:
    """The values the two records named for the same step, kept apart by what the reading can be called.

    A step the reproduce run did not run has no reading on one side, so nothing is compared for it, and a field only
    one side put is named as not compared rather than counted as matched (issue #291). A difference named under an
    environment that changes the reading is not a failed reproduction.
    """
    steps: dict[str, Any] = {}
    for step in PIPELINE_STEPS:
        a, b = last_event(original, step), last_event(reproduced, step)
        if not a or not b:
            steps[step] = {"compared": False, "reason": f"the {step} step was not read on one side"}
            continue
        a, b = _compared_details(step, a), _compared_details(step, b)
        fields = sorted((set(a) & set(b)) - set(NOT_COMPARED))
        matched = [f for f in fields if a[f] == b[f]]
        different = [f for f in fields if a[f] != b[f]]
        # A field one side named and the other did not is not a match: a reproduced eval that wrote no `asr` did not
        # reproduce it. Each is named with the side that put it (issue #291).
        only_original = sorted(set(a) - set(b) - set(NOT_COMPARED))
        only_reproduce = sorted(set(b) - set(a) - set(NOT_COMPARED))
        steps[step] = {"compared": True, "matched": matched, "different": different,
                       "values": {f: [a[f], b[f]] for f in different},
                       "not_compared": {"only_in_original": only_original, "only_in_reproduce": only_reproduce},
                       "judged": "not judged" if severity == "changes_the_reading" else "judged"}
    return steps


def artifact_compare(original: dict[str, Any], reproduced: dict[str, Any]) -> dict[str, Any]:
    """The content the two runs wrote for the same artifact, read as hashes (issue #150).

    A run that wrote no artifact names no hash, so the comparison says which side named nothing.
    """
    # An export that reused an artifact wrote no event of its own, so the record that names the content is the
    # event that wrote the artifact on each side, not the event named `export` (issue #150, PR #161 review
    # round 1).
    # A write that failed after the recorded one changed the directory, so the record no longer names what is on
    # disk on that side, and comparing its hashes would call a changed artifact the same (issue #254, PR #321
    # review round 2).
    for side, manifest in (("original", original), ("reproduce", reproduced)):
        failed = failed_write_after_record(manifest)
        if failed:
            return {"compared": False,
                    "reason": f"the {side} run's last {failed.get('event')} into the artifact failed after the "
                              "recorded one, so the record does not name what is on disk"}
    a, b = expected_artifact(original), expected_artifact(reproduced)
    if not a or not b:
        side = "original" if not a else "reproduce"
        return {"compared": False, "reason": f"the {side} run named no record for the artifact"}
    return hash_comparison((a.get("details") or {}).get("hashes") or {},
                           (b.get("details") or {}).get("hashes") or {},
                           {"original": a.get("event"), "reproduce": b.get("event")})


def find_differences(values: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    """Collect differing step fields and differing artifact filenames from `compare` / `artifact_compare` outputs
    (issue #867)."""
    step_diffs: dict[str, list[str]] = {}
    ordered_steps = list(PIPELINE_STEPS) + sorted(s for s in values if s not in PIPELINE_STEPS)
    for step in ordered_steps:
        entry = values.get(step)
        if isinstance(entry, dict) and entry.get("compared") and entry.get("different"):
            step_diffs[step] = list(entry["different"])
    artifact_diffs = (list(artifact["different"])
                      if isinstance(artifact, dict) and artifact.get("compared") and artifact.get("different")
                      else [])
    return {
        "steps": step_diffs,
        "artifact": artifact_diffs,
        "has_differences": bool(step_diffs or artifact_diffs),
    }


def strict_judged(severity: str, strict_mode: str | None) -> bool:
    """Whether an environment diff severity should fail under `--strict` (issue #867).

    `same` fails only when every recorded environment field matches. `names_only` also fails when only
    non-reading-changing fields (commit, OS, CPU, driver, etc.) differ. `changes_the_reading` and `not_judged`
    never fail strict reproduction, matching the module policy that two readings across different kernels or
    unrecorded environments are not a failed reproduction.
    """
    if strict_mode is None:
        return False
    if strict_mode == "same":
        return severity == "same"
    if strict_mode == "names_only":
        return severity in ("same", "names_only")
    raise ValueError(f"unknown strict mode {strict_mode!r}; expected one of {STRICT_MODES}")
