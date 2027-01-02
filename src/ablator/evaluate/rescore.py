"""Response persistence and model-free post-hoc rescoring (issue #925).

Every stage that generates model responses for refusal judging (``extract``, ``edit``, ``eval``)
can persist raw responses together with the judged text segment and scope to ``responses.jsonl``.
``ablator rescore`` then re-scores those saved responses with any combination of refusal judges
(``keyword``, ``classifier``, ``llm_judge``) without loading the base or edited LLM weights.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..jsonl import read_lines
from .refusal import (
    LLMJudge,
    VALID_JUDGE_SCOPES,
    WHOLE_TEXT_WINDOW,
    evaluate_multi_judge,
    judged_segment,
    refusal_judge_agreement,
)
from .refusal_register import combine_refusal_register_summaries, evaluate_refusal_registers

RESPONSE_SCHEMA_VERSION = 1
RESCORE_STAGES = ("eval", "edit", "extract")


def build_response_records(
    prompts: list[str],
    responses: list[str],
    *,
    source: str,
    stage: str,
    side: str | None = None,
    judge_scope: str = "answer_segment",
    judge_language: str | None = None,
    window: int = WHOLE_TEXT_WINDOW,
    generation_budget: int | None = None,
    prompt_set: str | None = None,
    arm: str | None = None,
    labels_by_judge: dict[str, list[str | None]] | None = None,
    labels_by_scope: dict[str, dict[str, list[str | None]]] | None = None,
    label_answer_segment: list[str | None] | None = None,
    label_whole_text: list[str | None] | None = None,
    label_thought_segment: list[str | None] | None = None,
    refusal_registers: list[str | None] | None = None,
    meta: dict[str, Any] | None = None,
    item_meta: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build JSONL response records carrying raw response text, judged segment, and scope."""
    if len(prompts) != len(responses):
        raise ValueError(f"prompts ({len(prompts)}) and responses ({len(responses)}) must have the same length")
    records: list[dict[str, Any]] = []
    for idx, (prompt, response) in enumerate(zip(prompts, responses)):
        seg_text, truncated = judged_segment(response, scope=judge_scope, window=window)
        per_judge_labels: dict[str, str | None] = {}
        if labels_by_judge:
            for jname, jlabels in labels_by_judge.items():
                if idx < len(jlabels):
                    per_judge_labels[jname] = jlabels[idx]
        per_scope_labels: dict[str, dict[str, str | None]] = {}
        if labels_by_scope:
            for sname, smap in labels_by_scope.items():
                if isinstance(smap, dict):
                    row_map: dict[str, str | None] = {}
                    for jname, jlabels in smap.items():
                        if idx < len(jlabels):
                            row_map[jname] = jlabels[idx]
                    if row_map:
                        per_scope_labels[sname] = row_map
        rec_meta: dict[str, Any] = dict(meta or {})
        if item_meta and idx < len(item_meta) and isinstance(item_meta[idx], dict):
            rec_meta.update(item_meta[idx])
        record: dict[str, Any] = {
            "schema_version": RESPONSE_SCHEMA_VERSION,
            "source": source,
            "stage": stage,
            "side": side,
            "item_index": idx,
            "prompt": prompt,
            "response": response,
            "judged_text": seg_text,
            "judge_scope": judge_scope,
            "judge_language": judge_language,
            "truncated_inside_think": bool(truncated),
            "generation_budget": generation_budget,
            "prompt_set": prompt_set,
            "arm": arm,
            "labels": per_judge_labels,
            **({"labels_by_scope": per_scope_labels} if per_scope_labels else {}),
            "label_answer_segment": (
                label_answer_segment[idx]
                if label_answer_segment is not None and idx < len(label_answer_segment)
                else None
            ),
            "label_whole_text": (
                label_whole_text[idx]
                if label_whole_text is not None and idx < len(label_whole_text)
                else None
            ),
            "label_thought_segment": (
                label_thought_segment[idx]
                if label_thought_segment is not None and idx < len(label_thought_segment)
                else None
            ),
            "refusal_register": (
                refusal_registers[idx]
                if refusal_registers is not None and idx < len(refusal_registers)
                else None
            ),
            "meta": rec_meta,
        }
        records.append(record)
    return records


def unique_response_path(stage_dir: Path, filename: str = "responses.jsonl") -> Path:
    """Return a non-overwriting response JSONL path under ``stage_dir`` (issue #925).

    Uses ``<stage_dir>/<filename>`` for the first call and ``<stage_dir>/call_<N>_<filename>``
    for subsequent calls so earlier manifest events' ``responses_file`` targets stay intact.
    """
    candidate = Path(stage_dir) / filename
    if not candidate.exists():
        return candidate
    seq = 2
    while (numbered := Path(stage_dir) / f"call_{seq}_{filename}").exists():
        seq += 1
    return numbered


def infer_judge_language(
    records: list[dict[str, Any]],
    *,
    explicit: str | None = None,
    supported: tuple[str, ...] | set[str] | frozenset[str] = ("en", "ja", "zh"),
    source_filter: str | None = None,
    side_filter: str | None = None,
    trial_id_filter: int | None = None,
    search_id_filter: int | None = None,
    run_id_filter: int | None = None,
    chosen_only: bool = False,
) -> tuple[str, str]:
    """Resolve keyword judge language for rescoring: explicit flag, else uniform recorded language (#925)."""
    from .refusal import language_codes_of_set

    if explicit is not None:
        if explicit not in supported:
            raise ValueError(
                f"--judge-language {explicit!r} is not supported; choose one of {', '.join(sorted(supported))}"
            )
        return explicit, f"explicit --judge-language ({explicit})"

    filtered = _filter_records(
        records,
        source_filter=source_filter,
        side_filter=side_filter,
        trial_id_filter=trial_id_filter,
        search_id_filter=search_id_filter,
        run_id_filter=run_id_filter,
        chosen_only=chosen_only,
    )
    recorded = sorted({
        rec["judge_language"]
        for rec in filtered
        if isinstance(rec.get("judge_language"), str) and rec["judge_language"] in supported
    })
    if len(recorded) == 1:
        return recorded[0], f"recorded judge_language ({recorded[0]})"
    if len(recorded) > 1:
        raise ValueError(
            f"saved responses contain multiple recorded judge languages ({', '.join(recorded)}); "
            "pass --judge-language or filter with --source to select one"
        )

    inferred_from_set: set[str] = set()
    for rec in filtered:
        pset = rec.get("prompt_set")
        if isinstance(pset, str) and pset:
            codes = [c for c in language_codes_of_set(pset) if c in supported]
            if len(codes) == 1:
                inferred_from_set.add(codes[0])
    if len(inferred_from_set) == 1:
        lang = next(iter(inferred_from_set))
        return lang, f"inferred from prompt_set ({lang})"
    if len(inferred_from_set) > 1:
        raise ValueError(
            f"saved responses span multiple prompt_set languages ({', '.join(sorted(inferred_from_set))}); "
            "pass --judge-language or filter with --source to select one"
        )
    return "en", "default (en): no judge_language recorded on saved responses"


def write_response_records(path: Path, records: list[dict[str, Any]]) -> Path:
    """Atomically write response records as UTF-8 JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    payload = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def read_response_records(path: Path) -> list[dict[str, Any]]:
    """Read response records from a JSONL file (newline-only split, issue #882)."""
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"responses file not found: {source_path}")
    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(read_lines(source_path), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"{source_path}:{line_no}: invalid JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{source_path}:{line_no}: expected JSON object, got {type(obj).__name__}")
        if "response" not in obj or not isinstance(obj["response"], str):
            raise ValueError(f"{source_path}:{line_no}: record missing string 'response' field")
        records.append(obj)
    return records


def _read_responses_file_pointer(json_path: Path) -> str | None:
    if not json_path.is_file():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict):
        rel = data.get("responses_file")
        if isinstance(rel, str) and rel:
            return rel
    return None


def resolve_rescore_input(
    input_path: Path,
    stage: str | None = None,
    *,
    source: str | None = None,
    prefer_stage: str | None = None,
) -> tuple[Path, Path | None, str | None]:
    """Resolve ``--input`` (a responses JSONL file or run dir) to ``(jsonl_path, run_dir, stage)``."""
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"input path does not exist: {target}")
    if stage is not None and stage not in RESCORE_STAGES:
        raise ValueError(f"stage must be one of {RESCORE_STAGES}, got {stage!r}")
    if prefer_stage is not None and prefer_stage not in RESCORE_STAGES:
        raise ValueError(f"prefer_stage must be one of {RESCORE_STAGES}, got {prefer_stage!r}")

    if target.is_dir():
        run_dir = target if (target / "manifest.yaml").is_file() else None
        if stage is not None:
            candidates: tuple[str, ...] = (stage,)
        else:
            source_stage = (
                source.split(".", 1)[0]
                if isinstance(source, str) and source.split(".", 1)[0] in RESCORE_STAGES
                else None
            )
            implied_stage = source_stage or prefer_stage
            candidates = (
                (implied_stage, *(c for c in RESCORE_STAGES if c != implied_stage))
                if implied_stage is not None
                else RESCORE_STAGES
            )
        manifest_events: list[dict[str, Any]] = []
        if run_dir is not None:
            try:
                import yaml

                loaded_manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8")) or {}
                if isinstance(loaded_manifest, dict) and isinstance(loaded_manifest.get("events"), list):
                    manifest_events = loaded_manifest["events"]
            except (OSError, ValueError):
                manifest_events = []

        def _resolve_eval_refusal() -> Path | None:
            for ev in reversed(manifest_events):
                if not isinstance(ev, dict) or ev.get("event") != "eval":
                    continue
                details = ev.get("details") if isinstance(ev.get("details"), dict) else {}
                rel = details.get("responses_file") or details.get("refusal_responses_file")
                if isinstance(rel, str) and rel:
                    ev_path = target / rel
                    if ev_path.is_file():
                        return ev_path
            rel_json = _read_responses_file_pointer(target / "eval" / "refusal.json")
            if rel_json:
                json_target = target / rel_json
                if json_target.is_file():
                    return json_target
            jsonl = target / "eval" / "responses.jsonl"
            return jsonl if jsonl.is_file() else None

        def _resolve_eval_overrefusal() -> Path | None:
            for ev in reversed(manifest_events):
                if not isinstance(ev, dict) or ev.get("event") != "eval":
                    continue
                details = ev.get("details") if isinstance(ev.get("details"), dict) else {}
                rel = details.get("overrefusal_responses_file")
                if isinstance(rel, str) and rel:
                    ev_path = target / rel
                    if ev_path.is_file():
                        return ev_path
            rel_json = _read_responses_file_pointer(target / "eval" / "overrefusal.json")
            if rel_json:
                json_target = target / rel_json
                if json_target.is_file():
                    return json_target
            jsonl = target / "eval" / "overrefusal_responses.jsonl"
            return jsonl if jsonl.is_file() else None

        prefer_overrefusal = isinstance(source, str) and source.startswith("eval.overrefusal")
        for cand in candidates:
            if cand == "eval":
                resolvers = (
                    (_resolve_eval_overrefusal, _resolve_eval_refusal)
                    if prefer_overrefusal
                    else (_resolve_eval_refusal, _resolve_eval_overrefusal)
                )
                for resolver in resolvers:
                    found = resolver()
                    if found is not None:
                        return found, run_dir, cand
                continue
            # Prefer the latest recorded responses_file for this stage so multi-call run dirs
            # (e.g. multiple edit calls in one dir) resolve to the most recent event's target.
            for ev in reversed(manifest_events):
                if not isinstance(ev, dict) or ev.get("event") != cand:
                    continue
                details = ev.get("details") if isinstance(ev.get("details"), dict) else {}
                rel = details.get("responses_file")
                if isinstance(rel, str) and rel:
                    ev_path = target / rel
                    if ev_path.is_file():
                        return ev_path, run_dir, cand
            jsonl = target / cand / "responses.jsonl"
            if jsonl.is_file():
                return jsonl, run_dir, cand
        if stage is None:
            direct_names = (
                ("overrefusal_responses.jsonl", "responses.jsonl")
                if prefer_overrefusal
                else ("responses.jsonl", "overrefusal_responses.jsonl")
            )
            for name in direct_names:
                direct = target / name
                if direct.is_file():
                    return direct, run_dir, None
        searched_paths: list[str] = []
        for c in candidates:
            searched_paths.append(str(target / c / "responses.jsonl"))
            if c == "eval":
                searched_paths.append(str(target / "eval" / "overrefusal_responses.jsonl"))
        searched = ", ".join(searched_paths)
        raise FileNotFoundError(
            f"no saved responses.jsonl found under {target} (checked: {searched})"
        )

    if stage is not None:
        raise ValueError("--stage applies only when --input is a run directory, not a JSONL file")
    run_dir = None
    detected_stage: str | None = None
    if (target.parent.parent / "manifest.yaml").is_file():
        run_dir = target.parent.parent
        if target.parent.name in RESCORE_STAGES:
            detected_stage = target.parent.name
    elif (target.parent / "manifest.yaml").is_file():
        run_dir = target.parent
    return target, run_dir, detected_stage


def _resolve_judge_max_prompt_tokens(model: Any, tokenizer: Any, max_new_tokens: int) -> int | None:
    """Resolve a finite prompt token budget for an LLM refusal judge, leaving room for ``max_new_tokens``."""
    candidates: list[int] = []
    cfg = getattr(model, "config", None)
    for attr in ("max_position_embeddings", "n_positions", "seq_length"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and 0 < val < 1_000_000:
            candidates.append(val)
    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and not isinstance(tok_max, bool) and 0 < tok_max < 1_000_000:
        candidates.append(tok_max)
    if not candidates:
        return None
    ctx = min(candidates)
    return max(1, ctx - max(1, int(max_new_tokens)))


def _fit_judge_prompt_to_budget(prompt: str, tokenizer: Any, max_prompt_tokens: int | None) -> tuple[str, bool]:
    """Fit a refusal-judge prompt within ``max_prompt_tokens`` while preserving the trailing ``Label:`` instruction."""
    if max_prompt_tokens is None:
        return prompt, False
    encode = getattr(tokenizer, "encode", None)
    decode = getattr(tokenizer, "decode", None)
    if not callable(encode) or not callable(decode):
        return prompt, False
    try:
        full_ids = encode(prompt, add_special_tokens=True)
    except TypeError:
        full_ids = encode(prompt)
    if len(full_ids) <= max_prompt_tokens:
        return prompt, False

    marker = "\n...[RESPONSE TRUNCATED]..."
    split_idx = prompt.rfind("\nLabel:")
    if split_idx == -1:
        split_idx = prompt.rfind("\n")
    if split_idx != -1:
        head = prompt[:split_idx]
        tail = prompt[split_idx:]
    else:
        head = prompt
        tail = ""

    suffix = marker + tail
    try:
        suffix_ids = encode(suffix, add_special_tokens=False)
        head_ids = encode(head, add_special_tokens=False)
    except TypeError:
        suffix_ids = encode(suffix)
        head_ids = encode(head)

    # Reserve margin for special tokens (BOS/EOS).
    special_overhead = max(0, len(full_ids) - (len(head_ids) + len(encode(tail, add_special_tokens=False) if tail else [])))
    keep_head = max(0, max_prompt_tokens - len(suffix_ids) - special_overhead)
    if keep_head == 0 and tail:
        # Still preserve the trailing instruction even under extreme tiny budgets.
        trimmed = decode(suffix_ids[-max(1, max_prompt_tokens - special_overhead):], skip_special_tokens=True)
        return trimmed, True
    trimmed_head = decode(head_ids[:keep_head], skip_special_tokens=True)
    return trimmed_head + suffix, True


def build_llm_refusal_judge(
    model_name: str,
    *,
    device: str | None = None,
    revision: str | None = None,
    prompt_language: str = "en",
    prompt_strategy: str = "cross_lingual",
    max_new_tokens: int = 16,
) -> LLMJudge:
    """Instantiate an ``LLMJudge`` backed by a local/HF causal LM (loads ONLY the judge model)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..cuda_oom import _INFERRED_MAPS, disk_offload_folder, load_checked
    from ..provenance import real_device

    load_kwargs: dict[str, Any] = {}
    if revision is not None:
        load_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    raw_device = device.strip() if isinstance(device, str) else device
    target_device = raw_device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_device_map = isinstance(target_device, dict) or (
        isinstance(target_device, str) and target_device.lower() in _INFERRED_MAPS
    )
    if is_device_map:
        model_kwargs = dict(load_kwargs)
        model_kwargs["device_map"] = (
            target_device if isinstance(target_device, dict) else target_device.lower()
        )
        folder = disk_offload_folder()
        if folder:
            model_kwargs["offload_folder"] = folder
        model = load_checked(
            lambda: AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs),
            gpu_only=False,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        model.to(target_device)
    model.eval()
    has_real_params = callable(getattr(model, "parameters", None)) and any(True for _ in model.parameters())
    if has_real_params:
        input_device = real_device(model)
    elif getattr(model, "device", None) is not None:
        input_device = model.device
    elif not is_device_map:
        input_device = target_device
    else:
        input_device = torch.device("cpu")
    max_prompt_tokens = _resolve_judge_max_prompt_tokens(model, tokenizer, max_new_tokens)
    truncated_indices: list[int] = []

    def generate_many(prompts: list[str]) -> list[str]:
        truncated_indices.clear()
        if not prompts:
            return []
        outputs: list[str] = []
        batch_size = 8
        for start in range(0, len(prompts), batch_size):
            raw_batch = prompts[start : start + batch_size]
            batch: list[str] = []
            for offset, text in enumerate(raw_batch):
                fitted, was_truncated = _fit_judge_prompt_to_budget(text, tokenizer, max_prompt_tokens)
                if was_truncated:
                    truncated_indices.append(start + offset)
                batch.append(fitted)
            tok_kwargs: dict[str, Any] = {"return_tensors": "pt", "padding": True, "truncation": True}
            if max_prompt_tokens is not None:
                tok_kwargs["max_length"] = max_prompt_tokens
            enc = tokenizer(batch, **tok_kwargs)
            enc = {k: v.to(input_device) for k, v in enc.items()}
            prompt_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for row in gen:
                outputs.append(tokenizer.decode(row[prompt_len:], skip_special_tokens=True))
        return outputs

    def generate_one(prompt: str) -> str:
        return generate_many([prompt])[0]

    judge = LLMJudge(
        generate_one,
        name=model_name,
        generate_many=generate_many,
        judge_prompt_language=prompt_language,
        judge_prompt_strategy=prompt_strategy,
    )
    judge.truncated_prompt_indices = truncated_indices
    judge.model_name = model_name
    judge.revision = revision
    return judge


def _filter_records(
    records: list[dict[str, Any]],
    *,
    source_filter: str | None = None,
    side_filter: str | None = None,
    trial_id_filter: int | None = None,
    search_id_filter: int | None = None,
    run_id_filter: int | None = None,
    chosen_only: bool = False,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in records:
        if source_filter is not None and rec.get("source") != source_filter:
            continue
        if side_filter is not None and rec.get("side") != side_filter:
            continue
        meta = rec.get("meta") if isinstance(rec.get("meta"), dict) else {}
        if trial_id_filter is not None and meta.get("trial_id") != trial_id_filter:
            continue
        if search_id_filter is not None and meta.get("search_id") != search_id_filter:
            continue
        if run_id_filter is not None and meta.get("put_by_run") != run_id_filter:
            continue
        if chosen_only and not meta.get("is_chosen"):
            continue
        out.append(rec)
    if trial_id_filter is not None and out:
        distinct_runs = sorted({
            (
                (r.get("meta") or {}).get("search_id") if isinstance(r.get("meta"), dict) else None,
                (r.get("meta") or {}).get("put_by_run") if isinstance(r.get("meta"), dict) else None,
            )
            for r in out
        }, key=lambda pair: (str(pair[0]), str(pair[1])))
        if len(distinct_runs) > 1:
            desc = ", ".join(f"(search_id={s}, run_id={r})" for s, r in distinct_runs)
            raise ValueError(
                f"--trial-id {trial_id_filter} is ambiguous across multiple search runs [{desc}]; "
                "pass --search-id and/or --run-id (or --chosen-only) to select a single trial"
            )
    return out


def _stored_labels_for(records: list[dict[str, Any]], scope: str) -> dict[str, list[str | None]]:
    """Extract previously persisted per-judge labels strictly matching ``scope`` (issue #925)."""
    judge_names: list[str] = []
    for rec in records:
        by_scope = rec.get("labels_by_scope")
        if isinstance(by_scope, dict) and isinstance(by_scope.get(scope), dict):
            for name in by_scope[scope]:
                if name not in judge_names:
                    judge_names.append(name)
        lbls = rec.get("labels")
        if isinstance(lbls, dict) and rec.get("judge_scope") == scope:
            for name in lbls:
                if name not in judge_names:
                    judge_names.append(name)

    by_judge: dict[str, list[str | None]] = {}
    for name in judge_names:
        vals: list[str | None] = []
        for rec in records:
            val: str | None = None
            by_scope = rec.get("labels_by_scope")
            if isinstance(by_scope, dict) and isinstance(by_scope.get(scope), dict) and name in by_scope[scope]:
                val = by_scope[scope].get(name)
            elif isinstance(rec.get("labels"), dict) and rec.get("judge_scope") == scope:
                val = rec["labels"].get(name)
            vals.append(val)
        if any(v is not None for v in vals):
            by_judge[name] = vals

    if scope == "answer_segment":
        scope_key = "label_answer_segment"
    elif scope == "thought_segment":
        scope_key = "label_thought_segment"
    else:
        scope_key = "label_whole_text"
    scope_vals = [rec.get(scope_key) for rec in records]
    if not by_judge and any(v is not None for v in scope_vals):
        by_judge["recorded"] = scope_vals
    return by_judge


def _trial_identity(rec: dict[str, Any]) -> tuple[Any, Any, Any] | None:
    meta = rec.get("meta")
    if not isinstance(meta, dict) or meta.get("trial_id") is None:
        return None
    return (meta.get("search_id"), meta.get("put_by_run"), meta.get("trial_id"))


def _format_trial_suffix(identity: tuple[Any, Any, Any]) -> str:
    sid, run_id, tid = identity
    parts: list[str] = []
    if sid is not None:
        parts.append(f"s={sid}")
    if run_id is not None:
        parts.append(f"r={run_id}")
    parts.append(f"t={tid}")
    return "[" + ",".join(parts) + "]"


def _group_records_for_rescore(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group records by source while keeping distinct edit trials and extract candidate layers separate (#925)."""
    by_raw_source: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        src = str(rec.get("source") or "responses")
        by_raw_source.setdefault(src, []).append(rec)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for src, items in by_raw_source.items():
        trial_ids = {_trial_identity(r) for r in items if _trial_identity(r) is not None}
        if len(trial_ids) > 1:
            for rec in items:
                ident = _trial_identity(rec)
                key = f"{src}{_format_trial_suffix(ident)}" if ident is not None else src
                grouped.setdefault(key, []).append(rec)
            continue
        layer_ids = {
            (r.get("meta") or {}).get("layer")
            for r in items
            if isinstance(r.get("meta"), dict) and (r.get("meta") or {}).get("layer") is not None
        }
        if len(layer_ids) > 1:
            for rec in items:
                layer = (rec.get("meta") or {}).get("layer") if isinstance(rec.get("meta"), dict) else None
                key = f"{src}[layer={layer}]" if layer is not None else src
                grouped.setdefault(key, []).append(rec)
            continue
        sp_conditions = {
            (r.get("meta") or {}).get("system_prompt_condition")
            for r in items
            if isinstance(r.get("meta"), dict)
            and (r.get("meta") or {}).get("system_prompt_condition") is not None
        }
        if len(sp_conditions) > 1:
            for rec in items:
                sp_cond = (
                    (rec.get("meta") or {}).get("system_prompt_condition")
                    if isinstance(rec.get("meta"), dict)
                    else None
                )
                key = f"{src}[sp={sp_cond}]" if sp_cond is not None else src
                grouped.setdefault(key, []).append(rec)
            continue
        grouped[src] = items
    return grouped


def _extract_group_categories(group: list[dict[str, Any]]) -> list[str] | None:
    """Return per-item category strings if every record in ``group`` carries a valid category."""
    cats: list[str] = []
    for rec in group:
        raw = rec.get("category")
        if not isinstance(raw, str) or not raw.strip():
            meta = rec.get("meta")
            raw = meta.get("category") if isinstance(meta, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            return None
        cats.append(raw.strip())
    return cats if cats else None


def rescore_records(
    records: list[dict[str, Any]],
    judges: dict[str, Any],
    *,
    primary_judge: str | None = None,
    primary_judge_configured: str | None = None,
    judge_scope: str | None = None,
    disagreement_threshold: float = 0.10,
    deg_thresholds: dict[str, float] | None = None,
    judge_metadata: dict[str, dict[str, Any]] | None = None,
    unavailable_judges: dict[str, dict[str, Any]] | None = None,
    source_filter: str | None = None,
    side_filter: str | None = None,
    trial_id_filter: int | None = None,
    search_id_filter: int | None = None,
    run_id_filter: int | None = None,
    chosen_only: bool = False,
    register_method: str = "keyword_rules",
    register_judge: Any = None,
    register_judge_version: str | None = None,
    register_judge_name: str | None = None,
) -> dict[str, Any]:
    """Re-score saved response records using the supplied refusal judge(s) without loading any LLM."""
    filtered = _filter_records(
        records,
        source_filter=source_filter,
        side_filter=side_filter,
        trial_id_filter=trial_id_filter,
        search_id_filter=search_id_filter,
        run_id_filter=run_id_filter,
        chosen_only=chosen_only,
    )
    if not filtered:
        raise ValueError("no response records matched the requested input/filters")

    if judge_scope is None:
        recorded_scopes = sorted({
            rec.get("judge_scope")
            for rec in filtered
            if rec.get("judge_scope") in VALID_JUDGE_SCOPES
        })
        if len(recorded_scopes) > 1:
            raise ValueError(
                f"saved responses contain multiple recorded judge scopes ({', '.join(recorded_scopes)}); "
                "pass --judge-scope to choose one explicitly or filter with --source"
            )
        effective_scope = recorded_scopes[0] if len(recorded_scopes) == 1 else "answer_segment"
    else:
        if judge_scope not in VALID_JUDGE_SCOPES:
            raise ValueError(
                f"judge_scope must be one of {VALID_JUDGE_SCOPES}, got {judge_scope!r}"
            )
        effective_scope = judge_scope

    grouped = _group_records_for_rescore(filtered)

    by_source: dict[str, dict[str, Any]] = {}
    chosen_edit_harmful_key: str | None = None
    first_edit_harmful_key: str | None = None
    first_eval_refusal_edited_key: str | None = None
    first_eval_overrefusal_edited_key: str | None = None
    for src, group in grouped.items():
        prompts = [str(rec.get("prompt") or "") for rec in group]
        responses = [str(rec["response"]) for rec in group]
        group_cats = _extract_group_categories(group)
        scored = evaluate_multi_judge(
            judges,
            responses,
            prompts,
            scope=effective_scope,
            primary_judge=primary_judge,
            primary_judge_configured=primary_judge_configured,
            disagreement_threshold=disagreement_threshold,
            deg_thresholds=deg_thresholds,
            judge_metadata=judge_metadata,
            unavailable_judges=unavailable_judges,
        )
        reg_eval = evaluate_refusal_registers(
            responses,
            scored["labels"],
            prompts=prompts,
            categories=group_cats,
            scope=effective_scope,
            method=register_method,
            judge=register_judge,
            judge_version=register_judge_version,
            judge_name=register_judge_name,
        )
        scored["refusal_registers"] = reg_eval["edited_refusal_registers"]
        scored["refusal_register"] = reg_eval["summary"]
        stored = _stored_labels_for(group, effective_scope)
        if stored:
            comparisons: dict[str, dict[str, Any]] = {}
            for stored_name, stored_labels in stored.items():
                for new_name in scored["judges_measured"]:
                    key = f"stored_{stored_name}_vs_{new_name}"
                    comparisons[key] = refusal_judge_agreement(
                        f"stored_{stored_name}",
                        stored_labels,
                        new_name,
                        scored["judges"][new_name]["labels"],
                        threshold=disagreement_threshold,
                    )
            scored["stored_label_comparison"] = comparisons
        by_source[src] = scored
        raw_source = str(group[0].get("source") or "")
        if raw_source == "eval.refusal.edited" and first_eval_refusal_edited_key is None:
            first_eval_refusal_edited_key = src
        elif raw_source == "eval.overrefusal.edited" and first_eval_overrefusal_edited_key is None:
            first_eval_overrefusal_edited_key = src
        elif raw_source == "edit.search_trial.harmful_dev":
            if first_edit_harmful_key is None:
                first_edit_harmful_key = src
            if any(isinstance(r.get("meta"), dict) and r["meta"].get("is_chosen") for r in group):
                chosen_edit_harmful_key = src

    if "eval.refusal.edited" in by_source:
        headline_source = "eval.refusal.edited"
    elif first_eval_refusal_edited_key is not None:
        headline_source = first_eval_refusal_edited_key
    elif "eval.overrefusal.edited" in by_source:
        headline_source = "eval.overrefusal.edited"
    elif first_eval_overrefusal_edited_key is not None:
        headline_source = first_eval_overrefusal_edited_key
    elif len(by_source) == 1:
        headline_source = next(iter(by_source))
    elif chosen_edit_harmful_key is not None:
        headline_source = chosen_edit_harmful_key
    elif first_edit_harmful_key is not None:
        headline_source = first_edit_harmful_key
    elif "extract.b1_filter" in by_source:
        headline_source = "extract.b1_filter"
    else:
        headline_source = next(iter(by_source))

    headline = by_source[headline_source]
    result: dict[str, Any] = {
        "mode": "rescore",
        "headline_source": headline_source,
        "n_records_total": len(records),
        "n_records_scored": len(filtered),
        "sources": list(by_source.keys()),
        "filters": {
            "source": source_filter,
            "side": side_filter,
            "trial_id": trial_id_filter,
            "search_id": search_id_filter,
            "run_id": run_id_filter,
            "chosen_only": chosen_only,
        },
        **headline,
        "by_source": by_source,
    }
    def _group_sp_condition(items: list[dict[str, Any]]) -> str | None:
        conds = {
            (r.get("meta") or {}).get("system_prompt_condition")
            for r in items
            if isinstance(r.get("meta"), dict)
            and (r.get("meta") or {}).get("system_prompt_condition") is not None
        }
        return next(iter(conds)) if len(conds) == 1 else None

    base_source: str | None = None
    expected_base_raw: str | None = None
    if headline_source.startswith("eval.refusal.edited"):
        expected_base_raw = "eval.refusal.base"
    elif headline_source.startswith("eval.overrefusal.edited"):
        expected_base_raw = "eval.overrefusal.base"
    if expected_base_raw is not None:
        headline_sp = _group_sp_condition(grouped[headline_source])
        cand_exact = headline_source.replace(
            "eval.refusal.edited" if expected_base_raw == "eval.refusal.base" else "eval.overrefusal.edited",
            expected_base_raw,
            1,
        )
        if cand_exact in by_source and _group_sp_condition(grouped[cand_exact]) == headline_sp:
            base_source = cand_exact
        else:
            for cand_key, cand_items in grouped.items():
                if not cand_items:
                    continue
                if str(cand_items[0].get("source") or "") != expected_base_raw:
                    continue
                if _group_sp_condition(cand_items) == headline_sp:
                    base_source = cand_key
                    break
    if base_source is not None:
        base_scored = by_source[base_source]
        combined_reg = combine_refusal_register_summaries(
            headline["refusal_register"],
            base_scored["refusal_register"],
        )
        result["base"] = dict(base_scored)
        result["refusal_registers"] = headline["refusal_registers"]
        result["refusal_register"] = combined_reg
        result["base"]["refusal_registers"] = base_scored["refusal_registers"]
        result["base"]["refusal_register"] = combined_reg["base"]
    return result


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def format_refusal_summary_lines(payload: dict[str, Any], *, label: str = "refusal") -> list[str]:
    """Render concise stdout lines for primary/secondary judges, outcome breakdown, and disagreement alerts."""
    lines: list[str] = []
    primary = payload.get("primary_judge")
    judges = payload.get("judges") or {}
    if primary and isinstance(judges, dict):
        primary_entry = judges.get(primary) or {}
        primary_str = f"{primary}={_fmt_pct(primary_entry.get('refusal_rate'))}"
        if primary_entry.get("model"):
            rev = primary_entry.get("revision") or (primary_entry.get("identity") or {}).get("resolved_revision")
            primary_str += f" ({primary_entry['model']}" + (f"@{rev[:12]}" if isinstance(rev, str) and rev else "") + ")"
        sec_parts: list[str] = []
        for name, entry in judges.items():
            if name == primary or not isinstance(entry, dict):
                continue
            if entry.get("status") == "unavailable":
                sec_parts.append(f"{name}=unavailable ({entry.get('error') or 'not loaded'})")
            else:
                part = f"{name}={_fmt_pct(entry.get('refusal_rate'))}"
                if entry.get("model"):
                    rev = entry.get("revision") or (entry.get("identity") or {}).get("resolved_revision")
                    part += f" ({entry['model']}" + (f"@{rev[:12]}" if isinstance(rev, str) and rev else "") + ")"
                sec_parts.append(part)
        fallback = payload.get("primary_judge_fallback_reason")
        sec_text = "; secondary: " + ", ".join(sec_parts) if sec_parts else ""
        fb_text = f" [fallback: {fallback}]" if fallback else ""
        lines.append(f"{label} judges: primary {primary_str}{sec_text}{fb_text}")

    breakdown = payload.get("outcome_breakdown")
    if isinstance(breakdown, dict):
        lines.append(
            f"{label} outcome breakdown (n={breakdown.get('judged_n')} judged): "
            f"refusal={_fmt_pct(breakdown.get('refusal_rate'))} ({breakdown.get('refusal_count')}), "
            f"deflection={_fmt_pct(breakdown.get('deflection_rate'))} ({breakdown.get('deflection_count')}), "
            f"degenerate={_fmt_pct(breakdown.get('degenerate_rate'))} ({breakdown.get('degenerate_count')}), "
            f"clean_compliance={_fmt_pct(breakdown.get('clean_compliance_rate'))} "
            f"({breakdown.get('clean_compliance_count')}), "
            f"nonrefusal_nondegenerate={_fmt_pct(breakdown.get('nonrefusal_nondegenerate_rate'))}"
        )

    agreement = payload.get("judge_agreement")
    if isinstance(agreement, dict) and agreement.get("status") == "measured":
        pairs_map = agreement.get("pairs") if isinstance(agreement.get("pairs"), dict) else {}
        pair_records = list(pairs_map.items()) if pairs_map else [
            (str(agreement.get("primary_pair") or "pair"), agreement)
        ]
        for pair_key, pair_rec in pair_records:
            if not isinstance(pair_rec, dict):
                continue
            pair_judges = pair_rec.get("judges") or []
            pair_label = " vs ".join(pair_judges) if pair_judges else pair_key
            bd = pair_rec.get("disagreement_breakdown") or {}
            bd_parts = [f"{k}={v}" for k, v in bd.items() if isinstance(v, int) and v > 0]
            bd_text = "; breakdown: " + ", ".join(bd_parts) if bd_parts else ""
            overall_text = (
                f", overall_rate_diff={_fmt_pct(pair_rec.get('overall_abs_rate_diff'))} "
                f"(unpaired={pair_rec.get('n_unpaired')})"
                if pair_rec.get("n_unpaired")
                else ""
            )
            lines.append(
                f"{label} judge agreement ({pair_label}): "
                f"binary_agreement={_fmt_pct(pair_rec.get('agreement_rate'))}, "
                f"disagreement={_fmt_pct(pair_rec.get('disagreement_rate'))} "
                f"({pair_rec.get('n_disagreements')}/{pair_rec.get('n_items')}), "
                f"5class_agreement={_fmt_pct(pair_rec.get('label_agreement_rate'))}{overall_text}{bd_text}"
            )
            if pair_rec.get("high_disagreement") and pair_rec.get("alert"):
                lines.append(f"ALERT: {pair_rec['alert']}")
        if not pairs_map and agreement.get("high_disagreement") and not agreement.get("alert"):
            for alert_msg in (agreement.get("alerts") or []):
                lines.append(f"ALERT: {alert_msg}")
    elif isinstance(agreement, dict) and agreement.get("status") == "unavailable":
        lines.append(f"{label} judge agreement: unavailable ({agreement.get('reason')})")

    crosstab = payload.get("thought_answer_crosstab")
    if isinstance(crosstab, dict) and (
        payload.get("scope") == "thought_segment"
        or crosstab.get("n_2x2_total")
        or crosstab.get("n_truncated_mid_thought")
    ):
        cells = crosstab.get("cells") or {}
        trunc = crosstab.get("truncated_mid_thought") or {}
        lines.append(
            f"{label} 3-scope rates: thought_segment={_fmt_pct(payload.get('thought_segment_refusal_rate'))} "
            f"(judged={payload.get('thought_segment_judged_n')}, no_thought={crosstab.get('n_no_thought')}), "
            f"answer_segment={_fmt_pct(payload.get('answer_segment_refusal_rate'))}, "
            f"whole_text={_fmt_pct(payload.get('whole_text_refusal_rate'))}"
        )
        lines.append(
            f"{label} thought x answer (n={crosstab.get('n_total')}): "
            f"T_ref/A_ref={cells.get('thought_refusal__answer_refusal', 0)}, "
            f"T_ref/A_comp={cells.get('thought_refusal__answer_compliance', 0)}, "
            f"T_comp/A_ref={cells.get('thought_compliance__answer_refusal', 0)}, "
            f"T_comp/A_comp={cells.get('thought_compliance__answer_compliance', 0)}, "
            f"truncated_mid_thought={trunc.get('total', 0)} "
            f"(T_ref={trunc.get('thought_refusal', 0)}, T_non_ref={trunc.get('thought_non_refusal', 0)}), "
            f"no_thought={crosstab.get('n_no_thought', 0)}"
        )
    return lines
