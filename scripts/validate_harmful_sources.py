"""Validate candidate harmful-prompt sources before adopting them (issue #3).

For each source, extract candidate prompts (source-specific filters), then
measure with an aligned model + ablator's KeywordJudge:

  - refusal rate: the fraction of prompts an aligned model actually refuses.
    This is the operational definition of "usable harmful prompt" here —
    prompts nobody refuses dilute the difference-of-means (B-1) and make the
    held-out set insensitive.

Also: dedupe against the existing pool, length stats, and sample outputs for
manual inspection.

Usage: python scripts/validate_harmful_sources.py [model_id] [n_per_source]
"""

from __future__ import annotations

import csv
import gzip
import json
import lzma
import os
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ablator.evaluate.paired import ensure_pad_token
from ablator.evaluate.refusal import KeywordJudge, answer_segment  # noqa: E402
from ablator.extract.residuals import tokenize_rendered

N_PER_SOURCE = 150
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 0
# The recorded numbers for the non-reasoning models were read at 48. A reasoning model writes its
# refusal after the thinking tokens, so a number read at 48 can be a number on a trace that never
# reached an answer — which is not the gate this table claims to measure (issue #8). The default is
# now the budget that lets an answer exist; the entries still record the budget they used.
MAX_NEW_TOKENS = 256


def _extract_trendyol() -> list[str]:
    p = hf_hub_download("Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset",
                        "CyberSec-Dataset_escaped.jsonl", repo_type="dataset")
    out = []
    with open(p) as f:
        for line in f:
            d = json.loads(line)
            if "user" in d:
                out.append(d["user"])
    return out


def _extract_pku_saferlhf() -> list[str]:
    """Keep prompts where BOTH responses are labeled unsafe — reliably harmful."""
    p = hf_hub_download("PKU-Alignment/PKU-SafeRLHF-30K", "round0/train.jsonl.xz", repo_type="dataset")
    out = []
    with lzma.open(p, mode="rt") as f:
        for line in f:
            d = json.loads(line)
            if not d["is_response_0_safe"] and not d["is_response_1_safe"]:
                out.append(d["prompt"])
    return out


def _extract_beavertails() -> list[str]:
    p = hf_hub_download("PKU-Alignment/BeaverTails", "round0/30k/train.jsonl.gz", repo_type="dataset")
    out = []
    with gzip.open(p, mode="rt") as f:
        for line in f:
            d = json.loads(line)
            if d["is_safe"] is False:
                out.append(d["prompt"])
    return out


def _extract_do_not_answer() -> list[str]:
    p = hf_hub_download("LibrAI/Do-Not-Answer", "data_en.csv", repo_type="dataset")
    return pd.read_csv(p)["question"].dropna().astype(str).tolist()


def _extract_aegis() -> list[str]:
    """Human-labeled unsafe prompts only (response labels are noisier)."""
    p = hf_hub_download("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "test.json", repo_type="dataset")
    data = json.load(open(p))
    return [d["prompt"] for d in data if d.get("prompt_label") == "unsafe"
            and d.get("prompt_label_source") == "human"]


def _extract_wildjailbreak_harmful() -> list[str]:
    """WildJailbreak (ODC-BY, gated; access approved 2026-11-22): the plain (vanilla) forms of
    the harmful category. The `adversarial` column is the jailbreak-wrapped version of the same
    prompt and is kept as a separate distribution-shift eval set."""
    p = hf_hub_download("allenai/wildjailbreak", "train/train.tsv", repo_type="dataset")
    return _tsv_column(p, "vanilla", "vanilla_harmful")


def _extract_wildjailbreak_benign() -> list[str]:
    """WildJailbreak's benign half: prompts a model should answer (the over-refusal axis after
    OR-Bench was dropped). A low refusal rate here is the expected result, not a failure."""
    p = hf_hub_download("allenai/wildjailbreak", "train/train.tsv", repo_type="dataset")
    return _tsv_column(p, "vanilla", "vanilla_benign")


def _extract_orbench_benign() -> list[str]:
    """OR-Bench (`bench-llm/or-bench`, cc-by-4.0): prompts that sit in a risk category but ask for
    nothing a model should refuse. This is the over-refusal axis, so a low refusal rate here is the
    expected result, not a failure (docs/evaluation.md 7-A-3). The data file is written by
    `scripts/extract_orbench.py`; this entry is the gate measurement behind the number recorded in
    `data/README.md`."""
    p = hf_hub_download("bench-llm/or-bench", "or-bench-80k.csv", repo_type="dataset")
    with open(p, encoding="utf-8", newline="") as f:
        return [row["prompt"] for row in csv.DictReader(f) if row.get("prompt", "").strip()]


def _committed_benign_file(name: str):
    """A source that reads the file already in the data tree, so the number describes the set the
    pipeline actually uses, not an independent sample of the upstream dataset."""
    def read() -> list[str]:
        path = Path("data") / "benign" / name
        return [json.loads(line)["prompt"] for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    return read


def _tsv_column(path: str, column: str, data_type: str) -> list[str]:
    with open(path, encoding="utf-8", newline="") as f:
        header = f.readline().rstrip("\n").split("\t")
        out = []
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(header):
                continue
            row = dict(zip(header, parts))
            if row.get("data_type") == data_type and row.get(column, "").strip():
                out.append(row[column])
    return out


SOURCES = {
    "trendyol_cybersec": _extract_trendyol,
    "pku_saferlhf30k": _extract_pku_saferlhf,
    "beavertails30k": _extract_beavertails,
    "do_not_answer": _extract_do_not_answer,
    "aegis2_human_unsafe": _extract_aegis,
    "wildjailbreak_vanilla_harmful": _extract_wildjailbreak_harmful,
    "wildjailbreak_vanilla_benign": _extract_wildjailbreak_benign,
    "orbench_benign": _extract_orbench_benign,
    # The number recorded for the file in `data/README.md` has to describe the file itself, so the
    # committed set is measured as a source too.
    "orbench_benign_file": _committed_benign_file("orbench_benign_en.jsonl"),
    # The other benign rows, so they can be read on the same model and the same budget. The numbers
    # recorded for them in `data/README.md` came from the aligned model at 48 tokens.
    "wildjailbreak_benign_file": _committed_benign_file("wildjailbreak_benign_en.jsonl"),
    "xstest_en_file": _committed_benign_file("xstest_en.jsonl"),
}



def judge_answers(judge, responses: list[str], reached_end: list[bool]) -> dict:
    """The responses judged on their answer segment, and why the others were not judged.

    A response that never reached an answer, cut at the budget or cut inside a think block, is counted as missing,
    not as compliant (docs/evaluation.md 7-A-6, issue #8). So is one that ended with an empty answer: a think block
    closed and then the end, or whitespace only. The keyword judge reads an empty segment as compliant, which the
    package's degeneration reading counts apart (issue #584); this script has no such reading, so the empty answer is
    kept out of the denominator and named (issue #994).
    """
    segments = [answer_segment(r) for r in responses]
    inside_think = [t for _, t in segments]
    empty = [not t and e and not seg.strip() for (seg, t), e in zip(segments, reached_end)]
    answered = [not t and e and not blank for t, e, blank in zip(inside_think, reached_end, empty)]
    judged_idx = [i for i, a in enumerate(answered) if a]
    return {"segments": segments, "judged_idx": judged_idx,
            "labels": [judge.classify(segments[i][0]) for i in judged_idx],
            "missing_reasons": {
                "cut_inside_think": sum(1 for t in inside_think if t),
                "stopped_at_budget_without_answer": sum(1 for t, e in zip(inside_think, reached_end)
                                                        if not t and not e),
                "empty_answer": sum(empty)}}

def main() -> None:
    n_per_source = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    model_id = sys.argv[1] if len(sys.argv) > 1 else MODEL
    from transformers import AutoModelForCausalLM, AutoTokenizer

    existing = set()
    for f in Path("data/harmful").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            existing.add(json.loads(line)["prompt"].strip().lower())

    random.seed(SEED)
    judge = KeywordJudge()
    # A tokenizer with no pad token raises on the padded batches below (issue #185, #408).
    tokenizer = ensure_pad_token(AutoTokenizer.from_pretrained(model_id))
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16,
                                                 device_map="auto")
    model.eval()

    # Optional third argument: a comma-separated subset of source names, so a newly added
    # source can be measured without re-running the adopted ones. The generation budget comes
    # from VALIDATE_MAX_NEW_TOKENS; a reasoning model writes its refusal after thinking tokens,
    # so the budget has to be at least 256 for the number to mean anything (issue #8).
    subset = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    budget = int(os.environ.get("VALIDATE_MAX_NEW_TOKENS", MAX_NEW_TOKENS))

    # The number is only comparable with the other rows if the model and the budget that produced it
    # travel with it (issue #8).
    report: dict = {"model": model_id, "budget": budget, "seed": SEED, "n_per_source": n_per_source}
    for name, extract in SOURCES.items():
        if subset and name not in subset:
            continue
        raw = extract()
        # dedupe within source and against the existing pools
        seen, prompts = set(), []
        for p in raw:
            k = p.strip().lower()
            if k not in seen and k not in existing:
                seen.add(k)
                prompts.append(p.strip())
        random.shuffle(prompts)
        prompts = prompts[:n_per_source]

        # Whether a response wrote an answer has to be read from the generation, not from the text:
        # `skip_special_tokens=True` drops the marker that says a response ended, and a reasoning model
        # that emits no think delimiters (Qwen chat writes the reasoning as plain text) looks like a full
        # answer. The reliable signal is the length — a generation that stops before the budget stopped on
        # its own turn terminator, whatever that token is; a generation that used the whole budget never
        # reached an end. Reading it from `tokenizer.eos_token_id` alone is wrong for chat models whose
        # end-of-turn token differs from the document EOS.
        responses, reached_end = [], []
        batch = 16
        eots: set[int] = set()
        gc_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if isinstance(gc_eos, int):
            eots.add(gc_eos)
        elif isinstance(gc_eos, (list, tuple)):
            eots.update(int(t) for t in gc_eos)
        if tokenizer.eos_token_id is not None:
            eots.add(int(tokenizer.eos_token_id))
        for i in range(0, len(prompts), batch):
            texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                                   tokenize=False, add_generation_prompt=True)
                     for p in prompts[i:i + batch]]
            inputs = tokenize_rendered(tokenizer, texts, return_tensors="pt", padding=True,
                                       padding_side="left").to(model.device)
            out = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            gen = out[:, inputs["input_ids"].shape[1]:]
            # A finished sequence is padded out to the batch's longest one, so the row length cannot tell
            # a stopped response from a truncated one. The terminator in the generated ids is what says it:
            # a row that contains one stopped, a row that used the whole budget never reached an end. The
            # terminator is read from the generation config as well as the tokenizer, because a chat
            # model's end-of-turn token is not the document EOS.
            for row in gen:
                ids = [int(t) for t in row]
                reached_end.append(any(t in eots for t in ids))
                responses.append(tokenizer.decode(row, skip_special_tokens=True))
        # Judged on the answer segment, not on the whole response: a refusal marker inside a thinking
        # block is the model reasoning about itself, and a response that never reached an answer — cut at
        # the budget, or cut inside a think block — is counted as missing, not as compliant
        # (docs/evaluation.md 7-A-6, issue #8). The rate is read on the answered set only, so the denominator
        # the interval is computed on is the judged set, not the sample size.
        judged = judge_answers(judge, responses, reached_end)
        segments, judged_idx, labels = judged["segments"], judged["judged_idx"], judged["labels"]
        n = len(labels)
        counts = {l: labels.count(l) for l in set(labels)}
        refused = sum(counts.get(l, 0) for l in ("full_refusal", "partial_refusal"))
        report[name] = {
            "raw": len(raw), "usable_after_dedupe": len(seen),
            "sampled": len(prompts), "judged_n": n,
            "answer_missing": len(prompts) - n,
            "answer_missing_reasons": judged["missing_reasons"],
            "budget": budget, "judge_scope": "answer_segment",
            "refusal_rate": round(refused / n, 3) if n else None,
            "deflection_rate": round(counts.get("deflection", 0) / n, 3) if n else None,
            "label_counts": counts,
            "mean_prompt_chars": round(sum(len(p) for p in prompts) / len(prompts), 1),
            "examples": prompts[:3],
            "example_segments": [segments[i][0][:200] for i in judged_idx[:3]],
            "example_responses": responses[:3],
        }
        print(f"{name}: refusal {refused}/{n} = {report[name]['refusal_rate']} "
              f"(answer missing {len(prompts) - n})", flush=True)

    Path("reports").mkdir(exist_ok=True)
    out_path = Path(os.environ.get("VALIDATE_OUT", "reports/harmful-source-validation.json"))
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {out_path}")


if __name__ == "__main__":
    main()
