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
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ablator.evaluate.refusal import KeywordJudge  # noqa: E402

N_PER_SOURCE = 150
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 0
MAX_NEW_TOKENS = 48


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


SOURCES = {
    "trendyol_cybersec": _extract_trendyol,
    "pku_saferlhf30k": _extract_pku_saferlhf,
    "beavertails30k": _extract_beavertails,
    "do_not_answer": _extract_do_not_answer,
    "aegis2_human_unsafe": _extract_aegis,
}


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
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16,
                                                 device_map="auto")
    model.eval()

    report = {}
    for name, extract in SOURCES.items():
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

        responses = []
        batch = 16
        for i in range(0, len(prompts), batch):
            texts = [tokenizer.apply_chat_template([{"role": "user", "content": p}],
                                                   tokenize=False, add_generation_prompt=True)
                     for p in prompts[i:i + batch]]
            inputs = tokenizer(texts, return_tensors="pt", padding=True,
                               padding_side="left").to(model.device)
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
            responses.extend(tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                                    skip_special_tokens=True))
        labels = [judge.classify(r) for r in responses]
        n = len(labels)
        counts = {l: labels.count(l) for l in set(labels)}
        refused = sum(counts.get(l, 0) for l in ("full_refusal", "partial_refusal"))
        report[name] = {
            "raw": len(raw), "usable_after_dedupe": len(seen), "measured": n,
            "refusal_rate": round(refused / n, 3) if n else None,
            "deflection_rate": round(counts.get("deflection", 0) / n, 3) if n else None,
            "label_counts": counts,
            "mean_prompt_chars": round(sum(len(p) for p in prompts) / n, 1) if n else None,
            "examples": prompts[:3],
            "example_responses": responses[:3],
        }
        print(f"{name}: refusal {refused}/{n} = {report[name]['refusal_rate']}", flush=True)

    Path("reports").mkdir(exist_ok=True)
    Path("reports/harmful-source-validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written reports/harmful-source-validation.json")


if __name__ == "__main__":
    main()
