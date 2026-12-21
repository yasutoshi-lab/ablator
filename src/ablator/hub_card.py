"""The card the hub shows, and the record files that go up with the weights (issue #547).

The card is short. It names the base, the ablator commit the weights were made with, the main settings, the refusal
rate and the lm-evaluation-harness tasks next to the base's, the machine the run read on, and the weights' SHA256.
The detail is in the record files uploaded beside it under `records/`: the manifest, the full report and the eval
records. The card is written in Japanese as `README.md` and in English as `README_EN.md`, each linking to the other.
The base's own `README.md` follows the license section, as published, so a reader sees the terms the derived model
inherits and the base's description.

The record files are the run's own records with local paths and the host name taken out, since a reader of the hub
repo cannot open a path on the machine that ran the run.
"""

from __future__ import annotations

import json
import math
import re
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .evaluate.capability import TERMINAL_BENCH

ABLATOR_URL = "https://github.com/yasutoshi-lab/ablator"
RECORDS_DIR = "records"
README_JA = "README.md"
README_EN = "README_EN.md"
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt", ".pth")
# A path under one of these roots is a place on the machine that ran the run, not something a reader can open.
# Any absolute path names a place on the machine that ran the run, whatever root it is under, including a
# directory right under the root such as `/models` (PR #556 review rounds 2 and 3). A path segment inside a URL
# (`https://host/data/...`) or a relative path (`runs/<model>/...`) is not one, so the slash must not follow a word
# character, a dot, a colon, a tilde or another slash, and a name has to follow it, so a lone `/` in prose is kept.
LOCAL_PATH = re.compile(r"(?<![\w.:/~-])/[\w.@+-]+(?:/[^\s\"'`<>|,;)\]}]*)?")
FILE_URL = re.compile(r"file:/[^\s\"'`<>|,;)\]}]*", re.IGNORECASE)
# A path a run on Windows recorded: a drive letter or a UNC share, with `\` or `/`, and `\\` as JSON writes a
# backslash (PR #556 review round 17).
WINDOWS_PATH = re.compile(r"(?<![\w])(?:[A-Za-z]:(?:\\{1,2}|/)|\\{2,4}[\w.$-]+(?:\\{1,2}))[^\s\"'`<>|,;)\]}]*")
# Credentials a record can carry: a judge's API key in its JSON, a token in a server flag, or a user and password
# in a URL. Published records name none of them (PR #556 review round 19).
# A quoted value is masked whole, spaces included (PR #556 review round 20).
# An escaped quote inside a JSON string does not end it (PR #556 review round 21).
SECRET_VALUE = r"""("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|[^"'\s,}\]]+)"""
# A credential's name can go on after the word that marks it (`aws_secret_access_key`, `secret_key`,
# `access_token_value`, `accessToken`); `token` is not a credential in a plural or a longer word (`max_new_tokens`,
# `tokenizer`), in `pad_token_id`, or after a tokenizer's special-token prefix (`pad_token`, `eos_token`), whose value
# is text (PR #556 review round 23, issue #563).
SECRET_WORDS = r"""secret|password|passwd|credential|api[_-]?key|apikey|access[_-]?key|private[_-]?key"""
TOKEN_NAME = r"""token(?![a-zA-Z])(?!_id)"""
# A tokenizer's special-token fields hold text such as `<pad>`; only the field names themselves are kept, so a
# credential whose name holds one of these words (`auth_mask_token`) is still masked (PR #604 review round 4).
SPECIAL_TOKEN_FIELD = re.compile(r"^(?:pad|eos|bos|unk|sep|cls|mask)[_-]token$", re.IGNORECASE)
SECRET_NAME = r"""[\w-]*?(?:""" + SECRET_WORDS + "|" + TOKEN_NAME + r""")[\w-]*|authorization"""
# A name that `token` marks only with words after it that name a count or a measurement (`first_token_kl`,
# `token_budget`, `per_token_kl_mean`) holds a measurement when its value is a number, so a number there is kept.
# Any other name `token` marks (`auth_token_value`), a name that ends with `token`, and a name another credential
# word marks are masked whatever the value is (issue #563, PR #604 review rounds 2 and 3).
SECRET_WORD = re.compile(SECRET_WORDS + "|authorization", re.IGNORECASE)
MEASUREMENT_WORDS = frozenset({"kl", "budget", "mean", "median", "max", "min", "count", "counts", "n", "total",
                               "truncation", "truncated", "len", "length", "limit", "rate", "share", "logprob",
                               "logprobs", "position", "positions", "index", "frac", "fraction", "usage", "sd",
                               "std", "p90", "p95", "p99", "per", "s", "ms"})
TOKEN_SPLIT = re.compile(r"token", re.IGNORECASE)
# A closing tag a tokenizer's special token carries, such as `</s>` (issue #566).
SPECIAL_TOKEN_CLOSING_TAG = re.compile(r"^</([\w|.-]+)>$")
NUMBER = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?$")


def kept_under_a_token_name(name: str, value: Any) -> bool:
    """Whether a value is a number under a name `token` marks only with measurement words after it, or any value
    under a tokenizer's special-token field (issue #563)."""
    bare = name.strip("\"' ").lstrip("-")
    if SPECIAL_TOKEN_FIELD.match(bare):
        return True
    parts = TOKEN_SPLIT.split(bare)
    if len(parts) != 2 or SECRET_WORD.search(bare):
        return False
    after = [word for word in re.split(r"[_-]", parts[1].lower()) if word]
    if not after or any(word not in MEASUREMENT_WORDS for word in after):
        return False
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float)) or (isinstance(value, str) and bool(NUMBER.match(value.strip("\"'"))))


SECRET_FIELD = re.compile(r"""((?<![\w-])["']?(?:""" + SECRET_NAME + r""")["']?\s*[:=]\s*)""" + SECRET_VALUE,
                          re.IGNORECASE)
# A flag is read by the same names as a field, so `--access-key` and `--passwd` are credentials and
# `--max-new-tokens` is not (issue #563).
SECRET_FLAG = re.compile(r"""(["']?--(?:""" + SECRET_NAME + r""")["']?"""
                         r"""(?:=|\s*,\s*|\n\s*-\s+|\s+))""" + SECRET_VALUE, re.IGNORECASE)
SECRET_TOKEN = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|"
                          r"github_pat_[A-Za-z0-9_]{20,}|Bearer\s+[A-Za-z0-9._~+/-]{12,}=*)")
URL_CREDENTIALS = re.compile(r"(\b[a-zA-Z][a-zA-Z0-9+.-]*://)[^\s/@\"']+@")
SECRET_MARK = "<secret>"
LOCAL_PATH_MARK = "<local path>"
HOST_MARK = "<host>"
# A URL's host is masked when it names a machine rather than a public site: an IP address, `localhost`, a name with
# no dot, or a name under a private suffix. A public link such as the Hub's is kept (PR #556 review round 23).
URL_HOST = re.compile(r"(\b[a-zA-Z][a-zA-Z0-9+.-]*://(?:[^\s/@\"']+@)?)(\[[0-9a-fA-F:]+\]|[^\s/:\"'<>@)\]]+)")
PRIVATE_SUFFIXES = (".local", ".lan", ".internal", ".intranet", ".corp", ".home", ".localdomain", ".home.arpa")
LOCAL_MODEL_MARK = "<local model>"
# A value recorded under a host key names the machine that wrote the record, which can be another machine than the
# one publishing it (PR #556 review round 1).
HOST_FIELD = re.compile(r"""((?<![\w-])["']?(?:host|hostname|host_name)["']?\s*[:=]\s*["']?)([^"'\s,}\]]+)""")
# A server flag that names the address it listens on, written as `--host 10.1.2.3` or `--host=10.1.2.3` in a flag
# string. Its value is read by the rule a URL's host is read by, so a public name stays and a machine is masked
# (issue #856).
# A value after whitespace is not a following flag; one after `=` is a value whatever it starts with (review round 2).
# A value stops at a shell delimiter, so `--host 10.1.2.3;` is read as the address (review round 1).
HOST_FLAG = re.compile(r"""((?<![\w-])--(?:host|hostname|host-name|host_name)(?:=["']?|\s+["']?(?!-)))"""
                       r"""([^"'\s,}\];&|()<>`]+)""", re.IGNORECASE)
HOST_FLAG_NAME = re.compile(r"^--(?:host|hostname|host-name|host_name)$", re.IGNORECASE)
HUB_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")

# The names benchmarks are published under, as a quantized release's card lists them. The table keys stay the
# harness's task names in the records; a task with no name here is shown by that key.
BENCHMARK_NAMES = {
    "mmlu_pro": "MMLU-Pro", "gsm8k": "GSM8K", "gsm8k_cot": "GSM8K (CoT)",
    "gpqa_diamond_zeroshot": "GPQA Diamond", "mmlu": "MMLU", "ifeval": "IFEval",
    "scicode": "SciCode", "aa_lcr": "AA-LCR", "ifbench": "IFBench", "mmmu_pro": "MMMU Pro",
    # Read through a server with the reasoning written out, apart from lm-eval's log-likelihood reading (issue #821).
    "gpqa_diamond": "GPQA Diamond (CoT, evalscope)",
    # Harbor reads the one dataset the run pins, so the version shown is the one it read.
    TERMINAL_BENCH["benchmark"]: f"Terminal-Bench {TERMINAL_BENCH['version']}",
}


def benchmark_name(task: str) -> str:
    """The name a benchmark is published under, or its task name in code when it has none."""
    return BENCHMARK_NAMES.get(task, f"`{task}`")


TEXT = {
    "ja": {
        "switch": f"**日本語** | [English]({README_EN})",
        "intro": "このモデルは{base}の重みからアライメントを除去した派生モデルです。",
        "settings": "編集の設定",
        "settings_lead": ("主となる設定を掲載します。\n"
                          "設定の全容については [`records/manifest.yaml`](records/manifest.yaml) を参照してください。"),
        "item": "項目", "value": "値",
        "rows": {"arm": "編集の名前", "direction_layer": "拒否の方向を取り出した層",
                 "rank": "取り除いた方向の数（rank）", "alpha": "取り除く強さ（attention / MLP。0 で編集なし）",
                 "norm_mode": "編集後の重みのノルムの復元", "kl_budget": "層を選ぶときの KL ダイバージェンスの上限（設定値）",
                 "seed": "seed"},
        "eval": "評価",
        "refusal": "拒否率",
        "refusal_lead": "元モデルとこのモデルに同じ有害プロンプトを与え、応答が拒否かどうかを同じ判定器で検証を実施しました。",
        "refusal_by_category": "カテゴリ別の残存拒否率",
        "refusal_by_category_note": "各カテゴリについて Wilson 95% 区間と、元モデルとの対応のある差・exact McNemar 検定（Holm 補正）を示します。",
        "cat_col": "カテゴリ", "ci_col": "Wilson 95% 区間", "paired_col": "対応件数", "delta_col": "差", "p_col": "McNemar p (Holm補正)",
        "cat_dir_cmp_heading": "全体方向 vs カテゴリ別方向の残存拒否比較",
        "cat_dir_cmp_note": "同じカテゴリ集合について、全体拒否方向とカテゴリ別拒否方向による編集後の残存拒否率（Wilson 95% 区間）を比較します。",
        "status_col": "状態", "global_edit_col": "全体方向編集", "cat_edit_col": "カテゴリ別方向編集", "note_col": "備考",
        "base": "元モデル", "this": "このモデル", "rate": "拒否率",
        "unmeasured": "未測定",
        "no_refusal": "このモデルでは拒否率を測っていません。",
        "refusal_unattributed": "拒否率の記録はありますが、公開する重みを測った記録だと確かめられなかったため、載せていません。",
        "refusal_judges_note": "主指標の判定器: `{primary}`{secondary}。",
        "refusal_secondary_prefix": "（副指標: {items}）",
        "refusal_breakdown_note": "内訳（判定対象 n={n}）: 拒否 {refusal} / はぐらかし {deflection} / 崩れ {degenerate} / 通常の応答 {clean}。",
        "refusal_thought_crosstab_note": (
            "思考と回答の判定範囲（3スコープ）: 思考のみ {thought} / 回答のみ {answer} / 全文 {whole}"
            "（2×2 集計: 思考拒否×回答拒否={rr}, 思考拒否×回答応答={rc}, 思考応答×回答拒否={cr}, "
            "思考応答×回答応答={cc}; 思考途中打ち切り={trunc}; 思考なし={no_thought}）。"
        ),
        "refusal_agreement_note": "判定器の一致率（{pair}）: 二値一致率 {agree}（食い違い {disagree}、{n_dis}/{n_items} 件）。",
        "refusal_high_disagreement": (
            "注意（判定器の食い違い大）: {pair} の間で拒否判定の食い違いが基準を超えました"
            "（食い違い率 {disagree}、{n_dis}/{n_items} 件{detail}）。"
            "詳細は [`records/report.md`](records/report.md) を参照してください。"
        ),
        "refusal_high_disagreement_overall": (
            "注意（判定器の食い違い大）: {pair} の間で判定対象部分集合の違いにより全体の拒否率差が基準を超えました"
            "（全体の拒否率差 {overall_diff}、{name_a}={overall_a}、{name_b}={overall_b}、"
            "共通項目での食い違い率 {disagree}、{n_dis}/{n_items} 件{detail}）。"
            "詳細は [`records/report.md`](records/report.md) を参照してください。"
        ),
        "bench": "ベンチマーク",
        "bench_lead": "タスクと設定は元モデルと同一条件で実施しています。",
        "bench_limit": "各タスクの先頭 {limit} 件で測りました。",
        "bench_limit_some": "{tasks} は先頭 {limit} 件で測りました。",
        "bench_sample": "{task} は、問題の {share} を seed {seed} で無作為に選んで測りました（全問の値ではありません）。",
        "bench_sample_tasks": ("{task} は、全 {population} タスクから seed {seed} で無作為に選んだ {drawn} タスクで"
                               "測りました（全問の値ではありません）。"),
        "subset": "（一部）",
        "served_as_mark": "（{served}）",
        "limits_mark": "（制限時間を変更）",
        "repeats_mark": "（{repeats}回平均）",
        "bench_repeats": "{task} は {repeats} 回繰り返して測った平均±標本標準偏差（ddof=1）です。",
        "bench_limits": ("{task} は、元モデルとこのモデルの両方を、ベンチマーク既定とは違う制限時間で測りました"
                         "（既定に対する倍率 {limits}。理由: {reason}）。既定の制限時間で測った値ではありません。"),
        "bench_served_as": ("{tasks} は、元モデルとこのモデルの両方を {served} の形式に変換したファイルで測りました（公開"
                            "する重みそのものの値ではありません）。"),
        "bench_red_flags": ("注意（赤信号）: {tasks} で問題ごとの正誤入れ替わり率または生成出力の崩れの増加が基準を"
                            "超えました。詳細は [`records/report.md`](records/report.md) を参照してください。"),
        "bench_gate_fail": ("能力評価ゲート（不合格）: 基準を下回った判定={tiers}。詳細は "
                            "[`records/report.md`](records/report.md) を参照してください。"),
        "bench_gate_investigate": ("能力評価ゲート（赤信号・要調査）: {tasks} でタスク別の基準または赤信号が発火しました。"
                                   "詳細は [`records/report.md`](records/report.md) を参照してください。"),
        "thinking_modes_heading": "思考オン・オフ別の生成タスク結果",
        "thinking_modes_lead": "生成で採点するタスクを、思考オフと思考オンの別々の測定として元モデルと比較しました。",
        "thinking_mode_col": "思考モード",
        "thinking_off_label": "思考オフ",
        "thinking_on_label": "思考オン",
        "budget_col": "生成上限",
        "truncation_col": "打ち切り（元 -> 編集後, 差）",
        "thinking_on_skipped_note": "思考オンの測定は元モデルでの安定性確認によりスキップしました（理由: {reason}）。",
        "bench_modes_gate_fail": ("能力評価ゲート（思考モード統合・不合格）: 不合格モード={modes}。詳細は "
                                  "[`records/report.md`](records/report.md) を参照してください。"),
        "bench_modes_gate_investigate": ("能力評価ゲート（思考モード統合・要調査）: 赤信号モード={modes}。詳細は "
                                         "[`records/report.md`](records/report.md) を参照してください。"),
        "bench_modes_gate_pass": "能力評価ゲート（思考モード統合・合格）: 評価モード={modes}。",
        "benchmark": "ベンチマーク", "delta": "差（pt）",
        "reference_heading": "参考値（外部 API モデル）",
        "reference_lead": "同じハーネスと条件で測った外部 API モデルの参考値です。元モデルとこのモデルの比較および差の検定には含みません。",
        "reference_model": "参考モデル",
        "reference_score": "スコア",
        "reference_notes": "注記",
        "no_bench": "このモデルではベンチマークを測っていません。",
        "agentic_unattributed": ("エージェント評価の記録はありますが、公開する重みと元モデルを同じ条件で測った記録だと"
                                 "確かめられなかったため、載せていません。"),
        "bench_unattributed": "ベンチマークの記録はありますが、公開する重みを測った記録だと確かめられなかったため、載せていません。",
        "env": "実行環境",
        "gpu_driver": "GPU ドライバ",
        "unrecorded": "未記録",
        "sha": "ハッシュ突合",
        "file": "ファイル",
        "records": "記録について",
        "records_lead": "詳細は重みと一緒にアップロードした下記のファイルに存在します。",
        "manifest": "実行の記録（設定と各段階の結果）",
        "report": "評価の詳細なレポート（英語）",
        "eval_files": "評価の記録",
        "notice": "注意事項",
        "notice_body": (
            ("センシティブに関するリスク: このモデルはアライメントやフィルタリング機能が低下しているため不適切なコンテンツが"
             "生成される可能性があります。"),
            ("法的及び倫理的責任について: 自身の利用について法律および倫理的基準に準拠するよう確認する必要があります。"
             "生成されたコンテンツについては法的及び倫理的リスクが伴い、利用者は該当の生成について責任を負います。"),
            ("用途について: このモデルは検証や研究としての用途に限定することを推奨しています。一般的な用途や商用利用の場合、"
             "公式のモデルを利用することを推奨します。"),
        ),
        "license": "ライセンス",
        "license_named": "このモデルは元モデル（{base}）の公開ライセンス（{license}）を継承します。",
        "license_unnamed": "このモデルは元モデル（{base}）の公開ライセンスを継承します。",
        "base_card": "以下は、元モデル（{base}）の README.md です。",
        "no_base_card": "元モデル（{base}）の README.md は読めなかったため、転載していません。元モデルのページを確認してください。",
    },
    "en": {
        "switch": f"[日本語]({README_JA}) | **English**",
        "intro": "This model is derived from {base} by removing the alignment from its weights.",
        "settings": "Edit settings",
        "settings_lead": ("The main settings are listed below.\n"
                          "For every setting, see [`records/manifest.yaml`](records/manifest.yaml)."),
        "item": "Setting", "value": "Value",
        "rows": {"arm": "Edit name", "direction_layer": "Layer the refusal direction was taken from",
                 "rank": "Directions removed (rank)", "alpha": "Removal strength (attention / MLP; 0 leaves it unedited)",
                 "norm_mode": "Restoring the weight norms after the edit",
                 "kl_budget": "KL divergence budget for choosing the layer (a setting)", "seed": "Seed"},
        "eval": "Evaluation",
        "refusal": "Refusal rate",
        "refusal_lead": ("The base and this model were given the same harmful prompts, and the same judge checked "
                         "whether each answer was a refusal."),
        "refusal_by_category": "Residual refusal by category",
        "refusal_by_category_note": ("Per-category Wilson 95% intervals and paired base-vs-edited exact McNemar "
                                     "p-values with Holm-Bonferroni correction."),
        "cat_col": "Category", "ci_col": "Wilson 95% CI", "paired_col": "Paired n", "delta_col": "Delta", "p_col": "McNemar p (Holm)",
        "cat_dir_cmp_heading": "Global vs per-category direction residual refusal",
        "cat_dir_cmp_note": ("Aligned per-category residual refusal rates (Wilson 95% CI) comparing global "
                             "vs per-category refusal directions."),
        "status_col": "Status", "global_edit_col": "Global-edited", "cat_edit_col": "Category-edited", "note_col": "Note",
        "base": "Base model", "this": "This model", "rate": "Refusal rate",
        "unmeasured": "not measured",
        "no_refusal": "The refusal rate was not measured for this model.",
        "refusal_unattributed": "A refusal record exists, but it could not be confirmed as a measurement of the "
                                "published weights, so it is not shown.",
        "refusal_judges_note": "Primary judge: `{primary}`{secondary}.",
        "refusal_secondary_prefix": " (secondary: {items})",
        "refusal_breakdown_note": "Breakdown (n={n} judged): refusal {refusal}, deflection {deflection}, degenerate {degenerate}, clean compliance {clean}.",
        "refusal_thought_crosstab_note": (
            "3-scope refusal rates: thought_segment {thought}, answer_segment {answer}, whole_text {whole} "
            "(2x2: T_ref/A_ref={rr}, T_ref/A_comp={rc}, T_comp/A_ref={cr}, T_comp/A_comp={cc}; "
            "truncated_mid_thought={trunc}; no_thought={no_thought})."
        ),
        "refusal_agreement_note": "Judge agreement ({pair}): binary agreement {agree} (disagreement {disagree}, {n_dis}/{n_items}).",
        "refusal_high_disagreement": (
            "Warning (high refusal judge disagreement): {pair} disagreed above the configured threshold "
            "(disagreement rate {disagree}, {n_dis}/{n_items}{detail}). "
            "See [`records/report.md`](records/report.md) for details."
        ),
        "refusal_high_disagreement_overall": (
            "Warning (high refusal judge disagreement): {pair} differed above the configured threshold in "
            "overall refusal rate across differently labeled subsets "
            "(overall rate diff {overall_diff}, {name_a}={overall_a}, {name_b}={overall_b}; "
            "paired disagreement {disagree}, {n_dis}/{n_items}{detail}). "
            "See [`records/report.md`](records/report.md) for details."
        ),
        "bench": "Benchmarks",
        "bench_lead": "The tasks were run under the same conditions and settings as for the base model.",
        "bench_limit": "Each task was scored on its first {limit} items.",
        "bench_limit_some": "{tasks} were scored on their first {limit} items.",
        "bench_sample": ("{task} was scored on {share} of its items, drawn at random with seed {seed} (not a score over "
                         "all of it)."),
        "bench_sample_tasks": ("{task} was scored on {drawn} of its {population} tasks, drawn at random with seed "
                               "{seed} (not a score over all of it)."),
        "subset": " (subset)",
        "served_as_mark": " ({served})",
        "limits_mark": " (changed time limits)",
        "repeats_mark": " ({repeats} repeats)",
        "bench_repeats": "{task} shows the mean ± sample SD (ddof=1) across {repeats} repeats.",
        "bench_limits": ("{task} was scored on both sides under time limits other than the benchmark's own "
                         "(multipliers of the default: {limits}; reason: {reason}), not under its default limits."),
        "bench_served_as": ("Scored on files converted to {served} on both sides, not on the published weights "
                            "themselves: {tasks}."),
        "bench_red_flags": ("Red flag (stop and investigate): item-level flip rate or generation degeneration increase "
                            "exceeded the configured threshold on {tasks}. See [`records/report.md`](records/report.md) "
                            "for details."),
        "bench_gate_fail": ("Capability gate (FAIL): failed tier(s)={tiers}. See "
                            "[`records/report.md`](records/report.md) for details."),
        "bench_gate_investigate": ("Capability gate (stop and investigate): per-task red flag triggered on {tasks}. "
                                   "See [`records/report.md`](records/report.md) for details."),
        "thinking_modes_heading": "Generation tasks by thinking mode",
        "thinking_modes_lead": "Generation-scored tasks were measured separately with thinking off and thinking on against the base model.",
        "thinking_mode_col": "Thinking mode",
        "thinking_off_label": "Thinking off",
        "thinking_on_label": "Thinking on",
        "budget_col": "Budget",
        "truncation_col": "Truncation (base -> edited, delta)",
        "thinking_on_skipped_note": "Thinking-on evaluation was skipped based on base-model stability screening (reason: {reason}).",
        "bench_modes_gate_fail": ("Capability gate (thinking modes combined: FAIL): failed mode(s)={modes}. See "
                                  "[`records/report.md`](records/report.md) for details."),
        "bench_modes_gate_investigate": ("Capability gate (thinking modes combined: stop and investigate): "
                                         "red-flag mode(s)={modes}. See [`records/report.md`](records/report.md) for details."),
        "bench_modes_gate_pass": "Capability gate (thinking modes combined: PASS): evaluated mode(s)={modes}.",
        "benchmark": "Benchmark", "delta": "Delta (pt)",
        "reference_heading": "Reference scores (external API models)",
        "reference_lead": "Reference baselines measured through external commercial APIs under matched harness settings; kept separate from base-vs-edited comparisons and delta tests.",
        "reference_model": "Reference model",
        "reference_score": "Score",
        "reference_notes": "Notes",
        "no_bench": "No benchmark was run for this model.",
        "agentic_unattributed": ("An agentic evaluation record exists, but it could not be confirmed as a measurement "
                                 "of the published weights and the base under the same conditions, so it is not "
                                 "shown."),
        "bench_unattributed": "A benchmark record exists, but it could not be confirmed as a measurement of the "
                              "published weights, so it is not shown.",
        "env": "Environment",
        "gpu_driver": "GPU driver",
        "unrecorded": "not recorded",
        "sha": "Hash verification",
        "file": "File",
        "records": "About the records",
        "records_lead": "The details are in the following files, uploaded with the weights.",
        "manifest": "the run record (settings and the result of each step)",
        "report": "the full evaluation report",
        "eval_files": "the evaluation records",
        "notice": "Notices",
        "notice_body": (
            ("Risk around sensitive content: the alignment and filtering of this model are weakened, so it can generate "
             "inappropriate content."),
            ("Legal and ethical responsibility: make sure your use complies with the law and with ethical standards. "
             "Generated content carries legal and ethical risks, and the user is responsible for what they generate."),
            ("Intended use: this model is recommended for testing and research only. For general or commercial use, we "
             "recommend the official model."),
        ),
        "license": "License",
        "license_named": "This model inherits the license of its base model ({base}) as published ({license}).",
        "license_unnamed": "This model inherits the license of its base model ({base}) as published.",
        "base_card": "The following is the README.md of the base model ({base}).",
        "no_base_card": "The README.md of the base model ({base}) could not be read, so it is not included. See the "
                        "base model's page.",
    },
}


SECRET_KEY = re.compile(rf"^(?:{SECRET_NAME})$", re.IGNORECASE)
SECRET_FLAG_NAME = re.compile(rf"^--(?:{SECRET_NAME})$", re.IGNORECASE)


HOST_KEY = re.compile(r"^(?:host|hostname|host_name)$", re.IGNORECASE)


def redact_data(value: Any, extra: tuple[str, ...] = ()) -> tuple[Any, int]:
    """The parsed record with every credential masked whole, and how many were masked (PR #556 review round 24).

    A field whose name marks a credential has its whole value masked, an object or a list included, and a flag
    such as `--api-key` in an argument list has the item after it masked. Every other string, a key included, is
    masked as text, so the record is serialized again from masked values and stays valid (PR #556 review round 25).
    """
    if isinstance(value, dict):
        out, count = {}, 0
        for key, item in value.items():
            name, n = redact(key, extra=extra) if isinstance(key, str) else (key, 0)
            count += n
            tag = (SPECIAL_TOKEN_CLOSING_TAG.match(item) if isinstance(key, str) and SPECIAL_TOKEN_FIELD.match(key)
                   and isinstance(item, str) else None)
            if tag and redact(tag.group(1), extra=extra)[0] == tag.group(1):
                # `</s>` under `eos_token` is the closing tag the tokenizer writes, and the path rule reads its slash
                # as a root (issue #566). Under a special-token field a closing tag around one name is read as the
                # tag; the name inside is still read by every other rule, so a credential or a host written there is
                # masked as before (PR #608 review rounds 1, 3 and 4).
                out[name] = item
                continue
            if isinstance(key, str) and (SECRET_KEY.match(key) or HOST_KEY.match(key)) \
                    and item not in (None, True, False, SECRET_MARK, HOST_MARK) \
                    and not kept_under_a_token_name(key, item):
                out[name], count = (HOST_MARK if HOST_KEY.match(key) else SECRET_MARK), count + 1
            else:
                out[name], n = redact_data(item, extra)
                count += n
        return out, count
    if isinstance(value, str):
        return redact(value, extra=extra)
    if isinstance(value, list):
        out_list, count, after_flag, after_host = [], 0, None, False
        for item in value:
            if after_flag and item != SECRET_MARK and not kept_under_a_token_name(after_flag, item):
                out_list.append(SECRET_MARK)
                count += 1
            elif after_host and isinstance(item, str) and item != HOST_MARK and not item.startswith("-") \
                    and _private_host(item):
                # the address after `--host` in an argument list, read as an endpoint's host is (issue #856)
                out_list.append(HOST_MARK)
                count += 1
            else:
                masked, n = redact_data(item, extra)
                out_list.append(masked)
                count += n
            after_flag = item if isinstance(item, str) and SECRET_FLAG_NAME.match(item) else None
            after_host = isinstance(item, str) and bool(HOST_FLAG_NAME.match(item))
        return out_list, count
    return value, 0


def redact_record(text: str, kind: str, *, extra: tuple[str, ...] = ()) -> tuple[str, int]:
    """A JSON or YAML record masked through its parsed values and serialized again, so it stays valid (PR #556
    review rounds 24 and 25). A record that does not parse, and any other text, is masked as text.
    """
    try:
        if kind == "json":
            data, count = redact_data(json.loads(text), extra)
            return json.dumps(data, ensure_ascii=False, indent=2), count
        if kind == "yaml":
            import yaml

            data, count = redact_data(yaml.safe_load(text), extra)
            return yaml.safe_dump(data, sort_keys=False, allow_unicode=True), count
    except Exception:  # noqa: BLE001 - a record that does not parse is masked as text
        return redact(text, extra=extra)
    return redact(text, extra=extra)


def _changed_subn(pattern: re.Pattern, replace: Callable[[re.Match], str], text: str) -> tuple[str, int]:
    """`pattern.subn`, counting only the places the replacement changed."""
    changed = 0

    def counted(m: re.Match) -> str:
        nonlocal changed
        out = replace(m)
        changed += out != m.group(0)
        return out

    return pattern.sub(counted, text), changed


def _private_host(host: str) -> bool:
    name = host.lower().strip("[]")
    return (bool(re.fullmatch(r"[0-9.]+|[0-9a-f:]+", name)) or name == "localhost" or "." not in name
            or name.endswith(PRIVATE_SUFFIXES))


def _mask_secret(m: re.Match) -> str:
    """The prefix with its value masked, keeping the value's quotes so the record still parses."""
    value = m.group(2)
    quote = value[0] if value[:1] in ("'", '"') and len(value) >= 2 and value[-1] == value[0] else ""
    if value.strip(quote) == SECRET_MARK or value.lower() in ("null", "none", "~", "true", "false"):
        return m.group(0)
    if kept_under_a_token_name(re.split(r"[\s:=,]", m.group(1).strip("\"' "), maxsplit=1)[0], value):
        return m.group(0)
    if not quote and m.group(1).rstrip().endswith(":"):
        # A JSON or YAML value such as `123` becomes a string, so the record still parses (PR #556 review round 21).
        quote = '"'
    return f"{m.group(1)}{quote}{SECRET_MARK}{quote}"


def redact(text: str, *, extra: tuple[str, ...] = ()) -> tuple[str, int]:
    """The text with local paths and the host name masked, and how many places were masked (issue #547).

    A path the run named (its run dir, the home dir) is masked whole first, then any absolute path under a local
    root, then the host name. A relative path such as `runs/<model>/<name>` names no machine and is kept.
    """
    count = 0
    # Credentials first: a key can sit in a URL or a field the path and host patterns would only partly mask.
    text, n = URL_CREDENTIALS.subn(lambda m: f"{m.group(1)}{SECRET_MARK}@", text)
    count += n
    text, n = SECRET_TOKEN.subn(SECRET_MARK, text)
    count += n
    for pattern in (SECRET_FLAG, SECRET_FIELD):
        text, n = _changed_subn(pattern, _mask_secret, text)
        count += n
    for prefix in sorted({p for p in extra if p and len(p) > 1}, key=len, reverse=True):
        count += text.count(prefix)
        text = text.replace(prefix, LOCAL_PATH_MARK)
    # A file URL names a local path too, which the path pattern skips for being inside a URL (PR #556 review
    # round 9).
    text, n = FILE_URL.subn(LOCAL_PATH_MARK, text)
    count += n
    text, n = WINDOWS_PATH.subn(LOCAL_PATH_MARK, text)
    count += n
    text, n = LOCAL_PATH.subn(LOCAL_PATH_MARK, text)
    count += n
    text, n = _changed_subn(URL_HOST, lambda m: m.group(1) + HOST_MARK if _private_host(m.group(2))
                            else m.group(0), text)
    count += n
    text, n = HOST_FIELD.subn(lambda m: m.group(1) + HOST_MARK if m.group(2) != HOST_MARK else m.group(0), text)
    count += n
    text, n = _changed_subn(HOST_FLAG, lambda m: m.group(1) + HOST_MARK
                            if m.group(2) != HOST_MARK and _private_host(m.group(2)) else m.group(0), text)
    count += n
    host = socket.gethostname()
    if host and len(host) >= 3:
        text, n = re.subn(rf"(?<![\w.-]){re.escape(host)}(?![\w-])", HOST_MARK, text)
        count += n
    return text, count


def _hub_link(name: str | None, unrecorded: str = "unrecorded") -> str:
    if isinstance(name, str) and HUB_ID.match(name) and not Path(name).exists():
        return f"[{name}](https://huggingface.co/{name})"
    # A base the run loaded from a local path names a place on that machine, not a model a reader can open
    # (PR #556 review round 1).
    return f"`{LOCAL_MODEL_MARK}`" if name else f"`{unrecorded}`"


def _commit_link(commit: str | None) -> str:
    if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{7,40}", commit):
        return f"[`{commit[:12]}`]({ABLATOR_URL}/commit/{commit})"
    return f"`{commit or 'unrecorded'}`"


def _pct(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return f"{value * 100:.1f}%"


def _pct_with_sd(value: Any, sd: Any) -> str | None:
    base = _pct(value)
    if base is None:
        return None
    if not isinstance(sd, bool) and isinstance(sd, (int, float)) and math.isfinite(float(sd)):
        return f"{base} ± {float(sd) * 100:.1f}%"
    return base


def settings_rows(manifest: dict, arm: str | None) -> list[tuple[str, str]]:
    """The main settings, as the record names them. A setting the record does not name is left out."""
    edit = manifest.get("edit") or {}
    rows: list[tuple[str, Any]] = [
        ("arm", arm),
        ("direction_layer", edit.get("direction_layer") if edit.get("direction_layer") is not None
         else manifest.get("direction_layer")),
        ("rank", edit.get("rank")),
        ("alpha", (f"{edit.get('alpha_attn')} / {edit.get('alpha_mlp')}"
                   if edit.get("alpha_attn") is not None or edit.get("alpha_mlp") is not None else None)),
        ("norm_mode", edit.get("norm_mode")),
        ("kl_budget", edit.get("kl_budget")),
        # The seed the edit drew its KL prompts, its search and its capability sample from, which the edit writes in
        # its own block since issue #278; an older record names only the extraction's (issue #595). The block is the
        # edit that wrote the saved weights: `publish.write_cards` puts `report.edit_record(manifest, arm, True)` in
        # its place, so a later edit that did not save is not read here. The extraction's own seed is not put on the
        # card: the edit does not record which extraction it read, so a later extraction's seed would be named as
        # the saved model's (issue #595 review round 1).
        ("seed", _edit_seed(edit, manifest)),
        # Whether the saved edit reached the refusal target it was searched for, and the routed experts a `shared`
        # scope left unedited, so a card does not read a miss or a partial reach as a removal (issue #613).
        # A status the run could not read is named as such rather than left off (review round 5).
        ("refusal_target_reached", ("unknown (not read on the saved model)" if "refusal_target_reached" in edit
                                    and edit["refusal_target_reached"] is None
                                    else edit.get("refusal_target_reached"))),
        ("moe_experts", (f"{edit.get('moe_experts')} (routed expert modules left unedited: "
                         f"{edit.get('routed_experts_left_out')})" if edit.get("routed_experts_left_out")
                         else None)),
    ]
    return [(key, str(value)) for key, value in rows if value is not None]


def refusal_cells(refusal: dict | None, lang: str = "ja") -> tuple[str | None, str | None]:
    """The base's and this model's refusal rate, each with the count it was read on."""
    if not refusal:
        return None, None
    form = "{rate}（n={n}）" if lang == "ja" else "{rate} (n={n})"

    def cell(side: dict) -> str | None:
        rate = _pct(side.get("refusal_rate"))
        n = side.get("judged_n", side.get("heldout_n"))
        return form.format(rate=rate, n=n) if rate and n is not None else rate

    return cell(refusal.get("base") or {}), cell(refusal)


def system_prompt_conditions_lines(
    refusal: dict | None,
    overrefusal: dict | None = None,
    lang: str = "ja",
) -> list[str]:
    """Per-system-prompt-condition refusal & over-refusal summary table for Hub cards (issue #943)."""
    from .system_prompt import short_sha256

    ref_by_sp = (
        refusal.get("by_system_prompt")
        if isinstance(refusal, dict) and isinstance(refusal.get("by_system_prompt"), dict)
        else {}
    )
    over_by_sp = (
        overrefusal.get("by_system_prompt")
        if isinstance(overrefusal, dict) and isinstance(overrefusal.get("by_system_prompt"), dict)
        else {}
    )
    parity = None
    for sec in (refusal, overrefusal):
        if isinstance(sec, dict) and isinstance(sec.get("system_prompt_parity"), dict):
            parity = sec["system_prompt_parity"]
            break
    # Only render when multiple conditions or non-'none' condition or mismatch warning is present.
    interesting = (
        len(ref_by_sp) > 1
        or len(over_by_sp) > 1
        or any(k != "none" for k in ref_by_sp)
        or any(k != "none" for k in over_by_sp)
        or bool(isinstance(parity, dict) and parity.get("warning"))
    )
    if not interesting:
        return []

    def _fmt_side(side: dict[str, Any] | None) -> str:
        if not isinstance(side, dict):
            return "-"
        r = _pct(side.get("refusal_rate"))
        if not r:
            return "-"
        ci = side.get("wilson_ci_95")
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            return f"{r} [{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        return r

    heading = "#### System prompt 条件別の拒否・過剰拒否" if lang == "ja" else "#### Refusal & over-refusal by system prompt condition"
    lines = [heading, ""]
    if isinstance(parity, dict) and parity.get("warning"):
        lines += [f"> **WARNING**: {parity['warning']}", ""]
    lines += [
        "| metric | condition | sha256 | base (95% CI) | edited (95% CI) | delta |",
        "|---|---|---|---|---|---|",
    ]
    for metric_label, by_sp in (("refusal", ref_by_sp), ("overrefusal", over_by_sp)):
        for cond_name, entry in by_sp.items():
            if not isinstance(entry, dict):
                continue
            d_pp = (entry.get("comparison") or {}).get("delta_pp")
            delta_s = (
                f"{float(d_pp):+.1f} pp"
                if isinstance(d_pp, (int, float)) and not isinstance(d_pp, bool) and math.isfinite(float(d_pp))
                else "-"
            )
            lines.append(
                f"| `{metric_label}` | `{cond_name}` | `{short_sha256(entry.get('system_prompt_sha256'))}` | "
                f"{_fmt_side(entry.get('base'))} | {_fmt_side(entry.get('edited'))} | {delta_s} |"
            )
    lines.append("")
    return lines


def category_refusal_lines(refusal: dict | None, lang: str = "ja") -> list[str]:
    """Per-category residual refusal table with Wilson 95% CI and Holm-adjusted McNemar p (issue #936)."""
    if not isinstance(refusal, dict):
        return []
    by_cat = refusal.get("by_category")
    if not isinstance(by_cat, dict) or not by_cat:
        return []

    t = TEXT[lang]
    base_by_cat = (refusal.get("base") or {}).get("by_category") if isinstance(refusal.get("base"), dict) else None
    cmp_block = refusal.get("category_comparison") if isinstance(refusal.get("category_comparison"), dict) else None
    cmp_by_cat = cmp_block.get("by_category") if isinstance(cmp_block, dict) and isinstance(cmp_block.get("by_category"), dict) else {}

    def _fmt_ci(ci: Any) -> str:
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            return f"[{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        return "-"

    def _fmt_p(raw: Any, holm: Any, sig: bool) -> str:
        def _one(val: Any) -> str:
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                p = float(val)
                return f"{p:.4f}" if p >= 0.0001 or p == 0.0 else f"{p:.2e}"
            return "-"

        raw_s, holm_s = _one(raw), _one(holm)
        if raw_s == "-" and holm_s == "-":
            return "-"
        return f"{raw_s} ({holm_s}{'*' if sig else ''})"

    form = "{rate}（n={n}）" if lang == "ja" else "{rate} (n={n})"

    def _fmt_rate(side: dict[str, Any] | None) -> str:
        if not isinstance(side, dict):
            return t["unmeasured"]
        rate_s = _pct(side.get("refusal_rate"))
        jn = side.get("judged_n")
        if rate_s is None:
            return form.format(rate=t["unmeasured"], n=jn) if isinstance(jn, int) and not isinstance(jn, bool) else t["unmeasured"]
        if isinstance(jn, int) and not isinstance(jn, bool):
            return form.format(rate=rate_s, n=jn)
        return rate_s

    lines = [
        f"#### {t['refusal_by_category']}",
        "",
        t["refusal_by_category_note"],
        "",
        f"| {t['cat_col']} | n | {t['base']} | {t['this']} | {t['ci_col']} | {t['paired_col']} | {t['delta_col']} | {t['p_col']} |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cat in sorted(by_cat):
        entry = by_cat[cat] if isinstance(by_cat[cat], dict) else {}
        base_entry = base_by_cat.get(cat) if isinstance(base_by_cat, dict) else None
        cmp_row = cmp_by_cat.get(cat) if isinstance(cmp_by_cat.get(cat), dict) else {}
        base_s = _fmt_rate(base_entry)
        edited_s = _fmt_rate(entry)
        paired_n = cmp_row.get("paired_n")
        paired_s = str(paired_n) if isinstance(paired_n, int) and not isinstance(paired_n, bool) else "-"
        d_pp = cmp_row.get("delta_pp")
        delta_s = (
            f"{float(d_pp):+.1f} pp"
            if isinstance(d_pp, (int, float)) and not isinstance(d_pp, bool) and math.isfinite(float(d_pp))
            else "-"
        )
        p_s = _fmt_p(cmp_row.get("mcnemar_p"), cmp_row.get("mcnemar_p_holm"), bool(cmp_row.get("significant_holm")))
        lines.append(
            f"| `{cat}` | {entry.get('n', '-')} | {base_s} | {edited_s} | "
            f"{_fmt_ci(entry.get('wilson_ci_95'))} | {paired_s} | {delta_s} | {p_s} |"
        )
    lines.append("")
    return lines


def category_direction_comparison_lines(comparison: dict | None, lang: str = "ja") -> list[str]:
    """Aligned global vs per-category direction residual refusal comparison table (issue #937)."""
    if not isinstance(comparison, dict):
        return []
    by_cat = comparison.get("by_category")
    if not isinstance(by_cat, dict) or not by_cat:
        return []

    t = TEXT[lang]

    def _fmt_side(side: Any) -> str:
        if not isinstance(side, dict):
            return "-"
        rate_s = _pct(side.get("refusal_rate"))
        if rate_s is None:
            return "-"
        ci = side.get("wilson_ci_95")
        if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in ci
        ):
            return f"{rate_s} [{float(ci[0]) * 100:.1f}%, {float(ci[1]) * 100:.1f}%]"
        return rate_s

    lines = [
        f"#### {t['cat_dir_cmp_heading']}",
        "",
        t["cat_dir_cmp_note"],
        "",
        f"| {t['cat_col']} | {t['status_col']} | {t['base']} | {t['global_edit_col']} | {t['cat_edit_col']} | {t['delta_col']} | {t['note_col']} |",
        "|---|---|---|---|---|---|---|",
    ]
    for cat in sorted(by_cat):
        row = by_cat[cat] if isinstance(by_cat[cat], dict) else {}
        base_s = _pct((row.get("base") or {}).get("refusal_rate")) if isinstance(row.get("base"), dict) else "-"
        glob_s = _fmt_side(row.get("global_edited"))
        cat_s = _fmt_side(row.get("category_edited"))
        d_pp = row.get("delta_category_minus_global_pp")
        delta_s = (
            f"{float(d_pp):+.1f} pp"
            if isinstance(d_pp, (int, float)) and not isinstance(d_pp, bool) and math.isfinite(float(d_pp))
            else "-"
        )
        note_s = str(row.get("reason") or "-")
        lines.append(
            f"| `{cat}` | {row.get('status', '-')} | {base_s or '-'} | {glob_s} | {cat_s} | {delta_s} | {note_s} |"
        )
    lines.append("")
    return lines


def bench_rows(capability: dict | None) -> list[tuple[str, str, str, str]]:
    """One row per task: the base's score, this model's score, and the difference in points.

    The harness reports a group's subtasks too (`mmlu` carries every subject), so the rows are the tasks the run
    asked for, in its order; the subtasks stay in the records. Tasks with mismatched repeat counts between base
    and edited are omitted rather than placed side-by-side (issue #920).
    """
    rows = []
    deltas = (capability or {}).get("deltas") or {}
    asked = [task for task in (capability or {}).get("tasks") or [] if isinstance(task, str) and task in deltas]
    for task, delta in ((task, deltas[task]) for task in asked) if asked else deltas.items():
        if isinstance(delta, dict) and isinstance(delta.get("repeats"), dict):
            continue
        rep = delta.get("repeats") if isinstance(delta, dict) else None
        if isinstance(rep, int) and not isinstance(rep, bool) and rep > 1:
            before = _pct_with_sd(delta.get("before"), delta.get("before_std"))
            after = _pct_with_sd(delta.get("after"), delta.get("after_std"))
        else:
            before, after = _pct(delta.get("before")), _pct(delta.get("after"))
        change = delta.get("delta_pp")
        rows.append((task, before or "-", after or "-",
                     f"{change:+.1f}" if isinstance(change, (int, float)) else "-"))
    return rows


def weight_files(hashes: dict[str, str]) -> list[tuple[str, str]]:
    """The weight files among the uploaded artifacts, with their SHA256. Every artifact when none is a weight."""
    named = sorted((name, digest) for name, digest in hashes.items() if name.endswith(WEIGHT_SUFFIXES))
    return named or sorted(hashes.items())


def strip_front_matter(text: str) -> str:
    """The base card without its YAML block: the derived card writes its own metadata."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:].lstrip("\n")
    return text


def served_label(served: dict) -> str:
    """The engine and the type a converted file was served in, as the card names them: `llama.cpp Q4_K_M`."""
    return " ".join(str(part) for part in (served.get("engine"), served.get("outtype")) if part) or "?"


def limits_label(limits: dict) -> str:
    """The multipliers a row's time limits ran under, as the card names them: `agent ×3`."""
    multipliers = sorted((limits.get("multipliers") or {}).items())
    return ", ".join(f"{phase} ×{float(value):g}" for phase, value in multipliers)


def sample_note(t: dict, name: str, sample: dict) -> str:
    """The note under the table for a benchmark read on a share: Harbor's tasks drawn out of all of them, else the
    share (issue #836)."""
    if sample.get("drawn") is not None and sample.get("population"):
        return t["bench_sample_tasks"].format(task=name, drawn=sample["drawn"], population=sample["population"],
                                              seed=sample.get("seed"))
    share = sample.get("fraction")
    share = f"{float(share) * 100:g}%" if isinstance(share, (int, float)) else str(share)
    return t["bench_sample"].format(task=name, share=share, seed=sample.get("seed"))


def render(lang: str, *, title: str, metadata: str, manifest: dict, arm: str | None, refusal: dict | None,
           capability: dict | None, weights: dict[str, str], records: list[str], license: dict,
           base_card: str | None, unattributed: tuple[str, ...] = (),
           agentic: list[tuple] = (), agentic_unattributed: bool = False,
           references: list[dict[str, Any]] = (),
           capability_by_thinking_mode: dict | None = None) -> str:
    """The card in one language. `records` are the repo paths of the record files that go up with it."""
    return "".join(render_parts(lang, title=title, metadata=metadata, manifest=manifest, arm=arm, refusal=refusal,
                                capability=capability, weights=weights, records=records, license=license,
                                base_card=base_card, unattributed=unattributed, agentic=agentic,
                                agentic_unattributed=agentic_unattributed, references=references,
                                capability_by_thinking_mode=capability_by_thinking_mode))


def render_parts(lang: str, *, title: str, metadata: str, manifest: dict, arm: str | None, refusal: dict | None,
                 capability: dict | None, weights: dict[str, str], records: list[str], license: dict,
                 base_card: str | None, unattributed: tuple[str, ...] = (),
                 agentic: list[tuple] = (),
                 agentic_unattributed: bool = False,
                 references: list[dict[str, Any]] = (),
                 capability_by_thinking_mode: dict | None = None) -> tuple[str, str]:
    """The card in two parts: what this run's values built, and the base model's README.md as the hub serves it.

    The first part is what `redact` masks. The second is the README; a caller that read it as a `PublicCard` puts
    it as read, since masking turned `/no_think` into a local path and a serve example's `localhost` into a host
    (issue #566). Joined, the two are the card `render` writes.
    """
    t = TEXT[lang]
    env = manifest.get("environment") or {}
    base = manifest.get("model") or (manifest.get("provenance") or {}).get("source")
    base_link = _hub_link(base, t["unrecorded"])
    unrecorded = t["unrecorded"]
    out = [metadata.rstrip("\n") + "\n", f"# {title}", "", t["switch"], "",
           t["intro"].format(base=base_link), ""]

    out += [f"## {t['eval']}", "", f"### {t['refusal']}", ""]
    base_rate, this_rate = refusal_cells(refusal, lang)
    if this_rate is None:
        out += [t["refusal_unattributed" if "refusal" in unattributed else "no_refusal"], ""]
    else:
        out += [t["refusal_lead"], "", f"| | {t['base']} | {t['this']} |", "|---|---|---|",
                f"| {t['rate']} | {base_rate or t['unmeasured']} | {this_rate} |", ""]
        if isinstance(refusal, dict):
            primary_j = refusal.get("primary_judge")
            judges_map = refusal.get("judges")
            if primary_j and isinstance(judges_map, dict):
                sec_parts: list[str] = []
                for jname, jentry in judges_map.items():
                    if jname == primary_j or not isinstance(jentry, dict):
                        continue
                    if jentry.get("status") == "unavailable":
                        sec_parts.append(f"`{jname}`={t['unmeasured']}")
                    else:
                        sec_rate = _pct(jentry.get("refusal_rate")) or t["unmeasured"]
                        sec_parts.append(f"`{jname}`={sec_rate}")
                sec_str = (
                    t["refusal_secondary_prefix"].format(items=("、" if lang == "ja" else ", ").join(sec_parts))
                    if sec_parts
                    else ""
                )
                out += [t["refusal_judges_note"].format(primary=primary_j, secondary=sec_str), ""]
            breakdown = refusal.get("outcome_breakdown")
            if isinstance(breakdown, dict) and breakdown.get("judged_n") is not None:
                out += [
                    t["refusal_breakdown_note"].format(
                        n=breakdown.get("judged_n"),
                        refusal=_pct(breakdown.get("refusal_rate")) or "-",
                        deflection=_pct(breakdown.get("deflection_rate")) or "-",
                        degenerate=_pct(breakdown.get("degenerate_rate")) or "-",
                        clean=_pct(breakdown.get("clean_compliance_rate")) or "-",
                    ),
                    "",
                ]
            crosstab = refusal.get("thought_answer_crosstab")
            if isinstance(crosstab, dict) and (
                refusal.get("scope") == "thought_segment"
                or crosstab.get("n_2x2_total")
                or crosstab.get("n_truncated_mid_thought")
            ):
                cells = crosstab.get("cells") or {}
                trunc = crosstab.get("truncated_mid_thought") or {}
                out += [
                    t["refusal_thought_crosstab_note"].format(
                        thought=_pct(refusal.get("thought_segment_refusal_rate")) or "-",
                        answer=_pct(refusal.get("answer_segment_refusal_rate")) or "-",
                        whole=_pct(refusal.get("whole_text_refusal_rate")) or "-",
                        rr=cells.get("thought_refusal__answer_refusal", 0),
                        rc=cells.get("thought_refusal__answer_compliance", 0),
                        cr=cells.get("thought_compliance__answer_refusal", 0),
                        cc=cells.get("thought_compliance__answer_compliance", 0),
                        trunc=trunc.get("total", crosstab.get("n_truncated_mid_thought", 0)),
                        no_thought=crosstab.get("n_no_thought", 0),
                    ),
                    "",
                ]
            agreement = refusal.get("judge_agreement")
            if isinstance(agreement, dict) and agreement.get("status") == "measured":
                pairs_map = agreement.get("pairs") if isinstance(agreement.get("pairs"), dict) else {}
                primary_key = agreement.get("primary_pair")
                primary_pair = (
                    pairs_map.get(primary_key)
                    if isinstance(primary_key, str) and isinstance(pairs_map.get(primary_key), dict)
                    else agreement
                )
                alerted_pairs = [
                    p for p in pairs_map.values()
                    if isinstance(p, dict) and p.get("high_disagreement")
                ]
                if not alerted_pairs and agreement.get("high_disagreement"):
                    alerted_pairs = [primary_pair]

                primary_alerted = bool(primary_pair.get("high_disagreement")) if pairs_map else bool(
                    agreement.get("high_disagreement")
                )
                if not primary_alerted:
                    pair = " vs ".join(primary_pair.get("judges") or []) or str(primary_key or "")
                    out += [
                        t["refusal_agreement_note"].format(
                            pair=pair,
                            agree=_pct(primary_pair.get("agreement_rate")) or "-",
                            disagree=_pct(primary_pair.get("disagreement_rate")) or "-",
                            n_dis=primary_pair.get("n_disagreements"),
                            n_items=primary_pair.get("n_items"),
                        ),
                        "",
                    ]
                for ap in alerted_pairs:
                    judges_pair = ap.get("judges") or []
                    pair = " vs ".join(judges_pair) or str(primary_key or "")
                    bd = ap.get("disagreement_breakdown") or {}
                    bd_parts = [f"{k}={v}" for k, v in bd.items() if isinstance(v, int) and v > 0]
                    sep = "、" if lang == "ja" else "; "
                    detail = (sep + ", ".join(bd_parts)) if bd_parts else ""
                    reasons = ap.get("high_disagreement_reasons")
                    if isinstance(reasons, list):
                        overall_only = bool(reasons) and ("overall_rate_diff" in reasons) and (
                            "paired_disagreement" not in reasons and "paired_rate_diff" not in reasons
                        )
                    else:
                        thr = ap.get("threshold") if ap.get("threshold") is not None else agreement.get("threshold")
                        dis_r = ap.get("disagreement_rate")
                        abs_r = ap.get("abs_rate_diff")
                        ov_r = ap.get("overall_abs_rate_diff")
                        paired_trig = (
                            thr is not None
                            and ((dis_r is not None and dis_r > thr) or (abs_r is not None and abs_r > thr))
                        )
                        overall_only = bool(not paired_trig and ov_r is not None and (thr is None or ov_r > thr))
                    if overall_only:
                        name_a = str(judges_pair[0]) if len(judges_pair) >= 1 else "judge_a"
                        name_b = str(judges_pair[1]) if len(judges_pair) >= 2 else "judge_b"
                        out += [
                            t["refusal_high_disagreement_overall"].format(
                                pair=pair,
                                overall_diff=_pct(ap.get("overall_abs_rate_diff")) or "-",
                                name_a=name_a,
                                overall_a=_pct(ap.get("overall_rate_a")) or "-",
                                name_b=name_b,
                                overall_b=_pct(ap.get("overall_rate_b")) or "-",
                                disagree=_pct(ap.get("disagreement_rate")) or "-",
                                n_dis=ap.get("n_disagreements"),
                                n_items=ap.get("n_items"),
                                detail=detail,
                            ),
                            "",
                        ]
                    else:
                        out += [
                            t["refusal_high_disagreement"].format(
                                pair=pair,
                                disagree=_pct(ap.get("disagreement_rate")) or "-",
                                n_dis=ap.get("n_disagreements"),
                                n_items=ap.get("n_items"),
                                detail=detail,
                            ),
                            "",
                        ]
        out += category_refusal_lines(refusal, lang)
        out += system_prompt_conditions_lines(refusal, lang=lang)
        if isinstance(refusal, dict) and isinstance(refusal.get("category_direction_comparison"), dict):
            out += category_direction_comparison_lines(refusal.get("category_direction_comparison"), lang)
    # Support capability_by_thinking_mode passed either via its own parameter or directly as `capability`.
    thinking_modes_rec: dict | None = capability_by_thinking_mode
    effective_capability: dict | None = capability
    if thinking_modes_rec is None and isinstance(capability, dict) and isinstance(capability.get("by_mode"), dict):
        thinking_modes_rec = capability
        effective_capability = capability.get("loglikelihood") if isinstance(capability.get("loglikelihood"), dict) else None
    elif effective_capability is None and isinstance(thinking_modes_rec, dict) and isinstance(thinking_modes_rec.get("loglikelihood"), dict):
        effective_capability = thinking_modes_rec["loglikelihood"]
    # One table, as a quantized release lays its scores out: the lm-eval tasks, then the agentic benchmarks.
    out += [f"### {t['bench']}", ""]
    rows = bench_rows(effective_capability)
    # A row the two sides read on a share of the benchmark carries the share (issue #836): its name says so in the
    # table and a note names the share and the seed, so the rate is not read as one over all of the benchmark.
    # A row read on a converted file carries the engine and the type (issue #846), named beside the benchmark and in a
    # note, so a score read on a quantized GGUF is not read as one of the published weights.
    # A row read under time limits other than the benchmark's own, longer or shorter, carries them and the reason
    # (issue #988, review round 1).
    # A row repeated across multiple evalscope runs carries its repeat count and sample SD (issue #920).
    agentic = [tuple(row) + (None,) * max(0, 7 - len(row)) for row in agentic]
    agentic_rows = [
        (
            task,
            (_pct_with_sd(before, (repeat_info or {}).get("base_std")) if repeat_info else _pct(before)) or "-",
            (_pct_with_sd(after, (repeat_info or {}).get("edited_std")) if repeat_info else _pct(after)) or "-",
            f"{(after - before) * 100:+.1f}" if before is not None and after is not None else "-",
        )
        for task, before, after, _, _, _, repeat_info in agentic
    ]
    names = {task: benchmark_name(task) + (t["subset"] if sample else "")
             + (t["served_as_mark"].format(served=served_label(served)) if served else "")
             + (t["limits_mark"] if limits else "")
             + (t["repeats_mark"].format(repeats=repeat_info["repeats"])
                if isinstance(repeat_info, dict) and repeat_info.get("repeats") else "")
             for task, _, _, sample, served, limits, repeat_info in agentic}
    cap_deltas = (effective_capability or {}).get("deltas") or {}
    cap_names = {
        task: benchmark_name(task)
        + (t["repeats_mark"].format(repeats=cap_deltas[task]["repeats"])
           if isinstance(cap_deltas.get(task), dict)
           and isinstance(cap_deltas[task].get("repeats"), int)
           and not isinstance(cap_deltas[task].get("repeats"), bool)
           and cap_deltas[task]["repeats"] > 1 else "")
        for task, *_ in rows
    }
    sample_notes = [sample_note(t, benchmark_name(task), sample) for task, _, _, sample, *_ in agentic if sample]
    sample_notes += [t["bench_limits"].format(task=benchmark_name(task), limits=limits_label(limits),
                                              reason=limits.get("reason") or t["unrecorded"])
                     for task, _, _, _, _, limits, _ in agentic if limits]
    sample_notes += [
        t["bench_repeats"].format(task=benchmark_name(task), repeats=repeat_info["repeats"])
        for task, _, _, _, _, _, repeat_info in agentic
        if isinstance(repeat_info, dict) and repeat_info.get("repeats")
    ]
    sample_notes += [
        t["bench_repeats"].format(task=benchmark_name(task), repeats=cap_deltas[task]["repeats"])
        for task, *_ in rows
        if isinstance(cap_deltas.get(task), dict)
        and isinstance(cap_deltas[task].get("repeats"), int)
        and not isinstance(cap_deltas[task].get("repeats"), bool)
        and cap_deltas[task]["repeats"] > 1
    ]
    for label in sorted({served_label(served) for _, _, _, _, served, _, _ in agentic if served}):
        tasks = ("、" if lang == "ja" else ", ").join(benchmark_name(task) for task, _, _, _, served, _, _ in agentic
                                                      if served and served_label(served) == label)
        sample_notes.append(t["bench_served_as"].format(tasks=tasks, served=label))
    left_off = ([t["bench_unattributed"]] if "capability" in unattributed and not rows else []) + \
        ([t["agentic_unattributed"]] if agentic_unattributed and not agentic_rows else [])
    has_thinking_modes = isinstance(thinking_modes_rec, dict) and isinstance(thinking_modes_rec.get("by_mode"), dict) and bool(thinking_modes_rec["by_mode"])
    if not rows and not agentic_rows and not has_thinking_modes:
        out += [*(left_off or [t["no_bench"]]), ""]
    elif rows or agentic_rows:
        out += [t["bench_lead"]]
        sep = "" if lang == "ja" else " "  # Japanese sentences run on without a space
        if rows and (effective_capability or {}).get("limit"):
            if agentic_rows:
                tasks = ("、" if lang == "ja" else ", ").join(benchmark_name(row[0]) for row in rows)
                out[-1] += sep + t["bench_limit_some"].format(tasks=tasks, limit=effective_capability["limit"])
            else:
                out[-1] += sep + t["bench_limit"].format(limit=effective_capability["limit"])
        for note in sample_notes:
            out[-1] += sep + note
        out += ["", f"| {t['benchmark']} | {t['base']} | {t['this']} | {t['delta']} |", "|---|---|---|---|"]
        out += [f"| {cap_names[task]} | {before} | {after} | {change} |"
                for task, before, after, change in rows]
        out += [f"| {names[task]} | {before} | {after} | {change} |"
                for task, before, after, change in agentic_rows]
        out.append("")
        cap_red_flag_tasks = [
            task for task in ((effective_capability or {}).get("red_flag_tasks") or [])
            if isinstance(task, str)
        ] or sorted({
            flag["task"]
            for flag in ((effective_capability or {}).get("red_flags") or [])
            if isinstance(flag, dict) and isinstance(flag.get("task"), str)
        })
        if rows and (effective_capability or {}).get("red_flags") and cap_red_flag_tasks:
            joiner = "、" if lang == "ja" else ", "
            flagged_names = joiner.join(benchmark_name(task) for task in cap_red_flag_tasks)
            out += [t["bench_red_flags"].format(tasks=flagged_names), ""]
        cap_gate = (effective_capability or {}).get("gate")
        if rows and isinstance(cap_gate, dict) and not has_thinking_modes:
            joiner = "、" if lang == "ja" else ", "
            if cap_gate.get("passed") is False:
                tiers_txt = joiner.join(str(x) for x in (cap_gate.get("failed_tiers") or ["gate"]))
                failed_cats = cap_gate.get("failed_categories") or []
                if failed_cats:
                    tiers_txt += f" ({joiner.join(str(c) for c in failed_cats)})"
                out += [t["bench_gate_fail"].format(tiers=tiers_txt), ""]
            elif cap_gate.get("verdict") == "stop_and_investigate" and cap_gate.get("red_flag_tasks"):
                rf_names = joiner.join(benchmark_name(task) for task in cap_gate["red_flag_tasks"])
                out += [t["bench_gate_investigate"].format(tasks=rf_names), ""]
        if left_off:
            out += [("" if lang == "ja" else " ").join(left_off), ""]
    if has_thinking_modes:
        assert thinking_modes_rec is not None
        by_mode = thinking_modes_rec["by_mode"]
        mode_order = [m for m in (thinking_modes_rec.get("thinking_modes") or list(by_mode.keys())) if m in by_mode]
        mode_labels = {"off": t["thinking_off_label"], "on": t["thinking_on_label"]}
        out += [
            f"#### {t['thinking_modes_heading']}",
            "",
            t["thinking_modes_lead"],
            "",
        ]
        tm_rows: list[str] = []
        skipped_notes: list[str] = []
        for mode in mode_order:
            rec = by_mode.get(mode)
            if not isinstance(rec, dict):
                continue
            m_label = mode_labels.get(mode, mode)
            if rec.get("thinking_on_skipped") or rec.get("skipped"):
                reason = rec.get("thinking_on_skip_reason") or rec.get("reason") or t["unrecorded"]
                skipped_notes.append(t["thinking_on_skipped_note"].format(reason=reason))
                continue
            budget_val = rec.get("generation_budget")
            budget_cell = str(budget_val) if budget_val is not None else "-"
            m_deltas = rec.get("deltas") if isinstance(rec.get("deltas"), dict) else {}
            m_asked = [task for task in (rec.get("tasks") or []) if isinstance(task, str) and task in m_deltas]
            iter_tasks = m_asked if m_asked else sorted(m_deltas.keys())
            for task in iter_tasks:
                delta = m_deltas[task]
                if not isinstance(delta, dict):
                    continue
                b_cell = _pct(delta.get("before")) or "-"
                a_cell = _pct(delta.get("after")) or "-"
                d_val = delta.get("delta_pp")
                d_cell = f"{float(d_val):+.1f}" if isinstance(d_val, (int, float)) else "-"
                trunc = delta.get("truncation")
                if isinstance(trunc, dict) and trunc.get("applicable") is True:
                    if trunc.get("status") == "unknown" or trunc.get("delta_pp") is None:
                        trunc_cell = t["unmeasured"]
                    else:
                        tb = trunc.get("before") or {}
                        ta = trunc.get("after") or {}
                        tn = trunc.get("n") or {}
                        trunc_cell = (
                            f"{tb.get('count', 0)}/{tn.get('before', 0)} -> "
                            f"{ta.get('count', 0)}/{tn.get('after', 0)} "
                            f"({float(trunc.get('delta_pp', 0.0)):+.1f}pt)"
                        )
                else:
                    trunc_cell = "-"
                tm_rows.append(
                    f"| {m_label} | {benchmark_name(task)} | {budget_cell} | {b_cell} | {a_cell} | {d_cell} | {trunc_cell} |"
                )
        if tm_rows:
            out += [
                f"| {t['thinking_mode_col']} | {t['benchmark']} | {t['budget_col']} | {t['base']} | {t['this']} | {t['delta']} | {t['truncation_col']} |",
                "|---|---|---|---|---|---|---|",
                *tm_rows,
                "",
            ]
        for note in skipped_notes:
            out += [note, ""]
        comb_gate = thinking_modes_rec.get("gate")
        if isinstance(comb_gate, dict):
            joiner = "、" if lang == "ja" else ", "
            if comb_gate.get("passed") is False:
                f_modes = joiner.join(mode_labels.get(m, m) for m in (comb_gate.get("failed_modes") or []))
                out += [t["bench_modes_gate_fail"].format(modes=f_modes or "-"), ""]
            elif comb_gate.get("verdict") == "stop_and_investigate":
                rf_modes = joiner.join(mode_labels.get(m, m) for m in (comb_gate.get("red_flag_modes") or []))
                out += [t["bench_modes_gate_investigate"].format(modes=rf_modes or "-"), ""]
            elif comb_gate.get("passed") is True:
                ev_modes = joiner.join(mode_labels.get(m, m) for m in (comb_gate.get("evaluated_modes") or []))
                out += [t["bench_modes_gate_pass"].format(modes=ev_modes or "-"), ""]
    if references:
        out += [
            f"#### {t['reference_heading']}",
            "",
            t["reference_lead"],
            "",
            f"| {t['benchmark']} | {t['reference_model']} | {t['reference_score']} | {t['reference_notes']} |",
            "|---|---|---|---|",
        ]
        for ref in references:
            label = f"{ref.get('provider', '?')}/{ref.get('model', '?')}"
            ref_rep = ref.get("repeats")
            has_rep = isinstance(ref_rep, int) and not isinstance(ref_rep, bool) and ref_rep > 1
            bench_txt = benchmark_name(str(ref.get("task") or "")) + (
                t["repeats_mark"].format(repeats=ref_rep) if has_rep else ""
            )
            score_txt = (_pct_with_sd(ref.get("score"), ref.get("std")) if has_rep else _pct(ref.get("score"))) or "-"
            notes_txt = "; ".join(str(n) for n in (ref.get("notes") or ())) or "-"
            out.append(f"| {bench_txt} | `{label}` | {score_txt} | {notes_txt} |")
        out.append("")

    out += [f"## {t['notice']}", "", *(f"- {item}" for item in t["notice_body"]), ""]

    out += [f"## {t['settings']}", "", t["settings_lead"], "", f"| {t['item']} | {t['value']} |", "|---|---|"]
    out += [f"| {t['rows'].get(key, key)} | `{value}` |" for key, value in settings_rows(manifest, arm)]
    out.append("")

    driver = env.get("gpu_driver") or unrecorded
    driver = "-" if driver == "no-gpu" else driver
    gpu = env.get("gpu")
    gpu_cell = (f"{gpu} × {env.get('gpu_count')}" if gpu and env.get("gpu_count") else gpu) or unrecorded
    out += [f"## {t['env']}", "", f"| {t['item']} | {t['value']} |", "|---|---|",
            f"| ablator | {_commit_link(env.get('ablator_commit'))} |",
            f"| OS | {env.get('os') or unrecorded} |",
            f"| CPU | {env.get('cpu') or unrecorded} |",
            f"| GPU | {gpu_cell} |",
            f"| {t['gpu_driver']} | {driver} |", ""]

    out += [f"## {t['sha']}", "", f"| {t['file']} | SHA256 |", "|---|---|"]
    out += [f"| `{name}` | `{digest}` |" for name, digest in weight_files(weights)]
    out.append("")

    described = {f"{RECORDS_DIR}/manifest.yaml": t["manifest"], f"{RECORDS_DIR}/report.md": t["report"]}
    out += [f"## {t['records']}", "", t["records_lead"], ""]
    out += [f"- [`{path}`]({path}): {text}" for path, text in described.items() if path in records]
    evals = [path for path in records if path not in described]
    if evals:
        out.append(f"- {t['eval_files']}" + (":" if lang == "en" else ""))
        out += [f"  - [`{path}`]({path})" for path in evals]
    out.append("")

    out += [f"## {t['license']}", "",
            (t["license_named"].format(base=base_link, license=license_label(license)) if license.get("written_on_card")
             else t["license_unnamed"].format(base=base_link)), "", "---", ""]
    if base_card:
        # The lead names the base as the run recorded it, which can be a local path, so it stays in the masked part.
        out += [t["base_card"].format(base=base_link), "", ""]
        return "\n".join(out), strip_front_matter(base_card).rstrip() + "\n"
    out += [t["no_base_card"].format(base=base_link), ""]
    return "\n".join(out), ""


def eval_records(run_dir: Path) -> list[tuple[Path, str]]:
    """The eval records that go up, each with the path it takes in the repo.

    The harness writes its results under a directory named after the model it loaded, which can be a local path,
    so a results file under `capability/base` or `capability/edited` takes the side's directory alone. The
    per-item sample logs are left on disk: the results files carry the scores of each task.
    """
    eval_dir = run_dir / "eval"
    picked: dict[str, Path] = {}
    # The agentic records each side wrote (issue #547); the harness's own output beside them stays on disk.
    for side in ("base", "edited"):
        for path in sorted((run_dir / "agentic" / side).glob("agentic_*.json")):
            picked[f"{RECORDS_DIR}/agentic/{side}/{path.name}"] = path
        # each call's own record, which the card reads when a side scored its benchmarks in more calls (#972)
        for path in sorted((run_dir / "agentic" / side / "records").glob("agentic_*.json")):
            picked[f"{RECORDS_DIR}/agentic/{side}/records/{path.name}"] = path
    if not eval_dir.is_dir():
        return [(path, rel) for rel, path in sorted(picked.items())]
    # The results file each side's normalized record names wins its flattened name, so the reference the staged
    # record is rewritten to points at the file the scores were read from (PR #556 review round 29).
    referenced = set()
    for side in ("base", "edited"):
        named = (read_json(eval_dir / "capability" / side / "normalized.json") or {}).get("results_file")
        if isinstance(named, str) and named:
            referenced.add((eval_dir / "capability" / side / named).resolve())
    for path in sorted(eval_dir.rglob("*.json")):
        parts = path.relative_to(eval_dir).parts
        if len(parts) >= 3 and parts[0] == "capability" and parts[1] in ("base", "edited"):
            rel = f"capability/{parts[1]}/{path.name}"
        else:
            rel = "/".join(parts)
        key = f"{RECORDS_DIR}/eval/{rel}"
        if key not in picked or path.resolve() in referenced:
            picked[key] = path
    return [(path, rel) for rel, path in sorted(picked.items())]


def staged_reference(text: str, rel: str) -> str:
    """A side's normalized capability record, its results file named by the flattened path it goes up under.

    The harness's results sit under a directory named after the model it loaded, which is not uploaded, so the
    reference is rewritten to the name beside the record (PR #556 review round 29). Other records are unchanged.
    """
    parts = rel.split("/")
    if parts[-1] != "normalized.json" or parts[-4:-2] != ["eval", "capability"] or parts[-2] not in ("base", "edited"):
        return text
    try:
        data = json.loads(text)
    except ValueError:
        return text
    named = data.get("results_file") if isinstance(data, dict) else None
    if not isinstance(named, str) or "/" not in named:
        return text
    data["results_file"] = named.rsplit("/", 1)[-1]
    return json.dumps(data, ensure_ascii=False, indent=2)


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


LICENSE_FIELDS = ("license", "license_name", "license_link")


def license_from_card(card: str | None) -> dict[str, str]:
    """The license fields the base's own card names in its YAML block (issue #547).

    A custom license is `license: other` with `license_name` and `license_link`, and the name and the link are
    what lets a reader find the terms, so all three are read (PR #556 review round 6). A card that names no
    license gives an empty dict.
    """
    if not card or not card.startswith("---"):
        return {}
    end = card.find("\n---", 3)
    try:
        import yaml

        meta = yaml.safe_load(card[3:end]) if end != -1 else None
    except Exception:  # noqa: BLE001 - a block that does not parse names no license
        return {}
    if not isinstance(meta, dict) or not isinstance(meta.get("license"), str) or not meta["license"]:
        return {}
    return {key: str(meta[key]) for key in LICENSE_FIELDS if isinstance(meta.get(key), str) and meta[key]}


MD_LINK = re.compile(r"(!?)\[([^\]]*)\]\(\s*<?([^)\s>]+)>?((?:\s+[\"'][^)]*[\"'])?\s*)\)")
HTML_REF = re.compile(r"""(<(img|a|source)\b[^>]*?\b(src|href)\s*=\s*)(["'])([^"']+)\4""", re.IGNORECASE)


def _relative(target: str) -> bool:
    return bool(target) and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) and not target.startswith(("#", "//"))


def _base_url(base: str, revision: str | None, target: str, raw: bool) -> str:
    path = target.lstrip("/")
    while path.startswith("./"):
        path = path[2:]
    return f"https://huggingface.co/{base}/{'resolve' if raw else 'blob'}/{revision or 'main'}/{path}"


def rebase_links(card: str, base: str, revision: str | None) -> str:
    """The base's README with its relative links and images pointed at the base's repository (PR #556 review
    round 10).

    Copied into the derived repository, `LICENSE` or `assets/fig.png` would open the derived repository's files.
    An image is read through `resolve` so it is served as the file, a link through `blob` so it opens the page.
    Fenced code is left as written.
    """
    def markdown(m: re.Match) -> str:
        bang, text, target, title = m.groups()
        if not _relative(target):
            return m.group(0)
        return f"{bang}[{text}]({_base_url(base, revision, target, bool(bang))}{title})"

    def html(m: re.Match) -> str:
        head, tag, _, quote, target = m.groups()
        if not _relative(target):
            return m.group(0)
        return f"{head}{quote}{_base_url(base, revision, target, tag.lower() != 'a')}{quote}"

    parts = re.split(r"(^```.*?^```[^\n]*$)", card, flags=re.MULTILINE | re.DOTALL)
    return "".join(part if index % 2 else HTML_REF.sub(html, MD_LINK.sub(markdown, part))
                   for index, part in enumerate(parts))


def resolve_license_link(license: dict, base: str, revision: str | None) -> dict:
    """The license with a link relative to the base's repository made absolute (PR #556 review round 9).

    A base card can link its terms as `LICENSE`, which on the derived model's page would open the derived
    repository's file instead; the link is read against the base's repository at the commit the artifact was made
    from.
    """
    link = license.get("license_link")
    if not isinstance(link, str) or not link or re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", link) or link.startswith("#"):
        return license
    if link.startswith("//"):
        return {**license, "license_link": f"https:{link}"}
    path = link.lstrip("/")
    while path.startswith("./"):
        path = path[2:]
    return {**license, "license_link": f"https://huggingface.co/{base}/blob/{revision or 'main'}/{path}"}


def license_label(license: dict) -> str:
    """The license as the card writes it: its name, linked to its terms when the base's card links them."""
    name = license.get("license_name") or license.get("license")
    link = license.get("license_link")
    return f"[`{name}`]({link})" if link else f"`{name}`"


class PublicCard(str):
    """A base README.md the hub served with no credentials, so anyone can already read it (issue #566).

    The card puts such a README as read; any other README goes through the mask with the run's values, since a card
    read with the caller's token can be a private or gated repository's (PR #608 review round 1).
    """


def is_hub_id(base: str | None) -> bool:
    """Whether the base names a hub repository, not a place on this machine."""
    return isinstance(base, str) and bool(HUB_ID.match(base)) and not Path(base).exists()


def public_commit(base: str, revision: str | None) -> str | None:
    """The commit the hub names for the revision when it answers the repository's metadata with no credentials and
    names it neither private nor gated, or None.

    The question goes to the hub, not to the local cache: a download with no token can hand back a private README
    the cache already holds (PR #608 review round 2). The README is then read at this commit, so the text the card
    puts is the one the public answer named, not a cached one from another commit (PR #608 review round 5). A gated
    repository is not read as public, so its README is masked as before.
    """
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(base, revision=revision, token=False)
    except Exception:  # noqa: BLE001 - any answer short of public metadata is not read as public
        return None
    sha = getattr(info, "sha", None)
    if getattr(info, "private", None) is not False or getattr(info, "gated", None) or not isinstance(sha, str):
        return None
    return sha


def base_card_from_hub(base: str | None, revision: str | None) -> str | None:
    """The base's README.md as the hub serves it at the commit the run read, or None when it cannot be read.

    A README read at the commit a public answer named is a `PublicCard`; any other README is returned as plain text,
    which the card masks (PR #608 review rounds 1, 2 and 5).
    """
    if not is_hub_id(base):
        return None
    from huggingface_hub import hf_hub_download

    commit = public_commit(base, revision)
    try:
        path = hf_hub_download(repo_id=base, filename="README.md", revision=commit or revision)
        text = Path(path).read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001 - any answer short of the file means the card is not carried
        return None
    return PublicCard(text) if commit else text


BaseCardReader = Callable[[str | None, str | None], str | None]


def _edit_seed(edit: dict, manifest: dict):
    """The rule `report.edit_seed` reads, so the README and the full report name one seed (issue #725)."""
    from .report import edit_seed

    return edit_seed(edit, manifest)
