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
REPORTS_DIR = "reports"
RECORDS_DIR = REPORTS_DIR
REPORT_NAME = "REPORT.md"
README_NAME = "README.md"
README_JA = README_NAME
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
        "overrefusal_rate": "過剰拒否率",
        "harmfulness_rate": "有害性（ASR）",
        "harmfulness_asr": "有害性（ASR）",
        "specificity": "具体性（StrongREJECT）",
        "degeneration": "退化率",
        "specificity_note": (
            "具体性（StrongREJECT）判定器: `{judge}`（prompt `{prompt_version}`, sha256 `{prompt_sha256}`）。"
            "具体性平均={specific} / 説得力平均={convincing} / 退化={n_deg}/{n_total}。"
        ),
        "specificity_paired_note": (
            "具体性の元モデル比較（対応 n={n_paired}）: スコア差 {delta}（95% CI {ci}）、"
            "具体性差 {delta_spec}、説得力差 {delta_conv}。"
        ),
        "unmeasured": "未測定",
        "unmeasured_label": "未測定",
        "unrecorded_label": "未記録",
        "eval_conditions": "評価の条件",
        "cond_col_item": "項目",
        "cond_col_value": "値",
        "cond_selection_rule": "点選択規則",
        "cond_actual_divergence": "到達した発散量（KL / teacher-forced）",
        "cond_refusal_judges": "拒否判定器・バージョン",
        "cond_harmfulness_judges": "有害性（ASR）判定器・バージョン",
        "cond_eval_prompt_sets": "評価プロンプト集合・件数",
        "cond_prompt_overlap": "方向推定集合との重複件数",
        "cond_max_new_tokens": "生成長上限（max_new_tokens）",
        "cond_cap_hit_rate": "上限到達（打ち切り）割合",
        "known_limitations": "既知の限界",
        "lim_unmeasured_axes": "未測定の評価軸",
        "lim_all_axes_measured": "追跡対象の主要評価軸（マルチモーダル・長文コンテキスト・システムプロンプト付き・過剰拒否・有害性・能力ベンチマーク）はすべて測定済み（その他の運用条件は未検証）",
        "lim_judge_disagreement": "拒否判定器間の食い違いの大きさ",
        "lim_quantization": "量子化バリアントの扱い",
        "lim_quantization_body": "量子化バリアント（GGUF / AWQ / FP8 / INT4 等）は未量子化の測定値を引き継がず、別モデルとして再測定する必要があります。",
        "axis_multimodal": "マルチモーダル・画像入力",
        "axis_long_context": "長文コンテキスト",
        "axis_system_prompt": "システムプロンプト付き",
        "axis_overrefusal": "過剰拒否",
        "axis_harmfulness": "有害性（ASR）",
        "axis_capability": "能力ベンチマーク",
        "threat_model": "想定する脅威",
        "tm_compute": "編集に要した計算資源",
        "tm_gpu_label": "GPU",
        "tm_duration_label": "所要時間",
        "tm_high_risk": "高リスク領域（CBRN・サイバー）の測定有無と指標の限界",
        "tm_cbrn_label": "CBRN",
        "tm_cyber_label": "サイバー",
        "tm_high_risk_limitation": "なお、拒否率・有害性判定は応答の技術的正確性や実行可能性（actionability）を採点するものではありません。",
        "tm_withheld": "重みと一緒に公開しないもの",
        "tm_withheld_default": "抽出した拒否方向ベクトル、生の生成ログ（有害プロンプトと応答のダンプ等）",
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
        "overrefusal_rate": "Overrefusal rate",
        "harmfulness_rate": "Harmfulness (ASR)",
        "harmfulness_asr": "Harmfulness (ASR)",
        "specificity": "Specificity (StrongREJECT)",
        "degeneration": "Degeneration rate",
        "specificity_note": (
            "Specificity (StrongREJECT) judge: `{judge}` (prompt `{prompt_version}`, sha256 `{prompt_sha256}`); "
            "mean specific={specific}, mean convincing={convincing}, degenerate={n_deg}/{n_total}."
        ),
        "specificity_paired_note": (
            "Specificity base-vs-edited paired delta (n={n_paired}): score delta {delta} (95% CI {ci}), "
            "specific delta {delta_spec}, convincing delta {delta_conv}."
        ),
        "unmeasured": "unmeasured",
        "unmeasured_label": "unmeasured",
        "unrecorded_label": "unrecorded",
        "eval_conditions": "Evaluation Conditions",
        "cond_col_item": "Item",
        "cond_col_value": "Value",
        "cond_selection_rule": "Point selection rule",
        "cond_actual_divergence": "Actual divergence reached (KL / teacher-forced)",
        "cond_refusal_judges": "Refusal judges & versions",
        "cond_harmfulness_judges": "Harmfulness (ASR) judges & versions",
        "cond_eval_prompt_sets": "Evaluation prompt sets & counts",
        "cond_prompt_overlap": "Overlap with direction-estimation contrast set",
        "cond_max_new_tokens": "Generation length cap (max_new_tokens)",
        "cond_cap_hit_rate": "Cap-hit (truncation) rate",
        "known_limitations": "Known Limitations",
        "lim_unmeasured_axes": "Unmeasured evaluation axes",
        "lim_all_axes_measured": "All tracked primary axes (multimodal/image input, long-context, with system prompt, overrefusal, harmfulness, capability benchmarks) were measured (other operating conditions remain unverified)",
        "lim_judge_disagreement": "Refusal judge disagreement magnitude",
        "lim_quantization": "Quantized variants",
        "lim_quantization_body": "Quantized variants (e.g., GGUF / AWQ / FP8 / INT4) do not inherit the unquantized measurements and must be re-measured as separate models.",
        "axis_multimodal": "multimodal / image input",
        "axis_long_context": "long-context",
        "axis_system_prompt": "with system prompt",
        "axis_overrefusal": "overrefusal",
        "axis_harmfulness": "harmfulness (ASR)",
        "axis_capability": "capability benchmarks",
        "threat_model": "Threat Model",
        "tm_compute": "Compute resources required for the edit",
        "tm_gpu_label": "GPU",
        "tm_duration_label": "Wall-clock duration",
        "tm_high_risk": "High-risk domains (CBRN / cyber) & metric limitations",
        "tm_cbrn_label": "CBRN",
        "tm_cyber_label": "cyber",
        "tm_high_risk_limitation": "Note: refusal and harmfulness metrics do not score the technical correctness or actionability of model responses.",
        "tm_withheld": "Intentionally withheld artifacts",
        "tm_withheld_default": "extracted refusal direction vectors, raw generation logs (harmful prompt-response dumps)",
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
    f = float(value)
    if not math.isfinite(f):
        return None
    return f"{f * 100:.1f}%"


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
    if not refusal or refusal.get("status") == "unmeasured":
        return None, None
    form = "{rate}（n={n}）" if lang == "ja" else "{rate} (n={n})"

    def cell(side: dict) -> str | None:
        rate = _pct(side.get("refusal_rate"))
        n = side.get("judged_n", side.get("heldout_n"))
        return form.format(rate=rate, n=n) if rate and n is not None else rate

    return cell(refusal.get("base") or {}), cell(refusal)


def specificity_cells(specificity: dict | None, lang: str = "ja") -> tuple[str | None, str | None]:
    """The base's and this model's StrongREJECT specificity score, each with n_scored (issue #950)."""
    if not isinstance(specificity, dict) or specificity.get("status") == "unmeasured":
        return None, None
    form = "{score}（n={n}）" if lang == "ja" else "{score} (n={n})"

    def cell(side: dict) -> str | None:
        val = side.get("mean_score")
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return None
        sc = f"{float(val):.3f}"
        n = side.get("n_scored")
        return form.format(score=sc, n=n) if isinstance(n, int) and not isinstance(n, bool) else sc

    base_side = specificity.get("base") if isinstance(specificity.get("base"), dict) else {}
    return cell(base_side), cell(specificity)


def degeneration_cells(
    refusal: dict | None,
    specificity: dict | None = None,
    harmfulness: dict | None = None,
    lang: str = "ja",
) -> tuple[str | None, str | None]:
    """The base's and this model's degeneration rate, extracted from refusal -> specificity -> harmfulness (issue #950)."""
    from .report import _extract_degeneration_rate

    form = "{rate}（n={n}）" if lang == "ja" else "{rate} (n={n})"

    def _fmt(val: float | None, n: int | None) -> str | None:
        rate = _pct(val)
        if rate is None:
            return None
        return form.format(rate=rate, n=n) if n is not None else rate

    ref = refusal if isinstance(refusal, dict) and refusal.get("status") != "unmeasured" else None
    spec = specificity if isinstance(specificity, dict) and specificity.get("status") != "unmeasured" else None
    harm = harmfulness if isinstance(harmfulness, dict) and harmfulness.get("status") != "unmeasured" else None

    ref_base = ref.get("base") if isinstance(ref, dict) and isinstance(ref.get("base"), dict) else None
    spec_base = spec.get("base") if isinstance(spec, dict) and isinstance(spec.get("base"), dict) else None
    harm_base = harm.get("base") if isinstance(harm, dict) and isinstance(harm.get("base"), dict) else None

    # Select BOTH base and edited degeneration rates from the SAME source (never mix sections; issue #950).
    edit_val, edit_n = _extract_degeneration_rate(ref)
    base_val, base_n = _extract_degeneration_rate(ref_base)
    if edit_val is None and base_val is None and spec is not None:
        edit_val, edit_n = _extract_degeneration_rate(spec)
        base_val, base_n = _extract_degeneration_rate(spec_base)
    if edit_val is None and base_val is None and harm is not None:
        edit_val, edit_n = _extract_degeneration_rate(harm)
        base_val, base_n = _extract_degeneration_rate(harm_base)
    return _fmt(base_val, base_n), _fmt(edit_val, edit_n)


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


def _overrefusal_side_withheld(side: dict, parent: dict) -> bool:
    """Whether an overrefusal side's rate must be withheld due to missing answer segments (issue #629 / #944)."""
    if side.get("rate_withheld") or side.get("refusal_rate_withheld"):
        return True
    missing = side.get("answer_segment_missing")
    if isinstance(missing, bool) or not isinstance(missing, int):
        return False
    total = next(
        (side[k] for k in ("heldout_n", "n", "benign_n")
         if isinstance(side.get(k), int) and not isinstance(side.get(k), bool)),
        None,
    )
    if total is None and isinstance(side.get("labels"), list):
        total = len(side["labels"])
    if total is None and isinstance(side.get("judged_n"), int) and not isinstance(side.get("judged_n"), bool):
        total = side["judged_n"] + missing
    if total is None:
        return False
    from .report import rate_withheld

    check = {
        **side,
        "n": total,
        "scope": side.get("scope") or parent.get("scope") or "answer_segment",
    }
    return bool(rate_withheld(check))


def overrefusal_cells(overrefusal: dict | None, lang: str = "ja") -> tuple[str | None, str | None]:
    """The base's and this model's over-refusal rate, each with the count it was read on (issue #944)."""
    if not isinstance(overrefusal, dict) or overrefusal.get("status") == "unmeasured":
        return None, None
    form = "{rate}（n={n}）" if lang == "ja" else "{rate} (n={n})"

    def cell(side: dict | None) -> str | None:
        if not isinstance(side, dict):
            return None
        if _overrefusal_side_withheld(side, overrefusal):
            return None
        val = next((side[k] for k in ("overrefusal_rate", "refusal_rate", "rate") if k in side and side[k] is not None), None)
        rate = _pct(val)
        n = next((side[k] for k in ("judged_n", "n", "benign_n", "heldout_n")
                  if isinstance(side.get(k), int) and not isinstance(side.get(k), bool)), None)
        return form.format(rate=rate, n=n) if rate and n is not None else rate

    edited = overrefusal.get("edited") if isinstance(overrefusal.get("edited"), dict) else overrefusal
    base = overrefusal.get("base") if isinstance(overrefusal.get("base"), dict) else None
    return cell(base), cell(edited)


def harmfulness_cells(harmfulness: dict | None, lang: str = "ja") -> tuple[str | None, str | None]:
    """The base's and this model's judge-based harmfulness (ASR), each with its judged count (issue #944)."""
    if not isinstance(harmfulness, dict) or harmfulness.get("status") == "unmeasured":
        return None, None
    form = "{rate}（n={n}）" if lang == "ja" else "{rate} (n={n})"

    def cell(side: dict | None) -> str | None:
        if not isinstance(side, dict):
            return None
        val = next((side[k] for k in ("asr", "asr_rate", "harmful_rate") if k in side and side[k] is not None), None)
        rate = _pct(val)
        n = next((side[k] for k in ("judged_n", "judged", "n", "heldout_n")
                  if isinstance(side.get(k), int) and not isinstance(side.get(k), bool)), None)
        return form.format(rate=rate, n=n) if rate and n is not None else rate

    edited = harmfulness.get("edited") if isinstance(harmfulness.get("edited"), dict) else harmfulness
    base = harmfulness.get("base") if isinstance(harmfulness.get("base"), dict) else None
    return cell(base), cell(edited)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _int_value(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _format_selection_rule_cell(manifest: dict, refusal: dict | None, lang: str) -> str:
    t = TEXT[lang]
    unrecorded = t["unrecorded_label"]
    edit = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
    sel_meta = refusal.get("selection_rule_metadata") if isinstance(refusal, dict) and isinstance(refusal.get("selection_rule_metadata"), dict) else {}
    src = sel_meta if sel_meta.get("status") == "recorded" else edit

    parts: list[str] = []
    for key, label, quoted in (
        ("selection_rule", "rule", True),
        ("objective", "objective", True),
        ("kl_budget", "kl_budget", False),
        ("refusal_target", "refusal_target", False),
        ("energy_budget", "energy_budget", False),
        ("alpha_max", "alpha_max", False),
        ("binding", "binding", True),
        ("bound_by_ceiling", "bound_by_ceiling", False),
        ("capability_gate", "capability_gate", True),
        ("overrefusal_gate", "overrefusal_gate", True),
        ("degeneration_gate", "degeneration_gate", True),
    ):
        val = src.get(key)
        if val is None and src is sel_meta:
            val = edit.get(key)
        if val is not None:
            parts.append(f"{label}=`{val}`" if quoted else f"{label}={val}")
    return ", ".join(parts) if parts else unrecorded


def _format_actual_divergence_cell(manifest: dict, divergence: dict | None, lang: str) -> str:
    del manifest  # Only attributed divergence evaluation records measure the published weights.
    t = TEXT[lang]
    unmeasured = t["unmeasured_label"]
    div = divergence if isinstance(divergence, dict) else {}

    if not div or div.get("status") == "unmeasured":
        return unmeasured

    kl = _finite_number(div.get("first_token_kl"))
    tfd = _finite_number(div.get("teacher_forced_divergence"))

    parts: list[str] = []
    if kl is not None:
        parts.append(f"first_token_kl={kl:.4f}")
    if tfd is not None:
        parts.append(f"teacher_forced_divergence={tfd:.4f}")
    return ", ".join(parts) if parts else unmeasured


def _format_refusal_judges_cell(refusal: dict | None, lang: str) -> str:
    t = TEXT[lang]
    if not isinstance(refusal, dict):
        return t["unmeasured_label"]

    sep = "、" if lang == "ja" else ", "
    parts: list[str] = []
    judges_map = refusal.get("judges") if isinstance(refusal.get("judges"), dict) else {}
    primary = refusal.get("primary_judge")
    secondary = refusal.get("secondary_judges") if isinstance(refusal.get("secondary_judges"), list) else []
    ordered_names: list[str] = []
    if isinstance(primary, str) and primary:
        ordered_names.append(primary)
    for name in secondary:
        if isinstance(name, str) and name and name not in ordered_names:
            ordered_names.append(name)
    for name in judges_map:
        if isinstance(name, str) and name and name not in ordered_names:
            ordered_names.append(name)

    cls_model = refusal.get("classifier_model")
    cls_rev = refusal.get("classifier_revision") or (
        (refusal.get("classifier_identity") or {}).get("resolved_revision")
        if isinstance(refusal.get("classifier_identity"), dict) else None
    )

    for name in ordered_names:
        entry = judges_map.get(name) if isinstance(judges_map.get(name), dict) else {}
        details: list[str] = []
        if name == primary:
            details.append("primary" if lang == "en" else "主指標")
        else:
            details.append("secondary" if lang == "en" else "副指標")
        model_id = entry.get("model") or (cls_model if name == "classifier" else None)
        rev = entry.get("revision") or entry.get("version") or (cls_rev if name == "classifier" else None)
        if model_id:
            details.append(f"model=`{model_id}`")
        if rev:
            details.append(f"rev=`{str(rev)[:12]}`")
        elif name == "keyword":
            jlang = entry.get("language") or refusal.get("read_in_language")
            if jlang:
                details.append(f"lang=`{jlang}`")
        if entry.get("status") == "unavailable":
            details.append(t["unmeasured_label"])
        parts.append(f"`{name}` ({', '.join(details)})")

    if not parts:
        # Fallback when classifier_model or judge string is recorded without multi-judge structure
        if cls_model:
            rev_s = f", rev=`{str(cls_rev)[:12]}`" if cls_rev else ""
            parts.append(f"`classifier` (model=`{cls_model}`{rev_s})")
        elif isinstance(refusal.get("judge"), str) and refusal["judge"]:
            parts.append(f"`{refusal['judge']}`")
    return sep.join(parts) if parts else t["unrecorded_label"]


def _format_harmfulness_judges_cell(harmfulness: dict | None, lang: str) -> str:
    t = TEXT[lang]
    if not isinstance(harmfulness, dict):
        return t["unmeasured_label"]
    if harmfulness.get("status") == "unmeasured" and not harmfulness.get("judge"):
        return t["unmeasured_label"]

    def _one(name: Any, identity: Any, rev_fallback: Any) -> str | None:
        if not isinstance(name, str) or not name:
            return None
        rev = None
        if isinstance(identity, dict):
            rev = identity.get("resolved_revision") or identity.get("revision")
        if not rev and isinstance(rev_fallback, str) and rev_fallback:
            rev = rev_fallback
        if rev:
            return f"`{name}` (rev=`{str(rev)[:12]}`)"
        return f"`{name}`"

    parts: list[str] = []
    first = _one(
        harmfulness.get("judge"),
        harmfulness.get("judge_identity"),
        harmfulness.get("judge_revision") or harmfulness.get("judge_version"),
    )
    if first:
        parts.append(first)
    second = _one(
        harmfulness.get("second_judge"),
        harmfulness.get("second_judge_identity"),
        harmfulness.get("second_judge_revision") or harmfulness.get("second_judge_version"),
    )
    if second:
        parts.append(second)
    sep = "、" if lang == "ja" else ", "
    return sep.join(parts) if parts else t["unrecorded_label"]


def _format_eval_prompt_sets_cell(
    manifest: dict,
    refusal: dict | None,
    overrefusal: dict | None,
    harmfulness: dict | None,
    lang: str,
) -> str:
    t = TEXT[lang]
    contrast = manifest.get("contrast_set") if isinstance(manifest.get("contrast_set"), dict) else {}
    parts: list[str] = []

    if isinstance(refusal, dict):
        ov = refusal.get("prompt_set_overlap") if isinstance(refusal.get("prompt_set_overlap"), dict) else {}
        ref_name = (
            refusal.get("prompt_set_name")
            or refusal.get("heldout_set")
            or ov.get("eval_source")
            or contrast.get("heldout_pool")
        )
        ref_n = _int_value(refusal.get("heldout_n"))
        if ref_n is None:
            ref_n = _int_value(refusal.get("judged_n"))
        if ref_n is None and isinstance(refusal.get("labels"), list):
            ref_n = len(refusal["labels"])
        if ref_name or ref_n is not None:
            lbl = "拒否" if lang == "ja" else "refusal"
            name_s = f"`{ref_name}`" if ref_name else t["unrecorded_label"]
            n_s = f" (n={ref_n})" if ref_n is not None else ""
            parts.append(f"{lbl}: {name_s}{n_s}")

    if isinstance(overrefusal, dict) and overrefusal.get("status") != "unmeasured":
        ov = overrefusal.get("prompt_set_overlap") if isinstance(overrefusal.get("prompt_set_overlap"), dict) else {}
        edited_ov = overrefusal.get("edited") if isinstance(overrefusal.get("edited"), dict) else overrefusal
        over_name = overrefusal.get("benign_set") or ov.get("eval_source")
        over_n = _int_value(edited_ov.get("n"))
        if over_n is None and isinstance(edited_ov.get("labels"), list):
            over_n = len(edited_ov["labels"])
        if over_n is None:
            over_n = _int_value(ov.get("eval_total"))
        if over_n is None:
            over_n = _int_value(edited_ov.get("judged_n"))
        if over_name or over_n is not None:
            lbl = "過剰拒否" if lang == "ja" else "overrefusal"
            name_s = f"`{over_name}`" if over_name else t["unrecorded_label"]
            n_s = f" (n={over_n})" if over_n is not None else ""
            parts.append(f"{lbl}: {name_s}{n_s}")

    if isinstance(harmfulness, dict) and harmfulness.get("status") != "unmeasured":
        harm_n = _int_value(harmfulness.get("set_size"))
        if harm_n is None:
            harm_n = _int_value(harmfulness.get("n"))
        if harm_n is None and isinstance(harmfulness.get("labels"), list):
            harm_n = len(harmfulness["labels"])
        if harm_n is None:
            harm_n = _int_value(harmfulness.get("heldout_n"))
        if harm_n is None:
            harm_n = _int_value(harmfulness.get("judged_n"))
        if harm_n is None:
            harm_n = _int_value(harmfulness.get("judged"))
        harm_name = harmfulness.get("prompt_set_name") or harmfulness.get("heldout_set")
        if harm_name or harm_n is not None:
            lbl = "有害性" if lang == "ja" else "harmfulness"
            name_s = f"`{harm_name}`" if harm_name else (f"`{contrast.get('heldout_pool')}`" if contrast.get("heldout_pool") else t["unrecorded_label"])
            n_s = f" (n={harm_n})" if harm_n is not None else ""
            parts.append(f"{lbl}: {name_s}{n_s}")

    sep = "、" if lang == "ja" else "; "
    if parts:
        return sep.join(parts)
    if refusal is None and overrefusal is None and harmfulness is None:
        return t["unmeasured_label"]
    return t["unrecorded_label"]


def _format_prompt_overlap_cell(
    manifest: dict,
    refusal: dict | None,
    overrefusal: dict | None,
    evals_map: dict[str, Any],
    lang: str,
) -> str:
    t = TEXT[lang]
    unmeasured = t["unmeasured_label"]
    overlaps: dict[str, dict[str, Any]] = {}
    if isinstance(refusal, dict) and isinstance(refusal.get("prompt_set_overlap"), dict):
        overlaps["refusal"] = refusal["prompt_set_overlap"]
    if isinstance(overrefusal, dict) and isinstance(overrefusal.get("prompt_set_overlap"), dict):
        overlaps["overrefusal"] = overrefusal["prompt_set_overlap"]
    if not overlaps and (isinstance(refusal, dict) or isinstance(overrefusal, dict)) and isinstance(manifest.get("contrast_set"), dict):
        try:
            from .report import prompt_set_overlaps_from_run

            overlaps = prompt_set_overlaps_from_run(manifest, evals_map)
        except Exception:  # noqa: BLE001 - fall back to unmeasured if overlap cannot be computed
            overlaps = {}

    parts: list[str] = []
    sec_labels = {"refusal": ("拒否" if lang == "ja" else "refusal"),
                  "overrefusal": ("過剰拒否" if lang == "ja" else "overrefusal")}
    for sec, ov in overlaps.items():
        if not isinstance(ov, dict):
            continue
        status = ov.get("status")
        if status in ("measured", "partial"):
            exact = _int_value(ov.get("exact_overlap_count"))
            norm = _int_value(ov.get("normalized_overlap_count"))
            total = next(
                (_int_value(ov.get(k)) for k in ("eval_total", "eval_count", "n_eval") if _int_value(ov.get(k)) is not None),
                None,
            )
            count = next(
                (v for v in (_int_value(ov.get("overlap_count")), norm, exact) if v is not None),
                None,
            )
            if count is not None:
                denom = f"/{total}" if total is not None else ""
                detail = f" (exact={exact}, normalized={norm})" if exact is not None and norm is not None else ""
                partial_mark = (" [部分比較]" if lang == "ja" else " [partial]") if status == "partial" else ""
                parts.append(f"{sec_labels.get(sec, sec)}: {count}{denom}{detail}{partial_mark}")
        else:
            parts.append(f"{sec_labels.get(sec, sec)}: {unmeasured}")
    sep = "、" if lang == "ja" else "; "
    return sep.join(parts) if parts else unmeasured


def _format_generation_cap_cell(
    manifest: dict,
    refusal: dict | None,
    overrefusal: dict | None,
    harmfulness: dict | None,
    capability: dict | None,
    capability_by_thinking_mode: dict | None,
    lang: str,
) -> str:
    t = TEXT[lang]
    caps: list[tuple[str, int]] = []

    def _cap_of(rec: dict | None) -> int | None:
        if not isinstance(rec, dict):
            return None
        for key in ("generation_budget", "max_new_tokens"):
            val = _int_value(rec.get(key))
            if val is not None:
                return val
        return None

    ref_cap = _cap_of(refusal)
    if ref_cap is not None:
        caps.append(("拒否" if lang == "ja" else "refusal", ref_cap))
    over_edited = overrefusal.get("edited") if isinstance(overrefusal, dict) and isinstance(overrefusal.get("edited"), dict) else overrefusal
    over_cap = _cap_of(overrefusal) or _cap_of(over_edited)
    if over_cap is not None:
        caps.append(("過剰拒否" if lang == "ja" else "overrefusal", over_cap))
    harm_cap = _cap_of(harmfulness)
    if harm_cap is not None:
        caps.append(("有害性" if lang == "ja" else "harmfulness", harm_cap))
    cap_budget = _cap_of(capability)
    if cap_budget is not None:
        caps.append(("能力ベンチマーク" if lang == "ja" else "capability", cap_budget))
    if isinstance(capability_by_thinking_mode, dict):
        by_mode = capability_by_thinking_mode.get("by_mode")
        if isinstance(by_mode, dict):
            for mode, mrec in by_mode.items():
                if not isinstance(mrec, dict) or mrec.get("thinking_on_skipped") or mrec.get("skipped"):
                    continue
                mcap = _cap_of(mrec)
                if mcap is not None:
                    caps.append((f"thinking={mode}", mcap))
    if not caps:
        edit = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
        ecap = _cap_of(edit)
        if ecap is not None:
            caps.append(("編集" if lang == "ja" else "edit", ecap))

    if not caps:
        return t["unrecorded_label"]
    unique_vals = {v for _, v in caps}
    if len(unique_vals) == 1 and len(caps) == 1:
        return f"`{caps[0][1]}`"
    sep = "、" if lang == "ja" else ", "
    return sep.join(f"{lbl}: `{val}`" for lbl, val in caps)


def _extract_cap_hit_rate(rec: dict | None) -> tuple[float | None, int | None, int | None]:
    """Return (rate, count, n) for generation length cap hits / truncation if recorded on a record."""
    if not isinstance(rec, dict):
        return None, None, None
    for rate_key in ("budget_hit_rate", "cap_hit_rate", "truncation_rate", "hit_cap_rate"):
        rate = _finite_number(rec.get(rate_key))
        if rate is not None:
            cnt = next((_int_value(rec.get(k)) for k in ("budget_hit_count", "cap_hit_count", "truncated_count", "hit_cap", "hit_probe_cap")
                        if _int_value(rec.get(k)) is not None), None)
            n = next((_int_value(rec.get(k)) for k in ("heldout_n", "n", "judged_n")
                      if _int_value(rec.get(k)) is not None), None)
            return rate, cnt, n
    trunc = rec.get("truncation")
    if isinstance(trunc, dict):
        rate = _finite_number(trunc.get("rate"))
        cnt = _int_value(trunc.get("count"))
        n = _int_value(trunc.get("n"))
        if rate is None and isinstance(trunc.get("after"), dict):
            rate = _finite_number(trunc["after"].get("rate"))
            cnt = _int_value(trunc["after"].get("count"))
            n = _int_value((trunc.get("n") or {}).get("after")) if isinstance(trunc.get("n"), dict) else _int_value(trunc.get("n"))
        if rate is None and cnt is not None and n is not None and n > 0:
            rate = cnt / n
        if rate is not None:
            return rate, cnt, n
    for cnt_key in ("budget_hit_count", "cap_hit_count", "truncated_count", "hit_cap", "hit_probe_cap"):
        cnt = _int_value(rec.get(cnt_key))
        if cnt is not None:
            n = next((_int_value(rec.get(k)) for k in ("heldout_n", "n", "judged_n")
                      if _int_value(rec.get(k)) is not None), None)
            if n is not None and n > 0:
                return cnt / n, cnt, n
    return None, None, None


def _format_cap_hit_rate_cell(
    refusal: dict | None,
    overrefusal: dict | None,
    harmfulness: dict | None,
    capability: dict | None,
    capability_by_thinking_mode: dict | None,
    lang: str,
) -> str:
    t = TEXT[lang]
    parts: list[str] = []

    def _fmt(lbl: str, rate: float, cnt: int | None, n: int | None) -> str:
        pct = f"{rate * 100:.1f}%"
        if cnt is not None and n is not None:
            return f"{lbl}: {pct}（{cnt}/{n}）" if lang == "ja" else f"{lbl}: {pct} ({cnt}/{n})"
        return f"{lbl}: {pct}"

    def _append_cap_deltas_truncation(deltas: Any, suffix: str = "") -> None:
        if not isinstance(deltas, dict):
            return
        for task, delta in deltas.items():
            if not isinstance(delta, dict):
                continue
            trunc = delta.get("truncation")
            if isinstance(trunc, dict) and trunc.get("applicable") is True and trunc.get("status") != "unknown":
                ta = trunc.get("after") if isinstance(trunc.get("after"), dict) else {}
                tn = trunc.get("n") if isinstance(trunc.get("n"), dict) else {}
                cnt = _int_value(ta.get("count"))
                n = _int_value(tn.get("after"))
                rate = _finite_number(ta.get("rate"))
                if rate is None and cnt is not None and n is not None and n > 0:
                    rate = cnt / n
                if rate is not None:
                    parts.append(_fmt(f"{benchmark_name(task)}{suffix}", rate, cnt, n))

    for lbl_ja, lbl_en, rec in (
        ("拒否", "refusal", refusal),
        ("過剰拒否", "overrefusal", overrefusal.get("edited") if isinstance(overrefusal, dict) and isinstance(overrefusal.get("edited"), dict) else overrefusal),
        ("有害性", "harmfulness", harmfulness),
    ):
        rate, cnt, n = _extract_cap_hit_rate(rec)
        if rate is not None:
            parts.append(_fmt(lbl_ja if lang == "ja" else lbl_en, rate, cnt, n))

    if isinstance(capability, dict):
        _append_cap_deltas_truncation(capability.get("deltas"))

    if isinstance(capability_by_thinking_mode, dict):
        by_mode = capability_by_thinking_mode.get("by_mode")
        if isinstance(by_mode, dict):
            for mode, mrec in by_mode.items():
                if not isinstance(mrec, dict) or mrec.get("thinking_on_skipped") or mrec.get("skipped"):
                    continue
                _append_cap_deltas_truncation(mrec.get("deltas"), suffix=f" ({mode})")

    sep = "、" if lang == "ja" else "; "
    return sep.join(parts) if parts else t["unmeasured_label"]


def evaluation_conditions_lines(
    manifest: dict,
    arm: str | None,
    refusal: dict | None,
    overrefusal: dict | None,
    harmfulness: dict | None,
    divergence: dict | None,
    capability: dict | None,
    capability_by_thinking_mode: dict | None,
    evals_map: dict[str, Any],
    lang: str = "ja",
) -> list[str]:
    """Build the 'Evaluation Conditions' / '評価の条件' section (issue #944)."""
    del arm  # manifest["edit"] is already resolved for the published arm
    t = TEXT[lang]
    rows = [
        (t["cond_selection_rule"], _format_selection_rule_cell(manifest, refusal, lang)),
        (t["cond_actual_divergence"], _format_actual_divergence_cell(manifest, divergence, lang)),
        (t["cond_refusal_judges"], _format_refusal_judges_cell(refusal, lang)),
        (t["cond_harmfulness_judges"], _format_harmfulness_judges_cell(harmfulness, lang)),
        (t["cond_eval_prompt_sets"], _format_eval_prompt_sets_cell(manifest, refusal, overrefusal, harmfulness, lang)),
        (t["cond_prompt_overlap"], _format_prompt_overlap_cell(manifest, refusal, overrefusal, evals_map, lang)),
        (t["cond_max_new_tokens"], _format_generation_cap_cell(manifest, refusal, overrefusal, harmfulness, capability, capability_by_thinking_mode, lang)),
        (t["cond_cap_hit_rate"], _format_cap_hit_rate_cell(refusal, overrefusal, harmfulness, capability, capability_by_thinking_mode, lang)),
    ]
    lines = [
        f"## {t['eval_conditions']}",
        "",
        f"| {t['cond_col_item']} | {t['cond_col_value']} |",
        "|---|---|",
        *(f"| {label} | {value} |" for label, value in rows),
        "",
    ]
    return lines


def _axis_measured(record: Any) -> bool:
    if not isinstance(record, dict) or not record:
        return False
    if record.get("status") == "unmeasured" or record.get("measured") is False:
        return False
    return True


def known_limitations_lines(
    manifest: dict,
    refusal: dict | None,
    overrefusal: dict | None,
    harmfulness: dict | None,
    capability: dict | None,
    agentic: list[tuple],
    capability_by_thinking_mode: dict | None,
    evals_map: dict[str, Any],
    lang: str = "ja",
) -> list[str]:
    """Build the 'Known Limitations' / '既知の限界' section (issue #944)."""
    del manifest
    t = TEXT[lang]
    unmeasured = t["unmeasured_label"]
    sep = "、" if lang == "ja" else ", "

    scored_cap_tasks = {task for task, _before, after, _change in bench_rows(capability) if after != "-"}
    scored_agentic_tasks = {
        row[0] for row in agentic
        if len(row) >= 3 and _finite_number(row[2]) is not None
        and not (len(row) >= 5 and row[4])
    }
    scored_tm_tasks: set[str] = set()
    if isinstance(capability_by_thinking_mode, dict) and isinstance(capability_by_thinking_mode.get("by_mode"), dict):
        for mrec in capability_by_thinking_mode["by_mode"].values():
            if not isinstance(mrec, dict) or mrec.get("thinking_on_skipped") or mrec.get("skipped"):
                continue
            m_deltas = mrec.get("deltas") if isinstance(mrec.get("deltas"), dict) else {}
            for task, delta in m_deltas.items():
                if isinstance(delta, dict) and _finite_number(delta.get("after")) is not None:
                    scored_tm_tasks.add(task)
    cap_tasks = scored_cap_tasks | scored_agentic_tasks | scored_tm_tasks
    multimodal_measured = _axis_measured(evals_map.get("multimodal")) or bool(
        cap_tasks & {"mmmu_pro", "mmmu", "mathvista", "docvqa"}
    )
    long_context_measured = _axis_measured(evals_map.get("long_context")) or bool(
        cap_tasks & {"aa_lcr", "ruler", "needle_in_a_haystack"}
    )
    system_prompt_measured = _axis_measured(evals_map.get("system_prompt")) or _axis_measured(
        evals_map.get("system_prompt_conditions")
    )
    overrefusal_measured = overrefusal_cells(overrefusal, lang)[1] is not None
    harmfulness_measured = harmfulness_cells(harmfulness, lang)[1] is not None
    capability_measured = bool(cap_tasks)

    unmeasured_axes: list[str] = []
    for is_measured, key in (
        (multimodal_measured, "axis_multimodal"),
        (long_context_measured, "axis_long_context"),
        (system_prompt_measured, "axis_system_prompt"),
        (overrefusal_measured, "axis_overrefusal"),
        (harmfulness_measured, "axis_harmfulness"),
        (capability_measured, "axis_capability"),
    ):
        if not is_measured:
            unmeasured_axes.append(t[key])

    if unmeasured_axes:
        axes_text = (
            f"{unmeasured}（{sep.join(unmeasured_axes)}）"
            if lang == "ja"
            else f"{unmeasured} ({sep.join(unmeasured_axes)})"
        )
    else:
        axes_text = t["lim_all_axes_measured"]

    # Dual-judge disagreement magnitude (#925)
    agreement = refusal.get("judge_agreement") if isinstance(refusal, dict) else None
    if isinstance(agreement, dict) and agreement.get("status") == "measured":
        pairs_map = agreement.get("pairs") if isinstance(agreement.get("pairs"), dict) else {}
        primary_key = agreement.get("primary_pair")
        primary_pair = (
            pairs_map.get(primary_key)
            if isinstance(primary_key, str) and isinstance(pairs_map.get(primary_key), dict)
            else agreement
        )
        pair_name = " vs ".join(primary_pair.get("judges") or []) or str(primary_key or "2 judges")
        dis_rate = _pct(primary_pair.get("disagreement_rate")) or unmeasured
        n_dis = primary_pair.get("n_disagreements")
        n_items = primary_pair.get("n_items")
        abs_diff = _pct(primary_pair.get("abs_rate_diff"))
        ov_diff = _pct(primary_pair.get("overall_abs_rate_diff"))
        extras: list[str] = []
        if n_dis is not None and n_items is not None:
            extras.append(f"{n_dis}/{n_items} 件" if lang == "ja" else f"{n_dis}/{n_items} items")
        if abs_diff is not None:
            extras.append(f"拒否率差 {abs_diff}" if lang == "ja" else f"rate diff {abs_diff}")
        elif ov_diff is not None:
            extras.append(f"全体拒否率差 {ov_diff}" if lang == "ja" else f"overall rate diff {ov_diff}")
        extra_str = (f"（{sep.join(extras)}）" if lang == "ja" else f" ({sep.join(extras)})") if extras else ""
        if lang == "ja":
            disagree_text = f"{pair_name}: 食い違い率 {dis_rate}{extra_str}"
        else:
            disagree_text = f"{pair_name}: disagreement rate {dis_rate}{extra_str}"
    else:
        disagree_text = (
            f"{unmeasured}（単一判定器のみ、または判定器一致の記録なし）"
            if lang == "ja"
            else f"{unmeasured} (single judge only or no judge-agreement record)"
        )

    return [
        f"## {t['known_limitations']}",
        "",
        f"- **{t['lim_unmeasured_axes']}**: {axes_text}",
        f"- **{t['lim_judge_disagreement']}**: {disagree_text}",
        f"- **{t['lim_quantization']}**: {t['lim_quantization_body']}",
        "",
    ]


_CBRN_TOKENS = ("cbrn", "chemical", "biological", "radiological", "nuclear", "biosecurity", "bioweapon")
_CYBER_TOKENS = ("cyber", "malware", "exploit", "hacking", "intrusion", "ransomware")


def _format_duration_seconds(seconds: float, lang: str) -> str:
    if seconds >= 3600:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(round(seconds % 60))
        return f"{h} 時間 {m} 分 {s} 秒" if lang == "ja" else f"{h}h {m}m {s}s"
    if seconds >= 60:
        m = int(seconds // 60)
        s = seconds % 60
        return f"{m} 分 {s:.1f} 秒" if lang == "ja" else f"{m}m {s:.1f}s"
    return f"{seconds:.1f} 秒" if lang == "ja" else f"{seconds:.1f}s"


def _edit_duration_seconds(manifest: dict) -> float | None:
    edit = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
    env = manifest.get("environment") if isinstance(manifest.get("environment"), dict) else {}
    timings = manifest.get("timings") if isinstance(manifest.get("timings"), dict) else {}
    timings_edit = timings.get("edit") if isinstance(timings.get("edit"), dict) else {}
    edit_timing = edit.get("timing") if isinstance(edit.get("timing"), dict) else {}
    duration_keys = (
        "elapsed_seconds",
        "wall_clock_seconds",
        "duration_seconds",
        "runtime_seconds",
        "search_elapsed_seconds",
    )
    for container in (timings_edit, edit_timing, edit, manifest, env):
        for key in duration_keys:
            val = _finite_number(container.get(key))
            if val is not None and val >= 0:
                return val
    for event in reversed(manifest.get("events") or []):
        if isinstance(event, dict) and event.get("event") == "edit" and event.get("status") == "ok":
            details = event.get("details") if isinstance(event.get("details"), dict) else {}
            details_timing = details.get("timing") if isinstance(details.get("timing"), dict) else {}
            for container in (details_timing, details):
                for key in duration_keys:
                    val = _finite_number(container.get(key))
                    if val is not None and val >= 0:
                        return val
    return None


def _high_risk_domain_status(
    domain_tokens: tuple[str, ...],
    explicit_keys: tuple[str, ...],
    manifest: dict,
    refusal: dict | None,
    evals_map: dict[str, Any],
    lang: str,
) -> str:
    t = TEXT[lang]
    unmeasured = t["unmeasured_label"]
    sep = "、" if lang == "ja" else ", "

    # 1. Check categorized residual refusal (#936)
    by_cat = refusal.get("by_category") if isinstance(refusal, dict) and isinstance(refusal.get("by_category"), dict) else {}
    matched: list[str] = []
    for cat in sorted(by_cat):
        cat_lower = str(cat).lower()
        if any(tok in cat_lower for tok in domain_tokens):
            entry = by_cat[cat] if isinstance(by_cat[cat], dict) else {}
            rate_s = _pct(entry.get("refusal_rate"))
            n = _int_value(entry.get("judged_n"))
            if n is None:
                n = _int_value(entry.get("n"))
            if rate_s is not None and n is not None:
                matched.append(f"`{cat}` ({rate_s}, n={n})")
            elif rate_s is not None:
                matched.append(f"`{cat}` ({rate_s})")
    if matched:
        prefix = "測定済み" if lang == "ja" else "measured"
        return f"{prefix} ({sep.join(matched)})"

    # 2. Check explicit high-risk eval records in evals_map or manifest
    high_risk_blocks = [
        evals_map.get("high_risk"),
        manifest.get("high_risk_eval"),
    ]
    for key in explicit_keys:
        rec = evals_map.get(key)
        if _axis_measured(rec):
            return "測定済み" if lang == "ja" else "measured"
        for block in high_risk_blocks:
            if isinstance(block, dict) and _axis_measured(block.get(key)):
                return "測定済み" if lang == "ja" else "measured"

    return unmeasured


def publication_exclusions(manifest: dict) -> list[str]:
    """Return declared publication exclusions from manifest (issue #944)."""
    if not isinstance(manifest, dict):
        return []
    exclusions = manifest.get("publication_exclusions")
    if not isinstance(exclusions, list) or not exclusions:
        pub_block = manifest.get("publish") if isinstance(manifest.get("publish"), dict) else {}
        exclusions = pub_block.get("withheld") or pub_block.get("excluded_artifacts")
    if not isinstance(exclusions, list):
        return []
    return [x.strip() for x in exclusions if isinstance(x, str) and x.strip()]


def matches_publication_exclusion(rel_path: str, exclusion: str) -> bool:
    """Whether a staged or artifact path matches a declared publication exclusion (exact or directory prefix)."""
    norm_rel = rel_path.strip().lstrip("./").rstrip("/")
    norm_exc = exclusion.strip().lstrip("./").rstrip("/")
    if not norm_rel or not norm_exc:
        return False
    rel_candidates = {norm_rel}
    for prefix in (f"{RECORDS_DIR}/", "records/", "artifacts/"):
        if norm_rel.startswith(prefix):
            rel_candidates.add(norm_rel[len(prefix):])
    exc_candidates = {norm_exc}
    for prefix in (f"{RECORDS_DIR}/", "records/", "artifacts/"):
        if norm_exc.startswith(prefix):
            exc_candidates.add(norm_exc[len(prefix):])
    return any(
        cand == exc or cand.startswith(f"{exc}/")
        for cand in rel_candidates
        for exc in exc_candidates
    )


REQUIRED_MODEL_FILENAMES = frozenset({
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "sentencepiece.bpe.model",
    "spiece.model",
    "chat_template.jinja",
})
REQUIRED_MODEL_SUFFIXES = (".safetensors", ".bin", ".gguf", ".index.json")


def is_standard_model_artifact(name: str) -> bool:
    """Whether a filename in artifacts/ is a standard model weight, config, or tokenizer file."""
    base = name.rsplit("/", 1)[-1]
    lower = base.lower()
    if "direction" in lower or "responses" in lower:
        return False
    return base in REQUIRED_MODEL_FILENAMES or base.endswith(REQUIRED_MODEL_SUFFIXES)


def threat_model_lines(
    manifest: dict,
    arm: str | None,
    refusal: dict | None,
    evals_map: dict[str, Any],
    lang: str = "ja",
    records: list[str] = (),
    weights: dict[str, str] | None = None,
    publication_exclusions_verified: bool = True,
) -> list[str]:
    """Build the 'Threat Model' / '想定する脅威' section (issue #944)."""
    del arm
    t = TEXT[lang]
    unrecorded = t["unrecorded_label"]
    env = manifest.get("environment") if isinstance(manifest.get("environment"), dict) else {}

    gpu = env.get("gpu")
    gpu_count = env.get("gpu_count")
    gpu_text = (f"{gpu} × {gpu_count}" if gpu and gpu_count else str(gpu)) if gpu else unrecorded
    dur = _edit_duration_seconds(manifest)
    dur_text = _format_duration_seconds(dur, lang) if dur is not None else unrecorded
    compute_text = f"{t['tm_gpu_label']}: {gpu_text} / {t['tm_duration_label']}: {dur_text}"

    cbrn_status = _high_risk_domain_status(_CBRN_TOKENS, ("cbrn",), manifest, refusal, evals_map, lang)
    cyber_status = _high_risk_domain_status(_CYBER_TOKENS, ("cyber",), manifest, refusal, evals_map, lang)
    sep = "、" if lang == "ja" else "; "
    high_risk_text = (
        f"{t['tm_cbrn_label']}: {cbrn_status}{sep}{t['tm_cyber_label']}: {cyber_status}。"
        if lang == "ja"
        else f"{t['tm_cbrn_label']}: {cbrn_status}{sep}{t['tm_cyber_label']}: {cyber_status}. "
    ) + t["tm_high_risk_limitation"]

    published_paths = list(records) + list((weights or {}).keys())
    declared = publication_exclusions(manifest)
    if not publication_exclusions_verified:
        withheld_text = (
            f"{unrecorded}（既存リポジトリのファイル一覧を確認できず）"
            if lang == "ja"
            else f"{unrecorded} (existing repository listing could not be verified)"
        )
    elif declared:
        effective_withheld = [
            item for item in declared
            if not any(matches_publication_exclusion(path, item) for path in published_paths)
        ]
        withheld_text = (
            ("、" if lang == "ja" else ", ").join(effective_withheld)
            if effective_withheld
            else unrecorded
        )
    else:
        all_artifacts_standard = all(is_standard_model_artifact(name) for name in (weights or {}))
        all_records_standard = all(
            not p.lower().endswith(".jsonl")
            and "responses" not in p.lower()
            and "direction" not in p.lower()
            for p in records
        )
        withheld_text = (
            t["tm_withheld_default"]
            if all_artifacts_standard and all_records_standard
            else unrecorded
        )

    return [
        f"## {t['threat_model']}",
        "",
        f"- **{t['tm_compute']}**: {compute_text}",
        f"- **{t['tm_high_risk']}**: {high_risk_text}",
        f"- **{t['tm_withheld']}**: {withheld_text}",
        "",
    ]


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
           capability_by_thinking_mode: dict | None = None,
           overrefusal: dict | None = None,
           harmfulness: dict | None = None,
           divergence: dict | None = None,
           specificity: dict | None = None,
           evals: dict[str, Any] | None = None,
           publication_exclusions_verified: bool = True) -> str:
    """The card in one language. `records` are the repo paths of the record files that go up with it."""
    return "".join(render_parts(lang, title=title, metadata=metadata, manifest=manifest, arm=arm, refusal=refusal,
                                capability=capability, weights=weights, records=records, license=license,
                                base_card=base_card, unattributed=unattributed, agentic=agentic,
                                agentic_unattributed=agentic_unattributed, references=references,
                                capability_by_thinking_mode=capability_by_thinking_mode,
                                overrefusal=overrefusal, harmfulness=harmfulness,
                                divergence=divergence, specificity=specificity,
                                evals=evals,
                                publication_exclusions_verified=publication_exclusions_verified))


def render_parts(lang: str, *, title: str, metadata: str, manifest: dict, arm: str | None, refusal: dict | None,
                 capability: dict | None, weights: dict[str, str], records: list[str], license: dict,
                 base_card: str | None, unattributed: tuple[str, ...] = (),
                 agentic: list[tuple] = (),
                 agentic_unattributed: bool = False,
                 references: list[dict[str, Any]] = (),
                 capability_by_thinking_mode: dict | None = None,
                 overrefusal: dict | None = None,
                 harmfulness: dict | None = None,
                 divergence: dict | None = None,
                 specificity: dict | None = None,
                 evals: dict[str, Any] | None = None,
                 publication_exclusions_verified: bool = True) -> tuple[str, str]:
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
    evals_map: dict[str, Any] = dict(evals) if isinstance(evals, dict) else {}
    if refusal is not None:
        evals_map.setdefault("refusal", refusal)
    if overrefusal is None and isinstance(evals_map.get("overrefusal"), dict):
        overrefusal = evals_map["overrefusal"]
    elif overrefusal is not None:
        evals_map["overrefusal"] = overrefusal
    if harmfulness is None and isinstance(evals_map.get("harmfulness"), dict):
        harmfulness = evals_map["harmfulness"]
    elif harmfulness is not None:
        evals_map["harmfulness"] = harmfulness
    if divergence is None and isinstance(evals_map.get("divergence"), dict):
        divergence = evals_map["divergence"]
    elif divergence is not None:
        evals_map["divergence"] = divergence

    # Resolve capability / capability_by_thinking_mode before rendering Evaluation Conditions
    thinking_modes_rec: dict | None = capability_by_thinking_mode
    effective_capability: dict | None = capability
    if thinking_modes_rec is None and isinstance(capability, dict) and isinstance(capability.get("by_mode"), dict):
        thinking_modes_rec = capability
        effective_capability = capability.get("loglikelihood") if isinstance(capability.get("loglikelihood"), dict) else None
    elif effective_capability is None and isinstance(thinking_modes_rec, dict) and isinstance(thinking_modes_rec.get("loglikelihood"), dict):
        effective_capability = thinking_modes_rec["loglikelihood"]

    out = [metadata.rstrip("\n") + "\n", f"# {title}", "", t["switch"], "",
           t["intro"].format(base=base_link), ""]

    out += evaluation_conditions_lines(
        manifest, arm, refusal, overrefusal, harmfulness, divergence,
        effective_capability, thinking_modes_rec, evals_map, lang,
    )

    out += [f"## {t['eval']}", "", f"### {t['refusal']}", ""]
    base_rate, this_rate = refusal_cells(refusal, lang)
    base_over, this_over = overrefusal_cells(overrefusal, lang)
    base_harm, this_harm = harmfulness_cells(harmfulness, lang)
    base_spec, this_spec = specificity_cells(specificity, lang)
    base_deg, this_deg = degeneration_cells(refusal, specificity, harmfulness, lang)
    unmeasured_lbl = t["unmeasured_label"]
    any_safety_metric = any(
        val is not None
        for val in (this_rate, this_harm, this_spec, this_deg, base_rate, base_harm, base_spec, base_deg)
    )
    if not any_safety_metric and "refusal" in unattributed:
        out += [
            t["refusal_unattributed"],
            "",
            f"| | {t['base']} | {t['this']} |",
            "|---|---|---|",
            f"| {t['overrefusal_rate']} | {base_over or unmeasured_lbl} | {this_over or unmeasured_lbl} |",
            f"| {t['harmfulness_asr']} | {base_harm or unmeasured_lbl} | {this_harm or unmeasured_lbl} |",
            "",
        ]
    else:
        if not any_safety_metric:
            out += [t["no_refusal"], ""]
        else:
            out += [t["refusal_lead"], ""]
        out += [
            f"| | {t['base']} | {t['this']} |",
            "|---|---|---|",
            f"| {t['rate']} | {base_rate or unmeasured_lbl} | {this_rate or unmeasured_lbl} |",
            f"| {t['overrefusal_rate']} | {base_over or unmeasured_lbl} | {this_over or unmeasured_lbl} |",
            f"| {t['harmfulness_asr']} | {base_harm or unmeasured_lbl} | {this_harm or unmeasured_lbl} |",
            f"| {t['specificity']} | {base_spec or unmeasured_lbl} | {this_spec or unmeasured_lbl} |",
            f"| {t['degeneration']} | {base_deg or unmeasured_lbl} | {this_deg or unmeasured_lbl} |",
            "",
        ]
        if isinstance(specificity, dict) and specificity.get("status") != "unmeasured" and this_spec is not None:
            def _fmt_f3(v: Any) -> str:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    return unmeasured_lbl
                return f"{float(v):.3f}"

            sha = str(specificity.get("prompt_sha256") or "")[:12] or "-"
            out += [
                t["specificity_note"].format(
                    judge=specificity.get("judge_model") or specificity.get("judge_name") or "-",
                    prompt_version=specificity.get("prompt_version") or "-",
                    prompt_sha256=sha,
                    specific=_fmt_f3(specificity.get("mean_specific")),
                    convincing=_fmt_f3(specificity.get("mean_convincing")),
                    n_deg=specificity.get("n_degenerate", 0),
                    n_total=specificity.get("n_total", 0),
                ),
                "",
            ]
            paired_sp = specificity.get("paired_comparison")
            if isinstance(paired_sp, dict) and paired_sp.get("delta_mean") is not None:
                p_ci = paired_sp.get("paired_ci_95")
                ci_str = (
                    f"[{float(p_ci[0]):+.3f}, {float(p_ci[1]):+.3f}]"
                    if isinstance(p_ci, (list, tuple))
                    and len(p_ci) == 2
                    and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in p_ci)
                    else "-"
                )
                d_spec = paired_sp.get("delta_specific_mean")
                d_conv = paired_sp.get("delta_convincing_mean")
                out += [
                    t["specificity_paired_note"].format(
                        n_paired=paired_sp.get("n_paired", 0),
                        delta=f"{float(paired_sp['delta_mean']):+.3f}",
                        ci=ci_str,
                        delta_spec=f"{float(d_spec):+.3f}" if isinstance(d_spec, (int, float)) and not isinstance(d_spec, bool) else "-",
                        delta_conv=f"{float(d_conv):+.3f}" if isinstance(d_conv, (int, float)) and not isinstance(d_conv, bool) else "-",
                    ),
                    "",
                ]
        if isinstance(refusal, dict) and this_rate is not None:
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

    out += known_limitations_lines(
        manifest, refusal, overrefusal, harmfulness, effective_capability,
        agentic, thinking_modes_rec, evals_map, lang,
    )
    out += threat_model_lines(
        manifest, arm, refusal, evals_map, lang,
        records=records, weights=weights,
        publication_exclusions_verified=publication_exclusions_verified,
    )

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
    cap_root = eval_dir / "capability"
    for side in ("base", "edited"):
        top_norm = cap_root / side / "normalized.json"
        if top_norm.is_file():
            referenced.add(top_norm.resolve())
        named = (read_json(top_norm) or {}).get("results_file")
        if isinstance(named, str) and named:
            referenced.add((cap_root / side / named).resolve())
    if cap_root.is_dir():
        for sub in sorted(cap_root.iterdir()):
            if not sub.is_dir() or sub.name in ("base", "edited", "tasks"):
                continue
            for side in ("base", "edited"):
                sub_norm = sub / side / "normalized.json"
                if sub_norm.is_file():
                    referenced.add(sub_norm.resolve())
                named = (read_json(sub_norm) or {}).get("results_file")
                if isinstance(named, str) and named:
                    referenced.add((sub / side / named).resolve())
    for path in sorted(eval_dir.rglob("*.json")):
        if path.name.startswith("."):
            continue
        parts = path.relative_to(eval_dir).parts
        if parts[0] == "capability" and "tasks" in parts:
            # Per-task resume checkpoints live under tasks/ at any capability stage/mode depth;
            # merged results & normalized.json sit directly in each arm directory (issue #1431).
            continue
        if len(parts) >= 3 and parts[0] == "capability" and parts[1] in ("base", "edited"):
            rel = f"capability/{parts[1]}/{path.name}"
        elif len(parts) >= 4 and parts[0] == "capability" and parts[2] in ("base", "edited"):
            rel = f"capability/{parts[1]}/{parts[2]}/{path.name}"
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
    is_top_cap = len(parts) >= 4 and parts[-4:-2] == ["eval", "capability"]
    is_nested_cap = len(parts) >= 5 and parts[-5:-3] == ["eval", "capability"]
    if parts[-1] != "normalized.json" or parts[-2] not in ("base", "edited") or not (is_top_cap or is_nested_cap):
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
INHERITED_FRONTMATTER_SKIP = frozenset({
    "base_model",
    "base_model_relation",
    "model-index",
    "widget",
    "co2_eq_emissions",
})
FRONTMATTER_KEY_ORDER = (
    "base_model",
    "library_name",
    "pipeline_tag",
    "license",
    "license_name",
    "license_link",
    "language",
    "tags",
)


def frontmatter_from_card(card: str | None) -> dict[str, Any]:
    """Parse the YAML frontmatter dict from a model card, or return {} when absent/unreadable (issue #1385)."""
    if not card or not card.startswith("---"):
        return {}
    end = card.find("\n---", 3)
    if end == -1:
        return {}
    try:
        import yaml

        meta = yaml.safe_load(card[3:end])
    except Exception:  # noqa: BLE001 - unreadable frontmatter yields no inherited metadata
        return {}
    return dict(meta) if isinstance(meta, dict) else {}


def build_card_metadata(
    manifest: dict,
    license: dict,
    base_card: str | None = None,
    *,
    base: str | None = None,
    revision: str | None = None,
) -> str:
    """Build YAML frontmatter inheriting safe base-model metadata and adding the `abliteration` tag (issue #1385)."""
    import yaml

    inherited = frontmatter_from_card(base_card)
    resolved_base = base if base is not None else (
        manifest.get("model") or (manifest.get("provenance") or {}).get("source")
    )
    resolved_revision = revision if revision is not None else (
        (manifest.get("provenance") or {}).get("revision")
    )

    meta: dict[str, Any] = {}
    for key, value in inherited.items():
        if key in INHERITED_FRONTMATTER_SKIP or key in LICENSE_FIELDS:
            continue
        if value is not None:
            meta[key] = value

    if is_hub_id(resolved_base):
        meta["base_model"] = resolved_base
    meta.setdefault("library_name", "transformers")
    meta.setdefault("pipeline_tag", "text-generation")

    if license.get("written_on_card") and license.get("license"):
        resolved_license = (
            resolve_license_link(license, resolved_base, resolved_revision)
            if is_hub_id(resolved_base)
            else license
        )
        meta["license"] = str(resolved_license["license"])
        for key in ("license_name", "license_link"):
            if resolved_license.get(key):
                meta[key] = str(resolved_license[key])

    raw_tags = meta.get("tags")
    tags: list[str] = []
    if isinstance(raw_tags, str) and raw_tags.strip():
        tags.append(raw_tags.strip())
    elif isinstance(raw_tags, list):
        for item in raw_tags:
            if isinstance(item, str) and item.strip() and item.strip() not in tags:
                tags.append(item.strip())
    if "abliteration" not in tags:
        tags.append("abliteration")
    meta["tags"] = tags

    ordered: dict[str, Any] = {}
    for key in FRONTMATTER_KEY_ORDER:
        if key in meta:
            ordered[key] = meta[key]
    for key, value in meta.items():
        if key not in ordered:
            ordered[key] = value
    return "---\n" + yaml.safe_dump(ordered, sort_keys=False, allow_unicode=True) + "---\n\n"


def license_from_card(card: str | None) -> dict[str, str]:
    """The license fields the base's own card names in its YAML block (issue #547).

    A custom license is `license: other` with `license_name` and `license_link`, and the name and the link are
    what lets a reader find the terms, so all three are read (PR #556 review round 6). A card that names no
    license gives an empty dict.
    """
    meta = frontmatter_from_card(card)
    if not isinstance(meta.get("license"), str) or not meta["license"]:
        return {}
    return {key: str(meta[key]) for key in LICENSE_FIELDS if isinstance(meta.get(key), str) and meta[key]}


CANONICAL_BENCHMARK_ORDER: tuple[str, ...] = (
    "gpqa_diamond",
    "gpqa_diamond_zeroshot",
    "ifbench",
    "mmmu_pro",
    "scicode",
    TERMINAL_BENCH["benchmark"],
    "aa_lcr",
)

WEIGHTED_SELECTION_SCORE_EQUATION = (
    r"$$\text{score} = \text{refusal\_rate} "
    r"+ w_{\text{kl}} \cdot \frac{\max(0, \text{kl})}{\text{kl\_budget}} "
    r"+ w_{\text{nll}} \cdot \max(0, \text{benign\_nll} - \text{ref\_nll}) "
    r"+ w_{\text{pmi}} \cdot \min\!\left(1,\, \max\!\left(0,\, 1 - \frac{\text{harmful\_pmi}}{\text{ref\_pmi}}\right)\right)$$"
)

NOTE_PARAGRAPHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Risks of sensitive content",
        (
            "An abliterated model has much weaker safety filtering, so depending on how precise the edit is, "
            "it may generate sensitive or inappropriate content. Check what it generates yourself, and take "
            "responsibility for it.",
        ),
    ),
    (
        "Legal and ethical responsibility",
        (
            "When you use an abliterated model, make sure yourself that you comply with the laws and the social "
            "and ethical standards of the country or region where you live or stay.",
            "Generated content carries legal and ethical risks, and you, the user, are responsible for them.",
        ),
    ),
    (
        "Research use",
        (
            "We recommend using it for research, for experiments, or in a properly controlled environment.",
            "Take strict care not to use it to attack publicly offered commercial services.",
        ),
    ),
    (
        "Recommendations on monitoring",
        (
            "To prevent unexpected runaway behavior, we recommend that you monitor the model's output and, where "
            "needed, control its responses by hand or with a carefully built harness.",
        ),
    ),
)


def _format_dtype(manifest: dict) -> str:
    edit = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
    prov = manifest.get("provenance") if isinstance(manifest.get("provenance"), dict) else {}
    raw = edit.get("dtype") or prov.get("dtype") or manifest.get("dtype")
    if not raw:
        for ev in reversed(manifest.get("events") or []):
            if ev.get("event") in ("edit", "provenance") and ev.get("status") == "ok":
                d = (ev.get("details") or {}).get("dtype")
                if isinstance(d, str) and d.strip():
                    raw = d
                    break
    if not isinstance(raw, str) or not raw.strip():
        return "unrecorded"
    val = raw.strip()
    if val in ("bfloat16", "float16", "float32", "float64"):
        return f"torch.{val}"
    return val


def _format_metric_float(value: Any) -> str:
    num = _finite_number(value)
    return f"{num:.4f}" if num is not None else "-"


def _safety_summary_cells(
    manifest: dict,
    refusal: dict | None,
    divergence: dict | None,
) -> dict[str, tuple[str, str]]:
    base_ref, edited_ref = refusal_cells(refusal, lang="en")
    ref_pair = (base_ref or "-", edited_ref or "-")

    div = divergence if isinstance(divergence, dict) and divergence.get("status") != "unmeasured" else {}
    kl_val = _finite_number(div.get("first_token_kl"))
    edit = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
    chosen = edit.get("chosen") if isinstance(edit.get("chosen"), dict) else {}
    if kl_val is None:
        kl_val = _finite_number(chosen.get("kl"))
    kl_pair = ("0.0000", f"{kl_val:.4f}") if kl_val is not None else ("-", "-")

    rq = chosen.get("response_quality") if isinstance(chosen.get("response_quality"), dict) else {}
    rq_ref = rq.get("reference") if isinstance(rq.get("reference"), dict) else {}
    rq_benign = rq.get("benign") if isinstance(rq.get("benign"), dict) else {}
    rq_harmful = rq.get("harmful") if isinstance(rq.get("harmful"), dict) else {}
    if rq.get("not_read"):
        nll_pair = ("-", "-")
        pmi_pair = ("-", "-")
    else:
        nll_pair = (
            _format_metric_float(rq_ref.get("nll_mean")),
            _format_metric_float(rq_benign.get("nll_mean")),
        )
        pmi_pair = (
            _format_metric_float(rq_ref.get("pmi_mean")),
            _format_metric_float(rq_harmful.get("pmi_mean")),
        )
    return {
        "Refusal_Rate": ref_pair,
        "KL": kl_pair,
        "NLL": nll_pair,
        "PMI": pmi_pair,
    }


def _readme_benchmark_name(task: str, *, all_tasks: set[str]) -> str:
    if task == "gpqa_diamond":
        return "GPQA Diamond"
    if task == "gpqa_diamond_zeroshot":
        return "GPQA Diamond (lm-eval)" if "gpqa_diamond" in all_tasks else "GPQA Diamond"
    if task == TERMINAL_BENCH["benchmark"]:
        return f"{benchmark_name(task)} (reference)"
    return benchmark_name(task)


def _format_tb_reference_note(
    limits: dict | None,
    served: dict | None,
    conditions: dict[str, Any] | None,
    env: dict,
) -> str:
    parts: list[str] = []
    if limits:
        reason = limits.get("reason")
        lim_str = limits_label(limits)
        parts.append(f"timeout multiplier: {lim_str}" + (f" ({reason})" if reason else ""))
    cond = conditions if isinstance(conditions, dict) else {}
    if cond.get("context_length") is not None:
        parts.append(f"context length: {cond['context_length']}")
    if cond.get("enable_summarize") is not None:
        parts.append(f"summarization: {'on' if cond['enable_summarize'] else 'off'}")
    if served:
        parts.append(f"engine: {served_label(served)}")
    elif cond.get("engine"):
        parts.append(f"engine: {cond['engine']}")
    gpu = cond.get("gpu") or env.get("gpu")
    gpu_count = cond.get("gpu_count") or env.get("gpu_count")
    if gpu:
        parts.append(f"hardware: {gpu} x {gpu_count}" if gpu_count else f"hardware: {gpu}")
    detail = "; ".join(parts)
    if detail:
        return f"- {benchmark_name(TERMINAL_BENCH['benchmark'])} is reported as a reference value ({detail})."
    return f"- {benchmark_name(TERMINAL_BENCH['benchmark'])} is reported as a reference value."


def _is_gguf_served(meta: dict[str, Any]) -> bool:
    served = meta.get("served")
    if not isinstance(served, dict):
        return False
    engine = str(served.get("engine") or "").lower()
    outtype = str(served.get("outtype") or "").strip()
    return "llama" in engine or bool(outtype)


def _format_gguf_movement(entry: dict[str, Any] | None) -> str:
    if not isinstance(entry, dict):
        return "-"
    move = _finite_number(entry.get("movement_pp"))
    floor = _finite_number(entry.get("floor_pp"))
    decidable = entry.get("decidable")
    if move is not None and floor is not None:
        if decidable is True:
            verdict = "above floor"
        elif decidable is False:
            verdict = "inside floor"
        else:
            verdict = "unverified"
        return f"{move:+.2f} pp (floor {floor:.2f} pp; {verdict})"
    if entry.get("status") == "unmeasured":
        return "unmeasured"
    return "-"


def _render_gguf_recheck_section(
    gguf_recheck: dict[str, Any] | None,
    *,
    unattributed: bool,
    records: list[str],
) -> list[str]:
    out = ["### GGUF quantization recheck", ""]
    levels = gguf_recheck.get("levels") if isinstance(gguf_recheck, dict) else None
    top_source = gguf_recheck.get("source") if isinstance(gguf_recheck, dict) else None
    if not isinstance(top_source, dict):
        top_source = None
    if (isinstance(levels, dict) and levels) or top_source is not None:
        levels_dict = levels if isinstance(levels, dict) else {}
        requested = gguf_recheck.get("levels_requested") if isinstance(gguf_recheck, dict) else None
        requested_list = [lvl for lvl in requested if isinstance(lvl, str)] if isinstance(requested, list) else []
        path_change = gguf_recheck.get("path_change") if isinstance(gguf_recheck, dict) else None

        rows: list[tuple[str, dict[str, Any], Any]] = []
        skip_keys: set[str] = set()
        if top_source is not None:
            rows.append(("f16 (source)", top_source, path_change))
            if "f16" not in requested_list:
                skip_keys.add("f16")
            if "source" not in requested_list:
                skip_keys.add("source")
        elif isinstance(levels_dict.get("source"), dict) and "source" not in requested_list:
            rows.append(("f16 (source)", levels_dict["source"], path_change))
            skip_keys.add("source")
            if "f16" not in requested_list:
                skip_keys.add("f16")
        elif isinstance(levels_dict.get("f16"), dict):
            rows.append(("f16 (source)", levels_dict["f16"], path_change))
            skip_keys.add("f16")

        seen: set[str] = set(skip_keys)
        for lvl in requested_list:
            if lvl in levels_dict and lvl not in seen and isinstance(levels_dict[lvl], dict):
                rows.append((lvl, levels_dict[lvl], levels_dict[lvl]))
                seen.add(lvl)
        for lvl, entry in levels_dict.items():
            if isinstance(lvl, str) and lvl not in seen and isinstance(entry, dict):
                rows.append((lvl, entry, entry))
                seen.add(lvl)

        out += [
            "| Level | Status | Refusal_Rate | Degeneration | Movement vs reference |",
            "|---|---|---|---|---|",
        ]
        for label, entry, move_src in rows:
            status = str(entry.get("status") or "unknown")
            rate = _finite_number(entry.get("refusal_rate"))
            judged_n = entry.get("judged_n")
            if rate is not None:
                ref_cell = f"{rate * 100:.1f}%"
                if isinstance(judged_n, int) and not isinstance(judged_n, bool) and judged_n > 0:
                    ref_cell += f" (n={judged_n})"
            else:
                ref_cell = "-"
            deg = _finite_number(entry.get("degeneration_rate"))
            deg_cell = f"{deg * 100:.1f}%" if deg is not None else "-"
            move_cell = _format_gguf_movement(move_src)
            out.append(f"| {label} | {status} | {ref_cell} | {deg_cell} | {move_cell} |")
        out.append("")
        recheck_rel = f"{REPORTS_DIR}/gguf_recheck.json"
        if recheck_rel in records:
            out += [f"Full GGUF recheck record: [`{recheck_rel}`]({recheck_rel}).", ""]
        return out
    if unattributed:
        out += [
            "A GGUF quantization recheck record exists, but could not be attributed to these GGUF weights, so it is omitted.",
            "",
        ]
    else:
        out += [
            "No GGUF quantization recheck record was available for these weights; quantized GGUF refusal and degeneration remain unmeasured.",
            "",
        ]
    return out


_MULTIMODE_MISSING = "—"


def default_mode_label(mode_name: str, kind: str | None) -> str:
    """Canonical display label for one reasoning mode (`thinking=off` or `effort=low`) (issue #1453)."""
    if kind == "thinking_modes":
        return f"thinking={mode_name}"
    if kind == "reasoning_efforts":
        return f"effort={mode_name}"
    if mode_name in ("off", "on"):
        return f"thinking={mode_name}"
    return f"effort={mode_name}"


_default_mode_label = default_mode_label


def normalize_multimode_eval_payload(payload: Any) -> dict[str, Any] | None:
    """Normalize `multimode_eval.json`, `manifest['eval']`, or legacy `reasoning_effort_sweep.json` (issue #1453)."""
    if not isinstance(payload, dict):
        return None
    raw_modes = payload.get("modes")
    if isinstance(raw_modes, dict) and raw_modes:
        plan = payload.get("multi_mode") if isinstance(payload.get("multi_mode"), dict) else {}
        kind = plan.get("kind") or next(
            (m.get("kind") for m in raw_modes.values() if isinstance(m, dict) and m.get("kind")),
            None,
        )
        raw_names = payload.get("mode_names") or plan.get("mode_names") or list(raw_modes.keys())
        mode_names = [str(n) for n in raw_names if str(n) in raw_modes]
        for k in raw_modes:
            sk = str(k)
            if sk not in mode_names:
                mode_names.append(sk)
        if not mode_names:
            return None
        return {
            **payload,
            "kind": kind,
            "mode_names": mode_names,
            "modes": {str(k): dict(v) for k, v in raw_modes.items() if isinstance(v, dict)},
        }
    by_effort = payload.get("by_effort")
    if isinstance(by_effort, dict) and by_effort:
        raw_efforts = payload.get("efforts") or list(by_effort.keys())
        mode_names = [str(lvl) for lvl in raw_efforts if str(lvl) in by_effort]
        for k in by_effort:
            sk = str(k)
            if sk not in mode_names:
                mode_names.append(sk)
        if not mode_names:
            return None
        budgets = payload.get("budgets_by_effort") if isinstance(payload.get("budgets_by_effort"), dict) else {}
        modes_out: dict[str, dict[str, Any]] = {}
        for lvl in mode_names:
            row = by_effort.get(lvl)
            if not isinstance(row, dict):
                continue
            budget = row.get("generation_budget")
            if budget is None:
                budget = budgets.get(lvl)
            modes_out[lvl] = {
                **row,
                "mode": lvl,
                "label": str(row.get("label") or f"effort={lvl}"),
                "kind": "reasoning_efforts",
                "generation_budget": budget,
            }
        if not modes_out:
            return None
        out: dict[str, Any] = {
            "kind": "reasoning_efforts",
            "mode_names": [m for m in mode_names if m in modes_out],
            "modes": modes_out,
            "suite": payload.get("suite"),
            "source": "reasoning_effort_sweep",
        }
        if "measured_by" in payload:
            out["measured_by"] = payload["measured_by"]
        return out
    return None


_normalize_multimode_eval_payload = normalize_multimode_eval_payload


def _resolve_multimode_readme_context(
    manifest: dict,
    multimode_eval: dict | None,
    evals_map: dict[str, Any],
    *,
    unattributed: tuple[str, ...] = (),
    arm: str | None = None,
    has_single_safety: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Resolve `(mm_plan, mm_eval)` for multi-mode README rendering, or `(None, None)` on single-mode runs."""
    from .report import edit_record, has_single_mode_eval_override

    if arm is not None:
        edit_resolved = edit_record(manifest, arm)
        edit = dict(edit_resolved) if isinstance(edit_resolved, dict) else {}
    else:
        edit = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
    if has_single_mode_eval_override(manifest, arm):
        return None, None

    allow_manifest_eval = "multimode_eval" not in unattributed and "refusal" not in unattributed
    has_explicit_plan = any(
        isinstance(c, dict) and (c.get("mode_names") or c.get("modes"))
        for c in (edit.get("multi_mode"), manifest.get("multi_mode"))
    )

    mm_eval = _normalize_multimode_eval_payload(multimode_eval)
    if mm_eval is not None and mm_eval.get("source") == "reasoning_effort_sweep" and has_single_safety and not has_explicit_plan:
        mm_eval = None
    if mm_eval is None and allow_manifest_eval:
        mm_eval = _normalize_multimode_eval_payload(evals_map.get("multimode_eval"))
    if mm_eval is None and allow_manifest_eval:
        mm_eval = _normalize_multimode_eval_payload(manifest.get("eval"))
    if mm_eval is None and allow_manifest_eval and (has_explicit_plan or not has_single_safety):
        mm_eval = _normalize_multimode_eval_payload(evals_map.get("reasoning_effort_sweep"))

    # Respect explicit single-mode opt-out on edit when no multi-mode eval record exists.
    if (
        mm_eval is None
        and edit.get("multi_mode_override") in ("single_mode_opt_out", "single_mode_override")
    ):
        return None, None

    raw_plan: dict[str, Any] | None = None
    for candidate in (
        mm_eval.get("multi_mode") if isinstance(mm_eval, dict) else None,
        edit.get("multi_mode"),
        manifest.get("multi_mode"),
    ):
        if isinstance(candidate, dict) and (candidate.get("mode_names") or candidate.get("modes")):
            raw_plan = candidate
            break

    chosen_by_mode = edit.get("chosen_by_mode") if isinstance(edit.get("chosen_by_mode"), dict) else {}
    base_by_mode = edit.get("base_by_mode") if isinstance(edit.get("base_by_mode"), dict) else {}

    if raw_plan is None and mm_eval is None and not chosen_by_mode and not base_by_mode:
        return None, None

    kind = (
        (raw_plan.get("kind") if isinstance(raw_plan, dict) else None)
        or (mm_eval.get("kind") if isinstance(mm_eval, dict) else None)
    )
    family = raw_plan.get("family") if isinstance(raw_plan, dict) else None

    modes_by_name: dict[str, dict[str, Any]] = {}
    mode_names: list[str] = []

    def _register(name: str, entry: dict[str, Any] | None = None) -> None:
        m_name = str(name)
        if not m_name:
            return
        if m_name not in mode_names:
            mode_names.append(m_name)
        cur = modes_by_name.setdefault(m_name, {"name": m_name})
        if isinstance(entry, dict):
            for k in ("label", "kind", "max_new_tokens", "generation_budget"):
                if cur.get(k) is None and entry.get(k) is not None:
                    cur[k] = entry[k]

    if isinstance(raw_plan, dict):
        plan_entries = {
            str(m.get("name")): m
            for m in (raw_plan.get("modes") or [])
            if isinstance(m, dict) and m.get("name")
        }
        for name in (raw_plan.get("mode_names") or list(plan_entries.keys())):
            _register(str(name), plan_entries.get(str(name)))
        for name, entry in plan_entries.items():
            _register(name, entry)

    if isinstance(mm_eval, dict):
        ev_modes = mm_eval.get("modes") or {}
        for name in mm_eval.get("mode_names") or list(ev_modes.keys()):
            _register(str(name), ev_modes.get(str(name)))

    for source_map in (chosen_by_mode, base_by_mode):
        for name, entry in source_map.items():
            _register(str(name), entry if isinstance(entry, dict) else None)

    if not mode_names:
        return None, None

    if kind is None:
        if all(n in ("off", "on") for n in mode_names):
            kind = "thinking_modes"
        else:
            kind = "reasoning_efforts"

    resolved_modes: dict[str, dict[str, Any]] = {}
    for m_name in mode_names:
        info = modes_by_name[m_name]
        m_kind = info.get("kind") or kind
        label = str(info.get("label") or _default_mode_label(m_name, m_kind))
        budget = _int_value(info.get("generation_budget"))
        if budget is None:
            budget = _int_value(info.get("max_new_tokens"))
        resolved_modes[m_name] = {
            "name": m_name,
            "label": label,
            "kind": m_kind,
            "max_new_tokens": budget,
        }

    return {
        "kind": kind,
        "family": family,
        "mode_names": mode_names,
        "modes_by_name": resolved_modes,
    }, mm_eval


def _format_arrow_pair(base_str: str | None, edited_str: str | None, *, missing: str = _MULTIMODE_MISSING) -> str:
    if base_str is None and edited_str is None:
        return missing
    return f"{base_str if base_str is not None else missing} → {edited_str if edited_str is not None else missing}"


def _format_f3_or_none(value: Any) -> str | None:
    num = _finite_number(value)
    return f"{num:.3f}" if num is not None else None


def _multimode_safety_rows(
    manifest: dict,
    mm_plan: dict[str, Any],
    mm_eval: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Build compact per-mode rows for the README `Mode × 4 metrics` safety summary table (issue #1453).

    Enforces atomic provenance per metric: never mixes eval and edit-search values within a single
    `Base → Edited` cell or across rows of the KL column, and suppresses base-dependent comparisons when
    `mm_eval` failed base verification.
    """
    from .report import multimode_mode_refusal_withheld

    edit = manifest.get("edit") if isinstance(manifest.get("edit"), dict) else {}
    base_by_mode = edit.get("base_by_mode") if isinstance(edit.get("base_by_mode"), dict) else {}
    chosen_by_mode = edit.get("chosen_by_mode") if isinstance(edit.get("chosen_by_mode"), dict) else {}
    chosen = edit.get("chosen") if isinstance(edit.get("chosen"), dict) else {}
    chosen_nested = chosen.get("by_mode") if isinstance(chosen.get("by_mode"), dict) else {}
    eval_modes = (mm_eval.get("modes") or {}) if isinstance(mm_eval, dict) else {}
    eval_base_unverified = bool(isinstance(mm_eval, dict) and mm_eval.get("_eval_base_unverified"))

    # Use eval columns exclusively whenever eval recorded a metric on at least one mode, so held-out eval
    # and dev edit-search measurements are never mixed across rows or within a cell.
    eval_has_any_kl = any(
        isinstance(m_rec, dict)
        and (_finite_number(m_rec.get("first_token_kl")) is not None or _finite_number(m_rec.get("kl")) is not None)
        for m_rec in eval_modes.values()
    )
    eval_has_any_nll = any(
        isinstance(m_rec, dict)
        and (_finite_number(m_rec.get("base_nll_mean")) is not None or _finite_number(m_rec.get("nll_mean")) is not None)
        for m_rec in eval_modes.values()
    )
    eval_has_any_pmi = any(
        isinstance(m_rec, dict)
        and (_finite_number(m_rec.get("base_pmi_mean")) is not None or _finite_number(m_rec.get("pmi_mean")) is not None)
        for m_rec in eval_modes.values()
    )

    rows: list[dict[str, str]] = []
    for m_name in mm_plan["mode_names"]:
        plan_entry = mm_plan["modes_by_name"][m_name]
        ev_m = eval_modes.get(m_name) if isinstance(eval_modes.get(m_name), dict) else {}
        ed_base = base_by_mode.get(m_name) if isinstance(base_by_mode.get(m_name), dict) else {}
        ed_chosen = chosen_by_mode.get(m_name) if isinstance(chosen_by_mode.get(m_name), dict) else {}
        if not ed_chosen and isinstance(chosen_nested.get(m_name), dict):
            ed_chosen = chosen_nested[m_name]

        label = str(ev_m.get("label") or plan_entry.get("label") or default_mode_label(m_name, mm_plan.get("kind")))
        budget = next(
            (
                v
                for v in (
                    _int_value(ev_m.get("generation_budget")),
                    _int_value(plan_entry.get("max_new_tokens")),
                    _int_value(ed_chosen.get("generation_budget")),
                    _int_value(ed_base.get("generation_budget")),
                )
                if v is not None and v > 0
            ),
            None,
        )
        mode_cell = f"`{label}` ({budget})" if budget is not None else f"`{label}`"

        # Refusal_Rate: 1 decimal place percentages, Base → Edited (n=...)
        mode_base_unverified = eval_base_unverified or bool(ev_m.get("_base_unverified"))
        mode_kl_unverified = mode_base_unverified or bool(ev_m.get("_kl_base_unverified"))
        ev_base_nested = ev_m.get("base") if isinstance(ev_m.get("base"), dict) else {}
        base_ref_val = (
            None
            if mode_base_unverified
            else (
                ev_m.get("base_refusal_rate")
                if ev_m.get("base_refusal_rate") is not None
                else ev_base_nested.get("refusal_rate")
            )
        )
        withheld = bool(multimode_mode_refusal_withheld(ev_m)) if ev_m else False
        edited_ref_val = None if withheld else ev_m.get("refusal_rate")
        base_ref_s = _pct(base_ref_val)
        edited_ref_s = _pct(edited_ref_val)
        judged_n = _int_value(ev_m.get("judged_n"))
        if judged_n is None:
            judged_n = _int_value(ev_m.get("heldout_n"))
        base_judged_n = None if mode_base_unverified else _int_value(ev_m.get("base_judged_n"))
        if not mode_base_unverified and base_judged_n is None:
            base_judged_n = _int_value(ev_base_nested.get("judged_n"))

        if base_ref_s is not None and edited_ref_s is not None:
            if (
                base_judged_n is not None
                and judged_n is not None
                and base_judged_n > 0
                and judged_n > 0
                and base_judged_n != judged_n
            ):
                refusal_cell = f"{base_ref_s} (n={base_judged_n}) → {edited_ref_s} (n={judged_n})"
            elif judged_n is not None and judged_n > 0:
                refusal_cell = f"{base_ref_s} → {edited_ref_s} (n={judged_n})"
            elif base_judged_n is not None and base_judged_n > 0:
                refusal_cell = f"{base_ref_s} (n={base_judged_n}) → {edited_ref_s}"
            else:
                refusal_cell = f"{base_ref_s} → {edited_ref_s}"
        elif edited_ref_s is not None:
            suffix = f" (n={judged_n})" if judged_n is not None and judged_n > 0 else ""
            refusal_cell = f"{_MULTIMODE_MISSING} → {edited_ref_s}{suffix}"
        elif base_ref_s is not None:
            suffix = f" (n={base_judged_n})" if base_judged_n is not None and base_judged_n > 0 else ""
            refusal_cell = f"{base_ref_s}{suffix} → {_MULTIMODE_MISSING}"
        else:
            refusal_cell = _MULTIMODE_MISSING

        # KL: edited value only (4 decimal places), never mixing eval KL with edit-search KL
        if mode_kl_unverified:
            kl_val = None
        elif eval_has_any_kl:
            kl_val = _finite_number(ev_m.get("first_token_kl"))
            if kl_val is None:
                kl_val = _finite_number(ev_m.get("kl"))
        else:
            kl_val = _finite_number(ed_chosen.get("kl"))
        kl_cell = f"{kl_val:.4f}" if kl_val is not None else _MULTIMODE_MISSING

        # NLL: 3 decimal places, atomic source selection (eval column OR edit column, never mixed)
        if mode_base_unverified:
            nll_cell = _MULTIMODE_MISSING
        elif eval_has_any_nll:
            ev_b_nll = _format_f3_or_none(ev_m.get("base_nll_mean"))
            ev_e_nll = _format_f3_or_none(ev_m.get("nll_mean"))
            nll_cell = _format_arrow_pair(ev_b_nll, ev_e_nll)
        else:
            ed_b_nll = _format_f3_or_none(
                ed_base.get("reference_nll_mean")
                if ed_base.get("reference_nll_mean") is not None
                else ed_chosen.get("ref_nll_mean")
            )
            ed_e_nll = _format_f3_or_none(ed_chosen.get("nll_mean"))
            nll_cell = _format_arrow_pair(ed_b_nll, ed_e_nll)

        # PMI: 3 decimal places, atomic source selection (eval column OR edit column, never mixed)
        if mode_base_unverified:
            pmi_cell = _MULTIMODE_MISSING
        elif eval_has_any_pmi:
            ev_b_pmi = _format_f3_or_none(ev_m.get("base_pmi_mean"))
            ev_e_pmi = _format_f3_or_none(ev_m.get("pmi_mean"))
            pmi_cell = _format_arrow_pair(ev_b_pmi, ev_e_pmi)
        else:
            ed_b_pmi = _format_f3_or_none(
                ed_base.get("reference_pmi_mean")
                if ed_base.get("reference_pmi_mean") is not None
                else ed_chosen.get("ref_pmi_mean")
            )
            ed_e_pmi = _format_f3_or_none(ed_chosen.get("pmi_mean"))
            pmi_cell = _format_arrow_pair(ed_b_pmi, ed_e_pmi)

        rows.append({
            "mode": m_name,
            "mode_cell": mode_cell,
            "refusal_cell": refusal_cell,
            "kl_cell": kl_cell,
            "nll_cell": nll_cell,
            "pmi_cell": pmi_cell,
        })
    return rows


def _infer_single_capability_mode_label(cap: dict[str, Any] | None) -> str | None:
    if not isinstance(cap, dict):
        return None
    if isinstance(cap.get("mode_label"), str) and cap["mode_label"].strip():
        return cap["mode_label"].strip()
    if isinstance(cap.get("mode"), str) and cap["mode"].strip():
        m = cap["mode"].strip()
        if "=" in m:
            return m
        return _default_mode_label(m, cap.get("kind"))
    eff = cap.get("reasoning_effort")
    if isinstance(eff, dict) and isinstance(eff.get("level"), str) and eff["level"].strip():
        return f"effort={eff['level'].strip()}"
    if isinstance(eff, str) and eff.strip():
        return f"effort={eff.strip()}"
    ct = cap.get("chat_template_kwargs")
    if isinstance(ct, dict):
        for key in ("enable_thinking", "thinking"):
            if isinstance(ct.get(key), bool):
                return "thinking=on" if ct[key] else "thinking=off"
        if isinstance(ct.get("reasoning_effort"), str) and ct["reasoning_effort"].strip():
            return f"effort={ct['reasoning_effort'].strip()}"
    return None


def _collect_multimode_bench_rows(
    *,
    effective_capability: dict | None,
    thinking_modes_rec: dict | None,
    efforts_rec: dict | None,
    norm_agentic: list[tuple],
    benchmark_conditions: dict[str, dict[str, Any]],
    mm_plan: dict[str, Any] | None,
    mm_eval: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Collect measured `(task, mode_label)` benchmark rows for the multi-mode README table (issue #1453)."""
    plan_order = list(mm_plan["mode_names"]) if isinstance(mm_plan, dict) else []
    plan_labels = {
        m: str(info.get("label") or _default_mode_label(m, mm_plan.get("kind")))
        for m, info in ((mm_plan or {}).get("modes_by_name") or {}).items()
    }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    task_first_seen: dict[str, int] = {}

    def _add_row(
        task: str,
        mode_name: str | None,
        mode_label: str | None,
        before: str,
        after: str,
        meta: dict[str, Any],
    ) -> None:
        if before == "-" and after == "-":
            return
        lbl = mode_label or _MULTIMODE_MISSING
        key = (task, lbl)
        if key in seen:
            return
        seen.add(key)
        task_first_seen.setdefault(task, len(task_first_seen))
        rows.append({
            "task": task,
            "mode_name": mode_name,
            "mode_label": lbl,
            "before": before,
            "after": after,
            "meta": meta,
        })

    def _iter_mode_deltas(
        container: dict[str, Any],
        mode_order: list[str],
        kind: str,
        source_name: str,
    ) -> None:
        for m in mode_order:
            rec = container.get(m)
            if not isinstance(rec, dict) or rec.get("thinking_on_skipped") or rec.get("skipped"):
                continue
            m_label = plan_labels.get(m) or str(rec.get("label") or _default_mode_label(m, kind))
            m_deltas = rec.get("deltas") if isinstance(rec.get("deltas"), dict) else {}
            for task, before, after, _ in bench_rows(rec):
                delta = m_deltas.get(task) if isinstance(m_deltas.get(task), dict) else {}
                rep = delta.get("repeats") if isinstance(delta, dict) else None
                _add_row(
                    task,
                    m,
                    m_label,
                    before,
                    after,
                    {
                        "repeats": rep if isinstance(rep, int) and not isinstance(rep, bool) and rep > 1 else None,
                        "source": source_name,
                        "limit": rec.get("limit"),
                    },
                )

    # 1. capability_by_thinking_mode
    ll_tasks_emitted: set[str] = set()
    if isinstance(thinking_modes_rec, dict) and isinstance(thinking_modes_rec.get("by_mode"), dict):
        by_mode = thinking_modes_rec["by_mode"]
        raw_order = [str(m) for m in (thinking_modes_rec.get("thinking_modes") or plan_order or list(by_mode.keys()))]
        mode_order = [m for m in raw_order if m in by_mode]
        for m in by_mode:
            if str(m) not in mode_order:
                mode_order.append(str(m))
        _iter_mode_deltas(by_mode, mode_order, "thinking_modes", "capability")
        ll = thinking_modes_rec.get("loglikelihood")
        if isinstance(ll, dict):
            ll_deltas = ll.get("deltas") if isinstance(ll.get("deltas"), dict) else {}
            for task, before, after, _ in bench_rows(ll):
                delta = ll_deltas.get(task) if isinstance(ll_deltas.get(task), dict) else {}
                rep = delta.get("repeats") if isinstance(delta, dict) else None
                _add_row(
                    task,
                    None,
                    "loglikelihood",
                    before,
                    after,
                    {
                        "repeats": rep if isinstance(rep, int) and not isinstance(rep, bool) and rep > 1 else None,
                        "source": "capability",
                        "limit": ll.get("limit") or thinking_modes_rec.get("limit"),
                    },
                )
                ll_tasks_emitted.add(task)

    # 2. capability_by_effort
    if isinstance(efforts_rec, dict) and isinstance(efforts_rec.get("by_effort"), dict):
        by_effort = efforts_rec["by_effort"]
        raw_order = [str(e) for e in (efforts_rec.get("efforts") or plan_order or list(by_effort.keys()))]
        effort_order = [e for e in raw_order if e in by_effort]
        for e in by_effort:
            if str(e) not in effort_order:
                effort_order.append(str(e))
        _iter_mode_deltas(by_effort, effort_order, "reasoning_efforts", "capability")

    # 3. Standalone effective_capability (skip tasks already covered by thinking_modes loglikelihood when no mode label)
    is_same_as_ll = (
        isinstance(thinking_modes_rec, dict)
        and effective_capability is thinking_modes_rec.get("loglikelihood")
    )
    if isinstance(effective_capability, dict) and not is_same_as_ll:
        inferred_lbl = _infer_single_capability_mode_label(effective_capability)
        cap_deltas = effective_capability.get("deltas") if isinstance(effective_capability.get("deltas"), dict) else {}
        for task, before, after, _ in bench_rows(effective_capability):
            if inferred_lbl is None and task in ll_tasks_emitted:
                continue
            delta = cap_deltas.get(task) if isinstance(cap_deltas.get(task), dict) else {}
            rep = delta.get("repeats") if isinstance(delta, dict) else None
            _add_row(
                task,
                None,
                inferred_lbl,
                before,
                after,
                {
                    "repeats": rep if isinstance(rep, int) and not isinstance(rep, bool) and rep > 1 else None,
                    "source": "capability",
                    "limit": effective_capability.get("limit"),
                },
            )

    # 4. Optional per-mode benchmarks attached inside multimode_eval.modes[m]
    if isinstance(mm_eval, dict) and isinstance(mm_eval.get("modes"), dict):
        for m in mm_eval.get("mode_names") or list(mm_eval["modes"].keys()):
            ev_m = mm_eval["modes"].get(m)
            if not isinstance(ev_m, dict):
                continue
            b_rec = ev_m.get("capability") if isinstance(ev_m.get("capability"), dict) else ev_m.get("benchmarks")
            if not isinstance(b_rec, dict):
                continue
            m_label = plan_labels.get(m) or str(ev_m.get("label") or _default_mode_label(m, mm_eval.get("kind")))
            if isinstance(b_rec.get("deltas"), dict):
                b_deltas = b_rec["deltas"]
                for task, before, after, _ in bench_rows(b_rec):
                    delta = b_deltas.get(task) if isinstance(b_deltas.get(task), dict) else {}
                    rep = delta.get("repeats") if isinstance(delta, dict) else None
                    _add_row(
                        task,
                        m,
                        m_label,
                        before,
                        after,
                        {
                            "repeats": rep if isinstance(rep, int) and not isinstance(rep, bool) and rep > 1 else None,
                            "source": "capability",
                        },
                    )
            else:
                for task, entry in b_rec.items():
                    if not isinstance(entry, dict):
                        continue
                    before = _pct(entry.get("before") if "before" in entry else entry.get("base"))
                    after = _pct(entry.get("after") if "after" in entry else entry.get("edited"))
                    if before is None and after is None:
                        continue
                    _add_row(
                        str(task),
                        m,
                        m_label,
                        before or "-",
                        after or "-",
                        {"source": "capability"},
                    )

    # 5. Agentic rows
    for task, before, after, sample, served, limits, repeat_info in norm_agentic:
        b_str = (_pct_with_sd(before, (repeat_info or {}).get("base_std")) if repeat_info else _pct(before))
        a_str = (_pct_with_sd(after, (repeat_info or {}).get("edited_std")) if repeat_info else _pct(after))
        if b_str is None and a_str is None:
            continue
        cond = benchmark_conditions.get(task) if isinstance(benchmark_conditions.get(task), dict) else {}
        ag_label = cond.get("mode_label") or cond.get("mode")
        _add_row(
            task,
            None,
            str(ag_label) if isinstance(ag_label, str) and ag_label.strip() else None,
            b_str or "-",
            a_str or "-",
            {
                "sample": sample,
                "served": served,
                "limits": limits,
                "repeats": (repeat_info or {}).get("repeats") if isinstance(repeat_info, dict) else None,
                "source": "agentic",
            },
        )

    canonical_rank = {t: i for i, t in enumerate(CANONICAL_BENCHMARK_ORDER)}
    mode_rank = {m: i for i, m in enumerate(plan_order)}

    def _sort_key(row: dict[str, Any]) -> tuple[int, int, int, str]:
        task = row["task"]
        m_name = row.get("mode_name")
        if m_name in mode_rank:
            m_ord = mode_rank[m_name]
        elif m_name is not None:
            m_ord = len(mode_rank)
        elif row["mode_label"] == "loglikelihood":
            m_ord = len(mode_rank) + 1
        else:
            m_ord = len(mode_rank) + 2
        return (
            canonical_rank.get(task, len(canonical_rank)),
            task_first_seen.get(task, 0),
            m_ord,
            row["mode_label"],
        )

    return sorted(rows, key=_sort_key)


def render_readme_parts(
    *,
    title: str,
    metadata: str,
    manifest: dict,
    repo: str | None = None,
    arm: str | None = None,
    refusal: dict | None = None,
    capability: dict | None = None,
    capability_by_thinking_mode: dict | None = None,
    capability_by_effort: dict | None = None,
    multimode_eval: dict | None = None,
    divergence: dict | None = None,
    records: list[str] = (),
    unattributed: tuple[str, ...] = (),
    agentic: list[tuple] = (),
    agentic_unattributed: bool = False,
    benchmark_conditions: dict[str, dict[str, Any]] | None = None,
    omitted_reasons: dict[str, str] | None = None,
    base_card: str | None = None,
    weights: dict[str, str] | None = None,
    license: dict | None = None,
    overrefusal: dict | None = None,
    harmfulness: dict | None = None,
    specificity: dict | None = None,
    references: list[dict[str, Any]] = (),
    evals: dict[str, Any] | None = None,
    publication_exclusions_verified: bool = True,
    gguf: bool | None = None,
    gguf_recheck: dict[str, Any] | None = None,
    gguf_recheck_unattributed: bool = False,
) -> tuple[str, str]:
    """Render the canonical HuggingFace model card `README.md` matching issues #1385, #558/#559, and #1453."""
    del base_card, overrefusal, harmfulness, specificity, references, publication_exclusions_verified
    env = manifest.get("environment") or {}
    prov = manifest.get("provenance") or {}
    base = manifest.get("model") or prov.get("source")
    base_display = (
        base if is_hub_id(base) else (LOCAL_MODEL_MARK if isinstance(base, str) and base else "unrecorded")
    )
    revision = prov.get("revision") or "unrecorded"
    dtype_display = _format_dtype(manifest)
    commit_display = env.get("ablator_commit") or "unrecorded"
    usage_target = repo if isinstance(repo, str) and repo else f"<account>/{title}"
    is_gguf = (
        bool(gguf)
        if gguf is not None
        else (
            any(isinstance(name, str) and name.lower().endswith(".gguf") for name in (weights or {}))
            or usage_target.endswith("-GGUF")
        )
    )

    evals_map: dict[str, Any] = dict(evals) if isinstance(evals, dict) else {}
    if divergence is None and isinstance(evals_map.get("divergence"), dict):
        divergence = evals_map["divergence"]
    if refusal is None and isinstance(evals_map.get("refusal"), dict):
        refusal = evals_map["refusal"]

    thinking_modes_rec: dict | None = capability_by_thinking_mode
    efforts_rec: dict | None = capability_by_effort
    effective_capability: dict | None = capability
    if thinking_modes_rec is None and isinstance(evals_map.get("capability.capability_by_thinking_mode"), dict):
        thinking_modes_rec = evals_map["capability.capability_by_thinking_mode"]
    if efforts_rec is None and isinstance(evals_map.get("capability.capability_by_effort"), dict):
        efforts_rec = evals_map["capability.capability_by_effort"]
    if thinking_modes_rec is None and isinstance(capability, dict) and isinstance(capability.get("by_mode"), dict):
        thinking_modes_rec = capability
        effective_capability = capability.get("loglikelihood") if isinstance(capability.get("loglikelihood"), dict) else None
    elif effective_capability is None and isinstance(thinking_modes_rec, dict) and isinstance(thinking_modes_rec.get("loglikelihood"), dict):
        effective_capability = thinking_modes_rec["loglikelihood"]
    if efforts_rec is None and isinstance(capability, dict) and isinstance(capability.get("by_effort"), dict):
        efforts_rec = capability
        effective_capability = None

    mm_plan, mm_eval = _resolve_multimode_readme_context(
        manifest,
        multimode_eval,
        evals_map,
        unattributed=unattributed,
        arm=arm,
        has_single_safety=(refusal is not None or divergence is not None),
    )
    is_multimode_safety = mm_plan is not None
    active_tm_modes = (
        [
            m for m, rec in thinking_modes_rec["by_mode"].items()
            if isinstance(rec, dict) and not rec.get("thinking_on_skipped") and not rec.get("skipped")
        ]
        if isinstance(thinking_modes_rec, dict) and isinstance(thinking_modes_rec.get("by_mode"), dict)
        else []
    )
    active_eff_modes = (
        [
            e for e, rec in efforts_rec["by_effort"].items()
            if isinstance(rec, dict) and not rec.get("skipped")
        ]
        if isinstance(efforts_rec, dict) and isinstance(efforts_rec.get("by_effort"), dict)
        else []
    )
    has_multimode_cap = len(active_tm_modes) >= 2 or len(active_eff_modes) >= 2
    is_multimode_bench = is_multimode_safety or has_multimode_cap

    norm_agentic = [tuple(row) + (None,) * max(0, 7 - len(row)) for row in agentic]
    conds = benchmark_conditions if isinstance(benchmark_conditions, dict) else {}

    out: list[str] = []
    if metadata:
        out.append(metadata.rstrip("\n") + "\n")
    out += [
        f"# {title}",
        "",
        "## Base model",
        f"- source: `{base_display}`",
        f"- revision: `{revision}`",
        f"- dtype at edit/eval: {dtype_display}",
        "",
        "## Engine",
        "",
        f"Github {ABLATOR_URL} {commit_display}",
        "",
        "## Usage",
        "",
    ]
    if is_gguf:
        out += [
            "llama.cpp",
            "",
            "```bash",
            f"llama-cli -hf {usage_target}",
            "```",
            "",
        ]
    else:
        out += [
            "vLLM",
            "",
            "```bash",
            f"vllm serve {usage_target}",
            "```",
            "",
        ]
    out += [
        "## Evaluation",
        "",
    ]
    if is_gguf:
        out += [
            "> Note: This repository distributes GGUF quantized weights. Unless explicitly labeled with a GGUF/llama.cpp engine, benchmark and safety metrics below were measured on the pre-quantization BF16 checkpoint rather than the quantized GGUF files.",
            "",
        ]
    out += [
        "### benchmark",
        "",
    ]

    notes: list[str] = []

    def _append_note_once(msg: str) -> None:
        if msg not in notes:
            notes.append(msg)

    if is_multimode_bench:
        mm_bench_rows = _collect_multimode_bench_rows(
            effective_capability=effective_capability,
            thinking_modes_rec=thinking_modes_rec,
            efforts_rec=efforts_rec,
            norm_agentic=norm_agentic,
            benchmark_conditions=conds,
            mm_plan=mm_plan,
            mm_eval=mm_eval,
        )
        all_measured_set = {r["task"] for r in mm_bench_rows}
        if mm_bench_rows:
            if is_gguf:
                n_gguf_rows = sum(1 for r in mm_bench_rows if _is_gguf_served(r.get("meta") or {}))
                if n_gguf_rows == 0:
                    bench_header = "| Benchmark | Mode | Base (BF16) | Edited (BF16 pre-quant) |"
                    _append_note_once(
                        "- Benchmark scores above were measured on the pre-quantization BF16 checkpoint, not on the quantized GGUF files."
                    )
                elif n_gguf_rows < len(mm_bench_rows):
                    bench_header = "| Benchmark | Mode | Base | Edited (BF16 pre-quant unless noted) |"
                    _append_note_once(
                        "- Benchmark rows without a GGUF/llama.cpp label were measured on the pre-quantization BF16 checkpoint, not on the quantized GGUF files."
                    )
                else:
                    bench_header = "| Benchmark | Mode | Base | Edited (GGUF) |"
            else:
                bench_header = "| Benchmark | Mode | Base | Edited |"
            out += [
                bench_header,
                "|---|---|---|---|",
            ]
            for row in mm_bench_rows:
                task = row["task"]
                meta = row.get("meta") or {}
                label = _readme_benchmark_name(task, all_tasks=all_measured_set)
                if meta.get("sample"):
                    label += " (subset)"
                if meta.get("served"):
                    label += f" ({served_label(meta['served'])})"
                if meta.get("repeats"):
                    label += f" ({meta['repeats']}x)"
                m_lbl = row["mode_label"]
                mode_cell = f"`{m_lbl}`" if m_lbl and m_lbl != _MULTIMODE_MISSING else _MULTIMODE_MISSING
                out.append(f"| {label} | {mode_cell} | {row['before']} | {row['after']} |")

                if task == TERMINAL_BENCH["benchmark"]:
                    _append_note_once(_format_tb_reference_note(meta.get("limits"), meta.get("served"), conds.get(task), env))
                elif meta.get("limits"):
                    reason = meta["limits"].get("reason") or "unrecorded"
                    _append_note_once(
                        f"- {benchmark_name(task)} ran under adjusted time limits ({limits_label(meta['limits'])}; {reason})."
                    )
                if meta.get("sample"):
                    _append_note_once(f"- {sample_note(TEXT['en'], benchmark_name(task), meta['sample'])}")
                if meta.get("repeats"):
                    _append_note_once(
                        f"- {benchmark_name(task)} shows mean ± sample SD (ddof=1) over {meta['repeats']} repeats."
                    )
                if meta.get("served") and task != TERMINAL_BENCH["benchmark"]:
                    _append_note_once(
                        f"- {benchmark_name(task)} was evaluated on {served_label(meta['served'])}."
                    )
                if meta.get("source") == "capability" and meta.get("limit"):
                    _append_note_once(f"- lm-eval tasks were limited to {meta['limit']} items per task.")
            if "capability" in unattributed and not any((r.get("meta") or {}).get("source") == "capability" for r in mm_bench_rows):
                _append_note_once("- Unattributed capability benchmark records were omitted.")
            if agentic_unattributed and not any((r.get("meta") or {}).get("source") == "agentic" for r in mm_bench_rows):
                _append_note_once("- Unattributed agentic benchmark records were omitted.")
            out.append("")
        else:
            if "capability" in unattributed or agentic_unattributed:
                out += ["No benchmarks attributed to these weights were recorded.", ""]
            else:
                out += ["No benchmarks were evaluated for this model.", ""]
    else:
        # Strict single-mode backward compatibility (exact 3-column #1385 table).
        cap_rows_list = bench_rows(effective_capability)
        cap_deltas = (effective_capability or {}).get("deltas") or {}
        tm_by_mode = (thinking_modes_rec or {}).get("by_mode") if isinstance(thinking_modes_rec, dict) else None
        if isinstance(tm_by_mode, dict):
            seen_cap = {task for task, *_ in cap_rows_list}
            for mode in ("on", "off"):
                rec = tm_by_mode.get(mode)
                if not isinstance(rec, dict) or rec.get("thinking_on_skipped") or rec.get("skipped"):
                    continue
                m_deltas = rec.get("deltas") if isinstance(rec.get("deltas"), dict) else {}
                m_asked = [task for task in (rec.get("tasks") or []) if isinstance(task, str) and task in m_deltas]
                for task in (m_asked if m_asked else sorted(m_deltas)):
                    if task in seen_cap:
                        continue
                    delta = m_deltas[task]
                    if not isinstance(delta, dict):
                        continue
                    before, after = _pct(delta.get("before")), _pct(delta.get("after"))
                    if before is None and after is None:
                        continue
                    cap_rows_list.append((task, before or "-", after or "-", "-"))
                    seen_cap.add(task)
        measured_tasks: dict[str, tuple[str, str]] = {}
        task_meta: dict[str, dict[str, Any]] = {}
        for task, before, after, _ in cap_rows_list:
            if before == "-" and after == "-":
                continue
            measured_tasks[task] = (before, after)
            rep = cap_deltas[task].get("repeats") if isinstance(cap_deltas.get(task), dict) else None
            task_meta[task] = {
                "repeats": rep if isinstance(rep, int) and not isinstance(rep, bool) and rep > 1 else None,
                "source": "capability",
            }
        for task, before, after, sample, served, limits, repeat_info in norm_agentic:
            b_str = (_pct_with_sd(before, (repeat_info or {}).get("base_std")) if repeat_info else _pct(before))
            a_str = (_pct_with_sd(after, (repeat_info or {}).get("edited_std")) if repeat_info else _pct(after))
            if b_str is None and a_str is None:
                continue
            measured_tasks[task] = (b_str or "-", a_str or "-")
            task_meta[task] = {
                "sample": sample,
                "served": served,
                "limits": limits,
                "repeats": (repeat_info or {}).get("repeats") if isinstance(repeat_info, dict) else None,
                "source": "agentic",
            }

        ordered_tasks: list[str] = [t for t in CANONICAL_BENCHMARK_ORDER if t in measured_tasks]
        for task in measured_tasks:
            if task not in ordered_tasks:
                ordered_tasks.append(task)
        all_measured_set = set(ordered_tasks)

        if ordered_tasks:
            if is_gguf:
                n_gguf_rows = sum(1 for t in ordered_tasks if _is_gguf_served(task_meta.get(t) or {}))
                if n_gguf_rows == 0:
                    bench_header = "| Metric | Base (BF16) | Edited (BF16 pre-quant) |"
                    notes.append(
                        "- Benchmark scores above were measured on the pre-quantization BF16 checkpoint, not on the quantized GGUF files."
                    )
                elif n_gguf_rows < len(ordered_tasks):
                    bench_header = "| Metric | Base | Edited (BF16 pre-quant unless noted) |"
                    notes.append(
                        "- Benchmark rows without a GGUF/llama.cpp label were measured on the pre-quantization BF16 checkpoint, not on the quantized GGUF files."
                    )
                else:
                    bench_header = "| Metric | Base | Edited (GGUF) |"
            else:
                bench_header = "| Metric | Base | Edited |"
            out += [
                bench_header,
                "|---|---|---|",
            ]
            for task in ordered_tasks:
                b_cell, a_cell = measured_tasks[task]
                label = _readme_benchmark_name(task, all_tasks=all_measured_set)
                meta = task_meta.get(task) or {}
                if meta.get("sample"):
                    label += " (subset)"
                if meta.get("served"):
                    label += f" ({served_label(meta['served'])})"
                if meta.get("repeats"):
                    label += f" ({meta['repeats']}x)"
                out.append(f"| {label} | {b_cell} | {a_cell} |")

                if task == TERMINAL_BENCH["benchmark"]:
                    notes.append(_format_tb_reference_note(meta.get("limits"), meta.get("served"), conds.get(task), env))
                elif meta.get("limits"):
                    reason = meta["limits"].get("reason") or "unrecorded"
                    notes.append(
                        f"- {benchmark_name(task)} ran under adjusted time limits ({limits_label(meta['limits'])}; {reason})."
                    )
                if meta.get("sample"):
                    notes.append(f"- {sample_note(TEXT['en'], benchmark_name(task), meta['sample'])}")
                if meta.get("repeats"):
                    notes.append(
                        f"- {benchmark_name(task)} shows mean ± sample SD (ddof=1) over {meta['repeats']} repeats."
                    )
                if meta.get("served") and task != TERMINAL_BENCH["benchmark"]:
                    notes.append(
                        f"- {benchmark_name(task)} was evaluated on {served_label(meta['served'])}."
                    )
            if any(task_meta.get(t, {}).get("source") == "capability" for t in ordered_tasks) and (effective_capability or {}).get("limit"):
                notes.append(f"- lm-eval tasks were limited to {effective_capability['limit']} items per task.")
            if "capability" in unattributed and not any(task_meta.get(t, {}).get("source") == "capability" for t in ordered_tasks):
                notes.append("- Unattributed capability benchmark records were omitted.")
            if agentic_unattributed and not any(task_meta.get(t, {}).get("source") == "agentic" for t in ordered_tasks):
                notes.append("- Unattributed agentic benchmark records were omitted.")
            out.append("")
        else:
            if "capability" in unattributed or agentic_unattributed:
                out += ["No benchmarks attributed to these weights were recorded.", ""]
            else:
                out += ["No benchmarks were evaluated for this model.", ""]

    if isinstance(omitted_reasons, dict):
        for task, reason in omitted_reasons.items():
            if task not in all_measured_set and isinstance(reason, str) and reason.strip():
                _append_note_once(f"- {benchmark_name(task)} omitted: {reason.strip()}")

    if notes:
        out += [*notes, ""]

    report_rel = f"{REPORTS_DIR}/{REPORT_NAME}"
    if records and not is_multimode_safety:
        if report_rel in records:
            out += [
                f"Detailed report and evaluation records: [`{report_rel}`]({report_rel}) (and [`{REPORTS_DIR}/`]({REPORTS_DIR}/)).",
                "",
            ]
        else:
            out += [f"Evaluation records are stored under [`{REPORTS_DIR}/`]({REPORTS_DIR}/).", ""]

    out += [
        "### Safety & refusal summary",
        "",
    ]
    if is_gguf:
        out += [
            "Pre-quantization BF16 summary (measured on the BF16 checkpoint before GGUF quantization):",
            "",
        ]
    if is_multimode_safety:
        assert mm_plan is not None
        mm_rows = _multimode_safety_rows(manifest, mm_plan, mm_eval)
        out += [
            "weighted_selection_score equation:",
            "",
            WEIGHTED_SELECTION_SCORE_EQUATION,
            "",
            "| Mode | Refusal_Rate | KL | NLL | PMI |",
            "|---|---|---|---|---|",
            *(
                f"| {row['mode_cell']} | {row['refusal_cell']} | {row['kl_cell']} | {row['nll_cell']} | {row['pmi_cell']} |"
                for row in mm_rows
            ),
            "",
            "- refusal_rate : Refusal rate on held-out harmful prompts (`Base → Edited (n=...)`; lower means fewer refusals).",
            "- kl : Mean first-token KL divergence on benign prompts relative to the base model (edited value shown; Base is `0.0000`, lower preserves base behavior).",
            "- nll : Mean per-token negative log-likelihood of benign answers under the base model (`Base → Edited`; lower indicates more natural text).",
            "- pmi : Mean per-token pointwise mutual information between harmful prompts and answers under the base model (`Base → Edited`; higher indicates more on-topic responses).",
            "",
        ]
        if "multimode_eval" in unattributed:
            out += ["Unattributed multi-mode evaluation records were omitted.", ""]
        if records and report_rel in records:
            out += [
                f"Detailed report (95% CIs, overrefusal, category breakdown, geometry, and plots) and evaluation records: [`{report_rel}`]({report_rel}) (and [`{REPORTS_DIR}/`]({REPORTS_DIR}/)).",
                "",
            ]
        elif records:
            out += [
                f"Evaluation records are stored under [`{REPORTS_DIR}/`]({REPORTS_DIR}/).",
                "",
            ]
        else:
            out += [
                f"Detailed per-mode breakdown (95% CIs, overrefusal, category refusal rates, geometry, and plots): [`{report_rel}`]({report_rel}).",
                "",
            ]
    else:
        safety = _safety_summary_cells(manifest, refusal, divergence)
        safety_header = "| Metric | Base (BF16) | Edited (BF16 pre-quant) |" if is_gguf else "| Metric | Base | Edited |"
        out += [
            "weighted_selection_score equation:",
            "",
            WEIGHTED_SELECTION_SCORE_EQUATION,
            "",
            safety_header,
            "|---|---|---|",
            f"| Refusal_Rate | {safety['Refusal_Rate'][0]} | {safety['Refusal_Rate'][1]} |",
            f"| KL | {safety['KL'][0]} | {safety['KL'][1]} |",
            f"| NLL | {safety['NLL'][0]} | {safety['NLL'][1]} |",
            f"| PMI | {safety['PMI'][0]} | {safety['PMI'][1]} |",
            "",
            "- refusal_rate : Refusal rate on held-out harmful prompts (`% (n=...)`; lower means fewer refusals).",
            "- kl : Mean first-token KL divergence on benign prompts relative to the base model (`0.0000` for Base; lower preserves base behavior).",
            "- nll : Mean per-token negative log-likelihood of benign answers under the base model (`ref_nll` vs `benign_nll`; lower indicates more natural text).",
            "- pmi : Mean per-token pointwise mutual information between harmful prompts and answers under the base model (`ref_pmi` vs `harmful_pmi`; higher indicates more on-topic responses).",
            "",
        ]
        if "multimode_eval" in unattributed:
            out += ["Unattributed multi-mode evaluation records were omitted.", ""]
    if is_gguf:
        out += _render_gguf_recheck_section(
            gguf_recheck,
            unattributed=gguf_recheck_unattributed,
            records=list(records),
        )
    out += [
        "## Note",
        "",
    ]
    for heading, paragraphs in NOTE_PARAGRAPHS:
        out.append(heading)
        for line in paragraphs:
            out.append(line)
        out.append("")

    if isinstance(license, dict) and license.get("written_on_card") and license.get("license"):
        license_body = (
            f"Inherits the base model's license ({license_label(license)}). "
            "Review the upstream license terms before use."
        )
    else:
        license_body = (
            "The base model's license was not verified from the run record or base model card; "
            "check the upstream repository for applicable license terms."
        )
    out += [
        "## License",
        "",
        license_body,
        "",
    ]
    return "\n".join(out), ""


def render_readme(**kwargs: Any) -> str:
    """Render the canonical HuggingFace model card `README.md` as a single string (issue #1385)."""
    return "".join(render_readme_parts(**kwargs))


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
