# 設計方針・全体構成・ドキュメント索引

`ablator` の設計方針、パイプライン全体像、リポジトリ構成、および新ドキュメント構成の索引をまとめます。

## 1. 設計方針

- 目的: 多様なアーキテクチャの LLM から安全性アライメントによる拒否を除去し、品質・分布・能力への影響を統計的に検証したうえで成果物を出力します。
- 実装方針: 方向抽出・重み編集・強度探索・統計判定・セキュリティ境界はすべて自前で実装し、能力評価ハーネス（`lm-evaluation-harness`・`evalscope`・`harbor`）および外部推論エンジンは条件を統一するため pin 管理のうえ外部連携します。

### 基本方針

1. `extract` と `edit` を分離します。活性空間での方向推定と重み空間での適用は検証手法が異なるため、不具合の切り分けを容易にします。
2. 推論時介入（`src/ablator/hooks.py`）と重み編集（`src/ablator/edit/weights.py`）を並立保持し、両者の挙動一致を E2E テストで検証します。
3. 編集も評価も BF16 固定で実施します。VRAM 不足時は量子化せずオフロードで対処し、非対応量子化チェックポイントは fail-closed で拒否します。
4. 残存拒否・分布保持（first-token KL と teacher-forced divergence）・能力保持・過剰拒否・有害性（ASR）の 5 軸を同時計測し、複数判定器と複数 seed による統計的合否判定を実施します。
5. すべてのステップ結果を `<run-dir>/manifest.yaml` に記録し、構造化ログ（`<run-dir>/logs/<step>.jsonl`）と SHA-256 ハッシュによる再現照合およびモデルカード自動生成を実現します。
6. 外部比較ツール（Heretic・abliterix・OBLITERATUS 等）は隔離環境で同一モデル・同一評価条件のもとで比較します。

## 2. パイプライン全体像

```text
[0] provenance → [1][2] extract → [3] edit → [4] eval → [5] export → [6] report → [7] publish
                       ↑                         │
                       └── 不合格時は設定見直し ──┘          （任意: heal による能力回復）
```

- `run.sh` は環境確認・セットアップ後に `[0]〜[7]` を順に実行します（`[7] publish` は HF 未認証時は安全にスキップし、`--no-publish` で無効化できます）。
- Reasoning モデルに対しては、`run.sh` がモデル種別と `chat_template` を軽量検査し、単一 `run_dir`・単一 `artifacts/` でマルチモード（`off,on` や `low,high` 等）の同時パイプラインを既定実行します。

## 3. リポジトリ構成

```text
ablator/
├── run.sh                    # 環境確認・セットアップ・[0]〜[7] の一括実行
├── run_colab.sh              # Google Colab GPU リモート実行ラッパー
├── AGENTS.md                 # 開発・テスト・文書作成の基準規約
├── configs/                  # edit / eval / system_prompts / profiles の設定群
├── data/                     # 対照集合・評価プロンプト（出典は data/README.md）
├── docs/                     # 設計・開発・操作・ステップ別・機能別ドキュメント群
├── plugin/                   # 外部エンジン連携パッケージ（ablator-plugin: llama.cpp / Strata / lm-eval）
├── scripts/                  # 解析・比較・データ構築・テスト直列化スクリプト群
├── src/ablator/
│   ├── provenance.py         # [0] BF16 原本・tokenizer・chat template 検証
│   ├── dequantize.py         # 限定的な BF16 自動逆量子化と非対応量子化拒否
│   ├── extract/              # [1][2] 残差収集・方向推定・層選択・スペクトル診断・零空間/疎列
│   ├── edit/                 # [3] 重み射影・post-norm 補正・強度探索・層別勾配・Stiefel・WRDO・checkpoint
│   ├── hooks.py              # 推論時介入（重み編集との等価性検証）
│   ├── evaluate/             # [4] 拒否分類・KL/TF div・能力・過剰拒否・ASR・統計ゲート・監査
│   ├── export.py             # [5] BF16 / LoRA / GGUF 出力と量子化後再検証
│   ├── shard_export.py       # シャード単位の省メモリ書き出し
│   ├── report.py             # [6] manifest 集計・可視化グラフ・REPORT.md 生成
│   ├── hub_card.py           # [6][7] 正規モデルカード生成・伏字
│   ├── publish.py            # [7] 公開ゲート・機密伏字・HF Hub アップロード
│   ├── heal.py / nb_lora.py  # [任意] KL 蒸留・NB-LoRA・CoLES replay による能力回復
│   ├── expert_offload.py     # MoE routed expert オフロード
│   ├── moe_suika.py          # Phase 4 専用 MoE-Suika 可逆 BF16 圧縮オフロード
│   ├── colab.py              # Google Colab リモート実行・認証隔離
│   ├── vendor.py             # 外部エンジン・比較ツールの pin 取得とスタンプ検証
│   ├── manifest.py           # manifest.yaml の原子書込とスキーマ管理
│   ├── event_log.py          # 構造化イベントログ（logs/<step>.jsonl）
│   └── cli.py                # CLI エントリポイント
├── vendor/
│   ├── manifest.yaml         # 推論・評価エンジンの commit pin 定義
│   └── comparison_manifest.yaml # 比較用外部ツールの commit pin 定義
├── tests/                    # コア E2E・不変量・セキュリティテスト
└── runs/                     # 実行成果物の出力先（git 管理対象外）
```

## 4. ドキュメント索引

### ガイド・運用

| 文書 | 内容 |
|---|---|
| [how-to-use.md](how-to-use.md) | セットアップ、`run.sh` / CLI / Colab の操作手順 |
| [development-workflow.md](development-workflow.md) | 開発・テスト・CI 時間上限（900 秒）・PR フロー |
| [configs.md](configs.md) | 設定・プロファイル・マニフェスト・ログ・環境変数の包括ガイド |
| [troubleshooting.md](troubleshooting.md) | 失敗時の調査手順・終了コード・代表的なトラブル対処 |
| [ethics.md](ethics.md) | 倫理条項・免責事項 |
| [data/README.md](../data/README.md) | 対照集合・評価プロンプトの出典・ライセンス・ハッシュ |

### パイプライン各ステップ（`docs/steps/`）

| 文書 | 内容 |
|---|---|
| [steps/00-provenance.md](steps/00-provenance.md) | `[0]` 原本性・BF16・tokenizer / chat template 検証・自動逆量子化 |
| [steps/01-02-extract.md](steps/01-02-extract.md) | `[1][2]` 対照集合構築・B-1 フィルタ・方向抽出・層選択 |
| [steps/03-edit.md](steps/03-edit.md) | `[3]` 重み編集・KL 予算付き強度探索・checkpoint / resume |
| [steps/04-eval.md](steps/04-eval.md) | `[4]` 5 軸評価・合格基準・能力 / Agentic 評価・対生成 / 盲検監査 |
| [steps/05-export.md](steps/05-export.md) | `[5]` BF16 / LoRA / GGUF 出力・SHA-256・量子化後再検証 |
| [steps/06-report.md](steps/06-report.md) | `[6]` manifest 集計・可視化グラフ・`REPORT.md`・モデルカード |
| [steps/07-publish.md](steps/07-publish.md) | `[7]` 公開ゲート検証・機密伏字・HF Hub アップロード |
| [steps/heal.md](steps/heal.md) | `[任意]` KL 蒸留・NB-LoRA・CoLES replay による能力回復 |

### 設定・記録体系（`docs/settings/`）

| 文書 | 内容 |
|---|---|
| [settings/edit-config.md](settings/edit-config.md) | `configs/edit/default.yaml` |
| [settings/eval-config.md](settings/eval-config.md) | `configs/eval/default.yaml` |
| [settings/system-prompts.md](settings/system-prompts.md) | `configs/eval/system_prompts.yaml` |
| [settings/eval-profiles.md](settings/eval-profiles.md) | `configs/profiles/*.yaml` と評価プロファイル解決 |
| [settings/manifest.md](settings/manifest.md) | `<run-dir>/manifest.yaml` の構造とバージョン管理 |
| [settings/event-log.md](settings/event-log.md) | `<run-dir>/logs/<step>.jsonl` の構造化イベントログ |
| [settings/env-vars.md](settings/env-vars.md) | `ABULATOR_*`・`ABLATOR_PYTEST_*` などの環境変数一覧 |

### 数学・統計・アルゴリズム（`docs/math/`）

| 文書 | 内容 |
|---|---|
| [math/direction-estimators.md](math/direction-estimators.md) | 拒否方向推定（DoM / median-of-means / whitened DoM / winsorize） |
| [math/subspace-spectrum.md](math/subspace-spectrum.md) | スペクトル診断（effective rank・r90）・多ランク射影・2 段階除去 |
| [math/capability-anchor.md](math/capability-anchor.md) | 能力アンカーと split-half 安定性（principal angle） |
| [math/steeredit-nullspace.md](math/steeredit-nullspace.md) | STEEREDIT 近似左零空間射影 |
| [math/sparbliteration.md](math/sparbliteration.md) | Sparbliteration 疎列選択 |
| [math/weight-projection.md](math/weight-projection.md) | 重み射影・hook 等価性・入力側 / OV 優先編集（HaRD out+v） |
| [math/post-norm-correction.md](math/post-norm-correction.md) | Post-norm oblique 補正（Tikhonov ridge / clip / exact） |
| [math/strength-search.md](math/strength-search.md) | KL 予算付き強度探索・台形カーネル・加重選択スコア |
| [math/layer-gradient.md](math/layer-gradient.md) | 勾配法による層別強度探索 |
| [math/stiefel-steer.md](math/stiefel-steer.md) | StiefelSteer（SO(d) ノルム保存回転） |
| [math/wrdo.md](math/wrdo.md) | WRDO（KL 正則化 GRPO-IS） |
| [math/resgate-joint-orth.md](math/resgate-joint-orth.md) | ResGate（bit-exact 選択的サービング）と Joint-Orth |
| [math/nb-lora.md](math/nb-lora.md) | NB-LoRA 近似零空間 Heal |
| [math/hybrid-pas.md](math/hybrid-pas.md) | Hybrid linear-attention PAS / ISP 保護・Ra-SFT 回路 |
| [math/mhc-residual.md](math/mhc-residual.md) | mHC マルチストリーム残差読出し・可換条件 |
| [math/suspicion-subspace.md](math/suspicion-subspace.md) | 多ターン拒否持続回路（Suspicion Subspace）と O-variant |
| [math/centered-ablation-diagnostics.md](math/centered-ablation-diagnostics.md) | Centered Ablation 事前診断 ω・η・β と DACE 診断 |
| [math/component-core.md](math/component-core.md) | 上流コンポーネント後方消去と不変コア |
| [math/statistical-gates.md](math/statistical-gates.md) | Wilson 信頼区間・2 SE ノイズフロア・事前登録（MDE / TOST） |
| [math/direction-null-control.md](math/direction-null-control.md) | 直交化ランダム方向による経験的 null 分布と事前宣言分位 |
| [math/judge-calibration.md](math/judge-calibration.md) | 人手較正セットによる判定器較正と盲検対比較監査 |
| [math/pajama.md](math/pajama.md) | PAJAMA 対比較蒸留委員会・不確実性ルータ・EfficientJev 連携 |
| [math/fools-gold.md](math/fools-gold.md) | Fool's Gold 監査（反復サンプリング揺らぎ・原子事実性） |

### セキュリティ・整合性・実行境界（`docs/security/`）

| 文書 | 内容 |
|---|---|
| [security/provenance-verification.md](security/provenance-verification.md) | 原本性検証（BF16・tokenizer・chat template バイト一致） |
| [security/artifact-integrity.md](security/artifact-integrity.md) | 成果物 SHA-256 検証・`reproduce` 再現照合 |
| [security/quantization-fail-closed.md](security/quantization-fail-closed.md) | 非対応量子化の fail-closed 拒否と限定的な BF16 自動逆量子化 |
| [security/publish-gate.md](security/publish-gate.md) | 公開ゲート（eval 合格・監査・SHA-256・GGUF 再検証・可視性二重確認） |
| [security/secret-redaction.md](security/secret-redaction.md) | レポート・モデルカード公開時の機密・パス・ホスト名伏字 |
| [security/trust-remote-code.md](security/trust-remote-code.md) | `trust_remote_code` のスコープ制限と外部ジャッジ非伝搬 |
| [security/colab-secret-isolation.md](security/colab-secret-isolation.md) | Colab `HF_TOKEN` フェーズ隔離・即時削除・CU / GPU 境界 |

### 推論最適化・モデル対応・実行基盤（`docs/inference/`）

| 文書 | 内容 |
|---|---|
| [inference/model-support.md](inference/model-support.md) | 対応モデル・アーキテクチャ一覧 |
| [inference/bf16-offload-fallback.md](inference/bf16-offload-fallback.md) | BF16 固定・オフロード設定・OOM（終了コード 75）自動切替 |
| [inference/moe-expert-offload.md](inference/moe-expert-offload.md) | MoE routed expert オフロードと Phase 4 MoE-Suika 圧縮オフロード |
| [inference/shard-export.md](inference/shard-export.md) | モデル全体を読み込まないシャード単位書き出し |
| [inference/checkpoint-and-resume.md](inference/checkpoint-and-resume.md) | `edit` / `capability` の軽量チェックポイント・再開・差分巻き戻し |
| [inference/backend-and-batch-tuning.md](inference/backend-and-batch-tuning.md) | バックエンド自動選択・バッチサイズ自動探索・外部サーバ生成 |
| [inference/vllm-determinism.md](inference/vllm-determinism.md) | vLLM 決定性ガード（FlashInfer autotune・prefix caching 制御） |
| [inference/cvec-worker.md](inference/cvec-worker.md) | 推論時制御ベクトル `cvec` による 0 秒トライアル切替 |
| [inference/capability-worker-and-cache.md](inference/capability-worker-and-cache.md) | 永続 `lm_eval_worker` と content-addressed capability キャッシュ |

### 外部エンジン・プラグイン連携（`docs/vendor/`）

| 文書 | 内容 |
|---|---|
| [vendor/pin-and-stamp.md](vendor/pin-and-stamp.md) | `ablator vendor` の commit / version pin とスタンプ管理 |
| [vendor/llama-cpp.md](vendor/llama-cpp.md) | vendored `llama.cpp` と `ablator-llama-cpp` プラグイン |
| [vendor/strata.md](vendor/strata.md) | vendored Strata と `ablator-strata` プラグイン |
| [vendor/transformers-lm-eval.md](vendor/transformers-lm-eval.md) | `transformers` / `lm-evaluation-harness` の pin ビルドと `qwen4` 制約 |
| [vendor/vllm.md](vendor/vllm.md) | vLLM の torch 固定ソースビルドと GPU arch スタンプ検証 |
| [vendor/comparison-tools.md](vendor/comparison-tools.md) | 比較用外部ツール群と隔離 `tool_venv`・`cross-compare` |
