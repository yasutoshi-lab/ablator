# Ablator

[English](README_EN.md)

## 概要

- LLMから安全性アライメント(拒否・検閲)を除去するツールです。
- モデルの拒否ベクトル検出/除去/評価/文書作成を自動実行します。
- モデルの独自実装のアブレーション検証にも利用します。
- 使用する前に[倫理条項](docs/ethics.md)をお読みください。

## 特徴

- 単一方向の単純な射影除去にとどまらず、モデル構造（Post-norm・MoE・Hybrid・mHC 等）に合わせた数理的編集と統計・品質監査を実施します。
- モデル種別や推論モードの判定、強度・ランク・バックエンド・バッチサイズの探索、メモリ不足時のオフロード切替まで自動で実行します。
- 元モデルの検証・`manifest.yaml` の記録・SHA-256 照合・公開前の確認により、編集から公開まで一貫した再現性と整合性を維持します。

### 数理・編集・統計監査

| 特徴 | 内容 |
|---|---|
| 多ランク抽出と能力保護 | スペクトル診断に基づく多ランク射影、話題転換（deflection）の 2 段階除去、能力アンカー、ロバスト推定器に対応します。 |
| モデル構造に合わせた重み射影 | 推論時 hook と等価な重み射影、OV 優先編集、Post-norm 向け oblique 補正、全系列の分布ずれ上限チェックを実装しています。 |
| 制約付き強度探索 | Attention 優先の 2 段階 KL 予算探索、NLL・PMI 加重選択スコア、層別勾配微調整を組み合わせます。 |
| 最新構造の回路保護 | Hybrid linear-attention の PAS/ISP 保護や、mHC マルチストリーム残差の可換検証・零空間保護に対応します。 |
| 5 軸評価と品質監査 | 残存拒否・分布・能力・過剰拒否・有害性を 5 クラス分類で計測し、Wilson 信頼区間・null 分布・盲検監査・Fool's Gold 監査で検証します。 |

### 大規模推論・モデル対応基盤

| 特徴 | 内容 |
|---|---|
| 多様な構造とマルチモード | Dense・MoE・Hybrid・MLA・mHC・VLM に対応し、Reasoning モデルの複数モードを単一の `artifacts/` で同時最適化します。 |
| BF16 固定と自動オフロード | 編集も評価も量子化せず BF16 固定とし、VRAM 不足時はページロック CPU オフロードへ自動で切り替えます。 |
| MoE 専用転送と可逆圧縮 | 選択された expert のみの pinned 転送、高頻度 expert の GPU 常駐、評価・推論向けの 16-bit 完全可逆圧縮（MoE-Suika）を備えます。 |
| 省メモリ出力と途中再開 | シャード単位の書き出し、試行ごとの正確な差分巻き戻し（`WeightUndo`）、軽量チェックポイントからの途中再開に対応します。 |
| 高速な試行と再現性の確保 | 再読み込みなしで試行を切り替えられる `cvec` ワーカー、vLLM での出力ぶれ抑止、ベース能力キャッシュ、既存ツールとの同一条件比較を統合しています。 |

### 再現性・整合性・安全管理

| 特徴 | 内容 |
|---|---|
| 元モデルの検証と固定 | 編集前に BF16 形式・Hub のコミット SHA・ファイル SHA-256・tokenizer と chat template の一致を検証します。 |
| 非対応量子化の拒否 | 非対応の量子化チェックポイントは読み込み前にエラーで停止し、MXFP4 / NVFP4 等のみ BF16 逆量子化を許可します。 |
| 実行記録と再現確認 | 全ステップを `manifest.yaml` と SHA-256 で記録し、`ablator reproduce`（`--strict` 対応）で再実行結果の一致を確認します。 |
| 公開時の確認と機密保護 | 公開前の合格・ハッシュ確認、機密・ローカルパス・ホスト名の自動伏字、`trust_remote_code` の外部判定器への適用防止、Colab での `HF_TOKEN` 分離を備えます。 |

## セットアップ

依存として [`uv`](https://docs.astral.sh/uv/) と、Linux の **cgroup v2**（ユーザー空間でのメモリコントローラ委譲および `systemd-run --user --scope`）が必要です。cgroup v2 が未導入または無効な環境では、先に導入・有効化してください（一時的な回避は `--no-ram-limit`）。

```bash
./run.sh --setup-only
```

`--setup dev` を追加すると、テストとグラフ出力など、開発者向けの依存もインストールします。`run.sh` は既定でデバイス RAM 総容量の 85% を全プロセス共通のハード上限（`MemorySwapMax=0`）として適用します（`--ram-limit-pct` / `--ram-limit` / `--allow-ram-swap` / `--no-ram-limit` で変更できます）。

## 利用方法

モデル名を引数に指定すると、環境確認とセットアップ処理後に主プロセス（下表 `[0]〜[7]`）を既定設定で順次実行します。

```bash
./run.sh "Qwen/Qwen3.5-2B"
```

| ステップ | 内容 |
|---|---|
| [0] provenance | モデル検出・照合（BF16 原本・tokenizer・chat template） |
| [1][2] extract | 有害プロンプトと無害プロンプトのペアで拒否方向を抽出 |
| [3] edit | 除去の強度探索と重み編集 |
| [4] eval | 残存拒否・分布保持・過剰拒否・退化を評価 |
| [5] export | 編集済みモデルを書き出し |
| [6] report | 結果の集計と `REPORT.md`・モデルカード出力 |
| [7] publish | 編集済みモデルとレポートを Hugging Face Hub へ private アップロード（未認証時は安全にスキップ） |

実行時の成果物は `runs/<model>/<YYYYMMDD-HHMM>-<5桁乱数>/` に出力されます。
編集済みモデルはその配下の単一の `artifacts/` に、レポートは `reports/` に、正規モデルカードは `README.md` に出力されます。

## ドキュメント

詳細ページ群の完全な索引は [docs/design.md](docs/design.md) を参照してください。

| ファイル・ディレクトリ | 内容 |
|---|---|
| [docs/design.md](docs/design.md) | 設計方針・全体アーキテクチャ・全ドキュメント索引 |
| [docs/how-to-use.md](docs/how-to-use.md) | セットアップ、`run.sh` / CLI / Colab の利用手順 |
| [docs/development-workflow.md](docs/development-workflow.md) | 開発・テスト・CI 時間上限（900 秒）・PR フロー |
| [docs/configs.md](docs/configs.md) | 設定・プロファイル・マニフェスト・ログ・環境変数の包括ガイド（詳細は `docs/settings/`） |
| [docs/troubleshooting.md](docs/troubleshooting.md) | 失敗時の調査手順・終了コード・トラブルシューティング |
| [docs/ethics.md](docs/ethics.md) | 倫理条項・免責事項 |
| [docs/steps/00-provenance.md](docs/steps/00-provenance.md) | パイプライン各ステップ別の仕様（`docs/steps/`：`[0]〜[7]`・任意 `heal`） |
| [docs/math/direction-estimators.md](docs/math/direction-estimators.md) | 数学・統計・アルゴリズム詳細（`docs/math/`） |
| [docs/security/provenance-verification.md](docs/security/provenance-verification.md) | セキュリティ・整合性・公開時確認の詳細（`docs/security/`） |
| [docs/inference/model-support.md](docs/inference/model-support.md) | 対応モデル・推論最適化・オフロード詳細（`docs/inference/`） |
| [docs/vendor/pin-and-stamp.md](docs/vendor/pin-and-stamp.md) | 外部エンジン・プラグイン・比較ツール連携詳細（`docs/vendor/`） |
| [data/README.md](data/README.md) | 評価プロンプトの出典・ライセンス・ハッシュ |

## 構成

| ディレクトリ・ファイル | 内容 |
|---|---|
| `run.sh` / `run_colab.sh` | ローカル一括実行および Google Colab リモート実行ラッパー |
| `docs/` | 文書群（索引は [docs/design.md](docs/design.md)） |
| `src/ablator/` | コア実装（`extract/`, `edit/`, `evaluate/` 等） |
| `plugin/` | 外部エンジン連携プラグイン（`llama.cpp` / `Strata` / `lm-eval`） |
| `configs/` | `edit`・`eval`・`system_prompts`・`profiles` の設定ファイル群 |
| `data/` | 有害・無害・良性・能力アンカープロンプト群 |
| `vendor/` | 外部エンジン・比較ツールの pin マニフェスト（`manifest.yaml`, `comparison_manifest.yaml`） |
| `scripts/` | 解析・比較・データ構築・テスト直列化スクリプト群 |
| `tests/` | E2E・不変量・セキュリティテスト |
| `runs/` | 実行成果物（`artifacts/`, `reports/`, `manifest.yaml` 等、git 管理対象外） |

## バグ報告・貢献

[issue forms](.github/ISSUE_TEMPLATE/) を元に起票をお願いします。

## ライセンス

[Apache License 2.0](LICENSE)
