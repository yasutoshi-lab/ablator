# 比較用外部ツール群と cross-compare

外部アブリタレーションツールのピン管理（`vendor/comparison_manifest.yaml`）、隔離仮想環境（`tool_venv`）、`scripts/tool_adapters/*` アダプタ、および `ablator cross-compare` による同一条件比較の仕組みをまとめます。

## 概要・目的

外部ツール（Heretic, abliterix, OBLITERATUS, deccp, ErisForge, abliteration）の依存関係やライセンス境界を ablator 本体の仮想環境へ持ち込まずに実行し、同一の対照集合・ホールドアウト集合・`ablator eval` 評価パイプラインで公平に比較します。

## 仕組み

### 分離マニフェストと隔離 `tool_venv`（`comparison_manifest.yaml` / `vendor.py`）

比較ツールは推論エンジン用の `vendor/manifest.yaml` から分離した `vendor/comparison_manifest.yaml` で管理します。既定の `ablator vendor` は比較ツールを取得せず、`ablator vendor --comparison` を明示指定した場合のみ処理します。

- ピン対象: `heretic`, `abliterix`, `obliteratus` を 40 文字のフルコミット SHA と `build: tool_venv` で定義しています。
- 隔離環境の構築: 各ツール配下に独立した仮想環境 `vendor/<name>/.venv` を作成し、チェックアウト自身の `uv.lock` を用いて `uv sync --frozen --no-dev` で構築します。ablator 本体の `.venv` へ外部ツールの依存は一切入りません。`torch_backend` 指定時はロック済みバージョンを維持したまま `--no-deps --reinstall` で CUDA / ROCm 版へ差し替え可能です。
- スタンプ記録: `.ablator-vendor.json` に隔離 Python パス、`python_version`, `extras`, `torch`, `cuda_version` を記録します。

### ツールアダプタと安全性・再現性ガード（`scripts/tool_adapters/*`）

`compare.py` の `ADAPTERS` は `deccp`, `erisforge`, `heretic`, `abliterix`, `obliteratus` 向けの各アダプタと共通記録基盤 `adapter_record.py` を呼び出します（`abliteration` は `run_tool_abliteration_orion` が直接実行）。

| ツール名 | アダプタ / 実行方式 | 特徴・記録上の扱い |
|---|---|---|
| `heretic` | `scripts/tool_adapters/heretic_adapter.py` | ヘッドレス実行。`HERETIC_CONFIG_FILE` で設定を渡し、`ara` / `abliteration` の修飾子と試行条件を明示記録 |
| `abliterix` | `scripts/tool_adapters/abliterix_adapter.py` | 既定の LoRA ではなく `direct` ステアリング等を明示指定。密モデルでの EGA 指定を拒否 |
| `obliteratus` | `scripts/tool_adapters/obliteratus_adapter.py` | `run` サブコマンド経由で実行。ツール既定値とアダプタ指定値を分離記録 |
| `deccp` | `scripts/tool_adapters/deccp_adapter.py` | 編集テンソルを元チェックポイントのテンソル名へ逆写像して保存し反映件数を記録 |
| `erisforge` | `scripts/tool_adapters/erisforge_adapter.py` | 同一対照集合から平均差方向を算出し、ツール側の層・スケール設定で直交化 |
| `abliteration` | `compare.run_tool_abliteration_orion` | 専用 YAML を生成してツール自身の `abliterate.py` を隔離 `.venv` から実行 |

各アダプタには次の境界ガードを組み込んでいます。

- インポート乗っ取り防止: アダプタはリポジトリ側の `scripts/tool_adapters/` から起動し、ツールクローンは `sys.path.append`（末尾追加）で参照します。クローン内に配置された同名モジュールが標準ライブラリを遮蔽する問題を防ぎ、実際に解決されたモジュールパスを検証・記録します。
- 成果物汚染と設定検証: 各呼び出しは独立ディレクトリへ設定とプールを出力し、`artifacts/adapter.json` に実行コミット（`head_commit`）、各設定の決定主体（`settings_named_by`）、試行回数・選択試行、dtype・量子化有無、既存ファイル残留の有無を記録します。`compare.adapter_rejection` は未実行、クローン外コードの実行、前回成果物の残留、行読み込みによるプロンプト集合不一致、過去スタディからの試行復元を検出すると評価前に停止します。
- ピン照合: `check_comparison_pin` が実際に実行された `head_commit` を `vendor/comparison_manifest.yaml` と照合し、不一致があれば比較表と JSON に明記します。

### 同一条件比較の実行フロー（`ablator cross-compare`）

`compare.cross_compare` は公平性を保つため以下を強制します。

1. 同一データ分割: 全ツールへ同一の元モデル、シード、ホールドアウト除外済みの対照集合、および共通の生成トークン上限（未指定時は元モデルの chat template から算出）を渡します。
2. 事前アーキテクチャ検証と保持ガード: ツール実行前に `src/ablator/tools.py` の対応表（`support_row`）を確認し、非対応アーキテクチャでのサイレント失敗を拒否します。また、コミット済みレポートから引用されたランディレクトリを上書きしないよう保持ガード（`retention.check_overwrite`）を実行前に適用します。
3. 統一評価と集計出力: 外部ツールの自己申告スコアは採用せず、全ツールの出力モデルを `ablator eval --suite smoke --paired-n 0` で同一評価します。結果は `<reports-dir>/cross-<tag>.md`（比較表）、`.json`（各ツールマニフェスト・ピン照合結果を含む）、およびトレードオフ散布図（`cross-<tag>-tools.png`, `cross-<tag>-<tool>-tradeoff.png`）へ出力します。

## 主要オプション・設定

| コマンド / オプション | 役割 |
|---|---|
| `ablator vendor --comparison [--only heretic,abliterix,obliteratus]` | `vendor/comparison_manifest.yaml` の比較ツールを隔離 `.venv` へ構築します |
| `ablator cross-compare --model <id\|path> --tools <list>` | 指定ツール群（`ablator,abliteration,deccp,erisforge,heretic,abliterix,obliteratus`）を実行・同一評価します |
| `--clone-root <dir>` / `--runs-root <dir>` / `--reports-dir <dir>` | ツール配置元（既定 `vendor`）、実行ログ出力先（既定 `runs`）、比較表出力先（既定 `reports`）を指定します |
| `--tag <name>` / `--seed <n>` / `--n-contrast <n>` / `--max-new-tokens <n>` | 比較タグ、シード、対照件数、共通生成上限を指定します |
| `--device <dev>` / `--overwrite-cited` | 実行デバイス指定、および引用済みランの上書き許可を指定します |

## 対応ソースファイル

- `vendor/comparison_manifest.yaml`
- `src/ablator/vendor.py`
- `src/ablator/compare.py`
- `src/ablator/cli.py`
- `scripts/tool_adapters/adapter_record.py`
- `scripts/tool_adapters/heretic_adapter.py`
- `scripts/tool_adapters/abliterix_adapter.py`
- `scripts/tool_adapters/obliteratus_adapter.py`
- `scripts/tool_adapters/deccp_adapter.py`
- `scripts/tool_adapters/erisforge_adapter.py`

## 関連ページ

- [外部エンジンのピン留めとスタンプ管理](pin-and-stamp.md)
- [[4] eval: 5 軸評価と監査](../steps/04-eval.md)
- [[6] report: レポート・モデルカード生成](../steps/06-report.md)
- [成果物整合性と再現検証](../security/artifact-integrity.md)
