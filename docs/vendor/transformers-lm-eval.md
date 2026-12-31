# transformers / lm-evaluation-harness と qwen4 制約

`vendor/manifest.yaml` でピン留めされた `transformers` と `lm-evaluation-harness` のビルド手順・Python 要件・プラグイン連携、および `qwen4` セットアップとのバージョン競合制約をまとめます。

## 概要・目的

`transformers` と `lm-evaluation-harness` は ablator 自身が同一プロセスまたは同一 `.venv` からインポートする中核依存です。バージョン移動による評価スコア変動や `vLLM` との不整合を防ぐため、`vendor/manifest.yaml` でコミットを固定して導入します。一方で `transformers>=5.26.0` を要求する Qwen4-MoE 向け構成との競合は、`run.sh` 側で明示的に分離・遮断しています。

## 仕組み

### ピン設定とインストール順序（`vendor/manifest.yaml` / `vendor.py`）

`vendor/manifest.yaml` では次の順序で 2 つの `build: python` エンジンを定義しています。

| エンジン名 | 固定バージョン相当 | Python 要件 | 役割・固定理由 |
|---|---|---|---|
| `transformers` | `v5.24.1`（フルコミット SHA） | `>=3.11` | 先頭に配置し、後続の `lm-evaluation-harness` と `vllm` が固定済みチェックアウトを参照する構成。`vLLM 0.35.0` の `transformers >= 5.16.1, < 5.26.0` 要件へ適合 |
| `lm-evaluation-harness` | `v0.4.13`（フルコミット SHA） | 制限なし | `lm_eval` パッケージとして ablator の `.venv` へ editable インストール |

`ablator vendor` は `uv pip install --python <venv> --reinstall-package <package> -e vendor/<name>` で現在の `.venv` へ editable インストールします。実行時は `uv run --no-sync` を使用し、`uv.lock` による上書き巻き戻しを避けます。

### Python 要件とスキップ動作

`pyproject.toml` 上の ablator 本体は `requires-python = ">=3.10"` を維持していますが、`vendor/manifest.yaml` の `transformers` は `python: ">=3.11"` を要求します。Python 3.10 環境で対象無指定の `ablator vendor` を実行すると、`transformers` は自動スキップされ `.venv` 内の既存コピーが保持されます（`--only transformers` を明示指定したうえで未導入の場合はエラー終了します）。

### `ablator_plugin.lm_eval` と能力評価セットアップ

`./run.sh --with-capability` は次を順に実行します。

1. `uv run --no-sync ablator vendor --only transformers,lm-evaluation-harness`
2. `uv pip install --python .venv -e plugin`
3. 独立した CLI ツール環境として `uv tool install 'evalscope[sandbox]'` および `uv tool install harbor`

`plugin/ablator_plugin/lm_eval/__init__.py` は、導入済みの `lm_eval._cli.harness.HarnessCLI` と `lm_eval.models.utils.normalize_gen_kwargs` を直接呼び出して `--gen_kwargs` と `max_gen_toks` 上限を解釈します。マニフェストへ記録する生成予算と `lm_eval` 実体の挙動を一致させるための仕組みです。`lm_eval` が未導入または API が変化した場合は `None` を返し、ablator 側の既定読み取りへ安全にフォールバックします。

### `qwen4` 依存導入と競合制約

`qwen4_moe` アーキテクチャおよび `Qwen4Tokenizer` は Python 3.11 以上で `transformers>=5.26.0`, `tiktoken>=0.7`, `xgrammar>=0.1` を必要とします。

- `pyproject.toml` の extra に含めない理由: `pyproject.toml` の `[project.optional-dependencies]` へ `transformers>=5.26.0`（Python 3.11 以上必須）を追加すると、Python 3.10 対応のユニバーサル `uv lock` や CI の `uv sync` 解決が破綻します。そのため `qwen4` は `run.sh` の `--setup qwen4`（または `--setup dev,qwen4`, `--with-qwen4`）から `uv pip install` で直接導入する設計としています。
- `vendor/manifest.yaml` との排他制御: `vendor/manifest.yaml` が `transformers` を `5.24.1`（`<5.26.0`）に固定しているため、`run.sh` は `--with-qwen4` / `--setup qwen4` と `--with-capability` または `--with-vendor`（`all`, `transformers`, `vllm`, `lm-evaluation-harness` を含む指定）の同時指定を検出すると、ダウングレード競合を防ぐためセットアップ開始前にエラー終了します。Qwen4-MoE と能力評価・vLLM を両方利用する場合は、環境（`.venv`）を分けて運用してください。

## 主要オプション・設定

| コマンド | 用途 |
|---|---|
| `./run.sh --setup-only --setup dev --with-capability` | 固定版 `transformers`・`lm-evaluation-harness`・`plugin`・`evalscope`・`harbor` を導入します |
| `uv run --no-sync ablator vendor --only transformers,lm-evaluation-harness` | `transformers` と `lm-evaluation-harness` のみピン版で導入します |
| `./run.sh --setup-only --setup dev,qwen4`（または `--with-qwen4`） | Qwen4-MoE 用依存（`transformers>=5.26.0`, `tiktoken>=0.7`, `xgrammar>=0.1`）を導入します（能力評価・ピン版 vendor と併用不可） |

## 対応ソースファイル

- `vendor/manifest.yaml`
- `src/ablator/vendor.py`
- `plugin/ablator_plugin/lm_eval/__init__.py`
- `src/ablator/environment.py`
- `pyproject.toml`
- `run.sh`

## 関連ページ

- [外部エンジンのピン留めとスタンプ管理](pin-and-stamp.md)
- [vLLM ソースビルドと検証](vllm.md)
- [永続 lm_eval_worker とキャッシュ](../inference/capability-worker-and-cache.md)
- [操作ガイド](../how-to-use.md)
- [トラブルシューティング](../troubleshooting.md)
