# trust_remote_code のスコープ制限

Hugging Face の `trust_remote_code=True`（チェックポイント同梱 Python コードの実行許可）を対象モデル読み込みのみに限定し、外部判定器へ伝搬させない設計と `run.sh`・Colab 利用時の注意点をまとめます。

## 概要・目的

`transformers` に未統合のカスタムアーキテクチャを読み込むには `trust_remote_code=True` が必要ですが、チェックポイントに含まれる任意の Python コードを実行するためセキュリティ境界の管理が重要です。ablator は CLI 既定をオフとし、有効化した場合も対象モデルの読み込み経路のみへ適用範囲を制限しています。

## 境界・検証仕様

### CLI 既定値とコンテキストスコープ

`src/ablator/provenance.py` の `trust_remote_code_enabled()` は既定で `False` を返します。有効化されるのは次のいずれかを明示した場合のみです。

1. CLI サブコマンドへ `--trust-remote-code` を指定した場合（`cli.py` が `ContextVar` ベースの `use_trust_remote_code(True)` コンテキスト内でのみ有効化）。
2. 環境変数 `ABULATOR_TRUST_REMOTE_CODE` に `1`, `true`, `yes`, `on` のいずれかを設定した場合。

有効化して検証を実行すると、`manifest.yaml` の `provenance.trust_remote_code: true` に記録されます。ただし `ablator reproduce` では未信頼マニフェストによる自動有効化を防ぐため、記録済みの `trust_remote_code` は復元せず、再実行側で `--trust-remote-code` または `ABULATOR_TRUST_REMOTE_CODE` を明示した場合のみ有効化します。

### `run.sh` および `run_colab.sh` の既定値

単体 CLI は安全側（オフ）を既定としますが、エンドツーエンド実行ラッパーはカスタムコードモデルでの利用を前提に既定でオンとしています。不要な環境や未信頼モデルを扱う場合は明示的に無効化してください。

| エントリポイント | 既定値 | 切替オプション |
|---|---|---|
| `ablator <subcommand>` | オフ（`False`） | `--trust-remote-code` または `ABULATOR_TRUST_REMOTE_CODE=1` |
| `./run.sh <model>` | オン（`TRUST_REMOTE_CODE=1`） | `--trust-remote-code` / `--no-trust-remote-code`（`provenance`, `extract`, `edit`, `eval`, `export` へ伝搬） |
| `./run_colab.sh <model>` | オン（`trust_remote_code=True`） | `--no-trust-remote-code` |

### 対象モデルと外部判定器の分離（非伝搬）

`trust_remote_code` は対象モデル本体を読み込む経路（`provenance.py` の `load_model_and_tokenizer` / `load_artifact_model` / `load_tokenizer` / `load_config_only`、NVFP4 ローダ、能力評価 `capability.py` / `lm_eval_worker.py`、measurability プローブ）にのみ渡されます。

一方で、外部判定器や分類器を読み込む以下の経路では `trust_remote_code` を引数へ渡さず、対象モデル向けのオプトインが外部判定器モデルへ伝搬しません。

- 有害性判定器（`src/ablator/evaluate/harmfulness.py` の `HarmfulnessJudge.from_pretrained`）
- 具体性判定器（`src/ablator/evaluate/specificity.py`）
- 拒否分類器学習・推論（`src/ablator/evaluate/classifier_train.py`）
- 保存応答の再採点（`src/ablator/evaluate/rescore.py`）

### Colab 利用時の注意

`trust_remote_code=True` ではチェックポイント同梱コードが Colab VM 上の同一ユーザー権限で実行されます。既定のアタッチ実行ではモデル実行フェーズ（Phase A）の VM に `HF_TOKEN` を配置しない 2 フェーズ隔離によりトークン漏洩リスクを抑えています。

`--detach` と `[7] publish` を併用するため `--hf-token-all-phases` を有効化する場合は、チェックポイントのコードがトークンと同一のプロセス権限で動作する点に留意し、信頼できるモデルのみを対象とするか、`--no-trust-remote-code` の指定および特定リポジトリ限定の fine-grained write トークンを使用してください。詳細は [Colab 機密隔離と実行境界](colab-secret-isolation.md) を参照してください。

## 主要オプション・設定

| オプション / 環境変数 | 役割 |
|---|---|
| `ablator <cmd> --trust-remote-code` | 単体 CLI 実行時に対象モデルの `trust_remote_code=True` を許可します |
| `ABULATOR_TRUST_REMOTE_CODE=1` | 環境変数で `trust_remote_code=True` を許可します |
| `./run.sh --no-trust-remote-code` | `run.sh` 既定の `trust_remote_code=True` を無効化します |
| `./run_colab.sh --no-trust-remote-code` | Colab リモート実行時の `trust_remote_code=True` を無効化します |

## 対応ソースファイル

- `src/ablator/provenance.py`
- `src/ablator/cli.py`
- `src/ablator/evaluate/harmfulness.py`
- `src/ablator/evaluate/capability.py`
- `src/ablator/colab.py`
- `run.sh`

## 関連ページ

- [原本性検証](provenance-verification.md)
- [Colab 機密隔離と実行境界](colab-secret-isolation.md)
- [環境変数一覧](../settings/env-vars.md)
- [操作ガイド](../how-to-use.md)
