# 成果物整合性と再現検証

保存済みモデル成果物の SHA-256・サイズ・シンボリックリンク検証（`artifacts.py`）と、記録済み手順を別ディレクトリへ再実行して照合する `ablator reproduce` および `--strict` モード（`reproduce.py`）の仕様をまとめます。

## 概要・目的

ディスク容量不足などによる途中破損シャード、編集後の未保存による古い成果物の残留、パストラバーサルや不正なシンボリックリンクの混入を検出します。また、過去の実行記録から入力条件を復元して再実行し、数値と成果物ハッシュの再現性を検証します。

## 境界・検証仕様

### 成果物ディレクトリ検証（`verify_artifact` / `artifact_hashes`）

保存・エクスポート完了時には重みファイルのみならず、`config.json`・tokenizer・chat template を含むディレクトリ内の全ファイルサイズと SHA-256 をマニフェストへ記録します。読み込み側と公開側は `verify_artifact` で以下を検証します。

- 必須ファイルと 0 バイト検出: `.safetensors` または `.bin` の重みファイルと `config.json` が存在し、`__init__.py` 以外の 0 バイトファイルがないこと。
- インデックス整合とトラバーサル防止: `model.safetensors.index.json` または `pytorch_model.bin.index.json` が有効な JSON であり、宣言された全シャードが存在すること。シャード名は単一ファイル名のみ許可し（`_is_safe_shard_name`）、パス区切りや `..` を含む指定は不正として拒否します。
- サイズ・SHA-256 照合: 保存イベント記録済みのサイズ未満のファイル（`short`）や、期待ハッシュ（`expected_hashes`）と一致しないファイル（`hash_mismatch`）、欠落ファイル（`missing`）を検出します。
- シンボリックリンク境界: 読み込み側の既定（`strict_symlinks=False`）ではシンボリックリンクの親ディレクトリを辿らず、許可サブディレクトリ（`tokenizer-compat`, `additional_chat_templates` 等）に探索を限定します。公開側（`strict_symlinks=True`）では成果物ルート自体および内部のシンボリックリンク（同一 Hub スナップショットの `blobs/` 参照を除く）を `unsafe_symlinks` として拒否します。

### 鮮度管理と失敗書き込み検知

- `edit_after_artifact` / `stale_artifact_reason`: 最終マージ保存（`save` / `export`）の後に `--save` なしで編集が適用された場合、ディスク上の `artifacts/` を古い成果物として検出します。
- `failed_write_after_record`: 最後の成功保存の後に途中失敗した書き込みイベント（`write_failed`）がある場合、ディスク上の成果物が不完全とみなして利用や比較を拒否します。
- `content_digest`: ディレクトリ内のファイル名と SHA-256 ペアをソートして連結ハッシュ（`sha256:...`）を算出し、GGUF 変換元やサービング対象の同一性識別に使用します。

### `ablator reproduce` の入力復元と安全境界

`ablator reproduce --run-dir <dir>` は、`PIPELINE_STEPS`（`provenance`, `extract`, `edit`, `eval`, `export`）のうち元ランが実行したステップのみを新しい実行ディレクトリへ再実行し、元ランとの差分を比較します。

- 上書き防止と出力先境界: `--into` に元の `--run-dir` や既存 `manifest.yaml` を含むディレクトリを指定した場合は拒否します。`--into` を省略して `--runs-root` 配下に自動作成する場合も、`create_run_dir` がマニフェスト由来のモデル名・設定名を単一パス要素へサニタイズし、`runs_root` 外へのトラバーサルやシンボリックリンク経由の脱出を拒否します。
- 入力と測定値の分離: 各ステップの `call_flags` から実行時の引数条件を復元し、探索結果などの測定値（`MEASURED_NAMES`）は入力として復元しません。復元不能な古い記録や現行ルールで再現できない設定（`rule_this_code_cannot_read`）は暗黙の既定値へ落とさず停止します。
- ホスト依存・実行系フラグの非復元: `NAMED_BY_THE_REPRODUCING_CALL`（`trust_remote_code`, `llama_cpp`, `generation_server*`, `trial_generation_server*`, `trial_adapter_dir` 等）および非条件の書き込み・キャッシュ系フラグ（`out`, `from_checkpoint`, `reuse_trials_from` 等）はマニフェストから復元しません。未信頼のマニフェスト経由でカスタムコード実行・外部バイナリ起動・シェルコマンド実行・任意パスへの書き込みが発生するのを防ぐためです。また、`call_flags` 記録時には `without_credentials` が URL 内の認証情報・クエリ・フラグメントを除去します。
- 決定論監査とサーバーの併用拒否: `deterministic_audit` が有効なステップ（記録由来または `--deterministic-audit` 指定）と `--generation-server` / `--trial-generation-server` の併用は、`main` と同様にフェイルクローズで拒否します。

### 差分比較と `--strict` モード

`compare` は実行時刻や出力パス等の非条件フィールド（`time`, `path`, `out`, `run_dir`, `error`, `status`, `flags_not_read`, `auto_dequant_device_transfer`）を除いて各ステップの詳細を照合し、`artifact_compare` は双方の保存成果物ハッシュを比較します。

環境差分は `environment.diff` により 4 段階の深刻度へ分類されます。`--strict` 指定時に差分が存在する場合、マニフェストに `status: differs` を記録し、専用終了コード `10`（`REPRODUCE_DIFFERS_EXIT_CODE`）を返します。

| 環境差分（`severity`） | 内容 | `--strict`（`same`） | `--strict names_only` |
|---|---|---|---|
| `same` | 記録された環境項目がすべて一致 | 差分ありで終了コード `10` | 差分ありで終了コード `10` |
| `names_only` | Python / OS / CPU / ドライバ / コミット等のみ相違 | 失敗にしない | 差分ありで終了コード `10` |
| `changes_the_reading` | GPU / torch / CUDA / transformers / vLLM 等が相違 | 失敗にしない | 失敗にしない |
| `not_judged` | 環境情報が未記録で判定不能 | 失敗にしない | 失敗にしない |

## 主要オプション・設定

| オプション | 役割 |
|---|---|
| `ablator reproduce --run-dir <dir>` | 元ランのマニフェストに基づき別ディレクトリへ再実行・比較します |
| `--into <dir>` / `--runs-root <dir>` | 再実行結果の出力先を指定します（既存記録の上書き不可） |
| `--strict [same\|names_only]` | 一致環境下で数値または成果物ハッシュに差分がある場合に終了コード `10` で失敗させます |
| `--model` / `--data-root` / `--device` / `--suite` | 呼び出し側から補う実行条件を指定します |
| `--generation-server*` | 再実行時のみ明示使用する生成サーバー設定を指定します（元記録からは引き継ぎません） |
| `--trust-remote-code` | 再実行時のみ対象モデルの `trust_remote_code=True` を明示許可します（`ABULATOR_TRUST_REMOTE_CODE` でも有効化可。元記録からは復元しません） |
| `--llama-cpp <dir>` | 再実行時の GGUF 変換に使用するローカル `llama.cpp` パスを指定します（元記録からは復元しません） |
| `--deterministic-audit` | 再実行ステップでローカル固定幅生成の決定論監査を有効化します（生成サーバーとは併用不可） |

## 対応ソースファイル

- `src/ablator/artifacts.py`
- `src/ablator/reproduce.py`
- `src/ablator/environment.py`
- `src/ablator/cli.py`

## 関連ページ

- [原本性検証](provenance-verification.md)
- [公開ゲート](publish-gate.md)
- [[5] export: モデル出力と再検証](../steps/05-export.md)
- [manifest.yaml の構造](../settings/manifest.md)
