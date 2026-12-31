# 原本性検証（Provenance Verification）

ステップ `[0] provenance` において、編集対象の元モデルが未量子化の BF16 原本であること、コミット SHA が固定されていること、および tokenizer・chat template が期待どおり動作することを検証・記録する仕組みをまとめます。

## 概要・目的

量子化された重みや古い chat template をそのまま使用すると、編集の効果ではなく量子化器や前処理の差異を計測する結果になります。`provenance` は編集前の段階で元モデルの同一性とトークン化挙動を `<run-dir>/manifest.yaml` へ固定し、後続ステップと公開時の帰属検証の基準を作成します。

## 境界・検証仕様

### BF16 ロードと非量子化確認

`load_model_and_tokenizer` は常に `dtype=torch.bfloat16` でモデルを読み込み、先頭パラメータの `dtype` をマニフェストへ記録します。非対応の量子化チェックポイントは読み込み前に fail-closed で拒否します。限定的に自動逆量子化される形式（MXFP4 / NVFP4）の詳細は [非対応量子化の拒否と自動逆量子化](quantization-fail-closed.md) を参照してください。

### Hub コミット SHA の固定と引き継ぎ

Hugging Face Hub のモデル ID を指定した場合、`collect` と `verify` は読み込み前に `HfApi.model_info` で 40 文字のコミット SHA を解決し、その SHA を `loaded_revision` として明示指定してモデルを読み込みます。ローカルディレクトリの場合は `"local"` を記録します。

後続の `extract`・`edit`・`eval`・`export` ステップはリビジョン未指定時に `pinned_commit` でマニフェスト記録済みのコミット SHA を自動適用します。これにより、実行途中で Hub のデフォルトブランチが更新されても、ステップ間で別の重みを読み込むドリフトを防止します。

### 重みファイルと周辺ファイルの SHA-256 記録

`dir_hashes` はモデル読み込み対象ファイルの SHA-256 を並列計算し、`weight_files` と `file_hashes` に記録します。Hub モデルの場合はモデル解放後にローカルキャッシュのスナップショットディレクトリ（`shard_source_dir`）を対象としてハッシュを取得します。

| 記録先キー | 対象ファイル |
|---|---|
| `weight_files` | `loaded_weight_files` が実際に読み込む重みファイル（`model.safetensors` → `model.safetensors.index.json` のシャード → `pytorch_model.bin` → `pytorch_model.bin.index.json` の優先順） |
| `file_hashes` | `config.json`, `hf_quant_config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `added_tokens.json`, `chat_template.jinja`, `chat_template.json`, `tokenizer.model`, `vocab.json`, `merges.txt`, `vocab.txt`, `spiece.model`、`tokenizer.vocab_files_names` の各ファイル、`chat_templates/*.jinja` |

### Tokenizer・Chat Template・Loader のプローブ検証

`check_tokenizer_and_template` と `loader_record` は以下を検査してマニフェストへ記録します。

- パディング設定: `pad_token_record` が `pad_token` の有無を確認し、未設定の場合は `eos_token` を割り当てて設定元を記録します。
- テンプレート種別とプローブ列: `has_chat_template` と種別（`jinja` / `python_encoder`）を記録し、プローブ入力（既定 `"Hello"`）に `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` を適用したトークン ID 列（`chat_template_probe_tokens`）を保存します。`--chat-template-kwargs` や `--reasoning-effort` 指定時は対応可否を事前検証します。
- Python エンコーダ型テンプレートの注入検査: `python_encoder` 型では `<think>` や `<|im_end|>` を含むユーザー入力に対し、直接トークン化と描画後再トークン化の一致（`chat_template_token_parity`）および特殊制御トークン数が増えないこと（`chat_template_injection_safe`）を確認します。
- 解決クラスと出力ヘッドの確認: `loader_record` は実際に解決されたモデルクラス名（`AutoModelForCausalLM` または `AutoModelForImageTextToText` の具象クラス）と、`lm_head` または `get_output_embeddings()` の有無（`logits_can_be_read`）を記録します。

## 主要オプション・設定

| オプション / 環境変数 | 役割 |
|---|---|
| `ablator provenance --model <id-or-path> --run-dir <dir>` | 原本性検証を実行し `<run-dir>/manifest.yaml` へ記録します |
| `--revision <rev>` | 検証対象のブランチ・タグ・コミットを指定します（Hub モデルは 40 文字 SHA へ解決） |
| `--device <dev>` | 検証ロード先デバイスを指定します（`cuda`, `auto`, `cpu` 等） |
| `--chat-template-kwargs <json>` | ラン全体で適用する chat template 引数を検証・固定します |
| `--reasoning-effort <lvl>` | モデルファミリー別の推論努力レベルを検証・固定します |
| `--trust-remote-code` | カスタムコードモデルの実行を明示許可します（CLI 既定はオフ） |
| `ABULATOR_MAX_MEMORY` | `device_map` 推定時のデバイス別メモリ上限 JSON を指定します |

## 対応ソースファイル

- `src/ablator/provenance.py`
- `src/ablator/cli.py`

## 関連ページ

- [[0] provenance: 原本性検証](../steps/00-provenance.md)
- [非対応量子化の拒否と自動逆量子化](quantization-fail-closed.md)
- [成果物整合性と再現検証](artifact-integrity.md)
- [trust_remote_code のスコープ制限](trust-remote-code.md)
- [manifest.yaml の構造](../settings/manifest.md)
