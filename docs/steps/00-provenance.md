# [0] provenance: 原本性・BF16・テンプレートの検証

ベースモデルの取得元・リビジョン・ファイルハッシュと、BF16 原本性および tokenizer・chat template の整合性を検証する最初のステップです。ここを通過せずに後続の編集や評価へ進むと、編集効果ではなく量子化やテンプレート差異を計測してしまうため、最初に必須の検証を実施します。

## 目的

- ベースモデルの取得元と正確なコミットハッシュ（ローカルディレクトリの場合は `local`）を確定し、後続ステップが同一リビジョンを参照できるようにします。
- 重み・設定・tokenizer 関連ファイルの SHA-256 を算出し、原本のバイト列を記録します。
- モデルが BF16 で読み込めることを検証し、非対応の量子化チェックポイント（FP8・AWQ・GPTQ・BNB など）を fail-closed で拒否します。
- 限定的かつ検証可能な形式（MXFP4 の `gpt_oss` および NVFP4 の NVIDIA ModelOpt / `compressed-tensors`）に限り、読み込み時に純粋な BF16 へ自動逆量子化し、量子化残余テンソルや `quantization_config` が残っていないことを事後検証します。
- tokenizer と chat template の動作を検証し、プローブプロンプト（既定 `"Hello"`）のトークン列とパディング設定を記録します。Python エンコーダ型 chat template では、トークン一致（`chat_template_token_parity`）および制御トークン注入耐性（`chat_template_injection_safe`）もあわせて確認します。
- リニアアテンション構成のモデルで高速カーネルが未導入の場合、警告を記録して出力します。

## 入出力・成果物

| 区分 | パス・対象 | 内容 |
|---|---|---|
| 入力 | `--model <id\|path>`（任意で `--revision`） | Hugging Face Hub のモデル ID またはローカルモデルディレクトリ |
| 出力 | `<run-dir>/manifest.yaml` | `provenance` ブロック（取得元、確定リビジョン、重み・設定ファイルの SHA-256、dtype、ローダークラス、chat template プローブ結果、自動逆量子化記録、メモリ上限記録）と `provenance` イベント |
| 出力 | `<run-dir>/logs/provenance.jsonl` | 構造化イベントログ（`run.sh` やログ有効時） |

既定の `<run-dir>` は `runs/<model>/<YYYYMMDD-HHMM>-<5桁乱数>/` です。後続ステップはここで確定した `revision` にピン留めしてモデルを読み込みます。

## 主要コマンド・設定

`run.sh` で本ステップのみ実行する場合と、`ablator` CLI を直接呼び出す場合の例は次のとおりです。

```bash
# run.sh 経由（環境確認とセットアップ後に [0] のみ実行）
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only provenance

# CLI 直接実行
uv run --no-sync ablator provenance \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001
```

主なオプションは次のとおりです。

| オプション | 既定値 | 説明 |
|---|---|---|
| `--model` | 必須 | ベースモデルの Hub ID またはローカルパス |
| `--revision` | `None` | ベースモデルの明示リビジョン（省略時は Hub の既定ブランチをコミット SHA へ解決） |
| `--device` | `cuda` | 読み込み先デバイス（VRAM 不足時は `auto` を指定して CPU オフロード） |
| `--run-dir` | 必須（CLI） | 記録先ディレクトリ（`run.sh` では自動生成） |
| `--trust-remote-code` | CLI: オフ / `run.sh`: オン | カスタムコードモデルの読み込み許可（`ABULATOR_TRUST_REMOTE_CODE` でも制御可） |
| `--chat-template-kwargs` | `None` | `apply_chat_template` へ渡す JSON オブジェクト（例: `'{"enable_thinking": false}'`） |
| `--reasoning-effort` | `None` | 単一モード時の推論努力度（Qwen4・gpt-oss・Muse-Glimmer 等の対応ファミリー向け） |

### BF16 固定とメモリ不足時のオフロード

読み込み・編集・評価はすべて BF16 で実施し、VRAM 不足時も量子化せず CPU オフロードで対応します。

```bash
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only provenance \
  --device auto --max-memory '{"0": "20GiB", "cpu": "64GiB"}'
```

`--max-memory` やオフロード関連環境変数（`ABULATOR_MAX_MEMORY`・`ABULATOR_EXPERT_OFFLOAD`・`ABULATOR_PIN_OFFLOADED`）を指定しない場合、`run.sh` はまず GPU 単体での読み込みを試みます。CUDA OOM（終了コード `75`）が発生すると、`ABULATOR_EXPERT_OFFLOAD=pinned`・`ABULATOR_PIN_OFFLOADED=1` と GPU 容量の 6 割（環境変数 `ABULATOR_OFFLOAD_FALLBACK_GPU_FRACTION` で調整可）を上限とした `ABULATOR_MAX_MEMORY` を設定して自動的に再実行されます。自動再実行を無効化したい場合は `--no-offload-fallback` を指定してください。

## 次ステップ前の確認点

- `provenance` イベントの `status` がエラーになっていないこと、および `chat_template_error` が記録されていないことを確認します。
- `dtype` が `torch.bfloat16` であること、また自動逆量子化（`auto_dequantized`）が発生した場合は想定どおりの形式（`mxfp4` または `nvfp4`）かつ検証通過であることを確認します。
- カスタムコードモデルや最新アーキテクチャ（Qwen4-MoE 等）でローダークラスや tokenizer の読み込みエラーが出ていないか確認します。
- リニアアテンション構成モデルで高速カーネル未導入の警告が出た場合、性能低下を避けるため `--with-linear-attention` の導入を検討します。

## 関連ページ

- [次のステップ: [1][2] extract](01-02-extract.md)
- [原本性検証の仕様](../security/provenance-verification.md)
- [非対応量子化の拒否と自動逆量子化](../security/quantization-fail-closed.md)
- [trust_remote_code のスコープ制御](../security/trust-remote-code.md)
- [BF16 オフロードと OOM 自動フォールバック](../inference/bf16-offload-fallback.md)
- [対応モデル・アーキテクチャ一覧](../inference/model-support.md)
- [manifest.yaml の構造](../settings/manifest.md)
