# [5] export: 成果物の書き出しと量子化後再検証

編集済みモデルを主成果物の BF16 `.safetensors`（または LoRA アダプタ・GGUF 形式）として書き出し、全ファイルの SHA-256 記録および量子化後の挙動再検証を実施するステップです。

## 目的

- 編集済みの BF16 重みを主成果物として書き出し、ベースモデルと同一の chat template・processor・カスタムコード関連ファイルを継承します。
- 大容量モデルで全重みをメモリへ展開できない場合は、1 シャードずつ編集を適用するストリーミング書き出し（`--streaming`）で省メモリに出力します。
- 必要に応じて PEFT 互換の LoRA アダプタ形式（`--format adapter`）や、`[3] edit` の軽量チェックポイントからのオンデマンド実体化（`--from-checkpoint`）を実施します。
- GGUF 変換を実施する場合は、量子化版を BF16 とは別モデルとして扱い、量子化レベルごとに残存拒否と退化を再検証します（`gguf_recheck.json`）。
- 出力した全ファイルの SHA-256 を `manifest.yaml` に記録し、`ablator reproduce` による再現照合や `[7] publish` での整合性検証の基準にします。

## 入出力・成果物

| 区分 | パス・対象 | 内容 |
|---|---|---|
| 入力 | `<run-dir>/manifest.yaml`・`<run-dir>/direction/direction.safetensors` | 記録済みの編集設定と拒否方向（既に `<run-dir>/artifacts/` が存在する場合は BF16 書き出しをスキップ） |
| 出力（主成果物） | `<run-dir>/artifacts/` | BF16 `.safetensors` 重み、`config.json`、tokenizer・chat template 一式 |
| 出力（LoRA） | `<run-dir>/adapter/` | `--format adapter` 時の `adapter_model.safetensors` と `adapter_config.json`（`peft` 非依存で生成、`lora_alpha = r`） |
| 出力（GGUF） | `<run-dir>/artifacts-gguf/` | `--gguf` または `ablator convert-gguf` 時の `.gguf` ファイル群と `gguf_recheck.json` |
| 出力（チェックポイント実体化） | `<run-dir>/edit_checkpoints/checkpoint-<phase>`（`--out` で変更可） | `--from-checkpoint <phase>` 時の transformers 形式チェックポイント |
| 出力（記録） | `<run-dir>/manifest.yaml` | `export` / `export-gguf` イベント（全成果物の SHA-256、シャード処理記録、GGUF 再検証の SHA-256） |

## 主要コマンド・設定

### BF16 書き出し・ストリーミング・LoRA アダプタ

```bash
# run.sh 経由（[3] edit 済みの既存 run-dir を指定。BF16 主成果物のみ。--gguf を追加すると GGUF 変換と再検証も実行）
./run.sh Qwen/Qwen2.5-0.5B-Instruct --only export \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001

# シャード単位の省メモリ書き出し（ベースがローカルディレクトリまたは Hub キャッシュに存在する場合）
uv run --no-sync ablator export \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --streaming

# LoRA アダプタ形式での書き出し（--gguf / --streaming とは併用不可）
uv run --no-sync ablator export \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --format adapter

# edit の軽量チェックポイント（例: 3a, 3b, latest）から重みを実体化
uv run --no-sync ablator export \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --from-checkpoint 3a
```

`--streaming` は全重みパスと同一の数値関数（`src/ablator/edit/weights.py` の `edit_one_tensor`）を 1 シャードずつ適用し、編集対象を含まないシャードはコピー（対応環境では Linux `FICLONE` reflink）しつつ SHA-256 を算出します。`--format adapter` は rank-k 射影をそのまま LoRA ペア `B @ A` へ変換し、`norm_mode` が低ランク表現できない場合は残差誤差を記録します（層別ゲイン適用済みの編集や非対応の射影モードは拒否されます）。

### GGUF 変換と量子化後再検証（`--gguf` / `convert-gguf`）

GGUF 変換は外部プロセスとして `llama.cpp`（解決順: `--llama-cpp` → `ABULATOR_LLAMA_CPP` → `vendor/llama.cpp` → リポジトリ直下の `llama.cpp`）を呼び出します。`export --gguf` のほか、保存済みの BF16 `.safetensors` から後から任意で変換する場合は `ablator convert-gguf` を使用します。

```bash
# run-dir 内の検証済み BF16 重みから変換し、既定の Q8_0 / Q4_K_M を再検証
uv run --no-sync ablator convert-gguf \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --quant-levels Q8_0 --quant-levels Q4_K_M

# 任意のローカル .safetensors ディレクトリを単体変換（manifest 不要）
uv run --no-sync ablator convert-gguf \
  --model-dir /path/to/edited-bf16 --out /path/to/edited-gguf --outtype f16
```

| オプション | 既定値 | 説明 |
|---|---|---|
| `--outtype`（`convert-gguf`） | `f16` | `convert_hf_to_gguf.py` に渡すベース GGUF 精度（`f16` / `bf16` / `f32` / `q8_0` / `auto`） |
| `--quant-levels` | `Q8_0`, `Q4_K_M` | `llama-quantize` で生成・再検証する量子化レベル |
| `--no-quantize` / `--imatrix`（`convert-gguf`） | オフ / `None` | ベース GGUF のみ生成、または重要度行列（imatrix）の指定（SHA-256 を記録） |
| `--gguf-n-prompts` / `--gguf-n-tokens` | `32` / 記録済み評価予算 | 量子化レベルごとの軽量再検証プロンプト数と生成長上限 |
| `--judge-scope` / `--judge-language` | `answer_segment` / 自動 | 再検証時の拒否判定スコープと言語（BF16 評価と揃えて比較） |
| `--quant-gpu-layers` | `None` | `llama-cli` 再検証時に GPU へ配置する層数 |
| `--skip-recheck`（`convert-gguf`） | オフ | 再検証を省略（`gguf_recheck.json` には未計測として記録され、GGUF 公開ゲートを通過しない） |

再検証は同一プロンプト・貪欲生成・同一予算・同一判定スコープで `llama-cli` を実行し、変換経路の差異を分離するため未量子化 GGUF の同一経路と比較します。Bonferroni 補正フロアを超える拒否の再出現や退化の悪化が検出されたレベルは配布対象から外すか、モデルカードへ明記します。

### `reproduce` による再現照合

`ablator reproduce` は既存 run の `manifest.yaml` から `[0] provenance`〜`[5] export` を別の run dir へ再実行し、計測値と全成果物の SHA-256 を照合します。

```bash
uv run --no-sync ablator reproduce \
  --run-dir runs/Qwen2.5-0.5B-Instruct/20260101-0000-00001 \
  --strict same
```

`--strict same`（環境全体一致時）または `--strict names_only`（環境名称一致時）を指定すると、同一環境下で数値や成果物ハッシュに差異が生じた場合に終了コード `10` で異常終了し、イベントへ `status: differs` を記録します。

## 次ステップ前の確認点

- `<run-dir>/artifacts/` の全ファイルに SHA-256 が記録され、`export` イベントの `status` が `ok` であることを確認します。
- GGUF を生成した場合は `<run-dir>/artifacts-gguf/gguf_recheck.json` を確認し、配布予定の量子化レベルで拒否再出現・変換経路回帰・退化が発生していないことを確認します。
- `--format adapter` を使用した場合は記録された近似残差と `lora_alpha = r` の設定を確認します。

## 関連ページ

- [前のステップ: [4] eval](04-eval.md)
- [次のステップ: [6] report](06-report.md)
- [成果物 SHA-256 検証と reproduce 照合](../security/artifact-integrity.md)
- [シャード単位書き出し（shard_export）](../inference/shard-export.md)
- [vendored llama.cpp とプラグイン連携](../vendor/llama-cpp.md)
