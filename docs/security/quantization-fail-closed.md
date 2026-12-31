# 非対応量子化の拒否と自動逆量子化

非対応の量子化チェックポイントをロード前に fail-closed で拒否する境界と、限定的に許可される MXFP4 / NVFP4 チェックポイントの BF16 自動逆量子化・ロード後検証の仕様をまとめます。

## 概要・目的

量子化された重み値へそのまま方向射影を適用すると、別テンソルに保持されたスケール係数を無視した編集となり、拒否方向が重みに残留します。ablator は未量子化 BF16 重みのみを編集・評価対象とし、非対応量子化を遮断する方針です。一方で公式チェックポイントが 4-bit 形式のみで配布される一部モデルに対応するため、検証済みの MXFP4 と NVFP4 に限りロード時の BF16 自動逆量子化を許可します。

## 境界・検証仕様

### ロード前の fail-closed 拒否

`prepare_quantization_for_load` は重みのロード前に次の 3 段階を検査し、自動逆量子化対象外の量子化を `refuse_quantized` で即座に拒否します。

1. `config.json` の検査: トップレベルおよび `text_config` 等のネストした辞書内に `quantization_config` があるか確認します（`quantization_named_by`）。
2. `hf_quant_config.json` の検査: ローカルディレクトリまたは Hub スナップショット内の NVIDIA Model Optimizer 用メタデータを確認します（`load_hf_quant_config`）。
3. 重みヘッダとテンソル型の検査: `safetensors` ヘッダや `.bin` のメモリマップ読み込みから、`QUANTIZED_TENSOR_SUFFIXES`（`weight_scale_inv`, `weight_scale`, `weight_scale_2`, `weight_packed`, `weight_global_scale`, `input_scale`, `input_global_scale`, `qweight`, `qzeros`, `.scales`）および float8・整数型の射影重みを検出します（`quantized_files`）。

FP8, AWQ, GPTQ, bitsandbytes（BNB）、複数量子化方式の混在、非 `gpt_oss` の MXFP4、非 NVFP4 の `hf_quant_config.json` はすべて拒否対象です。また、保存済み編集成果物を読み込む `load_artifact_model` では自動逆量子化を実施せず、量子化メタデータや量子化テンソルを検出した時点で拒否します。

### 限定的な BF16 自動逆量子化

`detect_auto_dequant_plan` は以下の 2 形式（`AUTO_DEQUANT_FORMATS`）のみ自動逆量子化を許可し、`validate_auto_dequant_checkpoint_files` でファイル整合と非互換テンソルの不在を事前確認します。

| 形式 | 許可条件 | 逆量子化方式 |
|---|---|---|
| MXFP4 | `model_type` が `gpt_oss` かつ `hf_quant_config.json` 非競合、全 `*.mlp.experts.(gate_up_proj\|down_proj)_(blocks\|scales)` がペアで整合 | `transformers.Mxfp4Config(dequantize=True)` 経由でロード時に BF16 化 |
| NVFP4 | NVIDIA ModelOpt（`config.json` / `hf_quant_config.json`）または `compressed-tensors`（`nvfp4-pack-quantized`）。`group_size=16`、4-bit 対称浮動小数点、スパース・LoRA・AWQ 併用なし | `load_nvfp4_model_to_bf16` による純 PyTorch ストリーミング逆量子化（Blackwell 非必須。行チャンク処理で一時 FP32 メモリを抑制し、`mtp.*` も保存時に BF16 化） |

### ロード後の 4 不変条件検証と単一 GPU 常駐ガード

自動逆量子化でロードされたモデルは、`finalize_loaded_model_quantization` および `verify_dequantized_bf16_model` で次の 4 条件をすべて検証します。1 つでも違反があれば例外で停止します。

1. `model.hf_quantizer` と `model.quantization_method` がいずれも `None` であること。
2. `model.is_quantized` が `False` であること。
3. 全パラメータ（accelerate オフロード先の `weights_map` を含む）が BF16（またはモデルの明示的 FP32 保持計画に沿う浮動小数点型）であり、残留量子化テンソル・バッファおよびロード時の欠損・不一致キー（`missing_keys` / `unexpected_keys` の量子化キー / `mismatched_keys`）がないこと。
4. `model.config`（ネスト構造を含む）から `quantization_config` が完全に除去されていること。

単一 GPU 非オフロード実行において transformers の MXFP4 逆量子化が一部テンソルを CPU へ残した場合、`ensure_single_gpu_resident` が残留テンソルを検出し対象 GPU へ移送して再検証します。逆量子化の結果と検証記録は `provenance.auto_dequantized` へ保存されます。

### 外部エンジンへの生量子化チェックポイント拒否

`refuse_if_external_quantized_checkpoint` は、vLLM（`ablator serve`）や `lm-evaluation-harness` 等の外部エンジンへ生量子化チェックポイントを直接渡すことを禁止します。MXFP4 / NVFP4 であっても、外部エンジンは ablator のロード時 BF16 逆量子化を経由しないため、量子化済みベースと純 BF16 編集成果物を誤って比較する恐れがあるためです。外部エンジンで評価する場合は、保存済みの純 BF16 編集成果物（`--side edited`）または事前に BF16 化したベースモデルを使用します。

## 主要オプション・設定

- 自動逆量子化と fail-closed 拒否はロード経路に常時組み込まれており、追加の CLI フラグは不要です。
- ネットワークアクセス制御は `HF_HUB_OFFLINE` および `TRANSFORMERS_OFFLINE` に従います。
- 逆量子化後の移送テレメトリは `auto_dequant_device_transfer` へ分離記録され、`ablator reproduce --strict` の比較対象から除外されます。

## 対応ソースファイル

- `src/ablator/dequantize.py`
- `src/ablator/provenance.py`
- `src/ablator/serve.py`

## 関連ページ

- [原本性検証](provenance-verification.md)
- [[0] provenance: 原本性検証](../steps/00-provenance.md)
- [BF16 固定とオフロード自動フォールバック](../inference/bf16-offload-fallback.md)
- [vLLM ソースビルドと検証](../vendor/vllm.md)
