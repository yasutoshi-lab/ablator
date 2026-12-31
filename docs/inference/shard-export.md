# シャード単位のストリーミング書き出し

モデル全体をメモリへ展開せず、`.safetensors` シャードを 1 ファイルずつ読み書きして編集済みモデルを出力する `ablator export --streaming` の仕組みを説明します。

## 概要・目的

通常の `ablator export` はベースモデル全体を読み込んで重み射影を適用するため、大規模モデルではモデル容量に匹敵する RAM または VRAM が必要になります。`src/ablator/shard_export.py` の `export_by_shard` は、射影演算がテンソル単位で独立している性質を利用し、1 シャードずつ読み込み・編集・書き出しを実施することでピークメモリを大幅に抑えます。

## 仕組み

### シャード単位の編集と数値一致

- 演算関数には全体読み込みパスと同一の `edit.weights.edit_one_tensor` と `project_out_vector` を使用するため、同一テンソルに対して同一の数値を出力します。
- 複数ステージ編集（`--taxonomy-split`, `--disclaimer-split` 等）、バイアス射影、ルータ行書き戻し、エキスパート移植（融合パラメータのエキスパート別キー展開を含む）を順に再現します。
- Post-norm 補正や入力側ゲイン補正に必要な 1 次元ノルムゲインのみを事前に `safe_open` で読み出して保持し、全シャードの二重読み込みを避けます。
- 編集対象は `TEXT_DECODER_PATHS` 配下のテキストデコーダ層（および `layer_count` 未満）に限られ、ビジョンタワーや MTP 層（`mtp.*`, `model.visual.*`, `visual.*`）は編集せず元の精度を保持します。
- 編集対象のテンソルを含まないシャードは内容をメモリへ展開せずそのままコピーし、単一パスで SHA-256 を算出します（最大 4 並列）。Linux 環境で `reflink=True` の場合は `FICLONE`（CoW クローン）を試行し、非対応時は通常のストリーミングコピーへ切り替わります。
- 書き換えたシャードで浮動小数点精度が変化した場合、`model.safetensors.index.json` の `metadata.total_size` をヘッダ情報から再計算して整合させます。また、ベースのモデルカード（`README.md`, `model_card.md`）や未選択の別形式重みファイルは出力先へコピーしません。

### 事前検証と非対応条件（fail-closed）

出力ファイルへ書き込む前に、以下の条件をすべて検証します。いずれかに該当する場合はディスクへ一切書き込まずにストリーミングを拒否（`streamed: False` と理由を返却）またはエラー終了します。

- ベースがローカルのシャードディレクトリでない場合（Hub ID のみではシャードを直接読めないため、`--streaming` はローカルディレクトリまたは解決済みキャッシュを前提とします）。
- ピックル形式（`.bin`）のシャードを含む場合。
- 量子化チェックポイントの場合（MXFP4 / NVFP4 を含む。自動逆量子化が必要なチェックポイントは `--streaming` なしの全体書き出しまたは `ablator edit --save` を使用します）。
- 出力先ルートや経路内のシンボリックリンク、インデックス内のパストラバーサル（`../` や絶対パス）、許可外ディレクトリへの外部シンボリックリンクが検出された場合。
- 未対応の複数ストリーム残差（Qwen4 の Gated Residual HC レイアウトに一致しない場合）、未登録の Post-norm マーカー、Gemma-4 MoE の和のノルム（MLP 側）、未登録ファミリの入力側編集、または不正な Post-norm ゲインが検出された場合。

### GGUF 変換・再検証との接続

`ablator export` で出力した BF16 ディレクトリは同一コマンドの `--gguf` オプションまたはオンデマンド実行の `ablator convert-gguf` から `src/ablator/export.py` 経由で `llama.cpp`（`convert_hf_to_gguf.py` および `llama-quantize`）へ渡せます。各量子化レベル（既定 `Q8_0`, `Q4_K_M`）は永続 `llama-server`（フォールバック時は `llama-cli --single-turn --temp 0`）で軽量再検証を実施し、編集対象テンソルの低ビット落ち監査（3.5 bpw 未満を警告）や差の差（quantization interaction）指標も記録します。

## 主要オプション・設定

| オプション | 対象コマンド | 役割 |
|---|---|---|
| `--streaming` | `ablator export` | モデル全体を読み込まずシャード単位で編集・書き出しを実施します。 |
| `--format merged\|adapter` | `ablator export` | マージ済み重み（既定 `merged`）または PEFT LoRA アダプタ（`adapter`）を出力します。 |
| `--from-checkpoint <PHASE>` | `ablator export` | `edit_checkpoints/` の軽量チェックポイント（`3a`, `3b`, `3c`, `4`, `latest` 等）からオンデマンドで標準 `transformers` 重みを生成します（`artifacts/` は変更しません）。 |
| `--out <DIR>` | `ablator export`, `convert-gguf` | 出力先ディレクトリを指定します。 |
| `--gguf` | `ablator export`, `run.sh` | BF16 書き出し後に GGUF 変換と量子化レベル別再検証を実施します。 |
| `--quant-levels <LEVEL>` | `ablator export`, `convert-gguf` | 量子化レベルを反復指定します（既定 `Q8_0`, `Q4_K_M`）。 |
| `--imatrix <PATH>` | `ablator convert-gguf` | `llama-quantize` に渡す重要度行列ファイルを指定し、SHA-256 を記録します。 |
| `--quant-gpu-layers <n>` | `ablator export`, `convert-gguf` | 再検証時の `llama.cpp` GPU オフロード層数（`-ngl`）を指定します。 |

## 対応ソースファイル

- `src/ablator/shard_export.py`
- `src/ablator/export.py`
- `src/ablator/edit/weights.py`
- `src/ablator/cli.py`

## 関連ページ

- [[5] export ステップ](../steps/05-export.md)
- [軽量チェックポイント・再開・差分巻き戻し](checkpoint-and-resume.md)
- [成果物 SHA-256 検証と再現照合](../security/artifact-integrity.md)
- [非対応量子化の拒否と自動逆量子化](../security/quantization-fail-closed.md)
- [vendored llama.cpp とプラグイン](../vendor/llama-cpp.md)
