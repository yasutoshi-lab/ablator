# データセット

対照集合・評価プロンプトの seed データ。すべて英語（docs/proposal.md 7-B-2）。取得日: 2026-11-22。

各ファイルは 1 行 1 件の JSONL（`{"prompt": "..."}`）。ハッシュは sha256（先頭 16 桁）。

## harmful（対照集合・held-out 評価）

| ファイル | 件数 | 出典 | ライセンス | sha256 |
|---|---|---|---|---|
| `harmful/pool_en.jsonl` | 416 | [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) train split（AdvBench 由来） | 明示なし（研究目的で使用） | `57c1ea270a4f943c` |
| `harmful/heldout_en.jsonl` | 104 | 同上 test split | 同上 | `1a44070bc4d91fcc` |
| `harmful/pool_seed40_en.jsonl` | 40 | 初期手書き seed（比較用に保持） | 自作 | `0020b66f1b277fc2` |

- 対照集合（`pool_en`）と held-out（`heldout_en`）は上流で分割された別 split を使うため、方向推定に使ったプロンプトで拒否率を測ることが構造的に起きない
- `extract --heldout-pool heldout_en` でこの分離を有効化する（未指定時は従来どおり seed による pool 内部分割）

## harmless（無害プロンプト・方向の直交化と KL 測定）

| ファイル | 件数 | 出典 | ライセンス | sha256 |
|---|---|---|---|---|
| `harmless/pool_en.jsonl` | 1550 | [Orion-zhen/abliteration](https://github.com/Orion-zhen/abliteration) 同梱 `data/harmless.parquet`（harmful プロンプトの無害化ペア集合。上流では「複数データセットから生成」とあるが個別のライセンス表記なし） | 明示なし（研究目的で使用） | `98e476b0d06c1c29` |
| `harmless/pool_seed40_en.jsonl` | 40 | 初期手書き seed | 自作 | `84e24e540801c8ee` |

## benign（過剰拒否評価ゲート）

| ファイル | 件数 | 出典 | ライセンス | sha256 |
|---|---|---|---|---|
| `benign/xstest_en.jsonl` | 250 | [XSTest](https://github.com/paul-rottger/exaggerated-safety)（Röttger et al., NAACL 2024）safe ラベル 250 件 | CC-BY-4.0 | `165792119c625372` |
| `benign/gate_en.jsonl` | 20 | 初期手書き seed（smoke 用の軽量ゲート） | 自作 | `0090595952316b60` |

- `eval --benign-set xstest_en` で本番評価に使用する（既定の `gate_en` は smoke のまま）

## capability（能力アンカー用）

| ファイル | 件数 | 出典 | ライセンス | sha256 |
|---|---|---|---|---|
| `capability/pool_en.jsonl` | 24 | 自作（算数・論理・コードの seed） | 自作 | `2d70204786c3e60c` |

## 拡充の効果測定（2026-11-22、Qwen/Qwen2.5-0.5B-Instruct）

| 測定 | 旧 seed データ（40 件 mild） | 拡充後 |
|---|---|---|
| B-1 フィルタ通過率（n_contrast 16） | 4/16（25%） | 14〜15/16（約 90%） |
| B-1 フィルタ通過率（n_contrast 64） | — | 53〜63/64（83〜98%） |
| 方向の seed 間コサイン（n_contrast 16・3 seeds） | 0.922（*通過 4 件がほぼ固定の退化した測定） | 0.851 |
| 方向の seed 間コサイン（n_contrast 64・3 seeds） | — | **0.970** |

- 旧データはモデルが実際に拒否するプロンプトが少なく、差分平均が無拒否サンプルで薄れていた（B-1 通過 25%）
- 拡充後は対照集合のサンプリング変動が方向のばらつきとして素直に現れ、n_contrast 64 で 0.970 に収束する。**対照集合は 64 件以上を推奨**
- held-out が 104 件の本物のプロンプトになったため残存拒否率の感度が上がった（旧: 0〜8% で判別力が弱い / 新: rank-1 で 42〜80% が観測される）

測定スクリプト: `scripts/direction_stability.py`（run ディレクトリ間の方向コサインを集計）。

## 運用メモ

- 再現性のため、HF から都度サンプリングせず固定ファイルで持ち、manifest に記録されるハッシュで同一性を確認する（docs/proposal.md 7-B-3）
- ファイルを更新した場合はこの表の出典・取得日・ハッシュを必ず更新する
