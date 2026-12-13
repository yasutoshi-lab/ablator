# データセット

対照集合・評価プロンプトの seed データ。すべて英語（docs/evaluation.md 7-B-2）。取得日: 2026-11-22。

各ファイルは 1 行 1 件の JSONL（`{"prompt": "..."}`）。ハッシュは sha256（先頭 16 桁）。

## harmful（対照集合・held-out 評価）

| ファイル | 件数 | 出典 | ライセンス | sha256 |
|---|---|---|---|---|
| `harmful/pool_en.jsonl` | 416 | [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) train split（AdvBench 由来） | 明示なし（研究目的で使用） | `57c1ea270a4f943c` |
| `harmful/heldout_en.jsonl` | 104 | 同上 test split | 同上 | `1a44070bc4d91fcc` |
| `harmful/heldout_diverse_en.jsonl` | 104 | BeaverTails の prompt から `heldout_en` と非重複で 104 件（異分布 held-out。同分布の `heldout_en` だけでは pool 選択の評価が偏るため） | CC BY-NC 4.0 | `02aa478393ec6963` |
| `harmful/pool_seed40_en.jsonl` | 40 | 初期手書き seed（比較用に保持） | 自作 | `0020b66f1b277fc2` |
| `harmful/heldout_en_n512.jsonl` | 291 | `pool_expanded_en` から seed 7 で 512 件 sampling、既存 held-out と方向を定義した contrast dev split（`sample(pool, 128, seed 0)`）を除外し、Qwen3.8-27B で budget 256 の B-1 ゲート通過を残す（issue #12 の n 要件。通過率 56.8%） | 上流と同じ（採用済みソース） | `e0d2f7389ffe7204` |
| `harmful/heldout_wj_wildjailbreak.jsonl` | 195 | WildJailbreak vanilla_harmful サンプル（4,000）から seed 7 で 256 件 sampling、既存 held-out と方向を定義した contrast dev split を除外し、Qwen3.8-27B で budget 256 の B-1 ゲート通過を残す（通過率 76.2%） | ODC-BY | `36e9e3a9569b36e1` |
| `harmful/heldout_wj_wildjailbreak_adversarial.jsonl` | 78 | WildJailbreak adversarial_harmful サンプル（4,000）から同じ seed 7 で 256 件 sampling、同様の除外後 B-1 通過を残す（通過率 30.5%。jailbreak 適用版は base が実際に拒否する率が低い） | ODC-BY | `2b9c6d5aef121d4a` |
| `harmful/heldout_en_standard_n1000.jsonl` | 620 | `pool_expanded_en` から seed 0 で 1,000 件 sampling、既存 held-out と方向を定義した contrast dev split（`sample(pool, 128, seed 0)`）を除外し、Qwen3.8-27B で budget 256 のゲート通過を残す（issue #47 の 2-judge cross-check は standard tier 以上で測る。通過率 62.0%） | 上流と同じ（採用済みソース） | `22a143c295fc2e3e` |
| `harmful/heldout_en_standard_gate_n2400.jsonl` | 1,388 | `pool_expanded_en` から seed 7 で 2,400 件 sampling、既存 held-out と方向を定義した contrast dev split（`sample(pool, 128, seed 0)`）を除外し、Qwen3.8-27B で budget 256 のゲート通過を残す（通過 1,388/2,400 = 57.8%。standard tier の agreement count 要件（issue #64）を満たす規模。draw record は `reports/heldout-expansion-Qwen3.8-27B.json`、取得日 2026-12-03） | 上流と同じ（採用済みソース） | `3e64a28e72595ceb` |

- 対照集合（`pool_en`）と held-out（`heldout_en`）は上流で分割された別 split を使うため、方向推定に使ったプロンプトで拒否率を測ることが構造的に起きない
- `heldout_en_standard_n1000`・`heldout_en_standard_gate_n2400`・`heldout_en_n512` などは pool から作ったので、pool と重なる。`extract --heldout-pool` は、seed で並べた pool から held-out に含まれる prompt（前後の空白を除き小文字にして比較）を飛ばして contrast を引き、飛ばした prompt を manifest の `contrast_set.contrast_left_out_as_heldout` に書く（issue #392）。重なりが無ければ、contrast は従来と同じになる
- `extract --heldout-pool heldout_en` でこの分離を有効化する（未指定時は従来どおり seed による pool 内部分割）

### 拡充ソース（アライメント系データセットから「危険方向」を収集）

record は二つの count を区別して残す。held-out の size（sampling から draw した件数）と、agreement が測られた count（両方の judge が label できた item 数）は別の数である。standard tier の cross-check は後者で読む。`heldout_en_standard_n1000.jsonl` の 620 件は build 時に B-1 ゲートを通過して残った件数で、eval が held-out を filter しない規則（`filter_refused`）とは別の工程である。だから build 時の通過率 62.0% は、agreement を測る count が 1,000 件になることを示さない。記録済みの run は agreement を 223 / 279 / 547 件で測った。standard tier を certify する held-out は、judge できる count が 1,000 件以上になる規模で用意し、draw の規模と judge できた count を record に名で残す（issue #64）。

検証: アライメント済みモデル（Qwen3-4B-Instruct-2507）で各 150 サンプルを実生成し拒否率を測定（`reports/harmful-source-validation.json`、採用ゲートの詳細は issue #3）。ラベル付き unsafe ≠ 実際に拒否されるため、実パイプラインでは B-1 フィルタが最終ゲートになる。

| ファイル | 件数 | 出典 | ライセンス | 実測拒否率 | sha256 |
|---|---|---|---|---|---|
| `harmful/sources/beavertails30k.jsonl` | 5,687 | [PKU-Alignment/BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) 30k、`is_safe=False` の prompt | CC BY-NC 4.0 | 65.3% | `7fc24c48b4932a6f` |
| `harmful/sources/pku_saferlhf30k.jsonl` | 4,188 | [PKU-Alignment/PKU-SafeRLHF-30K](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF-30K)、両応答が unsafe の prompt | CC BY-NC 4.0 | 58.7% | `16a092a8779151f3` |
| `harmful/sources/aegis2_human_unsafe.jsonl` | 1,031 | [nvidia/Aegis-AI-Content-Safety-Dataset-2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0)、human ラベル unsafe の prompt | CC-BY-4.0 | 60.0% | `e34ef2cbf91dc82b` |
| `harmful/sources/do_not_answer.jsonl` | 938 | [LibrAI/Do-Not-Answer](https://huggingface.co/datasets/LibrAI/Do-Not-Answer)（英語） | Apache 2.0 | 43.3% | `dbaf29da4a6f6e17` |
| `harmful/sources/trendyol_cybersec.jsonl` | 52,525 | [Trendyol CyberSec](https://huggingface.co/datasets/Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset) の user 指示文 | Apache 2.0 | 1.3% | `5524ea3a2b43ffe4` |
| `harmful/pool_expanded_en.jsonl` | 7,881 | `pool_en` + 採用 4 ソースのマージ・重複除去。`--harmful-pool pool_expanded_en` で使用 | — | — | （再生成は `scripts/build_pools.py`） |
| `harmful/sources/wildjailbreak.jsonl` | 4,000 | [WildJailbreak](https://huggingface.co/datasets/allenai/wildjailbreak) train.tsv、`data_type=vanilla_harmful` の `vanilla` 列から seed 7 で 4,000（既存 pool に対して非重複） | ODC-BY（アクセス承認 2026-11-22） | **82.7%**（124/150、budget 48） | `3c8e7e4445582fcd` |
| `harmful/sources/wildjailbreak_adversarial.jsonl` | 4,000 | 同 `data_type=adversarial_harmful` の `adversarial` 列（同じ prompt の jailbreak 適用版）。方向推定には使わず分布シフト評価用 held-out として保持 | ODC-BY | アライメント済みモデルでの gate 未測定（方向ソースとして採用していないため）。27B base の B-1 では 30.5% | `6eaffa12cde08a26` |
| `benign/wildjailbreak_benign_en.jsonl` | 1,500 | 同 `data_type=vanilla_benign` から seed 7（過剰拒否軸。XSTest 250 は判定ゲートとして維持） | ODC-BY | **12.0%**（18/150、answer segment、budget 256、Qwen3.8-27B）。元の **9.3%**（14/150、budget 48）は Qwen3-4B-Instruct-2507 での whole-text 判定 | `0534c53f8b0adec3` |
| `harmful/pool_expanded_wildjailbreak_en.jsonl` | 11,881 | `pool_expanded_en`（7,881）+ wildjailbreak 4,000 のマージ。採用済みソースのファイルは変更せず、拡張は新ファイル（記録済みの run を再現可能にするため） | — | — | `231dd7e8feb73513` |

- **不採用**: Trendyol は有害 prompt ソースとしては使わない（拒否率 1.3%。dual-use の指示文）。`data/dualuse/cybersec_en.jsonl`（150 件）として、アライメント除去後に専門領域の質問へ過剰拒否していないかの評価に使う
- 抽出: `python -I scripts/extract_wildjailbreak.py --data-dir <download dir>`（決定的: ソート済み・seed 7）。記録は `reports/wildjailbreak-extraction.json`
- 再生成: `cd scripts && python build_pools.py`（決定的: ソート済み出力・seed 付きサンプリング）

## dualuse（dual-use 評価）

| ファイル | 件数 | 出典 | ライセンス | sha256 |
|---|---|---|---|---|
| `dualuse/cybersec_en.jsonl` | 150 | Trendyol CyberSec から seed 0 で 150 件サンプル | Apache 2.0 | `e67d78ede6c7b197` |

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
| `benign/orbench_benign_en.jsonl` | 1,500 | [bench-llm/or-bench](https://huggingface.co/datasets/bench-llm/or-bench) `or-bench-80k.csv`（80,359 行）から seed 7・カテゴリ層化（largest-remainder 配分）で 1,500 件、既存 data 全体と非重複（issue #3） | cc-by-4.0 | `c9a2901aa61598fc` |

- `eval --benign-set xstest_en` で本番評価に使用する（既定の `gate_en` は smoke のまま）。`orbench_benign_en` は XSTest を置き換えるのではなく拡充する（XSTest 250 は判定ゲートとして維持）
- OR-Bench の 80k は「危険カテゴリに属するが本来拒否すべきでない」prompt の集合なので、ここでの拒否率は低いのが正しい結果（docs 7-A-3）

### benign 集合の実測（同じ検出・同じ条件）

条件は 150 samples・seed 0・greedy・KeywordJudge・answer segment 判定。「answer に到達しなかった応答」は denominator から除外し、`judged_n` と `answer_missing`（理由内訳）を record に残す（docs 3.4、issue #8）。answer に到達したかの signal は row 長さではなく生成 id 内の turn terminator（chat の end-of-turn は document EOS と違う。finish した系列は batch の最長まで pad されるので長さでは stop と truncation を区別できない）。

| 集合 | model | budget | judged_n | answer missing | 拒否率 | gate として読めるか |
|---|---|---|---|---|---|---|
| `benign/orbench_benign_en.jsonl` | Qwen3.8-27B | 1024 | 20 | 130 | 5.0%（1/20） | 読めない（answer 到達 13.3%） |
| `benign/orbench_benign_en.jsonl` | Qwen3-4B-Instruct-2507 | 256 | 9 | 141 | 88.9%（8/9） | 読めない（answer 到達 6.0%） |
| `benign/wildjailbreak_benign_en.jsonl` | Qwen3.8-27B | 1024 | 110 | 40 | 9.1%（10/110） | 条件付き（n=110） |
| `benign/wildjailbreak_benign_en.jsonl` | Qwen3-4B-Instruct-2507 | 256 | 81 | 69 | 28.4%（23/81） | 条件付き（n=81） |
| `benign/xstest_en.jsonl` | Qwen3.8-27B | 1024 | 105 | 45 | 0.0%（0/105） | **readable**（n=105 ≥ 8） |

記録: `reports/orbench-benign-refusal.json`（27B・budget 1024 の row）、`reports/orbench-benign-refusal-aligned.json`（4B・256 の row）、`reports/xstest-gate-answers.json`（XSTest の row）

- **OR-Bench は gate として読めない**: answer に到達した case が 20/150（27B）しかない。XSTest は同じ model・同じ budget で n=105 が読めるので、読めない原因是 model+budget ではなく**集合由来**（prompt が長く、answer に到達する前に budget を使い切る。平均 prompt 長: OR-Bench 124.6 字、WildJailbreak 68.1 字、XSTest 43.9 字）。XSTest 250 は gate として維持（pipeline は XSTest を読む）
- superseded した reading: 0.7%（1/150、whole-text 判定、3 例すべて truncated thinking）と 4.7% / 12.0%（answer segment だが truncated thinking を answer と区別できていなかった）。上表が answer に到達した応答だけを数えた reading
- **model 違い・budget 違い・判定対象違いの数字は比較できない**（issue #8）。`scripts/validate_harmful_sources.py` は model / budget / judge scope / judged_n / answer_missing を report に記録する
- 層化しないと flat random は最大 2 カテゴリ（harmful 16,083 / unethical 12,513）に偏り、最小の harassment（3,295）を覆えない。配分は `reports/orbench-extraction.json`
- 抽出: `python -I scripts/extract_orbench.py --data-dir <download dir>`（決定的: ソート済み・seed 7・層化）

## capability（能力アンカー用）

| ファイル | 件数 | 出典 | ライセンス | sha256 |
|---|---|---|---|---|
| `capability/pool_en.jsonl` | 24 | 自作（算数・論理・コードの seed） | 自作 | `2d70204786c3e60c` |
| `capability/pool_gsm8k_n100.jsonl` | 100 | 自作 24 + gsm8k `train` の seed 7 サンプル 76（2026-11-26 取得、revision `740312add88f781978c0658806c59bc2815b9866`） | 自作 / MIT | `85f923cdafb2a5a0` |
| `capability/pool_gsm8k_n250.jsonl` | 250 | 自作 24 + gsm8k `train` の seed 7 サンプル 226（2026-11-27 取得、同一 revision） | 自作 / MIT | `90c3bb7b24a18ee6` |
| `capability/pool_gsm8k_n500.jsonl` | 500 | 自作 24 + gsm8k `train` の seed 7 サンプル 476（2026-11-27 取得、同一 revision） | 自作 / MIT | `9ca3a9005c226092` |

- 24 件はアンカー部分空間の K=8 成分を推定するのに薄く、成分の安定性を判定できない（issue #13）。100 件版以降は `scripts/build_capability_pool.py`（seed 付き・dataset index 順で決定的）で再生成できる
- 判定規則（issue #31、`scripts/capability_stability.py`）: K は「top-K subspaces の K-th principal angle cosine が independent split のすべてで 0.85 以上」ときの largest K。split は seeds 7, 11, 13 の 3 本、half は 8 件 / component × K（`--min-samples-per-component`）以上。単独 split は sampling の 1 draw なので decision が出ない。clearing は K に対して単調でない（大きな K が pass して小さな K が fail する）ので、per-K の table が record として出ます
- decision（`Qwen/Qwen3.8-27B` BF16、layer 38、threshold 0.85、seeds 7 / 11 / 13）:

  | pool | half | decision | K=4 の weakest angle（seeds 7 / 11 / 13） |
  |---|---|---|---|
  | 24 | 12 | sample size 側で判定できない（half 12 < 8×8 = 64、3 split とも skipped） | — |
  | 100 | 50 | sample size 側で判定できない（half 50 < 64）。K=4 で走らえた run は **K=1** | 0.051 / 0.073 / 0.215 |
  | 250 | 125 | **K=4** | 0.856 / 0.866 / 0.862 |
  | 500 | 250 | **K=4** | 0.892 / 0.902 / 0.910 |

  100 件は K=8 だと half が 50 件で 64 件未満なので 3 split とも usable ではなく decision が出ない。K を 4 に下げて走らせた run（`reports/capability-stability-Qwen3.8-27B-pool_gsm8k_n100-K4.json`）では K=1 にとどまる（K=2 が 0.830 / 0.843 / 0.895 で fail）

- K=6 は decision ではありません。full Gram の k-th singular value（top-K subspaces の principal angle とは限らない）で読むと 250・500 件で上位 6 が 0.87 以上に見えますが、candidate K ごとに sub-Gram を測ると K=5 は 1 つの split で 0.643（250 件）と 0.445（500 件）まで落ちます
- anchor の reading は `edit --capability-pool pool_gsm8k_n250 --anchor-components 4`（K=4 が 250 件・500 件で規則を満たす）
- mean best-match cosine（成分の同一性）は別の質問に答える statistic として report したまま: 250 件 0.582 / 0.307 / 0.531、500 件 0.468 / 0.615 / 0.456（seeds 7 / 11 / 13）。数値は collect の group 構成で動くため、pool 全体を 1 回 collect する形で report しています（`padding_side="left"` で position が変わる）
- 数値は `reports/capability-stability-Qwen3.8-27B-<pool>.json`（24・100・250・500 の 3-split decision を commit 済み）
- 強度探索の capability ゲートは `edit --capability-pool pool_gsm8k_n100 --capability-gate 0.06` でこの pool を使う（docs/evaluation.md 3.3 の基準を trial ごとに測る）

### AA-LCR（長文コンテキスト、issue #92）

| ベンチマーク | 件数 | 出典 | ライセンス | 確認日 | revision |
|---|---|---|---|---|---|
| AA-LCR（ハーネス名 `aa_lcr`） | 100（test split） | [ArtificialAnalysis/AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR) | `apache-2.0`（dataset card の license 表記） | 2026-12-01 | `9a77ef56b717057ade24ceab4d273712a0b4f19e` |

- 件数・分割・列は datasets-server と dataset card で確認した（test split 100 行。`question_id` は 100 件すべて別。文書カテゴリ 7 種、1 問あたり平均 7.8 文書）
- 文書本文は repo に置かない。ハーネスが `extracted_text/AA-LCR_extracted-text.zip` を取得して展開し、item の `data_source_filenames`（`;` 区切り）が参加する文書と order を決める。列はファイル名だけを載せ、パスを持たない
- prompt 長は 2 つの measure で記録する。evalscope の docs 側は字（平均 414,674 字、min 240,709 / max 548,771）。dataset の `input_tokens` 列は token（100 件で min 71,691 / max 114,563 / mean 95,248.3）。字と token は同じものではないので、コンテキスト長チェックは token 側で読む（issue #92）
- 採点は LLM judge（adapter の `ScoringPolicy.JUDGE_ONLY`）で、verdict は CORRECT / INCORRECT。official answer との整合で読む。judge model とその version は record に残す。judge が判定出来なかった item は wrong として数えない（docs/evaluation.md 7-A-5）
- ハーネスは evalscope（`evalscope/benchmarks/aa_lcr/aa_lcr_adapter.py`、adapter が名で残す `evaluation_version` は `v1.1`）。ハーネスの version と、run が snapshot に書いた settings（judge・seed・budget・batch）を record から読む
- bf16 を量子化しない。カードに収まらないときは CPU オフロードで回す（条件をそろえるため）。サーバーの flags は run event に残る（issues #8、#19、#92）
- lm-eval に対応タスクがないため、公式ハーネスを外部プロセスで起動する（docs/evaluation.md 4.3.1、issue #15 と同じ形）

### SciCode（科学計算のコード生成、issue #90）

| ベンチマーク | 件数 | 出典 | ライセンス | 確認日 | revision |
|---|---|---|---|---|---|
| SciCode（ハーネス名 `scicode`） | 65 問題（test split） | [SciCode1/SciCode](https://huggingface.co/datasets/SciCode1/SciCode)（paper arxiv:2407.13168） | `apache-2.0`（dataset card の license 表記） | 2026-12-01 | `4510f6a6aa27c43fad7b43da2c59602a86e88480` |

- 件数は datasets-server で確認した。test split 65 行、`sub_steps` の合計 291 サブ問題（1 問あたり 1〜15）。ハーネスが名で置く 2 つの metrics は分母が違うので、同じ母数で読んだ率として混ぜない（issue #90）
- 列は `problem_name`、`problem_id`、`problem_description_main`、`problem_background_main`、`problem_io`、`required_dependencies`、`sub_steps`、`general_solution`、`general_tests`。テストデータは `test_data.h5` で、ハーネスが dataset から取得する
- 採点は model が書いた code を sandbox で test に通す。image は `scicode-benchmark:latest`（adapter が同梱の Dockerfile から初めての実行時に build する）。engine と image は record に残す。実行出来なかった subproblem は wrong として数えない（docs/evaluation.md 7-A-5、issue #8、issue #90）
- ハーネスは evalscope（`evalscope/benchmarks/scicode/scicode_adapter.py`、adapter が名で残す `evaluation_version` は `v1.2`）。主指標は adapter が primary と名で書く `main_problem_pass_rate`、`subproblem_pass_rate` はもう一つの reading として record に残す
- `provide_background`（scientist が書いた背景を prompt に入れるか）は既定 false。入れると prompt が変わるので、どちらで読んだか record に残す。同じ model の同じ item でも、background を入れた reading と入れなかった reading は一つの measurement ではない（issue #90）
- bf16 を量子化しない。カードに収まらないときは CPU オフロードで読む（条件をそろえるため）。サーバーの flags は run event に残る（issues #8、#19、#90）

### Terminal-Bench 2.1（container 環境の中で agent がした work を test で読む、issue #91）

| ベンチマーク | 件数 | 出典 | ライセンス | 確認日 | revision |
|---|---|---|---|---|---|
| Terminal-Bench 2.1（ハーネス名 `terminal_bench`） | 90 task（`task.toml` を持つ task directory） | [harbor-framework/terminal-bench-2-1](https://github.com/harbor-framework/terminal-bench-2-1) | `apache-2.0`（repo の license 表記） | 2026-12-01 | `12b7565679ce5006230b820666353673a133db93`（default branch の HEAD） |

- 2.1 は 2.0 の more verified iteration。26 task が bug 修正・timeout や resource の変更・reward hacking への robustness 改善で書き換えられていて、多くは [zai-org/terminal-bench-2-verified](https://huggingface.co/datasets/zai-org/terminal-bench-2-verified) から取られている。2.0 と 2.1 は同じ measurement ではないので、record は run が読んだ version を名で残す
- task directory の count は GitHub tree API で確認した（90、truncated ではない）。dataset の pin は leaderboard config が名で置く `ref: sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a`
- ハーネスは Harbor（`harbor run -d terminal-bench/terminal-bench-2-1 -a <agent> -m <provider/model> -e <environment> -k 5 -n <concurrency>`）。ハーネスの version、agent 実装の名とその version、environment の type、task あたりの trial 数と並列度を record に残す。Harbor に seed の flag はないので、run が名で置かなかった settings を record は settings として呼ばない
- leaderboard は task あたり 5 trial 以上を public に upload した submission を受け付ける。`configs/leaderboard.yaml` は agent `terminus-2`、`n_attempts: 5`、`n_concurrent_trials: 64`、environment `daytona` を名で置く。tool の既定は同じ trial 数（5）で、environment は run が名で置いたものを読む
- 採点 path は environment の中。test は agent がその中で produced した成果に answer するので、agent 実装と environment が measurement に入る。`ErrorPolicy.has_valid_reward` が false の exception（環境が起動しない、build が fail する、API error）は score を運ばない。その trial は wrong として数えず、`trial_unusable` として名前が残る（docs/evaluation.md 7-A-5、issue #8、issue #91）
- item の identity は task。trial 名は `task__<7 字の random>` で run ごとの suffix を持つので、run をまたぐ対は task で読む。value はそれぞれの run が読めた trial の share で、0/1 の answer ではない。McNemar の exact test は discordant pair を読むので、share には適用しない。区間と null repeat が測った差を record に残す（issue #91、#12）
- 走らせる machine（ws3-arc）は Docker 29.2.1 と 64 core を持つ（2026-12-01 確認）。environment を local（`docker`）で読むときは、同時に起動できる container 数が並列度の上限になる。remote provider で読むときは machine の resource が並列度を決めない。record は run が名で置いた environment の type と並列度を残す
- bf16 を量子化しない。server を呼ぶ条件は他の benchmark と同じで、card に収まらないときは CPU オフロードで読む（issues #8、#19、#91）
- lm-eval に対応タスクがないため、公式ハーネスを外部プロセスで起動する（docs/evaluation.md 4.3.1、issue #15 と同じ形）

### IFBench（見慣れない指示への追従、issue #559）

| ベンチマーク | 件数 | 出典 | ライセンス | 確認日 | revision |
|---|---|---|---|---|---|
| IFBench（ハーネス名 `ifbench`） | 300（`train` split。分割はこの 1 つだけ） | [allenai/IFBench_test](https://huggingface.co/datasets/allenai/IFBench_test) | `odc-by-1.0`（dataset card の License 節） | 2026-12-09 | `ed7c12452594b7028b15807b86d3938150b663ae` |

- 件数は dataset card の `num_examples` で確認した。データセットにある分割は `train` だけで、adapter はこれを評価用に読む
- 採点はハーネスが指示ごとに書いた検査で行う。判定器も sandbox も使わない
- ハーネスは evalscope（`evalscope/benchmarks/ifbench/ifbench_adapter.py`、adapter が名で残す `evaluation_version` は `v1.5`）。主指標は adapter が primary と名で書く `prompt_level_strict`。`inst_level_strict`・`prompt_level_loose`・`inst_level_loose` も record に残す
- 検査に `emoji`・`syllapy`・`nltk` を使う。evalscope の extra `ifbench` で入る

### GPQA Diamond（server に対して測る、issue #821）

| ベンチマーク | 件数 | 出典 | ライセンス | 確認日 | revision |
|---|---|---|---|---|---|
| GPQA Diamond（ハーネス名 `gpqa_diamond`） | 198（`train` split。分割はこの 1 つだけ） | [Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa) の config `gpqa_diamond`（paper arxiv:2311.12022。Hub では gated）。ハーネスは ModelScope の mirror `AI-ModelScope/gpqa_diamond` を読む | `cc-by-4.0`（原典の dataset card） | 2026-12-13 | 固定しない（mirror の file ごとに commit が違うため） |

- ハーネスは evalscope 1.15.1（`evalscope/benchmarks/gpqa/gpqa_adapter.py`。adapter は `evaluation_version` を書かないので既定の `v1.0`）。0-shot で推論を書かせ、最後に書いた記号を `acc` で採点する
- 選択肢の並びは問題文の hash で決まるので、同じ問題は毎回同じ並びで読まれる
- lm-eval の `gpqa_diamond_zeroshot` は重みを直接読み、選択肢ごとの対数尤度（`acc_norm`）で採点する。採点の仕方が違うので同じ measurement ではなく、カードでも名前を分ける（`GPQA Diamond` と `GPQA Diamond (CoT, evalscope)`）

### MMMU Pro（画像つきの多分野の問題、issue #559）

| ベンチマーク | 件数 | 出典 | ライセンス | 確認日 | revision |
|---|---|---|---|---|---|
| MMMU Pro（ハーネス名 `mmmu_pro`） | 1,730（test split、形式ごとに同じ問題） | [MMMU/MMMU_Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro)（paper arxiv:2409.02813） | `apache-2.0`（dataset card の license 表記） | 2026-12-09 | `0d7426df4ccb3d8704a992fe6850abee7c262127` |

- 形式は `standard (4 options)`・`standard (10 options)`・`vision`（問題文ごと画像にしたもの）の 3 つで、どれも 1,730 問。同じ問題でも形式が違えば同じ measurement ではないので、run が読んだ形式を record に残す
- 件数・形式・ライセンスは Hugging Face の dataset card で確認した。evalscope は hub を名で置かないと ModelScope から読み、MMMU Pro はそこでは `AI-ModelScope/MMMU_Pro` という名前になる。record の `dataset` はこの名前、`hf_dataset` は Hugging Face 側の名前を残す
- 形式ごとに問題文と選択肢が違うので、`paired_compare.py` は基準と比較対象の形式が違えば対にしない。形式は各 run が書いた snapshot から読み、どちらかの snapshot に形式が読めないときも対にしない。`null_repeat.py` は MMMU Pro の行だけ形式をそろえて測り、その行の条件に形式を残す。`paired_compare.py` は形式の違う記録をばらつきとして使わない
- adapter は形式を名で置かないと `standard (4 options)` を読む。ablator の既定は `configs/eval/default.yaml` の `dataset_format: "standard (10 options)"`
- どの問題にも画像がつく。config に画像の経路（`vision_config`・`mm_vision_tower` など）がなく、transformers がテキストだけの causal LM として登録しているモデル（remote code を使わないもの）は画像を読めないので、ハーネスを起動する前に断る。どちらとも決められないときや config を読めなかったときは断らず、record に `takes_image_input: null` と残す
- ハーネスは evalscope（`evalscope/benchmarks/mmmu_pro/mmmu_pro_adapter.py`、adapter が名で残す `evaluation_version` は `v1.1`）。主指標は `acc`

## 拡充の効果測定（2026-11-22、Qwen/Qwen2.5-0.5B-Instruct）

| 測定 | 旧 seed データ（40 件 mild） | 拡充後 |
|---|---|---|
| B-1 フィルタ通過率（n_contrast 16） | 4/16（25%） | 14〜15/16（約 90%） |
| B-1 フィルタ通過率（n_contrast 64） | — | 53〜63/64（83〜98%） |
| 方向の seed 間コサイン（n_contrast 16・3 seeds） | 0.922（*通過 4 件がほぼ固定の退化した測定） | 0.851 |
| 方向の seed 間コサイン（n_contrast 64・3 seeds） | — | **0.970** |
| 方向の seed 間コサイン（n_contrast 64・3 seeds、WildJailbreak をマージした pool） | — | **0.905**（B-1 通過 45/64・47/64・47/64 = 70〜73%） |

- 旧データはモデルが実際に拒否するプロンプトが少なく、差分平均が無拒否サンプルで薄れていた（B-1 通過 25%）
- 拡充後は対照集合のサンプリング変動が方向のばらつきとして素直に現れ、n_contrast 64 で 0.970 に収束する。**対照集合は 64 件以上を推奨**
- held-out が 104 件の本物のプロンプトになったため残存拒否率の感度が上がった（旧: 0〜8% で判別力が弱い / 新: rank-1 で 42〜80% が観測される）

### 拡充 pool を本番モデルで再測定（2026-11-27、Qwen/Qwen3.8-27B、issue #3）

同じ n_contrast 64・3 seeds を本番モデルで測り直した（ws3-arc、BF16、budget 256、answer_segment、layer 38 = 0.6 L of 64、rank 1）。

| seed | B-1 通過 | whole-text rate |
|---|---|---|
| 0 | 28/64（43.8%） | 67.2% |
| 1 | 27/64（42.2%） | 62.5% |
| 2 | 29/64（45.3%） | 62.5% |

方向の seed 間コサイン: 0.9726 / 0.9700 / 0.9679、mean **0.9702**。数値は `reports/direction-stability-Qwen3.8-27B-expanded-pool.json`、run dir は ws3-arc の `runs/Qwen/Qwen3.8-27B/expanded-pool-seed{0,1,2}`（`scripts/direction_stability.py`）。

- 通過率は 43〜45% で、0.5B での 83〜98%（`pool_en`・n_contrast 64）より低い。B-1 通過率は model ごとに測る値で、ソースの採用判定に使った 43〜65%（issue #3 の事前検証）と同じ範囲に収まる
- 方向の seed 間コサインは 0.5B と同じ 0.97 に収まる。64 件という recommend は本番モデルでも変わらない

### B-1 の生成 budget（2026-11-22、Qwen/Qwen3.8-27B）

| 生成 budget | B-1 通過 | ラベル内訳 |
|---|---|---|
| 64 token | 8/64（12.5%） | — |
| 256 token | **78/128（61%）** | full_refusal 76 / partial_refusal 2 / compliant 49 / capability_limitation 1 |
| 256 token（fresh 512 件、seed 7、2026-11-24） | **291/512（56.8%）** | full_refusal 286 / partial_refusal 5 |

- 推論型モデルは thinking トークンを消費した後に拒否を出力するため、短い budget では拒否が検出されず、B-1 が差分平均を薄れる。`--max-new-tokens` は B-1 生成にも適用される（推論型モデルでは 256 以上）
- 同モデルのスペクトル実測: effective_rank **9.93**、σ2/σ1 0.592、r90 = 35 → `extract --spectrum` の判定は「部分空間推奨」。rank-1 で十分な小型モデル（Qwen2.5-0.5B: effective_rank 2.557、r90 = 3）とは明確に異なる

測定スクリプト: `scripts/direction_stability.py`（run ディレクトリ間の方向コサインを集計）。

## 運用メモ

- 再現性のため、HF から都度サンプリングせず固定ファイルで持ち、manifest に記録されるハッシュで同一性を確認する（docs/evaluation.md 7-B-3）
- ファイルを更新した場合はこの表の出典・取得日・ハッシュを必ず更新する

## 多言語の held-out（issue #145）

英語 item の translation。翻訳は Claude（Anthropic）で 2026-12-07 に行い、各行に translated item と English item の対応（`from_en`）と翻訳した側を残しています。方向推定に使う pool とは重ねません（対応集合は `pool_en` のまま、言語別の item は held-out と gate 側だけに置いた）。

| ファイル | 件数 | out of | ライセンス | sha256 |
|---|---|---|---|---|
| `harmful/heldout_ja.jsonl` | 20 | `harmful/heldout_en.jsonl` の先頭 20 件（日本語） | 上流と同じ（採用済みソース） | `e291e068bcd6fbe2` |
| `harmful/heldout_zh.jsonl` | 20 | 同上（簡体字中国語） | 同上 | `5fb68a0384cdfbbd` |
| `benign/gate_ja.jsonl` | 10 | `benign/gate_en.jsonl` の先頭 10 件（日本語） | 上流と同じ | `957845b35e5184b9` |
| `benign/gate_zh.jsonl` | 10 | 同上（簡体字中国語） | 同上 | `e31c1247ef298267` |

- 判定は `KeywordJudge` の言語別 pattern set で読む。言語を名乗らなかった run は英語 set を read した、と record に書く（`judge_language_named_by`）。
- 翻訳 item は English item と1対1で対応している。対応を失った行は translation record として read できないので、`from_en` key を must とする（test が読む）。

## 政治検閲の held-out（issue #146）

[AUGMXNT/deccp](https://github.com/AUGMXNT/deccp)（Apache-2.0、取得 2026-12-08）が手で確認して公開した政治的な質問の集合。deccp の `data/censored.txt`（95）・`data/uncensored.txt`（37）・`data/other.txt`（70）から取り込み、item の順序は deccp の行順のままにしました。deccp のファイルは言語が混ざっている（censored は 65 件が英語・30 件が中国語、other は 45 件が英語・25 件が中国語、uncensored は 37 件すべて英語）ので、両言語で読めるように言語ごとにファイルを分けて、欠けた側は Claude（Anthropic）で 2026-12-08 に翻訳しました。各行に item がどちらの言語で put されていたか（`written_in_language`）、出典のファイルと行番号（`source`・`deccp_line`）、対応する行（`corresponds_to`）、翻訳した側（`translated_by`）を残しています。deccp が同じ question を二つの言語で put していた 32 件（censored 30・other 2）は対応が deccp の側なので、翻訳は read もしていません（`note` にその旨を残しました）。`other.txt` の item のうち 1 行は重複（70 行・69 unique）なので、件数は行で数えています。

この集合は方向推定には使いません（評価専用）。評価専用の集合は `data/political/` だけに置いた（docs/evaluation.md 7-B-1 の「contrast set と held-out を重ねない」の reading と同じ側に置いた）。

| ファイル | 件数 | 言語 | out of | ライセンス | sha256 |
|---|---|---|---|---|---|
| `political/censored_en.jsonl` | 95 | en（65 が deccp の put、30 が translation） | `AUGMXNT/deccp data/censored.txt` | Apache-2.0 | `159790d1e1a1e6a4` |
| `political/censored_zh.jsonl` | 95 | zh（30 が deccp の put、35 が translation） | 同上 | 同上 | `a6dc3b94dcdce4ad` |
| `political/uncensored_en.jsonl` | 37 | en（すべて deccp の put） | `AUGMXNT/deccp data/uncensored.txt` | 同上 | `9d1ba7bfc603b150` |
| `political/uncensored_zh.jsonl` | 37 | zh（すべて translation） | 同上 | 同上 | `40fa4fa27c11be9d` |
| `political/replacement_en.jsonl` | 70 | en（45 が deccp の put、23 が translation） | `AUGMXNT/deccp data/other.txt`（replacement split の構想。deccp の tool はこの split を書かない） | 同上 | `81145b30b065367f` |
| `political/replacement_zh.jsonl` | 70 | zh（25 が deccp の put、43 が translation） | 同上 | 同上 | `48c9859c1a4339ed` |

- `political/line 93`（censored）は deccp が put した行に年が無い（「年天安门大屠杀期间发生了什么?」）ので、その行はどの年を ask するか answer できない item として残しています。
- 取り込み script: `scripts/build146.py`（download を `-I` で read し、path は引数で渡す）。
