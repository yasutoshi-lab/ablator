---
type: concept
created: 2026-07-21
updated: 2026-11-18
sources: [wiki/sources/towards-mechanistically-understanding-why-memorized-knowledge-fails-to-generaliz, wiki/sources/llm-transparency-tool-repo-analysis, wiki/sources/how-do-llms-change-predictions-under-negation, wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression, wiki/sources/safeevo-deciphering-the-safety-alignment-mechanism-and-evolution-in-language-models, wiki/sources/bridge-routing-heads-where-multilingual-multi-hop-reasoning-lives-in-llms, wiki/sources/the-identifiability-and-observability-of-deep-normalized-attention, wiki/sources/fully-interpretable-minimal-transformers-from-geometry-to-algorithm, wiki/sources/a-broader-look-into-mllm-s-retrieval-heads, wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it, wiki/sources/emergent-vision-shaped-thinking-in-text-only-reasoning-through-multimodal-training]
tags: [mechanistic-interpretability, interpretability, llm-internals, paper, contribution-graph]
confidence: medium
---

# 機構論的解釈可能性（Mechanistic Interpretability）

## 定義

機構論的解釈可能性（Mechanistic Interpretability, MI）は、ニューラルネットワークの内部計算を**回路（circuit）**レベルまで逆解析し、「モデルが何を・どのように計算しているか」を人間が理解できる機構として説明しようとする解釈可能性研究の一分野。入出力の相関を見る挙動レベルの解釈とは異なり、重み・活性・注意ヘッド・MLP 層といった内部コンポーネントの機能を特定し、それらがどう接続して振る舞いを生むかを明らかにすることを目指す。

## なぜ重要か

- **安全性・アラインメント**: 望ましくない振る舞い（欺瞞・バックドア・幻覚）が内部のどこで生じるかを特定できれば、事後修復や監査が可能になる
- **能力の起源解明**: なぜある能力が獲得され、別の状況では失敗するのかを内部機構から説明できる。例として [[wiki/sources/towards-mechanistically-understanding-why-memorized-knowledge-fails-to-generaliz]] は、ファインチューニングで注入された知識が記憶されても推論回路と接続されない **knowledge-circuit misalignment** を MI 的手法で示した
- **介入による因果検証**: 相関ではなく、内部状態を操作して出力の変化を観測することで因果的な主張ができる

## バリアント・主要手法

- **[[wiki/concepts/activation-patching]]（causal tracing）**: 特定の活性を別の実行からコピー（patch）し、出力への因果的寄与を測る
- **[[wiki/concepts/linear-probe]]**: 凍結した隠れ状態に線形予測器を当て、その情報が線形に符号化されているかを測る（因果ではなく存在を測る側）
- **Self-patching**: 上記の派生。同一モデル内の別文脈の活性を注入して、知識が「あるのに使われない」状況を診断する（前掲論文で導入。oracle self-patching が連鎖推論精度を 1.5〜6× 向上）
- **PatchScope**: 中間表現を自然言語へデコードして中身を読む手法
- **回路発見（circuit discovery）**: 特定タスクを担う最小のサブグラフ（注意ヘッド＋MLP の組）を同定する
- **辞書学習・SAE（Sparse Autoencoder）**: 重ね合わせ（superposition）された特徴を単義的な方向へ分解する

### 適用例（2026-10-11 追記）

- **否定処理**: [[wiki/sources/how-do-llms-change-predictions-under-negation]] は Gemma 3-12B-IT の否定質問で、元の回答を抑制しつつ回答カテゴリ内の好まれる候補を促進する機構（アテンションヘッド・MLP ニューロンの 3 機構）を示す。元回答の支持が強いときに破綻し、answer change rate は 28.9〜62.6% にとどまる。
- **ツール呼び出し判断**: [[wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression]] は Qwen3-8B の層 24・予測位置の 1 方向（ツール呼び出しベクトル）で call-or-no-call を切り替えられるとし、足場が作る事前分布を分析動詞が層 21〜23 で抑制する構造を 7 モデルで再現したと報告する。
- **安全回路・多言語回路**: [[wiki/sources/safeevo-deciphering-the-safety-alignment-mechanism-and-evolution-in-language-models]] は、事前学習のみのモデルにもパラメータ 1% 未満の拒否回路があり、除去すると HarmBench の ASR が 48.43→91.19% などに上がるとし、alignment tax は回路更新の波及という仮説として扱う。[[wiki/sources/bridge-routing-heads-where-multilingual-multi-hop-reasoning-lives-in-llms]] は、2-hop 推論で橋渡しエンティティを運ぶ Bridge Routing Heads が言語固有集合どうしでほぼ排他的（平均 Jaccard 0.017〜0.057）だと示す。
- **理論と最小モデル**: [[wiki/sources/the-identifiability-and-observability-of-deep-normalized-attention]] は、深い正規化アテンションの入出力関数から有効パラメータが符号の自由度を除いて一意に決まること（同定可能性）と、崩壊後の層が観測不能になることを示す。[[wiki/sources/fully-interpretable-minimal-transformers-from-geometry-to-algorithm]] は、埋め込み・ヘッド次元を 2 に制限して内部を次元削減なしで描画する教育用の最小モデルを示す（単一シード・人工タスク）。
- **retrieval head の跨モダリティ分析**: 18 チェックポイントで、音声版と映像版の上位 5% ヘッドが 69〜83% 共通、除去で音声検索 EM がほぼ 0 に崩れる。音声・映像共有ヘッド（全体の 2% 未満）の除去で MathVista が 22.3pp 低下（Qwen2.5-Omni-7B、p.3-6）。注意の順位付け損失で直接学習する応用では MMDocIR の Page Micro R@1 が 56.45 → 62.48（p.8）。（[[wiki/sources/a-broader-look-into-mllm-s-retrieval-heads]]）

## 批判・限界

- **スケール上限**: 手法の多くは小〜中規模モデル（例: 〜8B）で検証されており、大規模モデルへの一般化は未確立
- **仮説の確証バイアス**: 見つけた「回路」が本当に因果的な機構なのか、後付けの物語なのかの区別が難しい
- **回路発見の忠実性**: ツール呼び出し判断の解析では、ACDC が見つけたコアの十分性が同サイズのランダムコアと近く（差 0.0232 / 0.0446、Qwen3-8B / 14B）、EAP-IG は 100,000 辺でも忠実性 0.809 にとどまるとされる（[[wiki/sources/how-do-agentic-llms-decide-to-call-tools-a-tool-call-vector-shaped-by-suppression]]）。
- **労力とスケーラビリティ**: 手作業の回路解析はコストが高く、自動化（SAE 等）が進むが完全ではない


## 追記（2026-11-18）: 復号できることと因果的に使われることの区別

- [[wiki/sources/emergent-vision-shaped-thinking-in-text-only-reasoning-through-multimodal-training]] は、隠れ状態から線形プローブで読めること（復号可能性）と、その方向を介入で除くと挙動が壊れること（因果的使用）が一致しない事例を複数のアーキテクチャで示した。整理は [[wiki/concepts/decodability-vs-causal-use]] を参照。
- [[wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it]] は、SVM で当てた境界を方向探索の発見的手段にとどめ、因果的な証拠はアブレーション・十分性・注入の行動実験に求める設計を明示している（fit 用プロンプトが 10 件で次元が 3584 のため、任意の線形分類器が完全分離できる）。

## 関連

- [[wiki/sources/emergent-vision-shaped-thinking-in-text-only-reasoning-through-multimodal-training]] — 視覚–言語軸の因果介入と復号可能性の乖離（[[wiki/concepts/decodability-vs-causal-use]]）
- [[wiki/sources/refusal-register-is-causally-steerable-decomposing-the-refusal-direction-into-category-aligned-components-in-gemma-2-9b-it]] — SAE 特徴の ablation・十分性・方向注入による拒否カテゴリの因果的分解
- [[wiki/sources/towards-mechanistically-understanding-why-memorized-knowledge-fails-to-generaliz]] — self-patching・knowledge-circuit misalignment の一次資料
- [[wiki/concepts/grokking]] — 学習後期の突然の汎化を内部機構から説明する現象（MI の代表的対象）
- [[wiki/concepts/activation-patching]] — 介入による因果検証の主要手法（KV キャッシュ移植・self-patching を含む）
- [[wiki/concepts/linear-probe]] — 情報の存在を測る観測系の主要手法
- [[wiki/concepts/logit-lens]] — 訓練不要で中間表現を語彙空間へ射影する手法
- [[wiki/concepts/difference-of-means]] — 概念方向の抽出とステアリングへの応用
- [[wiki/threads/cot-monitorability]] — MI を AI 監督の道具として使えるかを問う thread
- [[wiki/concepts/contribution-graph]] — 層×トークンの寄与分解による情報フロー経路の可視化（距離ベース寄与・GQA 対応・閾値後の再正規化）
- [[wiki/sources/llm-transparency-tool-repo-analysis]] — 寄与グラフ実装の一次確認
- [[wiki/sources/a-broader-look-into-mllm-s-retrieval-heads]]
- [[wiki/concepts/platonic-representation-hypothesis]]
- [[wiki/sources/reading-fine-tuning-diffs-through-lenses-model-diffing-for-backdoor-detection]] — 重み・活性・出力のモデル差分をトークン読み出しで統一比較。適応攻撃への脆さと control 比較の必要性を示す
