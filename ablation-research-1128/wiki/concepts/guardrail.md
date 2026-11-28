---
type: concept
created: 2026-08-04
updated: 2026-11-01
sources: [wiki/sources/openai-agents-python-repo-analysis, wiki/sources/understanding-and-mitigating-role-spoofing-in-llms]
tags: [llm-agent, agent-framework, openai, safety, validation, guardrail, paper]
confidence: high
---

# ガードレール（guardrail）

## 定義

エージェントの入力・出力・ツール呼び出しを**検査して不適切なものを止める**仕組み。
検査関数が「tripwire（引き金）」を立てると例外が送出され実行が止まる。

[[wiki/entities/openai-agents-python]] の実装が参考になるのは、
**同じ「ガードレール」という名前の下に並行性ポリシーの異なる 2 系統が共存している**
という設計の実態が読み取れる点である（[[wiki/sources/openai-agents-python-repo-analysis]]）。

| 系統 | クラス | 実行タイミング | 並行性 |
|---|---|---|---|
| エージェント入力 | `InputGuardrail` | **初回ターンのみ**（`current_turn <= 1`） | グループ内は**常に並行** |
| エージェント出力 | `OutputGuardrail` | 最終出力確定後 | グループ内は**常に並行** |
| ツール入力 | `ToolInputGuardrail` | 承認前 or 承認後・実行直前 | **1 ツール呼び出しにつき for ループで逐次** |
| ツール出力 | `ToolOutputGuardrail` | ツール本体呼び出し完了直後 | **逐次** |

## 重要性

- **エージェントの安全性を「実行ループの構造」として実装する**: プロンプトで
  「危険なことをしないで」と書くのではなく、実行フローに検査点を置く。
  失敗が例外階層として型づけられているのが実装上の特徴である
  （`InputGuardrailTripwireTriggered` / `OutputGuardrailTripwireTriggered` /
  `ToolInputGuardrailTripwireTriggered` / `ToolOutputGuardrailTripwireTriggered`）。
- **🔑 レイテンシとの引き換えが設計に埋め込まれている**: `InputGuardrail` は
  `run_in_parallel: bool = True` フィールドを持ち、`@input_guardrail(run_in_parallel=False)` で
  無効化できる。意味は以下の通り。
  - **sequential** — モデル呼び出し**開始前**に完了を待つ
  - **parallel** — モデル呼び出しと**同時に** `asyncio.gather` で待ち合わせる

  parallel グループがモデル呼び出し中にトリップした場合、
  `should_cancel_parallel_model_task_on_input_guardrail_trip()` が真ならモデル呼び出しタスクも
  キャンセルする。**「検査のためにレイテンシを払うか、投機的に走らせて無駄を許容するか」が
  ガードレール単位で選べる**。
- **トリップ時に残りを止める実装が共通している**: `run_input_guardrails` は
  全ガードレールを `asyncio.create_task` して `asyncio.as_completed` で監視し、
  いずれかが `tripwire_triggered` になった時点で**残りを `cancel()` して
  `asyncio.gather(..., return_exceptions=True)` で回収**してから例外を送出する。
  出力側も同型。
- **ツール単位のガードレールは「止める」以外の選択肢を持つ**:
  `ToolGuardrailFunctionOutput.behavior` の 3 種で分岐する。

  | behavior | 挙動 |
  |---|---|
  | `AllowBehavior` | 通す |
  | `RejectContentBehavior` | **ツール結果をメッセージに差し替えてモデルへの入力として継続させる** |
  | `RaiseExceptionBehavior` | 例外を送出して実行を止める |

  🔑 `reject_content` は「止める」ではなく「モデルに気づかせて続行させる」対処であり、
  エージェント単位のガードレールにはない選択肢である。

## Critiques

- **⚠️ 名前が同じで挙動が違う 2 系統は事故を招く**: エージェント単位はグループ内並行、
  ツール単位は逐次。[[wiki/sources/openai-agents-python-repo-analysis]] はこれを
  「同じ『ガードレール』という概念名の下に異なる並行性ポリシーが共存している」と指摘している。
  ドキュメントを読まずに挙動を推測すると外す。
- **入力ガードレールは初回ターンのみ発火する**: docstring も
  「Only the first agent's input guardrails are run」と明記している。
  ハンドオフ後のエージェントの入力は検査されない。**マルチエージェント構成では
  検査の穴になりうる**。
- **`OutputGuardrail` には `run_in_parallel` がない**: 常に最終出力確定後にのみ実行される。
  出力側は投機的な並行実行ができないため、レイテンシがそのまま上乗せされる。
- **ガードレール自身が LLM 呼び出しなら二重のコスト**: 検査に別のモデルを使う構成では
  トークンコストとレイテンシが加算される。parallel 指定はレイテンシだけを緩和する。
- **検査の正しさは保証されない**: ガードレールは「書いた検査が正しい」ことを前提にする。
  誤検知でユーザーの正当な要求を止める・見逃しで危険を通す、いずれも設計者の責任として残る。

## Connections

- [[wiki/concepts/agent-handoff]] — 同じ SDK のもう 1 つのプリミティブ（ハンドオフ後は入力検査が走らない）
- [[wiki/concepts/agent-session-persistence]] — 3 プリミティブの残り 1 つ
- [[wiki/concepts/agent-tool-use]] — ツール単位ガードレールの対象
- [[wiki/concepts/llm-agent]] — 上位概念
- [[wiki/concepts/agent-design-patterns]] — 検査点をどこに置くかという設計
- [[wiki/entities/openai-agents-python]] — 実装フレームワーク
- [[wiki/sources/openai-agents-python-repo-analysis]] — 並行性ポリシーの非対称性・3 behavior の一次確認
- [[wiki/concepts/typed-decision-model]] — 入出力スクリーニングを安価な型付き判断モデル（Jev 等）で行う構成。インジェクション耐性の弱さは要注意
- [[wiki/concepts/prompt-injection]] — role spoofing の成功率とロールプローブ
- [[wiki/concepts/shallow-safety-alignment]] — 先頭の判断スパンによる防御
- [[wiki/sources/when-an-ai-agent-makes-a-mistake-in-a-database-what-decides-the-damage]] — パターン型 denylist の限界。全アームを破るミスのクラスが残り、最小権限（G1）と同等または下回る類も出る（2026-11-28 追記）
- [[wiki/sources/guarding-with-judgment-learning-to-intervene-for-multimodal-safety]] — 2026-11-28 追記。二値ガードに対し allow / warn / review / refuse の 4 アクション＋診断＋根拠付けで判定する VLM ガード JudiAct（Qwen3-VL-4B + LoRA）。request と answer を別タスク化し、ガードの Pre / Post 配置で MSSBench Embodied の Unsafe / Safe 精度が入れ替わる
