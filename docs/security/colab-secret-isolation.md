# Colab 機密隔離と実行境界

`ablator colab`（`run_colab.sh`）で Google Colab GPU VM をリモート実行する際の、`HF_TOKEN` フェーズ隔離、ファイル権限管理、GPU・CU 予算境界、および git 同期範囲の仕様をまとめます。

## 概要・目的

Colab VM 上でモデルコード（`trust_remote_code` を含む）を実行しつつ、Hugging Face 書き込みトークンの露出最小化、意図しない別 GPU へのフォールバックや CU 超過課金の防止、ローカル機密ファイルの誤転送防止を強制します。

## 境界・検証仕様

### `HF_TOKEN` の 2 フェーズ隔離と Phase A プロセス確認

`HF_TOKEN` はコマンドライン引数・ログ・マニフェストに一切記載しません。既定のアタッチ実行（非 `--detach`、非 `--hf-token-all-phases`、`[7] publish` を含む場合）ではリモート実行を 2 段階へ分離します。

1. Phase A（`[0]..[6]` および任意の `capability`）: VM 上に `HF_TOKEN` を一切配置せずに実行します。起動時に 128-bit ランダムノンス（`ABLATOR_DRIVER_NONCE`）を付与し、PID・開始時刻（`starttime`）・ノンスを `/content/.ablator_job_identity.json` へ記録します。
2. Phase A 終了後の fail-closed 刈り取り: Phase B へ進む前に、`_build_remote_phase_a_reap_script` が `/proc` を走査して Phase A の PID/starttime ツリーまたは同一 `ABLATOR_DRIVER_NONCE` を持つ残存プロセスを終了・確認します（無関係な Colab サービスや再利用 PID は対象外）。完了マーカー（`__ABLATOR_REAP_CLEAN__`）を確認できない場合、`HF_TOKEN` の転送自体を拒否します。
3. Phase B（隔離 `[7] publish`）: Phase A の完全終了確認後にのみ、`HF_TOKEN` と `HUGGING_FACE_HUB_TOKEN` を SSH 標準入力経由で VM へ転送し、publish 専用サブシェルのみで読み込みます。

### 0600 書き込みと即時削除

`_build_remote_env_upload_cmd` は `umask 077`・`flock`（`/content/.ablator_colab_env.lock`）・アップロード用ノンスのキャンセルガード下で `/content/.ablator_colab_env` を権限 `0600` で作成します。リモートドライバの `load_and_scrub_env` はファイルを `source` した直後に `rm -f` で即時削除し、終了時の `EXIT` トラップおよび異常終了時の `_build_remote_env_scrub_cmd` でも再削除します。

### `--detach` と `--hf-token-all-phases` の制約

`--detach` は Colab の Jupyter カーネル内で実行を継続させ、ローカル切断後も処理を完走させるモードです。

- トークン隔離との排他: `--detach` で `[7] publish` を実行する場合、Phase A 完了後にローカルからトークンを送れないため、既定では起動を拒否します。実行するには `--hf-token-all-phases` を明示指定する（リポジトリ限定の fine-grained write トークンを推奨）か、`--no-publish --no-self-unassign` で後から手動回収します。
- ゲート付き元モデル: ダウンロード時点で認証が必要なゲート付きモデルを扱う場合も、`--hf-token-all-phases` の明示指定が必要です。
- 自動終了と重み消失防止: `--detach` 時は既定で完了・失敗後に `google.colab.runtime.unassign()` を呼び出して課金を停止します。`[7] publish` なしで自動終了を有効にすると編集重みが消失するため、`--discard-artifacts` または `--no-self-unassign` / `--keep-session` の指定を必須としています。
- Drive バックアップ境界: `--drive-backup-dir` は `..` を含まない `/content/drive/<subdir>` 配下の絶対パスのみ許可し、軽量成果物（レポート・ログ等）のみ退避します。

### GPU フォールバック禁止と CU 予算境界

| プロファイル | Colab 指定 | 最小 VRAM | 最小 RAM | 扱い |
|---|---|---|---|---|
| `a100-highmem` | `A100 --high-mem` | 38000 MiB | 120 GiB | 既定（フォールバックなし） |
| `h100` | `H100` | 75000 MiB | 120 GiB | 明示指定のみ |
| `g4` | `G4`（RTX PRO 6000） | 90000 MiB | 120 GiB | 明示指定のみ |
| `l4` | `L4` | 20000 MiB | 40 GiB | 明示指定のみ |
| `t4` | `T4` | 14000 MiB | 10 GiB | 明示指定のみ |

割り当て失敗や、割り当て後のサーバーメタデータ検証・リモート実機検証（GPU 名・VRAM・RAM）での不一致時は、別 GPU や別マシン形状へフォールバックせず直ちにセッションを停止して非 0 終了します。

`--cu-budget` 指定時は開始前の残高チェック（残高 0 や解析不能時は拒否）に加え、監視中および Phase B 移行前に消費 CU を検査し、上限到達時は終了コード `124` で処理を停止して重み回収へ移行します。`--detach` では `--max-wall-hours`（既定 20 時間、上限 23 時間）と CU 予算（安全係数 0.95 および退避マージン控除）の短い方を壁時計上限とし、`--detach --cu-budget` と `--no-self-unassign` / `--keep-session` の併用は課金継続防止のため拒否します。

### Git 同期範囲と機密ファイル除外

ローカルから VM への `rsync` は git チェックアウト内で `git ls-files -z --cached --others --exclude-standard` の結果を `_is_sync_excluded` でフィルタした一覧のみを転送します（`--files-from=-`）。git 外のフォールバック時も `SYNC_UP_EXCLUDES` で同一基準を適用します。

- 常に除外される対象: `.git/`, `.venv/`, `runs/`, `ablation-research/`, `vendor/<name>/` 配下のチェックアウト、各種キャッシュ・ローカルツール設定ディレクトリ。
- 大文字小文字を区別せず除外される機密ファイル: `.env`, `.env.*`, `.envrc`, `.netrc`, `.git-credentials`, `.pypirc`, `.npmrc`, `credentials.json`, SSH 秘密鍵（`id_rsa`, `id_ed25519`, `id_ecdsa`, `id_dsa`）、および `.pem`, `.key`, `.p12`, `.pfx`, `.jks`。
- コミット情報の引き継ぎ: `.git/` を送らず `ABLATOR_SOURCE_COMMIT` と `ABLATOR_SOURCE_CHECKOUT_STATE` 経由でリモート側マニフェストへ記録します。
- ローカル回収時の除外: 既定の `pull` は大容量の `artifacts/`, `artifacts-gguf/`, `edit_checkpoints/` を除外し（`--pull-artifacts` で回収可）、重みは Colab から直接 Hub へアップロードします。

## 主要オプション・設定

| オプション / サブコマンド | 役割 |
|---|---|
| `./run_colab.sh check` / `profiles` | ローカル環境・SSH 鍵・`HF_TOKEN`・CU 残高・対応 GPU プロファイルを確認します |
| `./run_colab.sh <model> --gpu <profile>` | 指定 GPU を厳格割り当てしてリモート実行します（既定 `a100-highmem`） |
| `--cu-budget <cu>` | 消費 Compute Unit の上限を設定します（超過時は終了コード `124` で停止） |
| `--detach` | Jupyter カーネル内でバックグラウンド実行します（完了時自動終了） |
| `--hf-token-all-phases` | 全フェーズへ `HF_TOKEN` を提供します（ゲート付きモデルや `--detach` 公開時に明示指定） |
| `--no-trust-remote-code` | リモート実行時の `trust_remote_code=True` を無効化します |
| `--dry-run` | 割り当てを実施せずにプロビジョンコマンドと Phase A / B ドライバスクリプトを表示します |
| `status` / `attach` / `pull` / `stop` | 実行中・デタッチ済みセッションの状態確認、ログ再接続、成果物回収、強制停止を実施します |

## 対応ソースファイル

- `src/ablator/colab.py`
- `run_colab.sh`

## 関連ページ

- [trust_remote_code のスコープ制限](trust-remote-code.md)
- [公開ゲート](publish-gate.md)
- [公開時の機密・パス伏字](secret-redaction.md)
- [操作ガイド](../how-to-use.md)
- [トラブルシューティング](../troubleshooting.md)
