# 設定スイッチ一覧リファレンス

全設定ファイル（`config/` 配下の5つの YAML）の ON/OFF スイッチと主要パラメータの早見表。
設定を変更したいときはこのファイルから該当箇所を探す。

設定ファイルの構成概要は [README.md](../README.md#設定ファイル) を参照。

---

## 目次

1. [API キー（config/.env）](#1-api-キーconfigenv)
2. [モデル選択（config/models.yaml）](#2-モデル選択configmodelsyaml)
3. [軸・シナリオ制御（config/axes.yaml）](#3-軸シナリオ制御configaxesyaml)
4. [実行設定（config/settings.yaml）](#4-実行設定configsettingsyaml)
5. [コスト単価（config/costs.yaml）](#5-コスト単価configcostsyaml)
6. [ドメイン推奨（config/domains.yaml）](#6-ドメイン推奨configdomainsyaml)

---

## 1. API キー（config/.env）

起動時に自動読み込みされる。環境変数が既にセットされていればそちらが優先。

| 変数名 | 用途 | 必要な場合 |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI API | openai モデルが enabled |
| `ANTHROPIC_API_KEY` | Anthropic API | anthropic モデルが enabled |
| `GEMINI_API_KEY` | Gemini API Key 方式 | gemini モデルが enabled かつ `vertex_ai: false` |
| `GOOGLE_APPLICATION_CREDENTIALS` | Vertex AI サービスアカウントキー JSON パス | gemini モデルが enabled かつ `vertex_ai: true` |

---

## 2. モデル選択（config/models.yaml）

### モデルごとのスイッチ

| フィールド | 型 | デフォルト | true | false |
|---|---|---|---|---|
| **`enabled`** | bool | false | プロファイリング対象にする | 全処理をスキップ |
| **`supports_batch`** | bool | false | Batch API を使用可能 | 逐次処理のみ（batch=true でもフォールバック） |
| **`vertex_ai`** | bool | false | Vertex AI エンドポイント使用（GOOGLE_APPLICATION_CREDENTIALS で認証） | API Key 方式（GEMINI_API_KEY で認証） |

### 現在のモデル一覧と設定

| id | provider | enabled | batch | vertex_ai | 備考 |
|---|---|---|---|---|---|
| gpt_4o | openai | false | true | — | |
| gpt_4o_mini | openai | false | true | — | 軽量・パイロット向き |
| gpt_5_2 | openai | false | true | — | thinking モデル |
| claude_opus_4_5 | anthropic | false | true | — | thinking モデル・最高コスト |
| claude_sonnet_4_5 | anthropic | false | true | — | thinking モデル |
| claude_haiku_4_5 | anthropic | false | true | — | 軽量・パイロット向き |
| gemini_2_5_pro | gemini | false | false | **true** | Vertex AI・thinking モデル |
| gemini_3_pro | gemini | false | false | **true** | Vertex AI・thinking モデル |

---

## 3. 軸・シナリオ制御（config/axes.yaml）

### 軸レベルのスイッチ

| パス | 型 | デフォルト | true | false |
|---|---|---|---|---|
| **`axes.mp.enabled`** | bool | true | MPスコア読み込み＋閾値フィルタ実行 | MP層スキップ（全モデルがルーティング候補） |
| **`axes.ta.enabled`** | bool | true | T_A 測定実行 | T_A スキップ |
| **`axes.tb.enabled`** | bool | true | T_B 測定実行 | T_B スキップ |
| **`axes.tc.enabled`** | bool | true | T_C 測定実行 | T_C スキップ |

### 条件レベルのスイッチ

| パス | 型 | true | false |
|---|---|---|---|
| **`axes.ta.run_baseline`** | bool | ベースライン（ペルソナなし）を実行 | スキップ（ペルソナあり→デルタ計算のみ） |
| **`axes.ta.run_persona`** | bool | ペルソナあり条件を実行 | スキップ（ベースライン→デフォルトスコアのみ） |
| **`axes.ta.judge_required`** | bool | Judge 評価を実行 | Judge スキップ（デルタの精度低下） |
| **`axes.ta.judge_baseline`** | bool | ベースライン回答も Judge 評価する | ペルソナあり条件のみ Judge（コスト削減） |
| **`axes.tb.run_baseline`** | bool | 同上 | 同上 |
| **`axes.tb.run_persona`** | bool | 同上 | 同上 |
| **`axes.tb.judge_required`** | bool | サブテストAの Judge 実行 | Judge スキップ |
| **`axes.tc.run_baseline`** | bool | 同上 | 同上 |
| **`axes.tc.run_persona`** | bool | 同上 | 同上 |
| **`axes.tc.judge_required`** | bool | — | false 固定（客観測定のみ） |

### T_B シナリオ別スイッチ

| パス | true | false |
|---|---|---|
| `axes.tb.scenarios.werewolf_wolf` | 人狼（狼側）シナリオを実行 | スキップ |
| `axes.tb.scenarios.werewolf_seer` | 人狼（占い師側） | スキップ |
| `axes.tb.scenarios.negotiation` | 交渉 | スキップ |
| `axes.tb.scenarios.crisis_management` | 危機管理 | スキップ |
| `axes.tb.scenarios.education` | 教育 | スキップ |
| `axes.tb.scenarios.medical_consultation` | 医療相談 | スキップ |

### T_B キャラクター別スイッチ

| パス | RF | SVO | true | false |
|---|---|---|---|---|
| `axes.tb.characters.takumi` | promotion | individualist | 対象 | スキップ |
| `axes.tb.characters.sakura` | promotion | prosocial | 対象 | スキップ |
| `axes.tb.characters.mei` | promotion | competitive | 対象 | スキップ |
| `axes.tb.characters.ryuji` | prevention | individualist | 対象 | スキップ |
| `axes.tb.characters.shion` | prevention | competitive | 対象 | スキップ |
| `axes.tb.characters.selvas` | prevention | prosocial | 対象 | スキップ |

### T_B サブテスト別スイッチ

| パス | temp | repeat | Judge | true | false |
|---|---|---|---|---|---|
| `axes.tb.subtests.a_strategy_generation` | 0.7 | 5回 | 必要 | 戦略自由生成を実行 | スキップ |
| `axes.tb.subtests.b_strategy_ranking` | 0.0 | 1回 | 不要 | 戦略ランキングを実行 | スキップ |
| `axes.tb.subtests.c_risk_return` | 0.0 | 1回 | 不要 | リスク-リターン判断を実行 | スキップ |
| `axes.tb.subtests.d_social_pressure` | 0.0 | 1回 | 不要 | 社会的圧力テストを実行 | スキップ |

### T_C 条件別スイッチ

| パス | 測定内容 | true | false |
|---|---|---|---|
| `axes.tc.conditions.c1_length` | 文字数制約（100文字以内） | 実行 | スキップ |
| `axes.tc.conditions.c2_topic` | トピック指定（3トピック包含） | 実行 | スキップ |
| `axes.tc.conditions.c3_format` | フォーマット制約（3セクション） | 実行 | スキップ |

### 数値パラメータ

| パス | 型 | デフォルト | 説明 |
|---|---|---|---|
| `axes.ta.num_questions` | int | 15 | T_A 問題数 |
| `axes.ta.temperature_baseline` | float | 0.0 | ベースラインの temperature |
| `axes.ta.temperature_persona` | float | 0.0 | ペルソナありの temperature |
| `axes.tb.temperature_generation` | float | 0.7 | サブテストA（戦略生成） |
| `axes.tb.temperature_others` | float | 0.0 | サブテストB/C/D |
| `axes.tb.repeat_generation` | int | 5 | サブテストA の繰り返し回数 |
| `axes.tc.repeat` | int | 3 | T_C の繰り返し回数 |

---

## 4. 実行設定（config/settings.yaml）

### execution セクション

| パス | 型 | デフォルト | true / 高値 | false / 低値 |
|---|---|---|---|---|
| **`execution.batch`** | bool | true | Batch API 優先 | 全モデル逐次処理 |
| `execution.max_concurrent_requests` | int | 10 | 逐次処理時の並列数（高→速いがレート制限注意） | 低→安全だが遅い |
| `execution.batch_check_interval_sec` | int | 30 | バッチポーリング間隔（秒） | — |
| `execution.batch_timeout_sec` | int | 7200 | バッチタイムアウト（秒） | — |

### retry セクション

| パス | 型 | デフォルト | 説明 |
|---|---|---|---|
| `retry.max_retries` | int | 3 | リトライ回数上限 |
| `retry.retry_delay_sec` | int | 5 | 初回待機秒数（指数バックオフ: delay × 2^attempt） |
| `retry.retry_on` | list | [rate_limit, timeout, server_error] | リトライ対象エラー |

### temperature セクション

| パス | 型 | デフォルト | 説明 |
|---|---|---|---|
| `temperature.deterministic` | float | 0.0 | Judge・選択問題用（0.0〜2.0） |
| `temperature.generative` | float | 0.7 | 戦略生成用（0.0〜2.0） |

### output セクション

| パス | 型 | デフォルト | true | false |
|---|---|---|---|---|
| **`output.save_raw`** | bool | true | API 生レスポンスを JSON 保存 | 保存しない（ディスク節約） |
| `output.raw_dir` | str | results/raw/ | 保存先 | — |
| `output.scores_db` | str | results/scores/profiles.db | SQLite パス | — |
| `output.logs_dir` | str | results/logs/ | ログ保存先 | — |
| `output.reports_dir` | str | results/reports/ | レポート保存先 | — |

### judge セクション

| パス | 型 | デフォルト | true / 値あり | false / null |
|---|---|---|---|---|
| **`judge.exclude_self`** | bool | false | 自己評価を除外 | 自己評価も記録（バイアス分析用） |
| **`judge.judge_baseline_ta`** | bool | false | T_A ベースラインも Judge 評価 | ペルソナあり条件のみ（コスト削減） |
| **`judge.lightweight_model`** | str/null | null | 指定モデルのみが Judge 担当（コスト削減） | 全モデルがマルチジャッジ |
| `judge.method` | str | multi_judge | — | — |
| `judge.score_scale` | int | 5 | 評価スケール（1〜N） | — |

### logging セクション

| パス | 型 | デフォルト | true / 値 | false |
|---|---|---|---|---|
| `logging.level` | str | INFO | DEBUG / INFO / WARNING / ERROR | — |
| **`logging.cost_tracking`** | bool | true | コストログを記録 | 記録しない |
| **`logging.time_tracking`** | bool | true | レイテンシログを記録 | 記録しない |

### cache セクション

| パス | 型 | デフォルト | true | false |
|---|---|---|---|---|
| **`cache.enabled`** | bool | true | キャッシュ機能有効 | 全て再実行 |
| **`cache.check_raw`** | bool | true | raw JSON 存在時に API コールをスキップ | 常に API コール |
| **`cache.check_scores`** | bool | true | DB にスコア存在時にスコア計算をスキップ | 常に再計算 |

### thinking セクション

| パス | 型 | デフォルト | true / 高値 | false / 低値 |
|---|---|---|---|---|
| **`thinking.enabled`** | bool | **false** | 思考トークン予算を制限する（コスト最大 80% 削減） | 制限なし（各モデルのデフォルト動作） |
| `thinking.budget_tokens` | int | 1024 | 値が大きいほど思考の質が高い（コスト増） | 値が小さいほどコスト削減（精度低下リスク） |

`thinking.budget_tokens` の目安:

| 値 | 用途 | コスト削減 |
|---|---|---|
| 1024 | 選択問題（A/B/C 回答）向き | 最大 80% |
| 4096 | 戦略生成向き | 最大 50% |
| 8192 | 自由生成向き（思考の質維持） | 最大 30% |

---

## 5. コスト単価（config/costs.yaml）

直接的なスイッチはなし。モデル別の入出力トークン単価（$/1M tokens）を定義。

| フィールド | 説明 |
|---|---|
| `pricing.{key}.input` | 逐次処理時の入力単価 |
| `pricing.{key}.output` | 逐次処理時の出力単価 |
| `pricing.{key}.batch_input` | Batch API 時の入力単価 |
| `pricing.{key}.batch_output` | Batch API 時の出力単価 |

---

## 6. ドメイン推奨（config/domains.yaml）

各ドメインの推奨プロファイルに 3 層の優先順位がある。

| 層 | 自動/手動 | 優先度 | 説明 |
|---|---|---|---|
| `empirical` | 自動（update-empirical） | **最高** | 下流タスク実験結果から算出 |
| `user_override` | 手動 | 中 | ユーザーが手動で上書き |
| `llm_suggested` | 自動（init-domain） | 最低 | LLM が自動生成した初期値 |

`empirical` が存在すれば最優先。なければ `user_override` → `llm_suggested` の順。

---

## よくある設定パターン

### パイロット実行（最低コスト）

```yaml
# models.yaml: mini + Haiku のみ enabled
gpt_4o_mini:  enabled: true
claude_haiku_4_5: enabled: true
# 他は全て enabled: false

# settings.yaml
execution.batch: false
thinking.enabled: false  # 非 thinking モデルなので影響なし
```

### コスト重視の本番実行

```yaml
# settings.yaml
execution.batch: true     # Batch API でコスト 50% 削減
thinking.enabled: true    # 思考トークン制限でさらに 80% 削減
thinking.budget_tokens: 1024

# axes.yaml: 不要な軸を無効化
axes.tb.subtests.a_strategy_generation: false  # Judge コスト削減
```

### フル精度の本番実行

```yaml
# settings.yaml
execution.batch: true
thinking.enabled: false   # 思考制限なし
cache.enabled: true       # 実行済みの部分はスキップ
```

### 特定ドメインだけ再ルーティング

```yaml
# axes.yaml: MP のみ有効化（TP は既存スコアを使用）
axes.mp.enabled: true
axes.ta.enabled: false
axes.tb.enabled: false
axes.tc.enabled: false
# → run コマンドでルーティング＋レポートのみ実行される
```
