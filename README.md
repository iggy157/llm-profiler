# LLM Profiler

マルチエージェント対話システム向けの LLM プロファイリング・ルーティングフレームワーク。

**能力（MP層）** と **行動傾向（TP層）** の二層構造で「どのタスクのどのフェーズにどのモデルを割り当てるか」を決定する。

---

## 概要

対話パイプラインを3フェーズに分割し、各フェーズで独立して最適モデルを推薦する。

| フェーズ | 測定軸 | 測定内容 |
|---|---|---|
| 入力（T_A） | 価値観判断傾向 | Schwartz 価値観・SVO・Regulatory Focus |
| 思考（T_B） | 戦略行動傾向 | 戦略生成・ランキング・リスク判断・圧力耐性 |
| 出力（T_C） | 制約処理傾向 | 文字数・トピック・フォーマット制約の遵守率 |

各軸でベースライン（ペルソナなし）とペルソナあり条件の両方を測定し、**デフォルトスコア**（モデル固有の傾向）と**デルタスコア**（ペルソナ付与による変化量）を算出する。

---

## セットアップ

### 必要環境

- Python 3.11 以上
- 使用するプロバイダーの API キー

### インストール

```bash
git clone <repository-url>
cd llm-profiler
pip install -r requirements.txt
```

### 環境変数

使用するモデルのプロバイダーに対応する API キーを設定する。`enabled: true` のモデルに必要なキーが未設定の場合、実行開始時にエラーとなる。

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GEMINI_API_KEY="AI..."
```

---

## 設定ファイル

全設定は `config/` ディレクトリの 5 つの YAML ファイルで管理する。コードに定数を直書きしない。

```
config/
├── models.yaml      # モデル一覧・有効化フラグ・プロバイダー情報
├── axes.yaml        # 実行する軸のフラグ・軸ごとのパラメータ
├── settings.yaml    # batch on/off・リトライ・temperature 等
├── costs.yaml       # モデル別コスト対応表（$/1M tokens）
└── domains.yaml     # ドメイン別推奨TPプロファイル
```

### models.yaml

実行対象モデルの一覧。`enabled: true` のモデルのみが全軸の実行対象となる。

```yaml
models:
  - id: gpt-4o
    enabled: true
    provider: openai          # openai / anthropic / gemini
    model_name: gpt-4o        # APIに渡す文字列
    display_name: GPT-4o
    supports_batch: true
    context_window: 128000
    notes: ""
```

- `id` はコード内キーとして使用（ユニーク・スネークケース）
- `supports_batch: false` のモデルは `batch: true` でも逐次処理にフォールバック

### axes.yaml

各軸のオン/オフと詳細パラメータ。T_B はシナリオ・キャラクター・サブテスト単位でもオン/オフ可能。

```yaml
axes:
  mp:
    enabled: true
    thresholds:               # ドメイン別 MP 最低スコア閾値
      werewolf:
        m1: 0.5
        m2: 0.5
        m3: 0.3
        m4: 0.4

  ta:
    enabled: true
    run_baseline: true
    run_persona: true
    num_questions: 15
    judge_required: true

  tb:
    enabled: true
    run_baseline: true
    run_persona: true
    temperature_generation: 0.7   # サブテストA
    temperature_others: 0.0       # サブテストB/C/D
    repeat_generation: 3
    scenarios:                    # シナリオ別オン/オフ
      werewolf_wolf: true
      negotiation: true
    characters:                   # キャラクター別オン/オフ
      takumi: true
      sakura: true
    subtests:                     # サブテスト別オン/オフ
      a_strategy_generation: true
      b_strategy_ranking: true
      c_risk_return: true
      d_social_pressure: true

  tc:
    enabled: true
    run_baseline: true
    run_persona: true
    repeat: 3
    conditions:
      c1_length: true
      c2_topic: true
      c3_format: true
```

### settings.yaml

```yaml
execution:
  batch: true                     # Batch API を使用する
  max_concurrent_requests: 10     # 逐次処理時の非同期並列数
  batch_check_interval_sec: 30
  batch_timeout_sec: 7200

retry:
  max_retries: 3
  retry_delay_sec: 5              # 指数バックオフ（delay × 2^attempt）
  retry_on: [rate_limit, timeout, server_error]

temperature:
  deterministic: 0.0
  generative: 0.7

output:
  save_raw: true
  raw_dir: results/raw/
  scores_db: results/scores/profiles.db
  logs_dir: results/logs/
  reports_dir: results/reports/

cache:
  enabled: true
  check_raw: true                 # raw JSON 存在時に API コールをスキップ
  check_scores: true              # DB にスコア存在時にスコア計算をスキップ
```

### costs.yaml

モデル別の入出力トークン単価（USD / 1M tokens）。バッチ処理時は `batch_input` / `batch_output` を使用。

### domains.yaml

ドメイン別の推奨 TP プロファイル。3 層の優先順位を持つ。

```
empirical > user_override > llm_suggested
```

- `llm_suggested` — `init-domain` コマンドで LLM が自動生成
- `user_override` — ユーザーが手動で上書き
- `empirical` — `update-empirical` コマンドで下流タスク実験結果から自動更新

---

## コマンド

### `run` — メイン実行

設定に基づいて MP → T_A → T_B → T_C → スコア計算 → ルーティング → レポート出力を順次実行する。

```bash
python main.py run [--config-dir config/]
```

| オプション | デフォルト | 説明 |
|---|---|---|
| `--config-dir` | `config/` | 設定ファイルディレクトリ |

実行フロー:

1. 設定読み込み・`run_id` 生成（`YYYYMMDD_HHMMSS_UUID4前8桁`）
2. enabled モデルの API キー存在チェック
3. **MP層** — `data/mp_scores/scores.yaml` からスコアを読み込み、ドメイン別閾値でフィルタ（API コールなし）
4. **T_A** — 15問 × 6キャラクター、ベースライン + ペルソナあり + LLM-as-Judge
5. **T_B** — 6シナリオ × 4サブテスト × ベースライン/ペルソナあり + Judge（サブテストAのみ）
6. **T_C** — 3条件 × 3回繰返し × ベースライン/ペルソナあり、客観測定（Judge 不要）
7. **スコア計算** — 全モデルの 8 次元プロファイルを構築、MP/TP 独立性相関分析
8. **ルーティング** — ドメイン × フェーズごとに最適モデルを推薦
9. **レポート出力** — `results/reports/{run_id}_report.md` に Markdown レポートを生成

出力例:

```
[2025-03-15 14:30:22] run_id: 20250315_143022_a3f9b1c2
[2025-03-15 14:30:22] 対象モデル: GPT-5.2, Claude Opus 4.5, Gemini 3 Pro (3モデル)
[2025-03-15 14:30:22] ===== MP層 =====
[2025-03-15 14:30:22] MPスコア読み込み完了
[2025-03-15 14:30:22] ===== T_A測定 =====
...
[2025-03-15 15:22:13] 完了: results/reports/20250315_143022_a3f9b1c2_report.md
[2025-03-15 15:22:13] 総コスト: $12.34 / 総時間: 51m 51s
```

### `init-domain` — 新ドメイン初期化

LLM に推奨 TP プロファイルを生成させ、`config/domains.yaml` の `llm_suggested` セクションに書き込む。1 API コールのみ。

```bash
python main.py init-domain --name <ドメイン名> --description <説明文> [--config-dir config/]
```

| オプション | 必須 | 説明 |
|---|---|---|
| `--name` | はい | ドメイン名（スネークケース） |
| `--description` | はい | ドメインの説明文 |
| `--config-dir` | いいえ | 設定ファイルディレクトリ |

例:

```bash
python main.py init-domain \
  --name medical_support \
  --description "医療相談ボット。正確な情報提供と患者の感情的サポートを両立する"
```

出力:

```
[init-domain] ドメイン名: medical_support
[init-domain] LLMにプロファイル生成を依頼中...
[init-domain] 生成完了

推奨プロファイル:
  T_A（入力）: RF=prevention, SVO=prosocial, Schwartz=[benevolence, security]
  T_B（思考）: promotion_ratio=low, pressure_resistance=medium, risk_preference=low
  T_C（出力）: instruction_loss_delta=low, default_compliance=high

[init-domain] config/domains.yaml に追記しました
```

### `update-empirical` — 実験結果から empirical 更新

下流タスク実験結果ファイルを読み込み、フェーズごとに最高成功率のモデルの TP プロファイルを `empirical` として `domains.yaml` に書き込む。API コールなし。

```bash
python main.py update-empirical --domain <ドメイン名> --results <結果ファイルパス> [--config-dir config/]
```

| オプション | 必須 | 説明 |
|---|---|---|
| `--domain` | はい | 対象ドメイン名 |
| `--results` | はい | 実験結果 JSON ファイルパス |
| `--config-dir` | いいえ | 設定ファイルディレクトリ |

結果ファイルの形式:

```json
[
  {"model_id": "gpt-5_2", "phase": "ta", "success_rate": 0.78},
  {"model_id": "gpt-5_2", "phase": "tb", "success_rate": 0.82},
  {"model_id": "claude_opus_4_5", "phase": "ta", "success_rate": 0.71}
]
```

---

## パイロット実行

本番実行前にモデル数を絞ってテスト実行する。

```bash
python tests/pilot_run.py [--config-dir config/] [--max-models N] [--yes]
```

| オプション | デフォルト | 説明 |
|---|---|---|
| `--config-dir` | `config/` | 設定ファイルディレクトリ |
| `--max-models` | `2` | 使用するモデル数 |
| `--yes`, `-y` | — | 確認プロンプトをスキップ |

実行前にコスト概算を表示し、続行確認を求める。

```
============================================================
  LLM Profiler — パイロット実行
============================================================

対象モデル (2個):
  - GPT-5.2 (openai)
  - Claude Opus 4.5 (anthropic)

実行軸: MP, TA, TB, TC

--- コスト概算 ---
  生成コール数:      1,428
  Judge コール数:    864
  合計コール数:      2,292
  推定総コスト:      $2.47

パイロット実行を開始しますか？ [y/N]
```

---

## 出力ファイル

```
results/
├── raw/{run_id}/{axis}/{model_id}/    # API生レスポンス（JSON）
├── scores/profiles.db                  # SQLiteデータベース
├── logs/{run_id}_cost_time.jsonl       # コスト・時間ログ
├── logs/{run_id}_warnings.jsonl        # 警告ログ
└── reports/{run_id}_report.md          # ルーティングレポート
```

### SQLite テーブル

| テーブル | 内容 |
|---|---|
| `profiles` | モデルごとの MP4軸 + TP スコア + 完了フラグ |
| `axis_details` | 軸別サブスコア（キャラクター別・シナリオ別） |
| `judge_scores` | Judge モデルごとの個別評価スコア |
| `cost_time_summary` | モデル×軸別のコスト・時間集計 |
| `routing_results` | ドメイン×フェーズ別の推薦結果 |

### レポート構成（Markdown）

1. 実行サマリー（モデル数・軸・コスト・時間）
2. モデルプロファイル一覧（MP + TP 全スコアの表）
3. ドメイン別ルーティング推薦（フェーズ別推奨モデルとマッチングスコア）
4. MP/TP 独立性分析（層内・層間の相関比較）
5. コスト・時間分析

---

## 冪等性・キャッシュ

- `cache.check_raw: true` — raw JSON が既に存在する場合は API コールをスキップ
- `cache.check_scores: true` — DB にスコアが存在する場合はスコア計算をスキップ
- SQLite の `UNIQUE(run_id, model_id)` 制約 + `ON CONFLICT DO UPDATE` で upsert

ベースライン測定（T_A）は `temperature=0.0` のため同一モデル・同一問題はキャラクターによらず同一回答になる。15問のみ API コールし、6キャラクター分の raw JSON に同一内容を記録する。

---

## バッチ処理 vs 逐次処理

| settings.batch | model.supports_batch | 使用エンジン | 備考 |
|---|---|---|---|
| `true` | `true` | BatchEngine | プロバイダーの Batch API を使用 |
| `true` | `false` | SequentialEngine | 警告ログ出力し逐次フォールバック |
| `false` | `true` | SequentialEngine | — |
| `false` | `false` | SequentialEngine | — |

逐次処理は `asyncio.Semaphore` で `max_concurrent_requests` 並列に制限。リトライは指数バックオフ（`retry_delay_sec * 2^attempt`）。

---

## コスト概算

### 1 モデルあたり（全軸フル実行）

| 処理 | コール数 | 備考 |
|---|---|---|
| T_A ベースライン | 15 | temperature=0.0 重複削減 |
| T_A ペルソナあり | 90 | 15問 x 6キャラ |
| T_B ベースライン | 78 | 4サブテスト x 6シナリオ |
| T_B ペルソナあり | 468 | 4サブテスト x 6シナリオ x 6キャラ |
| T_C ベースライン | 9 | 3条件 x 3回 |
| T_C ペルソナあり | 54 | 3条件 x 6キャラ x 3回 |
| **生成合計** | **714** | |
| Judge（T_A + T_B） | N x 216 | N = Judge モデル数 |

バッチ処理使用時はトークン単価が約 50% 削減される（`costs.yaml` の `batch_input`/`batch_output`）。

---

## ディレクトリ構造

```
llm-profiler/
├── main.py                    # エントリーポイント（3コマンド）
├── requirements.txt
├── config/                    # 設定ファイル（5 YAML）
├── data/                      # 測定データ（変更不要）
│   ├── characters/            #   6キャラクター定義
│   ├── scenarios/             #   T_A/T_B/T_C 問題・シナリオ定義
│   ├── mp_scores/             #   外部ベンチマークスコア
│   └── judge_prompts/         #   Judge プロンプトテンプレート
├── results/                   # 実行結果（自動生成）
├── src/
│   ├── api/                   #   APIクライアント（OpenAI/Anthropic/Gemini）
│   ├── axes/                  #   測定軸（MP/T_A/T_B/T_C）
│   ├── batch/                 #   バッチ/逐次処理エンジン
│   ├── judge/                 #   LLM-as-Judge マルチジャッジ
│   ├── runner/                #   オーケストレーター
│   ├── scoring/               #   スコア計算・相関分析
│   ├── routing/               #   ルーティング・レポート・ドメイン初期化
│   └── utils/                 #   設定ローダー・DB・ロガー
└── tests/
    └── pilot_run.py           # パイロット実行スクリプト
```

---

## 典型的なワークフロー

```bash
# 1. 環境変数を設定
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# 2. config/models.yaml で使用モデルを有効化
# 3. config/axes.yaml で実行する軸を設定

# 4. パイロット実行（2モデルで動作確認）
python tests/pilot_run.py --max-models 2

# 5. 本番実行
python main.py run

# 6. 新ドメイン追加
python main.py init-domain \
  --name customer_support \
  --description "カスタマーサポートボット。正確かつ丁寧に対応する"

# 7. 下流タスク実験後に empirical プロファイルを更新
python main.py update-empirical \
  --domain customer_support \
  --results path/to/task_results.json

# 8. empirical 反映後に再ルーティング
python main.py run
```

---

## 技術スタック

| 用途 | 採用技術 |
|---|---|
| 言語 | Python 3.11+ |
| 非同期処理 | asyncio |
| LLM API | openai SDK, anthropic SDK, google-generativeai SDK |
| DB | SQLite（標準ライブラリ sqlite3） |
| 設定管理 | PyYAML |
| ログ | JSONL 形式 |
| レポート | Markdown |
| 相関分析 | pandas / numpy（オプション） |
