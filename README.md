# LLM Profiler

マルチエージェント対話システム向けの LLM プロファイリング・ルーティングフレームワーク。

**能力（MP層）** と **行動傾向（TP層）** の二層構造で、各モデルの特性を多角的に測定し、「どのドメインのどのフェーズにどのモデルを割り当てるか」を決定する。

---

## 特徴

- **二層プロファイリング** — 外部ベンチマーク（MP層: GPQA, IFBench, SimpleQA, AA-LCR）と独自行動傾向テスト（TP層）の組み合わせ
- **フェーズ別ルーティング** — 入力（価値観判断）・思考（戦略行動）・出力（制約処理）の3フェーズで独立にモデルを推薦
- **ペルソナ可塑性の定量化** — ベースラインとペルソナ付与条件の差分（デルタスコア）でモデルの適応力を測定
- **マルチプロバイダー対応** — OpenAI / Anthropic / Gemini を統一インターフェースで利用
- **Batch API 対応** — バッチ処理による約50%のコスト削減（非対応モデルは逐次処理に自動フォールバック）
- **完全 YAML 設定** — 全パラメータを `config/` の5ファイルで管理。コードに定数なし
- **冪等実行** — raw JSON キャッシュ + SQLite upsert で中断再開が可能

---

## アーキテクチャ概要

```
                    ┌─────────────────────────────────┐
                    │          config/ (5 YAML)        │
                    └────────────┬────────────────────┘
                                 ▼
┌──────────┐    ┌────────────────────────────────────────────┐
│ MP層     │    │  外部ベンチマークスコア照合（APIコールなし）│
│ (能力)   │    │  M1: GPQA  M2: IFBench  M3: SimpleQA      │
│          │    │  M4: AA-LCR                                │
│          │    │  → ドメイン別閾値でフィルタ                 │
└──────────┘    └────────────────┬───────────────────────────┘
                                 ▼
┌──────────┐    ┌────────────────────────────────────────────┐
│ TP層     │    │  独自テストによる行動傾向測定               │
│ (傾向)   │    │  T_A: 価値観判断（Schwartz/SVO/RF）        │
│          │    │  T_B: 戦略行動（生成/ランキング/リスク/圧力）│
│          │    │  T_C: 制約処理（文字数/トピック/フォーマット）│
│          │    │  各軸: ベースライン + ペルソナあり → δスコア │
└──────────┘    └────────────────┬───────────────────────────┘
                                 ▼
┌──────────┐    ┌────────────────────────────────────────────┐
│ ルーティ │    │  ドメイン×フェーズごとに最適モデルを推薦    │
│ ング     │    │  MPフィルタ通過 → TPマッチング → ランキング │
└──────────┘    └────────────────────────────────────────────┘
```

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

各ファイルの設定スイッチ早見表は [docs/settings_reference.md](docs/settings_reference.md) を参照。

---

## コマンド

### `run` — メイン実行

設定に基づいて MP → T_A → T_B → T_C → スコア計算 → ルーティング → レポート出力を順次実行する。

```bash
python main.py run [--config-dir config/]
```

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

### `init-domain` — 新ドメイン初期化

LLM に推奨 TP プロファイルを生成させ、`config/domains.yaml` の `llm_suggested` セクションに書き込む。1 API コールのみ。

```bash
python main.py init-domain --name <ドメイン名> --description <説明文> [--config-dir config/]
```

### `update-empirical` — 実験結果から empirical 更新

下流タスク実験結果ファイルを読み込み、フェーズごとに最高成功率のモデルの TP プロファイルを `empirical` として `domains.yaml` に書き込む。API コールなし。

```bash
python main.py update-empirical --domain <ドメイン名> --results <結果ファイルパス> [--config-dir config/]
```

---

## パイロット実行

本番実行前にモデル数を絞ってテスト実行する。実行前にコスト概算を表示し、続行確認を求める。

```bash
python tests/pilot_run.py [--config-dir config/] [--max-models N] [--yes]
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

---

## 冪等性・キャッシュ

- `cache.check_raw: true` — raw JSON が既に存在する場合は API コールをスキップ
- `cache.check_scores: true` — DB にスコアが存在する場合はスコア計算をスキップ
- SQLite の `UNIQUE(run_id, model_id)` 制約 + `ON CONFLICT DO UPDATE` で upsert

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

## コスト概算

1モデルあたり約714 APIコール（生成）+ Judge コール。詳細は [docs/cost_estimate.md](docs/cost_estimate.md) を参照。

| 設定 | 8モデル合計コスト |
|---|---|
| thinking 制限なし | ~$208 |
| thinking.budget_tokens=1024 | ~$38 |
| パイロット（mini + Haiku のみ） | ~$0.69 |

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
├── tests/
│   └── pilot_run.py           # パイロット実行スクリプト
└── docs/                      # 詳細ドキュメント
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

---

## ドキュメント

| ファイル | 内容 |
|---|---|
| [docs/settings_reference.md](docs/settings_reference.md) | 全設定スイッチの早見表・よくある設定パターン |
| [docs/cost_estimate.md](docs/cost_estimate.md) | thinking 制御あり/なしのコスト比較・推定実行時間・推奨運用 |
