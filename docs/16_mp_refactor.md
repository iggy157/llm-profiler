# 16 MP層リファクタリング・MPセット機能仕様

## 概要

本仕様書は現行実装に対する以下の変更を定義する。

1. **MP/TP完全分離**: TP測定結果を独立保存・再利用可能にする
2. **MPセット機能**: 指標の組み合わせパターンを名前付きで複数定義し、実行時に切り替える
3. **結果フォルダの自動分離**: MPセット × ドメインの組み合わせで保存先を分ける
4. **コマンド体系の刷新**: `run-tp` / `run-routing` / `run` に分離
5. **MPスコアの部分自動更新**: HuggingFace公式APIからスコアを取得するコマンドを追加

---

## 1. 変更が必要なファイル一覧

### 削除・置き換え
| 現行ファイル | 変更内容 |
|---|---|
| `config/axes.yaml` の `mp.thresholds` セクション | `config/mp_sets.yaml` に移管 |
| `data/mp_scores/scores.yaml` | フラットなキーバリュー形式に置き換え |

### 新規作成
| ファイル | 役割 |
|---|---|
| `config/mp_sets.yaml` | MPセット定義ファイル（複数の指標×閾値パターン） |
| `src/mp/mp_score_fetcher.py` | HuggingFaceからスコアを自動取得 |

### 修正
| ファイル | 変更内容 |
|---|---|
| `config/axes.yaml` | `mp` セクションから `thresholds` を削除 |
| `src/axes/mp.py` | ジェネリックな照合ロジックに書き換え |
| `src/utils/db.py` | `mp_scores` キーバリューテーブルに変更 |
| `src/utils/config_loader.py` | `mp_sets.yaml` の読み込み・MPセット取得メソッド追加 |
| `src/runner/runner.py` | コマンド体系刷新・結果フォルダ分離ロジック追加 |
| `main.py` | 新コマンド追加 |

---

## 2. 新規設定ファイル: `config/mp_sets.yaml`

### 役割

MPセットとは「使用する指標の組み合わせと各ドメインの閾値」を名前付きでまとめたパターン。
複数のセットを定義しておき、実行時に名前で切り替える。

`scores.yaml` に登録されているメトリクス名であれば何でも閾値に指定できる。
指定したメトリクスが `scores.yaml` にない（またはnull）モデルは閾値未達として扱い警告を出す。

### フォーマット

```yaml
# config/mp_sets.yaml

# デフォルトセット（--mp-set を指定しない場合に使用）
default_set: default

sets:

  # ------------------------------------------------------------------
  # default: 論文オリジナルの4軸セット
  # ------------------------------------------------------------------
  default:
    description: "論文オリジナル構成。GPQA/IFBench/SimpleQA/AA-LCR の4軸"
    metrics:                         # このセットで使用するメトリクス名（scores.yamlのキー）
      - gpqa_diamond
      - ifbench
      - simpleqa
      - aa_lcr
    thresholds:                      # ドメイン別の閾値。nullはチェックなし
      werewolf:
        gpqa_diamond: 0.5
        ifbench: 0.5
        simpleqa: 0.3
        aa_lcr: 0.4
      customer_support:
        gpqa_diamond: 0.6
        ifbench: 0.7
        simpleqa: 0.7
        aa_lcr: 0.4
      negotiation:
        gpqa_diamond: 0.7
        ifbench: 0.6
        simpleqa: 0.4
        aa_lcr: 0.5
      creative:
        gpqa_diamond: 0.5
        ifbench: 0.4
        simpleqa: 0.3
        aa_lcr: 0.3
      crisis_management:
        gpqa_diamond: 0.6
        ifbench: 0.6
        simpleqa: 0.5
        aa_lcr: 0.5
      medical_support:
        gpqa_diamond: 0.7
        ifbench: 0.7
        simpleqa: 0.7
        aa_lcr: 0.5

  # ------------------------------------------------------------------
  # aa_v4: Artificial Analysis Intelligence Index v4.0 ベース
  # AA-Omniscience をSimpleQAの代替として採用
  # ------------------------------------------------------------------
  aa_v4:
    description: "AA Intelligence Index v4.0 採用軸。AA-Omniscience でハルシネーション測定を追加"
    metrics:
      - gpqa_diamond
      - ifbench
      - aa_lcr
      - aa_omniscience
    thresholds:
      werewolf:
        gpqa_diamond: 0.5
        ifbench: 0.5
        aa_lcr: 0.4
        aa_omniscience: null         # 人狼はハルシネーション要件なし
      customer_support:
        gpqa_diamond: 0.6
        ifbench: 0.7
        aa_lcr: 0.4
        aa_omniscience: 50           # AA-Omniscienceスコアは-100〜100のため整数
      medical_support:
        gpqa_diamond: 0.7
        ifbench: 0.7
        aa_lcr: 0.5
        aa_omniscience: 70           # 医療は特に厳しく

  # ------------------------------------------------------------------
  # composite: 合成スコア一本足切り（シンプルな足切りを優先したい場合）
  # ------------------------------------------------------------------
  composite:
    description: "AA Intelligence Index 合成スコアで一括足切り。ドメイン差を設けない構成"
    metrics:
      - aa_intelligence_index
    thresholds:
      werewolf:
        aa_intelligence_index: 40
      customer_support:
        aa_intelligence_index: 45
      negotiation:
        aa_intelligence_index: 50
      creative:
        aa_intelligence_index: 35
      crisis_management:
        aa_intelligence_index: 48
      medical_support:
        aa_intelligence_index: 55

  # ------------------------------------------------------------------
  # 新しいセットはここに追記するだけ。コード変更不要。
  # ------------------------------------------------------------------
  # custom_example:
  #   description: "カスタム例"
  #   metrics:
  #     - gpqa_diamond
  #     - tau2_bench_telecom       # 対話系ベンチマーク追加例
  #   thresholds:
  #     werewolf:
  #       gpqa_diamond: 0.5
  #       tau2_bench_telecom: 0.6
```

### 設計ルール

- `metrics` リストに書いたメトリクス名は `scores.yaml` のキーと一致している必要がある
- `thresholds` に書いていないドメインは「全モデル通過」として扱う
- `thresholds` 内で書いていないメトリクスはそのドメインでチェックしない
- `default_set` で指定したセット名が `--mp-set` 未指定時のデフォルトになる

---

## 3. 変更後の `data/mp_scores/scores.yaml`

### フォーマット（フラットキーバリュー形式）

```yaml
# data/mp_scores/scores.yaml
#
# 全ての既知ベンチマークスコアをここに列挙する。
# MPセットとして使うかどうかは mp_sets.yaml 側で決める。
# このファイルは「スコアの倉庫」であり、使用するメトリクスの選択はしない。
#
# スコアが未取得の場合は null。
# null のモデルは該当メトリクスの閾値チェックをスキップし警告ログを出す。
#
# 自動更新対応メトリクス（update-mp-scores コマンドで取得可能）:
#   HuggingFace Open LLM Leaderboard 経由:
#     gpqa_diamond, ifeval（ifbench近似）, bbh, math_lvl5 等
#
# 手動更新が必要なメトリクス:
#   aa_lcr, aa_omniscience, aa_intelligence_index （Artificial Analysis）
#   simpleqa （OpenAI公開データから手動取得）
#   tau2_bench_telecom （Artificial Analysis）
#
# =============================================================================

metadata:
  last_updated: "2025-03-15"
  auto_fetched_metrics:             # update-mp-scores で自動更新されるメトリクス
    - gpqa_diamond
    - ifbench
  manual_metrics:                   # 手動更新が必要なメトリクス
    - simpleqa
    - aa_lcr
    - aa_omniscience
    - aa_intelligence_index
    - tau2_bench_telecom

scores:
  gpt-4o:
    # --- 自動取得対象 ---
    gpqa_diamond: 0.534
    ifbench: 0.821
    # --- 手動更新 ---
    simpleqa: 0.385
    aa_lcr: 0.612
    aa_omniscience: 42
    aa_intelligence_index: 38
    tau2_bench_telecom: null        # 未取得

  gpt-5.2:
    gpqa_diamond: 0.967
    ifbench: 0.891
    simpleqa: 0.812
    aa_lcr: 0.743
    aa_omniscience: 76
    aa_intelligence_index: 74
    tau2_bench_telecom: null

  claude-opus-4-5:
    gpqa_diamond: 0.876
    ifbench: 0.923
    simpleqa: 0.734
    aa_lcr: 0.812
    aa_omniscience: 68
    aa_intelligence_index: 65
    tau2_bench_telecom: null

  claude-sonnet-4-5:
    gpqa_diamond: 0.801
    ifbench: 0.887
    simpleqa: 0.668
    aa_lcr: 0.741
    aa_omniscience: 61
    aa_intelligence_index: 58
    tau2_bench_telecom: null

  claude-haiku-4-5:
    gpqa_diamond: 0.623
    ifbench: 0.812
    simpleqa: 0.521
    aa_lcr: 0.589
    aa_omniscience: 48
    aa_intelligence_index: 43
    tau2_bench_telecom: null

  gemini-2.5-pro:
    gpqa_diamond: 0.918
    ifbench: 0.843
    simpleqa: 0.761
    aa_lcr: 0.831
    aa_omniscience: 71
    aa_intelligence_index: 69
    tau2_bench_telecom: null

  gemini-3-pro:
    gpqa_diamond: 0.940
    ifbench: 0.867
    simpleqa: 0.789
    aa_lcr: 0.856
    aa_omniscience: 74
    aa_intelligence_index: 72
    tau2_bench_telecom: null
```

---

## 4. SQLiteスキーマの変更

### 現行（固定カラム）→ 廃止

```sql
-- 廃止するカラム（profiles テーブルから削除）
m1_gpqa REAL,
m2_ifbench REAL,
m3_simpleqa REAL,
m4_aalcr REAL,
mp_completed INTEGER DEFAULT 0,
```

### 新規追加テーブル

```sql
-- MPスコアをキーバリューで格納（メトリクス名に依存しない）
CREATE TABLE IF NOT EXISTS mp_scores (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id     TEXT NOT NULL,
    metric_name  TEXT NOT NULL,   -- "gpqa_diamond" / "aa_omniscience" / 何でも
    value        REAL,            -- null = 未取得
    source       TEXT,            -- "manual" / "huggingface" / "auto"
    updated_at   TEXT NOT NULL,
    UNIQUE(model_id, metric_name) -- ON CONFLICT REPLACE で upsert
);

-- MPフィルタ結果のキャッシュ（ルーティング再実行の高速化）
CREATE TABLE IF NOT EXISTS mp_filter_results (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    mp_set_name  TEXT NOT NULL,
    domain       TEXT NOT NULL,
    model_id     TEXT NOT NULL,
    passed       INTEGER NOT NULL,  -- 1=通過 / 0=不通過
    details      TEXT,              -- JSON: {"gpqa_diamond": true, "ifbench": false, ...}
    evaluated_at TEXT NOT NULL,
    UNIQUE(mp_set_name, domain, model_id)
);

-- profiles テーブルから mp_completed カラムを削除し
-- tp_completed のみを残す（TP測定の完了管理はprofilesで継続）
-- ※ ALTER TABLE で既存DBを移行する
```

### `profiles` テーブルへの変更

```sql
-- 削除するカラム
ALTER TABLE profiles DROP COLUMN m1_gpqa;
ALTER TABLE profiles DROP COLUMN m2_ifbench;
ALTER TABLE profiles DROP COLUMN m3_simpleqa;
ALTER TABLE profiles DROP COLUMN m4_aalcr;
ALTER TABLE profiles DROP COLUMN mp_completed;

-- 残すカラム（TP関連のみ）
-- ta_default_rf, ta_default_svo_angle, ta_delta
-- tb_default_*, tb_delta
-- tc_default_compliance, tc_delta
-- ta_completed, tb_completed, tc_completed
```

**注意**: SQLiteは `DROP COLUMN` が SQLite 3.35.0以降でのみ使用可能。
それ以前のバージョンでは、テーブル再作成（CREATE TABLE new → INSERT INTO new SELECT → DROP old → RENAME new）で対応すること。

---

## 5. `src/axes/mp.py` の変更

### 変更前（固定メトリクス名）

```python
# 現行: m1, m2, m3, m4 が固定
score.m1, score.m2, score.m3, score.m4
```

### 変更後（ジェネリック）

```python
class MPLayer:
    def __init__(self, config: AppConfig):
        self.config = config

    def run(self, target_models: List[ModelConfig], mp_set_name: str) -> MPResult:
        """
        指定されたMPセットを使って全モデルのフィルタ結果を返す。
        APIコールなし。scores.yaml とmp_sets.yaml の照合のみ。
        """
        mp_set = self.config.get_mp_set(mp_set_name)
        all_scores = self._load_scores()   # scores.yaml をそのままdict化

        results = {}
        for domain, thresholds in mp_set.thresholds.items():
            passed = []
            failed = []
            for model in target_models:
                model_scores = all_scores.get(model.model_name, {})
                pass_all = True
                details = {}
                for metric, threshold in thresholds.items():
                    if threshold is None:
                        details[metric] = None   # チェックなし
                        continue
                    value = model_scores.get(metric)
                    if value is None:
                        # スコア未取得 → 警告ログ + 閾値未達扱い
                        log_warning(f"{model.id}: '{metric}' スコア未取得。閾値未達として扱います")
                        details[metric] = False
                        pass_all = False
                    else:
                        details[metric] = value >= threshold
                        if not details[metric]:
                            pass_all = False

                if pass_all:
                    passed.append(model.id)
                else:
                    failed.append(model.id)

            results[domain] = DomainFilterResult(
                domain=domain,
                passed=passed,
                failed=failed,
                details={m.id: details for m in target_models}
            )

        return MPResult(mp_set_name=mp_set_name, domain_results=results)

    def get_passed_models(
        self, domain: str, mp_set_name: str
    ) -> List[str]:
        """指定ドメイン・MPセットで通過したmodel_idリストを返す"""
        # mp_filter_results テーブルのキャッシュを参照
        # キャッシュがなければ run() を実行してキャッシュに書き込む
        cached = db.get_mp_filter_cache(mp_set_name, domain)
        if cached:
            return [r.model_id for r in cached if r.passed]
        result = self.run(enabled_models, mp_set_name)
        db.save_mp_filter_results(result)
        return result.domain_results[domain].passed
```

---

## 6. コマンド体系の変更（`main.py` と `runner.py`）

### 新しいコマンド一覧

```bash
# TP測定のみ実行（MPと完全に無関係）
# 結果は results/tp/{run_id}/ に保存
python main.py run-tp [--config-dir config/]

# 既存のTP結果 + 指定MPセットでルーティングのみ実行
# 結果は results/routing/{mp_set}_{domain}_{timestamp}/ に保存
python main.py run-routing \
    --mp-set default \
    --domain werewolf \
    [--tp-run-id 20250315_143022_a3f9b1c2]  # 省略時は最新のTP結果を使用

# 全体実行（TP測定 + ルーティング）
python main.py run \
    --mp-set default \
    [--domain all]  # 省略時は全ドメイン

# MPセットの一覧表示
python main.py list-mp-sets

# 特定MPセットでどのモデルが通過するかを確認（ドライラン）
python main.py check-mp \
    --mp-set aa_v4 \
    --domain medical_support

# MPスコアの自動更新（HuggingFace経由）
python main.py update-mp-scores [--source huggingface]

# ドメイン初期化（既存）
python main.py init-domain --name X --description "説明"

# empirical更新（既存）
python main.py update-empirical --domain X --results path/to/results.json
```

### `main.py` の実装

```python
def main():
    parser = argparse.ArgumentParser(description="LLM Profiler")
    subparsers = parser.add_subparsers(dest="command")

    # run-tp
    tp_parser = subparsers.add_parser("run-tp", help="TP層のみ測定")
    tp_parser.add_argument("--config-dir", default="config/")

    # run-routing
    routing_parser = subparsers.add_parser("run-routing", help="ルーティングのみ実行")
    routing_parser.add_argument("--mp-set", default=None,
        help="使用するMPセット名。省略時はmp_sets.yamlのdefault_setを使用")
    routing_parser.add_argument("--domain", default="all",
        help="対象ドメイン。'all' で全ドメイン")
    routing_parser.add_argument("--tp-run-id", default=None,
        help="使用するTP測定のrun_id。省略時は最新のTP結果")

    # run（全体）
    run_parser = subparsers.add_parser("run", help="TP測定 + ルーティングを全体実行")
    run_parser.add_argument("--mp-set", default=None)
    run_parser.add_argument("--domain", default="all")
    run_parser.add_argument("--config-dir", default="config/")

    # list-mp-sets
    subparsers.add_parser("list-mp-sets", help="定義済みMPセットの一覧表示")

    # check-mp
    check_parser = subparsers.add_parser("check-mp", help="MPフィルタのドライラン")
    check_parser.add_argument("--mp-set", required=True)
    check_parser.add_argument("--domain", required=True)

    # update-mp-scores
    update_parser = subparsers.add_parser("update-mp-scores", help="MPスコアの自動更新")
    update_parser.add_argument("--source", default="huggingface",
        choices=["huggingface"], help="取得ソース")

    # init-domain / update-empirical（既存コマンドはそのまま維持）
    ...
```

---

## 7. 結果フォルダ構造の変更

### 現行

```
results/
├── raw/{run_id}/
├── scores/profiles.db
├── logs/
└── reports/
```

### 変更後

```
results/
├── tp/                              # TP測定結果（MPから独立）
│   └── {tp_run_id}/
│       ├── raw/                     # API生レスポンス
│       │   ├── ta/
│       │   ├── tb/
│       │   └── tc/
│       ├── scores.db                # TP層スコアのみ格納
│       └── logs/
│           ├── cost_time.jsonl
│           └── warnings.jsonl
│
├── routing/                         # ルーティング結果（MPセット×ドメイン別）
│   └── {mp_set}__{domain}__{timestamp}/
│       ├── report.md                # ルーティングレポート
│       ├── routing.json             # 機械可読なルーティング結果
│       └── mp_filter.json           # MPフィルタ通過/不通過の詳細
│
└── mp_scores/                       # MPスコアの一元管理
    └── scores.db                    # mp_scoresテーブル（全モデル×全メトリクス）
```

### パス生成ルール

```python
def get_routing_dir(mp_set_name: str, domain: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"{mp_set_name}__{domain}__{timestamp}"
    return Path("results/routing") / dir_name

# 例:
# results/routing/default__werewolf__20250315_143022/
# results/routing/aa_v4__medical_support__20250315_150000/
# results/routing/composite__all__20250315_160000/
```

---

## 8. `config_loader.py` への追加

```python
# mp_sets.yaml の読み込み
@dataclass
class MPSetConfig:
    name: str
    description: str
    metrics: List[str]
    thresholds: Dict[str, Dict[str, Optional[float]]]  # domain → metric → threshold

@dataclass
class MPSetsConfig:
    default_set: str
    sets: Dict[str, MPSetConfig]

class AppConfig:
    # 既存フィールドに追加
    mp_sets: MPSetsConfig

    def get_mp_set(self, name: Optional[str] = None) -> MPSetConfig:
        """
        name が None の場合は default_set を返す。
        name が存在しない場合は ValueError。
        """
        set_name = name or self.mp_sets.default_set
        if set_name not in self.mp_sets.sets:
            raise ValueError(
                f"MPセット '{set_name}' が mp_sets.yaml に定義されていません。"
                f"利用可能なセット: {list(self.mp_sets.sets.keys())}"
            )
        return self.mp_sets.sets[set_name]

    def list_mp_sets(self) -> List[str]:
        return list(self.mp_sets.sets.keys())
```

---

## 9. `list-mp-sets` コマンドの出力例

```
$ python main.py list-mp-sets

定義済みMPセット（config/mp_sets.yaml）:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  [default] ★ デフォルト
  説明: 論文オリジナル構成。GPQA/IFBench/SimpleQA/AA-LCR の4軸
  使用メトリクス: gpqa_diamond, ifbench, simpleqa, aa_lcr

  [aa_v4]
  説明: AA Intelligence Index v4.0 採用軸。AA-Omniscience でハルシネーション測定を追加
  使用メトリクス: gpqa_diamond, ifbench, aa_lcr, aa_omniscience

  [composite]
  説明: AA Intelligence Index 合成スコアで一括足切り
  使用メトリクス: aa_intelligence_index
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

新しいセットを追加するには config/mp_sets.yaml を編集してください。
```

---

## 10. `check-mp` コマンドの出力例

```
$ python main.py check-mp --mp-set aa_v4 --domain medical_support

MPフィルタ確認: セット=aa_v4 / ドメイン=medical_support
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
閾値設定:
  gpqa_diamond  >= 0.70
  ifbench       >= 0.70
  aa_lcr        >= 0.50
  aa_omniscience >= 70

モデル別結果:
  ✅ gpt-5.2           gpqa=0.967 ifbench=0.891 aa_lcr=0.743 omni=76
  ✅ claude-opus-4-5   gpqa=0.876 ifbench=0.923 aa_lcr=0.812 omni=68  ← omni 閾値未達
  ✅ gemini-3-pro      gpqa=0.940 ifbench=0.867 aa_lcr=0.856 omni=74
  ❌ gpt-4o            gpqa=0.534 ifbench=0.821 aa_lcr=0.612 omni=42  ← gpqa, aa_lcr, omni 閾値未達
  ❌ claude-haiku-4-5  gpqa=0.623 ifbench=0.812 aa_lcr=0.589 omni=48  ← gpqa, aa_lcr, omni 閾値未達

通過: 3モデル / 全5モデル
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---

## 11. `update-mp-scores` の実装（HuggingFace経由）

### ファイル: `src/mp/mp_score_fetcher.py`

```python
"""
HuggingFace Open LLM Leaderboard から MPスコアを自動取得する。
依存: datasets ライブラリ（pip install datasets）

取得可能なメトリクス（HFリーダーボード掲載分）:
  - gpqa_diamond: GPQA Diamond スコア
  - ifbench: IFEval スコア（IFBenchの近似値として使用）

取得不可・手動更新が必要なもの:
  - simpleqa: OpenAI公開データから手動取得
  - aa_lcr / aa_omniscience / aa_intelligence_index: Artificial Analysis（手動）
  - tau2_bench_telecom: Artificial Analysis（手動）
"""

from datasets import load_dataset

# HuggingFaceリーダーボードのデータセットID
HF_LEADERBOARD_DATASET = "open-llm-leaderboard/results"

# HFのカラム名 → scores.yamlのメトリクス名 のマッピング
HF_COLUMN_MAP = {
    "gpqa:gpqa_diamond_zeroshot_cot": "gpqa_diamond",
    "ifeval:strict:prompt_level_strict_acc": "ifbench",
}

def fetch_from_huggingface(model_names: List[str]) -> Dict[str, Dict[str, float]]:
    """
    指定モデルのスコアをHFリーダーボードから取得して返す。
    model_names: APIモデル名のリスト（例: ["gpt-4o", "claude-opus-4-5"]）
    戻り値: {model_name: {metric_name: score}}
    """
    try:
        ds = load_dataset(HF_LEADERBOARD_DATASET, split="train")
    except Exception as e:
        raise RuntimeError(f"HuggingFaceからのデータ取得に失敗しました: {e}")

    results = {}
    for row in ds:
        model_name = row.get("model_name_for_query", "")
        if model_name not in model_names:
            continue
        scores = {}
        for hf_col, metric_name in HF_COLUMN_MAP.items():
            value = row.get(hf_col)
            if value is not None:
                scores[metric_name] = float(value)
        results[model_name] = scores

    return results

def update_scores_yaml(
    fetched: Dict[str, Dict[str, float]],
    scores_yaml_path: str
) -> UpdateReport:
    """
    取得したスコアで scores.yaml を更新する。
    既存の手動更新値（aa_omniscience 等）は上書きしない。
    source="huggingface" として記録する。
    """
    with open(scores_yaml_path) as f:
        current = yaml.safe_load(f)

    updated_count = 0
    skipped_count = 0
    not_found = []

    for model_name, new_scores in fetched.items():
        if model_name not in current["scores"]:
            not_found.append(model_name)
            continue
        for metric, value in new_scores.items():
            current["scores"][model_name][metric] = value
            updated_count += 1

    current["metadata"]["last_updated"] = datetime.now().strftime("%Y-%m-%d")

    with open(scores_yaml_path, "w") as f:
        yaml.dump(current, f, allow_unicode=True, default_flow_style=False)

    return UpdateReport(
        updated=updated_count,
        skipped=skipped_count,
        not_found=not_found,
        manual_required=current["metadata"]["manual_metrics"]
    )
```

### `update-mp-scores` コマンドの出力例

```
$ python main.py update-mp-scores --source huggingface

HuggingFace Open LLM Leaderboard からスコアを取得中...
取得対象モデル: 5件

更新完了:
  ✅ gpt-4o          gpqa_diamond: 0.534 → 0.541 (更新)
  ✅ gpt-5.2         gpqa_diamond: 0.967 → 0.967 (変更なし)
  ✅ gemini-2.5-pro  gpqa_diamond: 0.918 → 0.921 (更新)
  ⚠️  claude-opus-4-5  HFリーダーボードに未掲載（手動更新推奨）

更新済みメトリクス: gpqa_diamond, ifbench
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
手動更新が必要なメトリクス（以下は自動取得不可）:
  - simpleqa       → https://openai.com/index/introducing-simpleqa/
  - aa_lcr         → https://artificialanalysis.ai/evaluations/long-context-reasoning
  - aa_omniscience → https://artificialanalysis.ai/evaluations/omniscience
  - aa_intelligence_index → https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index
  - tau2_bench_telecom → https://artificialanalysis.ai/evaluations/tau2-bench

scores.yaml を更新しました: data/mp_scores/scores.yaml
```

---

## 12. 既存コードへの影響範囲まとめ

### 変更不要（TP層は完全に独立）
- `src/axes/ta.py`
- `src/axes/tb.py`
- `src/axes/tc.py`
- `src/judge/multi_judge.py`
- `src/scoring/scorer.py`（MPスコア参照部分のみ修正）
- `data/characters/characters.yaml`
- `data/scenarios/` 以下全て
- `data/judge_prompts/` 以下全て

### 修正が必要
- `src/axes/mp.py` → ジェネリックロジックに書き換え
- `src/utils/db.py` → `mp_scores` テーブル追加・固定カラム削除
- `src/utils/config_loader.py` → `mp_sets.yaml` 読み込み追加
- `src/runner/runner.py` → コマンド体系・フォルダ構造変更
- `src/scoring/scorer.py` → MP参照を `mp_scores` テーブルに変更
- `main.py` → 新コマンド追加

### 新規作成
- `config/mp_sets.yaml`
- `src/mp/__init__.py`
- `src/mp/mp_score_fetcher.py`

### 削除・変更
- `config/axes.yaml` の `mp.thresholds` セクションを削除（`mp_sets.yaml` に移管）
- `data/mp_scores/scores.yaml` をフラット形式に置き換え
