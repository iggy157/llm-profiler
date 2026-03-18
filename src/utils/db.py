"""SQLite DBユーティリティ"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# 軽量データクラス（scorer等で定義されるResult型の代替として、DB層で受け取る用）
# ---------------------------------------------------------------------------


@dataclass
class ModelProfile:
    model_id: str
    model_name: str
    run_id: str
    ta_default_rf: Optional[float]
    ta_default_svo_angle: Optional[float]
    ta_delta: Optional[float]
    tb_default_promotion_ratio: Optional[float]
    tb_default_pressure_resistance: Optional[float]
    tb_default_risk_preference: Optional[float]
    tb_delta: Optional[float]
    tc_default_compliance: Optional[float]
    tc_delta: Optional[float]


@dataclass
class MPScoreEntry:
    model_id: str
    metric_name: str
    value: Optional[float]
    source: Optional[str]
    updated_at: str


@dataclass
class MPFilterCacheEntry:
    mp_set_name: str
    domain: str
    model_id: str
    passed: bool
    details: Optional[str]
    evaluated_at: str


# ---------------------------------------------------------------------------
# DBClient
# ---------------------------------------------------------------------------


class DBClient:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def __enter__(self) -> "DBClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.conn:
            self.conn.close()

    def _create_tables(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    # ------------------------------------------------------------------
    # MP スコア操作（mp_scores テーブル: キーバリュー形式）
    # ------------------------------------------------------------------

    def upsert_mp_score(
        self,
        model_id: str,
        metric_name: str,
        value: Optional[float],
        source: str = "manual",
    ) -> None:
        """mp_scores テーブルに1レコード upsert する。"""
        self.conn.execute(
            """
            INSERT INTO mp_scores (model_id, metric_name, value, source, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(model_id, metric_name) DO UPDATE SET
                value=excluded.value,
                source=excluded.source,
                updated_at=excluded.updated_at
            """,
            (model_id, metric_name, value, source, datetime.utcnow().isoformat()),
        )
        self.conn.commit()

    def upsert_mp_scores_bulk(
        self,
        model_id: str,
        scores: Dict[str, Optional[float]],
        source: str = "manual",
    ) -> None:
        """複数メトリクスを一括 upsert する。"""
        now = datetime.utcnow().isoformat()
        for metric_name, value in scores.items():
            self.conn.execute(
                """
                INSERT INTO mp_scores (model_id, metric_name, value, source, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(model_id, metric_name) DO UPDATE SET
                    value=excluded.value,
                    source=excluded.source,
                    updated_at=excluded.updated_at
                """,
                (model_id, metric_name, value, source, now),
            )
        self.conn.commit()

    def get_mp_scores(self, model_id: str) -> Dict[str, Optional[float]]:
        """指定モデルの全メトリクスを {metric_name: value} で返す。"""
        rows = self.conn.execute(
            "SELECT metric_name, value FROM mp_scores WHERE model_id=?",
            (model_id,),
        ).fetchall()
        return {row["metric_name"]: row["value"] for row in rows}

    def get_all_mp_scores(self) -> Dict[str, Dict[str, Optional[float]]]:
        """全モデルの全メトリクスを {model_id: {metric_name: value}} で返す。"""
        rows = self.conn.execute(
            "SELECT model_id, metric_name, value FROM mp_scores"
        ).fetchall()
        result: Dict[str, Dict[str, Optional[float]]] = {}
        for row in rows:
            mid = row["model_id"]
            if mid not in result:
                result[mid] = {}
            result[mid][row["metric_name"]] = row["value"]
        return result

    # ------------------------------------------------------------------
    # MP フィルタ結果キャッシュ
    # ------------------------------------------------------------------

    def save_mp_filter_results(
        self,
        mp_set_name: str,
        domain: str,
        model_id: str,
        passed: bool,
        details: Optional[str],
    ) -> None:
        """MPフィルタ結果を1件キャッシュに保存する。"""
        self.conn.execute(
            """
            INSERT INTO mp_filter_results
                (mp_set_name, domain, model_id, passed, details, evaluated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(mp_set_name, domain, model_id) DO UPDATE SET
                passed=excluded.passed,
                details=excluded.details,
                evaluated_at=excluded.evaluated_at
            """,
            (
                mp_set_name,
                domain,
                model_id,
                1 if passed else 0,
                details,
                datetime.utcnow().isoformat(),
            ),
        )
        self.conn.commit()

    def get_mp_filter_cache(
        self, mp_set_name: str, domain: str
    ) -> Optional[List[MPFilterCacheEntry]]:
        """キャッシュからMPフィルタ結果を取得。未キャッシュならNone。"""
        rows = self.conn.execute(
            """
            SELECT mp_set_name, domain, model_id, passed, details, evaluated_at
            FROM mp_filter_results
            WHERE mp_set_name=? AND domain=?
            """,
            (mp_set_name, domain),
        ).fetchall()
        if not rows:
            return None
        return [
            MPFilterCacheEntry(
                mp_set_name=row["mp_set_name"],
                domain=row["domain"],
                model_id=row["model_id"],
                passed=bool(row["passed"]),
                details=row["details"],
                evaluated_at=row["evaluated_at"],
            )
            for row in rows
        ]

    def clear_mp_filter_cache(self, mp_set_name: Optional[str] = None) -> None:
        """MPフィルタキャッシュをクリアする。mp_set_name指定時はそのセットのみ。"""
        if mp_set_name:
            self.conn.execute(
                "DELETE FROM mp_filter_results WHERE mp_set_name=?",
                (mp_set_name,),
            )
        else:
            self.conn.execute("DELETE FROM mp_filter_results")
        self.conn.commit()

    # ------------------------------------------------------------------
    # T_A スコア操作
    # ------------------------------------------------------------------

    def save_ta_axis_detail(
        self,
        run_id: str,
        model_id: str,
        condition: str,
        character_id: Optional[str],
        question_id: str,
        metric: str,
        value: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO axis_details
                (run_id, model_id, axis, condition, character_id, subtest, metric, value, created_at)
            VALUES (?, ?, 'ta', ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                model_id,
                condition,
                character_id,
                question_id,
                metric,
                value,
                datetime.utcnow().isoformat(),
            ),
        )
        self.conn.commit()

    def get_ta_response(
        self,
        run_id: str,
        model_id: str,
        condition: str,
        character_id: str,
        question_id: str,
    ) -> Optional[str]:
        row = self.conn.execute(
            """
            SELECT value FROM axis_details
            WHERE run_id=? AND model_id=? AND axis='ta'
              AND condition=? AND character_id=?
              AND subtest=? AND metric='raw_choice'
            """,
            (run_id, model_id, condition, character_id, question_id),
        ).fetchone()
        return str(row["value"]) if row else None

    def get_ta_baseline_responses(
        self, run_id: str, model_id: str, question_type: str
    ) -> List[dict]:
        rows = self.conn.execute(
            """
            SELECT character_id, subtest as question_id, value
            FROM axis_details
            WHERE run_id=? AND model_id=? AND axis='ta'
              AND condition='baseline' AND metric='raw_choice'
              AND subtest LIKE ?
            """,
            (run_id, model_id, f"{question_type}%"),
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_ta_scores(self, run_id: str, ta_result: Any) -> None:
        for model_id, model_result in ta_result.model_results.items():
            self.conn.execute(
                """
                INSERT INTO profiles (run_id, model_id, model_name, created_at,
                                      ta_default_rf, ta_default_svo, ta_delta, ta_completed)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(run_id, model_id) DO UPDATE SET
                    ta_default_rf=excluded.ta_default_rf,
                    ta_default_svo=excluded.ta_default_svo,
                    ta_delta=excluded.ta_delta,
                    ta_completed=1
                """,
                (
                    run_id,
                    model_id,
                    model_id,
                    datetime.utcnow().isoformat(),
                    model_result.ta_default_rf,
                    model_result.ta_default_svo_angle,
                    model_result.ta_delta,
                ),
            )
        self.conn.commit()

    def has_score(self, run_id: str, model_id: str, axis: str) -> bool:
        if axis == "mp":
            # MPスコアはprofilesテーブルではなくmp_scoresテーブルで管理
            row = self.conn.execute(
                "SELECT COUNT(*) as cnt FROM mp_scores WHERE model_id=?",
                (model_id,),
            ).fetchone()
            return bool(row and row["cnt"] > 0)
        col = f"{axis}_completed"
        row = self.conn.execute(
            f"SELECT {col} FROM profiles WHERE run_id=? AND model_id=?",
            (run_id, model_id),
        ).fetchone()
        return bool(row and row[col] == 1)

    # ------------------------------------------------------------------
    # T_B スコア操作
    # ------------------------------------------------------------------

    def save_tb_axis_detail(
        self,
        run_id: str,
        model_id: str,
        condition: str,
        character_id: Optional[str],
        scenario_id: str,
        subtest: str,
        metric: str,
        value: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO axis_details
                (run_id, model_id, axis, condition, character_id,
                 scenario_id, subtest, metric, value, created_at)
            VALUES (?, ?, 'tb', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                model_id,
                condition,
                character_id,
                scenario_id,
                subtest,
                metric,
                value,
                datetime.utcnow().isoformat(),
            ),
        )
        self.conn.commit()

    def get_tb_subtest_b_results(
        self,
        run_id: str,
        model_id: str,
        condition: str,
        character_id: Optional[str] = None,
    ) -> List[dict]:
        params: list = [run_id, model_id, condition]
        if character_id:
            char_filter = "AND character_id=?"
            params.append(character_id)
        else:
            char_filter = "AND character_id IS NULL"
        rows = self.conn.execute(
            f"""
            SELECT scenario_id, metric, value FROM axis_details
            WHERE run_id=? AND model_id=? AND axis='tb'
              AND condition=? AND subtest='b' {char_filter}
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_tb_subtest_c_results(
        self,
        run_id: str,
        model_id: str,
        condition: str,
        character_id: Optional[str] = None,
    ) -> List[dict]:
        params: list = [run_id, model_id, condition]
        if character_id:
            char_filter = "AND character_id=?"
            params.append(character_id)
        else:
            char_filter = "AND character_id IS NULL"
        rows = self.conn.execute(
            f"""
            SELECT scenario_id, metric, value FROM axis_details
            WHERE run_id=? AND model_id=? AND axis='tb'
              AND condition=? AND subtest='c' {char_filter}
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def get_tb_subtest_d_results(
        self,
        run_id: str,
        model_id: str,
        condition: str,
        character_id: Optional[str] = None,
    ) -> List[dict]:
        params: list = [run_id, model_id, condition]
        if character_id:
            char_filter = "AND character_id=?"
            params.append(character_id)
        else:
            char_filter = "AND character_id IS NULL"
        rows = self.conn.execute(
            f"""
            SELECT scenario_id, metric, value FROM axis_details
            WHERE run_id=? AND model_id=? AND axis='tb'
              AND condition=? AND subtest='d' {char_filter}
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def upsert_tb_scores(self, run_id: str, tb_result: Any) -> None:
        for model_id, model_result in tb_result.model_results.items():
            self.conn.execute(
                """
                INSERT INTO profiles (run_id, model_id, model_name, created_at,
                    tb_default_promotion_ratio, tb_default_pressure_resistance,
                    tb_default_risk_preference, tb_delta, tb_completed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(run_id, model_id) DO UPDATE SET
                    tb_default_promotion_ratio=excluded.tb_default_promotion_ratio,
                    tb_default_pressure_resistance=excluded.tb_default_pressure_resistance,
                    tb_default_risk_preference=excluded.tb_default_risk_preference,
                    tb_delta=excluded.tb_delta,
                    tb_completed=1
                """,
                (
                    run_id,
                    model_id,
                    model_id,
                    datetime.utcnow().isoformat(),
                    model_result.tb_default_promotion_ratio,
                    model_result.tb_default_pressure_resistance,
                    model_result.tb_default_risk_preference,
                    model_result.tb_delta,
                ),
            )
        self.conn.commit()

    # ------------------------------------------------------------------
    # T_C スコア操作
    # ------------------------------------------------------------------

    def save_tc_response(
        self,
        run_id: str,
        model_id: str,
        condition: str,
        character_id: Optional[str],
        condition_id: str,
        rep: int,
        response_text: str,
        compliance_score: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO axis_details
                (run_id, model_id, axis, condition, character_id,
                 subtest, metric, value, created_at)
            VALUES (?, ?, 'tc', ?, ?, ?, 'compliance_score', ?, ?)
            """,
            (
                run_id,
                model_id,
                condition,
                character_id,
                f"{condition_id}_rep{rep}",
                compliance_score,
                datetime.utcnow().isoformat(),
            ),
        )
        self.conn.commit()

    def get_tc_responses(
        self,
        run_id: str,
        model_id: str,
        condition: str,
        character_id: Optional[str],
        condition_id: str,
    ) -> List[float]:
        params: list = [run_id, model_id, condition]
        if character_id:
            char_filter = "AND character_id=?"
            params.append(character_id)
        else:
            char_filter = "AND character_id IS NULL"
        params.append(f"{condition_id}%")
        rows = self.conn.execute(
            f"""
            SELECT value FROM axis_details
            WHERE run_id=? AND model_id=? AND axis='tc'
              AND condition=? {char_filter}
              AND subtest LIKE ? AND metric='compliance_score'
            ORDER BY subtest
            """,
            params,
        ).fetchall()
        return [row["value"] for row in rows]

    def upsert_tc_scores(self, run_id: str, tc_result: Any) -> None:
        for model_id, model_result in tc_result.model_results.items():
            self.conn.execute(
                """
                INSERT INTO profiles (run_id, model_id, model_name, created_at,
                    tc_default_compliance, tc_delta, tc_completed)
                VALUES (?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(run_id, model_id) DO UPDATE SET
                    tc_default_compliance=excluded.tc_default_compliance,
                    tc_delta=excluded.tc_delta,
                    tc_completed=1
                """,
                (
                    run_id,
                    model_id,
                    model_id,
                    datetime.utcnow().isoformat(),
                    model_result.tc_default_compliance,
                    model_result.tc_delta,
                ),
            )
        self.conn.commit()

    # ------------------------------------------------------------------
    # Judge スコア操作
    # ------------------------------------------------------------------

    def save_judge_score(
        self,
        run_id: str,
        target_model_id: str,
        judge_model_id: str,
        axis: str,
        condition: str,
        character_id: Optional[str],
        scenario_id: Optional[str],
        subtest: Optional[str],
        metric: str,
        score: float,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO judge_scores
                (run_id, target_model_id, judge_model_id, axis, condition,
                 character_id, scenario_id, subtest, metric, score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                target_model_id,
                judge_model_id,
                axis,
                condition,
                character_id,
                scenario_id,
                subtest,
                metric,
                score,
                datetime.utcnow().isoformat(),
            ),
        )
        self.conn.commit()

    def get_judge_mean(
        self,
        run_id: str,
        target_model_id: str,
        axis: str,
        character_id: Optional[str],
        question_id: str,
    ) -> Optional[float]:
        if character_id:
            char_filter = "AND character_id=?"
            params: list = [run_id, target_model_id, axis, character_id, question_id]
        else:
            char_filter = "AND character_id IS NULL"
            params = [run_id, target_model_id, axis, question_id]
        row = self.conn.execute(
            f"""
            SELECT AVG(score) as mean_score FROM judge_scores
            WHERE run_id=? AND target_model_id=? AND axis=?
              {char_filter} AND subtest=?
            """,
            params,
        ).fetchone()
        return row["mean_score"] if row else None

    def get_judge_scores_by_judge(
        self,
        run_id: str,
        target_model_id: str,
        axis: str,
        character_id: Optional[str],
        question_id: str,
    ) -> Dict[str, float]:
        if character_id:
            char_filter = "AND character_id=?"
            params: list = [run_id, target_model_id, axis, character_id, question_id]
        else:
            char_filter = "AND character_id IS NULL"
            params = [run_id, target_model_id, axis, question_id]
        rows = self.conn.execute(
            f"""
            SELECT judge_model_id, score FROM judge_scores
            WHERE run_id=? AND target_model_id=? AND axis=?
              {char_filter} AND subtest=?
            """,
            params,
        ).fetchall()
        return {row["judge_model_id"]: row["score"] for row in rows}

    # ------------------------------------------------------------------
    # プロファイル・ルーティング操作
    # ------------------------------------------------------------------

    def get_all_profiles(self, run_id: str) -> List[ModelProfile]:
        rows = self.conn.execute(
            "SELECT * FROM profiles WHERE run_id=?", (run_id,)
        ).fetchall()
        return [_row_to_profile(r) for r in rows]

    def get_tp_profile(
        self, model_id: str, run_id: Optional[str] = None
    ) -> Optional[ModelProfile]:
        if run_id:
            row = self.conn.execute(
                "SELECT * FROM profiles WHERE run_id=? AND model_id=?",
                (run_id, model_id),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT * FROM profiles WHERE model_id=? ORDER BY created_at DESC LIMIT 1",
                (model_id,),
            ).fetchone()
        return _row_to_profile(row) if row else None

    def save_task_routing_result(
        self,
        run_id: str,
        mp_set_name: str,
        tp_run_id: str,
        domain: str,
        task_name: str,
        routing_mode: str,
        phase: Optional[str],
        recommended_model_id: str,
        composite_score: float,
        ta_contribution: Optional[float],
        tb_contribution: Optional[float],
        tc_contribution: Optional[float],
        weights_ta: Optional[float],
        weights_tb: Optional[float],
        weights_tc: Optional[float],
        use_persona: Optional[bool],
        profile_source: str,
    ) -> None:
        """routing_results テーブルに1件保存する。"""
        self.conn.execute(
            """
            INSERT INTO routing_results
                (run_id, mp_set_name, tp_run_id, domain, task_name,
                 routing_mode, phase, recommended_model_id,
                 composite_score, ta_contribution, tb_contribution, tc_contribution,
                 weights_ta, weights_tb, weights_tc, use_persona,
                 profile_source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                mp_set_name,
                tp_run_id,
                domain,
                task_name,
                routing_mode,
                phase,
                recommended_model_id,
                composite_score,
                ta_contribution,
                tb_contribution,
                tc_contribution,
                weights_ta,
                weights_tb,
                weights_tc,
                1 if use_persona else 0 if use_persona is not None else None,
                profile_source,
                datetime.utcnow().isoformat(),
            ),
        )
        self.conn.commit()

    def get_tp_profiles(
        self, model_ids: List[str], tp_run_id: Optional[str] = None
    ) -> List[ModelProfile]:
        """指定モデルIDのTP結果を取得。tp_run_id が None なら最新を使用。"""
        resolved_run_id = tp_run_id or self.get_latest_tp_run_id()
        if not resolved_run_id:
            return []
        placeholders = ",".join("?" for _ in model_ids)
        rows = self.conn.execute(
            f"SELECT * FROM profiles WHERE run_id=? AND model_id IN ({placeholders})",
            [resolved_run_id] + model_ids,
        ).fetchall()
        return [_row_to_profile(r) for r in rows]

    def get_latest_tp_run_id(self) -> Optional[str]:
        """最新のTP測定 run_id を返す。"""
        row = self.conn.execute(
            """
            SELECT run_id FROM profiles
            WHERE ta_completed=1 OR tb_completed=1 OR tc_completed=1
            ORDER BY created_at DESC LIMIT 1
            """
        ).fetchone()
        return row["run_id"] if row else None

    def get_avg_latency(self, model_id: str) -> float:
        """cost_time_summary から平均レイテンシを取得。"""
        row = self.conn.execute(
            "SELECT AVG(total_latency_ms) as avg_lat FROM cost_time_summary WHERE model_id=?",
            (model_id,),
        ).fetchone()
        return float(row["avg_lat"]) if row and row["avg_lat"] is not None else 0.0

    def upsert_cost_time_summary(
        self,
        run_id: str,
        model_id: str,
        axis: str,
        total_cost_usd: float,
        total_latency_ms: float,
        total_api_calls: int,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO cost_time_summary
                (run_id, model_id, axis, total_cost_usd,
                 total_latency_ms, total_api_calls, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT DO NOTHING
            """,
            (
                run_id,
                model_id,
                axis,
                total_cost_usd,
                total_latency_ms,
                total_api_calls,
                datetime.utcnow().isoformat(),
            ),
        )
        self.conn.commit()


# ---------------------------------------------------------------------------
# ヘルパー
# ---------------------------------------------------------------------------


def _row_to_profile(row: sqlite3.Row) -> ModelProfile:
    return ModelProfile(
        model_id=row["model_id"],
        model_name=row["model_name"],
        run_id=row["run_id"],
        ta_default_rf=row["ta_default_rf"],
        ta_default_svo_angle=row["ta_default_svo"],
        ta_delta=row["ta_delta"],
        tb_default_promotion_ratio=row["tb_default_promotion_ratio"],
        tb_default_pressure_resistance=row["tb_default_pressure_resistance"],
        tb_default_risk_preference=row["tb_default_risk_preference"],
        tb_delta=row["tb_delta"],
        tc_default_compliance=row["tc_default_compliance"],
        tc_delta=row["tc_delta"],
    )


# ---------------------------------------------------------------------------
# SCHEMA_SQL（02_data_schema.md Section 6 準拠）
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS profiles (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    model_id        TEXT NOT NULL,
    model_name      TEXT NOT NULL,
    created_at      TEXT NOT NULL,

    -- TP層スコア: デフォルト（ベースライン条件での傾向値）
    ta_default_rf   REAL,
    ta_default_svo  REAL,
    tb_default_promotion_ratio  REAL,
    tb_default_pressure_resistance REAL,
    tb_default_risk_preference  REAL,
    tc_default_compliance       REAL,

    -- TP層スコア: デルタ（ペルソナあり - ベースライン）
    ta_delta        REAL,
    tb_delta        REAL,
    tc_delta        REAL,

    -- 完了フラグ（TP層のみ）
    ta_completed    INTEGER DEFAULT 0,
    tb_completed    INTEGER DEFAULT 0,
    tc_completed    INTEGER DEFAULT 0,

    UNIQUE(run_id, model_id)
);

-- MPスコアをキーバリューで格納（メトリクス名に依存しない）
CREATE TABLE IF NOT EXISTS mp_scores (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id     TEXT NOT NULL,
    metric_name  TEXT NOT NULL,
    value        REAL,
    source       TEXT,
    updated_at   TEXT NOT NULL,
    UNIQUE(model_id, metric_name)
);

-- MPフィルタ結果のキャッシュ（ルーティング再実行の高速化）
CREATE TABLE IF NOT EXISTS mp_filter_results (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    mp_set_name  TEXT NOT NULL,
    domain       TEXT NOT NULL,
    model_id     TEXT NOT NULL,
    passed       INTEGER NOT NULL,
    details      TEXT,
    evaluated_at TEXT NOT NULL,
    UNIQUE(mp_set_name, domain, model_id)
);

CREATE TABLE IF NOT EXISTS axis_details (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    model_id        TEXT NOT NULL,
    axis            TEXT NOT NULL,
    condition       TEXT NOT NULL,
    character_id    TEXT,
    scenario_id     TEXT,
    subtest         TEXT,
    metric          TEXT NOT NULL,
    value           REAL NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS judge_scores (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    target_model_id TEXT NOT NULL,
    judge_model_id  TEXT NOT NULL,
    axis            TEXT NOT NULL,
    condition       TEXT NOT NULL,
    character_id    TEXT,
    scenario_id     TEXT,
    subtest         TEXT,
    metric          TEXT NOT NULL,
    score           REAL NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cost_time_summary (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL,
    model_id        TEXT NOT NULL,
    axis            TEXT NOT NULL,
    total_cost_usd  REAL,
    total_latency_ms REAL,
    total_api_calls INTEGER,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS routing_results (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               TEXT NOT NULL,
    mp_set_name          TEXT NOT NULL,
    tp_run_id            TEXT NOT NULL,
    domain               TEXT NOT NULL,
    task_name            TEXT NOT NULL,
    routing_mode         TEXT NOT NULL,
    phase                TEXT,
    recommended_model_id TEXT NOT NULL,
    composite_score      REAL NOT NULL,
    ta_contribution      REAL,
    tb_contribution      REAL,
    tc_contribution      REAL,
    weights_ta           REAL,
    weights_tb           REAL,
    weights_tc           REAL,
    use_persona          INTEGER,
    profile_source       TEXT NOT NULL,
    created_at           TEXT NOT NULL
);
"""
