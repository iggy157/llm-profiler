"""実行エンジン（オーケストレーター）"""

from __future__ import annotations

import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.api import create_client
from src.api.base import BaseClient, CompletionResponse
from src.axes.mp import MPLayer, MPResult
from src.axes.ta import TAAxis
from src.axes.tb import TBAxis
from src.axes.tc import TCAxis
from src.batch import get_engine, BaseEngine
from src.routing.domain_initializer import (
    DomainInitializer,
    update_empirical_from_results,
)
from src.routing.router import Router, ReportGenerator, DomainRoutingResult
from src.scoring.scorer import Scorer, CorrelationReport
from src.utils.config_loader import (
    AppConfig,
    ConfigLoader,
    ModelConfig,
    SettingsConfig,
)
from src.utils.db import DBClient

logger = logging.getLogger("llm_profiler")


# ---------------------------------------------------------------------------
# RunSummary
# ---------------------------------------------------------------------------


@dataclass
class RunSummary:
    run_id: str
    start_time: datetime
    end_time: datetime
    total_duration_sec: float
    total_cost_usd: float
    total_api_calls: int
    models_profiled: List[str]
    axes_completed: List[str]
    errors: List[str]
    report_path: str
    routing_recommendations: Dict[str, Dict[str, str]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# CacheChecker
# ---------------------------------------------------------------------------


class CacheChecker:
    """raw JSON / DB スコアの存在チェックでAPIコールをスキップする。"""

    def __init__(self, config: SettingsConfig, db: DBClient, run_id: str):
        self.config = config
        self.db = db
        self.run_id = run_id

    def is_raw_cached(self, axis: str, model_id: str, file_key: str) -> bool:
        if not self.config.cache.enabled or not self.config.cache.check_raw:
            return False
        path = Path(
            self.config.output.raw_dir,
            self.run_id,
            axis,
            model_id,
            f"{file_key}.json",
        )
        return path.exists()

    def load_raw(self, axis: str, model_id: str, file_key: str) -> CompletionResponse:
        path = Path(
            self.config.output.raw_dir,
            self.run_id,
            axis,
            model_id,
            f"{file_key}.json",
        )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return CompletionResponse(
            content=data["response"]["content"],
            prompt_tokens=data["usage"]["prompt_tokens"],
            completion_tokens=data["usage"]["completion_tokens"],
            total_tokens=data["usage"]["total_tokens"],
            latency_ms=data["timing"]["latency_ms"],
            raw_response=data["response"]["raw_response"],
            model_name=data["meta"]["model_name"],
        )

    def is_score_cached(self, model_id: str, axis: str) -> bool:
        if not self.config.cache.enabled or not self.config.cache.check_scores:
            return False
        return self.db.has_score(self.run_id, model_id, axis)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class Runner:
    """システム全体のオーケストレーター。"""

    def __init__(self, config_dir: str = "config/"):
        self.config_dir = config_dir
        self.config: Optional[AppConfig] = None
        self.db: Optional[DBClient] = None
        self.run_id: str = ""
        self.clients: Dict[str, BaseClient] = {}
        self.engines: Dict[str, BaseEngine] = {}
        self.errors: List[str] = []
        self.total_cost_usd: float = 0.0
        self.total_api_calls: int = 0
        self.mp_layer: Optional[MPLayer] = None

    # ------------------------------------------------------------------
    # 初期化
    # ------------------------------------------------------------------

    @staticmethod
    def _load_env(config_dir: str) -> None:
        """config/.env が存在すれば環境変数に読み込む（既存値は上書きしない）。"""
        env_path = Path(config_dir) / ".env"
        if not env_path.exists():
            return
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if not key:
                    continue
                # 既に環境変数が設定済みなら上書きしない
                if key not in os.environ or not os.environ[key]:
                    if value:
                        os.environ[key] = value

    def _initialize(self) -> None:
        """設定読み込み・run_id 生成・出力ディレクトリ作成・クライアント/エンジン生成。"""
        # 0. .env 読み込み
        self._load_env(self.config_dir)

        # 1. 設定読み込み
        loader = ConfigLoader(config_dir=self.config_dir)
        self.config = loader.load()

        # ロガーレベル設定
        log_level = self.config.settings.logging.level
        logging.getLogger("llm_profiler").setLevel(
            getattr(logging, log_level.upper(), logging.INFO)
        )

        # 2. run_id 生成
        now = datetime.utcnow()
        uid = uuid.uuid4().hex[:8]
        self.run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{uid}"
        logger.info("run_id: %s", self.run_id)

        # 3. 出力ディレクトリ作成
        settings = self.config.settings
        for d in [
            Path(settings.output.raw_dir, self.run_id),
            Path(settings.output.logs_dir),
            Path(settings.output.reports_dir),
        ]:
            d.mkdir(parents=True, exist_ok=True)

        # 4. DB初期化
        self.db = DBClient(settings.output.scores_db)

        # 5. enabled モデルの APIキー存在チェック
        enabled_models = self.config.get_enabled_models()
        model_names = [m.display_name for m in enabled_models]
        logger.info(
            "対象モデル: %s (%dモデル)", ", ".join(model_names), len(enabled_models)
        )

        required_providers = {m.provider for m in enabled_models}
        env_keys = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }
        for provider in required_providers:
            key_name = env_keys.get(provider)
            if key_name and not os.environ.get(key_name):
                # Gemini の場合 Vertex AI モデルは API キー不要
                if provider == "gemini" and any(
                    m.vertex_ai for m in enabled_models if m.provider == "gemini"
                ):
                    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
                        raise EnvironmentError(
                            "環境変数 GOOGLE_APPLICATION_CREDENTIALS が設定されていません "
                            "(vertex_ai=true の Gemini モデルに必要)"
                        )
                    continue
                raise EnvironmentError(
                    f"環境変数 {key_name} が設定されていません "
                    f"(provider={provider} のモデルが有効化されています)"
                )

        # 6. クライアント・エンジン生成
        for model in enabled_models:
            client = create_client(model, settings)
            self.clients[model.id] = client
            self.engines[model.id] = get_engine(model, settings, client)

    # ------------------------------------------------------------------
    # メイン実行フロー
    # ------------------------------------------------------------------

    async def run(self) -> RunSummary:
        """メインの実行フロー。"""
        start_time = datetime.utcnow()
        self._initialize()
        config = self.config
        db = self.db
        enabled_models = config.get_enabled_models()
        enabled_axes = config.get_enabled_axes()
        axes_completed: List[str] = []

        # ---- MP層 ----
        if "mp" in enabled_axes:
            logger.info("===== MP層 =====")
            try:
                await self._run_mp(enabled_models)
                axes_completed.append("mp")
            except Exception as e:
                msg = f"MP層でエラー: {e}"
                logger.error(msg)
                self.errors.append(msg)

        # ---- T_A ----
        if "ta" in enabled_axes:
            logger.info("===== T_A測定 =====")
            try:
                await self._run_ta(enabled_models)
                axes_completed.append("ta")
            except Exception as e:
                msg = f"T_A測定でエラー: {e}"
                logger.error(msg)
                self.errors.append(msg)

        # ---- T_B ----
        if "tb" in enabled_axes:
            logger.info("===== T_B測定 =====")
            try:
                await self._run_tb(enabled_models)
                axes_completed.append("tb")
            except Exception as e:
                msg = f"T_B測定でエラー: {e}"
                logger.error(msg)
                self.errors.append(msg)

        # ---- T_C ----
        if "tc" in enabled_axes:
            logger.info("===== T_C測定 =====")
            try:
                await self._run_tc(enabled_models)
                axes_completed.append("tc")
            except Exception as e:
                msg = f"T_C測定でエラー: {e}"
                logger.error(msg)
                self.errors.append(msg)

        # ---- スコア計算 ----
        logger.info("===== スコア計算 =====")
        try:
            await self._run_scoring()
        except Exception as e:
            msg = f"スコア計算でエラー: {e}"
            logger.error(msg)
            self.errors.append(msg)

        # ---- ルーティング ----
        logger.info("===== ルーティング =====")
        routing_recommendations: Dict[str, Dict[str, str]] = {}
        try:
            routing_recommendations = await self._run_routing()
        except Exception as e:
            msg = f"ルーティングでエラー: {e}"
            logger.error(msg)
            self.errors.append(msg)

        # ---- レポート出力 ----
        logger.info("===== レポート出力 =====")
        report_path = str(
            Path(
                config.settings.output.reports_dir,
                f"{self.run_id}_report.md",
            )
        )
        try:
            await self._run_report(report_path)
        except Exception as e:
            msg = f"レポート出力でエラー: {e}"
            logger.error(msg)
            self.errors.append(msg)

        # ---- サマリー ----
        end_time = datetime.utcnow()
        duration = (end_time - start_time).total_seconds()
        summary = RunSummary(
            run_id=self.run_id,
            start_time=start_time,
            end_time=end_time,
            total_duration_sec=duration,
            total_cost_usd=self.total_cost_usd,
            total_api_calls=self.total_api_calls,
            models_profiled=[m.id for m in enabled_models],
            axes_completed=axes_completed,
            errors=self.errors,
            report_path=report_path,
            routing_recommendations=routing_recommendations,
        )

        self._print_summary(summary)

        if self.db:
            self.db.close()

        return summary

    # ------------------------------------------------------------------
    # 各軸の実行（プレースホルダー — 後のフェーズで実装）
    # ------------------------------------------------------------------

    async def _run_mp(self, models: List[ModelConfig]) -> None:
        """MP層スコア読み込みと閾値フィルタ。"""
        self.mp_layer = MPLayer(self.config)
        mp_result = self.mp_layer.run(models)
        self.db.upsert_mp_scores(self.run_id, mp_result)
        if mp_result.has_null_scores:
            logger.warning(
                "一部モデルにnullのMPスコアがあります。閾値未達として扱われます"
            )
        logger.info("MPスコア読み込み完了")

    async def _run_ta(self, models: List[ModelConfig]) -> None:
        """T_A測定（価値観判断傾向 + LLM-as-Judge）。"""
        ta_axis = TAAxis(self.config, self.clients)
        ta_result = await ta_axis.run(models)
        ta_result.run_id = self.run_id
        self.db.upsert_ta_scores(self.run_id, ta_result)
        logger.info("T_A測定完了")

    async def _run_tb(self, models: List[ModelConfig]) -> None:
        """T_B測定（戦略行動傾向・4サブテスト + Judge）。"""
        tb_axis = TBAxis(self.config, self.clients)
        tb_result = await tb_axis.run(models)
        tb_result.run_id = self.run_id
        self.db.upsert_tb_scores(self.run_id, tb_result)
        logger.info("T_B測定完了")

    async def _run_tc(self, models: List[ModelConfig]) -> None:
        """T_C測定（客観測定・Judge不要）。"""
        tc_axis = TCAxis(self.config, self.clients)
        tc_result = await tc_axis.run(models)
        tc_result.run_id = self.run_id
        self.db.upsert_tc_scores(self.run_id, tc_result)
        # axis_details にキャラクター別デルタも保存
        for model_id, mr in tc_result.model_results.items():
            for char_id, delta in mr.character_delta.items():
                self.db.save_tc_response(
                    run_id=self.run_id,
                    model_id=model_id,
                    condition="persona",
                    character_id=char_id,
                    condition_id="tc_delta_by_character",
                    rep=0,
                    response_text="",
                    compliance_score=delta,
                )
        logger.info("T_C測定完了")

    async def _run_scoring(self) -> None:
        """スコア計算とMP/TP独立性分析。"""
        scorer = Scorer(self.config, self.db)
        scorer.compute_all_profiles(self.run_id)
        self._correlation = scorer.compute_mp_tp_correlation(self.run_id)
        logger.info("スコア計算完了")

    async def _run_routing(self) -> Dict[str, Dict[str, str]]:
        """全ドメインのルーティングを実行する。"""
        router = Router(self.config, self.db)
        recommendations: Dict[str, Dict[str, str]] = {}
        self._routing_results: Dict[str, DomainRoutingResult] = {}

        for domain_name in self.config.domains.domains:
            result = router.recommend(domain_name, self.run_id)
            self._routing_results[domain_name] = result
            self.db.save_routing_result(self.run_id, domain_name, result)
            recommendations[domain_name] = {
                phase: pr.recommended.model_id
                for phase, pr in result.phase_results.items()
                if pr.recommended.model_id
            }

        logger.info("ルーティング完了")
        return recommendations

    async def _run_report(self, report_path: str) -> None:
        """Markdown レポートを生成する。"""
        report = ReportGenerator(self.config, self.db)
        routing = getattr(self, "_routing_results", None)
        correlation = getattr(self, "_correlation", None)
        report.generate(
            self.run_id,
            report_path,
            routing_results=routing,
            correlation=correlation,
        )
        logger.info("レポート出力完了: %s", report_path)

    # ------------------------------------------------------------------
    # ドメイン初期化・empirical更新
    # ------------------------------------------------------------------

    async def run_domain_init(self, domain_name: str, description: str) -> None:
        """domain_initializer.py を呼び出して新ドメインの推奨プロファイルを生成する。"""
        self._load_env(self.config_dir)
        loader = ConfigLoader(config_dir=self.config_dir)
        self.config = loader.load()

        # 最初の enabled モデルのクライアントを使用（1コールのみ）
        enabled = self.config.get_enabled_models()
        if not enabled:
            raise RuntimeError("enabled なモデルがありません")

        first_model = enabled[0]
        client = create_client(first_model, self.config.settings)

        initializer = DomainInitializer(self.config, client)
        domain_config = await initializer.generate_profile(domain_name, description)
        initializer.write_to_yaml(domain_config)

    async def run_update_empirical(self, domain: str, results_path: str) -> None:
        """下流タスク実験結果から empirical プロファイルを更新する。"""
        self._load_env(self.config_dir)
        loader = ConfigLoader(config_dir=self.config_dir)
        self.config = loader.load()
        db = DBClient(self.config.settings.output.scores_db)

        update_empirical_from_results(
            config=self.config,
            db=db,
            domain=domain,
            results_path=results_path,
        )
        db.close()

    # ------------------------------------------------------------------
    # raw JSON 保存
    # ------------------------------------------------------------------

    def save_raw_response(
        self,
        axis: str,
        model_id: str,
        model_name: str,
        condition: str,
        character_id: Optional[str],
        question_id: Optional[str],
        subtest: Optional[str],
        request_messages: list,
        temperature: float,
        response: CompletionResponse,
        is_batch: bool,
        cost_usd: float,
    ) -> None:
        """APIレスポンスを raw JSON として保存する。"""
        settings = self.config.settings
        if not settings.output.save_raw:
            return

        file_key = f"{character_id or 'baseline'}_{question_id or 'none'}_{condition}"
        dir_path = Path(
            settings.output.raw_dir, self.run_id, axis, model_id
        )
        dir_path.mkdir(parents=True, exist_ok=True)
        file_path = dir_path / f"{file_key}.json"

        now = datetime.utcnow().isoformat() + "Z"
        data = {
            "meta": {
                "run_id": self.run_id,
                "axis": axis,
                "model_id": model_id,
                "model_name": model_name,
                "condition": condition,
                "character_id": character_id,
                "question_id": question_id,
                "subtest": subtest,
                "timestamp": now,
                "temperature": temperature,
            },
            "request": {
                "messages": request_messages,
                "model": model_name,
                "temperature": temperature,
            },
            "response": {
                "content": response.content,
                "raw_response": response.raw_response,
            },
            "usage": {
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "total_tokens": response.total_tokens,
            },
            "timing": {
                "latency_ms": response.latency_ms,
            },
            "cost": {
                "estimated_usd": cost_usd,
                "is_batch": is_batch,
            },
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # サマリー表示
    # ------------------------------------------------------------------

    def _print_summary(self, summary: RunSummary) -> None:
        duration_min = summary.total_duration_sec / 60
        logger.info("=" * 50)
        logger.info("完了: %s", summary.report_path)
        logger.info(
            "総コスト: $%.2f / 総時間: %.0fm %.0fs",
            summary.total_cost_usd,
            duration_min,
            summary.total_duration_sec % 60,
        )
        if summary.errors:
            logger.warning("エラー %d件:", len(summary.errors))
            for err in summary.errors:
                logger.warning("  - %s", err)
