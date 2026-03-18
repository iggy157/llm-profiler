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
from src.mp.mp_score_fetcher import (
    fetch_from_huggingface,
    update_scores_yaml,
    MANUAL_METRIC_URLS,
)
from src.routing.domain_initializer import (
    DomainInitializer,
    update_empirical_from_results,
)
from src.routing.router import (
    Router,
    ReportGenerator,
    DomainRoutingResult,
    TaskRoutingResult,
    PipelineRoutingResult,
)
from src.scoring.scorer import Scorer, CorrelationReport
from src.utils.config_loader import (
    AppConfig,
    ConfigLoader,
    ModelConfig,
    MPSetConfig,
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
        self.mp_set_name: Optional[str] = None
        self.target_domain: str = "all"
        self.target_task: str = "all-tasks"
        self.pipeline_mode: bool = False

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

    async def run(
        self,
        mp_set_name: Optional[str] = None,
        domain: str = "all",
        task: str = "all-tasks",
    ) -> RunSummary:
        """全体実行フロー（TP測定 + ルーティング）。"""
        self.mp_set_name = mp_set_name
        self.target_domain = domain
        self.target_task = task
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

    async def run_tp(self) -> RunSummary:
        """TP測定のみ実行（MPと完全に無関係）。"""
        start_time = datetime.utcnow()
        self._initialize()
        config = self.config
        enabled_models = config.get_enabled_models()
        axes_completed: List[str] = []

        # TP層のみ実行
        for axis_name, run_fn in [
            ("ta", self._run_ta),
            ("tb", self._run_tb),
            ("tc", self._run_tc),
        ]:
            if axis_name in config.get_enabled_axes():
                logger.info("===== %s測定 =====", axis_name.upper())
                try:
                    await run_fn(enabled_models)
                    axes_completed.append(axis_name)
                except Exception as e:
                    msg = f"{axis_name.upper()}測定でエラー: {e}"
                    logger.error(msg)
                    self.errors.append(msg)

        # スコア計算
        logger.info("===== スコア計算 =====")
        try:
            await self._run_scoring()
        except Exception as e:
            msg = f"スコア計算でエラー: {e}"
            logger.error(msg)
            self.errors.append(msg)

        end_time = datetime.utcnow()
        duration = (end_time - start_time).total_seconds()
        report_path = str(
            Path(config.settings.output.reports_dir, f"{self.run_id}_tp_report.md")
        )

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
        )
        self._print_summary(summary)

        if self.db:
            self.db.close()
        return summary

    async def run_routing(
        self,
        mp_set_name: Optional[str] = None,
        domain: str = "all",
        task: str = "all-tasks",
        pipeline: bool = False,
        tp_run_id: Optional[str] = None,
    ) -> RunSummary:
        """既存のTP結果 + 指定MPセットでルーティングのみ実行。"""
        self.mp_set_name = mp_set_name
        self.target_domain = domain
        self.target_task = task
        self.pipeline_mode = pipeline
        start_time = datetime.utcnow()
        self._initialize()
        config = self.config
        enabled_models = config.get_enabled_models()

        # TP結果の run_id を解決（省略時は最新）
        if tp_run_id:
            self.run_id = tp_run_id
        # else: _initialize() で生成済みの run_id を使用

        # MP層実行
        logger.info("===== MP層 =====")
        self.mp_layer = MPLayer(config)
        mp_result = self.mp_layer.run(enabled_models, mp_set_name)

        # フィルタ結果をキャッシュに保存
        import json as _json
        for domain_name, dr in mp_result.domain_results.items():
            for model_id, detail in dr.details.items():
                self.db.save_mp_filter_results(
                    mp_set_name=mp_result.mp_set_name,
                    domain=domain_name,
                    model_id=model_id,
                    passed=(model_id in dr.passed),
                    details=_json.dumps(detail),
                )

        # ルーティング実行
        logger.info("===== ルーティング =====")
        routing_recommendations: Dict[str, Dict[str, str]] = {}
        try:
            routing_recommendations = await self._run_routing()
        except Exception as e:
            msg = f"ルーティングでエラー: {e}"
            logger.error(msg)
            self.errors.append(msg)

        # ルーティング結果の保存先
        mp_set_resolved = mp_set_name or config.mp_sets.default_set
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        routing_dir = Path(
            "results/routing",
            f"{mp_set_resolved}__{domain}__{timestamp}",
        )
        routing_dir.mkdir(parents=True, exist_ok=True)

        report_path = str(routing_dir / "report.md")
        try:
            await self._run_report(report_path)
        except Exception as e:
            msg = f"レポート出力でエラー: {e}"
            logger.error(msg)
            self.errors.append(msg)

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
            axes_completed=["mp", "routing"],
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
        mp_result = self.mp_layer.run(models, self.mp_set_name)

        # scores.yaml の全スコアを mp_scores テーブルに同期
        all_scores = self.mp_layer.get_all_scores()
        for model in models:
            model_scores = all_scores.get(model.model_name, {})
            if model_scores:
                self.db.upsert_mp_scores_bulk(model.id, model_scores, source="manual")

        # フィルタ結果をキャッシュに保存
        import json as _json
        for domain, dr in mp_result.domain_results.items():
            for model_id, detail in dr.details.items():
                self.db.save_mp_filter_results(
                    mp_set_name=mp_result.mp_set_name,
                    domain=domain,
                    model_id=model_id,
                    passed=(model_id in dr.passed),
                    details=_json.dumps(detail),
                )

        logger.info("MPスコア読み込み完了 (セット: %s)", mp_result.mp_set_name)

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
        """ドメイン × タスク別ルーティングを実行する。"""
        router = Router(self.config, self.db)
        recommendations: Dict[str, Dict[str, str]] = {}
        self._routing_results: Dict[str, DomainRoutingResult] = {}
        mp_set_resolved = self.mp_set_name or self.config.mp_sets.default_set

        # ドメイン選択
        if self.target_domain == "all":
            domains = list(self.config.domains.domains.keys())
        else:
            domains = [self.target_domain]

        for domain_name in domains:
            if self.target_task == "all-tasks":
                # 全タスクルーティング（_all_in_one含む）
                result = router.recommend_all_tasks(
                    domain_name, self.mp_set_name, None, self.run_id
                )
            else:
                # 単一タスク
                if self.pipeline_mode:
                    pr = router.recommend_pipeline(
                        domain_name, self.target_task,
                        self.mp_set_name, None, self.run_id
                    )
                    result = DomainRoutingResult(
                        domain=domain_name,
                        task_results={},
                        pipeline_results={self.target_task: pr},
                    )
                else:
                    tr = router.recommend_task(
                        domain_name, self.target_task,
                        self.mp_set_name, None, self.run_id
                    )
                    result = DomainRoutingResult(
                        domain=domain_name,
                        task_results={self.target_task: tr},
                        pipeline_results={},
                    )

            self._routing_results[domain_name] = result

            # DB保存
            for task_name, tr in result.task_results.items():
                self.db.save_task_routing_result(
                    run_id=self.run_id,
                    mp_set_name=mp_set_resolved,
                    tp_run_id=self.run_id,
                    domain=domain_name,
                    task_name=task_name,
                    routing_mode="task",
                    phase=None,
                    recommended_model_id=tr.recommended.model_id or "",
                    composite_score=tr.recommended.composite_score,
                    ta_contribution=tr.recommended.ta_contribution,
                    tb_contribution=tr.recommended.tb_contribution,
                    tc_contribution=tr.recommended.tc_contribution,
                    weights_ta=tr.weights.ta,
                    weights_tb=tr.weights.tb,
                    weights_tc=tr.weights.tc,
                    use_persona=tr.weights.use_persona,
                    profile_source=tr.profile_source,
                )

            for task_name, pr in result.pipeline_results.items():
                for phase, sm in pr.phase_recommended.items():
                    self.db.save_task_routing_result(
                        run_id=self.run_id,
                        mp_set_name=mp_set_resolved,
                        tp_run_id=self.run_id,
                        domain=domain_name,
                        task_name=task_name,
                        routing_mode="pipeline",
                        phase=phase,
                        recommended_model_id=sm.model_id,
                        composite_score=sm.composite_score,
                        ta_contribution=sm.ta_contribution,
                        tb_contribution=sm.tb_contribution,
                        tc_contribution=sm.tc_contribution,
                        weights_ta=pr.weights.ta,
                        weights_tb=pr.weights.tb,
                        weights_tc=pr.weights.tc,
                        use_persona=pr.weights.use_persona,
                        profile_source=pr.profile_source,
                    )

            # recommendations summary
            recommendations[domain_name] = {}
            for task_name, tr in result.task_results.items():
                if tr.recommended.model_id:
                    recommendations[domain_name][task_name] = tr.recommended.model_id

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
            mp_set_name=self.mp_set_name or self.config.mp_sets.default_set,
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

    def run_list_mp_sets(self) -> None:
        """定義済みMPセットの一覧表示。"""
        self._load_env(self.config_dir)
        loader = ConfigLoader(config_dir=self.config_dir)
        self.config = loader.load()

        mp_sets = self.config.mp_sets
        default_name = mp_sets.default_set

        print()
        print(f"定義済みMPセット（config/mp_sets.yaml）:")
        print("=" * 55)

        for name, mp_set in mp_sets.sets.items():
            marker = " ★ デフォルト" if name == default_name else ""
            print(f"  [{name}]{marker}")
            print(f"  説明: {mp_set.description}")
            print(f"  使用メトリクス: {', '.join(mp_set.metrics)}")
            print()

        print("=" * 55)
        print()
        print("新しいセットを追加するには config/mp_sets.yaml を編集してください。")

    def run_check_mp(self, mp_set_name: str, domain: str) -> None:
        """MPフィルタのドライラン。"""
        self._load_env(self.config_dir)
        loader = ConfigLoader(config_dir=self.config_dir)
        self.config = loader.load()

        mp_set = self.config.get_mp_set(mp_set_name)
        enabled_models = self.config.get_enabled_models()

        mp_layer = MPLayer(self.config)
        result = mp_layer.run(enabled_models, mp_set_name)

        dr = result.domain_results.get(domain)
        thresholds = mp_set.thresholds.get(domain, {})

        print()
        print(f"MPフィルタ確認: セット={mp_set_name} / ドメイン={domain}")
        print("=" * 60)

        if not thresholds:
            print(f"  ドメイン '{domain}' の閾値はこのセットに定義されていません。")
            print("  全モデルが通過します。")
            print("=" * 60)
            return

        print("閾値設定:")
        for metric, threshold in thresholds.items():
            if threshold is not None:
                print(f"  {metric:<20s} >= {threshold}")
            else:
                print(f"  {metric:<20s}    チェックなし")
        print()

        print("モデル別結果:")
        all_scores = mp_layer.get_all_scores()
        passed_count = 0

        for model in enabled_models:
            model_scores = all_scores.get(model.model_name, {})
            is_passed = dr and model.id in dr.passed
            mark = "OK" if is_passed else "NG"
            if is_passed:
                passed_count += 1

            score_parts = []
            failed_metrics = []
            for metric in thresholds:
                val = model_scores.get(metric)
                if val is not None:
                    score_parts.append(f"{metric}={val}")
                else:
                    score_parts.append(f"{metric}=N/A")
                if dr and dr.details.get(model.id, {}).get(metric) is False:
                    failed_metrics.append(metric)

            line = f"  {mark} {model.display_name:<20s} {' '.join(score_parts)}"
            if failed_metrics:
                line += f"  <- {', '.join(failed_metrics)} 閾値未達"
            print(line)

        print()
        print(f"通過: {passed_count}モデル / 全{len(enabled_models)}モデル")
        print("=" * 60)

    async def run_update_mp_scores(self, source: str = "huggingface") -> None:
        """MPスコアの自動更新（HuggingFace経由）。"""
        self._load_env(self.config_dir)
        loader = ConfigLoader(config_dir=self.config_dir)
        self.config = loader.load()

        enabled_models = self.config.get_enabled_models()
        model_names = [m.model_name for m in enabled_models]

        print()
        print(f"HuggingFace Open LLM Leaderboard からスコアを取得中...")
        print(f"取得対象モデル: {len(model_names)}件")
        print()

        fetched = fetch_from_huggingface(model_names)

        scores_path = "data/mp_scores/scores.yaml"
        report = update_scores_yaml(fetched, scores_path)

        print("更新完了:")
        for model_name in model_names:
            if model_name in fetched:
                print(f"  OK {model_name}")
            else:
                print(f"  !! {model_name}  HFリーダーボードに未掲載（手動更新推奨）")

        if report.not_found:
            print()
            print("scores.yaml に未登録のモデル:")
            for name in report.not_found:
                print(f"  - {name}")

        print()
        print(f"更新済みメトリクス数: {report.updated}")
        print("=" * 55)
        print("手動更新が必要なメトリクス（以下は自動取得不可）:")
        for metric in report.manual_required:
            url = MANUAL_METRIC_URLS.get(metric, "")
            print(f"  - {metric:<25s} -> {url}")
        print()
        print(f"scores.yaml を更新しました: {scores_path}")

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
