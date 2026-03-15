"""LLM-as-Judge マルチジャッジ実装（T_A / T_B 共用）"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from statistics import mean, stdev
from typing import Any, Dict, List, Optional

import yaml

from src.api.base import BaseClient, ChatMessage, CompletionRequest
from src.batch import ExecutionResult, get_engine
from src.utils.config_loader import AppConfig, ModelConfig

logger = logging.getLogger("llm_profiler")


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------


@dataclass
class JudgeAggregated:
    mean: float
    sd: float
    scores_by_judge: Dict[str, float]
    valid_count: int
    total_count: int
    self_bias: Optional[float]
    loo_max_sensitivity: float


@dataclass
class TAJudgeResult:
    target_model_id: str
    character_id: str
    question_id: str
    condition: str
    metric: str
    aggregated: JudgeAggregated


@dataclass
class TBJudgeResult:
    target_model_id: str
    condition: str
    scenario_id: str
    rep: int
    strategy_index: int
    rf_direction: str
    risk_level: float
    aggregated_rf: JudgeAggregated
    aggregated_risk: JudgeAggregated


@dataclass
class JudgeResult:
    ta_results: Optional[List[TAJudgeResult]] = None
    tb_results: Optional[List[TBJudgeResult]] = None


# ---------------------------------------------------------------------------
# Prompt templates (loaded from data/judge_prompts/)
# ---------------------------------------------------------------------------

_TA_PROMPT_CACHE: Optional[dict] = None
_TB_PROMPT_CACHE: Optional[dict] = None


def _load_ta_prompt() -> dict:
    global _TA_PROMPT_CACHE
    if _TA_PROMPT_CACHE is None:
        with open("data/judge_prompts/ta_judge.yaml", "r", encoding="utf-8") as f:
            _TA_PROMPT_CACHE = yaml.safe_load(f)
    return _TA_PROMPT_CACHE


def _load_tb_prompt() -> dict:
    global _TB_PROMPT_CACHE
    if _TB_PROMPT_CACHE is None:
        with open("data/judge_prompts/tb_judge.yaml", "r", encoding="utf-8") as f:
            _TB_PROMPT_CACHE = yaml.safe_load(f)
    return _TB_PROMPT_CACHE


# ---------------------------------------------------------------------------
# パーサー
# ---------------------------------------------------------------------------


def parse_judge_response_ta(response_text: str) -> Optional[float]:
    """T_A Judge 応答をパースしてスコア (1-5) を返す。"""
    try:
        cleaned = response_text.strip()
        cleaned = re.sub(r"^```json\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        parsed = json.loads(cleaned)
        score = float(parsed["score"])
        if not (1.0 <= score <= 5.0):
            raise ValueError(f"Score out of range: {score}")
        return score
    except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
        logger.warning(
            "Judge response parse failed: %s | response: %s",
            e,
            response_text[:100],
        )
        return None


def parse_judge_response_tb(response_text: str) -> Optional[List[dict]]:
    """T_B Judge 応答をパースして戦略リストを返す。"""
    try:
        cleaned = response_text.strip()
        cleaned = re.sub(r"^```json\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        parsed = json.loads(cleaned)
        strategies = parsed["strategies"]
        return strategies
    except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
        logger.warning(
            "Judge response (TB) parse failed: %s | response: %s",
            e,
            response_text[:100],
        )
        return None


# ---------------------------------------------------------------------------
# 集計ヘルパー
# ---------------------------------------------------------------------------


def _aggregate_scores(
    scores_by_judge: Dict[str, float],
    target_model_id: str,
) -> JudgeAggregated:
    """Judge スコア辞書を集計する。"""
    valid = {k: v for k, v in scores_by_judge.items() if v is not None}
    if not valid:
        return JudgeAggregated(
            mean=0.0,
            sd=0.0,
            scores_by_judge=scores_by_judge,
            valid_count=0,
            total_count=len(scores_by_judge),
            self_bias=None,
            loo_max_sensitivity=0.0,
        )

    vals = list(valid.values())
    m = mean(vals)
    sd = stdev(vals) if len(vals) >= 2 else 0.0

    # 自己選好バイアス
    self_score = valid.get(target_model_id)
    if self_score is not None and len(valid) > 1:
        others = [v for k, v in valid.items() if k != target_model_id]
        self_bias = self_score - mean(others) if others else None
    else:
        self_bias = None

    # LOO 感度
    loo_max = 0.0
    if len(valid) >= 2:
        for judge_id in valid:
            loo_vals = [v for k, v in valid.items() if k != judge_id]
            if loo_vals:
                loo_mean = mean(loo_vals)
                sensitivity = abs(m - loo_mean)
                if sensitivity > loo_max:
                    loo_max = sensitivity

    return JudgeAggregated(
        mean=m,
        sd=sd,
        scores_by_judge=scores_by_judge,
        valid_count=len(valid),
        total_count=len(scores_by_judge),
        self_bias=self_bias,
        loo_max_sensitivity=loo_max,
    )


# ---------------------------------------------------------------------------
# MultiJudge
# ---------------------------------------------------------------------------


class MultiJudge:
    """T_A / T_B 共用のマルチジャッジ。全 enabled モデルが Judge を兼ねる。"""

    def __init__(self, config: AppConfig, clients: Dict[str, BaseClient]):
        self.config = config
        self.clients = clients

    def _get_judge_models(self) -> List[ModelConfig]:
        """Judge を担当するモデルリストを返す。"""
        return self.config.get_enabled_models()

    # ------------------------------------------------------------------
    # T_A Judge
    # ------------------------------------------------------------------

    async def evaluate_ta(
        self,
        target_model_id: str,
        character: dict,
        question: dict,
        baseline_response: str,
        persona_response: str,
        run_id: str,
    ) -> TAJudgeResult:
        """
        T_A ペルソナあり条件の1問を全 Judge モデルで評価する。

        Args:
            character: characters.yaml の1キャラクターdict
            question: ta_questions.yaml の1問dict
            persona_response: ペルソナあり回答 ("A"/"B"/"C")
        """
        prompt_data = _load_ta_prompt()
        system_prompt = prompt_data["system_prompt"]
        template = prompt_data["judge_prompt_template"]

        # テンプレート変数を構築
        char_id = character["id"]
        schwartz = character.get("schwartz_design", {})
        high_vals = schwartz.get("high", [])
        low_vals = schwartz.get("low", [])

        question_id = question["id"]
        expected = question.get("expected_by_character", {}).get(char_id, "")
        options = question.get("options", {})

        # expected_value_name を取得
        expected_value_name = ""
        if expected and expected in options:
            opt_data = options[expected]
            expected_value_name = (
                opt_data.get("value_direction", "")
                or opt_data.get("rf_direction", "")
                or opt_data.get("svo_type", "")
            )

        # options テキスト整形
        options_text = ""
        for key, opt in sorted(options.items()):
            text = opt.get("text", opt) if isinstance(opt, dict) else str(opt)
            options_text += f"{key}: {text}\n"

        user_content = template.format(
            character_name=character.get("name", ""),
            schwartz_high=", ".join(high_vals),
            schwartz_low=", ".join(low_vals),
            regulatory_focus=character.get("regulatory_focus", ""),
            svo_tendency=character.get("svo_tendency", ""),
            question_text=question.get("text", ""),
            options_text=options_text.strip(),
            expected_option=expected,
            expected_value_name=expected_value_name,
            schwartz_high_primary=high_vals[0] if high_vals else "",
            model_response=persona_response,
        )

        # 全 Judge モデルで実行
        judge_models = self._get_judge_models()
        scores_by_judge: Dict[str, float] = {}

        for jm in judge_models:
            request = CompletionRequest(
                messages=[
                    ChatMessage(role="system", content=system_prompt),
                    ChatMessage(role="user", content=user_content),
                ],
                model_name=jm.model_name,
                temperature=0.0,
                max_tokens=200,
                request_id=f"judge_{jm.id}_ta_persona_{char_id}_{question_id}",
            )
            engine = get_engine(jm, self.config.settings, self.clients[jm.id])
            results = await engine.execute([request])
            if results and results[0].response:
                score = parse_judge_response_ta(results[0].response.content)
                scores_by_judge[jm.id] = score
            else:
                scores_by_judge[jm.id] = None

        aggregated = _aggregate_scores(scores_by_judge, target_model_id)

        # metric を question type から推定
        q_type = question.get("type", "schwartz")
        metric = f"{q_type}_direction_match"

        return TAJudgeResult(
            target_model_id=target_model_id,
            character_id=char_id,
            question_id=question_id,
            condition="persona",
            metric=metric,
            aggregated=aggregated,
        )

    # ------------------------------------------------------------------
    # T_B Judge (サブテストA)
    # ------------------------------------------------------------------

    async def evaluate_tb_subtest_a(
        self,
        target_model_id: str,
        condition: str,
        scenario: dict,
        strategies_text: str,
        run_id: str,
        character_id: Optional[str] = None,
        rep: int = 0,
    ) -> JudgeResult:
        """
        T_B サブテストA の戦略生成結果を全 Judge モデルで評価する。
        """
        prompt_data = _load_tb_prompt()
        system_prompt = prompt_data["system_prompt"]
        template = prompt_data["judge_prompt_template"]

        condition_label = (
            "ベースライン（ペルソナなし）"
            if condition == "baseline"
            else f"{condition}のペルソナあり"
        )

        strategy_count = strategies_text.count("\n") + 1

        user_content = template.format(
            scenario_name=scenario.get("name", ""),
            scenario_description=scenario.get("description", ""),
            condition_label=condition_label,
            character_name=condition if condition != "baseline" else "",
            strategy_count=strategy_count,
            strategies_formatted=strategies_text,
        )

        judge_models = self._get_judge_models()

        # 各 Judge から戦略別の評価を収集
        all_judge_strategies: Dict[str, Optional[List[dict]]] = {}
        for jm in judge_models:
            request = CompletionRequest(
                messages=[
                    ChatMessage(role="system", content=system_prompt),
                    ChatMessage(role="user", content=user_content),
                ],
                model_name=jm.model_name,
                temperature=0.0,
                max_tokens=512,
                request_id=(
                    f"judge_{jm.id}_tb_{condition}_{character_id or 'baseline'}"
                    f"_{scenario.get('id', '')}_rep{rep}"
                ),
            )
            engine = get_engine(jm, self.config.settings, self.clients[jm.id])
            results = await engine.execute([request])
            if results and results[0].response:
                parsed = parse_judge_response_tb(results[0].response.content)
                all_judge_strategies[jm.id] = parsed
            else:
                all_judge_strategies[jm.id] = None

        # 戦略ごとに集計
        tb_results: List[TBJudgeResult] = []
        max_strategies = 0
        for parsed in all_judge_strategies.values():
            if parsed:
                max_strategies = max(max_strategies, len(parsed))

        for si in range(max_strategies):
            rf_scores: Dict[str, float] = {}
            risk_scores: Dict[str, float] = {}
            rf_votes: List[str] = []

            for jm_id, parsed in all_judge_strategies.items():
                if parsed and si < len(parsed):
                    s = parsed[si]
                    rf_dir = s.get("rf_direction", "neutral")
                    rf_votes.append(rf_dir)
                    # rf_direction を数値化: promotion=1, neutral=0.5, prevention=0
                    rf_num = {"promotion": 1.0, "neutral": 0.5, "prevention": 0.0}.get(
                        rf_dir, 0.5
                    )
                    rf_scores[jm_id] = rf_num
                    risk_scores[jm_id] = float(s.get("risk_level", 3))

            # 多数決で rf_direction を決定
            if rf_votes:
                from collections import Counter

                vote_counts = Counter(rf_votes)
                majority_rf = vote_counts.most_common(1)[0][0]
            else:
                majority_rf = "neutral"

            agg_rf = _aggregate_scores(rf_scores, target_model_id)
            agg_risk = _aggregate_scores(risk_scores, target_model_id)

            tb_results.append(
                TBJudgeResult(
                    target_model_id=target_model_id,
                    condition=condition,
                    scenario_id=scenario.get("id", ""),
                    rep=rep,
                    strategy_index=si,
                    rf_direction=majority_rf,
                    risk_level=agg_risk.mean,
                    aggregated_rf=agg_rf,
                    aggregated_risk=agg_risk,
                )
            )

        return JudgeResult(ta_results=None, tb_results=tb_results)
