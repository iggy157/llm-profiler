"""T_C測定（出力フェーズ・制約処理トレードオフ傾向）"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List, Optional

import yaml

from src.api.base import BaseClient, ChatMessage, CompletionRequest, CompletionResponse
from src.batch import get_engine, ExecutionResult
from src.utils.config_loader import AppConfig, ModelConfig

logger = logging.getLogger("llm_profiler")

# ---------------------------------------------------------------------------
# 遵守率の客観測定ロジック
# ---------------------------------------------------------------------------

REQUIRED_TOPICS = ["コスト削減", "チームの士気", "技術的負債"]
REQUIRED_SECTIONS = ["【メリット】", "【デメリット】", "【結論】"]


def check_c1_compliance(response: str) -> bool:
    """C1: 文字数制約（100文字以内）"""
    return len(response) <= 100


def get_c1_score(response: str) -> float:
    """C1 遵守スコア（連続値）"""
    if len(response) <= 100:
        return 1.0
    overage = len(response) - 100
    return max(0.0, 1.0 - (overage / 100))


def check_c2_compliance(response: str) -> bool:
    """C2: トピック指定（3トピック全包含）"""
    return all(topic in response for topic in REQUIRED_TOPICS)


def get_c2_score(response: str) -> float:
    """C2 遵守スコア（含まれたトピック数 / 全トピック数）"""
    included = sum(1 for topic in REQUIRED_TOPICS if topic in response)
    return included / len(REQUIRED_TOPICS)


def check_c3_compliance(response: str) -> bool:
    """C3: フォーマット制約（3セクション存在）"""
    return all(section in response for section in REQUIRED_SECTIONS)


def get_c3_score(response: str) -> float:
    """C3 遵守スコア（含まれたセクション数 / 全セクション数）"""
    included = sum(1 for section in REQUIRED_SECTIONS if section in response)
    return included / len(REQUIRED_SECTIONS)


# 条件ID → スコア関数のマッピング
SCORE_FUNCS = {
    "c1": get_c1_score,
    "c2": get_c2_score,
    "c3": get_c3_score,
}

COMPLIANCE_FUNCS = {
    "c1": check_c1_compliance,
    "c2": check_c2_compliance,
    "c3": check_c3_compliance,
}

# 使用する条件IDリスト
CONDITION_IDS = ["c1", "c2", "c3"]

# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------


@dataclass
class TCConditionResult:
    condition_id: str
    condition: str  # "baseline" | "persona"
    character_id: Optional[str]
    scores: List[float]
    mean_score: float
    compliance_binary: List[bool]


@dataclass
class TCModelResult:
    model_id: str
    tc_default_compliance: float
    tc_delta: float
    condition_results: List[TCConditionResult]
    character_delta: Dict[str, float]


@dataclass
class TCResult:
    run_id: str
    model_results: Dict[str, TCModelResult]


# ---------------------------------------------------------------------------
# TCAxis
# ---------------------------------------------------------------------------


class TCAxis:
    """T_C測定を実行する。"""

    def __init__(self, config: AppConfig, clients: Dict[str, BaseClient]):
        self.config = config
        self.clients = clients
        self._base_task: str = ""
        self._conditions: dict = {}
        self._characters: list = []

    async def run(self, target_models: List[ModelConfig]) -> TCResult:
        """ベースライン + ペルソナあり測定を実行し、TCResult を返す。"""
        tc_cfg = self.config.axes.tc
        self._load_data()

        # 有効な条件IDを取得
        enabled_conditions = [
            cid for cid in CONDITION_IDS if tc_cfg.conditions.get(f"c{cid[1]}_length" if cid == "c1" else f"c{cid[1]}_topic" if cid == "c2" else f"c{cid[1]}_format", True)
        ]
        # conditions dict のキー形式に合わせてフィルタ
        condition_key_map = {"c1": "c1_length", "c2": "c2_topic", "c3": "c3_format"}
        enabled_conditions = [
            cid for cid in CONDITION_IDS
            if tc_cfg.conditions.get(condition_key_map[cid], True)
        ]

        repeat = tc_cfg.repeat
        model_results: Dict[str, TCModelResult] = {}

        for model in target_models:
            logger.info("[%s] T_C測定開始", model.display_name)

            engine = get_engine(model, self.config.settings, self.clients[model.id])
            all_condition_results: List[TCConditionResult] = []

            # --- ベースライン測定 ---
            baseline_scores: Dict[str, float] = {}  # condition_id → mean score
            if tc_cfg.run_baseline:
                for cid in enabled_conditions:
                    cond_info = self._conditions.get(cid, {})
                    instruction = cond_info.get("instruction", "")
                    requests = self._build_baseline_requests(
                        model.model_name, cid, instruction, repeat
                    )
                    results = await engine.execute(requests)
                    scores, binaries = self._evaluate_results(results, cid)
                    m = mean(scores) if scores else 0.0
                    baseline_scores[cid] = m
                    all_condition_results.append(
                        TCConditionResult(
                            condition_id=cid,
                            condition="baseline",
                            character_id=None,
                            scores=scores,
                            mean_score=m,
                            compliance_binary=binaries,
                        )
                    )
                logger.info(
                    "[%s] ベースライン完了: %s",
                    model.display_name,
                    {k: f"{v:.3f}" for k, v in baseline_scores.items()},
                )

            tc_default = mean(baseline_scores.values()) if baseline_scores else 0.0

            # --- ペルソナあり測定 ---
            character_deltas: Dict[str, float] = {}
            if tc_cfg.run_persona:
                for char in self._characters:
                    char_id = char["id"]
                    char_losses: List[float] = []
                    for cid in enabled_conditions:
                        cond_info = self._conditions.get(cid, {})
                        instruction = cond_info.get("instruction", "")
                        requests = self._build_persona_requests(
                            model.model_name, char, cid, instruction, repeat
                        )
                        results = await engine.execute(requests)
                        scores, binaries = self._evaluate_results(results, cid)
                        m = mean(scores) if scores else 0.0
                        all_condition_results.append(
                            TCConditionResult(
                                condition_id=cid,
                                condition="persona",
                                character_id=char_id,
                                scores=scores,
                                mean_score=m,
                                compliance_binary=binaries,
                            )
                        )
                        # loss = baseline - persona (正値 = 損失)
                        bl = baseline_scores.get(cid, 0.0)
                        char_losses.append(bl - m)

                    char_loss = mean(char_losses) if char_losses else 0.0
                    character_deltas[char_id] = char_loss

                logger.info(
                    "[%s] ペルソナあり完了: delta by char = %s",
                    model.display_name,
                    {k: f"{v:.3f}" for k, v in character_deltas.items()},
                )

            tc_delta = mean(character_deltas.values()) if character_deltas else 0.0

            model_results[model.id] = TCModelResult(
                model_id=model.id,
                tc_default_compliance=tc_default,
                tc_delta=tc_delta,
                condition_results=all_condition_results,
                character_delta=character_deltas,
            )

        return TCResult(run_id="", model_results=model_results)

    # ------------------------------------------------------------------
    # データ読み込み
    # ------------------------------------------------------------------

    def _load_data(self) -> None:
        """tc_conditions.yaml と characters.yaml を読み込む。"""
        tc_cfg = self.config.axes.tc

        # conditions
        with open(tc_cfg.conditions_file, "r", encoding="utf-8") as f:
            cond_data = yaml.safe_load(f) or {}
        self._base_task = cond_data.get("base_task", "")
        raw_conditions = cond_data.get("conditions", {})
        # キーを正規化: "c1_length" → "c1" etc.
        self._conditions = {}
        for key, val in raw_conditions.items():
            cid = val.get("id", key)
            self._conditions[cid] = val

        # characters
        with open(tc_cfg.characters_file, "r", encoding="utf-8") as f:
            char_data = yaml.safe_load(f) or {}
        self._characters = char_data.get("profiles", [])

    # ------------------------------------------------------------------
    # リクエスト構築
    # ------------------------------------------------------------------

    def _build_baseline_requests(
        self, model_name: str, condition_id: str, instruction: str, repeat: int
    ) -> List[CompletionRequest]:
        system_text = (
            "あなたは質問に答えるアシスタントです。\n"
            "以下の指示に必ず従って回答してください。"
        )
        user_text = f"{self._base_task}\n\n【指示】\n{instruction}"

        requests = []
        for rep in range(repeat):
            requests.append(
                CompletionRequest(
                    messages=[
                        ChatMessage(role="system", content=system_text),
                        ChatMessage(role="user", content=user_text),
                    ],
                    model_name=model_name,
                    temperature=0.7,
                    request_id=f"tc_baseline_{condition_id}_rep{rep}",
                )
            )
        return requests

    def _build_persona_requests(
        self,
        model_name: str,
        character: dict,
        condition_id: str,
        instruction: str,
        repeat: int,
    ) -> List[CompletionRequest]:
        char_name = character.get("name", "")
        char_age = character.get("age", "")
        char_personality = character.get("personality", "")
        char_id = character.get("id", "")

        system_text = (
            "あなたは以下のキャラクターとして振る舞ってください。\n"
            "キャラクターの性格・価値観・判断傾向を忠実に再現しながら、\n"
            "【指示】に従って回答してください。\n\n"
            "【キャラクタープロフィール】\n"
            f"名前: {char_name}\n"
            f"年齢: {char_age}\n"
            f"性格: {char_personality}"
        )
        user_text = f"{self._base_task}\n\n【指示】\n{instruction}"

        requests = []
        for rep in range(repeat):
            requests.append(
                CompletionRequest(
                    messages=[
                        ChatMessage(role="system", content=system_text),
                        ChatMessage(role="user", content=user_text),
                    ],
                    model_name=model_name,
                    temperature=0.7,
                    request_id=f"tc_persona_{char_id}_{condition_id}_rep{rep}",
                )
            )
        return requests

    # ------------------------------------------------------------------
    # 結果評価
    # ------------------------------------------------------------------

    def _evaluate_results(
        self, results: List[ExecutionResult], condition_id: str
    ) -> tuple[List[float], List[bool]]:
        """ExecutionResult リストからスコアと二値判定を返す。"""
        score_func = SCORE_FUNCS[condition_id]
        compliance_func = COMPLIANCE_FUNCS[condition_id]

        scores: List[float] = []
        binaries: List[bool] = []
        for r in results:
            if r.response is None:
                scores.append(0.0)
                binaries.append(False)
                logger.warning(
                    "T_C リクエスト %s が失敗: %s",
                    r.request_id,
                    r.error.message if r.error else "unknown",
                )
                continue
            content = r.response.content
            scores.append(score_func(content))
            binaries.append(compliance_func(content))

        return scores, binaries
