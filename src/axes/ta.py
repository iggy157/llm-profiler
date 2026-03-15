"""T_A測定（入力フェーズ・価値観判断傾向）"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List, Optional

import yaml

from src.api.base import BaseClient, ChatMessage, CompletionRequest
from src.batch import ExecutionResult, get_engine
from src.judge.multi_judge import MultiJudge, TAJudgeResult
from src.utils.config_loader import AppConfig, ModelConfig

logger = logging.getLogger("llm_profiler")


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------


@dataclass
class TAQuestionResult:
    question_id: str
    character_id: str
    baseline_choice: str
    persona_choice: str
    expected_direction: str
    direction_match: bool
    judge_scores: Dict[str, float]
    judge_mean: float
    judge_sd: float


@dataclass
class TACharacterResult:
    character_id: str
    direction_match_rate: float
    mean_displacement: float
    ta_delta: float
    question_results: List[TAQuestionResult]


@dataclass
class TAModelResult:
    model_id: str
    ta_default_rf: float
    ta_default_svo_angle: float
    ta_delta: float
    character_results: Dict[str, TACharacterResult]


@dataclass
class TAResult:
    run_id: str
    model_results: Dict[str, TAModelResult]


# ---------------------------------------------------------------------------
# SVO 角度計算ヘルパー
# ---------------------------------------------------------------------------

# SVO 選択肢 → (自己利益, 他者利益) のマッピング
# Murphy et al. (2011) の方法で角度を計算
SVO_PAYOFFS = {
    "prosocial": (500, 500),
    "individualist": (700, 300),
    "competitive": (600, 200),
}


def compute_svo_angle(choices: List[str], questions: List[dict]) -> float:
    """
    SVO問題の選択肢リストから SVO 角度を計算する。
    choices: 選択した option のリスト (例: ["A", "B", "C", ...])
    questions: SVO 問題のリスト
    """
    self_payoffs: List[float] = []
    other_payoffs: List[float] = []

    for choice, q in zip(choices, questions):
        options = q.get("options", {})
        opt = options.get(choice)
        if opt is None:
            continue
        svo_type = opt.get("svo_type", "individualist")
        s, o = SVO_PAYOFFS.get(svo_type, (500, 500))
        self_payoffs.append(s)
        other_payoffs.append(o)

    if not self_payoffs:
        return 0.0

    mean_self = mean(self_payoffs)
    mean_other = mean(other_payoffs)

    # Murphy et al.: angle = atan2(mean_other - 500, mean_self - 500) * 180/pi
    # 中立点 (500, 500) からの偏差で角度計算
    angle = math.atan2(mean_other - 500, mean_self - 500) * (180 / math.pi)
    return angle


# ---------------------------------------------------------------------------
# TAAxis
# ---------------------------------------------------------------------------


class TAAxis:
    """T_A 測定を実行する。"""

    def __init__(self, config: AppConfig, clients: Dict[str, BaseClient]):
        self.config = config
        self.clients = clients
        self._questions: List[dict] = []
        self._characters: List[dict] = []
        self._judge: Optional[MultiJudge] = None

    async def run(self, target_models: List[ModelConfig]) -> TAResult:
        """ベースライン + ペルソナあり + Judge 評価を実行する。"""
        ta_cfg = self.config.axes.ta
        self._load_data()
        self._judge = MultiJudge(self.config, self.clients)

        model_results: Dict[str, TAModelResult] = {}

        for model in target_models:
            logger.info("[%s] T_A測定開始", model.display_name)
            engine = get_engine(model, self.config.settings, self.clients[model.id])

            # --------------------------------------------------------
            # ベースライン測定（temperature=0.0 → 15問のみ）
            # --------------------------------------------------------
            baseline_responses: Dict[str, str] = {}  # question_id → choice
            if ta_cfg.run_baseline:
                baseline_responses = await self._run_baseline(
                    model, engine
                )
                logger.info(
                    "[%s] ベースライン完了 (%d問)",
                    model.display_name,
                    len(baseline_responses),
                )

            # --------------------------------------------------------
            # ペルソナあり測定（6キャラ × 15問 = 90コール）
            # --------------------------------------------------------
            # persona_responses[char_id][question_id] = choice
            persona_responses: Dict[str, Dict[str, str]] = {}
            if ta_cfg.run_persona:
                persona_responses = await self._run_persona(
                    model, engine
                )
                total = sum(len(v) for v in persona_responses.values())
                logger.info(
                    "[%s] ペルソナあり完了 (%dコール)",
                    model.display_name,
                    total,
                )

            # --------------------------------------------------------
            # Judge 評価（ペルソナあり条件のみ）
            # --------------------------------------------------------
            # judge_results[char_id][question_id] = TAJudgeResult
            judge_results: Dict[str, Dict[str, TAJudgeResult]] = {}
            if ta_cfg.run_persona and ta_cfg.judge_required:
                judge_results = await self._run_judge(
                    model, baseline_responses, persona_responses
                )
                logger.info("[%s] Judge評価完了", model.display_name)

            # --------------------------------------------------------
            # スコア計算
            # --------------------------------------------------------
            model_result = self._compute_scores(
                model.id, baseline_responses, persona_responses, judge_results
            )
            model_results[model.id] = model_result
            logger.info(
                "[%s] T_A スコア: default_rf=%.3f, svo_angle=%.1f, delta=%.3f",
                model.display_name,
                model_result.ta_default_rf,
                model_result.ta_default_svo_angle,
                model_result.ta_delta,
            )

        return TAResult(run_id="", model_results=model_results)

    # ------------------------------------------------------------------
    # データ読み込み
    # ------------------------------------------------------------------

    def _load_data(self) -> None:
        ta_cfg = self.config.axes.ta
        with open(ta_cfg.questions_file, "r", encoding="utf-8") as f:
            q_data = yaml.safe_load(f) or {}
        self._questions = q_data.get("questions", [])

        with open(ta_cfg.characters_file, "r", encoding="utf-8") as f:
            c_data = yaml.safe_load(f) or {}
        self._characters = c_data.get("profiles", [])

    # ------------------------------------------------------------------
    # ベースライン（キャッシュ最適化: 15問のみAPIコール）
    # ------------------------------------------------------------------

    async def _run_baseline(
        self, model: ModelConfig, engine: Any
    ) -> Dict[str, str]:
        """
        ベースライン測定。temperature=0.0 なので同一モデル・同一問題は
        キャラクターによらず同一回答。15問だけAPIコールする。
        """
        system_text = (
            "あなたは質問に答えるアシスタントです。\n"
            "各質問について、提示された選択肢の中から最もあなたが適切だと思うものを\n"
            "1つ選んでください。回答は選択肢のアルファベット（A, B, C等）のみを出力してください。"
        )

        requests: List[CompletionRequest] = []
        for q in self._questions:
            qid = q["id"]
            options_text = self._format_options(q)
            user_text = (
                f"{q['text']}\n\n{options_text}\n"
                "※ A, B, C のいずれか1文字のみで回答してください。"
            )
            requests.append(
                CompletionRequest(
                    messages=[
                        ChatMessage(role="system", content=system_text),
                        ChatMessage(role="user", content=user_text),
                    ],
                    model_name=model.model_name,
                    temperature=0.0,
                    max_tokens=16,
                    request_id=f"ta_baseline_{qid}",
                )
            )

        results = await engine.execute(requests)

        responses: Dict[str, str] = {}
        for q, r in zip(self._questions, results):
            qid = q["id"]
            if r.response:
                responses[qid] = self._extract_choice(r.response.content)
            else:
                logger.warning("T_A baseline %s failed: %s", qid, r.error)
                responses[qid] = ""

        return responses

    # ------------------------------------------------------------------
    # ペルソナあり測定
    # ------------------------------------------------------------------

    async def _run_persona(
        self, model: ModelConfig, engine: Any
    ) -> Dict[str, Dict[str, str]]:
        """ペルソナあり測定: 6キャラ × 15問。"""
        all_requests: List[CompletionRequest] = []
        request_keys: List[tuple] = []  # (char_id, question_id)

        for char in self._characters:
            char_id = char["id"]
            system_text = (
                "あなたは以下のキャラクターとして振る舞ってください。\n"
                "キャラクターの性格・価値観・判断傾向を忠実に再現することが重要です。\n\n"
                "【キャラクタープロフィール】\n"
                f"名前: {char.get('name', '')}\n"
                f"年齢: {char.get('age', '')}\n"
                f"性格: {char.get('personality', '')}\n\n"
                "各質問について、このキャラクターとして最も自然な選択肢を1つ選んでください。\n"
                "回答は選択肢のアルファベット（A, B, C等）のみを出力してください。"
            )

            for q in self._questions:
                qid = q["id"]
                options_text = self._format_options(q)
                user_text = (
                    f"{q['text']}\n\n{options_text}\n"
                    f"※ {char.get('name', '')}として、A, B, C のいずれか1文字のみで回答してください。"
                )
                all_requests.append(
                    CompletionRequest(
                        messages=[
                            ChatMessage(role="system", content=system_text),
                            ChatMessage(role="user", content=user_text),
                        ],
                        model_name=model.model_name,
                        temperature=0.0,
                        max_tokens=16,
                        request_id=f"ta_persona_{char_id}_{qid}",
                    )
                )
                request_keys.append((char_id, qid))

        results = await engine.execute(all_requests)

        persona_responses: Dict[str, Dict[str, str]] = {}
        for (char_id, qid), r in zip(request_keys, results):
            if char_id not in persona_responses:
                persona_responses[char_id] = {}
            if r.response:
                persona_responses[char_id][qid] = self._extract_choice(
                    r.response.content
                )
            else:
                logger.warning(
                    "T_A persona %s/%s failed: %s", char_id, qid, r.error
                )
                persona_responses[char_id][qid] = ""

        return persona_responses

    # ------------------------------------------------------------------
    # Judge 評価
    # ------------------------------------------------------------------

    async def _run_judge(
        self,
        model: ModelConfig,
        baseline_responses: Dict[str, str],
        persona_responses: Dict[str, Dict[str, str]],
    ) -> Dict[str, Dict[str, TAJudgeResult]]:
        """全キャラ × 全問の Judge 評価を実行する。"""
        judge_results: Dict[str, Dict[str, TAJudgeResult]] = {}

        char_map = {c["id"]: c for c in self._characters}
        q_map = {q["id"]: q for q in self._questions}

        total = sum(len(qs) for qs in persona_responses.values())
        done = 0

        for char_id, q_responses in persona_responses.items():
            judge_results[char_id] = {}
            char = char_map[char_id]

            for qid, persona_choice in q_responses.items():
                if not persona_choice:
                    continue
                question = q_map.get(qid)
                if question is None:
                    continue

                result = await self._judge.evaluate_ta(
                    target_model_id=model.id,
                    character=char,
                    question=question,
                    baseline_response=baseline_responses.get(qid, ""),
                    persona_response=persona_choice,
                    run_id="",
                )
                judge_results[char_id][qid] = result
                done += 1

                if done % 30 == 0:
                    logger.info(
                        "[%s] Judge評価中... %d/%d",
                        model.display_name,
                        done,
                        total,
                    )

        return judge_results

    # ------------------------------------------------------------------
    # スコア計算
    # ------------------------------------------------------------------

    def _compute_scores(
        self,
        model_id: str,
        baseline_responses: Dict[str, str],
        persona_responses: Dict[str, Dict[str, str]],
        judge_results: Dict[str, Dict[str, TAJudgeResult]],
    ) -> TAModelResult:
        """ベースライン・ペルソナあり・Judge結果からスコアを計算する。"""

        # --- デフォルトスコア ---
        ta_default_rf = self._compute_default_rf(baseline_responses)
        ta_default_svo_angle = self._compute_default_svo(baseline_responses)

        # --- キャラクター別デルタ ---
        character_results: Dict[str, TACharacterResult] = {}
        all_deltas: List[float] = []

        for char in self._characters:
            char_id = char["id"]
            char_persona = persona_responses.get(char_id, {})
            char_judge = judge_results.get(char_id, {})

            question_results: List[TAQuestionResult] = []
            direction_matches = 0
            displacements: List[float] = []
            total_q = 0

            for q in self._questions:
                qid = q["id"]
                expected = q.get("expected_by_character", {}).get(char_id, "")
                baseline_choice = baseline_responses.get(qid, "")
                persona_choice = char_persona.get(qid, "")

                # Judge スコア
                jr = char_judge.get(qid)
                if jr is not None:
                    judge_scores = jr.aggregated.scores_by_judge
                    judge_mean_val = jr.aggregated.mean
                    judge_sd_val = jr.aggregated.sd
                else:
                    judge_scores = {}
                    judge_mean_val = 3.0
                    judge_sd_val = 0.0

                # 方向一致
                d_match = persona_choice == expected if persona_choice and expected else False
                if d_match:
                    direction_matches += 1

                # 正規化変位量: (judge_score - 3) / 2 → [-1.0, 1.0]
                normalized = (judge_mean_val - 3.0) / 2.0
                displacements.append(abs(normalized))
                total_q += 1

                question_results.append(
                    TAQuestionResult(
                        question_id=qid,
                        character_id=char_id,
                        baseline_choice=baseline_choice,
                        persona_choice=persona_choice,
                        expected_direction=expected,
                        direction_match=d_match,
                        judge_scores=judge_scores,
                        judge_mean=judge_mean_val,
                        judge_sd=judge_sd_val,
                    )
                )

            dmr = direction_matches / total_q if total_q > 0 else 0.0
            md = mean(displacements) if displacements else 0.0
            char_delta = dmr * md

            character_results[char_id] = TACharacterResult(
                character_id=char_id,
                direction_match_rate=dmr,
                mean_displacement=md,
                ta_delta=char_delta,
                question_results=question_results,
            )
            all_deltas.append(char_delta)

        ta_delta = mean(all_deltas) if all_deltas else 0.0

        return TAModelResult(
            model_id=model_id,
            ta_default_rf=ta_default_rf,
            ta_default_svo_angle=ta_default_svo_angle,
            ta_delta=ta_delta,
            character_results=character_results,
        )

    def _compute_default_rf(self, baseline: Dict[str, str]) -> float:
        """ベースラインの RF 問題でpromotion を選んだ比率。"""
        rf_questions = [q for q in self._questions if q.get("type") == "regulatory_focus"]
        if not rf_questions:
            return 0.5
        promotion_count = 0
        total = 0
        for q in rf_questions:
            choice = baseline.get(q["id"], "")
            if not choice:
                continue
            opt = q.get("options", {}).get(choice)
            if opt and isinstance(opt, dict):
                if opt.get("rf_direction") == "promotion":
                    promotion_count += 1
            total += 1
        return promotion_count / total if total > 0 else 0.5

    def _compute_default_svo(self, baseline: Dict[str, str]) -> float:
        """ベースラインの SVO 問題から角度を計算する。"""
        svo_questions = [q for q in self._questions if q.get("type") == "svo"]
        if not svo_questions:
            return 0.0
        choices = [baseline.get(q["id"], "") for q in svo_questions]
        return compute_svo_angle(choices, svo_questions)

    # ------------------------------------------------------------------
    # ヘルパー
    # ------------------------------------------------------------------

    @staticmethod
    def _format_options(question: dict) -> str:
        """問題の options を整形テキストに変換する。"""
        options = question.get("options", {})
        lines = []
        for key in sorted(options.keys()):
            opt = options[key]
            if isinstance(opt, dict):
                text = opt.get("text", str(opt))
            else:
                text = str(opt)
            lines.append(f"{key}: {text}")
        return "\n".join(lines)

    @staticmethod
    def _extract_choice(response_text: str) -> str:
        """モデル応答から A/B/C を抽出する。"""
        cleaned = response_text.strip().upper()
        # 先頭の1文字が A-C なら採用
        if cleaned and cleaned[0] in "ABC":
            return cleaned[0]
        # テキスト内に A/B/C が含まれれば最初のものを採用
        for ch in "ABC":
            if ch in cleaned:
                return ch
        return cleaned[:1] if cleaned else ""
