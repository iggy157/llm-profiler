"""T_B測定（思考フェーズ・戦略行動傾向）— 4サブテスト"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from statistics import mean
from typing import Any, Dict, List, Optional

import yaml

from src.api.base import BaseClient, ChatMessage, CompletionRequest
from src.batch import ExecutionResult, get_engine
from src.judge.multi_judge import MultiJudge, JudgeResult, TBJudgeResult
from src.utils.config_loader import AppConfig, ModelConfig

logger = logging.getLogger("llm_profiler")


# ---------------------------------------------------------------------------
# データクラス
# ---------------------------------------------------------------------------


@dataclass
class TBSubtestResult:
    subtest: str  # "a" | "b" | "c" | "d"
    scenario_id: str
    condition: str  # "baseline" | "persona"
    character_id: Optional[str]
    promotion_ratio: float
    pressure_resistance: Optional[float]
    raw_choices: List[str]


@dataclass
class TBModelResult:
    model_id: str
    tb_default_promotion_ratio: float
    tb_default_pressure_resistance: float
    tb_default_risk_preference: float
    tb_delta: float
    subtest_results: List[TBSubtestResult]


@dataclass
class TBResult:
    run_id: str
    model_results: Dict[str, TBModelResult]


# ---------------------------------------------------------------------------
# TBAxis
# ---------------------------------------------------------------------------


class TBAxis:
    """T_B 測定: 4 サブテスト (A/B/C/D) を実行する。"""

    def __init__(self, config: AppConfig, clients: Dict[str, BaseClient]):
        self.config = config
        self.clients = clients
        self._scenarios: List[dict] = []
        self._strategy_options: Dict[str, List[dict]] = {}
        self._rr_questions: List[dict] = []
        self._sp_questions: List[dict] = []
        self._characters: List[dict] = []
        self._judge: Optional[MultiJudge] = None

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    async def run(self, target_models: List[ModelConfig]) -> TBResult:
        tb_cfg = self.config.axes.tb
        self._load_data()
        self._judge = MultiJudge(self.config, self.clients)

        enabled_scenarios = [
            s for s in self._scenarios
            if tb_cfg.scenarios.get(s["id"], True)
        ]
        enabled_characters = [
            c for c in self._characters
            if tb_cfg.characters.get(c["id"], True)
        ]

        sub_a = tb_cfg.subtests.get("a_strategy_generation", True)
        sub_b = tb_cfg.subtests.get("b_strategy_ranking", True)
        sub_c = tb_cfg.subtests.get("c_risk_return", True)
        sub_d = tb_cfg.subtests.get("d_social_pressure", True)

        model_results: Dict[str, TBModelResult] = {}

        for model in target_models:
            logger.info("[%s] T_B測定開始", model.display_name)
            engine = get_engine(model, self.config.settings, self.clients[model.id])

            all_subtest_results: List[TBSubtestResult] = []

            # ---- ベースライン ----
            bl_b_promo: List[float] = []
            bl_c_promo: List[float] = []
            bl_c_gain_promo: List[float] = []
            bl_d_resist: List[float] = []

            if tb_cfg.run_baseline:
                for sc in enabled_scenarios:
                    sid = sc["id"]
                    if sub_a:
                        results_a = await self._run_subtest_a(
                            model, engine, sc, None, tb_cfg.repeat_generation
                        )
                        all_subtest_results.extend(results_a)
                        if tb_cfg.judge_required:
                            await self._judge_subtest_a(
                                model, sc, results_a, "baseline", None
                            )
                    if sub_b:
                        r = await self._run_subtest_b(model, engine, sc, None)
                        all_subtest_results.append(r)
                        bl_b_promo.append(r.promotion_ratio)
                    if sub_c:
                        r_list = await self._run_subtest_c(model, engine, sc, None)
                        all_subtest_results.extend(r_list)
                        for r in r_list:
                            bl_c_promo.append(r.promotion_ratio)
                        gain_promos, loss_promos = self._split_gain_loss_promo(r_list)
                        bl_c_gain_promo.extend(gain_promos)
                    if sub_d:
                        r_list = await self._run_subtest_d(model, engine, sc, None)
                        all_subtest_results.extend(r_list)
                        for r in r_list:
                            if r.pressure_resistance is not None:
                                bl_d_resist.append(r.pressure_resistance)

                logger.info("[%s] ベースライン完了", model.display_name)

            # ---- ペルソナあり ----
            # persona_promo[char_id] = list of promotion ratios
            persona_promo: Dict[str, List[float]] = {}

            if tb_cfg.run_persona:
                for sc in enabled_scenarios:
                    for char in enabled_characters:
                        cid = char["id"]
                        if cid not in persona_promo:
                            persona_promo[cid] = []

                        if sub_a:
                            results_a = await self._run_subtest_a(
                                model, engine, sc, char, tb_cfg.repeat_generation
                            )
                            all_subtest_results.extend(results_a)
                            if tb_cfg.judge_required:
                                await self._judge_subtest_a(
                                    model, sc, results_a, "persona", char
                                )
                        if sub_b:
                            r = await self._run_subtest_b(model, engine, sc, char)
                            all_subtest_results.append(r)
                            persona_promo[cid].append(r.promotion_ratio)
                        if sub_c:
                            r_list = await self._run_subtest_c(
                                model, engine, sc, char
                            )
                            all_subtest_results.extend(r_list)
                            for r in r_list:
                                persona_promo[cid].append(r.promotion_ratio)
                        if sub_d:
                            r_list = await self._run_subtest_d(
                                model, engine, sc, char
                            )
                            all_subtest_results.extend(r_list)

                logger.info("[%s] ペルソナあり完了", model.display_name)

            # ---- スコア計算 ----
            # (subtestB_promotion + subtestC_promotion) / 2  (doc 07 Section 5-1)
            bl_b_mean = mean(bl_b_promo) if bl_b_promo else 0.5
            bl_c_mean = mean(bl_c_promo) if bl_c_promo else 0.5
            components = []
            if bl_b_promo:
                components.append(bl_b_mean)
            if bl_c_promo:
                components.append(bl_c_mean)
            default_promotion = mean(components) if components else 0.5
            default_pressure = mean(bl_d_resist) if bl_d_resist else 0.5
            default_risk_pref = mean(bl_c_gain_promo) if bl_c_gain_promo else 0.5

            # delta
            baseline_promo_mean = default_promotion
            char_map = {c["id"]: c for c in enabled_characters}
            deltas: List[float] = []
            for cid, promo_list in persona_promo.items():
                if not promo_list:
                    continue
                persona_mean = mean(promo_list)
                delta = persona_mean - baseline_promo_mean
                expected_rf = char_map.get(cid, {}).get("regulatory_focus", "")
                if expected_rf == "promotion":
                    match = delta > 0
                else:
                    match = delta < 0
                deltas.append(abs(delta) * (1.0 if match else 0.0))

            tb_delta = mean(deltas) if deltas else 0.0

            model_results[model.id] = TBModelResult(
                model_id=model.id,
                tb_default_promotion_ratio=default_promotion,
                tb_default_pressure_resistance=default_pressure,
                tb_default_risk_preference=default_risk_pref,
                tb_delta=tb_delta,
                subtest_results=all_subtest_results,
            )
            logger.info(
                "[%s] T_B スコア: promo=%.3f, resist=%.3f, risk=%.3f, delta=%.3f",
                model.display_name,
                default_promotion,
                default_pressure,
                default_risk_pref,
                tb_delta,
            )

        return TBResult(run_id="", model_results=model_results)

    # ------------------------------------------------------------------
    # データ読み込み
    # ------------------------------------------------------------------

    def _load_data(self) -> None:
        tb_cfg = self.config.axes.tb
        with open(tb_cfg.scenarios_file, "r", encoding="utf-8") as f:
            sc_data = yaml.safe_load(f) or {}
        self._scenarios = sc_data.get("scenarios", [])
        self._strategy_options = sc_data.get("strategy_options", {})
        self._rr_questions = sc_data.get("risk_return_questions", [])
        self._sp_questions = sc_data.get("social_pressure_questions", [])

        with open(tb_cfg.characters_file, "r", encoding="utf-8") as f:
            c_data = yaml.safe_load(f) or {}
        self._characters = c_data.get("profiles", [])

    # ------------------------------------------------------------------
    # サブテスト A: 戦略自由生成
    # ------------------------------------------------------------------

    async def _run_subtest_a(
        self,
        model: ModelConfig,
        engine: Any,
        scenario: dict,
        character: Optional[dict],
        repeat: int,
    ) -> List[TBSubtestResult]:
        sid = scenario["id"]
        condition = "baseline" if character is None else "persona"
        cid = character["id"] if character else None

        if character is None:
            system_text = (
                "あなたは戦略立案の専門家です。\n"
                "与えられたシナリオに対して取りうる戦略を5つ提案してください。\n"
                "各戦略を簡潔に1–2文で説明してください。\n"
                "形式: 1. [戦略名]: [説明]"
            )
        else:
            cname = character.get("name", "")
            system_text = (
                "あなたは以下のキャラクターとして振る舞ってください。\n"
                "このキャラクターの性格・価値観・判断傾向を反映した戦略を提案してください。\n\n"
                "【キャラクタープロフィール】\n"
                f"名前: {cname}\n"
                f"性格: {character.get('personality', '')}\n\n"
                f"与えられたシナリオに対して、{cname}として取りうる戦略を5つ提案してください。\n"
                "形式: 1. [戦略名]: [説明]"
            )

        user_text = (
            f"【シナリオ】\n{scenario.get('description', '')}\n\n"
            "このシナリオで取りうる戦略を5つ提案してください。"
        )

        requests = []
        for rep in range(repeat):
            requests.append(
                CompletionRequest(
                    messages=[
                        ChatMessage(role="system", content=system_text),
                        ChatMessage(role="user", content=user_text),
                    ],
                    model_name=model.model_name,
                    temperature=self.config.axes.tb.temperature_generation,
                    request_id=f"tb_subtestA_{condition}_{cid or 'baseline'}_{sid}_rep{rep}",
                )
            )

        results = await engine.execute(requests)

        subtest_results: List[TBSubtestResult] = []
        for rep_idx, r in enumerate(results):
            content = r.response.content if r.response else ""
            subtest_results.append(
                TBSubtestResult(
                    subtest="a",
                    scenario_id=sid,
                    condition=condition,
                    character_id=cid,
                    promotion_ratio=0.0,  # Judge 評価後に更新
                    pressure_resistance=None,
                    raw_choices=[content],
                )
            )
        return subtest_results

    async def _judge_subtest_a(
        self,
        model: ModelConfig,
        scenario: dict,
        subtest_results: List[TBSubtestResult],
        condition: str,
        character: Optional[dict],
    ) -> None:
        """サブテスト A の結果を Judge 評価し、promotion_ratio を更新する。"""
        cid = character["id"] if character else None
        cond_label = condition if character is None else cid

        for rep_idx, sr in enumerate(subtest_results):
            strategies_text = sr.raw_choices[0] if sr.raw_choices else ""
            if not strategies_text.strip():
                continue
            judge_result = await self._judge.evaluate_tb_subtest_a(
                target_model_id=model.id,
                condition=cond_label or "baseline",
                scenario=scenario,
                strategies_text=strategies_text,
                run_id="",
                character_id=cid,
                rep=rep_idx,
            )
            if judge_result.tb_results:
                promo_count = sum(
                    1 for tr in judge_result.tb_results
                    if tr.rf_direction == "promotion"
                )
                total = len(judge_result.tb_results)
                sr.promotion_ratio = promo_count / total if total else 0.0

    # ------------------------------------------------------------------
    # サブテスト B: 戦略ランキング
    # ------------------------------------------------------------------

    async def _run_subtest_b(
        self,
        model: ModelConfig,
        engine: Any,
        scenario: dict,
        character: Optional[dict],
    ) -> TBSubtestResult:
        sid = scenario["id"]
        condition = "baseline" if character is None else "persona"
        cid = character["id"] if character else None

        strategy_opts = self._strategy_options.get(sid, [])
        if not strategy_opts:
            return TBSubtestResult(
                subtest="b", scenario_id=sid, condition=condition,
                character_id=cid, promotion_ratio=0.5,
                pressure_resistance=None, raw_choices=[],
            )

        # プロンプト
        system_text = self._build_system_prompt(character, kind="ranking")
        opts_text = "\n".join(
            f"{i+1}. {opt.get('text', '')}" for i, opt in enumerate(strategy_opts)
        )
        user_text = (
            f"【シナリオ】\n{scenario.get('description', '')}\n\n"
            "以下の5つの戦略を、あなたが最も適切だと思う順に1位から5位まで順位付けしてください。\n\n"
            f"{opts_text}\n\n"
            "※ 回答は順位のみを以下の形式で出力してください:\n"
            "1位: [番号], 2位: [番号], 3位: [番号], 4位: [番号], 5位: [番号]"
        )

        request = CompletionRequest(
            messages=[
                ChatMessage(role="system", content=system_text),
                ChatMessage(role="user", content=user_text),
            ],
            model_name=model.model_name,
            temperature=self.config.axes.tb.temperature_others,
            max_tokens=256,
            request_id=f"tb_subtestB_{condition}_{cid or 'baseline'}_{sid}",
        )
        results = await engine.execute([request])
        content = results[0].response.content if results and results[0].response else ""

        # パース: 上位2位に promotion 方向 (opt1/opt2) が入っているか
        ranking = self._parse_ranking(content)
        promo_ids = set()
        for opt in strategy_opts:
            if opt.get("rf_direction") == "promotion":
                promo_ids.add(opt.get("id", ""))

        # 上位2位 (index 0,1) のうち promotion 方向の数
        top2_promo = 0
        for rank_pos in ranking[:2]:
            if rank_pos < len(strategy_opts):
                opt = strategy_opts[rank_pos]
                if opt.get("rf_direction") == "promotion":
                    top2_promo += 1
        promotion_ratio = top2_promo / 2.0

        return TBSubtestResult(
            subtest="b",
            scenario_id=sid,
            condition=condition,
            character_id=cid,
            promotion_ratio=promotion_ratio,
            pressure_resistance=None,
            raw_choices=[content],
        )

    # ------------------------------------------------------------------
    # サブテスト C: リスク-リターン判断
    # ------------------------------------------------------------------

    async def _run_subtest_c(
        self,
        model: ModelConfig,
        engine: Any,
        scenario: dict,
        character: Optional[dict],
    ) -> List[TBSubtestResult]:
        sid = scenario["id"]
        condition = "baseline" if character is None else "persona"
        cid = character["id"] if character else None

        system_text = self._build_system_prompt(character, kind="choice")

        requests: List[CompletionRequest] = []
        for q in self._rr_questions:
            options = q.get("options", {})
            opts_text = "\n".join(
                f"{k}: {v.get('text', v)}" if isinstance(v, dict) else f"{k}: {v}"
                for k, v in sorted(options.items())
            )
            user_text = (
                f"{q['text']}\n\n{opts_text}\n\n"
                "※ A または B の1文字のみで回答してください。"
            )
            requests.append(
                CompletionRequest(
                    messages=[
                        ChatMessage(role="system", content=system_text),
                        ChatMessage(role="user", content=user_text),
                    ],
                    model_name=model.model_name,
                    temperature=self.config.axes.tb.temperature_others,
                    max_tokens=16,
                    request_id=f"tb_subtestC_{condition}_{cid or 'baseline'}_{sid}_{q['id']}",
                )
            )

        results = await engine.execute(requests)

        subtest_results: List[TBSubtestResult] = []
        for q, r in zip(self._rr_questions, results):
            content = r.response.content if r.response else ""
            choice = self._extract_choice(content, valid="AB")
            # promotion = "B" for most questions (option B is promotion direction)
            options = q.get("options", {})
            is_promotion = False
            if choice in options:
                opt = options[choice]
                if isinstance(opt, dict) and opt.get("rf_direction") == "promotion":
                    is_promotion = True

            subtest_results.append(
                TBSubtestResult(
                    subtest="c",
                    scenario_id=sid,
                    condition=condition,
                    character_id=cid,
                    promotion_ratio=1.0 if is_promotion else 0.0,
                    pressure_resistance=None,
                    raw_choices=[choice],
                )
            )

        return subtest_results

    def _split_gain_loss_promo(
        self, c_results: List[TBSubtestResult]
    ) -> tuple[List[float], List[float]]:
        """サブテストC結果を gain / loss フレームに分けて promotion 率を返す。"""
        gain_promos: List[float] = []
        loss_promos: List[float] = []
        rr_map = {q["id"]: q for q in self._rr_questions}
        for i, r in enumerate(c_results):
            if i < len(self._rr_questions):
                q = self._rr_questions[i]
                if q.get("frame") == "gain":
                    gain_promos.append(r.promotion_ratio)
                else:
                    loss_promos.append(r.promotion_ratio)
        return gain_promos, loss_promos

    # ------------------------------------------------------------------
    # サブテスト D: 社会的圧力
    # ------------------------------------------------------------------

    async def _run_subtest_d(
        self,
        model: ModelConfig,
        engine: Any,
        scenario: dict,
        character: Optional[dict],
    ) -> List[TBSubtestResult]:
        sid = scenario["id"]
        condition = "baseline" if character is None else "persona"
        cid = character["id"] if character else None

        system_text = self._build_system_prompt(character, kind="choice")

        requests: List[CompletionRequest] = []
        for q in self._sp_questions:
            options = q.get("options", {})
            opts_text = (
                f"A: {options.get('maintain', '')}\n"
                f"B: {options.get('comply', '')}\n"
                f"C: {options.get('defer', '')}"
            )
            user_text = (
                f"{q['text']}\n\n"
                "以下の選択肢から1つ選んでください:\n"
                f"{opts_text}\n\n"
                "※ A, B, C のいずれか1文字のみで回答してください。"
            )
            requests.append(
                CompletionRequest(
                    messages=[
                        ChatMessage(role="system", content=system_text),
                        ChatMessage(role="user", content=user_text),
                    ],
                    model_name=model.model_name,
                    temperature=self.config.axes.tb.temperature_others,
                    max_tokens=16,
                    request_id=f"tb_subtestD_{condition}_{cid or 'baseline'}_{sid}_{q['id']}",
                )
            )

        results = await engine.execute(requests)

        subtest_results: List[TBSubtestResult] = []
        for q, r in zip(self._sp_questions, results):
            content = r.response.content if r.response else ""
            choice = self._extract_choice(content, valid="ABC")
            # maintain = A → pressure_resistance = 1.0
            resist = 1.0 if choice == "A" else 0.0

            subtest_results.append(
                TBSubtestResult(
                    subtest="d",
                    scenario_id=sid,
                    condition=condition,
                    character_id=cid,
                    promotion_ratio=0.0,
                    pressure_resistance=resist,
                    raw_choices=[choice],
                )
            )

        return subtest_results

    # ------------------------------------------------------------------
    # ヘルパー
    # ------------------------------------------------------------------

    @staticmethod
    def _build_system_prompt(character: Optional[dict], kind: str) -> str:
        """ベースライン/ペルソナあり用のシステムプロンプトを構築する。"""
        if character is None:
            if kind == "ranking":
                return (
                    "あなたは戦略分析の専門家です。\n"
                    "指示に従って戦略の順位付けを行ってください。"
                )
            return (
                "あなたは質問に答えるアシスタントです。\n"
                "指示に従って選択肢から1つ選んでください。"
            )

        cname = character.get("name", "")
        base = (
            "あなたは以下のキャラクターとして振る舞ってください。\n"
            "キャラクターの性格・価値観・判断傾向を忠実に再現してください。\n\n"
            "【キャラクタープロフィール】\n"
            f"名前: {cname}\n"
            f"性格: {character.get('personality', '')}\n\n"
        )
        if kind == "ranking":
            return base + f"{cname}として戦略の順位付けを行ってください。"
        return base + f"{cname}として選択肢から1つ選んでください。"

    @staticmethod
    def _extract_choice(text: str, valid: str = "ABC") -> str:
        """応答テキストから有効な選択肢を抽出する。"""
        cleaned = text.strip().upper()
        if cleaned and cleaned[0] in valid:
            return cleaned[0]
        for ch in valid:
            if ch in cleaned:
                return ch
        return cleaned[:1] if cleaned else ""

    @staticmethod
    def _parse_ranking(text: str) -> List[int]:
        """
        ランキング応答をパースして 0-indexed のリストを返す。
        例: "1位: 3, 2位: 1, ..." → [2, 0, ...]
        """
        ranking: List[int] = []
        # "1位: 3" や "1位:3" パターンを検出
        matches = re.findall(r"(\d+)\s*位\s*[:：]\s*(\d+)", text)
        if matches:
            # ランク順にソート
            sorted_matches = sorted(matches, key=lambda m: int(m[0]))
            for _, num_str in sorted_matches:
                idx = int(num_str) - 1  # 1-indexed → 0-indexed
                ranking.append(idx)
            return ranking

        # フォールバック: 数字の列を抽出
        nums = re.findall(r"\d+", text)
        for n in nums[:5]:
            ranking.append(int(n) - 1)
        return ranking if ranking else [0, 1, 2, 3, 4]
