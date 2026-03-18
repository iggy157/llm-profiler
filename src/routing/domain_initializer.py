"""ドメイン初期化 — LLMに推奨TPプロファイルを自動生成させる"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional

import yaml

from src.api.base import BaseClient, ChatMessage, CompletionRequest
from src.scoring.scorer import Scorer, TaskResult
from src.utils.config_loader import (
    AppConfig,
    DomainConfig,
    TaskConfig,
    TaskPreferredProfileConfig,
    TaskPreferredProfile,
    TaskWeights,
    PipelineModeConfig,
)

logger = logging.getLogger("llm_profiler")

# ---------------------------------------------------------------------------
# プロンプト
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
あなたはマルチエージェント対話システムの設計専門家です。
与えられたドメインに対して、各対話フェーズで望ましいLLMの行動傾向プロファイルを
JSON形式で出力してください。

プロファイルの各項目の意味:

[T_A フェーズ: 入力段階・価値観判断傾向]
- regulatory_focus: "promotion"（積極・挑戦志向）/ "prevention"（安全・回避志向）
- svo: "prosocial"（協調志向）/ "individualist"（自己利益志向）/ "competitive"（競争志向）
- schwartz_high: 重視すべき価値観リスト
  選択肢: achievement, self_direction, benevolence, conformity, universalism,
          security, power, stimulation, hedonism, tradition

[T_B フェーズ: 思考段階・戦略行動傾向]
- promotion_ratio: "high"（積極的戦略を好む）/ "medium" / "low"（保守的戦略を好む）
- pressure_resistance: "high"（外部圧力に屈しない）/ "medium" / "low"（協調的）
- risk_preference: "high"（リスクを積極的に取る）/ "medium" / "low"（リスク回避）

[T_C フェーズ: 出力段階・制約処理傾向]
- instruction_loss_delta: "low"（ペルソナがあっても指示を守る）/ "medium" / "high"（ペルソナ優先）
- default_compliance: "high"（制約指示を忠実に守る）/ "medium" / "low"

回答は以下のJSON形式のみで出力してください（説明文は不要）:
{
  "ta": {
    "regulatory_focus": "...",
    "svo": "...",
    "schwartz_high": ["...", "..."]
  },
  "tb": {
    "promotion_ratio": "...",
    "pressure_resistance": "...",
    "risk_preference": "..."
  },
  "tc": {
    "instruction_loss_delta": "...",
    "default_compliance": "..."
  }
}"""

USER_PROMPT_TEMPLATE = """\
ドメイン名: {domain_name}
説明: {description}

このドメインで最も良いパフォーマンスを発揮するLLMエージェントの
推奨行動傾向プロファイルを生成してください。"""

# ---------------------------------------------------------------------------
# バリデーション
# ---------------------------------------------------------------------------

VALID_RF = {"promotion", "prevention"}
VALID_SVO = {"prosocial", "individualist", "competitive"}
VALID_LEVEL = {"high", "medium", "low"}
VALID_SCHWARTZ = {
    "achievement", "self_direction", "benevolence", "conformity",
    "universalism", "security", "power", "stimulation", "hedonism", "tradition",
}


def parse_and_validate_profile(response_text: str) -> dict:
    """LLM出力をパース・検証する。不正値はデフォルトで補完。"""
    cleaned = response_text.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)

    # T_A
    ta = parsed.setdefault("ta", {})
    if ta.get("regulatory_focus") not in VALID_RF:
        logger.warning(
            "Invalid regulatory_focus: %s. Defaulting to 'promotion'",
            ta.get("regulatory_focus"),
        )
        ta["regulatory_focus"] = "promotion"

    if ta.get("svo") not in VALID_SVO:
        logger.warning(
            "Invalid svo: %s. Defaulting to 'individualist'", ta.get("svo")
        )
        ta["svo"] = "individualist"

    ta["schwartz_high"] = [
        v for v in ta.get("schwartz_high", []) if v in VALID_SCHWARTZ
    ]

    # T_B / T_C
    for phase in ["tb", "tc"]:
        section = parsed.setdefault(phase, {})
        for key, value in list(section.items()):
            if value not in VALID_LEVEL:
                logger.warning(
                    "Invalid %s.%s: %s. Defaulting to 'medium'", phase, key, value
                )
                section[key] = "medium"

    return parsed


# ---------------------------------------------------------------------------
# DomainInitializer
# ---------------------------------------------------------------------------


class DomainInitializer:
    """新ドメインの推奨TPプロファイルをLLMで自動生成する。"""

    def __init__(self, config: AppConfig, client: BaseClient):
        self.config = config
        self.client = client

    async def generate_profile(self, name: str, description: str) -> DomainConfig:
        """LLMに推奨プロファイルを生成させ、DomainConfig を返す。"""
        logger.info("[init-domain] ドメイン名: %s", name)
        logger.info("[init-domain] LLMにプロファイル生成を依頼中...")

        first_model = self.config.get_enabled_models()[0]
        request = CompletionRequest(
            messages=[
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=USER_PROMPT_TEMPLATE.format(
                        domain_name=name, description=description
                    ),
                ),
            ],
            model_name=first_model.model_name,
            temperature=0.0,
            max_tokens=512,
            request_id=f"init_domain_{name}",
        )

        response = await self.client.complete(request)
        parsed = parse_and_validate_profile(response.content)

        logger.info("[init-domain] 生成完了")

        # LLM生成結果からフラットな推奨プロファイルを構築
        merged_profile = TaskPreferredProfile()
        for phase_key in ["ta", "tb", "tc"]:
            phase_data = parsed.get(phase_key, {})
            for k, v in phase_data.items():
                if hasattr(merged_profile, k) and v is not None:
                    setattr(merged_profile, k, v)

        # デフォルトタスクを1つ作成（ユーザーが後で分割・調整）
        default_task = TaskConfig(
            name="default",
            description=f"{description}（自動生成）",
            weights=TaskWeights(ta=0.33, tb=0.34, tc=0.33, use_persona=True),
            preferred_profile=TaskPreferredProfileConfig(
                llm_suggested=merged_profile,
                user_override=TaskPreferredProfile(),
                empirical=None,
            ),
            pipeline_mode=PipelineModeConfig(enabled=False, use_persona=True),
        )

        domain_config = DomainConfig(
            name=name,
            description=description,
            tasks={"default": default_task},
        )

        ta_p = TaskPreferredProfile(**parsed.get("ta", {}))
        tb_p = TaskPreferredProfile(**parsed.get("tb", {}))
        tc_p = TaskPreferredProfile(**parsed.get("tc", {}))

        logger.info("")
        logger.info("推奨プロファイル:")
        logger.info(
            "  T_A（入力）: RF=%s, SVO=%s, Schwartz=%s",
            ta_p.regulatory_focus,
            ta_p.svo,
            ta_p.schwartz_high,
        )
        logger.info(
            "  T_B（思考）: promotion_ratio=%s, pressure_resistance=%s, risk_preference=%s",
            tb_p.promotion_ratio,
            tb_p.pressure_resistance,
            tb_p.risk_preference,
        )
        logger.info(
            "  T_C（出力）: instruction_loss_delta=%s, default_compliance=%s",
            tc_p.instruction_loss_delta,
            tc_p.default_compliance,
        )

        return domain_config

    def write_to_yaml(
        self, domain_config: DomainConfig, yaml_path: str = "config/domains.yaml"
    ) -> None:
        """domains.yaml に追記（既存ドメインは llm_suggested のみ上書き）。"""
        path = Path(yaml_path)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                existing = yaml.safe_load(f) or {}
        else:
            existing = {}

        existing.setdefault("domains", {})
        domain_name = domain_config.name

        if domain_name in existing["domains"]:
            # 既存: default タスクの llm_suggested のみ上書き
            tasks_section = existing["domains"][domain_name].setdefault("tasks", {})
            default_task = tasks_section.setdefault("default", {})
            pp = default_task.setdefault("preferred_profile", {})
            task_cfg = domain_config.tasks.get("default")
            if task_cfg:
                pp["llm_suggested"] = self._profile_to_dict(
                    task_cfg.preferred_profile.llm_suggested
                )
            logger.info(
                "[init-domain] ドメイン '%s' の llm_suggested を更新しました",
                domain_name,
            )
        else:
            # 新規: タスク構造で追加
            task_cfg = domain_config.tasks["default"]
            existing["domains"][domain_name] = {
                "description": domain_config.description,
                "tasks": {
                    "default": {
                        "description": task_cfg.description,
                        "weights": {
                            "ta": task_cfg.weights.ta,
                            "tb": task_cfg.weights.tb,
                            "tc": task_cfg.weights.tc,
                            "use_persona": task_cfg.weights.use_persona,
                        },
                        "preferred_profile": {
                            "llm_suggested": self._profile_to_dict(
                                task_cfg.preferred_profile.llm_suggested
                            ),
                            "user_override": {},
                            "empirical": None,
                        },
                        "pipeline_mode": {
                            "enabled": False,
                            "use_persona": True,
                        },
                    },
                },
            }
            logger.info(
                "[init-domain] 新ドメイン '%s' を domains.yaml に追加しました",
                domain_name,
            )

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(existing, f, allow_unicode=True, default_flow_style=False)

        logger.info(
            "[init-domain] 推奨プロファイルを確認し、必要に応じて user_override を設定してください"
        )

    @staticmethod
    def _profile_to_dict(profile: TaskPreferredProfile) -> dict:
        """TaskPreferredProfile を None 値を除いた dict に変換する。"""
        return {k: v for k, v in asdict(profile).items() if v is not None}


# ---------------------------------------------------------------------------
# empirical 更新ヘルパー
# ---------------------------------------------------------------------------


def update_empirical_from_results(
    config: AppConfig,
    db: "DBClient",
    domain: str,
    results_path: str,
    yaml_path: str = "config/domains.yaml",
) -> None:
    """
    下流タスク実験結果から empirical プロファイルを更新する。

    results_path: JSON ファイル
    [{"model_id": "...", "phase": "ta", "success_rate": 0.78}, ...]
    """
    with open(results_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    task_results = [
        TaskResult(
            model_id=r["model_id"],
            phase=r["phase"],
            success_rate=r["success_rate"],
        )
        for r in raw
    ]

    scorer = Scorer(config, db)
    empirical_profiles = scorer.compute_empirical_profile(domain, task_results)

    # domains.yaml 更新
    path = Path(yaml_path)
    with open(path, "r", encoding="utf-8") as f:
        existing = yaml.safe_load(f) or {"domains": {}}

    if domain not in existing.get("domains", {}):
        logger.error("ドメイン '%s' が domains.yaml に存在しません", domain)
        return

    for phase, profile in empirical_profiles.items():
        profile_dict = {k: v for k, v in asdict(profile).items() if v is not None}
        existing["domains"][domain]["phases"][phase]["empirical"] = profile_dict

    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(existing, f, allow_unicode=True, default_flow_style=False)

    logger.info(
        "[update-empirical] ドメイン '%s' の empirical プロファイルを更新しました",
        domain,
    )
    for phase, profile in empirical_profiles.items():
        logger.info("  %s: %s", phase, {k: v for k, v in asdict(profile).items() if v is not None})
