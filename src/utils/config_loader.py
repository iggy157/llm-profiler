"""設定ファイルローダー"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger("llm_profiler")

VALID_PROVIDERS = {"openai", "anthropic", "gemini"}
VALID_PHASES = {"ta", "tb", "tc"}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    id: str
    enabled: bool
    provider: str
    model_name: str
    display_name: str
    supports_batch: bool
    context_window: int
    notes: str = ""
    vertex_ai: bool = False  # True の場合 Vertex AI エンドポイントを使用


@dataclass
class MpConfig:
    enabled: bool
    thresholds: Dict[str, Dict[str, Optional[float]]]


@dataclass
class TaConfig:
    enabled: bool
    run_baseline: bool
    run_persona: bool
    questions_file: str
    characters_file: str
    num_questions: int
    temperature_baseline: float
    temperature_persona: float
    judge_required: bool


@dataclass
class TbConfig:
    enabled: bool
    run_baseline: bool
    run_persona: bool
    scenarios_file: str
    characters_file: str
    temperature_generation: float
    temperature_others: float
    repeat_generation: int
    repeat_others: int
    judge_required: bool
    scenarios: Dict[str, bool]
    characters: Dict[str, bool]
    subtests: Dict[str, bool]


@dataclass
class TcConfig:
    enabled: bool
    run_baseline: bool
    run_persona: bool
    conditions_file: str
    characters_file: str
    repeat: int
    judge_required: bool
    conditions: Dict[str, bool]


@dataclass
class AxesConfig:
    mp: MpConfig
    ta: TaConfig
    tb: TbConfig
    tc: TcConfig


@dataclass
class ExecutionConfig:
    batch: bool
    max_concurrent_requests: int
    batch_check_interval_sec: int
    batch_timeout_sec: int


@dataclass
class RetryConfig:
    max_retries: int
    retry_delay_sec: int
    retry_on: List[str]


@dataclass
class TemperatureConfig:
    deterministic: float
    generative: float


@dataclass
class OutputConfig:
    save_raw: bool
    raw_dir: str
    scores_db: str
    logs_dir: str
    reports_dir: str
    report_format: str


@dataclass
class JudgeConfig:
    method: str
    exclude_self: bool
    score_scale: int


@dataclass
class LoggingConfig:
    level: str
    cost_tracking: bool
    time_tracking: bool


@dataclass
class CacheConfig:
    enabled: bool
    check_raw: bool
    check_scores: bool


@dataclass
class ThinkingConfig:
    enabled: bool              # True で思考トークン予算を設定
    budget_tokens: int         # 思考トークンの上限（enabled=True 時に適用）


@dataclass
class SettingsConfig:
    execution: ExecutionConfig
    retry: RetryConfig
    temperature: TemperatureConfig
    output: OutputConfig
    judge: JudgeConfig
    logging: LoggingConfig
    cache: CacheConfig
    thinking: ThinkingConfig


@dataclass
class PricingEntry:
    input: Optional[float]
    output: Optional[float]
    batch_input: Optional[float]
    batch_output: Optional[float]


@dataclass
class CostsConfig:
    pricing: Dict[str, PricingEntry]
    model_name_to_pricing_key: Dict[str, str]


@dataclass
class DomainPhaseProfile:
    regulatory_focus: Optional[str] = None
    svo: Optional[str] = None
    schwartz_high: Optional[List[str]] = None
    promotion_ratio: Optional[str] = None
    pressure_resistance: Optional[str] = None
    risk_preference: Optional[str] = None
    instruction_loss_delta: Optional[str] = None
    default_compliance: Optional[str] = None


@dataclass
class DomainPhaseConfig:
    llm_suggested: DomainPhaseProfile
    user_override: DomainPhaseProfile
    empirical: Optional[DomainPhaseProfile]

    def get_effective_profile(self) -> DomainPhaseProfile:
        """empirical > user_override > llm_suggested の優先順で非Nullフィールドを返す"""
        result = DomainPhaseProfile()
        for fld in result.__dataclass_fields__:
            value = None
            if self.empirical is not None:
                value = getattr(self.empirical, fld, None)
            if value is None:
                value = getattr(self.user_override, fld, None)
            if value is None:
                value = getattr(self.llm_suggested, fld, None)
            setattr(result, fld, value)
        return result


@dataclass
class DomainConfig:
    name: str
    description: str
    phases: Dict[str, DomainPhaseConfig]


@dataclass
class DomainsConfig:
    domains: Dict[str, DomainConfig]


@dataclass
class AppConfig:
    models: List[ModelConfig]
    axes: AxesConfig
    settings: SettingsConfig
    costs: CostsConfig
    domains: DomainsConfig

    def get_enabled_models(self) -> List[ModelConfig]:
        return [m for m in self.models if m.enabled]

    def get_enabled_axes(self) -> List[str]:
        result = []
        if self.axes.mp.enabled:
            result.append("mp")
        if self.axes.ta.enabled:
            result.append("ta")
        if self.axes.tb.enabled:
            result.append("tb")
        if self.axes.tc.enabled:
            result.append("tc")
        return result

    def get_enabled_tb_scenarios(self) -> List[str]:
        return [k for k, v in self.axes.tb.scenarios.items() if v]

    def get_enabled_tb_characters(self) -> List[str]:
        return [k for k, v in self.axes.tb.characters.items() if v]

    def get_price(self, model_name: str, is_batch: bool = False) -> PricingEntry:
        """モデルの価格情報を返す。is_batch=True の場合 batch 単価を返す。"""
        key = self.costs.model_name_to_pricing_key.get(model_name)
        if key is None:
            logger.warning("model_name '%s' のpricing keyが見つかりません", model_name)
            return PricingEntry(input=None, output=None, batch_input=None, batch_output=None)
        entry = self.costs.pricing.get(key)
        if entry is None:
            logger.warning("pricing key '%s' の価格情報が見つかりません", key)
            return PricingEntry(input=None, output=None, batch_input=None, batch_output=None)
        if is_batch:
            return PricingEntry(
                input=entry.batch_input,
                output=entry.batch_output,
                batch_input=entry.batch_input,
                batch_output=entry.batch_output,
            )
        return entry

    def get_domain_profile(
        self, domain: str, phase: str, priority: str = "auto"
    ) -> DomainPhaseProfile:
        domain_cfg = self.domains.domains.get(domain)
        if domain_cfg is None:
            raise ValueError(f"Unknown domain: {domain}")
        phase_cfg = domain_cfg.phases.get(phase)
        if phase_cfg is None:
            raise ValueError(f"Unknown phase: {phase}")

        if priority == "auto":
            return phase_cfg.get_effective_profile()
        elif priority == "empirical":
            if phase_cfg.empirical is not None:
                return phase_cfg.empirical
            return DomainPhaseProfile()
        elif priority == "user_override":
            return phase_cfg.user_override
        elif priority == "llm_suggested":
            return phase_cfg.llm_suggested
        else:
            raise ValueError(f"Unknown priority: {priority}")


# ---------------------------------------------------------------------------
# ConfigLoader
# ---------------------------------------------------------------------------


class ConfigLoader:
    def __init__(self, config_dir: str = "config/"):
        self.config_dir = Path(config_dir)

    def load(self) -> AppConfig:
        models_data = self._load_yaml("models.yaml")
        axes_data = self._load_yaml("axes.yaml")
        settings_data = self._load_yaml("settings.yaml")
        costs_data = self._load_yaml("costs.yaml")
        domains_data = self._load_yaml("domains.yaml")

        models = self._parse_models(models_data)
        axes = self._parse_axes(axes_data)
        settings = self._parse_settings(settings_data)
        costs = self._parse_costs(costs_data)
        domains = self._parse_domains(domains_data)

        return AppConfig(
            models=models,
            axes=axes,
            settings=settings,
            costs=costs,
            domains=domains,
        )

    def _load_yaml(self, filename: str) -> dict:
        path = self.config_dir / filename
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    # --- models ---

    def _parse_models(self, data: dict) -> List[ModelConfig]:
        models_list = data.get("models", [])
        seen_ids: set = set()
        result: List[ModelConfig] = []
        for m in models_list:
            mid = m["id"]
            if mid in seen_ids:
                raise ValueError(f"models.yaml: 重複するid '{mid}'")
            seen_ids.add(mid)
            if not m.get("model_name"):
                raise ValueError(f"models.yaml: model_name が空です (id={mid})")
            provider = m.get("provider", "")
            if provider not in VALID_PROVIDERS:
                raise ValueError(
                    f"models.yaml: provider '{provider}' は無効です (id={mid}). "
                    f"有効値: {VALID_PROVIDERS}"
                )
            result.append(
                ModelConfig(
                    id=mid,
                    enabled=m.get("enabled", False),
                    provider=provider,
                    model_name=m["model_name"],
                    display_name=m.get("display_name", m["model_name"]),
                    supports_batch=m.get("supports_batch", False),
                    context_window=m.get("context_window", 0),
                    notes=m.get("notes", ""),
                    vertex_ai=m.get("vertex_ai", False),
                )
            )
        return result

    # --- axes ---

    def _parse_axes(self, data: dict) -> AxesConfig:
        a = data.get("axes", {})

        mp_data = a.get("mp", {})
        mp = MpConfig(
            enabled=mp_data.get("enabled", False),
            thresholds=mp_data.get("thresholds", {}),
        )

        ta_data = a.get("ta", {})
        num_q = ta_data.get("num_questions", 0)
        if num_q <= 0 and ta_data.get("enabled", False):
            raise ValueError("axes.yaml: ta.num_questions は1以上が必要です")
        ta = TaConfig(
            enabled=ta_data.get("enabled", False),
            run_baseline=ta_data.get("run_baseline", True),
            run_persona=ta_data.get("run_persona", True),
            questions_file=ta_data.get("questions_file", ""),
            characters_file=ta_data.get("characters_file", ""),
            num_questions=num_q,
            temperature_baseline=ta_data.get("temperature_baseline", 0.0),
            temperature_persona=ta_data.get("temperature_persona", 0.0),
            judge_required=ta_data.get("judge_required", True),
        )

        tb_data = a.get("tb", {})
        tb = TbConfig(
            enabled=tb_data.get("enabled", False),
            run_baseline=tb_data.get("run_baseline", True),
            run_persona=tb_data.get("run_persona", True),
            scenarios_file=tb_data.get("scenarios_file", ""),
            characters_file=tb_data.get("characters_file", ""),
            temperature_generation=tb_data.get("temperature_generation", 0.7),
            temperature_others=tb_data.get("temperature_others", 0.0),
            repeat_generation=tb_data.get("repeat_generation", 3),
            repeat_others=tb_data.get("repeat_others", 1),
            judge_required=tb_data.get("judge_required", True),
            scenarios=tb_data.get("scenarios", {}),
            characters=tb_data.get("characters", {}),
            subtests=tb_data.get("subtests", {}),
        )

        tc_data = a.get("tc", {})
        tc = TcConfig(
            enabled=tc_data.get("enabled", False),
            run_baseline=tc_data.get("run_baseline", True),
            run_persona=tc_data.get("run_persona", True),
            conditions_file=tc_data.get("conditions_file", ""),
            characters_file=tc_data.get("characters_file", ""),
            repeat=tc_data.get("repeat", 3),
            judge_required=tc_data.get("judge_required", False),
            conditions=tc_data.get("conditions", {}),
        )

        return AxesConfig(mp=mp, ta=ta, tb=tb, tc=tc)

    # --- settings ---

    def _parse_settings(self, data: dict) -> SettingsConfig:
        ex = data.get("execution", {})
        execution = ExecutionConfig(
            batch=ex.get("batch", True),
            max_concurrent_requests=ex.get("max_concurrent_requests", 10),
            batch_check_interval_sec=ex.get("batch_check_interval_sec", 30),
            batch_timeout_sec=ex.get("batch_timeout_sec", 7200),
        )

        rt = data.get("retry", {})
        retry = RetryConfig(
            max_retries=rt.get("max_retries", 3),
            retry_delay_sec=rt.get("retry_delay_sec", 5),
            retry_on=rt.get("retry_on", []),
        )

        tmp = data.get("temperature", {})
        det = tmp.get("deterministic", 0.0)
        gen = tmp.get("generative", 0.7)
        if not (0.0 <= det <= 2.0):
            raise ValueError(
                f"settings.yaml: temperature.deterministic={det} は0.0〜2.0の範囲外です"
            )
        if not (0.0 <= gen <= 2.0):
            raise ValueError(
                f"settings.yaml: temperature.generative={gen} は0.0〜2.0の範囲外です"
            )
        temperature = TemperatureConfig(deterministic=det, generative=gen)

        out = data.get("output", {})
        output = OutputConfig(
            save_raw=out.get("save_raw", True),
            raw_dir=out.get("raw_dir", "results/raw/"),
            scores_db=out.get("scores_db", "results/scores/profiles.db"),
            logs_dir=out.get("logs_dir", "results/logs/"),
            reports_dir=out.get("reports_dir", "results/reports/"),
            report_format=out.get("report_format", "markdown"),
        )

        jd = data.get("judge", {})
        judge = JudgeConfig(
            method=jd.get("method", "multi_judge"),
            exclude_self=jd.get("exclude_self", False),
            score_scale=jd.get("score_scale", 5),
        )

        lg = data.get("logging", {})
        logging_cfg = LoggingConfig(
            level=lg.get("level", "INFO"),
            cost_tracking=lg.get("cost_tracking", True),
            time_tracking=lg.get("time_tracking", True),
        )

        ca = data.get("cache", {})
        cache = CacheConfig(
            enabled=ca.get("enabled", True),
            check_raw=ca.get("check_raw", True),
            check_scores=ca.get("check_scores", True),
        )

        th = data.get("thinking", {})
        thinking = ThinkingConfig(
            enabled=th.get("enabled", False),
            budget_tokens=th.get("budget_tokens", 1024),
        )

        return SettingsConfig(
            execution=execution,
            retry=retry,
            temperature=temperature,
            output=output,
            judge=judge,
            logging=logging_cfg,
            cache=cache,
            thinking=thinking,
        )

    # --- costs ---

    def _parse_costs(self, data: dict) -> CostsConfig:
        pricing_raw = data.get("pricing", {})
        pricing: Dict[str, PricingEntry] = {}
        for key, vals in pricing_raw.items():
            pricing[key] = PricingEntry(
                input=vals.get("input"),
                output=vals.get("output"),
                batch_input=vals.get("batch_input"),
                batch_output=vals.get("batch_output"),
            )
        mapping = data.get("model_name_to_pricing_key", {})
        return CostsConfig(pricing=pricing, model_name_to_pricing_key=mapping)

    # --- domains ---

    def _parse_domains(self, data: dict) -> DomainsConfig:
        domains_raw = data.get("domains", {})
        domains: Dict[str, DomainConfig] = {}
        for domain_name, domain_data in domains_raw.items():
            phases: Dict[str, DomainPhaseConfig] = {}
            for phase_name, phase_data in domain_data.get("phases", {}).items():
                if phase_name not in VALID_PHASES:
                    raise ValueError(
                        f"domains.yaml: phase '{phase_name}' は無効です (domain={domain_name}). "
                        f"有効値: {VALID_PHASES}"
                    )
                phases[phase_name] = DomainPhaseConfig(
                    llm_suggested=self._parse_profile(
                        phase_data.get("llm_suggested", {})
                    ),
                    user_override=self._parse_profile(
                        phase_data.get("user_override", {})
                    ),
                    empirical=self._parse_profile(phase_data.get("empirical"))
                    if phase_data.get("empirical")
                    else None,
                )
            domains[domain_name] = DomainConfig(
                name=domain_name,
                description=domain_data.get("description", ""),
                phases=phases,
            )
        return DomainsConfig(domains=domains)

    @staticmethod
    def _parse_profile(data: Any) -> DomainPhaseProfile:
        if not data or not isinstance(data, dict):
            return DomainPhaseProfile()
        return DomainPhaseProfile(
            regulatory_focus=data.get("regulatory_focus"),
            svo=data.get("svo"),
            schwartz_high=data.get("schwartz_high"),
            promotion_ratio=data.get("promotion_ratio"),
            pressure_resistance=data.get("pressure_resistance"),
            risk_preference=data.get("risk_preference"),
            instruction_loss_delta=data.get("instruction_loss_delta"),
            default_compliance=data.get("default_compliance"),
        )
