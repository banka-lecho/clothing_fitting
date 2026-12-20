"""Конфигурация проекта: dataclass-структуры, заполняемые из YAML."""

from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path

import yaml


@dataclass
class PathsConfig:
    storage_dir: Path
    database: Path
    results_dir: Path


@dataclass
class VLMConfig:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    temperature: float = 0.2
    max_tokens: int = 1024
    image_max_side: int = 768


@dataclass
class GeneratorConfig:
    model_id: str
    variant: str
    ip_adapter_repo: str
    ip_adapter_weights: str
    image_encoder_subfolder: str
    steps: int
    guidance_scale: float
    width: int
    height: int
    num_candidates: int
    base_seed: int
    prompt_suffix: str
    base_negative_prompt: str


@dataclass
class ScoringConfig:
    fashion_clip_model: str
    pick_score_model: str
    pick_score_processor: str


@dataclass
class CriticWeights:
    attributes: float
    text: float
    style: float
    aesthetic: float


@dataclass
class CriticConfig:
    max_refinements: int
    weights: CriticWeights


@dataclass
class ProfileConfig:
    references_per_request: int
    like_weight: float
    dislike_weight: float
    resummarize_every: int


@dataclass
class PipelineSettings:
    """Переключатели модулей пайплайна; через них же делаются абляции."""

    use_profile_text: bool = True
    use_style_adapter: bool = True
    use_reference_selection: bool = True
    use_critic: bool = True
    use_refinement: bool = True
    style_strength: float = 0.6
    results_to_show: int = 2

    def with_overrides(self, **overrides) -> "PipelineSettings":
        return replace(self, **overrides)


@dataclass
class ExperimentsConfig:
    prompts_csv: Path
    edge_cases_csv: Path
    users_dir: Path
    annotations_dir: Path
    ablations: dict[str, dict] = field(default_factory=dict)
    ablation_prompts: int = 30
    style_sweep: list[float] = field(default_factory=list)
    sweep_prompts: int = 10
    feedback_rounds: int = 5
    feedback_prompts_per_round: int = 4
    critic_check_prompts: int = 25
    gpu_price_per_hour: float = 1.0


@dataclass
class AppConfig:
    paths: PathsConfig
    vlm: VLMConfig
    generator: GeneratorConfig
    scoring: ScoringConfig
    critic: CriticConfig
    profile: ProfileConfig
    pipeline: PipelineSettings
    experiments: ExperimentsConfig

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        with open(path, encoding="utf-8") as file:
            return _from_dict(cls, yaml.safe_load(file))


def _from_dict(cls, data: dict):
    """Рекурсивно создаёт dataclass из словаря, приводя пути к Path."""
    values = {}
    for item in fields(cls):
        if item.name not in data:
            continue
        value = data[item.name]
        if is_dataclass(item.type):
            value = _from_dict(item.type, value)
        elif item.type is Path:
            value = Path(value)
        values[item.name] = value
    return cls(**values)
