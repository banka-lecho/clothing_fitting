"""Структуры данных, которыми обмениваются модули системы."""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Attribute:
    """Один проверяемый атрибут вещи, например color = camel."""

    name: str
    value: str
    required: bool = False

    def as_text(self) -> str:
        return f"{self.name}: {self.value}"


@dataclass
class ItemSpec:
    """Структурированное описание вещи, которое собирает интерпретатор."""

    attributes: list[Attribute]
    prompt: str
    negative_prompt: str
    profile_additions: list[str] = field(default_factory=list)

    def short_description(self) -> str:
        return " ".join(attribute.value for attribute in self.attributes)

    def value_of(self, name: str, default: str = "") -> str:
        return next((a.value for a in self.attributes if a.name == name), default)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ItemSpec":
        return cls(
            attributes=[Attribute(**item) for item in data.get("attributes", [])],
            prompt=data["prompt"],
            negative_prompt=data.get("negative_prompt", ""),
            profile_additions=data.get("profile_additions", []),
        )


@dataclass
class Reference:
    """Вещь из референсов пользователя: файл, описание и эмбеддинг FashionCLIP."""

    path: Path
    category: str
    description: str
    embedding: np.ndarray

    def load_image(self) -> Image.Image:
        return Image.open(self.path).convert("RGB")


@dataclass
class UserProfile:
    """Профиль вкуса: текстовое описание стиля, вектор стиля и референсы."""

    user_id: str
    style_description: str
    style_vector: np.ndarray | None
    references: list[Reference]

    @classmethod
    def empty(cls, user_id: str = "anonymous") -> "UserProfile":
        return cls(user_id=user_id, style_description="", style_vector=None, references=[])


@dataclass
class AttributeCheck:
    attribute: Attribute
    passed: bool

    def to_dict(self) -> dict:
        return {**asdict(self.attribute), "passed": self.passed}


@dataclass
class CandidateReport:
    """Изображение-кандидат и все оценки критика для него."""

    image: Image.Image
    seed: int
    iteration: int
    checks: list[AttributeCheck]
    text_similarity: float
    style_similarity: float
    aesthetic: float
    total: float = 0.0

    @property
    def attribute_accuracy(self) -> float:
        if not self.checks:
            return 0.0
        return sum(check.passed for check in self.checks) / len(self.checks)

    @property
    def required_passed(self) -> bool:
        return all(check.passed for check in self.checks if check.attribute.required)

    def failed_attributes(self) -> list[Attribute]:
        return [check.attribute for check in self.checks if not check.passed]

    def scores(self) -> dict:
        return {
            "attribute_accuracy": self.attribute_accuracy,
            "required_passed": self.required_passed,
            "text_similarity": self.text_similarity,
            "style_similarity": self.style_similarity,
            "aesthetic": self.aesthetic,
            "total": self.total,
        }


@dataclass
class GenerationResult:
    """Итог одного запроса: финальная спецификация, все кандидаты и выбранные."""

    request: str
    spec: ItemSpec
    references: list[Reference]
    candidates: list[CandidateReport]
    selected: list[CandidateReport]
    iterations: int
    timings: dict[str, float]
