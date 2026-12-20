"""Данные для экспериментов: бенчмарк запросов и синтетические пользователи."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from fashion_gen.models import FashionClipEncoder
from fashion_gen.schemas import Attribute

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SIMPLE_ATTRIBUTES = ["category", "color", "material", "fit", "pattern"]


@dataclass
class BenchmarkItem:
    """Запрос с эталонными атрибутами; user_id и case_type заполняются только для граничных случаев."""

    item_id: str
    request: str
    difficulty: str
    attributes: list[Attribute]
    user_id: str = ""
    case_type: str = ""


@dataclass
class Job:
    """Одно задание прогона: запрос под профилем конкретного пользователя."""

    user_id: str
    item: BenchmarkItem

    @property
    def key(self) -> str:
        return f"{self.user_id}/{self.item.item_id}"


class BenchmarkLoader:
    """Читает CSV бенчмарка: детали разделяются «;», в must перечислены обязательные атрибуты."""

    @staticmethod
    def load(path: Path) -> list[BenchmarkItem]:
        with open(path, encoding="utf-8") as file:
            return [BenchmarkLoader._parse_row(row) for row in csv.DictReader(file)]

    @staticmethod
    def _parse_row(row: dict) -> BenchmarkItem:
        required = {name.strip() for name in row.get("must", "").split(";") if name.strip()}
        attributes = [
            Attribute(name, row[name].strip(), name in required)
            for name in SIMPLE_ATTRIBUTES
            if row.get(name, "").strip()
        ]
        details = [detail.strip() for detail in row.get("details", "").split(";") if detail.strip()]
        attributes += [Attribute("detail", detail, "details" in required) for detail in details]
        return BenchmarkItem(
            item_id=row["id"],
            request=row["request"],
            difficulty=row.get("difficulty", ""),
            attributes=attributes,
            user_id=row.get("user_id", ""),
            case_type=row.get("case_type", ""),
        )


@dataclass
class SyntheticUser:
    """Пользователь бенчмарка: фото для профиля и скрытые фото для проверки стиля."""

    user_id: str
    profile_images: list[Path]
    hidden_images: list[Path]

    def load_profile_images(self) -> list[Image.Image]:
        return [Image.open(path).convert("RGB") for path in self.profile_images]


class SyntheticUsers:
    """Читает папку вида users/<user_id>/{profile,hidden}/*.jpg."""

    @staticmethod
    def load(users_dir: Path) -> list[SyntheticUser]:
        users = []
        for user_dir in sorted(path for path in users_dir.iterdir() if path.is_dir()):
            users.append(SyntheticUser(
                user_id=user_dir.name,
                profile_images=_list_images(user_dir / "profile"),
                hidden_images=_list_images(user_dir / "hidden"),
            ))
        return users


def encode_image_files(encoder: FashionClipEncoder, paths: list[Path | str], batch_size: int = 32) -> np.ndarray:
    """Эмбеддинги файлов изображений пачками, чтобы не держать всё в памяти."""
    batches = []
    for start in range(0, len(paths), batch_size):
        images = [Image.open(path).convert("RGB") for path in paths[start : start + batch_size]]
        batches.append(encoder.encode_images(images))
    return np.concatenate(batches)


def _list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
