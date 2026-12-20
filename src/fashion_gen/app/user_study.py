"""Пользовательское исследование (E5): слепой выбор между генерацией под свой и чужой профиль."""

import csv
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image

from fashion_gen.system import FashionSystem

STUDY_COLUMNS = [
    "timestamp", "user_id", "other_user_id", "request", "chose_own",
    "match_own", "match_other", "realism_own", "realism_other",
]


@dataclass
class StudyTrial:
    """Одна пара картинок: под профиль участника и под случайный чужой профиль."""

    user_id: str
    other_user_id: str
    request: str
    own_image: Image.Image
    other_image: Image.Image
    own_is_first: bool

    def ordered_images(self) -> tuple[Image.Image, Image.Image]:
        if self.own_is_first:
            return self.own_image, self.other_image
        return self.other_image, self.own_image


class UserStudy:
    """Готовит пары для участника и записывает ответы в CSV."""

    def __init__(self, system: FashionSystem, results_path: Path):
        self.system = system
        self.results_path = results_path

    def start_trial(self, user_id: str, request: str) -> StudyTrial:
        other_users = [user for user in self.system.store.list_users() if user != user_id]
        if not other_users:
            raise ValueError("Для исследования нужен хотя бы ещё один профиль")
        other_user_id = random.choice(other_users)
        own = self.system.generate(user_id, request)
        # Чужой профиль применяется к тому же тексту: отличается только персонализация
        other = self.system.pipeline.generate(
            request, self.system.store.load_profile(other_user_id), self.system.config.pipeline
        )
        return StudyTrial(
            user_id=user_id,
            other_user_id=other_user_id,
            request=request,
            own_image=own.selected[0].image,
            other_image=other.selected[0].image,
            own_is_first=random.random() < 0.5,
        )

    def save_answer(self, trial: StudyTrial, chosen: str, match: tuple[int, int], realism: tuple[int, int]) -> None:
        """chosen — «A» или «B»; оценки передаются в порядке показа картинок."""
        own_index = 0 if trial.own_is_first else 1
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "user_id": trial.user_id,
            "other_user_id": trial.other_user_id,
            "request": trial.request,
            "chose_own": chosen == ("A" if trial.own_is_first else "B"),
            "match_own": match[own_index],
            "match_other": match[1 - own_index],
            "realism_own": realism[own_index],
            "realism_other": realism[1 - own_index],
        }
        is_new_file = not self.results_path.exists()
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.results_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=STUDY_COLUMNS)
            if is_new_file:
                writer.writeheader()
            writer.writerow(row)
