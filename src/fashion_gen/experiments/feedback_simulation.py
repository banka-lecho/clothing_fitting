"""E4: симуляция лайков — приближается ли профиль к настоящему стилю пользователя."""

from pathlib import Path

import numpy as np
import pandas as pd

from fashion_gen.experiments.data import BenchmarkItem, SyntheticUser, encode_image_files
from fashion_gen.system import FashionSystem
from fashion_gen.utils import mean_direction


class FeedbackSimulation:
    """Каждый раунд: генерация → оценка сходства со скрытыми референсами → лайк лучшей половины."""

    def __init__(
        self,
        system: FashionSystem,
        users: list[SyntheticUser],
        items: list[BenchmarkItem],
        rounds: int,
        prompts_per_round: int,
    ):
        self.system = system
        self.users = users
        self.items = items
        self.rounds = rounds
        self.prompts_per_round = prompts_per_round

    def run(self, output_path: Path) -> None:
        rows = []
        for user in self.users:
            rows.extend(self._simulate_user(user))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_path, index=False)

    def _simulate_user(self, user: SyntheticUser) -> list[dict]:
        hidden_style = mean_direction(encode_image_files(self.system.encoder, user.hidden_images))
        # Работаем с копией профиля, чтобы не испортить исходный
        simulation_id = f"{user.user_id}__feedback_simulation"
        self.system.store.copy_profile(user.user_id, simulation_id)
        rows = []
        try:
            for round_number in range(self.rounds + 1):
                results = [self.system.generate(simulation_id, item.request) for item in self._items_for(round_number)]
                images = [result.selected[0].image for result in results]
                similarities = self.system.encoder.encode_images(images) @ hidden_style
                rows.append({
                    "user_id": user.user_id,
                    "round": round_number,
                    "hidden_similarity": float(similarities.mean()),
                })
                if round_number == self.rounds:
                    break
                threshold = np.median(similarities)
                for result, image, similarity in zip(results, images, similarities):
                    self.system.feedback.apply(simulation_id, image, result.spec, liked=similarity >= threshold)
        finally:
            self.system.store.delete_user(simulation_id)
        return rows

    def _items_for(self, round_number: int) -> list[BenchmarkItem]:
        """В каждом раунде новые запросы, чтобы рост не объяснялся повтором тех же."""
        start = round_number * self.prompts_per_round
        return [self.items[(start + offset) % len(self.items)] for offset in range(self.prompts_per_round)]
