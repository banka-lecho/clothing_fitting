"""Подготовка задач для ручной разметки и шаблона разбора граничных случаев."""

import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from fashion_gen.app.annotation import AnnotationTask
from fashion_gen.experiments.runner import ResultsRepository
from fashion_gen.schemas import Attribute


class AnnotationTaskBuilder:
    """Набор final — итоговые картинки (оценка E1), critic_check — все кандидаты (проверка критика)."""

    def __init__(self, repository: ResultsRepository, seed: int = 0):
        self.repository = repository
        self.random = random.Random(seed)

    def build(self, run_name: str, critic_check_prompts: int, output_path: Path) -> int:
        records_by_item = defaultdict(list)
        for record in self.repository.load(run_name):
            records_by_item[record["item_id"]].append(record)
        item_ids = sorted(records_by_item)

        tasks: dict[str, AnnotationTask] = {}
        for index, item_id in enumerate(item_ids):
            # Пользователь выбирается по кругу, чтобы все профили попали в разметку
            records = sorted(records_by_item[item_id], key=lambda record: record["user_id"])
            record = records[index % len(records)]
            self._add_task(tasks, record, ResultsRepository.final_candidate(record), "final")

        for item_id in self.random.sample(item_ids, min(critic_check_prompts, len(item_ids))):
            record = self.random.choice(records_by_item[item_id])
            for candidate in record["candidates"]:
                if candidate["iteration"] == 0:
                    self._add_task(tasks, record, candidate, "critic_check")

        shuffled = list(tasks.values())
        self.random.shuffle(shuffled)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(task.to_json() for task in shuffled) + "\n", encoding="utf-8")
        return len(shuffled)

    def build_edge_review(self, run_name: str, output_path: Path) -> None:
        """Шаблон таблицы, где вручную ставится вердикт ок / частично / провал."""
        rows = [
            {
                "item_id": record["item_id"],
                "case_type": record["case_type"],
                "user_id": record["user_id"],
                "request": record["request"],
                "image_path": ResultsRepository.final_candidate(record)["path"],
                "verdict": "",
                "comment": "",
            }
            for record in self.repository.load(run_name)
        ]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_path, index=False)

    @staticmethod
    def _add_task(tasks: dict[str, AnnotationTask], record: dict, candidate: dict, set_name: str) -> None:
        # Картинка, уже попавшая в набор final, повторно не размечается
        if candidate["path"] in tasks:
            return
        checks = candidate["benchmark_checks"]
        tasks[candidate["path"]] = AnnotationTask(
            task_id=candidate["path"],
            set_name=set_name,
            image_path=candidate["path"],
            request=record["request"],
            attributes=[Attribute(check["name"], check["value"], check["required"]) for check in checks],
            critic_passed=[check["passed"] for check in checks],
        )
