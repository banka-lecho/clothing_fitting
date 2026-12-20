"""Ручная разметка атрибутов на сгенерированных картинках."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from fashion_gen.schemas import Attribute

ANNOTATION_COLUMNS = ["task_id", "set_name", "name", "value", "required", "label", "critic_passed"]
LABELS = ["да", "нет", "непонятно"]


@dataclass
class AnnotationTask:
    """Картинка и список атрибутов; вердикт критика хранится, но разметчику не показывается."""

    task_id: str
    set_name: str
    image_path: str
    request: str
    attributes: list[Attribute]
    critic_passed: list[bool]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "AnnotationTask":
        data = json.loads(line)
        data["attributes"] = [Attribute(**item) for item in data["attributes"]]
        return cls(**data)


class AnnotationSession:
    """Выдаёт неразмеченные задачи по очереди и сохраняет ответы в CSV."""

    def __init__(self, tasks_path: Path, annotations_path: Path):
        self.tasks_path = tasks_path
        self.annotations_path = annotations_path

    def next_task(self) -> AnnotationTask | None:
        done = self._done_task_ids()
        return next((task for task in self._load_tasks() if task.task_id not in done), None)

    def progress(self) -> tuple[int, int]:
        return len(self._done_task_ids()), len(self._load_tasks())

    def save(self, task: AnnotationTask, labels: list[str]) -> None:
        is_new_file = not self.annotations_path.exists()
        self.annotations_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.annotations_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=ANNOTATION_COLUMNS)
            if is_new_file:
                writer.writeheader()
            for attribute, label, critic_passed in zip(task.attributes, labels, task.critic_passed):
                writer.writerow({
                    "task_id": task.task_id,
                    "set_name": task.set_name,
                    "name": attribute.name,
                    "value": attribute.value,
                    "required": attribute.required,
                    "label": label,
                    "critic_passed": critic_passed,
                })

    def _load_tasks(self) -> list[AnnotationTask]:
        if not self.tasks_path.exists():
            return []
        with open(self.tasks_path, encoding="utf-8") as file:
            return [AnnotationTask.from_json(line) for line in file if line.strip()]

    def _done_task_ids(self) -> set[str]:
        if not self.annotations_path.exists():
            return set()
        with open(self.annotations_path, encoding="utf-8") as file:
            return {row["task_id"] for row in csv.DictReader(file)}
