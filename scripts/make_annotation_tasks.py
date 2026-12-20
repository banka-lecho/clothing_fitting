"""Готовит задачи для вкладки «Разметка» и шаблон разбора граничных случаев."""

import argparse

from fashion_gen.config import AppConfig
from fashion_gen.experiments.annotation_tasks import AnnotationTaskBuilder
from fashion_gen.experiments.plan import EDGE_RUN, MAIN_RUN
from fashion_gen.experiments.runner import ResultsRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = AppConfig.load(args.config)
    repository = ResultsRepository(config.paths.results_dir)
    builder = AnnotationTaskBuilder(repository)

    tasks_path = config.experiments.annotations_dir / "tasks.jsonl"
    count = builder.build(MAIN_RUN, config.experiments.critic_check_prompts, tasks_path)
    print(f"Задач для разметки: {count} → {tasks_path}")

    if repository.exists(EDGE_RUN):
        edge_path = config.paths.results_dir / "report" / "edge_review.csv"
        builder.build_edge_review(EDGE_RUN, edge_path)
        print(f"Шаблон граничных случаев → {edge_path}")


if __name__ == "__main__":
    main()
