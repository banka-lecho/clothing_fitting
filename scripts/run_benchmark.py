"""Прогоны для экспериментов. Этапы можно запускать по отдельности и прерывать."""

import argparse

from fashion_gen.config import AppConfig
from fashion_gen.experiments.plan import ExperimentPlan
from fashion_gen.system import FashionSystem

STAGES = {
    "profiles": ExperimentPlan.build_profiles,
    "main": ExperimentPlan.run_main,
    "ablations": ExperimentPlan.run_ablations,
    "sweep": ExperimentPlan.run_style_sweep,
    "edge": ExperimentPlan.run_edge_cases,
    "feedback": ExperimentPlan.run_feedback_simulation,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=STAGES, help="этапы в порядке запуска")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    plan = ExperimentPlan(FashionSystem(AppConfig.load(args.config)))
    for stage in args.stages:
        print(f"=== Этап: {stage} ===")
        STAGES[stage](plan)


if __name__ == "__main__":
    main()
