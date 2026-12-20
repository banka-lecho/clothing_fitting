"""План прогонов для экспериментов: какие запросы под какими настройками генерировать."""

from fashion_gen.experiments.data import BenchmarkItem, BenchmarkLoader, Job, SyntheticUsers
from fashion_gen.experiments.feedback_simulation import FeedbackSimulation
from fashion_gen.experiments.runner import BenchmarkRunner, ResultsRepository
from fashion_gen.system import FashionSystem

MAIN_RUN = "main"
EDGE_RUN = "edge"


def ablation_run_name(name: str) -> str:
    return f"ablation_{name}"


def sweep_run_name(strength: float) -> str:
    return f"sweep_{strength:.1f}"


class ExperimentPlan:
    """Запускает этапы: профили, основной прогон, абляции, перебор силы стиля, граничные случаи, лайки."""

    def __init__(self, system: FashionSystem):
        self.system = system
        self.settings = system.config.pipeline
        self.experiments = system.config.experiments
        self.items = BenchmarkLoader.load(self.experiments.prompts_csv)
        self.users = SyntheticUsers.load(self.experiments.users_dir)
        self.runner = BenchmarkRunner(system, ResultsRepository(system.config.paths.results_dir))

    def build_profiles(self) -> None:
        for user in self.users:
            print(f"Профиль {user.user_id}: {len(user.profile_images)} фото")
            self.system.profile_builder.build(user.user_id, user.load_profile_images())

    def run_main(self) -> None:
        """E1, E2, E6: все запросы под каждым пользователем."""
        self.runner.run(MAIN_RUN, self.settings, self._jobs_for_all_users(self.items))

    def run_ablations(self) -> None:
        items = self.items[: self.experiments.ablation_prompts]
        for name, overrides in self.experiments.ablations.items():
            settings = self.settings.with_overrides(**overrides)
            self.runner.run(ablation_run_name(name), settings, self._jobs_for_all_users(items))

    def run_style_sweep(self) -> None:
        """E3: критик и уточнение выключены, чтобы видеть влияние силы стиля в чистом виде."""
        items = self.items[: self.experiments.sweep_prompts]
        for strength in self.experiments.style_sweep:
            settings = self.settings.with_overrides(style_strength=strength, use_critic=False, use_refinement=False)
            self.runner.run(sweep_run_name(strength), settings, self._jobs_for_all_users(items))

    def run_edge_cases(self) -> None:
        items = BenchmarkLoader.load(self.experiments.edge_cases_csv)
        self.runner.run(EDGE_RUN, self.settings, [Job(item.user_id, item) for item in items])

    def run_feedback_simulation(self) -> None:
        simulation = FeedbackSimulation(
            self.system,
            self.users,
            self.items,
            self.experiments.feedback_rounds,
            self.experiments.feedback_prompts_per_round,
        )
        simulation.run(self.system.config.paths.results_dir / "feedback" / "rounds.csv")

    def _jobs_for_all_users(self, items: list[BenchmarkItem]) -> list[Job]:
        return [Job(user.user_id, item) for item in items for user in self.users]
