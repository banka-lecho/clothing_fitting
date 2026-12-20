"""Анализ прогонов: таблицы и графики для экспериментов E1–E6."""

from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fashion_gen.config import AppConfig
from fashion_gen.experiments.data import SyntheticUser, SyntheticUsers, encode_image_files
from fashion_gen.experiments.plan import EDGE_RUN, MAIN_RUN, ablation_run_name, sweep_run_name
from fashion_gen.experiments.runner import ResultsRepository
from fashion_gen.models import FashionClipEncoder
from fashion_gen.utils import mean_direction


class ReportWriter:
    """Сохраняет таблицы (CSV) и графики (PNG) в results/report."""

    def __init__(self, report_dir: Path):
        self.report_dir = report_dir
        self.report_dir.mkdir(parents=True, exist_ok=True)

    def table(self, frame: pd.DataFrame, name: str) -> None:
        frame.to_csv(self.report_dir / f"{name}.csv", index=False)
        print(f"\n== {name} ==\n{frame.to_string(index=False)}")

    def figure(self, figure: plt.Figure, name: str) -> None:
        figure.savefig(self.report_dir / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(figure)


class HiddenStyles:
    """Центры стиля пользователей по скрытым референсам, которых система не видела."""

    def __init__(self, encoder: FashionClipEncoder, users: list[SyntheticUser]):
        self.encoder = encoder
        self.user_ids = [user.user_id for user in users]
        self.matrix = np.stack([mean_direction(encode_image_files(encoder, user.hidden_images)) for user in users])

    def similarities(self, image_paths: list[str]) -> np.ndarray:
        """Матрица сходства: строка — картинка, столбец — пользователь."""
        return encode_image_files(self.encoder, image_paths) @ self.matrix.T

    def own_similarity(self, image_paths: list[str], user_ids: list[str]) -> np.ndarray:
        columns = [self.user_ids.index(user_id) for user_id in user_ids]
        return self.similarities(image_paths)[np.arange(len(columns)), columns]


def final_checks_frame(repository: ResultsRepository, run_name: str) -> pd.DataFrame:
    """Одна строка на атрибут итоговой картинки: выполнен ли он по мнению критика."""
    rows = []
    for record in repository.load(run_name):
        for check in ResultsRepository.final_candidate(record)["benchmark_checks"]:
            rows.append({
                "run": run_name,
                "user_id": record["user_id"],
                "difficulty": record["difficulty"],
                "attribute": check["name"],
                "passed": check["passed"],
            })
    return pd.DataFrame(rows)


class AttributeAccuracyAnalysis:
    """E1: точность атрибутов по критику и по ручной разметке, плюс согласие критика с человеком."""

    def __init__(self, repository: ResultsRepository, writer: ReportWriter, annotations_path: Path):
        self.repository = repository
        self.writer = writer
        self.annotations_path = annotations_path

    def run(self, run_names: list[str]) -> None:
        frame = pd.concat([final_checks_frame(self.repository, run) for run in run_names])
        self.writer.table(frame.groupby("run")["passed"].mean().reset_index(), "e1_auto_accuracy_by_run")
        main = frame[frame["run"] == MAIN_RUN]
        self.writer.table(main.groupby("attribute")["passed"].mean().reset_index(), "e1_auto_accuracy_by_attribute")
        self.writer.table(main.groupby("difficulty")["passed"].mean().reset_index(), "e1_auto_accuracy_by_difficulty")
        if self.annotations_path.exists():
            self._manual_results()

    def _manual_results(self) -> None:
        annotations = pd.read_csv(self.annotations_path)
        clear = annotations[annotations["label"] != "непонятно"].copy()
        clear["human_passed"] = clear["label"] == "да"
        clear["critic_passed"] = clear["critic_passed"].astype(str) == "True"
        clear["agree"] = clear["human_passed"] == clear["critic_passed"]

        final = clear[clear["set_name"] == "final"]
        self.writer.table(final.groupby("name")["human_passed"].mean().reset_index(), "e1_manual_accuracy_by_attribute")
        self.writer.table(
            pd.DataFrame([{
                "manual_accuracy": final["human_passed"].mean(),
                "labels": len(final),
                "unclear_share": (annotations["label"] == "непонятно").mean(),
            }]),
            "e1_manual_accuracy",
        )
        self.writer.table(clear.groupby("name")["agree"].mean().reset_index(), "e1_critic_agreement_by_attribute")
        self.writer.table(pd.DataFrame([{"critic_agreement": clear["agree"].mean(), "labels": len(clear)}]),
                          "e1_critic_agreement")


class PersonalizationAnalysis:
    """E2: картинка под профилем пользователя ближе к его скрытому стилю, чем к чужим."""

    def __init__(self, repository: ResultsRepository, writer: ReportWriter, styles: HiddenStyles):
        self.repository = repository
        self.writer = writer
        self.styles = styles

    def run(self) -> None:
        records = self.repository.load(MAIN_RUN)
        paths = [ResultsRepository.final_candidate(record)["path"] for record in records]
        similarities = self.styles.similarities(paths)
        rows = []
        for record, row in zip(records, similarities):
            own_index = self.styles.user_ids.index(record["user_id"])
            rows.append({
                "user_id": record["user_id"],
                "own_similarity": row[own_index],
                "other_similarity": np.delete(row, own_index).mean(),
                "identified": int(np.argmax(row)) == own_index,
            })
        frame = pd.DataFrame(rows)
        by_user = frame.groupby("user_id")[["own_similarity", "other_similarity", "identified"]].mean().reset_index()
        self.writer.table(by_user, "e2_personalization_by_user")
        self.writer.table(
            pd.DataFrame([{
                "identification_accuracy": frame["identified"].mean(),
                "chance_level": 1 / len(self.styles.user_ids),
                "mean_margin": (frame["own_similarity"] - frame["other_similarity"]).mean(),
            }]),
            "e2_personalization",
        )
        figure, axis = plt.subplots(figsize=(7, 4))
        positions = np.arange(len(by_user))
        axis.bar(positions - 0.2, by_user["own_similarity"], width=0.4, label="свой профиль")
        axis.bar(positions + 0.2, by_user["other_similarity"], width=0.4, label="чужие профили")
        axis.set_xticks(positions, by_user["user_id"])
        axis.set_ylabel("сходство со скрытыми референсами")
        axis.legend()
        self.writer.figure(figure, "e2_personalization")


class StyleSweepAnalysis:
    """E3: компромисс между переносом стиля и выполнением атрибутов при разной силе стиля."""

    def __init__(self, repository: ResultsRepository, writer: ReportWriter, styles: HiddenStyles):
        self.repository = repository
        self.writer = writer
        self.styles = styles

    def run(self, strengths: list[float]) -> None:
        rows = []
        for strength in strengths:
            run_name = sweep_run_name(strength)
            if not self.repository.exists(run_name):
                continue
            records = self.repository.load(run_name)
            paths = [ResultsRepository.final_candidate(record)["path"] for record in records]
            own = self.styles.own_similarity(paths, [record["user_id"] for record in records])
            rows.append({
                "style_strength": strength,
                "attribute_accuracy": final_checks_frame(self.repository, run_name)["passed"].mean(),
                "style_similarity": own.mean(),
            })
        if not rows:
            return
        frame = pd.DataFrame(rows)
        self.writer.table(frame, "e3_style_sweep")
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.plot(frame["style_similarity"], frame["attribute_accuracy"], marker="o")
        for _, row in frame.iterrows():
            axis.annotate(f"{row['style_strength']:.1f}", (row["style_similarity"], row["attribute_accuracy"]))
        axis.set_xlabel("сходство со стилем пользователя")
        axis.set_ylabel("точность атрибутов")
        self.writer.figure(figure, "e3_style_sweep")


class FeedbackAnalysis:
    """E4: рост сходства со стилем пользователя по раундам лайков."""

    def __init__(self, writer: ReportWriter, rounds_path: Path):
        self.writer = writer
        self.rounds_path = rounds_path

    def run(self) -> None:
        if not self.rounds_path.exists():
            return
        frame = pd.read_csv(self.rounds_path)
        by_round = frame.groupby("round")["hidden_similarity"].agg(["mean", "std"]).reset_index()
        self.writer.table(by_round, "e4_feedback")
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.errorbar(by_round["round"], by_round["mean"], yerr=by_round["std"], marker="o", capsize=3)
        axis.set_xlabel("раунд обратной связи")
        axis.set_ylabel("сходство со скрытыми референсами")
        self.writer.figure(figure, "e4_feedback")


class UserStudyAnalysis:
    """E5: как часто участники выбирают генерацию под свой профиль, и оценки качества."""

    def __init__(self, writer: ReportWriter, study_path: Path):
        self.writer = writer
        self.study_path = study_path

    def run(self) -> None:
        if not self.study_path.exists():
            return
        frame = pd.read_csv(self.study_path)
        chose_own = frame["chose_own"].astype(str) == "True"
        self.writer.table(
            pd.DataFrame([{
                "answers": len(frame),
                "participants": frame["user_id"].nunique(),
                "chose_own_share": chose_own.mean(),
                "p_value_vs_chance": self._binomial_p_value(int(chose_own.sum()), len(frame)),
                "match_own": frame["match_own"].mean(),
                "match_other": frame["match_other"].mean(),
                "realism_own": frame["realism_own"].mean(),
                "realism_other": frame["realism_other"].mean(),
            }]),
            "e5_user_study",
        )

    @staticmethod
    def _binomial_p_value(successes: int, total: int) -> float:
        """Односторонний биномиальный тест против случайного выбора (p = 0.5)."""
        return sum(comb(total, k) for k in range(successes, total + 1)) / 2**total


class PerformanceAnalysis:
    """E6: время по этапам, итерации, память и стоимость одного запроса."""

    def __init__(self, repository: ResultsRepository, writer: ReportWriter, gpu_price_per_hour: float):
        self.repository = repository
        self.writer = writer
        self.gpu_price_per_hour = gpu_price_per_hour

    def run(self) -> None:
        records = self.repository.load(MAIN_RUN)
        timings = pd.DataFrame([record["timings"] for record in records]).fillna(0.0)
        self.writer.table(timings.mean().rename_axis("stage").reset_index(name="seconds"), "e6_timings")
        mean_total = timings["total"].mean()
        self.writer.table(
            pd.DataFrame([{
                "mean_seconds_per_request": mean_total,
                "mean_iterations": np.mean([record["iterations"] for record in records]),
                "refinement_share": np.mean([record["iterations"] > 1 for record in records]),
                "peak_vram_gb_app": max(record["peak_vram_gb"] for record in records),
                "cost_per_request_usd": mean_total / 3600 * self.gpu_price_per_hour,
            }]),
            "e6_performance",
        )


class ReportBuilder:
    """Запускает все анализы, для которых уже есть данные."""

    def __init__(self, config: AppConfig, encoder: FashionClipEncoder):
        results_dir = config.paths.results_dir
        experiments = config.experiments
        self.config = config
        self.repository = ResultsRepository(results_dir)
        self.writer = ReportWriter(results_dir / "report")
        self.styles = HiddenStyles(encoder, SyntheticUsers.load(experiments.users_dir))
        self.annotations_path = experiments.annotations_dir / "annotations.csv"
        self.rounds_path = results_dir / "feedback" / "rounds.csv"
        self.study_path = results_dir / "user_study.csv"

    def build(self) -> None:
        experiments = self.config.experiments
        if self.repository.exists(MAIN_RUN):
            ablation_runs = [ablation_run_name(name) for name in experiments.ablations]
            runs = [MAIN_RUN] + [run for run in ablation_runs if self.repository.exists(run)]
            AttributeAccuracyAnalysis(self.repository, self.writer, self.annotations_path).run(runs)
            PersonalizationAnalysis(self.repository, self.writer, self.styles).run()
            PerformanceAnalysis(self.repository, self.writer, experiments.gpu_price_per_hour).run()
        StyleSweepAnalysis(self.repository, self.writer, self.styles).run(experiments.style_sweep)
        FeedbackAnalysis(self.writer, self.rounds_path).run()
        UserStudyAnalysis(self.writer, self.study_path).run()
        if self.repository.exists(EDGE_RUN):
            print(f"\nГраничные случаи: заполните вердикты в {self.writer.report_dir / 'edge_review.csv'}")
