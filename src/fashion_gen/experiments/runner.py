"""Прогон бенчмарка через систему с сохранением картинок и JSONL-записей."""

import json
from pathlib import Path

import torch

from fashion_gen.config import PipelineSettings
from fashion_gen.experiments.data import Job
from fashion_gen.schemas import CandidateReport, GenerationResult
from fashion_gen.system import FashionSystem


class ResultsRepository:
    """Читает результаты прогонов: results/<run>/records.jsonl."""

    def __init__(self, results_dir: Path):
        self.results_dir = results_dir

    def records_path(self, run_name: str) -> Path:
        return self.results_dir / run_name / "records.jsonl"

    def exists(self, run_name: str) -> bool:
        return self.records_path(run_name).exists()

    def load(self, run_name: str) -> list[dict]:
        with open(self.records_path(run_name), encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]

    @staticmethod
    def final_candidate(record: dict) -> dict:
        """Картинка, которую система показала первой."""
        selected = [candidate for candidate in record["candidates"] if candidate["selected_rank"] is not None]
        return min(selected, key=lambda candidate: candidate["selected_rank"])


class BenchmarkRunner:
    """Выполняет задания; повторный запуск пропускает уже готовые, поэтому прогон можно прерывать."""

    def __init__(self, system: FashionSystem, repository: ResultsRepository):
        self.system = system
        self.repository = repository

    def run(self, run_name: str, settings: PipelineSettings, jobs: list[Job]) -> None:
        records_path = self.repository.records_path(run_name)
        records_path.parent.mkdir(parents=True, exist_ok=True)
        done = self._done_keys(run_name)
        for number, job in enumerate(jobs, 1):
            if job.key in done:
                continue
            print(f"[{run_name}] {number}/{len(jobs)} {job.key}")
            record = self._run_job(run_name, settings, job)
            with open(records_path, "a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _run_job(self, run_name: str, settings: PipelineSettings, job: Job) -> dict:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        result = self.system.generate(job.user_id, job.item.request, settings)
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0

        image_dir = self.repository.results_dir / run_name / job.user_id / job.item.item_id
        image_dir.mkdir(parents=True, exist_ok=True)
        return {
            "run": run_name,
            "user_id": job.user_id,
            "item_id": job.item.item_id,
            "request": job.item.request,
            "difficulty": job.item.difficulty,
            "case_type": job.item.case_type,
            "spec": result.spec.to_dict(),
            "references": [str(reference.path) for reference in result.references],
            "iterations": result.iterations,
            "timings": result.timings,
            "peak_vram_gb": peak_vram_gb,
            "candidates": [self._candidate_record(candidate, result, job, image_dir) for candidate in result.candidates],
        }

    def _candidate_record(self, candidate: CandidateReport, result: GenerationResult, job: Job, image_dir: Path) -> dict:
        path = image_dir / f"iter{candidate.iteration}_seed{candidate.seed}.png"
        candidate.image.save(path)
        # Проверяем эталонные атрибуты бенчмарка, а не те, что извлёк интерпретатор
        benchmark_checks = self.system.critic.check_attributes(candidate.image, job.item.attributes)
        selected_rank = next((rank for rank, chosen in enumerate(result.selected) if chosen is candidate), None)
        return {
            "path": str(path),
            "seed": candidate.seed,
            "iteration": candidate.iteration,
            "selected_rank": selected_rank,
            "scores": candidate.scores(),
            "benchmark_checks": [check.to_dict() for check in benchmark_checks],
        }

    def _done_keys(self, run_name: str) -> set[str]:
        if not self.repository.exists(run_name):
            return set()
        return {f"{record['user_id']}/{record['item_id']}" for record in self.repository.load(run_name)}
