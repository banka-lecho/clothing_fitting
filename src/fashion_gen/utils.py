"""Небольшие общие помощники."""

import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector if norm == 0 else vector / norm


def mean_direction(vectors: np.ndarray) -> np.ndarray:
    """Нормированное среднее эмбеддингов — «центр» стиля."""
    return normalize(np.asarray(vectors).mean(axis=0))


class StageTimer:
    """Суммирует время работы по этапам пайплайна."""

    def __init__(self):
        self.durations: dict[str, float] = defaultdict(float)

    @contextmanager
    def measure(self, stage: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.durations[stage] += time.perf_counter() - start

    def as_dict(self) -> dict[str, float]:
        return {**self.durations, "total": sum(self.durations.values())}
