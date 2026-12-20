"""Селектор референсов: выбирает вещи профиля, ближайшие к запросу."""

import numpy as np

from fashion_gen.models import FashionClipEncoder
from fashion_gen.schemas import Reference


class ReferenceSelector:
    """Отбирает несколько релевантных референсов, чтобы в генерацию не «утекали» чужие предметы."""

    def __init__(self, encoder: FashionClipEncoder, count: int):
        self.encoder = encoder
        self.count = count

    def select(self, description: str, references: list[Reference]) -> list[Reference]:
        if len(references) <= self.count:
            return references
        query = self.encoder.encode_texts([description])[0]
        similarities = np.stack([reference.embedding for reference in references]) @ query
        best_indices = np.argsort(similarities)[::-1][: self.count]
        return [references[index] for index in best_indices]
