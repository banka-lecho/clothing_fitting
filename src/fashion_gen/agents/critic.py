"""Агент-критик: оценивает кандидатов и решает, какие показать пользователю."""

import numpy as np
from PIL import Image

from fashion_gen.agents import prompts
from fashion_gen.config import CriticWeights
from fashion_gen.models import FashionClipEncoder, PickScorer, VLMClient
from fashion_gen.schemas import Attribute, AttributeCheck, CandidateReport, ItemSpec


class Critic:
    """Считает четыре оценки: атрибуты (VQA), соответствие тексту, стиль пользователя, эстетику."""

    def __init__(self, vlm: VLMClient, encoder: FashionClipEncoder, pick_scorer: PickScorer, weights: CriticWeights):
        self.vlm = vlm
        self.encoder = encoder
        self.pick_scorer = pick_scorer
        self.weights = weights

    def check_attributes(self, image: Image.Image, attributes: list[Attribute]) -> list[AttributeCheck]:
        listing = "\n".join(f"{number}. {attribute.as_text()}" for number, attribute in enumerate(attributes, 1))
        data = self.vlm.ask_json(prompts.CHECK_ATTRIBUTES, f"Attributes:\n{listing}", image)
        passed_by_number = {int(answer["id"]): bool(answer["passed"]) for answer in data.get("answers", [])}
        return [
            AttributeCheck(attribute, passed_by_number.get(number, False))
            for number, attribute in enumerate(attributes, 1)
        ]

    def evaluate(
        self,
        spec: ItemSpec,
        images: list[Image.Image],
        seeds: list[int],
        iteration: int,
        style_vector: np.ndarray | None,
    ) -> list[CandidateReport]:
        image_embeddings = self.encoder.encode_images(images)
        text_embedding = self.encoder.encode_texts([spec.short_description()])[0]
        text_scores = image_embeddings @ text_embedding
        style_scores = image_embeddings @ style_vector if style_vector is not None else np.zeros(len(images))
        aesthetic_scores = self.pick_scorer.score(spec.prompt, images)

        reports = []
        for index, image in enumerate(images):
            report = CandidateReport(
                image=image,
                seed=seeds[index],
                iteration=iteration,
                checks=self.check_attributes(image, spec.attributes),
                text_similarity=float(text_scores[index]),
                style_similarity=float(style_scores[index]),
                aesthetic=float(aesthetic_scores[index]),
            )
            report.total = self._total_score(report)
            reports.append(report)
        return reports

    def _total_score(self, report: CandidateReport) -> float:
        # Оценки в разных шкалах, поэтому веса подбираются в конфиге
        return (
            self.weights.attributes * report.attribute_accuracy
            + self.weights.text * report.text_similarity
            + self.weights.style * report.style_similarity
            + self.weights.aesthetic * report.aesthetic
        )
