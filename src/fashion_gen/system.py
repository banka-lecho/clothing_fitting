"""Сборка всех компонентов системы из конфигурации."""

import torch

from fashion_gen.agents import Critic, ReferenceDescriber, ReferenceSelector, RequestInterpreter
from fashion_gen.config import AppConfig, PipelineSettings
from fashion_gen.models import FashionClipEncoder, ImageGenerator, PickScorer, VLMClient
from fashion_gen.personalization import FeedbackUpdater, ProfileBuilder
from fashion_gen.pipeline import FashionPipeline
from fashion_gen.schemas import GenerationResult
from fashion_gen.storage import ProfileStore


class FashionSystem:
    """Единая точка входа для интерфейса и экспериментов: держит модели и хранилище."""

    def __init__(self, config: AppConfig):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.config = config
        self.store = ProfileStore(config.paths.database, config.paths.storage_dir)

        vlm = VLMClient(config.vlm)
        self.encoder = FashionClipEncoder(config.scoring.fashion_clip_model, device)
        pick_scorer = PickScorer(config.scoring.pick_score_model, config.scoring.pick_score_processor, device)

        self.describer = ReferenceDescriber(vlm)
        self.critic = Critic(vlm, self.encoder, pick_scorer, config.critic.weights)
        self.profile_builder = ProfileBuilder(self.describer, self.encoder, self.store)
        self.feedback = FeedbackUpdater(self.encoder, self.store, self.profile_builder, config.profile)
        self.pipeline = FashionPipeline(
            interpreter=RequestInterpreter(vlm),
            selector=ReferenceSelector(self.encoder, config.profile.references_per_request),
            generator=ImageGenerator(config.generator, device),
            critic=self.critic,
            max_refinements=config.critic.max_refinements,
        )

    def generate(self, user_id: str, request: str, settings: PipelineSettings | None = None) -> GenerationResult:
        profile = self.store.load_profile(user_id)
        return self.pipeline.generate(request, profile, settings or self.config.pipeline)
