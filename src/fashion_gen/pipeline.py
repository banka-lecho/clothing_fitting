"""Главный пайплайн: запрос → атрибуты → генерация → критика → уточнение → лучшие изображения."""

from fashion_gen.agents import Critic, ReferenceSelector, RequestInterpreter
from fashion_gen.config import PipelineSettings
from fashion_gen.models import ImageGenerator
from fashion_gen.schemas import CandidateReport, GenerationResult, ItemSpec, Reference, UserProfile
from fashion_gen.utils import StageTimer


class FashionPipeline:
    """Связывает агентов и генератор; модули включаются и выключаются через PipelineSettings."""

    def __init__(
        self,
        interpreter: RequestInterpreter,
        selector: ReferenceSelector,
        generator: ImageGenerator,
        critic: Critic,
        max_refinements: int,
    ):
        self.interpreter = interpreter
        self.selector = selector
        self.generator = generator
        self.critic = critic
        self.max_refinements = max_refinements

    def generate(self, request: str, profile: UserProfile, settings: PipelineSettings) -> GenerationResult:
        timer = StageTimer()
        with timer.measure("interpret"):
            style_description = profile.style_description if settings.use_profile_text else None
            spec = self.interpreter.interpret(request, style_description)
        with timer.measure("select_references"):
            references = self._choose_references(spec, profile, settings)
            style_images = [reference.load_image() for reference in references]

        candidates: list[CandidateReport] = []
        attempts = self._attempts(settings)
        for iteration in range(attempts):
            seeds = self.generator.seeds_for(iteration)
            with timer.measure("generate"):
                images = self.generator.generate(
                    spec.prompt, spec.negative_prompt, style_images, settings.style_strength, seeds
                )
            with timer.measure("critic"):
                batch = self.critic.evaluate(spec, images, seeds, iteration, profile.style_vector)
            candidates.extend(batch)

            is_last = iteration == attempts - 1
            if is_last or any(candidate.required_passed for candidate in batch):
                break
            with timer.measure("refine"):
                best = max(batch, key=lambda candidate: candidate.total)
                spec = self.interpreter.refine(request, spec, best.failed_attributes())

        return GenerationResult(
            request=request,
            spec=spec,
            references=references,
            candidates=candidates,
            selected=self._select(candidates, settings),
            iterations=iteration + 1,
            timings=timer.as_dict(),
        )

    def _attempts(self, settings: PipelineSettings) -> int:
        # Цикл уточнения опирается на вердикт критика, поэтому без критика он невозможен
        if settings.use_critic and settings.use_refinement:
            return self.max_refinements + 1
        return 1

    def _choose_references(self, spec: ItemSpec, profile: UserProfile, settings: PipelineSettings) -> list[Reference]:
        if not settings.use_style_adapter:
            return []
        if settings.use_reference_selection:
            return self.selector.select(spec.short_description(), profile.references)
        return profile.references

    @staticmethod
    def _select(candidates: list[CandidateReport], settings: PipelineSettings) -> list[CandidateReport]:
        if not settings.use_critic:
            return candidates[: settings.results_to_show]
        ranked = sorted(candidates, key=lambda c: (c.required_passed, c.total), reverse=True)
        return ranked[: settings.results_to_show]
