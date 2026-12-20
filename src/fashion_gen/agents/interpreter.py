"""Агент-интерпретатор: запрос пользователя → атрибуты и промпт для генератора."""

from dataclasses import replace

from fashion_gen.agents import prompts
from fashion_gen.models import VLMClient
from fashion_gen.schemas import Attribute, ItemSpec


class RequestInterpreter:
    """Разбирает запрос, подмешивает профиль стиля и переписывает промпт после ошибок."""

    def __init__(self, vlm: VLMClient):
        self.vlm = vlm

    def interpret(self, request: str, style_description: str | None) -> ItemSpec:
        profile_text = style_description or "none"
        user_text = f"Request: {request}\nStyle profile: {profile_text}"
        return ItemSpec.from_dict(self.vlm.ask_json(prompts.INTERPRET_REQUEST, user_text))

    def refine(self, request: str, spec: ItemSpec, failed: list[Attribute]) -> ItemSpec:
        failed_text = "\n".join(f"- {attribute.as_text()}" for attribute in failed)
        user_text = (
            f"Request: {request}\n"
            f"Current prompt: {spec.prompt}\n"
            f"Current negative prompt: {spec.negative_prompt}\n"
            f"Failed attributes:\n{failed_text}"
        )
        data = self.vlm.ask_json(prompts.REFINE_PROMPT, user_text)
        # Атрибуты не меняются: переписываются только формулировки промптов
        return replace(spec, prompt=data["prompt"], negative_prompt=data.get("negative_prompt", spec.negative_prompt))
