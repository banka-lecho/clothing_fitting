"""Агент-описатель: превращает фото понравившихся вещей в текстовый профиль стиля."""

from dataclasses import dataclass

from PIL import Image

from fashion_gen.agents import prompts
from fashion_gen.models import VLMClient


@dataclass
class ItemDescription:
    category: str
    description: str


class ReferenceDescriber:
    """Описывает отдельные вещи и обобщает описания в профиль стиля."""

    def __init__(self, vlm: VLMClient):
        self.vlm = vlm

    def describe(self, image: Image.Image) -> ItemDescription:
        data = self.vlm.ask_json(prompts.DESCRIBE_ITEM, "Describe this item.", image)
        return ItemDescription(
            category=data.get("category", "item"),
            description=data.get("description", ""),
        )

    def summarize(self, descriptions: list[str]) -> str:
        items = "\n".join(f"- {description}" for description in descriptions)
        return self.vlm.ask(prompts.SUMMARIZE_STYLE, f"Items the person likes:\n{items}").strip()
