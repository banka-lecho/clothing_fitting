"""Клиент к Qwen2.5-VL, запущенной в vLLM с OpenAI-совместимым API."""

import base64
import io
import json

from openai import OpenAI
from PIL import Image

from fashion_gen.config import VLMConfig


class VLMClient:
    """Отправляет текст и (необязательно) изображение в VLM и возвращает ответ."""

    def __init__(self, config: VLMConfig):
        self.config = config
        self.client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    def ask(self, system_prompt: str, user_text: str, image: Image.Image | None = None) -> str:
        return self._complete(system_prompt, user_text, image, json_mode=False)

    def ask_json(self, system_prompt: str, user_text: str, image: Image.Image | None = None) -> dict:
        answer = self._complete(system_prompt, user_text, image, json_mode=True)
        return self._parse_json(answer)

    def _complete(self, system_prompt: str, user_text: str, image: Image.Image | None, json_mode: bool) -> str:
        content = [{"type": "text", "text": user_text}]
        if image is not None:
            content.insert(0, {"type": "image_url", "image_url": {"url": self._to_data_url(image)}})
        options = {"response_format": {"type": "json_object"}} if json_mode else {}
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **options,
        )
        return response.choices[0].message.content or ""

    def _to_data_url(self, image: Image.Image) -> str:
        # Уменьшаем картинку: так VLM тратит меньше токенов и отвечает быстрее
        image = image.copy()
        image.thumbnail((self.config.image_max_side, self.config.image_max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()

    @staticmethod
    def _parse_json(answer: str) -> dict:
        start, end = answer.find("{"), answer.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"VLM вернула не JSON: {answer[:200]}")
        return json.loads(answer[start : end + 1])
