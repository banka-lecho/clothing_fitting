"""PickScore: модель человеческих предпочтений, используется как оценка эстетики."""

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


class PickScorer:
    """Возвращает косинусное сходство PickScore между промптом и каждым изображением."""

    def __init__(self, model_name: str, processor_name: str, device: str):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(processor_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()

    @torch.no_grad()
    def score(self, prompt: str, images: list[Image.Image]) -> list[float]:
        image_inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        text_inputs = self.processor(
            text=prompt, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        image_embeddings = torch.nn.functional.normalize(self.model.get_image_features(**image_inputs), dim=-1)
        text_embeddings = torch.nn.functional.normalize(self.model.get_text_features(**text_inputs), dim=-1)
        return (image_embeddings @ text_embeddings.T).squeeze(-1).float().cpu().tolist()
