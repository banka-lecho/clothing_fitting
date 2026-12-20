"""FashionCLIP: эмбеддинги изображений и текстов в общем пространстве."""

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class FashionClipEncoder:
    """Кодирует вещи и описания; векторы нормированы, поэтому сходство — скалярное произведение."""

    def __init__(self, model_name: str, device: str):
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    @torch.no_grad()
    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        return self._normalize(self.model.get_image_features(**inputs))

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        return self._normalize(self.model.get_text_features(**inputs))

    @staticmethod
    def _normalize(features: torch.Tensor) -> np.ndarray:
        return torch.nn.functional.normalize(features, dim=-1).float().cpu().numpy()
