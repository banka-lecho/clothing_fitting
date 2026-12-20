"""Генератор изображений: SDXL с IP-Adapter в режиме InstantStyle."""

import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image
from transformers import CLIPVisionModelWithProjection

from fashion_gen.config import GeneratorConfig


class ImageGenerator:
    """Генерирует N кандидатов по промпту; стиль переносится из референсов пользователя."""

    def __init__(self, config: GeneratorConfig, device: str):
        self.config = config
        self.device = device
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            config.ip_adapter_repo, subfolder=config.image_encoder_subfolder, torch_dtype=torch.float16
        )
        self.pipeline = StableDiffusionXLPipeline.from_pretrained(
            config.model_id,
            image_encoder=image_encoder,
            torch_dtype=torch.float16,
            variant=config.variant,
            use_safetensors=True,
        ).to(device)
        self.pipeline.load_ip_adapter(
            config.ip_adapter_repo, subfolder="sdxl_models", weight_name=config.ip_adapter_weights
        )

    def seeds_for(self, iteration: int) -> list[int]:
        """Фиксированные сиды делают эксперименты воспроизводимыми."""
        start = self.config.base_seed + iteration * 1000
        return list(range(start, start + self.config.num_candidates))

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        style_images: list[Image.Image],
        style_strength: float,
        seeds: list[int],
    ) -> list[Image.Image]:
        self._set_style_strength(style_strength if style_images else 0.0)
        # IP-Adapter требует изображение даже при нулевой силе стиля, поэтому подаём белый фон
        adapter_images = style_images or [Image.new("RGB", (224, 224), "white")]
        output = self.pipeline(
            prompt=f"{prompt}, {self.config.prompt_suffix}",
            negative_prompt=f"{negative_prompt}, {self.config.base_negative_prompt}",
            ip_adapter_image=[adapter_images],
            num_images_per_prompt=len(seeds),
            generator=[torch.Generator(self.device).manual_seed(seed) for seed in seeds],
            num_inference_steps=self.config.steps,
            guidance_scale=self.config.guidance_scale,
            width=self.config.width,
            height=self.config.height,
        )
        return output.images

    def _set_style_strength(self, strength: float) -> None:
        # InstantStyle: адаптер влияет только на стилевой блок UNet, а форму вещи задаёт текст
        self.pipeline.set_ip_adapter_scale({"up": {"block_0": [0.0, strength, 0.0]}})
