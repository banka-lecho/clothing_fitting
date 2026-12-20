"""Построение профиля пользователя по фото понравившихся вещей."""

from PIL import Image

from fashion_gen.agents import ReferenceDescriber
from fashion_gen.models import FashionClipEncoder
from fashion_gen.schemas import Reference, UserProfile
from fashion_gen.storage import ProfileStore
from fashion_gen.utils import mean_direction


class ProfileBuilder:
    """Создаёт текстовый профиль (через VLM) и вектор профиля (через FashionCLIP)."""

    def __init__(self, describer: ReferenceDescriber, encoder: FashionClipEncoder, store: ProfileStore):
        self.describer = describer
        self.encoder = encoder
        self.store = store

    def build(self, user_id: str, images: list[Image.Image]) -> UserProfile:
        self.store.delete_user(user_id)
        embeddings = self.encoder.encode_images(images)
        descriptions = []
        for image, embedding in zip(images, embeddings):
            item = self.describer.describe(image)
            path = self.store.save_image(user_id, image, "references")
            self.store.add_reference(user_id, Reference(path, item.category, item.description, embedding))
            descriptions.append(item.description)
        style_description = self.describer.summarize(descriptions)
        self.store.save_user(user_id, style_description, mean_direction(embeddings))
        return self.store.load_profile(user_id)

    def refresh_description(self, user_id: str) -> None:
        """Пересобирает текстовый профиль с учётом новых понравившихся вещей."""
        profile = self.store.load_profile(user_id)
        descriptions = [reference.description for reference in profile.references]
        self.store.save_user(user_id, self.describer.summarize(descriptions), profile.style_vector)
