"""Обновление профиля по лайкам и дизлайкам — без обучения, арифметикой над эмбеддингами."""

from PIL import Image

from fashion_gen.config import ProfileConfig
from fashion_gen.models import FashionClipEncoder
from fashion_gen.personalization.profile_builder import ProfileBuilder
from fashion_gen.schemas import ItemSpec, Reference
from fashion_gen.storage import ProfileStore
from fashion_gen.utils import normalize


class FeedbackUpdater:
    """Сдвигает вектор профиля к понравившимся генерациям и от непонравившихся."""

    def __init__(
        self,
        encoder: FashionClipEncoder,
        store: ProfileStore,
        profile_builder: ProfileBuilder,
        config: ProfileConfig,
    ):
        self.encoder = encoder
        self.store = store
        self.profile_builder = profile_builder
        self.config = config

    def apply(self, user_id: str, image: Image.Image, spec: ItemSpec, liked: bool) -> None:
        profile = self.store.load_profile(user_id)
        embedding = self.encoder.encode_images([image])[0]
        path = self.store.save_image(user_id, image, "feedback")
        self.store.add_feedback(user_id, path, liked)

        weight = self.config.like_weight if liked else -self.config.dislike_weight
        style_vector = normalize(profile.style_vector + weight * embedding)
        self.store.save_user(user_id, profile.style_description, style_vector)

        if liked:
            # Понравившаяся генерация становится новым референсом
            category = spec.value_of("category", "item")
            self.store.add_reference(user_id, Reference(path, category, spec.short_description(), embedding))
            if self.store.count_likes(user_id) % self.config.resummarize_every == 0:
                self.profile_builder.refresh_description(user_id)
