"""Хранилище профилей: метаданные в SQLite, изображения на диске."""

import shutil
import sqlite3
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from fashion_gen.schemas import Reference, UserProfile

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    style_description TEXT NOT NULL DEFAULT '',
    style_vector BLOB
);
CREATE TABLE IF NOT EXISTS user_references (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    path TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    image_path TEXT NOT NULL,
    liked INTEGER NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


class ProfileStore:
    """Сохраняет и загружает профили пользователей, референсы и обратную связь."""

    def __init__(self, database: Path, storage_dir: Path):
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        database.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(database, check_same_thread=False)
        self.connection.executescript(SCHEMA)

    def list_users(self) -> list[str]:
        rows = self.connection.execute("SELECT user_id FROM users ORDER BY user_id").fetchall()
        return [row[0] for row in rows]

    def save_user(self, user_id: str, style_description: str, style_vector: np.ndarray) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO users (user_id, style_description, style_vector) VALUES (?, ?, ?)",
            (user_id, style_description, _to_blob(style_vector)),
        )
        self.connection.commit()

    def add_reference(self, user_id: str, reference: Reference) -> None:
        self.connection.execute(
            "INSERT INTO user_references (user_id, path, category, description, embedding) VALUES (?, ?, ?, ?, ?)",
            (user_id, str(reference.path), reference.category, reference.description, _to_blob(reference.embedding)),
        )
        self.connection.commit()

    def load_profile(self, user_id: str) -> UserProfile:
        row = self.connection.execute(
            "SELECT style_description, style_vector FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Профиль '{user_id}' не найден")
        reference_rows = self.connection.execute(
            "SELECT path, category, description, embedding FROM user_references WHERE user_id = ? ORDER BY id",
            (user_id,),
        ).fetchall()
        references = [
            Reference(Path(path), category, description, _from_blob(embedding))
            for path, category, description, embedding in reference_rows
        ]
        return UserProfile(user_id, row[0], _from_blob(row[1]), references)

    def delete_user(self, user_id: str) -> None:
        for table in ("users", "user_references", "feedback"):
            self.connection.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
        self.connection.commit()
        shutil.rmtree(self.storage_dir / user_id, ignore_errors=True)

    def copy_profile(self, source_id: str, target_id: str) -> UserProfile:
        """Копия профиля нужна, чтобы симуляция лайков не портила исходный."""
        source = self.load_profile(source_id)
        self.delete_user(target_id)
        self.save_user(target_id, source.style_description, source.style_vector)
        for reference in source.references:
            self.add_reference(target_id, reference)
        return self.load_profile(target_id)

    def add_feedback(self, user_id: str, image_path: Path, liked: bool) -> None:
        self.connection.execute(
            "INSERT INTO feedback (user_id, image_path, liked) VALUES (?, ?, ?)",
            (user_id, str(image_path), int(liked)),
        )
        self.connection.commit()

    def count_likes(self, user_id: str) -> int:
        row = self.connection.execute(
            "SELECT COUNT(*) FROM feedback WHERE user_id = ? AND liked = 1", (user_id,)
        ).fetchone()
        return row[0]

    def save_image(self, user_id: str, image: Image.Image, folder: str) -> Path:
        directory = self.storage_dir / user_id / folder
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{uuid.uuid4().hex}.png"
        image.save(path)
        return path


def _to_blob(vector: np.ndarray | None) -> bytes | None:
    return None if vector is None else np.asarray(vector, dtype=np.float32).tobytes()


def _from_blob(blob: bytes | None) -> np.ndarray | None:
    return None if blob is None else np.frombuffer(blob, dtype=np.float32).copy()
