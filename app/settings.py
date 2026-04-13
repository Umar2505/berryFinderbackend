from dataclasses import dataclass
import os
from typing import List

from app.mappings import DEFAULT_CLASS_NAMES


def _parse_class_names(raw_value: str | None) -> List[str]:
    if not raw_value:
        return DEFAULT_CLASS_NAMES

    parsed = [name.strip() for name in raw_value.split(",") if name.strip()]
    return parsed or DEFAULT_CLASS_NAMES


@dataclass(frozen=True)
class Settings:
    model_path: str
    class_names: List[str]
    overlay_alpha: float
    chunk_size: int | None
    chunk_overlap: float


def get_settings() -> Settings:
    model_path = os.getenv("MODEL_PATH", "model/forest_berry_net.keras")
    class_names = _parse_class_names(os.getenv("CLASS_NAMES"))
    overlay_alpha = float(os.getenv("OVERLAY_ALPHA", "0.45"))
    chunk_size_raw = os.getenv("CHUNK_SIZE")
    chunk_overlap = float(os.getenv("CHUNK_OVERLAP", "0.25"))

    chunk_size: int | None = None
    if chunk_size_raw:
        try:
            parsed = int(chunk_size_raw)
            if parsed >= 16:
                chunk_size = parsed
        except ValueError:
            chunk_size = None

    if overlay_alpha < 0.0 or overlay_alpha > 1.0:
        overlay_alpha = 0.45

    if chunk_overlap < 0.0 or chunk_overlap >= 1.0:
        chunk_overlap = 0.25

    return Settings(
        model_path=model_path,
        class_names=class_names,
        overlay_alpha=overlay_alpha,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
