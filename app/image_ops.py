import base64
from io import BytesIO
from typing import Iterable, Protocol, Tuple

import numpy as np
from PIL import Image


class ChunkOverlayLike(Protocol):
    box: Tuple[int, int, int, int]
    color_hex: str
    alpha: float


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"Invalid color: {hex_color}")
    return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))


def create_vegetation_mask(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]

    exg = (2.0 * green) - red - blue
    threshold = np.percentile(exg, 55)
    mask = exg > threshold

    if mask.mean() < 0.05:
        mask = exg > np.percentile(exg, 35)

    if mask.mean() < 0.02:
        mask = np.ones_like(exg, dtype=bool)

    return mask


def apply_color_mask(
    image: Image.Image,
    mask: np.ndarray,
    color_hex: str,
    alpha: float,
) -> Image.Image:
    base_rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    color = np.array(hex_to_rgb(color_hex), dtype=np.float32)

    blended = base_rgb.copy()
    blended[mask] = (1.0 - alpha) * blended[mask] + alpha * color

    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def apply_chunk_color_mask(
    image: Image.Image,
    chunks: Iterable[ChunkOverlayLike],
) -> Image.Image:
    base_rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    vegetation = create_vegetation_mask(image)

    blended = base_rgb.copy()
    for chunk in chunks:
        x1, y1, x2, y2 = chunk.box
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(base_rgb.shape[1], x2)
        y2 = min(base_rgb.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            continue

        region_mask = vegetation[y1:y2, x1:x2]
        if not np.any(region_mask):
            continue

        alpha = float(np.clip(chunk.alpha, 0.0, 1.0))
        color = np.array(hex_to_rgb(chunk.color_hex), dtype=np.float32)
        region = blended[y1:y2, x1:x2]
        region[region_mask] = (1.0 - alpha) * region[region_mask] + alpha * color

    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def encode_png_base64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
