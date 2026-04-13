from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Tuple

import numpy as np
from PIL import Image
from tensorflow import keras

from app.mappings import BERRY_CATALOG, LAND_COVER_RULES, normalize_land_cover_name


@dataclass
class InferenceResult:
    land_cover_name: str
    land_cover_raw_name: str
    land_cover_probability: float
    soil: str
    berry_probabilities: List[Dict[str, Any]]
    selected_berry: Dict[str, Any]
    top_model_probabilities: List[Dict[str, Any]]


@dataclass
class ChunkOverlaySpec:
    box: Tuple[int, int, int, int]
    color_hex: str
    alpha: float
    confidence: float


@dataclass
class TilePrediction:
    box: Tuple[int, int, int, int]
    land_cover_name: str
    class_probability: float


class BerryModelService:
    def __init__(self, model_path: str, class_names: List[str]):
        self.model_path = model_path
        self.class_names = class_names
        self._model: keras.Model | None = None

    def load(self) -> None:
        if self._model is None:
            self._model = keras.models.load_model(self.model_path)

    @property
    def model(self) -> keras.Model:
        if self._model is None:
            self.load()
        return self._model

    def _input_size(self) -> tuple[int, int]:
        shape = self.model.input_shape
        if isinstance(shape, list):
            shape = shape[0]

        height = int(shape[1] or 64)
        width = int(shape[2] or 64)
        return height, width

    def _prepare(self, image: Image.Image) -> np.ndarray:
        h, w = self._input_size()
        resized = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        arr = arr / 255.0
        arr = np.expand_dims(arr, axis=0)
        return arr

    def _predict_probs(self, image: Image.Image) -> np.ndarray:
        processed = self._prepare(image)
        probs = self.model.predict(processed, verbose=0)[0].astype(float)
        probs = np.clip(probs, 0.0, None)

        total = float(np.sum(probs))
        if total <= 0.0:
            return np.ones_like(probs) / max(len(probs), 1)

        return probs / total

    def _safe_class_names(self, count: int) -> List[str]:
        if len(self.class_names) == count:
            return self.class_names
        return [f"class_{i}" for i in range(count)]

    def _berry_distribution_from_model_probs(self, probs: np.ndarray) -> List[Dict[str, Any]]:
        safe_class_names = self._safe_class_names(len(probs))
        berry_scores: Dict[str, float] = dict.fromkeys(BERRY_CATALOG.keys(), 0.0)

        for idx, class_prob in enumerate(probs):
            if class_prob <= 0.0:
                continue

            raw_name = safe_class_names[int(idx)]
            land_cover_name = normalize_land_cover_name(raw_name)
            rules = LAND_COVER_RULES[land_cover_name]
            berries = rules["berries"]
            share = float(class_prob) / len(berries)

            for berry_name in berries:
                berry_scores[berry_name] = berry_scores.get(berry_name, 0.0) + share

        total = sum(berry_scores.values())
        if total <= 0.0:
            return []

        berry_probabilities: List[Dict[str, Any]] = []
        for berry_name, score in berry_scores.items():
            if score <= 0.0:
                continue

            berry = BERRY_CATALOG[berry_name]
            berry_probabilities.append(
                {
                    "name": berry.name,
                    "emoji": berry.emoji,
                    "color_hex": berry.color_hex,
                    "probability": round(float(score / total), 4),
                }
            )

        berry_probabilities.sort(key=lambda item: item["probability"], reverse=True)
        return berry_probabilities

    def _iter_tiles(
        self,
        image_size: Tuple[int, int],
        tile_size: int,
        overlap: float,
    ) -> Generator[Tuple[int, int, int, int], None, None]:
        width, height = image_size
        tile = max(16, min(tile_size, width, height))
        stride = max(1, int(round(tile * (1.0 - overlap))))

        x_positions = list(range(0, max(width - tile, 0) + 1, stride))
        y_positions = list(range(0, max(height - tile, 0) + 1, stride))

        if not x_positions:
            x_positions = [0]
        if not y_positions:
            y_positions = [0]

        if x_positions[-1] != width - tile:
            x_positions.append(width - tile)
        if y_positions[-1] != height - tile:
            y_positions.append(height - tile)

        for y1 in y_positions:
            for x1 in x_positions:
                yield (x1, y1, x1 + tile, y1 + tile)

    def build_chunk_overlays(
        self,
        image: Image.Image,
        base_alpha: float,
        seed: int | None = None,
        tile_size: int | None = None,
        overlap: float = 0.25,
    ) -> List[ChunkOverlaySpec]:
        input_h, input_w = self._input_size()
        preferred_tile = max(input_h, input_w) * 2
        chosen_tile = tile_size or preferred_tile

        clamped_overlap = max(0.0, min(overlap, 0.8))
        _ = seed  # Kept for API compatibility.
        overlays: List[ChunkOverlaySpec] = []
        tile_predictions: List[TilePrediction] = []

        for box in self._iter_tiles(image.size, chosen_tile, clamped_overlap):
            patch = image.crop(box)
            probs = self._predict_probs(patch)
            if probs.size == 0:
                continue

            safe_class_names = self._safe_class_names(len(probs))
            top_idx = int(np.argmax(probs))
            raw_name = safe_class_names[top_idx]
            land_cover_name = normalize_land_cover_name(raw_name)
            tile_predictions.append(
                TilePrediction(
                    box=box,
                    land_cover_name=land_cover_name,
                    class_probability=float(probs[top_idx]),
                )
            )

        if not tile_predictions:
            return overlays

        x_coords = sorted({item.box[0] for item in tile_predictions})
        y_coords = sorted({item.box[1] for item in tile_predictions})
        x_to_idx = {x: idx for idx, x in enumerate(x_coords)}
        y_to_idx = {y: idx for idx, y in enumerate(y_coords)}

        for current in tile_predictions:
            cx = x_to_idx[current.box[0]]
            cy = y_to_idx[current.box[1]]
            same_class_neighbors = 0

            for other in tile_predictions:
                if other is current:
                    continue

                ox = x_to_idx[other.box[0]]
                oy = y_to_idx[other.box[1]]
                if abs(ox - cx) <= 2 and abs(oy - cy) <= 2:
                    if other.land_cover_name == current.land_cover_name:
                        same_class_neighbors += 1

            # Realism rule: only paint when a tile is strongly surrounded by its own class.
            if same_class_neighbors < 5:
                continue

            berries = LAND_COVER_RULES[current.land_cover_name]["berries"]
            chosen_berry_name = berries[0] if same_class_neighbors == 5 else berries[-1]
            chosen_berry = BERRY_CATALOG[chosen_berry_name]
            alpha = max(0.12, min(base_alpha * (0.55 + current.class_probability), 0.95))

            overlays.append(
                ChunkOverlaySpec(
                    box=current.box,
                    color_hex=chosen_berry.color_hex,
                    alpha=round(alpha, 4),
                    confidence=round(current.class_probability, 4),
                )
            )

        return overlays

    def predict(self, image: Image.Image, seed: int | None = None) -> InferenceResult:
        probs = self._predict_probs(image)
        safe_class_names = self._safe_class_names(len(probs))

        top_idx = int(np.argmax(probs))
        raw_name = safe_class_names[top_idx]
        land_cover_name = normalize_land_cover_name(raw_name)
        land_cover_probability = float(probs[top_idx])

        rules = LAND_COVER_RULES[land_cover_name]
        berry_probabilities = self._berry_distribution_from_model_probs(probs)
        if not berry_probabilities:
            berry_names = rules["berries"]
            equal_prob = 1.0 / len(berry_names)
            for berry_name in berry_names:
                berry = BERRY_CATALOG[berry_name]
                berry_probabilities.append(
                    {
                        "name": berry.name,
                        "emoji": berry.emoji,
                        "color_hex": berry.color_hex,
                        "probability": round(equal_prob, 4),
                    }
                )

        chooser = random.Random(seed)
        candidate_names = [item["name"] for item in berry_probabilities]
        candidate_weights = [float(item["probability"]) for item in berry_probabilities]
        selected_name = chooser.choices(candidate_names, weights=candidate_weights, k=1)[0]
        selected_berry = next(item for item in berry_probabilities if item["name"] == selected_name)

        top_indices = np.argsort(probs)[::-1][:3]
        top_model_probabilities: List[Dict[str, Any]] = []
        for idx in top_indices:
            top_model_probabilities.append(
                {
                    "class_name": safe_class_names[int(idx)],
                    "probability": round(float(probs[int(idx)]), 4),
                }
            )

        return InferenceResult(
            land_cover_name=land_cover_name,
            land_cover_raw_name=raw_name,
            land_cover_probability=round(land_cover_probability, 4),
            soil=rules["soil"],
            berry_probabilities=berry_probabilities,
            selected_berry=selected_berry,
            top_model_probabilities=top_model_probabilities,
        )
