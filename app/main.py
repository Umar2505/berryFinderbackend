from io import BytesIO
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from app.image_ops import apply_chunk_color_mask, encode_png_base64
from app.inference import BerryModelService
from app.schemas import (
    BerryProbability,
    LandCoverPrediction,
    PredictResponse,
    TopClassProbability,
)
from app.settings import Settings, get_settings

settings: Settings = get_settings()
service = BerryModelService(
    model_path=settings.model_path,
    class_names=settings.class_names,
)

app = FastAPI(title="Forest Berry Mask API", version="1.0.0")


@app.on_event("startup")
def startup() -> None:
    try:
        service.load()
    except Exception as exc:
        raise RuntimeError(f"Unable to load model from {settings.model_path}: {exc}") from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/predict",
    responses={400: {"description": "Invalid or unsupported image input."}},
)
async def predict(
    file: Annotated[UploadFile, File(...)],
    seed: Annotated[
        int | None,
        Query(description="Optional random seed for deterministic berry selection."),
    ] = None,
) -> PredictResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(BytesIO(content)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="File is not a valid image.") from exc

    result = service.predict(image=image, seed=seed)

    chunk_overlays = service.build_chunk_overlays(
        image=image,
        base_alpha=settings.overlay_alpha,
        seed=seed,
        tile_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )

    if chunk_overlays:
        masked_image = apply_chunk_color_mask(image=image, chunks=chunk_overlays)
    else:
        masked_image = image

    return PredictResponse(
        land_cover=LandCoverPrediction(
            name=result.land_cover_name,
            raw_class_name=result.land_cover_raw_name,
            probability=result.land_cover_probability,
            soil=result.soil,
        ),
        berry_probabilities=[BerryProbability(**item) for item in result.berry_probabilities],
        selected_berry=BerryProbability(**result.selected_berry),
        masked_image_base64=encode_png_base64(masked_image),
        top_model_probabilities=[
            TopClassProbability(**item) for item in result.top_model_probabilities
        ],
    )
