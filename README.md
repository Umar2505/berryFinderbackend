# Forest Berry Mask API

Python project that serves your trained Keras model (`model/forest_berry_net.keras`) and returns:

- predicted land-cover class
- mapped berry probabilities (50/50 when two berries are possible)
- selected berry with color
- masked output image (Base64 PNG)

Masking realism rule:

- A chunk is colored only when it is surrounded by at least 5 nearby chunks of the same class.
- For `Forest`: exactly 5 same-class neighbors uses Blueberry (blue), more than 5 uses Raspberry (violet).
- Other classes use class-specific sparse-vs-dense berry colors with the same threshold rule.

## Supported Model Classes

- AnnualCrop
- Forest
- HerbaceousVegetation
- Highway
- Industrial
- Pasture
- PermanentCrop
- Residential
- River
- SeaLake

## Project Structure

- `app/main.py`: FastAPI app and endpoints
- `app/inference.py`: model loading and prediction
- `app/mappings.py`: berry and soil mapping table
- `app/image_ops.py`: vegetation mask + color overlay
- `app/schemas.py`: response models
- `app/settings.py`: environment-based settings

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

4. Open docs:

- Swagger UI: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

## Request Example

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@/path/to/satellite_image.jpg"
```

Optional deterministic selection:

```bash
curl -X POST "http://localhost:8000/predict?seed=123" \
  -F "file=@/path/to/satellite_image.jpg"
```

## Environment Variables

- `MODEL_PATH` (default: `model/forest_berry_net.keras`)
- `CLASS_NAMES` comma-separated model class names (optional)
- `OVERLAY_ALPHA` in range `[0.0, 1.0]` (default: `0.45`)
- `CHUNK_SIZE` optional tile size in pixels for chunked inference (default: auto from model input)
- `CHUNK_OVERLAP` tile overlap fraction in range `[0.0, 1.0)` (default: `0.25`)

Example:

```bash
export MODEL_PATH=model/forest_berry_net.keras
export CLASS_NAMES="Dense Coniferous,Mixed Forest,Broadleaf Forest,Herbaceous Veg,Wetland"
export OVERLAY_ALPHA=0.45
export CHUNK_SIZE=128
export CHUNK_OVERLAP=0.25
```

## Notes

- The model performs classification on overlapping chunks and paints each chunk using berry probabilities from that chunk.
- The mask remains vegetation-aware (ExG heuristic) rather than pixel-wise semantic segmentation.
- If your model output class order differs, set `CLASS_NAMES` to match your training label order.
