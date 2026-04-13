from pydantic import BaseModel, Field


class BerryProbability(BaseModel):
    name: str
    emoji: str
    color_hex: str
    probability: float = Field(ge=0.0, le=1.0)


class LandCoverPrediction(BaseModel):
    name: str
    raw_class_name: str
    probability: float = Field(ge=0.0, le=1.0)
    soil: str


class TopClassProbability(BaseModel):
    class_name: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    land_cover: LandCoverPrediction
    berry_probabilities: list[BerryProbability]
    selected_berry: BerryProbability
    masked_image_base64: str
    top_model_probabilities: list[TopClassProbability]
