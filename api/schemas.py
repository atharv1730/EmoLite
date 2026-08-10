from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)


class PredictResponse(BaseModel):
    predicted_emotion: str
    confidence: float
    all_scores: dict[str, float]
    latency_ms: float
