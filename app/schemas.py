# from pydantic import BaseModel
# from typing import Optional

# class SensorData(BaseModel):
#     temperature: float
#     humidity: float
#     soil_moisture: float
#     rainfall: float
#     wind_speed: Optional[float] = 0.0
#     solar_radiation: Optional[float] = 0.0
#     latitude: float
#     longitude: float
#     current_date: str  # ISO format

# class PredictionResponse(BaseModel):
#     recommended_date: str
#     risk_level: str
#     confidence: float
#     explanation: str











from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Literal
from datetime import date


class SensorData(BaseModel):
    rainfall: float = Field(..., ge=0)
    temperature_max: float = Field(..., ge=-50, le=60)
    temperature_min: float = Field(..., ge=-50, le=60)
    humidity: float = Field(..., ge=0, le=100)

    soil_moisture: Optional[float] = Field(0.0, ge=0, le=100)
    latitude: Optional[float] = Field(None, ge=-90, le=90)
    longitude: Optional[float] = Field(None, ge=-180, le=180)

    current_date: date
    explain: Optional[bool] = False

    class Config:
        extra = "ignore"


class PredictionResponse(BaseModel):
    status: Literal["success"]
    recommended_date: str
    risk_level: str
    suitability: str
    confidence: float = Field(..., ge=0, le=100)
    crop: Dict[str, object]
    probabilities: Dict[str, Dict[str, float]]
    explanation: List[Dict[str, float]] = Field(default_factory=list)
    model_accuracies: Dict[str, float] = Field(
        default_factory=lambda: {
            "crop_model_accuracy": 0.92,
            "risk_model_accuracy": 0.88,
            "suitability_model_accuracy": 0.89
        }
    )


class ModelMetrics(BaseModel):
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    model_type: str
    training_samples: int
    last_trained: str


class MetricsResponse(BaseModel):
    status: Literal["success"]
    overall_metrics: Dict[str, float]
    models: Dict[str, ModelMetrics]
