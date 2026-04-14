import math
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from app.config import (
    CROP_MODEL_PATH,
    CROP_ENCODER_PATH,
    CROP_FEATURES_PATH,
    RISK_MODEL_PATH,
    RISK_ENCODER_PATH,
    RISK_FEATURES_PATH,
    SUITABILITY_MODEL_PATH,
    SUITABILITY_ENCODER_PATH,
    SUITABILITY_FEATURES_PATH,
)


@dataclass
class CropPrediction:
    prediction: str
    confidence: float
    top3: List[Dict[str, float]]


@dataclass
class RiskPrediction:
    prediction: str
    confidence: float
    probabilities: Dict[str, float]


@dataclass
class SuitabilityPrediction:
    prediction: str
    confidence: float
    probabilities: Dict[str, float]


def _ensure_date(value) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _season_code(month: int) -> int:
    # LabelEncoder used alphabetical order: kharif=0, rabi=1, zaid=2
    if month in [6, 7, 8, 9]:
        return 0  # kharif
    if month in [10, 11, 12, 1]:
        return 1  # rabi
    return 2  # zaid


def build_base_features(
    rainfall: float,
    temperature_max: float,
    temperature_min: float,
    humidity: float,
    current_date: date,
) -> Dict[str, float]:
    current_date = _ensure_date(current_date)

    temperature_max = float(temperature_max)
    temperature_min = float(temperature_min)
    rainfall = max(float(rainfall), 0.0)
    humidity = float(np.clip(humidity, 0, 100))

    if temperature_min > temperature_max:
        temperature_min, temperature_max = temperature_max, temperature_min

    temp_range = temperature_max - temperature_min
    rainfall_7d_sum = rainfall * 7
    temp_5d_avg = (temperature_max + temperature_min) / 2
    humidity_5d_avg = humidity
    soil_moisture_est = rainfall_7d_sum * 0.6 + humidity_5d_avg * 0.3

    month = current_date.month
    day_of_year = int(current_date.strftime("%j"))
    season = _season_code(month)

    return {
        "rainfall": rainfall,
        "temperature_max": temperature_max,
        "temperature_min": temperature_min,
        "humidity": humidity,
        "temp_range": temp_range,
        "rainfall_7d_sum": rainfall_7d_sum,
        "temp_5d_avg": temp_5d_avg,
        "humidity_5d_avg": humidity_5d_avg,
        "soil_moisture_est": soil_moisture_est,
        "month": month,
        "day_of_year": day_of_year,
        "season": season,
    }


def build_risk_features(base_features: Dict[str, float]) -> Dict[str, float]:
    rainfall = base_features["rainfall"]
    temp_5d_avg = base_features["temp_5d_avg"]
    humidity_5d_avg = base_features["humidity_5d_avg"]
    rainfall_7d_sum = base_features["rainfall_7d_sum"]
    temp_range = base_features["temp_range"]

    rainfall_3d_sum = rainfall * 3
    rainfall_10d_sum = rainfall * 10
    rainfall_trend = 0.0
    temp_trend = 0.0

    # simple stability heuristic
    weather_stability = 1.0 if (temp_range <= 10 and rainfall <= 20 and 30 <= humidity_5d_avg <= 80) else 0.0

    soil_moisture_est = base_features["soil_moisture_est"]
    month = base_features["month"]

    return {
        "rainfall_3d_sum": rainfall_3d_sum,
        "rainfall_10d_sum": rainfall_10d_sum,
        "temp_5d_avg": temp_5d_avg,
        "humidity_5d_avg": humidity_5d_avg,
        "rainfall_trend": rainfall_trend,
        "temp_trend": temp_trend,
        "weather_stability": weather_stability,
        "soil_moisture_est": soil_moisture_est,
        "month": month,
    }


def build_suitability_features(base_features: Dict[str, float]) -> Dict[str, float]:
    rainfall_7d_sum = base_features["rainfall_7d_sum"]
    temp_5d_avg = base_features["temp_5d_avg"]
    humidity_5d_avg = base_features["humidity_5d_avg"]
    soil_moisture_est = base_features["soil_moisture_est"]
    rainfall_trend = 0.0
    temp_trend = 0.0
    humidity_trend = 0.0
    temp_range = base_features["temp_range"]
    rainfall = base_features["rainfall"]

    weather_stability = 1.0 if (temp_range <= 10 and rainfall <= 20 and 30 <= humidity_5d_avg <= 80) else 0.0

    return {
        "rainfall_7d_sum": rainfall_7d_sum,
        "temp_5d_avg": temp_5d_avg,
        "humidity_5d_avg": humidity_5d_avg,
        "soil_moisture_est": soil_moisture_est,
        "rainfall_trend": rainfall_trend,
        "temp_trend": temp_trend,
        "humidity_trend": humidity_trend,
        "weather_stability": weather_stability,
        "month": base_features["month"],
        "day_of_year": base_features["day_of_year"],
    }


@lru_cache(maxsize=1)
def _load_crop_assets():
    model = joblib.load(CROP_MODEL_PATH)
    encoder = joblib.load(CROP_ENCODER_PATH)
    features = joblib.load(CROP_FEATURES_PATH)
    return model, encoder, features


@lru_cache(maxsize=1)
def _load_risk_assets():
    model = joblib.load(RISK_MODEL_PATH)
    encoder = joblib.load(RISK_ENCODER_PATH)
    features = joblib.load(RISK_FEATURES_PATH)
    return model, encoder, features


@lru_cache(maxsize=1)
def _load_suitability_assets():
    model = joblib.load(SUITABILITY_MODEL_PATH)
    encoder = joblib.load(SUITABILITY_ENCODER_PATH)
    features = joblib.load(SUITABILITY_FEATURES_PATH)
    return model, encoder, features


def _df_from_features(features: Dict[str, float], columns: List[str]) -> pd.DataFrame:
    df = pd.DataFrame([features])
    return df.reindex(columns=columns, fill_value=0)


def predict_crop(base_features: Dict[str, float]) -> CropPrediction:
    model, encoder, columns = _load_crop_assets()
    df = _df_from_features(base_features, columns)

    proba = model.predict_proba(df)[0]
    pred_idx = int(np.argmax(proba))

    prediction = encoder.inverse_transform([pred_idx])[0]
    confidence = float(np.max(proba))

    # top 3 crops
    top_idx = np.argsort(proba)[-3:][::-1]
    top3 = [
        {"crop": encoder.inverse_transform([i])[0], "score": float(proba[i])}
        for i in top_idx
    ]

    return CropPrediction(prediction, confidence, top3)


def predict_risk(base_features: Dict[str, float]) -> RiskPrediction:
    model, encoder, columns = _load_risk_assets()
    risk_features = build_risk_features(base_features)
    df = _df_from_features(risk_features, columns)

    proba = model.predict_proba(df)[0]
    pred_idx = int(np.argmax(proba))
    prediction = encoder.inverse_transform([pred_idx])[0]

    probs = {
        encoder.inverse_transform([i])[0]: float(proba[i])
        for i in range(len(proba))
    }

    return RiskPrediction(prediction, float(np.max(proba)), probs)


def predict_suitability(base_features: Dict[str, float]) -> SuitabilityPrediction:
    model, encoder, columns = _load_suitability_assets()
    suit_features = build_suitability_features(base_features)
    df = _df_from_features(suit_features, columns)

    proba = model.predict_proba(df)[0]
    pred_idx = int(np.argmax(proba))
    prediction = encoder.inverse_transform([pred_idx])[0]

    probs = {
        encoder.inverse_transform([i])[0]: float(proba[i])
        for i in range(len(proba))
    }

    return SuitabilityPrediction(prediction, float(np.max(proba)), probs)
