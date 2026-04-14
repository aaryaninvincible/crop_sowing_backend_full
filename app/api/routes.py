# from fastapi import APIRouter, HTTPException
# from app.schemas import SensorData, PredictionResponse
# from app.services.weather_service import WeatherForecaster
# from app.services.prediction_service import SowingPredictor
# from app.services.risk_service import RiskPredictor
# from app.services.explain_service import Explainer
# from app.utils.preprocessing import clean_sensor_data
# from app.utils.feature_engineering import build_feature_vector

# import pandas as pd
# import datetime

# router = APIRouter()

# # services
# weather_forecaster = WeatherForecaster()
# sowing_predictor = SowingPredictor()
# risk_predictor = RiskPredictor()
# explainer = Explainer()

# # API endpoint
# @router.post("/predict", response_model=PredictionResponse)
# async def predict_sowing(data: SensorData):
#     try:
#         # real time weather
#         weather = weather_forecaster.get_current_weather(
#             data.latitude,
#             data.longitude
#         )

#         # historical data
#         dates = pd.date_range(end=data.current_date, periods=30)

#         hist_df = pd.DataFrame({
#             'temperature': [weather["temperature"]] * 30,
#             'humidity': [weather["humidity"]] * 30,
#             'soil_moisture': [data.soil_moisture] * 30,
#             'rainfall': [weather["rainfall"]] * 30,
#             'wind_speed': [weather["wind_speed"]] * 30,
#             'solar_radiation': [data.solar_radiation] * 30
#         }, index=dates)

#         hist_df = clean_sensor_data(hist_df)

#         # forecast (hybrid)
#         forecast_df = weather_forecaster.get_full_weather(
#             data.latitude,
#             data.longitude,
#             days=15
#         )

#         # feature engineering
#         features = build_feature_vector(hist_df, forecast_df)

#         # sowing prediction
#         sowing_class, confidence = sowing_predictor.predict(features)

#         # risk prediction
#         risk = risk_predictor.predict(features)

#         # explaination (SHAP)
#         explanation = explainer.explain(features)

#         # dynamic sowing date
#         today = datetime.date.fromisoformat(data.current_date)

#         if sowing_class == "IDEAL":
#             days_to_add = 0
#         elif sowing_class == "GOOD":
#             days_to_add = 5
#         else:
#             days_to_add = 15

#         recommended_date = (today + datetime.timedelta(days=days_to_add)).isoformat()

#         # final response 
#         return PredictionResponse(
#             recommended_date=recommended_date,
#             risk_level=risk,
#             confidence=round(confidence * 100, 2),
#             explanation=explanation
#         )

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))
    




# from fastapi import APIRouter, HTTPException
# from app.schemas import SensorData, PredictionResponse
# from app.services.weather_service import WeatherForecaster
# from app.services.prediction_service import SowingPredictor
# from app.services.risk_service import RiskPredictor
# from app.services.explain_service import Explainer
# from app.utils.preprocessing import clean_sensor_data
# from app.utils.feature_engineering import build_feature_vector

# import pandas as pd
# import datetime

# router = APIRouter()

# # initialize service
# weather_forecaster = WeatherForecaster()
# sowing_predictor = SowingPredictor()
# risk_predictor = RiskPredictor()
# explainer = Explainer()

# # api
# @router.post("/predict", response_model=PredictionResponse)
# async def predict_sowing(data: SensorData):
#     try:
#         # getting real time weather
#         weather = weather_forecaster.get_current_weather(
#             data.latitude,
#             data.longitude
#         )

#         # build historical data
#         dates = pd.date_range(end=data.current_date, periods=30)

#         hist_df = pd.DataFrame({
#             'temperature': [weather["temperature"]] * 30,
#             'humidity': [weather["humidity"]] * 30,
#             'soil_moisture': [data.soil_moisture] * 30,
#             'rainfall': [weather["rainfall"]] * 30,
#             'wind_speed': [weather.get("wind_speed", 0)] * 30,
#             'solar_radiation': [data.solar_radiation] * 30
#         }, index=dates)

#         # cleaning data
#         hist_df = clean_sensor_data(hist_df)

#         # weather forecast
#         forecast_df = weather_forecaster.get_full_weather(
#             data.latitude,
#             data.longitude,
#             days=15
#         )

#         # feature engineering 
#         features = build_feature_vector(hist_df, forecast_df)

#         # risk prediction
#         risk_level = risk_predictor.predict(features)

#         # 👉 Risk ko feature me add karo (IMPORTANT)
#         features["risk_prediction"] = risk_level

#         # sowing prediction
#         sowing_class, confidence = sowing_predictor.predict(features)

#         # shap explaination
#         explanation = explainer.explain_sowing(features)

#         # recommended date logic
#         today = datetime.date.fromisoformat(data.current_date)

#         if sowing_class == "IDEAL":
#             days_to_add = 0
#         elif sowing_class == "GOOD":
#             days_to_add = 5
#         else:
#             days_to_add = 15

#         recommended_date = (today + datetime.timedelta(days=days_to_add)).isoformat()

#         # final response 
#         return PredictionResponse(
#             recommended_date=recommended_date,
#             risk_level=risk_level,
#             confidence=round(confidence * 100, 2),
#             explanation=explanation
#         )

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))











from datetime import timedelta
import logging
import time

from fastapi import APIRouter, HTTPException
from app.schemas import SensorData, PredictionResponse
from app.pipeline import (
    build_base_features,
    predict_crop,
    predict_risk,
    predict_suitability,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/predict", response_model=PredictionResponse)
def predict_sowing(data: SensorData):
    start = time.time()

    try:
        if data.temperature_min > data.temperature_max:
            raise HTTPException(400, "temperature_min cannot be greater than temperature_max")

        base_features = build_base_features(
            rainfall=data.rainfall,
            temperature_max=data.temperature_max,
            temperature_min=data.temperature_min,
            humidity=data.humidity,
            current_date=data.current_date,
        )

        crop_pred = predict_crop(base_features)
        risk_pred = predict_risk(base_features)
        suit_pred = predict_suitability(base_features)

        mapping = {
            "Suitable": 0,
            "Moderate": 7,
            "Not Suitable": 14,
        }

        days_to_add = mapping.get(suit_pred.prediction, 7)
        recommended_date = (data.current_date + timedelta(days=days_to_add)).isoformat()

        latency = round(time.time() - start, 3)
        logger.info(f"Prediction completed in {latency}s")

        return {
            "status": "success",
            "recommended_date": recommended_date,
            "risk_level": risk_pred.prediction,
            "suitability": suit_pred.prediction,
            "confidence": round(suit_pred.confidence * 100, 2),
            "crop": {
                "prediction": crop_pred.prediction,
                "confidence": round(crop_pred.confidence * 100, 2),
                "top3": crop_pred.top3,
            },
            "probabilities": {
                "risk": risk_pred.probabilities,
                "suitability": suit_pred.probabilities,
            },
            "explanation": [],
        }

    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
