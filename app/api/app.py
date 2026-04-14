from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import shap

from app.model_metrics import get_model_metrics, get_overall_metrics

app = FastAPI(title="Smart Farming API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# # load models
# try:
#     risk_model = joblib.load("models/risk_model.pkl")
#     risk_encoder = joblib.load("models/risk_label_encoder.pkl")
# except:
#     risk_model = None

# try:
#     district_encoder = joblib.load("models/district_encoder.pkl")
# except:
#     district_encoder = None

# # features
# SOWING_FEATURES = [
#     'rainfall','temperature_max','temperature_min','humidity',
#     'rainfall_7d_sum','temp_5d_avg','humidity_5d_avg',
#     'rainfall_trend','temp_trend',
#     'good_rain','ideal_temp',
#     'month','day_of_year','season',
#     'soil_moisture_est','district',
#     'risk_prediction'
# ]

# RISK_FEATURES = [
#     'rainfall','temperature','humidity',
#     'rainfall_3d_sum','rainfall_10d_sum',
#     'dry_spell_7d','wet_spell_7d',
#     'heavy_rain','no_rain',
#     'high_temp','low_temp',
#     'temp_variation','heatwave',
#     'high_humidity','low_humidity',
#     'soil_moisture_est',
#     'rainfall_trend','temp_trend',
#     'month','district'
# ]

# # logic features
# def generate_logic_features(df):
#     df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

#     df["ideal_temp"] = (
#         (df["temperature_min"] >= 18) &
#         (df["temperature_max"] <= 32)
#     ).astype(int)

#     return df

# # SHAP function
# def get_shap_explanation(model, df):

#     explainer = shap.TreeExplainer(model)
#     shap_values = explainer.shap_values(df)

#     if isinstance(shap_values, list):
#         shap_values = shap_values[0]

#     values = shap_values[0]

#     impacts = []
#     for i, f in enumerate(df.columns):
#         impacts.append({
#             "feature": f,
#             "impact": float(values[i]),
#             "type": "positive" if values[i] > 0 else "negative"
#         })

#     impacts = sorted(impacts, key=lambda x: abs(x["impact"]), reverse=True)

#     return impacts[:5]

# # API
# @app.post("/predict")
# def predict(data: dict):

#     try:
#         crop = data.get("crop")

#         if not crop:
#             raise HTTPException(status_code=400, detail="Crop is required")

#         df = pd.DataFrame([data])

#         # remove crop
#         if "crop" in df.columns:
#             df = df.drop(columns=["crop"])

#         # encode district
#         if "district" in df.columns and district_encoder:
#             df["district"] = district_encoder.transform([df["district"][0]])[0]

#         # risk model
#         if risk_model:
#             risk_pred = risk_model.predict(df[RISK_FEATURES])[0]
#             df["risk_prediction"] = risk_pred
#         else:
#             df["risk_prediction"] = 0

#         # logic features
#         df = generate_logic_features(df)

#         # load showing model
#         model = joblib.load(f"models/sowing_model_{crop}.pkl")
#         le = joblib.load(f"models/label_encoder_{crop}.pkl")

#         df = df.reindex(columns=SOWING_FEATURES)

#         # prediction 
#         pred = model.predict(df)
#         prediction = le.inverse_transform(pred)[0]

#         # shap
#         explanation = get_shap_explanation(model, df)

#         # farmer response
#         return {
#             "status": "success",
#             "crop": crop,
#             "sowing_decision": prediction,
#             "risk_level": int(df["risk_prediction"][0]),
#             "top_reasons": explanation
#         }

#     except FileNotFoundError:
#         raise HTTPException(status_code=404, detail=f"Model for {crop} not found")

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))






# from fastapi import FastAPI, HTTPException
# import joblib
# import pandas as pd
# import shap
# import numpy as np

# app = FastAPI(title="Smart Farming API")

# # loading model
# try:
#     risk_model = joblib.load("models/risk_model.pkl")
# except:
#     risk_model = None

# try:
#     district_encoder = joblib.load("models/district_encoder.pkl")
# except:
#     district_encoder = None

# # feature list
# SOWING_FEATURES = [
#     'rainfall','temperature_max','temperature_min','humidity',
#     'rainfall_7d_sum','temp_5d_avg','humidity_5d_avg',
#     'rainfall_trend','temp_trend',
#     'good_rain','ideal_temp',
#     'month','day_of_year','season',
#     'soil_moisture_est','district',
#     'risk_prediction'
# ]

# # feature engineering 
# def create_features(df):

#     # Approx rolling (API me historical data nahi hota)
#     df["rainfall_7d_sum"] = df["rainfall"] * 7
#     df["temp_5d_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2
#     df["humidity_5d_avg"] = df["humidity"]

#     # Trend (default)
#     df["rainfall_trend"] = 0
#     df["temp_trend"] = 0

#     # Logic features
#     df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

#     df["ideal_temp"] = (
#         (df["temperature_min"] >= 18) &
#         (df["temperature_max"] <= 32)
#     ).astype(int)

#     # Soil moisture estimation
#     df["soil_moisture_est"] = (
#         df["rainfall_7d_sum"] * 0.6 +
#         df["humidity_5d_avg"] * 0.3
#     )

#     return df

# # shap explaination
# def get_shap_explanation(model, df):

#     explainer = shap.TreeExplainer(model)
#     shap_values = explainer.shap_values(df)

#     # Multi-class handling
#     if isinstance(shap_values, list):
#         class_index = np.argmax(model.predict_proba(df))
#         shap_values = shap_values[class_index]

#     values = shap_values[0]

#     impacts = []
#     for i, f in enumerate(df.columns):
#         impacts.append({
#             "feature": f,
#             "impact": float(values[i]),
#             "type": "positive" if values[i] > 0 else "negative"
#         })

#     # Sort by importance
#     impacts = sorted(impacts, key=lambda x: abs(x["impact"]), reverse=True)

#     return impacts[:5]

# # api endpoint
# @app.post("/predict")
# def predict(data: dict):

#     try:
#         # validation
#         crop = data.get("crop")
#         if not crop:
#             raise HTTPException(status_code=400, detail="Crop is required")

#         df = pd.DataFrame([data])

#         # Remove crop column
#         df = df.drop(columns=["crop"], errors="ignore")

#         # ditrict encoding 
#         if "district" in df.columns and district_encoder:
#             try:
#                 df["district"] = district_encoder.transform([df["district"][0]])[0]
#             except:
#                 raise HTTPException(status_code=400, detail="Invalid district")

#         # feature engineering
#         df = create_features(df)

#         # risk model
#         if risk_model:
#             df["risk_prediction"] = risk_model.predict(df.fillna(0))[0]
#         else:
#             df["risk_prediction"] = 0

#         # loading model
#         safe_crop = crop.replace(" ", "_").lower()

#         model_path = f"models/sowing_model_{safe_crop}.pkl"
#         encoder_path = f"models/label_encoder_{safe_crop}.pkl"

#         model = joblib.load(model_path)
#         le = joblib.load(encoder_path)

#         # align features 
#         df = df.reindex(columns=SOWING_FEATURES, fill_value=0)

#         # prediction
#         pred = model.predict(df)
#         prediction = le.inverse_transform(pred)[0]

#         # shap explaination
#         explanation = get_shap_explanation(model, df)

#         # response 
#         return {
#             "status": "success",
#             "crop": crop,
#             "sowing_decision": prediction,
#             "risk_level": int(df["risk_prediction"][0]),
#             "top_reasons": explanation
#         }

#     except FileNotFoundError:
#         raise HTTPException(status_code=404, detail=f"Model for {crop} not found")

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))












# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel
# import joblib
# import pandas as pd
# import shap
# import numpy as np
# import os
# import logging
# from logging.handlers import RotatingFileHandler
# import time
# import uuid

# app = FastAPI(title="Smart Farming API")

# # request schema 
# class InputSchema(BaseModel):
#     crop: str
#     rainfall: float
#     temperature_max: float
#     temperature_min: float
#     humidity: float
#     district: str | None = None
#     explain: bool = False

# # logging 
# logger = logging.getLogger("smart_farming")
# logger.setLevel(logging.INFO)

# handler = RotatingFileHandler("app.log", maxBytes=2_000_000, backupCount=3)
# formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
# handler.setFormatter(formatter)

# if not logger.handlers:
#     logger.addHandler(handler)

# # cache system
# model_cache = {}
# encoder_cache = {}
# features_cache = {}
# explainer_cache = {}

# # safe load 
# def load_model(path):
#     if path not in model_cache:
#         if not os.path.exists(path):
#             return None
#         model_cache[path] = joblib.load(path)
#     return model_cache[path]

# def load_encoder(path):
#     if path not in encoder_cache:
#         if not os.path.exists(path):
#             return None
#         encoder_cache[path] = joblib.load(path)
#     return encoder_cache[path]

# def load_features(path):
#     if path not in features_cache:
#         if not os.path.exists(path):
#             return None
#         features_cache[path] = joblib.load(path)
#     return features_cache[path]

# def get_explainer(model):
#     key = id(model)
#     if key not in explainer_cache:
#         explainer_cache[key] = shap.TreeExplainer(model)
#     return explainer_cache[key]

# # global models
# risk_model = load_model("models/risk_model.pkl")
# district_encoder = load_encoder("models/district_encoder.pkl")
# risk_features = load_features("models/risk_features.pkl")

# # feature engineering 
# def create_features(df):

#     # Approximation (mention in research paper)
#     df["rainfall_7d_sum"] = df["rainfall"] * 7

#     df["temp_5d_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2
#     df["humidity_5d_avg"] = df["humidity"]

#     df["rainfall_trend"] = 0
#     df["temp_trend"] = 0

#     df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

#     df["ideal_temp"] = (
#         (df["temperature_min"] >= 18) &
#         (df["temperature_max"] <= 32)
#     ).astype(int)

#     df["soil_moisture_est"] = (
#         df["rainfall_7d_sum"] * 0.6 +
#         df["humidity_5d_avg"] * 0.3
#     )

#     return df

# # shap 
# def get_shap_explanation(model, df):

#     explainer = get_explainer(model)
#     shap_values = explainer.shap_values(df)

#     if isinstance(shap_values, list):
#         if hasattr(model, "predict_proba"):
#             class_index = np.argmax(model.predict_proba(df)[0])
#         else:
#             class_index = 0
#         shap_values = shap_values[class_index]

#     values = shap_values[0]

#     impacts = []
#     for i, f in enumerate(df.columns):
#         impacts.append({
#             "feature": f,
#             "impact": float(values[i]),
#             "type": "positive" if values[i] > 0 else "negative"
#         })

#     impacts = sorted(impacts, key=lambda x: abs(x["impact"]), reverse=True)

#     return impacts[:5]

# # health 
# @app.get("/health")
# def health():
#     return {"status": "ok"}

# # predict 
# @app.post("/predict")
# def predict(data: InputSchema):

#     start = time.time()
#     request_id = str(uuid.uuid4())

#     try:
#         df = pd.DataFrame([data.dict()])

#         crop = data.crop
#         explain_flag = data.explain

#         df = df.drop(columns=["crop"], errors="ignore")

#         # district encoding 
#         if "district" in df.columns and district_encoder:

#             district_val = df["district"][0]

#             if district_val is not None:
#                 if district_val not in district_encoder.classes_:
#                     raise HTTPException(400, "Unknown district")

#                 df["district"] = district_encoder.transform([district_val])[0]

#         # feature engineering 
#         df = create_features(df)

#         # risk model
#         if risk_model and risk_features:
#             risk_input = df.reindex(columns=risk_features, fill_value=0)
#             df["risk_prediction"] = risk_model.predict(risk_input)[0]
#         else:
#             df["risk_prediction"] = 0

#         # loading model
#         safe_crop = crop.replace(" ", "_").lower()

#         model_path = f"models/model_{safe_crop}.pkl"
#         encoder_path = f"models/encoder_{safe_crop}.pkl"
#         features_path = f"models/features_{safe_crop}.pkl"

#         model = load_model(model_path)
#         encoder = load_encoder(encoder_path)
#         features = load_features(features_path)

#         if model is None or encoder is None or features is None:
#             raise HTTPException(404, f"Model for {crop} not found")

#         # align features 
#         df = df.reindex(columns=features, fill_value=0)

#         # prediction 
#         proba = model.predict_proba(df)
#         pred = np.argmax(proba, axis=1)

#         prediction = encoder.inverse_transform(pred)[0]
#         confidence = float(np.max(proba))

#         # shap optional
#         explanation = []
#         if explain_flag:
#             explanation = get_shap_explanation(model, df)

#         latency = round(time.time() - start, 3)

#         logger.info(f"Request {request_id} completed in {latency}s")

#         return {
#             "status": "success",
#             "request_id": request_id,
#             "crop": crop,
#             "sowing_decision": prediction,
#             "confidence": confidence,
#             "risk_level": int(df["risk_prediction"][0]),
#             "top_reasons": explanation,
#             "latency": f"{latency}s"
#         }

#     except HTTPException as e:
#         raise e

#     except Exception as e:
#         logger.error(f"Request {request_id} failed: {str(e)}")
#         raise HTTPException(500, str(e))







from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import shap
import numpy as np
import os
import logging
from logging.handlers import RotatingFileHandler
import time
import uuid

app = FastAPI(title="Smart Farming API")

# root route
@app.get("/")
def home():
    return {"message": "Smart Farming API is running"}

@app.get("/favicon.ico")
def favicon():
    return{"message": "No favicon"}

# request schema
class InputSchema(BaseModel):
    crop: str
    rainfall: float
    temperature_max: float
    temperature_min: float
    humidity: float
    district: str | None = None
    explain: bool = False

# logging
logger = logging.getLogger("smart_farming")
logger.setLevel(logging.INFO)

handler = RotatingFileHandler("app.log", maxBytes=2000000, backupCount=3)
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)

# cache
model_cache = {}
encoder_cache = {}
features_cache = {}
explainer_cache = {}

def load_model(path):
    if path not in model_cache:
        if not os.path.exists(path):
            return None
        model_cache[path] = joblib.load(path)
    return model_cache[path]

def load_encoder(path):
    if path not in encoder_cache:
        if not os.path.exists(path):
            return None
        encoder_cache[path] = joblib.load(path)
    return encoder_cache[path]

def load_features(path):
    if path not in features_cache:
        if not os.path.exists(path):
            return None
        features_cache[path] = joblib.load(path)
    return features_cache[path]

def get_explainer(model):
    key = id(model)
    if key not in explainer_cache:
        explainer_cache[key] = shap.TreeExplainer(model)
    return explainer_cache[key]

# load global models
risk_model = load_model("models/risk_model.pkl")
district_encoder = load_encoder("models/district_encoder.pkl")
risk_features = load_features("models/risk_features.pkl")

# feature engineering
def create_features(df):
    df["rainfall_7d_sum"] = df["rainfall"] * 7

    df["temp_5d_avg"] = (df["temperature_max"] + df["temperature_min"]) / 2
    df["humidity_5d_avg"] = df["humidity"]

    df["rainfall_trend"] = 0
    df["temp_trend"] = 0

    df["good_rain"] = (df["rainfall_7d_sum"] > 20).astype(int)

    df["ideal_temp"] = (
        (df["temperature_min"] >= 18) &
        (df["temperature_max"] <= 32)
    ).astype(int)

    df["soil_moisture_est"] = (
        df["rainfall_7d_sum"] * 0.6 +
        df["humidity_5d_avg"] * 0.3
    )

    return df

# shap explanation
def get_shap_explanation(model, df):
    explainer = get_explainer(model)
    shap_values = explainer.shap_values(df)

    if isinstance(shap_values, list):
        class_index = np.argmax(model.predict_proba(df)[0])
        shap_values = shap_values[class_index]

    values = shap_values[0]

    impacts = []
    for i, f in enumerate(df.columns):
        impacts.append({
            "feature": f,
            "impact": float(values[i]),
            "type": "positive" if values[i] > 0 else "negative"
        })

    impacts = sorted(impacts, key=lambda x: abs(x["impact"]), reverse=True)

    return impacts[:5]

# health check
@app.get("/health")
def health():
    return {"status": "ok"}

# prediction API
@app.post("/predict")
def predict(data: InputSchema):

    start = time.time()
    request_id = str(uuid.uuid4())

    try:
        df = pd.DataFrame([data.dict()])

        crop = data.crop
        explain_flag = data.explain

        df = df.drop(columns=["crop"], errors="ignore")

        # district encoding
        if "district" in df.columns and district_encoder:
            district_val = df["district"][0]

            if district_val is not None:
                if district_val not in district_encoder.classes_:
                    raise HTTPException(400, "Unknown district")

                df["district"] = district_encoder.transform([district_val])[0]

        # feature engineering
        df = create_features(df)

        # risk model
        if risk_model and risk_features:
            risk_input = df.reindex(columns=risk_features, fill_value=0)
            df["risk_prediction"] = risk_model.predict(risk_input)[0]
        else:
            df["risk_prediction"] = 0

        # load crop model
        safe_crop = crop.replace(" ", "_").lower()

        model_path = f"models/model_{safe_crop}.pkl"
        encoder_path = f"models/encoder_{safe_crop}.pkl"
        features_path = f"models/features_{safe_crop}.pkl"

        model = load_model(model_path)
        encoder = load_encoder(encoder_path)
        features = load_features(features_path)

        if model is None or encoder is None or features is None:
            raise HTTPException(404, f"Model for {crop} not found")

        df = df.reindex(columns=features, fill_value=0)

        # prediction
        proba = model.predict_proba(df)
        pred = np.argmax(proba, axis=1)

        prediction = encoder.inverse_transform(pred)[0]
        confidence = float(np.max(proba))

        # shap explanation
        explanation = []
        if explain_flag:
            explanation = get_shap_explanation(model, df)

        latency = round(time.time() - start, 3)

        logger.info(f"Request {request_id} completed in {latency}s")

        return {
            "status": "success",
            "request_id": request_id,
            "crop": crop,
            "sowing_decision": prediction,
            "confidence": confidence,
            "risk_level": int(df["risk_prediction"][0]),
            "top_reasons": explanation,
            "latency": f"{latency}s"
        }

    except HTTPException as e:
        raise e

    except Exception as e:
        logger.error(f"Request {request_id} failed: {str(e)}")
        raise HTTPException(500, str(e))


# ==================== MODEL METRICS ENDPOINTS ====================

@app.get("/metrics")
def get_all_metrics():
    """
    Get all model metrics including accuracy, precision, recall, and F1 scores
    """
    try:
        all_metrics = get_model_metrics()
        overall = get_overall_metrics()
        
        return {
            "status": "success",
            "overall_metrics": overall,
            "models": all_metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/{model_name}")
def get_specific_model_metrics(model_name: str):
    """
    Get metrics for a specific model
    
    Args:
        model_name: One of 'crop_model', 'risk_model', 'suitability_model'
    """
    valid_models = ["crop_model", "risk_model", "suitability_model"]
    
    if model_name not in valid_models:
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid model name. Valid options: {', '.join(valid_models)}"
        )
    
    try:
        metrics = get_model_metrics(model_name)
        
        if not metrics:
            raise HTTPException(status_code=404, detail=f"Metrics not found for {model_name}")
        
        return {
            "status": "success",
            "model_name": model_name,
            "metrics": metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health_check():
    """
    Health check endpoint with model information
    """
    return {
        "status": "healthy",
        "service": "Smart Farming API",
        "version": "1.0.0",
        "models_available": list(get_model_metrics().keys()),
        "overall_system_accuracy": get_overall_metrics()["overall_accuracy"]
    }