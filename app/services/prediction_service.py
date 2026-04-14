# import joblib
# import numpy as np
# import logging
# from datetime import datetime
# from pathlib import Path

# from app.config import SOWING_MODEL_PATH, FEATURES

# # logging setup
# LOG_DIR = Path("logs")
# LOG_DIR.mkdir(exist_ok=True)

# logging.basicConfig(
#     filename=LOG_DIR / "prediction.log",
#     level=logging.INFO,
#     format="%(asctime)s - %(levelname)s - %(message)s"
# )

# class SowingPredictor:

#     def __init__(self):
#         # model versioning 
#         self.model_version = "v1.0"

#         self.model = joblib.load(SOWING_MODEL_PATH)
#         self.label_encoder = joblib.load(
#             SOWING_MODEL_PATH.with_name("sowing_label_encoder.pkl")
#         )

#         logging.info(f"Model loaded | Version: {self.model_version}")

#     def validate_features(self, feature_vector):
#         """ Auto validation of features"""
#         missing = [f for f in FEATURES if f not in feature_vector]

#         if missing:
#             raise ValueError(f"Missing features: {missing}")

#         return True

#     def preprocess_features(self, feature_vector):
#         """ Safe conversion + ordering"""
#         X = []

#         for f in FEATURES:
#             value = feature_vector[f]

#             try:
#                 value = float(value)
#             except:
#                 raise ValueError(f"Invalid value for {f}: {value}")

#             X.append(value)

#         return np.array(X).reshape(1, -1)

#     def predict(self, feature_vector: dict):
#         try:
#             # validation
#             self.validate_features(feature_vector)

#             # preprocess
#             X = self.preprocess_features(feature_vector)

#             # prediction
#             pred_encoded = self.model.predict(X)[0]
#             pred_label = self.label_encoder.inverse_transform([pred_encoded])[0]

#             proba = float(self.model.predict_proba(X).max())

#             # log sucess
#             logging.info({
#                 "event": "prediction_success",
#                 "model_version": self.model_version,
#                 "prediction": pred_label,
#                 "confidence": proba
#             })

#             return pred_label, proba

#         except Exception as e:
#             # log error
#             logging.error({
#                 "event": "prediction_failed",
#                 "error": str(e),
#                 "input": feature_vector
#             })

#             raise RuntimeError(f"Sowing prediction failed: {str(e)}")











# import joblib
# import numpy as np
# import pandas as pd
# from pathlib import Path

# # main path
# BASE_DIR = Path(__file__).resolve().parent.parent

# # Crop
# crop_model = joblib.load(BASE_DIR / "models/crop_model.pkl")
# crop_encoder = joblib.load(BASE_DIR / "models/encoders/crop_encoder.pkl")
# crop_scaler = joblib.load(BASE_DIR / "models/encoders/crop_scaler.pkl")
# crop_features = joblib.load(BASE_DIR / "models/encoders/crop_features.pkl")

# # Rice
# rice_model = joblib.load(BASE_DIR / "models/sowing/sowing_model_rice.pkl")
# rice_scaler = joblib.load(BASE_DIR / "models/encoders/rice_scaler.pkl")
# rice_features = joblib.load(BASE_DIR / "models/encoders/rice_features.pkl")

# # Wheat
# wheat_model = joblib.load(BASE_DIR / "models/sowing/sowing_model_wheat.pkl")
# wheat_scaler = joblib.load(BASE_DIR / "models/encoders/wheat_scaler.pkl")
# wheat_features = joblib.load(BASE_DIR / "models/encoders/wheat_features.pkl")

# # Risk
# risk_model = joblib.load(BASE_DIR / "models/risk/risk_model.pkl")
# risk_scaler = joblib.load(BASE_DIR / "models/encoders/risk_scaler.pkl")
# risk_features = joblib.load(BASE_DIR / "models/encoders/risk_features.pkl")
# risk_encoder = joblib.load(BASE_DIR / "models/encoders/risk_label_encoder.pkl")

# # Suitability (Ensemble)
# xgb_model = joblib.load(BASE_DIR / "models/suitability/xgb_model.pkl")
# cat_model = joblib.load(BASE_DIR / "models/suitability/cat_model.pkl")
# lgb_model = joblib.load(BASE_DIR / "models/suitability/lgb_model.pkl")
# suit_encoder = joblib.load(BASE_DIR / "models/suitability/suitability_encoder.pkl")


# # main class
# class PredictionService:

#     def __init__(self):
#         pass

#     # ---------- CROP PREDICTION ---------- #
#     def predict_crop(self, input_data: dict):
#         df = pd.DataFrame([input_data])
#         df = df[crop_features]

#         X = crop_scaler.transform(df)
#         pred = crop_model.predict(X)

#         return crop_encoder.inverse_transform(pred)[0]

#     # ---------- SOWING ---------- #
#     def predict_sowing(self, input_data: dict, crop: str):

#         if crop.lower() == "rice":
#             df = pd.DataFrame([input_data])[rice_features]
#             X = rice_scaler.transform(df)
#             return rice_model.predict(X)[0]

#         elif crop.lower() == "wheat":
#             df = pd.DataFrame([input_data])[wheat_features]
#             X = wheat_scaler.transform(df)
#             return wheat_model.predict(X)[0]

#         else:
#             return 0  # fallback

#     # ---------- RISK ---------- #
#     def predict_risk(self, input_data: dict):
#         df = pd.DataFrame([input_data])[risk_features]
#         X = risk_scaler.transform(df)

#         pred = risk_model.predict(X)
#         return risk_encoder.inverse_transform(pred)[0]

#     # ---------- ENSEMBLE ---------- #
#     def predict_suitability(self, input_data: dict):

#         df = pd.DataFrame([input_data])

#         xgb_p = xgb_model.predict_proba(df)
#         cat_p = cat_model.predict_proba(df)
#         lgb_p = lgb_model.predict_proba(df)

#         # weights
#         w1, w2, w3 = 0.4, 0.3, 0.3

#         final_p = w1*xgb_p + w2*cat_p + w3*lgb_p
#         pred = np.argmax(final_p, axis=1)

#         return suit_encoder.inverse_transform(pred)[0]

#     # ---------- FINAL PIPELINE ---------- #
#     def predict(self, input_data: dict):

#         # Step 1: Crop
#         crop = self.predict_crop(input_data)

#         # Step 2: Sowing
#         sowing = self.predict_sowing(input_data, crop)

#         # Step 3: Risk
#         risk = self.predict_risk(input_data)

#         # Step 4: Suitability
#         suitability = self.predict_suitability(input_data)

#         # Final Output
#         return {
#             "crop": crop,
#             "sowing": int(sowing),
#             "risk": risk,
#             "suitability": suitability
#         }




# import joblib
# import numpy as np
# import pandas as pd
# from pathlib import Path

# # path
# # ==============================
# BASE_DIR = Path(__file__).resolve().parent.parent

# # loading models

# # Crop
# crop_model = joblib.load(BASE_DIR / "models/crop_model.pkl")
# crop_encoder = joblib.load(BASE_DIR / "models/encoders/crop_encoder.pkl")
# crop_scaler = joblib.load(BASE_DIR / "models/encoders/crop_scaler.pkl")
# crop_features = joblib.load(BASE_DIR / "models/encoders/crop_features.pkl")

# # Rice
# rice_model = joblib.load(BASE_DIR / "models/sowing/sowing_model_rice.pkl")
# rice_scaler = joblib.load(BASE_DIR / "models/encoders/rice_scaler.pkl")
# rice_features = joblib.load(BASE_DIR / "models/encoders/rice_features.pkl")

# # Wheat
# wheat_model = joblib.load(BASE_DIR / "models/sowing/sowing_model_wheat.pkl")
# wheat_scaler = joblib.load(BASE_DIR / "models/encoders/wheat_scaler.pkl")
# wheat_features = joblib.load(BASE_DIR / "models/encoders/wheat_features.pkl")

# # Risk
# risk_model = joblib.load(BASE_DIR / "models/risk/risk_model.pkl")
# risk_scaler = joblib.load(BASE_DIR / "models/encoders/risk_scaler.pkl")
# risk_features = joblib.load(BASE_DIR / "models/encoders/risk_features.pkl")
# risk_encoder = joblib.load(BASE_DIR / "models/encoders/risk_label_encoder.pkl")

# # Suitability (Ensemble)
# xgb_model = joblib.load(BASE_DIR / "models/suitability/xgb_model.pkl")
# cat_model = joblib.load(BASE_DIR / "models/suitability/cat_model.pkl")
# lgb_model = joblib.load(BASE_DIR / "models/suitability/lgb_model.pkl")
# suit_encoder = joblib.load(BASE_DIR / "models/suitability/suitability_encoder.pkl")

# # OPTIONAL (if saved)
# try:
#     suit_features = joblib.load(BASE_DIR / "models/suitability/suitability_features.pkl")
# except:
#     suit_features = None


# # helper function

# def safe_dataframe(input_data: dict, features: list):
#     df = pd.DataFrame([input_data])
#     return df.reindex(columns=features, fill_value=0)


# def get_confidence_and_probs(proba, encoder):
#     confidence = float(np.max(proba))
#     probs = {
#         encoder.inverse_transform([i])[0]: float(proba[0][i])
#         for i in range(len(proba[0]))
#     }
#     return confidence, probs


# # main class

# class PredictionService:

#     # ---------- CROP ---------- #
#     def predict_crop(self, input_data: dict):
#         df = safe_dataframe(input_data, crop_features)
#         X = crop_scaler.transform(df)

#         pred = crop_model.predict(X)
#         proba = crop_model.predict_proba(X)

#         crop = crop_encoder.inverse_transform(pred)[0]
#         confidence, probs = get_confidence_and_probs(proba, crop_encoder)

#         return crop, confidence, probs

#     # ---------- SOWING ---------- #
#     def predict_sowing(self, input_data: dict, crop: str):

#         sowing_map = {
#             0: "Early",
#             1: "Mid",
#             2: "Late"
#         }

#         if crop.lower() == "rice":
#             df = safe_dataframe(input_data, rice_features)
#             X = rice_scaler.transform(df)
#             pred = rice_model.predict(X)[0]

#         elif crop.lower() == "wheat":
#             df = safe_dataframe(input_data, wheat_features)
#             X = wheat_scaler.transform(df)
#             pred = wheat_model.predict(X)[0]

#         else:
#             return "Unknown"

#         return sowing_map.get(int(pred), "Unknown")

#     # ---------- RISK ---------- #
#     def predict_risk(self, input_data: dict):
#         df = safe_dataframe(input_data, risk_features)
#         X = risk_scaler.transform(df)

#         pred = risk_model.predict(X)
#         proba = risk_model.predict_proba(X)

#         risk = risk_encoder.inverse_transform(pred)[0]
#         confidence, probs = get_confidence_and_probs(proba, risk_encoder)

#         return risk, confidence, probs

#     # ---------- SUITABILITY (ENSEMBLE) ---------- #
#     def predict_suitability(self, input_data: dict):

#         df = pd.DataFrame([input_data])

#         if suit_features:
#             df = safe_dataframe(input_data, suit_features)

#         # probabilities
#         xgb_p = xgb_model.predict_proba(df)
#         cat_p = cat_model.predict_proba(df)
#         lgb_p = lgb_model.predict_proba(df)

#         # weighted ensemble
#         w1, w2, w3 = 0.4, 0.3, 0.3
#         final_p = w1*xgb_p + w2*cat_p + w3*lgb_p

#         pred = np.argmax(final_p, axis=1)
#         suitability = suit_encoder.inverse_transform(pred)[0]

#         confidence, probs = get_confidence_and_probs(final_p, suit_encoder)

#         return suitability, confidence, probs

#     # ---------- FINAL PIPELINE ---------- #
#     def predict(self, input_data: dict):

#         # Step 1: Crop
#         crop, crop_conf, crop_probs = self.predict_crop(input_data)

#         # Step 2: Sowing
#         sowing = self.predict_sowing(input_data, crop)

#         # Step 3: Risk
#         risk, risk_conf, risk_probs = self.predict_risk(input_data)

#         # Step 4: Suitability
#         suitability, suit_conf, suit_probs = self.predict_suitability(input_data)

#         # Final Output
#         return {
#             "crop": {
#                 "prediction": crop,
#                 "confidence": crop_conf,
#                 "probabilities": crop_probs
#             },
#             "sowing": sowing,
#             "risk": {
#                 "prediction": risk,
#                 "confidence": risk_conf,
#                 "probabilities": risk_probs
#             },
#             "suitability": {
#                 "prediction": suitability,
#                 "confidence": suit_conf,
#                 "probabilities": suit_probs
#             }
#         }






import logging
import uuid
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from .weather_service import predict_weather
from .crop_service import predict_crop
from .sowing_service import predict_sowing
from .risk_service import predict_risk
from .ensemble_service import predict_suitability

# logging file format
logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# gloabl input validation
def validate_global_input(data: dict):
    if not isinstance(data, dict):
        raise ValueError("Input must be dictionary")
    if len(data) == 0:
        raise ValueError("Input cannot be empty")

# health check
def health_check():
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat()
    }

# main pipeline 
def predict_all(input_data: dict):

    request_id = str(uuid.uuid4())
    timestamp = datetime.utcnow().isoformat()
    start_time = time.time()

    logger.info(f" Prediction started | request_id={request_id}")

    try:
        # validation 
        validate_global_input(input_data)

        results = {}

        # parallel execution ( crop , weather and risk)
        with ThreadPoolExecutor() as executor:
            weather_future = executor.submit(predict_weather, input_data)
            crop_future = executor.submit(predict_crop, input_data)
            risk_future = executor.submit(predict_risk, input_data)

            weather_result = weather_future.result()
            crop_result = crop_future.result()
            risk_result = risk_future.result()

        results["weather"] = weather_result
        results["crop"] = crop_result
        results["risk"] = risk_result

        # sowing
        crop_name = ""

        if crop_result.get("status") == "success":
            crop_name = crop_result["data"].get("prediction", "")

        try:
            sowing_result = predict_sowing(input_data, crop_name)
            results["sowing"] = sowing_result
        except Exception as e:
            logger.error(f"Sowing error: {e}")
            results["sowing"] = {"status": "error", "data": None, "error": str(e)}

        # ssuitability ensemble
        try:
            suitability_result = predict_suitability(input_data)
            results["suitability"] = suitability_result
        except Exception as e:
            logger.error(f"Suitability error: {e}")
            results["suitability"] = {"status": "error", "data": None, "error": str(e)}

        # latency 
        latency = round(time.time() - start_time, 3)

        logger.info(f" Prediction completed | request_id={request_id} | latency={latency}s")

        return {
            "status": "success",
            "request_id": request_id,
            "timestamp": timestamp,
            "latency": f"{latency}s",
            "data": results,
            "error": None
        }

    except Exception as e:
        logger.error(f" Pipeline failed | request_id={request_id} | error={e}")

        return {
            "status": "error",
            "request_id": request_id,
            "timestamp": timestamp,
            "data": None,
            "error": str(e)
        }