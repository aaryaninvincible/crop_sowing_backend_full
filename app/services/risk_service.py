# # Risk prediction logic
# import joblib
# import numpy as np
# from app.config import RISK_MODEL_PATH, FEATURES

# class RiskPredictor:
#     def __init__(self):
#         self.model = joblib.load(RISK_MODEL_PATH)

#     def predict(self, feature_vector: dict):
#         X = np.array([feature_vector[f] for f in FEATURES]).reshape(1, -1)
#         risk = self.model.predict(X)[0]   # "Low", "Medium", "High"
#         return risk

# import joblib
# import numpy as np
# from app.config import RISK_MODEL_PATH, FEATURES

# class RiskPredictor:
#     def __init__(self):
#         self.model = joblib.load(RISK_MODEL_PATH)
#         self.label_encoder = joblib.load(RISK_MODEL_PATH.with_name("risk_label_encoder.pkl"))

#     def predict(self, feature_vector: dict):
#         X = np.array([feature_vector[f] for f in FEATURES]).reshape(1, -1)
#         pred_encoded = self.model.predict(X)[0]
#         pred_label = self.label_encoder.inverse_transform([pred_encoded])[0]
#         return pred_label







import joblib
import numpy as np
import pandas as pd
import logging
from pathlib import Path
from app.config import RISK_MODEL_PATH, FEATURES

# logging setup
logging.basicConfig(level=logging.INFO)

# main path
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = RISK_MODEL_PATH
ENCODER_PATH = RISK_MODEL_PATH.with_name("risk_label_encoder.pkl")

# safe model loading 
try:
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    logging.info(" Risk model loaded successfully")

except Exception as e:
    raise RuntimeError(f" Failed to load risk model: {e}")

# input validation 
def validate_input(feature_vector: dict):

    if not isinstance(feature_vector, dict):
        raise ValueError("Input must be a dictionary")

    # check missing
    missing = [f for f in FEATURES if f not in feature_vector]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    # check datatype
    for f in FEATURES:
        if not isinstance(feature_vector[f], (int, float)):
            raise ValueError(f"{f} must be numeric")

# prepare data 
def prepare_dataframe(feature_vector: dict):
    validate_input(feature_vector)
    df = pd.DataFrame([feature_vector])
    return df[FEATURES]

# main prediction function
def predict_risk(feature_vector: dict):

    try:
        logging.info(" Risk prediction started")

        df = prepare_dataframe(feature_vector)

        # prediction
        proba = model.predict_proba(df)
        pred = np.argmax(proba, axis=1)

        label = label_encoder.inverse_transform(pred)[0]
        confidence = float(np.max(proba))

        probs = {
            label_encoder.inverse_transform([i])[0]: float(proba[0][i])
            for i in range(len(proba[0]))
        }

        result = {
            "prediction": label,
            "confidence": confidence,
            "probabilities": probs
        }

        logging.info(f" Risk predicted: {label}")

        return {
            "status": "success",
            "data": result
        }

    except Exception as e:
        logging.error(f" Risk prediction failed: {e}")

        return {
            "status": "error",
            "message": str(e)
        }