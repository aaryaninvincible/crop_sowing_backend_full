import joblib
import numpy as np
import pandas as pd
import logging
from pathlib import Path

# logging 
logging.basicConfig(level=logging.INFO)

# path setup 
BASE_DIR = Path(__file__).resolve().parent.parent

XGB_PATH = BASE_DIR / "models/suitability/xgb_model.pkl"
CAT_PATH = BASE_DIR / "models/suitability/cat_model.pkl"
LGB_PATH = BASE_DIR / "models/suitability/lgb_model.pkl"
ENCODER_PATH = BASE_DIR / "models/suitability/suitability_encoder.pkl"
FEATURES_PATH = BASE_DIR / "models/suitability/suitability_features.pkl"

# loading model
try:
    xgb_model = joblib.load(XGB_PATH)
    cat_model = joblib.load(CAT_PATH)
    lgb_model = joblib.load(LGB_PATH)

    encoder = joblib.load(ENCODER_PATH)
    features = joblib.load(FEATURES_PATH)

    logging.info(" Ensemble models loaded successfully")

except Exception as e:
    raise RuntimeError(f" Failed to load ensemble models: {e}")

# model weight 
WEIGHTS = {
    "xgb": 0.4,
    "cat": 0.3,
    "lgb": 0.3
}

# input validation
def validate_input(data: dict):

    if not isinstance(data, dict):
        raise ValueError("Input must be a dictionary")

    missing = [f for f in features if f not in data]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    for f in features:
        if not isinstance(data[f], (int, float)):
            raise ValueError(f"{f} must be numeric")

# prepare data 
def prepare_df(data: dict):
    validate_input(data)
    df = pd.DataFrame([data])
    return df[features]

# main prediction function 
def predict_suitability(input_data: dict):

    try:
        logging.info(" Suitability prediction started")

        df = prepare_df(input_data)

        # model prediction 
        xgb_p = xgb_model.predict_proba(df)
        cat_p = cat_model.predict_proba(df)
        lgb_p = lgb_model.predict_proba(df)

        # weighed ensemble 
        final_p = (
            WEIGHTS["xgb"] * xgb_p +
            WEIGHTS["cat"] * cat_p +
            WEIGHTS["lgb"] * lgb_p
        )

        pred = np.argmax(final_p, axis=1)

        label = encoder.inverse_transform(pred)[0]
        confidence = float(np.max(final_p))

        probs = {
            encoder.inverse_transform([i])[0]: float(final_p[0][i])
            for i in range(len(final_p[0]))
        }

        result = {
            "prediction": label,
            "confidence": confidence,
            "probabilities": probs
        }

        logging.info(f" Suitability predicted: {label}")

        return {
            "status": "success",
            "data": result
        }

    except Exception as e:
        logging.error(f" Suitability prediction failed: {e}")

        return {
            "status": "error",
            "message": str(e)
        }