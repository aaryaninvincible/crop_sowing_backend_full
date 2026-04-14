import joblib
import numpy as np
import pandas as pd
import logging
from pathlib import Path

# logging 
logging.basicConfig(level=logging.INFO)

# path
BASE_DIR = Path(__file__).resolve().parent.parent

RICE_MODEL_PATH = BASE_DIR / "models/sowing/sowing_model_rice.pkl"
WHEAT_MODEL_PATH = BASE_DIR / "models/sowing/sowing_model_wheat.pkl"

RICE_FEATURES_PATH = BASE_DIR / "models/encoders/rice_features.pkl"
WHEAT_FEATURES_PATH = BASE_DIR / "models/encoders/wheat_features.pkl"

# loading model
try:
    rice_model = joblib.load(RICE_MODEL_PATH)
    wheat_model = joblib.load(WHEAT_MODEL_PATH)

    rice_features = joblib.load(RICE_FEATURES_PATH)
    wheat_features = joblib.load(WHEAT_FEATURES_PATH)

    logging.info(" Sowing models loaded")

except Exception as e:
    raise RuntimeError(f" Failed to load sowing models: {e}")

# validation 
def validate_input(data: dict, features: list):

    if not isinstance(data, dict):
        raise ValueError("Input must be a dictionary")

    missing = [f for f in features if f not in data]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    for f in features:
        if not isinstance(data[f], (int, float)):
            raise ValueError(f"{f} must be numeric")

# prepare input 
def prepare_df(data: dict, features: list):
    validate_input(data, features)
    df = pd.DataFrame([data])
    return df[features]

# main function 
def predict_sowing(input_data: dict, crop: str):

    try:
        logging.info(f" Predicting sowing for: {crop}")

        crop = crop.lower()

        # model selection 
        if crop == "rice":
            model = rice_model
            features = rice_features

        elif crop == "wheat":
            model = wheat_model
            features = wheat_features

        else:
            return {
                "status": "error",
                "message": f"Unsupported crop: {crop}"
            }

        # data prep
        df = prepare_df(input_data, features)

        # prediction
        proba = model.predict_proba(df)
        pred = np.argmax(proba, axis=1)

        prediction = int(pred[0])
        confidence = float(np.max(proba))

        # optional readable labels
        label_map = {
            0: "Early Sowing",
            1: "Mid Sowing",
            2: "Late Sowing"
        }

        result = {
            "prediction": label_map.get(prediction, prediction),
            "confidence": confidence,
            "probabilities": {
                label_map.get(i, str(i)): float(proba[0][i])
                for i in range(len(proba[0]))
            }
        }

        logging.info(f" Sowing result: {result['prediction']}")

        return {
            "status": "success",
            "data": result
        }

    except Exception as e:
        logging.error(f" Error in sowing prediction: {e}")

        return {
            "status": "error",
            "message": str(e)
        }