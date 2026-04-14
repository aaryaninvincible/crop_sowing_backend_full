import joblib
import shap
import pandas as pd
import logging
from pathlib import Path

# loggijng 
logging.basicConfig(level=logging.INFO)

# path setup 
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models/risk/risk_model.pkl"
FEATURES_PATH = BASE_DIR / "models/encoders/risk_features.pkl"

# loading model 
try:
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)

    # SHAP explainer (Tree-based model)
    explainer = shap.TreeExplainer(model)

    logging.info(" SHAP service loaded")

except Exception as e:
    raise RuntimeError(f" SHAP service init failed: {e}")

# validation 
def validate_input(data: dict):
    if not isinstance(data, dict):
        raise ValueError("Input must be dictionary")

    missing = [f for f in features if f not in data]
    if missing:
        raise ValueError(f"Missing features: {missing}")

# prepare data 
def prepare_df(data: dict):
    validate_input(data)
    df = pd.DataFrame([data])
    return df[features]

# shap explaination function
def explain_risk(input_data: dict):

    try:
        logging.info(" SHAP explanation started")

        df = prepare_df(input_data)

        shap_values = explainer.shap_values(df)

        # handle multi-class
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        explanation = {
            feature: float(value)
            for feature, value in zip(features, shap_values[0])
        }

        # top important features
        sorted_features = sorted(
            explanation.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:5]

        return {
            "status": "success",
            "data": {
                "feature_contributions": explanation,
                "top_factors": sorted_features
            }
        }

    except Exception as e:
        logging.error(f" SHAP failed: {e}")

        return {
            "status": "error",
            "message": str(e)
        }