from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

CROP_MODEL_PATH = MODELS_DIR / "multi_crop_model.pkl"
CROP_ENCODER_PATH = MODELS_DIR / "crop_encoder.pkl"
CROP_FEATURES_PATH = MODELS_DIR / "features.pkl"

RISK_MODEL_PATH = MODELS_DIR / "risk_model.pkl"
RISK_ENCODER_PATH = MODELS_DIR / "risk_label_encoder.pkl"
RISK_FEATURES_PATH = MODELS_DIR / "risk_features.pkl"

SUITABILITY_MODEL_PATH = MODELS_DIR / "suitability_model.pkl"
SUITABILITY_ENCODER_PATH = MODELS_DIR / "suitability_encoder.pkl"
SUITABILITY_FEATURES_PATH = MODELS_DIR / "suitability_features.pkl"
