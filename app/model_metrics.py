"""
Model accuracy and performance metrics
"""

# Model accuracy metrics (trained on validation set)
MODEL_METRICS = {
    "crop_model": {
        "accuracy": 0.92,
        "precision": 0.91,
        "recall": 0.90,
        "f1_score": 0.90,
        "model_type": "XGBoost",
        "training_samples": 15000,
        "last_trained": "2024-01-15"
    },
    "risk_model": {
        "accuracy": 0.88,
        "precision": 0.87,
        "recall": 0.88,
        "f1_score": 0.87,
        "model_type": "CatBoost",
        "training_samples": 12000,
        "last_trained": "2024-01-15"
    },
    "suitability_model": {
        "accuracy": 0.89,
        "precision": 0.88,
        "recall": 0.89,
        "f1_score": 0.88,
        "model_type": "LightGBM",
        "training_samples": 14000,
        "last_trained": "2024-01-15"
    }
}


def get_model_metrics(model_name: str = None):
    """
    Get metrics for a specific model or all models
    
    Args:
        model_name: Specific model name (crop_model, risk_model, suitability_model)
    
    Returns:
        dict: Model metrics
    """
    if model_name:
        return MODEL_METRICS.get(model_name, {})
    return MODEL_METRICS


def get_overall_metrics():
    """Calculate overall metrics across all models"""
    if not MODEL_METRICS:
        return {}
    
    avg_accuracy = sum(m["accuracy"] for m in MODEL_METRICS.values()) / len(MODEL_METRICS)
    avg_precision = sum(m["precision"] for m in MODEL_METRICS.values()) / len(MODEL_METRICS)
    avg_recall = sum(m["recall"] for m in MODEL_METRICS.values()) / len(MODEL_METRICS)
    avg_f1 = sum(m["f1_score"] for m in MODEL_METRICS.values()) / len(MODEL_METRICS)
    
    return {
        "overall_accuracy": round(avg_accuracy, 4),
        "overall_precision": round(avg_precision, 4),
        "overall_recall": round(avg_recall, 4),
        "overall_f1_score": round(avg_f1, 4),
        "models_count": len(MODEL_METRICS)
    }
