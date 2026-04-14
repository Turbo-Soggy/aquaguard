"""
AquaGuard - SageMaker Inference Script

Serves the XGBoost water potability model via a SageMaker
real-time endpoint. Supports JSON and CSV input formats.
"""

import json
import logging
import os

import numpy as np
import xgboost as xgb

logger = logging.getLogger(__name__)

FEATURES = [
    "ph", "hardness", "solids", "chloramines", "sulfate",
    "conductivity", "organic_carbon", "trihalomethanes", "turbidity",
]

WHO_THRESHOLDS = {
    "ph":              (6.5,  8.5),
    "chloramines":     (0.0,  4.0),
    "trihalomethanes": (0.0, 80.0),
    "turbidity":       (0.0,  4.0),
}


def model_fn(model_dir: str):
    """Load model artifact from SageMaker model directory."""
    model_path = os.path.join(model_dir, "xgboost-model")
    booster = xgb.Booster()
    booster.load_model(model_path)
    logger.info("Loaded model from %s", model_dir)
    return booster


def input_fn(request_body, content_type: str = "application/json"):
    """Deserialize the incoming request into an XGBoost DMatrix."""
    if content_type == "application/json":
        data = json.loads(request_body)
        if isinstance(data, dict):
            data = [data]
        rows = [[float(rec.get(feat, 0.0)) for feat in FEATURES] for rec in data]

    elif content_type == "text/csv":
        rows = [
            [float(v) for v in line.split(",")]
            for line in request_body.strip().splitlines()
            if line.strip()
        ]
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

    return xgb.DMatrix(np.array(rows, dtype=np.float32), feature_names=FEATURES)


def predict_fn(input_data, model):
    """Run inference and return probabilities."""
    return model.predict(input_data)


def output_fn(predictions, accept: str = "application/json"):
    """Serialize predictions with confidence labels."""
    results = []
    for prob in predictions:
        potable = int(float(prob) >= 0.5)
        results.append({
            "potability_predicted":   potable,
            "potability_probability": round(float(prob), 4),
            "label":                  "POTABLE" if potable else "NOT POTABLE",
            "confidence":             round(float(max(prob, 1.0 - prob)), 4),
        })

    if accept == "text/csv":
        lines = [
            f"{r['potability_predicted']},{r['potability_probability']}"
            for r in results
        ]
        return "\n".join(lines), "text/csv"

    return json.dumps(results), "application/json"
