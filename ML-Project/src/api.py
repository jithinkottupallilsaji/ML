"""
Flask REST API — AQI Prediction Prototype.

Endpoints
---------
GET  /health          → service status
POST /predict         → predict AQI from sensor readings
POST /predict/batch   → batch prediction
GET  /model/info      → loaded model metadata

Cloud ML CA — National College of Ireland

Run
---
    python src/api.py
or
    python main.py --serve
"""
import os
import sys
import time
import logging
import json
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")

app = Flask(__name__)

# ── Model singleton ────────────────────────────────────────────────────────────

_pipeline  = None
_model_name = None
_features  = config.FEATURES


def _load_best_model() -> None:
    global _pipeline, _model_name
    path = config.BEST_MODEL_PATH
    if not os.path.exists(path):
        # Fallback: try XGBoost, then any .pkl in models dir
        for name in ["XGBoost", "RandomForest", "NeuralNetwork", "LinearRegression"]:
            candidate = os.path.join(config.MODELS_DIR, f"{name}.pkl")
            if os.path.exists(candidate):
                path = candidate
                break
        else:
            raise FileNotFoundError(
                "No trained model found. Run `python main.py` first."
            )
    _pipeline   = joblib.load(path)
    _model_name = os.path.splitext(os.path.basename(path))[0]
    logger.info("Loaded model: %s from %s", _model_name, path)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _parse_features(data: dict) -> np.ndarray:
    """
    Extract feature vector from request dict.
    Missing features default to 0.0 (median-imputed at training time).
    """
    row = [float(data.get(f, 0.0)) for f in _features]
    return np.array(row).reshape(1, -1)


def _aqi_category(aqi: float) -> str:
    if aqi <= 50:   return "Good"
    if aqi <= 100:  return "Moderate"
    if aqi <= 150:  return "Unhealthy for Sensitive Groups"
    if aqi <= 200:  return "Unhealthy"
    if aqi <= 300:  return "Very Unhealthy"
    return "Hazardous"


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": _model_name,
        "features": _features,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single prediction.

    Request body (JSON):
    {
        "NO_ugm3": 5.2,
        "NO2_ugm3": 12.1,
        "O3_ugm3": 75.0,
        "CO_mgm3": 0.35,
        "CO2_mgm3": 800.0,
        "PMch1_perL": 14000,
        "PMch2_perL": 2800,
        "PMch3_perL": 1300,
        "PMch4_perL": 600,
        "PMch5_perL": 400,
        "PMch6_perL": 300,
        "latitude": 53.36,
        "longitude": -6.27,
        "hour": 9,
        "day_of_week": 1,
        "month": 4
    }
    """
    if _pipeline is None:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "Empty request body"}), 400

    t0 = time.perf_counter()
    X  = _parse_features(data)
    aqi = float(_pipeline.predict(X)[0])
    aqi = max(0.0, min(500.0, aqi))          # clip to valid AQI range
    latency_ms = (time.perf_counter() - t0) * 1000

    return jsonify({
        "AQI":             round(aqi, 2),
        "AQI_Category":    _aqi_category(aqi),
        "model":           _model_name,
        "latency_ms":      round(latency_ms, 3),
    })


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction.

    Request body (JSON):
    {
        "records": [ {...}, {...}, ... ]
    }
    """
    if _pipeline is None:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json(force=True)
    records = data.get("records", [])
    if not records:
        return jsonify({"error": "No records provided"}), 400

    t0 = time.perf_counter()
    X  = np.vstack([_parse_features(r) for r in records])
    aqis = _pipeline.predict(X)
    aqis = np.clip(aqis, 0, 500)
    latency_ms = (time.perf_counter() - t0) * 1000

    predictions = [
        {"AQI": round(float(a), 2), "AQI_Category": _aqi_category(float(a))}
        for a in aqis
    ]

    return jsonify({
        "predictions":              predictions,
        "count":                    len(predictions),
        "model":                    _model_name,
        "total_latency_ms":         round(latency_ms, 3),
        "avg_latency_ms_per_sample":round(latency_ms / len(predictions), 3),
    })


@app.route("/model/info", methods=["GET"])
def model_info():
    """Return model metadata and feature list."""
    return jsonify({
        "model_name": _model_name,
        "features":   _features,
        "target":     "AQI",
        "aqi_scale":  "0–500 (EPA standard)",
        "categories": {
            "0–50":    "Good",
            "51–100":  "Moderate",
            "101–150": "Unhealthy for Sensitive Groups",
            "151–200": "Unhealthy",
            "201–300": "Very Unhealthy",
            "301–500": "Hazardous",
        },
    })


# ── Entry point ────────────────────────────────────────────────────────────────

def run_api(host: str = None, port: int = None, debug: bool = False) -> None:
    _load_best_model()
    app.run(
        host  = host  or config.API_HOST,
        port  = port  or config.API_PORT,
        debug = debug,
    )


if __name__ == "__main__":
    run_api(debug=True)
