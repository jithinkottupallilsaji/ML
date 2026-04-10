"""
Project configuration for AQI Prediction.
Cloud Machine Learning CA — National College of Ireland
"""
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_PATH   = os.path.join(BASE_DIR, "air_quality.csv")
PROCESSED_DIR   = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
FIGURES_DIR     = os.path.join(BASE_DIR, "outputs", "figures")
RESULTS_DIR     = os.path.join(BASE_DIR, "outputs", "results")

PROCESSED_PATH  = os.path.join(PROCESSED_DIR, "air_quality_processed.csv")
SAMPLE_PATH     = os.path.join(PROCESSED_DIR, "air_quality_sample.csv")

# ── Cloud (AWS S3) ─────────────────────────────────────────────────────────────
S3_BUCKET       = os.getenv("S3_BUCKET", "aqi-ml-project-bucket")
S3_RAW_KEY      = "raw/air_quality.csv"
S3_PROCESSED_KEY= "processed/air_quality_processed.csv"
AWS_REGION      = os.getenv("AWS_DEFAULT_REGION", "eu-west-1")  # Ireland

# ── Data ───────────────────────────────────────────────────────────────────────
SAMPLE_SIZE     = 500_000      # rows used for model training
CHUNKSIZE       = 100_000      # rows per chunk when reading large CSV
RANDOM_STATE    = 42

# Learning-curve sample sizes (for scalability experiments)
# Includes small sizes for quick tests; large sizes used when dataset is big enough
LC_SIZES        = [2_000, 5_000, 10_000, 50_000, 100_000, 250_000, 500_000]

# ── Features / Target ──────────────────────────────────────────────────────────
TARGET          = "AQI"

# Raw pollutant features (PM2.5 excluded — used to derive AQI target)
POLLUTANT_FEATURES = [
    "NO_ugm3", "NO2_ugm3", "O3_ugm3",
    "CO_mgm3", "CO2_mgm3",
]

PARTICLE_FEATURES = [
    "PMch1_perL", "PMch2_perL", "PMch3_perL",
    "PMch4_perL", "PMch5_perL", "PMch6_perL",
]

SPATIAL_FEATURES  = ["latitude", "longitude"]
TEMPORAL_FEATURES = ["hour", "day_of_week", "month"]

FEATURES = POLLUTANT_FEATURES + PARTICLE_FEATURES + SPATIAL_FEATURES + TEMPORAL_FEATURES

# ── Models ─────────────────────────────────────────────────────────────────────
MODEL_PARAMS = {
    "LinearRegression": {},
    "RandomForest": {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_leaf": 5,
        "n_jobs": -1,
        "random_state": RANDOM_STATE,
    },
    "XGBoost": {
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "tree_method": "hist",
    },
    "NeuralNetwork": {
        "hidden_layer_sizes": (256, 128, 64),
        "activation": "relu",
        "max_iter": 300,
        "early_stopping": True,
        "random_state": RANDOM_STATE,
    },
}

# ── API ────────────────────────────────────────────────────────────────────────
API_HOST        = "0.0.0.0"
API_PORT        = 5000
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
