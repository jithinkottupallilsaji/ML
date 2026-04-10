"""
Machine learning model definitions, training, and persistence.

Models
------
1. Linear Regression    — baseline (LO: fast, interpretable)
2. Random Forest        — ensemble tree, robust to outliers
3. XGBoost              — gradient-boosted trees, state-of-the-art performance
4. MLP Neural Network   — multi-layer perceptron (deep learning baseline)

Each model is wrapped with a sklearn Pipeline that includes:
  - StandardScaler (required for Linear/MLP; harmless for trees)

Cloud ML CA — National College of Ireland
"""
import os
import time
import logging
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model  import LinearRegression
from sklearn.ensemble       import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost                import XGBRegressor

logger = logging.getLogger(__name__)


# ── Model factory ──────────────────────────────────────────────────────────────

def build_pipeline(name: str, params: dict) -> Pipeline:
    """
    Return a sklearn Pipeline for the named model.

    Parameters
    ----------
    name   : One of 'LinearRegression', 'RandomForest', 'XGBoost', 'NeuralNetwork'.
    params : Hyper-parameter dict (from config.MODEL_PARAMS).
    """
    if name == "LinearRegression":
        estimator = LinearRegression(**params)

    elif name == "RandomForest":
        estimator = RandomForestRegressor(**params)

    elif name == "XGBoost":
        estimator = XGBRegressor(
            verbosity=0,
            **params
        )

    elif name == "NeuralNetwork":
        estimator = MLPRegressor(**params)

    else:
        raise ValueError(f"Unknown model name: {name!r}")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  estimator),
    ])


# ── Train / persist ────────────────────────────────────────────────────────────

def train_model(pipeline: Pipeline, X_train: np.ndarray,
                y_train: np.ndarray) -> tuple[Pipeline, float]:
    """
    Fit the pipeline and return (fitted_pipeline, training_time_seconds).
    """
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    logger.info("Training completed in %.2f s.", elapsed)
    return pipeline, elapsed


def save_model(pipeline: Pipeline, name: str, models_dir: str) -> str:
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"{name}.pkl")
    joblib.dump(pipeline, path)
    logger.info("Model saved: %s", path)
    return path


def load_model(path: str) -> Pipeline:
    pipeline = joblib.load(path)
    logger.info("Model loaded from %s", path)
    return pipeline


# ── Feature importance ─────────────────────────────────────────────────────────

def get_feature_importance(pipeline: Pipeline, feature_names: list,
                            model_name: str) -> dict | None:
    """
    Extract feature importances where available.
    Returns a dict {feature: importance} or None.
    """
    estimator = pipeline.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        imp = estimator.feature_importances_
        return dict(zip(feature_names, imp))

    if hasattr(estimator, "coef_"):
        coef = np.abs(estimator.coef_)
        return dict(zip(feature_names, coef))

    return None


# ── Batch train all models ─────────────────────────────────────────────────────

def train_all(X_train: np.ndarray, y_train: np.ndarray,
              model_params: dict, models_dir: str,
              feature_names: list) -> dict:
    """
    Train every model defined in model_params.

    Returns
    -------
    results : dict keyed by model name with keys
              'pipeline', 'train_time', 'feature_importance'.
    """
    results = {}
    for name, params in model_params.items():
        logger.info("Training %s …", name)
        pipe = build_pipeline(name, params)
        pipe, t = train_model(pipe, X_train, y_train)
        save_model(pipe, name, models_dir)
        fi = get_feature_importance(pipe, feature_names, name)
        results[name] = {
            "pipeline":           pipe,
            "train_time":         t,
            "feature_importance": fi,
        }
        logger.info("  %s done in %.2f s.", name, t)
    return results
