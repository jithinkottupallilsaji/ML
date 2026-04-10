"""
End-to-end AQI prediction pipeline.

Usage
-----
    python main.py            # run full pipeline
    python main.py --serve    # launch Flask API after training
    python main.py --skip-train  # skip training; use saved models

Steps
-----
1. Cloud sync  — upload raw data to S3 (skipped if no AWS creds)
2. Preprocess  — clean, compute AQI, sample, save
3. EDA         — statistical analysis, figures
4. Train       — fit 4 models on training split
5. Evaluate    — quality metrics, latency, throughput, learning curves
6. (Optional)  — serve Flask API

Cloud ML CA — National College of Ireland
"""
import argparse
import logging
import os
import shutil
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from src import cloud_storage
from src import preprocessing
from src import eda as eda_module
from src import models as models_module
from src import evaluation as eval_module

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            os.path.join(os.path.dirname(__file__), "pipeline.log"),
            mode="w", encoding="utf-8"
        ),
    ],
)
logger = logging.getLogger("main")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="AQI Prediction Pipeline")
    p.add_argument("--serve",       action="store_true",
                   help="Launch Flask API after pipeline completes.")
    p.add_argument("--skip-train",  action="store_true",
                   help="Skip training; load saved models from disk.")
    p.add_argument("--sample-size", type=int, default=config.SAMPLE_SIZE,
                   help=f"Training sample size (default: {config.SAMPLE_SIZE}).")
    return p.parse_args()


# ── Pipeline steps ─────────────────────────────────────────────────────────────

def step_cloud_sync():
    logger.info("=" * 60)
    logger.info("STEP 1 — Cloud Sync (AWS S3)")
    logger.info("=" * 60)
    try:
        cloud_storage.sync_raw_data(
            raw_local=config.RAW_DATA_PATH,
            bucket=config.S3_BUCKET,
            s3_key=config.S3_RAW_KEY,
            region=config.AWS_REGION,
        )
    except Exception as exc:
        logger.warning("Cloud sync skipped (no valid AWS credentials): %s", exc)


def step_preprocess(sample_size: int) -> "pd.DataFrame":
    logger.info("=" * 60)
    logger.info("STEP 2 — Preprocessing")
    logger.info("=" * 60)

    # Use cache only when it has enough rows
    if os.path.exists(config.PROCESSED_PATH):
        existing = preprocessing.load_processed(config.PROCESSED_PATH)
        if len(existing) >= sample_size:
            logger.info("Processed file found with %d rows — using cache.", len(existing))
            df = existing
        else:
            logger.info("Cached file has %d rows < requested %d — reprocessing.",
                        len(existing), sample_size)
            df = preprocessing.load_and_preprocess(
                raw_path=config.RAW_DATA_PATH,
                sample_size=sample_size,
                chunksize=config.CHUNKSIZE,
                random_state=config.RANDOM_STATE,
            )
            preprocessing.save_processed(df, config.PROCESSED_PATH)
            cloud_storage.upload_file(
                config.PROCESSED_PATH, config.S3_BUCKET,
                config.S3_PROCESSED_KEY, config.AWS_REGION,
            )
    else:
        df = preprocessing.load_and_preprocess(
            raw_path=config.RAW_DATA_PATH,
            sample_size=sample_size,
            chunksize=config.CHUNKSIZE,
            random_state=config.RANDOM_STATE,
        )
        preprocessing.save_processed(df, config.PROCESSED_PATH)
        cloud_storage.upload_file(
            config.PROCESSED_PATH, config.S3_BUCKET,
            config.S3_PROCESSED_KEY, config.AWS_REGION,
        )

    logger.info("Dataset shape: %s", df.shape)
    logger.info("AQI stats: min=%.1f  mean=%.1f  max=%.1f",
                df["AQI"].min(), df["AQI"].mean(), df["AQI"].max())
    return df


def step_eda(df):
    logger.info("=" * 60)
    logger.info("STEP 3 — EDA & Statistical Analysis")
    logger.info("=" * 60)
    eda_module.run_eda(
        df=df,
        features=config.FEATURES,
        fig_dir=config.FIGURES_DIR,
        results_dir=config.RESULTS_DIR,
    )


def step_split(df):
    """Return (X_train, X_test, y_train, y_test, used_features)."""
    X, y, used_features = preprocessing.get_feature_matrix(df, config.FEATURES)
    logger.info("Feature matrix: %d rows × %d features", *X.shape)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE
    )
    logger.info("Train: %d rows | Test: %d rows", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test, used_features


def step_train(X_train, y_train, feature_names) -> dict:
    logger.info("=" * 60)
    logger.info("STEP 4 — Model Training")
    logger.info("=" * 60)
    return models_module.train_all(
        X_train=X_train,
        y_train=y_train,
        model_params=config.MODEL_PARAMS,
        models_dir=config.MODELS_DIR,
        feature_names=feature_names,
    )


def step_load_saved() -> dict:
    """Load all pre-trained models from disk (--skip-train mode)."""
    import joblib
    results = {}
    for name in config.MODEL_PARAMS:
        path = os.path.join(config.MODELS_DIR, f"{name}.pkl")
        if os.path.exists(path):
            results[name] = {
                "pipeline":           joblib.load(path),
                "train_time":         0.0,
                "feature_importance": None,
            }
            logger.info("Loaded saved model: %s", name)
        else:
            logger.warning("Model file not found: %s — skipped.", path)
    return results


def step_evaluate(trained, X_train, y_train, X_test, y_test,
                  feature_names) -> "pd.DataFrame":
    logger.info("=" * 60)
    logger.info("STEP 5 — Evaluation")
    logger.info("=" * 60)
    summary = eval_module.evaluate_all(
        trained_results=trained,
        X_train=X_train, y_train=y_train,
        X_test=X_test,   y_test=y_test,
        feature_names=feature_names,
        lc_sizes=config.LC_SIZES,
        fig_dir=config.FIGURES_DIR,
        results_dir=config.RESULTS_DIR,
        model_params=config.MODEL_PARAMS,
    )
    logger.info("\n%s", summary.to_string(index=False))
    return summary


def step_select_best(summary: "pd.DataFrame") -> str:
    """Pick the model with lowest RMSE and save as best_model.pkl."""
    import joblib, shutil
    best_row = summary.loc[summary["RMSE"].idxmin()]
    best_name = best_row["model"]
    src = os.path.join(config.MODELS_DIR, f"{best_name}.pkl")
    shutil.copy(src, config.BEST_MODEL_PATH)
    logger.info("Best model: %s (RMSE=%.4f) -> saved as best_model.pkl",
                best_name, float(best_row["RMSE"]))
    return best_name


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    logger.info("AQI Prediction Pipeline — NCI Cloud ML CA")
    logger.info("Sample size: %d", args.sample_size)

    # Step 1 — Cloud sync (best-effort; pipeline continues even without AWS)
    step_cloud_sync()

    # Step 2 — Preprocess
    df = step_preprocess(args.sample_size)

    # Step 3 — EDA
    step_eda(df)

    # Step 4 — Train/load
    X_train, X_test, y_train, y_test, features = step_split(df)

    if args.skip_train:
        trained = step_load_saved()
    else:
        trained = step_train(X_train, y_train, features)

    # Step 5 — Evaluate
    summary = step_evaluate(trained, X_train, y_train,
                            X_test, y_test, features)

    # Select best
    best_name = step_select_best(summary)

    logger.info("=" * 60)
    logger.info("Pipeline complete.")
    logger.info("Best model : %s", best_name)
    logger.info("Figures    : %s", config.FIGURES_DIR)
    logger.info("Results    : %s", config.RESULTS_DIR)
    logger.info("Models     : %s", config.MODELS_DIR)
    logger.info("=" * 60)

    # Optional — serve API
    if args.serve:
        logger.info("Starting Flask API …")
        from src.api import run_api
        run_api()


if __name__ == "__main__":
    main()
