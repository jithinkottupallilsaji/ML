"""
Model evaluation: quality metrics, latency, throughput, learning curves,
and comprehensive error analysis.

Metrics
-------
Quality   : MAE, RMSE, R², MAPE
Latency   : median inference time per sample (µs)
Throughput: samples/second

Cloud ML CA — National College of Ireland
"""
import os
import time
import logging
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

DPI = 150


def _savefig(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


# ── Quality metrics ────────────────────────────────────────────────────────────

def quality_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return MAE, RMSE, R², MAPE."""
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2   = float(r2_score(y_true, y_pred))
    # MAPE — avoid division by zero
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "R2": round(r2, 4), "MAPE_%": round(mape, 4)}


# ── Latency & throughput ───────────────────────────────────────────────────────

def benchmark_latency(pipeline, X_test: np.ndarray,
                      n_repeats: int = 5,
                      batch_size: int = 1) -> dict:
    """
    Measure single-sample and batch inference latency.

    Returns
    -------
    dict with keys: latency_us_median, latency_us_p95,
                    throughput_samples_per_sec
    """
    # Single-sample latency
    single_times = []
    sample = X_test[:1]
    for _ in range(max(n_repeats * 100, 500)):
        t0 = time.perf_counter()
        pipeline.predict(sample)
        single_times.append((time.perf_counter() - t0) * 1e6)   # µs

    # Batch throughput
    batch = X_test[:min(batch_size, len(X_test))]
    batch_times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        pipeline.predict(batch)
        batch_times.append(time.perf_counter() - t0)

    throughput = len(batch) / np.mean(batch_times)

    return {
        "latency_us_median":       round(np.median(single_times), 2),
        "latency_us_p95":          round(np.percentile(single_times, 95), 2),
        "throughput_samples_per_sec": round(throughput),
    }


def benchmark_throughput(pipeline, X_test: np.ndarray,
                         batch_sizes: list | None = None,
                         n_repeats: int = 3) -> pd.DataFrame:
    """
    Benchmark throughput across different batch sizes.
    Returns a DataFrame with batch_size, time_s, throughput columns.
    """
    if batch_sizes is None:
        batch_sizes = [1, 10, 100, 1000, 5000, 10000]

    rows = []
    for bs in batch_sizes:
        batch = X_test[:min(bs, len(X_test))]
        times = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            pipeline.predict(batch)
            times.append(time.perf_counter() - t0)
        mean_t = np.mean(times)
        rows.append({
            "batch_size": bs,
            "time_s": round(mean_t, 4),
            "throughput": round(len(batch) / mean_t),
        })
    return pd.DataFrame(rows)


# ── Learning curves ────────────────────────────────────────────────────────────

def learning_curve_experiment(
    model_class_fn,           # callable() → unfitted Pipeline
    X: np.ndarray,
    y: np.ndarray,
    sizes: list,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Train model on progressively larger subsets; record train/test RMSE.

    Parameters
    ----------
    model_class_fn : Zero-argument callable that returns a fresh Pipeline.
    X, y           : Full dataset arrays.
    sizes          : List of training-set sizes to try.
    """
    rows = []
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    for sz in sizes:
        if sz > len(X_tr):
            logger.warning("Requested size %d > available training rows %d — skipping.",
                           sz, len(X_tr))
            continue
        idx = np.random.RandomState(random_state).choice(len(X_tr), sz, replace=False)
        pipe = model_class_fn()
        t0   = time.perf_counter()
        pipe.fit(X_tr[idx], y_tr[idx])
        train_time = time.perf_counter() - t0

        train_rmse = np.sqrt(mean_squared_error(y_tr[idx], pipe.predict(X_tr[idx])))
        test_rmse  = np.sqrt(mean_squared_error(y_te,      pipe.predict(X_te)))
        rows.append({
            "size": sz,
            "train_rmse": round(train_rmse, 4),
            "test_rmse":  round(test_rmse, 4),
            "train_time": round(train_time, 3),
        })
        logger.info("  size=%d  train_rmse=%.3f  test_rmse=%.3f  t=%.2fs",
                    sz, train_rmse, test_rmse, train_time)
    return pd.DataFrame(rows)


# ── Error analysis ─────────────────────────────────────────────────────────────

def error_analysis(y_true: np.ndarray, y_pred: np.ndarray,
                   model_name: str, fig_dir: str,
                   results_dir: str) -> pd.DataFrame:
    """
    Comprehensive error analysis:
      - Residuals distribution
      - Residuals vs predicted
      - AQI-category breakdown
      - Predicted vs actual scatter
    """
    residuals = y_true - y_pred
    pct_errors = np.abs(residuals) / np.where(y_true == 0, 1, y_true) * 100

    # ── Plots ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Residuals histogram
    ax = axes[0, 0]
    ax.hist(residuals, bins=80, color="steelblue", edgecolor="white", density=True)
    mu, sigma = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 200)
    from scipy import stats as scipy_stats
    ax.plot(x, scipy_stats.norm.pdf(x, mu, sigma), "r-", linewidth=2)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_title(f"Residuals Distribution\nμ={mu:.2f}, σ={sigma:.2f}",
                 fontweight="bold")
    ax.set_xlabel("Residual (True − Predicted)")
    ax.set_ylabel("Density")

    # 2. Residuals vs predicted
    ax = axes[0, 1]
    ax.scatter(y_pred, residuals, s=1, alpha=0.3, color="steelblue")
    ax.axhline(0, color="red", linewidth=1, linestyle="--")
    ax.set_title("Residuals vs Predicted", fontweight="bold")
    ax.set_xlabel("Predicted AQI")
    ax.set_ylabel("Residual")

    # 3. Predicted vs actual
    ax = axes[1, 0]
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.scatter(y_true, y_pred, s=1, alpha=0.3, color="coral")
    ax.plot(lims, lims, "k--", linewidth=1.5, label="Perfect fit")
    ax.set_title("Predicted vs Actual AQI", fontweight="bold")
    ax.set_xlabel("True AQI")
    ax.set_ylabel("Predicted AQI")
    ax.legend(fontsize=9)

    # 4. Error by AQI range (binned)
    ax = axes[1, 1]
    bins = [0, 50, 100, 150, 200, 300, 500]
    labels = ["Good\n(0-50)", "Moderate\n(51-100)",
              "USG\n(101-150)", "Unhealthy\n(151-200)",
              "V.Unhealthy\n(201-300)", "Hazardous\n(301+)"]
    bin_idx = np.digitize(y_true, bins) - 1
    bin_idx = np.clip(bin_idx, 0, len(labels) - 1)
    mae_per_bin = [
        mean_absolute_error(y_true[bin_idx == i], y_pred[bin_idx == i])
        if (bin_idx == i).sum() > 0 else 0
        for i in range(len(labels))
    ]
    counts = [(bin_idx == i).sum() for i in range(len(labels))]
    colors = ["green", "yellow", "orange", "red", "purple", "maroon"]
    bars = ax.bar(labels, mae_per_bin, color=colors, edgecolor="white", alpha=0.85)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3, f"n={cnt:,}",
                ha="center", va="bottom", fontsize=7)
    ax.set_title("MAE by AQI Category", fontweight="bold")
    ax.set_ylabel("MAE")
    ax.set_xlabel("AQI Range")
    plt.setp(ax.get_xticklabels(), fontsize=7)

    fig.suptitle(f"Error Analysis — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, os.path.join(fig_dir, f"error_analysis_{model_name}.png"))

    # ── Per-category table ─────────────────────────────────────────────────────
    rows = []
    for i, lbl in enumerate(labels):
        mask = bin_idx == i
        if mask.sum() == 0:
            continue
        rows.append({
            "AQI_Range": lbl.replace("\n", " "),
            "N": int(mask.sum()),
            "MAE":  round(mean_absolute_error(y_true[mask], y_pred[mask]), 3),
            "RMSE": round(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])), 3),
            "MAPE_%": round(
                np.mean(np.abs((y_true[mask] - y_pred[mask]) /
                               np.where(y_true[mask] == 0, 1, y_true[mask]))) * 100, 3),
        })
    df_err = pd.DataFrame(rows)
    out_path = os.path.join(results_dir, f"error_analysis_{model_name}.csv")
    os.makedirs(results_dir, exist_ok=True)
    df_err.to_csv(out_path, index=False)
    return df_err


# ── Comparison plots ───────────────────────────────────────────────────────────

def plot_model_comparison(summary: pd.DataFrame, fig_dir: str) -> None:
    """Bar charts comparing all models on key metrics."""
    metrics = ["MAE", "RMSE", "R2", "MAPE_%"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        ax = axes[i]
        vals = summary.set_index("model")[metric]
        bars = ax.bar(vals.index, vals.values, color="steelblue",
                      edgecolor="white", alpha=0.85)
        # Highlight best
        if metric == "R2":
            best_idx = vals.values.argmax()
        else:
            best_idx = vals.values.argmin()
        bars[best_idx].set_color("darkorange")

        ax.set_title(f"Model Comparison — {metric}", fontweight="bold")
        ax.set_ylabel(metric)
        ax.set_xlabel("Model")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.01,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8)

    fig.suptitle("Model Performance Comparison", fontsize=15, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, os.path.join(fig_dir, "model_comparison.png"))


def plot_learning_curves(lc_df: pd.DataFrame, model_name: str,
                         fig_dir: str) -> None:
    """Plot train/test RMSE vs training set size."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(lc_df["size"], lc_df["train_rmse"], "o-", label="Train RMSE",
            color="steelblue", linewidth=2)
    ax.plot(lc_df["size"], lc_df["test_rmse"],  "s-", label="Test RMSE",
            color="coral",    linewidth=2)
    ax.set_title(f"Learning Curve — {model_name}", fontweight="bold")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("RMSE")
    ax.legend()
    ax.set_xscale("log")

    ax = axes[1]
    ax.plot(lc_df["size"], lc_df["train_time"], "o-", color="green",
            linewidth=2)
    ax.set_title(f"Training Time vs Dataset Size — {model_name}",
                 fontweight="bold")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("Training Time (s)")
    ax.set_xscale("log")

    plt.tight_layout()
    _savefig(fig, os.path.join(fig_dir,
             f"learning_curve_{model_name}.png"))


def plot_throughput(tp_df: pd.DataFrame, model_name: str,
                    fig_dir: str) -> None:
    """Log-log throughput vs batch size."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tp_df["batch_size"], tp_df["throughput"], "o-",
            color="steelblue", linewidth=2, markersize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"Throughput vs Batch Size — {model_name}", fontweight="bold")
    ax.set_xlabel("Batch Size"); ax.set_ylabel("Samples / Second")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    _savefig(fig, os.path.join(fig_dir, f"throughput_{model_name}.png"))


def plot_feature_importance(fi: dict, model_name: str, fig_dir: str,
                             top_n: int = 15) -> None:
    """Horizontal bar chart of top-N feature importances."""
    sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:top_n]
    features, importances = zip(*sorted_fi)

    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = range(len(features))
    ax.barh(y_pos, importances, color="steelblue", edgecolor="white", alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, fontsize=9)
    ax.invert_yaxis()
    ax.set_title(f"Feature Importance — {model_name}", fontweight="bold")
    ax.set_xlabel("Importance")
    _savefig(fig, os.path.join(fig_dir, f"feature_importance_{model_name}.png"))


# ── Master evaluation runner ───────────────────────────────────────────────────

def evaluate_all(trained_results: dict,
                 X_train: np.ndarray, y_train: np.ndarray,
                 X_test:  np.ndarray, y_test:  np.ndarray,
                 feature_names: list,
                 lc_sizes: list,
                 fig_dir: str, results_dir: str,
                 model_params: dict) -> pd.DataFrame:
    """
    Full evaluation loop over all trained models.
    Returns summary DataFrame with per-model metrics.
    """
    from src.models import build_pipeline

    summary_rows = []

    for name, res in trained_results.items():
        logger.info("Evaluating %s …", name)
        pipe = res["pipeline"]

        # ── Quality ────────────────────────────────────────────────────────────
        y_pred = pipe.predict(X_test)
        q = quality_metrics(y_test, y_pred)

        # ── Latency / throughput ───────────────────────────────────────────────
        lat = benchmark_latency(pipe, X_test)
        tp  = benchmark_throughput(pipe, X_test)
        plot_throughput(tp, name, fig_dir)
        tp.to_csv(os.path.join(results_dir, f"throughput_{name}.csv"), index=False)

        # ── Learning curves ────────────────────────────────────────────────────
        params_copy = model_params.get(name, {})
        def make_pipe(n=name, p=params_copy):
            return build_pipeline(n, p)

        lc_df = learning_curve_experiment(
            make_pipe,
            np.vstack([X_train, X_test]),
            np.concatenate([y_train, y_test]),
            lc_sizes,
        )
        plot_learning_curves(lc_df, name, fig_dir)
        lc_df.to_csv(os.path.join(results_dir, f"learning_curve_{name}.csv"),
                     index=False)

        # ── Error analysis ─────────────────────────────────────────────────────
        ea_df = error_analysis(y_test, y_pred, name, fig_dir, results_dir)

        # ── Feature importance ─────────────────────────────────────────────────
        fi = res.get("feature_importance")
        if fi:
            plot_feature_importance(fi, name, fig_dir)

        summary_rows.append({
            "model": name,
            "train_time_s":              round(res["train_time"], 3),
            **q,
            "latency_us_median":         lat["latency_us_median"],
            "latency_us_p95":            lat["latency_us_p95"],
            "throughput_samples_per_sec":lat["throughput_samples_per_sec"],
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(results_dir, "model_summary.csv"), index=False)
    plot_model_comparison(summary, fig_dir)
    logger.info("Evaluation complete. Summary saved.")
    return summary
