"""
Exploratory Data Analysis (EDA) and statistical analysis.

Produces publication-quality figures saved to outputs/figures/.

Cloud ML CA — National College of Ireland
"""
import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless rendering
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

logger = logging.getLogger(__name__)

PALETTE = "viridis"
DPI     = 150


# ── Utilities ──────────────────────────────────────────────────────────────────

def _savefig(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


# ── Statistical summary ────────────────────────────────────────────────────────

def statistical_summary(df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """
    Compute descriptive statistics (mean, std, quartiles, skewness, kurtosis)
    and save to CSV.
    """
    numeric = df.select_dtypes(include=[np.number])
    desc = numeric.describe().T
    desc["skewness"] = numeric.skew()
    desc["kurtosis"] = numeric.kurtosis()
    desc["missing_%"] = (numeric.isna().mean() * 100).round(2)

    out_path = os.path.join(out_dir, "statistical_summary.csv")
    os.makedirs(out_dir, exist_ok=True)
    desc.to_csv(out_path)
    logger.info("Statistical summary saved to %s", out_path)
    return desc


def null_analysis(df: pd.DataFrame, fig_dir: str) -> pd.Series:
    """Bar chart of missing-value percentages per column."""
    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    missing = missing[missing > 0]

    fig, ax = plt.subplots(figsize=(10, 5))
    if len(missing) == 0:
        ax.text(0.5, 0.5, "No missing values after preprocessing",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
    else:
        missing.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
        ax.set_ylabel("Missing %")
        ax.set_xlabel("Feature")
        ax.axhline(5, color="red", linestyle="--", linewidth=0.8, label="5% threshold")
        ax.legend()
        plt.xticks(rotation=45, ha="right")
    ax.set_title("Missing Values per Feature (%)", fontsize=14, fontweight="bold")
    _savefig(fig, os.path.join(fig_dir, "missing_values.png"))
    return missing


# ── Distributions ─────────────────────────────────────────────────────────────

def plot_aqi_distribution(df: pd.DataFrame, fig_dir: str) -> None:
    """Histogram + KDE of AQI with EPA category bands."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram + KDE
    ax = axes[0]
    ax.hist(df["AQI"], bins=60, density=True, alpha=0.6, color="steelblue",
            edgecolor="white", label="Histogram")
    kde_x = np.linspace(df["AQI"].min(), df["AQI"].max(), 300)
    kde   = stats.gaussian_kde(df["AQI"].dropna())
    ax.plot(kde_x, kde(kde_x), color="darkblue", linewidth=2, label="KDE")

    # EPA category shading
    bands = [
        (0,  50,  "green",  "Good"),
        (50, 100, "yellow", "Moderate"),
        (100,150, "orange", "Unhealthy (Sensitive)"),
        (150,200, "red",    "Unhealthy"),
        (200,300, "purple", "Very Unhealthy"),
        (300,500, "maroon", "Hazardous"),
    ]
    for lo, hi, clr, lbl in bands:
        ax.axvspan(lo, hi, alpha=0.08, color=clr)
    ax.set_title("AQI Distribution with EPA Categories", fontweight="bold")
    ax.set_xlabel("AQI"); ax.set_ylabel("Density")
    ax.legend(fontsize=8)

    # Category counts (pie)
    ax = axes[1]
    cat_order = [
        "Good", "Moderate", "Unhealthy for Sensitive Groups",
        "Unhealthy", "Very Unhealthy", "Hazardous"
    ]
    counts = df["AQI_Category"].value_counts().reindex(cat_order, fill_value=0)
    colors = ["green", "yellow", "orange", "red", "purple", "maroon"]
    wedges, texts, autotexts = ax.pie(
        counts, labels=counts.index, autopct="%1.1f%%",
        colors=colors, startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 0.8}
    )
    for t in autotexts:
        t.set_fontsize(8)
    ax.set_title("AQI Category Distribution", fontweight="bold")

    fig.suptitle("Air Quality Index — Distribution Analysis", fontsize=15,
                 fontweight="bold", y=1.01)
    _savefig(fig, os.path.join(fig_dir, "aqi_distribution.png"))


def plot_pollutant_distributions(df: pd.DataFrame, fig_dir: str) -> None:
    """Grid of histograms for key pollutants."""
    cols = ["NO_ugm3", "NO2_ugm3", "O3_ugm3", "CO_mgm3",
            "CO2_mgm3", "PM25_ugm3"]
    cols = [c for c in cols if c in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        data = df[col].dropna()
        axes[i].hist(data, bins=50, color="steelblue", edgecolor="white",
                     alpha=0.8, density=True)
        axes[i].set_title(col, fontweight="bold")
        axes[i].set_xlabel("Value"); axes[i].set_ylabel("Density")
        # Add normal-fit overlay
        mu, sigma = data.mean(), data.std()
        if sigma > 0:
            x = np.linspace(data.min(), data.max(), 200)
            axes[i].plot(x, stats.norm.pdf(x, mu, sigma),
                         "r-", linewidth=1.5, label="Normal fit")
            axes[i].legend(fontsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Pollutant Distributions", fontsize=15, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, os.path.join(fig_dir, "pollutant_distributions.png"))


# ── Correlation ────────────────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame, fig_dir: str,
                             features: list) -> None:
    """Pearson correlation heatmap for features + AQI target."""
    cols = [f for f in features + ["AQI"] if f in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, ax=ax, cmap="coolwarm", center=0,
        annot=True, fmt=".2f", annot_kws={"size": 7},
        linewidths=0.4, square=True,
        cbar_kws={"shrink": 0.6}
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    _savefig(fig, os.path.join(fig_dir, "correlation_heatmap.png"))


# ── Temporal patterns ──────────────────────────────────────────────────────────

def plot_temporal_patterns(df: pd.DataFrame, fig_dir: str) -> None:
    """AQI by hour-of-day and day-of-week."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Hourly
    ax = axes[0]
    hourly = df.groupby("hour")["AQI"].agg(["mean", "std"]).reset_index()
    ax.plot(hourly["hour"], hourly["mean"], "o-", color="steelblue",
            linewidth=2, markersize=5)
    ax.fill_between(
        hourly["hour"],
        hourly["mean"] - hourly["std"],
        hourly["mean"] + hourly["std"],
        alpha=0.2, color="steelblue"
    )
    ax.set_title("Mean AQI by Hour of Day", fontweight="bold")
    ax.set_xlabel("Hour"); ax.set_ylabel("AQI")
    ax.set_xticks(range(0, 24))

    # Day of week
    ax = axes[1]
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    daily = df.groupby("day_of_week")["AQI"].agg(["mean", "std"]).reset_index()
    ax.bar(daily["day_of_week"], daily["mean"],
           yerr=daily["std"], capsize=4,
           color="coral", edgecolor="white", alpha=0.8)
    ax.set_xticks(range(7))
    ax.set_xticklabels(dow_labels)
    ax.set_title("Mean AQI by Day of Week", fontweight="bold")
    ax.set_xlabel("Day"); ax.set_ylabel("AQI")

    fig.suptitle("Temporal AQI Patterns", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, os.path.join(fig_dir, "temporal_patterns.png"))


# ── Spatial ────────────────────────────────────────────────────────────────────

def plot_spatial_aqi(df: pd.DataFrame, fig_dir: str,
                     sample_n: int = 50_000) -> None:
    """Scatter map of sensor locations coloured by AQI."""
    sample = df.sample(min(sample_n, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(
        sample["longitude"], sample["latitude"],
        c=sample["AQI"], cmap=PALETTE,
        s=1, alpha=0.5, vmin=0, vmax=200
    )
    plt.colorbar(sc, ax=ax, label="AQI")
    ax.set_title("Spatial Distribution of AQI (Dublin)", fontweight="bold")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    _savefig(fig, os.path.join(fig_dir, "spatial_aqi.png"))


# ── Scatter: features vs AQI ───────────────────────────────────────────────────

def plot_feature_vs_aqi(df: pd.DataFrame, fig_dir: str) -> None:
    """Scatter plots of key features against AQI."""
    features = ["NO2_ugm3", "O3_ugm3", "CO_mgm3", "PM25_ugm3",
                "PMch1_perL", "CO2_mgm3"]
    features = [f for f in features if f in df.columns]

    sample = df.sample(min(30_000, len(df)), random_state=42)
    n = len(features)
    cols_grid = 3
    rows_grid = (n + cols_grid - 1) // cols_grid

    fig, axes = plt.subplots(rows_grid, cols_grid,
                             figsize=(5 * cols_grid, 4 * rows_grid))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        x = sample[feat].clip(upper=sample[feat].quantile(0.99))
        axes[i].scatter(x, sample["AQI"], s=1, alpha=0.3, color="steelblue")
        # Trend line
        valid = ~(x.isna() | sample["AQI"].isna())
        if valid.sum() > 10:
            m, b, r, _, _ = stats.linregress(x[valid], sample["AQI"][valid])
            xs = np.linspace(x[valid].min(), x[valid].max(), 100)
            axes[i].plot(xs, m * xs + b, "r-", linewidth=1.5,
                        label=f"r={r:.2f}")
            axes[i].legend(fontsize=8)
        axes[i].set_xlabel(feat); axes[i].set_ylabel("AQI")
        axes[i].set_title(f"{feat} vs AQI", fontweight="bold")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature vs AQI Scatter Plots", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, os.path.join(fig_dir, "feature_vs_aqi.png"))


# ── Normality tests ────────────────────────────────────────────────────────────

def normality_tests(df: pd.DataFrame, out_dir: str,
                    cols: list | None = None) -> pd.DataFrame:
    """
    Shapiro-Wilk test (on a 5 k subsample) and D'Agostino K² test.
    Returns a DataFrame of p-values.
    """
    if cols is None:
        cols = ["AQI", "NO2_ugm3", "O3_ugm3", "CO_mgm3", "PM25_ugm3"]
    cols = [c for c in cols if c in df.columns]

    sub = df[cols].dropna().sample(min(5000, len(df)), random_state=42)
    rows = []
    for col in cols:
        data = sub[col].values
        sw_stat, sw_p = stats.shapiro(data)
        k2_stat, k2_p = stats.normaltest(data)
        rows.append({
            "Feature": col,
            "Shapiro-Wilk stat": round(sw_stat, 4),
            "Shapiro-Wilk p": round(sw_p, 4),
            "D'Agostino K² stat": round(k2_stat, 4),
            "D'Agostino K² p": round(k2_p, 4),
            "Normal (α=0.05)": sw_p > 0.05 and k2_p > 0.05,
        })
    result = pd.DataFrame(rows).set_index("Feature")
    out_path = os.path.join(out_dir, "normality_tests.csv")
    os.makedirs(out_dir, exist_ok=True)
    result.to_csv(out_path)
    logger.info("Normality tests saved to %s", out_path)
    return result


# ── Master EDA runner ──────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame, features: list,
            fig_dir: str, results_dir: str) -> dict:
    """
    Run all EDA steps and return a dict of result DataFrames.
    """
    logger.info("Running EDA …")
    results = {}

    results["stats"]     = statistical_summary(df, results_dir)
    results["missing"]   = null_analysis(df, fig_dir)
    results["normality"] = normality_tests(df, results_dir)

    plot_aqi_distribution(df, fig_dir)
    plot_pollutant_distributions(df, fig_dir)
    plot_correlation_heatmap(df, fig_dir, features)
    plot_temporal_patterns(df, fig_dir)
    plot_spatial_aqi(df, fig_dir)
    plot_feature_vs_aqi(df, fig_dir)

    logger.info("EDA complete.")
    return results
