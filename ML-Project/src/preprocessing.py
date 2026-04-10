"""
Data preprocessing and AQI computation.

Steps
-----
1. Load raw CSV in chunks (memory-efficient for 5M rows).
2. Parse timestamps → extract temporal features.
3. Clip physically impossible sensor values.
4. Compute AQI for each row using EPA sub-index breakpoints
   (PM2.5, NO2, O3, CO); final AQI = max sub-index.
5. Drop rows where AQI cannot be computed.
6. Impute remaining nulls with column medians.
7. Save processed dataset.

Cloud ML CA — National College of Ireland
"""
import os
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── EPA AQI breakpoints ────────────────────────────────────────────────────────
# Each entry: (C_low, C_high, I_low, I_high)

_PM25_BP = [
    (0.0,   12.0,   0,  50),
    (12.1,  35.4,  51, 100),
    (35.5,  55.4, 101, 150),
    (55.5, 150.4, 151, 200),
    (150.5,250.4, 201, 300),
    (250.5,350.4, 301, 400),
    (350.5,500.4, 401, 500),
]

# NO2 µg/m³ (1 ppb NO2 ≈ 1.88 µg/m³)
_NO2_BP = [
    (0,    99.6,   0, 100),
    (99.7, 188.0, 101, 150),
    (188.1,678.8, 151, 200),
    (678.9,1221.2,201, 300),
    (1221.3,2342.8,301,400),
    (2342.9,3100.0,401,500),
]

# O3 µg/m³ — 8-hour average converted from ppm (1 ppm ≈ 1960 µg/m³)
_O3_BP = [
    (0,    107.8,  0,  50),
    (107.9,137.2, 51, 100),
    (137.3,166.6,101, 150),
    (166.7,205.8,151, 200),
    (205.9,392.0,201, 300),
]

# CO mg/m³ (1 ppm CO ≈ 1.145 mg/m³)
_CO_BP = [
    (0,    5.7,    0,  50),
    (5.8,  11.5,  51, 100),
    (11.6, 14.4, 101, 150),
    (14.5, 17.2, 151, 200),
    (17.3, 34.5, 201, 300),
    (34.6, 57.5, 301, 400),
    (57.6, 115.1,401, 500),
]


def _sub_index(value: float, breakpoints: list) -> float | None:
    """Linear interpolation between EPA AQI breakpoints."""
    if np.isnan(value) or value < 0:
        return None
    for (c_lo, c_hi, i_lo, i_hi) in breakpoints:
        if c_lo <= value <= c_hi:
            return ((i_hi - i_lo) / (c_hi - c_lo)) * (value - c_lo) + i_lo
    # Above highest breakpoint → cap at 500
    return 500.0


def compute_aqi_row(row: pd.Series) -> float:
    """
    Compute overall AQI for one row as the maximum available sub-index.
    Requires at least PM2.5 to be non-null.
    """
    sub_indices = []

    pm25 = row.get("PM25_ugm3")
    si = _sub_index(pm25, _PM25_BP) if pm25 is not None else None
    if si is not None:
        sub_indices.append(si)

    no2 = row.get("NO2_ugm3")
    si = _sub_index(no2, _NO2_BP) if no2 is not None else None
    if si is not None:
        sub_indices.append(si)

    o3 = row.get("O3_ugm3")
    si = _sub_index(o3, _O3_BP) if o3 is not None else None
    if si is not None:
        sub_indices.append(si)

    co = row.get("CO_mgm3")
    si = _sub_index(co, _CO_BP) if co is not None else None
    if si is not None:
        sub_indices.append(si)

    return max(sub_indices) if sub_indices else np.nan


def compute_aqi_vectorised(df: pd.DataFrame) -> pd.Series:
    """
    Fast vectorised AQI computation (avoids row-wise apply).
    Returns a Series with AQI values (NaN where PM2.5 is missing).
    """
    def _interp(values, breakpoints):
        result = np.full(len(values), np.nan)
        for (c_lo, c_hi, i_lo, i_hi) in breakpoints:
            mask = (values >= c_lo) & (values <= c_hi)
            result[mask] = (
                (i_hi - i_lo) / (c_hi - c_lo) * (values[mask] - c_lo) + i_lo
            )
        result[values > breakpoints[-1][1]] = 500.0
        return result

    vals = df.copy()

    # clip negatives → NaN before sub-index computation
    for col in ["PM25_ugm3", "NO2_ugm3", "O3_ugm3", "CO_mgm3"]:
        if col in vals.columns:
            vals[col] = vals[col].clip(lower=0)

    pm25_si = _interp(vals["PM25_ugm3"].fillna(-1).values, _PM25_BP)
    pm25_si[vals["PM25_ugm3"].isna().values] = np.nan

    no2_si = _interp(vals["NO2_ugm3"].clip(lower=0).fillna(-1).values, _NO2_BP)
    no2_si[vals["NO2_ugm3"].isna().values] = np.nan

    o3_si  = _interp(vals["O3_ugm3"].clip(lower=0).fillna(-1).values, _O3_BP)
    o3_si[vals["O3_ugm3"].isna().values] = np.nan

    co_si  = _interp(vals["CO_mgm3"].clip(lower=0).fillna(-1).values, _CO_BP)
    co_si[vals["CO_mgm3"].isna().values] = np.nan

    # Stack sub-indices; overall AQI = row-max (ignoring NaN)
    stack = np.vstack([pm25_si, no2_si, o3_si, co_si])
    aqi = np.nanmax(stack, axis=0)
    # If all sub-indices are NaN → NaN
    all_nan = np.all(np.isnan(stack), axis=0)
    aqi[all_nan] = np.nan

    return pd.Series(aqi, index=df.index, name="AQI")


def aqi_category(aqi: float) -> str:
    """Return the EPA AQI category label for a given AQI value."""
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    elif aqi <= 200:
        return "Unhealthy"
    elif aqi <= 300:
        return "Very Unhealthy"
    else:
        return "Hazardous"


# ── Core pipeline ──────────────────────────────────────────────────────────────

def load_and_preprocess(
    raw_path: str,
    sample_size: int | None = None,
    chunksize: int = 100_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Load raw CSV, clean it, compute AQI, and return a processed DataFrame.

    Parameters
    ----------
    raw_path    : Path to raw CSV file.
    sample_size : If set, return a random sample of this many rows.
    chunksize   : Rows per chunk for memory-efficient loading.
    random_state: Seed for reproducible sampling.
    """
    logger.info("Loading data from %s …", raw_path)

    chunks = []
    reader = pd.read_csv(raw_path, chunksize=chunksize, low_memory=False)
    for i, chunk in enumerate(reader):
        chunks.append(_clean_chunk(chunk))
        if (i + 1) % 10 == 0:
            logger.info("  Processed %d chunks (%d rows so far) …",
                        i + 1, sum(len(c) for c in chunks))

    df = pd.concat(chunks, ignore_index=True)
    logger.info("Total rows after loading: %d", len(df))

    # Compute AQI (vectorised)
    logger.info("Computing AQI …")
    df["AQI"] = compute_aqi_vectorised(df)
    df.dropna(subset=["AQI"], inplace=True)
    df["AQI_Category"] = df["AQI"].apply(aqi_category)
    logger.info("Rows with valid AQI: %d", len(df))

    # Impute remaining nulls with column median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=random_state)
        logger.info("Sampled %d rows.", sample_size)

    df.reset_index(drop=True, inplace=True)
    return df


def _clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Apply per-chunk cleaning steps."""
    # Parse timestamp
    chunk["gps_timestamp"] = pd.to_datetime(
        chunk["gps_timestamp"], utc=True, errors="coerce"
    )
    chunk["hour"]        = chunk["gps_timestamp"].dt.hour
    chunk["day_of_week"] = chunk["gps_timestamp"].dt.dayofweek
    chunk["month"]       = chunk["gps_timestamp"].dt.month

    # Clip physically impossible sensor readings
    # NO / NO2 can be negative (sensor noise) → clip to 0
    for col in ["NO_ugm3", "NO2_ugm3"]:
        if col in chunk.columns:
            chunk[col] = chunk[col].clip(lower=0)

    # Particle counts must be ≥ 0
    pm_cols = [c for c in chunk.columns if c.startswith("PMch")]
    chunk[pm_cols] = chunk[pm_cols].clip(lower=0)

    # CO must be ≥ 0
    if "CO_mgm3" in chunk.columns:
        chunk["CO_mgm3"] = chunk["CO_mgm3"].clip(lower=0)

    return chunk


def save_processed(df: pd.DataFrame, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved processed data to %s (%d rows).", out_path, len(df))


def load_processed(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded processed data from %s (%d rows).", path, len(df))
    return df


def get_feature_matrix(df: pd.DataFrame, features: list) -> tuple:
    """Return (X, y) arrays, dropping rows with nulls in feature columns."""
    available = [f for f in features if f in df.columns]
    subset = df[available + ["AQI"]].dropna()
    X = subset[available].values
    y = subset["AQI"].values
    return X, y, available
