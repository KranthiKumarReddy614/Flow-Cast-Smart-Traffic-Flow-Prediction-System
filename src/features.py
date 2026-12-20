## """M3: Leakage-safe feature engineering for FlowCast."""
## Import the Required Libraries for the project
from __future__ import annotations
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
from src.utils import get_logger
logger = get_logger("flowcast.features")

## Mention the Congestion order for the project
CONGESTION_ORDER = {"Free-flow": 0, "Moderate": 1, "Heavy": 2, "Severe": 3}

## Define the build features function for building the featured for the project
def build_features(df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Create temporal, lag, rolling, capacity, weather, and calendar features + next-window targets."""
    feat = df.sort_values(["road_id", "timestamp"]).copy().reset_index(drop=True)
    lags = cfg["features"]["lags"]
    windows = cfg["features"]["rolling_windows"]

    # Temporal features
    hour = feat["timestamp"].dt.hour
    dow = feat["timestamp"].dt.dayofweek
    feat["hour_of_day"] = hour
    feat["day_of_week"] = dow
    feat["is_weekend"] = (dow >= 5).astype(int)
    feat["is_peak_hour"] = (hour.between(7, 10) | hour.between(16, 19)).astype(int)
    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Capacity features
    half_cap = np.maximum(feat["road_capacity"].astype(float) / 2.0, 1.0)
    feat["vc_ratio"] = feat["traffic_volume"] / half_cap
    feat["capacity_headroom"] = half_cap - feat["traffic_volume"]
    feat["congestion_code"] = feat["congestion_level"].map(CONGESTION_ORDER).fillna(0).astype(int)

    # Weather & calendar interactions
    feat["is_rain"] = ((feat["rainfall"] > 0.0) | (feat["weather_condition"] == "Rain")).astype(int)
    feat["is_low_vis"] = (feat["visibility"] < 2000.0).astype(int)
    feat["temp_band"] = pd.cut(
        feat["temperature"], bins=[-50, 12, 22, 60], labels=[0, 1, 2]
    ).astype(int)
    feat["holiday_peak_x"] = feat["public_holiday"] * feat["is_peak_hour"]
    feat["event_peak_x"] = feat["event_flag"] * feat["is_peak_hour"]

    # Per-segment lag and rolling statistics (strictly past windows only)
    grouped = feat.groupby("road_id", sort=False)
    for lag in lags:
        feat[f"vol_lag_{lag}"] = grouped["traffic_volume"].shift(lag)
        feat[f"spd_lag_{lag}"] = grouped["avg_speed"].shift(lag)
    for win in windows:
        past_vol = grouped["traffic_volume"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).mean())
        past_vol_std = grouped["traffic_volume"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).std())
        past_spd = grouped["avg_speed"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).mean())
        feat[f"vol_roll_mean_{win}"] = past_vol
        feat[f"vol_roll_std_{win}"] = past_vol_std.fillna(0.0)
        feat[f"spd_roll_mean_{win}"] = past_spd

    # Next-window forecast targets (t + 1 per segment)
    feat["target_volume"] = grouped["traffic_volume"].shift(-1)
    feat["target_travel_time"] = grouped["travel_time"].shift(-1)
    feat["target_congestion_code"] = grouped["congestion_code"].shift(-1)
    feat["target_accident_risk"] = (grouped["accident_count"].shift(-1).fillna(0) > 0).astype(int)

    # Drop rows lacking required lags or next-step targets
    required_cols = [
        *[f"vol_lag_{lag}" for lag in lags],
        *[f"spd_lag_{lag}" for lag in lags],
        "target_volume",
        "target_travel_time",
        "target_congestion_code",
    ]
    before_rows = len(feat)
    feat = feat.dropna(subset=required_cols).reset_index(drop=True)
    feat["target_congestion_code"] = feat["target_congestion_code"].astype(int)
    out_path = Path(cfg["paths"]["processed_dir"]) / cfg["files"]["processed_dataset"]
    feat.to_parquet(out_path, index=False)
    logger.info("Feature table built: %d -> %d rows, %d cols", before_rows, len(feat), feat.shape[1])
    return feat