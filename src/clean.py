## """M2: Clean sensor telemetry, harmonise weather/calendar, derive congestion, and merge."""
## Import the Required libraries for the project.
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from src.utils import get_logger
logger = get_logger("flowcast.clean")

## Mention the required columns from the dataset for the program.
WEATHER_MAP = {
    "clear": "Clear",
    "cloudy": "Cloudy",
    "overcast": "Cloudy",
    "rain": "Rain",
    "rainy": "Rain",
    "fog": "Fog",
    "foggy": "Fog",
}

## Define the Derive congestion from vc function for deriving the congestion from volume and capacity
def derive_congestion_from_vc(volume: pd.Series, capacity: pd.Series) -> pd.Series:
    """Derive 4-class congestion from V/C = volume / (capacity / 2)."""
    half_cap = np.maximum(capacity.astype(float) / 2.0, 1.0)
    vc = volume.astype(float) / half_cap
    return pd.Series(
        np.select(
            [vc < 0.50, vc < 0.80, vc < 1.00],
            ["Free-flow", "Moderate", "Heavy"],
            default="Severe",
        ),
        index=volume.index,
    )

## Define the parse vehicle dist function for parsing the vehicle distance into numerical columns
def parse_vehicle_dist(series: pd.Series) -> pd.DataFrame:
    """Parse JSON vehicle_type_dist string into numeric share columns."""
    defaults = {"2W": 0.40, "Car": 0.45, "LCV": 0.10, "HCV": 0.05}
    parsed_rows = []
    for raw in series.fillna("{}"):
        try:
            obj = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except Exception:
            obj = {}
        parsed_rows.append({k: float(obj.get(k, defaults[k])) for k in defaults})
    out = pd.DataFrame(parsed_rows, index=series.index)
    out.columns = ["share_2w", "share_car", "share_lcv", "share_hcv"]
    return out

## Define the clean and merge function for cleaning and merging the data in the dataset
def clean_and_merge(
    trf: pd.DataFrame, wea: pd.DataFrame, cal: pd.DataFrame, cfg: Dict
) -> Tuple[pd.DataFrame, Dict]:
    """Deduplicate, repair outliers & missingness, harmonise labels, and merge sources."""
    interim_dir = Path(cfg["paths"]["interim_dir"])
    report_stats: Dict[str, int] = {"raw_traffic_rows": int(len(trf))}

    # 1. Deduplicate traffic on road_id + timestamp keeping most complete row
    trf = trf.copy()
    trf["_non_nulls"] = trf.notna().sum(axis=1)
    trf = trf.sort_values(["road_id", "timestamp", "_non_nulls"], ascending=[True, True, False])
    before_dedup = len(trf)
    trf = trf.drop_duplicates(subset=["road_id", "timestamp"], keep="first").drop(columns=["_non_nulls"])
    report_stats["dropped_duplicates"] = int(before_dedup - len(trf))

    # 2. Repair impossible outliers
    report_stats["repaired_neg_volume"] = int((trf["traffic_volume"] < 0).sum())
    trf.loc[trf["traffic_volume"] < 0, "traffic_volume"] = np.nan
    report_stats["repaired_high_speed"] = int((trf["avg_speed"] > 200.0).sum())
    trf.loc[trf["avg_speed"] > 200.0, "avg_speed"] = np.nan
    report_stats["repaired_high_occupancy"] = int((trf["occupancy"] > 100.0).sum())
    trf.loc[trf["occupancy"] > 100.0, "occupancy"] = np.nan

    # 3. Sort chronologically per segment and impute numeric sensor gaps
    trf = trf.sort_values(["road_id", "timestamp"]).reset_index(drop=True)
    for col in ("traffic_volume", "avg_speed", "occupancy"):
        trf[col] = (
            trf.groupby("road_id")[col]
            .transform(lambda s: s.interpolate(method="linear", limit=4, limit_direction="both"))
        )
        hod_med = trf.groupby(["road_id", trf["timestamp"].dt.hour])[col].transform("median")
        road_med = trf.groupby("road_id")[col].transform("median")
        trf[col] = trf[col].fillna(hod_med).fillna(road_med).fillna(trf[col].median())

    trf["traffic_volume"] = trf["traffic_volume"].clip(lower=0).round().astype(int)
    trf["avg_speed"] = trf["avg_speed"].clip(lower=3.0, upper=150.0)
    trf["occupancy"] = trf["occupancy"].clip(lower=0.0, upper=100.0)

    # 4. Derive missing congestion_level via V/C ratio
    derived_cong = derive_congestion_from_vc(trf["traffic_volume"], trf["road_capacity"])
    report_stats["derived_congestion_rows"] = int(trf["congestion_level"].isna().sum())
    trf["congestion_level"] = trf["congestion_level"].fillna(derived_cong)

    # 5. Parse vehicle_type_dist JSON
    veh_shares = parse_vehicle_dist(trf["vehicle_type_dist"])
    trf = pd.concat([trf, veh_shares], axis=1)

    # 6. Harmonise weather and align to 30-min traffic windows
    wea = wea.copy()
    norm_cond = wea["weather_condition"].astype(str).str.strip().str.lower().map(WEATHER_MAP)
    wea["weather_condition"] = norm_cond.fillna("Clear")
    wea = wea.sort_values(["station_id", "timestamp"]).drop_duplicates(subset=["station_id", "timestamp"], keep="last")
    for wcol in ("temperature", "rainfall", "visibility"):
        wea[wcol] = wea.groupby("station_id")[wcol].transform(lambda s: s.interpolate(limit=3).ffill().bfill())

    trf["weather_hour"] = trf["timestamp"].dt.floor("h")
    merged = trf.merge(
        wea[["station_id", "timestamp", "weather_condition", "temperature", "rainfall", "visibility"]],
        left_on=["weather_station_id", "weather_hour"],
        right_on=["station_id", "timestamp"],
        how="left",
        suffixes=("", "_weather"),
    )
    merged["weather_condition"] = merged["weather_condition"].fillna("Clear")
    merged["temperature"] = merged["temperature"].fillna(merged["temperature"].median())
    merged["rainfall"] = merged["rainfall"].fillna(0.0)
    merged["visibility"] = merged["visibility"].fillna(merged["visibility"].median())

    # 7. Merge calendar_events on date
    cal_clean = cal.copy()
    cal_clean["obs_date"] = cal_clean["date_parsed"]
    merged["obs_date"] = merged["timestamp"].dt.normalize()
    merged = merged.merge(
        cal_clean[["obs_date", "public_holiday", "holiday_name", "event_flag", "event_name", "roadwork_flag"]],
        on="obs_date",
        how="left",
    )
    for flag_col in ("public_holiday", "event_flag", "roadwork_flag"):
        merged[flag_col] = merged[flag_col].fillna(0).astype(int)
    merged["holiday_name"] = merged["holiday_name"].fillna("")
    merged["event_name"] = merged["event_name"].fillna("")
    drop_cols = [c for c in ("weather_station_id", "weather_hour", "station_id", "timestamp_weather", "obs_date") if c in merged.columns]
    merged = merged.drop(columns=drop_cols).sort_values(["road_id", "timestamp"]).reset_index(drop=True)
    report_stats["merged_rows"] = int(len(merged))
    merged.to_parquet(interim_dir / "cleaned_merged.parquet", index=False)
    logger.info("Merged dataset ready: shape=%s", merged.shape)
    return merged, report_stats