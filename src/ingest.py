## """M1: Ingest raw CSV tables, validate schema/types/ranges, and quarantine bad rows."""
## Import the Required libraries for the program
from __future__ import annotations
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
import numpy as np
from src.utils import get_logger
logger = get_logger("flowcast.ingest")

## Mention the required columns from the excel tables for the program.
REQUIRED_TRAFFIC_COLS = [
    "road_id", "road_name", "latitude", "longitude", "weather_station_id",
    "date", "time", "traffic_volume", "vehicle_count", "vehicle_type_dist",
    "avg_speed", "occupancy", "congestion_level", "travel_time",
    "accident_count", "signal_timing", "road_capacity",
]
REQUIRED_WEATHER_COLS = [
    "station_id", "date", "time", "weather_condition",
    "temperature", "rainfall", "visibility",
]
REQUIRED_CALENDAR_COLS = [
    "date", "public_holiday", "holiday_name",
    "event_flag", "event_name", "roadwork_flag",
]
## define the parse date function for the parsing the date formats for the program
def parse_dt(date_series: pd.Series, time_series: pd.Series) -> pd.Series:
    """Parse mixed DD-MM-YYYY / DD/MM/YYYY / YYYY-MM-DD dates + HH:MM time."""
    dt_str = date_series.astype(str).str.strip() + " " + time_series.astype(str).str.strip()
    return pd.to_datetime(dt_str, format="mixed", dayfirst=True, errors="coerce")

## Define the validate and ingest functions for validating and ingesting the data from the datasets
def validate_and_ingest(cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw tables, enforce schema & range rules, and return clean frames + quarantine log."""
    raw_dir = Path(cfg["paths"]["raw_dir"])
    interim_dir = Path(cfg["paths"]["interim_dir"])

    trf = pd.read_csv(raw_dir / cfg["files"]["traffic"])
    wea = pd.read_csv(raw_dir / cfg["files"]["weather"])
    cal = pd.read_csv(raw_dir / cfg["files"]["calendar"])

    for col in REQUIRED_TRAFFIC_COLS:
        if col not in trf.columns:
            raise ValueError(f"Missing traffic column: {col}")
    for col in REQUIRED_WEATHER_COLS:
        if col not in wea.columns:
            raise ValueError(f"Missing weather column: {col}")
    for col in REQUIRED_CALENDAR_COLS:
        if col not in cal.columns:
            raise ValueError(f"Missing calendar column: {col}")

    trf["timestamp"] = parse_dt(trf["date"], trf["time"])
    wea["timestamp"] = parse_dt(wea["date"], wea["time"])
    cal["date_parsed"] = pd.to_datetime(cal["date"].astype(str).str.strip(), format="mixed", dayfirst=True, errors="coerce").dt.normalize()

    quarantine_frames = []

    # Quarantine unparseable timestamps or invalid road_capacity
    bad_trf_mask = trf["timestamp"].isna() | (trf["road_capacity"] <= 0) | trf["road_capacity"].isna()
    if bad_trf_mask.any():
        q = trf.loc[bad_trf_mask].copy()
        q["source_table"] = "traffic_sensor_log"
        q["quarantine_reason"] = "invalid_timestamp_or_capacity"
        quarantine_frames.append(q)
        trf = trf.loc[~bad_trf_mask].copy()

    # Flag (but do not drop) sensor-fault outliers so M2 can repair/impute per policy
    trf["flag_neg_volume"] = trf["traffic_volume"].notna() & (trf["traffic_volume"] < 0)
    trf["flag_high_speed"] = trf["avg_speed"].notna() & (trf["avg_speed"] > 200.0)
    trf["flag_high_occupancy"] = trf["occupancy"].notna() & (trf["occupancy"] > 100.0)

    bad_wea_mask = wea["timestamp"].isna() | wea["station_id"].isna()
    if bad_wea_mask.any():
        q = wea.loc[bad_wea_mask].copy()
        q["source_table"] = "weather_observations"
        q["quarantine_reason"] = "invalid_timestamp_or_station"
        quarantine_frames.append(q)
        wea = wea.loc[~bad_wea_mask].copy()

    bad_cal_mask = cal["date_parsed"].isna()
    if bad_cal_mask.any():
        q = cal.loc[bad_cal_mask].copy()
        q["source_table"] = "calendar_events"
        q["quarantine_reason"] = "invalid_date"
        quarantine_frames.append(q)
        cal = cal.loc[~bad_cal_mask].copy()

    quarantine_df = (
        pd.concat(quarantine_frames, ignore_index=True)
        if quarantine_frames
        else pd.DataFrame(columns=["source_table", "quarantine_reason"])
    )
    quarantine_df.to_csv(interim_dir / "quarantined_rows.csv", index=False)
    logger.info(
        "Ingested traffic=%d, weather=%d, calendar=%d; quarantined=%d",
        len(trf), len(wea), len(cal), len(quarantine_df),
    )
    return trf, wea, cal, quarantine_df

## Define the main function for the Program execution
## if __name__ == "__main__":
##    validate_and_ingest()