## """M7: FlowCast Streamlit Analytics & Prediction Dashboard."""
## Import the required libraries for the program
from __future__ import annotations
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import joblib
import pandas as pd
import numpy as np
import json
import plotly.express as px
import streamlit as st
from src.ml_models import FEATURE_COLS
from src.utils import load_config

## Set the page config for the dashboard title
st.set_page_config(page_title="FlowCast — Northline Corridor", layout="wide")

## Define the load processed data function for loading the processed data in the dashbaord
@st.cache_data
def load_processed_data(path_str: str) -> pd.DataFrame:
    df = pd.read_parquet(path_str)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

## Define the main function for the dashboard
def main() -> None:
    cfg = load_config("config.yaml")
    proc_path = Path(cfg["paths"]["processed_dir"]) / cfg["files"]["processed_dataset"]
    st.title("FlowCast — Smart Traffic Flow Prediction System")
    st.caption("Northline Corridor (25 Segments · 30-Min Telemetry & Forecasts)")

    if not proc_path.exists():
        st.warning("Processed dataset not found yet. Run `python -m src.evaluate` first.")
        return

    df = load_processed_data(str(proc_path))
    roads = sorted(df["road_id"].unique().tolist())

    view = st.sidebar.radio(
        "Navigation View",
        [
            "Live Prediction",
            "Historical Trends",
            "Congestion Heatmap",
            "Road Comparison",
            "Model Performance",
            "Feature Importance",
            "Forecast Visualisation",
            "Prediction Confidence",
            "Weather vs Traffic",
        ],
    )
    selected_road = st.sidebar.selectbox("Segment (road_id)", roads, index=0)
    road_df = df[df["road_id"] == selected_road].sort_values("timestamp")
    vol_model_path = Path(cfg["paths"]["models_dir"]) / "best_volume_classical.joblib"
    vol_model = joblib.load(vol_model_path) if vol_model_path.exists() else None
    if view == "Live Prediction":
        latest = road_df.tail(1).copy()
        pred_vol = float(vol_model.predict(latest[FEATURE_COLS].fillna(0.0))[0]) if vol_model else float(latest["target_volume"].iloc[0])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Next-Window Volume", f"{pred_vol:,.0f} veh")
        c2.metric("Congestion Level", str(latest["congestion_level"].iloc[0]))
        c3.metric("Travel Time", f"{latest['travel_time'].iloc[0]:.2f} min")
        c4.metric("Accident Risk Flag", int(latest["target_accident_risk"].iloc[0]))
        st.dataframe(latest[["timestamp", "road_id", "road_name", "avg_speed", "occupancy", "weather_condition"]], use_container_width=True)
    elif view == "Historical Trends":
        fig = px.line(road_df.tail(500), x="timestamp", y="traffic_volume", title=f"Volume Trend — {selected_road}")
        st.plotly_chart(fig, use_container_width=True)
    elif view == "Congestion Heatmap":
        sample = df.tail(5000).copy()
        sample["hour"] = sample["timestamp"].dt.hour
        piv = sample.pivot_table(index="road_id", columns="hour", values="congestion_code", aggfunc="mean", fill_value=0)
        fig = px.imshow(piv, aspect="auto", title="Mean Congestion Severity by Segment & Hour (0–3)")
        st.plotly_chart(fig, use_container_width=True)
    elif view == "Road Comparison":
        agg = df.groupby("road_id", as_index=False)[["traffic_volume", "avg_speed", "travel_time"]].mean()
        fig = px.bar(agg, x="road_id", y="traffic_volume", title="Mean Volume Across Corridor Segments")
        st.plotly_chart(fig, use_container_width=True)
    elif view == "Model Performance":
        sb_path = Path(cfg["paths"]["reports_dir"]) / "classical_scoreboard.csv"
        if sb_path.exists():
            st.dataframe(pd.read_csv(sb_path), use_container_width=True)
        bench_path = Path(cfg["paths"]["reports_dir"]) / "benchmark_summary.json"
        if bench_path.exists():
            st.json(json.loads(bench_path.read_text(encoding="utf-8")))
    elif view == "Feature Importance":
        if vol_model is not None and hasattr(vol_model, "feature_importances_"):
            imp = pd.DataFrame({"feature": FEATURE_COLS, "importance": vol_model.feature_importances_}).sort_values("importance", ascending=False).head(15)
            st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", title="Top 15 Volume Drivers"), use_container_width=True)
        else:
            st.info("Train tree ensemble first to inspect feature importances.")
    elif view == "Forecast Visualisation":
        sub = road_df.tail(200).copy()
        if vol_model is not None:
            sub["predicted_volume"] = vol_model.predict(sub[FEATURE_COLS].fillna(0.0))
        else:
            sub["predicted_volume"] = sub["traffic_volume"]
        fig = px.line(sub, x="timestamp", y=["target_volume", "predicted_volume"], title="Actual vs Predicted Volume")
        st.plotly_chart(fig, use_container_width=True)
    elif view == "Prediction Confidence":
        sub = road_df.tail(200).copy()
        base = vol_model.predict(sub[FEATURE_COLS].fillna(0.0)) if vol_model else sub["traffic_volume"].to_numpy()
        band = np.maximum(sub["vol_roll_std_4"].fillna(25.0).to_numpy() * 1.64, 15.0)
        sub["pred"] = base
        sub["upper"] = base + band
        sub["lower"] = np.maximum(0.0, base - band)
        fig = px.line(sub, x="timestamp", y=["pred", "upper", "lower"], title="90% Heuristic Forecast Uncertainty Band")
        st.plotly_chart(fig, use_container_width=True)
    elif view == "Weather vs Traffic":
        w_agg = df.groupby("weather_condition", as_index=False)[["traffic_volume", "avg_speed", "rainfall"]].mean()
        st.plotly_chart(px.bar(w_agg, x="weather_condition", y="traffic_volume", title="Mean Volume by Weather Condition"), use_container_width=True)
    # Data upload & CSV export helper
    with st.expander("Upload New Sensor Batch & Export Slice"):
        uploaded = st.file_uploader("Upload traffic CSV", type=["csv"])
        if uploaded is not None:
            up_df = pd.read_csv(uploaded)
            st.write(f"Loaded {len(up_df):,} rows.")
        st.download_button(
            "Download Selected Segment CSV",
            data=road_df.tail(500).to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_road}_slice.csv",
            mime="text/csv",
        )

## Define the main block for executing the program
if __name__ == "__main__":
    main()