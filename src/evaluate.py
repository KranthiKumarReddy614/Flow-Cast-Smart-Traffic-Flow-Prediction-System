## """M4/M5/M6 Evaluation & Reporting: generates data-quality report, figures, and benchmark."""
## Import the Required Libraries for the project
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from src.clean import clean_and_merge
from src.dl_model import train_and_evaluate_dl
from src.features import build_features
from src.ingest import validate_and_ingest
from src.ml_models import train_and_evaluate_ml
from src.utils import ensure_dirs, get_logger, load_config, set_global_seed
logger = get_logger("flowcast.evaluate")

## Define the write data quality report function for generating the data quality report
def write_data_quality_report(stats: Dict[str, int], out_path: Path) -> None:
    """Write Markdown data-quality report summarizing raw defects and repairs."""
    lines = [
        "# FlowCast Northline Corridor — Data Quality Report",
        "",
        "## Summary of Cleaning Actions",
        f"- **Raw traffic rows ingested:** {stats.get('raw_traffic_rows', 0):,}",
        f"- **Duplicate `(road_id, timestamp)` rows removed:** {stats.get('dropped_duplicates', 0):,}",
        f"- **Negative `traffic_volume` outliers repaired:** {stats.get('repaired_neg_volume', 0):,}",
        f"- **Impossible `avg_speed` (>200 km/h) repaired:** {stats.get('repaired_high_speed', 0):,}",
        f"- **Impossible `occupancy` (>100%) repaired:** {stats.get('repaired_high_occupancy', 0):,}",
        f"- **Blank `congestion_level` rows derived via V/C ratio:** {stats.get('derived_congestion_rows', 0):,}",
        f"- **Final merged rows:** {stats.get('merged_rows', 0):,}",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")

## Define the plot benchmark and loss function for the plotting benchmark and loss for the project
def plot_benchmark_and_loss(scoreboard: pd.DataFrame, dl_res: Dict, fig_dir: Path) -> None:
    """Save classical-vs-deep volume RMSE chart and LSTM training curve."""
    vol_df = scoreboard[scoreboard["task"] == "volume_regression"].copy()
    vol_df = pd.concat(
        [vol_df, pd.DataFrame([{"task": "volume_regression", "model": "Scratch_LSTM", "rmse": dl_res["rmse"]}])],
        ignore_index=True,
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].barh(vol_df["model"][::-1], vol_df["rmse"][::-1], color="#1D4ED8")
    axes[0].set_title("Volume Forecast Test RMSE (Lower is Better)")
    axes[0].set_xlabel("RMSE (vehicles / 30 min)")
    hist_df = pd.DataFrame(dl_res["history"])
    if not hist_df.empty:
        axes[1].plot(hist_df["epoch"], hist_df["train_mse"], label="Train MSE")
        axes[1].plot(hist_df["epoch"], hist_df["val_mse"], label="Val MSE")
        axes[1].set_title("Scratch LSTM Loss Curve")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("MSE")
        axes[1].legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "model_benchmark.png", dpi=150)
    plt.close(fig)

## Define the run full pipeline function for running the full pipeline.
def run_full_pipeline(config_path: str = "config.yaml") -> None:
    """Execute M1 -> M6 end-to-end and write reports and artifacts."""
    cfg = load_config(config_path)
    ensure_dirs(cfg)
    set_global_seed(cfg["project"]["seed"])

    trf, wea, cal, _ = validate_and_ingest(cfg)
    merged, stats = clean_and_merge(trf, wea, cal, cfg)
    feat_df = build_features(merged, cfg)

    reports_dir = Path(cfg["paths"]["reports_dir"])
    fig_dir = Path(cfg["paths"]["figures_dir"])
    write_data_quality_report(stats, reports_dir / "data_quality.md")

    ml_res = train_and_evaluate_ml(feat_df, cfg)
    dl_res = train_and_evaluate_dl(feat_df, cfg)
    plot_benchmark_and_loss(ml_res["scoreboard"], dl_res, fig_dir)

    benchmark_summary = {
        "classical_best_volume_rmse": ml_res["cards"]["best_volume_test_rmse"],
        "dl_scratch_lstm_rmse": dl_res["rmse"],
        "dl_beats_classical": bool(dl_res["rmse"] < ml_res["cards"]["best_volume_test_rmse"]),
    }
    (reports_dir / "benchmark_summary.json").write_text(json.dumps(benchmark_summary, indent=2), encoding="utf-8")
    logger.info("Full pipeline completed: %s", benchmark_summary)

## Define the main function for running the program
if __name__ == "__main__":
    run_full_pipeline()