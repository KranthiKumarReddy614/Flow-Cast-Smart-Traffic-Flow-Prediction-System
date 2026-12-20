## """M5: Time-aware split, from-scratch NumPy gradient descent LR, and classical ML suite."""
## Import the Required Libraries for the program
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor
from src.utils import get_logger
logger = get_logger("flowcast.ml")

## Mention the required columns for the program
FEATURE_COLS = [
    "traffic_volume", "avg_speed", "occupancy", "travel_time",
    "signal_timing", "road_capacity", "vc_ratio", "capacity_headroom",
    "share_2w", "share_car", "share_lcv", "share_hcv",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "is_weekend", "is_peak_hour", "temperature", "rainfall",
    "visibility", "is_rain", "is_low_vis", "temp_band",
    "public_holiday", "event_flag", "roadwork_flag",
    "holiday_peak_x", "event_peak_x",
    "vol_lag_1", "vol_lag_2", "vol_lag_48",
    "spd_lag_1", "spd_lag_2", "spd_lag_48",
    "vol_roll_mean_4", "vol_roll_std_4", "spd_roll_mean_4",
    "vol_roll_mean_8", "vol_roll_std_8", "spd_roll_mean_8",
]

## Define the numpy linearregressionGD class for training the model
class NumpyLinearRegressorGD:
    """Linear regression trained from first principles via batch gradient descent."""
    def __init__(self, lr: float = 0.05, epochs: int = 400, seed: int = 42) -> None:
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.loss_history: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyLinearRegressorGD":
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X.shape
        self.w = rng.normal(0.0, 0.01, size=(n_features,))
        self.b = 0.0
        y_vec = y.astype(np.float64)
        for _ in range(self.epochs):
            y_hat = X @ self.w + self.b
            err = y_hat - y_vec
            loss = float(np.mean(err ** 2))
            self.loss_history.append(loss)
            grad_w = (2.0 / n_samples) * (X.T @ err)
            grad_b = float(np.mean(2.0 * err))
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b

## Define the time split dataframe function for splitting the time
def time_split_df(df: pd.DataFrame, cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train/validation/test split by timestamp quantiles."""
    df_sorted = df.sort_values(["timestamp", "road_id"]).reset_index(drop=True)
    ts = df_sorted["timestamp"]
    q1 = ts.quantile(cfg["split"]["train_frac"])
    q2 = ts.quantile(cfg["split"]["train_frac"] + cfg["split"]["val_frac"])
    train_df = df_sorted[ts <= q1].copy()
    val_df = df_sorted[(ts > q1) & (ts <= q2)].copy()
    test_df = df_sorted[ts > q2].copy()
    return train_df, val_df, test_df

## Define the regular metrics function for regularizing the metrics
def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    safe_y = np.maximum(np.abs(y_true), 1.0)
    mape = float(mean_absolute_percentage_error(safe_y, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "mape": mape, "r2": r2}

## Define the train and evaluate model function for training and evaluating the model
def train_and_evaluate_ml(df: pd.DataFrame, cfg: Dict) -> Dict:
    """Train classical regression and classification models and persist artifacts."""
    models_dir = Path(cfg["paths"]["models_dir"])
    reports_dir = Path(cfg["paths"]["reports_dir"])
    seed = cfg["project"]["seed"]
    train_df, val_df, test_df = time_split_df(df, cfg)
    X_train = train_df[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    X_val = val_df[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    X_test = test_df[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    joblib.dump(scaler, models_dir / "feature_scaler.joblib")
    y_vol_tr = train_df["target_volume"].to_numpy(dtype=np.float64)
    y_vol_te = test_df["target_volume"].to_numpy(dtype=np.float64)
    y_tt_tr = train_df["target_travel_time"].to_numpy(dtype=np.float64)
    y_tt_te = test_df["target_travel_time"].to_numpy(dtype=np.float64)
    y_cong_tr = train_df["target_congestion_code"].to_numpy(dtype=int)
    y_cong_te = test_df["target_congestion_code"].to_numpy(dtype=int)
    y_acc_tr = train_df["target_accident_risk"].to_numpy(dtype=int)
    y_acc_te = test_df["target_accident_risk"].to_numpy(dtype=int)

    # 1. From-scratch NumPy Gradient Descent Linear Regression on volume
    gd_lr = NumpyLinearRegressorGD(
        lr=cfg["training"]["lr_scratch_lr"],
        epochs=cfg["training"]["lr_scratch_epochs"],
        seed=seed,
    ).fit(X_train_s, y_vol_tr)
    gd_preds = gd_lr.predict(X_test_s)
    scoreboard: List[Dict] = [
        {"task": "volume_regression", "model": "NumPy_GD_LinearRegression", **reg_metrics(y_vol_te, gd_preds)}
    ]

    # 2. Regression models (volume + travel time)
    reg_models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=50, random_state=seed),
        "RandomForest": RandomForestRegressor(n_estimators=60, max_depth=14, n_jobs=-1, random_state=seed),
        "XGBoost": XGBRegressor(
            n_estimators=120, learning_rate=0.08, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed
        ),
    }

    best_vol_model = None
    best_vol_rmse = float("inf")
    for name, model in reg_models.items():
        use_scaled = name == "LinearRegression"
        tr_x = X_train_s if use_scaled else X_train
        te_x = X_test_s if use_scaled else X_test
        model.fit(tr_x, y_vol_tr)
        preds = model.predict(te_x)
        metrics = reg_metrics(y_vol_te, preds)
        scoreboard.append({"task": "volume_regression", "model": name, **metrics})
        if metrics["rmse"] < best_vol_rmse:
            best_vol_rmse = metrics["rmse"]
            best_vol_model = (name, model)

        # Travel time regression
        tt_model = type(model)(**model.get_params())
        tt_model.fit(tr_x, y_tt_tr)
        tt_preds = tt_model.predict(te_x)
        scoreboard.append({"task": "travel_time_regression", "model": name, **reg_metrics(y_tt_te, tt_preds)})
        if name == "XGBoost":
            joblib.dump(tt_model, models_dir / "best_travel_time_xgb.joblib")

    if best_vol_model is not None:
        joblib.dump(best_vol_model[1], models_dir / "best_volume_classical.joblib")

    # 3. Congestion 4-class classification
    clf_models = {
        "DecisionTree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=60, max_depth=14, n_jobs=-1, random_state=seed),
        "XGBoost": XGBClassifier(
            n_estimators=120, learning_rate=0.08, max_depth=6,
            eval_metric="mlogloss", n_jobs=-1, random_state=seed
        ),
        "SVM_RBF": SVC(C=1.0, kernel="rbf", probability=True, max_iter=500, random_state=seed),
    }
    best_cong_f1 = -1.0
    for name, clf in clf_models.items():
        use_scaled = name == "SVM_RBF"
        tr_x = X_train_s[: min(len(X_train_s), 50000)] if name == "SVM_RBF" else (X_train_s if use_scaled else X_train)
        tr_y = y_cong_tr[: min(len(y_cong_tr), 50000)] if name == "SVM_RBF" else y_cong_tr
        te_x = X_test_s if use_scaled else X_test
        clf.fit(tr_x, tr_y)
        c_preds = clf.predict(te_x)
        macro_f1 = float(f1_score(y_cong_te, c_preds, average="macro"))
        scoreboard.append({"task": "congestion_4class", "model": name, "macro_f1": macro_f1})
        if macro_f1 > best_cong_f1:
            best_cong_f1 = macro_f1
            joblib.dump(clf, models_dir / "best_congestion_clf.joblib")

    # 4. Accident-risk binary classification
    acc_clf = LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed)
    acc_clf.fit(X_train_s, y_acc_tr)
    acc_probs = acc_clf.predict_proba(X_test_s)[:, 1]
    acc_auc = float(roc_auc_score(y_acc_te, acc_probs)) if len(np.unique(y_acc_te)) > 1 else 0.5
    scoreboard.append({"task": "accident_risk_binary", "model": "LogisticRegression_Balanced", "roc_auc": acc_auc})
    joblib.dump(acc_clf, models_dir / "best_accident_clf.joblib")
    sb_df = pd.DataFrame(scoreboard)
    sb_df.to_csv(reports_dir / "classical_scoreboard.csv", index=False)

    # Save model cards
    cards = {
        "best_volume_model": best_vol_model[0] if best_vol_model else "XGBoost",
        "best_volume_test_rmse": best_vol_rmse,
        "best_congestion_macro_f1": best_cong_f1,
        "accident_risk_roc_auc": acc_auc,
        "feature_count": len(FEATURE_COLS),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
    }
    with open(models_dir / "classical_model_card.json", "w", encoding="utf-8") as handle:
        json.dump(cards, handle, indent=2)

    logger.info("Classical ML evaluation complete. Best volume RMSE=%.2f (%s)", best_vol_rmse, cards["best_volume_model"])
    return {"scoreboard": sb_df, "cards": cards, "test_df": test_df, "X_test": X_test, "X_test_s": X_test_s}