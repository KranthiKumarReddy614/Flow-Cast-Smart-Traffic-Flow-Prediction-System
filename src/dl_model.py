## """M6: Recurrent LSTM sequence model built and trained from scratch in PyTorch."""
## Import the required libraries for the project
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from src.ml_models import FEATURE_COLS
from src.utils import get_logger
logger = get_logger("flowcast.dl")

## Define the scratchLSTMForecaster class for forecasting\
class ScratchLSTMForecaster(nn.Module):
    """LSTM sequence forecaster trained from scratch (no pre-trained weights)."""
    def __init__(self, input_dim: int, hidden_size: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc_vol = nn.Linear(hidden_size, 1)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_step = self.dropout(out[:, -1, :])
        return self.fc_vol(last_step).squeeze(-1)

## Define the build segment sequences function for building segment sequences
def build_segment_sequences(
    df: pd.DataFrame, seq_len: int = 12
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding sequences (N, seq_len, features) per segment in chronological order."""
    xs, ys, ts_list = [], [], []
    feat_matrix = df[FEATURE_COLS].fillna(0.0).to_numpy(dtype=np.float32)
    targets = df["target_volume"].to_numpy(dtype=np.float32)
    timestamps = df["timestamp"].to_numpy()
    road_ids = df["road_id"].to_numpy()

    unique_roads = np.unique(road_ids)
    for rid in unique_roads:
        mask = np.where(road_ids == rid)[0]
        f_sub = feat_matrix[mask]
        t_sub = targets[mask]
        ts_sub = timestamps[mask]
        if len(mask) <= seq_len:
            continue
        for idx in range(seq_len, len(mask)):
            xs.append(f_sub[idx - seq_len : idx])
            ys.append(t_sub[idx])
            ts_list.append(ts_sub[idx])

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(ts_list)

## Define the train and evaluate dl function for training and evaluating the deep learning model
def train_and_evaluate_dl(df: pd.DataFrame, cfg: Dict) -> Dict:
    """Train LSTM from scratch with time-based split, early stopping, and test evaluation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = int(cfg["features"]["sequence_length"])
    hidden_size = int(cfg["training"]["dl_hidden_size"])
    batch_size = int(cfg["training"]["dl_batch_size"])
    epochs = int(cfg["training"]["dl_epochs"])
    lr = float(cfg["training"]["dl_lr"])
    X_seq, y_seq, ts_seq = build_segment_sequences(df.sort_values(["road_id", "timestamp"]), seq_len=seq_len)
    ts_series = pd.Series(pd.to_datetime(ts_seq))
    q1 = ts_series.quantile(cfg["split"]["train_frac"])
    q2 = ts_series.quantile(cfg["split"]["train_frac"] + cfg["split"]["val_frac"])
    tr_mask = (ts_series <= q1).to_numpy()
    va_mask = ((ts_series > q1) & (ts_series <= q2)).to_numpy()
    te_mask = (ts_series > q2).to_numpy()
    scaler = StandardScaler()
    n_feat = X_seq.shape[-1]
    X_tr_flat = scaler.fit_transform(X_seq[tr_mask].reshape(-1, n_feat)).reshape(-1, seq_len, n_feat)
    X_va_flat = scaler.transform(X_seq[va_mask].reshape(-1, n_feat)).reshape(-1, seq_len, n_feat)
    X_te_flat = scaler.transform(X_seq[te_mask].reshape(-1, n_feat)).reshape(-1, seq_len, n_feat)
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr_flat), torch.tensor(y_seq[tr_mask])),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x = torch.tensor(X_va_flat, device=device)
    val_y = torch.tensor(y_seq[va_mask], device=device)
    test_x = torch.tensor(X_te_flat, device=device)
    model = ScratchLSTMForecaster(input_dim=n_feat, hidden_size=hidden_size, dropout=0.2).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_loss = float("inf")
    best_state = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            tr_losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_pred = model(val_x)
            val_loss = float(criterion(val_pred, val_y).item())
        train_mse = float(np.mean(tr_losses)) if tr_losses else val_loss
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_loss})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        test_preds = model(test_x).cpu().numpy()
    y_te = y_seq[te_mask]
    rmse = float(np.sqrt(mean_squared_error(y_te, test_preds)))
    mae = float(mean_absolute_error(y_te, test_preds))
    r2 = float(r2_score(y_te, test_preds))
    models_dir = Path(cfg["paths"]["models_dir"])
    torch.save(model.state_dict(), models_dir / "scratch_lstm_volume.pt")
    card = {
        "model_type": "ScratchLSTMForecaster",
        "seq_len": seq_len,
        "hidden_size": hidden_size,
        "test_rmse": rmse,
        "test_mae": mae,
        "test_r2": r2,
        "history": history,
    }
    with open(models_dir / "dl_model_card.json", "w", encoding="utf-8") as handle:
        json.dump(card, handle, indent=2)

    logger.info("Scratch LSTM test RMSE=%.2f, MAE=%.2f, R2=%.4f", rmse, mae, r2)
    return {"rmse": rmse, "mae": mae, "r2": r2, "history": history, "test_preds": test_preds, "y_test": y_te}

