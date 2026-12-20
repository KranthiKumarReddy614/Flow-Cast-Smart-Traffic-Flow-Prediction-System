## """Smoke and data-integrity tests for FlowCast."""
## Import the required libraries for the test pipeline
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import numpy as np
import pandas as pd
from src.clean import derive_congestion_from_vc, parse_vehicle_dist
from src.ml_models import NumpyLinearRegressorGD

## Define the test derive congestion bands function for testing the derived congestion bands
def test_derive_congestion_bands():
    vol = pd.Series([100, 600, 850, 1200])
    cap = pd.Series([2000, 2000, 2000, 2000])  # half_cap = 1000 -> vc = [0.1, 0.6, 0.85, 1.2]
    res = derive_congestion_from_vc(vol, cap).tolist()
    assert res == ["Free-flow", "Moderate", "Heavy", "Severe"]

## Define the test parse vehicle dist json function for testing parsing of vehicle distribution
def test_parse_vehicle_dist_json():
    s = pd.Series(['{"2W":0.5,"Car":0.3,"LCV":0.15,"HCV":0.05}', "bad-json"])
    out = parse_vehicle_dist(s)
    assert out.shape == (2, 4)
    assert np.isclose(out.iloc[0]["share_2w"], 0.5)

## Define the test numpy gradient descent linear regression function for testing the numpy gd linear regression
def test_numpy_gd_linear_regression():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 3))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 1.5
    model = NumpyLinearRegressorGD(lr=0.1, epochs=300, seed=42).fit(X, y)
    preds = model.predict(X)
    assert float(np.sqrt(np.mean((y - preds) ** 2))) < 0.05