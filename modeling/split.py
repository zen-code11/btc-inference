"""
- Strictly chronological 70-15-15 train-val-test split and train-only
- StandardScaler fitting (zero data leakage)
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config

@dataclass
class SplitData:
    """Clean container holding all scaled splits + the fitted scaler."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    
def chronological_split_and_scale(df: pd.DataFrame) -> SplitData:
    """
    Splits `dataset.csv` strictly in time order (no random shuffling):
        - First 70%  -> Train
        - Next  15%  -> Validation
        - Last  15%  -> Test
    Fits StandardScaler ONLY on the training split, then transforms val & test.
    """
    X = df[config.FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df[config.TARGET_COL].to_numpy(dtype=np.int64)

    n = len(df)
    train_end = int(n * config.TRAIN_RATIO)
    val_end = int(n * (config.TRAIN_RATIO + config.VAL_RATIO))

    # Strict chronological slicing (never shuffle time-series!)
    X_train_raw, y_train = X[:train_end], y[:train_end]
    X_val_raw, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test_raw, y_test = X[val_end:], y[val_end:]

    # Fit ONLY on train; transform val & test with train's mean & std
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    return SplitData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
    )

def save_scaler(scaler: StandardScaler, path: Path) -> None:
    """
    Saves StandardScaler parameters as plain JSON instead of pickle.
    Safer, human-readable, and lets FastAPI/ONNX scale inputs using pure NumPy.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "feature_cols": config.FEATURE_COLS,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")