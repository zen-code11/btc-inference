"""
- Trains and evaluates LightGBM gradient boosted decision tree baseline on the
chronologically split BTCUSDT dataset.
- It is done before PyTorch because on microstructure features, gradient boosted
trees are fast, strong and give a honest benchmark compared to PyTorch.
"""

import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from modeling.split import SplitData

def train_lgbm(data: SplitData) -> lgb.LGBMClassifier:
    """
    Trains LightGBM on the training split and uses the validation split
    for early stopping so the trees stop growing once val log-loss plateaus.
    """
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        data.X_train,
        data.y_train,
        eval_set=[(data.X_val, data.y_val)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    return model

def evaluate_lgbm(
    model: lgb.LGBMClassifier,
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    """Computes ROC-AUC, Log-Loss, and Accuracy from predicted Up probabilities."""
    # Column 1 is P(target == 1), i.e., probability price rises > +0.02%
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    return {
        "roc_auc": float(roc_auc_score(y, probs)),
        "log_loss": float(log_loss(y, probs)),
        "accuracy": float(accuracy_score(y, preds)),
    }