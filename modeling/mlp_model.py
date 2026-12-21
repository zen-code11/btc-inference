"""
- Compact 3 layer PyTorch MLP (6 to 64 to 32 to 1) for binary BTCUSDT direction
classification and its mini batch training loop with validation early stopping
and evaluation helper.
- Keeping the model class in its own module lets train, quantize and benchmark
to import the exact same architecture.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from modeling.split import SplitData

# 3 layer MLP 
class DirectionMLP(nn.Module):
    """
    Small 3-layer Multi-Layer Perceptron:
        Input (6) -> Linear(64) + ReLU + Dropout(0.1)
                  -> Linear(32) + ReLU + Dropout(0.1)
                  -> Linear(1)  (raw logit; apply sigmoid for probability)
    """

    def __init__(self, input_dim: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
    
# training the mlp
def train_mlp(
    data: SplitData,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    seed: int = 42,
) -> tuple[DirectionMLP, int]:
    """
    Trains DirectionMLP on CPU using mini-batch Adam and validation early stopping.
    Returns (best_model, best_epoch).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DirectionMLP(input_dim=data.X_train.shape[1])

    # BCEWithLogitsLoss combines Sigmoid + Binary Cross-Entropy in one numerically stable op
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = TensorDataset(
        torch.from_numpy(data.X_train),
        torch.from_numpy(data.y_train.astype(np.float32)).unsqueeze(1),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.from_numpy(data.X_val)
    y_val_t = torch.from_numpy(data.y_val.astype(np.float32)).unsqueeze(1)

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 1
    wait = 0

    for epoch in range(1, epochs + 1):
        # --- 1. Training phase ---
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

        # --- 2. Validation phase ---
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())

        # --- 3. Early stopping check ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_weights)
    model.eval()
    return model, best_epoch

def predict_proba_mlp(model: DirectionMLP, X: np.ndarray) -> np.ndarray:
    """Returns 1D array of Up probabilities P(target == 1) in [0, 1]."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X.astype(np.float32)))
        probs = torch.sigmoid(logits).squeeze(1).numpy()
    return probs


def evaluate_mlp(
    model: DirectionMLP,
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, float]:
    """Computes ROC-AUC, Log-Loss, and Accuracy for apples-to-apples LightGBM comparison."""
    probs = predict_proba_mlp(model, X)
    preds = (probs >= 0.5).astype(np.int64)

    return {
        "roc_auc": float(roc_auc_score(y, probs)),
        "log_loss": float(log_loss(y, probs)),
        "accuracy": float(accuracy_score(y, preds)),
    }