"""
- Loads dataset.csv from data.py and performs a 70/15/15 chronological split and a train only scaling
- Trains and evaluates LightGBM baseline
- Trains and evaluates a 3 layer PyTorch DirectionMLP
- Save artifacts (scaler.json, mlp.pt, metrics.json) for next stage
"""

import json

import pandas as pd
import torch

import config
from modeling.lgbm_model import evaluate_lgbm, train_lgbm
from modeling.mlp_model import evaluate_mlp, train_mlp
from modeling.split import chronological_split_and_scale, save_scaler

# show a comparison table between both the models
def print_comparison_table(results: dict) -> None:
    print("\n" + "=" * 72)
    print(f"{'Model':<16} | {'Split':<5} | {'ROC-AUC':>8} | {'Log-Loss':>9} | {'Accuracy':>8}")
    print("-" * 72)
    for model_name, splits in results.items():
        for split_name in ("val", "test"):
            m = splits[split_name]
            print(
                f"{model_name:<16} | {split_name:<5} | "
                f"{m['roc_auc']:>8.4f} | {m['log_loss']:>9.4f} | {m['accuracy'] * 100:>7.2f}%"
            )
    print("=" * 72)
   
# main function to run everything 
def main() -> None:
    # 1. Load dataset & split chronologically (zero leakage)
    df = pd.read_csv(config.DATASET_PATH)
    data = chronological_split_and_scale(df)

    # Ensure artifacts/ directory exists
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save train-only scaler parameters as human-readable JSON
    scaler_path = config.ARTIFACTS_DIR / "scaler.json"
    save_scaler(data.scaler, scaler_path)
    print(f"[02_train] Saved scaler to: {scaler_path}")

    # 2. Train LightGBM baseline
    print("[02_train] Training LightGBM baseline...")
    lgbm_model = train_lgbm(data)
    lgbm_val = evaluate_lgbm(lgbm_model, data.X_val, data.y_val)
    lgbm_test = evaluate_lgbm(lgbm_model, data.X_test, data.y_test)
    print(f"[02_train] LightGBM best iteration: {lgbm_model.best_iteration_}")

    # 3. Train 3-layer PyTorch MLP
    print("[02_train] Training 3-layer PyTorch MLP...")
    mlp_model, best_epoch = train_mlp(data)
    mlp_val = evaluate_mlp(mlp_model, data.X_val, data.y_val)
    mlp_test = evaluate_mlp(mlp_model, data.X_test, data.y_test)
    print(f"[02_train] PyTorch MLP best epoch: {best_epoch}")

    # Save ONLY state_dict() (weights & biases), not the pickled class object
    mlp_path = config.ARTIFACTS_DIR / "mlp.pt"
    torch.save(mlp_model.state_dict(), mlp_path)
    print(f"[02_train] Saved PyTorch weights to: {mlp_path}")

    # 4. Save & display comparison metrics
    results = {
        "LightGBM": {
            "best_iteration": int(lgbm_model.best_iteration_),
            "val": lgbm_val,
            "test": lgbm_test,
        },
        "PyTorch MLP": {
            "best_epoch": int(best_epoch),
            "val": mlp_val,
            "test": mlp_test,
        },
    }
    metrics_path = config.ARTIFACTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[02_train] Saved metrics to: {metrics_path}")

    print_comparison_table(results)


if __name__ == "__main__":
    main()