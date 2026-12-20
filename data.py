"""
Features: 
    1. Ingest 200,000 raw BTCUSDT trades (Binance Vision or synthetic fallback)
    2. Compute the 6 past-only microstructure features
    3. Compute the forward-looking binary target
    4. Drop the first 200 warm-up rows & last 100 unlabeled rows, then save dataset.csv
"""

import pandas as pd

import config
from data_pipeline.features import compute_features
from data_pipeline.ingest import load_raw_trades
from data_pipeline.labeling import compute_target


def build_dataset() -> pd.DataFrame:
    raw_df = load_raw_trades()
    features_df = compute_features(raw_df)
    target_series = compute_target(raw_df["price"])

    # Combine features + target side by side (axis=1 = columns)
    dataset = pd.concat([features_df, target_series], axis=1)

    # Drop first 200 rows (incomplete rolling windows) and last 100 rows (no future price)
    dataset = dataset.dropna().reset_index(drop=True)
    dataset[config.TARGET_COL] = dataset[config.TARGET_COL].astype(int)
    return dataset


def main() -> None:
    dataset = build_dataset()
    dataset.to_csv(config.DATASET_PATH, index=False)

    pos_rate = dataset[config.TARGET_COL].mean() * 100
    print(f"\n[01_data] Saved dataset to: {config.DATASET_PATH.resolve()}")
    print(f"[01_data] Final shape: {dataset.shape} (rows, cols)")
    print(
        f"[01_data] Class balance -> Up (> +0.02%): {pos_rate:.2f}% | "
        f"Otherwise: {100 - pos_rate:.2f}%"
    )
    print("\nFirst 5 rows:")
    print(dataset.head().to_string(index=False))


if __name__ == "__main__":
    main()