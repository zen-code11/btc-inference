"""
- So mainly in this file we fetch raw ticket levels BTCUST trades and return
a standardized dataframe with 3 columns : ["price", "quantity", "is_buyer_maker"]
- It falls back to a realistic synthetic generator if the download fails.
"""

# binance serves the daily archives as .zip files
# io.BytesIO(resp.content) wraps the downloaded raw bytes
# zipfile.ZipFile can open it entirely in RAM
# no messy temporary .zip files left on your hard drive
import io
import zipfile


import pandas as pd
import numpy as np
import requests

import config

# binance visual CSV files have no header row
# passing header=None, names=BINANCE_COLS tells Pandas what each of the 8 columns means
BINANCE_COLS = [
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "timestamp",
    "is_buyer_maker",
    "is_best_match",
]

# Main entrypoint
# clean separation of concerns
def load_raw_trades(
    symbol: str = config.SYMBOL,
    target_date: str = config.DEFAULT_DATE,
    max_rows: int | None = config.MAX_ROWS,
) -> pd.DataFrame:
    """Public entrypoint: tries real Binance data first, falls back to synthetic."""
    try:
        df = fetch_binance_day(symbol=symbol, target_date=target_date, max_rows=max_rows)
        print(f"[ingest] Loaded {len(df):,} real {symbol} trades ({target_date}).")
        return df
    except Exception as exc:
        print(f"[ingest] Download failed ({exc}). Falling back to synthetic trades...")
        df = generate_synthetic_trades(n_rows=max_rows or 100_000)
        print(f"[ingest] Generated {len(df):,} synthetic {symbol} trades.")
        return df
    

# Primary Path
# reading real market data
def fetch_binance_day(
    symbol: str = config.SYMBOL,
    target_date: str = config.DEFAULT_DATE,
    max_rows: int | None = config.MAX_ROWS,
) -> pd.DataFrame:
    """Downloads 1 day of spot aggTrades from data.binance.vision in memory."""
    url = (
        f"https://data.binance.vision/data/spot/daily/aggTrades/{symbol}/"
        f"{symbol}-aggTrades-{target_date}.zip"
    )
    print(f"[ingest] Downloading: {url}")
    
    # timeout to prevent the freezing of script forever
    resp = requests.get(url, timeout=30)
    # throws an error if binance gives a 404 or 500 error
    resp.raise_for_status()

    # Unzip directly in RAM (no temporary .zip or .csv clutter on disk)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            df = pd.read_csv(
                f,
                header=None,
                names=BINANCE_COLS,
                # memory optimization to use only 3 columns
                usecols=["price", "quantity", "is_buyer_maker"],
                # stops reading after 200_000 rows instead of loading 1.5M+ and then slicing
                nrows=max_rows,
            )

    df["price"] = df["price"].astype(np.float64)
    df["quantity"] = df["quantity"].astype(np.float64)
    # converting to lowercase so that even if it gives True depending on the version, the code will be compatible
    df["is_buyer_maker"] = df["is_buyer_maker"].astype(str).str.lower() == "true"
    return df

# Fallback Path     
# synthetic generator 
def generate_synthetic_trades(n_rows: int = 100_000, seed: int = 42) -> pd.DataFrame:
    """Fallback generator: creates realistic tick-level BTCUSDT trades."""
    # fixed seed so that all the results are reproducible
    rng = np.random.default_rng(seed)

    # Persistent latent order-flow signal (AR(1) process)
    latent_flow = np.zeros(n_rows)
    for i in range(1, n_rows):
        # AR(1) process and 0.92 because at 1 it tends to infinity
        latent_flow[i] = 0.92 * latent_flow[i - 1] + rng.normal(0, 0.25)

    # Sigmoid maps latent_flow -> probability that seller is the aggressor
    prob_sell_initiated = 1.0 / (1.0 + np.exp(latent_flow))
    is_buyer_maker = rng.random(n_rows) < prob_sell_initiated

    # Heavy-tailed trade sizes typical of crypto spot markets
    quantity = rng.lognormal(mean=-3.5, sigma=1.2, size=n_rows)

    # Price path: tiny drift from order flow + random tick noise
    returns = 0.000015 * latent_flow + rng.normal(0, 0.00004, size=n_rows)
    # accumulates log returns starting at 90000
    # exp ensures that the price stays strictly positive
    price = 90_000.0 * np.exp(np.cumsum(returns))

    return pd.DataFrame(
        {
            "price": price.astype(np.float64),
            "quantity": quantity.astype(np.float64),
            "is_buyer_maker": is_buyer_maker.astype(bool),
        }
    )
    