"""
- It is a pure feature engineering module which computes the 6 rolling 
microstructure features using only past and current trades (zero lookahead)
- Kept strictly away from labeling.py so that live inference code can reuse 
this function directly without train-serve skew
"""

import pandas as pd
import numpy as np
import config

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes the 6 rolling features over 50-trade and 200-trade windows.
    Expects columns: ["price", "quantity", "is_buyer_maker"].
    """
    price = df["price"]
    qty = df["quantity"]
    w_short = config.SHORT_WINDOW  # 50 trades
    w_long = config.LONG_WINDOW    # 200 trades
    eps = config.EPS               # 1e-9

    # 1 & 2. Past percentage returns over 50 and 200 trades
    ret_50 = price.pct_change(w_short)
    ret_200 = price.pct_change(w_long)

    # 3. Realized volatility: rolling std of 1-trade returns over 50 trades
    ret_1 = price.pct_change(1)
    vol_50 = ret_1.rolling(window=w_short).std()

    # 4. Trade Flow Imbalance (TFI) over 50 trades
    # In Binance data:
    #   is_buyer_maker == True  -> buyer was passive, SELLER was aggressive (sell volume)
    #   is_buyer_maker == False -> seller was passive, BUYER was aggressive (buy volume)
    buy_vol = pd.Series(np.where(~df["is_buyer_maker"], qty, 0.0), index=df.index)
    sell_vol = pd.Series(np.where(df["is_buyer_maker"], qty, 0.0), index=df.index)

    roll_buy = buy_vol.rolling(window=w_short).sum()
    roll_sell = sell_vol.rolling(window=w_short).sum()
    tfi_50 = (roll_buy - roll_sell) / (roll_buy + roll_sell + eps)

    # 5. VWAP Drift over 50 trades (Distance from Rolling Volume-Weighted Average Price)
    # Rolling VWAP = sum(price * qty) / sum(qty)
    roll_vwap_50 = (price * qty).rolling(window=w_short).sum() / (
        qty.rolling(window=w_short).sum() + eps
    )
    vwap_drift = (price - roll_vwap_50) / (roll_vwap_50 + eps)

    # 6. Volume Surge Ratio (50-trade mean volume vs 200-trade mean volume)
    vol_ratio = qty.rolling(window=w_short).mean() / (
        qty.rolling(window=w_long).mean() + eps
    )

    return pd.DataFrame(
        {
            "ret_50": ret_50,
            "ret_200": ret_200,
            "vol_50": vol_50,
            "tfi_50": tfi_50,
            "vwap_drift": vwap_drift,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )[config.FEATURE_COLS]