"""
- Computes the forward looking binary classification target (offline training only)
- Kept separate from features.py so that future looking logic can never leak
into live server
"""

import numpy as np
import pandas as pd
import config

def compute_target(
    price: pd.Series,
    horizon: int = config.HORIZON_TRADES,
    threshold: float = config.UP_THRESHOLD,
) -> pd.Series:
    """
    Binary target:
        1.0 if price rises by more than +threshold (+0.02%) over the next `horizon` (100) trades
        0.0 otherwise
        NaN for the final `horizon` rows where the future price is unknown
    """
    # shift(-100) looks 100 rows FORWARD to grab the future price for each trade
    future_price = price.shift(-horizon)
    future_return = (future_price - price) / price

    # CRITICAL: Keep NaN at the tail instead of letting (NaN > threshold) silently become 0
    target = pd.Series(
        np.where(
            future_price.notna(),
            (future_return > threshold).astype(np.float64),
            np.nan,
        ),
        index=price.index,
        name=config.TARGET_COL,
    )
    return target