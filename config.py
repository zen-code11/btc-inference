# specific libraries to get date and timedelta in binance ways
from datetime import date, timedelta

# better to combine paths of different files later
from pathlib import Path

# symbol for bitcoin priced in tether
SYMBOL = "BTCUSDT"

# sometimes there is a lag of 1-2 days and to prevent 404 errors we use 3 days
# date converted into how it is present in binance website
DEFAULT_DATE = (date.today() - timedelta(days=3)).strftime("%Y-%m-%d")

# consecutive trades capped at 200000 (underscore for python readabiltiy)
MAX_ROWS = 200_000

# measured in number of trades (event time) not in seconds
# 50 is for the short term momentum and order flow pressure
SHORT_WINDOW = 50
# 200 is a slower baseline for the short window to be compared against (ret_200 and vol_ratio)
LONG_WINDOW = 200
# how many trades do we look into the future to create a label 
HORIZON_TRADES = 100
# atleast 0.02 percent to label it as up and filters out the noise
UP_THRESHOLD = 0.0002
# added to denominators to prevent crashes when divided by 0
EPS = 1e-9

# features and target names (in fixed order for Pytorch and ONNX)
FEATURE_COLS = [
    "ret_50",
    "ret_200",
    "vol_50",
    "tfi_50",
    "vwap_drift",
    "vol_ratio",
]
# to prevent typos when separating features(X) and labels(y)
TARGET_COL = "target"

# Split Ratios
# Used to fit StandardScaler train LightGBM/ Pytorch weights
TRAIN_RATIO = 0.70
# Validation to monitor generalization and pick the best epoch without touching the testing set
VAL_RATIO = 0.15
# testing to compare the results
TEST_RATIO = 0.15

# Output Paths
DATASET_PATH = Path("dataset.csv")
ARTIFACTS_DIR = Path("artifacts")