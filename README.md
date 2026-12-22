# Low Latency BTC Neural Inference Engine

An end-to-end market microstructure machine learning pipeline and low-latency CPU inference service built on public tick-level `BTCUSDT` aggregate trades from [Binance Vision](https://data.binance.vision/).

The system predicts whether `BTCUSDT` will rise by more than **+0.02%** over the next **100 trades**, benchmarks a **LightGBM** baseline against a compact **3-layer PyTorch MLP**, exports the MLP to **ONNX FP32 and INT8**, profiles single-sample CPU latency, and serves predictions through **FastAPI** with zero PyTorch dependency at serving time.

### Highlights
- **3.12× faster CPU inference:** ONNX Runtime FP32 cuts single-sample mean latency from **90.5 µs** (PyTorch eager) to **29.0 µs** and P99 tail latency from **160.9 µs** to **51.7 µs**.
- **Zero data leakage:** Strict 70/15/15 chronological splits, past-only rolling features isolated from forward labels, and a train-only `StandardScaler` exported to plain JSON.
- **Data-driven quantization analysis:** Benchmarks FP32 vs. dynamic INT8 on real test ticks (`99.94%` decision agreement, `37%` smaller artifact) and demonstrates why FP32 outperforms INT8 for cache-resident MLPs at `batch_size = 1`.
- **Resilient out of the box:** Automatically downloads real Binance Vision daily archives in memory (no API key required) and falls back to a realistic synthetic tick generator if offline.

---

## Table of Contents
1. [Overview](#overview)
2. [Prerequisites & Installation](#prerequisites--installation)
3. [Step-by-Step Pipeline Usage](#step-by-step-pipeline-usage)
4. [Running & Testing the API](#running--testing-the-api)
5. [Configuration](#configuration)
6. [Features, Target & Anti-Leakage Design](#features-target--anti-leakage-design)
7. [Benchmarks & Results](#benchmarks--results)
8. [Project Structure](#project-structure)
9. [Key Design Decisions](#key-design-decisions)

---

## Overview

```text
Binance Vision (BTCUSDT aggTrades .zip)   [or synthetic fallback if offline]
        │
        v
     data.py        ──> dataset.csv (6 past-only features + binary target)
        │
        v
     train.py       ──> artifacts/scaler.json, mlp.pt, metrics.json
        │               (70/15/15 chronological split; LightGBM vs PyTorch MLP)
        v
     quantize.py    ──> artifacts/mlp_fp32.onnx, mlp_int8.onnx, parity.json
        │               (ONNX export, dynamic INT8 quantization, parity check)
        v
     benchmark.py   ──> artifacts/benchmark.json
        │               (1,000-run single-sample CPU latency: PyTorch vs FP32 vs INT8)
        v
  app.py (FastAPI)  ──> GET /health  |  POST /predict  (pure NumPy + ONNX Runtime)
```

---

## Prerequisites & Installation

- **Python:** 3.12+
- **Hardware:** Standard CPU (no GPU or API keys required)

### 1. Clone the repository
```bash
git clone [https://github.com/zen-code11/btc-inference.git](https://github.com/zen-code11/btc-inference.git)
cd btc-inference
```

### 2. Install dependencies

#### Option A: Using `uv` (Recommended : fastest & exact lockfile)
```bash
uv sync
```
*(Run scripts using `uv run python ...`, or activate the environment manually with `.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS/Linux.)*

#### Option B: Using standard `pip` + `venv`
```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install pandas numpy requests scikit-learn lightgbm torch onnx onnxruntime fastapi uvicorn
```

---

## Step-by-Step Pipeline Usage

Run the 4 pipeline stages in order. Each stage reads the artifacts produced by the previous stage and prints a summary table to the terminal.

### Stage 1: Download Data & Engineer Features
```bash
python 01_data.py
```
- Downloads 1 day of public `BTCUSDT` spot `aggTrades` directly into memory from `data.binance.vision` (no temporary `.zip` files on disk).
- If the network is unavailable or the archive is not yet published, automatically falls back to an AR(1) order-flow synthetic trade generator so the pipeline always completes end-to-end.
- **Output:** `dataset.csv` (`199,700` rows × `7` columns after dropping the 200-trade warm-up window and final 100 unlabeled rows).

### Stage 2: Train & Compare Models
```bash
python 02_train.py
```
- Performs a strict chronological **70% Train / 15% Validation / 15% Test** split and fits `StandardScaler` exclusively on the training split.
- Trains a **LightGBM** baseline and a **3-layer PyTorch MLP** (`6 → 64 → 32 → 1`) with early stopping, then prints a Validation/Test comparison table.
- **Outputs:** `artifacts/scaler.json`, `artifacts/mlp.pt`, `artifacts/metrics.json`.

### Stage 3: Export to ONNX & Quantize to INT8
```bash
python 03_quantize.py
```
- Exports the trained PyTorch MLP to `ONNX FP32` (with dynamic batch size and constant folding) and applies post-training dynamic quantization (`QInt8`) to produce `ONNX INT8`.
- Evaluates all 3 runtimes on the held-out Test split and asserts `ONNX FP32` matches PyTorch within `< 1e-5` max probability error.
- **Outputs:** `artifacts/mlp_fp32.onnx`, `artifacts/mlp_int8.onnx`, `artifacts/parity.json`.

### Stage 4: Benchmark Single-Sample CPU Latency
```bash
python 04_benchmark.py
```
- Pins PyTorch and ONNX Runtime to `1` CPU thread for a fair apples-to-apples comparison, executes `100` warmup runs, and times `1,000` single-sample (`batch_size = 1`) predictions using `time.perf_counter()`.
- Reports Mean, P50, P95, P99 latency in microseconds (`µs`) and speedup vs. PyTorch.
- **Output:** `artifacts/benchmark.json`.

---

## Running & Testing the API

> **Prerequisite:** Run Stages 1–3 at least once so `artifacts/scaler.json` and `artifacts/mlp_fp32.onnx` exist on disk.

### 1. Start the FastAPI server
```bash
uvicorn app:app --reload
```
Once running, open the interactive Swagger UI in your browser at:
**`http://127.0.0.1:8000/docs`**

*(Optional: Test the INT8 model live without changing code by setting the `MODEL_FILE` environment variable before starting `uvicorn`:)*
```bash
# macOS / Linux
MODEL_FILE=mlp_int8.onnx uvicorn app:app --reload
```
```powershell
# Windows (PowerShell)
$env:MODEL_FILE="mlp_int8.onnx"; uvicorn app:app --reload
```

### 2. Test `GET /health`
**macOS / Linux (`curl`):**
```bash
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```
**Windows (PowerShell):**
```powershell
Invoke-RestMethod -Uri "[http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)"
```
**Example Response:**
```json
{
  "status": "ok",
  "model": "mlp_fp32.onnx",
  "features": ["ret_50", "ret_200", "vol_50", "tfi_50", "vwap_drift", "vol_ratio"]
}
```

### 3. Test `POST /predict`
Send a JSON object containing the 6 rolling microstructure features (example values taken from a real `BTCUSDT` trade snapshot):

**macOS / Linux (`curl`):**
```bash
curl -X POST [http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict) \
  -H "Content-Type: application/json" \
  -d '{
    "ret_50": -0.000016,
    "ret_200": -0.000305,
    "vol_50": 0.000006,
    "tfi_50": -0.556684,
    "vwap_drift": 0.000017,
    "vol_ratio": 1.475814
  }'
```
**Windows (PowerShell):**
```powershell
$body = '{"ret_50":-0.000016,"ret_200":-0.000305,"vol_50":0.000006,"tfi_50":-0.556684,"vwap_drift":0.000017,"vol_ratio":1.475814}'
Invoke-RestMethod -Method Post -Uri "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" -ContentType "application/json" -Body $body
```
**Example Response:**
```json
{
  "prob_up": 0.341825,
  "prediction": 0,
  "model": "mlp_fp32.onnx",
  "inference_us": 31.4
}
```

| Response Field | Description |
| :--- | :--- |
| `prob_up` | Predicted probability that `BTCUSDT` rises `> +0.02%` over the next 100 trades |
| `prediction` | Binary signal (`1` if `prob_up >= 0.5`, else `0`) |
| `model` | Active ONNX artifact loaded in memory |
| `inference_us` | In-process NumPy scaling + ONNX Runtime latency in microseconds |

---

## Configuration

All pipeline parameters live in a single source of truth: **`config.py`**.

| Constant | Default | Description |
| :--- | :--- | :--- |
| `SYMBOL` | `"BTCUSDT"` | Binance spot trading pair |
| `DEFAULT_DATE` | 3 days prior | Archive date (accounts for Binance Vision's 1–2 day publish lag) |
| `MAX_ROWS` | `200_000` | Number of consecutive trades to load (`None` loads the full day, ~1M+ rows) |
| `SHORT_WINDOW` / `LONG_WINDOW` | `50` / `200` | Rolling trade-count (event-time) feature windows |
| `HORIZON_TRADES` | `100` | Forward trade horizon used to generate the binary target |
| `UP_THRESHOLD` | `0.0002` | Minimum forward return (`+0.02%`) required for label `1` |
| `TRAIN_RATIO` / `VAL_RATIO` / `TEST_RATIO` | `0.70` / `0.15` / `0.15` | Strict chronological split proportions |

---

## Features, Target & Anti-Leakage Design

All 6 features are computed using **only past and current trades** over event-time (trade-count) rolling windows:

| Feature | Window | Formula / Intuition |
| :--- | :---: | :--- |
| `ret_50` | 50 trades | Short-term percentage return: `(price[t] - price[t-50]) / price[t-50]` |
| `ret_200` | 200 trades | Medium-term percentage return: `(price[t] - price[t-200]) / price[t-200]` |
| `vol_50` | 50 trades | Realized volatility: rolling standard deviation of 1-trade percentage returns |
| `tfi_50` | 50 trades | Trade Flow Imbalance: `(buy_vol - sell_vol) / (buy_vol + sell_vol + 1e-9)` using `~is_buyer_maker` as aggressive buy volume |
| `vwap_drift` | 50 trades | Distance from rolling VWAP: `(price - rolling_vwap_50) / (rolling_vwap_50 + 1e-9)` |
| `vol_ratio` | 50 vs 200 | Volume surge ratio: `rolling_mean_qty_50 / (rolling_mean_qty_200 + 1e-9)` |

### Target Definition
- **`1`** if `(price[t + 100] - price[t]) / price[t] > 0.0002` (`+0.02%`)
- **`0`** otherwise
- Tail rows without a known future price remain `NaN` during labeling and are dropped cleanly so they are never silently coerced to `0`.

### Anti-Leakage Safeguards
1. **No cross-split shuffling:** Adjacent rows share 99% of the same rolling window and overlapping 100-trade labels; splitting strictly by chronological index (`139,790` train / `29,955` val / `29,955` test) ensures future ticks never leak into training.
2. **Train-only scaling:** `StandardScaler` is fit exclusively on the first 70% of trades; validation and test splits are transformed using training statistics.
3. **Train-serve separation:** `data_pipeline/features.py` never imports or computes future targets, allowing direct reuse in live serving without train-serve skew.

---

## Benchmarks & Results

All results below were recorded on **200,000 real `BTCUSDT` trades (`2026-12-17`)**, yielding `199,700` clean samples (`27.91%` positive class / `72.09%` negative class).

### 1. Model Comparison (Chronological Splits)

| Model | Split | ROC-AUC | Log-Loss | Accuracy | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| LightGBM | Validation | 0.6960 | 0.5344 | 74.00% | Early stopped at iteration 66 |
| LightGBM | Test | 0.6466 | 0.5071 | 77.86% | Strong tabular baseline |
| **PyTorch MLP** | Validation | 0.6899 | 0.5365 | 73.94% | Early stopped at epoch 7 |
| **PyTorch MLP** | Test | **0.6558** | **0.5046** | **78.04%** | Selected for ONNX export |

### 2. ONNX Export & INT8 Quantization Parity (29,955 Test Rows)

| Runtime | Artifact Size | Test ROC-AUC | Max Prob Diff | Mean Prob Diff | Decision Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pytorch_fp32` | 12.66 KB | 0.6558 | 0.000000 | 0.000000 | 100.00% |
| `onnx_fp32` | 10.81 KB | 0.6558 | 0.000000 | 0.000000 | 100.00% |
| `onnx_int8` | 6.78 KB | 0.6560 | 0.010134 | 0.001411 | 99.94% |

### 3. Single-Sample CPU Latency (1,000 Runs, 100 Warmup, 1 Thread)

| Runtime | Mean (µs) | P50 (µs) | P95 (µs) | P99 (µs) | Speedup vs PyTorch |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pytorch_fp32` | 90.5 | 78.5 | 143.5 | 160.9 | 1.00× |
| **`onnx_fp32`** | **29.0** | **27.3** | **37.3** | **51.7** | **3.12×** |
| `onnx_int8` | 44.6 | 40.6 | 67.6 | 84.5 | 2.03× |

> **Engineering Takeaway:** Although `onnx_int8` shrinks disk footprint by ~37% (`6.78 KB` vs. `10.81 KB`) while retaining `99.94%` prediction agreement, it runs **~1.54× slower** than `onnx_fp32` at `batch_size = 1`. Because a 2,561-parameter MLP already fits entirely inside L1 CPU cache, dynamic INT8 activation quantization/dequantization overhead exceeds the integer matrix-multiply savings. **`app.py` therefore serves `mlp_fp32.onnx` by default**, achieving **3.12× speedup** over PyTorch with `0.000000` numerical drift.

---

## Project Structure

```text
btc-inference/
├── config.py                  # Single source of truth: constants, feature order, split ratios, paths
├── data_pipeline/
│   ├── __init__.py
│   ├── ingest.py              # Binance Vision in-memory zip loader + synthetic tick fallback
│   ├── features.py            # Pure past-only rolling microstructure features
│   └── labeling.py            # Forward-looking binary target (offline training only)
├── modeling/
│   ├── __init__.py
│   ├── split.py               # Chronological 70/15/15 split + train-only StandardScaler JSON export
│   ├── lgbm_model.py          # LightGBM baseline training & evaluation
│   └── mlp_model.py           # 3-layer PyTorch DirectionMLP (6 -> 64 -> 32 -> 1) + early stopping
├── inference/
│   ├── __init__.py
│   ├── export.py              # PyTorch -> ONNX FP32 -> ONNX INT8 export & parity validation
│   └── engine.py              # Lightweight NumPy + ONNX Runtime wrapper (no PyTorch dependency)
├── 01_data.py                 # Stage 1 runner -> dataset.csv
├── 02_train.py                # Stage 2 runner -> artifacts/scaler.json, mlp.pt, metrics.json
├── 03_quantize.py             # Stage 3 runner -> artifacts/mlp_fp32.onnx, mlp_int8.onnx, parity.json
├── 04_benchmark.py            # Stage 4 runner -> artifacts/benchmark.json
├── app.py                     # FastAPI service (/health, /predict)
├── pyproject.toml             # Project metadata & dependencies
└── README.md
```

---

## Key Design Decisions

- **Why `~is_buyer_maker` for buy volume?** In exchange trade feeds, `is_buyer_maker = True` means a passive limit buyer was hit by an aggressive market *seller* (selling pressure). Negating the flag isolates aggressive buy-initiated volume.
- **Why ROC-AUC and Log-Loss instead of Accuracy alone?** Because only `27.91%` of trades cross `+0.02%`, a trivial all-zero predictor scores `72.09%` accuracy without learning anything. ROC-AUC evaluates true ranking quality above the `0.50` random baseline.
- **Why export `StandardScaler` as JSON instead of `pickle`?** Plain JSON avoids `pickle` security risks and scikit-learn version fragility, and lets `inference/engine.py` standardize requests in pure NumPy.
- **Why pin `intra_op_num_threads = 1` in ONNX Runtime?** For a `6 → 64 → 32 → 1` MLP at `batch_size = 1`, spawning and synchronizing multiple CPU threads costs more time than the matrix multiplications themselves.
- **Why load the ONNX session inside FastAPI's `lifespan` hook?** Initializing the session once at startup avoids per-request disk I/O and graph setup overhead, keeping `/predict` latency in the tens-of-microseconds range.