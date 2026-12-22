"""
- Minimal FastAPI inference service exposing:
    GET  /health   -> Service status & loaded model info
    POST /predict  -> Short-term BTCUSDT direction probability (P(up > +0.02% in 100 trades))
- Design choices:
  - Loads artifacts/mlp_fp32.onnx (not INT8) because 04_benchmark.py measured
    FP32 at 29.0 us vs INT8 at 44.6 us for this cache resident 2,561-param MLP.
  - Uses ONNXDirectionEngine so PyTorch is NOT even imported at serving time.
  - Uses FastAPI's lifespan hook to load the ONNX session ONCE at startup.
"""

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

import config
from inference.engine import ONNXDirectionEngine

# Default to the fastest benchmarked model; allow overriding via env var for A/B tests
MODEL_PATH = config.ARTIFACTS_DIR / os.getenv("MODEL_FILE", "mlp_fp32.onnx")
SCALER_PATH = config.ARTIFACTS_DIR / "scaler.json"


class TradeFeatures(BaseModel):
    """Strict input schema matching the canonical 6 features in config.FEATURE_COLS."""

    ret_50: float
    ret_200: float
    vol_50: float
    tfi_50: float
    vwap_drift: float
    vol_ratio: float

    # Sample values taken directly from row 0 of our real BTCUSDT dataset
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "ret_50": -0.000016,
                "ret_200": -0.000305,
                "vol_50": 0.000006,
                "tfi_50": -0.556684,
                "vwap_drift": 0.000017,
                "vol_ratio": 1.475814,
            }
        }
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once before serving traffic: loads scaler.json & ONNX Runtime session."""
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Missing artifacts ({MODEL_PATH} or {SCALER_PATH}). "
            "Run 02_train.py and 03_quantize.py first."
        )
    app.state.engine = ONNXDirectionEngine(model_path=MODEL_PATH, scaler_path=SCALER_PATH)
    yield
    app.state.engine = None


app = FastAPI(
    title="BTCUSDT Short-Term Direction Inference API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Lightweight readiness probe reporting service status and active model."""
    engine: ONNXDirectionEngine | None = getattr(app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not loaded.")
    return {
        "status": "ok",
        "model": engine.model_path.name,
        "features": engine.feature_cols,
    }


@app.post("/predict")
def predict(payload: TradeFeatures) -> dict:
    """
    Accepts the 6 rolling microstructure features and returns:
      - prob_up: probability BTCUSDT rises > +0.02% over the next 100 trades
      - prediction: 1 if prob_up >= 0.5 else 0
      - model: active ONNX artifact filename
      - inference_us: in-process ONNX inference latency in microseconds
    """
    engine: ONNXDirectionEngine = app.state.engine
    t0 = time.perf_counter()
    result = engine.predict_from_dict(payload.model_dump())
    inference_us = (time.perf_counter() - t0) * 1e6

    result["inference_us"] = round(inference_us, 1)
    return result