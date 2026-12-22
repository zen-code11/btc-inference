"""
- Production style ONNX Runtime inference wrapper shared by 04_benchmark.py and app.py.
- Loads scaler.json and the ONNX model ONCE at startup so every prediction is pure
- NumPy math + a single C++ ONNX Runtime call (zero PyTorch dependency at serving time).
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

import config


class ONNXDirectionEngine:
    """Loads scaler parameters + an ONNX model for low-latency CPU predictions."""

    def __init__(self, model_path: Path, scaler_path: Path) -> None:
        self.model_path = model_path

        # 1. Load train-only StandardScaler stats from plain JSON
        scaler_data = json.loads(scaler_path.read_text(encoding="utf-8"))
        self.feature_cols: list[str] = scaler_data["feature_cols"]
        self.mean = np.array(scaler_data["mean"], dtype=np.float32)
        self.scale = np.array(scaler_data["scale"], dtype=np.float32)

        # 2. Configure ONNX Runtime for ultra-low single-request CPU latency
        # For a tiny 6->64->32->1 MLP, spawning multiple CPU threads adds more
        # thread-synchronization overhead than the actual matrix math!
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def scale_features(self, raw_features: dict[str, float]) -> np.ndarray:
        """Orders a feature dict canonically and applies (x - mean) / scale."""
        vec = np.array(
            [raw_features[col] for col in self.feature_cols],
            dtype=np.float32,
        )
        scaled = (vec - self.mean) / self.scale
        return scaled.reshape(1, -1)

    def predict_scaled(self, X_scaled: np.ndarray) -> float:
        """Runs inference on an already-scaled (1, 6) float32 array -> Up probability."""
        logits = self.session.run(None, {self.input_name: X_scaled})[0]
        logit = float(logits[0, 0])
        return float(1.0 / (1.0 + np.exp(-logit)))

    def predict_from_dict(self, raw_features: dict[str, float]) -> dict[str, float | int]:
        """Full serving path used by FastAPI: raw 6 features -> probability & 0/1 signal."""
        X_scaled = self.scale_features(raw_features)
        prob_up = self.predict_scaled(X_scaled)
        return {
            "prob_up": round(prob_up, 6),
            "prediction": int(prob_up >= 0.5),
            "model": self.model_path.name,
        }