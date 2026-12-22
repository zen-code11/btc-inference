"""
- Exports the trained PyTorch DirectionMLP to:
    1. ONNX FP32  (exact 32-bit floating-point graph)
    2. ONNX INT8  (8-bit dynamic quantized weights for fast CPU execution)
- Verifies numerical parity with PyTorch on the held-out Test split so that we can
prove quantization preserves prediction quality
"""

import inspect
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import roc_auc_score

from modeling.mlp_model import DirectionMLP, predict_proba_mlp


def export_to_onnx_fp32(
    model: DirectionMLP,
    fp32_path: Path,
    input_dim: int = 6,
) -> None:
    """Traces the PyTorch MLP with a dummy input and writes an ONNX FP32 graph."""
    model.eval()
    fp32_path.parent.mkdir(parents=True, exist_ok=True)

    # Dummy tensor with batch_size=1 and 6 features so ONNX can trace shapes
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    export_kwargs: dict = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["features"],
        "output_names": ["logits"],
        # Allow any batch size at runtime (batch=1 in FastAPI, batch=29,955 in test eval)
        "dynamic_axes": {
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }

    # In PyTorch 2.6+, dynamo=True requires extra package `onnxscript`;
    # explicitly using the classic exporter keeps dependencies minimal.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy_input, str(fp32_path), **export_kwargs)

    # Verify the exported protobuf graph is structurally valid
    onnx_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(onnx_model)


def quantize_to_int8(fp32_path: Path, int8_path: Path) -> None:
    """
    Applies Post-Training Dynamic Quantization (FP32 -> INT8) to Linear layers.
    Weights are compressed to 8-bit integers ahead of time; activations are
    quantized on-the-fly during CPU inference.
    """
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )


def predict_proba_onnx(onnx_path: Path, X: np.ndarray) -> np.ndarray:
    """Runs an ONNX model on CPUExecutionProvider and returns Up probabilities."""
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: X.astype(np.float32)})[0]

    # Stable sigmoid in pure NumPy to convert raw logits -> probabilities in [0, 1]
    logits_1d = logits.squeeze(1)
    return 1.0 / (1.0 + np.exp(-logits_1d))


def check_parity(
    pt_model: DirectionMLP,
    fp32_path: Path,
    int8_path: Path,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Compares PyTorch FP32, ONNX FP32, and ONNX INT8 outputs on the held-out Test split.
    Checks probability drift (max/mean abs diff), binary decision agreement, and ROC-AUC.
    """
    pt_probs = predict_proba_mlp(pt_model, X_test)
    fp32_probs = predict_proba_onnx(fp32_path, X_test)
    int8_probs = predict_proba_onnx(int8_path, X_test)

    pt_preds = (pt_probs >= 0.5).astype(np.int64)
    fp32_preds = (fp32_probs >= 0.5).astype(np.int64)
    int8_preds = (int8_probs >= 0.5).astype(np.int64)

    return {
        "pytorch_fp32": {
            "roc_auc": float(roc_auc_score(y_test, pt_probs)),
            "max_abs_diff": 0.0,
            "mean_abs_diff": 0.0,
            "agreement_pct": 100.0,
        },
        "onnx_fp32": {
            "roc_auc": float(roc_auc_score(y_test, fp32_probs)),
            "max_abs_diff": float(np.max(np.abs(pt_probs - fp32_probs))),
            "mean_abs_diff": float(np.mean(np.abs(pt_probs - fp32_probs))),
            "agreement_pct": float(np.mean(pt_preds == fp32_preds) * 100.0),
        },
        "onnx_int8": {
            "roc_auc": float(roc_auc_score(y_test, int8_probs)),
            "max_abs_diff": float(np.max(np.abs(pt_probs - int8_probs))),
            "mean_abs_diff": float(np.mean(np.abs(pt_probs - int8_probs))),
            "agreement_pct": float(np.mean(pt_preds == int8_preds) * 100.0),
        },
    }