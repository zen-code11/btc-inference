"""
- Load trained PyTorch weights (artifacts/mlp.pt)
- Export to ONNX FP32 (artifacts/mlp_fp32.onnx)
- Quantize to ONNX INT8 (artifacts/mlp_int8.onnx)
- Verify numerical parity & ROC-AUC across all 3 runtimes on the Test split
"""

import json

import pandas as pd
import torch

import config
from inference.export import check_parity, export_to_onnx_fp32, quantize_to_int8
from modeling.mlp_model import DirectionMLP
from modeling.split import chronological_split_and_scale


def main() -> None:
    pt_path = config.ARTIFACTS_DIR / "mlp.pt"
    fp32_path = config.ARTIFACTS_DIR / "mlp_fp32.onnx"
    int8_path = config.ARTIFACTS_DIR / "mlp_int8.onnx"

    # 1. Rebuild architecture & load saved weights
    model = DirectionMLP(input_dim=len(config.FEATURE_COLS))
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()

    # 2. Export PyTorch -> ONNX FP32
    print(f"[03_quantize] Exporting ONNX FP32 -> {fp32_path}")
    export_to_onnx_fp32(model, fp32_path, input_dim=len(config.FEATURE_COLS))

    # 3. Quantize ONNX FP32 -> ONNX INT8 (Dynamic)
    print(f"[03_quantize] Quantizing ONNX INT8 -> {int8_path}")
    quantize_to_int8(fp32_path, int8_path)

    # 4. Run numerical parity check on the held-out Test split
    df = pd.read_csv(config.DATASET_PATH)
    data = chronological_split_and_scale(df)
    parity = check_parity(model, fp32_path, int8_path, data.X_test, data.y_test)

    # Save parity report
    parity_path = config.ARTIFACTS_DIR / "parity.json"
    parity_path.write_text(json.dumps(parity, indent=2), encoding="utf-8")

    # Print clean comparison table
    sizes_kb = {
        "pytorch_fp32": pt_path.stat().st_size / 1024,
        "onnx_fp32": fp32_path.stat().st_size / 1024,
        "onnx_int8": int8_path.stat().st_size / 1024,
    }

    print("\n" + "=" * 84)
    print(
        f"{'Runtime':<14} | {'Size (KB)':>9} | {'Test AUC':>8} | "
        f"{'Max Diff':>10} | {'Mean Diff':>10} | {'Agree %':>8}"
    )
    print("-" * 84)
    for name, m in parity.items():
        print(
            f"{name:<14} | {sizes_kb[name]:>9.2f} | {m['roc_auc']:>8.4f} | "
            f"{m['max_abs_diff']:>10.6f} | {m['mean_abs_diff']:>10.6f} | "
            f"{m['agreement_pct']:>7.2f}%"
        )
    print("=" * 84)

    # Hard assertion: ONNX FP32 MUST match PyTorch FP32 within floating-point tolerance
    assert parity["onnx_fp32"]["max_abs_diff"] < 1e-5, "ONNX FP32 parity check failed!"
    print("[03_quantize] Parity check PASSED (ONNX FP32 max diff < 1e-5).")


if __name__ == "__main__":
    main()