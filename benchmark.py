"""
- Benchmarks 1,000 single sample (batch_size=1) CPU predictions across:
    1. PyTorch FP32  (eager mode, torch.no_grad)
    2. ONNX FP32     (ONNX Runtime CPUExecutionProvider)
    3. ONNX INT8     (ONNX Runtime dynamic quantized INT8)
- Reports Mean, P50 (median), P95, and P99 latency in microseconds (us) and
milliseconds (ms), plus speedup vs PyTorch, and saves artifacts/benchmark.json.
"""

import json
import time

import numpy as np
import pandas as pd
import torch

import config
from inference.engine import ONNXDirectionEngine
from modeling.mlp_model import DirectionMLP
from modeling.split import chronological_split_and_scale

N_WARMUP = 100
N_RUNS = 1_000


def summarize_latencies(latencies_us: list[float]) -> dict[str, float]:
    """Computes Mean, P50, P95, and P99 latency in microseconds."""
    arr = np.array(latencies_us, dtype=np.float64)
    return {
        "mean_us": float(np.mean(arr)),
        "p50_us": float(np.percentile(arr, 50)),
        "p95_us": float(np.percentile(arr, 95)),
        "p99_us": float(np.percentile(arr, 99)),
    }


def benchmark_pytorch(model: DirectionMLP, samples: np.ndarray) -> dict[str, float]:
    """Times 1,000 single-sample PyTorch CPU predictions (with warmup)."""
    # Pin PyTorch to 1 thread too for a fair apples-to-apples CPU comparison
    torch.set_num_threads(1)
    model.eval()

    # Pre-convert to tensors so we measure model inference, not NumPy->Tensor overhead
    tensors = [torch.from_numpy(samples[i : i + 1]) for i in range(N_RUNS)]

    with torch.no_grad():
        for i in range(N_WARMUP):
            _ = torch.sigmoid(model(tensors[i % N_RUNS]))

        latencies_us: list[float] = []
        for i in range(N_RUNS):
            t0 = time.perf_counter()
            _ = torch.sigmoid(model(tensors[i]))
            t1 = time.perf_counter()
            latencies_us.append((t1 - t0) * 1e6)

    return summarize_latencies(latencies_us)


def benchmark_onnx(engine: ONNXDirectionEngine, samples: np.ndarray) -> dict[str, float]:
    """Times 1,000 single-sample ONNX Runtime CPU predictions (with warmup)."""
    slices = [samples[i : i + 1] for i in range(N_RUNS)]

    for i in range(N_WARMUP):
        _ = engine.predict_scaled(slices[i % N_RUNS])

    latencies_us: list[float] = []
    for i in range(N_RUNS):
        t0 = time.perf_counter()
        _ = engine.predict_scaled(slices[i])
        t1 = time.perf_counter()
        latencies_us.append((t1 - t0) * 1e6)

    return summarize_latencies(latencies_us)


def main() -> None:
    pt_path = config.ARTIFACTS_DIR / "mlp.pt"
    scaler_path = config.ARTIFACTS_DIR / "scaler.json"
    fp32_path = config.ARTIFACTS_DIR / "mlp_fp32.onnx"
    int8_path = config.ARTIFACTS_DIR / "mlp_int8.onnx"

    # Load 1,000 real scaled samples from the held-out Test split
    df = pd.read_csv(config.DATASET_PATH)
    data = chronological_split_and_scale(df)
    test_samples = data.X_test[:N_RUNS].astype(np.float32)

    # 1. PyTorch FP32
    pt_model = DirectionMLP(input_dim=len(config.FEATURE_COLS))
    pt_model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    pt_stats = benchmark_pytorch(pt_model, test_samples)

    # 2. ONNX FP32
    fp32_engine = ONNXDirectionEngine(fp32_path, scaler_path)
    fp32_stats = benchmark_onnx(fp32_engine, test_samples)

    # 3. ONNX INT8
    int8_engine = ONNXDirectionEngine(int8_path, scaler_path)
    int8_stats = benchmark_onnx(int8_engine, test_samples)

    results = {
        "n_runs": N_RUNS,
        "pytorch_fp32": pt_stats,
        "onnx_fp32": fp32_stats,
        "onnx_int8": int8_stats,
    }
    bench_path = config.ARTIFACTS_DIR / "benchmark.json"
    bench_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    base_mean = pt_stats["mean_us"]
    print(f"\nCPU Single-Sample Latency Benchmark ({N_RUNS:,} runs, {N_WARMUP} warmup)")
    print("=" * 84)
    print(
        f"{'Runtime':<14} | {'Mean (us)':>10} | {'P50 (us)':>10} | "
        f"{'P95 (us)':>10} | {'P99 (us)':>10} | {'Speedup':>9}"
    )
    print("-" * 84)
    for name in ("pytorch_fp32", "onnx_fp32", "onnx_int8"):
        s = results[name]
        speedup = base_mean / s["mean_us"]
        print(
            f"{name:<14} | {s['mean_us']:>10.1f} | {s['p50_us']:>10.1f} | "
            f"{s['p95_us']:>10.1f} | {s['p99_us']:>10.1f} | {speedup:>8.2f}x"
        )
    print("=" * 84)
    print(f"[04_benchmark] Saved benchmark report to: {bench_path}")


if __name__ == "__main__":
    main()