"""
Deliverable 10: CPU-based Inference using ONNX Runtime.
Loads exported ONNX models and benchmarks inference latency and throughput on CPU.
"""

import json
import os
import sys
import time
import argparse
import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import get_cifar100_loaders, get_cifar10_loaders


ONNX_MODELS = [
    ("Teacher ResNet-50", "onnx_models/teacher_resnet50.onnx", "cifar100"),
    ("Baseline MobileNetV2", "onnx_models/baseline_mobilenet_v2.onnx", "cifar100"),
    ("Distilled MobileNetV2", "onnx_models/distilled_mobilenet_v2.onnx", "cifar100"),
    ("Baseline SqueezeNet", "onnx_models/baseline_squeezenet.onnx", "cifar100"),
    ("Distilled SqueezeNet", "onnx_models/distilled_squeezenet.onnx", "cifar100"),
    ("Baseline EfficientNet-Lite0", "onnx_models/baseline_efficientnet_lite0.onnx", "cifar100"),
    ("Distilled EfficientNet-Lite0", "onnx_models/distilled_efficientnet_lite0.onnx", "cifar100"),
    ("NAS Discovered Model", "onnx_models/nas_best_model.onnx", "cifar10"),
]


def benchmark_onnx_cpu(onnx_path, batch_size=32, warmup=10, runs=30):
    if not os.path.exists(onnx_path):
        return None

    # Setup ONNX Runtime session on CPU
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = 4

    session = ort.InferenceSession(onnx_path, session_options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    dummy_input = np.random.randn(batch_size, 3, 32, 32).astype(np.float32)

    # Warmup
    for _ in range(warmup):
        _ = session.run(None, {input_name: dummy_input})

    # Benchmark
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: dummy_input})
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0) # ms

    batch_lat_ms = float(np.mean(latencies))
    sample_lat_ms = batch_lat_ms / batch_size
    throughput = (batch_size * 1000.0) / batch_lat_ms if batch_lat_ms > 0 else 0.0

    return {
        "batch_lat_ms": batch_lat_ms,
        "sample_lat_ms": sample_lat_ms,
        "throughput": throughput,
    }


def main():
    parser = argparse.ArgumentParser(description="Deliverable 10: Benchmark CPU Inference with ONNX Runtime")
    parser.add_argument("--batch_size", type=int, default=32, help="Inference batch size")
    parser.add_argument("--runs", type=int, default=5, help="Timing runs")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup runs")
    args = parser.parse_args()

    print("\n" + "="*70)
    print("--> [Deliverable 10] CPU Inference Benchmarking via ONNX Runtime")
    print(f"    Batch Size: {args.batch_size} | Timing Runs: {args.runs} (Warmup: {args.warmup})")
    print(f"    Execution Provider: ['CPUExecutionProvider']")
    print("="*70 + "\n")

    results = []
    for display_name, onnx_p, dataset in ONNX_MODELS:
        perf = benchmark_onnx_cpu(onnx_p, batch_size=args.batch_size, warmup=args.warmup, runs=args.runs)
        if perf is None:
            print(f"Skipping {display_name} (ONNX file {onnx_p} not found)")
            continue

        size_mb = os.path.getsize(onnx_p) / (1024 * 1024)
        print(f"Model: {display_name:28s} | Latency: {perf['sample_lat_ms']:5.2f} ms/sample | Throughput: {perf['throughput']:6.1f} samples/s | Size: {size_mb:5.2f} MB")
        results.append({
            "Model": display_name,
            "ONNX Size (MB)": round(size_mb, 2),
            "CPU Latency (ms/sample)": round(perf["sample_lat_ms"], 3),
            "Throughput (samples/s)": round(perf["throughput"], 1),
        })

    print("\n" + "="*70)
    print("ONNX Runtime CPU Inference Performance Verified.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

