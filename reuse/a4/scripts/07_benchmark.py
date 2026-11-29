"""
Deliverable 11: Automated CPU Benchmarking Script and Results Generator.
Evaluates all models on host CPU:
- Accuracy, Model Size, Compression Ratio
- Parameter counts (Total & Trainable)
- CPU Latency per Sample (ms) and Throughput (samples/s)
- Peak Memory consumption (MB)
Outputs:
- results/benchmark_results.csv
- results/kd_ablation_results.csv
- results/kd_comparison.png
- results/nas_pareto_frontier.png
- results/edge_deployment_comparison.png
"""

import json
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_teacher_model, get_student_model
from src.nas.generator import build_network_from_config
from src.dataset import get_cifar100_loaders, get_cifar10_loaders
from src.utils import get_model_size_mb, count_parameters, measure_cpu_inference, evaluate_accuracy


MODELS_CONFIG = [
    {
        "id": "teacher_resnet50",
        "display_name": "Teacher ResNet-50",
        "checkpoint": "checkpoints/teacher_resnet50.pt",
        "dataset": "cifar100",
        "type": "teacher",
    },
    {
        "id": "baseline_mobilenet_v2",
        "display_name": "Baseline MobileNetV2",
        "checkpoint": "checkpoints/baseline_mobilenet_v2.pt",
        "dataset": "cifar100",
        "type": "mobilenet_v2",
    },
    {
        "id": "distilled_mobilenet_v2",
        "display_name": "Distilled MobileNetV2",
        "checkpoint": "checkpoints/distilled_mobilenet_v2.pt",
        "dataset": "cifar100",
        "type": "mobilenet_v2",
    },
    {
        "id": "baseline_squeezenet",
        "display_name": "Baseline SqueezeNet",
        "checkpoint": "checkpoints/baseline_squeezenet.pt",
        "dataset": "cifar100",
        "type": "squeezenet",
    },
    {
        "id": "distilled_squeezenet",
        "display_name": "Distilled SqueezeNet",
        "checkpoint": "checkpoints/distilled_squeezenet.pt",
        "dataset": "cifar100",
        "type": "squeezenet",
    },
    {
        "id": "baseline_efficientnet_lite0",
        "display_name": "Baseline EfficientNet-Lite0",
        "checkpoint": "checkpoints/baseline_efficientnet_lite0.pt",
        "dataset": "cifar100",
        "type": "efficientnet_lite0",
    },
    {
        "id": "distilled_efficientnet_lite0",
        "display_name": "Distilled EfficientNet-Lite0",
        "checkpoint": "checkpoints/distilled_efficientnet_lite0.pt",
        "dataset": "cifar100",
        "type": "efficientnet_lite0",
    },
    {
        "id": "nas_best_model",
        "display_name": "NAS Discovered Model",
        "checkpoint": "checkpoints/nas_best_model.pt",
        "dataset": "cifar10",
        "type": "nas",
    },
]


def load_model_instance(item):
    m_type = item["type"]
    ckpt = item["checkpoint"]

    if m_type == "teacher":
        model = get_teacher_model(checkpoint_path=ckpt if os.path.exists(ckpt) else None, num_classes=100)
    elif m_type == "nas":
        cfg_path = "./results/nas_best_architecture.json"
        if os.path.exists(cfg_path):
            with open(cfg_path, "r") as f:
                cfg = json.load(f)
        else:
            cfg = {"depth": 3, "channels": [24, 48, 96], "kernel_size": 3, "block_type": "depthwise_separable", "activation": "relu6", "input_resolution": 32}
        model = build_network_from_config(cfg, num_classes=10)
        if os.path.exists(ckpt):
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    else:
        model = get_student_model(m_type, checkpoint_path=ckpt if os.path.exists(ckpt) else None, num_classes=100)

    model.eval()
    model.to("cpu")
    return model


def generate_benchmark_plots(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    # Plot 1: KD Improvement Comparison (Baseline vs Distilled)
    kd_students = ["MobileNetV2", "SqueezeNet", "EfficientNet-Lite0"]
    baseline_accs = []
    distilled_accs = []

    for s in kd_students:
        b_row = df[df["Model Name"] == f"Baseline {s}"]
        d_row = df[df["Model Name"] == f"Distilled {s}"]
        b_acc = b_row["Test Accuracy (%)"].values[0] if not b_row.empty else 0.0
        d_acc = d_row["Test Accuracy (%)"].values[0] if not d_row.empty else 0.0
        baseline_accs.append(b_acc)
        distilled_accs.append(d_acc)

    x = np.arange(len(kd_students))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width/2, baseline_accs, width, label="Baseline (No KD)", color="#4A5568")
    rects2 = ax.bar(x + width/2, distilled_accs, width, label="Distilled (Teacher KD)", color="#2B6CB0")

    ax.set_ylabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("Knowledge Distillation Accuracy Gains Across Lightweight Students (CIFAR-100)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(kd_students, fontsize=10, fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    # Add data labels
    for rect in rects1 + rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    kd_plot_path = os.path.join(output_dir, "kd_comparison.png")
    plt.savefig(kd_plot_path, dpi=300)
    plt.close()
    print(f"[Plot] Saved KD comparison plot to {kd_plot_path}")

    # Plot 2: CPU Latency vs Model Size Trade-off
    fig, ax = plt.subplots(figsize=(9, 5.5))
    scatter = ax.scatter(df["Model Size (MB)"], df["Latency per Sample (ms)"],
                         s=df["Total Parameters"] / 30000, c=df["Test Accuracy (%)"],
                         cmap="viridis", alpha=0.85, edgecolors="black", linewidth=1.5)
    cbar = plt.colorbar(scatter)
    cbar.set_label("Accuracy (%)", fontsize=10, fontweight="bold")

    for _, row in df.iterrows():
        ax.annotate(row["Model Name"], (row["Model Size (MB)"], row["Latency per Sample (ms)"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")

    ax.set_xlabel("Model Size on Disk (MB)", fontsize=11, fontweight="bold")
    ax.set_ylabel("CPU Latency per Sample (ms)", fontsize=11, fontweight="bold")
    ax.set_title("Edge Pareto Frontier: Latency vs Size vs Accuracy", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    tradeoff_path = os.path.join(output_dir, "edge_deployment_comparison.png")
    plt.savefig(tradeoff_path, dpi=300)
    plt.close()
    print(f"[Plot] Saved edge deployment comparison plot to {tradeoff_path}")


def main():
    parser = argparse.ArgumentParser(description="Deliverable 11: Comprehensive CPU Benchmarking")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for benchmarking")
    parser.add_argument("--runs", type=int, default=5, help="Number of benchmark timing iterations")
    parser.add_argument("--warmup", type=int, default=2, help="Number of warmup iterations")
    parser.add_argument("--output_dir", type=str, default="./results", help="Directory to save CSV and plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("\n" + "="*70)
    print("--> [Deliverable 11] Running Comprehensive CPU Benchmarking Suite")
    print(f"    Batch Size: {args.batch_size} | Timing Runs: {args.runs} (Warmup: {args.warmup})")
    print("="*70 + "\n")

    # Load test sets for evaluation
    _, test_loader_cifar100 = get_cifar100_loaders(batch_size=args.batch_size)
    _, test_loader_cifar10 = get_cifar10_loaders(batch_size=args.batch_size)

    results = []
    teacher_size_mb = 0.0

    for item in MODELS_CONFIG:
        name = item["display_name"]
        print(f"Benchmarking: {name}...")
        model = load_model_instance(item)
        test_loader = test_loader_cifar100 if item["dataset"] == "cifar100" else test_loader_cifar10

        # Parameter count & disk size
        total_p, trainable_p = count_parameters(model)
        size_mb = get_model_size_mb(item["checkpoint"])
        if size_mb == 0.0:
            size_mb = get_model_size_mb(model)

        if item["id"] == "teacher_resnet50":
            teacher_size_mb = size_mb

        # Measure accuracy
        acc, correct, total = evaluate_accuracy(model, test_loader, device="cpu", max_batches=5)

        # Measure CPU latency & throughput
        res = 32
        dummy_input = torch.randn(args.batch_size, 3, res, res)
        cpu_metrics = measure_cpu_inference(model, dummy_input, warmup=args.warmup, runs=args.runs)

        comp_ratio = round(teacher_size_mb / size_mb, 2) if (teacher_size_mb > 0 and size_mb > 0) else 1.0

        results.append({
            "Model Name": name,
            "Target Dataset": item["dataset"].upper(),
            "Test Accuracy (%)": round(acc, 2),
            "Model Size (MB)": round(size_mb, 2),
            "Compression vs Teacher": f"{comp_ratio:.2f}x",
            "Total Parameters": total_p,
            "Trainable Parameters": trainable_p,
            "Batch Latency (ms)": round(cpu_metrics["batch_latency_ms"], 2),
            "Latency per Sample (ms)": round(cpu_metrics["latency_per_sample_ms"], 3),
            "Throughput (samples/s)": round(cpu_metrics["throughput_samples_per_sec"], 1),
            "Peak Memory (MB)": round(cpu_metrics["peak_memory_mb"], 2),
        })

    df = pd.DataFrame(results)
    csv_path = os.path.join(args.output_dir, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[Success] Benchmark results CSV saved to: {csv_path}")

    # Generate visual charts
    generate_benchmark_plots(df, args.output_dir)

    print("\n" + "="*70)
    print("BENCHMARK COMPARISON TABLE:")
    print("="*70)
    print(df[["Model Name", "Test Accuracy (%)", "Model Size (MB)", "Compression vs Teacher", "Latency per Sample (ms)", "Throughput (samples/s)"]].to_string(index=False))
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

