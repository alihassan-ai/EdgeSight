#!/usr/bin/env python3
"""Evaluate all model variants."""
import torch
import onnxruntime as ort
import numpy as np
import time
import csv
from pathlib import Path
from models.student_model import AttentionStudent, count_parameters
from models.train_student import FaceCropDataset
from torch.utils.data import DataLoader

def get_model_size_mb(path):
    """Get model file size in MB."""
    if Path(path).exists():
        return Path(path).stat().st_size / 1024 / 1024
    return 0.0

def eval_pytorch_model(model_path, model_name, val_loader, device):
    """Evaluate PyTorch model."""
    model = AttentionStudent().to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except:
        print(f"Failed to load {model_path}")
        return None

    model.eval()

    correct_gt = 0
    correct_teacher = 0
    total = 0
    latencies = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            gt = batch["ground_truth"].to(device)
            teacher = batch["teacher_soft"].to(device)

            start = time.time()
            logits = model(images)
            latencies.append((time.time() - start) * 1000 / len(images))  # ms per sample

            preds = (torch.sigmoid(logits.squeeze()) > 0.5).float()
            teacher_preds = (teacher > 0.5).float()

            correct_gt += (preds == gt).sum().item()
            correct_teacher += (preds == teacher_preds).sum().item()
            total += len(gt)

    acc_gt = correct_gt / total if total > 0 else 0.0
    acc_teacher = correct_teacher / total if total > 0 else 0.0
    avg_latency = np.mean(latencies) if latencies else 0.0
    params = count_parameters(model)
    size_mb = get_model_size_mb(model_path)

    return {
        "model": model_name,
        "accuracy_vs_gt": acc_gt,
        "accuracy_vs_teacher": acc_teacher,
        "params": params,
        "size_mb": size_mb,
        "latency_ms": avg_latency
    }

def eval_onnx_model(onnx_path, model_name, val_loader):
    """Evaluate ONNX model."""
    if not Path(onnx_path).exists():
        print(f"ONNX model {onnx_path} not found")
        return None

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    correct_gt = 0
    correct_teacher = 0
    total = 0
    latencies = []

    for batch in val_loader:
        images = batch["image"].numpy()
        gt = batch["ground_truth"].numpy()
        teacher = batch["teacher_soft"].numpy()

        start = time.time()
        # Run inference one sample at a time for ONNX
        batch_outputs = []
        for i in range(len(images)):
            outputs = session.run(None, {"input": images[i:i+1]})
            batch_outputs.append(outputs[0][0])
        latencies.append((time.time() - start) * 1000 / len(images))

        logits = np.array(batch_outputs).squeeze()
        preds = (1.0 / (1.0 + np.exp(-logits)) > 0.5).astype(float)
        teacher_preds = (teacher > 0.5).astype(float)

        correct_gt += (preds == gt).sum()
        correct_teacher += (preds == teacher_preds).sum()
        total += len(gt)

    acc_gt = correct_gt / total if total > 0 else 0.0
    acc_teacher = correct_teacher / total if total > 0 else 0.0
    avg_latency = np.mean(latencies) if latencies else 0.0
    size_mb = get_model_size_mb(onnx_path)

    return {
        "model": model_name,
        "accuracy_vs_gt": acc_gt,
        "accuracy_vs_teacher": acc_teacher,
        "params": "N/A",
        "size_mb": size_mb,
        "latency_ms": avg_latency
    }

def evaluate_all():
    """Evaluate teacher + all student variants."""
    device = torch.device("cpu")

    # Val dataset
    val_dataset = FaceCropDataset(["s1", "s2", "s3"], train=False)
    if len(val_dataset) == 0:
        print("No validation data")
        return

    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    results = []

    # Teacher baseline (compute from metadata)
    correct_teacher = sum(1 for d in val_dataset.samples if
                         (d["teacher_soft"] > 0.5) == d["ground_truth"])
    teacher_acc = correct_teacher / len(val_dataset)
    results.append({
        "model": "Teacher (MediaPipe)",
        "accuracy_vs_gt": teacher_acc,
        "accuracy_vs_teacher": 1.0,
        "params": "N/A",
        "size_mb": "N/A",
        "latency_ms": "~50"  # Approximate from MediaPipe
    })

    # PyTorch models
    pytorch_models = [
        ("models/student_fp32.pth", "Student FP32"),
        ("models/student_pruned.pth", "Student Pruned"),
    ]

    for path, name in pytorch_models:
        result = eval_pytorch_model(path, name, val_loader, device)
        if result:
            results.append(result)

    # ONNX models
    onnx_models = [
        ("models/onnx/student_fp32.onnx", "Student FP32 ONNX"),
        ("models/onnx/student_pruned.onnx", "Student Pruned ONNX"),
    ]

    for path, name in onnx_models:
        result = eval_onnx_model(path, name, val_loader)
        if result:
            results.append(result)

    # Save
    if results:
        with open("results/student_eval.csv", "w", newline='') as f:
            fieldnames = ["model", "accuracy_vs_gt", "accuracy_vs_teacher", "params", "size_mb", "latency_ms"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        print("\nEvaluation Results:")
        for r in results:
            acc_gt = f"{r['accuracy_vs_gt']*100:.1f}" if isinstance(r['accuracy_vs_gt'], float) else str(r['accuracy_vs_gt'])
            acc_t = f"{r['accuracy_vs_teacher']*100:.1f}" if isinstance(r['accuracy_vs_teacher'], float) else str(r['accuracy_vs_teacher'])
            size = f"{r['size_mb']:.2f}" if isinstance(r['size_mb'], float) else str(r['size_mb'])
            lat = f"{r['latency_ms']:.2f}" if isinstance(r['latency_ms'], float) else str(r['latency_ms'])
            print(f"{r['model']:25s} Acc(GT)={acc_gt}% Acc(T)={acc_t}% "
                  f"Params={r['params']} Size={size}MB Latency={lat}ms")

        print("\nSaved to results/student_eval.csv")

if __name__ == "__main__":
    evaluate_all()
