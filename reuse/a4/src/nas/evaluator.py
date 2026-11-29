"""
Hardware-Aware Architecture Evaluator and Constraint Filter for NAS.
Measures:
- CPU inference latency (mean ms per sample)
- Model storage size (MB)
- Peak memory consumption (MB)
- Classification accuracy on CIFAR-10 validation set
- Rejects candidate architectures that violate predefined deployment constraints.
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from .generator import build_network_from_config
from src.utils import measure_cpu_inference, get_model_size_mb, evaluate_accuracy


class EdgeHardwareConstraints:
    """Predefined deployment constraints for resource-constrained edge devices."""
    def __init__(self, max_latency_ms=30.0, max_size_mb=8.0, max_params=2_500_000):
        self.max_latency_ms = max_latency_ms # Max allowed CPU inference latency per sample (ms)
        self.max_size_mb = max_size_mb       # Max allowed disk / model storage size (MB)
        self.max_params = max_params         # Max allowed parameters count

    def check_constraints(self, size_mb: float, latency_ms: float, total_params: int):
        violations = []
        if size_mb > self.max_size_mb:
            violations.append(f"Size {size_mb:.2f}MB > limit {self.max_size_mb:.2f}MB")
        if latency_ms > self.max_latency_ms:
            violations.append(f"Latency {latency_ms:.2f}ms > limit {self.max_latency_ms:.2f}ms")
        if total_params > self.max_params:
            violations.append(f"Params {total_params:,} > limit {self.max_params:,}")

        is_valid = len(violations) == 0
        return is_valid, violations


def evaluate_candidate_architecture(
    config: dict,
    train_loader,
    val_loader,
    constraints: EdgeHardwareConstraints = None,
    device: str = "cpu",
    fast_epochs: int = 1,
    lr: float = 1e-3,
):
    """
    Evaluates a candidate architecture:
    1. Instantiates architecture from config
    2. Measures model storage size, parameters, and CPU inference latency
    3. Rejects architectures violating edge hardware constraints
    4. Trains for fast proxy epochs on CIFAR-10
    5. Measures validation accuracy
    6. Computes hardware-aware composite fitness score
    """
    if constraints is None:
        constraints = EdgeHardwareConstraints()

    model = build_network_from_config(config, num_classes=10)
    total_params = sum(p.numel() for p in model.parameters())
    size_mb = get_model_size_mb(model)

    # Measure CPU performance on dummy sample
    res = config.get("input_resolution", 32)
    dummy_input = torch.randn(1, 3, res, res, device="cpu")
    cpu_metrics = measure_cpu_inference(model, dummy_input, warmup=5, runs=15)
    latency_sample_ms = cpu_metrics["latency_per_sample_ms"]
    peak_mem_mb = cpu_metrics["peak_memory_mb"]

    # 1. Hardware Constraint Filter
    is_valid, violations = constraints.check_constraints(size_mb, latency_sample_ms, total_params)

    if not is_valid:
        # Architecture rejected by edge constraint filter
        return {
            "status": "REJECTED",
            "rejection_reason": "; ".join(violations),
            "size_mb": size_mb,
            "latency_sample_ms": latency_sample_ms,
            "peak_memory_mb": peak_mem_mb,
            "total_params": total_params,
            "val_acc": 0.0,
            "fitness_score": -100.0,
        }

    # 2. Fast Proxy Training on CIFAR-10
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for epoch in range(fast_epochs):
        model.train()
        for step, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            # Fast proxy training limit to keep search fast and responsive
            if step >= 3:
                break

    # 3. Validation Accuracy
    val_acc, correct, total = evaluate_accuracy(model, val_loader, device=device, max_batches=5)

    # 4. Hardware-aware Composite Fitness Score
    # Maximizes accuracy while penalizing latency and storage footprint
    fitness = val_acc - (1.5 * latency_sample_ms) - (2.0 * size_mb)

    return {
        "status": "ACCEPTED",
        "rejection_reason": "None",
        "size_mb": size_mb,
        "latency_sample_ms": latency_sample_ms,
        "peak_memory_mb": peak_mem_mb,
        "total_params": total_params,
        "val_acc": val_acc,
        "fitness_score": fitness,
    }
