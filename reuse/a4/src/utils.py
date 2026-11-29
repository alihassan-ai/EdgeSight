"""
System Profiling, Device Management, Parameter Counting, Latency, and Memory Metrics.
"""

import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np


def get_device():
    """Returns the best available compute device (MPS on macOS, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        try:
            # Quick check if MPS works properly
            t = torch.ones(1, device="mps")
            return torch.device("mps")
        except Exception:
            return torch.device("cpu")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model):
    """Count total and trainable parameters of a PyTorch model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def get_model_size_mb(filepath_or_model):
    """Calculates disk size in MB from saved checkpoint or estimated state dict."""
    if isinstance(filepath_or_model, str):
        if os.path.exists(filepath_or_model):
            return os.path.getsize(filepath_or_model) / (1024 * 1024)
        return 0.0
    elif isinstance(filepath_or_model, nn.Module):
        param_size = 0
        for param in filepath_or_model.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in filepath_or_model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        size_all_mb = (param_size + buffer_size) / 1024**2
        return size_all_mb
    return 0.0


def measure_cpu_inference(model, input_tensor, warmup=10, runs=30):
    """
    Accurately measures CPU inference latency and peak memory on host CPU.
    Returns:
        latency_ms_per_sample: float
        throughput: float (samples/sec)
        peak_memory_mb: float
    """
    model.eval()
    model.to("cpu")
    input_tensor = input_tensor.to("cpu")
    batch_size = input_tensor.size(0)

    # Warmup runs
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)

    # Measure latency
    latencies = []
    with torch.no_grad():
        for _ in range(runs):
            t_start = time.perf_counter()
            _ = model(input_tensor)
            t_end = time.perf_counter()
            latencies.append((t_end - t_start) * 1000.0) # ms

    mean_batch_latency_ms = float(np.mean(latencies))
    latency_per_sample_ms = mean_batch_latency_ms / batch_size
    throughput = (batch_size * 1000.0) / mean_batch_latency_ms if mean_batch_latency_ms > 0 else 0.0

    # Memory measurement using resource module where supported
    peak_memory_mb = 0.0
    try:
        import resource
        # getrusage returns maxrss in bytes on macOS, in KB on Linux
        rusage = resource.getrusage(resource.RUSAGE_SELF)
        if sys.platform == "darwin":
            peak_memory_mb = rusage.ru_maxrss / (1024 * 1024)
        else:
            peak_memory_mb = rusage.ru_maxrss / 1024
    except Exception:
        peak_memory_mb = get_model_size_mb(model)

    return {
        "batch_latency_ms": mean_batch_latency_ms,
        "latency_per_sample_ms": latency_per_sample_ms,
        "throughput_samples_per_sec": throughput,
        "peak_memory_mb": peak_memory_mb,
    }


def evaluate_accuracy(model, data_loader, device=None, max_batches=None):
    """Evaluates top-1 classification accuracy on a dataset."""
    if device is None:
        device = "cpu"
    model.eval()
    model.to(device)

    correct = 0
    total = 0

    with torch.no_grad():
        for step, (images, targets) in enumerate(data_loader):
            if max_batches is not None and step >= max_batches:
                break
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    acc = (100.0 * correct / total) if total > 0 else 0.0
    return acc, correct, total
