"""
Deliverable 3: Baseline Student Models Training Pipeline (CIFAR-100 without Distillation).
Trains MobileNetV2, SqueezeNet, and EfficientNet-Lite0 independently without teacher supervision.
Saves checkpoints to:
- checkpoints/baseline_mobilenet_v2.pt
- checkpoints/baseline_squeezenet.pt
- checkpoints/baseline_efficientnet_lite0.pt
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_student_model
from src.dataset import get_cifar100_loaders
from src.utils import get_device, count_parameters, get_model_size_mb, evaluate_accuracy
from src.distillation.trainer import train_student_baseline_epoch


STUDENTS = [
    ("mobilenet_v2", "checkpoints/baseline_mobilenet_v2.pt"),
    ("squeezenet", "checkpoints/baseline_squeezenet.pt"),
    ("efficientnet_lite0", "checkpoints/baseline_efficientnet_lite0.pt"),
]


def train_single_baseline(model_name, save_path, epochs, batch_size, lr, device, train_loader, test_loader, max_steps=None):
    print(f"\n{'='*70}")
    print(f"--> [Deliverable 3] Training Baseline Student: {model_name.upper()} (Without Distillation)")
    print(f"    Save Path: {save_path} | Epochs: {epochs} | LR: {lr}")
    print(f"{'='*70}\n")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model = get_student_model(model_name, num_classes=100)
    model.to(device)

    total_p, trainable_p = count_parameters(model)
    print(f"Total Parameters: {total_p:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        res = train_student_baseline_epoch(model, train_loader, optimizer, criterion, device=device, max_steps=max_steps)
        val_acc, correct, total = evaluate_accuracy(model, test_loader, device=device, max_batches=5)
        dt = time.time() - t0
        print(f"Epoch [{ep:2d}/{epochs:2d}] ({dt:.1f}s) | Train Loss: {res['train_loss']:.4f} | Train Acc: {res['train_acc']:.2f}% | Test Acc: {val_acc:.2f}%", flush=True)

    model.eval()
    model.to("cpu")
    torch.save(model.state_dict(), save_path)
    size_mb = get_model_size_mb(save_path)
    final_acc, correct, total = evaluate_accuracy(model, test_loader, device="cpu", max_batches=5)
    print(f"[Success] {model_name} baseline saved to {save_path} ({size_mb:.2f} MB, Acc: {final_acc:.2f}%)", flush=True)
    return final_acc, size_mb


def main():
    parser = argparse.ArgumentParser(description="Deliverable 3: Train Baseline Students Without KD")
    parser.add_argument("--model", type=str, default="all", choices=["all", "mobilenet_v2", "squeezenet", "efficientnet_lite0"])
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--max_steps", type=int, default=5, help="Max steps per epoch")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    device = get_device()
    train_loader, test_loader = get_cifar100_loaders(batch_size=args.batch_size)

    targets = STUDENTS if args.model == "all" else [item for item in STUDENTS if item[0] == args.model]

    results = {}
    for name, path in targets:
        acc, size = train_single_baseline(name, path, args.epochs, args.batch_size, args.lr, device, train_loader, test_loader, max_steps=args.max_steps)
        results[name] = {"accuracy": acc, "size_mb": size}

    print("\n" + "="*70)
    print("Baseline Training Summary (Without Distillation):")
    for name, metrics in results.items():
        print(f"  - {name:20s}: Accuracy = {metrics['accuracy']:.2f}%, Size = {metrics['size_mb']:.2f} MB")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
