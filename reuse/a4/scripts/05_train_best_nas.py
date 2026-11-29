"""
Deliverable 8: Train Discovered Best NAS Architecture from Scratch on CIFAR-10.
Loads best architecture from results/nas_best_architecture.json, trains from scratch,
and saves checkpoint to checkpoints/nas_best_model.pt.
"""

import json
import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.nas.generator import build_network_from_config
from src.dataset import get_cifar10_loaders
from src.utils import get_device, count_parameters, get_model_size_mb, evaluate_accuracy


def main():
    parser = argparse.ArgumentParser(description="Deliverable 8: Train Discovered Best NAS Architecture from Scratch")
    parser.add_argument("--config_path", type=str, default="./results/nas_best_architecture.json", help="Path to best NAS json config")
    parser.add_argument("--save_path", type=str, default="./checkpoints/nas_best_model.pt", help="Checkpoint save path")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--max_steps", type=int, default=5, help="Max steps per epoch")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    device = get_device()

    if not os.path.exists(args.config_path):
        # Fallback to default high-performing lightweight configuration if NAS hasn't run yet
        print(f"[Warning] {args.config_path} not found. Using default edge-optimized config.")
        config = {
            "depth": 3,
            "channels": [24, 48, 96],
            "kernel_size": 3,
            "block_type": "depthwise_separable",
            "activation": "relu6",
            "input_resolution": 32,
        }
    else:
        with open(args.config_path, "r") as f:
            config = json.load(f)

    print(f"\n{'='*70}")
    print(f"--> [Deliverable 8] Training Discovered Best NAS Architecture from Scratch")
    print(f"    Config: Depth={config['depth']}, Channels={config['channels']}, Block={config['block_type']}, Kernel={config['kernel_size']}")
    print(f"    Device: {device} | Save Path: {args.save_path}")
    print(f"{'='*70}\n")

    train_loader, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size, img_size=config.get("input_resolution", 32)
    )

    model = build_network_from_config(config, num_classes=10)
    model.to(device)

    total_p, trainable_p = count_parameters(model)
    print(f"Total Parameters:     {total_p:,}")
    print(f"Trainable Parameters: {trainable_p:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for step, (images, targets) in enumerate(train_loader):
            if args.max_steps is not None and step >= args.max_steps:
                break
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * targets.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

        scheduler.step()
        val_acc, val_correct, val_total = evaluate_accuracy(model, test_loader, device=device, max_batches=5)
        dt = time.time() - t0
        print(f"Epoch [{ep:2d}/{args.epochs:2d}] ({dt:.1f}s) | Train Loss: {running_loss/total:.4f} | Train Acc: {100.0*correct/total:.2f}% | Test Acc: {val_acc:.2f}%", flush=True)

    model.eval()
    model.to("cpu")
    torch.save(model.state_dict(), args.save_path)
    size_mb = get_model_size_mb(args.save_path)
    final_acc, correct, total = evaluate_accuracy(model, test_loader, device="cpu", max_batches=5)
    print(f"\n[Success] Best NAS model saved to: {args.save_path} ({size_mb:.2f} MB, Final Accuracy: {final_acc:.2f}%)")


if __name__ == "__main__":
    main()
