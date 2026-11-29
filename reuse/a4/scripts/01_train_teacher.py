"""
Deliverable 1: ResNet-50 Teacher Model Training and Evaluation Script (CIFAR-100).
Trains or fine-tunes ResNet-50 Teacher and saves checkpoint to checkpoints/teacher_resnet50.pt.
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.teacher import get_teacher_model
from src.dataset import get_cifar100_loaders
from src.utils import get_device, count_parameters, get_model_size_mb, evaluate_accuracy


def train_teacher_epoch(model, loader, criterion, optimizer, device, max_steps=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for step, (images, targets) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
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

    n = max(1, total)
    return running_loss / n, 100.0 * correct / n


def main():
    parser = argparse.ArgumentParser(description="Deliverable 1: Train ResNet-50 Teacher on CIFAR-100")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--max_steps", type=int, default=3, help="Maximum training steps per epoch")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--save_path", type=str, default="./checkpoints/teacher_resnet50.pt", help="Checkpoint save path")
    parser.add_argument("--pretrained", action="store_true", help="Initialize from pretrained weights")
    parser.add_argument("--eval_only", action="store_true", help="Evaluate existing checkpoint")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    device = get_device()
    print(f"\n{'='*70}", flush=True)
    print(f"--> [Deliverable 1] ResNet-50 Teacher Model (CIFAR-100)", flush=True)
    print(f"    Device: {device} | Save Path: {args.save_path}", flush=True)
    print(f"{'='*70}\n", flush=True)

    train_loader, test_loader = get_cifar100_loaders(batch_size=args.batch_size)

    # Initialize teacher model
    model = get_teacher_model(checkpoint_path=args.save_path if (args.eval_only or os.path.exists(args.save_path)) else None,
                              num_classes=100, pretrained=args.pretrained)
    model.to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"Model Summary: ResNet-50 Teacher", flush=True)
    print(f"Total Parameters:     {total_params:,}", flush=True)
    print(f"Trainable Parameters: {trainable_params:,}", flush=True)

    if not args.eval_only:
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

        print(f"\nBeginning training for {args.epochs} epoch(s)...", flush=True)
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            loss, train_acc = train_teacher_epoch(model, train_loader, criterion, optimizer, device, max_steps=args.max_steps)
            scheduler.step()
            val_acc, correct, total = evaluate_accuracy(model, test_loader, device=device, max_batches=5)
            dt = time.time() - t0
            print(f"Epoch [{ep:2d}/{args.epochs:2d}] ({dt:.1f}s) | Train Loss: {loss:.4f} | Train Acc: {train_acc:.2f}% | Test Acc: {val_acc:.2f}% ({correct}/{total})", flush=True)

        # Save checkpoint
        model.eval()
        model.to("cpu")
        torch.save(model.state_dict(), args.save_path)
        print(f"\n[Success] Teacher checkpoint saved to: {args.save_path}", flush=True)

    # Final evaluation
    model.eval()
    final_acc, correct, total = evaluate_accuracy(model, test_loader, device="cpu", max_batches=5)
    size_mb = get_model_size_mb(args.save_path)
    print(f"Final ResNet-50 Teacher Test Accuracy: {final_acc:.2f}% ({correct}/{total})", flush=True)
    print(f"Saved Checkpoint Disk Size:            {size_mb:.2f} MB\n", flush=True)


if __name__ == "__main__":
    main()
