"""
Deliverable 4: Knowledge Distillation Training Pipeline for Student Architectures (CIFAR-100).
Transfers representations from ResNet-50 Teacher to MobileNetV2, SqueezeNet, and EfficientNet-Lite0 using:
- Soft-target knowledge distillation with temperature T
- Hard-label cross-entropy loss
- Intermediate feature representation matching loss with feature projection
Saves checkpoints to:
- checkpoints/distilled_mobilenet_v2.pt
- checkpoints/distilled_squeezenet.pt
- checkpoints/distilled_efficientnet_lite0.pt
"""

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import get_teacher_model, get_student_model
from src.dataset import get_cifar100_loaders
from src.utils import get_device, count_parameters, get_model_size_mb, evaluate_accuracy
from src.distillation import DistillationLoss, FeatureProjector, train_distillation_epoch


DISTILL_TARGETS = [
    ("mobilenet_v2", "checkpoints/distilled_mobilenet_v2.pt"),
    ("squeezenet", "checkpoints/distilled_squeezenet.pt"),
    ("efficientnet_lite0", "checkpoints/distilled_efficientnet_lite0.pt"),
]


def train_single_distilled_student(
    model_name,
    save_path,
    teacher,
    epochs,
    batch_size,
    lr,
    temperature,
    alpha,
    beta,
    gamma,
    device,
    train_loader,
    test_loader,
    max_steps=None,
):
    print(f"\n{'='*70}")
    print(f"--> [Deliverable 4] Distilling Teacher Knowledge into Student: {model_name.upper()}")
    print(f"    Temperature T: {temperature} | Alpha (Hard): {alpha} | Beta (Soft): {beta} | Gamma (Feat): {gamma}")
    print(f"    Save Path: {save_path} | Epochs: {epochs} | LR: {lr}")
    print(f"{'='*70}\n")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    student = get_student_model(model_name, num_classes=100)
    student.to(device)

    # Setup feature projection adapter if feature distillation is active
    projector = None
    if gamma > 0:
        teacher_feat_dim = teacher.feature_dim # 2048
        student_feat_dim = student.feature_dim # e.g. 1280 or 512
        projector = FeatureProjector(student_feat_dim, teacher_feat_dim).to(device)
        print(f"[Feature KD] Projector initialized: {student_feat_dim} -> {teacher_feat_dim}")

    loss_fn = DistillationLoss(temperature=temperature, alpha=alpha, beta=beta, gamma=gamma)

    # Optimizer optimizes student parameters and projector parameters
    trainable_params = list(student.parameters())
    if projector is not None:
        trainable_params += list(projector.parameters())
    optimizer = optim.Adam(trainable_params, lr=lr, weight_decay=1e-4)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        metrics = train_distillation_epoch(
            student=student,
            teacher=teacher,
            train_loader=train_loader,
            optimizer=optimizer,
            distill_loss_fn=loss_fn,
            projector=projector,
            device=device,
            max_steps=max_steps,
        )
        val_acc, correct, total = evaluate_accuracy(student, test_loader, device=device, max_batches=5)
        dt = time.time() - t0
        print(
            f"Epoch [{ep:2d}/{epochs:2d}] ({dt:.1f}s) | "
            f"Total Loss: {metrics['train_loss']:.4f} (Hard: {metrics['loss_hard']:.3f}, Soft: {metrics['loss_soft']:.3f}, Feat: {metrics['loss_feat']:.3f}) | "
            f"Train Acc: {metrics['train_acc']:.2f}% | Test Acc: {val_acc:.2f}%",
            flush=True,
        )

    # Save distilled student checkpoint
    student.eval()
    student.to("cpu")
    torch.save(student.state_dict(), save_path)
    size_mb = get_model_size_mb(save_path)
    final_acc, correct, total = evaluate_accuracy(student, test_loader, device="cpu", max_batches=5)
    print(f"[Success] Distilled {model_name} saved to {save_path} ({size_mb:.2f} MB, Acc: {final_acc:.2f}%)", flush=True)
    return final_acc, size_mb


def main():
    parser = argparse.ArgumentParser(description="Deliverable 4: Train Students using Knowledge Distillation")
    parser.add_argument("--model", type=str, default="all", choices=["all", "mobilenet_v2", "squeezenet", "efficientnet_lite0"])
    parser.add_argument("--teacher_checkpoint", type=str, default="./checkpoints/teacher_resnet50.pt", help="Teacher checkpoint path")
    parser.add_argument("--epochs", type=int, default=1, help="Number of distillation training epochs")
    parser.add_argument("--max_steps", type=int, default=5, help="Max steps per epoch")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--temperature", type=float, default=4.0, help="Softmax temperature T")
    parser.add_argument("--alpha", type=float, default=0.3, help="Weight for hard label loss")
    parser.add_argument("--beta", type=float, default=0.5, help="Weight for soft KD loss")
    parser.add_argument("--gamma", type=float, default=0.2, help="Weight for feature distillation loss")
    args = parser.parse_args()

    device = get_device()
    train_loader, test_loader = get_cifar100_loaders(batch_size=args.batch_size)

    # Load frozen teacher model
    teacher = get_teacher_model(checkpoint_path=args.teacher_checkpoint if os.path.exists(args.teacher_checkpoint) else None,
                                num_classes=100)
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    targets = DISTILL_TARGETS if args.model == "all" else [item for item in DISTILL_TARGETS if item[0] == args.model]

    results = {}
    for name, path in targets:
        acc, size = train_single_distilled_student(
            model_name=name,
            save_path=path,
            teacher=teacher,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            temperature=args.temperature,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            device=device,
            train_loader=train_loader,
            test_loader=test_loader,
            max_steps=args.max_steps,
        )
        results[name] = {"accuracy": acc, "size_mb": size}

    print("\n" + "="*70)
    print("Knowledge Distillation Training Summary:")
    for name, metrics in results.items():
        print(f"  - Distilled {name:20s}: Accuracy = {metrics['accuracy']:.2f}%, Size = {metrics['size_mb']:.2f} MB")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
