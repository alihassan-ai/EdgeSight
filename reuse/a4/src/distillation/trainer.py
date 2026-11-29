"""
Distillation Trainer Pipeline for Lightweight Students.
Handles joint student-teacher forward pass, feature extraction, backward propagation, and evaluation.
"""

import time
import torch
import torch.nn as nn
from src.utils import evaluate_accuracy
from .losses import DistillationLoss, FeatureProjector


def train_distillation_epoch(
    student,
    teacher,
    train_loader,
    optimizer,
    distill_loss_fn,
    projector=None,
    device="cpu",
    max_steps=None,
):
    student.train()
    teacher.eval() # Teacher remains frozen
    if projector is not None:
        projector.train()

    total_loss_accum = 0.0
    hard_loss_accum = 0.0
    soft_loss_accum = 0.0
    feat_loss_accum = 0.0
    correct = 0
    total = 0

    use_features = (distill_loss_fn.gamma > 0 and projector is not None)

    for step, (images, targets) in enumerate(train_loader):
        if max_steps is not None and step >= max_steps:
            break
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        # Forward passes
        if use_features:
            student_logits, student_feat = student(images, return_features=True)
            with torch.no_grad():
                teacher_logits, teacher_feat = teacher(images, return_features=True)
        else:
            student_logits = student(images)
            student_feat = None
            teacher_feat = None
            with torch.no_grad():
                teacher_logits = teacher(images)

        # Compute distillation loss components
        loss_dict = distill_loss_fn(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            targets=targets,
            student_feat=student_feat,
            teacher_feat=teacher_feat,
            projector=projector,
        )

        loss = loss_dict["total_loss"]
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss_accum += loss.item() * batch_size
        hard_loss_accum += loss_dict["loss_hard"].item() * batch_size
        soft_loss_accum += loss_dict["loss_soft"].item() * batch_size
        feat_loss_accum += loss_dict["loss_feat"].item() * batch_size

        preds = student_logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    n = max(1, total)
    return {
        "train_loss": total_loss_accum / n,
        "loss_hard": hard_loss_accum / n,
        "loss_soft": soft_loss_accum / n,
        "loss_feat": feat_loss_accum / n,
        "train_acc": 100.0 * correct / n,
    }


def train_student_baseline_epoch(student, train_loader, optimizer, criterion, device="cpu", max_steps=None):
    """Standard supervised baseline training epoch without teacher guidance."""
    student.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for step, (images, targets) in enumerate(train_loader):
        if max_steps is not None and step >= max_steps:
            break
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = student(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * targets.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

    n = max(1, total)
    return {
        "train_loss": running_loss / n,
        "train_acc": 100.0 * correct / n,
    }
