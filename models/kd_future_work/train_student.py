#!/usr/bin/env python3
"""Train attention student with knowledge distillation."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import cv2
import numpy as np
from pathlib import Path
from models.student_model import AttentionStudent, count_parameters

class FaceCropDataset(Dataset):
    """Dataset for face crops with teacher soft labels."""
    def __init__(self, sessions, train=True):
        self.samples = []

        for session in sessions:
            session_dir = Path(f"face_crops/{session}")
            if not session_dir.exists():
                continue

            with open(session_dir / "metadata.json") as f:
                metadata = json.load(f)

            for item in metadata:
                self.samples.append({
                    "path": session_dir / item["filename"],
                    "ground_truth": item["ground_truth"],
                    "teacher_soft": item["teacher_soft_score"]
                })

        # Split by time blocks (session-level) to avoid leakage
        # s1, s2 = train; s3 = val
        if train:
            self.samples = [s for s in self.samples if "s1" in str(s["path"]) or "s2" in str(s["path"])]
        else:
            self.samples = [s for s in self.samples if "s3" in str(s["path"])]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = cv2.imread(str(sample["path"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW

        return {
            "image": torch.tensor(img, dtype=torch.float32),
            "ground_truth": torch.tensor(sample["ground_truth"], dtype=torch.float32),
            "teacher_soft": torch.tensor(sample["teacher_soft"], dtype=torch.float32)
        }

class DistillationLoss(nn.Module):
    """Knowledge distillation loss with temperature."""
    def __init__(self, temperature=3.0, alpha=0.7):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha  # Weight for soft loss
        self.hard_loss = nn.BCEWithLogitsLoss()

    def forward(self, student_logits, teacher_soft, hard_labels):
        # Hard loss (student vs ground truth)
        loss_hard = self.hard_loss(student_logits.squeeze(), hard_labels)

        # Soft loss (student vs teacher soft scores with temperature)
        student_soft = torch.sigmoid(student_logits.squeeze() / self.temperature)
        teacher_soft_temp = teacher_soft  # Already probability
        loss_soft = nn.functional.mse_loss(student_soft, teacher_soft_temp)

        return self.alpha * loss_soft + (1 - self.alpha) * loss_hard

def train_student(epochs=20, lr=0.001, batch_size=32):
    """Train student model with KD."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Datasets
    train_dataset = FaceCropDataset(["s1", "s2", "s3"], train=True)
    val_dataset = FaceCropDataset(["s1", "s2", "s3"], train=False)

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("No data found. Please run capture sessions first.")
        return

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Model
    model = AttentionStudent().to(device)
    params = count_parameters(model)
    print(f"Model parameters: {params:,}")

    # Loss & optimizer
    criterion = DistillationLoss(temperature=3.0, alpha=0.7)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            gt = batch["ground_truth"].to(device)
            teacher = batch["teacher_soft"].to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, teacher, gt)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validate
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                gt = batch["ground_truth"].to(device)
                teacher = batch["teacher_soft"].to(device)

                logits = model(images)
                loss = criterion(logits, teacher, gt)
                val_loss += loss.item()

                preds = (torch.sigmoid(logits.squeeze()) > 0.5).float()
                correct += (preds == gt).sum().item()
                total += len(gt)

        val_acc = correct / total if total > 0 else 0.0

        print(f"Epoch {epoch+1}/{epochs}: Train Loss={train_loss/len(train_loader):.4f}, "
              f"Val Loss={val_loss/len(val_loader):.4f}, Val Acc={val_acc*100:.1f}%")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "models/student_fp32.pth")
            print(f"  → Saved best model (acc={val_acc*100:.1f}%)")

    print(f"Training complete. Best val accuracy: {best_val_acc*100:.1f}%")

if __name__ == "__main__":
    train_student(epochs=20, lr=0.001, batch_size=32)
