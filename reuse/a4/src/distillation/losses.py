"""
Knowledge Distillation Loss Functions:
1. Soft-target knowledge distillation with temperature-based softmax.
2. Hard-label Cross-Entropy loss.
3. Feature-based distillation for intermediate representations with feature projection adapters.
4. Combined multi-task distillation loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureProjector(nn.Module):
    """
    Projection adapter to align student intermediate feature dimensions to teacher feature dimensions.
    Supports 1D flattened feature representations or 2D feature maps.
    """
    def __init__(self, in_features, out_features):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, out_features, bias=False),
            nn.BatchNorm1d(out_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.proj(x)


class DistillationLoss(nn.Module):
    """
    Unified Knowledge Distillation Loss Framework.
    Supports:
    - Hard cross-entropy loss on ground truth labels.
    - Soft-target KL divergence loss on teacher predictions scaled by temperature T.
    - Intermediate feature representation matching loss with projection.
    """
    def __init__(self, temperature=4.0, alpha=0.3, beta=0.5, gamma=0.2):
        """
        Args:
            temperature (float): Softmax temperature T for softening probability distributions.
            alpha (float): Weight for hard cross-entropy loss.
            beta (float): Weight for soft-target KL-divergence loss.
            gamma (float): Weight for intermediate feature matching loss.
        """
        super().__init__()
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)

        self.hard_criterion = nn.CrossEntropyLoss()
        self.kl_criterion = nn.KLDivLoss(reduction="batchmean")
        self.feature_criterion = nn.MSELoss()

    def forward(self, student_logits, teacher_logits, targets, student_feat=None, teacher_feat=None, projector=None):
        """
        Compute total distillation loss: L_total = alpha * L_hard + beta * L_soft + gamma * L_feat
        """
        # 1. Hard label loss
        loss_hard = self.hard_criterion(student_logits, targets)

        # 2. Soft target distillation loss
        # KLDiv expects log-probabilities for input and probabilities for target
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        loss_soft = self.kl_criterion(student_soft, teacher_soft) * (self.temperature ** 2)

        # 3. Intermediate feature-based distillation loss
        loss_feat = torch.tensor(0.0, device=student_logits.device)
        if student_feat is not None and teacher_feat is not None and self.gamma > 0:
            if projector is not None:
                student_proj = projector(student_feat)
            else:
                student_proj = student_feat
            loss_feat = self.feature_criterion(student_proj, teacher_feat)

        total_loss = self.alpha * loss_hard + self.beta * loss_soft + self.gamma * loss_feat

        return {
            "total_loss": total_loss,
            "loss_hard": loss_hard,
            "loss_soft": loss_soft,
            "loss_feat": loss_feat,
        }

