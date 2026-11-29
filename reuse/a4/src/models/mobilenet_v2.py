"""
MobileNetV2 Student Model Architecture for CIFAR-100.
Lightweight architecture utilizing inverted residual blocks and linear bottlenecks.
Supports intermediate feature extraction for feature-based distillation.
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models


class CIFAR100MobileNetV2(nn.Module):
    """
    MobileNetV2 adapted for CIFAR-100 (32x32 images).
    - Initial conv stride reduced to 1 for 32x32 spatial preservation.
    - Linear bottleneck stages.
    - Exposes penultimate feature vector (1280-dim) for feature distillation.
    """
    def __init__(self, num_classes=100, width_mult=1.0):
        super().__init__()
        base = models.mobilenet_v2(weights=None, width_mult=width_mult)

        # Adapt first convolution for 32x32 images (stride=1 instead of stride=2)
        base.features[0][0] = nn.Conv2d(3, int(32 * width_mult), kernel_size=3, stride=1, padding=1, bias=False)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(base.last_channel, num_classes),
        )
        self.feature_dim = base.last_channel

    def forward(self, x, return_features=False):
        feat_map = self.features(x)
        pooled = self.pool(feat_map)
        flattened = torch.flatten(pooled, 1)
        logits = self.classifier(flattened)

        if return_features:
            return logits, flattened
        return logits


def get_mobilenet_v2(checkpoint_path=None, num_classes=100):
    model = CIFAR100MobileNetV2(num_classes=num_classes)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"[MobileNetV2] Loaded weights from {checkpoint_path}")
    return model

