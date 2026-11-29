"""
ResNet-50 Teacher Model Architecture for CIFAR-100.
Adapted for 32x32 CIFAR input resolution and equipped with intermediate feature taps for feature distillation.
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models


class CIFAR100ResNet50Teacher(nn.Module):
    """
    ResNet-50 adapted for CIFAR-100.
    Modifications:
    - conv1: 3x3 kernel, stride 1, padding 1 (preserves 32x32 resolution)
    - maxpool: Identity (avoids premature downsampling of small 32x32 images)
    - fc: Linear(2048, 100)
    - Supports returning intermediate feature map (from layer4) along with classification logits.
    """
    def __init__(self, num_classes=100, pretrained=False):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)

        # Replace first conv for 32x32 CIFAR input
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = nn.Identity()

        # ResNet residual stages
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2048, num_classes)
        self.feature_dim = 2048

    def forward(self, x, return_features=False):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3) # Feature representation: [B, 2048, H, W]

        pooled = self.avgpool(x4)
        flattened = torch.flatten(pooled, 1) # [B, 2048]
        logits = self.fc(flattened)

        if return_features:
            return logits, flattened
        return logits


def get_teacher_model(checkpoint_path=None, num_classes=100, pretrained=False):
    """Factory helper to build and load ResNet-50 Teacher model."""
    model = CIFAR100ResNet50Teacher(num_classes=num_classes, pretrained=pretrained)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"[Teacher] Loaded weights from {checkpoint_path}")
    return model

