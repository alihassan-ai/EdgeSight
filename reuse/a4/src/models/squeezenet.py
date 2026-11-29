"""
SqueezeNet Student Model Architecture for CIFAR-100.
Lightweight architecture utilizing Fire modules (1x1 squeeze conv + 1x1 & 3x3 expand convs).
Supports feature extraction for feature-based distillation.
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models


class CIFAR100SqueezeNet(nn.Module):
    """
    SqueezeNet 1_1 adapted for CIFAR-100.
    - Initial conv stride reduced to 1 for 32x32 input.
    - 8 Fire modules with squeeze and expand layers.
    - Final conv layer outputs 100 classes with global average pooling.
    """
    def __init__(self, num_classes=100):
        super().__init__()
        base = models.squeezenet1_1(weights=None)

        # Modify first conv to avoid excessive downsampling on 32x32
        base.features[0] = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        base.features[2] = nn.Identity()
        self.features = base.features

        # Final classification and feature adapter
        # SqueezeNet 1_1 feature output depth is 512
        self.feature_dim = 512
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Conv2d(512, num_classes, kernel_size=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, return_features=False):
        feat_map = self.features(x)
        pooled = self.pool(feat_map)
        features = torch.flatten(pooled, 1) # [B, 512]

        out = self.classifier(feat_map)
        logits = torch.flatten(self.pool(out), 1)

        if return_features:
            return logits, features
        return logits


def get_squeezenet(checkpoint_path=None, num_classes=100):
    model = CIFAR100SqueezeNet(num_classes=num_classes)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"[SqueezeNet] Loaded weights from {checkpoint_path}")
    return model

