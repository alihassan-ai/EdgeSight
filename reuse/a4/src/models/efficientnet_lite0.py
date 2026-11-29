"""
EfficientNet-Lite0 Student Model Architecture for CIFAR-100.
Edge-optimized version of EfficientNet:
- No Squeeze-and-Excitation (SE) modules (reduces latency on edge hardware)
- ReLU6 activations instead of hard-to-fuse Swish
- Mobile Inverted Bottleneck (MBConv) depthwise-separable blocks
- Adapts 32x32 CIFAR resolution and outputs intermediate representations for KD.
"""

import math
import os
import torch
import torch.nn as nn


def round_filters(filters, width_mult=1.0, divisor=8):
    if width_mult == 1.0:
        return filters
    filters *= width_mult
    new_filters = max(divisor, int(filters + divisor / 2) // divisor * divisor)
    if new_filters < 0.9 * filters:
        new_filters += divisor
    return int(new_filters)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True),
        )


class MBConvLite(nn.Module):
    """Mobile Inverted Residual Bottleneck without SE block and with ReLU6."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_residual = (self.stride == 1 and in_channels == out_channels)
        hidden_dim = int(round(in_channels * expand_ratio))

        layers = []
        # Expansion phase
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_channels, hidden_dim, kernel_size=1))

        # Depthwise phase
        layers.append(ConvBNReLU(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, groups=hidden_dim))

        # Linear projection phase (no activation)
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_residual:
            return x + self.conv(x)
        return self.conv(x)


class CIFAR100EfficientNetLite0(nn.Module):
    """
    EfficientNet-Lite0 architecture adapted for CIFAR-100 (32x32 input).
    """
    def __init__(self, num_classes=100, width_mult=1.0):
        super().__init__()
        # Config: [expand_ratio, channels, num_layers, stride, kernel_size]
        settings = [
            [1, 16, 1, 1, 3],
            [6, 24, 2, 1, 3], # Stride 1 for CIFAR 32x32 preservation
            [6, 40, 2, 2, 5],
            [6, 80, 3, 2, 3],
            [6, 112, 3, 1, 5],
            [6, 192, 4, 2, 5],
            [6, 320, 1, 1, 3],
        ]

        out_channels = round_filters(32, width_mult)
        features = [ConvBNReLU(3, out_channels, kernel_size=3, stride=1)]

        in_channels = out_channels
        for expand_ratio, c, n, stride, k in settings:
            c_out = round_filters(c, width_mult)
            for i in range(n):
                s = stride if i == 0 else 1
                features.append(MBConvLite(in_channels, c_out, kernel_size=k, stride=s, expand_ratio=expand_ratio))
                in_channels = c_out

        last_channel = round_filters(1280, width_mult)
        features.append(ConvBNReLU(in_channels, last_channel, kernel_size=1))
        self.features = nn.Sequential(*features)
        self.feature_dim = last_channel

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(last_channel, num_classes),
        )

    def forward(self, x, return_features=False):
        feat_map = self.features(x)
        pooled = self.pool(feat_map)
        features = torch.flatten(pooled, 1)
        logits = self.classifier(features)

        if return_features:
            return logits, features
        return logits


def get_efficientnet_lite0(checkpoint_path=None, num_classes=100):
    model = CIFAR100EfficientNetLite0(num_classes=num_classes)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"[EfficientNet-Lite0] Loaded weights from {checkpoint_path}")
    return model

