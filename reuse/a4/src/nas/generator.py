"""
Automated Neural Network Architecture Generator.
Dynamically instantiates PyTorch CNN models according to sampled configuration parameters:
- Variable depth
- Variable channels
- Different kernel sizes
- Depthwise separable vs Standard convolutions
- Custom activation functions
- Variable input resolutions
"""

import math
import torch
import torch.nn as nn


def get_activation_layer(name: str) -> nn.Module:
    name_clean = name.lower()
    if name_clean == "relu":
        return nn.ReLU(inplace=True)
    elif name_clean == "relu6":
        return nn.ReLU6(inplace=True)
    elif name_clean == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    elif name_clean == "silu":
        return nn.SiLU(inplace=True)
    elif name_clean == "gelu":
        return nn.GELU()
    return nn.ReLU(inplace=True)


class DepthwiseSeparableBlock(nn.Module):
    """Depthwise Separable Convolution block for lightweight edge computation."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, activation="relu6"):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.use_residual = (stride == 1 and in_channels == out_channels)

        # Depthwise conv
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.bn_dw = nn.BatchNorm2d(in_channels)
        self.act_dw = get_activation_layer(activation)

        # Pointwise conv
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_channels)
        self.act_pw = get_activation_layer(activation)

    def forward(self, x):
        res = x if self.use_residual else None
        out = self.act_dw(self.bn_dw(self.depthwise(x)))
        out = self.act_pw(self.bn_pw(self.pointwise(out)))
        if res is not None:
            out = out + res
        return out


class StandardConvBlock(nn.Module):
    """Standard Convolution block."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, activation="relu"):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.use_residual = (stride == 1 and in_channels == out_channels)

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = get_activation_layer(activation)

    def forward(self, x):
        out = self.act(self.bn(self.conv(x)))
        if self.use_residual:
            out = out + x
        return out


class NASGeneratedCNN(nn.Module):
    """
    Candidate Architecture dynamically built by the NAS generator.
    """
    def __init__(self, config: dict, num_classes: int = 10):
        super().__init__()
        self.config = config
        self.num_classes = num_classes
        self.input_resolution = config.get("input_resolution", 32)

        depth = config["depth"]
        channels = config["channels"]
        kernel_size = config["kernel_size"]
        block_type = config["block_type"]
        act_name = config["activation"]

        # Initial stem convolution
        stem_out = channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_out),
            get_activation_layer(act_name),
        )

        # Backbone stages
        layers = []
        in_c = stem_out
        for i in range(depth):
            out_c = channels[i] if i < len(channels) else channels[-1]
            # Downsample spatially every 2 stages
            stride = 2 if (i > 0 and i % 2 == 1) else 1

            if block_type == "depthwise_separable":
                layers.append(DepthwiseSeparableBlock(in_c, out_c, kernel_size, stride=stride, activation=act_name))
            else:
                layers.append(StandardConvBlock(in_c, out_c, kernel_size, stride=stride, activation=act_name))
            in_c = out_c

        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=0.1)
        self.classifier = nn.Linear(in_c, num_classes)

    def forward(self, x):
        # Handle input resolution mismatch if needed
        if x.size(-1) != self.input_resolution:
            x = nn.functional.interpolate(x, size=(self.input_resolution, self.input_resolution), mode="bilinear", align_corners=False)

        x = self.stem(x)
        x = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


def build_network_from_config(config: dict, num_classes: int = 10) -> NASGeneratedCNN:
    """Instantiate a PyTorch neural network based on a sampled architecture configuration."""
    return NASGeneratedCNN(config, num_classes=num_classes)

