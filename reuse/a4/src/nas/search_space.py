"""
Search Space Definition for Edge Neural Architecture Search (NAS).
Covers:
- Variable convolutional depth (number of layers / stages)
- Variable number of filters / channels
- Different kernel sizes (3x3, 5x5)
- Depthwise separable convolution vs Standard convolution blocks
- Different activation functions (relu, relu6, leaky_relu, silu, gelu)
- Variable input resolutions (24, 28, 32)
"""

from typing import Dict, Any, List


ACTIVATION_MAP = {
    "relu": "ReLU",
    "relu6": "ReLU6",
    "leaky_relu": "LeakyReLU",
    "silu": "SiLU",
    "gelu": "GELU",
}

SEARCH_SPACE_CONFIG = {
    "depth": [2, 3, 4, 5],
    "base_channels": [16, 24, 32, 48],
    "channel_growth": [1.5, 2.0],
    "kernel_size": [3, 5],
    "block_type": ["depthwise_separable", "standard_conv"],
    "activation": ["relu", "relu6", "leaky_relu", "silu"],
    "input_resolution": [24, 28, 32],
}


def sample_random_architecture() -> Dict[str, Any]:
    """Sample a random valid architecture config from the search space."""
    import random
    depth = random.choice(SEARCH_SPACE_CONFIG["depth"])
    base_ch = random.choice(SEARCH_SPACE_CONFIG["base_channels"])
    growth = random.choice(SEARCH_SPACE_CONFIG["channel_growth"])
    kernel = random.choice(SEARCH_SPACE_CONFIG["kernel_size"])
    block = random.choice(SEARCH_SPACE_CONFIG["block_type"])
    act = random.choice(SEARCH_SPACE_CONFIG["activation"])
    res = random.choice(SEARCH_SPACE_CONFIG["input_resolution"])

    channels = []
    ch = base_ch
    for i in range(depth):
        channels.append(int(ch))
        ch = int(ch * growth)

    return {
        "depth": depth,
        "channels": channels,
        "kernel_size": kernel,
        "block_type": block,
        "activation": act,
        "input_resolution": res,
    }

