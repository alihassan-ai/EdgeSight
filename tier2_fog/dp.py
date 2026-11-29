"""Differential privacy at the fog (central model): Laplace mechanism on published counts.

Each person contributes at most 1 to OTS / impressions / per-creative impressions in a window
(tracks are counted once), so L1 sensitivity = 1 per count. noise ~ Laplace(0, sensitivity / epsilon).
Post-processing (rounding, clamping) does not weaken the guarantee. epsilon = inf -> no noise.
Clamping at 0 is OFF by default: most 5-s windows are 0, so clamping adds a positive bias that
dominates aggregate error (measured in benchmarks/dp_tradeoff.py). Unclamped noise is zero-mean,
so sums over many windows stay accurate.
Raw counts never leave the fog; only noised counts are written to the cloud TSDB.
"""
from __future__ import annotations

import math

import numpy as np


class LaplaceMechanism:
    def __init__(self, epsilon: float, sensitivity: float = 1.0, seed=None, clamp: bool = False):
        self.set_epsilon(epsilon)
        self.clamp = clamp
        self.sensitivity = sensitivity
        self.rng = np.random.default_rng(seed)

    def set_epsilon(self, epsilon: float) -> None:
        if not (epsilon > 0):
            raise ValueError("epsilon must be > 0")
        self.epsilon = float(epsilon)

    @property
    def scale(self) -> float:
        return 0.0 if math.isinf(self.epsilon) else self.sensitivity / self.epsilon

    def noisy_count(self, value: int) -> int:
        if self.scale == 0:
            return int(value)
        v = int(round(value + self.rng.laplace(0.0, self.scale)))
        return max(0, v) if self.clamp else v

    def label(self) -> str:
        return "inf" if math.isinf(self.epsilon) else f"{self.epsilon:g}"
