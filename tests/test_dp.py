"""Laplace mechanism."""
import math

import numpy as np
import pytest

from common.config import parse_epsilon
from tier2_fog.dp import LaplaceMechanism


def test_inf_is_exact():
    m = LaplaceMechanism(float("inf"))
    assert m.scale == 0 and m.noisy_count(7) == 7 and m.label() == "inf"


def test_noise_scale_and_unbiased():
    m = LaplaceMechanism(1.0, seed=0)
    x = np.array([m.noisy_count(0) for _ in range(20000)])
    assert abs(x.mean()) < 0.05                    # unbiased (no clamping)
    assert np.mean(np.abs(x)) == pytest.approx(1.0, abs=0.1)  # E|Lap(b)| = b = 1/eps


def test_clamped_is_nonnegative_and_biased():
    m = LaplaceMechanism(0.5, seed=0, clamp=True)
    x = np.array([m.noisy_count(0) for _ in range(5000)])
    assert x.min() >= 0 and x.mean() > 0.5


def test_smaller_epsilon_more_noise():
    errs = []
    for e in (0.1, 1.0, 10.0):
        m = LaplaceMechanism(e, seed=1)
        errs.append(np.mean([abs(m.noisy_count(5) - 5) for _ in range(3000)]))
    assert errs[0] > errs[1] > errs[2]


def test_invalid_epsilon():
    with pytest.raises(ValueError):
        LaplaceMechanism(0)
    with pytest.raises(ValueError):
        parse_epsilon("-2")
    assert math.isinf(parse_epsilon("inf")) and parse_epsilon("0.5") == 0.5 and math.isinf(parse_epsilon(None))
