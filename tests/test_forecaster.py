"""Forecaster MLP, synthetic data, Flower client/strategy logic (no network)."""
import numpy as np
import pytest

from common.config import load_config
from common.forecaster import (MLP, SITE_PROFILES, forecast_next_hours, make_features, param_bytes, split,
                               synthetic_series)
from tier1_node.fl_client import ForecastClient, site_data

CFG = load_config()["fl"]


def test_synthetic_is_seeded_and_non_iid():
    a, b = synthetic_series("site_a"), synthetic_series("site_a")
    assert np.array_equal(a, b) and len(a) == 8 * 7 * 24
    means = {s: synthetic_series(s).reshape(-1, 24).mean(0).argmax() for s in SITE_PROFILES}
    assert len(set(means.values())) >= 3  # different peak hours per site


def test_features_shape():
    X, y = make_features(synthetic_series("site_b"))
    assert X.shape == (8 * 7 * 24 - 24, 8) and len(y) == len(X)
    (Xtr, _), (Xte, _) = split(X, y)
    assert len(Xte) == pytest.approx(0.25 * len(X), abs=1)


def test_mlp_learns_and_roundtrips(tmp_path):
    (Xtr, ytr), (Xte, yte) = site_data("site_c")
    m = MLP(seed=0)
    before = m.mae(Xte, yte)
    m.fit(Xtr, ytr, epochs=10, lr=0.01)
    assert m.mae(Xte, yte) < 0.5 * before
    m.save(tmp_path / "m.json")
    m2 = MLP.load(tmp_path / "m.json")
    assert np.allclose(m2.predict(Xte), m.predict(Xte))
    assert param_bytes(m.get()) == 4 * (8 * 16 + 16 + 16 + 1)


def test_forecast_next_hours_nonnegative():
    m = MLP(seed=0)
    out = forecast_next_hours(m, synthetic_series("site_a", weeks=1), 9, 2, 24)
    assert out.shape == (24,) and (out >= 0).all()


def test_flower_client_fit_evaluate():
    tr, te = site_data("site_b")
    c = ForecastClient(tr, te, CFG, seed=1)
    p0 = c.get_parameters({})
    p1, n, met = c.fit(p0, {})
    assert n == len(tr[0]) and "train_mae" in met and not np.allclose(p0[0], p1[0])
    loss, n2, met2 = c.evaluate(p1, {})
    assert n2 == len(te[0]) and met2["mae"] > 0
