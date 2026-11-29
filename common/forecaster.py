"""Audience forecaster: tiny NumPy MLP predicting next-hour OTS (no torch on edge devices).

Features for target hour t: sin/cos(hour), sin/cos(day-of-week), y[t-1], y[t-2], y[t-3], y[t-24]
(counts scaled by 1/SCALE). Model: 8 -> H (tanh) -> 1. Trained with Adam on MSE.
Parameters are a list of NumPy arrays, so Flower can exchange them directly (FedAvg).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCALE = 100.0
LAGS = (1, 2, 3, 24)
FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "lag_1h", "lag_2h", "lag_3h", "lag_24h"]
SITE_PROFILES = {  # synthetic, documented: distinct daily/weekly shapes -> non-IID across sites
    "site_a": {"base": 8, "peaks": [(8.5, 1.2, 45), (13, 1.5, 25), (17.5, 1.2, 50)], "weekend": 0.35},
    "site_b": {"base": 12, "peaks": [(15, 3.0, 40), (20, 2.0, 55)], "weekend": 1.6},
    "site_c": {"base": 5, "peaks": [(7.5, 0.8, 80), (18, 0.9, 85)], "weekend": 0.25},
    "site_traffic": {"base": 30, "peaks": [(8, 1.5, 90), (12.5, 3.0, 40), (18, 1.8, 110)], "weekend": 0.7},
}


def synthetic_series(site: str, weeks: int = 8, seed: int = 42) -> np.ndarray:
    """SYNTHETIC hourly OTS counts for a site (seeded Poisson around a site-specific profile)."""
    prof = SITE_PROFILES[site]
    rng = np.random.default_rng(seed + sum(map(ord, site)))
    hours = np.arange(weeks * 7 * 24)
    h, d = hours % 24, (hours // 24) % 7
    lam = np.full(len(hours), float(prof["base"]))
    for mu, sd, amp in prof["peaks"]:
        lam += amp * np.exp(-0.5 * ((h - mu) / sd) ** 2)
    lam *= np.where(d >= 5, prof["weekend"], 1.0)
    lam *= np.where((h < 6) | (h > 22), 0.2, 1.0)
    lam *= 1 + 0.05 * np.sin(2 * np.pi * hours / (24 * 7 * 4))  # slow drift
    return rng.poisson(lam).astype(np.float64)


def make_features(y: np.ndarray, start_hour: int = 0, start_dow: int = 0):
    """Returns X [N, 8], target [N] for t >= 24."""
    t = np.arange(24, len(y))
    hh = (start_hour + t) % 24
    dd = (start_dow + (start_hour + t) // 24) % 7
    cols = [np.sin(2 * np.pi * hh / 24), np.cos(2 * np.pi * hh / 24),
            np.sin(2 * np.pi * dd / 7), np.cos(2 * np.pi * dd / 7)]
    cols += [y[t - k] / SCALE for k in LAGS]
    return np.stack(cols, 1), y[t] / SCALE


def split(X, y, test_frac=0.25):
    n = int(len(X) * (1 - test_frac))
    return (X[:n], y[:n]), (X[n:], y[n:])


class MLP:
    def __init__(self, n_in=8, hidden=16, seed=0):
        rng = np.random.default_rng(seed)
        self.params = [rng.normal(0, 1 / np.sqrt(n_in), (n_in, hidden)), np.zeros(hidden),
                       rng.normal(0, 1 / np.sqrt(hidden), (hidden, 1)), np.zeros(1)]
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self._t = 0

    # parameters as list of arrays (Flower NumPy interface)
    def get(self):
        return [p.copy() for p in self.params]

    def set(self, params):
        self.params = [np.asarray(p, dtype=np.float64).copy() for p in params]

    def predict(self, X):
        W1, b1, W2, b2 = self.params
        return (np.tanh(X @ W1 + b1) @ W2 + b2).ravel()

    def _grads(self, X, y):
        W1, b1, W2, b2 = self.params
        h = np.tanh(X @ W1 + b1)
        err = (h @ W2 + b2).ravel() - y
        n = len(y)
        d_out = (2 / n) * err[:, None]
        gW2 = h.T @ d_out
        gb2 = d_out.sum(0)
        dh = (d_out @ W2.T) * (1 - h ** 2)
        return [X.T @ dh, dh.sum(0), gW2, gb2]

    def fit(self, X, y, epochs=1, lr=0.01, batch=32, seed=0):
        rng = np.random.default_rng(seed)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for i in range(0, len(X), batch):
                j = idx[i:i + batch]
                g = self._grads(X[j], y[j])
                self._t += 1
                for k, gk in enumerate(g):
                    self._m[k] = b1 * self._m[k] + (1 - b1) * gk
                    self._v[k] = b2 * self._v[k] + (1 - b2) * gk ** 2
                    mh = self._m[k] / (1 - b1 ** self._t)
                    vh = self._v[k] / (1 - b2 ** self._t)
                    self.params[k] -= lr * mh / (np.sqrt(vh) + eps)
        return self

    def mae(self, X, y) -> float:
        """MAE in original count units."""
        return float(np.mean(np.abs(self.predict(X) - y)) * SCALE)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"params": [p.tolist() for p in self.params], "features": FEATURES,
                                          "scale": SCALE, "lags": list(LAGS)}))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        m = cls(hidden=len(d["params"][1]))
        m.set([np.array(p) for p in d["params"]])
        return m


def param_bytes(params) -> int:
    return int(sum(np.asarray(p, dtype=np.float32).nbytes for p in params))


def forecast_next_hours(model: MLP, history: np.ndarray, start_hour: int, start_dow: int, horizon: int = 24):
    """Recursive multi-step forecast. history: last >= 24 hourly counts ending at (start_hour-1)."""
    y = list(np.asarray(history, dtype=float)[-24:])
    out = []
    for k in range(horizon):
        hh = (start_hour + k) % 24
        dd = (start_dow + (start_hour + k) // 24) % 7
        x = np.array([[np.sin(2 * np.pi * hh / 24), np.cos(2 * np.pi * hh / 24),
                       np.sin(2 * np.pi * dd / 7), np.cos(2 * np.pi * dd / 7)] +
                      [y[-k2] / SCALE for k2 in LAGS]])
        p = max(0.0, float(model.predict(x)[0] * SCALE))
        out.append(p)
        y.append(p)
    return np.array(out)
