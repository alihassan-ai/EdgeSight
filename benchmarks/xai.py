#!/usr/bin/env python3
"""A12: lightweight XAI — permutation feature importance of the federated forecaster + its cost.

Importance(feature) = increase in test MAE (people/hour) when that feature column is shuffled
(REPEATS seeded permutations), on the pooled per-site test sets (SYNTHETIC data, as in A5).
Overhead = wall time of the full explanation vs one batch prediction on the same data.
Out: results/xai.csv, results/plots/xai_importance.png
"""
from __future__ import annotations

import csv
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROOT, load_config  # noqa: E402
from common.forecaster import FEATURES, MLP  # noqa: E402
from tier1_node.fl_client import site_data  # noqa: E402

REPEATS = 20


def permutation_importance(model, X, y, repeats=REPEATS, seed=0):
    rng = np.random.default_rng(seed)
    base = model.mae(X, y)
    imp = np.zeros((X.shape[1], repeats))
    for j in range(X.shape[1]):
        for r in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            imp[j, r] = model.mae(Xp, y) - base
    return base, imp


def main():
    cfg = load_config()
    model = MLP.load(ROOT / "models" / "forecaster" / "global.json")
    tests = [site_data(s, cfg["fl"]["seed"])[1] for s in cfg["sites"]]
    X = np.concatenate([t[0] for t in tests])
    y = np.concatenate([t[1] for t in tests])
    t0 = time.perf_counter()
    for _ in range(100):
        model.predict(X)
    t_pred = (time.perf_counter() - t0) / 100
    t0 = time.perf_counter()
    base, imp = permutation_importance(model, X, y)
    t_xai = time.perf_counter() - t0
    rows = [{"feature": f, "mae_increase_mean": round(float(imp[j].mean()), 4),
             "mae_increase_std": round(float(imp[j].std()), 4), "baseline_mae": round(base, 4),
             "repeats": REPEATS, "n_samples": len(y), "data_source": "synthetic"} for j, f in enumerate(FEATURES)]
    rows.sort(key=lambda r: -r["mae_increase_mean"])
    with open(ROOT / "results" / "xai.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["predict_ms", "explain_ms", "overhead_x"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "predict_ms": round(t_pred * 1000, 3), "explain_ms": round(t_xai * 1000, 1),
                        "overhead_x": round(t_xai / t_pred, 1)})
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh([r["feature"] for r in rows][::-1], [r["mae_increase_mean"] for r in rows][::-1],
            xerr=[r["mae_increase_std"] for r in rows][::-1], color="#5794F2")
    ax.set_xlabel("MAE increase when shuffled (people / hour)")
    ax.set_title(f"Forecaster permutation importance (SYNTHETIC)\nexplain {t_xai * 1000:.0f} ms vs predict "
                 f"{t_pred * 1000:.2f} ms ({t_xai / t_pred:.0f}x)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "plots" / "xai_importance.png", dpi=150)
    for r in rows:
        print(r["feature"], r["mae_increase_mean"])
    print(f"predict {t_pred * 1000:.3f} ms, explain {t_xai * 1000:.1f} ms")


if __name__ == "__main__":
    main()
