#!/usr/bin/env python3
"""A6: utility of the fog's Laplace mechanism vs epsilon.

Counts: REAL per-window counts (OTS, impressions, vehicles) logged by the replay nodes in
data/node/<site>/metrics.db (5-s windows). Each count released with Laplace(1/eps) noise, rounded and
clamped at 0 (same code as the fog: tier2_fog/dp.py). TRIALS repetitions per epsilon (seeded).
Also reports the relative error of the TOTAL over all logged windows (what an advertiser sums).
Out: results/dp_tradeoff.csv, results/plots/dp_tradeoff.png
"""
from __future__ import annotations

import csv
import sqlite3

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROOT, load_config, resolve  # noqa: E402
from tier2_fog.dp import LaplaceMechanism  # noqa: E402

EPS = [0.1, 0.5, 1.0, 2.0, float("inf")]
TRIALS = 200


def load_counts(cfg):
    vals = {"ots": [], "impressions": [], "vehicle_count": []}
    for site in cfg["sites"]:
        db = resolve(cfg["node"]["data_dir"]) / site / "metrics.db"
        if not db.exists():
            continue
        with sqlite3.connect(db) as c:
            for o, i, v in c.execute("SELECT ots, impressions, vehicle_count FROM metrics"):
                vals["ots"].append(o)
                vals["impressions"].append(i)
                vals["vehicle_count"].append(v)
    return {k: np.array(v) for k, v in vals.items()}


def main():
    cfg = load_config()
    counts = load_counts(cfg)
    n = len(counts["ots"])
    if n == 0:
        raise SystemExit("no node metrics logged yet: run `make demo` first")
    rows = []
    for eps in EPS:
      for clamp in (False, True):
        mech = LaplaceMechanism(eps, 1.0, seed=42, clamp=clamp)
        for field, x in counts.items():
            noisy = np.array([[mech.noisy_count(int(v)) for v in x] for _ in range(TRIALS)])
            err = np.abs(noisy - x[None, :])
            total_true = x.sum()
            total_noisy = noisy.sum(1)
            nz = x > 0
            rows.append({"epsilon": "inf" if np.isinf(eps) else eps, "clamped": clamp, "field": field, "windows": n, "trials": TRIALS,
                         "mean_true_count": round(float(x.mean()), 3),
                         "mae_per_window": round(float(err.mean()), 3),
                         "p95_abs_err_per_window": round(float(np.percentile(err, 95)), 3),
                         "rel_err_nonzero_windows": round(float((err[:, nz] / x[nz]).mean()), 3) if nz.any() else "",
                         "aggregate_rel_err": (round(float(np.mean(np.abs(total_noisy - total_true)) / total_true), 4)
                                                      if total_true > 0 else ""),  # undefined when true total = 0
                         "bias_per_window": round(float((noisy - x[None, :]).mean()), 3),
                         "data_source": "real node logs (replayed videos)"})
    out = ROOT / "results" / "dp_tradeoff.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = [0.1, 0.5, 1.0, 2.0, 4.0]
    lbl = ["0.1", "0.5", "1", "2", "∞"]
    for field, col in [("ots", "#5794F2"), ("impressions", "#73BF69"), ("vehicle_count", "#FF9830")]:
        r = [x for x in rows if x["field"] == field and not x["clamped"]]
        rc = [x for x in rows if x["field"] == field and x["clamped"]]
        ax[0].plot(xs, [x["mae_per_window"] for x in r], marker="o", color=col, label=field)
        if r[0]["aggregate_rel_err"] == "":
            continue  # true total is 0 in the logs (e.g. no impressions on replayed footage)
        fin = [(x_, v["aggregate_rel_err"]) for x_, v in zip(xs, r) if v["epsilon"] != "inf"]
        finc = [(x_, v["aggregate_rel_err"]) for x_, v in zip(xs, rc) if v["epsilon"] != "inf"]
        ax[1].plot(*zip(*[(a, 100 * b) for a, b in fin]), marker="o", color=col, label=f"{field} (unbiased)")
        ax[1].plot(*zip(*[(a, 100 * b) for a, b in finc]), marker="x", ls="--", color=col, alpha=0.6,
                   label=f"{field} (clamped ≥0)")
    for a in ax:
        a.set_xscale("log")
        a.set_xticks(xs, lbl)
        a.set_xlabel("privacy budget ε (per count)")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    ax[0].set_ylabel("mean abs error per 5-s window (people)")
    ax[0].set_title("Per-window error vs ε")
    ax[1].set_ylabel("relative error of total over all windows (%)")
    ax[1].set_yscale("log")
    ax[1].set_title("Aggregate (sum) error vs ε")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "plots" / "dp_tradeoff.png", dpi=150)
    for r in rows:
        if r["field"] == "ots":
            print(r)


if __name__ == "__main__":
    main()
