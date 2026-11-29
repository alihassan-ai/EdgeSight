#!/usr/bin/env python3
"""B8: adaptive-content simulation, 5 seeds (mean ± std).

SIMULATED audience: each slot has a context (crowd 0 / 1-2 / 3+ x time of day). The probability that
a creative earns an impression depends on the time of day (coffee mornings, phone afternoons, food
evenings, sneaker nights) -- hidden from the policies. Policies compared on identical context streams:
  contextual Thompson sampling (EdgeSight), context-free Thompson sampling, round-robin, oracle.
Out: results/bandit_sim.csv (per seed + mean/std), results/bandit_curves.csv, results/plots/bandit_vs_rr.png
"""
from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROOT  # noqa: E402
from tier1_node.bandit import ThompsonBandit  # noqa: E402

CREATIVES = ["coffee", "phone", "sneaker", "food"]
BEST = {"morning": "coffee", "afternoon": "phone", "evening": "food", "night": "sneaker"}
HOURS = {"morning": 9, "afternoon": 14, "evening": 19, "night": 23}
N_SLOTS = 2000
SEEDS = [0, 1, 2, 3, 4]


def p_impression(creative, tod, crowd):
    base = 0.6 if BEST[tod] == creative else 0.25
    return min(0.95, base * (0.6 if crowd == 0 else 1.0 if crowd <= 2 else 1.2))


def run(seed):
    rng = np.random.default_rng(seed)
    tods = rng.choice(list(BEST), N_SLOTS)
    crowds = rng.choice([0, 1, 2, 3, 5], N_SLOTS)
    u = rng.random(N_SLOTS)  # common random numbers: same luck for every policy
    with tempfile.TemporaryDirectory() as d:
        ctx_ts = ThompsonBandit(CREATIVES, Path(d) / "a.db", seed=seed)
        flat_ts = ThompsonBandit(CREATIVES, Path(d) / "b.db", seed=seed)
        rewards = {k: np.zeros(N_SLOTS) for k in ("contextual_ts", "context_free_ts", "round_robin", "oracle")}
        for i in range(N_SLOTS):
            tod, crowd = tods[i], int(crowds[i])
            c, ctx = ctx_ts.select(crowd, HOURS[tod])
            r = int(u[i] < p_impression(c, tod, crowd))
            ctx_ts.update(c, ctx, r)
            rewards["contextual_ts"][i] = r
            c, ctx = flat_ts.select(1, 12)  # one fixed context = no context information
            r = int(u[i] < p_impression(c, tod, crowd))
            flat_ts.update(c, ctx, r)
            rewards["context_free_ts"][i] = r
            rewards["round_robin"][i] = int(u[i] < p_impression(CREATIVES[i % 4], tod, crowd))
            rewards["oracle"][i] = int(u[i] < p_impression(BEST[tod], tod, crowd))
    return {k: np.cumsum(v) for k, v in rewards.items()}


def main():
    runs = [run(s) for s in SEEDS]
    pols = list(runs[0])
    rows = []
    for s, r in zip(SEEDS, runs):
        rows.append({"seed": s, **{p: int(r[p][-1]) for p in pols}})
    finals = {p: np.array([r[p][-1] for r in runs]) for p in pols}
    rows.append({"seed": "mean", **{p: round(float(finals[p].mean()), 1) for p in pols}})
    rows.append({"seed": "std", **{p: round(float(finals[p].std(ddof=1)), 1) for p in pols}})
    gain = (finals["contextual_ts"] - finals["round_robin"]) / finals["round_robin"] * 100
    rows.append({"seed": "gain_vs_rr_pct_mean", "contextual_ts": round(float(gain.mean()), 1)})
    rows.append({"seed": "gain_vs_rr_pct_std", "contextual_ts": round(float(gain.std(ddof=1)), 1)})
    with open(ROOT / "results" / "bandit_sim.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed"] + pols + ["n_slots", "data"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "n_slots": N_SLOTS, "data": "simulated audience"})
    with open(ROOT / "results" / "bandit_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slot"] + [f"{p}_{m}" for p in pols for m in ("mean", "std")])
        for i in range(0, N_SLOTS, 10):
            w.writerow([i] + [round(float(v), 2) for p in pols for v in
                              (np.mean([r[p][i] for r in runs]), np.std([r[p][i] for r in runs], ddof=1))])
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(N_SLOTS)
    for p, col, ls in [("oracle", "k", ":"), ("contextual_ts", "#73BF69", "-"), ("context_free_ts", "#5794F2", "-"),
                       ("round_robin", "#FF9830", "--")]:
        m = np.mean([r[p] for r in runs], 0)
        s = np.std([r[p] for r in runs], 0, ddof=1)
        ax.plot(x, m, color=col, ls=ls, label=f"{p} ({finals[p].mean():.0f} ± {finals[p].std(ddof=1):.0f})")
        ax.fill_between(x, m - s, m + s, color=col, alpha=0.2)
    ax.set_xlabel("ad slot")
    ax.set_ylabel("cumulative impressions")
    ax.set_title(f"Adaptive creative selection, {len(SEEDS)} seeds (simulated audience)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "plots" / "bandit_vs_rr.png", dpi=150)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
