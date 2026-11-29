#!/usr/bin/env python3
"""A5: Federated audience forecaster — centralized vs FedAvg (non-IID / IID) vs local-only.

DATA: SYNTHETIC, seeded hourly OTS series per site (common/forecaster.SITE_PROFILES): distinct daily
and weekly shapes per site -> naturally non-IID. 8 weeks/site, last 25% of each site = test.
FedAvg runs over REAL Flower gRPC (server = fog role, 4 clients = billboard nodes, localhost).
IID control: pooled training data shuffled into 4 equal shards.
Out: results/fl_results.csv, results/fl_rounds.csv, results/plots/fl_convergence.png,
     results/plots/fl_per_site.png, models/forecaster/global.json (non-IID FedAvg model)
"""
from __future__ import annotations

import csv
import logging
import threading
import time

import flwr as fl
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROOT, load_config  # noqa: E402
from common.forecaster import MLP, param_bytes  # noqa: E402
from tier1_node.fl_client import ForecastClient, site_data  # noqa: E402
from tier2_fog.fl_server import make_strategy  # noqa: E402

logging.getLogger("flwr").setLevel(logging.WARNING)


def evaluate_all(model, tests):
    return {s: model.mae(X, y) for s, (X, y) in tests.items()}


def run_flower(shards, tests, cfg_fl, rounds, port, seed):
    """Real Flower: server in main thread, one gRPC client thread per shard."""
    per_round = []

    def eval_fn(server_round, params, config):
        m = MLP(hidden=cfg_fl["hidden"])
        m.set(params)
        maes = evaluate_all(m, tests)
        per_round.append({"round": server_round, "global_mae": float(np.mean(list(maes.values()))), **maes})
        return float(np.mean(list(maes.values()))), {}

    strat = make_strategy(len(shards), MLP(hidden=cfg_fl["hidden"], seed=seed).get())
    strat.evaluate_fn = eval_fn
    addr = f"127.0.0.1:{port}"

    def client(i, train):
        time.sleep(1.0)
        c = ForecastClient(train, train, cfg_fl, seed=seed + i)
        fl.client.start_client(server_address=addr, client=c.to_client())

    ths = [threading.Thread(target=client, args=(i, tr), daemon=True) for i, tr in enumerate(shards)]
    for t in ths:
        t.start()
    t0 = time.time()
    fl.server.start_server(server_address=addr, config=fl.server.ServerConfig(num_rounds=rounds), strategy=strat)
    wall = time.time() - t0
    for t in ths:
        t.join(timeout=10)
    final = MLP(hidden=cfg_fl["hidden"])
    final.set(strat.latest)
    return final, per_round, strat.history, wall


def main():
    cfg = load_config()
    F = cfg["fl"]
    rounds, seed = F["rounds"], F["seed"]
    sites = list(cfg["sites"])
    data = {s: site_data(s, seed) for s in sites}
    trains = {s: d[0] for s, d in data.items()}
    tests = {s: d[1] for s, d in data.items()}
    epochs_total = rounds * F["local_epochs"]
    results = []

    # centralized (upper bound; requires shipping raw data to the cloud)
    Xc = np.concatenate([trains[s][0] for s in sites])
    yc = np.concatenate([trains[s][1] for s in sites])
    cen = MLP(hidden=F["hidden"], seed=seed).fit(Xc, yc, epochs=epochs_total, lr=F["lr"], batch=F["batch_size"], seed=seed)
    raw_bytes = int(sum(trains[s][1].size for s in sites) * 8)  # hourly counts shipped as float64
    for s, mae in evaluate_all(cen, tests).items():
        results.append({"method": "centralized", "data": "pooled", "site": s, "test_mae": mae,
                        "comm_bytes_total": raw_bytes, "rounds": "", "notes": "raw hourly counts uploaded"})

    # local-only (no collaboration)
    for i, s in enumerate(sites):
        m = MLP(hidden=F["hidden"], seed=seed).fit(*trains[s], epochs=epochs_total, lr=F["lr"], batch=F["batch_size"],
                                                   seed=seed + i)
        others = [m.mae(*tests[o]) for o in sites if o != s]
        results.append({"method": "local_only", "data": "own", "site": s, "test_mae": m.mae(*tests[s]),
                        "comm_bytes_total": 0, "rounds": "",
                        "notes": f"mean MAE on other sites' test = {np.mean(others):.2f}"})

    # FedAvg non-IID (natural per-site data) and IID (pooled + shuffled into equal shards)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(yc))
    iid_shards = [(Xc[p], yc[p]) for p in np.array_split(idx, len(sites))]
    round_rows = []
    port = 18080
    global_model = None
    for setting, shards in [("non_iid", [trains[s] for s in sites]), ("iid", iid_shards)]:
        model, per_round, comm, wall = run_flower(shards, tests, F, rounds, port, seed)
        port += 1
        total_bytes = sum(c["bytes_down"] + c["bytes_up"] for c in comm)
        for s, mae in evaluate_all(model, tests).items():
            results.append({"method": "fedavg", "data": setting, "site": s, "test_mae": mae,
                            "comm_bytes_total": total_bytes, "rounds": rounds,
                            "notes": f"wall {wall:.1f}s, {len(shards)} clients"})
        cmap = {c["round"]: c for c in comm}
        for r in per_round:
            if r["round"] == 0:
                continue
            c = cmap.get(r["round"], {})
            round_rows.append({"setting": setting, "round": r["round"], "global_mae": round(r["global_mae"], 4),
                               "bytes_down": c.get("bytes_down", ""), "bytes_up": c.get("bytes_up", ""),
                               **{f"mae_{s}": round(r[s], 4) for s in sites}})
        if setting == "non_iid":
            global_model = model
            # personalization: each node fine-tunes the global model on its own data (no extra comms)
            for i, s_ in enumerate(sites):
                pm = MLP(hidden=F["hidden"])
                pm.set(model.get())
                pm.fit(*trains[s_], epochs=F["local_epochs"] * 2, lr=F["lr"] / 2, batch=F["batch_size"], seed=seed + i)
                results.append({"method": "fedavg_finetune", "data": "non_iid", "site": s_,
                                "test_mae": pm.mae(*tests[s_]), "comm_bytes_total": total_bytes, "rounds": rounds,
                                "notes": f"global model + {F['local_epochs'] * 2} local epochs"})
    global_model.save(ROOT / "models" / "forecaster" / "global.json")

    # write
    for r in results:
        r["test_mae"] = round(r["test_mae"], 4)
        r["data_source"] = "synthetic"
        r["model_params_bytes"] = param_bytes(global_model.get())
    with open(ROOT / "results" / "fl_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    with open(ROOT / "results" / "fl_rounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(round_rows[0]) + ["data_source"])
        w.writeheader()
        w.writerows([{**r, "data_source": "synthetic"} for r in round_rows])

    # plots
    mean = lambda meth, data: np.mean([r["test_mae"] for r in results if r["method"] == meth and r["data"] == data])  # noqa: E731
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for setting, col in [("non_iid", "#FF9830"), ("iid", "#5794F2")]:
        rr = [r for r in round_rows if r["setting"] == setting]
        ax.plot([r["round"] for r in rr], [r["global_mae"] for r in rr], marker="o", ms=3, color=col,
                label=f"FedAvg {setting.replace('_', '-')}")
    ax.axhline(mean("centralized", "pooled"), color="k", ls="--", label="centralized")
    ax.axhline(mean("local_only", "own"), color="#73BF69", ls=":", label="local-only (own site)")
    ax.set_xlabel("FL round")
    ax.set_ylabel("test MAE (people / hour), mean over sites")
    ax.set_title("Federated forecaster convergence (SYNTHETIC data)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "plots" / "fl_convergence.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    meths = [("centralized", "pooled"), ("fedavg", "non_iid"), ("fedavg", "iid"), ("fedavg_finetune", "non_iid"),
             ("local_only", "own")]
    x = np.arange(len(sites))
    for k, (m_, d_) in enumerate(meths):
        vals = [next(r["test_mae"] for r in results if r["method"] == m_ and r["data"] == d_ and r["site"] == s)
                for s in sites]
        ax.bar(x + (k - 2) * 0.16, vals, 0.16, label=f"{m_} ({d_})")
    ax.set_xticks(x, sites)
    ax.set_ylabel("test MAE (people / hour)")
    ax.set_title("Per-site forecast error (SYNTHETIC data)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "plots" / "fl_per_site.png", dpi=150)
    for m_, d_ in meths:
        print(f"{m_:12} {d_:8} mean MAE {mean(m_, d_):.3f}")
    print("comm bytes/round (non-IID):", [c for c in round_rows if c["setting"] == "non_iid"][0]["bytes_down"],
          "down,", [c for c in round_rows if c["setting"] == "non_iid"][0]["bytes_up"], "up")


if __name__ == "__main__":
    main()
