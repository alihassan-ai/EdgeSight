#!/usr/bin/env python3
"""Flower federated-learning server hosted at the fog (FedAvg over billboard nodes).

Nodes train the audience forecaster on their own data; only model weights (~1 KB) travel.
python -m tier2_fog.fl_server [--rounds 20] [--clients 4] [--address 0.0.0.0:8080]
"""
from __future__ import annotations

import argparse

import flwr as fl
import numpy as np

from common.config import load_config, resolve
from common.forecaster import MLP


class SavingFedAvg(fl.server.strategy.FedAvg):
    """FedAvg that records communication bytes and saves the final global model."""

    def __init__(self, out_path=None, **kw):
        super().__init__(**kw)
        self.out_path = out_path
        self.history = []  # per round: {"round", "bytes_down", "bytes_up", "n_clients"}
        self.latest = None

    def configure_fit(self, server_round, parameters, client_manager):
        cfgs = super().configure_fit(server_round, parameters, client_manager)
        down = sum(len(t) for t in parameters.tensors) * len(cfgs)
        self.history.append({"round": server_round, "bytes_down": down, "bytes_up": 0, "n_clients": len(cfgs)})
        return cfgs

    def aggregate_fit(self, server_round, results, failures):
        up = sum(len(t) for _, r in results for t in r.parameters.tensors)
        self.history[-1]["bytes_up"] = up
        agg, metrics = super().aggregate_fit(server_round, results, failures)
        if agg is not None:
            self.latest = fl.common.parameters_to_ndarrays(agg)
            if self.out_path:
                m = MLP(hidden=len(self.latest[1]))
                m.set(self.latest)
                m.save(self.out_path)
        return agg, metrics


def make_strategy(n_clients: int, init: list[np.ndarray], out_path=None) -> SavingFedAvg:
    return SavingFedAvg(out_path=out_path, fraction_fit=1.0, fraction_evaluate=0.0,
                        min_fit_clients=n_clients, min_available_clients=n_clients,
                        initial_parameters=fl.common.ndarrays_to_parameters(init))


def serve(address: str, rounds: int, n_clients: int, out_path=None, seed: int = 42, hidden: int = 16):
    strat = make_strategy(n_clients, MLP(hidden=hidden, seed=seed).get(), out_path)
    fl.server.start_server(server_address=address, config=fl.server.ServerConfig(num_rounds=rounds), strategy=strat)
    return strat


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=cfg["fl"]["rounds"])
    ap.add_argument("--clients", type=int, default=len(cfg["sites"]))
    ap.add_argument("--address", default=cfg["fog"]["flower"]["address"])
    ap.add_argument("--out", default="models/forecaster/global.json")
    a = ap.parse_args()
    serve(a.address, a.rounds, a.clients, resolve(a.out), cfg["fl"]["seed"], cfg["fl"]["hidden"])


if __name__ == "__main__":
    main()
