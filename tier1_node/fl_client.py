#!/usr/bin/env python3
"""Flower client on a billboard node: trains the forecaster locally, sends only weights.

Local data = this site's hourly OTS series (SYNTHETIC profile; real logs are appended when present).
python -m tier1_node.fl_client --site site_a [--server 127.0.0.1:8080]
"""
from __future__ import annotations

import argparse

import flwr as fl
import numpy as np

from common.config import load_config
from common.forecaster import MLP, make_features, split, synthetic_series


class ForecastClient(fl.client.NumPyClient):
    def __init__(self, train, test, cfg_fl: dict, seed: int = 0):
        self.train, self.test = train, test
        self.cfg = cfg_fl
        self.model = MLP(hidden=cfg_fl["hidden"], seed=seed)
        self.seed = seed
        self.round = 0

    def get_parameters(self, config):
        return self.model.get()

    def fit(self, parameters, config):
        self.model.set(parameters)
        self.round += 1
        X, y = self.train
        self.model.fit(X, y, epochs=self.cfg["local_epochs"], lr=self.cfg["lr"], batch=self.cfg["batch_size"],
                       seed=self.seed * 1000 + self.round)
        return self.model.get(), len(X), {"train_mae": self.model.mae(X, y)}

    def evaluate(self, parameters, config):
        self.model.set(parameters)
        X, y = self.test
        return float(np.mean((self.model.predict(X) - y) ** 2)), len(X), {"mae": self.model.mae(X, y)}


def site_data(site: str, seed: int = 42):
    X, y = make_features(synthetic_series(site, seed=seed))
    return split(X, y)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--server", default="127.0.0.1:9091")
    a = ap.parse_args()
    train, test = site_data(a.site, cfg["fl"]["seed"])
    fl.client.start_client(server_address=a.server,
                           client=ForecastClient(train, test, cfg["fl"], seed=sum(map(ord, a.site))).to_client())


if __name__ == "__main__":
    main()
