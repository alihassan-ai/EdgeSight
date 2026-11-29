#!/usr/bin/env python3
"""Slot-pricing advisor (Tier 3): forecast next-24h OTS per site with the federated forecaster,
rank hourly slots and suggest a relative price multiplier (forecast / mean forecast, clipped).

History source: real hourly OTS from InfluxDB when >= 24 h exist for a site, otherwise the
site's SYNTHETIC series (tagged source=synthetic in InfluxDB and the dashboard).
python -m tier3_cloud.pricing [--loop SECONDS] [--dry-run]
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import numpy as np

from common.config import load_config, resolve
from common.forecaster import MLP, forecast_next_hours, synthetic_series

MODEL_PATH = "models/forecaster/global.json"


def advise(forecast: np.ndarray, lo=0.5, hi=2.0) -> list[dict]:
    mean = float(np.mean(forecast)) or 1.0
    order = np.argsort(-forecast)
    rank = np.empty(len(forecast), int)
    rank[order] = np.arange(1, len(forecast) + 1)
    return [{"offset_h": i, "forecast_ots": round(float(f), 1),
             "multiplier": round(float(np.clip(f / mean, lo, hi)), 2), "rank": int(rank[i])}
            for i, f in enumerate(forecast)]


def real_history(cfg, site: str):
    try:
        from influxdb_client import InfluxDBClient
        ic = cfg["influxdb"]
        q = f'''from(bucket:"{ic['bucket']}") |> range(start:-48h)
          |> filter(fn:(r)=>r._measurement=="audience" and r._field=="ots" and r.site_id=="{site}")
          |> aggregateWindow(every:1h, fn:sum, createEmpty:true) |> fill(value:0.0)'''
        with InfluxDBClient(url=ic["url"], token=ic["token"], org=ic["org"]) as c:
            vals = [float(r.get_value() or 0) for t in c.query_api().query(q) for r in t.records]
        return np.array(vals) if len(vals) >= 24 and sum(vals) > 0 else None
    except Exception:
        return None


def run_once(cfg, write=True):
    path = resolve(MODEL_PATH)
    if not path.exists():
        print(f"no forecaster at {path} (run benchmarks/fl_experiment.py first)")
        return []
    model = MLP.load(path)
    now = datetime.now()
    rows = []
    for site in cfg["sites"]:
        hist = real_history(cfg, site) if write else None
        source = "real"
        if hist is None:
            hist, source = synthetic_series(site, weeks=1), "synthetic"
        fc = forecast_next_hours(model, hist, (now.hour + 1) % 24, now.weekday(), cfg["cloud"]["pricing"]["horizon_h"])
        for r in advise(fc):
            r.update(site_id=site, source=source, slot=f"{(now.hour + 1 + r['offset_h']) % 24:02d}:00")
            rows.append(r)
    if write:
        from influxdb_client import InfluxDBClient, Point
        from influxdb_client.client.write_api import SYNCHRONOUS
        ic = cfg["influxdb"]
        ts = datetime.now(timezone.utc)
        pts = [Point("pricing").tag("site_id", r["site_id"]).tag("slot", r["slot"]).tag("source", r["source"])
               .field("forecast_ots", r["forecast_ots"]).field("multiplier", r["multiplier"])
               .field("rank", r["rank"]).field("offset_h", r["offset_h"]).time(ts) for r in rows]
        with InfluxDBClient(url=ic["url"], token=ic["token"], org=ic["org"]) as c:
            c.write_api(write_options=SYNCHRONOUS).write(bucket=ic["bucket"], org=ic["org"], record=pts)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=float, default=0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    while True:
        try:
            rows = run_once(cfg, write=not a.dry_run)
            print(f"pricing: wrote {len(rows)} slot rows")
        except Exception as e:
            print(f"pricing error: {e}")
        if not a.loop:
            break
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
