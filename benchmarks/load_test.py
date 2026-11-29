#!/usr/bin/env python3
"""B5: load test — N concurrent simulated billboard sites (real node processes replaying videos).

Each node runs the full pipeline (detector, tracker, attention, signing) with publish_interval 1 s so
the fog receives >= 1000 signed metric records quickly. End-to-end latency = fog-side time of the
InfluxDB write minus the node's record timestamp (same host clock), stored by the fog as
integrity.e2e_latency_ms. Throughput = verified records per second at the fog.
Out: results/load_test.csv, results/load_test_summary.csv, results/plots/load_test.png
python -m benchmarks.load_test [--sites 8] [--duration 170]
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time

import matplotlib
import numpy as np
import yaml
from influxdb_client import InfluxDBClient

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROOT, load_config  # noqa: E402

VIDEOS = ["data/videos/street_b.mp4", "data/videos/street_c.mp4", "data/videos/traffic.mp4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", type=int, default=8)
    ap.add_argument("--duration", type=float, default=170)
    a = ap.parse_args()
    cfg = load_config()
    sites = [f"load_{i}" for i in range(1, a.sites + 1)]
    subprocess.run([sys.executable, "-m", "scripts.provision", "--sites", *sites], cwd=ROOT, check=True,
                   capture_output=True)
    raw = yaml.safe_load((ROOT / "config.yaml").read_text())
    raw["node"]["publish_interval_s"] = 1
    for i, s in enumerate(sites):
        v = VIDEOS[i % len(VIDEOS)]
        raw["sites"][s] = {"source": v, "display": False, "kind": "traffic" if "traffic" in v else "pedestrian"}
    lc = ROOT / "data" / "loadtest_config.yaml"
    lc.write_text(yaml.safe_dump(raw))
    env = {**os.environ, "EDGESIGHT_CONFIG": str(lc)}
    t_start = time.time()
    procs = [subprocess.Popen([sys.executable, "-m", "tier1_node.run", "--site", s, "--headless",
                               "--max-seconds", str(a.duration)], cwd=ROOT, env=env,
                              stdout=open(ROOT / "logs" / f"{s}.log", "w"), stderr=subprocess.STDOUT) for s in sites]
    for p in procs:
        p.wait()
    time.sleep(10)
    ic = cfg["influxdb"]
    q = InfluxDBClient(url=ic["url"], token=ic["token"], org=ic["org"]).query_api()
    flux = f'''from(bucket:"{ic['bucket']}") |> range(start: {int(t_start) - 5})
      |> filter(fn:(r)=> r._measurement=="integrity" and r.kind=="metrics" and r.site_id =~ /^load_/
                and (r._field=="e2e_latency_ms" or r._field=="seq"))
      |> pivot(rowKey:["_time","site_id","outcome"], columnKey:["_field"], valueColumn:"_value")'''
    rows = []
    for t in q.query(flux):
        for r in t.records:
            rows.append({"time": r.get_time().timestamp(), "site_id": r.values["site_id"], "result": r.values["outcome"],
                         "seq": int(r.values.get("seq") or 0), "e2e_latency_ms": r.values.get("e2e_latency_ms")})
    rows.sort(key=lambda r: r["time"])
    with open(ROOT / "results" / "load_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lat = np.array([r["e2e_latency_ms"] for r in rows if r["e2e_latency_ms"] is not None])
    ver = sum(r["result"] == "verified" for r in rows)
    span = rows[-1]["time"] - rows[0]["time"]
    summary = {"sites": a.sites, "duration_s": a.duration, "messages": len(rows), "verified": ver,
               "verified_pct": round(100 * ver / len(rows), 2), "throughput_msg_per_s": round(len(rows) / span, 2),
               "latency_p50_ms": round(float(np.percentile(lat, 50)), 1),
               "latency_p95_ms": round(float(np.percentile(lat, 95)), 1),
               "latency_p99_ms": round(float(np.percentile(lat, 99)), 1),
               "latency_max_ms": round(float(lat.max()), 1), "publish_interval_s": 1,
               "note": "all processes on one laptop (i9-9980HK); latency = node window timestamp -> fog InfluxDB write"}
    with open(ROOT / "results" / "load_test_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        w.writeheader()
        w.writerow(summary)
    print(summary)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    srt = np.sort(lat)
    ax[0].plot(srt, np.arange(1, len(srt) + 1) / len(srt), color="#5794F2")
    for p, c in [(50, "#73BF69"), (95, "#FF9830"), (99, "#F2495C")]:
        v = np.percentile(lat, p)
        ax[0].axvline(v, color=c, ls="--", label=f"p{p} = {v:.0f} ms")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("end-to-end latency (ms, log)")
    ax[0].set_ylabel("CDF")
    ax[0].set_title(f"Node → fog → InfluxDB latency ({len(lat)} msgs, {a.sites} sites)")
    ax[0].legend()
    t0 = rows[0]["time"]
    bins = np.arange(0, span + 10, 10)
    ax[1].hist([r["time"] - t0 for r in rows], bins=bins, color="#B877D9")
    ax[1].set_xlabel("seconds")
    ax[1].set_ylabel("records per 10 s")
    ax[1].set_title(f"Fog ingest throughput (mean {summary['throughput_msg_per_s']} msg/s)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "plots" / "load_test.png", dpi=150)


if __name__ == "__main__":
    main()
