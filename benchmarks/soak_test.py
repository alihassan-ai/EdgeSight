#!/usr/bin/env python3
"""B3: soak test — sample the running `make demo` system every INTERVAL s for DURATION s.

Per node process: CPU %, RSS MB, FPS (from its heartbeat). Per container: CPU %, memory MB (docker stats).
System: metric messages received by the fog in the interval, verified %, rejections, error lines in logs.
Memory growth flag: mean RSS of the last 5 min vs first 5 min (> 10 % => FLAG).
Out: results/soak_test.csv, results/soak_summary.csv, results/plots/soak_test.png
python -m benchmarks.soak_test [--duration 1920] [--interval 30]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path

import matplotlib
import psutil
from influxdb_client import InfluxDBClient

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROOT, load_config  # noqa: E402

ERR = re.compile(r"Traceback|\bERROR\b|Exception")


def node_procs():
    out = {}
    for p in (ROOT / "logs").glob("site_*.pid"):
        try:
            out[p.stem] = psutil.Process(int(p.read_text()))
            out[p.stem].cpu_percent(None)
        except (psutil.Error, ValueError):
            pass
    return out


def docker_stats():
    r = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}"], capture_output=True, text=True,
                       timeout=60)
    out = {}
    for line in r.stdout.splitlines():
        d = json.loads(line)
        if not d["Name"].startswith("edgesight-"):
            continue
        mem = d["MemUsage"].split("/")[0].strip()
        val = float(re.sub(r"[^0-9.]", "", mem))
        mb = val * (1024 if "GiB" in mem else 1 / 1024 if "KiB" in mem else 1)
        out[d["Name"].replace("edgesight-", "")] = (float(d["CPUPerc"].rstrip("%")), round(mb, 1))
    return out


def error_lines():
    n = 0
    for f in (ROOT / "logs").glob("site_*.log"):
        n += sum(1 for line in f.read_text(errors="ignore").splitlines() if ERR.search(line))
    r = subprocess.run(["docker", "logs", "edgesight-fog"], capture_output=True, text=True, timeout=30)
    n += sum(1 for line in (r.stdout + r.stderr).splitlines() if ERR.search(line))
    return n


def influx_sample(q, ic, interval):
    flux = f'''from(bucket:"{ic['bucket']}") |> range(start: -{int(interval)}s)
      |> filter(fn:(r)=> r._measurement=="integrity" and r._field=="count" and r.kind=="metrics")
      |> group(columns:["outcome"]) |> sum()'''
    res = {r.values["outcome"]: r.get_value() for t in q.query(flux) for r in t.records}
    fps = {}
    for t in q.query(f'''from(bucket:"{ic['bucket']}") |> range(start:-60s)
          |> filter(fn:(r)=> r._measurement=="node_status" and r._field=="fps") |> last()'''):
        for r in t.records:
            fps[r.values["site_id"]] = r.get_value()
    return res, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=1920)
    ap.add_argument("--interval", type=float, default=30)
    a = ap.parse_args()
    cfg = load_config()
    ic = cfg["influxdb"]
    q = InfluxDBClient(url=ic["url"], token=ic["token"], org=ic["org"]).query_api()
    procs = node_procs()
    sites = sorted(procs)
    err0 = error_lines()
    rows = []
    t0 = time.time()
    while time.time() - t0 < a.duration:
        time.sleep(a.interval)
        row = {"elapsed_s": round(time.time() - t0)}
        for s, p in procs.items():
            try:
                row[f"{s}_cpu_pct"] = round(p.cpu_percent(None), 1)
                row[f"{s}_rss_mb"] = round(p.memory_info().rss / 1e6, 1)
                row[f"{s}_alive"] = 1
            except psutil.Error:
                row[f"{s}_cpu_pct"], row[f"{s}_rss_mb"], row[f"{s}_alive"] = 0, 0, 0
        res, fps = influx_sample(q, ic, a.interval)
        for s in sites:
            row[f"{s}_fps"] = fps.get(s, "")
        for name, (c, m) in docker_stats().items():
            row[f"ctr_{name}_cpu_pct"], row[f"ctr_{name}_mem_mb"] = c, m
        tot = sum(res.values())
        row["metric_msgs"] = tot
        row["verified_pct"] = round(100 * res.get("verified", 0) / tot, 2) if tot else ""
        row["rejected"] = res.get("rejected", 0)
        row["new_error_lines"] = error_lines() - err0
        rows.append(row)
        print(row, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "elapsed_s", k))
    with open(ROOT / "results" / "soak_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # summary + memory growth flag
    win = max(1, int(300 / a.interval))
    summ = []
    for s in sites:
        rss = [r[f"{s}_rss_mb"] for r in rows if r.get(f"{s}_alive")]
        first, last = sum(rss[:win]) / len(rss[:win]), sum(rss[-win:]) / len(rss[-win:])
        g = 100 * (last - first) / first
        cpu = [r[f"{s}_cpu_pct"] for r in rows]
        fpsv = [r[f"{s}_fps"] for r in rows if r[f"{s}_fps"] != ""]
        summ.append({"process": s, "samples": len(rows), "alive_all_samples": all(r[f"{s}_alive"] for r in rows),
                     "rss_first5min_mb": round(first, 1), "rss_last5min_mb": round(last, 1),
                     "rss_growth_pct": round(g, 1), "flag_mem_growth_gt10pct": g > 10,
                     "cpu_mean_pct": round(sum(cpu) / len(cpu), 1),
                     "fps_mean": round(sum(fpsv) / len(fpsv), 2) if fpsv else ""})
    for c in sorted({k[4:-7] for k in keys if k.startswith("ctr_") and k.endswith("_mem_mb")}):
        m = [r.get(f"ctr_{c}_mem_mb") for r in rows if r.get(f"ctr_{c}_mem_mb") is not None]
        first, last = sum(m[:win]) / len(m[:win]), sum(m[-win:]) / len(m[-win:])
        g = 100 * (last - first) / first if first else 0
        summ.append({"process": f"container:{c}", "samples": len(m), "alive_all_samples": len(m) == len(rows),
                     "rss_first5min_mb": round(first, 1), "rss_last5min_mb": round(last, 1),
                     "rss_growth_pct": round(g, 1), "flag_mem_growth_gt10pct": g > 10,
                     "cpu_mean_pct": round(sum(r.get(f"ctr_{c}_cpu_pct", 0) for r in rows) / len(rows), 1),
                     "fps_mean": ""})
    msgs = sum(r["metric_msgs"] for r in rows)
    ver = [r["verified_pct"] for r in rows if r["verified_pct"] != ""]
    summ.append({"process": "SYSTEM", "samples": len(rows), "alive_all_samples": "",
                 "rss_first5min_mb": "", "rss_last5min_mb": "", "rss_growth_pct": "",
                 "flag_mem_growth_gt10pct": "", "cpu_mean_pct": "",
                 "fps_mean": f"msgs={msgs}; verified_pct_mean={sum(ver) / len(ver):.2f}; "
                             f"rejected={sum(r['rejected'] for r in rows)}; new_error_lines={rows[-1]['new_error_lines']}"})
    with open(ROOT / "results" / "soak_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    t = [r["elapsed_s"] / 60 for r in rows]
    for s in sites:
        ax[0].plot(t, [r[f"{s}_rss_mb"] for r in rows], label=s)
        ax[1].plot(t, [r[f"{s}_cpu_pct"] for r in rows], label=s)
    ax[2].plot(t, [r["metric_msgs"] for r in rows], color="k", label="metric msgs / interval")
    ax2 = ax[2].twinx()
    ax2.plot(t, [r["verified_pct"] or 0 for r in rows], color="#73BF69", label="verified %")
    ax2.set_ylim(0, 105)
    ax[0].set_title("Node RSS (MB)")
    ax[1].set_title("Node CPU (% of one core)")
    ax[2].set_title("Fog ingest")
    for x in ax:
        x.set_xlabel("minutes")
        x.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "plots" / "soak_test.png", dpi=150)
    for s_ in summ:
        print(s_)


if __name__ == "__main__":
    main()
