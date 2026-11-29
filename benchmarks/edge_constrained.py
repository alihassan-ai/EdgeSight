#!/usr/bin/env python3
"""B6: Pi-4-class constrained node — the SAME node code in Docker with --cpus=1.5 --memory=2g.

For each detector variant: run the headless node on street_b.mp4 for DURATION s, unpaced
(--no-realtime, i.e. maximum sustainable FPS), sampling `docker stats` every 2 s.
Reported: FPS (frames / wall time), CPU % (of one core; limit = 150 %), RAM (MB), plus the node's own
CPU seconds. Container joins the compose network and publishes to the fog like a real site.
Out: results/edge_constrained.csv
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
import threading
import time

from common.config import ROOT, load_config

DURATION = 90
SITE = "site_edge"


def stats_sampler(name, out, stop):
    while not stop.is_set():
        r = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{json .}}", name], capture_output=True,
                           text=True)
        try:
            d = json.loads(r.stdout)
            mem = d["MemUsage"].split("/")[0].strip()
            v = float(re.sub(r"[^0-9.]", "", mem)) * (1024 if "GiB" in mem else 1 / 1024 if "KiB" in mem else 1)
            out.append((float(d["CPUPerc"].rstrip("%")), v))
        except (ValueError, KeyError):
            pass
        time.sleep(2)


def main():
    cfg = load_config()
    subprocess.run([sys.executable, "-m", "scripts.provision", "--sites", SITE], cwd=ROOT, check=True,
                   capture_output=True)
    rows = []
    for variant in cfg["detector"]["variants"]:
        name = f"edgesight-node-bench-{variant}"
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        stats_dir = ROOT / "data" / "bench"
        stats_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["docker", "run", "--rm", "--name", name, "--cpus=1.5", "--memory=2g", "--network", "edgesight_default",
               "-e", "MQTT_HOST=mosquitto", "-e", "MQTT_TLS=1",
               "-v", f"{ROOT / 'certs' / 'ca.crt'}:/app/certs/ca.crt:ro", "-e", f"MQTT_PASS_{SITE.upper()}=" + __import__("os").environ.get(
                   f"MQTT_PASS_{SITE.upper()}", ""),
               "-v", f"{ROOT / 'data' / 'videos'}:/app/data/videos:ro",
               "-v", f"{ROOT / 'keys' / 'nodes' / (SITE + '.key')}:/app/keys/nodes/{SITE}.key:ro",
               "-v", f"{stats_dir}:/app/data/bench", "--tmpfs", "/app/data/node:uid=10002",
               "edgesight-node:latest", "--site", SITE, "--source", "data/videos/street_b.mp4", "--variant", variant,
               "--no-realtime", "--max-seconds", str(DURATION), "--stats-out", f"/app/data/bench/{variant}.json"]
        samples, stop = [], threading.Event()
        th = threading.Thread(target=stats_sampler, args=(name, samples, stop), daemon=True)
        p = subprocess.Popen(cmd, stdout=open(ROOT / "logs" / f"edge_{variant}.log", "w"), stderr=subprocess.STDOUT)
        time.sleep(3)
        th.start()
        p.wait()
        stop.set()
        th.join()
        s = json.loads((stats_dir / f"{variant}.json").read_text())
        steady = samples[2:] or samples  # skip model-load warm-up
        rows.append({"variant": variant, "cpus_limit": 1.5, "memory_limit_gb": 2, "duration_s": s["wall_s"],
                     "frames": s["frames"], "fps": round(s["frames"] / s["wall_s"], 2),
                     "cpu_pct_mean": round(sum(c for c, _ in steady) / len(steady), 1),
                     "cpu_pct_max": round(max(c for c, _ in steady), 1),
                     "ram_mb_mean": round(sum(m for _, m in steady) / len(steady), 1),
                     "ram_mb_max": round(max(m for _, m in steady), 1),
                     "node_cpu_s": round(s["cpu_user_s"] + s["cpu_system_s"], 1),
                     "records_published": s["published"], "video": "street_b.mp4 (768x432)",
                     "mode": "unpaced (max sustainable FPS)"})
        print(rows[-1], flush=True)
    with open(ROOT / "results" / "edge_constrained.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
