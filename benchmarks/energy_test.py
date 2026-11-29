#!/usr/bin/env python3
"""A8: duty-cycling energy benchmark (site_b replay node + Tier-0 PIR simulator).

Runs the SAME node for DURATION s under three motion patterns: always_on (no sensor -> never sleeps),
demo (60 s motion / 45 s none), sparse (20 s motion every 120 s). no_motion_timeout_s from config.
Measured: wall time awake/asleep (state machine) and process CPU seconds awake/asleep.
Energy ESTIMATE (model, not a power meter): Pi-4-class figures from config.yaml
  state model : E = P_active*t_awake + P_sleep*t_asleep
  CPU model   : E = P_sleep*T + (P_active-P_sleep) * cpu_s / (T * N_CORES) * T  (utilisation-scaled)
Out: results/energy.csv
python -m benchmarks.energy_test [--duration 210]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time

from common.config import ROOT, load_config

N_CORES = 4  # Raspberry Pi 4


def run(pattern: str, duration: float) -> dict:
    out = ROOT / "logs" / f"energy_{pattern}.json"
    out.unlink(missing_ok=True)
    sensor = None
    if pattern != "always_on":
        sensor = subprocess.Popen([sys.executable, "-m", "tier0_esp32.sim_sensor", "--site", "site_b",
                                   "--pattern", pattern, "--period", "1"], cwd=ROOT,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.5)
    node = subprocess.run([sys.executable, "-m", "tier1_node.run", "--site", "site_b", "--headless",
                           "--max-seconds", str(duration), "--stats-out", str(out)], cwd=ROOT,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sensor:
        sensor.terminate()
        sensor.wait()
    if node.returncode != 0 or not out.exists():
        raise RuntimeError(f"node failed for {pattern}")
    return json.loads(out.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=210)
    a = ap.parse_args()
    cfg = load_config()
    dc = cfg["dutycycle"]
    pa, ps = dc["active_power_w"], dc["sleep_power_w"]
    rows = []
    for pattern in ["always_on", "demo", "sparse"]:
        s = run(pattern, a.duration)
        T = s["wall_active_s"] + s["wall_sleep_s"]
        cpu = s["cpu_active_s"] + s["cpu_sleep_s"]
        e_state = pa * s["wall_active_s"] + ps * s["wall_sleep_s"]
        e_cpu = ps * T + (pa - ps) * min(1.0, cpu / (T * N_CORES)) * T
        rows.append({"pattern": pattern, "duration_s": round(T, 1), "awake_s": s["wall_active_s"],
                     "asleep_s": s["wall_sleep_s"], "sleep_share": round(s["wall_sleep_s"] / T, 3),
                     "transitions": s["transitions"], "frames": s["frames"],
                     "cpu_awake_s": s["cpu_active_s"], "cpu_asleep_s": s["cpu_sleep_s"], "cpu_total_s": round(cpu, 2),
                     "energy_state_model_j": round(e_state, 1), "energy_cpu_model_j": round(e_cpu, 1),
                     "no_motion_timeout_s": dc["no_motion_timeout_s"], "p_active_w": pa, "p_sleep_w": ps,
                     "note": "energy = model estimate (Pi-4-class power), CPU seconds measured on host"})
        print(rows[-1])
    base_s, base_c = rows[0]["energy_state_model_j"], rows[0]["cpu_total_s"]
    for r in rows:
        r["energy_saved_pct_vs_always_on"] = round(100 * (1 - r["energy_state_model_j"] / base_s), 1)
        r["cpu_saved_pct_vs_always_on"] = round(100 * (1 - r["cpu_total_s"] / base_c), 1)
    with open(ROOT / "results" / "energy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
