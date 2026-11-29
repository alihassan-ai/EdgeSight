#!/usr/bin/env python3
"""Tier-0 sensor stub: emits the SAME MQTT messages as the ESP32 sketch (PIR motion + LDR light).

Topic: edgesight/<site>/tier0   Payload: {"site_id", "ts", "motion": bool, "light": lux-ish 0..1000, "device"}
Patterns:  demo   = 60 s people around, 45 s nobody (node sleeps after no_motion_timeout_s)
           sparse = 20 s people every 120 s (quiet site);  always = motion every message;  never = no motion;  random = seeded Bernoulli(0.5)
python -m tier0_esp32.sim_sensor --site site_c --pattern demo [--period 2] [--seconds N]
"""
from __future__ import annotations

import argparse
import json
import random
import time

from common.config import load_config
from common.mqtt import connect, make_client, topic


def motion_at(pattern: str, t: float, rng: random.Random) -> bool:
    if pattern == "always":
        return True
    if pattern == "never":
        return False
    if pattern == "random":
        return rng.random() < 0.5
    if pattern == "sparse":
        return (t % 120) < 20  # quiet site: a 20-s burst of people every 2 min
    return (t % 105) < 60  # demo


def message(site: str, motion: bool, light: float) -> dict:
    return {"site_id": site, "ts": round(time.time(), 3), "motion": motion, "light": round(light, 1),
            "device": "esp32-sim"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="site_a")
    ap.add_argument("--pattern", default="demo", choices=["demo", "sparse", "always", "never", "random"])
    ap.add_argument("--period", type=float, default=2.0)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    cfg = load_config()
    c = make_client(f"{a.site}-tier0", identity=f"{a.site}_tier0", cfg=cfg)
    connect(c, cfg)
    c.loop_start()
    rng = random.Random(a.seed)
    t0 = time.time()
    t = topic(a.site, "tier0", cfg=cfg)
    while not a.seconds or time.time() - t0 < a.seconds:
        el = time.time() - t0
        m = motion_at(a.pattern, el, rng)
        light = 400 + 300 * __import__("math").sin(el / 60)
        c.publish(t, json.dumps(message(a.site, m, light)), qos=0)
        time.sleep(a.period)
    c.loop_stop()


if __name__ == "__main__":
    main()
