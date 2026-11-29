"""Audience metrics per publish window (all computed on-device; only aggregates leave the node).

OTS          = person tracks first seen in this window (each track counted once, ever)
impressions  = tracks whose cumulative looking time crossed min_look_s in this window (counted once)
attention    = impressions / OTS (clipped to 1; a track may convert in a later window)
avg_dwell_s  = mean cumulative looking time of impressed tracks active in this window
creative_breakdown = impressions attributed to the creative on screen when the threshold was crossed
creative_ots = tracks exposed to each creative in this window (funnel denominator)
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path


class MetricsCollector:
    def __init__(self, db_path, window_s=5, min_look_duration_s=1.0, clock=time.time):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.window_s = window_s
        self.min_look_s = min_look_duration_s
        self.clock = clock
        self.window_start = clock()
        self.track_looking_time: dict[int, float] = {}   # tracks touched this window -> cumulative look
        self.seen_before: set = set()                     # tracks counted as OTS in earlier windows
        self.impressed: set = set()                       # tracks already counted as impressions
        self.new_ots = 0
        self.breakdown: dict[str, int] = defaultdict(int)
        self.new_impressions = 0
        self.creative_ots: dict[str, set] = defaultdict(set)
        self.vehicle_ids: set = set()
        self.vehicle_stats = {"avg_speed_kmh": 0.0, "driver_exposure_s": 0.0, "speed_n": 0}
        self.detections = 0
        self.frames = 0
        with sqlite3.connect(self.db_path) as c:
            c.execute("""CREATE TABLE IF NOT EXISTS metrics (ts REAL, window_s REAL, ots INTEGER,
                impressions INTEGER, attention_rate REAL, avg_dwell_s REAL, vehicle_count INTEGER,
                creative_breakdown TEXT)""")

    @property
    def ots(self) -> int:
        return self.new_ots

    def update_track(self, track_id, looking_time, current_creative):
        """looking_time = cumulative seconds this track has looked at the screen so far."""
        if track_id not in self.track_looking_time and track_id not in self.seen_before:
            self.new_ots += 1
        self.track_looking_time[track_id] = looking_time
        self.creative_ots[current_creative].add(track_id)
        if looking_time >= self.min_look_s and track_id not in self.impressed:
            self.impressed.add(track_id)
            self.new_impressions += 1
            self.breakdown[current_creative] += 1

    def add_vehicle(self, track_id):
        self.vehicle_ids.add(track_id)

    def set_vehicle_stats(self, avg_speed_kmh: float, driver_exposure_s: float, n: int):
        self.vehicle_stats = {"avg_speed_kmh": float(avg_speed_kmh),
                              "driver_exposure_s": float(driver_exposure_s), "speed_n": int(n)}

    def add_frame(self, n_detections: int):
        self.frames += 1
        self.detections += n_detections

    def should_publish(self) -> bool:
        return (self.clock() - self.window_start) >= self.window_s

    def calculate_and_reset(self) -> dict:
        looks = self.track_looking_time
        impressions, ots = self.new_impressions, self.new_ots
        dwell = [v for t, v in looks.items() if t in self.impressed]
        breakdown = self.breakdown
        now = self.clock()
        m = {
            "ts": round(now, 3),
            "window_s": round(now - self.window_start, 2),
            "ots": ots,
            "impressions": impressions,
            "attention_rate": round(min(1.0, impressions / max(ots, 1)), 3),
            "avg_dwell_s": round(sum(dwell) / len(dwell), 2) if dwell else 0.0,
            "vehicle_count": len(self.vehicle_ids),
            "avg_speed_kmh": round(self.vehicle_stats["avg_speed_kmh"], 1),
            "driver_exposure_s": round(self.vehicle_stats["driver_exposure_s"], 1),
            "creative_breakdown": dict(breakdown),
            "creative_ots": {k: len(v) for k, v in self.creative_ots.items()},
        }
        with sqlite3.connect(self.db_path) as c:
            c.execute("INSERT INTO metrics VALUES (?,?,?,?,?,?,?,?)",
                      (m["ts"], m["window_s"], ots, impressions, m["attention_rate"], m["avg_dwell_s"],
                       m["vehicle_count"], json.dumps(m["creative_breakdown"])))
        self.window_start = now
        # tracker IDs are never reused, so only tracks active in this window can reappear
        self.seen_before = set(looks)
        self.impressed &= self.seen_before
        self.track_looking_time = {}
        self.new_ots = 0
        self.new_impressions = 0
        self.breakdown = defaultdict(int)
        self.creative_ots = defaultdict(set)
        self.vehicle_ids = set()
        self.vehicle_stats = {"avg_speed_kmh": 0.0, "driver_exposure_s": 0.0, "speed_n": 0}
        self.detections = 0
        self.frames = 0
        return m
