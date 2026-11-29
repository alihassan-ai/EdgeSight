"""Metrics calculation and aggregation."""
import sqlite3
import time
import json
from datetime import datetime
from collections import defaultdict
from pathlib import Path

class MetricsCollector:
    def __init__(self, db_path, window_s=60, min_look_duration_s=1.0):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.window_s = window_s
        self.min_look_s = min_look_duration_s

        # Current window tracking
        self.window_start = time.time()
        self.track_first_seen = {}
        self.track_looking_time = defaultdict(float)
        self.track_last_creative = {}
        self.vehicle_count = 0
        self.ots = 0  # opportunity to see

        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""CREATE TABLE IF NOT EXISTS metrics (
            timestamp TEXT,
            window_s INTEGER,
            ots INTEGER,
            impressions INTEGER,
            attention_rate REAL,
            avg_dwell_s REAL,
            vehicle_count INTEGER,
            creative_breakdown TEXT
        )""")
        conn.commit()
        conn.close()

    def update_track(self, track_id, looking_time, current_creative):
        """Update track data for current window."""
        if track_id not in self.track_first_seen:
            self.track_first_seen[track_id] = time.time()
            self.ots += 1

        self.track_looking_time[track_id] = looking_time
        self.track_last_creative[track_id] = current_creative

    def add_vehicle(self):
        """Increment vehicle count."""
        self.vehicle_count += 1

    def should_publish(self):
        """Check if window is complete."""
        return (time.time() - self.window_start) >= self.window_s

    def calculate_and_reset(self):
        """Calculate metrics for current window and reset."""
        # Impressions = tracks with looking_time >= threshold
        impressions = sum(1 for t in self.track_looking_time.values() if t >= self.min_look_s)

        # Attention rate
        attention_rate = (impressions / self.ots) if self.ots > 0 else 0.0

        # Average dwell (only for tracks that became impressions)
        dwell_times = [t for t in self.track_looking_time.values() if t >= self.min_look_s]
        avg_dwell = (sum(dwell_times) / len(dwell_times)) if dwell_times else 0.0

        # Per-creative breakdown
        creative_impressions = defaultdict(int)
        for tid, look_time in self.track_looking_time.items():
            if look_time >= self.min_look_s:
                creative_id = self.track_last_creative.get(tid, "unknown")
                creative_impressions[creative_id] += 1

        metrics = {
            "timestamp": datetime.now().isoformat(),
            "window_s": self.window_s,
            "ots": self.ots,
            "impressions": impressions,
            "attention_rate": round(attention_rate, 3),
            "avg_dwell_s": round(avg_dwell, 2),
            "vehicle_count": self.vehicle_count,
            "creative_breakdown": dict(creative_impressions)
        }

        # Save to DB
        conn = sqlite3.connect(self.db_path)
        conn.execute("""INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (metrics["timestamp"], metrics["window_s"], metrics["ots"],
                     metrics["impressions"], metrics["attention_rate"], metrics["avg_dwell_s"],
                     metrics["vehicle_count"], json.dumps(metrics["creative_breakdown"])))
        conn.commit()
        conn.close()

        # Reset window
        self.window_start = time.time()
        self.track_first_seen.clear()
        self.track_looking_time.clear()
        self.track_last_creative.clear()
        self.vehicle_count = 0
        self.ots = 0

        return metrics
