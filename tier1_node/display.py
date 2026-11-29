#!/usr/bin/env python3
"""Billboard display rotating ad creatives."""
import cv2
import yaml
import sqlite3
import time
from pathlib import Path
from datetime import datetime

class BillboardDisplay:
    def __init__(self, config_path="config.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        self.duration = cfg["tier1"]["display"]["creative_duration_s"]
        self.fullscreen = cfg["tier1"]["display"]["fullscreen"]
        self.db_path = Path(cfg["tier1"]["metrics"]["db_path"])
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.creative_ids = ["coffee", "phone", "sneaker", "food"]
        self.creatives = {cid: cv2.imread(f"assets/ads/{cid}.png") for cid in self.creative_ids}
        self.current_idx = 0
        self.last_change = time.time()

        self._init_db()
        cv2.namedWindow("EdgeSight Billboard", cv2.WINDOW_NORMAL)
        if self.fullscreen:
            cv2.setWindowProperty("EdgeSight Billboard", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""CREATE TABLE IF NOT EXISTS creative_log (
            timestamp TEXT, creative_id TEXT
        )""")
        conn.commit()
        conn.close()

    def _log_change(self, creative_id):
        ts = datetime.now().isoformat()
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT INTO creative_log VALUES (?, ?)", (ts, creative_id))
        conn.commit()
        conn.close()
        print(f"{ts} → {creative_id}")

    def set_creative(self, creative_id):
        """Hook for bandit."""
        if creative_id in self.creative_ids:
            self.current_idx = self.creative_ids.index(creative_id)
            self.last_change = time.time()
            self._log_change(creative_id)

    def run(self):
        # Log initial
        self._log_change(self.creative_ids[self.current_idx])

        while True:
            now = time.time()
            if now - self.last_change >= self.duration:
                self.current_idx = (self.current_idx + 1) % len(self.creative_ids)
                cid = self.creative_ids[self.current_idx]
                self._log_change(cid)
                self.last_change = now

            cv2.imshow("EdgeSight Billboard", self.creatives[self.creative_ids[self.current_idx]])
            key = cv2.waitKey(100)
            if key == 27:  # Esc
                break

        cv2.destroyAllWindows()

if __name__ == "__main__":
    disp = BillboardDisplay()
    disp.run()
