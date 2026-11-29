"""Edge health monitor: camera blocked, frozen frames, detection drop, display stall.

Pure-python checks on cheap per-frame statistics (no frames leave the device).
Each alert type has a cooldown so a persistent fault does not flood MQTT.
"""
from __future__ import annotations

import hashlib
import time
from collections import deque

import cv2
import numpy as np


def small_gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def frame_stats(frame: np.ndarray) -> tuple[float, float, str]:
    gray = small_gray(frame)
    return float(gray.mean()), float(gray.var()), hashlib.md5(gray.tobytes(), usedforsecurity=False).hexdigest()


class HealthMonitor:
    def __init__(self, cfg: dict, clock=time.time):
        self.dark = cfg["dark_brightness"]
        self.min_var = cfg["min_variance"]
        self.frozen_n = cfg["frozen_frames"]
        self.drop_ratio = cfg["drop_ratio"]
        self.stall_s = cfg["display_stall_s"]
        self.cooldown = cfg["alert_cooldown_s"]
        self.baseline = deque(maxlen=cfg["baseline_windows"])
        self.clock = clock
        self.last_hash = None
        self.prev_small = None
        self.activity: list[float] = []      # per-frame mean abs difference (scene motion)
        self.min_activity = cfg.get("min_activity", 2.0)
        self.drop_windows = cfg.get("drop_windows", 2)
        self._low_windows = 0
        self.same_count = 0
        self.last_display = clock()
        self.display_enabled = False
        self._last_alert: dict[str, float] = {}
        self.active: set[str] = set()

    def _raise(self, kind: str, detail: str, alerts: list) -> None:
        self.active.add(kind)
        now = self.clock()
        if now - self._last_alert.get(kind, -1e9) >= self.cooldown:
            self._last_alert[kind] = now
            alerts.append({"type": kind, "detail": detail, "ts": round(now, 3)})

    def _clear(self, kind: str) -> None:
        self.active.discard(kind)

    def check_frame(self, frame: np.ndarray) -> list[dict]:
        alerts: list[dict] = []
        gray = small_gray(frame)
        mean, var = float(gray.mean()), float(gray.var())
        h = hashlib.md5(gray.tobytes(), usedforsecurity=False).hexdigest()
        if self.prev_small is not None:
            self.activity.append(float(np.abs(gray.astype(np.int16) - self.prev_small).mean()))
        self.prev_small = gray.astype(np.int16)
        if mean < self.dark or var < self.min_var:
            self._raise("camera_blocked", f"brightness={mean:.0f} variance={var:.0f}", alerts)
        else:
            self._clear("camera_blocked")
        self.same_count = self.same_count + 1 if h == self.last_hash else 0
        self.last_hash = h
        if self.same_count >= self.frozen_n:
            self._raise("frozen_frames", f"{self.same_count} identical frames", alerts)
        else:
            self._clear("frozen_frames")
        return alerts

    def check_window(self, detections_per_frame: float, activity: float | None = None) -> list[dict]:
        """Call once per publish window with mean detections/frame.

        A drop only counts when the scene is visibly busy (frame-difference activity above threshold):
        an empty street legitimately has 0 detections, a busy scene with 0 detections means the
        detector (or a bad model update) is failing. Requires `drop_windows` consecutive windows.
        """
        alerts: list[dict] = []
        if activity is None:
            activity = float(np.mean(self.activity)) if self.activity else 0.0
        self.activity = []
        busy = activity >= self.min_activity
        if len(self.baseline) >= 3:
            base = float(np.mean(self.baseline))
            low = busy and base >= 0.5 and detections_per_frame < self.drop_ratio * base
            self._low_windows = self._low_windows + 1 if low else 0
            if self._low_windows >= self.drop_windows:
                self._raise("detection_drop", f"{detections_per_frame:.2f}/frame vs baseline {base:.2f} "
                            f"while scene active ({activity:.1f})", alerts)
            elif not low:
                self._clear("detection_drop")
        if "detection_drop" not in self.active and busy:
            self.baseline.append(detections_per_frame)
        return alerts

    def display_tick(self) -> None:
        self.display_enabled = True
        self.last_display = self.clock()

    def check_display(self) -> list[dict]:
        alerts: list[dict] = []
        if self.display_enabled and self.clock() - self.last_display > self.stall_s:
            self._raise("display_stalled", f"no frame shown for {self.clock() - self.last_display:.1f}s", alerts)
        else:
            self._clear("display_stalled")
        return alerts
