"""Vehicle exposure: homography (image px -> road-plane metres) speed estimate per track.

speed    = ground-plane displacement of the bbox bottom-centre / elapsed time (over >= min_track_s)
exposure = visibility_distance_m / speed   (seconds a driver can read the billboard)
"""
from __future__ import annotations

import cv2
import numpy as np

MAX_KMH = 200.0  # discard physically implausible estimates (ID switches)


def homography_from_points(image_pts, world_pts):
    src = np.float32(image_pts)
    dst = np.float32(world_pts)
    if len(src) == 4:
        return cv2.getPerspectiveTransform(src, dst)
    H, _ = cv2.findHomography(src, dst)
    return H


def to_world(H, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


class VehicleExposure:
    def __init__(self, H=None, visibility_distance_m: float = 60.0, min_track_s: float = 0.5,
                 history_s: float = 2.0):
        self.H = H
        self.visibility_distance_m = visibility_distance_m
        self.min_track_s = min_track_s
        self.history_s = history_s
        self.positions: dict[int, list] = {}
        self.speeds: dict[int, float] = {}       # track -> m/s (latest estimate)

    @staticmethod
    def anchor(bbox, frame_wh=None, edge: int = 4):
        """Ground anchor + mode. Default bottom-centre; when the box is cut by the frame border,
        use the opposite (visible) edge so truncation is not mistaken for motion."""
        x1, y1, x2, y2 = bbox[:4]
        mx, my = "c", "b"
        ax, ay = (x1 + x2) / 2, y2
        if frame_wh is not None:
            w, h = frame_wh
            if y2 >= h - edge and y1 > edge:
                ay, my = y1, "t"
            elif y2 >= h - edge and y1 <= edge:
                my = "x"                      # cut on both sides: unusable
            if x1 <= edge < x2 < w - edge:
                ax, mx = x2, "r"
            elif x2 >= w - edge > x1 > edge:
                ax, mx = x1, "l"
            elif x1 <= edge and x2 >= w - edge:
                mx = "x"
        return (ax, ay), mx + my

    def update_track(self, track_id, bbox, t: float, frame_wh=None) -> None:
        if self.H is None:
            return
        pt, mode = self.anchor(bbox, frame_wh)
        hist = self.positions.setdefault(track_id, [])
        if "x" in mode:
            return
        if hist and hist[-1][2] != mode:   # anchor changed -> restart history (avoid fake jumps)
            hist.clear()
        hist.append((t, to_world(self.H, [pt])[0], mode))
        hist[:] = [h for h in hist if t - h[0] <= self.history_s]
        (t0, p0, _), (t1, p1, _) = hist[0], hist[-1]
        if t1 - t0 >= self.min_track_s:
            v = float(np.linalg.norm(p1 - p0) / (t1 - t0))
            if v * 3.6 <= MAX_KMH:
                self.speeds[track_id] = v

    def window_metrics(self) -> dict:
        moving = [v for v in self.speeds.values() if v > 0.5]
        if not moving:
            return {"avg_speed_kmh": 0.0, "driver_exposure_s": 0.0, "n": 0}
        exposures = [self.visibility_distance_m / v for v in moving]
        return {"avg_speed_kmh": float(np.mean(moving) * 3.6),
                "driver_exposure_s": float(np.sum(exposures)), "n": len(moving)}

    def reset_window(self, now: float | None = None) -> None:
        self.speeds.clear()
        # keep positions of live tracks so speeds continue across windows; drop stale ones
        if now is not None:
            self.positions = {k: h for k, h in self.positions.items() if h and now - h[-1][0] <= self.history_s}
