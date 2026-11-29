"""Lightweight IoU tracker with ephemeral IDs (no appearance features, nothing identifying).

Greedy IoU matching (highest IoU first); unmatched tracks survive `max_age` missed frames so
short detector dropouts do not create new IDs (which would inflate OTS).
"""
from __future__ import annotations

import numpy as np


class SimpleTracker:
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks: dict[int, np.ndarray] = {}   # id -> bbox (only live tracks)
        self.missed: dict[int, int] = {}
        self.next_id = 1

    @staticmethod
    def _iou(a, b) -> float:
        xA, yA = max(a[0], b[0]), max(a[1], b[1])
        xB, yB = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, xB - xA) * max(0.0, yB - yA)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return float(inter / (ua + 1e-6))

    def update(self, detections) -> list[tuple[int, np.ndarray]]:
        """detections: iterable of [x1, y1, x2, y2, conf, cls]. Returns [(track_id, det)] matched this frame."""
        dets = [np.asarray(d, dtype=np.float32) for d in detections]
        pairs = sorted(((self._iou(d[:4], tb), ti, di) for di, d in enumerate(dets)
                        for ti, tb in self.tracks.items()), reverse=True)
        used_t, used_d, out = set(), set(), []
        for iou, ti, di in pairs:
            if iou <= self.iou_threshold:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti] = dets[di][:4]
            self.missed[ti] = 0
            out.append((ti, dets[di]))
        for di, d in enumerate(dets):
            if di not in used_d:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = d[:4]
                self.missed[tid] = 0
                out.append((tid, d))
        for ti in list(self.tracks):
            if ti not in used_t and self.missed.get(ti, 0) >= 0 and all(ti != t for t, _ in out):
                self.missed[ti] += 1
                if self.missed[ti] > self.max_age:
                    del self.tracks[ti]
                    del self.missed[ti]
        return out
