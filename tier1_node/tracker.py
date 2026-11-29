"""Simple tracker wrapper for YOLO detections."""
from collections import defaultdict
import numpy as np

class SimpleTracker:
    """Ephemeral track IDs using IOU matching."""
    def __init__(self, iou_threshold=0.3):
        self.tracks = {}  # track_id -> bbox
        self.next_id = 1
        self.iou_threshold = iou_threshold

    def update(self, detections):
        """detections: list of [x1,y1,x2,y2,conf,cls]"""
        if len(self.tracks) == 0:
            for det in detections:
                self.tracks[self.next_id] = det[:4]
                self.next_id += 1
            return [(tid, bbox) for tid, bbox in self.tracks.items()]

        # Match detections to tracks via IOU
        matched = set()
        new_tracks = {}

        for det in detections:
            best_iou = 0
            best_tid = None
            for tid, tbbox in self.tracks.items():
                iou = self._iou(det[:4], tbbox)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_iou > self.iou_threshold:
                new_tracks[best_tid] = det[:4]
                matched.add(best_tid)
            else:
                new_tracks[self.next_id] = det[:4]
                self.next_id += 1

        self.tracks = new_tracks
        return [(tid, bbox) for tid, bbox in self.tracks.items()]

    def _iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return iou
