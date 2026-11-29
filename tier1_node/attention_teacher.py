"""Attention estimation: MediaPipe FaceMesh landmarks -> head pose (yaw/pitch) -> looking yes/no.

Head pose is computed from the face-plane normal of 3D landmarks (x, y in pixels; z from MediaPipe,
same scale as x). No identity, no demographics, no crops stored: only (bbox, yaw, pitch, looking).
"""
from __future__ import annotations

import cv2
import numpy as np

L_EYE, R_EYE, FOREHEAD, CHIN = 33, 263, 10, 152


def head_pose(pts: np.ndarray) -> tuple[float, float]:
    """pts: [468, 3] landmark array (pixels). Returns (yaw_deg, pitch_deg); (0, 0) = facing camera."""
    right = pts[R_EYE] - pts[L_EYE]
    down = pts[CHIN] - pts[FOREHEAD]
    n = np.cross(right, down)
    n = n / (np.linalg.norm(n) + 1e-9)
    yaw = float(np.degrees(np.arctan2(n[0], n[2])))
    pitch = float(np.degrees(np.arctan2(-n[1], np.hypot(n[0], n[2]))))
    return yaw, pitch


class AttentionTeacher:
    def __init__(self, yaw_threshold=30, pitch_threshold=20, max_faces=5):
        import mediapipe as mp  # lazy: heavy import, only on pedestrian sites
        self.yaw_thr = yaw_threshold
        self.pitch_thr = pitch_threshold
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=max_faces, refine_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def is_looking(self, yaw: float, pitch: float) -> bool:
        return abs(yaw) < self.yaw_thr and abs(pitch) < self.pitch_thr

    def detect_faces(self, frame: np.ndarray) -> list[dict]:
        h, w = frame.shape[:2]
        res = self.face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        faces = []
        for lms in res.multi_face_landmarks or []:
            pts = np.array([(p.x * w, p.y * h, p.z * w) for p in lms.landmark], dtype=np.float64)
            yaw, pitch = head_pose(pts)
            x1, y1 = pts[:, :2].min(0)
            x2, y2 = pts[:, :2].max(0)
            bbox = (max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2)))
            faces.append({"bbox": bbox, "yaw": yaw, "pitch": pitch, "looking": self.is_looking(yaw, pitch)})
        return faces


def match_faces_to_tracks(tracks, faces, radius_px: float) -> dict[int, bool]:
    """Assign each face to the person track whose upper body contains/near it. Returns tid -> looking."""
    out: dict[int, bool] = {}
    for tid, b in tracks:
        x1, y1, x2, y2 = b[:4]
        head = ((x1 + x2) / 2, y1 + 0.15 * (y2 - y1))
        best, best_d = None, radius_px
        for f in faces:
            fx1, fy1, fx2, fy2 = f["bbox"]
            inside = x1 <= (fx1 + fx2) / 2 <= x2 and y1 <= (fy1 + fy2) / 2 <= y2
            d = float(np.hypot((fx1 + fx2) / 2 - head[0], (fy1 + fy2) / 2 - head[1]))
            if inside:
                d = min(d, radius_px * 0.5)
            if d < best_d:
                best, best_d = f, d
        out[tid] = bool(best and best["looking"])
    return out


def blur_faces(frame: np.ndarray, faces) -> np.ndarray:
    for f in faces:
        x1, y1, x2, y2 = f["bbox"]
        roi = frame[y1:y2, x1:x2]
        if roi.size:
            frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (51, 51), 30)
    return frame
