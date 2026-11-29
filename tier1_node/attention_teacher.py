"""Attention estimation: face -> head pose (yaw/pitch) -> looking yes/no.

Backends (config node.attention.backend):
  detection (default): MediaPipe full-range face detector (works to ~5 m) + 6 keypoints; yaw/pitch from
             the nose offset relative to eyes/mouth using a simple face-geometry model.
  mesh     : MediaPipe FaceMesh (468 3-D landmarks, short range ~2 m); pose from the face-plane normal.
No identity, no demographics, no crops stored: only (bbox, yaw, pitch, looking).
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


# face geometry (cm): eye half-distance 3.2, nose protrusion 2.0, eye->nose 4.0, eye->mouth 7.0
_K_YAW = 2.0 / 6.4
_PITCH0, _K_PITCH = 4.0 / 7.0, 2.0 / 7.0


def head_pose_keypoints(r_eye, l_eye, nose, mouth) -> tuple[float, float]:
    """Yaw/pitch (deg) from 4 face keypoints (pixels). (0, 0) = facing the camera."""
    r_eye, l_eye, nose, mouth = (np.asarray(p, dtype=float) for p in (r_eye, l_eye, nose, mouth))
    mid = (r_eye + l_eye) / 2
    eye_d = np.linalg.norm(l_eye - r_eye) + 1e-6
    yaw = float(np.degrees(np.arctan(((nose[0] - mid[0]) / eye_d) / _K_YAW)))
    em = mouth[1] - mid[1]
    ratio = (nose[1] - mid[1]) / em if abs(em) > 1e-6 else _PITCH0
    pitch = float(np.degrees(np.arctan((ratio - _PITCH0) / _K_PITCH)))
    return yaw, pitch


class AttentionTeacher:
    def __init__(self, yaw_threshold=30, pitch_threshold=20, max_faces=5, backend="detection"):
        import mediapipe as mp  # lazy: heavy import, only on pedestrian sites
        self.yaw_thr = yaw_threshold
        self.pitch_thr = pitch_threshold
        self.backend = backend
        if backend == "mesh":
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=max_faces, refine_landmarks=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        else:
            self.face_det = mp.solutions.face_detection.FaceDetection(model_selection=1,
                                                                      min_detection_confidence=0.5)

    def is_looking(self, yaw: float, pitch: float) -> bool:
        return abs(yaw) < self.yaw_thr and abs(pitch) < self.pitch_thr

    def detect_faces(self, frame: np.ndarray) -> list[dict]:
        if self.backend != "mesh":
            return self._detect_kp(frame)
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


    def _detect_kp(self, frame):
        h, w = frame.shape[:2]
        res = self.face_det.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        faces = []
        for d in res.detections or []:
            bb = d.location_data.relative_bounding_box
            kp = [(p.x * w, p.y * h) for p in d.location_data.relative_keypoints]
            yaw, pitch = head_pose_keypoints(kp[0], kp[1], kp[2], kp[3])
            x1, y1 = max(0, int(bb.xmin * w)), max(0, int(bb.ymin * h))
            x2, y2 = min(w, int((bb.xmin + bb.width) * w)), min(h, int((bb.ymin + bb.height) * h))
            faces.append({"bbox": (x1, y1, x2, y2), "yaw": yaw, "pitch": pitch,
                          "looking": self.is_looking(yaw, pitch)})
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
