"""ONNX Runtime YOLOv8 detector (CPU) with hot-swappable model variants.

Variants (see config.yaml detector.variants): fp32_640, fp32_320, int8_320.
Output of detect(): np.ndarray [N, 6] = x1, y1, x2, y2, conf, cls (original image coordinates).
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# COCO ids we care about: person + vehicles (car, motorcycle, bus, truck)
PERSON = 0
VEHICLES = (2, 3, 5, 7)
KEEP_CLASSES = (PERSON,) + VEHICLES


def letterbox(img: np.ndarray, size: int):
    """Resize keeping aspect ratio and pad to size x size. Returns (img, scale, (padx, pady))."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padx, pady = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[pady:pady + nh, padx:padx + nw] = resized
    return out, r, (padx, pady)


def preprocess(img: np.ndarray, size: int):
    lb, r, pad = letterbox(img, size)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0  # BGR->RGB, NCHW
    return np.ascontiguousarray(x), r, pad


def postprocess(out: np.ndarray, r: float, pad, conf_thr: float, iou_thr: float = 0.45,
                classes=KEEP_CLASSES) -> np.ndarray:
    """out: [1, 84, A] YOLOv8 head (cx, cy, w, h, 80 class scores)."""
    pred = out[0].T  # [A, 84]
    scores = pred[:, 4:]
    cls = scores.argmax(1)
    conf = scores[np.arange(len(cls)), cls]
    m = (conf >= conf_thr) & np.isin(cls, classes)
    if not m.any():
        return np.zeros((0, 6), dtype=np.float32)
    p, conf, cls = pred[m], conf[m], cls[m]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    x1 = (cx - w / 2 - pad[0]) / r
    y1 = (cy - h / 2 - pad[1]) / r
    x2 = (cx + w / 2 - pad[0]) / r
    y2 = (cy + h / 2 - pad[1]) / r
    boxes = np.stack([x1, y1, x2, y2], 1)
    keep = []
    for c in np.unique(cls):  # class-wise NMS
        idx = np.where(cls == c)[0]
        b = boxes[idx]
        xywh = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
        k = cv2.dnn.NMSBoxes(xywh.tolist(), conf[idx].tolist(), conf_thr, iou_thr)
        keep.extend(idx[np.array(k).flatten()].tolist() if len(k) else [])
    keep = np.array(sorted(keep), dtype=int)
    return np.concatenate([boxes[keep], conf[keep, None], cls[keep, None].astype(np.float32)], 1).astype(np.float32)


class Detector:
    """Thread-safe ONNX detector. swap() replaces the session atomically (OTA hot-swap)."""

    def __init__(self, model_path: str | Path, imgsz: int, conf_thr: float = 0.4,
                 version: str = "builtin", threads: int = 2):
        self.conf_thr = conf_thr
        self.threads = threads
        self._lock = threading.Lock()
        self._load(model_path, imgsz, version)

    def _make_session(self, model_path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])

    def _load(self, model_path, imgsz, version):
        sess = self._make_session(model_path)
        self._sess, self.imgsz, self.version = sess, int(imgsz), version
        self.model_path = str(model_path)
        self._input = sess.get_inputs()[0].name

    def swap(self, model_path, imgsz, version):
        """Load the new model first, then atomically replace (no restart, no downtime)."""
        sess = self._make_session(model_path)  # raises if invalid -> old model keeps running
        with self._lock:
            self._sess, self.imgsz, self.version = sess, int(imgsz), version
            self.model_path = str(model_path)
            self._input = sess.get_inputs()[0].name

    def detect(self, img: np.ndarray) -> np.ndarray:
        with self._lock:
            sess, size, name = self._sess, self.imgsz, self._input
        x, r, pad = preprocess(img, size)
        out = sess.run(None, {name: x})[0]
        return postprocess(out, r, pad, self.conf_thr)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def class_group(c) -> str:
    return "person" if int(c) == PERSON else "vehicle"


def agreement(ref: np.ndarray, cand: np.ndarray, iou_thr: float = 0.5):
    """Greedy one-to-one matching per group (person / vehicle). Returns (matched, n_ref, n_cand)."""
    matched = 0
    for g in ("person", "vehicle"):
        r = ref[[class_group(c) == g for c in ref[:, 5]]] if len(ref) else ref
        c = cand[[class_group(k) == g for k in cand[:, 5]]] if len(cand) else cand
        if len(r) == 0 or len(c) == 0:
            continue
        m = iou_matrix(r[:, :4], c[:, :4])
        used = set()
        for i in np.argsort(-r[:, 4]):
            j = int(np.argmax(np.where([k in used for k in range(len(c))], -1, m[i])))
            if m[i, j] >= iou_thr and j not in used:
                used.add(j)
                matched += 1
    return matched, len(ref), len(cand)
