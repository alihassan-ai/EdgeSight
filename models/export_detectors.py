#!/usr/bin/env python3
"""Export YOLOv8n to ONNX variants: FP32@640, FP32@320, INT8@320 (onnxruntime static PTQ).

Calibration: ~200 frames sampled uniformly from data/videos/*.mp4 (letterboxed to 320).
Run: python -m models.export_detectors
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from tier1_node.detector import preprocess

OUT = Path("models/onnx")
VIDEOS = sorted(Path("data/videos").glob("*.mp4"))
N_CALIB = 200


def export_fp32(imgsz: int) -> Path:
    from ultralytics import YOLO
    dst = OUT / f"yolov8n_fp32_{imgsz}.onnx"
    if dst.exists():
        return dst
    model = YOLO("models/yolov8n.pt") if Path("models/yolov8n.pt").exists() else YOLO("yolov8n.pt")
    p = model.export(format="onnx", imgsz=imgsz, opset=13, simplify=True, dynamic=False)
    shutil.move(p, dst)
    if Path("yolov8n.pt").exists():
        shutil.move("yolov8n.pt", "models/yolov8n.pt")
    return dst


def calib_frames(n=N_CALIB):
    frames = []
    per = max(1, n // max(1, len(VIDEOS)))
    for v in VIDEOS:
        cap = cv2.VideoCapture(str(v))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for idx in np.linspace(0, total - 1, per).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if ok:
                frames.append(f)
        cap.release()
    return frames[:n]


class Reader(CalibrationDataReader):
    def __init__(self, frames, imgsz, name):
        self.it = iter([{name: preprocess(f, imgsz)[0]} for f in frames])

    def get_next(self):
        return next(self.it, None)


def export_int8(fp32: Path, imgsz: int) -> Path:
    dst = OUT / f"yolov8n_int8_{imgsz}.onnx"
    pre = OUT / f"_pre_{imgsz}.onnx"
    quant_pre_process(str(fp32), str(pre))
    import onnx
    name = onnx.load(str(pre)).graph.input[0].name
    frames = calib_frames()
    print(f"calibrating with {len(frames)} frames from {len(VIDEOS)} videos")
    # Keep the detection head (last Concat/Split/Sigmoid of box decoding) in FP32 for accuracy;
    # quantize Conv weights per-channel, QDQ format.
    quantize_static(str(pre), str(dst), Reader(frames, imgsz, name),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "Mul", "Add"],
                    nodes_to_exclude=_head_nodes(pre))
    pre.unlink(missing_ok=True)
    return dst


def _head_nodes(path):
    """Exclude the final DFL / box-decode nodes (model.22) — quantizing them wrecks box coords."""
    import onnx
    g = onnx.load(str(path)).graph
    return [n.name for n in g.node if "/model.22/" in n.name and ("dfl" in n.name.lower() or n.op_type in ("Mul", "Add", "Sub", "Div"))]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f640 = export_fp32(640)
    f320 = export_fp32(320)
    i320 = export_int8(f320, 320)
    for p in (f640, f320, i320):
        print(f"{p}  {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
