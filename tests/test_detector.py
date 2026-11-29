"""ONNX detector variants load and produce valid boxes; pre/post-processing and agreement metric."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from common.config import load_config, resolve
from tier1_node.detector import Detector, agreement, iou_matrix, letterbox, postprocess

CFG = load_config()
FRAME = cv2.imread(str(Path(__file__).parent / "data" / "street_b_f200.jpg"))


@pytest.mark.parametrize("variant", list(CFG["detector"]["variants"]))
def test_variant_loads_and_detects(variant):
    spec = CFG["detector"]["variants"][variant]
    d = Detector(resolve(spec["path"]), spec["imgsz"], 0.4, version=variant)
    out = d.detect(FRAME)
    assert out.ndim == 2 and out.shape[1] == 6
    h, w = FRAME.shape[:2]
    persons = out[out[:, 5] == 0]
    assert len(persons) >= 1, "two people are visible in the test frame"
    assert np.all(out[:, 4] >= 0.4) and np.all(out[:, 4] <= 1)
    assert np.all(out[:, 2] > out[:, 0]) and np.all(out[:, 3] > out[:, 1])
    assert np.all(out[:, 0] > -5) and np.all(out[:, 2] < w + 5) and np.all(out[:, 3] < h + 5)


def test_hot_swap_keeps_running():
    v = CFG["detector"]["variants"]
    d = Detector(resolve(v["int8_320"]["path"]), 320, 0.4, version="a")
    d.swap(resolve(v["fp32_320"]["path"]), 320, "b")
    assert d.version == "b" and len(d.detect(FRAME)) >= 1
    with pytest.raises(Exception):
        d.swap(Path(__file__), 320, "broken")  # not an ONNX file
    assert d.version == "b"  # old model still active


def test_letterbox_shape():
    img, r, (px, py) = letterbox(np.zeros((432, 768, 3), np.uint8), 320)
    assert img.shape == (320, 320, 3) and r == pytest.approx(320 / 768) and px == 0 and py > 0


def test_postprocess_nms_and_filter():
    out = np.zeros((1, 84, 3), np.float32)
    for a, (cx, cls, sc) in enumerate([(100, 0, 0.9), (102, 0, 0.8), (300, 16, 0.95)]):  # 16 = dog (filtered)
        out[0, :4, a] = [cx, 100, 50, 80]
        out[0, 4 + cls, a] = sc
    d = postprocess(out, 1.0, (0, 0), 0.4)
    assert len(d) == 1 and d[0, 5] == 0 and d[0, 4] == pytest.approx(0.9)


def test_agreement_metric():
    ref = np.array([[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.9, 2]], np.float32)
    cand = np.array([[1, 1, 10, 10, 0.8, 0], [50, 50, 60, 60, 0.9, 0]], np.float32)  # 2nd: wrong group
    assert agreement(ref, cand) == (1, 2, 2)
    assert iou_matrix(ref[:, :4], ref[:, :4]).diagonal() == pytest.approx([1, 1])
    assert agreement(ref[:0], cand) == (0, 0, 2)
