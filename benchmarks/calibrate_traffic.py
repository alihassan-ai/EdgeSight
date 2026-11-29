#!/usr/bin/env python3
"""A3: calibrate the traffic-camera homography from a known object size, then measure speeds.

traffic.mp4 is a near top-down (nadir) view, so the image->ground mapping is approximately a
uniform scale. Scale is estimated from the detected cars themselves: median long side of
un-truncated car boxes (px) <-> typical car length CAR_LENGTH_M (assumption, documented).
Outputs:
  config.yaml vehicles.homography.site_traffic (image/world point pairs)
  results/traffic_calibration.csv   per-track speed estimates
  report/figures/calibration.png    frame with metric grid + speed histogram
python -m benchmarks.calibrate_traffic [--variant fp32_640]
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROOT, load_config, resolve  # noqa: E402
from tier1_node.detector import VEHICLES, Detector  # noqa: E402
from tier1_node.tracker import SimpleTracker  # noqa: E402
from tier1_node.vehicles import VehicleExposure, homography_from_points  # noqa: E402

CAR_LENGTH_M = 4.5   # typical compact/mid-size car length (e.g. Toyota Prius 4.54 m)
EDGE = 4             # px margin: boxes touching the frame border are truncated -> ignored


def detect_all(video, det):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, still = [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if still is None or len(frames) == 200:
            still = f.copy()
        d = det.detect(f)
        frames.append(d[np.isin(d[:, 5].astype(int), VEHICLES)] if len(d) else d)
    h, w = still.shape[:2]
    return frames, fps, (w, h), still


def untruncated(b, w, h):
    return b[0] > EDGE and b[1] > EDGE and b[2] < w - EDGE and b[3] < h - EDGE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="fp32_640")
    ap.add_argument("--conf", type=float, default=None, help="default: sites.site_traffic.conf_threshold")
    a = ap.parse_args()
    cfg = load_config()
    spec = cfg["detector"]["variants"][a.variant]
    conf = a.conf or cfg["sites"]["site_traffic"].get("conf_threshold", cfg["detector"]["conf_threshold"])
    det = Detector(resolve(spec["path"]), spec["imgsz"], conf)
    video = ROOT / cfg["sites"]["site_traffic"]["source"]
    frames, fps, (w, h), still = detect_all(video, det)
    longs = [max(b[2] - b[0], b[3] - b[1]) for d in frames for b in d if untruncated(b, w, h)]
    if not longs:
        raise SystemExit("no untruncated cars detected")
    px_len = float(np.median(longs))
    m_per_px = CAR_LENGTH_M / px_len
    image = [[0, 0], [w, 0], [w, h], [0, h]]
    world = [[0, 0], [w * m_per_px, 0], [w * m_per_px, h * m_per_px], [0, h * m_per_px]]
    H = homography_from_points(image, world)
    print(f"{len(longs)} car boxes, median long side {px_len:.1f}px -> {m_per_px * 100:.2f} cm/px")

    # speeds with the same tracker + exposure code the node uses, video time base
    tr = SimpleTracker()
    ve = VehicleExposure(H, cfg["vehicles"]["visibility_distance_m"], cfg["vehicles"]["min_track_s"])
    per_track: dict[int, list] = {}
    for i, d in enumerate(frames):
        t = i / fps
        for tid, b in tr.update(list(d)):
            ve.update_track(tid, b, t, (w, h))
            if tid in ve.speeds:
                per_track.setdefault(tid, []).append(ve.speeds[tid] * 3.6)
    rows = [(tid, len(v), float(np.median(v))) for tid, v in per_track.items() if len(v) >= 3]
    out = ROOT / "results" / "traffic_calibration.csv"
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["track_id", "n_estimates", "median_speed_kmh", "m_per_px", "car_length_m_assumed",
                     "detector", "video"])
        for r in rows:
            wr.writerow([r[0], r[1], round(r[2], 2), round(m_per_px, 5), CAR_LENGTH_M, a.variant, video.name])
    sp = np.array([r[2] for r in rows])
    moving = sp[sp > 2]
    print(f"tracks={len(rows)} moving={len(moving)} median={np.median(moving) if len(moving) else 0:.1f} km/h "
          f"p10-p90={np.percentile(moving, 10) if len(moving) else 0:.1f}-"
          f"{np.percentile(moving, 90) if len(moving) else 0:.1f} km/h")

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    img = cv2.cvtColor(still, cv2.COLOR_BGR2RGB)
    step = 1.0 / m_per_px  # 1 m grid
    for x in np.arange(0, w, step * 2):
        cv2.line(img, (int(x), 0), (int(x), h), (255, 255, 0), 1)
    for y in np.arange(0, h, step * 2):
        cv2.line(img, (0, int(y)), (w, int(y)), (255, 255, 0), 1)
    ax[0].imshow(img)
    ax[0].set_title(f"Ground-plane grid (2 m), scale {m_per_px * 100:.2f} cm/px")
    ax[0].axis("off")
    ax[1].hist(moving, bins=15, color="#FF9830", edgecolor="k")
    ax[1].set_xlabel("median speed per vehicle track (km/h)")
    ax[1].set_ylabel("tracks")
    ax[1].set_title(f"traffic.mp4 speeds (n={len(moving)}, median {np.median(moving):.1f} km/h)")
    fig.tight_layout()
    fig_path = ROOT / "report" / "figures" / "calibration.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)

    # write homography into config.yaml (keep comments: targeted text replace)
    cy = (ROOT / "config.yaml").read_text()
    new = (f"    site_traffic:\n      image: {[[int(x), int(y)] for x, y in image]}\n"
           f"      world: {[[round(x, 3), round(y, 3)] for x, y in world]}\n")
    cy = re.sub(r"    site_traffic:\n      image: .*\n      world: .*\n", new, cy)
    (ROOT / "config.yaml").write_text(cy)
    print(f"wrote {out}, {fig_path}, config.yaml homography")


if __name__ == "__main__":
    main()
