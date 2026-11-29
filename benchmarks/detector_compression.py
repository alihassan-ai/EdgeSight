#!/usr/bin/env python3
"""A4: YOLOv8n compression trade-off on CPU (ONNX Runtime): FP32@640 (reference), FP32@320, INT8@320.

Agreement = share of reference (FP32@640) detections matched by the variant (same group person/vehicle,
IoU >= 0.5, greedy one-to-one) -- a proxy for accuracy retention; no ground-truth labels are used.
Latency = wall time of preprocess + inference + postprocess per frame (intra-op threads from config).
Frames: every STEP-th frame of data/videos/*.mp4.
Out: results/detector_compression.csv, results/plots/detector_tradeoff.png
"""
from __future__ import annotations

import csv
import platform
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.config import ROOT, load_config, resolve  # noqa: E402
from tier1_node.detector import PERSON, Detector, agreement  # noqa: E402

STEP = 4
REF = "fp32_640"


def cpu_name() -> str:
    import subprocess
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or platform.machine()
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or platform.machine()


def frames():
    out = []
    for v in sorted((ROOT / "data" / "videos").glob("*.mp4")):
        cap = cv2.VideoCapture(str(v))
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % STEP == 0:
                out.append((v.stem, f))
            i += 1
    return out


def main():
    cfg = load_config()
    dc = cfg["detector"]
    conf = dc["conf_threshold"]
    fr = frames()
    print(f"{len(fr)} frames")
    dets, lat = {}, {}
    for name, spec in dc["variants"].items():
        d = Detector(resolve(spec["path"]), spec["imgsz"], conf, threads=dc.get("threads", 2))
        for _, f in fr[:10]:
            d.detect(f)  # warm-up
        out, ts = [], []
        for _, f in fr:
            t = time.perf_counter()
            out.append(d.detect(f))
            ts.append((time.perf_counter() - t) * 1000)
        dets[name], lat[name] = out, np.array(ts)
        print(name, f"{np.mean(ts):.1f} ms")
    rows = []
    for name, spec in dc["variants"].items():
        m = nr = nc = 0
        mp = nrp = mv = nrv = 0
        for ref, cand in zip(dets[REF], dets[name]):
            a, b, c = agreement(ref, cand)
            m, nr, nc = m + a, nr + b, nc + c
            rp = ref[ref[:, 5] == PERSON] if len(ref) else ref
            cp = cand[cand[:, 5] == PERSON] if len(cand) else cand
            rv = ref[ref[:, 5] != PERSON] if len(ref) else ref
            cv = cand[cand[:, 5] != PERSON] if len(cand) else cand
            mp += agreement(rp, cp)[0]
            nrp += len(rp)
            mv += agreement(rv, cv)[0]
            nrv += len(rv)
        size = Path(resolve(spec["path"])).stat().st_size / 1e6
        L = lat[name]
        rows.append({"variant": name, "imgsz": spec["imgsz"], "size_mb": round(size, 2),
                     "latency_ms_mean": round(float(L.mean()), 2),
                     "latency_ms_p95": round(float(np.percentile(L, 95)), 2), "fps": round(float(1000 / L.mean()), 1),
                     "agreement_all": round(m / nr, 3) if nr else "", "agreement_person": round(mp / nrp, 3) if nrp else "",
                     "agreement_vehicle": round(mv / nrv, 3) if nrv else "",
                     "precision_vs_ref": round(m / nc, 3) if nc else "",
                     "ref_detections": nr, "variant_detections": nc, "frames": len(fr),
                     "threads": dc.get("threads", 2), "conf": conf, "cpu": cpu_name()})
    out = ROOT / "results" / "detector_compression.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = {"fp32_640": "#5794F2", "fp32_320": "#73BF69", "int8_320": "#FF9830"}
    for r in rows:
        ax[0].scatter(r["latency_ms_mean"], r["agreement_all"], s=r["size_mb"] * 40, color=colors.get(r["variant"]),
                      edgecolor="k", label=f'{r["variant"]} ({r["size_mb"]} MB)')
        ax[0].annotate(r["variant"], (r["latency_ms_mean"], r["agreement_all"]), textcoords="offset points",
                       xytext=(6, -12), fontsize=8)
    ax[0].set_xlabel("latency per frame (ms, CPU)")
    ax[0].set_ylabel(f"agreement with {REF} (IoU≥0.5)")
    ax[0].set_ylim(0, 1.05)
    ax[0].legend(fontsize=7, loc="lower right")
    ax[0].set_title("Accuracy-retention vs latency (bubble = size)")
    x = np.arange(len(rows))
    ax[1].bar(x - 0.2, [r["fps"] for r in rows], 0.4, label="FPS", color="#5794F2")
    ax2 = ax[1].twinx()
    ax2.bar(x + 0.2, [r["size_mb"] for r in rows], 0.4, label="size MB", color="#B877D9")
    ax[1].set_xticks(x, [r["variant"] for r in rows])
    ax[1].set_ylabel("FPS")
    ax2.set_ylabel("model size (MB)")
    ax[1].set_title("Throughput and footprint")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "plots" / "detector_tradeoff.png", dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
