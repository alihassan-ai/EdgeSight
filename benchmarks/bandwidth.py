#!/usr/bin/env python3
"""B7: uplink bandwidth — streaming raw video to the cloud vs EdgeSight metadata-only uplink.

Video: street_b.mp4 re-encoded with ffmpeg libx264 (CRF 23, preset medium) at its native resolution
(768x432 @ 12 fps) and at 1280x720 @ 30 fps (typical webcam; upscaled from the same footage, labelled).
Metadata: every MQTT message of one live node captured for CAPTURE_S seconds (metrics + status + bandit +
alerts), counted as payload bytes + MQTT PUBLISH overhead (fixed header 2 B + topic len 2 B + topic + packet id 2 B).
Out: results/bandwidth.csv
"""
from __future__ import annotations

import csv
import subprocess
import tempfile
import time
from pathlib import Path

from common.config import ROOT
from common.mqtt import connect, make_client

CAPTURE_S = 120
SRC = ROOT / "data" / "videos" / "street_b.mp4"


def probe(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    return float(out[0]), int(out[1])


def encode(scale, fps, dst):
    vf = [] if scale is None else ["-vf", f"scale={scale},fps={fps}"]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(SRC), *vf, "-an", "-c:v", "libx264", "-crf", "23",
                    "-preset", "medium", str(dst)], check=True)
    return probe(dst)


def capture(site="site_b"):
    sizes = {}
    c = make_client(f"bw-{int(time.time())}", identity="admin")

    def on_msg(cl, ud, m):
        kind = m.topic.split("/")[-1]
        overhead = 2 + 2 + len(m.topic) + (2 if m.qos else 0)
        sizes.setdefault(kind, []).append(len(m.payload) + overhead)

    c.on_message = on_msg
    c.on_connect = lambda cl, *a: cl.subscribe(f"edgesight/{site}/#", qos=1)
    connect(c)
    c.loop_start()
    time.sleep(CAPTURE_S)
    c.loop_stop()
    return sizes


def main():
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for label, scale, fps in [("raw video H.264 768x432@12fps (native footage)", None, None),
                                  ("raw video H.264 1280x720@30fps (webcam-equivalent, upscaled)", "1280:720", 30)]:
            dur, size = encode(scale, fps, Path(d) / "out.mp4")
            bps = size / dur
            rows.append({"stream": label, "bytes_per_s": round(bps, 1), "mb_per_hour": round(bps * 3600 / 1e6, 2),
                         "kbit_per_s": round(bps * 8 / 1000, 1), "measured_over_s": round(dur, 1)})
    sizes = capture()
    total = sum(sum(v) for v in sizes.values())
    bps = total / CAPTURE_S
    detail = ", ".join(f"{k}: {len(v)} msgs avg {sum(v) / len(v):.0f} B" for k, v in sorted(sizes.items()))
    rows.append({"stream": f"EdgeSight metadata uplink (MQTT; {detail})", "bytes_per_s": round(bps, 1),
                 "mb_per_hour": round(bps * 3600 / 1e6, 3), "kbit_per_s": round(bps * 8 / 1000, 2),
                 "measured_over_s": CAPTURE_S})
    for r in rows:
        r["reduction_vs_metadata_x"] = round(r["bytes_per_s"] / bps, 1)
    with open(ROOT / "results" / "bandwidth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
