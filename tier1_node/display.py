"""Billboard rendering: creative + per-(site, creative) QR code; dimmed when the node sleeps."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from common.net import lan_ip


def qr_base_url(cfg: dict) -> str:
    base = os.environ.get("QR_BASE_URL") or cfg["cloud"]["qr"]["public_base_url"]
    if base == "auto":
        base = f"http://{lan_ip()}:{cfg['cloud']['qr']['port']}"
    return base.rstrip("/")


def qr_url(base: str, site_id: str, creative: str) -> str:
    return f"{base}/q/{site_id}/{creative}"


def make_qr(url: str, size: int = 180) -> np.ndarray:
    import qrcode
    img = qrcode.make(url, box_size=4, border=2).convert("RGB")
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)


class BillboardRenderer:
    def __init__(self, site_id: str, creatives: list[str], cfg: dict, asset_dir="assets/ads", with_qr=True):
        self.site_id = site_id
        self.base = qr_base_url(cfg)
        self.frames: dict[str, np.ndarray] = {}
        for c in creatives:
            img = cv2.imread(str(Path(asset_dir) / f"{c}.png"))
            if img is None:
                img = np.full((720, 1280, 3), 40, np.uint8)
                cv2.putText(img, c.upper(), (80, 380), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8)
            if with_qr:
                q = make_qr(qr_url(self.base, site_id, c))
                h, w = img.shape[:2]
                s = q.shape[0]
                img[h - s - 20:h - 20, w - s - 20:w - 20] = q
                cv2.putText(img, "Scan me", (w - s - 20, h - s - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)
            self.frames[c] = img

    def render(self, creative: str, sleeping: bool = False) -> np.ndarray:
        img = self.frames[creative]
        if sleeping:
            img = (img * 0.15).astype(np.uint8)
            cv2.putText(img, "power save (no motion)", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)
        return img
