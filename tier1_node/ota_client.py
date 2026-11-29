"""Node-side OTA: verify signed manifest -> download -> verify SHA-256 -> hot-swap detector.

Runs in a worker thread so inference never blocks; the old model keeps serving until the new
session has loaded successfully (Detector.swap), so a bad update cannot take the node down.
"""
from __future__ import annotations

import queue
import threading
import time
import urllib.request
from pathlib import Path

from common.ota import verify_file, verify_manifest

MAX_MODEL_BYTES = 64 * 1024 * 1024


class OTAClient:
    def __init__(self, site_id: str, detector, pubkey_hex: str | None, model_dir, emit):
        self.site_id = site_id
        self.detector = detector
        self.pubkey = pubkey_hex
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.emit = emit  # callback(event_dict)
        self.q: queue.Queue = queue.Queue()
        self.history: list[dict] = []
        threading.Thread(target=self._worker, daemon=True, name=f"{site_id}-ota").start()

    def on_announce(self, manifest: dict) -> None:
        self.q.put(manifest)

    def _event(self, manifest, result, reason, t0):
        ev = {"site_id": self.site_id, "ts": round(time.time(), 3), "result": result, "reason": reason,
              "version": str(manifest.get("version", "?")), "variant": str(manifest.get("variant", "?")),
              "active_version": self.detector.version, "duration_ms": round((time.time() - t0) * 1000, 1)}
        self.history.append(ev)
        self.emit(ev)
        return ev

    def apply(self, manifest: dict) -> dict:
        t0 = time.time()
        if not self.pubkey:
            return self._event(manifest, "rejected", "no_pinned_key", t0)
        ok, reason = verify_manifest(manifest, self.pubkey)
        if not ok:
            return self._event(manifest, "rejected", reason, t0)
        if manifest["version"] == self.detector.version:
            return self._event(manifest, "skipped", "already_active", t0)
        if int(manifest["size"]) > MAX_MODEL_BYTES:
            return self._event(manifest, "rejected", "too_large", t0)
        dst = self.model_dir / f"{self.site_id}_{Path(manifest['filename']).name}"
        tmp = dst.with_suffix(".part")
        try:
            if not str(manifest["url"]).startswith(("http://", "https://")):
                return self._event(manifest, "rejected", "bad_url", t0)
            with urllib.request.urlopen(manifest["url"], timeout=30) as r, open(tmp, "wb") as f:  # nosec B310 (scheme checked)
                f.write(r.read(MAX_MODEL_BYTES + 1))
        except Exception as e:  # network errors -> rejected, old model keeps running
            tmp.unlink(missing_ok=True)
            return self._event(manifest, "rejected", f"download_failed:{type(e).__name__}", t0)
        ok, reason = verify_file(tmp, manifest)
        if not ok:
            tmp.unlink(missing_ok=True)
            return self._event(manifest, "rejected", reason, t0)
        tmp.replace(dst)
        try:
            self.detector.swap(dst, manifest["imgsz"], manifest["version"])
        except Exception as e:
            return self._event(manifest, "rejected", f"load_failed:{type(e).__name__}", t0)
        return self._event(manifest, "applied", "ok", t0)

    def _worker(self):
        while True:
            m = self.q.get()
            try:
                self.apply(m)
            except Exception as e:  # never kill the worker
                self._event(m if isinstance(m, dict) else {}, "rejected", f"error:{type(e).__name__}", time.time())
