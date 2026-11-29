"""MQTT publisher with store-and-forward.

Signed records live in the node's SQLite chain (published=0) until the broker PUBACKs them (QoS 1).
A background thread drains the backlog in seq order whenever the link is up, so a broker/Wi-Fi
outage only delays data (bounded by local disk), never loses it.
Status/alerts/OTA events are best-effort (QoS 0/1, not chained).
"""
from __future__ import annotations

import json
import threading
import time

from common.mqtt import connect, make_client, topic


class MetricsPublisher:
    def __init__(self, site_id: str, signer, cfg: dict, on_message=None, subscriptions=()):
        self.site_id, self.signer, self.cfg = site_id, signer, cfg
        self.metrics_topic = topic(site_id, "metrics", cfg=cfg)
        self.client = make_client(f"{site_id}-node", identity=site_id, cfg=cfg)
        self.client.will_set(topic(site_id, "status", cfg=cfg),
                             json.dumps({"site_id": site_id, "ts": 0, "state": "offline"}), qos=1, retain=True)
        self.subscriptions = list(subscriptions)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        if on_message:
            self.client.on_message = on_message
        self.published = 0
        self.failed = 0
        self._wake = threading.Event()
        self._stop = threading.Event()
        connect(self.client, cfg)
        self.client.loop_start()
        self._thr = threading.Thread(target=self._drain_loop, daemon=True, name=f"{site_id}-sf")
        self._thr.start()

    # --- connection -------------------------------------------------------
    def _on_connect(self, client, userdata, flags, rc, props=None):
        if rc == 0:
            for t in self.subscriptions:
                client.subscribe(t, qos=1)
            self._wake.set()

    def _on_disconnect(self, *a, **k):
        pass

    @property
    def connected(self) -> bool:
        return self.client.is_connected()

    # --- signed metrics (store-and-forward) -------------------------------
    def submit(self, metrics: dict) -> dict:
        """Sign + persist locally, then wake the drain thread. Returns the signed record."""
        rec = self.signer.sign_record(metrics)
        self._wake.set()
        return rec

    def _send(self, rec: dict, timeout: float = 3.0) -> bool:
        if not self.client.is_connected():
            return False
        info = self.client.publish(self.metrics_topic, json.dumps(rec), qos=1)
        try:
            info.wait_for_publish(timeout=timeout)
        except (RuntimeError, ValueError):
            return False
        return info.is_published()

    def _drain_loop(self):
        while not self._stop.is_set():
            self._wake.wait(timeout=2.0)
            self._wake.clear()
            for rec in self.signer.unpublished(limit=200):
                if self._stop.is_set():
                    return
                if self._send(rec):
                    self.signer.mark_published(rec["seq"])
                    self.published += 1
                else:
                    self.failed += 1
                    break  # link down -> keep backlog, retry later

    def flush(self, timeout: float = 10.0) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self.signer.backlog() == 0:
                return True
            self._wake.set()
            time.sleep(0.1)
        return self.signer.backlog() == 0

    # --- best-effort side channels ----------------------------------------
    def send(self, kind: str, payload: dict, qos: int = 0, retain: bool = False) -> None:
        if self.client.is_connected():
            self.client.publish(topic(self.site_id, kind, cfg=self.cfg), json.dumps(payload), qos=qos, retain=retain)

    def stats(self) -> dict:
        return {"published": self.published, "backlog": self.signer.backlog(), "connected": self.connected}

    def close(self):
        self._stop.set()
        self._wake.set()
        self.send("status", {"site_id": self.site_id, "ts": time.time(), "state": "offline"}, qos=1, retain=True)
        time.sleep(0.2)
        self.client.loop_stop()
        self.client.disconnect()
