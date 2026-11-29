#!/usr/bin/env python3
"""Fog ingest (Tier 2): MQTT -> validate -> verify -> differential privacy -> InfluxDB (Tier 3).

Pipeline for every message:
  size limit -> JSON parse -> topic/site consistency -> JSON-schema validation ->
  (metrics) timestamp window + Ed25519/hash-chain verification + replay check (monotonic seq) ->
  Laplace noise on counts -> InfluxDB write.  Rejections are logged and counted, never written as data.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections import Counter, deque

from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

from common.config import load_config, parse_epsilon, resolve
from common.mqtt import connect, make_client
from common.schemas import validate
from tier2_fog.dp import LaplaceMechanism
from tier2_fog.verifier import MetricsVerifier

log = logging.getLogger("fog")
STATE_CODE = {"active": 1, "sleep": 0, "offline": -1}


class FogIngest:
    def __init__(self, cfg: dict | None = None, write=None):
        self.cfg = cfg = cfg or load_config()
        f = cfg["fog"]
        self.root = cfg["mqtt"]["topic_root"]
        self.max_bytes = cfg["mqtt"]["max_payload_bytes"]
        self.skew, self.max_age = f["max_clock_skew_s"], f["max_record_age_s"]
        self.registry_path = resolve(f["key_registry"])
        self.state_path = resolve(f["state_path"])
        self.verifier = MetricsVerifier.from_files(self.registry_path, self.state_path)
        p = cfg["privacy"]
        self.dp = LaplaceMechanism(parse_epsilon(p["dp_epsilon"]), p["dp_sensitivity"], p.get("seed"),
                                   clamp=p.get("clamp_nonnegative", False))
        self.stats = Counter()
        self.lock = threading.RLock()
        if write is None:
            ic = cfg["influxdb"]
            self.influx = InfluxDBClient(url=ic["url"], token=ic["token"], org=ic["org"], timeout=10_000)
            api = self.influx.write_api(write_options=SYNCHRONOUS)
            write = lambda pts: api.write(bucket=ic["bucket"], org=ic["org"], record=pts,  # noqa: E731
                                          write_precision=WritePrecision.MS)
        self._raw_write = write
        self.pending: deque = deque(maxlen=f.get("write_buffer_points", 200000))  # survives InfluxDB outages
        self.write_failures = 0
        self._last_ms = 0

    # ------------------------------------------------------------------ resilient write
    def write(self, points) -> None:
        """Write to the TSDB; on failure keep points in a bounded buffer and retry on the next write."""
        with self.lock:
            for p in points:  # stamp at receive time: buffered points must not collapse onto one flush time
                if p._time is None:
                    ms = max(int(time.time() * 1000), self._last_ms + 1)
                    self._last_ms = ms
                    p.time(ms, WritePrecision.MS)
            self.pending.extend(points)
            self.flush_pending()

    def flush_pending(self) -> bool:
        with self.lock:
            if not self.pending:
                return True
            batch, self.pending = self.pending, deque(maxlen=self.pending.maxlen)
            try:
                self._raw_write(list(batch))
            except Exception as e:  # TSDB down: keep data (oldest first), retry later
                batch.extend(self.pending)
                self.pending = batch
                self.write_failures += 1
                if self.write_failures % 20 == 1:
                    log.error("TSDB write failed (%s); buffering %d points", type(e).__name__, len(batch))
                return False
            return True

    # ------------------------------------------------------------------ routing
    def handle(self, topic: str, payload: bytes) -> str:
        """Process one MQTT message. Returns an outcome string (for tests/metrics)."""
        with self.lock:
            out = self._handle(topic, payload)
            self.stats[out] += 1
            return out

    def _reject(self, site: str, reason: str, kind: str) -> str:
        log.warning("REJECT site=%s kind=%s reason=%s", site, kind, reason)
        try:
            self.write([Point("integrity").tag("site_id", site[:32]).tag("outcome", "rejected")
                        .tag("reason", reason.split(":")[0][:40]).tag("kind", kind).field("count", 1)])
        except Exception as e:  # influx down -> still reject
            log.error("influx write failed: %s", e)
        return f"rejected:{reason.split(':')[0]}"

    def _handle(self, topic: str, payload: bytes) -> str:
        parts = topic.split("/")
        if len(payload) > self.max_bytes:
            return self._reject(parts[1] if len(parts) > 1 else "?", "oversized", "any")
        if len(parts) == 3 and parts[0] == self.root and parts[1] == "fog" and parts[2] == "control":
            return self._control(payload)
        if len(parts) != 3 or parts[0] != self.root:
            return "ignored"
        site, kind = parts[1], parts[2]
        try:
            msg = json.loads(payload)
        except (ValueError, UnicodeDecodeError):
            return self._reject(site, "bad_json", kind)
        if not isinstance(msg, dict):
            return self._reject(site, "bad_json", kind)
        err = validate(kind, msg)
        if err:
            return self._reject(site, f"schema:{err}", kind)
        if msg.get("site_id") != site:
            return self._reject(site, "topic_mismatch", kind)
        return getattr(self, f"_on_{kind}")(site, msg)

    def _control(self, payload: bytes) -> str:
        try:
            eps = parse_epsilon(json.loads(payload)["dp_epsilon"])
        except (ValueError, KeyError, TypeError):
            return "rejected:bad_control"
        self.dp.set_epsilon(eps)
        log.info("DP epsilon set to %s", self.dp.label())
        self.write([Point("privacy").field("epsilon", -1.0 if math.isinf(eps) else eps)
                    .field("epsilon_label", self.dp.label())])
        return "control"

    # ------------------------------------------------------------------ metrics
    def _on_metrics(self, site: str, m: dict) -> str:
        now = time.time()
        if m["ts"] > now + self.skew:
            return self._reject(site, "future_timestamp", "metrics")
        if now - m["ts"] > self.max_age:
            return self._reject(site, "stale_timestamp", "metrics")
        if site not in self.verifier.registry:  # allow sites provisioned after start
            self.verifier.registry = MetricsVerifier.from_files(self.registry_path).registry
        ok, reason = self.verifier.verify(m)
        if not ok and reason != "chain_break":
            return self._reject(site, reason, "metrics")
        ts_ms = int(m["ts"] * 1000)
        dp = self.dp
        ots, imp = dp.noisy_count(m["ots"]), dp.noisy_count(m["impressions"])
        eps = dp.label()
        pts = [
            Point("audience").tag("site_id", site).tag("epsilon", eps)
            .field("ots", ots).field("impressions", imp)
            .field("attention_rate", round(min(1.0, max(0.0, imp / ots)), 3) if ots > 0 else 0.0)
            .field("avg_dwell_s", float(min(m["avg_dwell_s"], 60.0)))
            .field("verified", 1 if ok else 0).field("seq", m["seq"])
            .field("state", m.get("state", "active")).time(ts_ms, WritePrecision.MS),
            Point("vehicles").tag("site_id", site)
            .field("vehicle_count", dp.noisy_count(m["vehicle_count"]))
            .field("avg_speed_kmh", float(m.get("avg_speed_kmh", 0.0)))
            .field("driver_exposure_s", float(m.get("driver_exposure_s", 0.0))).time(ts_ms, WritePrecision.MS),
            Point("privacy").field("epsilon", -1.0 if math.isinf(dp.epsilon) else dp.epsilon)
            .field("epsilon_label", eps).time(ts_ms, WritePrecision.MS),
        ]
        for c in set(m["creative_breakdown"]) | set(m.get("creative_ots", {})):
            pts.append(Point("creative").tag("site_id", site).tag("creative", c)
                       .field("impressions", dp.noisy_count(m["creative_breakdown"].get(c, 0)))
                       .field("ots", dp.noisy_count(m.get("creative_ots", {}).get(c, 0)))
                       .time(ts_ms, WritePrecision.MS))
        self.write(pts)
        latency_ms = (time.time() - m["ts"]) * 1000
        self.write([Point("integrity").tag("site_id", site).tag("outcome", "verified" if ok else "accepted")
                    .tag("reason", reason).tag("kind", "metrics").field("count", 1)
                    .field("e2e_latency_ms", round(latency_ms, 1)).field("seq", m["seq"])])
        self.verifier.save_state(self.state_path)  # after write: a crash before this re-accepts the redelivery
        if not ok:
            log.warning("CHAIN BREAK site=%s seq=%s (record authentic, predecessor missing)", site, m["seq"])
        return "verified" if ok else "chain_break"

    # ------------------------------------------------------------------ side channels
    def _on_status(self, site, s) -> str:
        p = (Point("node_status").tag("site_id", site).field("state", s["state"])
             .field("state_code", STATE_CODE[s["state"]]))
        for k in ("fps", "cpu_pct", "rss_mb", "energy_saved_pct", "energy_j", "baseline_energy_j"):
            if isinstance(s.get(k), (int, float)):
                p = p.field(k, float(s[k]))
        if "backlog" in s:
            p = p.field("backlog", int(s["backlog"]))
        if s.get("model_version"):
            p = p.field("model_version", s["model_version"])
        self.write([p])
        return "status"

    def _on_alerts(self, site, a) -> str:
        log.warning("ALERT site=%s type=%s %s", site, a["type"], a.get("detail", ""))
        self.write([Point("alerts").tag("site_id", site).tag("type", a["type"])
                    .field("detail", a.get("detail", "")).field("count", 1)])
        return "alert"

    def _on_tier0(self, site, s) -> str:
        p = Point("sensor").tag("site_id", site).field("motion", 1 if s["motion"] else 0)
        if isinstance(s.get("light"), (int, float)):
            p = p.field("light", float(s["light"]))
        self.write([p])
        return "sensor"

    def _on_ota(self, site, e) -> str:
        log.info("OTA site=%s result=%s version=%s reason=%s", site, e["result"], e["version"], e.get("reason"))
        self.write([Point("ota_events").tag("site_id", site).tag("outcome", e["result"])
                    .field("version", e["version"]).field("reason", e.get("reason", ""))
                    .field("active_version", e.get("active_version", "")).field("count", 1)])
        return "ota"

    def _on_bandit(self, site, b) -> str:
        p = Point("bandit").tag("site_id", site).field("creative", b["creative"])
        for c, v in (b.get("posterior") or {}).items():
            p = p.field(f"p_{c}", float(v))
        self.write([p])
        return "bandit"

    # ------------------------------------------------------------------ run
    def run(self):
        c = make_client("fog-ingest", identity="fog", clean_session=False, cfg=self.cfg)
        r = self.root

        def on_connect(client, userdata, flags, rc, props=None):
            log.info("connected to broker rc=%s", rc)
            for k in ("metrics", "status", "alerts", "tier0", "ota", "bandit"):
                client.subscribe(f"{r}/+/{k}", qos=1)
            client.subscribe(f"{r}/fog/control", qos=1)

        def on_message(client, userdata, msg):
            try:
                self.handle(msg.topic, msg.payload)
            except Exception as e:  # never crash the ingest loop
                self.stats["error"] += 1
                log.exception("error processing %s: %s", msg.topic, e)

        c.on_connect, c.on_message = on_connect, on_message
        connect(c, self.cfg)
        c.loop_start()
        with self.lock:
            self._control(json.dumps({"dp_epsilon": self.dp.label()}).encode())
        last = time.time()
        while True:
            time.sleep(2)
            with self.lock:
                self.flush_pending()
            if time.time() - last >= 30:
                last = time.time()
                log.info("stats %s pending=%d", dict(self.stats), len(self.pending))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    FogIngest().run()
