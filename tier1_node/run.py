#!/usr/bin/env python3
"""EdgeSight billboard node (Tier 1): perception -> metrics -> signed store-and-forward uplink.

Per frame : ONNX detector -> IoU trackers (people, vehicles) -> head-pose attention -> metrics
Per slot  : Thompson-sampling bandit picks the next creative (reward = impression during slot)
Per window: metrics -> Ed25519 hash chain (SQLite) -> MQTT QoS1 (store-and-forward)
Background: Tier-0 PIR duty cycling, health alerts, OTA hot-swap, status heartbeats.
Raw frames never leave this process and are never written to disk.

Usage: python -m tier1_node.run --site site_b [--source path|0] [--headless] [--max-seconds N]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from common.config import load_config, resolve
from common.mqtt import topic
from tier1_node.attention_teacher import blur_faces, match_faces_to_tracks
from tier1_node.bandit import ThompsonBandit
from tier1_node.detector import PERSON, VEHICLES, Detector
from tier1_node.dutycycle import DutyCycler
from tier1_node.health import HealthMonitor
from tier1_node.metrics import MetricsCollector
from tier1_node.ota_client import OTAClient
from tier1_node.publisher import MetricsPublisher
from tier1_node.signer import MetricsSigner
from tier1_node.tracker import SimpleTracker
from tier1_node.vehicles import VehicleExposure, homography_from_points


def build_detector(cfg: dict, variant: str | None = None) -> Detector:
    dc = cfg["detector"]
    v = variant or os.environ.get("DETECTOR_VARIANT") or dc["variant"]
    spec = dc["variants"][v]
    return Detector(resolve(spec["path"]), spec["imgsz"], dc["conf_threshold"], version=f"{v}@builtin",
                    threads=dc.get("threads", 2))


class EdgeSightNode:
    def __init__(self, site_id: str, source=None, headless: bool | None = None, cfg: dict | None = None,
                 variant: str | None = None, max_seconds: float | None = None, realtime: bool | None = None):
        self.cfg = cfg = cfg or load_config()
        self.site_id = site_id
        site = cfg["sites"].get(site_id, {"source": source, "display": False, "kind": "pedestrian"})
        self.source = source if source is not None else site["source"]
        self.kind = site.get("kind", "pedestrian")
        self.display = (not headless) if headless is not None else bool(site.get("display", False))
        self.is_file = isinstance(self.source, str) and not str(self.source).isdigit()
        self.realtime = cfg["node"]["realtime_replay"] if realtime is None else realtime
        self.max_seconds = max_seconds
        self.running = True
        n = cfg["node"]
        data = resolve(n["data_dir"]) / site_id
        data.mkdir(parents=True, exist_ok=True)

        self.detector = build_detector(cfg, variant)
        self.detector.conf_thr = site.get("conf_threshold", self.detector.conf_thr)
        tc = n.get("tracker", {})
        self.people = SimpleTracker(tc.get("iou_threshold", 0.3), tc.get("max_age_frames", 5),
                                    tc.get("center_dist", 0.0))
        self.cars = SimpleTracker(tc.get("iou_threshold", 0.3), tc.get("max_age_frames", 5))
        att = n["attention"]
        self.min_look = att["min_look_duration_s"]
        self.match_radius = att["match_radius_px"]
        self.teacher = None
        if self.kind == "pedestrian":
            from tier1_node.attention_teacher import AttentionTeacher
            self.teacher = AttentionTeacher(att["yaw_threshold_deg"], att["pitch_threshold_deg"],
                                            backend=att.get("backend", "detection"))
        self.looking_time: dict[int, float] = {}
        self.last_seen: dict[int, float] = {}

        self.metrics = MetricsCollector(data / "metrics.db", n["publish_interval_s"], self.min_look)
        hcfg = cfg["vehicles"]["homography"].get(site_id)
        H = homography_from_points(hcfg["image"], hcfg["world"]) if hcfg else None
        self.vehicles = VehicleExposure(H, cfg["vehicles"]["visibility_distance_m"], cfg["vehicles"]["min_track_s"])

        self.creatives = list(n["creatives"])
        self.bandit = ThompsonBandit(self.creatives, data / "bandit.db", cfg["bandit"]["alpha_prior"],
                                     cfg["bandit"]["beta_prior"])
        self.slot_s = n["creative_duration_s"]
        self.creative, self.context = self.bandit.select(0, datetime.now().hour)
        self.slot_start = time.time()
        self.slot_impressions = 0
        self.slot_look: dict[int, float] = {}   # seconds each viewer looked during the current slot
        self.slots_played = 0

        self.health = HealthMonitor(cfg["health"])
        self.duty = DutyCycler(cfg["dutycycle"])
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)

        key_dir = resolve(n["key_dir"])
        self.signer = MetricsSigner(key_dir / f"{site_id}.key", data / "chain.db", site_id)
        self.t_sensor = topic(site_id, "tier0", cfg=cfg)
        self.t_ota = topic("ota", "announce", cfg=cfg)
        self.publisher = MetricsPublisher(site_id, self.signer, cfg, on_message=self._on_message,
                                          subscriptions=[self.t_sensor, self.t_ota])
        ota_pub = key_dir / "ota_signing.pub"
        self.ota = OTAClient(site_id, self.detector, ota_pub.read_text().strip() if ota_pub.exists() else None,
                             data / "models", self._ota_event)

        self.renderer = None
        if self.display:
            from tier1_node.display import BillboardRenderer
            self.renderer = BillboardRenderer(site_id, self.creatives, cfg, with_qr=n["display"]["qr"])
            cv2.namedWindow("EdgeSight Billboard", cv2.WINDOW_NORMAL)
            if n["display"]["fullscreen"]:
                cv2.setWindowProperty("EdgeSight Billboard", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            if n["display"]["show_debug"]:
                cv2.namedWindow("EdgeSight Debug (faces blurred)", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("EdgeSight Debug (faces blurred)", 640, 360)

        self.fps = 0.0
        self.frames = 0
        self.last_status = 0.0
        self.alerts_sent = 0
        self.start = time.time()

    # ------------------------------------------------------------------ MQTT in
    def _on_message(self, client, userdata, msg):
        try:
            if len(msg.payload) > self.cfg["mqtt"]["max_payload_bytes"]:
                return
            data = json.loads(msg.payload)
            if msg.topic == self.t_sensor:
                self.duty.on_sensor(bool(data.get("motion")), data.get("light"))
            elif msg.topic == self.t_ota:
                self.ota.on_announce(data)
        except (ValueError, TypeError):
            pass

    def _ota_event(self, ev):
        print(f"[{self.site_id}] OTA {ev['result']} {ev['version']} ({ev['reason']}, {ev['duration_ms']} ms); "
              f"active={ev['active_version']}", flush=True)
        self.publisher.send("ota", ev, qos=1)

    # ------------------------------------------------------------------ helpers
    def _alerts(self, alerts):
        for a in alerts:
            a["site_id"] = self.site_id
            self.publisher.send("alerts", a, qos=1)
            self.alerts_sent += 1
            print(f"[{self.site_id}] ALERT {a['type']}: {a['detail']}", flush=True)

    def _status(self, now):
        e = self.duty.energy()
        st = {"site_id": self.site_id, "ts": round(now, 3), "state": self.duty.state,
              "fps": round(self.fps, 2), "model_version": self.detector.version,
              "cpu_pct": round(self.proc.cpu_percent(None), 1),
              "rss_mb": round(self.proc.memory_info().rss / 1e6, 1),
              "backlog": self.signer.backlog(), "creative": self.creative,
              "energy_saved_pct": e["energy_saved_pct"], "energy_j": e["energy_j"],
              "baseline_energy_j": e["baseline_energy_j"], "light": self.duty.light,
              "alerts_active": sorted(self.health.active), "uptime_s": round(now - self.start, 1)}
        self.publisher.send("status", st, qos=0, retain=True)
        self.last_status_payload = st
        return st

    def _end_slot(self, now):
        # Reward = somebody looked at THIS creative for >= min_look during the slot (repeat viewers count:
        # live test T06 showed that rewarding only first-time impressions starves the bandit).
        reward = 1 if max(self.slot_look.values(), default=0.0) >= self.min_look else 0
        self.bandit.update(self.creative, self.context, reward)
        crowd = len(self.people.tracks)
        self.creative, self.context = self.bandit.select(crowd, datetime.now().hour)
        self.slot_start, self.slot_impressions = now, 0
        self.slot_look = {}
        self.slots_played += 1
        self.publisher.send("bandit", {"site_id": self.site_id, "ts": round(now, 3), "creative": self.creative,
                                       "context": self.context, "last_reward": reward,
                                       "posterior": {k: round(v, 3) for k, v in
                                                     self.bandit.posterior_means(self.context).items()}})

    def _publish_window(self):
        vm = self.vehicles.window_metrics()
        self.metrics.set_vehicle_stats(vm["avg_speed_kmh"], vm["driver_exposure_s"], vm["n"])
        frames = max(1, self.metrics.frames)
        dets_per_frame = self.metrics.detections / frames
        m = self.metrics.calculate_and_reset()
        m["model_version"] = self.detector.version
        m["state"] = self.duty.state
        m["v"] = 1
        self.vehicles.reset_window(time.time())
        rec = self.publisher.submit(m)
        if self.duty.state == "active":
            self._alerts(self.health.check_window(dets_per_frame))
        return rec

    # ------------------------------------------------------------------ main loop
    def process_frame(self, frame, now):
        self._alerts(self.health.check_frame(frame))
        dets = self.detector.detect(frame)
        people = [d for d in dets if int(d[5]) == PERSON]
        cars = [d for d in dets if int(d[5]) in VEHICLES]
        self.metrics.add_frame(len(dets))
        ptracks = self.people.update(people)
        vtracks = self.cars.update(cars)
        faces = []
        looking = {}
        if self.teacher is not None and ptracks:
            faces = self.teacher.detect_faces(frame)
            looking = match_faces_to_tracks(ptracks, faces, self.match_radius)
        for tid, _ in ptracks:
            dt = now - self.last_seen.get(tid, now)
            if looking.get(tid):
                self.looking_time[tid] = self.looking_time.get(tid, 0.0) + min(dt, 0.5)
                self.slot_look[tid] = self.slot_look.get(tid, 0.0) + min(dt, 0.5)
            self.last_seen[tid] = now
            before = self.metrics.new_impressions
            self.metrics.update_track(tid, self.looking_time.get(tid, 0.0), self.creative)
            self.slot_impressions += self.metrics.new_impressions - before
        for tid, b in vtracks:
            self.metrics.add_vehicle(tid)
            self.vehicles.update_track(tid, b, now, (frame.shape[1], frame.shape[0]))
        # forget per-track state of tracks gone for > 5 s
        if len(self.last_seen) > 200:
            stale = [t for t, ts in self.last_seen.items() if now - ts > 5]
            for t in stale:
                self.last_seen.pop(t, None)
                self.looking_time.pop(t, None)
        return ptracks, vtracks, faces, looking

    def _show(self, frame, ptracks, vtracks, faces, looking, sleeping):
        self.health.display_tick()
        cv2.imshow("EdgeSight Billboard", self.renderer.render(self.creative, sleeping))
        if frame is not None and self.cfg["node"]["display"]["show_debug"]:
            dbg = blur_faces(frame.copy(), faces)
            for tid, b in ptracks:
                x1, y1, x2, y2 = map(int, b[:4])
                c = (0, 200, 0) if looking.get(tid) else (0, 0, 220)
                cv2.rectangle(dbg, (x1, y1), (x2, y2), c, 2)
                cv2.putText(dbg, f"P{tid} {'LOOK' if looking.get(tid) else ''} {self.looking_time.get(tid, 0):.1f}s",
                            (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
            for tid, b in vtracks:
                x1, y1, x2, y2 = map(int, b[:4])
                cv2.rectangle(dbg, (x1, y1), (x2, y2), (220, 120, 0), 2)
            cv2.putText(dbg, f"{self.fps:.1f} FPS  {self.detector.version}  {self.creative}", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("EdgeSight Debug (faces blurred)", dbg)
        if cv2.waitKey(1) & 0xFF == 27:
            self.running = False

    def run(self):
        cap = cv2.VideoCapture(self.source)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        frame_period = 1.0 / src_fps if (self.is_file and self.realtime) else 0.0
        fails = 0
        t_fps, n_fps = time.time(), 0
        print(f"[{self.site_id}] node up: source={self.source} detector={self.detector.version} "
              f"display={self.display}", flush=True)
        while self.running:
            now = time.time()
            if self.max_seconds and now - self.start > self.max_seconds:
                break
            state = self.duty.update()
            if state == "sleep":
                if self.renderer:
                    self._show(None, [], [], [], {}, True)
                if now - self.last_status >= self.cfg["node"]["status_interval_s"]:
                    self._status(now)
                    self.last_status = now
                if self.metrics.should_publish():
                    self._publish_window()
                time.sleep(self.cfg["dutycycle"]["sleep_poll_s"])
                continue
            ok, frame = cap.read()
            if not ok:
                if self.is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # replay loop
                    ok, frame = cap.read()
                if not ok:
                    fails += 1
                    if fails == 1 or fails % 50 == 0:
                        self._alerts([{"type": "camera_disconnected", "detail": f"read failed x{fails}",
                                       "ts": round(now, 3)}])
                    time.sleep(0.2)
                    if fails % 25 == 0:
                        cap.release()
                        cap = cv2.VideoCapture(self.source)
                    continue
            fails = 0
            ptracks, vtracks, faces, looking = self.process_frame(frame, now)
            self.frames += 1
            n_fps += 1
            if now - t_fps >= 1.0:
                self.fps = n_fps / (now - t_fps)
                t_fps, n_fps = now, 0
            if now - self.slot_start >= self.slot_s:
                self._end_slot(now)
            if self.metrics.should_publish():
                self._publish_window()
            if now - self.last_status >= self.cfg["node"]["status_interval_s"]:
                self._alerts(self.health.check_display())
                self._status(now)
                self.last_status = now
            if self.renderer:
                self._show(frame, ptracks, vtracks, faces, looking, False)
            if frame_period:
                lag = frame_period - (time.time() - now)
                if lag > 0:
                    time.sleep(lag)
        cap.release()
        self.shutdown()

    def shutdown(self):
        self.publisher.flush(timeout=3)
        self.publisher.close()
        if self.renderer:
            cv2.destroyAllWindows()
        e = self.duty.energy()
        if getattr(self, "stats_out", None):
            Path(self.stats_out).parent.mkdir(parents=True, exist_ok=True)
            Path(self.stats_out).write_text(json.dumps({
                "site_id": self.site_id, "frames": self.frames, "wall_s": round(time.time() - self.start, 2),
                "published": self.publisher.published, "backlog": self.signer.backlog(),
                "alerts": self.alerts_sent, "detector": self.detector.version,
                "cpu_user_s": round(self.proc.cpu_times().user, 2), "cpu_system_s": round(self.proc.cpu_times().system, 2),
                "max_rss_mb": round(self.proc.memory_info().rss / 1e6, 1), **e}))
        print(f"[{self.site_id}] stopped. frames={self.frames} published={self.publisher.published} "
              f"backlog={self.signer.backlog()} energy={e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="site_a")
    ap.add_argument("--source", default=None, help="camera index or video path (default: config)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--variant", default=None, help="detector variant (default: config detector.variant)")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--no-realtime", action="store_true", help="process video as fast as possible")
    ap.add_argument("--stats-out", default=None, help="write final run statistics JSON here")
    a = ap.parse_args()
    src = a.source
    if src is not None and str(src).isdigit():
        src = int(src)
    node = EdgeSightNode(a.site, src, headless=True if a.headless else None, variant=a.variant,
                         max_seconds=a.max_seconds, realtime=False if a.no_realtime else None)
    node.stats_out = a.stats_out
    signal.signal(signal.SIGTERM, lambda *_: setattr(node, "running", False))
    signal.signal(signal.SIGINT, lambda *_: setattr(node, "running", False))
    node.run()


if __name__ == "__main__":
    main()
