#!/usr/bin/env python3
"""Unified entry point: display + perception + metrics."""
import cv2
import yaml
import argparse
import threading
import time
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict
from tier1_node.tracker import SimpleTracker
from tier1_node.attention_teacher import AttentionTeacher
from tier1_node.metrics import MetricsCollector
from tier1_node.publisher import MetricsPublisher

class EdgeSightNode:
    def __init__(self, config_path="config.yaml", source=0, site_id="billboard_a"):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.site_id = site_id
        self.source = source
        self.running = True

        # Display
        self.creative_ids = ["coffee", "phone", "sneaker", "food"]
        self.creatives = {cid: cv2.imread(f"assets/ads/{cid}.png") for cid in self.creative_ids}
        self.current_creative_idx = 0
        self.current_creative_id = self.creative_ids[0]
        self.creative_duration = self.cfg["tier1"]["display"]["creative_duration_s"]
        self.last_creative_change = time.time()

        # Perception
        self.yolo = YOLO(self.cfg["tier1"]["perception"]["yolo_model"])
        self.conf_thr = self.cfg["tier1"]["perception"]["confidence_threshold"]
        self.tracker = SimpleTracker()
        self.attention = AttentionTeacher(
            self.cfg["tier1"]["attention"]["yaw_threshold_deg"],
            self.cfg["tier1"]["attention"]["pitch_threshold_deg"]
        )
        self.looking_time = defaultdict(float)
        self.last_seen = {}
        self.vehicle_classes = {2, 3, 5, 7}

        # Metrics
        window_s = self.cfg["tier1"]["metrics"].get("publish_interval_s", 60)
        min_look = self.cfg["tier1"]["attention"]["min_look_duration_s"]
        self.metrics = MetricsCollector(self.cfg["tier1"]["metrics"]["db_path"], window_s, min_look)

        # Publisher
        broker = self.cfg["tier2"]["mqtt"]["broker"]
        port = self.cfg["tier2"]["mqtt"]["port"]
        self.publisher = MetricsPublisher(broker, port, site_id)

        # Windows
        cv2.namedWindow("EdgeSight Billboard", cv2.WINDOW_NORMAL)
        if self.cfg["tier1"]["display"]["fullscreen"]:
            cv2.setWindowProperty("EdgeSight Billboard", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.namedWindow("EdgeSight Debug", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("EdgeSight Debug", 960, 540)

    def _blur_faces(self, frame, faces):
        for face in faces:
            x1, y1, x2, y2 = face["bbox"]
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                blurred = cv2.GaussianBlur(roi, (99, 99), 30)
                frame[y1:y2, x1:x2] = blurred
        return frame

    def run(self):
        cap = cv2.VideoCapture(self.source)
        fps_time = time.time()
        fps = 0

        while cap.isOpened() and self.running:
            ret, frame = cap.read()
            if not ret:
                break

            t_start = time.time()

            # Rotate creative
            now = time.time()
            if now - self.last_creative_change >= self.creative_duration:
                self.current_creative_idx = (self.current_creative_idx + 1) % len(self.creative_ids)
                self.current_creative_id = self.creative_ids[self.current_creative_idx]
                self.last_creative_change = now
                print(f"Creative: {self.current_creative_id}")

            # YOLO
            results = self.yolo(frame, conf=self.conf_thr, classes=[0, 2, 3, 5, 7], verbose=False)
            detections = results[0].boxes.data.cpu().numpy() if len(results[0].boxes) > 0 else []

            people = [d for d in detections if int(d[5]) == 0]
            vehicles = [d for d in detections if int(d[5]) in self.vehicle_classes]

            # Track
            tracks = self.tracker.update(people)
            faces = self.attention.detect_faces(frame)

            # Update looking time
            for tid, bbox in tracks:
                x1, y1, x2, y2 = bbox
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                looking = False
                for face in faces:
                    fx1, fy1, fx2, fy2 = face["bbox"]
                    fcx, fcy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
                    if ((cx - fcx)**2 + (cy - fcy)**2)**0.5 < 150:
                        looking = face["looking"]
                        break

                if tid in self.last_seen:
                    dt = now - self.last_seen[tid]
                    if looking:
                        self.looking_time[tid] += dt
                self.last_seen[tid] = now

                # Update metrics
                self.metrics.update_track(tid, self.looking_time[tid], self.current_creative_id)

            # Vehicles
            self.metrics.vehicle_count += len(vehicles)

            # Publish metrics
            if self.metrics.should_publish():
                m = self.metrics.calculate_and_reset()
                self.publisher.publish(m)
                print(f"Published: OTS={m['ots']}, Imp={m['impressions']}, Att={m['attention_rate']}, Veh={m['vehicle_count']}")

            # Display billboard
            cv2.imshow("EdgeSight Billboard", self.creatives[self.current_creative_id])

            # Debug overlay
            debug = frame.copy()
            debug = self._blur_faces(debug, faces)

            for tid, bbox in tracks:
                x1, y1, x2, y2 = map(int, bbox)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                looking = any(
                    ((cx - (f["bbox"][0]+f["bbox"][2])/2)**2 + (cy - (f["bbox"][1]+f["bbox"][3])/2)**2)**0.5 < 150
                    and f["looking"] for f in faces
                )
                color = (0, 255, 0) if looking else (0, 0, 255)
                cv2.rectangle(debug, (x1, y1), (x2, y2), color, 2)
                cv2.putText(debug, f"P{tid} {'LOOK' if looking else 'NOT'}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            for veh in vehicles:
                x1, y1, x2, y2 = map(int, veh[:4])
                cv2.rectangle(debug, (x1, y1), (x2, y2), (255, 0, 0), 2)

            if time.time() - fps_time > 1.0:
                fps = 1.0 / (time.time() - t_start + 1e-6)
                fps_time = time.time()
            cv2.putText(debug, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.imshow("EdgeSight Debug", debug)

            if cv2.waitKey(1) & 0xFF == 27:
                self.running = False

        cap.release()
        cv2.destroyAllWindows()
        self.publisher.disconnect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0, help="Camera ID or video path")
    parser.add_argument("--site", default="billboard_a", help="Site ID")
    args = parser.parse_args()

    source = int(args.source) if str(args.source).isdigit() else args.source
    node = EdgeSightNode(source=source, site_id=args.site)
    node.run()
