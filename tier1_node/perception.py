#!/usr/bin/env python3
"""Perception: YOLO detection + tracking + attention teacher."""
import cv2
import yaml
import argparse
import time
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict
from tier1_node.tracker import SimpleTracker
from tier1_node.attention_teacher import AttentionTeacher

class PerceptionModule:
    def __init__(self, config_path="config.yaml", source=0):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        self.source = source
        self.yolo = YOLO(cfg["tier1"]["perception"]["yolo_model"])
        self.conf_thr = cfg["tier1"]["perception"]["confidence_threshold"]
        self.yaw_thr = cfg["tier1"]["attention"]["yaw_threshold_deg"]
        self.pitch_thr = cfg["tier1"]["attention"]["pitch_threshold_deg"]

        self.tracker = SimpleTracker()
        self.attention = AttentionTeacher(self.yaw_thr, self.pitch_thr)

        # Track looking time
        self.looking_time = defaultdict(float)
        self.last_seen = {}

        # Vehicle classes (COCO: car=2, motorbike=3, bus=5, truck=7)
        self.vehicle_classes = {2, 3, 5, 7}

    def _blur_faces(self, frame, faces):
        """Blur detected faces for privacy."""
        for face in faces:
            x1, y1, x2, y2 = face["bbox"]
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                blurred = cv2.GaussianBlur(roi, (99, 99), 30)
                frame[y1:y2, x1:x2] = blurred
        return frame

    def run(self):
        cap = cv2.VideoCapture(self.source)
        cv2.namedWindow("EdgeSight Debug", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("EdgeSight Debug", 1280, 720)

        fps_time = time.time()
        fps = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            t_start = time.time()

            # YOLO detection
            results = self.yolo(frame, conf=self.conf_thr, classes=[0, 2, 3, 5, 7], verbose=False)
            detections = results[0].boxes.data.cpu().numpy() if len(results[0].boxes) > 0 else []

            # Separate people and vehicles
            people = [d for d in detections if int(d[5]) == 0]
            vehicles = [d for d in detections if int(d[5]) in self.vehicle_classes]

            # Track people
            tracks = self.tracker.update(people)

            # Attention for each track
            faces = self.attention.detect_faces(frame)

            # Match faces to tracks (simple nearest)
            for tid, bbox in tracks:
                x1, y1, x2, y2 = bbox
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

                looking = False
                for face in faces:
                    fx1, fy1, fx2, fy2 = face["bbox"]
                    fcx, fcy = (fx1 + fx2) / 2, (fy1 + fy2) / 2
                    dist = ((cx - fcx)**2 + (cy - fcy)**2)**0.5
                    if dist < 150:  # proximity threshold
                        looking = face["looking"]
                        break

                # Update looking time
                now = time.time()
                if tid in self.last_seen:
                    dt = now - self.last_seen[tid]
                    if looking:
                        self.looking_time[tid] += dt
                self.last_seen[tid] = now

            # Debug overlay (blur faces first)
            debug = frame.copy()
            debug = self._blur_faces(debug, faces)

            # Draw person tracks
            for tid, bbox in tracks:
                x1, y1, x2, y2 = map(int, bbox)
                looking_status = "LOOKING" if any(
                    abs((x1+x2)/2 - (f["bbox"][0]+f["bbox"][2])/2) < 150 and f["looking"]
                    for f in faces
                ) else "NOT"
                color = (0, 255, 0) if looking_status == "LOOKING" else (0, 0, 255)
                cv2.rectangle(debug, (x1, y1), (x2, y2), color, 2)
                cv2.putText(debug, f"P{tid} {looking_status}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Draw vehicles
            for veh in vehicles:
                x1, y1, x2, y2 = map(int, veh[:4])
                cv2.rectangle(debug, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(debug, "VEH", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            # FPS
            if time.time() - fps_time > 1.0:
                fps = 1.0 / (time.time() - t_start + 1e-6)
                fps_time = time.time()
            cv2.putText(debug, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.imshow("EdgeSight Debug", debug)

            if cv2.waitKey(1) & 0xFF == 27:  # Esc
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0, help="Camera ID or video path")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    perc = PerceptionModule(source=source)
    perc.run()
