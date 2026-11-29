#!/usr/bin/env python3
"""Face crop capture tool for attention student training."""
import cv2
import numpy as np
import argparse
import time
import json
from pathlib import Path
from tier1_node.attention_teacher import AttentionTeacher

class FaceCropCapture:
    def __init__(self, session_name, duration_min=5):
        self.session = session_name
        self.duration_s = duration_min * 60
        self.output_dir = Path(f"face_crops/{session_name}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.teacher = AttentionTeacher(yaw_threshold=30, pitch_threshold=20)

        # Prompts alternate every 4s
        self.prompts = [
            ("LOOK AT SCREEN", 1),  # (text, ground_truth_label)
            ("LOOK AWAY - LEFT", 0),
            ("LOOK AWAY - RIGHT", 0),
            ("LOOK AWAY - DOWN", 0),
            ("LOOK AWAY - UP", 0),
        ]
        self.prompt_duration = 4.0
        self.transition_skip = 0.5  # Skip first 0.5s after prompt change

        self.cap = cv2.VideoCapture(0)
        self.crop_count = 0
        self.metadata = []

    def run(self):
        """Run capture session."""
        start_time = time.time()
        prompt_idx = 0
        last_prompt_change = start_time

        cv2.namedWindow("Capture Session", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Capture Session", 1280, 720)

        print(f"Starting session '{self.session}' for {self.duration_s/60:.1f} minutes...")
        print("Follow the on-screen prompts. Press ESC to stop early.")

        while time.time() - start_time < self.duration_s:
            ret, frame = self.cap.read()
            if not ret:
                break

            now = time.time()
            elapsed_in_prompt = now - last_prompt_change

            # Change prompt every 4s
            if elapsed_in_prompt >= self.prompt_duration:
                prompt_idx = (prompt_idx + 1) % len(self.prompts)
                last_prompt_change = now
                elapsed_in_prompt = 0

            prompt_text, ground_truth = self.prompts[prompt_idx]

            # Detect face
            faces = self.teacher.detect_faces(frame)

            # Display prompt
            display = frame.copy()
            h, w = display.shape[:2]
            font_scale = 2.0
            thickness = 4
            color = (0, 255, 0) if ground_truth == 1 else (0, 0, 255)

            cv2.putText(display, prompt_text, (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

            # Countdown
            remaining_in_prompt = self.prompt_duration - elapsed_in_prompt
            cv2.putText(display, f"{remaining_in_prompt:.1f}s", (50, 180),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

            # Total progress
            total_elapsed = now - start_time
            cv2.putText(display, f"Progress: {total_elapsed:.0f}s / {self.duration_s:.0f}s",
                       (50, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Save face crop if detected and past transition
            if faces and elapsed_in_prompt > self.transition_skip:
                face = faces[0]  # Use first detected face
                bbox = face["bbox"]
                x1, y1, x2, y2 = bbox

                # Extract face crop
                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size > 0:
                    # Resize to 64x64
                    face_64 = cv2.resize(face_crop, (64, 64))

                    # Teacher soft score (simple sigmoid based on distance from thresholds)
                    yaw_dist = abs(face["yaw"]) / 30.0  # normalize
                    pitch_dist = abs(face["pitch"]) / 20.0
                    max_dist = max(yaw_dist, pitch_dist)
                    teacher_soft_score = 1.0 / (1.0 + np.exp(5 * (max_dist - 1.0)))  # sigmoid
                    teacher_label = 1 if face["looking"] else 0

                    # Save crop
                    crop_filename = f"crop_{self.crop_count:05d}.jpg"
                    cv2.imwrite(str(self.output_dir / crop_filename), face_64)

                    # Metadata
                    self.metadata.append({
                        "filename": crop_filename,
                        "timestamp": now - start_time,
                        "ground_truth": ground_truth,
                        "teacher_label": teacher_label,
                        "teacher_soft_score": float(teacher_soft_score),
                        "yaw": float(face["yaw"]),
                        "pitch": float(face["pitch"])
                    })

                    self.crop_count += 1

                # Draw bbox
                cv2.rectangle(display, (x1, y1), (x2, y2), (255, 0, 0), 2)

            cv2.imshow("Capture Session", display)

            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

        # Save metadata
        with open(self.output_dir / "metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=2)

        self.cap.release()
        cv2.destroyAllWindows()

        print(f"Session complete! Captured {self.crop_count} face crops.")
        print(f"Saved to {self.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True, help="Session name (s1, s2, s3)")
    parser.add_argument("--duration", type=int, default=5, help="Duration in minutes (default: 5)")
    args = parser.parse_args()

    capturer = FaceCropCapture(args.session, args.duration)
    capturer.run()
