#!/usr/bin/env python3
"""Face crop capture with proper teacher (MediaPipe) vs ground truth (prompt) separation."""
import cv2
import numpy as np
import argparse
import time
import json
from pathlib import Path
import mediapipe as mp

class FaceCropCapture:
    def __init__(self, session_name, duration_min=120):
        self.session = session_name
        self.duration_s = duration_min * 60
        self.output_dir = Path(f"face_crops/{session_name}")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # MediaPipe Face Mesh for teacher labels
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5
        )

        # MediaPipe Face Detection for cropping + keypoints
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,  # short range
            min_detection_confidence=0.5
        )

        # 3D model points for solvePnP
        self.model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0)
        ], dtype=np.float64)

        self.focal_length = 1920
        self.camera_matrix = np.array([
            [self.focal_length, 0, 960],
            [0, self.focal_length, 540],
            [0, 0, 1]
        ], dtype=np.float64)
        self.dist_coeffs = np.zeros((4, 1))

        # Thresholds
        self.yaw_thr = 30.0
        self.pitch_thr = 20.0

        # Prompts
        self.prompts = [
            ("LOOK AT SCREEN", 1),
            ("LOOK AWAY - LEFT", 0),
            ("LOOK AWAY - RIGHT", 0),
            ("LOOK AWAY - DOWN", 0),
            ("LOOK AWAY - UP", 0),
        ]
        self.prompt_duration = 4.0
        self.transition_skip = 0.5

        self.cap = cv2.VideoCapture(0)
        self.crop_count = 0
        self.metadata = []

    def _compute_head_pose(self, face_landmarks, w, h):
        """Compute yaw/pitch from face mesh landmarks."""
        indices = [1, 152, 33, 263, 61, 291]
        image_points = []
        for idx in indices:
            lm = face_landmarks.landmark[idx]
            image_points.append([lm.x * w, lm.y * h])
        image_points = np.array(image_points, dtype=np.float64)

        success, rotation_vec, _ = cv2.solvePnP(
            self.model_points, image_points,
            self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None, None

        rmat, _ = cv2.Rodrigues(rotation_vec)
        sy = np.sqrt(rmat[0, 0]**2 + rmat[1, 0]**2)
        pitch = np.arctan2(-rmat[2, 0], sy) * 180 / np.pi
        yaw = np.arctan2(rmat[2, 1], rmat[2, 2]) * 180 / np.pi

        return yaw, pitch

    def run(self):
        start_time = time.time()
        prompt_idx = 0
        last_prompt_change = start_time

        cv2.namedWindow("Capture Session", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Capture Session", 1280, 720)

        print(f"Starting session '{self.session}' for {self.duration_s/60:.0f} minutes...")
        print("Follow prompts. ESC to stop.")

        while time.time() - start_time < self.duration_s:
            ret, frame = self.cap.read()
            if not ret:
                break

            now = time.time()
            elapsed_in_prompt = now - last_prompt_change

            if elapsed_in_prompt >= self.prompt_duration:
                prompt_idx = (prompt_idx + 1) % len(self.prompts)
                last_prompt_change = now
                elapsed_in_prompt = 0

            prompt_text, ground_truth = self.prompts[prompt_idx]

            # Detect face for cropping
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detection_results = self.face_detection.process(rgb)
            mesh_results = self.face_mesh.process(rgb)

            display = frame.copy()
            h, w = display.shape[:2]

            # Display prompt
            color = (0, 255, 0) if ground_truth == 1 else (0, 0, 255)
            cv2.putText(display, prompt_text, (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 2.0, color, 4)

            remaining = self.prompt_duration - elapsed_in_prompt
            cv2.putText(display, f"{remaining:.1f}s", (50, 180),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

            total_elapsed = now - start_time
            cv2.putText(display, f"{total_elapsed:.0f}s / {self.duration_s:.0f}s",
                       (50, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Save crop if detected and past transition
            if (elapsed_in_prompt > self.transition_skip and
                detection_results and detection_results.detections and
                mesh_results and mesh_results.multi_face_landmarks):

                detection = detection_results.detections[0]
                bbox = detection.location_data.relative_bounding_box

                # Extract with 30% margin
                margin = 0.3
                x1 = max(0, int((bbox.xmin - bbox.width * margin) * w))
                y1 = max(0, int((bbox.ymin - bbox.height * margin) * h))
                x2 = min(w, int((bbox.xmin + bbox.width * (1 + margin)) * w))
                y2 = min(h, int((bbox.ymin + bbox.height * (1 + margin)) * h))

                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size > 0:
                    face_96 = cv2.resize(face_crop, (96, 96))

                    # Teacher: compute yaw/pitch from Face Mesh
                    face_landmarks = mesh_results.multi_face_landmarks[0]
                    yaw, pitch = self._compute_head_pose(face_landmarks, w, h)

                    if yaw is not None and pitch is not None:
                        # Teacher probability: sigmoid based on distance from thresholds
                        yaw_dist = abs(yaw) / self.yaw_thr
                        pitch_dist = abs(pitch) / self.pitch_thr
                        max_dist = max(yaw_dist, pitch_dist)
                        teacher_prob = 1.0 / (1.0 + np.exp(5 * (max_dist - 1.0)))

                        # Extract BlazeFace keypoints (6 points)
                        keypoints = []
                        for kp in detection.location_data.relative_keypoints[:6]:
                            keypoints.extend([kp.x, kp.y])

                        # Save
                        crop_filename = f"crop_{self.crop_count:05d}.jpg"
                        cv2.imwrite(str(self.output_dir / crop_filename), face_96)

                        self.metadata.append({
                            "filename": crop_filename,
                            "timestamp": now - start_time,
                            "ground_truth": ground_truth,
                            "teacher_prob": float(teacher_prob),
                            "yaw": float(yaw),
                            "pitch": float(pitch),
                            "keypoints": keypoints
                        })

                        self.crop_count += 1

                # Draw bbox
                cv2.rectangle(display, (x1, y1), (x2, y2), (255, 0, 0), 2)

            cv2.imshow("Capture Session", display)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        # Save metadata
        with open(self.output_dir / "metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=2)

        self.cap.release()
        cv2.destroyAllWindows()

        print(f"Session complete! Captured {self.crop_count} crops.")
        print(f"Saved to {self.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--duration", type=int, default=120, help="Duration in seconds")
    args = parser.parse_args()

    capturer = FaceCropCapture(args.session, args.duration)
    capturer.run()
