"""Teacher attention model using MediaPipe face mesh + head pose."""
import cv2
import numpy as np
import mediapipe as mp

class AttentionTeacher:
    def __init__(self, yaw_threshold=30, pitch_threshold=20):
        self.yaw_thr = yaw_threshold
        self.pitch_thr = pitch_threshold
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=5,
            refine_landmarks=False,
            min_detection_confidence=0.5
        )

        # 3D model points (generic face)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, -330.0, -65.0),     # Chin
            (-225.0, 170.0, -135.0),  # Left eye left corner
            (225.0, 170.0, -135.0),   # Right eye right corner
            (-150.0, -150.0, -125.0), # Left Mouth corner
            (150.0, -150.0, -125.0)   # Right mouth corner
        ], dtype=np.float64)

        # Camera matrix (approximate for 1920x1080)
        self.focal_length = 1920
        self.camera_matrix = np.array([
            [self.focal_length, 0, 960],
            [0, self.focal_length, 540],
            [0, 0, 1]
        ], dtype=np.float64)
        self.dist_coeffs = np.zeros((4, 1))

    def detect_faces(self, frame):
        """Returns list of (bbox, yaw, pitch, looking) for each face."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        faces = []
        if results.multi_face_landmarks:
            h, w = frame.shape[:2]
            for face_landmarks in results.multi_face_landmarks:
                # Get 2D landmarks for head pose (MediaPipe indices)
                # 1=nose, 152=chin, 33=left eye left, 263=right eye right, 61=left mouth, 291=right mouth
                indices = [1, 152, 33, 263, 61, 291]
                image_points = []
                for idx in indices:
                    lm = face_landmarks.landmark[idx]
                    image_points.append([lm.x * w, lm.y * h])
                image_points = np.array(image_points, dtype=np.float64)

                # solvePnP
                success, rotation_vec, translation_vec = cv2.solvePnP(
                    self.model_points, image_points, self.camera_matrix, self.dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )

                if success:
                    # Convert rotation vector to Euler angles
                    rmat, _ = cv2.Rodrigues(rotation_vec)
                    sy = np.sqrt(rmat[0, 0]**2 + rmat[1, 0]**2)
                    pitch = np.arctan2(-rmat[2, 0], sy) * 180 / np.pi
                    yaw = np.arctan2(rmat[2, 1], rmat[2, 2]) * 180 / np.pi

                    looking = abs(yaw) < self.yaw_thr and abs(pitch) < self.pitch_thr

                    # Bounding box from landmarks
                    xs = [lm.x * w for lm in face_landmarks.landmark]
                    ys = [lm.y * h for lm in face_landmarks.landmark]
                    bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

                    faces.append({
                        "bbox": bbox,
                        "yaw": yaw,
                        "pitch": pitch,
                        "looking": looking
                    })

        return faces
