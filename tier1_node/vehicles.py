"""Vehicle exposure calculation with homography speed estimation."""
import cv2
import numpy as np
from collections import defaultdict
import time

class VehicleExposure:
    def __init__(self, homography_points=None, visibility_distance_m=10.0):
        """
        homography_points: list of 4 (image_point, world_point_meters) tuples
        visibility_distance_m: distance billboard is visible to driver
        """
        self.visibility_distance_m = visibility_distance_m
        self.vehicle_positions = {}  # track_id -> [(timestamp, (x,y)), ...]
        self.vehicle_speeds = {}  # track_id -> speed_mps
        self.vehicle_exposures = {}  # track_id -> exposure_s

        # Homography matrix (image -> world coords in meters)
        self.H = None
        if homography_points and len(homography_points) >= 4:
            src_pts = np.float32([p[0] for p in homography_points[:4]])
            dst_pts = np.float32([p[1] for p in homography_points[:4]])
            self.H = cv2.getPerspectiveTransform(src_pts, dst_pts)

    def update_track(self, track_id, bbox, timestamp):
        """Update vehicle track position and calculate speed."""
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

        if track_id not in self.vehicle_positions:
            self.vehicle_positions[track_id] = []

        self.vehicle_positions[track_id].append((timestamp, (cx, cy)))

        # Keep only recent positions (last 2s for speed calc)
        self.vehicle_positions[track_id] = [
            (t, p) for t, p in self.vehicle_positions[track_id]
            if timestamp - t < 2.0
        ]

        # Calculate speed if we have homography and multiple positions
        if self.H is not None and len(self.vehicle_positions[track_id]) >= 2:
            positions = self.vehicle_positions[track_id]
            t1, (x1, y1) = positions[0]
            t2, (x2, y2) = positions[-1]

            if t2 - t1 > 0.1:  # At least 100ms gap
                # Transform to world coordinates
                p1_world = cv2.perspectiveTransform(np.array([[[x1, y1]]], dtype=np.float32), self.H)[0][0]
                p2_world = cv2.perspectiveTransform(np.array([[[x2, y2]]], dtype=np.float32), self.H)[0][0]

                # Distance in meters
                distance_m = np.linalg.norm(p2_world - p1_world)
                time_s = t2 - t1
                speed_mps = distance_m / time_s

                self.vehicle_speeds[track_id] = speed_mps

                # Exposure time = visibility_distance / speed
                if speed_mps > 0.1:  # Avoid division by zero for stopped vehicles
                    self.vehicle_exposures[track_id] = self.visibility_distance_m / speed_mps
                else:
                    self.vehicle_exposures[track_id] = 10.0  # Cap for stopped vehicles

    def get_window_metrics(self):
        """Get metrics for current window."""
        if not self.vehicle_speeds:
            return {
                "vehicle_count": 0,
                "avg_speed_kmh": 0.0,
                "avg_exposure_s": 0.0,
                "total_driver_exposure_s": 0.0
            }

        speeds_kmh = [v * 3.6 for v in self.vehicle_speeds.values()]
        exposures_s = list(self.vehicle_exposures.values())

        return {
            "vehicle_count": len(self.vehicle_speeds),
            "avg_speed_kmh": np.mean(speeds_kmh) if speeds_kmh else 0.0,
            "avg_exposure_s": np.mean(exposures_s) if exposures_s else 0.0,
            "total_driver_exposure_s": sum(exposures_s)
        }

    def reset_window(self):
        """Reset for new window."""
        self.vehicle_positions.clear()
        self.vehicle_speeds.clear()
        self.vehicle_exposures.clear()
