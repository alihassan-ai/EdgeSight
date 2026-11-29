"""Test vehicle speed and exposure calculations."""
import numpy as np
from tier1_node.vehicles import VehicleExposure

def test_speed_calculation():
    """Test homography-based speed calculation."""
    # Homography: 4 points (image px -> world meters)
    # Simple 1:1 mapping for test: (100,100)->(1,1), (200,100)->(2,1), (100,200)->(1,2), (200,200)->(2,2)
    homography_points = [
        ((100, 100), (1, 1)),
        ((200, 100), (2, 1)),
        ((100, 200), (1, 2)),
        ((200, 200), (2, 2))
    ]

    ve = VehicleExposure(homography_points, visibility_distance_m=10.0)

    # Simulate vehicle moving 100px in 1s (should be ~1 m/s = 3.6 km/h)
    ve.update_track(1, (100, 100, 110, 110), 0.0)
    ve.update_track(1, (200, 100, 210, 110), 1.0)

    metrics = ve.get_window_metrics()
    assert metrics["vehicle_count"] == 1
    assert 3.0 < metrics["avg_speed_kmh"] < 4.5  # ~3.6 km/h with tolerance
    assert 8.0 < metrics["avg_exposure_s"] < 12.0  # ~10s exposure

def test_exposure_calculation():
    """Test exposure time calculation."""
    homography_points = [
        ((0, 0), (0, 0)),
        ((100, 0), (10, 0)),
        ((0, 100), (0, 10)),
        ((100, 100), (10, 10))
    ]

    ve = VehicleExposure(homography_points, visibility_distance_m=10.0)

    # Vehicle at 10 m/s -> exposure = 10m / 10m/s = 1s
    ve.update_track(1, (0, 0, 10, 10), 0.0)
    ve.update_track(1, (100, 0, 110, 10), 1.0)  # Moved 10m in 1s

    metrics = ve.get_window_metrics()
    assert 0.8 < metrics["avg_exposure_s"] < 1.2  # ~1s exposure

def test_zero_vehicles():
    """Test zero vehicles case."""
    ve = VehicleExposure()
    metrics = ve.get_window_metrics()
    assert metrics["vehicle_count"] == 0
    assert metrics["avg_speed_kmh"] == 0.0
