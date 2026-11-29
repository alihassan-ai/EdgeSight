"""Vehicle speed / exposure via homography."""
import pytest

from tier1_node.vehicles import VehicleExposure, homography_from_points

# 100 px = 1 m
H = homography_from_points([[0, 0], [100, 0], [100, 100], [0, 100]], [[0, 0], [1, 0], [1, 1], [0, 1]])


def test_speed_and_exposure():
    ve = VehicleExposure(H, visibility_distance_m=10.0, min_track_s=0.5)
    ve.update_track(1, (100, 100, 110, 110), 0.0)
    ve.update_track(1, (600, 100, 610, 110), 1.0)  # 5 m in 1 s = 18 km/h
    m = ve.window_metrics()
    assert m["n"] == 1
    assert m["avg_speed_kmh"] == pytest.approx(18.0, rel=1e-3)
    assert m["driver_exposure_s"] == pytest.approx(10.0 / 5.0, rel=1e-3)


def test_no_homography_no_speed():
    ve = VehicleExposure(None)
    ve.update_track(1, (0, 0, 10, 10), 0.0)
    assert ve.window_metrics() == {"avg_speed_kmh": 0.0, "driver_exposure_s": 0.0, "n": 0}


def test_implausible_speed_discarded():
    ve = VehicleExposure(H, min_track_s=0.1)
    ve.update_track(1, (0, 0, 10, 10), 0.0)
    ve.update_track(1, (100000, 0, 100010, 10), 0.2)  # 1000 m in 0.2 s
    assert ve.window_metrics()["n"] == 0


def test_truncated_box_uses_visible_edge():
    # car leaving at the bottom: bottom edge stuck at frame border, top edge moves
    ve = VehicleExposure(H, min_track_s=0.5)
    ve.update_track(1, (10, 300, 50, 400), 0.0, frame_wh=(640, 400))
    ve.update_track(2, (10, 0, 50, 400), 0.5, frame_wh=(640, 400))  # cut top and bottom -> ignored
    ve.update_track(1, (10, 400, 50, 400), 1.0, frame_wh=(640, 400))
    m = ve.window_metrics()
    assert 2 not in ve.positions or not ve.positions[2]
    assert m["n"] == 1 and m["avg_speed_kmh"] == pytest.approx(3.6, rel=1e-3)  # 1 m/s (top edge 300->400)


def test_reset_window_prunes_stale():
    ve = VehicleExposure(H)
    ve.update_track(1, (0, 0, 10, 10), 0.0)
    ve.reset_window(now=100.0)
    assert ve.positions == {} and ve.speeds == {}
