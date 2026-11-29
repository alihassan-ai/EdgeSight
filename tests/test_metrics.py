"""Audience metrics: OTS / impressions counted once per track, per-creative attribution."""
from tier1_node.metrics import MetricsCollector


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_metrics_basic(tmp_path):
    c = Clock()
    m = MetricsCollector(tmp_path / "m.db", window_s=5, min_look_duration_s=1.0, clock=c)
    m.update_track(1, 1.5, "coffee")
    m.update_track(2, 2.0, "phone")
    m.update_track(3, 0.5, "coffee")
    c.t = 5.0
    assert m.should_publish()
    r = m.calculate_and_reset()
    assert (r["ots"], r["impressions"]) == (3, 2)
    assert r["attention_rate"] == round(2 / 3, 3)
    assert r["avg_dwell_s"] == 1.75
    assert r["creative_breakdown"] == {"coffee": 1, "phone": 1}
    assert r["creative_ots"] == {"coffee": 2, "phone": 1}


def test_no_double_counting_across_windows(tmp_path):
    c = Clock()
    m = MetricsCollector(tmp_path / "m.db", window_s=5, clock=c)
    m.update_track(1, 1.2, "coffee")
    c.t = 5
    assert m.calculate_and_reset()["impressions"] == 1
    m.update_track(1, 3.0, "coffee")  # same person still looking in next window
    c.t = 10
    r = m.calculate_and_reset()
    assert r["ots"] == 0 and r["impressions"] == 0 and r["avg_dwell_s"] == 3.0


def test_late_conversion_attributed_to_current_creative(tmp_path):
    c = Clock()
    m = MetricsCollector(tmp_path / "m.db", window_s=5, clock=c)
    m.update_track(7, 0.5, "coffee")
    c.t = 5
    m.calculate_and_reset()
    m.update_track(7, 1.1, "food")
    c.t = 10
    r = m.calculate_and_reset()
    assert r["impressions"] == 1 and r["creative_breakdown"] == {"food": 1} and r["attention_rate"] == 1.0


def test_zero_and_vehicles(tmp_path):
    c = Clock()
    m = MetricsCollector(tmp_path / "m.db", window_s=1, clock=c)
    m.add_vehicle(10)
    m.add_vehicle(10)
    m.add_vehicle(11)
    m.set_vehicle_stats(36.0, 12.0, 2)
    m.add_frame(3)
    c.t = 1
    r = m.calculate_and_reset()
    assert r["ots"] == 0 and r["attention_rate"] == 0.0 and r["vehicle_count"] == 2
    assert r["avg_speed_kmh"] == 36.0 and r["driver_exposure_s"] == 12.0
    assert m.frames == 0 and m.detections == 0
