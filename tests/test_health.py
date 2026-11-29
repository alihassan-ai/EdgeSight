"""Health monitor: blocked camera, frozen frames, detection drop (activity-aware), display stall, cooldown."""
import numpy as np

from common.config import load_config
from tier1_node.health import HealthMonitor

CFG = load_config()["health"]


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def noise(seed):
    return np.random.default_rng(seed).integers(0, 255, (120, 160, 3), dtype=np.uint8)


def test_camera_blocked_alert_and_cooldown():
    c = Clock()
    h = HealthMonitor(CFG, clock=c)
    dark = np.full((120, 160, 3), 5, np.uint8)
    a = h.check_frame(dark)
    assert [x["type"] for x in a] == ["camera_blocked"]
    assert h.check_frame(dark) == []          # cooldown suppresses repeats
    c.t += CFG["alert_cooldown_s"] + 1
    assert h.check_frame(dark)[0]["type"] == "camera_blocked"
    h.check_frame(noise(1))
    assert "camera_blocked" not in h.active


def test_frozen_frames():
    h = HealthMonitor(CFG, clock=Clock())
    f = noise(2)
    alerts = []
    for _ in range(CFG["frozen_frames"] + 1):
        alerts += h.check_frame(f)
    assert "frozen_frames" in [a["type"] for a in alerts]
    h.check_frame(noise(3))
    assert "frozen_frames" not in h.active


def test_detection_drop_only_when_scene_busy():
    h = HealthMonitor(CFG, clock=Clock())
    for _ in range(5):
        assert h.check_window(2.0, activity=10.0) == []
    # empty street: zero detections but no scene activity -> no alert
    for _ in range(4):
        assert h.check_window(0.0, activity=0.5) == []
    # busy scene but detector returns nothing for 2 windows -> alert
    assert h.check_window(0.0, activity=10.0) == []
    a = h.check_window(0.0, activity=10.0)
    assert a and a[0]["type"] == "detection_drop"
    h.check_window(2.0, activity=10.0)
    assert "detection_drop" not in h.active


def test_activity_measured_from_frames():
    h = HealthMonitor(CFG, clock=Clock())
    for s in range(5):
        h.check_frame(noise(s))
    assert h.activity and np.mean(h.activity) > CFG.get("min_activity", 2.0)


def test_display_stall():
    c = Clock()
    h = HealthMonitor(CFG, clock=c)
    assert h.check_display() == []           # display never started -> nothing
    h.display_tick()
    c.t += CFG["display_stall_s"] + 1
    assert h.check_display()[0]["type"] == "display_stalled"
    h.display_tick()
    assert h.check_display() == [] and "display_stalled" not in h.active
