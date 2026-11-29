"""Duty cycling state machine + energy accounting."""
import pytest

from tier1_node.dutycycle import DutyCycler

CFG = {"enabled": True, "no_motion_timeout_s": 30, "active_power_w": 6.0, "sleep_power_w": 2.0}


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def test_stays_active_without_sensor():
    c = Clock()
    d = DutyCycler(CFG, clock=c, cpu_clock=c)
    c.t = 1000
    assert d.update() == "active"


def test_sleep_and_wake():
    c, cpu = Clock(), Clock()
    d = DutyCycler(CFG, clock=c, cpu_clock=cpu)
    d.on_sensor(True, 300)
    c.t = 20
    assert d.update() == "active"
    c.t = 31
    assert d.update() == "sleep"
    c.t = 91
    d.on_sensor(True, 280)
    assert d.update() == "active" and d.transitions == 2
    c.t = 100
    e = d.energy()
    assert e["wall_active_s"] == pytest.approx(31 + 9) and e["wall_sleep_s"] == pytest.approx(60)
    assert e["energy_j"] == pytest.approx(6 * 40 + 2 * 60)
    assert e["baseline_energy_j"] == pytest.approx(6 * 100)
    assert e["energy_saved_pct"] == pytest.approx(100 * (1 - 360 / 600), abs=0.1)
    assert d.light == 280


def test_disabled_never_sleeps():
    c = Clock()
    d = DutyCycler({**CFG, "enabled": False}, clock=c, cpu_clock=c)
    d.on_sensor(False)
    c.t = 500
    assert d.update() == "active"
