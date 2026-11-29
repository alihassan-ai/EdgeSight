"""Duty cycling driven by the Tier-0 PIR sensor + CPU-time based energy estimate.

No motion for `no_motion_timeout_s` -> SLEEP (detection paused, display dimmed).
Motion -> ACTIVE immediately. If no Tier-0 sensor has ever reported, the node stays ACTIVE.

Energy model (assumption, documented in README): E = P_active * t_active + P_sleep * t_sleep, with
Pi-4-class power figures from config. Baseline (no duty cycling) = P_active * (t_active + t_sleep).
Measured inputs: wall time in each state and process CPU time in each state.
"""
from __future__ import annotations

import time


class DutyCycler:
    def __init__(self, cfg: dict, clock=time.time, cpu_clock=time.process_time):
        self.enabled = cfg.get("enabled", True)
        self.timeout = cfg["no_motion_timeout_s"]
        self.p_active = cfg["active_power_w"]
        self.p_sleep = cfg["sleep_power_w"]
        self.clock, self.cpu_clock = clock, cpu_clock
        self.sensor_seen = False
        self.last_motion = clock()
        self.light = None
        self.state = "active"
        self._t_state = clock()
        self._cpu_state = cpu_clock()
        self.wall = {"active": 0.0, "sleep": 0.0}
        self.cpu = {"active": 0.0, "sleep": 0.0}
        self.transitions = 0

    def on_sensor(self, motion: bool, light: float | None = None) -> None:
        self.sensor_seen = True
        self.light = light
        if motion:
            self.last_motion = self.clock()

    def _switch(self, new: str) -> None:
        now, cpu = self.clock(), self.cpu_clock()
        self.wall[self.state] += now - self._t_state
        self.cpu[self.state] += cpu - self._cpu_state
        self._t_state, self._cpu_state = now, cpu
        if new != self.state:
            self.transitions += 1
        self.state = new

    def update(self) -> str:
        """Returns current state ('active' | 'sleep')."""
        if not (self.enabled and self.sensor_seen):
            want = "active"
        else:
            want = "sleep" if self.clock() - self.last_motion > self.timeout else "active"
        if want != self.state:
            self._switch(want)
        return self.state

    def energy(self) -> dict:
        self._switch(self.state)  # flush current interval
        ta, ts = self.wall["active"], self.wall["sleep"]
        e = self.p_active * ta + self.p_sleep * ts
        base = self.p_active * (ta + ts)
        return {"wall_active_s": round(ta, 2), "wall_sleep_s": round(ts, 2),
                "cpu_active_s": round(self.cpu["active"], 2), "cpu_sleep_s": round(self.cpu["sleep"], 2),
                "energy_j": round(e, 1), "baseline_energy_j": round(base, 1),
                "energy_saved_pct": round(100 * (1 - e / base), 1) if base > 0 else 0.0,
                "transitions": self.transitions}
