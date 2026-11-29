"""JSON schemas for every MQTT message the fog accepts (validated before any processing)."""
from __future__ import annotations

from jsonschema import Draft202012Validator

SITE = {"type": "string", "pattern": "^[a-z0-9_]{1,32}$"}
TS = {"type": "number", "minimum": 0}
COUNT = {"type": "integer", "minimum": 0, "maximum": 100000}
HEX64 = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
CREATIVE_MAP = {"type": "object", "maxProperties": 16,
                "propertyNames": {"pattern": "^[a-z0-9_]{1,32}$"},
                "additionalProperties": COUNT}

METRICS = {
    "type": "object",
    "required": ["v", "site_id", "seq", "ts", "prev_hash", "hash", "signature", "window_s", "ots",
                 "impressions", "attention_rate", "avg_dwell_s", "vehicle_count", "creative_breakdown"],
    "additionalProperties": False,
    "properties": {
        "v": {"const": 1}, "site_id": SITE, "seq": {"type": "integer", "minimum": 1}, "ts": TS,
        "prev_hash": HEX64, "hash": HEX64, "signature": {"type": "string", "pattern": "^[0-9a-f]{128}$"},
        "window_s": {"type": "number", "minimum": 0, "maximum": 86400},
        "ots": COUNT, "impressions": COUNT, "vehicle_count": COUNT,
        "attention_rate": {"type": "number", "minimum": 0, "maximum": 1},
        "avg_dwell_s": {"type": "number", "minimum": 0, "maximum": 3600},
        "avg_speed_kmh": {"type": "number", "minimum": 0, "maximum": 300},
        "driver_exposure_s": {"type": "number", "minimum": 0, "maximum": 1e6},
        "creative_breakdown": CREATIVE_MAP, "creative_ots": CREATIVE_MAP,
        "model_version": {"type": "string", "maxLength": 64},
        "state": {"enum": ["active", "sleep"]},
    },
}

STATUS = {
    "type": "object", "required": ["site_id", "ts", "state"],
    "properties": {"site_id": SITE, "ts": TS, "state": {"enum": ["active", "sleep", "offline"]},
                   "fps": {"type": "number", "minimum": 0, "maximum": 1000},
                   "model_version": {"type": "string", "maxLength": 64},
                   "cpu_pct": {"type": "number", "minimum": 0}, "rss_mb": {"type": "number", "minimum": 0},
                   "backlog": COUNT, "energy_saved_pct": {"type": "number"},
                   "energy_j": {"type": "number"}, "baseline_energy_j": {"type": "number"}},
}

ALERT = {
    "type": "object", "required": ["site_id", "ts", "type"],
    "properties": {"site_id": SITE, "ts": TS,
                   "type": {"enum": ["camera_blocked", "frozen_frames", "detection_drop", "display_stalled",
                                     "camera_disconnected"]},
                   "detail": {"type": "string", "maxLength": 200}},
}

SENSOR = {
    "type": "object", "required": ["site_id", "ts", "motion"],
    "properties": {"site_id": SITE, "ts": TS, "motion": {"type": "boolean"},
                   "light": {"type": ["number", "null"], "minimum": 0, "maximum": 100000},
                   "device": {"type": "string", "maxLength": 32}},
}

OTA_EVENT = {
    "type": "object", "required": ["site_id", "ts", "result", "version"],
    "properties": {"site_id": SITE, "ts": TS, "result": {"enum": ["applied", "rejected", "skipped"]},
                   "reason": {"type": "string", "maxLength": 64}, "version": {"type": "string", "maxLength": 64},
                   "active_version": {"type": "string", "maxLength": 64}},
}

BANDIT = {
    "type": "object", "required": ["site_id", "ts", "creative"],
    "properties": {"site_id": SITE, "ts": TS, "creative": {"type": "string", "maxLength": 32},
                   "posterior": CREATIVE_MAP | {"additionalProperties": {"type": "number"}}},
}

VALIDATORS = {k: Draft202012Validator(v) for k, v in
              {"metrics": METRICS, "status": STATUS, "alerts": ALERT, "tier0": SENSOR,
               "ota": OTA_EVENT, "bandit": BANDIT}.items()}


def validate(kind: str, msg) -> str | None:
    """Returns None if valid, else a short error string."""
    v = VALIDATORS.get(kind)
    if v is None:
        return f"unknown_kind:{kind}"
    err = next(iter(v.iter_errors(msg)), None)
    return None if err is None else f"{'/'.join(map(str, err.path)) or '-'}: {err.message[:120]}"
