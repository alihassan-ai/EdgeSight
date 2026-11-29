"""Config loader: config.yaml + environment overrides (secrets only from env/.env)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines); never overrides real env vars."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict:
    _load_dotenv()
    p = Path(path or os.environ.get("EDGESIGHT_CONFIG", ROOT / "config.yaml"))
    cfg = yaml.safe_load(p.read_text())
    m = cfg["mqtt"]
    m["broker"] = os.environ.get("MQTT_HOST", m["broker"])
    m["tls"] = os.environ.get("MQTT_TLS", "1" if m.get("tls") else "0") == "1"
    m["port"] = int(os.environ.get("MQTT_PORT", 8883 if m["tls"] else m["port"]))
    cfg["influxdb"]["url"] = os.environ.get("INFLUX_URL", cfg["influxdb"]["url"])
    cfg["influxdb"]["token"] = os.environ.get("INFLUX_TOKEN", "")
    if "DP_EPSILON" in os.environ:
        cfg["privacy"]["dp_epsilon"] = os.environ["DP_EPSILON"]
    if "OTA_PUBLIC_URL" in os.environ:
        cfg["fog"]["ota"]["public_url"] = os.environ["OTA_PUBLIC_URL"]
    return cfg


def parse_epsilon(v) -> float:
    if v is None:
        return float("inf")
    if isinstance(v, str) and v.strip().lower() in ("inf", "infinity", "none", "off"):
        return float("inf")
    e = float(v)
    if e <= 0:
        raise ValueError("epsilon must be > 0")
    return e


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
