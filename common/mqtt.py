"""MQTT client factory: per-device credentials + optional TLS, taken from env (.env)."""
from __future__ import annotations

import os
import ssl

import paho.mqtt.client as mqtt

from common.config import load_config, resolve


def creds_for(identity: str) -> tuple[str | None, str | None]:
    """Username/password for a device or service. Env: MQTT_USER_<ID>, MQTT_PASS_<ID>."""
    key = identity.upper().replace("-", "_")
    return os.environ.get(f"MQTT_USER_{key}", identity if os.environ.get(f"MQTT_PASS_{key}") else None), \
        os.environ.get(f"MQTT_PASS_{key}")


def make_client(client_id: str, identity: str | None = None, clean_session: bool = True,
                cfg: dict | None = None) -> mqtt.Client:
    cfg = cfg or load_config()
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, clean_session=clean_session)
    user, pw = creds_for(identity or client_id)
    if user and pw:
        c.username_pw_set(user, pw)
    if cfg["mqtt"]["tls"]:
        ca = resolve(os.environ.get("MQTT_CA", cfg["mqtt"]["ca_cert"]))
        c.tls_set(ca_certs=str(ca), tls_version=ssl.PROTOCOL_TLS_CLIENT)
    c.reconnect_delay_set(min_delay=1, max_delay=5)
    return c


def connect(c: mqtt.Client, cfg: dict | None = None, keepalive: int = 30) -> None:
    cfg = cfg or load_config()
    c.connect_async(cfg["mqtt"]["broker"], cfg["mqtt"]["port"], keepalive=keepalive)


def topic(*parts: str, cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    return "/".join([cfg["mqtt"]["topic_root"], *parts])
