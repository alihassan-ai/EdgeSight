#!/usr/bin/env python3
"""QR attribution service (Tier 3): each billboard creative shows a QR to /q/<site>/<creative>.

A scan logs one event {site, creative} to InfluxDB (no cookies, no IP or device stored) and
returns a small landing page. Grafana joins scans with impressions -> per-creative funnel.
"""
from __future__ import annotations

import html
import re

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

from common.config import load_config

cfg = load_config()
SLUG = re.compile(r"^[a-z0-9_]{1,32}$")
CREATIVES = set(cfg["node"]["creatives"])
SITES = set(cfg["sites"])
app = FastAPI(title="EdgeSight QR", docs_url=None, redoc_url=None, openapi_url=None)
_writer = None


def writer():
    global _writer
    if _writer is None:
        ic = cfg["influxdb"]
        api = InfluxDBClient(url=ic["url"], token=ic["token"], org=ic["org"]).write_api(write_options=SYNCHRONOUS)
        _writer = lambda p: api.write(bucket=ic["bucket"], org=ic["org"], record=p)  # noqa: E731
    return _writer


def log_scan(site: str, creative: str) -> None:
    writer()(Point("qr_scans").tag("site_id", site).tag("creative", creative).field("count", 1))


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/q/{site}/{creative}", response_class=HTMLResponse)
def scan(site: str, creative: str):
    if not (SLUG.match(site) and SLUG.match(creative)) or site not in SITES or creative not in CREATIVES:
        raise HTTPException(404, "unknown QR")
    log_scan(site, creative)
    c = html.escape(creative.title())
    return f"""<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{c} offer</title></head><body style="font-family:sans-serif;text-align:center;padding:2em">
<h1>Thanks for scanning!</h1><p>Your {c} offer is on its way.</p>
<p style="color:#888;font-size:small">EdgeSight demo · this scan was counted anonymously (site + creative only).</p>
</body></html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=cfg["cloud"]["qr"]["port"], log_level="warning")  # nosec B104 (LAN QR)
