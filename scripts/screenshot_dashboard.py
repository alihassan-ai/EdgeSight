#!/usr/bin/env python3
"""Headless-Chrome screenshot of the EdgeSight Grafana dashboard (dev tool; needs `pip install selenium`).

Logs in through Grafana's /login API, injects the session cookie, renders the full dashboard in kiosk mode.
python -m scripts.screenshot_dashboard [--out report/figures/dashboard.png] [--from now-30m] [--height 3200]
"""
import argparse
import json
import os
import time
import urllib.request

from selenium import webdriver

from common.config import load_config

load_config()
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="report/figures/dashboard.png")
ap.add_argument("--from", dest="frm", default="now-30m")
ap.add_argument("--height", type=int, default=3300)
ap.add_argument("--width", type=int, default=1600)
a = ap.parse_args()

req = urllib.request.Request("http://localhost:3000/login", json.dumps(
    {"user": "admin", "password": os.environ["GF_ADMIN_PASSWORD"]}).encode(), {"Content-Type": "application/json"})
resp = urllib.request.urlopen(req)  # nosec B310 (localhost)
cookie = [c for c in resp.headers.get_all("Set-Cookie") if c.startswith("grafana_session=")][0]
session = cookie.split(";")[0].split("=", 1)[1]

opts = webdriver.ChromeOptions()
for o in ("--headless=new", f"--window-size={a.width},{a.height}", "--hide-scrollbars", "--force-device-scale-factor=1"):
    opts.add_argument(o)
d = webdriver.Chrome(options=opts)
try:
    d.get("http://localhost:3000/robots.txt")
    d.add_cookie({"name": "grafana_session", "value": session, "path": "/"})
    d.get(f"http://localhost:3000/d/edgesight/edgesight?orgId=1&kiosk&from={a.frm}&to=now&refresh=")
    time.sleep(12)
    d.save_screenshot(a.out)
    print(f"wrote {a.out}")
finally:
    d.quit()
