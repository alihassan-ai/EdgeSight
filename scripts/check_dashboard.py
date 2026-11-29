#!/usr/bin/env python3
"""Run every Grafana panel query through Grafana's /api/ds/query and report errors / empty results."""
import base64
import json
import os
import sys
import urllib.request

from common.config import load_config

load_config()
DASH = json.load(open("tier3_cloud/grafana/provisioning/dashboards/edgesight.json"))
auth = base64.b64encode(f"admin:{os.environ['GF_ADMIN_PASSWORD']}".encode()).decode()
bad = 0
for p in DASH["panels"]:
    for t in p.get("targets", []):
        q = t["query"].replace("${site:regex}", ".*")
        body = json.dumps({"queries": [{"refId": "A", "datasource": {"uid": "influxdb"}, "query": q,
                                        "intervalMs": 10000, "maxDataPoints": 500}],
                           "from": os.environ.get("CHECK_FROM", "now-30m"), "to": "now"}).encode()
        req = urllib.request.Request("http://localhost:3000/api/ds/query", body,
                                     {"Content-Type": "application/json", "Authorization": f"Basic {auth}"})
        try:
            r = json.load(urllib.request.urlopen(req, timeout=20))  # nosec B310 (localhost)
            res = r["results"]["A"]
            err = res.get("error")
            rows = sum(len(f["data"]["values"][0]) if f["data"]["values"] else 0 for f in res.get("frames", []))
        except urllib.error.HTTPError as e:
            err, rows = e.read().decode()[:200], 0
        status = "ERROR" if err else ("empty" if rows == 0 else "ok")
        bad += status == "ERROR"
        print(f"{status:5} rows={rows:<5} {p['title'][:60]} [{t['refId']}] {err or ''}")
sys.exit(1 if bad else 0)
