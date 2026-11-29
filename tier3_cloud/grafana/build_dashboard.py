#!/usr/bin/env python3
"""Generate the provisioned Grafana dashboard (tier3_cloud/grafana/provisioning/dashboards/edgesight.json).

Keeping the dashboard as code guarantees consistent units/colours and reviewable diffs.
python -m tier3_cloud.grafana.build_dashboard
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "provisioning" / "dashboards" / "edgesight.json"
DS = {"type": "influxdb", "uid": "influxdb"}
B = 'from(bucket: "billboard_metrics") |> range(start: v.timeRangeStart, stop: v.timeRangeStop)'
SITE = '|> filter(fn: (r) => r.site_id =~ /^${site:regex}$/)'
COL = {"ots": "#5794F2", "imp": "#73BF69", "att": "#FADE2A", "veh": "#FF9830", "bad": "#F2495C",
       "ok": "#73BF69", "neutral": "#B877D9"}

_id = 0


def nid():
    global _id
    _id += 1
    return _id


def m(meas, *fields):
    f = " or ".join(f'r._field == "{x}"' for x in fields)
    return f'{B} |> filter(fn: (r) => r._measurement == "{meas}" and ({f})) {SITE}'


def tgt(q, ref="A"):
    return {"datasource": DS, "query": q, "refId": ref}


def panel(kind, title, desc, x, y, w, h, targets, unit=None, color=None, decimals=None, overrides=None,
          options=None, thresholds=None, mappings=None, extra=None):
    defaults = {"color": {"mode": "fixed", "fixedColor": color} if color else {"mode": "palette-classic"}}
    if unit:
        defaults["unit"] = unit
    if decimals is not None:
        defaults["decimals"] = decimals
    if thresholds:
        defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
        defaults["color"] = {"mode": "thresholds"}
    if mappings:
        defaults["mappings"] = mappings
    if kind == "timeseries":
        defaults["custom"] = {"drawStyle": "line", "lineWidth": 2, "fillOpacity": 12, "showPoints": "never",
                              "spanNulls": True}
    if kind in ("timeseries", "state-timeline"):
        defaults["displayName"] = "${__field.labels.series}"
    if kind == "stat":
        defaults["noValue"] = "0"
    p = {"id": nid(), "type": kind, "title": title, "description": desc, "datasource": DS,
         "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets,
         "fieldConfig": {"defaults": defaults, "overrides": overrides or []}, "options": options or {}}
    if kind == "stat":
        p["options"] = {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": "value", "graphMode": "area", "textMode": "value", "justifyMode": "center",
                        **(options or {})}
    if extra:
        p.update(extra)
    return p


def row(title, y):
    return {"id": nid(), "type": "row", "title": title, "collapsed": False, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1},
            "panels": []}


def by(label):
    """Keep only time/value + one label named `series` (clean legend names)."""
    return (f'|> map(fn: (r) => ({{_time: r._time, _value: r._value, series: r.{label}}})) '
            f'|> group(columns: ["series"])')


def total(meas, field):
    return (f'{m(meas, field)} |> group() |> sum() |> map(fn: (r) => ({{r with _field: "{field}"}}))')


def build():
    P = []
    y = 0
    # ---------------------------------------------------------------- Live Audience
    P.append(row("Live Audience — people near the billboards", y)); y += 1
    P.append(panel("stat", "People passing by (OTS)", "Distinct people detected near the selected billboards "
                   "(differentially private count).", 0, y, 4, 4, [tgt(total("audience", "ots"))], "none", COL["ots"]))
    P.append(panel("stat", "Impressions (looked ≥ 1 s)", "People who looked at the screen for at least 1 second.",
                   4, y, 4, 4, [tgt(total("audience", "impressions"))], "none", COL["imp"]))
    P.append(panel("stat", "Attention rate", "Impressions ÷ people passing, over the selected time range.",
                   8, y, 4, 4, [tgt(f'''{m("audience", "ots", "impressions")} |> group(columns: ["_field"]) |> sum()
  |> pivot(rowKey: [], columnKey: ["_field"], valueColumn: "_value")
  |> map(fn: (r) => ({{_time: now(), _value: if r.ots > 0 then float(v: r.impressions) / float(v: r.ots) else 0.0}}))''')],
                   "percentunit", COL["att"], 0))
    P.append(panel("stat", "Average look time", "Mean time an impressed viewer spent looking at the screen.",
                   12, y, 4, 4, [tgt(f'{m("audience", "avg_dwell_s")} |> filter(fn: (r) => r._value > 0) |> group() |> mean()')],
                   "s", COL["neutral"], 1))
    P.append(panel("stat", "Active billboards", "Nodes that reported a heartbeat in the last 30 s and are awake.",
                   16, y, 4, 4, [tgt(f'from(bucket: "billboard_metrics") |> range(start: -30s) |> filter(fn: (r) => '
                                     f'r._measurement == "node_status" and r._field == "state_code") {SITE} |> last() '
                                     f'|> filter(fn: (r) => r._value == 1) |> group() |> count()')], "none", COL["ok"]))
    P.append(panel("stat", "Data verified", "Share of received metric records whose Ed25519 signature and hash chain "
                   "verified at the fog.", 20, y, 4, 4,
                   [tgt(f'''{B} |> filter(fn: (r) => r._measurement == "integrity" and r._field == "count" and r.kind == "metrics") {SITE}
  |> group(columns: ["outcome"]) |> sum() |> pivot(rowKey: [], columnKey: ["outcome"], valueColumn: "_value")
  |> map(fn: (r) => ({{_time: now(), _value: float(v: if exists r.verified then r.verified else 0) /
       float(v: (if exists r.verified then r.verified else 0) + (if exists r.rejected then r.rejected else 0) + (if exists r.accepted then r.accepted else 0))}}))''')],
                   "percentunit", None, 1, thresholds=[{"color": COL["bad"], "value": None},
                                                       {"color": COL["att"], "value": 0.9},
                                                       {"color": COL["ok"], "value": 0.98}]))
    y += 4
    P.append(panel("timeseries", "People passing per minute, by billboard", "OTS summed per minute.", 0, y, 12, 8,
                   [tgt(f'{m("audience", "ots")} |> aggregateWindow(every: 1m, fn: sum, createEmpty: false) '
                        f'{by("site_id")}')], "none"))
    P.append(panel("timeseries", "Impressions per minute, by billboard", "People who looked ≥ 1 s, per minute.",
                   12, y, 12, 8, [tgt(f'{m("audience", "impressions")} |> aggregateWindow(every: 1m, fn: sum, '
                                      f'createEmpty: false) {by("site_id")}')], "none"))
    y += 8
    # ---------------------------------------------------------------- Ads & Bandit
    P.append(row("Ads & Bandit — which creative works", y)); y += 1
    P.append(panel("barchart", "Impressions by creative", "Impressions attributed to the ad on screen when the "
                   "viewer crossed the 1 s look threshold.", 0, y, 8, 8,
                   [tgt(f'{m("creative", "impressions")} |> group(columns: ["creative"]) |> sum() |> group()')],
                   "none", COL["imp"], options={"xField": "creative", "orientation": "horizontal", "showValue": "always"}))
    P.append(panel("table", "QR funnel per creative (exposed → looked → scanned)",
                   "Exposed = people in front while the creative was shown; looked = impressions; scanned = QR scans "
                   "from phones.", 8, y, 8, 8,
                   [tgt(f'''exposed = {m("creative", "ots")} |> group(columns: ["creative"]) |> sum() |> map(fn: (r) => ({{creative: r.creative, exposed: r._value}}))
looked = {m("creative", "impressions")} |> group(columns: ["creative"]) |> sum() |> map(fn: (r) => ({{creative: r.creative, looked: r._value}}))
scans = {m("qr_scans", "count")} |> group(columns: ["creative"]) |> sum() |> map(fn: (r) => ({{creative: r.creative, scanned: r._value}}))
j1 = join(tables: {{a: exposed, b: looked}}, on: ["creative"], method: "inner")
join(tables: {{a: j1, b: scans}}, on: ["creative"], method: "inner") |> group()''', "A"),
                    tgt(f'{m("qr_scans", "count")} |> group(columns: ["creative"]) |> sum() |> group() '
                        f'|> rename(columns: {{_value: "scans (all)"}})', "B")],
                   options={"showHeader": True}))
    P.append(panel("timeseries", "Bandit belief: chance each creative gets looked at",
                   "Thompson-sampling posterior mean per creative for the current audience context.", 16, y, 8, 8,
                   [tgt(f'import "strings"\n{B} |> filter(fn: (r) => r._measurement == "bandit" and r._field =~ /^p_/) {SITE} '
                        f'|> map(fn: (r) => ({{r with _field: strings.trimPrefix(v: r._field, prefix: "p_")}})) '
                        f'|> group(columns: ["_field"]) |> aggregateWindow(every: 1m, fn: mean, createEmpty: false) '
                        f'{by("_field")}')],
                   "percentunit", None, 0))
    y += 8
    # ---------------------------------------------------------------- Vehicles
    P.append(row("Vehicles — driver exposure (traffic camera)", y)); y += 1
    P.append(panel("timeseries", "Vehicles per minute", "Distinct vehicle tracks per minute (DP count).", 0, y, 8, 7,
                   [tgt(f'{m("vehicles", "vehicle_count")} |> aggregateWindow(every: 1m, fn: sum, createEmpty: false) {by("site_id")}')],
                   "none", COL["veh"]))
    P.append(panel("timeseries", "Average vehicle speed", "Homography-based ground speed of tracked vehicles.",
                   8, y, 8, 7, [tgt(f'{m("vehicles", "avg_speed_kmh")} |> filter(fn: (r) => r._value > 0) '
                                    f'|> aggregateWindow(every: 1m, fn: mean, createEmpty: false) {by("site_id")}')], "velocitykmh",
                   COL["veh"], 0))
    P.append(panel("stat", "Driver exposure time", "Total seconds drivers could read the billboard "
                   "(visibility distance ÷ speed, summed over vehicles).", 16, y, 8, 7,
                   [tgt(total("vehicles", "driver_exposure_s"))], "s", COL["veh"], 0))
    y += 7
    # ---------------------------------------------------------------- Integrity & Privacy
    P.append(row("Integrity & Privacy — tamper-evident, differentially private", y)); y += 1
    P.append(panel("stat", "Records verified", "Signed records whose signature + hash chain checked out.", 0, y, 4, 5,
                   [tgt(f'{B} |> filter(fn: (r) => r._measurement == "integrity" and r._field == "count" and '
                        f'r.outcome == "verified") {SITE} |> group() |> sum()')], "none", COL["ok"]))
    P.append(panel("stat", "Messages rejected", "Rejected at the fog: bad signature, tampering, replay, schema or "
                   "size violations.", 4, y, 4, 5,
                   [tgt(f'{B} |> filter(fn: (r) => r._measurement == "integrity" and r._field == "count" and '
                        f'r.outcome != "verified") |> group() |> sum()')], "none", None,
                   thresholds=[{"color": COL["ok"], "value": None}, {"color": COL["bad"], "value": 1}]))
    P.append(panel("stat", "Privacy budget ε (active)", "Laplace mechanism ε applied to every published count. "
                   "Smaller = more private, noisier. 'inf' = no noise.", 8, y, 4, 5,
                   [tgt(f'{B} |> filter(fn: (r) => r._measurement == "privacy" and r._field == "epsilon_label") '
                        f'|> group() |> last() |> keep(columns: ["_value"])')], None, COL["neutral"],
                   options={"textMode": "value", "colorMode": "background", "graphMode": "none",
                            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "/.*/", "values": False}}))
    P.append(panel("stat", "Node → dashboard latency (p95)", "95th percentile time from node timestamp to fog "
                   "write.", 12, y, 4, 5,
                   [tgt(f'{B} |> filter(fn: (r) => r._measurement == "integrity" and r._field == "e2e_latency_ms") '
                        f'{SITE} |> group() |> quantile(q: 0.95)')], "ms", COL["neutral"], 0))
    P.append(panel("table", "Rejections by reason", "Why the fog rejected messages (security events).", 16, y, 8, 5,
                   [tgt(f'{B} |> filter(fn: (r) => r._measurement == "integrity" and r._field == "count" and '
                        f'r.outcome != "verified") |> group(columns: ["site_id", "reason"]) |> sum() |> group()'
                        f' |> keep(columns: ["site_id", "reason", "_value"]) |> rename(columns: {{_value: "count"}})')]))
    y += 5
    # ---------------------------------------------------------------- Edge Health & OTA
    P.append(row("Edge Health & OTA — node state, energy, alerts, model versions", y)); y += 1
    P.append(panel("table", "Billboard nodes (latest heartbeat)", "Live state of each node: awake/asleep, speed, "
                   "load, model version, unsent backlog, estimated energy saved.", 0, y, 14, 6,
                   [tgt(f'{B} |> filter(fn: (r) => r._measurement == "node_status") {SITE} |> last() '
                        f'|> pivot(rowKey: ["site_id"], columnKey: ["_field"], valueColumn: "_value") |> group() '
                        f'|> keep(columns: ["site_id", "state", "fps", "cpu_pct", "rss_mb", "model_version", '
                        f'"backlog", "energy_saved_pct"])')],
                   overrides=[{"matcher": {"id": "byName", "options": "energy_saved_pct"},
                               "properties": [{"id": "unit", "value": "percent"}, {"id": "displayName", "value": "energy saved"}]},
                              {"matcher": {"id": "byName", "options": "cpu_pct"},
                               "properties": [{"id": "unit", "value": "percent"}, {"id": "displayName", "value": "CPU"}]},
                              {"matcher": {"id": "byName", "options": "rss_mb"},
                               "properties": [{"id": "unit", "value": "decmbytes"}, {"id": "displayName", "value": "RAM"}]},
                              {"matcher": {"id": "byName", "options": "model_version"},
                               "properties": [{"id": "displayName", "value": "model version"}]}]))
    P.append(panel("state-timeline", "Node state (awake / asleep)", "Duty cycling driven by the Tier-0 PIR sensor.",
                   14, y, 10, 6,
                   [tgt(f'{m("node_status", "state_code")} |> aggregateWindow(every: 10s, fn: last, createEmpty: false) '
                        f'{by("site_id")}')],
                   mappings=[{"type": "value", "options": {"1": {"text": "awake", "color": COL["ok"]},
                                                          "0": {"text": "asleep", "color": "#8AB8FF"},
                                                          "-1": {"text": "offline", "color": COL["bad"]}}}]))
    y += 6
    P.append(panel("table", "Health alerts", "Camera blocked, frozen video, detection drop, display stalled.",
                   0, y, 12, 7,
                   [tgt(f'{B} |> filter(fn: (r) => r._measurement == "alerts" and r._field == "detail") {SITE} '
                        f'|> group() |> sort(columns: ["_time"], desc: true) |> limit(n: 30) '
                        f'|> keep(columns: ["_time", "site_id", "type", "_value"]) |> rename(columns: {{_value: "detail"}})')],
                   overrides=[{"matcher": {"id": "byName", "options": "type"},
                               "properties": [{"id": "custom.cellOptions", "value": {"type": "color-text"}},
                                              {"id": "color", "value": {"mode": "fixed", "fixedColor": COL["bad"]}}]}]))
    P.append(panel("table", "OTA model updates", "Signed over-the-air detector updates: applied or rejected (and why).",
                   12, y, 12, 7,
                   [tgt(f'{B} |> filter(fn: (r) => r._measurement == "ota_events" and (r._field == "version" or '
                        f'r._field == "reason" or r._field == "active_version")) {SITE} '
                        f'|> pivot(rowKey: ["_time", "site_id", "outcome"], columnKey: ["_field"], valueColumn: "_value") '
                        f'|> group() |> sort(columns: ["_time"], desc: true) |> limit(n: 30) '
                        f'|> keep(columns: ["_time", "site_id", "outcome", "version", "reason", "active_version"])')],
                   overrides=[{"matcher": {"id": "byName", "options": "outcome"},
                               "properties": [{"id": "custom.cellOptions", "value": {"type": "color-background"}},
                                              {"id": "mappings", "value": [{"type": "value", "options": {
                                                  "applied": {"color": COL["ok"]}, "rejected": {"color": COL["bad"]},
                                                  "skipped": {"color": "#8AB8FF"}}}]}]}]))
    y += 7
    P.append(panel("timeseries", "Detector FPS per node", "Frames processed per second (CPU-only inference).",
                   0, y, 8, 6, [tgt(f'{m("node_status", "fps")} {by("site_id")}')],
                   "none", None, 1))
    P.append(panel("state-timeline", "Model version per site", "Which detector build each node is running "
                   "(changes after an OTA update).", 8, y, 8, 6,
                   [tgt(f'{m("node_status", "model_version")} |> aggregateWindow(every: 10s, fn: last, createEmpty: false) '
                        f'{by("site_id")}')]))
    P.append(panel("timeseries", "Tier-0 sensor: motion & light", "PIR motion (0/1) and LDR light level from the "
                   "ESP32 (or its simulator).", 16, y, 8, 6,
                   [tgt(f'{m("sensor", "motion", "light")} |> aggregateWindow(every: 10s, fn: max, createEmpty: false) '
                        f'|> map(fn: (r) => ({{_time: r._time, _value: r._value, series: r.site_id + " " + r._field}})) '
                        f'|> group(columns: ["series"])')],
                   overrides=[{"matcher": {"id": "byRegexp", "options": ".*light"},
                               "properties": [{"id": "custom.axisPlacement", "value": "right"}]}]))
    y += 6
    # ---------------------------------------------------------------- Federated & Forecast
    P.append(row("Federated Forecast & Pricing — best slots to sell", y)); y += 1
    P.append(panel("table", "Suggested slot prices (next 24 h)", "Federated forecaster predicts people passing per "
                   "hour; multiplier = forecast ÷ average (1.0 = normal price). source=synthetic means the forecast "
                   "was seeded with synthetic history.", 0, y, 14, 9,
                   [tgt(f'from(bucket: "billboard_metrics") |> range(start: -2h) |> filter(fn: (r) => '
                        f'r._measurement == "pricing") {SITE} |> last() '
                        f'|> pivot(rowKey: ["site_id", "slot", "source"], columnKey: ["_field"], valueColumn: "_value") '
                        f'|> group() |> sort(columns: ["rank"]) '
                        f'|> keep(columns: ["site_id", "slot", "forecast_ots", "multiplier", "rank", "source"])')],
                   overrides=[{"matcher": {"id": "byName", "options": "multiplier"},
                               "properties": [{"id": "custom.cellOptions", "value": {"type": "color-background"}},
                                              {"id": "color", "value": {"mode": "continuous-GrYlRd"}},
                                              {"id": "min", "value": 0.5}, {"id": "max", "value": 2},
                                              {"id": "unit", "value": "x"}]}]))
    P.append(panel("barchart", "Forecast people per slot (best first)", "Top forecast slots across selected sites.",
                   14, y, 10, 9,
                   [tgt(f'from(bucket: "billboard_metrics") |> range(start: -2h) |> filter(fn: (r) => '
                        f'r._measurement == "pricing" and r._field == "forecast_ots") {SITE} |> last() '
                        f'|> group() |> map(fn: (r) => ({{label: r.site_id + " " + r.slot, forecast: r._value}})) '
                        f'|> sort(columns: ["forecast"], desc: true) |> limit(n: 12)')], "none", COL["ots"],
                   options={"xField": "label", "orientation": "horizontal", "showValue": "auto"}))
    y += 9
    for p in P:
        if p["title"].startswith("Billboard nodes"):
            p["transformations"] = [{"id": "organize", "options": {
                "indexByName": {"site_id": 0, "state": 1, "fps": 2, "cpu_pct": 3, "rss_mb": 4, "model_version": 5,
                                "backlog": 6, "energy_saved_pct": 7},
                "renameByName": {"site_id": "billboard", "backlog": "unsent records"}}}]
    return {
        "uid": "edgesight", "title": "EdgeSight — Edge AI Billboard Analytics", "tags": ["edgesight"],
        "timezone": "browser", "schemaVersion": 38, "version": 1, "refresh": "5s", "editable": True,
        "time": {"from": "now-30m", "to": "now"}, "graphTooltip": 1,
        "templating": {"list": [{
            "name": "site", "label": "Billboard", "type": "query", "datasource": DS, "multi": True, "includeAll": True,
            "current": {"selected": True, "text": ["All"], "value": ["$__all"]}, "allValue": ".*",
            "query": 'import "influxdata/influxdb/schema"\nschema.tagValues(bucket: "billboard_metrics", tag: "site_id", '
                     'start: -30d)', "refresh": 2, "sort": 1}]},
        "panels": P,
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1))
    print(f"wrote {OUT} ({len(build()['panels'])} panels)")
