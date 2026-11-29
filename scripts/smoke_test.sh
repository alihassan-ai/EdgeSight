#!/usr/bin/env bash
# EdgeSight smoke test: stack up -> MQTT metrics flow -> InfluxDB rows -> Grafana dashboard -> verified records.
# Uses a replayed-video node (never the webcam). Exit code 0 = all checks passed.
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
PY=${PY:-.venv/bin/python}
SITE=${SMOKE_SITE:-site_b}
pass=0; fail=0
ok()  { echo "  PASS  $1"; pass=$((pass+1)); }
bad() { echo "  FAIL  $1"; fail=$((fail+1)); }
influx_q() { docker exec edgesight-influxdb influx query --org edgesight --token "$INFLUX_TOKEN" --raw "$1" 2>/dev/null; }
# sum of the _value column of an annotated-CSV Flux result
influx_val() { influx_q "$1" | $PY -c '
import sys, csv
rows=[r for r in csv.reader(sys.stdin) if r and not r[0].startswith("#")]
if not rows: print(0); sys.exit()
i=rows[0].index("_value"); print(int(sum(float(r[i]) for r in rows[1:] if len(r)>i and r[i])))'; }
MQTT_ARGS=(-h localhost -p 1883)
[ -n "${MQTT_PASS_ADMIN:-}" ] && MQTT_ARGS+=(-u admin -P "$MQTT_PASS_ADMIN")
[ "${MQTT_TLS:-0}" = 1 ] && MQTT_ARGS=(-h localhost -p 8883 --cafile /mosquitto/certs/ca.crt -u admin -P "$MQTT_PASS_ADMIN")

echo "[1] containers"
for c in mosquitto influxdb grafana fog ota qr pricing; do
  s=$(docker inspect -f '{{.State.Status}}' edgesight-$c 2>/dev/null)
  [ "$s" = running ] && ok "edgesight-$c running" || bad "edgesight-$c ($s)"
done

echo "[2] MQTT metrics message"
STARTED=""
if ! pgrep -f "tier1_node.run --site $SITE" >/dev/null; then
  $PY -m tier1_node.run --site $SITE --max-seconds 40 > logs/smoke_node.log 2>&1 & STARTED=$!
fi
msg=$(docker exec edgesight-mosquitto mosquitto_sub "${MQTT_ARGS[@]}" -t "edgesight/$SITE/metrics" -C 1 -W 45 2>/dev/null)
if echo "$msg" | grep -q '"signature"'; then ok "signed metrics on edgesight/$SITE/metrics (${#msg} bytes)"; else bad "no metrics message"; fi
sleep 6

echo "[3] InfluxDB rows"
n=$(influx_val 'from(bucket:"billboard_metrics") |> range(start:-10m) |> filter(fn:(r)=>r._measurement=="audience" and r._field=="ots" and r.site_id=="'$SITE'") |> group() |> count()')
[ "${n:-0}" -gt 0 ] && ok "audience rows for $SITE in last 10 min: $n" || bad "no audience rows"

echo "[4] Grafana dashboard API"
t=$(curl -s -u "admin:$GF_ADMIN_PASSWORD" http://localhost:3000/api/dashboards/uid/edgesight | $PY -c 'import sys,json; d=json.load(sys.stdin); print(d["dashboard"]["title"], len(d["dashboard"]["panels"]))' 2>/dev/null)
[ -n "$t" ] && ok "dashboard: $t panels" || bad "dashboard not found"
h=$(curl -s -o /dev/null -w '%{http_code}' http://localhost:3000/api/dashboards/uid/edgesight)
[ "$h" = 401 ] && ok "anonymous Grafana access refused (401)" || bad "anonymous access returned $h"

echo "[5] verifier"
v=$(influx_val 'from(bucket:"billboard_metrics") |> range(start:-10m) |> filter(fn:(r)=>r._measurement=="integrity" and r._field=="count" and r.outcome=="verified" and r.site_id=="'$SITE'") |> group() |> sum()')
[ "${v:-0}" -gt 0 ] && ok "verified records for $SITE: $v" || bad "no verified records"

[ -n "$STARTED" ] && wait $STARTED 2>/dev/null
echo "smoke: $pass passed, $fail failed"
[ $fail -eq 0 ]
