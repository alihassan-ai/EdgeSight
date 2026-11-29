"""B2 integration tests against the running docker-compose stack (`make up`). Marked `docker`.

Flows: signed record -> MQTT -> fog verify/DP -> InfluxDB -> Grafana API; tamper/replay rejection;
OTA over the real registry + broker; runtime DP epsilon change; one real Flower round with the fog-hosted server.
"""
import base64
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from common.config import ROOT, load_config

pytestmark = pytest.mark.docker
SITE = "site_it"


def stack_up():
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", "edgesight-fog"], capture_output=True, text=True)
    return r.stdout.strip() == "true"


if not stack_up():
    pytest.skip("docker stack not running (make up)", allow_module_level=True)

subprocess.run([sys.executable, "-m", "scripts.provision", "--sites", SITE], cwd=ROOT, check=True, capture_output=True)
load_config.cache_clear()
CFG = load_config()

from influxdb_client import InfluxDBClient  # noqa: E402

from common.mqtt import connect, make_client, topic  # noqa: E402
from tier1_node.signer import MetricsSigner  # noqa: E402

IC = CFG["influxdb"]
Q = InfluxDBClient(url=IC["url"], token=IC["token"], org=IC["org"]).query_api()


def flux(q):
    return [r for t in Q.query(q) for r in t.records]


def wait_for(fn, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(1)
    return fn()


def _client(identity):
    c = make_client(f"it-{identity}-{time.time_ns()}", identity=identity)
    connect(c)
    c.loop_start()
    assert wait_for(c.is_connected, 10)
    return c


@pytest.fixture(scope="module")
def mqtt():
    """Publishes as the device itself (ACL: a device may only write edgesight/<own site>/#)."""
    c = _client(SITE)
    yield c
    c.loop_stop()


@pytest.fixture(scope="module")
def admin():
    c = _client("admin")
    yield c
    c.loop_stop()


@pytest.fixture(scope="module")
def signer():
    d = ROOT / "data" / "it"  # persistent: the fog remembers the last seq per site (replay protection)
    return MetricsSigner(ROOT / "keys" / "nodes" / f"{SITE}.key", d / "chain.db", SITE)


def rec(**kw):
    return {"v": 1, "ts": time.time(), "window_s": 5.0, "ots": 4, "impressions": 2, "attention_rate": 0.5,
            "avg_dwell_s": 2.0, "vehicle_count": 1, "creative_breakdown": {"food": 2}, "creative_ots": {"food": 4},
            "state": "active", "model_version": "it", **kw}


def send(mqtt, msg, site=SITE, kind="metrics"):
    mqtt.publish(topic(site, kind), json.dumps(msg), qos=1).wait_for_publish(5)


def seqs(result):
    """Stored seqs. 'verified' also accepts 'accepted' (authentic record flagged chain_break), which happens
    once when this test chain and the fog's remembered chain position differ from an earlier run."""
    ok = '(r.outcome=="verified" or r.outcome=="accepted")' if result == "verified" else f'r.outcome=="{result}"'
    return {int(r.get_value()) for r in flux(
        f'from(bucket:"{IC["bucket"]}") |> range(start:-10m) |> filter(fn:(r)=> r._measurement=="integrity" '
        f'and r.site_id=="{SITE}" and r._field=="seq" and {ok})')}


def test_node_to_fog_to_influx_to_grafana(mqtt, signer):
    r = signer.sign_record(rec())
    send(mqtt, r)
    assert wait_for(lambda: r["seq"] in seqs("verified"))
    aud = flux(f'from(bucket:"{IC["bucket"]}") |> range(start:-10m) |> filter(fn:(r)=> r._measurement=="audience" '
               f'and r.site_id=="{SITE}" and r._field=="verified")')
    assert aud
    auth = base64.b64encode(f"admin:{os.environ['GF_ADMIN_PASSWORD']}".encode()).decode()
    body = json.dumps({"queries": [{"refId": "A", "datasource": {"uid": "influxdb"}, "query":
                       f'from(bucket:"billboard_metrics") |> range(start:-10m) |> filter(fn:(r)=> '
                       f'r._measurement=="audience" and r.site_id=="{SITE}" and r._field=="ots")'}],
                       "from": "now-10m", "to": "now"}).encode()
    res = json.load(urllib.request.urlopen(urllib.request.Request(
        "http://localhost:3000/api/ds/query", body, {"Content-Type": "application/json",
                                                    "Authorization": f"Basic {auth}"})))
    assert res["results"]["A"]["frames"], "Grafana datasource returned the record"


def test_verifier_rejects_tamper_and_replay(mqtt, signer):
    good = signer.sign_record(rec())
    send(mqtt, dict(good, ots=999))       # tampered in transit
    send(mqtt, good)
    time.sleep(1)
    send(mqtt, good)                      # replay
    assert wait_for(lambda: good["seq"] in seqs("verified"))
    rej = lambda reason: flux(f'from(bucket:"{IC["bucket"]}") |> range(start:-2m) |> filter(fn:(r)=> '  # noqa: E731
                              f'r._measurement=="integrity" and r.site_id=="{SITE}" and r.reason=="{reason}")')
    assert wait_for(lambda: rej("hash_mismatch")) and wait_for(lambda: rej("replay"))


def test_dp_epsilon_runtime_change(mqtt, admin, signer):
    for eps, label in (("0.5", "0.5"), ("1.0", "1")):
        admin.publish(topic("fog", "control"), json.dumps({"dp_epsilon": eps}), qos=1).wait_for_publish(5)
        send(mqtt, signer.sign_record(rec()))
        got = wait_for(lambda: [r for r in flux(
            f'from(bucket:"{IC["bucket"]}") |> range(start:-10m) |> filter(fn:(r)=> r._measurement=="audience" '
            f'and r.site_id=="{SITE}" and r._field=="ots") |> last()') if r.values["epsilon"] == label])
        assert got, f"audience written with epsilon tag {label}"


def test_ota_over_real_registry_and_broker(mqtt, tmp_path):
    from common.config import resolve
    from tier1_node.detector import Detector
    from tier1_node.ota_client import OTAClient
    from tier2_fog.ota_publish import announce, build
    v = CFG["detector"]["variants"]["int8_320"]
    det = Detector(resolve(v["path"]), 320, 0.4, version="it@builtin")
    pub = (ROOT / "keys" / "nodes" / "ota_signing.pub").read_text().strip()
    events = []
    ota = OTAClient(SITE, det, pub, tmp_path, lambda e: (events.append(e), send(mqtt, e, kind="ota")))
    sub = make_client(f"it-ota-{int(time.time())}", identity=SITE)
    sub.on_message = lambda c, u, m: ota.on_announce(json.loads(m.payload))
    sub.on_connect = lambda c, *a: c.subscribe(topic("ota", "announce"), qos=1)
    connect(sub)
    sub.loop_start()
    time.sleep(2)
    good = build("int8_320", f"it{int(time.time())}", "good")
    announce(good)
    assert wait_for(lambda: det.version == good["version"], 30)
    bad = build("int8_320", f"itbad{int(time.time())}", "tamper")
    announce(bad)
    assert wait_for(lambda: any(e["reason"] == "sha256_mismatch" for e in events), 30)
    assert det.version == good["version"]
    sub.loop_stop()
    rows = wait_for(lambda: flux(f'from(bucket:"{IC["bucket"]}") |> range(start:-5m) |> filter(fn:(r)=> '
                                 f'r._measurement=="ota_events" and r.site_id=="{SITE}" and r._field=="reason")'))
    assert {r.get_value() for r in rows} >= {"ok", "sha256_mismatch"}


@pytest.mark.slow
def test_one_flower_round_with_fog_server():
    import flwr as fl

    from tier1_node.fl_client import ForecastClient, site_data
    gpath = ROOT / "models" / "forecaster" / "it_global.json"
    before = gpath.stat().st_mtime if gpath.exists() else 0
    subprocess.run(["docker", "rm", "-f", "edgesight-flower-it"], capture_output=True)
    srv = subprocess.Popen(["docker", "compose", "--profile", "fl", "run", "--rm", "--name", "edgesight-flower-it",
                            "-p", "127.0.0.1:9091:8080", "fl_server", "python", "-m", "tier2_fog.fl_server",
                            "--rounds", "2", "--clients", "2", "--out", "models/forecaster/it_global.json"], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    time.sleep(8)
    ths = []
    for i, s in enumerate(["site_a", "site_b"]):
        tr, te = site_data(s)
        c = ForecastClient(tr, te, CFG["fl"], seed=i)
        t = threading.Thread(target=fl.client.start_client, kwargs={"server_address": "127.0.0.1:9091",
                                                                     "client": c.to_client(), "max_retries": 20,
                                                                     "max_wait_time": 60}, daemon=True)
        t.start()
        ths.append(t)
    out, _ = srv.communicate(timeout=180)
    assert srv.returncode == 0, out[-2000:]
    assert gpath.stat().st_mtime > before, "fog-hosted Flower server wrote the new global model"
