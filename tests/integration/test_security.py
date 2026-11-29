"""C2/C3/C4 live security checks against the running hardened stack. Marked `docker`."""
import json
import os
import socket
import ssl
import subprocess
import time
import urllib.error
import urllib.request

import paho.mqtt.client as mqtt
import pytest

from common.config import ROOT, load_config

pytestmark = pytest.mark.docker
if subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", "edgesight-mosquitto"],
                  capture_output=True, text=True).stdout.strip() != "true":
    pytest.skip("stack not running", allow_module_level=True)
CFG = load_config()
CA = str(ROOT / "certs" / "ca.crt")


def try_connect(user=None, pw=None, tls=True, port=8883, ca=CA):
    """Returns the CONNACK reason code (0 = accepted) or an exception name."""
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"sec-{time.time_ns()}")
    if user:
        c.username_pw_set(user, pw)
    if tls:
        c.tls_set(ca_certs=ca, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    res = {}
    c.on_connect = lambda cl, u, f, rc, p=None: res.setdefault("rc", rc.value if hasattr(rc, "value") else rc)
    try:
        c.connect("localhost", port, 5)
    except Exception as e:  # TLS / socket errors
        return type(e).__name__
    c.loop_start()
    for _ in range(50):
        if "rc" in res:
            break
        time.sleep(0.1)
    c.loop_stop()
    c.disconnect()
    return res.get("rc", "timeout")


def test_anonymous_refused():
    assert try_connect() != 0


def test_wrong_password_refused():
    assert try_connect("site_b", "not-the-password") != 0


def test_valid_device_accepted():
    assert try_connect("site_b", os.environ["MQTT_PASS_SITE_B"]) == 0


def test_plaintext_port_closed():
    s = socket.socket()
    s.settimeout(2)
    assert s.connect_ex(("127.0.0.1", 1883)) != 0
    s.close()


def test_untrusted_ca_rejected(tmp_path):
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(tmp_path / "k"),
                    "-out", str(tmp_path / "evil.crt"), "-days", "1", "-subj", "/CN=evil"], capture_output=True,
                   check=True)
    assert try_connect("site_b", os.environ["MQTT_PASS_SITE_B"], ca=str(tmp_path / "evil.crt")) == "SSLCertVerificationError"


def _session(user):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"{user}-{time.time_ns()}")
    c.username_pw_set(user, os.environ[f"MQTT_PASS_{user.upper()}"])
    c.tls_set(ca_certs=CA, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    c.connect("localhost", 8883, 10)
    c.loop_start()
    time.sleep(0.5)
    return c


@pytest.mark.parametrize("user,topic,allowed", [
    ("site_b", "edgesight/site_b/status", True),
    ("site_b", "edgesight/site_c/metrics", False),          # spoof another site
    ("site_b", "edgesight/fog/control", False),             # change DP epsilon
    ("site_b", "edgesight/ota/announce", False),            # push a model update
    ("site_b_tier0", "edgesight/site_b/tier0", True),
    ("site_b_tier0", "edgesight/site_b/metrics", False),    # sensor cannot forge metrics
    ("admin", "edgesight/fog/control", True),
])
def test_acl_publish(user, topic, allowed):
    nonce = f"probe-{time.time_ns()}"
    got = []
    spy = _session("admin")
    spy.on_message = lambda c, u, m: got.append(m.payload.decode(errors="ignore"))
    spy.subscribe(topic, qos=1)
    time.sleep(0.5)
    c = _session(user)
    c.publish(topic, json.dumps({"probe": nonce}), qos=1).wait_for_publish(5)
    time.sleep(1.5)
    c.loop_stop()
    spy.loop_stop()
    assert any(nonce in p for p in got) == allowed  # real node traffic on the same topic is ignored


def test_grafana_and_influx_require_auth():
    for url in ("http://localhost:3000/api/dashboards/uid/edgesight", "http://localhost:3000/api/users"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url)  # nosec B310
        assert e.value.code == 401
    req = urllib.request.Request("http://localhost:3000/api/user/signup", json.dumps(
        {"email": "x@y.z", "password": "longpassword123"}).encode(), {"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)  # nosec B310
    assert e.value.code in (401, 403, 404)
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen("http://localhost:8086/api/v2/buckets")  # nosec B310
    assert e.value.code == 401


def test_ports_bound_to_localhost_except_qr():
    out = subprocess.run(["docker", "ps", "--format", "{{.Names}} {{.Ports}}"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if not line.startswith("edgesight-"):
            continue
        for mapping in line.split(" ", 1)[1].split(", ") if " " in line else []:
            if "->" in mapping and not mapping.startswith("127.0.0.1:") and not mapping.startswith("[::1]"):
                assert line.startswith("edgesight-qr"), f"LAN-exposed port: {line}"


def test_containers_non_root():
    for name in ("edgesight-fog", "edgesight-ota", "edgesight-qr", "edgesight-pricing", "edgesight-mosquitto",
                 "edgesight-grafana", "edgesight-influxdb"):
        st = subprocess.run(["docker", "exec", name, "cat", "/proc/1/status"], capture_output=True, text=True).stdout
        uid = [ln.split()[1] for ln in st.splitlines() if ln.startswith("Uid:")]
        assert uid and uid[0] != "0", f"{name} PID 1 runs as uid {uid}"


def test_live_uplink_carries_only_small_aggregates():
    """C7 (network side): everything nodes publish for 20 s is small, schema-valid JSON — no pixels."""
    from common.schemas import validate
    got = []
    spy = _session("admin")
    spy.on_message = lambda c, u, m: got.append((m.topic, m.payload))
    spy.subscribe("edgesight/+/+", qos=0)
    time.sleep(20)
    spy.loop_stop()
    node_msgs = [(t, p) for t, p in got if t.split("/")[-1] in ("metrics", "status", "alerts", "bandit", "ota")]
    assert node_msgs, "no live node traffic (start nodes with make demo)"
    for t, p in node_msgs:
        assert len(p) < 2048, (t, len(p))
        assert validate(t.split("/")[-1], json.loads(p)) is None, t
        assert not p.startswith((b"\xff\xd8", b"\x89PNG"))
