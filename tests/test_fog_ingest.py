"""Fog ingest pipeline: validation, verification, replay, DP, routing (InfluxDB write mocked)."""
import json
import math
import time

import pytest

from common.config import load_config
from tier1_node.signer import MetricsSigner
from tier2_fog.subscriber import FogIngest


def metrics(ts=None, **kw):
    m = {"v": 1, "ts": ts or time.time(), "window_s": 5.0, "ots": 3, "impressions": 1, "attention_rate": 0.333,
         "avg_dwell_s": 1.4, "vehicle_count": 0, "avg_speed_kmh": 0.0, "driver_exposure_s": 0.0,
         "creative_breakdown": {"coffee": 1}, "creative_ots": {"coffee": 3}, "model_version": "int8_320@builtin",
         "state": "active"}
    m.update(kw)
    return m


@pytest.fixture
def fog(tmp_path):
    cfg = json.loads(json.dumps(load_config()))  # deep copy
    signer = MetricsSigner(tmp_path / "k.key", tmp_path / "c.db", "site_b")
    (tmp_path / "reg.json").write_text(json.dumps({"site_b": signer.pubkey}))
    cfg["fog"]["key_registry"] = str(tmp_path / "reg.json")
    cfg["fog"]["state_path"] = str(tmp_path / "state.json")
    cfg["privacy"]["dp_epsilon"] = "inf"
    written = []
    f = FogIngest(cfg, write=lambda pts: written.extend(pts))
    return f, signer, written


def send(f, kind, msg, site="site_b"):
    return f.handle(f"edgesight/{site}/{kind}", json.dumps(msg).encode() if not isinstance(msg, bytes) else msg)


def test_valid_record_written(fog):
    f, s, w = fog
    assert send(f, "metrics", s.sign_record(metrics())) == "verified"
    aud = [p for p in w if p._name == "audience"][0]
    assert aud._fields["ots"] == 3 and aud._fields["verified"] == 1
    assert {p._name for p in w} >= {"audience", "vehicles", "privacy", "creative", "integrity"}


def test_tampered_replayed_spoofed_rejected(fog):
    f, s, w = fog
    r1 = s.sign_record(metrics())
    r2 = s.sign_record(metrics())
    assert send(f, "metrics", dict(r1, ots=50)) == "rejected:hash_mismatch"
    assert send(f, "metrics", r1) == "verified"
    assert send(f, "metrics", r1) == "rejected:replay"
    assert send(f, "metrics", r2, site="site_c") == "rejected:topic_mismatch"
    assert send(f, "metrics", r2) == "verified"


def test_deleted_record_flagged(fog):
    f, s, w = fog
    a, _, c = (s.sign_record(metrics()) for _ in range(3))
    send(f, "metrics", a)
    assert send(f, "metrics", c) == "chain_break"


def test_schema_size_json_and_time_window(fog):
    f, s, w = fog
    assert send(f, "metrics", {"v": 1}).startswith("rejected:schema")
    assert send(f, "metrics", b"{not json") == "rejected:bad_json"
    assert send(f, "metrics", b"x" * 10000) == "rejected:oversized"
    assert send(f, "metrics", s.sign_record(metrics(ts=time.time() + 3600))) == "rejected:future_timestamp"
    assert send(f, "metrics", s.sign_record(metrics(ts=time.time() - 3 * 86400))) == "rejected:stale_timestamp"
    assert send(f, "metrics", dict(s.sign_record(metrics()), extra="x")).startswith("rejected:schema")
    assert send(f, "status", {"site_id": "site_b", "ts": 1, "state": "dancing"}).startswith("rejected:schema")


def test_unknown_site_rejected(fog):
    f, _, _ = fog
    evil = MetricsSigner(f.state_path.parent / "e.key", f.state_path.parent / "e.db", "site_z")
    assert send(f, "metrics", evil.sign_record(metrics()), site="site_z") == "rejected:unknown_site"


def test_side_channels(fog):
    f, _, w = fog
    assert send(f, "status", {"site_id": "site_b", "ts": 1.0, "state": "sleep", "fps": 3.0,
                              "model_version": "x", "backlog": 2}) == "status"
    assert send(f, "alerts", {"site_id": "site_b", "ts": 1.0, "type": "camera_blocked", "detail": "d"}) == "alert"
    assert send(f, "tier0", {"site_id": "site_b", "ts": 1.0, "motion": True, "light": 3.0}) == "sensor"
    assert send(f, "ota", {"site_id": "site_b", "ts": 1.0, "result": "rejected", "version": "v",
                           "reason": "unsigned"}) == "ota"
    assert send(f, "bandit", {"site_id": "site_b", "ts": 1.0, "creative": "coffee",
                              "posterior": {"coffee": 0.5}}) == "bandit"
    assert f.handle("other/topic", b"{}") == "ignored"


def test_dp_control_topic(fog):
    f, s, w = fog
    assert f.handle("edgesight/fog/control", b'{"dp_epsilon": 0.5}') == "control"
    assert f.dp.epsilon == 0.5
    assert f.handle("edgesight/fog/control", b'{"dp_epsilon": -1}') == "rejected:bad_control"
    assert f.handle("edgesight/fog/control", b'{"dp_epsilon": "inf"}') == "control" and math.isinf(f.dp.epsilon)


def test_tsdb_outage_buffers_and_recovers(tmp_path):
    cfg = json.loads(json.dumps(load_config()))
    signer = MetricsSigner(tmp_path / "k.key", tmp_path / "c.db", "site_b")
    (tmp_path / "reg.json").write_text(json.dumps({"site_b": signer.pubkey}))
    cfg["fog"]["key_registry"], cfg["fog"]["state_path"] = str(tmp_path / "reg.json"), str(tmp_path / "s.json")
    store, down = [], {"v": True}

    def w(pts):
        if down["v"]:
            raise ConnectionError("influx down")
        store.extend(pts)

    f = FogIngest(cfg, write=w)
    for _ in range(3):
        assert send(f, "metrics", signer.sign_record(metrics())) == "verified"
    assert store == [] and len(f.pending) > 0
    down["v"] = False
    assert f.flush_pending() and len(f.pending) == 0
    assert len([p for p in store if p._name == "audience"]) == 3
