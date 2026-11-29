"""End-to-end node pipeline on a replay clip with a fake broker (no network, no webcam)."""
import json
import time

import pytest

from common.config import load_config
from tier1_node.run import EdgeSightNode
from tier1_node.signer import MetricsSigner
from tier2_fog.verifier import MetricsVerifier


@pytest.fixture
def cfg(tmp_path):
    c = json.loads(json.dumps(load_config()))
    c["node"]["data_dir"] = str(tmp_path / "data")
    c["node"]["key_dir"] = str(tmp_path / "keys")
    c["node"]["publish_interval_s"] = 1
    c["node"]["status_interval_s"] = 1
    c["node"]["creative_duration_s"] = 1
    c["health"]["frozen_frames"] = 5
    c["sites"]["site_t"] = {"source": "x", "display": False, "kind": "pedestrian"}
    return c


def test_node_pipeline_signs_and_publishes(cfg, fake_mqtt, replay_video):
    node = EdgeSightNode("site_t", str(replay_video), headless=True, cfg=cfg, max_seconds=4, realtime=False)
    node.stats_out = str(node.signer.db_path.parent / "stats.json")
    node.run()
    client = fake_mqtt.instances[0]
    topics = [t for t, _ in client.sent]
    metrics = [m for t, m in client.sent if t.endswith("/metrics")]
    assert node.frames > 10 and len(metrics) >= 2
    assert any(t.endswith("/status") for t in topics) and any(t.endswith("/bandit") for t in topics)
    v = MetricsVerifier({"site_t": node.signer.pubkey})
    assert all(v.verify(m)[0] for m in metrics)
    assert sum(m["ots"] for m in metrics) >= 1                 # people in the clip
    assert node.signer.backlog() == 0
    assert set(client.subs) == {"edgesight/site_t/tier0", "edgesight/ota/announce"}
    stats = json.loads(open(node.stats_out).read())
    assert stats["frames"] == node.frames and stats["wall_active_s"] > 0


def test_store_and_forward_during_outage(cfg, fake_mqtt, tmp_path):
    from tier1_node.publisher import MetricsPublisher
    s = MetricsSigner(tmp_path / "k.key", tmp_path / "c.db", "site_t")
    p = MetricsPublisher("site_t", s, cfg)
    c = fake_mqtt.instances[0]
    c.up = False
    for i in range(5):
        p.submit({"v": 1, "ts": time.time(), "ots": i})
    time.sleep(0.3)
    assert s.backlog() == 5 and c.sent == []
    c.up = True
    assert p.flush(timeout=5)
    seqs = [m["seq"] for t, m in c.sent if t.endswith("/metrics")]
    assert seqs == [1, 2, 3, 4, 5] and p.stats()["published"] == 5   # in order, nothing lost
    p.send("alerts", {"x": 1})
    p.close()


def test_sensor_and_ota_messages_routed(cfg, fake_mqtt, replay_video):
    node = EdgeSightNode("site_t", str(replay_video), headless=True, cfg=cfg, max_seconds=1, realtime=False)

    class Msg:
        def __init__(self, topic, payload):
            self.topic, self.payload = topic, payload

    node._on_message(None, None, Msg("edgesight/site_t/tier0", b'{"motion": true, "light": 12}'))
    assert node.duty.sensor_seen and node.duty.light == 12
    node._on_message(None, None, Msg("edgesight/site_t/tier0", b"not json"))
    node._on_message(None, None, Msg("edgesight/site_t/tier0", b"x" * 100000))
    node._on_message(None, None, Msg("edgesight/ota/announce", b'{"version": "v"}'))
    time.sleep(0.3)
    assert node.ota.history and node.ota.history[-1]["result"] == "rejected"
    node.run()


def test_sleep_state_skips_detection(cfg, fake_mqtt, replay_video):
    cfg["dutycycle"]["no_motion_timeout_s"] = 0
    cfg["dutycycle"]["sleep_poll_s"] = 0.05
    node = EdgeSightNode("site_t", str(replay_video), headless=True, cfg=cfg, max_seconds=2, realtime=False)
    node.duty.on_sensor(False)
    node.run()
    assert node.frames == 0 and node.duty.wall["sleep"] > 1.0


def test_camera_disconnected_alert(cfg, fake_mqtt, tmp_path):
    node = EdgeSightNode("site_t", str(tmp_path / "missing.mp4"), headless=True, cfg=cfg, max_seconds=1,
                         realtime=False)
    node.run()
    sent = fake_mqtt.instances[0].sent
    assert any(t.endswith("/alerts") and m["type"] == "camera_disconnected" for t, m in sent)
