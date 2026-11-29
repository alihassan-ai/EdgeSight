"""Shared fixtures: an in-memory fake MQTT client and a tiny replay video built from committed frames."""
import json
from pathlib import Path

import cv2
import pytest

DATA = Path(__file__).parent / "data"


class FakeInfo:
    def __init__(self, ok):
        self.ok = ok

    def wait_for_publish(self, timeout=None):
        return None

    def is_published(self):
        return self.ok


class FakeMQTT:
    """Stands in for paho Client. `up` toggles the link; published messages are recorded."""

    instances = []

    def __init__(self, *a, **k):
        self.up = True
        self.sent = []
        self.subs = []
        self.on_connect = self.on_message = self.on_disconnect = None
        FakeMQTT.instances.append(self)

    def will_set(self, *a, **k):
        pass

    def is_connected(self):
        return self.up

    def publish(self, topic, payload, qos=0, retain=False):
        if self.up:
            self.sent.append((topic, json.loads(payload)))
        return FakeInfo(self.up)

    def subscribe(self, t, qos=0):
        self.subs.append(t)

    def loop_start(self):
        if self.on_connect:
            self.on_connect(self, None, {}, 0, None)

    def loop_stop(self):
        pass

    def disconnect(self):
        self.up = False


@pytest.fixture
def fake_mqtt(monkeypatch):
    FakeMQTT.instances = []
    import tier1_node.publisher as pub
    monkeypatch.setattr(pub, "make_client", lambda *a, **k: FakeMQTT())
    monkeypatch.setattr(pub, "connect", lambda *a, **k: None)
    return FakeMQTT


@pytest.fixture(scope="session")
def replay_video(tmp_path_factory):
    """~6 s, 10 fps video alternating two real frames (people / cars) + a dark segment."""
    p = tmp_path_factory.mktemp("vid") / "clip.avi"
    a, b = cv2.imread(str(DATA / "street_b_f200.jpg")), cv2.imread(str(DATA / "traffic_f200.jpg"))
    h, w = a.shape[:2]
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for i in range(60):
        vw.write(a if (i // 10) % 2 == 0 else cv2.resize(b, (w, h)))
    vw.release()
    return p
