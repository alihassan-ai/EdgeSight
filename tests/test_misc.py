"""Display/QR renderer, Tier-0 simulator, OTA publisher build, Flower strategy, config, bandit, tracker."""
import json
import math

import cv2
import flwr as fl
import numpy as np
import pytest
from nacl.signing import SigningKey

from common.config import load_config, resolve
from common.forecaster import MLP
from common.ota import sha256_file, verify_manifest
from tier0_esp32.sim_sensor import message, motion_at
from tier1_node.bandit import ThompsonBandit
from tier1_node.display import BillboardRenderer, qr_base_url, qr_url
from tier1_node.tracker import SimpleTracker


def test_renderer_qr_decodes_to_site_creative_url(tmp_path, monkeypatch):
    monkeypatch.setenv("QR_BASE_URL", "http://10.0.0.5:8000")
    cfg = load_config()
    r = BillboardRenderer("site_a", ["coffee", "phone", "missingcreative"], cfg)
    img = r.render("coffee")
    data, _, _ = cv2.QRCodeDetector().detectAndDecode(img)
    assert data == "http://10.0.0.5:8000/q/site_a/coffee"
    assert r.render("phone", sleeping=True).mean() < img.mean()
    assert r.frames["missingcreative"].shape[2] == 3
    assert qr_url("http://x", "s", "c") == "http://x/q/s/c"


def test_qr_base_auto(monkeypatch):
    monkeypatch.delenv("QR_BASE_URL", raising=False)
    assert qr_base_url(load_config()).startswith("http://") and qr_base_url(load_config()).endswith(":8000")


def test_sim_sensor_patterns_and_schema():
    import random

    from common.schemas import validate
    rng = random.Random(0)
    assert motion_at("demo", 10, rng) and not motion_at("demo", 70, rng)
    assert motion_at("sparse", 5, rng) and not motion_at("sparse", 30, rng)
    assert motion_at("always", 1, rng) and not motion_at("never", 1, rng)
    assert validate("tier0", message("site_a", True, 400.0)) is None


def test_ota_publish_build_modes(tmp_path, monkeypatch):
    import tier2_fog.ota_publish as op
    cfg = json.loads(json.dumps(load_config()))
    cfg["fog"]["ota"]["model_dir"] = str(tmp_path)
    key = SigningKey.generate()
    monkeypatch.setattr(op, "load_or_create_key", lambda p: key)
    pk = key.verify_key.encode().hex()
    good = op.build("int8_320", "v1", "good", cfg)
    assert verify_manifest(good, pk) == (True, "ok") and sha256_file(tmp_path / good["filename"]) == good["sha256"]
    assert "signature" not in op.build("int8_320", "v2", "unsigned", cfg)
    assert verify_manifest(op.build("int8_320", "v3", "forge", cfg), pk)[1] == "bad_signature"
    t = op.build("int8_320", "v4", "tamper", cfg)
    assert verify_manifest(t, pk)[0] and sha256_file(tmp_path / t["filename"]) != t["sha256"]


def test_fedavg_strategy_aggregates_and_counts_bytes(tmp_path):
    from tier2_fog.fl_server import make_strategy
    init = MLP(seed=0).get()
    s = make_strategy(2, init, out_path=tmp_path / "g.json")
    a, b = MLP(seed=1).get(), MLP(seed=2).get()

    class R:
        def __init__(self, p, n):
            self.parameters, self.num_examples, self.metrics = fl.common.ndarrays_to_parameters(p), n, {}

    s.history.append({"round": 1, "bytes_down": 0, "bytes_up": 0, "n_clients": 2})
    agg, _ = s.aggregate_fit(1, [(None, R(a, 100)), (None, R(b, 300))], [])
    w = fl.common.parameters_to_ndarrays(agg)
    assert np.allclose(w[0], 0.25 * a[0] + 0.75 * b[0])          # weighted FedAvg
    assert s.history[-1]["bytes_up"] > 2 * 4 * 161 and (tmp_path / "g.json").exists()


def test_bandit_learns_best_arm(tmp_path):
    b = ThompsonBandit(["a", "b"], tmp_path / "b.db", seed=0)
    rng = np.random.default_rng(0)
    for _ in range(400):
        c, ctx = b.select(2, 14)
        b.update(c, ctx, int(rng.random() < (0.8 if c == "b" else 0.2)))
    means = b.posterior_means("1-2_afternoon")
    assert means["b"] > means["a"] and b.get_selection_shares()["b"] > 0.7
    b2 = ThompsonBandit(["a", "b"], tmp_path / "b.db")       # posteriors persist on disk
    assert b2.posterior_means("1-2_afternoon") == means
    assert b._get_context(0, 3) == "0_night" and b._get_context(9, 19) == "3+_evening"


def test_tracker_ids_persist_through_dropouts():
    t = SimpleTracker(max_age=2)
    d = [0, 0, 10, 10, 0.9, 0]
    (tid, _), = t.update([d])
    assert t.update([]) == [] and t.update([]) == []
    assert t.update([[1, 1, 11, 11, 0.9, 0]])[0][0] == tid      # same ID after 2 missed frames
    for _ in range(3):
        t.update([])
    assert t.update([d])[0][0] != tid                          # expired -> new ephemeral ID


def test_config_env_overrides(monkeypatch):
    load_config.cache_clear()
    monkeypatch.setenv("MQTT_HOST", "broker.test")
    monkeypatch.setenv("MQTT_TLS", "1")
    monkeypatch.setenv("DP_EPSILON", "0.5")
    c = load_config()
    assert c["mqtt"]["broker"] == "broker.test" and c["mqtt"]["port"] == 8883 and c["privacy"]["dp_epsilon"] == "0.5"
    load_config.cache_clear()
    assert resolve("x").is_absolute() and not math.isnan(1.0)


def test_mqtt_client_factory_creds_and_tls(monkeypatch, tmp_path):
    from common.mqtt import creds_for, make_client, topic
    monkeypatch.setenv("MQTT_PASS_SITE_A", "pw")
    assert creds_for("site_a") == ("site_a", "pw") and creds_for("nobody") == (None, None)
    cfg = json.loads(json.dumps(load_config()))
    c = make_client("x", identity="site_a", cfg=cfg)
    assert c._username == b"site_a"
    import subprocess
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(tmp_path / "k"),
                    "-out", str(tmp_path / "ca.crt"), "-days", "1", "-subj", "/CN=t"], capture_output=True, check=True)
    cfg["mqtt"]["tls"], cfg["mqtt"]["ca_cert"] = True, str(tmp_path / "ca.crt")
    assert make_client("y", cfg=cfg)._ssl_context is not None
    assert topic("site_a", "metrics", cfg=cfg) == "edgesight/site_a/metrics"


def test_tracker_centroid_fallback_for_fast_motion():
    t = SimpleTracker(iou_threshold=0.2, max_age=5, center_dist=0.6)
    (tid, _), = t.update([[0, 0, 100, 200, 0.9, 0]])
    # moved 90 px right: IoU ~0.05 but centre shift 0.4 x diagonal -> same person
    assert t.update([[90, 0, 190, 200, 0.9, 0]])[0][0] == tid
    # far away detection -> new ID
    assert t.update([[600, 0, 700, 200, 0.9, 0]])[0][0] != tid
