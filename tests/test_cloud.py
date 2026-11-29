"""Tier-3 cloud services: QR attribution API, OTA registry API, pricing advisor, dashboard JSON."""
import json

import numpy as np
from fastapi.testclient import TestClient

import tier3_cloud.qr_service as qr
from common.config import load_config
from tier3_cloud.pricing import advise, run_once


def test_qr_scan_logged_and_validated(monkeypatch):
    calls = []
    monkeypatch.setattr(qr, "log_scan", lambda s, c: calls.append((s, c)))
    c = TestClient(qr.app)
    r = c.get("/q/site_b/coffee")
    assert r.status_code == 200 and "Thanks" in r.text and calls == [("site_b", "coffee")]
    for bad in ("/q/site_b/evil", "/q/site_zz/coffee", "/q/site_b/<script>", "/q/SITE_B/coffee"):
        assert c.get(bad).status_code == 404
    assert len(calls) == 1 and c.get("/health").json() == {"ok": True}


def test_ota_registry(tmp_path, monkeypatch):
    import tier2_fog.ota_registry as reg
    monkeypatch.setattr(reg, "MODEL_DIR", tmp_path)
    (tmp_path / "a.onnx").write_bytes(b"model")
    (tmp_path / "a.onnx.manifest.json").write_text(json.dumps({"version": "v1"}))
    (tmp_path / "bad.manifest.json").write_text("{nope")
    c = TestClient(reg.app)
    assert c.get("/manifests").json() == [{"version": "v1"}]
    assert c.get("/models/a.onnx").content == b"model"
    assert c.get("/models/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
    assert c.get("/models/x.txt").status_code == 400
    assert c.get("/models/missing.onnx").status_code == 404


def test_pricing_advise():
    rows = advise(np.array([10.0, 30.0, 20.0]))
    assert [r["rank"] for r in rows] == [3, 1, 2]
    assert rows[1]["multiplier"] == 1.5 and rows[0]["multiplier"] == 0.5
    assert advise(np.array([1.0, 100.0]))[1]["multiplier"] == 1.98


def test_pricing_run_once_dry():
    rows = run_once(load_config(), write=False)
    cfg = load_config()
    assert len(rows) == len(cfg["sites"]) * cfg["cloud"]["pricing"]["horizon_h"]
    assert all(r["source"] == "synthetic" and r["forecast_ots"] >= 0 for r in rows)


def test_dashboard_has_required_rows():
    from tier3_cloud.grafana.build_dashboard import build
    d = build()
    rows = [p["title"].split(" —")[0] for p in d["panels"] if p["type"] == "row"]
    assert rows == ["Live Audience", "Ads & Bandit", "Vehicles", "Integrity & Privacy", "Edge Health & OTA",
                    "Federated Forecast & Pricing"]
    assert all(p.get("description") for p in d["panels"] if p["type"] != "row")
