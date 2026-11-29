"""OTA: manifest signing, file hash, node client accept/reject paths over a real local HTTP server."""
import functools
import http.server
import shutil
import threading
import time

import pytest
from nacl.signing import SigningKey

from common.config import load_config, resolve
from common.ota import sha256_file, sign_manifest, verify_file, verify_manifest
from tier1_node.detector import Detector
from tier1_node.ota_client import OTAClient
from tier1_node.signer import pubkey_hex

V = load_config()["detector"]["variants"]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    d = tmp_path_factory.mktemp("ota")
    shutil.copy(resolve(V["fp32_320"]["path"]), d / "m.onnx")
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(d))
    h.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def manifest(d, url, version="v2", key=None):
    m = {"variant": "fp32_320", "version": version, "imgsz": 320, "filename": "m.onnx",
         "size": (d / "m.onnx").stat().st_size, "sha256": sha256_file(d / "m.onnx"), "url": f"{url}/m.onnx",
         "issued_at": time.time()}
    return sign_manifest(m, key) if key else m


@pytest.fixture
def node(tmp_path):
    key = SigningKey.generate()
    det = Detector(resolve(V["int8_320"]["path"]), 320, 0.4, version="int8@builtin")
    events = []
    return OTAClient("site_x", det, pubkey_hex(key), tmp_path, events.append), key, det, events


def test_good_update_hot_swaps(server, node):
    d, url = server
    c, key, det, ev = node
    r = c.apply(manifest(d, url, key=key))
    assert r["result"] == "applied" and det.version == "v2" and det.imgsz == 320
    assert c.apply(manifest(d, url, key=key))["reason"] == "already_active"


@pytest.mark.parametrize("attack,reason", [("unsigned", "unsigned"), ("forged", "bad_signature"),
                                           ("edited", "bad_signature"), ("bad_hash", "sha256_mismatch"),
                                           ("bad_url", "bad_url")])
def test_attacks_rejected(server, node, attack, reason):
    d, url = server
    c, key, det, ev = node
    m = manifest(d, url, version="evil", key=key)
    if attack == "unsigned":
        m.pop("signature")
    elif attack == "forged":
        m = manifest(d, url, version="evil", key=SigningKey.generate())
    elif attack == "edited":
        m["url"] = "http://attacker/evil.onnx"
    elif attack == "bad_hash":
        m = sign_manifest({**manifest(d, url, version="evil"), "sha256": "0" * 64}, key)
    elif attack == "bad_url":
        m = sign_manifest({**manifest(d, url, version="evil"), "url": "file:///etc/passwd"}, key)
    r = c.apply(m)
    assert r["result"] == "rejected" and r["reason"] == reason and det.version == "int8@builtin"
    assert ev[-1] is r


def test_download_failure_keeps_old_model(node):
    c, key, det, _ = node
    m = sign_manifest({"variant": "x", "version": "v9", "imgsz": 320, "filename": "m.onnx", "size": 10,
                       "sha256": "0" * 64, "url": "http://127.0.0.1:9/m.onnx", "issued_at": 0}, key)
    assert c.apply(m)["reason"].startswith("download_failed") and det.version == "int8@builtin"


def test_no_pinned_key_rejects(server, tmp_path):
    d, url = server
    det = Detector(resolve(V["int8_320"]["path"]), 320, 0.4, version="a")
    c = OTAClient("s", det, None, tmp_path, lambda e: None)
    assert c.apply(manifest(d, url, key=SigningKey.generate()))["reason"] == "no_pinned_key"


def test_manifest_helpers(server):
    d, url = server
    k = SigningKey.generate()
    m = manifest(d, url, key=k)
    assert verify_manifest(m, pubkey_hex(k)) == (True, "ok")
    assert verify_manifest({"signature": "00"}, pubkey_hex(k)) == (False, "malformed_manifest")
    assert verify_file(d / "m.onnx", m) == (True, "ok")
    assert verify_file(d / "m.onnx", {**m, "size": 1}) == (False, "size_mismatch")
