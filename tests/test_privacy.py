"""C7 privacy: a full node run writes no frames/face crops to disk and sends only small schema-checked
aggregates over MQTT. C6: secrets/keys are never tracked by git."""
import base64
import json
import os
import re
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from common.config import ROOT, load_config
from common.schemas import validate
from tier1_node.run import EdgeSightNode

IMG_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"GIF8", b"RIFF", b"\x00\x00\x00\x18ftyp", b"\x00\x00\x00\x20ftyp")
ALLOWED_LONG = {"hash", "prev_hash", "signature"}


def snapshot(*roots):
    out = {}
    for r in roots:
        for dp, dn, fn in os.walk(r):
            if any(x in dp for x in (".git", ".venv", "__pycache__", "node_modules")):
                continue
            for f in fn:
                p = Path(dp) / f
                try:
                    st = p.stat()
                    out[str(p)] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    pass
    return out


@pytest.fixture
def cfg(tmp_path):
    c = json.loads(json.dumps(load_config()))
    c["node"]["data_dir"] = str(tmp_path / "data")
    c["node"]["key_dir"] = str(tmp_path / "keys")
    c["node"]["publish_interval_s"] = 1
    c["sites"]["site_p"] = {"source": "x", "display": False, "kind": "pedestrian"}
    return c


def test_no_frames_or_crops_on_disk_or_network(cfg, fake_mqtt, replay_video, tmp_path, monkeypatch):
    def forbid(*a, **k):
        raise AssertionError("pixel data persisted")
    monkeypatch.setattr(cv2, "imwrite", forbid)
    monkeypatch.setattr(cv2, "VideoWriter", forbid)
    monkeypatch.setattr(np, "save", forbid)
    roots = [str(ROOT), tempfile.gettempdir(), str(tmp_path)]
    before = snapshot(*roots)
    node = EdgeSightNode("site_p", str(replay_video), headless=True, cfg=cfg, max_seconds=4, realtime=False)
    node.run()
    after = snapshot(*roots)
    changed = [p for p, v in after.items() if before.get(p) != v and p != str(replay_video)]
    assert node.frames > 10
    for p in changed:
        head = open(p, "rb").read(16) if os.path.isfile(p) else b""
        assert not p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".avi", ".npy")), p
        assert not head.startswith(IMG_MAGIC), f"image bytes in {p}"
    for db in Path(cfg["node"]["data_dir"]).rglob("*.db"):        # no BLOBs / big values in local DBs
        with sqlite3.connect(db) as c:
            for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                for row in c.execute(f"SELECT * FROM {t}"):  # noqa: S608 (table names from sqlite_master)
                    for v in row:
                        assert not isinstance(v, bytes) and len(str(v)) < 4096, (db.name, t)
    sent = fake_mqtt.instances[0].sent
    assert sent
    for topic, msg in sent:
        kind = topic.split("/")[-1]
        raw = json.dumps(msg)
        assert len(raw) < 2048, (topic, len(raw))
        assert validate(kind, msg) is None, (topic, validate(kind, msg))
        for k, v in msg.items():
            if isinstance(v, str) and k not in ALLOWED_LONG:
                assert len(v) < 120, (topic, k)
                assert not re.fullmatch(r"[A-Za-z0-9+/=]{100,}", v)
        for k in ("frame", "image", "crop", "face", "jpeg", "pixels", "embedding"):
            assert k not in raw.lower() or kind == "alerts", (topic, k)


def test_no_demographic_fields_in_schemas():
    from common import schemas
    text = json.dumps([schemas.METRICS, schemas.STATUS, schemas.ALERT]).lower()
    for w in ("age", "gender", "emotion", "ethnic", "identity", "face_id"):
        assert f'"{w}' not in text


def test_secrets_never_tracked():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    assert files, "not a git checkout"
    for f in files:
        if f == "data/videos/README.md":  # documentation only
            continue
        assert not re.search(r"(^|/)\.env$|\.key$|\.pem$|^keys/|^certs/|^secrets/|^data/", f), f
    ign = (ROOT / ".gitignore").read_text()
    for pat in (".env", "keys/", "certs/", "secrets/", "data/", "face_crops/"):
        assert pat in ign
    for f in files:
        p = ROOT / f
        if f.startswith("results/"):
            continue
        if p.suffix in (".py", ".yml", ".yaml", ".sh", ".md", ".json", ".ino", ".txt") and p.stat().st_size < 2e6:
            t = p.read_text(errors="ignore")
            assert ("-----BEGIN " + "PRIVATE KEY") not in t and ("BEGIN RSA " + "PRIVATE") not in t, f
    cfgtxt = (ROOT / "config.yaml").read_text().lower()
    assert "token:" not in cfgtxt.replace("# token: env influx_token", "") and "password" not in cfgtxt


def test_private_key_permissions():
    for k in (ROOT / "keys").rglob("*.key") if (ROOT / "keys").exists() else []:
        assert oct(k.stat().st_mode & 0o777) == "0o600", k
