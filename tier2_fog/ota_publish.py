#!/usr/bin/env python3
"""Operator tool: sign a detector model and announce it to all nodes over MQTT.

python -m tier2_fog.ota_publish --variant int8_320 [--version v2] [--tamper | --unsigned]
--tamper   : publish a correctly-signed manifest but serve a modified file (sha256 mismatch test)
--unsigned : publish a manifest without signature (must be rejected)
--forge    : sign with a random (non-pinned) key (must be rejected)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

from nacl.signing import SigningKey

from common.config import ROOT, load_config, resolve
from common.mqtt import connect, make_client, topic
from common.ota import sha256_file, sign_manifest
from tier1_node.signer import load_or_create_key


def build(variant: str, version: str, mode: str = "good", cfg=None) -> dict:
    cfg = cfg or load_config()
    spec = cfg["detector"]["variants"][variant]
    src = resolve(spec["path"])
    out_dir = resolve(cfg["fog"]["ota"]["model_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"yolov8n_{variant}_{version}.onnx"
    dst = out_dir / fname
    shutil.copyfile(src, dst)
    m = {"variant": variant, "version": f"{variant}@{version}", "imgsz": spec["imgsz"], "filename": fname,
         "size": dst.stat().st_size, "sha256": sha256_file(dst),
         "url": f"{cfg['fog']['ota']['public_url'].rstrip('/')}/models/{fname}", "issued_at": round(time.time(), 3)}
    key = load_or_create_key(ROOT / "keys" / "ota" / "ota_signing.key")
    if mode == "forge":
        key = SigningKey.generate()
    m = sign_manifest(m, key) if mode != "unsigned" else m
    if mode == "tamper":  # attacker swaps the file after signing (e.g. compromised registry)
        with open(dst, "r+b") as f:
            f.seek(dst.stat().st_size // 2)
            f.write(b"\x00TAMPERED\x00")
    (out_dir / f"{fname}.manifest.json").write_text(json.dumps(m, indent=2))
    return m


def announce(m: dict, cfg=None) -> None:
    cfg = cfg or load_config()
    c = make_client(f"ota-admin-{int(time.time())}", identity="admin", cfg=cfg)
    connect(c, cfg)
    c.loop_start()
    for _ in range(50):
        if c.is_connected():
            break
        time.sleep(0.1)
    c.publish(topic("ota", "announce", cfg=cfg), json.dumps(m), qos=1).wait_for_publish(5)
    c.loop_stop()
    c.disconnect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="fp32_320")
    ap.add_argument("--version", default=time.strftime("v%H%M%S"))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--tamper", action="store_true")
    g.add_argument("--unsigned", action="store_true")
    g.add_argument("--forge", action="store_true")
    a = ap.parse_args()
    mode = "tamper" if a.tamper else "unsigned" if a.unsigned else "forge" if a.forge else "good"
    m = build(a.variant, a.version, mode)
    announce(m)
    print(f"announced {m['version']} ({mode}) sha256={m['sha256'][:12]}… url={m['url']}")


if __name__ == "__main__":
    main()
