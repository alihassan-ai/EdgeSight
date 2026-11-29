#!/usr/bin/env python3
"""Fog OTA model registry: read-only HTTP file server for signed model artifacts.

GET /manifests          -> list of signed manifests (JSON)
GET /models/<filename>  -> model bytes
Artifacts are signed OFFLINE by the operator (tier2_fog/ota_publish.py); the registry holds no
private key, so compromising it cannot produce models that nodes accept.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from common.config import load_config, resolve

cfg = load_config()
MODEL_DIR = resolve(cfg["fog"]["ota"]["model_dir"])
SAFE = re.compile(r"^[A-Za-z0-9_.\-]{1,96}$")
app = FastAPI(title="EdgeSight OTA registry", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/manifests")
def manifests():
    out = []
    for p in sorted(MODEL_DIR.glob("*.manifest.json")):
        try:
            out.append(json.loads(p.read_text()))
        except ValueError:
            continue
    return out


@app.get("/models/{name}")
def model(name: str):
    if not SAFE.match(name) or not name.endswith(".onnx"):
        raise HTTPException(400, "bad name")
    p = (MODEL_DIR / name).resolve()
    if p.parent != MODEL_DIR.resolve() or not p.exists():
        raise HTTPException(404, "not found")
    return FileResponse(p, media_type="application/octet-stream")


if __name__ == "__main__":
    import uvicorn
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    o = cfg["fog"]["ota"]
    uvicorn.run(app, host=o["host"], port=o["port"], log_level="warning")
