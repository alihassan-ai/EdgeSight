"""OTA manifest signing/verification (Ed25519 over the canonical manifest, which embeds the SHA-256).

Manifest fields: variant, version, imgsz, filename, size, sha256, url, issued_at, signature.
The node pins the OTA public key at provisioning time (keys/ota_signing.pub); manifests that are
unsigned, signed by another key, or whose file hash does not match are rejected.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from nacl.encoding import HexEncoder
from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey, VerifyKey

from common.chain import canonical

SIGNED_FIELDS = ("variant", "version", "imgsz", "filename", "size", "sha256", "url", "issued_at")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sign_manifest(manifest: dict, key: SigningKey) -> dict:
    body = {k: manifest[k] for k in SIGNED_FIELDS}
    sig = key.sign(canonical(body).encode(), encoder=HexEncoder).signature.decode()
    return {**body, "signature": sig}


def verify_manifest(manifest: dict, pubkey_hex: str) -> tuple[bool, str]:
    if "signature" not in manifest:
        return False, "unsigned"
    if any(k not in manifest for k in SIGNED_FIELDS):
        return False, "malformed_manifest"
    body = {k: manifest[k] for k in SIGNED_FIELDS}
    try:
        VerifyKey(pubkey_hex, encoder=HexEncoder).verify(canonical(body).encode(),
                                                          bytes.fromhex(manifest["signature"]))
    except (BadSignatureError, ValueError):
        return False, "bad_signature"
    return True, "ok"


def verify_file(path, manifest: dict) -> tuple[bool, str]:
    p = Path(path)
    if p.stat().st_size != int(manifest["size"]):
        return False, "size_mismatch"
    if sha256_file(p) != manifest["sha256"]:
        return False, "sha256_mismatch"
    return True, "ok"
