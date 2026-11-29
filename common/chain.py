"""Hash-chain primitives shared by node (signer) and fog (verifier)."""
import hashlib
import json

GENESIS = "0" * 64


def canonical(d: dict) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"))


def record_hash(body: dict) -> str:
    return hashlib.sha256(canonical(body).encode()).hexdigest()
