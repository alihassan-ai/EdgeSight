"""Fog-side verification of signed hash-chain records.

Trust model: public keys are PINNED per site in keys/registry.json at provisioning time.
A pubkey carried inside a message is never trusted (prevents spoofed devices).
Checks: signature (Ed25519 over hash), hash recomputation (edit detection),
chain continuity (deletion/insertion detection), monotonic seq (replay detection).
"""
from __future__ import annotations

import json
from pathlib import Path

from nacl.encoding import HexEncoder
from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

from common.chain import GENESIS, record_hash


class MetricsVerifier:
    def __init__(self, registry: dict[str, str] | None = None, state: dict | None = None):
        self.registry = registry or {}          # site_id -> pubkey hex
        self.state = state if state is not None else {}  # site_id -> {"seq": int, "hash": str}

    @classmethod
    def from_files(cls, registry_path, state_path=None):
        reg = json.loads(Path(registry_path).read_text()) if Path(registry_path).exists() else {}
        st = {}
        if state_path and Path(state_path).exists():
            st = json.loads(Path(state_path).read_text())
        return cls(reg, st)

    def save_state(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state))
        tmp.replace(p)

    def verify(self, msg: dict) -> tuple[bool, str]:
        """Returns (ok, reason). reason in: ok, unknown_site, invalid_signature, hash_mismatch,
        replay, chain_break. On chain_break the record is authentic but a predecessor is missing."""
        site = msg.get("site_id")
        pk = self.registry.get(site)
        if not pk:
            return False, "unknown_site"
        body = {k: v for k, v in msg.items() if k not in ("hash", "signature")}
        h = msg.get("hash", "")
        try:
            VerifyKey(pk, encoder=HexEncoder).verify(h.encode(), bytes.fromhex(msg.get("signature", "")))
        except (BadSignatureError, ValueError):
            return False, "invalid_signature"
        if record_hash(body) != h:
            return False, "hash_mismatch"
        st = self.state.get(site)
        seq = int(body["seq"])
        if st and seq <= st["seq"]:
            return False, "replay"
        reason = "ok"
        if st and body["prev_hash"] != st["hash"]:
            reason = "chain_break"          # gap: a record was deleted/withheld upstream
        elif not st and seq == 1 and body["prev_hash"] != GENESIS:
            reason = "chain_break"
        self.state[site] = {"seq": seq, "hash": h}
        return reason == "ok", reason
