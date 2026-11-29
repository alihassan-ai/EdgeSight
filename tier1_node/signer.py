"""Proof-of-attention log: Ed25519-signed SHA-256 hash chain + store-and-forward outbox (SQLite).

Record body = metrics + {site_id, seq, ts, prev_hash}.
hash      = SHA256(canonical_json(body))        (body contains prev_hash -> chain)
signature = Ed25519_sign(hash)                    (key never leaves the node)
Every record is stored locally first (published=0) and only marked published after the broker
acknowledges it (QoS 1 PUBACK) -> no data loss during network outages.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path

from nacl.encoding import HexEncoder
from nacl.signing import SigningKey

from common.chain import GENESIS, canonical, record_hash  # noqa: F401

def load_or_create_key(path: str | Path) -> SigningKey:
    path = Path(path)
    if path.exists():
        return SigningKey(path.read_bytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    key = SigningKey.generate()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key.encode())
    return key


def pubkey_hex(key: SigningKey) -> str:
    return key.verify_key.encode(encoder=HexEncoder).decode()


class MetricsSigner:
    def __init__(self, key_path, db_path, site_id: str):
        self.site_id = site_id
        self.key = load_or_create_key(key_path)
        self.pubkey = pubkey_hex(self.key)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS chain (
                seq INTEGER PRIMARY KEY, ts REAL, prev_hash TEXT, record_hash TEXT,
                signature TEXT, body TEXT, published INTEGER DEFAULT 0)""")
        self.last_seq, self.last_hash = self._tail()

    def _conn(self):
        return sqlite3.connect(self.db_path, timeout=10)

    def _tail(self):
        with self._conn() as c:
            row = c.execute("SELECT seq, record_hash FROM chain ORDER BY seq DESC LIMIT 1").fetchone()
        return (row[0], row[1]) if row else (0, GENESIS)

    def sign_record(self, metrics: dict) -> dict:
        """Append metrics to the chain; returns the full signed message."""
        with self._lock:
            body = dict(metrics)
            body.update(site_id=self.site_id, seq=self.last_seq + 1, prev_hash=self.last_hash)
            h = record_hash(body)
            sig = self.key.sign(h.encode(), encoder=HexEncoder).signature.decode()
            with self._conn() as c:
                c.execute("INSERT INTO chain (seq, ts, prev_hash, record_hash, signature, body) VALUES (?,?,?,?,?,?)",
                          (body["seq"], body["ts"], body["prev_hash"], h, sig, canonical(body)))
            self.last_seq, self.last_hash = body["seq"], h
            return {**body, "hash": h, "signature": sig}

    def unpublished(self, limit: int = 100) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT body, record_hash, signature FROM chain WHERE published=0 "
                             "ORDER BY seq LIMIT ?", (limit,)).fetchall()
        return [{**json.loads(b), "hash": h, "signature": s} for b, h, s in rows]

    def mark_published(self, seq: int) -> None:
        with self._conn() as c:
            c.execute("UPDATE chain SET published=1 WHERE seq=?", (seq,))

    def backlog(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM chain WHERE published=0").fetchone()[0]

    def all_records(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT body, record_hash, signature FROM chain ORDER BY seq").fetchall()
        return [{**json.loads(b), "hash": h, "signature": s} for b, h, s in rows]
