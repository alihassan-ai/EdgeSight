"""Ed25519 signing with hash-chain for proof-of-attention."""
import json
import hashlib
import sqlite3
from pathlib import Path
from nacl.signing import SigningKey
from nacl.encoding import HexEncoder

class MetricsSigner:
    def __init__(self, key_path, db_path):
        self.key_path = Path(key_path)
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path)

        # Load or generate key
        if self.key_path.exists():
            with open(self.key_path, 'rb') as f:
                self.signing_key = SigningKey(f.read())
        else:
            self.signing_key = SigningKey.generate()
            with open(self.key_path, 'wb') as f:
                f.write(self.signing_key.encode())
            print(f"Generated new signing key: {self.key_path}")

        self.verify_key = self.signing_key.verify_key

        # Init chain DB
        conn = sqlite3.connect(self.db_path)
        conn.execute("""CREATE TABLE IF NOT EXISTS chain (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            prev_hash TEXT,
            record_hash TEXT,
            signature TEXT,
            record_json TEXT,
            published INTEGER DEFAULT 0
        )""")
        conn.commit()
        conn.close()

        self.last_hash = self._get_last_hash()

    def _get_last_hash(self):
        """Get hash of last record in chain."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.execute("SELECT record_hash FROM chain ORDER BY seq DESC LIMIT 1")
        row = cur.fetchone()
        conn.close()
        return row[0] if row else "0" * 64  # genesis

    def sign_record(self, metrics):
        """Sign metrics record with hash chain."""
        # Canonical JSON
        canonical = json.dumps(metrics, sort_keys=True, separators=(',', ':'))

        # Hash = SHA256(prev_hash || canonical_json)
        chain_input = self.last_hash + canonical
        record_hash = hashlib.sha256(chain_input.encode()).hexdigest()

        # Sign hash
        signature = self.signing_key.sign(record_hash.encode(), encoder=HexEncoder).signature.decode()

        # Store in chain
        conn = sqlite3.connect(self.db_path)
        conn.execute("""INSERT INTO chain (timestamp, prev_hash, record_hash, signature, record_json)
                       VALUES (?, ?, ?, ?, ?)""",
                    (metrics['timestamp'], self.last_hash, record_hash, signature, canonical))
        conn.commit()
        conn.close()

        self.last_hash = record_hash

        return {
            "prev_hash": self.last_hash[:16] + "...",  # abbreviated for display
            "hash": record_hash,
            "signature": signature,
            "pubkey": self.verify_key.encode(encoder=HexEncoder).decode()
        }

    def get_unpublished(self):
        """Get records that haven't been published (store-and-forward)."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.execute("""SELECT seq, timestamp, prev_hash, record_hash, signature, record_json
                             FROM chain WHERE published = 0 ORDER BY seq""")
        rows = cur.fetchall()
        conn.close()
        return rows

    def mark_published(self, seq):
        """Mark record as published."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("UPDATE chain SET published = 1 WHERE seq = ?", (seq,))
        conn.commit()
        conn.close()
