"""Verify signed hash-chain metrics."""
import json
import hashlib
from nacl.signing import VerifyKey
from nacl.encoding import HexEncoder
from nacl.exceptions import BadSignatureError

class MetricsVerifier:
    def __init__(self):
        self.last_hash = {}  # per site_id

    def verify(self, site_id, prev_hash, record_hash, signature, pubkey, record_json):
        """Verify signature and hash chain continuity."""
        try:
            # Verify signature
            vk = VerifyKey(pubkey, encoder=HexEncoder)
            vk.verify(record_hash.encode(), bytes.fromhex(signature))

            # Verify hash
            canonical = json.dumps(json.loads(record_json), sort_keys=True, separators=(',', ':'))
            expected_hash = hashlib.sha256((prev_hash + canonical).encode()).hexdigest()

            if expected_hash != record_hash:
                return False, "hash_mismatch"

            # Check continuity (if we have history)
            if site_id in self.last_hash and self.last_hash[site_id] != prev_hash:
                return False, "chain_break"

            self.last_hash[site_id] = record_hash
            return True, "ok"

        except BadSignatureError:
            return False, "invalid_signature"
        except Exception as e:
            return False, f"error:{e}"
