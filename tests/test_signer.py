"""Test hash chain and signature verification."""
import tempfile
import json
from tier1_node.signer import MetricsSigner
from tier2_fog.verifier import MetricsVerifier

def test_hash_chain():
    """Test hash chain continuity."""
    with tempfile.NamedTemporaryFile(suffix='.key', delete=False) as kf, \
         tempfile.NamedTemporaryFile(suffix='.db', delete=False) as df:

        signer = MetricsSigner(kf.name, df.name)

        m1 = {"timestamp": "2024-01-01T10:00:00", "ots": 5, "impressions": 3,
              "attention_rate": 0.6, "avg_dwell_s": 2.5, "vehicle_count": 2, "creative_breakdown": {}}
        m2 = {"timestamp": "2024-01-01T10:01:00", "ots": 3, "impressions": 2,
              "attention_rate": 0.67, "avg_dwell_s": 3.0, "vehicle_count": 1, "creative_breakdown": {}}

        sig1 = signer.sign_record(m1)
        sig2 = signer.sign_record(m2)

        # Verify chain
        verifier = MetricsVerifier()

        # First record
        verified1, _ = verifier.verify(
            "test", "0" * 64, sig1["hash"],
            sig1["signature"], sig1["pubkey"],
            json.dumps(m1, sort_keys=True, separators=(',', ':'))
        )
        assert verified1

        # Second record (chain continuity)
        verified2, _ = verifier.verify(
            "test", sig1["hash"], sig2["hash"],
            sig2["signature"], sig2["pubkey"],
            json.dumps(m2, sort_keys=True, separators=(',', ':'))
        )
        assert verified2

def test_tamper_detection():
    """Test tampered record detection."""
    with tempfile.NamedTemporaryFile(suffix='.key', delete=False) as kf, \
         tempfile.NamedTemporaryFile(suffix='.db', delete=False) as df:

        signer = MetricsSigner(kf.name, df.name)
        m = {"timestamp": "2024-01-01T10:00:00", "ots": 5, "impressions": 3,
             "attention_rate": 0.6, "avg_dwell_s": 2.5, "vehicle_count": 2, "creative_breakdown": {}}
        sig = signer.sign_record(m)

        verifier = MetricsVerifier()

        # Tamper with data
        m_tampered = m.copy()
        m_tampered["ots"] = 999

        verified, reason = verifier.verify(
            "test", "0" * 64, sig["hash"],
            sig["signature"], sig["pubkey"],
            json.dumps(m_tampered, sort_keys=True, separators=(',', ':'))
        )
        assert not verified
        assert "hash_mismatch" in reason
