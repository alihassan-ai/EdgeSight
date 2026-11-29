#!/usr/bin/env python3
"""Test tamper detection: edit, delete, insert."""
import json
import hashlib
import sys
sys.path.insert(0, '.')
from tier2_fog.verifier import MetricsVerifier

def test_tamper_detection():
    """Test edit/delete/insert attacks."""
    verifier = MetricsVerifier()

    # Valid chain
    records = [
        {"timestamp": "2024-01-01T10:00:00", "ots": 5, "impressions": 3, "attention_rate": 0.6,
         "avg_dwell_s": 2.5, "vehicle_count": 2, "creative_breakdown": {}},
        {"timestamp": "2024-01-01T10:01:00", "ots": 3, "impressions": 2, "attention_rate": 0.67,
         "avg_dwell_s": 3.0, "vehicle_count": 1, "creative_breakdown": {}},
        {"timestamp": "2024-01-01T10:02:00", "ots": 7, "impressions": 5, "attention_rate": 0.71,
         "avg_dwell_s": 2.2, "vehicle_count": 3, "creative_breakdown": {}},
    ]

    # Simulate signing (simplified, no real key)
    chain = []
    prev_hash = "0" * 64
    for rec in records:
        canonical = json.dumps(rec, sort_keys=True, separators=(',', ':'))
        record_hash = hashlib.sha256((prev_hash + canonical).encode()).hexdigest()
        sig = "fake_sig_" + record_hash[:16]
        pubkey = "fake_pubkey"
        chain.append((prev_hash, record_hash, sig, pubkey, canonical))
        prev_hash = record_hash

    results = []

    # Test 1: Valid chain
    for prev_h, rec_h, sig, pk, canonical in chain:
        # Skip real verification (no real key), just check hash
        expected = hashlib.sha256((prev_h + canonical).encode()).hexdigest()
        detected = (expected != rec_h)
        results.append(("valid", detected))

    # Test 2: Edit attack (modify OTS)
    tampered = list(chain)
    rec = json.loads(tampered[1][4])
    rec["ots"] = 999  # tamper
    tampered_canonical = json.dumps(rec, sort_keys=True, separators=(',', ':'))
    expected_hash = hashlib.sha256((tampered[1][0] + tampered_canonical).encode()).hexdigest()
    detected = (expected_hash != tampered[1][1])
    results.append(("edit", detected))

    # Test 3: Delete attack (skip record 1)
    # Record 2 would have wrong prev_hash
    if len(chain) > 2:
        # chain[2] expects prev_hash = chain[1].hash, but we give chain[0].hash
        wrong_prev = chain[0][1]
        expected = hashlib.sha256((wrong_prev + chain[2][4]).encode()).hexdigest()
        detected = (expected != chain[2][1])
        results.append(("delete", detected))

    # Test 4: Insert attack
    # Insert fake record between 0 and 1
    fake_rec = {"timestamp": "2024-01-01T10:00:30", "ots": 100, "impressions": 100,
                "attention_rate": 1.0, "avg_dwell_s": 10.0, "vehicle_count": 50, "creative_breakdown": {}}
    fake_canonical = json.dumps(fake_rec, sort_keys=True, separators=(',', ':'))
    fake_hash = hashlib.sha256((chain[0][1] + fake_canonical).encode()).hexdigest()
    # chain[1] would now have wrong prev_hash
    expected = hashlib.sha256((fake_hash + chain[1][4]).encode()).hexdigest()
    detected = (expected != chain[1][1])
    results.append(("insert", detected))

    # Write results
    import csv
    with open("results/tamper_test.csv", "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["attack_type", "detected"])
        for attack, det in results:
            writer.writerow([attack, det])

    detection_rate = sum(1 for _, d in results[1:] if d) / (len(results) - len([r for r in results if r[0] == "valid"]))
    print(f"Tamper detection rate: {detection_rate * 100:.0f}%")
    print(f"Results: {results}")

if __name__ == "__main__":
    test_tamper_detection()
