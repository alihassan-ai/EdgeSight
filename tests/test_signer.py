"""Ed25519 hash chain: signing, verification, tamper/delete/insert/replay/spoof detection."""
import json
import os
import stat

import pytest

from common.chain import GENESIS
from tier1_node.signer import MetricsSigner, load_or_create_key, pubkey_hex
from tier2_fog.verifier import MetricsVerifier


def rec(i):
    return {"v": 1, "ts": 1000.0 + i, "window_s": 5, "ots": i, "impressions": i // 2, "attention_rate": 0.5,
            "avg_dwell_s": 1.5, "vehicle_count": 0, "creative_breakdown": {"coffee": i // 2}}


@pytest.fixture
def chain(tmp_path):
    s = MetricsSigner(tmp_path / "k.key", tmp_path / "c.db", "site_x")
    msgs = [s.sign_record(rec(i)) for i in range(1, 6)]
    return s, msgs


def fresh(s):
    return MetricsVerifier({"site_x": s.pubkey})


def test_valid_chain(chain):
    s, msgs = chain
    v = fresh(s)
    assert msgs[0]["prev_hash"] == GENESIS
    assert all(v.verify(m) == (True, "ok") for m in msgs)


def test_edit_detected(chain):
    s, msgs = chain
    m = dict(msgs[0], ots=999)
    assert fresh(s).verify(m) == (False, "hash_mismatch")


def test_forged_signature_detected(chain):
    s, msgs = chain
    m = dict(msgs[0], signature="00" * 64)
    assert fresh(s).verify(m) == (False, "invalid_signature")


def test_delete_detected(chain):
    s, msgs = chain
    v = fresh(s)
    v.verify(msgs[0])
    ok, reason = v.verify(msgs[2])  # msgs[1] deleted
    assert not ok and reason == "chain_break"


def test_replay_detected(chain):
    s, msgs = chain
    v = fresh(s)
    v.verify(msgs[0])
    v.verify(msgs[1])
    assert v.verify(msgs[0]) == (False, "replay")


def test_spoofed_device_rejected(tmp_path, chain):
    s, msgs = chain
    attacker = MetricsSigner(tmp_path / "evil.key", tmp_path / "evil.db", "site_x")
    forged = attacker.sign_record(rec(1))
    assert fresh(s).verify(forged) == (False, "invalid_signature")  # pinned key != attacker key
    assert MetricsVerifier({}).verify(msgs[0]) == (False, "unknown_site")


def test_store_and_forward_backlog(chain):
    s, msgs = chain
    assert s.backlog() == 5 and [m["seq"] for m in s.unpublished()] == [1, 2, 3, 4, 5]
    s.mark_published(1)
    assert s.backlog() == 4
    assert len(s.all_records()) == 5


def test_chain_resumes_after_restart(tmp_path):
    s = MetricsSigner(tmp_path / "k.key", tmp_path / "c.db", "site_x")
    a = s.sign_record(rec(1))
    s2 = MetricsSigner(tmp_path / "k.key", tmp_path / "c.db", "site_x")
    b = s2.sign_record(rec(2))
    v = MetricsVerifier({"site_x": s.pubkey})
    assert v.verify(a)[0] and v.verify(b)[0] and b["seq"] == 2


def test_key_file_permissions(tmp_path):
    k = load_or_create_key(tmp_path / "n.key")
    assert stat.S_IMODE(os.stat(tmp_path / "n.key").st_mode) == 0o600
    assert pubkey_hex(load_or_create_key(tmp_path / "n.key")) == pubkey_hex(k)


def test_verifier_state_persistence(tmp_path, chain):
    s, msgs = chain
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"site_x": s.pubkey}))
    v = MetricsVerifier.from_files(reg, tmp_path / "state.json")
    v.verify(msgs[0])
    v.save_state(tmp_path / "state.json")
    v2 = MetricsVerifier.from_files(reg, tmp_path / "state.json")
    assert v2.verify(msgs[0]) == (False, "replay") and v2.verify(msgs[1]) == (True, "ok")
