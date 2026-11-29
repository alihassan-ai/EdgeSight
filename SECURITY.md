# EdgeSight — Security & Privacy

EdgeSight puts cameras in public space, so the threat model covers both the *system* (devices, network,
fog, cloud) and the *people in front of the billboard*. Every mitigation below is backed by an automated
test; test names refer to `tests/` (unit, run in CI) or `tests/integration/` (run against the live stack
with `pytest -m docker tests/integration`).

## Assets and trust boundaries

| Tier | Component | Trust |
|---|---|---|
| 0 | ESP32 PIR/LDR sensor (or `sim_sensor.py`) | untrusted network position, own credentials |
| 1 | Billboard node (camera, detector, signer) | holds its own Ed25519 key; may be physically attacked |
| 2 | Fog: Mosquitto, ingest/verifier, OTA registry, Flower server | trusted aggregator (sees raw counts, never pixels) |
| 3 | InfluxDB, Grafana, QR service, pricing | sees only differentially-private aggregates |

Raw frames never leave the node process; only signed JSON aggregates (≈0.2 KB/s) cross the network.

## STRIDE threat model

| # | Threat (STRIDE) | Example attack | Mitigation | Test that proves it |
|---|---|---|---|---|
| T1 | **Information disclosure** — eavesdropping | sniff Wi-Fi / LAN MQTT traffic | MQTT over **TLS 1.2 only** (port 8883, self-signed EdgeSight CA, hostname-verified); plaintext 1883 not exposed | `test_security.py::test_plaintext_port_closed`, `::test_untrusted_ca_rejected` |
| T2 | **Spoofing** — fake device | rogue client publishes metrics as `site_c` | per-device MQTT username/password (PBKDF2-hashed), anonymous disabled, **default-deny ACL**: a device may write only `edgesight/<own_site>/#`; records must carry an Ed25519 signature from the **pinned** per-site key (fog key registry, provisioned out-of-band — pubkeys inside messages are ignored) | `::test_anonymous_refused`, `::test_wrong_password_refused`, `::test_acl_publish[site_b-edgesight/site_c/metrics-False]`, `test_signer.py::test_spoofed_device_rejected`, `test_fog_ingest.py::test_unknown_site_rejected` |
| T3 | **Tampering** — metric inflation in transit or in the node log | change `ots` 3→999; delete/insert records | SHA-256 hash chain (`prev_hash` in every signed body) + Ed25519 signature; fog recomputes hash, checks signature and chain continuity; gaps flagged `chain_break` | `test_signer.py::test_edit_detected`, `::test_delete_detected`, chaos `corrupt`/`delete` rows in `results/chaos_tests.csv`, `test_stack.py::test_verifier_rejects_tamper_and_replay` |
| T4 | **Tampering** — malicious model update | push a backdoored / corrupted ONNX | OTA manifests signed offline with an operator Ed25519 key (registry holds no private key); node pins the OTA public key, verifies signature, size and SHA-256 before an atomic hot-swap; unsigned/forged/tampered → rejected, old model keeps running; only `admin` may publish `edgesight/ota/announce` | `test_ota.py::test_attacks_rejected[unsigned/forged/edited/bad_hash/bad_url]`, `test_stack.py::test_ota_over_real_registry_and_broker`, `::test_acl_publish[site_b-edgesight/ota/announce-False]` |
| T5 | **Spoofing/Tampering** — replay | re-send an old, validly signed record | strictly increasing per-site `seq` (persisted fog state) + timestamp window (reject > 60 s in the future or older than 24 h store-and-forward window) | `test_signer.py::test_replay_detected`, `test_fog_ingest.py::test_schema_size_json_and_time_window`, chaos `replay` row |
| T6 | **Denial of service** — malformed / oversized payloads | 10 KB garbage, deep JSON, wrong types | broker `max_packet_size 65536`; fog rejects > 8 KB, non-JSON, and anything failing strict **JSON Schema** (`additionalProperties: false`, bounded numbers/strings) before touching state; container CPU/memory limits; fog write buffer bounded | `test_fog_ingest.py::test_schema_size_json_and_time_window`, chaos `corrupt` row |
| T7 | **Information disclosure** — re-identification of passers-by | recover faces / track individuals from data | no frames or face crops stored or sent (debug view blurred); no face recognition, no demographics; ephemeral tracker IDs never leave the node; only per-window counts are published; fog adds **Laplace noise** (ε configurable, default 1) before the cloud TSDB | `test_privacy.py::test_no_frames_or_crops_on_disk_or_network`, `::test_no_demographic_fields_in_schemas`, `test_security.py::test_live_uplink_carries_only_small_aggregates`, `test_dp.py` |
| T8 | **Elevation of privilege** — container / service compromise | exploit a service to reach the host or other services | all containers run as non-root (PID 1 uid ≠ 0), `cap_drop: ALL`, `no-new-privileges`, read-only root FS for EdgeSight services; ports bound to 127.0.0.1 except the QR service (needed by phones); Grafana admin password from `.env`, anonymous + sign-up disabled; InfluxDB token from `.env` | `test_security.py::test_containers_non_root`, `::test_ports_bound_to_localhost_except_qr`, `::test_grafana_and_influx_require_auth` |
| T9 | **Tampering** — privacy setting changed by a device | node lowers ε to ∞ | `edgesight/fog/control` writable only by `admin` (ACL) | `::test_acl_publish[site_b-edgesight/fog/control-False]` |
| T10 | **Repudiation** | operator disputes delivered impressions | every record is signed by the device key and stored with its hash chain on the node (SQLite) and verified at the fog (`integrity` measurement) | `test_signer.py::test_valid_chain`, `::test_chain_resumes_after_restart` |
| T11 | **Information disclosure** — leaked secrets | credentials in git | secrets only in `.env` (generated, `chmod 600`, gitignored) + `.env.example`; private keys in `keys/` (`chmod 600`/`700`, gitignored); history scanned | `test_privacy.py::test_secrets_never_tracked`, `::test_private_key_permissions`, gitleaks (below) |

## Audit results (Phase C, 2026-11-29)

| Check | Tool | Result |
|---|---|---|
| Secrets in git history (32 commits, all refs) | gitleaks (docker `ghcr.io/gitleaks/gitleaks`) | **0 findings**. Manual grep found the original *development defaults* (`edgesight123`, `edgesight-token`, Grafana `admin/admin`) in early commits: **rotated** — all values now random from `scripts/provision.py`, stored only in `.env`, and the stack uses fresh volumes. |
| Python security lint | `bandit -r common tier* scripts benchmarks` | **0 high, 0 medium**, 42 low (subprocess use in benchmark/ops scripts with fixed argument lists, `assert` in a script, `random` for a non-crypto sensor simulator). Network/HTTP sinks are annotated where reviewed (`# nosec` with reason). |
| Vulnerable dependencies | `pip-audit -r requirements*.txt` | see table below |

| Package | Where | Advisory | Action |
|---|---|---|---|
| cryptography 44.0.3 | fog image (via flwr) | PYSEC-2026-35/-2141/-3552/-3553/-3554, GHSA-537c-gmf6-5ccf | **Fixed in the fog image**: flwr 1.45.0 → cryptography 50.0.0 (`requirements-fog.txt`). |
| protobuf 4.25.9 | fog image | PYSEC-2026-1805 | **Fixed in the fog image**: protobuf 6.33.5. |
| protobuf 4.25.9 | node / host env | PYSEC-2026-1805 | **Residual**: MediaPipe 0.10.x requires `protobuf<5`. Exposure: protobuf only parses MediaPipe's bundled graph configs and (host FL client) messages from our own Flower server — no attacker-controlled protobuf input. |
| cryptography 44.0.3 | host dev env (flwr 1.23 for the node FL client) | as above | **Residual**: flwr ≥1.45 needs protobuf ≥5, which conflicts with MediaPipe in the same env. Not used for any EdgeSight crypto (signatures use libsodium via PyNaCl). Fix = run the FL client in its own env (future work). |
| torch 2.2.2 | `requirements-export.txt` only | multiple (e.g. PYSEC-2025-41, `torch.load`) | **Accepted**: used offline once to export ONNX from the official YOLOv8n weights; never installed on nodes/fog. PyTorch ships no newer wheels for Intel macOS. |

## Privacy statement

* **No images leave the camera process.** Frames live in memory for one inference step; nothing is written to disk
  (enforced by `test_privacy.py`, which patches `cv2.imwrite`/`VideoWriter`/`np.save` to fail and diffs the
  filesystem) and nothing pixel-derived is sent (payloads < 2 KB, schema-validated).
* **No identification.** No face recognition, no demographic/emotion inference, no re-identification features.
  Head pose is computed on the fly and reduced to a yes/no "looking" flag. Tracker IDs are random integers that
  are never transmitted.
* **Aggregates only, with differential privacy.** Each 5-s window publishes counts (people passing, impressions,
  vehicles, per-creative impressions). The fog adds Laplace(1/ε) noise before data reaches the cloud dashboard;
  ε is visible on the dashboard and adjustable at runtime (`python -m scripts.set_epsilon 0.5`).
* **QR scans** record only `(site, creative, time)` — no IP address, cookie, or device identifier.

## Residual risks (honest list)

1. **Compromised but authentic node.** A node whose key is stolen can sign plausible but fake counts. Signatures
   prove origin, not truth. Mitigations (future): TPM/secure-element key storage, secure boot, anomaly detection
   across sites, cross-checking impressions against QR scans.
2. **Key storage.** Device keys are files (`chmod 600`), not in a TEE/secure element.
3. **Self-signed CA / no mutual TLS.** Devices authenticate with passwords over TLS; client certificates (mTLS)
   would remove password reuse risk. The CA private key lives on the operator laptop (`certs/`, gitignored).
4. **ESP32 credentials in firmware** (`MQTT_PASS` placeholder must be flashed); the ACL limits a stolen sensor
   credential to forging motion messages for its own site (can only wake/sleep that node).
5. **Differential-privacy accounting.** ε is per released count per window. A person contributes at most once to
   OTS, once to impressions and once to one creative's impressions over their whole visit, so their total
   privacy loss is ≤ 3ε by sequential composition, plus ε for each (window, creative) exposure count
   (`creative_ots`) they appear in. No global budget is enforced. Noise is unbiased (negative values possible per
   window; sums stay accurate — see `results/dp_tradeoff.csv`).
6. **Fog sees raw counts** (central DP, trusted aggregator). Local DP at the node would remove this trust at a
   large utility cost.
7. **Grafana / InfluxDB over HTTP**, bound to localhost only. A LAN deployment would need a TLS reverse proxy.
8. **QR service is intentionally LAN-reachable and unauthenticated**; inputs are whitelisted (known sites and
   creatives only) so it can only increment existing counters — scan counts can be inflated by repeated requests.
9. **Old development volumes.** Docker volumes from before hardening (`edgesight_influxdb_data`,
   `edgesight_grafana_data`, ...) still exist with the old default credentials; they are not mounted by the stack.
   Delete with `docker volume rm` once no longer needed.
10. **Physical attacks** on the camera (blocking, spraying) are detected (health alerts) but not prevented.

## Reproduce

```bash
make up                                            # provision secrets/keys/certs/ACL, start hardened stack
.venv/bin/python -m pytest -q                      # unit tests incl. privacy + secret hygiene (CI)
.venv/bin/python -m pytest -q -m docker tests/integration   # live auth/ACL/TLS/ports/non-root/privacy checks
docker run --rm -v "$PWD:/repo" ghcr.io/gitleaks/gitleaks:latest detect --source /repo --log-opts=--all
.venv/bin/bandit -r common tier0_esp32 tier1_node tier2_fog tier3_cloud scripts benchmarks
.venv/bin/pip-audit -r requirements.txt -r requirements-fog.txt -r requirements-node.txt
```

Report vulnerabilities privately to the repository owner (GitHub security advisory), not in public issues.
