# EdgeSight — PROGRESS (single source of truth)

After any context compaction: re-read this file and continue from the first unchecked item.
Rules: .venv only · never fabricate numbers (all numbers from results/*.csv) · synthetic data labeled
"synthetic" · verify by running before ticking · commit + push + tick after each item · long cmds → logs/*.log.
Stop at end of each PHASE and report.

Legend: [ ] todo · [~] in progress · [x] done (verified) · [!] limitation recorded

## Audit findings at start (2026-11-29 09:00)
- run.py did NOT integrate signer, bandit, vehicles, store-and-forward (claimed done in old PROGRESS).
- benchmarks/outage_test.py wrote HARD-CODED numbers (fabricated) → must be replaced by a real test.
- benchmarks/tamper_test.py used fake signatures → must use real Ed25519.
- Fog container used broker "localhost" (crash-loop); Grafana datasource had no uid (panels broken).
- Fog verifier trusted the pubkey inside the message (spoofable) → pin pubkeys per site.
- KD attention student (M9) dropped → future work (A4 replaces it with detector compression).

## PHASE A — finish the system (target 15:00)
- [x] A1 Smoke test + make demo/stop (12/12 PASS; `make demo SITES="site_b site_c site_traffic"` avoids webcam)
  - Accept: scripts/smoke_test.sh exits 0: containers up, MQTT metrics msg arrives, Influx has rows,
    Grafana API returns EdgeSight dashboard, verified records present. `make demo` / `make stop` work.
  - Files: scripts/smoke_test.sh, Makefile, docker-compose.yml, tier1_node/run.py, tier2_fog/*
  - Run: `make demo && bash scripts/smoke_test.sh; make stop`
- [x] A2 Videos → data/videos/{traffic,street_b,street_c}.mp4 (intel-iot-devkit/sample-videos), ffprobe OK, attribution in README
  - Run: `bash scripts/get_videos.sh`
- [!] A3 Traffic homography calibrated (car-length scale 1.85 cm/px); figure done. LIMITATION: traffic.mp4 is a parking lot → measured 8–12 km/h (n=4 tracks, results/traffic_calibration.csv), not 20–60; YOLOv8n COCO detects top-down cars in only ~18% of frames
  - Run: `python -m benchmarks.calibrate_traffic`
- [x] A4 Detector compression (int8_320: 3.52 MB, 13.5 ms, 81% agreement; fp32_320 84%; see CSV): YOLOv8n ONNX FP32@640, FP32@320, INT8@320; agreement/latency/FPS/size
  - Out: results/detector_compression.csv, results/plots/detector_tradeoff.png; config detector.variant; pytest
  - Run: `python -m models.export_detectors && python -m benchmarks.detector_compression`
- [x] A5 Federated forecaster (MAE: central 6.61, FedAvg non-IID 8.59, IID 6.59, FedAvg+finetune 5.90, local 5.40; 7.2 KB down+7.2 KB up per round) (Flower, 4 clients, FedAvg): centralized vs FedAvg vs local; IID vs non-IID; comm bytes
  - Out: results/fl_results.csv + plots (synthetic data, labeled). Fog hosts Flower server.
  - Run: `python -m benchmarks.fl_experiment`
- [x] A6 DP (Laplace, unbiased by default; ε=1: 0.96 people/window MAE, 6.2% aggregate err vs 32% if clamped; runtime change: python -m scripts.set_epsilon 0.5)
  - Out: results/dp_tradeoff.csv + plot; Grafana shows active ε. Run: `python -m benchmarks.dp_tradeoff`
- [x] A7 OTA (verified live: applied + hot-swap; tamper→sha256_mismatch, unsigned, forged→bad_signature rejected): fog registry (HTTP) + MQTT announce; Ed25519 + SHA256; hot-swap; reject tampered/unsigned; Grafana "model version per site"
  - Run: `python -m tier2_fog.ota_publish --variant int8_320`
- [x] A8 Tier 0 ESP32 sketch (energy.csv: sparse site 55% asleep → CPU −54%, est. energy −32%) + wokwi diagram + sim_sensor.py; duty-cycling; results/energy.csv; Grafana node state/energy
- [x] A9 Health monitor (activity-aware detection drop; tests/test_health.py) (blocked, frozen, detection drop, display stall) → edgesight/<site>/alerts; Grafana alerts panel
- [x] A10 QR attribution (verified curl 200/404, funnel panel rows; tests/test_cloud.py) service (FastAPI tier3_cloud) /q/<site>/<creative>; funnel panel
- [x] A11 Pricing advisor (96 slot rows in Grafana table; source=synthetic history) (forecast → slot ranking, price multiplier) → Grafana table
- [x] A12 XAI (lag_24h, lag_1h dominate; timing rerun idle) permutation importance + overhead → results/xai.csv + plot
- [x] A13 Grafana polish (report/figures/dashboard.png; scripts/screenshot_dashboard.py) (rows: Live Audience, Ads & Bandit, Vehicles, Integrity & Privacy, Edge Health & OTA, Federated & Forecast)
- [x] A14 GitHub Actions CI (run 46226139242 success) (pytest, markers skip webcam/docker) + badge
- [x] → STOP: Phase A report

## PHASE B — testing (target 16:30)
- [x] B1 Unit tests: 89 passed, 90% coverage (results/coverage.txt; .coveragerc omits dashboard generator)
- [x] B2 Integration tests (tests/integration, 5/5 pass: flow→Grafana, tamper/replay, DP ε change, OTA, Flower round on fog server) (docker stack: node→fog→Influx→Grafana, verifier, OTA, DP, FL round)
- [x] B3 Soak 32 min, 3 sites: no mem flag (max +5.3%), 1060 msgs, 99.5% verified (rejects = deliberate integration attacks), 1 Influx read timeout (old fog) → fixed by write buffer
- [x] B4 Chaos 7/7 pass (after fixes: fog buffer race, verifier-state-after-write, unique point timestamps)
- [x] B5 Load 8 sites: 1306 msgs, 100% verified, 7.6 msg/s, p50/95/99 = 9.7/31.8/85.6 ms
- [x] B6 Constrained Docker 1.5 CPU/2 GB unpaced: int8_320 35.6 FPS/132 MB, fp32_320 29.4/142 MB, fp32_640 8.6/266 MB
- [x] B7 Bandwidth: metadata 0.81 MB/h vs H.264 100 MB/h (native) / 272 MB/h (720p30) → 124–338x
- [x] B8 Bandit 5 seeds: contextual TS 1066±31 vs RR 674±25 (+58.2±2.3%), oracle 1203 (simulated audience)
- [x] → STOP: Phase B report (pass/fail table)

## PHASE C — security (target 17:30)
- [x] C1 .env/.env.example; gitleaks 0 findings (32 commits); old dev defaults in history already rotated
- [x] C2 MQTT TLS-only 8883, per-device users (scripts/gen_mqtt_auth.py), default-deny ACL, anon off (tests/integration/test_security.py 16/16)
- [x] C3 Grafana/Influx auth from .env, anon+signup off (tested 401)
- [x] C4 ports localhost-only except QR, all containers non-root, cap_drop/no-new-privileges/read-only, limits
- [x] C5 schema + size + seq/ts replay protection (unit + chaos tests)
- [x] C6 keys 600/700, gitignored, test_secrets_never_tracked; OTA signature mandatory
- [x] C7 test_privacy.py (fs diff + imwrite blocked + payload checks) + live uplink test
- [x] C8 bandit 0 H/M (42 low); pip-audit fog: 0 vulns after upgrade (flwr 1.45/cryptography 50/protobuf 6; 21/21 integration incl. cross-version FL round); residual: node protobuf<5 (mediapipe), host cryptography 44 (flwr 1.23), torch export-only
- [x] C9 SECURITY.md
- [x] → STOP: Phase C report

## PHASE D — docs (target 18:00)
- [x] D1 TESTING_MANUAL.md (16 tests T01–T16)
- [x] D2 DEMO.md (7-min script + fallbacks)
- [x] D3 README.md (mermaid architecture, results tables verified against CSVs)
- [x] → STOP: tell user to run TESTING_MANUAL.md (do NOT write report)

## How to run (kept current)
- `make demo` / `make stop` · Grafana http://localhost:3000 · smoke: `bash scripts/smoke_test.sh`

## Notes for report
- 2026-11-29 ~16:00: host disk full (Docker.raw ~103 GB) → Docker hung; with user approval pruned build cache, purged pip cache, restarting Docker.
- Chaos testing found 3 real fog bugs (B4): IndexError race in write buffer, verifier state saved before write (lost redelivery), buffered points without timestamps overwrote each other in InfluxDB. All fixed + rerun.
- Attention backend switched to MediaPipe full-range face detection + keypoint head pose (FaceMesh found faces in 6/183 street_c frames vs 81 faces/58 frames).
- Fog DP unbiased (no clamp); per-minute impressions panel can go negative at ε<∞ — expected.
- Test scans (3) were written to live Influx during A10 dev.
- benchmarks/outage_test.py + tamper_test.py are the OLD fabricated/fake versions → replace in B4 (chaos) with real tests; old CSVs must not be cited.
- Tracker: SimpleTracker (IoU). Attention teacher: MediaPipe FaceMesh + solvePnP yaw/pitch.
- KD attention student: future work.

## Manual live test log (TESTING_MANUAL.md) — session 1, 2026-11-29 23:15–23:46
| Test | Result | Notes |
|---|---|---|
| T01 | PASS | Active billboards 4, verified 100 %, smoke 12/12 (Grafana pw typo: 3rd char is lowercase L) |
| T02 | PASS after fix | 1 person counted 11x (IoU tracker ID switches) → tracker max_age 20, IoU 0.2, centroid fallback (commit 0307a2f); re-test: 2 people x 2 visits → 5 |
| T03 | PASS | exactly 1 impression, box green/LOOK |
| T04 | PASS | dwell 5.7–7.4 s |
| T05 | PASS | coffee +1, food +1 attributed correctly |
| T06 | PARTIAL after fix | reward changed to "any viewer looks ≥1 s in slot" (commit 6dd2ca2); phone share 29%→14%→43%, phone top posterior; dim room → camera_blocked alerts limited detection. Re-test in good light ~5 min |
| T07 | PASS | speeds 4.7–22 km/h (mostly 7–15); vehicle_count is per-window presence |
| T08–T16 | TODO (tomorrow before demo) | start: make demo SITES="site_b site_c site_traffic"; python -m tier1_node.run --site site_a; set_epsilon inf |
Old site_a bandit state archived: data/node/site_a/bandit.db.before-T06-2341
