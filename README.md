# EdgeSight — privacy-preserving edge-AI billboard analytics

[![CI](https://github.com/alihassan-ai/EdgeSight/actions/workflows/ci.yml/badge.svg)](https://github.com/alihassan-ai/EdgeSight/actions/workflows/ci.yml)

EdgeSight turns a physical billboard into a measurable, self-optimising medium **without sending video anywhere**.
A camera node counts people passing (OTS), detects who actually *looks* at the screen (impressions, dwell),
estimates vehicle exposure, adapts which ad is shown, and publishes only small, signed, differentially-private
aggregates through a fog node to a cloud dashboard. Course project for *Edge Computing & Intelligent Systems*
(FAST-NUCES, Fall 2026).

![Grafana dashboard](report/figures/dashboard.png)

## Architecture

```mermaid
flowchart LR
  subgraph T0["Tier 0 — device (ESP32)"]
    S["PIR + LDR sensor<br/>(Wokwi sketch or sim_sensor.py)"]
  end
  subgraph T1["Tier 1 — billboard node (CPU only)"]
    CAM[webcam / replay video] --> DET["YOLOv8n ONNX<br/>INT8 @320"] --> TRK[IoU tracker] --> ATT["head-pose attention<br/>(MediaPipe face det.)"]
    DET --> VEH["vehicle speed<br/>(homography)"]
    ATT --> MET["metrics: OTS, impressions,<br/>dwell, per-creative"]
    VEH --> MET
    MET --> SIG["Ed25519 + SHA-256 hash chain<br/>SQLite store-and-forward"]
    BAN["Thompson-sampling bandit"] --> DISP["billboard display + QR"]
    MET --> BAN
    HLT["health monitor"]
    DUTY["duty cycler"]
    OTA["OTA client (verify + hot-swap)"] --> DET
  end
  subgraph T2["Tier 2 — fog (LAN, Docker)"]
    MQ["Mosquitto<br/>TLS + per-device ACL"]
    ING["ingest: schema → verify →<br/>replay check → Laplace DP"]
    REG["OTA model registry"]
    FL["Flower server (FedAvg)"]
  end
  subgraph T3["Tier 3 — cloud (Docker)"]
    DB[(InfluxDB)] --> GF[Grafana]
    QR["QR attribution API"] --> DB
    PR["pricing advisor<br/>(federated forecaster)"] --> DB
  end
  S -- "motion / light (MQTT)" --> MQ --> DUTY
  SIG -- "signed JSON ≈0.2 KB/s (MQTT QoS1)" --> MQ --> ING --> DB
  HLT -- alerts --> MQ
  REG -- "signed manifest (MQTT announce)" --> OTA
  FL <-- "weights only" --> T1
  PHONE((phone)) -- scan --> QR
```

| Edge concept (course topic) | Where in EdgeSight |
|---|---|
| Edge–fog–cloud continuum, MEC/fog reference architecture | 4 tiers above; fog verifies/privatises before the cloud |
| Microcontroller vs SBC trade-offs, TinyML-class sensing | ESP32 PIR/LDR wakes a Pi-class node (duty cycling, `results/energy.csv`) |
| MQTT, latency & bandwidth constraints | QoS-1 MQTT over TLS; 124–338× less uplink than video (`results/bandwidth.csv`) |
| Stream processing, edge DBs | per-node SQLite chain + outbox, InfluxDB time series |
| Compression I (PTQ), on-device inference (ONNX Runtime) | YOLOv8n FP32@640 → FP32@320 → INT8@320 static PTQ (`results/detector_compression.csv`) |
| Resource-constrained deployment | same node code in Docker `--cpus=1.5 --memory=2g` (`results/edge_constrained.csv`) |
| Federated learning, non-IID data, communication cost | Flower FedAvg forecaster, IID vs non-IID vs central vs local (`results/fl_results.csv`) |
| Security, threat models, privacy, DP | signed hash chain, TLS/ACL, Laplace DP, STRIDE in [SECURITY.md](SECURITY.md) |
| Explainability + its overhead | permutation importance for the forecaster (`results/xai.csv`) |
| MLOps: Docker, OTA, CI/CD | docker-compose stack, signed OTA hot-swap, GitHub Actions |

## Features
* **Audience measurement on-device** — people passing (OTS), impressions (looked ≥ 1 s), attention rate, dwell,
  per-creative attribution; vehicle count, speed and driver exposure from a calibrated homography.
* **Adaptive content** — contextual Thompson sampling (crowd × time of day) picks each 10-s ad slot.
* **Verifiable data** — every 5-s record is Ed25519-signed and SHA-256 hash-chained; the fog verifies against
  pinned device keys and rejects tampering, replays, spoofed devices; gaps are flagged.
* **Offline-first** — store-and-forward outbox: broker, fog or database outages lose no records (chaos-tested).
* **Privacy by design** — no frames or face crops leave the node or touch disk, no identity/demographics, fog-side
  Laplace DP with a runtime-adjustable ε shown on the dashboard.
* **Signed OTA model updates** — hot-swap without restart; unsigned/forged/tampered models rejected.
* **Edge health** — camera blocked, frozen video, detection drop (activity-aware), display stall → MQTT alerts.
* **Energy-aware** — Tier-0 PIR duty cycling pauses inference and dims the screen when nobody is around.
* **QR attribution** — unique QR per site × creative → exposed → looked → scanned funnel.
* **Federated forecasting & pricing** — Flower FedAvg audience forecaster ranks the next 24 h slots and suggests price multipliers.

## Quick start

Requirements: macOS/Linux, Python 3.12, Docker (Compose v2), ffmpeg, ≥ 5 GB free disk.

```bash
git clone https://github.com/alihassan-ai/EdgeSight.git && cd EdgeSight
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
bash scripts/get_videos.sh           # replay footage (CC BY 4.0, see Attribution)
make demo                            # keys + secrets + TLS certs + ACL, Docker stack, 4 billboard nodes, sensor sim
bash scripts/smoke_test.sh           # 12 end-to-end checks
open http://localhost:3000           # Grafana: admin / GF_ADMIN_PASSWORD from .env
make stop
```

`make demo` runs `site_a` on the **webcam** (billboard + debug windows) and `site_b`, `site_c`, `site_traffic` on
replayed videos. Without a webcam: `make demo SITES="site_b site_c site_traffic"`.
Useful commands: `python -m scripts.set_epsilon 0.5` (DP budget), `python -m tier2_fog.ota_publish --variant
fp32_320 [--tamper|--unsigned|--forge]` (OTA), `python -m tier0_esp32.sim_sensor --site site_a --pattern never`
(duty cycling). Live test guide: [TESTING_MANUAL.md](TESTING_MANUAL.md) · demo script: [DEMO.md](DEMO.md).

## Results

All numbers below are copied from `results/*.csv` (scripts in `benchmarks/`; hardware: Intel Core i9-9980HK
MacBook Pro 2019, CPU-only inference). Synthetic or simulated inputs are labelled.

**Detector compression** (`results/detector_compression.csv`, 427 frames from the three videos, ONNX Runtime, 2 threads;
agreement = share of FP32@640 detections matched at IoU ≥ 0.5 — no ground truth):

| Variant | Size (MB) | Latency mean / p95 (ms) | FPS | Agreement all / person / vehicle |
|---|---|---|---|---|
| FP32 @640 (reference) | 12.85 | 66.3 / 74.3 | 15.1 | 1.000 / 1.000 / 1.000 |
| FP32 @320 | 12.72 | 17.0 / 21.0 | 58.9 | 0.842 / 0.855 / 0.615 |
| INT8 @320 (deployed) | 3.52 | 13.5 / 17.1 | 74.1 | 0.812 / 0.833 / 0.462 |

**Pi-4-class container** (`results/edge_constrained.csv`, `--cpus=1.5 --memory=2g`, unpaced full node pipeline on street_b.mp4):

| Variant | FPS | CPU mean (%) | RAM mean (MB) |
|---|---|---|---|
| FP32 @640 | 8.61 | 150.6 | 265.8 |
| FP32 @320 | 29.38 | 152.3 | 141.8 |
| INT8 @320 | 35.62 | 145.5 | 131.7 |

**Bandwidth** (`results/bandwidth.csv`): EdgeSight metadata uplink **0.807 MB/h** (224 B/s) vs H.264 video
**100.44 MB/h** at the footage's 768×432@12 fps (124.5×) and **272.47 MB/h** at 1280×720@30 fps (337.7×, upscaled).

**Scalability** (`results/load_test_summary.csv`): 8 concurrent sites, 1306 signed records, **100 % verified**,
7.62 msg/s, end-to-end latency (node timestamp → fog InfluxDB write) **p50 9.7 ms, p95 31.8 ms, p99 85.6 ms**, max 186 ms
(all on one laptop).

**Resilience** (`results/chaos_tests.csv`, 7/7 pass): SIGKILL + restart of Mosquitto (23/23 records delivered),
fog ingest (22/22), InfluxDB (14/14) → **0 records lost**; inflated + garbage message rejected (hash_mismatch,
bad_json); replay rejected; deleted record flagged (chain_break); camera disconnect alerted and recovered.
Chaos testing found three real fog bugs (write-buffer race, verifier state saved before the write, buffered points
overwriting each other) — all fixed before these results.
**Soak** (`results/soak_summary.csv`): 32 min, 3 replay sites, 1060 records, 99.51 % verified (the rest were
deliberate integration-test attacks), max memory growth 5.3 % (no leak flag), ≈ 11.4 FPS per node.

**Duty cycling** (`results/energy.csv`, 211 s per pattern; energy is a Pi-4-class power *model*, CPU seconds measured):

| Motion pattern | Asleep | CPU saved | Est. energy saved |
|---|---|---|---|
| always on (no sensor) | 0 % | 0 % | 0 % |
| busy (60 s motion / 45 s none) | 15.8 % | 12.1 % | 9.1 % |
| quiet (20 s motion every 2 min) | 55.3 % | 54.0 % | 31.9 % |

**Adaptive content** (`results/bandit_sim.csv`, *simulated audience*, 2000 slots × 5 seeds): contextual Thompson
sampling **1066.2 ± 31.0** impressions vs round-robin 674.0 ± 25.0 (**+58.2 % ± 2.3 %**), context-free TS 679.0 ± 20.5,
oracle 1202.8 ± 20.0.

**Differential privacy** (`results/dp_tradeoff.csv`, real per-window counts from replay nodes, 294 windows × 200 trials, OTS):

| ε | MAE per 5-s window | Error of the total (unbiased) | Error of the total if clamped at 0 |
|---|---|---|---|
| 0.1 | 10.0 | 60.9 % | 431.3 % |
| 0.5 | 1.98 | 12.2 % | 71.9 % |
| 1 (default) | 0.96 | 6.2 % | 32.0 % |
| 2 | 0.43 | 3.2 % | 13.2 % |
| ∞ | 0 | 0 % | 0 % |

**Federated forecaster** (`results/fl_results.csv`, *synthetic* hourly series, 4 sites, 20 rounds, test MAE in
people/hour, mean over sites): centralized 6.61 · FedAvg non-IID 8.59 · FedAvg IID 6.59 · FedAvg + local
fine-tune 5.90 · local-only 5.40. Communication: 7.2 KB down + 7.2 KB up per round for 4 clients (≈ 1.8 KB per
client per direction); the 161-parameter model is 644 B. Non-IID data clearly hurts plain FedAvg; local
fine-tuning recovers most of it, but on these strongly site-specific synthetic patterns local-only is still best.
**XAI** (`results/xai.csv`): permutation importance ranks `lag_24h` (+14.9 MAE when shuffled) and `lag_1h` (+8.8)
far above calendar features; explaining costs 83 ms vs 0.49 ms per prediction (169×).

**Traffic calibration** (`results/traffic_calibration.csv`, `report/figures/calibration.png`): scale 1.85 cm/px
from car length; measured speeds 8.2–11.6 km/h (4 tracks).

**Tests:** 94 unit tests (90 % line coverage of non-UI code, `results/coverage.txt`; CI runs them on every push)
and 21 live integration/security tests (`pytest -m docker tests/integration`).

## Security summary
TLS-only MQTT with per-device credentials and a default-deny ACL (a device can only publish to its own site);
Ed25519-signed SHA-256 hash chain verified against pinned keys; JSON-schema validation, size limits and replay
protection at the fog; signed OTA with SHA-256; secrets only in `.env`; all containers non-root with dropped
capabilities and localhost-only ports (except the QR service). gitleaks: 0 findings; bandit: 0 high/medium;
pip-audit: fog image clean, residual node/dev items documented. Full STRIDE threat model, tests and residual risks:
**[SECURITY.md](SECURITY.md)**.

## Privacy statement
EdgeSight never stores or transmits images or face crops (enforced by `tests/test_privacy.py`), never identifies
people and performs no age/gender/emotion inference. Tracker IDs are ephemeral and stay on the device. Only
per-window counts leave the node, and the fog adds Laplace noise (ε shown on the dashboard) before they reach the
cloud. QR scans record only site, creative and time. The debug view blurs faces.

## Repository layout
```
tier0_esp32/   ESP32 sketch + Wokwi diagram, sensor simulator
tier1_node/    detector, tracker, attention, metrics, signer, publisher (store-and-forward), bandit,
               vehicles, health, duty cycling, OTA client, display, FL client, run.py
tier2_fog/     ingest/verifier/DP, OTA registry + publisher, Flower server, Mosquitto config
tier3_cloud/   QR service, pricing advisor, Grafana provisioning + dashboard generator
common/        config, MQTT factory, schemas, hash chain, OTA signing, forecaster
models/        ONNX detectors + export script; forecaster; kd_future_work/ (unused)
benchmarks/    every experiment → results/*.csv + results/plots/*.png
scripts/       provision, certs, MQTT auth, smoke test, screenshots
tests/         unit tests (CI) + integration/ (live stack)
```

## Limitations and future work
* **Traffic footage is a parking lot** (top-down): calibrated speeds are 8–12 km/h, not road speeds, and COCO-trained
  YOLOv8n detects top-down cars in only ~18 % of frames; vehicle exposure numbers are illustrative.
* **Attention ground truth is not measured**: head-pose thresholds (|yaw| < 30°, |pitch| < 20°) are validated on
  synthetic geometry and live manual tests, not on a labelled dataset. Replay footage yields few faces.
* **Detector "accuracy" is agreement with FP32@640**, not mAP on labelled data.
* **Forecaster data is synthetic** (seeded per-site profiles); real logs were too short (< 1 day) to train on.
* **Energy is a model** (Pi-4-class power figures) driven by measured state times and CPU seconds, not a power meter.
* **Latency is measured on one laptop** (no real network hops).
* **Bandit gains are simulated**; live adaptation is shown qualitatively.
* **Knowledge-distilled attention student** (`models/kd_future_work/`) is future work; NAS, TEE/secure boot, mutual
  TLS and global DP budget accounting likewise.
* `results/legacy_invalid/` holds early prototype outputs that used hard-coded/fake values; do not cite them.

## Attribution
Replay footage: Intel IoT DevKit *sample-videos* (https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0 —
`car-detection.mp4` (traffic.mp4), `people-detection.mp4` (street_b.mp4), `face-demographics-walking.mp4`
(street_c.mp4, used as footage only — EdgeSight performs no demographic inference). Detector: Ultralytics YOLOv8n
(AGPL-3.0) exported to ONNX. Face detection: Google MediaPipe (Apache-2.0). Federated learning: Flower (Apache-2.0).
