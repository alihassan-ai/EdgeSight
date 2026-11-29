# EdgeSight — Project Instructions

## What this is
Course project (Development track) for "Edge Computing & Intelligent Systems", FAST-NUCES Islamabad, Fall 2026.
EdgeSight = privacy-preserving, self-optimizing edge-AI audience analytics for physical billboards.
Full spec: docs/proposal.tex (IEEE format). The proposal is the source of truth for features and architecture.

## Hard deadlines
- Submission (IEEE report + public GitHub repo): TODAY 11:59 PM. Target a safe submission by 10 PM.
- Live demo + 15-min presentation: tomorrow 4:30 PM.

## Grading (Development track, 100 marks) — optimize for this
System Design & Architecture 25 | Functionalities 15 | Performance & Evaluation 15 | GitHub Repo 15 |
Implementation 10 | Testing 10 | IEEE Report 10.
Course is edge-computing-native: every feature must clearly demonstrate an edge concept (see proposal Table I).

## Environment
- Solo developer, one laptop (webcam + screen). Laptop screen = the billboard; webcam = billboard camera.
- Python 3.11, Docker + docker-compose.
- IMPORTANT: Docker on macOS/Windows cannot access the webcam. So:
  - Live webcam mode: billboard node runs natively on the host.
  - Constrained/benchmark mode: the SAME node code runs in Docker with --cpus=1.5 --memory=2g
    (Pi-4-class approximation) on replayed video files.
  - Extra "billboards" (site_b, site_c) are simulated by replaying recorded videos.
- ESP32 Tier 0: write the Arduino sketch + wokwi diagram.json in tier0_esp32/ (I run it on wokwi.com),
  AND a Python MQTT stub (tier0_esp32/sim_sensor.py) that emits the same motion/light messages so the demo
  never depends on Wokwi.

## Repo structure
edgesight/
  tier0_esp32/        ESP32 sketch, wokwi diagram, python sensor stub
  tier1_node/         perception, attention, metrics, bandit, signer, store-and-forward, health, FL client, display
  tier2_fog/          mosquitto config, influx writer, signature verifier, Flower server, OTA registry, DP
  tier3_cloud/        grafana provisioning (datasources + dashboards JSON), forecasting, pricing, QR attribution
  models/             training, KD, compression, export scripts; exported .onnx files
  benchmarks/         benchmark scripts -> results/*.csv and results/plots/*.png
  tests/              pytest
  report/             final_report.tex (IEEEtran), figures
  docker-compose.yml, config.yaml, requirements.txt, README.md, .github/workflows/ci.yml

## Build order (commit after each milestone that works)
M1  Skeleton: repo, config.yaml, docker-compose with Mosquitto + InfluxDB + Grafana running.
M2  Billboard display: fullscreen window rotating ad creatives (generate 4 simple placeholder ads), logs which creative is on screen.
M3  Perception: YOLOv8n person+vehicle detection -> tracker -> per-track teacher attention
    (MediaPipe face mesh + head pose yaw/pitch thresholds). Live webcam works.
M4  Metrics: OTS, impressions (look >= 1 s), attention rate, dwell, per-creative attribution; SQLite; publish MQTT JSON.
M5  Fog: subscriber -> InfluxDB; Grafana dashboard auto-provisioned and showing live metrics.
M6  Signed hash-chain logs (Ed25519 + SHA256) + fog verifier; store-and-forward on broker outage.
M7  Adaptive content: contextual Thompson sampling bandit choosing creatives.
M8  Vehicle exposure from replayed traffic video (homography speed estimate).
M9  Attention student: collect teacher-labeled face crops, distill tiny CNN, PTQ/QAT INT8, prune, ONNX (reuse reuse/a3, reuse/a4).
    Swap student into the live pipeline.
M10 Benchmarks: FP32 vs INT8 vs pruned (FPS, CPU, RAM, size) native and Docker-limited; bandwidth raw-video vs metadata;
    end-to-end latency; outage data-loss test; tamper-detection test. All to results/*.csv + plots.
--- core done: write report + README here, then continue ---
M11 Federated learning (Flower, 3 clients, FedAvg, IID vs non-IID vs centralized).
M12 Differential privacy (Laplace, eps in {0.1,0.5,1,inf}) + error curve.
M13 OTA model update via MQTT announce + checksum + hot-swap.
M14 Tier 0 duty cycling (sleep/dim when no motion) + energy estimate; health monitor alerts.
M15 QR attribution, forecasting + slot pricing advisor.
Stretch: NAS for student, Grad-CAM + overhead, creative pre-testing, SLM Q&A at fog.

## Rules
- NEVER persist or transmit raw frames or face crops. Debug views must blur faces.
- NO demographic inference (age, gender, emotion) and no face recognition. Tracking IDs are ephemeral.
- NEVER invent numbers. Every figure in the report must come from a CSV in results/. If something isn't done, the report says "future work".
- Everything configurable in config.yaml (thresholds, topics, site IDs, resource limits).
- Each module gets at least one pytest test; CI runs pytest on push.
- Small, meaningful git commits with clear messages after each working step.
- Prefer working and simple over complete and broken. Keep the live demo path always runnable:
  `make demo` (or a single script) must start the whole system.
- At ~9 PM, stop features and switch to: report/final_report.tex (convert docs/proposal.tex, replace target
  tables with real results, add architecture figure + plots), README with setup + run commands + screenshots.

  ## Reference material (copied from course documents — no PDFs needed)

### Project Statement — mandatory deliverables (both tracks)
| Deliverable | Requirement |
|---|---|
| Project report | IEEE Conference paper template (two-column format) |
| GitHub repository | Public repository |
| Project presentation | Mandatory 15-minute presentation |
| Demonstration | Live demonstration of the working system/experiments |

Development-track evaluation (Project Statement version, 25 marks each):
1. System Design & Architecture
2. Implementation & Functionality
3. Testing, Performance & Evaluation
4. IEEE Report & GitHub Repository

### Detailed rubric (Development Only track, 100 marks)
| Criterion | Max marks |
|---|---|
| System Design & Architecture | 25 |
| Implementation | 10 |
| Functionalities | 15 |
| Testing | 10 |
| Performance & Evaluation Results | 15 |
| Report (IEEE Format) | 10 |
| GitHub Repo | 15 |

### Course outline (Edge Computing & Intelligent Systems, Dr. Mateen Yaqoob)
Project = 15% of the course grade. Plagiarism in the project may result in an F grade in the course.

CLOs:
1. Explain core concepts, taxonomies, and reference architectures of edge, fog, and cloud computing, and the edge-cloud continuum.
2. Design, compress, and deploy AI/ML models, including federated learning, on resource-constrained edge devices to solve AI/DS application problems.
3. Evaluate and benchmark the performance, security, privacy, and explainability trade-offs of deployed edge-AI solutions.

Topics (the project must visibly use as many as possible; see proposal Table I):
- Edge computing motivation; cloud vs fog vs edge; edge-cloud continuum; drivers (IoT scale, 5G, real-time AI, data sovereignty)
- Edge taxonomy & reference architectures; MEC, cloudlets, fog; ETSI MEC & OpenFog models
- Edge hardware: microcontrollers vs single-board computers vs AI accelerators (Raspberry Pi, Jetson, Coral); compute/power/memory trade-offs
- Networking: MQTT, CoAP, BLE, LoRaWAN; 5G/URLLC, network slicing; latency & bandwidth constraints
- Data acquisition & stream processing: sensor pipelines, edge DBs (SQLite/InfluxDB), Node-RED / edge Kafka
- Bridging AI to the edge: latency, memory, energy budgets; edge-AI model lifecycle
- Compression I: post-training quantization, QAT, pruning
- Compression II: knowledge distillation; MobileNet/SqueezeNet/EfficientNet-Lite; NAS for the edge
- On-device inference: TensorFlow Lite, PyTorch Mobile, ONNX Runtime, TinyML (TFLite Micro)
- Federated learning: FedAvg, non-IID data, communication-efficient FL, privacy-preserving aggregation
- Applications: healthcare/wearable IoT; smart cities, precision agriculture, Industry 4.0, video analytics at the edge
- Security & privacy: threat models, secure boot/TEE, differential privacy, encrypted inference basics
- Explainability: lightweight XAI, interpretability-latency trade-offs, trust
- Orchestration & MLOps: Docker, K3s/KubeEdge, OTA model updates, CI/CD (GitHub Actions)
- Benchmarking: latency/energy/accuracy trade-offs; 6G edge; Edge-LLMs/SLMs

Course textbooks (cite in report where relevant): Buyya & Srirama, Fog and Edge Computing (Wiley 2019);
Warden & Situnayake, TinyML (O'Reilly 2019).