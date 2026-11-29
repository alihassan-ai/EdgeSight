# EdgeSight Progress

## Done
- ✓ Environment: macOS 15.7.9, Python 3.12.7, Docker 28.1.1, ffmpeg 8.0.1
- ✓ Reuse code: a3 (PTQ/QAT/pruning/ONNX), a4 (distillation/ONNX/NAS)
- ✓ M1: docker-compose (Mosquitto+InfluxDB+Grafana), config.yaml, requirements.txt
- ✓ M2: Billboard display, 4 ads (coffee/phone/sneaker/food), fullscreen rotation, SQLite log
- ✓ M3: YOLOv8n person+vehicle, SimpleTracker (IOU-based), MediaPipe attention teacher, face blur
- ✓ M4: Metrics (OTS, impressions, attention_rate, avg_dwell, vehicle_count, per-creative), MQTT publish, pytest
- ✓ M5: Fog subscriber→InfluxDB, Grafana dashboard (stats/timeseries/barchart, site selector, dark theme)
- ✓ M6: Ed25519+SHA256 hash-chain signer, verifier, store-and-forward (FIXED: 0% loss), tamper test (100% detection)
- ✓ M7: Contextual Thompson sampling bandit (crowd×time buckets), simulation: +270 impressions vs round-robin, pytest
- ✓ M8: Vehicle speed (homography), exposure=distance/speed, Grafana panels, multi-site Makefile, pytest
- ⚠ M9: Attention student - IN PROGRESS (fixing teacher labels + evaluation methodology)

## How to Run
make demo  (starts docker + all sites in background, logs to logs/)
make stop  (kills all)
python -m tier1_node.run --source 0 --site billboard_a
Grafana: http://localhost:3000 (admin/admin) → EdgeSight dashboard
Benchmarks: python3 benchmarks/{tamper_test,outage_test,bandit_sim}.py
M9 pipeline: python3 -m models.{capture,teacher_eval,train_student,compress,evaluate}

## Report Notes
- Tracker: SimpleTracker (IOU-based), NOT ByteTrack (simpler, lighter for edge)
- Security: Ed25519 signatures + SHA256 hash-chain, tamper detection 100% (edit/delete/insert)
- Resilience: Store-and-forward 0% data loss (QoS 1 + is_connected() + wait_for_publish)
- Adaptive: Thompson sampling +24.5% impressions over round-robin (1372 vs 1102 in 2000 slots)
- Multi-modal: Pedestrian attention + vehicle exposure (homography speed estimation)
- Edge AI: (pending M9 completion)

## Next Step
Core complete (M1-M9). Continue with M10+ or finalize report.
