# EdgeSight Progress

## Done
- ✓ Environment: macOS 15.7.9, Python 3.12.7, Docker 28.1.1, ffmpeg 8.0.1
- ✓ Reuse code: a3 (PTQ/QAT/pruning/ONNX), a4 (distillation/ONNX/NAS)
- ✓ M1: docker-compose (Mosquitto+InfluxDB+Grafana), config.yaml, requirements.txt
- ✓ M2: Billboard display, 4 ads (coffee/phone/sneaker/food), fullscreen rotation, SQLite log
- ✓ M3: YOLOv8n person+vehicle, SimpleTracker (IOU-based), MediaPipe attention teacher, face blur
- ✓ M4: Metrics (OTS, impressions, attention_rate, avg_dwell, vehicle_count, per-creative), MQTT publish, pytest
- ✓ M5: Fog subscriber→InfluxDB, Grafana dashboard (stats/timeseries/barchart, site selector, dark theme)

## How to Run
docker-compose up -d --build
python -m tier1_node.run --source 0 --site billboard_a
Grafana: http://localhost:3000 (admin/admin) → EdgeSight dashboard

## Report Notes
- Tracker: SimpleTracker (IOU-based), NOT ByteTrack (simpler, lighter for edge)

## Next Step
M6: Signed hash-chain logs, store-and-forward
