# EdgeSight Progress

## Done
- ✓ Environment: macOS 15.7.9, Python 3.12.7, Docker 28.1.1, ffmpeg 8.0.1
- ✓ Reuse code: a3 (PTQ/QAT/pruning/ONNX), a4 (distillation/ONNX/NAS)
- ✓ M1: docker-compose (Mosquitto+InfluxDB+Grafana), config.yaml, requirements.txt
- ✓ M2: Billboard display, 4 ads (coffee/phone/sneaker/food), fullscreen rotation, SQLite log
- ✓ M3: YOLOv8n person+vehicle, tracker, MediaPipe attention teacher, face blur, debug overlay

## How to Run
docker-compose up -d
python -m tier1_node.display (Esc to exit)
python -m tier1_node.perception [--source 0|video.mp4] (Esc to exit)

## Next Step
M4: Metrics (OTS, impressions, attention rate, dwell, MQTT publish)
