# EdgeSight Progress

## Done
- ✓ Environment: macOS 15.7.9, Python 3.12.7, Docker 28.1.1, ffmpeg 8.0.1
- ✓ Reuse code identified: a3 (PTQ/QAT/pruning/ONNX), a4 (distillation/ONNX/NAS)
- ✓ M1: config.yaml, requirements.txt, docker-compose.yml, Mosquitto+InfluxDB+Grafana running

## Files Created
PROGRESS.md, config.yaml, requirements.txt, docker-compose.yml, tier2_fog/mosquitto/mosquitto.conf, tier3_cloud/grafana/provisioning/datasources/influxdb.yml

## How to Run
docker-compose up -d
Grafana: http://localhost:3000 (admin/admin), InfluxDB: http://localhost:8086, MQTT: localhost:1883

## Issues
None

## Next Step
M2: Billboard display (fullscreen, 4 ad creatives, rotation)
