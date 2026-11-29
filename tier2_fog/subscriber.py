#!/usr/bin/env python3
"""MQTT subscriber writing verified metrics to InfluxDB."""
import json
import yaml
import paho.mqtt.client as mqtt
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
from datetime import datetime
from tier2_fog.verifier import MetricsVerifier

class MetricsSubscriber:
    def __init__(self, config_path="config.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        # MQTT
        self.broker = cfg["tier2"]["mqtt"]["broker"]
        self.port = cfg["tier2"]["mqtt"]["port"]
        self.topic = "edgesight/+/metrics"

        # InfluxDB
        influx_cfg = cfg["tier2"]["influxdb"]
        self.influx_client = InfluxDBClient(
            url=influx_cfg["url"],
            token=influx_cfg["token"],
            org=influx_cfg["org"]
        )
        self.write_api = self.influx_client.write_api(write_options=SYNCHRONOUS)
        self.bucket = influx_cfg["bucket"]
        self.org = influx_cfg["org"]

        # Verifier
        self.verifier = MetricsVerifier()
        self.verified_count = 0
        self.tamper_count = 0

        # MQTT client
        self.mqtt_client = mqtt.Client(client_id="fog_subscriber")
        self.mqtt_client.on_connect = self._on_connect
        self.mqtt_client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, rc):
        print(f"Connected to MQTT broker: {rc}")
        client.subscribe(self.topic)
        print(f"Subscribed to {self.topic}")

    def _on_message(self, client, userdata, msg):
        try:
            parts = msg.topic.split('/')
            site_id = parts[1] if len(parts) > 1 else "unknown"
            data = json.loads(msg.payload.decode())

            # Verify if signature present
            verified = True
            reason = "ok"
            if "signature" in data and "hash" in data:
                verified, reason = self.verifier.verify(
                    site_id,
                    data.get("prev_hash_full", data.get("prev_hash", "0" * 64)),
                    data["hash"],
                    data["signature"],
                    data["pubkey"],
                    json.dumps({k: v for k, v in data.items() if k not in ["signature", "hash", "prev_hash", "prev_hash_full", "pubkey"]})
                )

                if verified:
                    self.verified_count += 1
                else:
                    self.tamper_count += 1
                    print(f"TAMPER ALERT: {site_id} - {reason}")

            print(f"Received {site_id}: OTS={data['ots']}, Verified={verified}")

            # Write to InfluxDB
            point = Point("billboard_metrics") \
                .tag("site_id", site_id) \
                .tag("verified", str(verified)) \
                .field("ots", data["ots"]) \
                .field("impressions", data["impressions"]) \
                .field("attention_rate", data["attention_rate"]) \
                .field("avg_dwell_s", data["avg_dwell_s"]) \
                .field("vehicle_count", data["vehicle_count"]) \
                .field("verified_int", 1 if verified else 0) \
                .time(datetime.fromisoformat(data["timestamp"]))

            for creative, count in data.get("creative_breakdown", {}).items():
                point = point.field(f"creative_{creative}", count)

            self.write_api.write(bucket=self.bucket, org=self.org, record=point)

        except Exception as e:
            print(f"Error processing message: {e}")

    def run(self):
        self.mqtt_client.connect(self.broker, self.port, 60)
        print("Fog subscriber running...")
        self.mqtt_client.loop_forever()

if __name__ == "__main__":
    sub = MetricsSubscriber()
    sub.run()
