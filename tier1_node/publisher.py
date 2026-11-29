"""MQTT publisher for metrics with store-and-forward."""
import json
import paho.mqtt.client as mqtt

class MetricsPublisher:
    def __init__(self, broker, port, site_id):
        self.site_id = site_id
        self.topic = f"edgesight/{site_id}/metrics"
        self.client = mqtt.Client(client_id=f"{site_id}_publisher")
        self.connected = False
        self.buffered_count = 0
        self.replayed_count = 0

        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect

        try:
            self.client.connect(broker, port, keepalive=60)
            self.client.loop_start()
        except Exception as e:
            print(f"MQTT connection failed: {e}")

    def _on_connect(self, client, userdata, flags, rc):
        if rc == 0:
            self.connected = True
            print("MQTT connected")
        else:
            self.connected = False

    def _on_disconnect(self, client, userdata, rc):
        self.connected = False
        print("MQTT disconnected")

    def publish(self, metrics, is_replay=False):
        """Publish metrics as JSON."""
        if not self.connected:
            if not is_replay:
                self.buffered_count += 1
            return False

        payload = json.dumps(metrics)
        result = self.client.publish(self.topic, payload, qos=1)

        if result.rc == mqtt.MQTT_ERR_SUCCESS and is_replay:
            self.replayed_count += 1

        return result.rc == mqtt.MQTT_ERR_SUCCESS

    def get_stats(self):
        return {"buffered": self.buffered_count, "replayed": self.replayed_count}

    def disconnect(self):
        if self.connected:
            self.client.loop_stop()
            self.client.disconnect()
