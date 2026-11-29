"""MQTT publisher for metrics."""
import json
import paho.mqtt.client as mqtt

class MetricsPublisher:
    def __init__(self, broker, port, site_id):
        self.site_id = site_id
        self.topic = f"edgesight/{site_id}/metrics"
        self.client = mqtt.Client(client_id=f"{site_id}_publisher")
        try:
            self.client.connect(broker, port, keepalive=60)
            self.client.loop_start()
            self.connected = True
        except Exception as e:
            print(f"MQTT connection failed: {e}")
            self.connected = False

    def publish(self, metrics):
        """Publish metrics as JSON."""
        if not self.connected:
            return False

        payload = json.dumps(metrics)
        result = self.client.publish(self.topic, payload, qos=1)
        return result.rc == mqtt.MQTT_ERR_SUCCESS

    def disconnect(self):
        if self.connected:
            self.client.loop_stop()
            self.client.disconnect()
