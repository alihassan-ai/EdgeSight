"""MQTT publisher for metrics with store-and-forward."""
import json
import paho.mqtt.client as mqtt
import time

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
        self.client.on_publish = self._on_publish

        self.pending_mid = set()  # Track message IDs awaiting confirmation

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

    def _on_publish(self, client, userdata, mid):
        """Called when message is confirmed published."""
        self.pending_mid.discard(mid)

    def publish(self, metrics, is_replay=False, timeout=2.0):
        """Publish metrics with confirmation."""
        # Must be connected
        if not self.client.is_connected():
            if not is_replay:
                self.buffered_count += 1
            return False

        payload = json.dumps(metrics)
        msg_info = self.client.publish(self.topic, payload, qos=1)

        # Wait for confirmation
        self.pending_mid.add(msg_info.mid)
        start = time.time()
        while msg_info.mid in self.pending_mid and (time.time() - start) < timeout:
            time.sleep(0.01)

        # Check if confirmed
        confirmed = msg_info.mid not in self.pending_mid

        if not confirmed:
            if not is_replay:
                self.buffered_count += 1
            return False

        if is_replay:
            self.replayed_count += 1

        return True

    def get_stats(self):
        return {"buffered": self.buffered_count, "replayed": self.replayed_count}

    def disconnect(self):
        self.client.loop_stop()
        self.client.disconnect()
